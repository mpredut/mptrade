# kraken_provider.py
"""Kraken spot adapter backed by ``kraken/kraken_client.py``.

Symbols are native Kraken pairs such as ``HYPEUSD`` and ``SPCXxUSD``. ``supports_symbol``
delegates to ``instrument_registry.venue_for_symbol`` so routing stays symmetric across
providers without colliding with Hyperliquid's HYPE spot pair. Public prices work without
credentials; account and execution methods require Kraken keys loaded lazily from the
environment or Kraken configuration.

The legacy ``place_order`` path submits validation-only requests unless
``KRAKEN_LIVE_ORDERS=true``. The StrategyExecutor ``submit_order`` path is intentionally
strict and always sends a real request; its caller's dry-run policy is the controlling
gate. Importing this module does not eagerly initialize the Kraken client.
"""
import inspect
import math
import os
import re
import threading
import time
from typing import Any, List, Optional, Sequence

from botcore import (
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    ClosedPriceSeries,
    env_values_map,
    exact_nonneg_int,
    exact_pos_int,
    extract_order_id,
    first_pos_float,
    load_local_module,
    normalize_epoch_sec,
    normalize_side,
    normalize_timestamp_ms,
    resolve_patched_attr,
    safe_nonneg_float,
    safe_pos_float,
    _parse_bool_flag,
)
from .base import MarketDataProvider
from .ohlc_utils import (
    build_price_history_points,
    extract_kraken_ohlc_rows,
    ProviderError,
    require_pos_ohlc_interval,
    series_to_historical_points,
)
from .order_ohlc_utils import (
    build_open_order_entry,
    extract_order_fee,
    get_cached_pair_info,
    normalize_order,
    parse_nonneg_order_field,
    require_clean_order_id,
    resolve_market_flag,
)
from .order_status_ssot import classify_venue_order_status
from .ssot_bridge import should_raise_live_price_errors
from .strategy_executor import (
    OrderReconciliationCapabilities,
    OrderStatus,
    PairPrecision,
    SubmissionRefused,
)
from .venue_ws_protocols import KrakenWsLedgerMixin
from cachepaths import (
    CACHE_KRAKEN_ORDER_FILLED_FILENAME,
    CACHE_KRAKEN_TRADE_FILENAME,
    _LEGACY_KRAKEN_X_BASES,
    cache_path,
    canonical_base_asset,
    canonical_symbol_key,
    clean_symbol_key,
    compatible_quote_suffixes,
    ensure_quote_suffix,
    ensure_xstock_asset,
    is_readonly_xstock_symbol,
    kraken_pair_key,  # noqa: F401
    kraken_pair_matches,
    normalize_cache_base_asset,
    resolve_kraken_lookup_symbol,
    split_kraken_pair,
    split_symbol_assets,
    symbol_quote_asset,
)
from credentials import CredentialConfigurationError, CredentialProfileMissingError, kraken_credentials
from instrument_registry import (
    canonical_balance_asset_key,
    canonical_display_symbol,
    casefold_get,
    resolve_kraken_tokenized_pair,
    venue_for_symbol,
)

_MISSING = object()

_KRAKEN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kraken")
# Shared cross-process fill cache produced by cacheManager.py (_KrakenAccountWsBridge).
_DEFAULT_KRAKEN_CACHE_FILE = cache_path(CACHE_KRAKEN_TRADE_FILENAME)
_KRAKEN_CACHE_FILE = _DEFAULT_KRAKEN_CACHE_FILE
_CACHE_MAX_STALE_S = 30.0   # Beyond this, assume cachemanager stopped and use TradesHistory.

_KRAKEN_FALLBACK_ERR_TOKENS = (
    "permission denied",
    "invalid nonce",
    "rate limit",
    "temporary lockout",
    "network error",
)

_KRAKEN_ORDER_STATUS_MAP: dict[str, str] = {
    "PENDING": "open",
    "OPEN": "open",
    "CLOSED": "closed",
    "CANCELED": "canceled",
    "CANCELLED": "canceled",
    "EXPIRED": "expired",
}


def _kraken_balance_asset_candidates(asset: str) -> List[str]:
    """Return ordered Kraken Balance/BalanceEx lookup keys for an asset or xStock ticker."""
    if (raw := clean_scalar_str(asset)) is None:
        return []
    asset_u = raw.upper()
    asset_x = ensure_xstock_asset(raw)
    candidates: List[str] = [
        raw, f"{raw}.T", asset_u, "X" + asset_u, "Z" + asset_u,
        asset_u + ".F", asset_u + ".S", f"{asset_u}.T",
    ]
    if asset_x:
        candidates.extend([f"{asset_x}.T", f"{asset_x.upper()}.T", asset_x])
    if len(asset_u) >= 2 and asset_u.endswith("X"):
        if stem_x := ensure_xstock_asset(asset_u[:-1]):
            candidates.extend([f"{stem_x}.T", stem_x])
    if asset_u in {"BTC", "XBT", "XXBT"}:
        candidates.extend(["BTC", "XBT", "XXBT", "XBT.F", "XXBT.F"])
    elif asset_u in {"DOGE", "XDG", "XXDG"}:
        candidates.extend(["DOGE", "XDG", "XXDG", "XDG.F", "XXDG.F"])
    elif len(asset_u) == 4 and (asset_u in _LEGACY_KRAKEN_X_BASES or asset_u.startswith("Z")):
        stripped = asset_u[1:]
        candidates.extend([stripped, f"{stripped}.F", f"{stripped}.S"])
    canon = canonical_base_asset(raw)
    if canon and canon != asset_u:
        canon_x = ensure_xstock_asset(canon)
        candidates.extend([canon, f"{canon}.F", f"{canon}.S"])
        if canon_x:
            candidates.extend([f"{canon_x}.T", f"{canon_x.upper()}.T", canon_x])
    return list(dict.fromkeys(candidates))


def _normalize_kraken_fill(raw: dict) -> dict:
    """Normalize a Kraken fill while preserving ordertxid/orderId and fee metadata."""
    norm = normalize_order(raw)
    if isinstance(raw, dict):
        order_id = clean_order_id(raw.get("ordertxid")) or clean_order_id(raw.get("orderId"))
        if order_id is not None:
            norm["orderId"] = order_id
        else:
            norm.pop("orderId", None)
        fill_id = clean_order_id(raw.get("id")) or clean_order_id(raw.get("trade_id"))
        if fill_id is not None:
            norm["id"] = fill_id
        fee_info = extract_order_fee(raw)
        if fee_info is not None:
            norm["fee"] = fee_info["fee"]
            if fee_info["fee_asset"]:
                norm["feeAsset"] = fee_info["fee_asset"]
    return norm


class KrakenProvider(KrakenWsLedgerMixin, MarketDataProvider):
    _CLIENT_CLASS_NAME = "KrakenClient"
    _RUNTIME_ENV_RELPATH = ("kraken", "kraken.conf")
    _PUBLIC_ORDERBOOK_HOST = "kraken.com"
    _DEFERS_PREFLIGHT_QUANTITY = True
    _ENFORCE_VENUE_ACCOUNT_CACHE_HEALTH = True
    _BUY_SLIPPAGE_FEE_BUFFER = 0.995
    _DEFAULT_FEE_SPEC = ("PRO_TIER0", 16.0, 26.0, 1.0)
    _HISTORICAL_OHLC_PRIORITY = 2
    _REFERENCE_FALLBACK_QUOTES: tuple[str, ...] = ("USD", "EUR")
    _REFERENCE_FALLBACK_PRIORITY: int = 20
    _SUPPORTS_TOKENIZED_ASSETS = True
    _USES_SHARED_TRAILING_MAP = True
    _LIVE_ORDERS_ENV = "KRAKEN_LIVE_ORDERS"
    _LIVE_ORDERS_DIR_ATTR = "_KRAKEN_DIR"
    _CLIENT_ID_128BIT_SPEC = (
        "Kraken",
        b"assertguardian:kraken:cloid:v1\0",
        re.compile(r"^[0-9a-fA-F]{32}$"),
        "",
    )
    _INTENT_CLIENT_ID_FORMAT = "{token}"
    _DEFAULT_FILLS_CACHE_FILENAME = CACHE_KRAKEN_TRADE_FILENAME
    _DEFAULT_FILLED_ORDERS_CACHE_FILENAME = CACHE_KRAKEN_ORDER_FILLED_FILENAME
    _FILLS_CACHE_PATH_MODULE_ATTR = "_KRAKEN_CACHE_FILE"
    _FILLS_CACHE_DEFAULT_MODULE_ATTR = "_DEFAULT_KRAKEN_CACHE_FILE"
    _FILLS_CACHE_MAX_STALE_S = _CACHE_MAX_STALE_S
    _fills_match_fn = staticmethod(kraken_pair_matches)
    _fills_normalize_fn = staticmethod(_normalize_kraken_fill)
    _OHLC_MARKET_DATA_SPEC = (_KRAKEN_DIR, "market_data", "fetch_ohlc_candles")
    # ClosedOrders is bounded and therefore cannot prove that an older
    # client ID was never accepted. Keep automatic resubmission disabled;
    # the forwarded cl_ord_id remains useful for manual reconciliation.
    _RECONCILIATION_CAPABILITIES = OrderReconciliationCapabilities(
        lookup_by_client_order_id=False,
        status_by_order_id=True,
        cancel_by_order_id=True,
        list_open_orders=True,
        replace_by_order_id=True,
    )

    def __init__(self, client=None, live_enabled: Optional[bool] = None):
        # kraken_bot can inject its _BOT client to share connection and nonce.
        # None lazily builds a fleet client using the _SPARE credentials.
        self._cli = client
        self._live_enabled = live_enabled
        self._auto_cli = None
        self._bot_fallback_cli = None
        self._minqty = {}  # Cache symbol-to-ordermin from pair_info.
        self._client_lock = threading.RLock()

    @property
    def name(self) -> str:
        return "Kraken"

    @classmethod
    def format_strategy_heartbeat_name(cls, symbol: str = "") -> str:
        sym = canonical_display_symbol(symbol, venue="kraken") or clean_upper_scalar(symbol) or ""
        return "Kraken-HYPE" if ("HYPE" in sym.upper() or not sym) else f"Kraken-{sym}"

    def supports_symbol(self, symbol: str) -> bool:
        if (sym_s := clean_scalar_str(symbol)) is None:
            return False
        return venue_for_symbol(sym_s, default="") == "kraken"

    @staticmethod
    def build_client(api_key: Optional[str] = None, api_secret: Optional[str] = None):
        """Instantiate ``KrakenClient`` without exposing direct ``kraken.*`` imports to callers."""
        KrakenClient = load_local_module(_KRAKEN_DIR, "kraken_client").KrakenClient
        return KrakenClient(api_key, api_secret)

    # -- Lazy client. ----------------------------------------------------------
    def _client(self):
        if self._cli is not None:
            return self._cli
        with self._ensure_client_lock():
            if self._cli is not None:
                return self._cli
            # Read Kraken-specific credentials, with environment variables taking
            # precedence. Preserve the existing whole-profile priority: primary,
            # then SPARE, then BOT. The resolver prevents cross-profile key mixing.
            values = env_values_map(
                _KRAKEN_DIR,
                (
                    "KRAKEN_API_KEY", "KRAKEN_API_SECRET",
                    "KRAKEN_API_KEY_SPARE", "KRAKEN_API_SECRET_SPARE",
                    "KRAKEN_API_KEY_BOT", "KRAKEN_API_SECRET_BOT",
                ),
            )
            try:
                credentials = kraken_credentials("fleet", values=values)
                api_key, api_secret = credentials.key, credentials.secret
            except CredentialProfileMissingError:
                api_key = api_secret = None
            cli = self.build_client(api_key, api_secret)
            # Cache only a credentialed client. When keys are initially absent, retry
            # loading them on the next tick so the process can recover without restart.
            if api_key and api_secret:
                self._cli = cli
                self._auto_cli = cli
            else:
                print("[Kraken] [WARN] STARTED WITHOUT keys (kraken/.env missing or incomplete at the first account call)"
                      " -> the account reads (balance/orders) will fail; NOT caching, retrying on the next tick.")
            return cli

    @classmethod
    def resolve_cache_daemon_config(cls) -> dict:
        """Resolve validated Kraken trade-cache daemon configuration from instruments.conf and kraken/kraken.conf."""
        cfg, values, req_pos_float = cls._resolve_base_cache_daemon_config(
            _KRAKEN_DIR, venue_key="kraken", venue_label="Kraken", env_prefix="KRAKEN_CACHE",
            symbols_env_key="KRAKEN_CACHE_PAIRS", symbols_out_key="pairs", cache_filename=CACHE_KRAKEN_TRADE_FILENAME,
            extra_keys=("KRAKEN_CACHE_MODE", "KRAKEN_CACHE_LOOKBACK_H"),
        )
        if not (mode := (clean_scalar_str(values.get("KRAKEN_CACHE_MODE")) or "").lower()):
            raise ValueError("Missing required Kraken cache setting: KRAKEN_CACHE_MODE")
        cfg.update(mode=mode, lookback_sec=req_pos_float("KRAKEN_CACHE_LOOKBACK_H") * 3600.0, ws_url=cls.PRIVATE_WS_URL)
        return cfg

    @classmethod
    def build_cache_client(cls):
        """Construct an isolated KrakenClient using the dedicated ``cache`` credential profile."""
        values = env_values_map(
            _KRAKEN_DIR,
            (
                "KRAKEN_API_KEY_CACHE",
                "KRAKEN_API_SECRET_CACHE",
                "KRAKEN_API_KEY_BOT",
                "KRAKEN_API_SECRET_BOT",
            ),
        )
        credentials = kraken_credentials("cache", values=values)
        return cls.build_client(credentials.key, credentials.secret), credentials.profile

    @classmethod
    def build_trailing_client(cls):
        """Construct an isolated KrakenClient using the dedicated ``trail`` credential profile (falling back to ``bot``)."""
        values = env_values_map(
            _KRAKEN_DIR,
            (
                "KRAKEN_API_KEY_TRAIL",
                "KRAKEN_API_SECRET_TRAIL",
                "KRAKEN_API_KEY_BOT",
                "KRAKEN_API_SECRET_BOT",
            ),
        )
        credentials = kraken_credentials("trail", values=values)
        return cls.build_client(credentials.key, credentials.secret)

    def _order_query_fallback_client(self):
        """Return a KrakenClient using the BOT profile when the auto-created fleet/SPARE key lacks order-query permission."""
        if self._cli is not None and self._cli is not getattr(self, "_auto_cli", None):
            return None
        fb = getattr(self, "_bot_fallback_cli", None)
        if fb is not None:
            return fb
        with self._ensure_client_lock():
            fb = getattr(self, "_bot_fallback_cli", None)
            if fb is not None:
                return fb
            try:
                values = env_values_map(_KRAKEN_DIR, ("KRAKEN_API_KEY_BOT", "KRAKEN_API_SECRET_BOT"))
                creds = kraken_credentials("bot", values=values)
                primary_key = getattr(self._cli, "api_key", None)
                if creds.key and creds.secret and creds.key != primary_key:
                    fb = self.build_client(creds.key, creds.secret)
                    self._bot_fallback_cli = fb
                    return fb
            except Exception:  # noqa: BLE001
                pass
            return None

    def _query_with_bot_fallback(self, fn, err_prefix: Optional[str] = None):
        """Execute ``fn(cli)`` on primary client, falling back to BOT client on permission denied or transient rate-limit/nonce contention."""
        cli = self._client()
        try:
            return fn(cli)
        except Exception as exc:  # noqa: BLE001
            err_l = str(exc).lower()
            can_fallback = any(tok in err_l for tok in _KRAKEN_FALLBACK_ERR_TOKENS)
            fb_cli = self._order_query_fallback_client() if can_fallback else None
            if fb_cli is not None:
                try:
                    return fn(fb_cli)
                except Exception as fb_exc:  # noqa: BLE001
                    if err_prefix:
                        raise ProviderError(f"{err_prefix}: {fb_exc}") from fb_exc
                    raise
            if err_prefix:
                raise ProviderError(f"{err_prefix}: {exc}") from exc
            raise

    # -- Public market data without keys. --------------------------------------
    def _ssot_symbol_candidates(self, symbol: str) -> tuple[str, ...]:
        base_cands = super()._ssot_symbol_candidates(symbol)
        if not base_cands:
            return ()
        raw_u = symbol.strip().upper()
        parts = split_symbol_assets(raw_u)
        kr_lookup = resolve_kraken_lookup_symbol(raw_u) if (parts is not None and parts[1] == "USD") else ""
        return tuple(dict.fromkeys((*base_cands, kr_lookup))) if kr_lookup else base_cands

    @staticmethod
    def extract_orderbook_sides(raw_data: dict) -> Optional[dict]:
        if isinstance(raw_data.get("result"), dict):
            krk_book = next(
                (v for v in raw_data["result"].values() if isinstance(v, dict) and "bids" in v),
                None,
            )
            if isinstance(krk_book, dict):
                return krk_book
        return None

    _unlisted_xstock_until: dict[str, float] = {}
    _unlisted_xstock_lock = threading.Lock()

    def _fetch_current_price(self, symbol: str) -> Optional[float]:
        eff_sym, is_tok = resolve_kraken_tokenized_pair(symbol)
        now_m = time.monotonic()
        if is_tok:
            with self._unlisted_xstock_lock:
                unlisted_until = self._unlisted_xstock_until.get(eff_sym, 0.0)
            if now_m < unlisted_until:
                return None
        try:
            return self._client().last_price(eff_sym if is_tok else symbol)
        except Exception as e:  # noqa: BLE001
            err_s = str(e)
            if is_tok and ("Invalid arguments" in err_s or "Unknown asset pair" in err_s):
                # BY DESIGN: Pre-IPO watchlisted xStocks (e.g. ANTxUSD before listing) back off quietly for 60s.
                with self._unlisted_xstock_lock:
                    self._unlisted_xstock_until[eff_sym] = now_m + 60.0
                return None
            if should_raise_live_price_errors():
                raise
            return self._log_provider_balance_error("Kraken", "price", symbol, e)

    def min_order_qty(self, symbol: str) -> float:
        """Return public pair minimum volume, caching only a positive result.

        Do not cache zero from a failed lookup, because that would permanently
        disable minimum-volume protection and cause repeated dust rejections.
        """
        if (norm_sym := clean_upper_scalar(symbol)) is None:
            return 0.0
        cached = self._minqty.get(norm_sym) or self._minqty.get(symbol)
        if cached:  # Only positive values are cached; zero or absent retries.
            return cached
        mn = 0.0
        try:
            lookup_sym, is_tok = resolve_kraken_tokenized_pair(symbol)
            info = self._client().pair_info(lookup_sym if is_tok else norm_sym) or {}
            mn = safe_pos_float(info.get("ordermin", 0), default=0.0)
        except Exception as e:  # noqa: BLE001
            print(f"[Kraken] ordermin {symbol}: {e}")
        if mn > 0:
            self._minqty[norm_sym] = mn   # Cache only a successful lookup.
        return mn

    def _fetch_price_history(self, symbol: str, lookback_h: float) -> Optional[List]:
        """Fetch ascending public OHLC closes from Kraken as timestamp/price mappings."""
        if (sym_clean := clean_scalar_str(symbol)) is None or (
            lookback_f := safe_pos_float(lookback_h, default=None)
        ) is None:
            return None
        try:
            cli = self._client()
            # Choose a valid Kraken OHLC minute interval that fits roughly 720 points or fewer.
            valid_intervals = (1, 5, 15, 30, 60, 240, 1440, 10080, 21600)
            ratio = min(lookback_f / 12.0, valid_intervals[-1] * 1.0)
            raw_interval = max(1, math.ceil(ratio))
            interval = next((v for v in valid_intervals if v >= raw_interval), valid_intervals[-1])
            eff_sym, is_tok = resolve_kraken_tokenized_pair(sym_clean)
            ohlc_params: dict[str, object] = {
                "pair": eff_sym,
                "interval": interval,
                **({"asset_class": "tokenized_asset"} if is_tok else {}),
            }
            res = cli._public("OHLC", ohlc_params)
            rows = extract_kraken_ohlc_rows(res, drop_incomplete=False)
            if not rows:
                return None
            now_s = time.time()
            cutoff_s = 0.0 if lookback_f >= now_s / 3600.0 else now_s - lookback_f * 3600.0
            out = build_price_history_points(
                rows,
                lambda r: r[0] if isinstance(r, (list, tuple)) and len(r) >= 5 else None,
                lambda r: r[4] if isinstance(r, (list, tuple)) and len(r) >= 5 else None,
                cutoff_s=cutoff_s,
                ts_in_seconds=True,
            )
            return out or None
        except Exception as e:  # noqa: BLE001
            return self._log_provider_balance_error("Kraken", "history", symbol, e)

    # -- Credentialed account access. -----------------------------------------
    _KRAKEN_USD_ASSETS: frozenset[str] = frozenset({"USD", "ZUSD", "XUSD"})
    _KRAKEN_USD_BALANCE_KEYS: tuple[str, ...] = ("USD", "ZUSD", "XUSD", "USD.F", "ZUSD.F")
    _USD_EQUIVALENT_BUCKETS = (
        ("USD", _KRAKEN_USD_BALANCE_KEYS),
        ("USDC", ("USDC", "USDC.F", "USDC.S")),
        ("USDG", ("USDG", "USDG.F", "USDG.S")),
        ("USDT", ("USDT", "ZUSDT", "USDT.F", "USDT.S")),
    )

    @staticmethod
    def _parse_balance_free_and_hold(raw_val: object) -> tuple[Optional[float], Optional[float]]:
        if isinstance(raw_val, dict):
            total = safe_nonneg_float(raw_val.get("balance"), default=None)
            hold = safe_nonneg_float(raw_val.get("hold_trade", 0.0), default=None)
            if total is None or hold is None:
                return None, None
            return max(0.0, total - hold), hold
        return safe_nonneg_float(raw_val, default=None), None

    @staticmethod
    def _lookup_balance_candidates_with_hold(
        bal: dict, candidates: tuple[str, ...] | List[str]
    ) -> tuple[bool, Optional[float], Optional[float]]:
        matched_keys: list[str] = []
        seen_raw: set[str] = set()
        for key in candidates:
            if key in bal and key not in seen_raw:
                seen_raw.add(key)
                matched_keys.append(key)
        if candidates:
            bal_cf: dict[str, list[str]] = {}
            for raw_k in bal:
                if isinstance(raw_k, str):
                    bal_cf.setdefault(raw_k.casefold(), []).append(raw_k)
            for key in candidates:
                for raw_k in bal_cf.get(key.casefold(), ()):
                    if raw_k not in seen_raw:
                        seen_raw.add(raw_k)
                        matched_keys.append(raw_k)
        if not matched_keys:
            return False, 0.0, None
        total_free = 0.0
        total_hold = 0.0
        all_holds_known = True
        for raw_k in matched_keys:
            free_v, hold_v = KrakenProvider._parse_balance_free_and_hold(bal[raw_k])
            if free_v is None:
                return True, None, None
            total_free += free_v
            if hold_v is None:
                all_holds_known = False
            else:
                total_hold += hold_v
        return True, total_free, (total_hold if all_holds_known else None)

    @staticmethod
    def _lookup_balance_candidates(bal: dict, candidates: tuple[str, ...] | List[str]) -> tuple[bool, Optional[float]]:
        found, free_v, _ = KrakenProvider._lookup_balance_candidates_with_hold(bal, candidates)
        return found, free_v

    @staticmethod
    def _available_balances_from_client(cli) -> dict:
        """Read extended balances (BalanceEx, subtracting hold_trade) when supported, falling back to Balance."""
        bal_fn = getattr(cli, "balance", None)
        use_ex = (
            "balance_ex" in getattr(cli, "__dict__", {})
            or (
                "balance_ex" in type(cli).__dict__
                and getattr(bal_fn, "_is_default_kraken_balance", None) is True
            )
        )
        if use_ex:
            try:
                bx = cli.balance_ex()
                if isinstance(bx, dict) and bx:
                    return bx
            except Exception as exc:  # noqa: BLE001
                err_l = str(exc).lower()
                if any(tok in err_l for tok in _KRAKEN_FALLBACK_ERR_TOKENS):
                    raise
        res = (
            cli.balance()
            if callable(bal_fn)
            else (cli._private("BalanceEx") if callable(getattr(cli, "_private", None)) else {})
        )
        return res if isinstance(res, dict) else {}

    def usd_cash_breakdown(self) -> dict[str, float]:
        """Return non-zero Kraken free USD and 1:1 USD-stablecoin balances (USD/ZUSD, USDC, USDG, USDT)."""
        try:
            bal = self._query_with_bot_fallback(self._available_balances_from_client) or {}
            if not isinstance(bal, dict):
                return {}
            out: dict[str, float] = {}
            for label, keys in self._USD_EQUIVALENT_BUCKETS:
                found, val = self._lookup_balance_candidates(bal, keys)
                if found and val is not None and val > 0.0:
                    out[label] = round(val, 2)
            return out
        except Exception:  # noqa: BLE001
            return {}

    def free_and_locked_balance(self, asset: str) -> Optional[tuple[float, Optional[float]]]:
        """Return atomic ``(free, hold_trade)`` from Kraken ``BalanceEx`` (or ``(free, None)`` on ``Balance`` fallback)."""
        if (asset_u := clean_upper_scalar(asset)) is None:
            return None
        try:
            bal = self._query_with_bot_fallback(self._available_balances_from_client) or {}
            if not isinstance(bal, dict):
                return None
            has_ex_payload = any(isinstance(v, dict) for v in bal.values())
            if asset_u in self._KRAKEN_USD_ASSETS:
                total_usd = 0.0
                total_hold = 0.0
                all_holds_known = has_ex_payload
                for _label, keys in self._USD_EQUIVALENT_BUCKETS:
                    found, val, hold_v = self._lookup_balance_candidates_with_hold(bal, keys)
                    if found:
                        if val is None:
                            return None
                        total_usd += val
                        if hold_v is None:
                            all_holds_known = False
                        else:
                            total_hold += hold_v
                return total_usd, (total_hold if all_holds_known else None)
            candidates = _kraken_balance_asset_candidates(asset)
            found, val, hold_v = self._lookup_balance_candidates_with_hold(bal, candidates)
            if not found:
                return 0.0, (0.0 if has_ex_payload else None)
            return (val, hold_v) if val is not None else None
        except Exception as e:  # noqa: BLE001
            return self._log_provider_balance_error("Kraken", "balance", asset, e)

    def free_balance(self, asset: str) -> Optional[float]:
        pair = self.free_and_locked_balance(asset)
        return pair[0] if pair is not None else None

    def all_free_and_locked_balances(
        self, assets: Optional[Sequence[str]] = None
    ) -> Optional[dict[str, tuple[float, Optional[float]]]]:
        """Fetch all requested and held Kraken ``(free, hold_trade)`` balances in one ``BalanceEx`` call."""
        try:
            bal = self._query_with_bot_fallback(self._available_balances_from_client)
            if not isinstance(bal, dict) or not bal:
                return None
            has_ex_payload = any(isinstance(v, dict) for v in bal.values())
            out: dict[str, tuple[float, Optional[float]]] = {}
            total_usd = 0.0
            total_hold = 0.0
            all_holds_known = has_ex_payload
            any_usd = False
            for _label, keys in self._USD_EQUIVALENT_BUCKETS:
                found, val, hold_v = self._lookup_balance_candidates_with_hold(bal, keys)
                if found:
                    if val is None:
                        return None
                    any_usd = True
                    total_usd += val
                    if hold_v is None:
                        all_holds_known = False
                    else:
                        total_hold += hold_v
            if any_usd or any((clean_upper_scalar(a) or "") in self._KRAKEN_USD_ASSETS for a in (assets or ())):
                out["USD"] = (total_usd, total_hold if all_holds_known else None)
            usd_bucket_keys = {k.upper() for _, keys in self._USD_EQUIVALENT_BUCKETS for k in keys}
            seen_raw_u: set[str] = set(usd_bucket_keys)
            for req_a in (assets or ()):
                req_s = clean_scalar_str(req_a)
                if not req_s:
                    continue
                req_u = req_s.upper()
                if req_u in self._KRAKEN_USD_ASSETS:
                    continue
                req_key = canonical_balance_asset_key(req_s, venue="kraken") or req_s
                candidates = _kraken_balance_asset_candidates(req_key)
                found, val, hold_v = self._lookup_balance_candidates_with_hold(bal, candidates)
                if found:
                    if val is None:
                        return None
                    out[req_key] = (val, hold_v)
                    cand_cf = {c.casefold() for c in candidates}
                    seen_raw_u.update(
                        k.upper() for k in bal if isinstance(k, str) and k.casefold() in cand_cf
                    )
                else:
                    out[req_key] = (0.0, 0.0 if has_ex_payload else None)
            seen_u = {k.upper() for k in out}
            for raw_k, raw_v in bal.items():
                if not isinstance(raw_k, str) or raw_k.upper() in seen_raw_u:
                    continue
                canon_k = (
                    canonical_balance_asset_key(raw_k, venue="kraken")
                    if is_readonly_xstock_symbol(raw_k)
                    else (canonical_base_asset(raw_k) or raw_k.strip())
                )
                if not canon_k or canon_k.upper() in seen_u:
                    continue
                candidates = _kraken_balance_asset_candidates(canon_k)
                if raw_k not in candidates:
                    candidates = (*candidates, raw_k)
                found, val, hold_v = self._lookup_balance_candidates_with_hold(bal, candidates)
                if found and val is None:
                    return None
                if found and val is not None and (val > 0.0 or (hold_v is not None and hold_v > 0.0)):
                    out[canon_k] = (val, hold_v)
                    seen_u.add(canon_k.upper())
                    cand_cf = {c.casefold() for c in candidates}
                    seen_raw_u.update(
                        k.upper() for k in bal if isinstance(k, str) and k.casefold() in cand_cf
                    )
            return out
        except Exception as e:  # noqa: BLE001
            self._log_provider_balance_error("Kraken", "all_balances", "*", e)
            return None

    def open_orders_by_symbol(self, symbols: Sequence[str]) -> dict[str, List[dict]]:
        """Fetch all Kraken open orders in ONE private API call and bucket by requested ``symbols``."""
        sym_list = [s for s in (symbols or ()) if clean_scalar_str(s)]
        if not sym_list:
            return {}
        label = ",".join(sym_list[:3]) + ("..." if len(sym_list) > 3 else "")
        raw_orders = self._query_with_bot_fallback(lambda cli: cli.open_orders(), f"open_orders({label})")
        if not isinstance(raw_orders, dict):
            raise ProviderError(f"open_orders({label}): invalid Kraken payload")

        buckets: dict[str, List[dict]] = {s: [] for s in sym_list}
        for order_id, raw in raw_orders.items():
            clean_oid = require_clean_order_id(order_id, f"open_orders({label}) {order_id}", str_only=True)
            if not isinstance(raw, dict):
                raise ProviderError(f"open_orders({label}): order {order_id} is invalid")
            description = raw.get("descr") or {}
            if not isinstance(description, dict):
                raise ProviderError(f"open_orders({label}): invalid description for order {order_id}")
            pair = clean_scalar_str(description.get("pair")) or clean_scalar_str(raw.get("pair")) or ""
            if not pair:
                raise ProviderError(f"open_orders({label}): order {order_id} without a pair")
            matched_syms = [s for s in sym_list if kraken_pair_matches(s, pair)]
            if not matched_syms:
                continue
            side = normalize_side(description.get("type") or raw.get("type"))
            if side not in {"BUY", "SELL"}:
                raise ProviderError(f"open_orders({matched_syms[0]}): an invalid side for {order_id}")
            raw_px = description.get("price") if description.get("price") is not None else raw.get("price", 0.0)
            price = safe_nonneg_float(raw_px, default=None)
            original_qty = safe_pos_float(raw.get("vol"), default=None)
            executed_qty = safe_nonneg_float(raw.get("vol_exec") if raw.get("vol_exec") is not None else 0.0, default=None)
            if price is None or original_qty is None or executed_qty is None or executed_qty > original_qty:
                raise ProviderError(f"open_orders({matched_syms[0]}): invalid quantities/price for {order_id}")
            entry = build_open_order_entry(
                raw, order_id=clean_oid, side=side, price=price,
                orig_qty=original_qty, executed_qty=executed_qty, default_status="OPEN",
            )
            for s in matched_syms:
                buckets[s].append(dict(entry))
        return buckets

    def open_orders(self, symbol: str) -> List[dict]:
        """Return a strict Binance-shaped snapshot of active Kraken orders."""
        return self.open_orders_by_symbol([symbol]).get(symbol, [])

    _REMOTE_TRADES_CLIENT_ATTR = "_private"
    _VALIDATE_REMOTE_TRADES_SYMBOL = False

    def _remote_trade_rows_for_symbol(
        self, symbol: str, sym_u: str, start_ms: float, *, client=None
    ) -> Any:
        if client is not None and callable(getattr(client, "_private", None)):
            now_s = time.time()
            start_sec = (
                normalize_epoch_sec(start_ms, default=None)
                if start_ms > 0.0
                else None
            ) or (now_s - 14 * 86400.0)
            req_pair = canonical_display_symbol(symbol, venue="kraken") or clean_scalar_str(symbol) or sym_u
            by_sym = self.fetch_ledger_fills_by_symbol(
                client,
                pairs=[req_pair],
                lookback_sec=max(60.0, now_s - start_sec),
            )
            return casefold_get(by_sym, req_pair)
        self.validate_symbol(symbol)
        return self._invoke_fills_from_api(symbol, publish_cache=False)

    def _fills_from_api(self, symbol: str):
        """Fall back to direct TradesHistory, matching pre-cachemanager behavior."""
        if clean_scalar_str(symbol) is None:
            return []
        res = self._query_with_bot_fallback(lambda cli: cli._private("TradesHistory"))
        if not isinstance(res, dict) or "trades" not in res:
            raise ProviderError(f"TradesHistory({symbol}): trades history payload missing or invalid")
        trades = res.get("trades")
        if not isinstance(trades, dict):
            raise ProviderError(f"TradesHistory({symbol}): trades mapping in payload is invalid")
        return [
            _normalize_kraken_fill(tr)
            for tr in trades.values()
            if isinstance(tr, dict)
            and (tr_pair := clean_upper_scalar(tr.get("pair")))
            and kraken_pair_matches(symbol, tr_pair)
        ]

    def _prepare_kraken_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        price: Optional[float],
        *,
        is_market: bool,
        caller: str,
    ) -> tuple[str, str, float, Optional[float], str]:
        s_norm = normalize_side(side)
        if s_norm not in {"BUY", "SELL"}:
            raise SubmissionRefused(f"{caller} {symbol}: invalid side={side!r}")
        s = s_norm.lower()
        ordertype = "market" if is_market else "limit"
        submit_price = None
        if not is_market:
            submit_price = safe_pos_float(price, default=None)
            if submit_price is None:
                raise SubmissionRefused(f"{caller} {symbol} {s}: invalid/non-positive price={price!r}")
        rounded_qty = self._round_required_qty(symbol, qty, f"{caller} {s}")
        return s_norm, s, rounded_qty, submit_price, ordertype

    def _execute_kraken_live_order(
        self,
        symbol: str,
        s_norm: str,
        s: str,
        qty: float,
        submit_price: Optional[float],
        raw_price: Optional[float],
        *,
        ordertype: str,
        cl_ord_id: Optional[str] = None,
        include_none_cl_ord_id: bool = False,
        post_only: bool = True,
    ):
        if s_norm == "BUY" and resolve_kraken_tokenized_pair(symbol)[1]:
            raise SubmissionRefused(
                f"{symbol}: Kraken EU tokenized xStock pairs are sell-only via Spot API (use T212 for equity BUY)"
            )
        self.require_account_cache_fresh_for_submit(symbol, s_norm)
        if s_norm == "BUY" and split_kraken_pair(symbol)[1] == "USD":
            try:
                cli = self._client()
                bal = self._query_with_bot_fallback(self._available_balances_from_client) or {}
                if isinstance(bal, dict):
                    _, zusd = self._lookup_balance_candidates(bal, self._KRAKEN_USD_BALANCE_KEYS)
                    zusd_f = zusd or 0.0
                    eff_px = (
                        first_pos_float(submit_price, raw_price)
                        or safe_pos_float(self.get_current_price(symbol), default=0.0)
                        or 0.0
                    )
                    if eff_px > 0.0:
                        req_usd = qty * eff_px * 1.005
                        remaining = req_usd - zusd_f
                        if remaining > 0.01:
                            for label, keys in self._USD_EQUIVALENT_BUCKETS:
                                if label == "USD" or remaining <= 0.01:
                                    continue
                                _, stable_bal = self._lookup_balance_candidates(bal, keys)
                                stable_f = stable_bal or 0.0
                                if stable_f < 5.0:
                                    continue
                                shortfall = min(stable_f, max(5.0, round(remaining * 1.002, 2)))
                                conv_pair = ensure_quote_suffix(label, "USD")
                                print(
                                    f"[Kraken][LIVE] auto-converting {shortfall:.2f} {label} -> USD via {conv_pair} book "
                                    f"(ZUSD={zusd_f:.2f}, required~={req_usd:.2f}) for BUY {symbol}"
                                )
                                try:
                                    cli.add_order(conv_pair, "sell", shortfall, None, ordertype="market", validate=False)
                                    zusd_f += shortfall
                                    remaining = req_usd - zusd_f
                                except Exception as bucket_exc:  # noqa: BLE001
                                    print(
                                        f"[Kraken] {label}->USD funding conversion ({conv_pair}) before {symbol} BUY failed: {bucket_exc}"
                                    )
                                    continue
            except Exception as e:  # noqa: BLE001
                print(f"[Kraken] stablecoin->USD funding conversion before {symbol} BUY failed: {e}")
        cli = self._client()
        post_only_flag = ordertype == "limit" and _parse_bool_flag(post_only, True)
        order_kwargs: dict[str, Any] = {"ordertype": ordertype, "validate": False}
        if cl_ord_id is not None or include_none_cl_ord_id:
            order_kwargs["cl_ord_id"] = cl_ord_id
        if ordertype == "limit" and not post_only_flag:
            try:
                if "post_only" in inspect.signature(cli.add_order).parameters:
                    order_kwargs["post_only"] = False
            except Exception:  # noqa: BLE001
                pass
        try:
            return cli.add_order(symbol, s, qty, submit_price, **order_kwargs)
        except Exception as exc:
            if post_only_flag and submit_price is not None and self._is_post_only_cross_refusal(exc):
                retry_px = self.step_post_only_maker_price(symbol, s_norm, submit_price)
                if retry_px > 0.0 and retry_px != submit_price:
                    print(
                        f"[Kraken] Post-only limit order crossed book ({exc}); "
                        f"stepping {s_norm} {symbol} price {submit_price} -> {retry_px}"
                    )
                    return cli.add_order(symbol, s, qty, retry_px, **order_kwargs)
            raise

    # -- Placement remains dry until KRAKEN_LIVE_ORDERS=true. ------------------
    def place_order(self, symbol: str, side: str, price: float, qty: float,
                    force: bool = False, **kwargs):
        live = self.execution_enabled()
        market = resolve_market_flag(force=force, **kwargs)
        post_only = not market and _parse_bool_flag(kwargs.get("post_only"), True)
        if normalize_side(side) not in {"BUY", "SELL"}:
            print(f"[Kraken] place_order {symbol}: refused invalid side={side!r}")
            return None
        try:
            s_norm, s, qty, submit_price, ordertype = self._prepare_kraken_order(
                symbol, side, qty, price, is_market=market, caller="place_order"
            )
            client_order_id = kwargs.get("client_order_id")
            cl_ord_id = self.derive_client_order_id(client_order_id) if client_order_id is not None else None
        except SubmissionRefused:
            raise
        except ProviderError as exc:
            raise SubmissionRefused(f"place_order {symbol}: {exc}") from exc
        if not live:
            print(f"[Kraken][DRY] would place {side} {symbol} qty={qty} @ {price} "
                  f"(real orders are disabled; set KRAKEN_LIVE_ORDERS=true)")
            try:  # Server-side validation without placement.
                return self._client().add_order(
                    symbol, s, qty, submit_price, ordertype=ordertype, validate=True,
                    cl_ord_id=cl_ord_id)
            except Exception as e:  # noqa: BLE001
                return self._log_provider_balance_error("Kraken][DRY", "validate", symbol, e)
        try:
            print(f"[Kraken][LIVE] {side} {symbol} qty={qty} @ {price}")
            res = self._execute_kraken_live_order(
                symbol,
                s_norm,
                s,
                qty,
                submit_price,
                price,
                ordertype=ordertype,
                cl_ord_id=cl_ord_id,
                include_none_cl_ord_id=True,
                post_only=post_only,
            )
            if res and not post_only:
                self._invalidate_fills_cache(symbol)
            return res
        except SubmissionRefused:
            raise
        except ValueError as e:
            print(f"[Kraken] place_order {symbol}: local validation refused: {e}")
            raise SubmissionRefused(f"place_order {symbol} {s}: {e}") from e
        except Exception as e:  # noqa: BLE001
            print(f"[Kraken] place_order {symbol}: {e}")
            if self._is_definitive_refusal(e):
                raise SubmissionRefused(f"place_order {symbol} {s}: {e}") from e
            return None

    # -- StrategyExecutor contract delegated to kraken_client. -----------------
    # Unlike place_order, this raw method returns an order id and raises typed
    # errors so strategy reconciliation can distinguish a disabled live gate from
    # a venue failure. The provider gate remains authoritative for every caller.
    def submit_order(self, symbol: str, side: str, qty: float,
                     price: Optional[float] = None, *, market: bool = False,
                     kind: Optional[str] = None,
                     client_order_id: Optional[str] = None,
                     post_only: bool = True) -> str:
        is_market = _parse_bool_flag(market, False) or price is None
        post_only_flag = not is_market and _parse_bool_flag(post_only, True)
        s_norm, s, qty, px_f, ordertype = self._prepare_kraken_order(
            symbol, side, qty, price, is_market=is_market, caller="submit_order"
        )
        try:
            cl_ord_id = (
                self.derive_client_order_id(client_order_id)
                if client_order_id is not None else None
            )
            # This is the final authoritative gate for every raw executor path,
            # including SpotDCA and trailing stop. Recheck next to the API call so
            # a switch change after orchestration cannot create a live order.
            self._require_execution_enabled(
                "KRAKEN_LIVE_ORDERS is not true; real execution is disabled"
            )
            res = self._execute_kraken_live_order(
                symbol,
                s_norm,
                s,
                qty,
                px_f,
                price,
                ordertype=ordertype,
                cl_ord_id=cl_ord_id,
                include_none_cl_ord_id=False,
                post_only=post_only_flag,
            ) or {}
        except SubmissionRefused:
            raise
        except ValueError as e:
            print(f"[Kraken] place_order {symbol}: local validation refused: {e}")
            raise SubmissionRefused(f"place_order {symbol} {s}: {e}") from e
        except Exception as e:  # noqa: BLE001 -- Normalize venue errors.
            if self._is_definitive_refusal(e):
                raise SubmissionRefused(f"submit_order {symbol} {s}: {e}") from e
            raise ProviderError(f"submit_order {symbol} {s}: {e}") from e
        return self._require_submitted_order_id(
            symbol,
            extract_order_id(res),
            f"submit_order {symbol}: a response without a txid ({res})",
            invalidate_fills_cache=not post_only_flag,
        )

    def preflight_order(self, symbol: str, side: str, qty: float,
                        price: Optional[float] = None, *, market: bool = False,
                        kind: Optional[str] = None) -> None:
        """Reject an impossible SELL or forbidden tokenized xStock BUY before creating a durable submit intent."""
        s_norm = normalize_side(side)
        if s_norm == "BUY" and resolve_kraken_tokenized_pair(symbol)[1]:
            raise SubmissionRefused(
                f"preflight_order {symbol}: Kraken EU tokenized xStock pairs are sell-only via Spot API"
            )
        if s_norm != "SELL" or qty is None:
            return
        requested = safe_pos_float(qty, default=None)
        if requested is None:
            raise SubmissionRefused(f"preflight_order {symbol}: an invalid SELL quantity")
        precision = self.pair_precision(symbol)
        base_asset = precision.base_asset if precision else ""
        if not base_asset:
            raise SubmissionRefused(f"preflight_order {symbol}: base asset is unavailable")
        avail_f = safe_nonneg_float(self.free_balance(base_asset), default=None)
        if avail_f is None:
            raise SubmissionRefused(f"preflight_order {symbol}: {base_asset} balance is unavailable")
        decimals = exact_nonneg_int(getattr(precision, "volume_decimals", None), default=8)
        tolerance = 0.5 * (10.0 ** -min(decimals, 18))
        if requested > avail_f + tolerance:
            raise SubmissionRefused(
                f"preflight_order {symbol}: insufficient funds SELL "
                f"qty={requested} available={avail_f} {base_asset}"
            )

    def order_status(self, symbol: str, order_id: str) -> OrderStatus:
        clean_id = require_clean_order_id(order_id, f"order_status {order_id}", str_only=True)
        res = self._query_with_bot_fallback(
            lambda cli: cli.query_orders(clean_id) or {}, f"order_status {order_id}"
        )
        if not isinstance(res, dict):
            raise ProviderError(f"order_status {order_id}: invalid Kraken response")
        info = casefold_get(res, clean_id) or casefold_get(res, order_id)
        if not isinstance(info, dict):
            fb_cli = self._order_query_fallback_client()
            if fb_cli is not None:
                try:
                    fb_res = fb_cli.query_orders(clean_id) or {}
                    if isinstance(fb_res, dict):
                        info = casefold_get(fb_res, clean_id) or casefold_get(fb_res, order_id)
                except Exception:  # noqa: BLE001
                    pass
        if not isinstance(info, dict):
            raise ProviderError(f"order_status: the order {order_id} was not found")
        raw_status = clean_scalar_str(info.get("status")) or ""
        try:
            classified = classify_venue_order_status(
                info.get("status"),
                status_map=_KRAKEN_ORDER_STATUS_MAP,
                preserve_raw_venue_status=True,
            )
        except ValueError as exc:
            raise ProviderError(
                f"order_status {order_id}: unknown Kraken status {raw_status!r}"
            ) from exc
        norm_status = classified.local_status
        filled_qty = parse_nonneg_order_field(info.get("vol_exec"))
        cost = parse_nonneg_order_field(info.get("cost"))
        fee = parse_nonneg_order_field(info.get("fee"))
        orig_qty = parse_nonneg_order_field(info.get("vol"))
        if None in (filled_qty, cost, fee, orig_qty):
            raise ProviderError(f"order_status {order_id}: invalid fill values")
        self._invalidate_fills_cache_on_terminal_order(symbol, clean_id, norm_status, filled_qty)
        return OrderStatus(
            status=norm_status,
            filled_qty=filled_qty,
            cost=cost,
            fee=fee,
            venue_status=raw_status,
            orig_qty=orig_qty,
        )

    def order_by_client_id(self, symbol: str, client_order_id: str):
        """Recover an open or recently terminal Kraken order by ``cl_ord_id``."""
        wanted = self.derive_client_order_id(client_order_id)
        groups = self._query_with_bot_fallback(
            lambda cli: (cli.open_orders(), cli.closed_orders()),
            f"order_by_client_id({symbol},{client_order_id})",
        )
        for orders in groups:
            if not isinstance(orders, dict):
                continue
            for order_id, raw in orders.items():
                if not isinstance(raw, dict):
                    continue
                if (clean_order_id(raw.get("cl_ord_id")) or "").lower() != wanted:
                    continue
                descr = raw.get("descr")
                if not isinstance(descr, dict):
                    descr = {}
                pair = clean_scalar_str(descr.get("pair")) or clean_scalar_str(raw.get("pair")) or ""
                if pair and not kraken_pair_matches(symbol, pair):
                    continue
                clean_oid = require_clean_order_id(order_id, f"order_by_client_id({symbol}) {order_id}", str_only=True)
                return {"orderId": clean_oid, "status": raw.get("status")}
        return None

    def cancel_order(self, symbol: str, order_id: str) -> Optional[dict]:
        """Cancel by id, treating an already closed or missing order as success."""
        clean_id = require_clean_order_id(order_id, f"cancel_order {order_id}", str_only=True)
        try:
            result = self._query_with_bot_fallback(lambda cli: cli.cancel_order(clean_id)) or {}
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if "unknown order" in msg or "already" in msg:
                self._invalidate_fills_cache(symbol)
                return {"remainingQty": 0.0}  # Idempotent: already terminal, so this cancel freed 0 qty.
            raise ProviderError(f"cancel_order {order_id}: {e}") from e
        if not isinstance(result, dict) or "count" not in result:
            raise ProviderError(
                f"cancel_order {order_id}: missing count in Kraken response ({result})"
            )
        if exact_pos_int(result.get("count"), default=None) is None:
            raise ProviderError(
                f"cancel_order {order_id}: Kraken did not confirm the cancellation ({result})"
            )
        self._invalidate_fills_cache(symbol)
        return None

    def replace_order(self, symbol: str, order_id: str, side: str, price: float, qty: float, **kwargs):
        """Atomically amend a resting Kraken limit order's price in place via AmendOrder.

        Price-only AmendOrder is permitted only when the guard-approved ``qty`` matches
        the resting order's remaining volume; otherwise refuses with ``replace_not_attempted``
        so callers fall back to cancel + place with the approved quantity.
        """
        if not self.execution_enabled() or resolve_market_flag(**kwargs):
            raise SubmissionRefused("replace_not_attempted")
        clean_txid = clean_order_id(order_id)
        s_norm = normalize_side(side)
        px_f = safe_pos_float(price, default=None)
        qty_f = safe_pos_float(qty, default=None)
        if not clean_txid or s_norm not in {"BUY", "SELL"} or px_f is None or qty_f is None:
            raise SubmissionRefused("replace_not_attempted")
        remaining_qty = safe_pos_float(
            kwargs.get("replaces_qty") if kwargs.get("replaces_qty") is not None else kwargs.get("expected_qty"),
            default=None,
        )
        if remaining_qty is None:
            try:
                cur_st = self.order_status(symbol, clean_txid)
            except Exception as exc:  # noqa: BLE001
                print(f"[Kraken] replace_order {symbol} {clean_txid} status check failed: {exc}")
                raise SubmissionRefused("replace_not_attempted") from exc
            orig_q = safe_pos_float(getattr(cur_st, "orig_qty", None), default=None)
            filled_q = safe_nonneg_float(getattr(cur_st, "filled_qty", 0.0), default=0.0) or 0.0
            if orig_q is None:
                raise SubmissionRefused("replace_not_attempted")
            remaining_qty = max(0.0, orig_q - filled_q)
        if remaining_qty <= 0.0 or abs(qty_f - remaining_qty) > max(1e-8, 1e-6 * max(qty_f, remaining_qty)):
            raise SubmissionRefused("replace_not_attempted")
        post_only = _parse_bool_flag(kwargs.get("post_only"), True)
        try:
            try:
                res = self._client().amend_order(clean_txid, px_f, symbol, post_only=post_only)
            except Exception as primary_exc:  # noqa: BLE001
                fb_cli = (
                    self._order_query_fallback_client()
                    if "permission denied" in str(primary_exc).lower()
                    else None
                )
                if fb_cli is None:
                    raise
                res = fb_cli.amend_order(clean_txid, px_f, symbol, post_only=post_only)
        except Exception as exc:  # noqa: BLE001
            print(f"[Kraken] replace_order {symbol} {clean_txid}: {exc}")
            low = str(exc).lower()
            if any(
                tok in low
                for tok in (
                    "unknown order",
                    "not found",
                    "cannot amend",
                    "already",
                    "closed",
                    "canceled",
                    "cancelled",
                    "not open",
                    "permission denied",
                )
            ):
                raise SubmissionRefused("replace_not_attempted") from exc
            if self._is_definitive_refusal(exc):
                raise SubmissionRefused(f"kraken_replace_rejected:{exc}") from exc
            return None
        if not isinstance(res, dict) or not clean_order_id(res.get("amend_id")):
            raise SubmissionRefused("replace_not_attempted")
        if not post_only:
            self._invalidate_fills_cache(symbol)
        return {
            "orderId": clean_txid,
            "txid": [clean_txid],
            "amend_id": clean_order_id(res.get("amend_id")),
            "amended_in_place": True,
        }

    @staticmethod
    def _is_kraken_auth_error(exc: Exception) -> bool:
        low = str(exc).lower()
        return any(
            tok in low
            for tok in (
                "eapi:invalid key",
                "eapi:invalid signature",
                "eapi:key expired",
                "egeneral:permission denied",
                "http 401",
                "http 403",
            )
        )

    def check_execution_auth_health(
        self,
        *,
        warn_days: float = 14.0,
        critical_days: float = 3.0,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Verify configured Kraken API key profile(s) via one serialized lightweight private Balance probe."""
        del warn_days, critical_days, now_ts
        checked_profiles: List[str] = []
        if self._cli is not None:
            try:
                self._cli.balance()
                return self._auth_health_result("ok", checked_profiles=["injected"])
            except Exception as exc:  # noqa: BLE001
                if self._is_kraken_auth_error(exc):
                    return self._auth_health_result(
                        "auth_failed",
                        message=(
                            f"Kraken API authentication failed ({exc}). "
                            "Verify API key/secret validity, expiry, and permissions in Kraken Settings -> API and kraken/.env."
                        ),
                    )
                return self._auth_health_result(
                    "check_error", message=f"Kraken Balance auth probe failed transiently: {exc}"
                )

        values = env_values_map(
            _KRAKEN_DIR,
            (
                "KRAKEN_API_KEY", "KRAKEN_API_SECRET",
                "KRAKEN_API_KEY_SPARE", "KRAKEN_API_SECRET_SPARE",
                "KRAKEN_API_KEY_BOT", "KRAKEN_API_SECRET_BOT",
                "KRAKEN_API_KEY_TRANSFER", "KRAKEN_API_SECRET_TRANSFER",
            ),
        )
        roles_to_check: List[str] = ["fleet"]
        if (clean_scalar_str(values.get("KRAKEN_API_KEY_TRANSFER")) or "") or (
            clean_scalar_str(values.get("KRAKEN_API_SECRET_TRANSFER")) or ""
        ):
            roles_to_check.append("transfer")

        transient_errors: List[str] = []
        for role in roles_to_check:
            try:
                creds = kraken_credentials(role, values=values)
            except (CredentialConfigurationError, CredentialProfileMissingError) as exc:
                return self._auth_health_result(
                    "invalid_key",
                    profile=role,
                    message=(
                        f"Kraken '{role}' credentials are missing or incomplete ({exc}). "
                        "Verify Kraken API key/secret entries in kraken/.env."
                    ),
                )
            try:
                cli = self.build_client(creds.key, creds.secret)
                cli.balance()
                checked_profiles.append(creds.profile)
            except Exception as exc:  # noqa: BLE001
                if self._is_kraken_auth_error(exc):
                    return self._auth_health_result(
                        "auth_failed",
                        profile=creds.profile,
                        message=(
                            f"Kraken '{creds.profile}' API key rejected ({exc}). "
                            "Verify key expiry, permissions, and secrets in Kraken Settings -> API and kraken/.env."
                        ),
                    )
                transient_errors.append(f"{creds.profile}: {exc}")

        if transient_errors and not checked_profiles:
            return self._auth_health_result(
                "check_error",
                message=f"Kraken auth probe transient error: {'; '.join(transient_errors)}",
            )
        extra: dict[str, Any] = {"checked_profiles": checked_profiles}
        if transient_errors:
            extra["partial_check_errors"] = transient_errors
        return self._auth_health_result("ok", **extra)

    def pair_precision(self, symbol: str) -> Optional[PairPrecision]:
        try:
            info = self._client().pair_info(symbol)
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"pair_precision {symbol}: {e}") from e
        if not info:
            return None
        try:
            required = ("pair_decimals", "lot_decimals", "ordermin", "base")
            missing = [key for key in required if key not in info or info[key] in (None, "")]
            if missing:
                raise ProviderError(
                    f"pair_precision {symbol}: missing metadata {', '.join(missing)}"
                )
            p_dec = exact_nonneg_int(info["pair_decimals"], default=None)
            v_dec = exact_nonneg_int(info["lot_decimals"], default=None)
            ord_min = safe_pos_float(info["ordermin"], default=None)
            if p_dec is None or v_dec is None or ord_min is None:
                raise ValueError("invalid decimals or ordermin in pair_precision")
            base_str = clean_scalar_str(info["base"])
            if not base_str:
                raise ValueError("empty base asset in pair_precision")
            return PairPrecision(
                price_decimals=p_dec,
                volume_decimals=v_dec,
                order_min=ord_min,
                base_asset=base_str,
            )
        except (TypeError, ValueError, OverflowError) as e:
            raise ProviderError(f"pair_precision {symbol}: malformed pair_info ({e})") from e

    @classmethod
    def extract_cached_fee_and_limits(
        cls,
        provider: object,
        symbol: str,
        *,
        price: Optional[float] = None,
    ) -> dict:
        """Extract non-blocking cached fee tier, ordermin, costmin, step_size, and tick_size for ``symbol``."""
        _ = price
        if provider is None or (sym_u := clean_upper_scalar(symbol)) is None:
            return {}
        reg_sym, is_tok = resolve_kraken_tokenized_pair(symbol)
        kr_cands = list(
            dict.fromkeys(
                kc
                for kc in (
                    reg_sym,
                    symbol,
                    sym_u,
                    clean_symbol_key(sym_u),
                    resolve_kraken_lookup_symbol(sym_u) if "USD" in compatible_quote_suffixes(sym_u) else None,
                )
                if isinstance(kc, str) and kc
            )
        )
        out: dict = {}
        if is_tok:
            out["fee_tier"] = "XSTOCK_ZERO_FEE"
            out["maker_fee_bps"] = 0.0
            out["taker_fee_bps"] = 0.0
        minqty_map = getattr(provider, "_minqty", None)
        if isinstance(minqty_map, dict):
            mq = next((v for kc in kr_cands if (v := safe_pos_float(minqty_map.get(kc), default=None)) is not None), None)
            if mq is not None:
                out["min_qty"] = mq
        raw_cli = getattr(provider, "_cli", None)
        if raw_cli is None:
            cand_cli = getattr(provider, "_client", None)
            if cand_cli is not None and not inspect.ismethod(cand_cli) and not inspect.isfunction(cand_cli):
                raw_cli = cand_cli
        client = raw_cli
        p_meta = None
        if client is not None and callable(getattr(type(client), "cached_pair_info", None)):
            cand_meta = client.cached_pair_info(kr_cands)
            if isinstance(cand_meta, dict):
                p_meta = cand_meta
        if p_meta is None:
            cache_dict = getattr(client, "_CACHE", None)
            if not isinstance(cache_dict, dict):
                cache_dict = resolve_patched_attr(
                    "_CACHE", None, modules=("kraken_client", "kraken.kraken_client")
                )
            if isinstance(cache_dict, dict):
                p_meta = get_cached_pair_info(kr_cands, cache_dict)
        if isinstance(p_meta, dict):
            if not is_tok:
                for fee_key, out_key in (("fees_maker", "maker_fee_bps"), ("fees", "taker_fee_bps")):
                    tbl = p_meta.get(fee_key)
                    if isinstance(tbl, list) and tbl and isinstance(tbl[0], (list, tuple)) and len(tbl[0]) >= 2:
                        if (fv := safe_nonneg_float(tbl[0][1], default=None)) is not None:
                            out[out_key] = round(fv * 100.0, 2)
            if (ord_min := safe_pos_float(p_meta.get("ordermin"), default=None)) is not None:
                out["min_qty"] = ord_min
            if (cost_min := safe_pos_float(p_meta.get("costmin"), default=None)) is not None:
                out["min_notional"] = cost_min
            if (lot_dec := exact_nonneg_int(p_meta.get("lot_decimals"), default=None)) is not None and lot_dec <= 18:
                out["step_size"] = round(10.0 ** (-lot_dec), 8)
            if (pair_dec := exact_nonneg_int(p_meta.get("pair_decimals"), default=None)) is not None and pair_dec <= 18:
                out["tick_size"] = round(10.0 ** (-pair_dec), 8)
        return out

    @classmethod
    def public_server_time_spec(cls):
        return (
            "https://api.kraken.com/0/public/Time",
            lambda payload: (
                normalize_timestamp_ms(payload["result"].get("unixtime"), default=None)
                if isinstance(payload, dict) and isinstance(payload.get("result"), dict)
                else None
            ),
            1000,
        )

    @classmethod
    def public_orderbook_depth_urls(cls, symbol: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        reg_sym, is_tok = resolve_kraken_tokenized_pair(symbol)
        if is_tok:
            return (f"https://api.kraken.com/0/public/Depth?pair={reg_sym}&count=200&asset_class=tokenized_asset",), ()
        canon_sym = canonical_symbol_key(symbol)
        quote = "EUR" if symbol_quote_asset(canon_sym) == "EUR" else "USD"
        kraken_pair = resolve_kraken_lookup_symbol(canon_sym, quote=quote) or canon_sym
        return (f"https://api.kraken.com/0/public/Depth?pair={kraken_pair}&count=200",), ()

    @classmethod
    def public_spot_cvd_15m_request(
        cls, symbol: str, now_ts: float
    ) -> Optional[tuple[str, Optional[dict]]]:
        reg_sym, is_tok = resolve_kraken_tokenized_pair(symbol)
        since_ns = max(0, math.trunc(max(0.0, now_ts - 900.0) * 1_000_000_000))
        if is_tok:
            return (
                f"https://api.kraken.com/0/public/Trades?pair={reg_sym}&since={since_ns}&asset_class=tokenized_asset",
                None,
            )
        canon_sym = canonical_symbol_key(symbol)
        if symbol_quote_asset(canon_sym) == "EUR":
            return None
        kraken_pair = resolve_kraken_lookup_symbol(canon_sym, quote="USD") or canon_sym
        return (f"https://api.kraken.com/0/public/Trades?pair={kraken_pair}&since={since_ns}", None)

    @classmethod
    def extract_spot_flow_15m_usd(
        cls, raw_data: Any, *, since_ts: float = 0.0
    ) -> Optional[tuple[float, Optional[float]]]:
        if not isinstance(raw_data, dict) or raw_data.get("error"):
            return None
        res = raw_data.get("result")
        if not isinstance(res, dict):
            return None
        trades_key = next((k for k, v in res.items() if k != "last" and isinstance(v, list)), None)
        if trades_key is None:
            return None
        buy_usd = 0.0
        sell_usd = 0.0
        for tr in res[trades_key]:
            if not isinstance(tr, (list, tuple)) or len(tr) < 4:
                continue
            px = safe_pos_float(tr[0], default=None)
            qty = safe_pos_float(tr[1], default=None)
            t_sec = normalize_epoch_sec(tr[2], default=0.0) or 0.0
            if px is None or qty is None or (since_ts > 0.0 and 0.0 < t_sec < since_ts):
                continue
            side = str(tr[3] or "").strip().lower()
            if side == "b":
                buy_usd += px * qty
            elif side == "s":
                sell_usd += px * qty
        return round(buy_usd - sell_usd, 0), round(buy_usd + sell_usd, 0)

    def fetch_historical_ohlc_points(
        self,
        symbol: str,
        days: int,
        interval: str = "1h",
    ) -> list[tuple[float, float]]:
        reg_sym, is_tok = resolve_kraken_tokenized_pair(symbol)
        if is_tok:
            return series_to_historical_points(self.ohlc_series(reg_sym, 60))
        base_u = normalize_cache_base_asset(symbol)
        krk_sym = ensure_quote_suffix(base_u, "USD") if base_u else str(symbol or "").strip().upper()
        return series_to_historical_points(self.ohlc_series(krk_sym, 60))

    def ohlc_series(self, symbol: str, interval_min: int, *, min_bars: Optional[int] = None) -> ClosedPriceSeries:
        _ = min_bars
        interval_i = require_pos_ohlc_interval(symbol, interval_min)
        try:
            client = self._client()
            series_reader = getattr(client, "ohlc_closes_with_timestamps", None)
            if callable(series_reader):
                closes, timestamps = series_reader(symbol, interval_i)
                timestamps = tuple(timestamps) if timestamps is not None else ()
                observed_at = timestamps[-1] if timestamps else None
            else:
                reader = getattr(client, "ohlc_closes_with_timestamp", None)
                if callable(reader):
                    closes, observed_at = reader(symbol, interval_i)
                else:
                    closes = client.ohlc_closes(symbol, interval_i)
                    observed_at = None
                timestamps = ()
            vols_map = getattr(client, "_last_ohlc_volumes", None)
            hlo_map = getattr(client, "_last_ohlc_hlo", None)
            sym_strip = str(symbol).strip() if isinstance(symbol, str) else symbol
            vols = (
                vols_map.get((symbol, interval_i)) or vols_map.get((sym_strip, interval_i)) or ()
                if isinstance(vols_map, dict)
                else ()
            )
            hlo = (
                hlo_map.get((symbol, interval_i)) or hlo_map.get((sym_strip, interval_i)) or ((), (), ())
                if isinstance(hlo_map, dict)
                else ((), (), ())
            )
            highs, lows, opens = hlo if isinstance(hlo, tuple) and len(hlo) == 3 else ((), (), ())
            return ClosedPriceSeries(
                tuple(closes) if closes is not None else (),
                interval_i,
                observed_at,
                timestamps,
                tuple(vols) if vols else (),
                tuple(highs) if highs else (),
                tuple(lows) if lows else (),
                tuple(opens) if opens else (),
            )
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"ohlc_series {symbol}: {exc}") from exc
