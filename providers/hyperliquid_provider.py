"""Hyperliquid spot adapter for HYPE market data, balances, fills, and orders.

The adapter resolves the HYPE/USDC spot pair and excludes perpetual fills. Spot and
perpetual activity may nevertheless share one wallet: HYPE held as the spot leg of a
delta-neutral position appears in the same available balance. A live sell can therefore
reduce that hedge. ``place_order`` is dry by default and becomes live only when
``HL_LIVE_ORDERS=true``; the stricter ``submit_order`` contract has its own caller-level
execution control.

Hyperliquid SDK imports and client creation are lazy so importing the provider facade
does not require the SDK or credentials. Unavailable read dependencies generally yield
``None`` or an empty collection; strict execution methods raise ``ProviderError``.
"""
from __future__ import annotations

import inspect
import math
import os
import re
import threading
import time
from typing import Any, List, Optional, Sequence

from botcore import (
    bool_env,
    clean_scalar_str,
    clean_upper_scalar,
    clone_process_env,
    ClosedPriceSeries,
    exact_nonneg_int,
    exact_pos_int,
    extract_order_id,
    extract_order_price,
    extract_order_qty,
    extract_order_side,
    extract_timestamp_ms,
    is_env_defined,
    load_isolated_venue_cfg,
    load_local_module,
    normalize_epoch_sec,
    normalize_side,
    optional_env,
    required_bool_env,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    safe_pos_int,
    secret_env,
    _parse_bool_flag,
)
from cachepaths import (
    CACHE_HYPERLIQUID_ORDER_FILLED_FILENAME,
    CACHE_HYPERLIQUID_TRADE_FILENAME,
    canonical_base_asset,
    ensure_quote_suffix,
    split_symbol_assets,
)
from instrument_registry import casefold_get
from .base import MarketDataProvider
from .ohlc_utils import (
    build_price_history_points,
    candle_interval,
    ProviderError,
    require_pos_ohlc_interval,
    resolve_ohlc_time_window_ms,
    split_bar_clv_turnover_usd,
)
from .order_ohlc_utils import (
    build_open_order_entry,
    extract_order_fee,
    extract_orig_qty,
    parse_nonneg_order_field,
    require_int_order_id,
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
from .venue_ws_protocols import HyperliquidWsMixin

# Repository root and hyperliquid directory for bare common/hl_client imports.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # providers/ -> root
_HL_DIR = os.path.join(_REPO_ROOT, "hyperliquid")

# Enable real Hyperliquid orders. Default dry mode only logs intent. This is the
# final gate after dry-run validation and resolution of delta-neutral co-mingling.
_LIVE_ENV = "HL_LIVE_ORDERS"


def _hl_client_module():
    """Import hyperliquid/hl_client.py while preserving sys.path."""
    return load_local_module(_HL_DIR, "hl_client")


def _spot_symbol_alias(symbol: str, token: str = "HYPE") -> bool:
    """Return whether a symbol is an exact alias of the configured USDC pair."""
    normalized = clean_upper_scalar(symbol)
    base = clean_upper_scalar(token)
    if not normalized or not base:
        return False
    return normalized in {
        base,
        ensure_quote_suffix(base, "USDC"),
        f"{base}/USDC",
        f"{base}-USDC",
        f"{base}_USDC",
    }


def _call_hl_info_read(fn, *args, attempts: int = 3, backoff_s: float = 0.2):
    """Invoke a read-only Hyperliquid Info callable with bounded retry on transient 5xx/429."""
    max_attempts = max(1, safe_pos_int(attempts, default=1) or 1)
    backoff_f = safe_nonneg_float(backoff_s, default=0.2)
    if backoff_f is None:
        backoff_f = 0.2
    last_exc = None
    for attempt in range(max_attempts):
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            exc_args = getattr(exc, "args", ())
            msg = str(exc)
            is_transient = (
                bool(exc_args and type(exc_args[0]) is int and exc_args[0] in (429, 500, 502, 503, 504))
                or any(f"({code}," in msg or f"status_code={code}" in msg for code in (429, 500, 502, 503, 504))
            )
            if not is_transient or attempt + 1 >= max_attempts:
                raise
            time.sleep(backoff_f * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    return None


class HyperliquidProvider(HyperliquidWsMixin, MarketDataProvider):
    """Provide HYPE spot access through the lazily loaded Hyperliquid SDK."""

    _CLIENT_CLASS_NAME = "HLClient"
    _PUBLIC_ORDERBOOK_HOST = "hyperliquid.xyz"
    _DEFAULT_QUOTE_ASSET = "USDC"
    _DEFERS_PREFLIGHT_QUANTITY = True
    _ENFORCE_VENUE_ACCOUNT_CACHE_HEALTH = True
    _SUPPORTS_POST_ONLY = True
    _DEFAULT_FEE_SPEC = ("SPOT_TIER0", 4.0, 7.0, 10.0)
    _PREFER_STATIC_TICK_SIZE = True
    _ORDERBOOK_L2_INFO_BOOK = True
    _EXACT_TELEMETRY_CACHE_SYMBOL = True
    _HAS_NATIVE_L1_DERIVATIVES = True
    _MERGES_AUDIT_TERMINAL_ORDERS = True
    _USES_BARE_BASE_ORDER_SYMBOLS = True
    _ALLOWS_AI_MARKET_EXECUTION = True
    _STRATEGY_HEARTBEAT_NAME = "HL-bot"
    _RUNTIME_ENV_RELPATH = ("hyperliquid", "hyperliquid.conf")
    _LIVE_ORDERS_ENV = _LIVE_ENV
    _LIVE_ORDERS_DIR_ATTR = "_HL_DIR"
    _LIVE_ORDERS_EXEC_READS_DIR = False
    _CLIENT_ID_128BIT_SPEC = (
        "Hyperliquid",
        b"assertguardian:hyperliquid:cloid:v1\0",
        re.compile(r"^0x[0-9a-fA-F]{32}$"),
        "0x",
    )
    _INTENT_CLIENT_ID_FORMAT = "0x{token}"
    _BUY_SLIPPAGE_FEE_BUFFER = 0.95
    _DEFAULT_STEP_LADDER = ((1000.0, 0.0001),)
    _DEFAULT_TICK_LADDER = ((100.0, 0.01), (1.0, 0.001))
    _TCA_DECIMALS_LADDER = ((100.0, 2), (1.0, 3))
    _TCA_DECIMALS_FALLBACK = 4
    _DEFAULT_FILLS_CACHE_FILENAME = CACHE_HYPERLIQUID_TRADE_FILENAME
    _DEFAULT_FILLED_ORDERS_CACHE_FILENAME = CACHE_HYPERLIQUID_ORDER_FILLED_FILENAME
    _FILLS_CACHE_MAX_STALE_S = 60.0
    _OHLC_MARKET_DATA_SPEC = (_HL_DIR, "market_data", "fetch_ohlc_candles")
    _HL_NOT_FOUND_RELIABLE_FOR_SECONDS = 86400.0
    _RECONCILIATION_CAPABILITIES = OrderReconciliationCapabilities(
        lookup_by_client_order_id=True,
        status_by_order_id=True,
        cancel_by_order_id=True,
        list_open_orders=True,
        not_found_reliable_for_seconds=_HL_NOT_FOUND_RELIABLE_FOR_SECONDS,
        replace_by_order_id=True,
    )

    #: Served spot token, defaulting to HYPE.
    def __init__(self, token: str = "HYPE", live_enabled: Optional[bool] = None, *, client=None):
        if isinstance(token, bool) or (token is not None and not isinstance(token, str)):
            raise ValueError(f"invalid Hyperliquid token: {token!r}")
        raw_tok = clean_upper_scalar(token) or (
            "HYPE" if token is None or not token.strip() else None
        )
        if raw_tok is None:
            raise ValueError(f"invalid Hyperliquid token: {token!r}")
        split_tok = split_symbol_assets(raw_tok)
        if split_tok is not None and split_tok[1] == "USDC":
            raw_tok = split_tok[0]
        self._token = raw_tok
        self._live_enabled = live_enabled
        self._lock = threading.Lock()
        self._client = client        # HLClient read-only (lazy)
        self._client_tried = client is not None  # Avoid endless retries when the SDK is absent.
        self._spot_pair: Optional[str] = None  # Memoized, for example '@107'.
        self._env_loaded = False
        self._venue_env: dict[str, str] = {}

    @property
    def name(self) -> str:
        return "Hyperliquid"

    def _hl_env_map(self) -> dict[str, str]:
        """Return isolated Hyperliquid config/secrets overlaid by explicit process env (os.environ wins)."""
        proc_env = clone_process_env()
        venue_env = getattr(self, "_venue_env", None)
        if not isinstance(venue_env, dict) or not venue_env:
            return proc_env
        merged = dict(venue_env)
        merged.update(proc_env)
        return merged

    def execution_enabled(self) -> bool:
        """Return whether this provider may create a real order (os.environ then isolated hyperliquid env)."""
        live_override = getattr(self, "_live_enabled", None)
        if live_override is not None:
            return _parse_bool_flag(live_override, False)
        self._before_execution_enabled_check()
        return bool_env(_LIVE_ENV, env=self._hl_env_map())

    def _before_execution_enabled_check(self) -> None:
        if (
            not is_env_defined(_LIVE_ENV)
            and not getattr(self, "_client_tried", False)
            and not getattr(self, "_env_loaded", False)
        ):
            self._load_env()

    def supports_symbol(self, symbol: str) -> bool:
        # Claim only exact aliases of this provider's configured USDC spot pair.
        return _spot_symbol_alias(symbol, self._token)

    def validate_symbol(self, symbol: str) -> None:
        """Reject a symbol that cannot represent this provider's configured pair."""
        if not self.supports_symbol(symbol):
            raise ProviderError(
                f"unsupported Hyperliquid {self._token}/USDC spot symbol: "
                f"{symbol!r}"
            )

    # -- Lazy infrastructure. --------------------------------------------------
    def _load_env(self) -> None:
        """Load Hyperliquid keys and config into an isolated dict without mutating global ``os.environ``."""
        if self._env_loaded:
            return
        self._env_loaded = True
        try:
            self._venue_env = load_isolated_venue_cfg(_HL_DIR)
        except Exception as e:  # noqa: BLE001 -- Without env files, use public data only.
            print(f"[HL] _load_env failed: {e}")

    @staticmethod
    def _env_account_address(client=None, *, env: Optional[dict[str, str]] = None) -> Optional[str]:
        """Resolve ``HL_ACCOUNT_ADDRESS`` from ``env``/environment (or an injected client fallback)."""
        return clean_scalar_str(optional_env("HL_ACCOUNT_ADDRESS", env=env)) or (
            (
                clean_scalar_str(getattr(client, "account_address", None))
                or clean_scalar_str(getattr(client, "address", None))
            )
            if client is not None
            else None
        )

    def _new_client(self, secret_key=None):
        """Build one consistently configured SDK client for reads or signing."""
        HLClient = _hl_client_module().HLClient
        hl_env = self._hl_env_map()
        try:
            mainnet = required_bool_env("HL_MAINNET", hl_env)
        except ValueError as exc:
            raise ProviderError(
                "HL_MAINNET is mandatory and must be exactly true or false"
            ) from exc
        return HLClient(
            secret_key=secret_key,
            account_address=self._env_account_address(env=hl_env),
            mainnet=mainnet,
        )

    def _hl(self):
        """Return a memoized read-only client, or None when unavailable."""
        if self._client is not None or self._client_tried:
            return self._client
        with self._lock:
            if self._client is not None or self._client_tried:
                return self._client
            self._load_env()
            try:
                # A missing secret creates a read-only Info client.
                self._client = self._new_client()
                self._client_tried = True
            except ImportError as e:
                print(f"[HL] client unavailable (SDK missing): {e}")
                self._client_tried = True
                self._client = None
            except Exception as e:  # noqa: BLE001
                print(f"[HL] client unavailable (SDK/connection): {e}")
                self._client = None
                if "SDK unavailable" in str(e):
                    self._client_tried = True
        return self._client

    def _pair(self) -> Optional[str]:
        """Return the memoized spot @index pair for HYPE/USDC."""
        if self._spot_pair:
            return self._spot_pair
        if (c := self._hl()) is None:
            return None
        try:
            self._spot_pair = c.resolve_spot_pair(self._token)
        except Exception as e:  # noqa: BLE001
            print(f"[HL] resolve_spot_pair({self._token}) failed: {e}")
        return self._spot_pair

    def spot_pair(self, symbol: Optional[str] = None) -> Optional[str]:
        """Return the resolved Hyperliquid spot pair identifier (e.g. '@107') for ``symbol``."""
        if symbol is not None:
            self.validate_symbol(symbol)
        return self._pair()

    # -- Public market data without a key. -------------------------------------
    def _ssot_symbol_candidates(self, symbol: str) -> tuple[str, ...]:
        self.validate_symbol(symbol)
        return (ensure_quote_suffix(self._token, "USDC"), self._token)

    @staticmethod
    def extract_orderbook_sides(raw_data: dict) -> Optional[dict]:
        if isinstance(raw_data.get("levels"), list) and len(raw_data["levels"]) >= 2:
            hl_bids, hl_asks = raw_data["levels"][0], raw_data["levels"][1]
            if isinstance(hl_bids, list) and isinstance(hl_asks, list):
                return {
                    "bids": [[lvl.get("px"), lvl.get("sz")] if isinstance(lvl, dict) else lvl for lvl in hl_bids],
                    "asks": [[lvl.get("px"), lvl.get("sz")] if isinstance(lvl, dict) else lvl for lvl in hl_asks],
                }
        return None

    def _hl_client_and_pair_or_none(self) -> Optional[tuple[Any, str]]:
        c = self._hl()
        pair = self._pair()
        return (c, pair) if c is not None and pair is not None else None

    def _fetch_current_price(self, symbol: str) -> Optional[float]:
        if (cp := self._hl_client_and_pair_or_none()) is None:
            return None
        c, pair = cp
        try:
            return c.spot_mid(pair)
        except Exception as e:  # noqa: BLE001
            if should_raise_live_price_errors():
                raise
            return self._log_provider_balance_error(
                "HL", "get_current_price", symbol, e, fmt="[{tag}] {label}({asset}) failed: {exc}"
            )

    def _fetch_price_history(self, symbol: str, lookback_h: float) -> Optional[List]:
        """Fetch ascending granular spot closes over the last ``lookback_h`` hours from Hyperliquid."""
        if (lookback_f := safe_pos_float(lookback_h, default=None)) is None or (
            cp := self._hl_client_and_pair_or_none()
        ) is None:
            return None
        c, pair = cp
        try:
            _, start, end, _ = resolve_ohlc_time_window_ms(lookback_hours=lookback_f)
            interval = "1m" if lookback_f <= 24.0 else "15m"
            candles = c.info.candles_snapshot(pair, interval, start, end) or []
            return build_price_history_points(
                candles,
                lambda k: k.get("t") if isinstance(k, dict) else None,
                lambda k: k.get("c") if isinstance(k, dict) else None,
            )
        except Exception as e:  # noqa: BLE001
            return self._log_provider_balance_error(
                "HL", "get_price_history", symbol, e, fmt="[{tag}] {label}({asset}) failed: {exc}"
            )

    # -- Read-only spot account access. ----------------------------------------
    def _fetch_spot_balances_raw(self) -> Optional[list]:
        if (c := self._hl()) is None:
            return None
        addr = self._env_account_address(c, env=self._hl_env_map())
        if not addr:
            return None
        user_state = _call_hl_info_read(c.info.spot_user_state, addr)
        if not isinstance(user_state, dict):
            return None
        balances = user_state.get("balances")
        return balances if isinstance(balances, list) else None

    def free_and_locked_balance(self, asset: str) -> Optional[tuple[float, Optional[float]]]:
        """Return atomic ``(free, hold)`` spot balance from a single ``spot_user_state`` query."""
        if (asset_u := clean_upper_scalar(asset)) is None:
            return None
        try:
            balances = self._fetch_spot_balances_raw()
            if balances is None:
                return None
            target_coins = [asset_u]
            if asset_u not in {"USDC", "USDT", "USD"}:
                canon = canonical_base_asset(asset_u)
                if canon and canon not in target_coins:
                    target_coins.append(canon)
            for target_coin in target_coins:
                for b in balances:
                    if not isinstance(b, dict):
                        continue
                    if clean_upper_scalar(b.get("coin")) == target_coin:
                        total = safe_nonneg_float(b.get("total"), default=None)
                        hold = safe_nonneg_float(b.get("hold"), default=None)
                        if total is None or hold is None:
                            return None
                        return max(total - hold, 0.0), hold
            return 0.0, 0.0
        except Exception as e:  # noqa: BLE001
            return self._log_provider_balance_error(
                "HL", "free_balance", asset, e, fmt="[{tag}] {label}({asset}) failed: {exc}"
            )

    def free_balance(self, asset: str) -> Optional[float]:
        """Return available spot balance as total minus hold for supported assets."""
        pair = self.free_and_locked_balance(asset)
        return pair[0] if pair is not None else None

    def all_free_and_locked_balances(
        self, assets: Optional[Sequence[str]] = None
    ) -> Optional[dict[str, tuple[float, Optional[float]]]]:
        """Fetch all Hyperliquid spot ``(free, hold)`` balances in one ``spot_user_state`` call."""
        try:
            balances = self._fetch_spot_balances_raw()
            if balances is None:
                return None
            out: dict[str, tuple[float, Optional[float]]] = {}
            for b in balances:
                if not isinstance(b, dict):
                    continue
                coin_u = clean_upper_scalar(b.get("coin"))
                if not coin_u:
                    continue
                total = safe_nonneg_float(b.get("total"), default=None)
                hold = safe_nonneg_float(b.get("hold"), default=None)
                if total is None or hold is None:
                    return None
                if total > 0.0 or hold > 0.0:
                    out[coin_u] = (max(total - hold, 0.0), hold)
            for req_a in (assets or ()):
                req_u = clean_upper_scalar(req_a)
                if not req_u or req_u in out:
                    continue
                canon = canonical_base_asset(req_u) if req_u not in {"USDC", "USDT", "USD"} else None
                if canon and canon in out:
                    out[req_u] = out[canon]
                else:
                    out[req_u] = (0.0, 0.0)
            return out
        except Exception as e:  # noqa: BLE001
            self._log_provider_balance_error(
                "HL", "all_balances", "*", e, fmt="[{tag}] {label}({asset}) failed: {exc}"
            )
            return None

    def _require_hl_client_and_pair(
        self,
        ctx: str,
        *,
        require_addr: bool = False,
        pass_client_to_addr: bool = False,
    ) -> tuple[Any, str, Optional[str]]:
        if (cp := self._hl_client_and_pair_or_none()) is None:
            raise ProviderError(f"{ctx}: Hyperliquid client or pair unavailable")
        c, pair = cp
        addr = None
        if _parse_bool_flag(require_addr, False):
            hl_env = self._hl_env_map()
            addr = (
                self._env_account_address(c, env=hl_env)
                if _parse_bool_flag(pass_client_to_addr, False)
                else self._env_account_address(env=hl_env)
            )
            if not addr:
                raise ProviderError(f"{ctx}: HL_ACCOUNT_ADDRESS missing")
        return c, pair, addr

    def _fills_from_api(self, symbol: str) -> List[dict]:
        """Authoritatively fetch Hyperliquid user_fills for this spot pair."""
        c, pair, addr = self._require_hl_client_and_pair(
            f"get_orders({symbol})", require_addr=True, pass_client_to_addr=True
        )
        fills = _call_hl_info_read(c.info.user_fills, addr)
        if fills is None:
            raise ProviderError(f"get_orders({symbol}): user_fills returned None")
        if not isinstance(fills, list):
            raise ProviderError(f"get_orders({symbol}): user_fills returned unexpected type {type(fills).__name__}")
        return [
            f for f in fills
            if isinstance(f, dict) and f.get("coin") == pair
        ]

    @classmethod
    def fetch_remote_trades_with_client(
        cls, symbol: str, start_time_ms: int = 0, client=None, **_kwargs: Any
    ) -> Optional[List[dict]]:
        """Fetch Hyperliquid spot fills for ``symbol`` using an injected ``client`` when compatible."""
        if client is None or getattr(client, "info", None) is None or (sym_u := clean_upper_scalar(symbol)) is None:
            return None
        tok = canonical_base_asset(sym_u) or sym_u
        return cls(token=tok, client=client).fetch_remote_trades(symbol, start_time_ms)

    def open_orders(self, symbol: str) -> List[dict]:
        """Return normalized resting spot orders for the resolved pair."""
        self.validate_symbol(symbol)
        c, pair, _ = self._require_hl_client_and_pair(f"open_orders({symbol})")
        try:
            out = []
            if "open_orders_strict" in type(c).__dict__ and "open_orders" not in getattr(c, "__dict__", {}):
                orders = _call_hl_info_read(c.open_orders_strict, pair)
            else:
                orders = _call_hl_info_read(c.open_orders, pair)
            if orders is None or not isinstance(orders, list):
                raise ProviderError(
                    f"open_orders({symbol}): open_orders returned unexpected type {type(orders).__name__ if orders is not None else 'None'}"
                )
            for o in orders:
                if not isinstance(o, dict):
                    continue
                if "limitPx" in o and o["limitPx"] is not None:
                    if safe_float(o.get("limitPx"), default=None) is None:
                        continue
                price = safe_nonneg_float(extract_order_price(o, default=0.0), default=None)
                raw_sz = o.get("sz") if o.get("sz") is not None else o.get("qty")
                sz = safe_nonneg_float(raw_sz, default=None)
                if price is None or sz is None:
                    continue
                orig_sz = safe_nonneg_float(extract_orig_qty(o, default=sz), default=sz)
                if orig_sz is None:
                    continue
                raw_exec = o.get("executedQty")
                exec_sz = safe_nonneg_float(raw_exec if raw_exec is not None else (orig_sz - sz), default=0.0) or 0.0
                oid_val = extract_order_id(o, default=None)
                if not oid_val:
                    continue
                side = extract_order_side(o) or "SELL"
                out.append(
                    build_open_order_entry(
                        o,
                        order_id=oid_val,
                        side=side,
                        price=price,
                        orig_qty=orig_sz,
                        executed_qty=exec_sz,
                        default_status="OPEN",
                        include_time=False,
                        extra={"qty": sz, "timestamp": extract_timestamp_ms(o)},
                    )
                )
            return out
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[HL] open_orders({symbol}) failed: {e}")
            raise ProviderError(f"open_orders({symbol}): {e}") from e

    def round_price(self, symbol: str, price: float) -> float:
        """Round price to Hyperliquid rules: max 5 significant figures and (8 - szDecimals) decimals for spot."""
        self.validate_symbol(symbol)
        if (price_f := safe_pos_float(price, default=None)) is None:
            return 0.0
        sz_dec = safe_nonneg_int(
            self._pair_precision_attr(symbol, "volume_decimals", 2), default=2
        )
        _round_px = _hl_client_module()._round_px
        try:
            return _round_px(price_f, sz_decimals=sz_dec, is_perp=False)
        except Exception:
            return price_f

    def _resolve_spot_order_price_and_tif(
        self,
        symbol: str,
        is_buy: bool,
        price: Optional[float],
        *,
        is_market: bool,
        post_only: bool = False,
        slippage: Optional[float] = None,
        allow_price_fallback: bool = False,
        caller: str = "submit_order",
    ) -> tuple[float, str]:
        """Resolve rounded aggressive-IOC or passive-ALO/GTC price and TIF, raising ``ProviderError`` on invalid inputs."""
        buy_b = _parse_bool_flag(is_buy, False)
        if _parse_bool_flag(is_market, False):
            curr_px = safe_pos_float(self.get_current_price(symbol), default=0.0) or 0.0
            fb_px = (safe_pos_float(price, default=0.0) or 0.0) if _parse_bool_flag(allow_price_fallback, False) else 0.0
            base_px = curr_px if curr_px > 0.0 else fb_px
            if base_px <= 0.0:
                raise SubmissionRefused(
                    f"{caller}({symbol}) market: price unavailable"
                    if caller == "submit_order"
                    else f"{caller} {'BUY' if buy_b else 'SELL'} {symbol}: market price unavailable"
                )
            s_val = safe_nonneg_float(slippage, default=0.05)
            eff_slip = s_val if s_val < 1.0 else 0.05
            raw_px = base_px * (1.0 + eff_slip if buy_b else 1.0 - eff_slip)
            order_tif = "Ioc"
        else:
            if price is None or isinstance(price, bool):
                raise SubmissionRefused(f"{caller}({symbol}): invalid price={price!r}")
            raw_px = safe_pos_float(price, default=None) if caller == "submit_order" else price
            if raw_px is None:
                raise SubmissionRefused(f"{caller}({symbol}): invalid price={price!r}")
            order_tif = "Alo" if _parse_bool_flag(post_only, False) else "Gtc"
        submit_px = self.round_price(symbol, raw_px)
        if submit_px <= 0:
            raise SubmissionRefused(f"{caller}({symbol}): non-positive price={price!r}")
        return submit_px, order_tif

    def _execute_spot_order_live(
        self,
        symbol: str,
        pair: str,
        is_buy: bool,
        qty: float,
        submit_px: float,
        *,
        is_market: bool,
        order_tif: str,
        client_order_id: Optional[str] = None,
        include_none_cloid: bool = False,
    ) -> tuple[bool, Any, Any, Optional[str]]:
        if not self._client_tried and not self._env_loaded:
            self._load_env()
        self.require_account_cache_fresh_for_submit(symbol, "BUY" if is_buy else "SELL")
        cloid = (
            self.derive_client_order_id(client_order_id)
            if client_order_id is not None
            else None
        )
        signer = self._signer()
        sz_dec = signer.sz_decimals(self._token)
        qty_f = safe_pos_float(qty, default=0.0) or 0.0
        px_f = safe_pos_float(submit_px, default=0.0) or 0.0
        ok, oid, msg = self._invoke_spot_order(
            signer,
            pair,
            is_buy,
            qty_f,
            px_f,
            sz_decimals=sz_dec,
            is_market=is_market,
            tif=order_tif,
            cloid=cloid,
            include_none_cloid=include_none_cloid,
        )
        if not ok and not is_market and order_tif == "Alo" and self._is_post_only_cross_refusal(msg):
            retry_px = self.step_post_only_maker_price(
                symbol, "BUY" if is_buy else "SELL", px_f
            )
            if retry_px > 0.0 and retry_px != px_f:
                print(
                    f"[HL] post-only {symbol} {'BUY' if is_buy else 'SELL'} rejected at {px_f}; "
                    f"stepping passive maker price to {retry_px}"
                )
                ok, oid, msg = self._invoke_spot_order(
                    signer,
                    pair,
                    is_buy,
                    qty_f,
                    retry_px,
                    sz_decimals=sz_dec,
                    is_market=is_market,
                    tif=order_tif,
                    cloid=cloid,
                    include_none_cloid=include_none_cloid,
                )
        clean_oid = extract_order_id(oid, default=None)
        if ok and clean_oid and not (
            order_tif == "Alo" and str(msg or "").strip().lower() == "resting"
        ):
            self._invalidate_fills_cache(symbol)
        return ok, oid, msg, clean_oid

    # -- Spot order placement, dry by default due to wallet co-mingling. --------
    def place_order(self, symbol: str, side: str, price: float, qty: float,
                    force: bool = False, **kwargs):
        """Place a spot order, remaining dry unless HL_LIVE_ORDERS is true.

        Live mode is the final gate after dry-run validation and resolution of
        delta-neutral wallet co-mingling, which could otherwise unwind its spot leg.
        """
        self.validate_symbol(symbol)
        s_norm = normalize_side(side)
        if s_norm not in {"BUY", "SELL"}:
            print(f"[HL] place_order {symbol}: refused invalid side={side!r}")
            return None
        is_buy = s_norm == "BUY"
        side = s_norm
        live = self._resolve_live_order_flag(kwargs)
        is_market = resolve_market_flag(force=force, **kwargs)
        post_only = not is_market and _parse_bool_flag(kwargs.get("post_only"), False)
        try:
            submit_px, order_tif = self._resolve_spot_order_price_and_tif(
                symbol,
                is_buy,
                price,
                is_market=is_market,
                post_only=post_only,
                slippage=kwargs.get("slippage"),
                allow_price_fallback=True,
                caller="place_order",
            )
        except SubmissionRefused:
            raise
        except ProviderError as exc:
            raise SubmissionRefused(f"place_order({symbol}): {exc}") from exc

        if not live:
            print(f"[HL][DRY] would place {side} {symbol} qty={qty} @ {submit_px} "
                  f"(market={is_market}, tif={order_tif}, real orders disabled; set {_LIVE_ENV}=true for real orders)")
            return None
        pair = self._pair()
        if pair is None:
            print(f"[HL] place_order: spot pair unavailable for {symbol}")
            raise SubmissionRefused(f"place_order({symbol}): spot pair unavailable")
        try:
            qty = self.round_quantity(symbol, qty)
            if qty <= 0:
                print(f"[HL] place_order {side} {symbol}: refused non-positive qty={qty}")
                raise SubmissionRefused(f"place_order({symbol}): non-positive rounded qty={qty}")
            ok, oid, msg, clean_oid = self._execute_spot_order_live(
                symbol,
                pair,
                is_buy,
                qty,
                submit_px,
                is_market=is_market,
                order_tif=order_tif,
                client_order_id=kwargs.get("client_order_id"),
                include_none_cloid=True,
            )
            print(f"[HL] place_order {side} {symbol} -> ok={ok} oid={oid} ({msg})")
            if not (ok and clean_oid):
                if not ok and self._is_definitive_refusal(msg):
                    raise SubmissionRefused(f"place_order({symbol}) rejected: {msg}")
                return None
            out_oid = (
                exact_pos_int(oid, default=clean_oid)
                if isinstance(oid, (int, float))
                else clean_oid
            )
            return self._build_order_result(out_oid, ok, msg, orig_qty=qty)
        except SubmissionRefused:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[HL] place_order({side} {symbol}) failed: {e}")
            if self._is_definitive_refusal(e):
                raise SubmissionRefused(f"place_order({symbol}) rejected: {e}") from e
            return None

    def replace_order(
        self,
        symbol: str,
        order_id: str,
        side: str,
        price: float,
        qty: float,
        **kwargs,
    ):
        """Modify a resting Hyperliquid spot limit order (HL batchModify is cancel+place, not atomic).

        Only passive (ALO) replacements use native modify; crossing replacements are refused with
        ``replace_not_attempted`` so the caller cancels and places under outbox control. An HL error
        on placing the new order means the parent was already canceled, signaled as
        ``replace_cancel_only`` for recovery.
        """
        self.validate_symbol(symbol)
        if not self._resolve_live_order_flag(kwargs) or resolve_market_flag(**kwargs):
            raise SubmissionRefused("replace_not_attempted")
        oid_i = exact_pos_int(order_id, default=None)
        s_norm = normalize_side(side)
        if oid_i is None or s_norm not in {"BUY", "SELL"}:
            raise SubmissionRefused("replace_not_attempted")
        is_buy = s_norm == "BUY"
        post_only = _parse_bool_flag(kwargs.get("post_only"), True)
        if not post_only:
            # HL batchModify (no always_place flag) forces the replacement to ALO/non-executable,
            # so a crossing replacement can never land via native modify -- it would only cancel the
            # resting parent. Route it through the controlled cancel+place fallback instead.
            raise SubmissionRefused("replace_not_attempted")
        try:
            submit_px, order_tif = self._resolve_spot_order_price_and_tif(
                symbol,
                is_buy,
                price,
                is_market=False,
                post_only=post_only,
                caller="replace_order",
            )
            qty_r = self.round_quantity(symbol, qty)
            pair = self._pair()
            if qty_r <= 0 or pair is None:
                raise SubmissionRefused("replace_not_attempted")
            if not self._client_tried and not self._env_loaded:
                self._load_env()
            client_order_id = kwargs.get("client_order_id")
            cloid = (
                self.derive_client_order_id(client_order_id)
                if client_order_id is not None
                else None
            )
            signer = self._signer()
            sz_dec = signer.sz_decimals(self._token)
        except SubmissionRefused:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[HL] replace_order({symbol},{oid_i}) preflight failed: {exc}")
            raise SubmissionRefused("replace_not_attempted") from exc
        def _classify_replace_rejection(val) -> Optional[str]:
            """Classify a Hyperliquid modify error: ``'fallback'``, ``'cancel_only'``, ``'keep_resting'``, or ``None``."""
            low = str(val or "").lower()
            if any(
                t in low
                for t in (
                    "timed out", "timeout", "time-out", "connection", "reset by peer",
                    "eof", "502", "503", "504", "429", "bad gateway", "service unavailable",
                    "rate limit", "too many requests", "jsondecodeerror", "expecting value",
                )
            ):
                return None
            if any(
                tok in low
                for tok in (
                    "cannot modify",
                    "could not be modified",
                    "never placed",
                    "unknown oid",
                    "does not exist",
                    "already filled",
                    "already canceled",
                    "already cancelled",
                )
            ):
                return "fallback"
            if (
                "placing new order during modify" in low
                or "post only" in low
                or self._is_post_only_cross_refusal(low)
            ):
                # HL modify is cancel+place: an error on placing the new order means the parent was
                # already canceled, whatever the reason (post-only, balance, minimum value, tick size).
                # Recover the durable replacement; the caller confirms the cancel before it places
                # (mirrors Binance cancelResult=SUCCESS + newOrderResult=FAILURE -> replace_cancel_only).
                return "cancel_only"
            if self._is_definitive_refusal(low) or any(
                tok in low
                for tok in (
                    "must be a valid",
                    "permission",
                    "rejected",
                )
            ):
                return "keep_resting"
            return None

        def _raise_if_classified(val, cause: Optional[BaseException] = None) -> None:
            kind = _classify_replace_rejection(val)
            if kind == "fallback":
                raise SubmissionRefused("replace_not_attempted") from cause
            if kind == "cancel_only":
                raise SubmissionRefused("replace_cancel_only") from cause
            if kind == "keep_resting":
                raise SubmissionRefused(f"hyperliquid_replace_rejected:{val}") from cause

        try:
            ok, new_oid, msg = signer.modify_spot_order(
                oid_i,
                pair,
                is_buy,
                qty_r,
                submit_px,
                sz_decimals=sz_dec,
                cloid=cloid,
                tif=order_tif,
            )
        except SubmissionRefused:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[HL] replace_order({symbol},{oid_i}) failed: {exc}")
            _raise_if_classified(exc, exc)
            return None
        if not ok:
            print(f"[HL] replace_order({symbol},{oid_i}) rejected: {msg}")
            _raise_if_classified(msg)
            return None
        clean_oid = extract_order_id(new_oid, default=None)
        if not clean_oid and client_order_id is not None:
            try:
                found = self.order_by_client_id(symbol, str(client_order_id))
                if isinstance(found, dict):
                    clean_oid = extract_order_id(found, default=None)
            except Exception:
                clean_oid = None
        if not clean_oid:
            clean_oid = str(oid_i)
        if not (
            order_tif == "Alo"
            and str(msg or "").strip().lower() in {"resting", "modified"}
        ):
            self._invalidate_fills_cache(symbol)
        out_oid = exact_pos_int(clean_oid, default=clean_oid)
        return self._build_order_result(out_oid, True, msg, orig_qty=qty_r)

    @staticmethod
    def _build_order_result(
        out_oid: object,
        ok: bool,
        msg: object,
        *,
        orig_qty: Optional[float] = None,
    ) -> dict:
        """Build a venue-normalized Hyperliquid order placement/modify payload with fill metadata."""
        res: dict[str, Any] = {"orderId": out_oid, "ok": ok, "msg": msg}
        msg_s = clean_scalar_str(msg) or ""
        msg_lc = msg_s.lower()
        if msg_lc.startswith("filled "):
            orig_q = safe_pos_float(orig_qty, default=None)
            if orig_q is not None:
                res["origQty"] = orig_q
            sz_part, _, px_part = msg_s[7:].strip().partition("@")
            fq = safe_pos_float(sz_part.strip(), default=None)
            if fq is not None:
                res["executedQty"] = fq
                if orig_q is not None and fq < orig_q * (1.0 - 1e-6):
                    res["status"] = "PARTIALLY_FILLED"
                else:
                    res["status"] = "FILLED"
            else:
                res["status"] = "FILLED"
            if px_part and (apx := safe_pos_float(px_part.strip(), default=None)) is not None:
                res["avgPrice"] = apx
        return res

    @staticmethod
    def _invoke_spot_order(
        signer,
        pair: str,
        is_buy: bool,
        qty: float,
        px: float,
        *,
        sz_decimals: int,
        is_market: bool,
        tif: str,
        cloid: Optional[str] = None,
        include_none_cloid: bool = False,
    ):
        sig = inspect.signature(signer.spot_order)
        call_kwargs: dict = {"sz_decimals": sz_decimals}
        if cloid is not None or include_none_cloid:
            call_kwargs["cloid"] = cloid
        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if "is_market" in sig.parameters or has_var_kwargs:
            call_kwargs["is_market"] = is_market
        if "tif" in sig.parameters or has_var_kwargs:
            call_kwargs["tif"] = tif
        return signer.spot_order(pair, is_buy, qty, px, **call_kwargs)

    # -- StrategyExecutor contract using the real Hyperliquid API. -------------
    # get_current_price and free_balance already satisfy the contract.
    def _signer(self):
        """Return a signing client or raise SubmissionRefused when its key is absent."""
        secret = secret_env("HL_SECRET_KEY", env=self._hl_env_map())
        if not secret:
            raise SubmissionRefused("HL_SECRET_KEY missing - HL orders cannot be signed")
        return self._new_client(secret)

    def check_execution_auth_health(
        self,
        *,
        warn_days: float = 14.0,
        critical_days: float = 3.0,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Verify HL_SECRET_KEY validity and Hyperliquid 180-day API agent wallet expiration."""
        if not self._client_tried and not self._env_loaded:
            self._load_env()
        if not self.execution_enabled():
            return self._auth_health_result("disabled")
        eff_now = safe_pos_float(now_ts, default=None) or time.time()
        try:
            signer = self._signer()
        except Exception as exc:  # noqa: BLE001
            exc_low = str(exc).lower()
            is_key_err = isinstance(exc, ValueError) or any(
                tok in exc_low
                for tok in (
                    "hl_secret_key missing", "non-hexadecimal", "odd-length",
                    "private key", "invalid key", "hex",
                )
            )
            if not is_key_err:
                return self._auth_health_result(
                    "check_error",
                    message=f"Hyperliquid signer initialization failed transiently ({type(exc).__name__}: {exc}).",
                )
            return self._auth_health_result(
                "invalid_key",
                message=(
                    f"Hyperliquid HL_SECRET_KEY is invalid or missing ({type(exc).__name__}: {exc}). "
                    "Verify the 0x-prefixed 64-hex private key in hyperliquid/.env."
                ),
            )
        exch = getattr(signer, "exchange", None)
        wallet = getattr(exch, "wallet", None)
        signer_addr = clean_scalar_str(getattr(wallet, "address", None)) or ""
        exch_acct = clean_scalar_str(getattr(exch, "account_address", None)) or ""
        env_acct = self._env_account_address(env=self._hl_env_map()) or ""
        if exch_acct and signer_addr and exch_acct.lower() != signer_addr.lower():
            acct_addr = exch_acct
        elif env_acct:
            acct_addr = env_acct
        else:
            return self._auth_health_result(
                "check_error",
                message="Hyperliquid HL_ACCOUNT_ADDRESS is not explicitly configured; cannot verify API agent expiry.",
            )
        if not signer_addr or not acct_addr:
            return self._auth_health_result(
                "check_error", message="Hyperliquid signer or account address unavailable."
            )
        if not (acct_addr.lower().startswith("0x") and len(acct_addr) == 42):
            return self._auth_health_result(
                "invalid_key",
                message=(
                    f"Hyperliquid HL_ACCOUNT_ADDRESS has invalid length ({len(acct_addr)} chars; expected 42-char 0x address). "
                    "Verify HL_ACCOUNT_ADDRESS in hyperliquid/.env."
                ),
            )
        # Main account private key (non-agent) does not expire via extra_agents.
        if signer_addr.lower() == acct_addr.lower():
            return self._auth_health_result("ok", signer_address=signer_addr, account_address=acct_addr)
        info = getattr(signer, "info", None)
        extra_agents_fn = getattr(info, "extra_agents", None)
        if not callable(extra_agents_fn):
            return self._auth_health_result(
                "check_error", message="Hyperliquid SDK extra_agents endpoint unavailable."
            )
        try:
            agents = _call_hl_info_read(extra_agents_fn, acct_addr)
        except Exception as exc:  # noqa: BLE001
            return self._auth_health_result(
                "check_error", message=f"Hyperliquid extra_agents query failed: {exc}"
            )
        if not isinstance(agents, list):
            return self._auth_health_result(
                "check_error", message="Hyperliquid extra_agents returned non-list payload."
            )
        matched = next(
            (
                item for item in agents
                if isinstance(item, dict)
                and (clean_scalar_str(item.get("address")) or "").lower() == signer_addr.lower()
            ),
            None,
        )
        if matched is None:
            return self._auth_health_result(
                "missing_agent",
                signer_address=signer_addr,
                account_address=acct_addr,
                message=(
                    f"Hyperliquid API agent wallet {signer_addr} is NOT authorized on account {acct_addr} "
                    "(expired or revoked). Re-authorize a new 180-day API wallet at app.hyperliquid.xyz/API "
                    "and update HL_SECRET_KEY in hyperliquid/.env."
                ),
            )
        expiry = self.classify_credential_expiry(
            matched.get("validUntil"),
            now_ts=eff_now,
            warn_days=warn_days,
            critical_days=critical_days,
        )
        if expiry is None:
            return self._auth_health_result(
                "ok",
                signer_address=signer_addr,
                account_address=acct_addr,
                agent_name=clean_scalar_str(matched.get("name")) or "",
            )
        exp_status, exp_severity, exp_alert, remaining_days, valid_until_s = expiry
        agent_name = clean_scalar_str(matched.get("name")) or "unnamed"
        base_extra: dict[str, Any] = {
            "signer_address": signer_addr,
            "account_address": acct_addr,
            "agent_name": agent_name,
            "valid_until_ts": valid_until_s,
            "remaining_days": remaining_days,
        }
        exp_messages = {
            "expired": (
                f"Hyperliquid API agent '{agent_name}' ({signer_addr}) has EXPIRED. "
                "Re-authorize a new 180-day API wallet at app.hyperliquid.xyz/API "
                "and update HL_SECRET_KEY in hyperliquid/.env."
            ),
            "critical": (
                f"Hyperliquid API agent '{agent_name}' ({signer_addr}) expires in {remaining_days:.1f} day(s). "
                "Renew at app.hyperliquid.xyz/API and update HL_SECRET_KEY in hyperliquid/.env before trading halts."
            ),
            "expiring_soon": (
                f"Hyperliquid API agent '{agent_name}' ({signer_addr}) expires in {remaining_days:.1f} day(s). "
                "Plan renewal at app.hyperliquid.xyz/API and update HL_SECRET_KEY in hyperliquid/.env."
            ),
        }
        if exp_status in exp_messages:
            return self._auth_health_result(
                exp_status,
                severity=exp_severity,
                alert=exp_alert,
                message=exp_messages[exp_status],
                **base_extra,
            )
        return self._auth_health_result("ok", **base_extra)

    def pair_precision(self, symbol: str):
        self.validate_symbol(symbol)
        if (c := self._hl()) is None:
            return None
        try:
            raw_szd = c.sz_decimals(self._token)
            szd = exact_nonneg_int(raw_szd, default=None)
            if szd is None:
                raise ValueError(f"invalid sz_decimals={raw_szd!r}")
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"pair_precision({symbol}): {e}") from e
        # Spot price permits 8-szDecimals decimal places and volume permits
        # szDecimals. No simple order minimum is exposed, so venue/strategy guards
        # retain notional enforcement.
        return PairPrecision(price_decimals=max(8 - szd, 0), volume_decimals=szd,
                             order_min=0.0, base_asset=self._token)

    @classmethod
    def extract_cached_fee_and_limits(
        cls,
        provider: object,
        symbol: str,
        *,
        price: Optional[float] = None,
    ) -> dict:
        """Extract non-blocking cached size/price precision limits for ``symbol``."""
        if provider is None or clean_scalar_str(symbol) is None:
            return {}
        client = getattr(provider, "_client", None)
        base_tok = canonical_base_asset(symbol)
        meta_cache = getattr(provider, "_meta_cache", None) or getattr(client, "_meta_cache", None)
        meta_entry = casefold_get(meta_cache, base_tok) if isinstance(meta_cache, dict) else None
        sz_dec = exact_nonneg_int(meta_entry.get("szDecimals"), default=None) if isinstance(meta_entry, dict) else None
        if sz_dec is None:
            sz_cache = getattr(client, "_sz_decimals_cache", None)
            if isinstance(sz_cache, dict):
                sz_dec = exact_nonneg_int(casefold_get(sz_cache, base_tok), default=None)
        if sz_dec is None:
            info_obj = getattr(client, "info", None)
            c2a = getattr(info_obj, "coin_to_asset", None)
            a2sz = getattr(info_obj, "asset_to_sz_decimals", None)
            n2c = getattr(info_obj, "name_to_coin", None)
            if isinstance(c2a, dict) and isinstance(a2sz, dict):
                spot_pair = getattr(provider, "_spot_pair", None) or (
                    casefold_get(n2c, f"{base_tok}/USDC") if isinstance(n2c, dict) else None
                )
                sz_dec = next(
                    (
                        v
                        for ck in (spot_pair, base_tok)
                        if ck
                        and (asset_id := casefold_get(c2a, ck)) is not None
                        and (v := exact_nonneg_int(a2sz.get(asset_id), default=None)) is not None
                    ),
                    None,
                )
        out: dict = {}
        if sz_dec is not None and 0 <= sz_dec <= 18:
            step = round(10.0 ** (-sz_dec), 8)
            out["step_size"] = step
            out["min_qty"] = step
            px_f = safe_pos_float(price, default=0.0) or 0.0
            eff_px_dec = min(max(8 - sz_dec, 0), max(0, 4 - math.floor(math.log10(px_f))) if px_f > 0.0 else 4)
            out["tick_size"] = round(10.0 ** (-eff_px_dec), 8)
        return out

    @classmethod
    def public_orderbook_depth_urls(cls, symbol: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        # BY DESIGN: Kraken tokenized equities (xStocks) never list on Hyperliquid l2Book (avoids HTTP 500 spam).
        parsed = cls._parse_non_tokenized_crypto_symbol(symbol)
        if parsed is None or not parsed[1]:
            return (), ()
        return (f"https://api.hyperliquid.xyz/info?type=l2Book&coin={parsed[1]}",), ()

    @classmethod
    def public_spot_cvd_15m_request(
        cls, symbol: str, now_ts: float
    ) -> Optional[tuple[str, Optional[dict]]]:
        parsed = cls._parse_non_tokenized_crypto_symbol(symbol)
        spot_coin = cls.KNOWN_SPOT_PAIRS.get(parsed[1].upper()) if (parsed and parsed[1]) else None
        if not spot_coin:
            return None
        end_ms = max(900_000, math.trunc(now_ts * 1000.0))
        return (
            "https://api.hyperliquid.xyz/info",
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": spot_coin,
                    "interval": "1m",
                    "startTime": end_ms - 900_000,
                    "endTime": end_ms,
                },
            },
        )

    @classmethod
    def extract_spot_flow_15m_usd(
        cls, raw_data: Any, *, since_ts: float = 0.0
    ) -> Optional[tuple[float, Optional[float]]]:
        rows = raw_data.get("result_list") if isinstance(raw_data, dict) else raw_data
        if not isinstance(rows, list) or not rows:
            return None
        since_s = safe_nonneg_float(since_ts, default=0.0) or 0.0
        buy_usd = 0.0
        sell_usd = 0.0
        prev_close = 0.0
        parsed_any = False
        skipped_old = False
        for bar in rows[-15:]:
            if not isinstance(bar, dict):
                continue
            o_p = safe_pos_float(bar.get("o"), default=None)
            h_p = safe_pos_float(bar.get("h"), default=None)
            l_p = safe_pos_float(bar.get("l"), default=None)
            c_p = safe_pos_float(bar.get("c"), default=None)
            vol = safe_nonneg_float(bar.get("v"), default=None)
            if o_p is None or h_p is None or l_p is None or c_p is None or vol is None:
                continue
            if since_s > 0.0:
                raw_bar_ts = bar.get("T") if bar.get("T") is not None else bar.get("t")
                bar_ts_s = normalize_epoch_sec(raw_bar_ts)
                if bar_ts_s is not None and bar_ts_s < since_s:
                    prev_close = c_p
                    skipped_old = True
                    continue
            parsed_any = True
            b_bar, s_bar = split_bar_clv_turnover_usd(o_p, h_p, l_p, c_p, vol, prev_close)
            buy_usd += b_bar
            sell_usd += s_bar
            prev_close = c_p
        if parsed_any:
            return (round(buy_usd - sell_usd, 0), round(buy_usd + sell_usd, 0))
        return (0.0, 0.0) if skipped_old else None

    def ohlc_series(self, symbol: str, interval_min: int, *, min_bars: Optional[int] = None) -> ClosedPriceSeries:
        self.validate_symbol(symbol)
        interval = require_pos_ohlc_interval(symbol, interval_min)
        client, pair, _ = self._require_hl_client_and_pair(f"ohlc_series({symbol})")
        min_bars_i = safe_pos_int(min_bars, default=None)
        req_bars = max(90, min_bars_i + 2) if min_bars_i is not None else 90
        lookback_h = max(25, (req_bars * interval) // 60) if interval in (5, 15) else max(1, (req_bars * interval) // 60)
        try:
            raw_candles = client.candles(pair, candle_interval(interval), lookback_h)
            return ClosedPriceSeries.from_raw_candles(
                raw_candles,
                interval,
                lambda item: item.get("c") if isinstance(item, dict) else None,
                lambda item: item.get("T") if isinstance(item, dict) else None,
                lambda item: item.get("v") if isinstance(item, dict) else None,
                high_getter=lambda item: item.get("h") if isinstance(item, dict) else None,
                low_getter=lambda item: item.get("l") if isinstance(item, dict) else None,
                open_getter=lambda item: item.get("o") if isinstance(item, dict) else None,
            )
        except Exception as exc:
            raise ProviderError(f"ohlc_series({symbol}): {exc}") from exc

    def submit_order(self, symbol: str, side: str, qty: float,
                     price: Optional[float] = None, *, market: bool = False,
                     kind: Optional[str] = None,
                     client_order_id: Optional[str] = None,
                     post_only: bool = True) -> str:
        s_norm = self._validate_submit_order_side(symbol, side)
        side, is_buy = s_norm, s_norm == "BUY"
        # Safety: real orders require HL_LIVE_ORDERS due to spot/DN co-mingling.
        self._require_execution_enabled(f"HL_LIVE_ORDERS=false -- refusing a real order on HL ({side} {symbol})")
        pair = self._pair()
        if pair is None:
            raise SubmissionRefused(
                f"submit_order({symbol}): spot pair unavailable")
        eff_market = _parse_bool_flag(market, False) or price is None
        px, order_tif = self._resolve_spot_order_price_and_tif(
            symbol,
            is_buy,
            price,
            is_market=eff_market,
            post_only=not eff_market and _parse_bool_flag(post_only, True),
            caller="submit_order",
        )
        qty = self._round_required_qty(symbol, qty, "submit_order")
        self.preflight_order(
            symbol, side, qty, px, market=eff_market, kind=kind,
        )
        try:
            ok, _oid, msg, clean_oid = self._execute_spot_order_live(
                symbol,
                pair,
                is_buy,
                qty,
                px,
                is_market=eff_market,
                order_tif=order_tif,
                client_order_id=client_order_id,
                include_none_cloid=False,
            )
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"submit_order({symbol}): {e}") from e
        if not ok or not clean_oid:
            if not ok and self._is_definitive_refusal(msg):
                raise SubmissionRefused(f"submit_order({symbol}) rejected: {msg}")
            raise ProviderError(f"submit_order({symbol}) uncertain outcome: {msg}")
        return clean_oid

    def preflight_order(self, symbol: str, side: str, qty: float,
                        price: Optional[float] = None, *, market: bool = False,
                        kind: Optional[str] = None) -> None:
        """Reject a BUY that free USDC cannot fund in full."""
        self.validate_symbol(symbol)
        if normalize_side(side) != "BUY" or qty is None:
            return
        qty_f = safe_pos_float(qty, default=None)
        if qty_f is None:
            raise SubmissionRefused(f"preflight_order({symbol}): invalid BUY quantity")
        if price is None:
            mid_f = safe_pos_float(self.get_current_price(symbol), default=None)
            if mid_f is None:
                raise SubmissionRefused(f"preflight_order({symbol}): price unavailable")
            price_f = mid_f * (1.05 if _parse_bool_flag(market, False) else 1.0)
        else:
            price_f = safe_pos_float(price, default=None)
            if price_f is None:
                raise SubmissionRefused(f"preflight_order({symbol}): invalid BUY price")
        required = safe_pos_float(qty_f * price_f, default=None)
        if required is None:
            raise SubmissionRefused(f"preflight_order({symbol}): invalid BUY notional")
        avail_f = safe_nonneg_float(self.free_balance("USDC"), default=None)
        if avail_f is None:
            raise SubmissionRefused(f"preflight_order({symbol}): the USDC balance cannot be confirmed")
        tolerance = max(1e-9, required * 1e-12)
        if avail_f + tolerance < required:
            raise SubmissionRefused(
                f"preflight_order({symbol}) {kind or 'BUY'}: insufficient USDC balance "
                f"({avail_f:.8f} < {required:.8f}) -- the order was not sent"
            )

    def order_by_client_id(self, symbol: str, client_order_id: str):
        """Recover a Hyperliquid spot order by CLOID when supported by the SDK."""
        self.validate_symbol(symbol)
        c = self._hl()
        pair = self._pair()
        addr = self._env_account_address(c, env=self._hl_env_map())
        if c is None or pair is None or not addr:
            raise ProviderError(
                "order_by_client_id: client/pair/address unavailable")
        try:
            cloid = self.derive_client_order_id(client_order_id)
            query = getattr(c.info, "query_order_by_cloid", None)
            if not callable(query):
                raise ProviderError("The Hyperliquid SDK lacks authoritative CLOID lookup")
            from hyperliquid.utils.types import Cloid
            raw = _call_hl_info_read(query, addr, Cloid.from_str(cloid)) or {}
            if not isinstance(raw, dict):
                raise ProviderError(
                    f"order_by_client_id({symbol}): invalid response {raw!r}")
            if raw.get("status") == "unknownOid":
                return None
            if raw.get("status") != "order":
                raise ProviderError(
                    f"order_by_client_id({symbol}): indeterminate status {raw}")
            payload = raw.get("order")
            if not isinstance(payload, dict):
                payload = {}
            order = payload.get("order")
            if not isinstance(order, dict):
                order = {}
            oid = order.get("oid") if order.get("oid") is not None else payload.get("oid")
            clean_oid = extract_order_id(oid, default=None)
            if not clean_oid:
                raise ProviderError(
                    f"order_by_client_id({symbol}): response without order ID")
            return {
                "orderId": clean_oid,
                "status": payload.get("status"),
            }
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ProviderError(
                f"order_by_client_id({symbol},{client_order_id}): {e}") from e

    def order_status(self, symbol: str, order_id: str):
        self.validate_symbol(symbol)
        oid = require_int_order_id(order_id, f"order_status({order_id})")
        c, _pair, addr = self._require_hl_client_and_pair(
            f"order_status({order_id})", require_addr=True, pass_client_to_addr=True
        )
        try:
            if not callable(query := getattr(c.info, "query_order_by_oid", None)):
                raise ProviderError("The Hyperliquid SDK is too old: query_order_by_oid is missing")
            raw_status = _call_hl_info_read(query, addr, oid) or {}
            if not isinstance(raw_status, dict) or raw_status.get("status") != "order":
                raise ProviderError(
                    f"order_status({order_id}): indeterminate status ({raw_status})"
                )
            status_payload = raw_status.get("order")
            if not isinstance(status_payload, dict):
                raise ProviderError(
                    f"order_status({order_id}): invalid order payload ({raw_status})"
                )
            raw_venue_status = status_payload.get("status")
            if isinstance(raw_venue_status, bool):
                raise ProviderError(
                    f"order_status({order_id}): invalid order status ({raw_status})"
                )
            venue_status = clean_scalar_str(raw_venue_status) or ""
            if not venue_status:
                raise ProviderError(
                    f"order_status({order_id}): missing or empty order status ({raw_status})"
                )
            venue_status_lc = venue_status.lower()
            order_payload = status_payload.get("order")
            if not isinstance(order_payload, dict):
                raise ProviderError(
                    f"order_status({order_id}): invalid inner order payload ({raw_status})"
                )

            # user_fills is the cumulative source for quantity, cost, and fee. Read
            # it while an order is open so partial fills are not lost.
            user_fills_data = _call_hl_info_read(c.info.user_fills, addr)
            if user_fills_data is None:
                raise ProviderError(f"order_status({order_id}): user_fills returned None")
            if not isinstance(user_fills_data, list):
                raise ProviderError(
                    f"order_status({order_id}): user_fills returned unexpected type {type(user_fills_data).__name__}"
                )
            filled = cost = fee = 0.0
            for f in user_fills_data:
                if not isinstance(f, dict):
                    continue
                raw_f_oid = f.get("oid")
                if raw_f_oid is None or isinstance(raw_f_oid, bool):
                    continue
                try:
                    f_oid = require_int_order_id(raw_f_oid, f"order_status({raw_f_oid})")
                except ProviderError:
                    continue
                if f_oid != oid:
                    continue
                sz = extract_order_qty(f, default=0.0)
                fill_price = extract_order_price(f, default=0.0)
                filled += sz
                cost += sz * fill_price
                fee_info = extract_order_fee(f)
                if fee_info is not None:
                    raw_fee = fee_info["fee"]
                    fee_token = fee_info["fee_asset"]
                else:
                    raw_fee_val = f.get("fee") if f.get("fee") is not None else f.get("commission")
                    raw_fee = parse_nonneg_order_field(raw_fee_val)
                    if raw_fee is None:
                        raise ProviderError(f"order_status({order_id}): invalid fee value")
                    fee_token = clean_upper_scalar(f.get("feeToken")) or clean_upper_scalar(f.get("feeAsset")) or ""
                # Hyperliquid usually charges BUY fees in base and SELL fees in
                # quote. Convert base fees at the exact fill price for quote accounting.
                if fee_token == self._token:
                    fee += raw_fee * fill_price
                elif not fee_token or fee_token == "USDC":
                    fee += raw_fee
                elif fee_token == "HYPE" and self._token != "HYPE":
                    hype_pair = c.resolve_spot_pair("HYPE")
                    hype_mid_f = safe_pos_float(
                        c.spot_mid(hype_pair) if hype_pair else None,
                        default=None,
                    )
                    if hype_mid_f is None:
                        hype_mid_f = safe_pos_float(
                            getattr(c, "mid", lambda _t: None)("HYPE"),
                            default=None,
                        )
                    if hype_mid_f is None:
                        raise ProviderError(
                            f"order_status({order_id}): cannot value HYPE fee in USDC"
                        )
                    fee += raw_fee * hype_mid_f
                else:
                    raise ProviderError(
                        f"order_status({order_id}): unknown feeToken {fee_token!r}"
                    )
            original = parse_nonneg_order_field(order_payload.get("origSz"))
            remaining = parse_nonneg_order_field(order_payload.get("sz"))
            if (original is None or remaining is None
                    or any(safe_nonneg_float(v, default=None) is None for v in (filled, cost, fee))):
                raise ProviderError(
                    f"order_status({order_id}): invalid order sizes"
                )
            if venue_status_lc in {"open", "filled"} or remaining > 0:
                expected_filled = max(0.0, original - remaining)
            else:
                expected_filled = 0.0
            tolerance = max(1e-12, original * 1e-9)
            if expected_filled > filled + tolerance:
                # Status may arrive before user_fills. Do not declare a terminal
                # order until cost and fee can be accounted for.
                raise ProviderError(
                    f"order_status({order_id}): fills incomplete "
                    f"({filled} < {expected_filled})"
                )
            classified = classify_venue_order_status(
                venue_status,
                status_map={"OPEN": "open", "FILLED": "closed"},
                preserve_raw_venue_status=True,
                fallback_non_open_status="canceled",
            )
            normalized = classified.local_status
            self._invalidate_fills_cache_on_terminal_order(symbol, oid, normalized, filled)
            return OrderStatus(
                normalized, filled, cost, fee, venue_status=venue_status,
                orig_qty=original)
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"order_status({order_id}): {e}") from e

    def cancel_order(self, symbol: str, order_id: str) -> Any:
        self.validate_symbol(symbol)
        oid, pair = require_int_order_id(order_id, f"cancel_order({order_id})"), self._pair()
        if pair is None:
            raise ProviderError(
                f"cancel_order({order_id}): pair unavailable")
        signer = self._signer()
        try:
            res = signer.cancel(pair, oid)
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"cancel_order({order_id}): {e}") from e
        if res:
            self._invalidate_fills_cache(symbol)
            return res if isinstance(res, dict) else None
        # Distinguish transport timeouts/errors from explicit venue rejections:
        # a transport timeout after HL processed our cancel must stay ambiguous
        # (never return remainingQty==0.0, which signals already-canceled-before-us).
        detail_fn = getattr(signer, "last_cancel_error_detail", None)
        detail = detail_fn() if callable(detail_fn) else None
        if isinstance(detail, tuple) and len(detail) == 2 and detail[0] == "transport_error":
            raise ProviderError(f"cancel_order({order_id}): {detail[1]}")
        # HLClient.cancel() returns False when the venue rejects an already filled/canceled order.
        # Match Kraken/T212 idempotence only after verifying a terminal order status.
        try:
            st = self.order_status(symbol, str(oid))
        except Exception:  # noqa: BLE001
            st = None
        if isinstance(st, OrderStatus) and st.terminal:
            return {"remainingQty": 0.0}
        raise ProviderError(
            f"cancel_order({order_id}): the venue did not confirm the cancellation"
        )
