# t212_provider.py
"""Trading 212 equity adapter backed by ``t212/t212_client.py``.

The portfolio API exposes a current position rather than Binance-style fill history.
For the shared monitoring interface, ``get_orders`` represents a held position as one
synthetic buy at its average price; this is not historical order data. Symbols are
Trading 212 tickers routed symmetrically via ``instrument_registry.venue_for_symbol``.

Client construction and credential loading are lazy. The legacy ``place_order`` path
is gated by ``T212_LIVE_ORDERS`` unless a launcher injects an explicit live flag, and
the strict StrategyExecutor path uses the same gate. Market-hours enforcement belongs
to the instrument/strategy loop; this provider itself requests regular-hours orders.
"""
import importlib
import inspect
import math
import os
import threading
import time
from typing import Any, List, Optional, Sequence

from botcore import (
    SHORT_TREND_FRESHNESS_MAX_AGE_SEC,
    _parse_bool_flag,
    clean_scalar_str,
    clean_upper_scalar,
    env_values_map,
    extract_order_id,
    first_pos_float,
    folder_or_env_value,
    normalize_side,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
    safe_pos_int,
)
from cachepaths import (
    CACHE_T212_ORDER_FILLED_FILENAME,
    CACHE_T212_TRADE_FILENAME,
    cache_path,
    canonical_base_asset,
    same_canonical_base_asset,
)
from .base import MarketDataProvider
from .broker_history import (
    aggregate_broker_history_fills,
    extract_broker_history_matches,
    extract_broker_order_ticker,
    extract_broker_signed_qty_and_side,
    iter_broker_history_order_fills,
    normalize_broker_history_items,
)
from .ohlc_utils import candles_to_historical_points, ProviderError
from .order_ohlc_utils import (
    build_open_order_entry,
    normalize_order,
    parse_nonneg_order_field,
    require_clean_order_id,
    resolve_market_flag,
)
from .order_status_ssot import classify_venue_order_status
from .ssot_bridge import should_raise_live_price_errors
from .strategy_executor import (
    OrderNotFound,
    OrderReconciliationCapabilities,
    OrderStatus,
    PairPrecision,
    SubmissionRefused,
)
from credentials import CredentialConfigurationError, CredentialProfileMissingError, t212_credentials
from instrument_registry import venue_for_symbol

_T212_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "t212")
_PRICE_DECIMALS = 2
_VOLUME_DECIMALS = 2
_ORDER_MIN = 0.01

_OPEN_STATUSES = {
    "LOCAL", "UNCONFIRMED", "CONFIRMED", "NEW", "CANCELLING",
    "PARTIALLY_FILLED", "REPLACING",
}
_STATUS_MAP = {
    "FILLED": "closed",
    "CANCELLED": "canceled",
    "CANCELED": "canceled",
    "REPLACED": "canceled",
    "REJECTED": "expired",
    "EXPIRED": "expired",
}


def _definitive_submit_failure(status: int, payload) -> bool:
    """Return whether a synchronous T212 response proves non-acceptance."""
    st_i = safe_pos_int(status, default=0)
    if 400 <= st_i < 500 and st_i not in {408, 425, 429}:
        return True
    return "rejected" in str(payload or "").lower()


_t212_tickers_match = same_canonical_base_asset
_order_ticker = extract_broker_order_ticker


class T212Provider(MarketDataProvider):
    _CLIENT_CLASS_NAME = "T212Client"
    _DEFAULT_INTENT_EXECUTOR_TAG = "[auto_sharetrade_executor]"
    _ASSET_SCOPE = "equities"
    _RUNTIME_ENV_RELPATH = ("t212", "t212.conf")
    _LIVE_ORDERS_ENV = "T212_LIVE_ORDERS"
    _LIVE_ORDERS_DIR_ATTR = "_T212_DIR"
    _BUY_SLIPPAGE_FEE_BUFFER = 0.998
    _SELL_DUST_SPEC = (2, 6.0)
    _DEFAULT_FEE_SPEC = ("INVEST_RTH", 15.0, 15.0, 1.0)
    _PREFER_STATIC_PRECISION = True
    _DEFAULT_STEP_LADDER = ()
    _DEFAULT_STEP_FALLBACK = _ORDER_MIN
    _DEFAULT_TICK_LADDER = ()
    _DEFAULT_TICK_FALLBACK = 0.01
    _TCA_DECIMALS_LADDER = ()
    _TCA_DECIMALS_FALLBACK = 2
    _HISTORICAL_OHLC_PRIORITY = 1
    _EXACT_TELEMETRY_CACHE_SYMBOL = True
    _MERGES_AUDIT_TERMINAL_ORDERS = True
    _POSITION_PRICE_DECIMALS = 4
    _SUPPORTS_ORDER_VALIDITY = True
    _ENFORCE_VENUE_ACCOUNT_CACHE_HEALTH = True
    _STRATEGY_HEARTBEAT_NAME = "T212-bot"
    _SSOT_PRICE_MAX_AGE_SEC = SHORT_TREND_FRESHNESS_MAX_AGE_SEC
    _DEFAULT_FILLS_CACHE_FILENAME = CACHE_T212_TRADE_FILENAME
    _DEFAULT_FILLED_ORDERS_CACHE_FILENAME = CACHE_T212_ORDER_FILLED_FILENAME
    _FILLS_CACHE_MAX_STALE_S = 86400.0 * 30
    _fills_match_fn = staticmethod(_t212_tickers_match)
    _OHLC_MARKET_DATA_SPEC = (None, "t212.market_data", "fetch_yahoo_candles")
    _OHLC_DEFAULT_INTERVAL = "1h"
    _RECONCILIATION_CAPABILITIES = OrderReconciliationCapabilities(
        lookup_by_client_order_id=False,
        status_by_order_id=True,
        cancel_by_order_id=True,
        list_open_orders=True,
    )

    def __init__(self, client=None, live_enabled: Optional[bool] = None,
                 order_validity: Optional[str] = None):
        self._cli = client
        self._client_lock = threading.RLock()
        # None preserves the historical T212_LIVE_ORDERS gate. The autonomous
        # launcher injects an explicit bool from its per-profile execution policy.
        self._live_enabled = live_enabled
        # Autonomous profiles historically use GOOD_TILL_CANCEL; the generic
        # contract remains configurable through T212_ORDER_VALIDITY.
        self._order_validity = order_validity

    @property
    def name(self) -> str:
        return "T212"

    def supports_symbol(self, symbol: str) -> bool:
        if (sym_s := clean_scalar_str(symbol)) is None:
            return False
        return venue_for_symbol(sym_s, default="") == "t212"

    @classmethod
    def _build_client_from_dir(cls, *, trade_cache_path: Optional[str] = None):
        # importlib accepts the historical folder name without global sys.path
        # mutation and also works in the installable wheel.
        T212Client = importlib.import_module("t212.t212_client").T212Client
        # Use gitignored t212 credentials, with fleet environment precedence.
        values = env_values_map(_T212_DIR, ("T212_API_KEY", "T212_API_SECRET"))
        credentials = t212_credentials(values=values)
        env = folder_or_env_value(_T212_DIR, "T212_ENV")
        if not env:
            raise RuntimeError("T212_ENV is missing (t212/.env or environment)")

        def _opt_float(key: str) -> Optional[float]:
            raw = folder_or_env_value(_T212_DIR, key, strip_comments=True)
            return safe_nonneg_float(raw, default=None) if raw else None

        kwargs: dict[str, Any] = {
            "min_gap_sec": _opt_float("T212_MIN_GAP_SEC"),
            "portfolio_ttl_sec": _opt_float("T212_PORTFOLIO_TTL_SEC"),
            "order_min_gap_sec": _opt_float("T212_ORDER_MIN_GAP_SEC"),
        }
        if trade_cache_path is not None:
            kwargs["trade_cache_path"] = str(trade_cache_path)
        return T212Client(credentials.key, credentials.secret, env, **kwargs), credentials.profile

    @classmethod
    def resolve_cache_daemon_config(cls) -> dict:
        """Resolve Trading 212 periodic history/trade cache producer settings."""
        return cls._resolve_base_cache_daemon_config(
            _T212_DIR, venue_key="t212", venue_label="T212", env_prefix="T212_CACHE",
            symbols_env_key="T212_CACHE_TICKERS", symbols_out_key="symbols", cache_filename=CACHE_T212_TRADE_FILENAME,
        )[0]

    @classmethod
    def build_cache_client(cls):
        """Construct an isolated T212Client for the periodic cacheManager snapshot producer."""
        return cls._build_client_from_dir(trade_cache_path=str(cache_path(CACHE_T212_TRADE_FILENAME)))

    def _client(self):
        if self._cli is not None:
            return self._cli
        with self._ensure_client_lock():
            if self._cli is not None:
                return self._cli
            self._cli, _ = self._build_client_from_dir()
            return self._cli

    def _position(self, symbol: str, *, strict: bool = False) -> Optional[dict]:
        """Return the portfolio position for the ticker, or None."""
        strict = _parse_bool_flag(strict, False)
        if (target_sym := clean_upper_scalar(symbol)) is None:
            if strict:
                raise ProviderError(f"portfolio({symbol}): invalid symbol")
            return None
        try:
            port = self._client().get_portfolio()
            if port is None or not isinstance(port, list):
                raise ProviderError("the T212 portfolio is unavailable")
            dicts = [p for p in port if isinstance(p, dict)]
            return (
                next((p for p in dicts if clean_upper_scalar(p.get("ticker")) == target_sym), None)
                or next((p for p in dicts if _t212_tickers_match(p.get("ticker", ""), target_sym)), None)
            )
        except Exception as e:  # noqa: BLE001
            if strict:
                if isinstance(e, ProviderError):
                    raise
                raise ProviderError(f"portfolio({symbol}): {e}") from e
            return self._log_provider_balance_error("T212", "portfolio", symbol, e)

    def portfolio_mark_prices(self) -> dict[str, float]:
        """Return positive mark prices ``{TICKER_UPPER: price_usd}`` for currently held T212 portfolio positions."""
        try:
            rows = self._client().get_portfolio()
        except Exception as exc:  # noqa: BLE001
            self._log_provider_balance_error("T212", "portfolio_prices", "*", exc)
            return {}
        if not isinstance(rows, list):
            return {}
        out: dict[str, float] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            ticker_u = clean_upper_scalar(row.get("ticker"))
            px_v = safe_pos_float(row.get("currentPrice"), default=None)
            if ticker_u and px_v is not None:
                out[ticker_u] = px_v
        return out

    # -- Market data. ----------------------------------------------------------
    @classmethod
    def fetch_public_market_price_usd(cls, symbol: str) -> Optional[float]:
        market_data = importlib.import_module("t212.market_data")
        yahoo_sym = canonical_base_asset(symbol)
        return safe_pos_float(market_data.get_price_usd(yahoo_sym), default=None)

    def fetch_historical_ohlc_points(
        self,
        symbol: str,
        days: int,
        interval: str = "1h",
    ) -> list[tuple[float, float]]:
        sym_u = str(symbol or "").strip().upper()
        try:
            yahoo_sym = canonical_base_asset(sym_u)
            iv_norm = str(interval or "1h").strip()
            if iv_norm not in ("5m", "15m", "30m", "1h", "1d"):
                iv_norm = "1h"
            max_days = 59 if iv_norm in ("5m", "15m", "30m") else 720
            days_i = min(max(1, safe_pos_int(days, default=30) or 30), max_days)
            bars = self.fetch_ohlc_candles(
                yahoo_sym, interval=iv_norm, range_=f"{days_i}d", drop_incomplete=False
            )
            return candles_to_historical_points(bars)
        except Exception:
            return []

    def _fetch_current_price(self, symbol: str) -> Optional[float]:
        p = self._position(symbol)
        if p:
            px = safe_pos_float(p.get("currentPrice"), default=None)
            if px is not None:
                return px
        # Fallback to market data feed when no open position is held in the account
        try:
            return self.fetch_public_market_price_usd(symbol)
        except Exception as e:
            if should_raise_live_price_errors():
                raise
            print(f"[T212] get_current_price fallback {symbol}: {e}")
        return None

    _iter_history_order_fills = staticmethod(iter_broker_history_order_fills)
    _extract_history_matches = staticmethod(extract_broker_history_matches)
    _aggregate_history_fills = staticmethod(aggregate_broker_history_fills)
    normalize_history_items = staticmethod(normalize_broker_history_items)

    _REMOTE_TRADES_CLIENT_ATTR = "refresh_order_history"
    _VALIDATE_REMOTE_TRADES_SYMBOL = False

    @staticmethod
    def _call_refresh_order_history(
        cli: Any,
        *,
        max_age_sec: float = 0.0,
        publish_cache: bool = False,
        sync_trade_cache: bool = True,
    ) -> Any:
        refresh_fn = getattr(cli, "refresh_order_history", None)
        if not callable(refresh_fn):
            return None
        kw: dict[str, Any] = {"max_age_sec": max_age_sec}
        try:
            params = inspect.signature(refresh_fn).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_varkw or "publish_cache" in params:
                kw["publish_cache"] = publish_cache
            if (has_varkw or "sync_trade_cache" in params) and not sync_trade_cache:
                kw["sync_trade_cache"] = False
        except (TypeError, ValueError):
            pass
        return refresh_fn(**kw)

    @classmethod
    def fetch_history_fills_by_symbol(
        cls,
        client,
        *,
        symbols=None,
        publish_shared_cache: bool = True,
    ) -> dict[str, list[dict]]:
        """Query T212 order history via ``client`` and group normalized fills by ticker."""
        pub_shared = _parse_bool_flag(publish_shared_cache, default=True)
        items = cls._call_refresh_order_history(
            client,
            max_age_sec=0.0,
            publish_cache=pub_shared,
            sync_trade_cache=False,
        )
        if items is None or not isinstance(items, list):
            raise ProviderError("T212 order history refresh failed")
        raw_by_sym = cls.normalize_history_items(items) if items else {}
        by_sym: dict[str, list[dict]] = {
            str(s).strip().upper(): []
            for s in (symbols or ())
            if s and not isinstance(s, bool) and str(s).strip() and str(s).strip() != "*"
        }
        if isinstance(raw_by_sym, dict):
            for sym_k, rows in raw_by_sym.items():
                if not isinstance(sym_k, str) or not isinstance(rows, list):
                    continue
                key_u = sym_k.strip().upper()
                if not key_u:
                    continue
                matched_key = next(
                    (cfg_s for cfg_s in by_sym if cfg_s == key_u or _t212_tickers_match(cfg_s, key_u)),
                    key_u,
                )
                bucket = by_sym.setdefault(matched_key, [])
                for r in rows:
                    if isinstance(r, dict):
                        r_copy = dict(r)
                        r_copy["symbol"] = matched_key
                        bucket.append(r_copy)
        for lst in by_sym.values():
            lst.sort(key=lambda r: (r.get("timestamp") or r.get("time") or 0, str(r.get("orderId") or "")))
        return by_sym

    def _remote_trade_rows_for_symbol(
        self, symbol: str, sym_u: str, start_ms: float, *, client=None
    ) -> Any:
        del sym_u, start_ms
        return self._fills_from_api(
            symbol, publish_cache=False, client=client, allow_cache_fallback=False
        )

    def _merge_passive_cached_fills(
        self, symbol: str, sym_u: str, cache_file: str, live_rows: List[dict]
    ) -> List[dict]:
        """Merge persisted SSOT trade-cache rows for ``symbol`` with ``live_rows`` in memory without writing to disk."""
        tm_cls = self._resolve_ssot_trade_cache_cls(symbol, cache_file)
        if tm_cls is None:
            return live_rows
        snap = tm_cls._load_venue_snapshot_dict(
            cache_file, create=False, repair_files=False
        )
        if not isinstance(snap, dict) or not isinstance(snap.get("items"), dict):
            return live_rows
        items_map = snap["items"]
        keys = tm_cls.matching_snapshot_keys(
            items_map, symbol, match_fn=_t212_tickers_match
        )
        if not keys:
            return live_rows
        persisted: list[dict] = []
        for k in keys:
            rows = items_map.get(k)
            if isinstance(rows, list):
                persisted.extend(dict(r) for r in rows if isinstance(r, dict))
        if not persisted:
            return live_rows
        scratch: dict[str, Any] = {"items": {}, "fetchtime": {}}
        tm_cls.merge_venue_fills_into_dict(scratch, {sym_u: persisted})
        if live_rows:
            tm_cls.merge_venue_fills_into_dict(scratch, {sym_u: live_rows})
        merged = scratch["items"].get(sym_u)
        return merged if isinstance(merged, list) else live_rows

    def _fills_from_api(
        self,
        symbol: str,
        *,
        publish_cache: bool = False,
        client: Any = None,
        allow_cache_fallback: bool = True,
    ) -> List[dict]:
        """Fetch recent T212 order history and return normalized fills for ``symbol``."""
        if (sym_u := clean_upper_scalar(symbol)) is None:
            return []
        pub = _parse_bool_flag(publish_cache, False)
        cache_file = self._fills_cache_file() if (pub or allow_cache_fallback) else None
        try:
            cli = client if client is not None else self._client()
            items = self._call_refresh_order_history(
                cli,
                max_age_sec=0.0,
                publish_cache=pub,
                sync_trade_cache=not (pub and bool(cache_file)),
            )
            if isinstance(items, list):
                raw_by_sym = self.normalize_history_items(items) if items else {}
                by_sym = raw_by_sym if isinstance(raw_by_sym, dict) else {}
                if pub and cache_file:
                    to_publish = {
                        k: rows
                        for k, rows in by_sym.items()
                        if isinstance(k, str) and isinstance(rows, list)
                    }
                    if not any(
                        k.upper() == sym_u or _t212_tickers_match(symbol, k)
                        for k in to_publish
                    ):
                        to_publish[sym_u] = []
                    self.merge_ssot_fills_cache(cache_file, to_publish)
                matched = [
                    r
                    for k, rows in by_sym.items()
                    if isinstance(k, str)
                    and isinstance(rows, list)
                    and (k.upper() == sym_u or _t212_tickers_match(symbol, k))
                    for r in rows
                ]
                if not allow_cache_fallback or not cache_file:
                    return matched
                if pub:
                    cached = self._fills_from_cache(symbol)
                    if cached is not None:
                        return cached
                return self._merge_passive_cached_fills(symbol, sym_u, cache_file, matched)
            if allow_cache_fallback and cache_file:
                cached = self._fills_from_cache(symbol)
                if cached is not None:
                    return cached
        except Exception as exc:
            if allow_cache_fallback and cache_file:
                cached = self._fills_from_cache(symbol)
                if cached is not None:
                    return cached
            raise ProviderError(f"T212 fills unavailable for {symbol}: {exc}") from exc
        return []

    # -- Account. --------------------------------------------------------------
    def free_and_locked_balance(self, asset: str) -> Optional[tuple[float, Optional[float]]]:
        """Return atomic ``(free, locked)`` cash or share quantity from Trading 212."""
        if (asset_u := clean_upper_scalar(asset)) is None:
            return None
        if asset_u in {"USD", "RON", "EUR"}:
            try:
                cli = self._client()
            except Exception as e:
                return self._log_provider_balance_error("T212", "balance", asset, e)
            get_cash_fn = getattr(cli, "get_cash", None)
            if not callable(get_cash_fn):
                return None
            try:
                cash = get_cash_fn()
                if not isinstance(cash, dict):
                    return None
                free_ron = safe_nonneg_float(cash.get("free", 0.0), default=None)
                if free_ron is None:
                    return None
                blocked_ron = (
                    safe_nonneg_float(cash.get("blocked"), default=None) if "blocked" in cash else None
                )
                if asset_u == "RON":
                    return free_ron, blocked_ron
                try:
                    market_data = importlib.import_module("t212.market_data")
                    usd_ron = safe_pos_float(market_data.get_usd_ron(), default=4.6)
                except Exception:
                    market_data = None
                    usd_ron = 4.6
                if asset_u == "EUR":
                    eur_usd = 1.08
                    if market_data is not None and hasattr(market_data, "get_eur_usd"):
                        try:
                            eur_usd = safe_pos_float(market_data.get_eur_usd(), default=1.08)
                        except Exception:
                            eur_usd = 1.08
                    denom = usd_ron * eur_usd
                    return round(free_ron / denom, 2), (round(blocked_ron / denom, 2) if blocked_ron is not None else None)
                return round(free_ron / usd_ron, 2), (round(blocked_ron / usd_ron, 2) if blocked_ron is not None else None)
            except Exception as e:
                return self._log_provider_balance_error("T212", "cash balance", asset, e)
        try:
            p = self._position(asset, strict=True)
        except ProviderError as e:
            return self._log_provider_balance_error("T212", "balance", asset, e)
        if not p:
            return 0.0, 0.0
        total_qty = safe_nonneg_float(p.get("quantity", 0.0), default=None)
        if total_qty is None:
            return None
        open_sell_qty = 0.0
        open_orders_ok = False
        try:
            for o in self.open_orders(asset):
                if o.get("side") == "SELL":
                    orig = safe_float(o.get("origQty"), default=0.0) or 0.0
                    exec_q = safe_float(o.get("executedQty"), default=0.0) or 0.0
                    open_sell_qty += max(0.0, orig - exec_q)
            open_orders_ok = True
        except Exception as e:
            print(f"[T212] balance {asset} open_orders check: {e}")
        if total_qty > 0.0 and not open_orders_ok:
            return None
        return max(0.0, round(total_qty - open_sell_qty, 6)), round(open_sell_qty, 6)

    def free_balance(self, asset: str) -> Optional[float]:
        # Under the common contract, errors become None rather than a valid zero.
        pair = self.free_and_locked_balance(asset)
        return pair[0] if pair is not None else None

    def all_free_and_locked_balances(
        self, assets: Optional[Sequence[str]] = None
    ) -> Optional[dict[str, tuple[float, Optional[float]]]]:
        """Fetch Trading 212 USD cash and all held equity positions with open SELL locks in batch."""
        usd_pair = self.free_and_locked_balance("USD")
        if usd_pair is None:
            return None
        try:
            positions = self._client().get_portfolio()
        except Exception as e:  # noqa: BLE001
            self._log_provider_balance_error("T212", "all_balances", "*", e)
            positions = None
        if not isinstance(positions, list):
            return None
        out: dict[str, tuple[float, Optional[float]]] = {"USD": usd_pair}
        held_qty: dict[str, float] = {}
        for row in positions:
            if not isinstance(row, dict):
                continue
            ticker_u = clean_upper_scalar(row.get("ticker"))
            if not ticker_u:
                continue
            qty_v = safe_nonneg_float(row.get("quantity"), default=None)
            if qty_v is None:
                return None
            if qty_v > 0.0:
                held_qty[ticker_u] = qty_v
        req_tickers = [
            a_u
            for a in (assets or ())
            if (a_u := clean_upper_scalar(a)) is not None and a_u not in {"USD", "RON", "EUR"}
        ]
        all_tickers = list(dict.fromkeys([*held_qty.keys(), *req_tickers]))
        open_sell_by_ticker: dict[str, float] = {}
        open_orders_ok = False
        if all_tickers:
            try:
                oo_map = self.open_orders_by_symbol(all_tickers)
                if isinstance(oo_map, dict):
                    for t_k, rows in oo_map.items():
                        t_u = clean_upper_scalar(t_k)
                        if not t_u or not isinstance(rows, list):
                            continue
                        sell_q = 0.0
                        for o in rows:
                            if isinstance(o, dict) and o.get("side") == "SELL":
                                orig = safe_float(o.get("origQty"), default=0.0) or 0.0
                                exec_q = safe_float(o.get("executedQty"), default=0.0) or 0.0
                                sell_q += max(0.0, orig - exec_q)
                        open_sell_by_ticker[t_u] = round(sell_q, 6)
                    open_orders_ok = True
            except Exception as e:  # noqa: BLE001
                print(f"[T212] all_balances open_orders check: {e}")
        if any(q > 0.0 for q in held_qty.values()) and not open_orders_ok:
            return None
        for t_u in all_tickers:
            matched_hk = (
                t_u
                if t_u in held_qty
                else next((hk for hk in held_qty if _t212_tickers_match(hk, t_u)), None)
            )
            tot_q = held_qty.get(matched_hk, 0.0) if matched_hk is not None else 0.0
            if tot_q <= 0.0:
                out[t_u] = (0.0, 0.0)
                continue
            sell_q = open_sell_by_ticker.get(
                t_u,
                open_sell_by_ticker.get(matched_hk, 0.0) if matched_hk is not None else 0.0,
            )
            out[t_u] = (
                max(0.0, round(tot_q - sell_q, 6)),
                (sell_q if open_orders_ok else None),
            )
        return out

    def get_orders(
        self,
        symbol: str,
        side: Optional[str],
        since_s: float,
        *,
        authoritative: bool = False,
        publish_cache: bool = False,
    ) -> List[dict]:
        """Return recent fills from SSOT cache_trade_t212.json, falling back to one synthetic average-price buy for active holdings."""
        since_val = safe_pos_float(since_s, default=None)
        if since_val is None:
            return []
        if side is not None:
            if isinstance(side, bool) or normalize_side(side) not in ("BUY", "SELL"):
                return []
        auth = _parse_bool_flag(authoritative, False)
        pub = _parse_bool_flag(publish_cache, False)
        if auth or pub or self._fills_cache_file():
            cached_orders = super().get_orders(
                symbol,
                side,
                since_val,
                authoritative=auth,
                publish_cache=pub,
            )
            if cached_orders:
                return cached_orders
        if side is not None and normalize_side(side) != "BUY":
            return []
        # Financial guards must block on account errors rather than mistake them
        # for a legitimately empty portfolio.
        p = self._position(symbol, strict=True)
        if not p:
            return []
        if isinstance(p.get("averagePrice"), bool) or isinstance(p.get("quantity"), bool):
            raise ProviderError(f"portfolio({symbol}): invalid position")
        avg = safe_pos_float(p.get("averagePrice"), default=None)
        raw_qty = p.get("quantity")
        qty = safe_nonneg_float(raw_qty if raw_qty is not None else 0.0, default=None)
        if avg is None or qty is None:
            raise ProviderError(f"portfolio({symbol}): invalid position")
        if qty <= 0:
            return []
        offset_s = min(2 * 3600.0, since_val * 0.5)
        return [normalize_order({
            "side": "BUY", "price": avg, "qty": qty,
            "timestamp": math.trunc((time.time() - offset_s) * 1000),  # Inside the window, not too recent.
        })]

    # -- Placement remains dry until T212_LIVE_ORDERS=true. --------------------
    @staticmethod
    def _signed_qty(side: str, qty: float) -> float:
        side_u = normalize_side(side, require_str=True)
        if not side_u:
            raise SubmissionRefused(f"invalid T212 side: {side!r}")
        raw_f = safe_pos_float(qty, default=None)
        if raw_f is None:
            raise SubmissionRefused(f"invalid T212 quantity: {qty!r}")
        qty_f = round(raw_f, _VOLUME_DECIMALS)
        if safe_pos_float(qty_f, default=0.0) < _ORDER_MIN:
            raise SubmissionRefused(f"invalid T212 quantity: {qty!r}")
        return qty_f if side_u == "BUY" else -qty_f

    def _send_order(self, symbol: str, side: str, qty: float,
                    price: Optional[float], *, market: bool,
                    order_validity: Optional[str] = None) -> tuple[int, dict]:
        if (sym_clean := clean_scalar_str(symbol)) is None:
            raise SubmissionRefused(f"invalid T212 symbol: {symbol!r}")
        symbol = sym_clean
        signed = self._signed_qty(side, qty)
        if _parse_bool_flag(market, False):
            status, data = self._client().place_market_order(symbol, signed, extended_hours=False)
            if (
                status == 400
                and signed > 0
                and isinstance(data, dict)
                and "insufficient-free-for-stocks-buy" in str(data.get("type", "")).lower()
            ):
                scale = 10 ** _VOLUME_DECIMALS
                retry_qty = math.trunc(signed * 0.945 * scale + 1e-9) / scale
                if retry_qty >= _ORDER_MIN and retry_qty < signed:
                    print(
                        f"[T212] market BUY {symbol} qty={signed} hit 5% cash reserve buffer; "
                        f"retrying with qty={retry_qty}"
                    )
                    return self._client().place_market_order(symbol, retry_qty, extended_hours=False)
            return status, data
        if price is None:
            raise SubmissionRefused("a T212 LIMIT order requires a price")
        price_f = safe_pos_float(price, default=None)
        if price_f is None:
            raise SubmissionRefused(f"invalid T212 price: {price!r}")
        configured = (
            order_validity
            if order_validity is not None
            else (
                self._order_validity
                if self._order_validity is not None
                else folder_or_env_value(
                    _T212_DIR,
                    "T212_ORDER_VALIDITY",
                    respect_empty_env=True,
                    strip_comments=True,
                )
            )
        )
        if (validity := clean_upper_scalar(configured)) is None:
            raise SubmissionRefused("T212_ORDER_VALIDITY is mandatory for limit orders")
        if validity not in {"DAY", "GOOD_TILL_CANCEL"}:
            raise SubmissionRefused(f"T212_ORDER_VALIDITY invalid: {validity!r}")
        return self._client().place_limit_order(symbol, signed, price_f, validity=validity)

    def _sell_keeping_minimum_open(self, symbol: str) -> float:
        """The most of ``symbol`` a SELL may take and still leave open the value T212 asks for (0.0 when unknown)."""
        position = self._position(symbol) or {}
        held = safe_pos_float(position.get("quantity"), default=None)
        price = safe_pos_float(position.get("currentPrice"), default=None)
        if held is None or price is None:
            return 0.0
        scale = 10 ** _VOLUME_DECIMALS
        return math.trunc((held - self._SELL_DUST_SPEC[1] / price) * scale) / scale

    def _execute_t212_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        price: Optional[float],
        *,
        is_market: bool,
        order_validity: Optional[str] = None,
        caller: str,
    ) -> tuple[Any, Optional[str]]:
        rounded_qty = self._round_required_qty(symbol, qty, caller)
        self.require_account_cache_fresh_for_submit(symbol, side)
        try:
            send_kw: dict[str, Any] = {"market": is_market}
            if order_validity is not None:
                send_kw["order_validity"] = order_validity
            status, data = self._send_order(symbol, side, rounded_qty, price, **send_kw)
            if (
                status == 400
                and "min-opened-position-exceeded" in str(data)
                and normalize_side(side) == "SELL"
                and _ORDER_MIN <= (smaller := self._sell_keeping_minimum_open(symbol)) < rounded_qty
            ):
                # A sale of everything leaves a crumb when the share takes fewer decimals than the holding has.
                print(f"[T212] SELL {symbol} qty={rounded_qty} would leave a crumb open; retrying with qty={smaller}")
                status, data = self._send_order(symbol, side, smaller, price, **send_kw)
        except ProviderError:
            raise
        except ValueError as e:
            raise SubmissionRefused(f"{caller}({symbol}): {e}") from e
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"{caller}({symbol}): {e}") from e
        if status not in (200, 201):
            message = f"{caller}({symbol}): T212 HTTP {status}: {data}"
            if _definitive_submit_failure(status, data):
                raise SubmissionRefused(message)
            raise ProviderError(message)
        return data, extract_order_id(data)

    def place_order(self, symbol: str, side: str, price: float, qty: float,
                    force: bool = False, **kwargs):
        order_validity = kwargs.pop("order_validity", None)
        live = self._resolve_live_order_flag(kwargs)
        if not live:
            print(
                f"[T212][DRY] would place {side} {symbol} qty={qty} @ {price} "
                "(real orders disabled; set T212_LIVE_ORDERS=true)")
            return None
        try:
            print(f"[T212][LIVE] {side} {symbol} qty={qty} @ {price}")
            data, oid = self._execute_t212_order(
                symbol,
                side,
                qty,
                price,
                is_market=resolve_market_flag(force=force, **kwargs),
                order_validity=order_validity,
                caller="place_order",
            )
            self._invalidate_fills_cache(symbol)
            if isinstance(data, dict) and oid is not None and "orderId" not in data:
                data = dict(data)
                data["orderId"] = oid
            return data
        except SubmissionRefused:
            raise
        except Exception as e:  # noqa: BLE001
            return self._log_provider_balance_error("T212", "place_order", symbol, e)

    # -- StrategyExecutor contract. -------------------------------------------
    def submit_order(self, symbol: str, side: str, qty: float,
                     price: Optional[float] = None, *, market: bool = False,
                     kind: Optional[str] = None,
                     client_order_id: Optional[str] = None) -> str:
        """Place strictly for the generic engine without bypassing the live gate."""
        del kind, client_order_id
        self._require_execution_enabled("T212_LIVE_ORDERS is not true; the real order is blocked")
        data, order_id = self._execute_t212_order(
            symbol,
            side,
            qty,
            price,
            is_market=bool(_parse_bool_flag(market, False) or price is None),
            caller="submit_order",
        )
        return self._require_submitted_order_id(
            symbol, order_id, f"submit_order({symbol}): response without an id: {data}"
        )

    def order_status(self, symbol: str, order_id: str) -> OrderStatus:
        clean_oid = require_clean_order_id(order_id, f"order_status({order_id})")
        try:
            raw = self._client().get_order_status(clean_oid)
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"order_status({order_id}): {e}") from e
        if raw is False:
            raise OrderNotFound(f"order_status({order_id}): order definitively absent on venue")
        if not isinstance(raw, dict):
            raise ProviderError(f"order_status({order_id}): the order is unavailable")

        ticker = _order_ticker(raw)
        expected_symbol = clean_scalar_str(symbol) or ""
        if ticker and expected_symbol and not _t212_tickers_match(ticker, expected_symbol):
            raise ProviderError(f"order_status({order_id}): ticker {ticker!r}, expected {symbol!r}")

        venue_status = clean_upper_scalar(raw.get("status")) or ""
        try:
            classified = classify_venue_order_status(
                raw.get("status"),
                status_map=_STATUS_MAP,
                open_statuses=_OPEN_STATUSES,
            )
        except ValueError as exc:
            raise ProviderError(f"order_status({order_id}): unknown T212 status {venue_status!r}") from exc
        normalized = classified.local_status

        if any(isinstance(raw.get(k), bool) for k in ("filledQuantity", "filledValue", "fee", "commission")):
            raise ProviderError(f"order_status({order_id}): invalid fill values")
        raw_fq = raw.get("filledQuantity")
        raw_fv = raw.get("filledValue")
        raw_fee = raw.get("fee") if raw.get("fee") is not None else raw.get("commission")
        fq_f = safe_float(0.0 if raw_fq is None else raw_fq, default=None)
        fv_f = safe_float(0.0 if raw_fv is None else raw_fv, default=None)
        fee = parse_nonneg_order_field(raw_fee)
        if fq_f is None or fv_f is None or fee is None:
            raise ProviderError(f"order_status({order_id}): invalid fill values")
        filled_qty = abs(fq_f)
        cost = abs(fv_f)

        raw_fee_cur = raw.get("_feeCurrencies")
        fee_currencies = {
            cur_u
            for currency in (raw_fee_cur if isinstance(raw_fee_cur, (list, tuple, set, frozenset)) else [])
            if (cur_u := clean_upper_scalar(currency)) is not None
        }
        inst_meta = raw.get("instrument") if isinstance(raw.get("instrument"), dict) else {}
        order_currency = (
            clean_upper_scalar(inst_meta.get("currency"))
            or clean_upper_scalar(raw.get("currency"))
            or ""
        )
        if fee and order_currency and fee_currencies != {order_currency}:
            raise ProviderError(
                f"order_status({order_id}): fee {sorted(fee_currencies)} "
                f"is not in the order currency {order_currency}"
            )

        if filled_qty > 0 and cost <= 0:
            # Some legacy payloads expose execution price instead of filledValue.
            # Do not use limitPrice because it is not actual execution and distorts P&L.
            fill_price = raw.get("fillPrice") if raw.get("fillPrice") is not None else raw.get("averagePrice")
            fp_f = safe_float(fill_price, default=None)
            fp_val = abs(fp_f) if fp_f is not None else 0.0
            if safe_pos_float(fp_val, default=0.0) <= 0 or safe_pos_float(fp_val * filled_qty, default=None) is None:
                raise ProviderError(
                    f"order_status({order_id}): fill {filled_qty} without an executed cost"
                )
            cost = fp_val * filled_qty

        raw_orig = raw.get("orderedQuantity") if raw.get("orderedQuantity") is not None else raw.get("quantity")
        orig_f = safe_float(raw_orig, default=None)
        orig_qty = abs(orig_f) if orig_f is not None else None
        self._invalidate_fills_cache_on_terminal_order(
            expected_symbol or ticker, clean_oid, normalized, filled_qty
        )

        return OrderStatus(
            status=normalized,
            filled_qty=filled_qty,
            cost=cost,
            fee=fee,
            venue_status=venue_status,
            orig_qty=orig_qty,
        )

    def cancel_order(self, symbol: str, order_id: str) -> Optional[dict]:
        clean_oid = require_clean_order_id(order_id, f"cancel_order({order_id})")
        if not self.execution_enabled():
            raise ProviderError("T212_LIVE_ORDERS is not true; the real cancellation is blocked")
        cli = self._client()
        try:
            if cli.cancel_order(clean_oid):
                self._invalidate_fills_cache(symbol)
                return None
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"cancel_order({order_id}): {e}") from e

        # Transport timeouts (HTTP 0) and 429/5xx are ambiguous: our DELETE may have
        # succeeded on T212 before the response failed, so do not claim remainingQty==0.0.
        last_http_fn = getattr(cli, "last_cancel_http_status", None)
        last_http = last_http_fn() if callable(last_http_fn) else None
        if isinstance(last_http, int) and not isinstance(last_http, bool) and last_http not in (400, 404, 409, 410, 422):
            raise ProviderError(
                f"cancel_order({order_id}): T212 cancel transport/transient failure (HTTP {last_http})"
            )

        # DELETE may return 404 if the order closes between decision and cancellation.
        # Accept idempotence only after confirming a terminal status.
        try:
            terminal = self.order_status(symbol, clean_oid).status
        except ProviderError as e:
            raise ProviderError(
                f"cancel_order({order_id}): T212 did not confirm the cancellation"
            ) from e
        if terminal not in {"closed", "canceled", "expired"}:
            raise ProviderError(
                f"cancel_order({order_id}): the order is still {terminal}"
            )
        # order_status() above already invoked _invalidate_fills_cache_on_terminal_order()
        # with exact status/filled_qty/order_id, avoiding unconditional fetchtime erasure.
        # Already terminal before DELETE, so this cancel freed 0 remaining qty.
        return {"remainingQty": 0.0}

    def open_orders_by_symbol(self, symbols: Sequence[str]) -> dict[str, List[dict]]:
        """Fetch all Trading 212 active orders in ONE API call and bucket by requested ``symbols``."""
        sym_list = [clean_s for s in (symbols or ()) if (clean_s := clean_scalar_str(s)) is not None]
        if not sym_list:
            return {}
        buckets: dict[str, List[dict]] = {s: [] for s in sym_list}
        try:
            cli = self._client()
            list_fn = getattr(cli, "list_active_orders", None)
            if not callable(list_fn):
                return buckets
            raw_orders = list_fn()
            if not isinstance(raw_orders, list):
                raise ProviderError("open_orders: active orders unavailable")
            for o in raw_orders:
                if not isinstance(o, dict):
                    continue
                ticker = _order_ticker(o)
                matched = [s for s in sym_list if _t212_tickers_match(ticker, s)]
                if not matched:
                    continue
                status_u = clean_upper_scalar(o.get("status")) or "NEW"
                if status_u in _STATUS_MAP:
                    continue
                raw_qty, side = extract_broker_signed_qty_and_side(o)
                px = first_pos_float(o.get("limitPrice"), o.get("stopPrice"), o.get("price"))
                raw_exec_qty = o.get("filledQuantity") if o.get("filledQuantity") is not None else o.get("executedQty")
                oid = extract_order_id(o)
                if oid is None:
                    continue
                for sym_clean in matched:
                    buckets[sym_clean].append(
                        build_open_order_entry(
                            o,
                            order_id=oid,
                            side=side,
                            price=px,
                            orig_qty=abs(raw_qty),
                            executed_qty=abs(safe_float(raw_exec_qty, default=0.0)),
                            status=status_u,
                            extra={
                                "id": oid,
                                "symbol": sym_clean.upper(),
                                "type": clean_upper_scalar(o.get("type")) or "LIMIT",
                            },
                        )
                    )
            return buckets
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"open_orders({sym_list[0]}): {exc}") from exc

    def open_orders(self, symbol: str) -> List[dict]:
        """Return active open orders on Trading 212 matching ``symbol``."""
        if (sym_clean := clean_scalar_str(symbol)) is None:
            return []
        return self.open_orders_by_symbol([sym_clean]).get(sym_clean, [])

    def fetch_intraday_chart(
        self,
        symbol: str,
        *,
        rng: str = "5d",
        interval: str = "5m",
    ) -> tuple[Any, list]:
        md = importlib.import_module("t212.market_data")
        sym_clean = canonical_base_asset(symbol) or str(symbol or "").strip()
        return md._chart(sym_clean, rng=rng, interval=interval)

    def check_execution_auth_health(
        self,
        *,
        warn_days: float = 14.0,
        critical_days: float = 3.0,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Verify Trading 212 API credentials via one lightweight GET /equity/account/info probe."""
        del warn_days, critical_days, now_ts
        try:
            cli = self._client()
        except (CredentialConfigurationError, CredentialProfileMissingError) as exc:
            return self._auth_health_result(
                "invalid_key",
                message=(
                    f"Trading 212 API credentials are missing or incomplete ({exc}). "
                    "Verify T212_API_KEY and T212_API_SECRET in t212/.env."
                ),
            )
        except Exception as exc:  # noqa: BLE001
            return self._auth_health_result(
                "check_error", message=f"Trading 212 client initialization error: {exc}"
            )
        auth_fn = getattr(cli, "check_auth_status", None)
        if not callable(auth_fn):
            return self._auth_health_result(
                "check_error", message="Trading 212 client check_auth_status() unavailable."
            )
        try:
            status_code, info = auth_fn()
        except Exception as exc:  # noqa: BLE001
            return self._auth_health_result(
                "check_error", message=f"Trading 212 auth probe error: {exc}"
            )
        if status_code == 403 and isinstance(info, dict) and _parse_bool_flag(info.get("waf_blocked"), False):
            return self._auth_health_result(
                "check_error",
                http_status=status_code,
                message="Trading 212 auth probe hit transient Cloudflare/WAF HTTP 403.",
            )
        if status_code in (401, 403):
            return self._auth_health_result(
                "auth_failed",
                http_status=status_code,
                message=(
                    f"Trading 212 API key rejected (HTTP {status_code}). "
                    "Verify or regenerate the API key in Trading 212 Settings -> API and update t212/.env."
                ),
            )
        if status_code == 200:
            extra: dict[str, Any] = {"env": getattr(cli, "env", "")}
            if isinstance(info, dict):
                if (ccy := clean_upper_scalar(info.get("currencyCode"))) is not None:
                    extra["currency_code"] = ccy
                if info.get("id") is not None:
                    extra["account_id"] = info.get("id")
            return self._auth_health_result("ok", **extra)
        return self._auth_health_result(
            "check_error",
            http_status=status_code,
            message=f"Trading 212 auth probe returned HTTP {status_code} (transient/rate-limited).",
        )

    def pair_precision(self, symbol: str) -> Optional[PairPrecision]:
        if (sym_clean := clean_scalar_str(symbol)) is None:
            return None
        # The live client rounds price and quantity to two decimals. Metadata does
        # not publish tickSize/minQty, so the contract reflects actual mechanics.
        return PairPrecision(
            price_decimals=_PRICE_DECIMALS,
            volume_decimals=_VOLUME_DECIMALS,
            order_min=_ORDER_MIN,
            base_asset=sym_clean,
        )
