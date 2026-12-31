# market_api.py
"""Multi-venue facade for market data, account reads, and order mechanics.

Symbol routing selects the first provider that claims a symbol and falls back to
the first configured provider (``BinanceProvider``). ``Instrument`` uses the name
registry for explicit venue routing when a symbol alone is ambiguous.

``place_order`` and ``submit_order`` dispatch directly to adapter mechanics and
live-order gates. ``place`` constructs an ``Instrument`` and runs the shared policy
pipeline before those mechanics. Concrete venue SDKs remain lazy inside their
respective ``*_provider.py`` modules so ``cacheManager`` can import this facade
without creating import cycles.
"""
import math
import time
from collections import OrderedDict
from typing import Any, Callable, List, Optional

import botcore
from botcore import (
    _parse_bool_flag,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_price,
    extract_order_qty,
    extract_order_side,
    extract_timestamp_ms,
    lru_dict_put,
    normalize_side,
    require_buy_sell_side,
    require_finite_float,
    require_pos_float,
    safe_int,
    safe_nonneg_float,
    safe_pos_float,
    safe_pos_int,
)
from cachepaths import (
    ensure_equity_suffix,
    ensure_quote_suffix,
    get_cachedb_dir,
    has_crypto_quote_suffix,
    has_equity_suffix,
    is_fiat_quote_pair,
    is_usd_stablecoin_pair,
    normalize_venue_name,
    symbol_quote_asset,
)
from instrument_registry import canonical_display_symbol, is_equity_symbol, resolve_kraken_tokenized_pair, venue_for_symbol
import pricewindow as pw
from . import order_id_context as rc
from .base import MarketDataProvider
from .ohlc_bar_archive import load_ohlc_archive_dataset, load_ohlc_archive_points
from .order_ledger import OrderEventType, get_default_ledger_writer
from .order_ohlc_utils import (  # noqa: F401
    filter_and_normalize_open_orders,
    iter_expired_open_order_ids,
    require_clean_order_id,
    require_int_order_id,
)
from .quantity import resolve_assets
from .ohlc_utils import ProviderError
from .strategy_executor import (
    OrderReconciliationCapabilities,
    OrderStatus,
    PairPrecision,
    reconciliation_capabilities_of,
)
from market_regime import (
    MarketRegimeContext,
    MarketRegimeDecision,
    MarketRegimeEvaluator,
    MarketRegimeResolution,
    MarketRegimeService,
)

from .binance_provider import (  # noqa: F401
    BinanceProvider,
    _allorders,
    _bapi,
    _get_allorders,
    _get_bapi,
)


def resolve_runtime_market_regime_snapshot(symbol: str, now=None, mgr=None):
    """Read the optional short-trend snapshot from ``mgr`` or the process SSOT short-trend manager."""
    try:
        if clean_scalar_str(symbol) is None:
            return None
        if now is not None and botcore.normalize_epoch_sec(now, default=None) is None:
            return None
        mgr = MarketDataProvider.get_ssot_short_trend_manager() if mgr is None else mgr
        if mgr is None:
            return None
        fw = safe_pos_float(pw.fast_trend_window_for_symbol(symbol), default=None)
        live_fn = getattr(mgr, "get_short_trend_for_window", None)
        tried_live_window = False
        # Live-reader compute processes (such as tradeall) maintain live Cache24 buffers in RAM
        # without running the writer's periodic dynamic-window publisher, so snap["dynamic"]
        # seeded from disk at startup becomes stale. Resolve directly from the live O(1) buffer.
        if (
            fw is not None
            and isinstance(getattr(mgr, "_cache24_managers", None), dict)
            and not botcore._parse_bool_flag(getattr(mgr, "writer", False), False)
            and callable(live_fn)
        ):
            tried_live_window = True
            if isinstance((live_w := live_fn(symbol, fw, now=now)), dict):
                return live_w
        snap_fn = getattr(mgr, "get_fresh_snapshot", None)
        snap = snap_fn(symbol, now=now) if callable(snap_fn) else None
        resolved = pw.resolve_dynamic_trend_snapshot(snap, symbol)
        if fw is not None:
            eff_now = botcore.resolve_now_ts(now)
            max_age = botcore.SHORT_TREND_FRESHNESS_MAX_AGE_SEC  # The bound the short-trend manager itself uses.
            w_ts = (
                botcore.extract_timestamp_s(resolved, default=None)
                if isinstance(resolved, dict)
                else None
            )
            is_dyn_fresh = (
                isinstance(resolved, dict)
                and resolved is not snap
                and w_ts is not None
                and botcore._is_fresh_obs_ts(w_ts, eff_now, max_age)
            )
            if not is_dyn_fresh:
                if not tried_live_window and callable(live_fn):
                    if isinstance((live_w := live_fn(symbol, fw, now=now)), dict):
                        return live_w
                if resolved is not snap:
                    return None
        return resolved
    except Exception:
        return None


_runtime_market_regime_snapshot = resolve_runtime_market_regime_snapshot


class MarketApi:
    """Route each symbol to the first provider that claims it.

    Fall back to the first configured provider, Binance, and memoize routes. The
    get_current_price signature matches bapi, making this a drop-in data facade.
    """

    def __init__(
        self,
        providers: List[MarketDataProvider],
        *,
        regime_service: Optional[MarketRegimeService] = None,
        regime_snapshot_resolver: Optional[Callable] = None,
    ):
        if not providers:
            raise ValueError("MarketApi: the provider list cannot be empty")
        self._providers: List[MarketDataProvider] = list(providers)
        self._route: dict = {}   # Lock-free, idempotent symbol-to-provider memoization.
        # Name registry enables explicit venue routing for Instrument rather than
        # guessing via supports_symbol. It does not alter symbol routing below.
        self._by_name: dict = {p.name.lower(): p for p in self._providers}
        self._regime_service = regime_service or MarketRegimeService()
        self._regime_snapshot_resolver = regime_snapshot_resolver
        self.stop: bool = False

    def _resolve_routed_or_named_provider(self, symbol_or_asset: str, provider_name=None):
        if provider_name is None:
            return self._provider_for(symbol_or_asset)
        provider = self.provider_by_name(provider_name)
        if provider is None:
            raise ValueError(f"Unknown provider: {provider_name!r}")
        return provider

    @staticmethod
    def _validate_provider_symbol(provider: Any, symbol: str) -> Any:
        validate_fn = getattr(provider, "validate_symbol", None)
        if callable(validate_fn):
            validate_fn(symbol)
        return provider

    def _provider_explicit_or_routed(self, symbol: str, provider_name=None):
        return self._validate_provider_symbol(
            self._resolve_routed_or_named_provider(symbol, provider_name),
            symbol,
        )

    def _call_optional_provider_method(
        self,
        symbol: str,
        provider_name: Any,
        method_name: str,
        *args: Any,
        default: Any = None,
        **kwargs: Any,
    ) -> Any:
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        fn = getattr(provider, method_name, None)
        return fn(*args, **kwargs) if callable(fn) else default

    def _provider_for(self, symbol: str) -> MarketDataProvider:
        if isinstance(symbol, bool) or not isinstance(symbol, str):
            return self._providers[0]
        sym_clean = symbol.strip()
        provider = self._route.get(symbol) or (self._route.get(sym_clean) if sym_clean else None)
        if provider is not None:
            return provider
        had_error = False
        for candidate in self._providers:
            try:
                if candidate.supports_symbol(sym_clean or symbol):
                    self._route[symbol] = candidate
                    if sym_clean:
                        self._route[sym_clean] = candidate
                    return candidate
            except Exception:
                had_error = True
                continue
        # Behavior-preserving default: first configured provider.
        # Do not permanently memoize the fallback when a candidate raised a transient error.
        default = self._providers[0]
        if not had_error:
            self._route[symbol] = default
        return default

    def get_current_price(
        self, symbol: str, *, provider_name=None, prefer_public_extended: bool = False,
    ) -> Optional[float]:
        """Read a quote through explicit venue routing when it is configured."""
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        if _parse_bool_flag(prefer_public_extended, False):
            pub_fn = getattr(provider, "fetch_public_market_price_usd", None)
            if callable(pub_fn):
                if (pub_px := safe_pos_float(pub_fn(symbol), default=None)) is not None:
                    return pub_px
        return provider.get_current_price(symbol)

    def get_price_history(
        self, symbol: str, lookback_h: float, *, provider_name=None,
    ) -> Optional[List]:
        return self._provider_explicit_or_routed(symbol, provider_name).get_price_history(symbol, lookback_h)

    def ohlc_closes(
        self, symbol: str, interval_min: int, *, provider_name=None,
    ) -> list[float]:
        return self._call_optional_provider_method(
            symbol, provider_name, "ohlc_closes", symbol, interval_min, default=[]
        )

    @staticmethod
    def _parse_ohlc_range_days(range_spec: Any) -> Optional[int]:
        """Parse Yahoo-style OHLC range tokens (``60d``, ``6mo``, ``2y``, ``48h``) into positive lookback days."""
        token = (clean_scalar_str(range_spec) or "").lower()
        if not token:
            return None
        for suffix, mult in (("mo", 30.5), ("y", 365.25), ("d", 1.0), ("h", 1.0 / 24.0)):
            if token.endswith(suffix):
                qty = safe_pos_float(token[: -len(suffix)], default=None)
                return max(1, math.ceil(qty * mult)) if qty is not None else None
        return None

    @staticmethod
    def _archive_symbol_candidates(symbol: str, providers: Any = ()) -> list[str]:
        raw = str(symbol or "").strip()
        if not raw:
            return []
        cands: list[str] = []

        def _add(val: str) -> None:
            v = str(val or "").strip()
            if v and v not in cands:
                cands.append(v)

        _add(raw)
        disp = canonical_display_symbol(raw)
        if disp:
            _add(disp)
        tok_sym, is_tok = resolve_kraken_tokenized_pair(raw)
        if is_tok and tok_sym:
            _add(tok_sym)
        if raw.startswith("@"):
            for prov in providers or ():
                for base_tok, spot_code in prov.KNOWN_SPOT_PAIRS.items():
                    if str(spot_code or "").strip() == raw and base_tok:
                        _add(ensure_quote_suffix(str(base_tok).strip().upper(), "USDC"))
                        _add(ensure_quote_suffix(str(base_tok).strip().upper(), "USD"))
        elif not is_tok and not has_crypto_quote_suffix(raw):
            if not is_equity_symbol(raw):
                _add(ensure_quote_suffix(raw, "USDC"))
                _add(ensure_quote_suffix(raw, "USD"))
            if not has_equity_suffix(raw):
                _add(ensure_equity_suffix(raw))
        return cands

    def fetch_ohlc_candles(
        self,
        symbol: str,
        interval: Any = 60,
        *,
        drop_incomplete: bool = True,
        provider_name=None,
        cache_dir: Optional[str] = None,
        use_archive: bool = True,
        **kwargs: Any,
    ) -> List[dict]:
        """Return historical OHLC bar dictionaries (archive-first when fresh & covered, else venue REST)."""
        eff_drop = _parse_bool_flag(drop_incomplete, True)
        if (
            _parse_bool_flag(use_archive, True)
            and (cache_dir is not None or botcore.is_shared_disk_cache_enabled())
            and kwargs.get("end_ms") is None
            and not kwargs.get("start_ms")
        ):
            eff_cache_dir = cache_dir or get_cachedb_dir()
            lb_days = safe_pos_int(kwargs.get("lookback_days"), default=None)
            if lb_days is None and (lb_h := safe_pos_float(kwargs.get("lookback_hours"), default=None)) is not None:
                lb_days = max(1, math.ceil(lb_h / 24.0))
            raw_range = kwargs.get("range_")
            range_supported = True
            if lb_days is None and raw_range is not None:
                lb_days = self._parse_ohlc_range_days(raw_range)
                range_supported = lb_days is not None
            if range_supported:
                is_eq_any = is_equity_symbol(symbol)
                exp_src_pref: Optional[str] = None
                if provider_name is not None:
                    prov_obj = self._resolve_routed_or_named_provider(symbol, provider_name)
                    exp_src_pref = (
                        "yahoo"
                        if prov_obj._ASSET_SCOPE == "equities"
                        else normalize_venue_name(provider_name)
                    )
                for cand in self._archive_symbol_candidates(symbol, providers=self._providers):
                    is_eq = is_eq_any or is_equity_symbol(cand)
                    cached = load_ohlc_archive_dataset(
                        eff_cache_dir,
                        cand,
                        interval,
                        lookback_days=lb_days,
                        drop_incomplete=eff_drop,
                        require_contiguous=not is_eq,
                        allow_market_closed_stale=is_eq,
                        expected_source_prefix=exp_src_pref,
                    )
                    if cached:
                        return cached
        return self._resolve_routed_or_named_provider(symbol, provider_name).fetch_ohlc_candles(
            symbol,
            interval,
            drop_incomplete=eff_drop,
            **kwargs,
        )

    def fetch_intraday_chart(
        self,
        symbol: str,
        *,
        rng: str = "5d",
        interval: str = "5m",
        provider_name=None,
    ) -> tuple[Any, list]:
        """Return ``(meta, bars)`` intraday chart data routed through the target venue provider."""
        if provider_name is not None or self.supports_symbol(symbol):
            provider = self._provider_explicit_or_routed(symbol, provider_name)
        else:
            eq_prov = next((c for c in self._providers if c._ASSET_SCOPE == "equities"), None)
            provider = self._validate_provider_symbol(eq_prov or self._provider_for(symbol), symbol)
        return provider.fetch_intraday_chart(
            symbol,
            rng=rng,
            interval=interval,
        )

    def fetch_historical_ohlc_points(
        self,
        symbol: str,
        days: int,
        interval: str = "1h",
        *,
        cache_dir: Optional[str] = None,
        use_archive: bool = True,
    ) -> list[tuple[float, float]]:
        """Return historical ``(epoch_sec, close_price)`` OHLC points (archive-first when fresh, else venue REST)."""
        sym_u = clean_upper_scalar(symbol)
        days_i = safe_pos_int(days, default=None)
        if not sym_u or days_i is None:
            return []
        is_eq = is_equity_symbol(sym_u)
        if _parse_bool_flag(use_archive, True) and (cache_dir is not None or botcore.is_shared_disk_cache_enabled()):
            eff_cache_dir = cache_dir or get_cachedb_dir()
            for cand in self._archive_symbol_candidates(symbol, providers=self._providers):
                pts_cached = load_ohlc_archive_points(
                    eff_cache_dir,
                    cand,
                    interval,
                    lookback_days=days_i,
                    drop_incomplete=False,
                    allow_market_closed_stale=is_eq or is_equity_symbol(cand),
                )
                if pts_cached:
                    return pts_cached
        tok_sym, is_tok = (("", False) if is_eq else resolve_kraken_tokenized_pair(symbol))
        target_scope = "equities" if is_eq else "crypto"
        query_sym = sym_u if is_eq else (tok_sym if is_tok else symbol)
        tok_venue = venue_for_symbol(query_sym, default="") if is_tok else ""
        candidates = sorted(
            (
                prov
                for prov in self._providers
                if prov._ASSET_SCOPE == target_scope
                and prov._HISTORICAL_OHLC_PRIORITY is not None
                and (
                    not is_tok
                    or prov._SUPPORTS_TOKENIZED_ASSETS
                    or (bool(tok_venue) and normalize_venue_name(prov) == tok_venue)
                )
            ),
            key=lambda prov: safe_int(prov._HISTORICAL_OHLC_PRIORITY, default=999),
        )
        if not candidates:
            return []
        pts = candidates[0].fetch_historical_ohlc_points(query_sym, days_i, interval=interval)
        if not is_eq and not is_tok and len(pts) < 50 and len(candidates) > 1 and botcore.is_live_network_backfill_enabled():
            for fallback_prov in candidates[1:]:
                try:
                    fb_pts = fallback_prov.fetch_historical_ohlc_points(query_sym, days_i, interval=interval)
                    if len(fb_pts) >= 50:
                        pts = fb_pts
                        break
                except Exception:
                    pass
        return pts

    # -- Account routing by symbol/asset, normalized by provider. ---------------
    def free_balance(self, asset: str, *, provider_name=None) -> Optional[float]:
        """Return free balance for asset from its routed or explicitly named provider."""
        return self._resolve_routed_or_named_provider(asset, provider_name).free_balance(asset)

    @staticmethod
    def _dispatch_with_cache_flags(
        fn: Any,
        *args: Any,
        authoritative: bool = False,
        publish_cache: bool = False,
    ) -> List[dict]:
        auth_b = bool(_parse_bool_flag(authoritative, False))
        pub_b = bool(_parse_bool_flag(publish_cache, False))
        if auth_b or pub_b:
            return fn(*args, authoritative=auth_b, publish_cache=pub_b)
        return fn(*args)

    def get_orders(
        self,
        symbol: str,
        side: Optional[str],
        since_s: float,
        *,
        provider_name=None,
        authoritative: bool = False,
        publish_cache: bool = False,
    ) -> List[dict]:
        return self._dispatch_with_cache_flags(
            self._provider_explicit_or_routed(symbol, provider_name).get_orders,
            symbol,
            side,
            since_s,
            authoritative=authoritative,
            publish_cache=publish_cache,
        )

    def get_trades(
        self,
        symbol: str,
        since_s: float,
        *,
        provider_name=None,
        authoritative: bool = False,
        publish_cache: bool = False,
    ) -> List[dict]:
        return self._dispatch_with_cache_flags(
            self._provider_explicit_or_routed(symbol, provider_name).get_trades,
            symbol,
            since_s,
            authoritative=authoritative,
            publish_cache=publish_cache,
        )

    def get_trade_orders(
        self,
        order_type: Optional[str],
        symbol: str,
        max_age_seconds: float,
        *,
        provider_name=None,
    ) -> List[dict]:
        """Return recent fill rows from the routed venue provider."""
        return self._provider_explicit_or_routed(symbol, provider_name).get_trade_orders(
            order_type, symbol, max_age_seconds
        )

    def position_cost_basis(self, symbol: str, held_qty: float, since_s: float, *,
                            provider_name=None) -> Optional[float]:
        return self._provider_explicit_or_routed(symbol, provider_name).position_cost_basis(symbol, held_qty, since_s)

    def latest_fill_price(self, symbol: str, side: str, since_s: float, *,
                          provider_name=None, min_notional=None,
                          max_notional=None) -> Optional[float]:
        """Return the newest normalized fill without a Binance-specific API."""
        side = normalize_side(side)
        if not side:
            raise ValueError("side must be BUY or SELL")
        since_s = require_pos_float(since_s, "since_s")

        def _opt_nonneg(val: Any, name: str) -> Optional[float]:
            if val is None:
                return None
            res = safe_nonneg_float(val, default=None)
            if res is None:
                raise ValueError(f"{name} must be finite and non-negative")
            return res

        min_value = _opt_nonneg(min_notional, "min_notional")
        max_value = _opt_nonneg(max_notional, "max_notional")
        if min_value is not None and max_value is not None and min_value > max_value:
            raise ValueError("min_notional cannot exceed max_notional")
        now_ms = time.time() * 1000.0
        cutoff_ms = now_ms - since_s * 1000.0
        candidates = []
        for trade in self.get_trades(
                symbol, since_s, provider_name=provider_name) or []:
            if extract_order_side(trade) != side:
                continue
            timestamp = safe_nonneg_float(extract_timestamp_ms(trade, default=0), default=0.0) or 0.0
            if 0 < timestamp < 10_000_000_000:  # Seconds to milliseconds.
                timestamp *= 1000.0
            price = extract_order_price(trade, default=0.0)
            qty = extract_order_qty(trade, default=0.0)
            if (timestamp < cutoff_ms or timestamp > now_ms + 60_000 or
                    price <= 0 or qty <= 0):
                continue
            notional = safe_pos_float(price * qty, default=None)
            if notional is None:
                continue
            if min_value is not None and notional < min_value:
                continue
            if max_value is not None and notional > max_value:
                continue
            candidates.append((timestamp, price))
        return max(candidates)[1] if candidates else None

    def reconciliation_capabilities(
            self, symbol: str, *, provider_name=None
    ) -> OrderReconciliationCapabilities:
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        return reconciliation_capabilities_of(provider)

    def _require_reconciliation_method(
        self, symbol: str, provider_name, cap_attr: str, method_name: str,
    ):
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        if not getattr(reconciliation_capabilities_of(provider), cap_attr, False):
            raise ProviderError(f"{provider.name}: {method_name} is unsupported")
        method = getattr(provider, method_name, None)
        if not callable(method):
            raise ProviderError(f"{provider.name}: declared {method_name} is missing")
        return provider, method

    def open_orders(self, symbol: str, *, provider_name=None) -> List[dict]:
        _provider, method = self._require_reconciliation_method(
            symbol, provider_name, "list_open_orders", "open_orders"
        )
        return method(symbol)

    def order_by_client_id(self, symbol: str, client_order_id: str, *,
                           provider_name=None):
        """Return a native order found by deterministic client ID, or ``None``.

        This narrow recovery hook lets persistent callers reconcile an ambiguous
        submit without guessing from balances or submitting a duplicate.
        """
        provider, method = self._require_reconciliation_method(
            symbol, provider_name, "lookup_by_client_order_id", "order_by_client_id"
        )
        clean_coid = (
            clean_order_id(client_order_id)
            if isinstance(client_order_id, (str, int)) and not isinstance(client_order_id, bool)
            else None
        )
        if clean_coid is None:
            raise ProviderError(f"{provider.name}: invalid client_order_id")
        return method(symbol, clean_coid)

    @staticmethod
    def _clean_order_id_arg(order_id: Any, provider_name: str) -> str:
        return require_clean_order_id(order_id, provider_name, msg_suffix="invalid order_id")

    def order_status(self, symbol: str, order_id: str, *,
                     provider_name=None) -> OrderStatus:
        """Return venue-neutral status; lookup failures remain fail-closed."""
        provider, method = self._require_reconciliation_method(
            symbol, provider_name, "status_by_order_id", "order_status"
        )
        oid_str = self._clean_order_id_arg(order_id, provider.name)
        try:
            status = method(symbol, oid_str)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"{provider.name}: invalid order status for {order_id}: {exc}"
            ) from exc
        if not isinstance(status, OrderStatus):
            raise ProviderError(
                f"{provider.name}: order_status returned {type(status).__name__}")
        return status

    def cancel_order(self, symbol: str, order_id: str, *, provider_name=None) -> Optional[dict]:
        """Cancel through the provider-neutral adapter contract; return the venue cancel payload when the adapter exposes one."""
        provider, method = self._require_reconciliation_method(
            symbol, provider_name, "cancel_by_order_id", "cancel_order"
        )
        oid_str = self._clean_order_id_arg(order_id, provider.name)
        ledger = get_default_ledger_writer()
        ledger.record_event(
            OrderEventType.CANCEL_REQ,
            venue=provider.name,
            symbol=symbol,
            vid=oid_str,
            src="market_api",
        )
        try:
            cancel_res = method(symbol, oid_str)
        except Exception as exc:
            ledger.record_event(
                OrderEventType.CANCEL_FAILED,
                venue=provider.name,
                symbol=symbol,
                vid=oid_str,
                reason=f"{exc.__class__.__name__}: {exc}",
                src="market_api",
            )
            raise
        ledger.record_event(
            OrderEventType.CANCEL_ACK,
            venue=provider.name,
            symbol=symbol,
            vid=oid_str,
            src="market_api",
        )
        return cancel_res if isinstance(cancel_res, dict) else None

    def reduce_order(
        self, symbol: str, order_id: str, qty: float, *, client_order_id: str, reason: str, provider_name=None
    ) -> None:
        """Reduce the total quantity of one resting order to ``qty`` in place and journal it; raises ``ProviderError``
        where the venue cannot or refuses, and the order is then unchanged."""
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        oid_str = self._clean_order_id_arg(order_id, provider.name)
        provider.reduce_order(symbol, oid_str, qty, client_order_id=client_order_id)
        get_default_ledger_writer().record_event(
            OrderEventType.SCALED, venue=provider.name, symbol=symbol, vid=oid_str, qty=qty, scale_reason=reason,
            src="market_api",
        )

    def _validate_open_order_side_and_symbol(
        self, order_type: str, symbol: str, *, provider_name=None
    ) -> str:
        side = require_buy_sell_side(order_type, name="order_type")
        if clean_scalar_str(symbol) is None:
            raise ValueError(f"Invalid symbol '{symbol}'.")
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        validate_open_fn = getattr(provider, "validate_open_order_symbol", None)
        if callable(validate_open_fn):
            validate_open_fn(symbol)
        return side

    def get_open_orders(
        self,
        order_type: str,
        symbol: str,
        *,
        strict: bool = False,
        allowed_owners=None,
        provider_name=None,
    ) -> dict:
        """Return venue-normalized open orders keyed by scalar order ID for ``order_type``."""
        strict_flag = _parse_bool_flag(strict, False)
        side = self._validate_open_order_side_and_symbol(
            order_type, symbol, provider_name=provider_name
        )
        sym_clean = canonical_display_symbol(symbol, venue=provider_name) or symbol.strip().upper()
        try:
            eff_prov = clean_scalar_str(provider_name)
            if eff_prov is None:
                try:
                    eff_prov = clean_scalar_str(
                        getattr(self._provider_explicit_or_routed(sym_clean, provider_name=provider_name), "name", None)
                    )
                except Exception:
                    eff_prov = None
            open_list = self.open_orders(sym_clean, provider_name=provider_name)
            return filter_and_normalize_open_orders(
                open_list,
                side,
                allowed_owners=allowed_owners,
                rc_mod=rc,
                owner_map_fn=lambda: MarketDataProvider.get_accepted_retry_order_owner_map(provider_name=eff_prov),
            )
        except Exception as exc:
            print(f"Error getting open {side} orders: {exc}")
            if strict_flag:
                raise
            return {}

    def _cancel_open_order_and_resolve(
        self, symbol: str, order_id: Any, *, provider_name=None
    ) -> bool:
        try:
            res = self.cancel_order(symbol, order_id, provider_name=provider_name)
            if res is False:
                return False
        except Exception as exc:
            print(f"Error canceling order {order_id}: {exc}")
            return False
        try:
            eff_prov = clean_scalar_str(provider_name)
            if eff_prov is None:
                try:
                    eff_prov = clean_scalar_str(
                        getattr(self._provider_explicit_or_routed(symbol, provider_name=provider_name), "name", None)
                    )
                except Exception:
                    eff_prov = None
            MarketDataProvider.resolve_accepted_retry_order(symbol, order_id, provider_name=eff_prov)
        except Exception:
            pass
        return True

    def cancel_open_orders(
        self,
        order_type: str,
        symbol: str,
        allowed_owners=None,
        *,
        provider_name=None,
    ) -> None:
        """Cancel all open ``order_type`` orders for ``symbol`` matching ``allowed_owners``."""
        side = self._validate_open_order_side_and_symbol(
            order_type, symbol, provider_name=provider_name
        )
        try:
            open_map = self.get_open_orders(
                side, symbol, allowed_owners=allowed_owners, provider_name=provider_name
            )
            for order_id in open_map:
                self._cancel_open_order_and_resolve(symbol, order_id, provider_name=provider_name)
        except Exception as exc:
            print(f"Error cancelling orders for {symbol}: {exc}")

    def cancel_expired_orders(
        self,
        order_type: str,
        symbol: str,
        expire_time: float,
        allowed_owners=None,
        *,
        provider_name=None,
    ) -> None:
        """Cancel open ``order_type`` orders for ``symbol`` older than ``expire_time`` seconds."""
        side = self._validate_open_order_side_and_symbol(
            order_type, symbol, provider_name=provider_name
        )
        if (expire_val := safe_pos_float(expire_time, default=None)) is None:
            return
        if not (open_map := self.get_open_orders(side, symbol, allowed_owners=allowed_owners, provider_name=provider_name)):
            return
        current_time = safe_pos_float(time.time(), default=0.0) or 0.0
        for order_id in iter_expired_open_order_ids(open_map, expire_val, current_time_sec=current_time):
            self._cancel_open_order_and_resolve(symbol, order_id, provider_name=provider_name)

    def tracked_order_lifecycle(self, *, provider_name: str, venue=None,
                                missing_confirmations=2,
                                retry_on_lookup_error=False,
                                max_age_seconds=None, audit=None,
                                clock=time.time):
        """Build the persistent lifecycle companion for synchronous ``place``.

        Persistence remains strategy-owned and is supplied to each lifecycle call;
        this facade supplies provider-neutral lookup/status/cancel routing.
        """
        lifecycle_cls = MarketDataProvider.resolve_tracked_order_lifecycle_class()
        return lifecycle_cls(
            self,
            provider_name=provider_name,
            venue=venue,
            missing_confirmations=missing_confirmations,
            retry_on_lookup_error=retry_on_lookup_error,
            max_age_seconds=max_age_seconds,
            audit=audit,
            clock=clock,
        )

    def _regime_service_for(self, strength_threshold=None):
        service = self._regime_service
        if strength_threshold is None:
            return service
        evaluator = MarketRegimeEvaluator(strength_threshold)
        base_eval = getattr(service, "evaluator", None)
        if base_eval is not None and evaluator.strength_threshold == getattr(base_eval, "strength_threshold", None):
            return service
        cache = getattr(self, "_threshold_regime_services", None)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            self._threshold_regime_services = cache
        key = (
            evaluator.strength_threshold,
            service.cache_ttl_sec,
            service.negative_cache_ttl_sec,
            service.cache_max,
            service.clock,
        )
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached
        created = MarketRegimeService(
            evaluator.strength_threshold,
            cache_ttl_sec=service.cache_ttl_sec,
            negative_cache_ttl_sec=service.negative_cache_ttl_sec,
            cache_max=service.cache_max,
            clock=service.clock,
        )
        lru_dict_put(cache, key, created, 32)
        return created

    def market_regime_context(
        self,
        symbol: str,
        *,
        provider_name=None,
        snapshot=None,
        use_runtime_snapshot=True,
        snapshot_source="snapshot",
        snapshot_max_age_seconds=None,
        ohlc_max_age_seconds=None,
        strength_threshold=None,
        allow_fallback=True,
        now=None,
        trend_duration_seconds=0.0,
    ) -> MarketRegimeContext:
        """Resolve one reusable short-horizon context at the composition root."""
        evaluated_at = time.time() if now is None else require_finite_float(now, "now")
        use_runtime_snapshot = _parse_bool_flag(use_runtime_snapshot, True)
        allow_fallback = _parse_bool_flag(allow_fallback, True)
        if snapshot_max_age_seconds is None:
            snapshot_max_age_seconds = (
                self._regime_service.default_snapshot_max_age_seconds())
        if (
            snapshot is None
            and use_runtime_snapshot
            and self._regime_snapshot_resolver is not None
        ):
            try:
                snapshot = self._regime_snapshot_resolver(
                    symbol, now=evaluated_at)
            except Exception:
                snapshot = None
        resolution = self.market_regime_resolution(
            symbol,
            provider_name=provider_name,
            horizon="short",
            snapshot=snapshot,
            snapshot_source=snapshot_source,
            snapshot_max_age_seconds=snapshot_max_age_seconds,
            ohlc_max_age_seconds=ohlc_max_age_seconds,
            strength_threshold=strength_threshold,
            allow_fallback=allow_fallback,
            now=evaluated_at,
        )
        provider_str = clean_scalar_str(provider_name)
        if not provider_str:
            try:
                p_obj = self._provider_explicit_or_routed(symbol, provider_name)
                provider_str = p_obj.name if p_obj is not None else None
            except Exception:
                provider_str = None
        return MarketRegimeContext.from_decision(
            resolution.decision,
            evaluated_at=evaluated_at,
            symbol=symbol,
            provider=provider_str,
            trend_duration_seconds=trend_duration_seconds,
        )

    def market_regime_resolution(
        self,
        symbol: str,
        *,
        provider_name=None,
        horizon="short",
        interval_min=None,
        window_seconds=None,
        snapshot=None,
        snapshot_source="snapshot",
        snapshot_max_age_seconds=None,
        ohlc_max_age_seconds=None,
        strength_threshold=None,
        allow_fallback=True,
        include_alternates=False,
        role=None,
        now=None,
    ) -> MarketRegimeResolution:
        """Return the selected decision and every source examined for its horizon."""
        service = self._regime_service_for(strength_threshold)
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        return service.resolve_with_evidence(
            provider,
            symbol,
            horizon=horizon,
            interval_min=interval_min,
            window_seconds=window_seconds,
            snapshot=snapshot,
            snapshot_source=snapshot_source,
            snapshot_max_age_seconds=snapshot_max_age_seconds,
            ohlc_max_age_seconds=ohlc_max_age_seconds,
            allow_fallback=allow_fallback,
            include_alternates=include_alternates,
            role=role,
            now=now,
        )

    def market_regime(self, symbol: str, *, provider_name=None, horizon="short",
                      interval_min=None, window_seconds=None, snapshot=None,
                      snapshot_source="snapshot", snapshot_max_age_seconds=None,
                      ohlc_max_age_seconds=None, strength_threshold=None,
                      allow_fallback=True) -> MarketRegimeDecision:
        """Return a common regime with explicit horizon and source fallback."""
        return self.market_regime_resolution(
            symbol, provider_name=provider_name, horizon=horizon,
            interval_min=interval_min, window_seconds=window_seconds,
            snapshot=snapshot, snapshot_source=snapshot_source,
            snapshot_max_age_seconds=snapshot_max_age_seconds,
            ohlc_max_age_seconds=ohlc_max_age_seconds,
            strength_threshold=strength_threshold, allow_fallback=allow_fallback,
        ).decision

    def preflight_order(self, symbol: str, side: str, qty: float,
                        price=None, *, market: bool = False,
                        kind: Optional[str] = None, provider_name=None) -> Any:
        """Validate routed venue state before cancellation or submission."""
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        return provider.preflight_order(symbol, side, qty, price, market=market, kind=kind)

    def order_filter_refusal(
        self, symbol: str, side: str, price: float, qty: float, *,
        market: bool = False, enforce_business_minimum: bool = True, provider_name=None,
    ) -> Optional[str]:
        """Return a routed deterministic venue-filter refusal, if any."""
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        return provider.order_filter_refusal(
            symbol, side, price, qty, market=market, enforce_business_minimum=enforce_business_minimum
        )

    def pair_precision(self, symbol: str, provider_name=None) -> Optional[PairPrecision]:
        return self._call_optional_provider_method(symbol, provider_name, "pair_precision", symbol, default=None)

    def min_order_qty(self, symbol: str, provider_name=None) -> float:
        return self._call_optional_provider_method(symbol, provider_name, "min_order_qty", symbol, default=0.0)

    def round_quantity(self, symbol: str, qty: float, provider_name=None) -> float:
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        fn = getattr(provider, "round_quantity", None) or getattr(provider, "round_amount", None)
        return fn(symbol, qty) if callable(fn) else safe_pos_float(qty, default=0.0)

    round_amount = round_quantity

    def round_price(self, symbol: str, price: float, provider_name=None) -> float:
        return self._call_optional_provider_method(
            symbol, provider_name, "round_price", symbol, price, default=safe_pos_float(price, default=0.0)
        )

    def price_tick_size(self, symbol: str, reference_price: Optional[float] = None, provider_name=None) -> float:
        raw = self._call_optional_provider_method(
            symbol, provider_name, "price_tick_size", symbol, reference_price=reference_price, default=0.0
        )
        return safe_nonneg_float(raw, default=0.0)

    def place_order(self, symbol: str, side: str, price: float, qty: float,
                    force: bool = False, **kwargs):
        # Mechanics-only provider dispatch without guards. Real placement must use
        # guarded .place(); this remains for internal and dry-run cases.
        provider_name = kwargs.pop("provider_name", None)
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        if _parse_bool_flag(force, False) and "force" not in kwargs:
            kwargs["force"] = True
        return provider.place_order(symbol, side, price, qty, **kwargs)

    def submit_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        price: Optional[float] = None,
        *,
        market: bool = False,
        kind: Optional[str] = None,
        client_order_id: Optional[str] = None,
        provider_name=None,
        **kwargs,
    ) -> str:
        """Route strict ``StrategyExecutor`` order submission to the target venue adapter."""
        provider = self._provider_explicit_or_routed(symbol, provider_name)
        return provider.submit_order(
            symbol,
            side,
            qty,
            price=price,
            market=market,
            kind=kind,
            client_order_id=client_order_id,
            **kwargs,
        )

    def place(self, symbol: str, side: str, price: float, qty: Optional[float] = None,
              base: Optional[str] = None, quote: Optional[str] = None, **kwargs):
        """Place through the single guarded proxy using a temporary Instrument.

        Run the complete provider-agnostic policy pipeline with provider hooks.
        This replaces direct legacy smart/safe placement calls. Derive base and
        quote from the symbol when absent.
        """
        inst_cls = MarketDataProvider.resolve_instrument_class()
        explicit_provider_name = kwargs.pop("provider_name", None)
        inst_params = kwargs.pop("params", None)
        provider = self._provider_explicit_or_routed(
            symbol, explicit_provider_name)
        prov_name = provider.name
        base = clean_scalar_str(base)
        quote = clean_scalar_str(quote)
        if inst_params is None:
            spec = MarketDataProvider.resolve_venue_instrument_spec(prov_name, symbol)
            if spec is not None:
                inst_params = dict(spec.params or {})
                base = base or clean_scalar_str(spec.base)
                quote = quote or clean_scalar_str(spec.quote)
            else:
                inst_params = {}
        if base is None or quote is None:
            res_base, res_quote = resolve_assets(symbol, base=base, quote=quote)
            base = base or clean_scalar_str(res_base)
            default_quote_fn = getattr(provider, "default_quote_asset", None)
            default_quote = (
                default_quote_fn()
                if callable(default_quote_fn)
                else MarketDataProvider.default_quote_asset(provider)
            )
            quote = quote or clean_scalar_str(res_quote) or clean_scalar_str(default_quote)
        inst = inst_cls(name=symbol, symbol=symbol, provider=prov_name,
                        base=base, quote=quote, params=inst_params or {}, api=self)
        return inst.place(side, price, qty, **kwargs)

    def supports_symbol(self, symbol: str) -> bool:
        if clean_scalar_str(symbol) is None:
            return False
        return any(p.supports_symbol(symbol) for p in self._providers)

    def resolve_crypto_ohlc_provider(self, symbol: str) -> Optional[MarketDataProvider]:
        """Resolve the canonical crypto OHLC provider for ``symbol`` (including unconfigured reference pairs)."""
        if (sym_u := clean_upper_scalar(symbol)) is None or is_equity_symbol(sym_u):
            return None
        crypto_provs = [p for p in self._providers if p._ASSET_SCOPE == "crypto"]
        for prov in crypto_provs:
            try:
                if prov.supports_symbol(sym_u):
                    return prov
            except Exception:
                continue
        quote_u = (
            symbol_quote_asset(sym_u)
            if (is_usd_stablecoin_pair(sym_u) or is_fiat_quote_pair(sym_u))
            else ("USD" if sym_u.startswith(("XX", "XZ")) else "")
        )
        if quote_u:
            fallback_cands = [
                p
                for p in crypto_provs
                if quote_u in p._REFERENCE_FALLBACK_QUOTES
            ]
            if fallback_cands:
                return min(
                    fallback_cands,
                    key=lambda p: p._REFERENCE_FALLBACK_PRIORITY,
                )
        return None

    def infer_symbol_venue(
        self,
        symbol: object,
        *,
        explicit_venue: object = None,
        fallback_venue: str = "t212",
    ) -> str:
        """Infer canonical lowercase venue name for ``symbol`` via registered provider capabilities."""
        explicit_v = normalize_venue_name(explicit_venue)
        if explicit_v and MarketDataProvider.resolve_venue_provider_class(explicit_v) is not None:
            return explicit_v
        sym_u = clean_upper_scalar(symbol) or ""
        if (
            ":" in sym_u
            and (pref_v := normalize_venue_name(sym_u.split(":", 1)[0]))
            and MarketDataProvider.resolve_venue_provider_class(pref_v) is not None
        ):
            return pref_v
        fb_v = normalize_venue_name(fallback_venue) or "t212"
        if not sym_u:
            return fb_v
        if has_equity_suffix(sym_u) or is_equity_symbol(sym_u):
            eq_prov = next((p for p in self._providers if p._ASSET_SCOPE == "equities"), None)
            return normalize_venue_name(eq_prov.name) if eq_prov is not None else fb_v
        crypto_prov = self.resolve_crypto_ohlc_provider(sym_u)
        if crypto_prov is not None:
            return normalize_venue_name(crypto_prov.name) or fb_v
        return fb_v

    def provider_name_for(self, symbol: str) -> str:
        """Return the provider that would serve the symbol for logs and debugging."""
        return self._provider_for(symbol).name

    def provider_by_name(self, name: str) -> Optional[MarketDataProvider]:
        """Return the case-insensitive named provider, or None when absent.

        Instrument uses this for explicit venue routing so identical assets on
        multiple venues are not inferred from the symbol string.
        """
        if hasattr(name, "name") and isinstance(getattr(name, "name", None), str):
            name = name.name
        if (clean_name := clean_scalar_str(name)) is None:
            return None
        key = clean_name.lower()
        found = self._by_name.get(key)
        if found is not None:
            return found
        return self._by_name.get(normalize_venue_name(key))

    @property
    def providers(self) -> List[MarketDataProvider]:
        return list(self._providers)


# Singleton injected when constructors receive api=None. Binance remains first to
# preserve routing for unclaimed symbols. Hyperliquid claims only HYPE and Binance
# explicitly excludes it. Provider construction is cheap and SDKs load lazily;
# import failure falls back cleanly without affecting the fleet.
_configured_providers = []
for _venue_key, (_modname, _clsname) in MarketDataProvider._VENUE_PROVIDER_SPECS.items():
    try:
        _prov_cls = MarketDataProvider.resolve_venue_provider_class(_venue_key)
        if _prov_cls is not None:
            _configured_providers.append(_prov_cls())
    except Exception as _e:  # noqa: BLE001
        print(f"market_api: {_clsname} unavailable ({_e})")

api = MarketApi(
    _configured_providers,
    regime_snapshot_resolver=_runtime_market_regime_snapshot,
)


def resolve_symbol_provider_name(
    symbol: object,
    *,
    market_api: Any = None,
    explicit_venue: object = None,
    fallback: Optional[str] = "Binance",
    lowercase: bool = False,
) -> Optional[str]:
    """Resolve provider/venue label for ``symbol`` via ``market_api.provider_name_for`` with safe fallback."""
    if exp_s := clean_scalar_str(explicit_venue):
        return exp_s.lower() if lowercase else exp_s
    api_obj = api if market_api is None else market_api
    prov_fn = getattr(api_obj, "provider_name_for", None)
    if (sym_s := clean_scalar_str(symbol)) and callable(prov_fn):
        try:
            supports_fn = getattr(api_obj, "supports_symbol", None)
            by_name_fn = getattr(api_obj, "provider_by_name", None)
            if (
                getattr(prov_fn, "__func__", None) is MarketApi.provider_name_for
                and callable(supports_fn)
                and callable(by_name_fn)
                and not supports_fn(sym_s)
                and (reg_v := venue_for_symbol(sym_s))
                and (reg_p := by_name_fn(reg_v)) is not None
                and (reg_name := clean_scalar_str(getattr(reg_p, "name", None)))
            ):
                return reg_name.lower() if lowercase else reg_name
            if res := clean_scalar_str(prov_fn(sym_s)):
                return res.lower() if lowercase else res
        except Exception:
            pass
    return fallback.lower() if (lowercase and isinstance(fallback, str)) else fallback

