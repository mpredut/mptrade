"""Core MarketDataProvider contract with modular SSOT-bridge, venue-metadata, and WS stream layers."""

import importlib
import inspect
import math
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional, Sequence

from account_cache_health import (
    DEFAULT_REQUIRED_VENUE_STREAMS,
    require_fresh_venue_account_cache,
)
from botcore import (  # noqa: F401
    ClosedPriceSeries,
    _parse_bool_flag,
    bind_attr_call,
    bool_env,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    exact_nonneg_int,
    extract_order_id,
    extract_order_price,
    extract_timestamp_ms,
    extract_timestamp_s,
    is_shared_disk_cache_enabled,
    load_local_module,
    normalize_side,
    opposite_side,
    require_pos_float,
    resolve_patched_attr,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
)
from cacheintegrity import AccountCacheNotReady
from cachepaths import (  # noqa: F401
    cache_path,
    is_equity_venue,
    normalize_venue_name,
    split_symbol_assets,
)
import instrument_registry as _default_ir  # noqa: F401

from .ohlc_utils import ProviderError
from .order_ohlc_utils import (  # noqa: F401
    DEFINITIVE_REFUSAL_TOKENS,
    INTERNAL_NON_REFUSAL_ERROR_TOKENS,
    POST_ONLY_CROSS_TOKENS,
    aggregate_fills_by_order_id,
    compute_post_only_maker_price,
    is_post_only_cross_refusal,
)
from .quantity import (  # noqa: F401
    compute_fills_cost_basis,
    decide_quantity,
    venue_fee_cap_quantity,
)
from .ssot_bridge import (  # noqa: F401
    ProviderSsotBridgeMixin,
    live_price_fetch_context,
)
from .strategy_executor import (
    OrderReconciliationCapabilities,
    OrderStatus,
    PairPrecision,
    SubmissionRefused,
)
from .venue_metadata import ProviderVenueMetadataMixin  # noqa: F401
from .ws_stream import (  # noqa: F401
    AsyncReconnectStreamBase,
    PublicPriceStreamBase,
    WS_RECV_TIMEOUT,
    mount_connect_retry,
)

_ORIG_LOAD_LOCAL_MODULE = load_local_module
_UNSET_INTERVAL = object()


class MarketDataProvider(ProviderSsotBridgeMixin, ProviderVenueMetadataMixin, ABC):
    """Shared market-data, account, order, and policy-hook interface."""

    def _fetch_current_price(self, symbol: str) -> Optional[float]:
        """Venue-specific live quote hook invoked on SSOT cache miss."""
        return None

    def _fetch_price_history(self, symbol: str, lookback_h: float) -> Optional[List]:
        """Venue-specific historical price series hook invoked on SSOT cache miss."""
        return None

    @staticmethod
    def _log_provider_balance_error(
        tag: str, label: str, asset: Any, exc: Exception, *, fmt: str = "[{tag}] {label} {asset}: {exc}"
    ) -> None:
        if not label and asset is None:
            print(f"[{tag}] {exc}")
        else:
            print(fmt.format(tag=tag, label=label, asset=asset, exc=exc))
        return None

    def get_current_price(self, symbol: str) -> Optional[float]:
        """Return fresh current price for ``symbol`` (SSOT cache first when enabled, then venue transport)."""
        self.validate_symbol(symbol)
        if clean_scalar_str(symbol) is None:
            return None
        return (
            cached
            if (cached := self._cached_current_price(symbol)) is not None
            else safe_pos_float(self._fetch_current_price(symbol), default=None)
        )

    def get_price_history(self, symbol: str, lookback_h: float) -> Optional[List]:
        """Return ascending historical prices over ``lookback_h`` hours (SSOT 24h cache first, then venue transport)."""
        self.validate_symbol(symbol)
        if clean_scalar_str(symbol) is None or (lookback_f := safe_nonneg_float(lookback_h, default=None)) is None:
            return None
        return (
            cached_hist
            if (cached_hist := self._cached_price_history(symbol, lookback_f)) is not None
            else self._fetch_price_history(symbol, lookback_f)
        )

    @abstractmethod
    def supports_symbol(self, symbol: str) -> bool:
        ...

    _REQUIRES_CACHE_PERMIT: bool = False
    _ENFORCE_VENUE_ACCOUNT_CACHE_HEALTH: bool = False
    _DEFERS_SMART_CANCELLATION: bool = False
    _SUPPORTS_BUSINESS_MINIMUM: bool = False
    _SUPPORTS_ORDER_VALIDITY: bool = False
    _DEFERS_PREFLIGHT_QUANTITY: bool = False
    _LIVE_ORDERS_ENV: Optional[str] = None
    _LIVE_ORDERS_DIR_ATTR: Optional[str] = None
    _LIVE_ORDERS_EXEC_READS_DIR: bool = True
    _RECONCILIATION_CAPABILITIES: OrderReconciliationCapabilities = OrderReconciliationCapabilities()
    _OHLC_MARKET_DATA_SPEC: Optional[tuple[Optional[str], str, str]] = None
    _OHLC_DEFAULT_INTERVAL: Any = 60
    _REMOTE_TRADES_CLIENT_ATTR: Optional[str] = None
    _VALIDATE_REMOTE_TRADES_SYMBOL: bool = True

    @classmethod
    def fetch_venue_remote_trades(
        cls,
        venue: Any,
        symbol: str,
        start_time_ms: int = 0,
        *,
        api_client: Any = None,
        **kwargs,
    ) -> List[dict]:
        """Venue-agnostic remote trade fetcher for ``CacheTradeManager`` instances across all venues."""
        if api_client is None:
            return []
        if isinstance(api_client, cls) or "fetch_remote_trades" in getattr(api_client, "__dict__", {}):
            return list(api_client.fetch_remote_trades(symbol, start_time_ms) or [])
        prov_cls = cls.resolve_venue_provider_class(venue)
        if prov_cls is not None and callable(getattr(prov_cls, "fetch_remote_trades_with_client", None)):
            res = prov_cls.fetch_remote_trades_with_client(symbol, start_time_ms, api_client, **kwargs)
            if res is not None:
                return list(res)
        fetch_fn = getattr(api_client, "fetch_remote_trades", None)
        if callable(fetch_fn):
            return list(fetch_fn(symbol, start_time_ms) or [])
        return []

    def validate_symbol(self, symbol: str) -> None:
        """Reject a symbol incompatible with this configured provider instance."""
        return None

    def validate_open_order_symbol(self, symbol: str) -> None:
        """Validate ``symbol`` before querying open orders on this venue."""
        self.validate_symbol(symbol)

    def _ensure_client_lock(self):
        lock = getattr(self, "_client_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._client_lock = lock
        return lock

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    def free_balance(self, asset: str) -> Optional[float]:
        """Return free balance: ``0.0`` is real zero; ``None`` means unavailable."""
        return None

    def free_and_locked_balance(self, asset: str) -> Optional[tuple[float, Optional[float]]]:
        """Return atomic ``(free, locked)`` balance when exposed in one venue query, else ``(free, None)``."""
        free_v = self.free_balance(asset)
        return (free_v, None) if free_v is not None else None

    def all_free_and_locked_balances(
        self, assets: Optional[Sequence[str]] = None
    ) -> Optional[dict[str, tuple[float, Optional[float]]]]:
        """Return ``{asset: (free, locked)}`` across venue assets in one batch query when supported."""
        req = [clean_scalar_str(a) for a in (assets or ())]
        req_clean = [a for a in req if a]
        if not req_clean:
            return None
        out: dict[str, tuple[float, Optional[float]]] = {}
        for asset in req_clean:
            pair = self.free_and_locked_balance(asset)
            if pair is None:
                return None
            out[asset] = pair
        return out if out else None

    def _require_submitted_order_id(
        self,
        symbol: str,
        order_id: Optional[str],
        missing_msg: str,
        *,
        invalidate_fills_cache: bool = True,
    ) -> str:
        """Require a non-empty ``order_id``, optionally invalidate ``symbol`` fills cache, and return ``order_id``."""
        clean_oid = clean_order_id(order_id)
        if clean_oid is None:
            raise ProviderError(missing_msg)
        if _parse_bool_flag(invalidate_fills_cache, True):
            self._invalidate_fills_cache(symbol)
        return clean_oid

    def _invoke_fills_from_api(
        self, symbol: str, *, publish_cache: bool = False
    ) -> Optional[List[dict]]:
        """Invoke ``self._fills_from_api`` without masking internal ``TypeError`` exceptions."""
        pub = _parse_bool_flag(publish_cache, False)
        api_fn = getattr(self, "_fills_from_api", None)
        if not callable(api_fn):
            return None
        try:
            params = inspect.signature(api_fn).parameters
            accepts_publish = "publish_cache" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_publish = False
        if accepts_publish:
            return api_fn(symbol, publish_cache=pub)
        rows = api_fn(symbol)
        if pub and rows is not None:
            cache_file = self._fills_cache_file()
            if cache_file:
                self.write_ssot_fills_cache(symbol, cache_file, rows)
        return rows

    @classmethod
    def fetch_remote_trades_with_client(
        cls, symbol: str, start_time_ms: int = 0, client=None, **_kwargs: Any
    ) -> Optional[List[dict]]:
        """Fetch normalized remote fills for ``symbol`` using an injected ``client`` when compatible."""
        req_attr = cls._REMOTE_TRADES_CLIENT_ATTR
        if not req_attr or client is None or not callable(getattr(client, req_attr, None)) or clean_scalar_str(symbol) is None:
            return None
        start_ms = safe_nonneg_int(start_time_ms, default=0)
        return cls(client=client).fetch_remote_trades(symbol, start_ms, client=client)

    def _remote_trade_rows_for_symbol(
        self, symbol: str, sym_u: str, start_ms: float, *, client=None
    ) -> Any:
        return self._invoke_fills_from_api(symbol, publish_cache=False)

    def fetch_remote_trades(
        self, symbol: str, start_time_ms: int = 0, *, client=None
    ) -> List[dict]:
        """Fetch and normalize remote fills for ``symbol`` since ``start_time_ms`` without mutating disk caches."""
        if _parse_bool_flag(self._VALIDATE_REMOTE_TRADES_SYMBOL, default=True):
            self.validate_symbol(symbol)
        if (sym_u := clean_upper_scalar(symbol)) is None:
            return []
        start_ms = 0.0 if start_time_ms is None else safe_nonneg_float(start_time_ms, default=None)
        if start_ms is None:
            return []
        rows = self._remote_trade_rows_for_symbol(symbol, sym_u, start_ms, client=client)
        if not isinstance(rows, list):
            return []
        return [
            dict(r)
            for r in rows
            if isinstance(r, dict)
            and (start_ms <= 0.0 or (extract_timestamp_ms(r, default=0) or 0) >= start_ms)
        ]

    def get_orders(
        self,
        symbol: str,
        side: Optional[str],
        since_s: float,
        *,
        authoritative: bool = False,
        publish_cache: bool = False,
    ) -> List[dict]:
        """Return normalized recent orders (fills aggregated by orderId), reading SSOT cache first unless ``authoritative=True``.

        A venue whose fills keep the client order id adds ``owner`` (``resolve_order_owner``) to each row; the
        profit reference isolates some owners by it (``ISOLATED_FILL_OWNERS``)."""
        if not callable(getattr(self, "_fills_from_api", None)):
            return []
        self.validate_symbol(symbol)
        since_val = safe_nonneg_float(since_s, default=None)
        if since_val is None:
            return []
        auth, pub = _parse_bool_flag(authoritative, False), _parse_bool_flag(publish_cache, False)
        try:
            cache_fn = getattr(self, "_fills_from_cache", None)
            rows = cache_fn(symbol) if (callable(cache_fn) and not auth and not pub) else None
            if rows is None:
                rows = self._invoke_fills_from_api(symbol, publish_cache=pub)
            if rows is None:
                raise ProviderError(f"get_orders({symbol}): fills history unavailable")
            return aggregate_fills_by_order_id(rows, cutoff_ms=(time.time() - since_val) * 1000.0, side=side)
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[{self.name}] get_orders({symbol},{side}) failed: {e}")
            raise ProviderError(f"get_orders({symbol}): {e}") from e

    def get_trades(
        self,
        symbol: str,
        since_s: float,
        *,
        authoritative: bool = False,
        publish_cache: bool = False,
    ) -> List[dict]:
        auth, pub = _parse_bool_flag(authoritative, False), _parse_bool_flag(publish_cache, False)
        return self.get_orders(
            symbol,
            None,
            since_s,
            authoritative=auth,
            publish_cache=pub,
        )

    def get_trade_orders(
        self,
        order_type: Optional[str],
        symbol: str,
        max_age_seconds: float,
    ) -> List[dict]:
        """Return recent fill rows for ``symbol`` and optional ``order_type`` within ``max_age_seconds``."""
        return self.get_orders(symbol, order_type, max_age_seconds)

    def position_cost_basis(self, symbol: str, held_qty: float, since_s: float) -> Optional[float]:
        """Return inventory-reconciled acquisition cost from fresh SSOT fills, or None when unknown."""
        since_val = require_pos_float(since_s, "since_s")
        if (sym_c := clean_scalar_str(symbol)) is None:
            return None
        v_name = getattr(self, "name", "")
        sym_canon = _default_ir.canonical_display_symbol(sym_c, venue=v_name) or sym_c.upper()
        fills_fn = getattr(self, "_fills_from_cache", None)
        rows = fills_fn(symbol) if callable(fills_fn) else None
        if rows is None:
            return None
        spec = self.resolve_venue_instrument_spec(v_name, sym_canon)
        base_asset = spec.base if spec is not None else ""
        quote_asset = spec.quote if spec is not None else ""
        if not base_asset:
            ident = _default_ir.resolve_symbol_identity(sym_canon, venue=v_name)
            parts = split_symbol_assets(sym_canon)
            if ident.is_tokenized_equity:
                base_asset = ident.balance_asset_key
                quote_asset = parts[1] if parts is not None else "USD"
            elif parts is not None:
                base_asset, quote_asset = parts
        return compute_fills_cost_basis(
            rows, held_qty, since_val, base_asset=base_asset, quote_asset=quote_asset
        )

    def open_orders(self, symbol: str) -> List[dict]:
        return []

    def open_orders_by_symbol(self, symbols: Sequence[str]) -> dict[str, List[dict]]:
        """Fetch active open orders for ``symbols``; venues with account-wide endpoints override for 1 API call."""
        return {s: self.open_orders(s) for s in symbols}

    def reconciliation_capabilities(self) -> OrderReconciliationCapabilities:
        """Return explicitly supported strict lifecycle operations."""
        caps = MarketDataProvider._resolve_provider_attr(self, "_RECONCILIATION_CAPABILITIES", None)
        return caps if isinstance(caps, OrderReconciliationCapabilities) else OrderReconciliationCapabilities()

    def preflight_order(self, symbol: str, side: str, qty: float,
                        price=None, *, market: bool = False,
                        kind: Optional[str] = None) -> Any:
        """Validate venue state and optionally return opaque submit authorization."""
        return None

    def require_account_cache_fresh_for_submit(
        self,
        symbol: str,
        side: str,
        *,
        allow_when_shared_cache_disabled: bool = True,
    ) -> Optional[Any]:
        """Enforce fail-closed account-cache freshness on BUY; fail OPEN on SELL so exits are never trapped."""
        if not self.enforces_venue_account_cache_health():
            return None
        if allow_when_shared_cache_disabled and not is_shared_disk_cache_enabled():
            return None
        v_norm = normalize_venue_name(self.name, default="")
        if not v_norm:
            return None
        side_u = normalize_side(side)
        if side_u not in {"BUY", "SELL"}:
            return None
        req_streams = (
            ("filled_orders", "open_orders", "balances")
            if (not is_equity_venue(v_norm) or _default_ir.is_symbol_market_open(symbol))
            else DEFAULT_REQUIRED_VENUE_STREAMS
        )
        try:
            return require_fresh_venue_account_cache(v_norm, required_streams=req_streams)
        except AccountCacheNotReady as exc:
            if side_u == "SELL":
                print(
                    f"[{v_norm.upper()}][GUARD] SELL {symbol} failing OPEN on stale account cache "
                    f"({exc.reason}) so exit is not trapped"
                )
                return None
            print(f"[{v_norm.upper()}][GUARD] BUY {symbol} refused: {exc.reason}")
            raise SubmissionRefused("account_cache_not_fresh") from exc

    @classmethod
    def _venue_live_orders_enabled(cls) -> bool:
        """Return whether the venue-level live-order config gate is enabled."""
        env_key = cls._LIVE_ORDERS_ENV
        if not env_key:
            return True
        dir_attr = cls._LIVE_ORDERS_DIR_ATTR
        val = resolve_patched_attr(dir_attr, None, modules=(cls.__module__,)) if dir_attr else None
        return bool_env(env_key, str(val) if isinstance(val, (str, Path)) and str(val) else None)

    def _before_execution_enabled_check(self) -> None:
        """Optional hook run before reading ``_LIVE_ORDERS_ENV`` when ``_live_enabled`` is unset."""

    def execution_enabled(self) -> bool:
        """Return whether this provider may create a real venue order now."""
        live_override = getattr(self, "_live_enabled", None)
        if live_override is not None:
            return _parse_bool_flag(live_override, False)
        self._before_execution_enabled_check()
        cls = type(self)
        env_key = cls._LIVE_ORDERS_ENV
        if env_key:
            dir_attr = cls._LIVE_ORDERS_DIR_ATTR
            val = (
                resolve_patched_attr(dir_attr, None, modules=(cls.__module__,))
                if dir_attr and _parse_bool_flag(cls._LIVE_ORDERS_EXEC_READS_DIR, True)
                else None
            )
            folder = str(val) if isinstance(val, (str, Path)) and str(val) else None
            live_override = getattr(self, "_live_enabled", None)
            return bool_env(env_key, folder) if live_override is None else _parse_bool_flag(live_override, False)
        return type(self)._venue_live_orders_enabled()

    @staticmethod
    def resolve_strategy_dry_run(
        force_paper: bool, strategy_execute: bool, venue_live_enabled: bool
    ) -> bool:
        """Combine CLI `--paper`, strategy gate (`STRAT_EXECUTE`), and venue live gate (`*_LIVE_ORDERS`)."""
        return bool(
            _parse_bool_flag(force_paper, True)
            or not _parse_bool_flag(strategy_execute, False)
            or not _parse_bool_flag(venue_live_enabled, False)
        )

    @classmethod
    def strategy_dry_run(cls, force_paper: bool, strategy_execute: bool) -> bool:
        """Combine CLI ``--paper``, strategy gate (``STRAT_EXECUTE``), and this venue's live gate."""
        return cls.resolve_strategy_dry_run(
            force_paper, strategy_execute, cls._venue_live_orders_enabled()
        )

    def _round_required_qty(self, symbol: str, qty: float, err_prefix: str = "submit_order") -> float:
        """Round ``qty`` using ``round_quantity`` and raise ``SubmissionRefused`` if non-positive."""
        rounded = self.round_quantity(symbol, qty)
        if rounded <= 0:
            raise SubmissionRefused(f"{err_prefix}({symbol}): invalid non-positive quantity qty={rounded}")
        return rounded

    def _require_execution_enabled(self, message: Optional[str] = None) -> None:
        """Fail closed with ``SubmissionRefused`` when live order execution is disabled."""
        if not self.execution_enabled():
            raise SubmissionRefused(message or f"real execution is disabled on {self.name}")

    @staticmethod
    def _execute_confirmed_cancel(order_id: Any, cancel_fn: Any) -> Any:
        """Execute ``cancel_fn()`` and return its confirmed response; raise ``ProviderError`` unless cancellation is confirmed."""
        try:
            if not (res := cancel_fn()):
                raise ProviderError(
                    f"cancel_order({order_id}): the venue did not confirm the cancellation"
                )
            return res
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"cancel_order({order_id}): {e}") from e

    def prepare_order_state(self) -> Any:
        """Synchronize provider state used by shared pre-submit policy checks."""
        return None

    def validate_order_state(self, expected_state: Any) -> Any:
        """Require that policy checks still describe the prepared provider state."""
        return expected_state

    def place_order(self, symbol: str, side: str, price: float, qty: float, force: bool = False, **kwargs):
        return None

    def _resolve_live_order_flag(self, kwargs: dict) -> bool:
        """Pop optional ``live_enabled`` override from ``kwargs`` or fall back to ``self.execution_enabled()``."""
        live_override = kwargs.pop("live_enabled", None) if isinstance(kwargs, dict) else None
        return (
            self.execution_enabled()
            if live_override is None
            else _parse_bool_flag(live_override, False)
        )

    def _validate_submit_order_side(
        self, symbol: str, side: str, *, validate_sym: bool = True
    ) -> str:
        """Validate ``symbol`` (when requested) and return normalized ``'BUY'``/``'SELL'`` or raise ``SubmissionRefused``."""
        if _parse_bool_flag(validate_sym, True):
            self.validate_symbol(symbol)
        s_norm = normalize_side(side)
        if s_norm not in {"BUY", "SELL"}:
            raise SubmissionRefused(f"submit_order({symbol}): invalid side={side!r}")
        return s_norm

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
        **kwargs,
    ) -> str:
        """Submit an order via the strict ``StrategyExecutor`` contract and return its venue order ID."""
        s_norm = self._validate_submit_order_side(symbol, side)
        self._require_execution_enabled(f"submit_order({symbol}): real execution is disabled on {self.name}")
        is_market = _parse_bool_flag(market, False) or price is None
        eff_price = price if price is not None else (self.get_current_price(symbol) or 0.0)
        call_kw = dict(kwargs)
        if is_market:
            call_kw["market"] = True
        if (clean_kind := clean_scalar_str(kind)) is not None:
            call_kw["kind"] = clean_kind
        if client_order_id is not None:
            call_kw["client_order_id"] = client_order_id
        res = self.place_order(symbol, s_norm, eff_price, qty, force=is_market, **call_kw)
        return self._require_submitted_order_id(
            symbol,
            extract_order_id(res),
            f"submit_order({symbol}): response without orderId ({res})",
            invalidate_fills_cache=False,
        )

    def order_status(self, symbol: str, order_id: str) -> OrderStatus:
        raise ProviderError(f"{self.name}: order_status is unsupported")

    def cancel_order(self, symbol: str, order_id: str) -> None:
        return None

    def replace_order(self, symbol: str, order_id: str, side: str, price: float, qty: float, **kwargs):
        """Natively replace one resting LIMIT order; the base contract never touches the old order."""
        raise SubmissionRefused("replace_not_attempted")

    def reduce_order(self, symbol: str, order_id: str, qty: float, *, client_order_id: str) -> None:
        """Reduce the total quantity of one resting order to ``qty`` in place; the base contract cannot, and never
        touches the order."""
        raise SubmissionRefused("reduce_unsupported")

    def guards_internally(self) -> bool:
        return False

    def _resolve_provider_attr(self, attr: str, default: Any = None) -> Any:
        inst_dict = getattr(self, "__dict__", {})
        if attr in inst_dict:
            return inst_dict[attr]
        if attr in type(self).__dict__:
            return getattr(self, attr, default)
        prov_cls = MarketDataProvider.resolve_venue_provider_class(getattr(self, "name", ""))
        if prov_cls is not None and hasattr(prov_cls, attr):
            return getattr(prov_cls, attr)
        return getattr(self, attr, default)

    def default_quote_asset(self) -> Optional[str]:
        """Return default quote asset when a venue symbol omits explicit quote suffix."""
        return clean_upper_scalar(MarketDataProvider._resolve_provider_attr(self, "_DEFAULT_QUOTE_ASSET", None))

    def _provider_bool_attr(self, attr: str) -> bool:
        return bool(_parse_bool_flag(MarketDataProvider._resolve_provider_attr(self, attr, False), False))

    requires_cache_permit = bind_attr_call("_provider_bool_attr", "_REQUIRES_CACHE_PERMIT")
    enforces_venue_account_cache_health = bind_attr_call(
        "_provider_bool_attr", "_ENFORCE_VENUE_ACCOUNT_CACHE_HEALTH"
    )
    defers_smart_cancellation = bind_attr_call("_provider_bool_attr", "_DEFERS_SMART_CANCELLATION")
    supports_business_minimum = bind_attr_call("_provider_bool_attr", "_SUPPORTS_BUSINESS_MINIMUM")
    supports_order_validity = bind_attr_call("_provider_bool_attr", "_SUPPORTS_ORDER_VALIDITY")
    supports_post_only = bind_attr_call("_provider_bool_attr", "_SUPPORTS_POST_ONLY")
    defers_preflight_quantity = bind_attr_call("_provider_bool_attr", "_DEFERS_PREFLIGHT_QUANTITY")

    def pair_precision(self, symbol: str) -> Optional[PairPrecision]:
        """Return normalized pair precision and limits, or None if unavailable."""
        return None

    @staticmethod
    def classify_credential_expiry(
        valid_until_ts: Any,
        *,
        now_ts: Optional[float] = None,
        warn_days: float = 14.0,
        critical_days: float = 3.0,
    ) -> Optional[tuple[str, str, bool, float, float]]:
        """Classify a Unix expiry timestamp (sec or ms) into ``(status, severity, alert, remaining_days, valid_until_s)``."""
        raw = safe_pos_float(valid_until_ts, default=None)
        if raw is None:
            return None
        eff_now = safe_pos_float(now_ts, default=None) or time.time()
        valid_until_s = raw / 1000.0 if raw > 1e11 else raw
        remaining_days = (valid_until_s - eff_now) / 86400.0
        warn_d = safe_pos_float(warn_days, default=14.0) or 14.0
        crit_d = safe_pos_float(critical_days, default=3.0) or 3.0
        rem_round = round(remaining_days, 1)
        if remaining_days <= 0.0:
            return "expired", "critical", True, rem_round, valid_until_s
        if remaining_days <= crit_d:
            return "critical", "critical", True, rem_round, valid_until_s
        if remaining_days <= warn_d:
            return "expiring_soon", "warning", True, rem_round, valid_until_s
        return "ok", "ok", False, rem_round, valid_until_s

    _AUTH_HEALTH_DEFAULTS: dict[str, tuple[str, bool]] = {
        "ok": ("ok", False),
        "disabled": ("ok", False),
        "check_error": ("ok", False),
        "expiring_soon": ("warning", True),
    }

    def _auth_health_result(
        self,
        status: str,
        *,
        message: Optional[str] = None,
        severity: Optional[str] = None,
        alert: Optional[bool] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Build a canonical venue execution-auth health payload."""
        def_sev, def_alert = self._AUTH_HEALTH_DEFAULTS.get(status, ("critical", True))
        raw_name = getattr(self, "name", None)
        venue_name = normalize_venue_name(raw_name) or str(raw_name or "").lower()
        out: dict[str, Any] = {
            "venue": venue_name,
            **extra,
            "status": status,
            "severity": def_sev if severity is None else severity,
            "alert": def_alert if alert is None else alert,
        }
        if message is not None:
            out["message"] = message
        return out

    def check_execution_auth_health(
        self,
        *,
        warn_days: float = 14.0,
        critical_days: float = 3.0,
        now_ts: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Optional venue execution credential / agent-wallet expiry health check."""
        return None

    def _pair_precision_attr(self, symbol: str, attr: str, default: Any = None) -> Any:
        try:
            pp = self.pair_precision(symbol) if hasattr(self, "pair_precision") else None
            if pp is not None:
                return getattr(pp, attr, default)
        except Exception:
            pass
        return default

    def round_quantity(self, symbol: str, qty: float) -> float:
        """Round or floor quantity to venue volume precision."""
        if (qty_f := safe_pos_float(qty, default=None)) is None:
            return 0.0
        dec = exact_nonneg_int(self._pair_precision_attr(symbol, "volume_decimals"), default=None)
        if dec is not None:
            factor = 10 ** min(dec, 18)
            return math.floor(qty_f * factor + 1e-12) / factor
        return qty_f

    round_amount = round_quantity

    def round_price(self, symbol: str, price: float) -> float:
        """Round price to venue price precision (tick size / price decimals)."""
        if (price_f := safe_pos_float(price, default=None)) is None:
            return 0.0
        dec = exact_nonneg_int(self._pair_precision_attr(symbol, "price_decimals"), default=None)
        return round(price_f, min(dec, 18)) if dec is not None else price_f

    def price_tick_size(self, symbol: str, reference_price: Optional[float] = None) -> float:
        """Return venue price tick size for ``symbol`` across all providers (0.0 if unknown)."""
        try:
            meta = self.resolve_cached_fee_and_limits(symbol, price=reference_price)
            if isinstance(meta, dict):
                tick = safe_pos_float(meta.get("tick_size"), default=None)
                if tick is not None:
                    return tick
        except Exception:
            pass
        dec = exact_nonneg_int(self._pair_precision_attr(symbol, "price_decimals"), default=None)
        if dec is not None:
            return round(10.0 ** (-min(dec, 18)), 18)
        return 0.0

    def min_order_qty(self, symbol: str) -> float:
        """Return venue minimum order quantity; 0.0 means no known minimum."""
        return safe_pos_float(self._pair_precision_attr(symbol, "order_min", 0.0), default=0.0)

    def min_order_notional(
        self,
        symbol: str,
        *,
        market: bool = False,
        enforce_business_minimum: bool = True,
    ) -> float:
        """Return cached/declarative minimum order notional in quote USD; 0.0 when unknown (no network call)."""
        _ = (market, enforce_business_minimum)
        cached_min = 0.0
        try:
            limits = self.extract_cached_fee_and_limits(self, symbol)
            if isinstance(limits, dict):
                cached_min = safe_nonneg_float(limits.get("min_notional"), default=0.0) or 0.0
        except Exception:
            cached_min = 0.0
        default_min = safe_nonneg_float(self._DEFAULT_FEE_SPEC[3], default=0.0) or 0.0
        return max(cached_min, default_min)

    def order_filter_refusal(self, symbol: str, side: str, price: float,
                             qty: float, *, market: bool = False,
                             enforce_business_minimum: bool = True
                             ) -> Optional[str]:
        """Return a provider-specific pre-submit refusal, if one is known."""
        qty_f = safe_pos_float(qty, default=None)
        if qty_f is None:
            return "qty_zero_or_negative"
        try:
            min_qty = self.min_order_qty(symbol)
            if min_qty > 0 and qty_f < min_qty:
                return f"filter_lot_size_min:{qty_f}<{min_qty}"
        except Exception:
            pass
        return None

    def policy_cap_quantity(self, symbol: str, side: str, price: float,
                            qty: float, available_qty: float, **kwargs) -> float:
        fn = self._policy_weight_limit_fn
        if callable(fn):
            return fn(self, symbol, side, price, qty, available_qty=available_qty)
        avail = safe_pos_float(available_qty, default=0.0) or 0.0
        req = math.inf if qty is None or (not isinstance(qty, bool) and qty == math.inf) else (safe_pos_float(qty, default=0.0) or 0.0)
        return min(req, avail)

    def fee_cap_quantity(self, symbol: str, side: str, price: float,
                         available_qty: float) -> float:
        return venue_fee_cap_quantity(self.name, side, price, available_qty)

    def quantity_decision(self, symbol: str, side: str, price: float,
                          qty: float, **kwargs):
        return decide_quantity(self, symbol, side, price, qty, **kwargs)

    def adjust_order_price(self, symbol: str, side: str, price: float,
                           cancel_opposite: bool = True) -> float:
        return price

    def cancel_opposite_orders(self, symbol: str, side: str,
                               requested_price: float) -> None:
        """Cancel adverse opposing orders when the venue implements this policy."""
        return None

    def profit_guard_window_ref(
        self, symbol: str, side: str, safeback_sec, regime_context=None, reference_mode=None, module=None,
        *, prefer_safeback: bool = False, default_safeback_sec: float = 0.0,
    ):
        ref_fn = self._policy_window_reference_fn
        if not callable(ref_fn):
            return None
        sb_f = safe_pos_float(safeback_sec, default=None)
        def_sb = safe_nonneg_float(default_safeback_sec, default=0.0)
        if _parse_bool_flag(prefer_safeback, False) and sb_f is not None:
            window_s = sb_f
        else:
            cfg_fn = self._policy_window_cfg_fn
            win_cfg = (
                cfg_fn(
                    self.name,
                    symbol=symbol,
                    order_type=side,
                    regime_context=regime_context,
                    module=module,
                    reference_mode=reference_mode,
                )
                if callable(cfg_fn)
                else None
            )
            win_f = safe_pos_float(win_cfg, default=None)
            window_s = win_f if win_f is not None else (sb_f if sb_f is not None else def_sb)
        wr_kwargs = {k: v for k, v in (("reference_mode", reference_mode), ("module", module)) if v is not None}
        return ref_fn(self, symbol, side, window_s, **wr_kwargs)

    def last_opposite_fill(self, symbol: str, order_type: str,
                           since_s: float = 90 * 24 * 3600) -> Optional[float]:
        ot_norm = normalize_side(order_type)
        if ot_norm not in ("BUY", "SELL"):
            return None
        opposite = opposite_side(ot_norm)
        eff_since_s = safe_nonneg_float(since_s, default=90.0 * 24.0 * 3600.0)
        fills = self.get_orders(symbol, opposite, eff_since_s)
        if fills is None:
            raise ProviderError(f"last_opposite_fill({symbol}): failed to read order history")
        valid_fills = [o for o in fills if isinstance(o, dict) and extract_order_price(o, default=0.0) > 0.0]
        if not valid_fills:
            return None
        latest = max(valid_fills, key=lambda order: extract_timestamp_ms(order, default=0) or 0)
        return extract_order_price(latest) or None

    def ohlc_closes(self, symbol: str, interval_min: int) -> list:
        """Return completed-bar closing prices from closed interval series."""
        if hasattr(self, "ohlc_series"):
            series = self.ohlc_series(symbol, interval_min)
            closes = getattr(series, "closes", None) if series is not None else None
            return list(closes) if closes is not None else []
        return []

    _POST_ONLY_CROSS_TOKENS = POST_ONLY_CROSS_TOKENS
    _INTERNAL_NON_REFUSAL_ERROR_TOKENS = INTERNAL_NON_REFUSAL_ERROR_TOKENS
    _DEFINITIVE_REFUSAL_TOKENS = DEFINITIVE_REFUSAL_TOKENS

    _RECONCILE_DEFINITIVE_REFUSAL_TOKENS = (
        "insufficient funds",
        "insufficient margin",
        "insufficient balance",
        "insufficient spot",
        "order minimum not met",
        "volume minimum not met",
        "cost minimum not met",
        "order has zero size",
        "minimum value",
        "invalid price",
        "invalid size",
        "invalid arguments",
        "permission denied",
        "positions limit exceeded",
        "tick size check failed",
        "could not immediately match",
        "price must be",
        *_POST_ONLY_CROSS_TOKENS,
    )

    @classmethod
    def _is_post_only_cross_refusal(cls, error: object) -> bool:
        """Return True when a venue error indicates a post-only order would cross the book."""
        if cls._POST_ONLY_CROSS_TOKENS is POST_ONLY_CROSS_TOKENS:
            return is_post_only_cross_refusal(error)
        text = str(error or "").lower()
        return any(token in text for token in cls._POST_ONLY_CROSS_TOKENS)

    @classmethod
    def _matches_refusal_tokens(cls, error: object, tokens: tuple[str, ...]) -> bool:
        text = str(error or "").lower()
        if any(token in text for token in cls._INTERNAL_NON_REFUSAL_ERROR_TOKENS):
            return False
        return any(token in text for token in tokens)

    @classmethod
    def _is_definitive_refusal(cls, error: object) -> bool:
        """Return True when a venue error message indicates a permanent order rejection."""
        return cls._matches_refusal_tokens(error, cls._DEFINITIVE_REFUSAL_TOKENS)

    @classmethod
    def _is_definitive_reconcile_refusal(cls, error: object) -> bool:
        """Strict venue-refusal check safe for skipping ``order_by_client_id`` during reconciliation."""
        return cls._matches_refusal_tokens(error, cls._RECONCILE_DEFINITIVE_REFUSAL_TOKENS)

    def step_post_only_maker_price(
        self,
        symbol: str,
        side: str,
        price: float,
        current_price: Optional[float] = None,
    ) -> float:
        """Step ``price`` onto the passive Maker side of the spread after a post-only cross rejection."""
        return compute_post_only_maker_price(
            side,
            price,
            current_price=current_price,
            fetch_current_price_fn=lambda: self.get_current_price(symbol),
            tick_size_fn=lambda anchor: self.price_tick_size(symbol, reference_price=anchor),
            round_price_fn=lambda p: self.round_price(symbol, p),
        )

    def fetch_historical_ohlc_points(
        self,
        symbol: str,
        days: int,
        interval: str = "1h",
    ) -> list[tuple[float, float]]:
        """Return historical ``(epoch_sec, close_price)`` OHLC points for ``symbol``."""
        return []

    def fetch_ohlc_candles(
        self,
        symbol: str,
        interval: Any = _UNSET_INTERVAL,
        *,
        drop_incomplete: bool = True,
        **kwargs: Any,
    ) -> List[dict]:
        """Return historical OHLC bar dictionaries ``{'timestamp', 'open', 'high', 'low', 'close'}``."""
        spec = MarketDataProvider._resolve_provider_attr(self, "_OHLC_MARKET_DATA_SPEC", None)
        if not (isinstance(spec, tuple) and len(spec) == 3):
            return []
        eff_interval = (
            MarketDataProvider._resolve_provider_attr(self, "_OHLC_DEFAULT_INTERVAL", 60)
            if interval is _UNSET_INTERVAL
            else interval
        )
        mod_dir, mod_name, fn_name = spec
        if mod_dir:
            loader = resolve_patched_attr(
                "load_local_module",
                _ORIG_LOAD_LOCAL_MODULE,
                local_val=load_local_module,
                defaults=(_ORIG_LOAD_LOCAL_MODULE,),
                modules=(type(self).__module__, __name__),
                require_callable=True,
            ) or load_local_module
            md = loader(mod_dir, mod_name)
        else:
            md = importlib.import_module(mod_name)
        fetch_fn = getattr(md, fn_name)
        return list(
            fetch_fn(
                symbol,
                interval=eff_interval,
                drop_incomplete=_parse_bool_flag(drop_incomplete, True),
                **kwargs,
            )
            or []
        )

    def fetch_intraday_chart(
        self,
        symbol: str,
        *,
        rng: str = "5d",
        interval: str = "5m",
    ) -> tuple[Any, list]:
        """Return ``(meta, bars)`` intraday chart series including extended-hours bars when supported."""
        return None, []
