"""Dependency-inversion runtime hook bindings and SSOT cache bridge mixin for MarketDataProvider."""

import contextlib
import importlib
import os
import sys
import threading
from typing import Any, List, Optional

from botcore import (
    PRICE_FRESHNESS_MAX_AGE_SEC,
    _is_fresh_obs_ts,
    _parse_bool_flag,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    is_shared_disk_cache_enabled,
    normalize_epoch_sec,
    require_nonneg_float,
    resolve_now_ts,
    resolve_patched_attr,
    resolve_positive_max_age,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
)
from cachepaths import (
    CACHE_CURRENT_PRICE_FILENAME,
    CACHE_HYPERLIQUID_ORDER_FILLED_FILENAME,
    CACHE_HYPERLIQUID_TRADE_FILENAME,
    CACHE_KRAKEN_ORDER_FILLED_FILENAME,
    CACHE_KRAKEN_TRADE_FILENAME,
    CACHE_T212_ORDER_FILLED_FILENAME,
    CACHE_T212_TRADE_FILENAME,
    cache_ohlc_24h_filename,
    cache_path,
    canonical_symbol_key,
    clean_symbol_key,
    resolve_cachedb_filepath,
    split_symbol_assets,
)

_TRADE_TO_FILLED_MIRROR_MAP = {
    CACHE_KRAKEN_TRADE_FILENAME: ("kraken", CACHE_KRAKEN_ORDER_FILLED_FILENAME),
    CACHE_HYPERLIQUID_TRADE_FILENAME: ("hyperliquid", CACHE_HYPERLIQUID_ORDER_FILLED_FILENAME),
    CACHE_T212_TRADE_FILENAME: ("t212", CACHE_T212_ORDER_FILLED_FILENAME),
}
from instrument_registry import canonical_display_symbol
from state_io import read_json_dict_recovering

_LIVE_FETCH_LOCAL = threading.local()


@contextlib.contextmanager
def live_price_fetch_context(*, raise_errors: bool = False):
    """Mark the current thread as performing a live venue price poll for cacheManager."""
    depth = safe_nonneg_int(getattr(_LIVE_FETCH_LOCAL, "depth", 0) or 0, default=0)
    prev_raise = bool(getattr(_LIVE_FETCH_LOCAL, "raise_errors", False))
    _LIVE_FETCH_LOCAL.depth = depth + 1
    _LIVE_FETCH_LOCAL.raise_errors = prev_raise or _parse_bool_flag(raise_errors, False)
    try:
        yield
    finally:
        _LIVE_FETCH_LOCAL.depth = max(0, depth)
        _LIVE_FETCH_LOCAL.raise_errors = prev_raise


def is_in_live_price_fetch() -> bool:
    """Return True when called inside a cacheManager remote price poll."""
    return safe_nonneg_int(getattr(_LIVE_FETCH_LOCAL, "depth", 0) or 0, default=0) > 0


def should_raise_live_price_errors() -> bool:
    """Return True when the active cacheManager price poll expects transport/429 errors to propagate."""
    return is_in_live_price_fetch() and bool(getattr(_LIVE_FETCH_LOCAL, "raise_errors", False))


def _clean_fs_path(val: Any) -> Optional[str]:
    return clean_scalar_str(os.fspath(val) if isinstance(val, os.PathLike) else val)


def _normalize_ssot_candidates(candidates: Any) -> tuple[str, ...]:
    """Normalize a symbol or iterable of symbol candidates into unique non-empty SSOT keys."""
    if (single := clean_scalar_str(candidates)) is not None:
        return (single,)
    if isinstance(candidates, (bool, str, bytes, bytearray, dict)) or not hasattr(candidates, "__iter__"):
        return ()
    return tuple(dict.fromkeys(s for c in candidates if (s := clean_scalar_str(c)) is not None))


def invoke_resolve_accepted_order(
    fn: Any, symbol: str, order_id: Any, *, provider_name: Any = None
) -> Any:
    """Invoke a ``resolve_accepted_order`` hook with venue scoping when supported by the callable."""
    if not callable(fn):
        return None
    prov = (
        None
        if provider_name is None or isinstance(provider_name, bool) or hasattr(provider_name, "_mock_name")
        else clean_scalar_str(provider_name)
    )
    if prov is not None:
        try:
            return fn(symbol, order_id, provider_name=prov)
        except TypeError:
            pass
    return fn(symbol, order_id)


class ProviderSsotBridgeMixin:
    """Level-2 mixin isolating runtime upward-layer hook bindings and SSOT cache operations."""

    _DEFAULT_FILLS_CACHE_FILENAME: Optional[str] = None
    _DEFAULT_FILLED_ORDERS_CACHE_FILENAME: Optional[str] = None
    _FILLS_CACHE_PATH_MODULE_ATTR: Optional[str] = None
    _FILLS_CACHE_DEFAULT_MODULE_ATTR: Optional[str] = None
    _FILLS_CACHE_MAX_STALE_S: float = 60.0
    _USES_SSOT_MARKET_CACHE: bool = True
    _SSOT_PRICE_MAX_AGE_SEC: Optional[float] = None
    _fills_match_fn: Any = None
    _fills_normalize_fn: Any = None
    _ssot_current_price_reader: Any = None
    _ssot_cache_manager_getter: Any = None
    _ssot_short_trend_getter: Any = None
    _ssot_ensure_account_readers_fn: Any = None
    _ssot_current_price_cls: Any = None
    _ssot_price24_cls: Any = None
    _ssot_trade_cache_cls: Any = None
    _ssot_order_filled_cache_cls: Any = None
    _ssot_order_open_cache_cls: Any = None
    _policy_weight_limit_fn: Any = None
    _policy_window_cfg_fn: Any = None
    _policy_window_reference_fn: Any = None
    _policy_resolve_trade_weight_fn: Any = None
    _policy_compute_weight_capped_qty_fn: Any = None
    _bound_instrument_cls: Any = None
    _bound_load_tradable_instruments_fn: Any = None
    _bound_tracked_order_lifecycle_cls: Any = None
    _retry_discard_refused_intent_fn: Any = None
    _retry_discard_superseded_symbol_fn: Any = None
    _retry_accepted_owner_map_fn: Any = None
    _retry_resolve_accepted_order_fn: Any = None
    _telemetry_intervals_resolver: Any = None

    @classmethod
    def bind_instrument_class(
        cls, instrument_cls: Any, *, load_tradable_instruments_fn: Any = None
    ) -> None:
        """Bind the ``Instrument`` gateway class and loader from the higher Order Gateway layer."""
        if instrument_cls is not None:
            cls._bound_instrument_cls = instrument_cls
        if callable(load_tradable_instruments_fn):
            cls._bound_load_tradable_instruments_fn = staticmethod(load_tradable_instruments_fn)

    @classmethod
    def load_tradable_instruments(cls, *args: Any, **kwargs: Any) -> dict:
        """Invoke the bound ``instrument.load_tradable_instruments`` loader without upward static imports."""
        if cls._bound_load_tradable_instruments_fn is None:
            importlib.import_module("instrument")
        fn = resolve_patched_attr(
            "load_tradable_instruments",
            cls._bound_load_tradable_instruments_fn,
            modules=("instrument",),
            require_callable=True,
        )
        if fn is None:
            raise RuntimeError("load_tradable_instruments is not bound")
        return fn(*args, **kwargs)

    @classmethod
    def resolve_instrument_class(cls) -> Any:
        """Return the bound ``Instrument`` class (respecting ``instrument`` monkeypatches)."""
        if cls._bound_instrument_cls is None:
            importlib.import_module("instrument")
        inst_cls = resolve_patched_attr(
            "Instrument",
            cls._bound_instrument_cls,
            modules=("instrument",),
            require_callable=True,
        )
        if inst_cls is None:
            raise RuntimeError("Instrument class is not bound")
        return inst_cls

    @classmethod
    def bind_ssot_cache_readers(
        cls,
        *,
        current_price_reader: Any = None,
        cache_manager_getter: Any = None,
        short_trend_getter: Any = None,
        ensure_account_readers_fn: Any = None,
        current_price_cls: Any = None,
        price24_cls: Any = None,
        trade_cache_cls: Any = None,
        order_filled_cache_cls: Any = None,
        order_open_cache_cls: Any = None,
    ) -> None:
        """Bind read-only SSOT cache getters and snapshot classes from ``cacheManager`` without upward imports."""
        targets = (cls, ProviderSsotBridgeMixin) if cls is not ProviderSsotBridgeMixin else (cls,)
        for tgt in targets:
            if current_price_reader is not None:
                tgt._ssot_current_price_reader = staticmethod(current_price_reader)
            if cache_manager_getter is not None:
                tgt._ssot_cache_manager_getter = staticmethod(cache_manager_getter)
            if short_trend_getter is not None:
                tgt._ssot_short_trend_getter = staticmethod(short_trend_getter)
            if ensure_account_readers_fn is not None:
                tgt._ssot_ensure_account_readers_fn = staticmethod(ensure_account_readers_fn)
            if current_price_cls is not None:
                tgt._ssot_current_price_cls = current_price_cls
            if price24_cls is not None:
                tgt._ssot_price24_cls = price24_cls
            if trade_cache_cls is not None:
                tgt._ssot_trade_cache_cls = trade_cache_cls
            if order_filled_cache_cls is not None:
                tgt._ssot_order_filled_cache_cls = order_filled_cache_cls
            if order_open_cache_cls is not None:
                tgt._ssot_order_open_cache_cls = order_open_cache_cls

    @classmethod
    def _patched_mdp_attr(cls, attr_name: str) -> Any:
        """Return a test-patched attribute on ``MarketDataProvider.__dict__`` when called via ``ProviderSsotBridgeMixin``."""
        if cls is not ProviderSsotBridgeMixin:
            return None
        base_mod = sys.modules.get("providers.base")
        mdp = getattr(base_mod, "MarketDataProvider", None) if base_mod is not None else None
        if mdp is not None and attr_name in mdp.__dict__:
            return getattr(mdp, attr_name)
        return None

    @classmethod
    def _ensure_ssot_cache_bindings(cls) -> None:
        if cls._ssot_cache_manager_getter is None:
            importlib.import_module("cacheManager")

    @classmethod
    def ensure_ssot_account_cache_readers(cls, status: Any) -> Any:
        """Synchronize account-cache reader versions via bound hook (respecting ``cacheManager`` monkeypatches)."""
        if callable(patched := cls._patched_mdp_attr("ensure_ssot_account_cache_readers")):
            return patched(status)
        cls._ensure_ssot_cache_bindings()
        fn = resolve_patched_attr(
            "ensure_account_cache_readers",
            cls._ssot_ensure_account_readers_fn,
            modules=("cacheManager",),
            require_callable=True,
        )
        return fn(status) if callable(fn) else None

    @classmethod
    def get_ssot_cache_manager(cls, cache_name: str, *args: Any, **kwargs: Any) -> Any:
        """Return a named SSOT cache manager via bound hook (respecting ``cacheManager`` monkeypatches)."""
        if callable(patched := cls._patched_mdp_attr("get_ssot_cache_manager")):
            return patched(cache_name, *args, **kwargs)
        cls._ensure_ssot_cache_bindings()
        fn = resolve_patched_attr(
            "get_cache_manager",
            cls._ssot_cache_manager_getter,
            modules=("cacheManager",),
            require_callable=True,
        )
        if not callable(fn):
            raise RuntimeError("SSOT cache manager getter is not bound")
        if not args and not kwargs:
            return fn(cache_name)
        return fn(cache_name, *args, **kwargs)

    @classmethod
    def get_ssot_short_trend_manager(cls) -> Any:
        """Return the ShortTrend cache manager via bound hook (respecting ``cacheManager`` / ``cachetrend`` monkeypatches)."""
        if callable(patched := cls._patched_mdp_attr("get_ssot_short_trend_manager")):
            return patched()
        ct_mod = (
            importlib.import_module("cachetrend")
            if cls._ssot_short_trend_getter is None
            else sys.modules.get("cachetrend")
        )
        orig_fn = getattr(ct_mod, "_ORIG_GET_SHORT_TREND_MANAGER", None) if ct_mod is not None else None
        default_fn = (
            cls._ssot_short_trend_getter
            or orig_fn
            or (getattr(ct_mod, "get_short_trend_manager", None) if ct_mod is not None else None)
        )
        fn = resolve_patched_attr(
            "get_short_trend_manager",
            default_fn,
            defaults=(cls._ssot_short_trend_getter, orig_fn),
            modules=("cacheManager", "cachetrend"),
            require_callable=True,
        )
        return fn() if callable(fn) else None

    @classmethod
    def bind_order_guard_hooks(
        cls,
        *,
        weight_limit_fn: Any = None,
        window_cfg_fn: Any = None,
        window_reference_fn: Any = None,
        resolve_trade_weight_fn: Any = None,
        compute_weight_capped_qty_fn: Any = None,
    ) -> None:
        """Bind order-guard policy callbacks from the higher Order Gateway layer."""
        if weight_limit_fn is not None:
            cls._policy_weight_limit_fn = staticmethod(weight_limit_fn)
        if window_cfg_fn is not None:
            cls._policy_window_cfg_fn = staticmethod(window_cfg_fn)
        if window_reference_fn is not None:
            cls._policy_window_reference_fn = staticmethod(window_reference_fn)
        if resolve_trade_weight_fn is not None:
            cls._policy_resolve_trade_weight_fn = staticmethod(resolve_trade_weight_fn)
        if compute_weight_capped_qty_fn is not None:
            cls._policy_compute_weight_capped_qty_fn = staticmethod(compute_weight_capped_qty_fn)

    @staticmethod
    def _bind_order_guard_hook(method_name: str, attr_name: str, fallback_attr: str):
        def _method(cls, *args: Any, **kwargs: Any) -> Any:
            if cls._policy_weight_limit_fn is None or cls._policy_resolve_trade_weight_fn is None:
                importlib.import_module("order_guard")
            fn = resolve_patched_attr(
                attr_name,
                getattr(cls, fallback_attr, None),
                modules=("order_guard",),
                require_callable=True,
            )
            if not callable(fn):
                raise RuntimeError(f"order_guard.{attr_name} is not bound")
            return fn(*args, **kwargs)

        _method.__name__ = method_name
        _method.__qualname__ = f"MarketDataProvider.{method_name}"
        return classmethod(_method)

    resolve_order_guard_trade_weight = _bind_order_guard_hook(
        "resolve_order_guard_trade_weight",
        "resolve_trade_weight",
        "_policy_resolve_trade_weight_fn",
    )
    compute_order_guard_weight_capped_qty = _bind_order_guard_hook(
        "compute_order_guard_weight_capped_qty",
        "compute_weight_capped_qty",
        "_policy_compute_weight_capped_qty_fn",
    )

    @classmethod
    def resolve_tracked_order_lifecycle_class(cls) -> Any:
        """Return ``TrackedOrderLifecycle`` from ``order_lifecycle`` (respecting monkeypatches)."""
        if cls._bound_tracked_order_lifecycle_cls is None:
            mod = importlib.import_module("order_lifecycle")
            cls._bound_tracked_order_lifecycle_cls = getattr(mod, "TrackedOrderLifecycle", None)
        lifecycle_cls = resolve_patched_attr(
            "TrackedOrderLifecycle",
            cls._bound_tracked_order_lifecycle_cls,
            modules=("order_lifecycle",),
            require_callable=True,
        )
        if lifecycle_cls is None:
            raise RuntimeError("TrackedOrderLifecycle class is not bound")
        return lifecycle_cls

    @classmethod
    def bind_order_retry_hooks(
        cls,
        *,
        discard_refused_intent_fn: Any = None,
        discard_superseded_symbol_fn: Any = None,
        accepted_owner_map_fn: Any = None,
        resolve_accepted_order_fn: Any = None,
    ) -> None:
        """Bind persistent retry-outbox callbacks from ``order_retry`` without upward imports."""
        if discard_refused_intent_fn is not None:
            cls._retry_discard_refused_intent_fn = staticmethod(discard_refused_intent_fn)
        if discard_superseded_symbol_fn is not None:
            cls._retry_discard_superseded_symbol_fn = staticmethod(discard_superseded_symbol_fn)
        if accepted_owner_map_fn is not None:
            cls._retry_accepted_owner_map_fn = staticmethod(accepted_owner_map_fn)
        if resolve_accepted_order_fn is not None:
            cls._retry_resolve_accepted_order_fn = staticmethod(resolve_accepted_order_fn)

    @classmethod
    def _resolve_order_retry_hook(cls, attr_name: str, slot_name: str) -> Any:
        fallback = getattr(cls, slot_name, None)
        if fallback is None:
            importlib.import_module("order_retry")
            fallback = getattr(cls, slot_name, None)
        return resolve_patched_attr(
            attr_name,
            fallback,
            modules=("order_retry",),
            require_callable=True,
        )

    @classmethod
    def discard_refused_intent_retry_records(cls, intent_id: str) -> list[str]:
        """Discard ``refused`` retry-outbox records matching ``intent_id``."""
        fn = cls._resolve_order_retry_hook("discard_refused_intent_records", "_retry_discard_refused_intent_fn")
        return list(fn(intent_id)) if callable(fn) else []

    @classmethod
    def discard_superseded_symbol_retry_records(cls, *args: Any, **kwargs: Any) -> list[str]:
        """Discard superseded pending retry-outbox records for a symbol/side."""
        fn = cls._resolve_order_retry_hook("discard_superseded_symbol_records", "_retry_discard_superseded_symbol_fn")
        return list(fn(*args, **kwargs)) if callable(fn) else []

    @classmethod
    def get_accepted_retry_order_owner_map(cls, *, provider_name: Any = None) -> dict[str, str]:
        """Return accepted retry-outbox owner map via bound ``order_retry`` hook (venue-scoped when given)."""
        prov = (
            None
            if provider_name is None or isinstance(provider_name, bool) or hasattr(provider_name, "_mock_name")
            else clean_scalar_str(provider_name)
        )

        def _invoke(fn: Any) -> dict[str, str]:
            if not callable(fn):
                return {}
            if prov is not None:
                try:
                    res_p = fn(provider_name=prov)
                    return res_p if isinstance(res_p, dict) else {}
                except TypeError:
                    pass
            res = fn()
            return res if isinstance(res, dict) else {}

        if callable(patched := cls._patched_mdp_attr("get_accepted_retry_order_owner_map")):
            return _invoke(patched)
        fn = cls._resolve_order_retry_hook("get_accepted_order_owner_map", "_retry_accepted_owner_map_fn")
        return _invoke(fn)

    @classmethod
    def resolve_accepted_retry_order(
        cls, symbol: str, order_id: Any, *, provider_name: Any = None
    ) -> Any:
        """Resolve an accepted retry-outbox order via bound ``order_retry`` hook (venue-scoped when given)."""
        if callable(patched := cls._patched_mdp_attr("resolve_accepted_retry_order")):
            return invoke_resolve_accepted_order(patched, symbol, order_id, provider_name=provider_name)
        fn = cls._resolve_order_retry_hook("resolve_accepted_order", "_retry_resolve_accepted_order_fn")
        return invoke_resolve_accepted_order(fn, symbol, order_id, provider_name=provider_name)

    @classmethod
    def resolve_unfilled_order_cancel_grace_sec(cls) -> float:
        """Return ``unfilled_order_cancel_grace_sec`` from telemetry SSOT (respecting monkeypatches)."""
        if cls._telemetry_intervals_resolver is None:
            mod = importlib.import_module("intelligence.macro_sentiment_ssot")
            fn_init = getattr(mod, "resolve_derived_telemetry_intervals", None)
            if callable(fn_init):
                cls._telemetry_intervals_resolver = staticmethod(fn_init)
        fn = resolve_patched_attr(
            "resolve_derived_telemetry_intervals",
            cls._telemetry_intervals_resolver,
            modules=("intelligence.macro_sentiment_ssot", "macro_sentiment_ssot"),
            require_callable=True,
        )
        if not callable(fn):
            raise RuntimeError("resolve_derived_telemetry_intervals is not bound")
        return require_nonneg_float(
            fn()["unfilled_order_cancel_grace_sec"],
            name="unfilled_order_cancel_grace_sec",
        )

    @classmethod
    def _ssot_symbol_candidates(cls, symbol: str, *, default_quote: str = "") -> tuple[str, ...]:
        """Return venue-scoped symbol keys to look up in SSOT cacheManager stores."""
        if (raw := clean_scalar_str(symbol)) is None:
            return ()
        raw_u = raw.upper()
        dq = clean_upper_scalar(default_quote) or ""
        cleaned = clean_symbol_key(raw_u)
        parts = split_symbol_assets(raw_u)
        canon = (
            canonical_symbol_key(raw_u)
            if parts is not None
            else (f"{cleaned}{dq}" if (cleaned and dq) else "")
        )
        return tuple(dict.fromkeys(c for c in (cleaned, raw_u, canon) if c))

    def _allow_ssot_price_cache(self) -> bool:
        """Return True when this provider should consult cacheManager SSOT before venue HTTP."""
        in_live_fn = resolve_patched_attr(
            "is_in_live_price_fetch",
            is_in_live_price_fetch,
            modules=("providers.base", __name__),
            require_callable=True,
        ) or is_in_live_price_fetch
        if in_live_fn():
            return False
        ssot_flag = _parse_bool_flag(getattr(self, "_ssot_cache_enabled", None), None)
        if ssot_flag is False:
            return False
        has_explicit_ssot = bool(
            ssot_flag is True
            or _parse_bool_flag(getattr(self, "_force_ssot_cache", False), False)
            or _clean_fs_path(getattr(self, "_ssot_price_cache_path", None))
            or _clean_fs_path(getattr(self, "_ssot_trend_cache_path", None))
            or _clean_fs_path(getattr(self, "_ssot_24price_cache_dir", None))
            or _clean_fs_path(getattr(self, "_ssot_fills_cache_path", None))
        )
        inst_dict = getattr(self, "__dict__", {})
        inj_client = inst_dict.get("_cli")
        if inj_client is None:
            inj_client = inst_dict.get("_client")
        client_cls_name = self._resolve_provider_attr("_CLIENT_CLASS_NAME", None)
        is_real_client = bool(
            client_cls_name and type(inj_client).__name__ == client_cls_name
        )
        if inj_client is not None and not is_real_client and not has_explicit_ssot:
            return False
        if has_explicit_ssot:
            return True
        shared_fn = resolve_patched_attr(
            "is_shared_disk_cache_enabled",
            is_shared_disk_cache_enabled,
            modules=("providers.base", "botcore", __name__),
            require_callable=True,
        ) or is_shared_disk_cache_enabled
        return shared_fn()

    def _prepare_ssot_price_candidates(self, symbol: str) -> Optional[tuple[str, ...]]:
        if not self._USES_SSOT_MARKET_CACHE or not self._allow_ssot_price_cache():
            return None
        candidates = self._ssot_symbol_candidates(symbol)
        if not candidates:
            return None
        self._ensure_ssot_cache_bindings()
        return candidates

    @staticmethod
    def _resolve_cache_path(filename: str) -> str:
        cp_fn = resolve_patched_attr(
            "cache_path",
            cache_path,
            modules=("providers.base", "cachepaths", __name__),
            require_callable=True,
        ) or cache_path
        return cp_fn(filename)

    @classmethod
    def read_passive_ssot_current_price(
        cls, symbol: str, max_age_sec: float = PRICE_FRESHNESS_MAX_AGE_SEC
    ) -> Optional[float]:
        """Read fresh SSOT current price without instantiating a provider or triggering network I/O."""
        if callable(patched := cls._patched_mdp_attr("read_passive_ssot_current_price")):
            return patched(symbol, max_age_sec)
        in_live_fn = resolve_patched_attr(
            "is_in_live_price_fetch",
            is_in_live_price_fetch,
            modules=("providers.base", __name__),
            require_callable=True,
        ) or is_in_live_price_fetch
        shared_fn = resolve_patched_attr(
            "is_shared_disk_cache_enabled",
            is_shared_disk_cache_enabled,
            modules=("providers.base", "botcore", __name__),
            require_callable=True,
        ) or is_shared_disk_cache_enabled
        eff_age = resolve_positive_max_age(max_age_sec, PRICE_FRESHNESS_MAX_AGE_SEC)
        candidates = cls._ssot_symbol_candidates(symbol, default_quote="USDC")
        if in_live_fn() or not shared_fn() or eff_age is None or not candidates:
            return None
        return cls.read_ssot_spot_price(candidates, max_age_sec=eff_age)

    @classmethod
    def read_ssot_ohlc_24h_closes(
        cls,
        candidates: tuple[str, ...] | list[str],
        *,
        max_age_sec: float = 300.0,
        cache_dir_override: Optional[str] = None,
    ) -> list[float]:
        """Read fresh 5m close series for ``candidates`` from ``cache_ohlc_24h_<SYM>.json``."""
        eff_age = resolve_positive_max_age(max_age_sec, 300.0)
        norm_cands = _normalize_ssot_candidates(candidates)
        if eff_age is None or not norm_cands:
            return []
        now_s = resolve_now_ts()
        dir_override = _clean_fs_path(cache_dir_override)
        for cand in norm_cands:
            fname = cache_ohlc_24h_filename(cand)
            ohlc_path = (
                str(resolve_cachedb_filepath(os.path.join(dir_override, fname)))
                if dir_override
                else str(cls._resolve_cache_path(fname))
            )
            raw_doc = read_json_dict_recovering(ohlc_path)
            if not isinstance(raw_doc, dict):
                continue
            doc_ts = normalize_epoch_sec(raw_doc.get("ts"), default=None)
            if doc_ts is None or not _is_fresh_obs_ts(doc_ts, now_s, eff_age):
                continue
            pts = raw_doc.get("points")
            if not isinstance(pts, list):
                continue
            closes = [
                px
                for p in pts
                if isinstance(p, (list, tuple))
                and len(p) >= 2
                and (px := safe_pos_float(p[1], default=None)) is not None
            ]
            if closes:
                return closes
        return []

    @classmethod
    def read_ssot_spot_price(
        cls,
        candidates: tuple[str, ...] | list[str],
        *,
        max_age_sec: float = PRICE_FRESHNESS_MAX_AGE_SEC,
        price_cache_path: Optional[str] = None,
    ) -> Optional[float]:
        """Resolve a fresh spot price for ``candidates`` from ``CacheCurrentPriceManager`` / ``cache_current_price.json``."""
        eff_age = resolve_positive_max_age(max_age_sec, PRICE_FRESHNESS_MAX_AGE_SEC)
        norm_cands = _normalize_ssot_candidates(candidates)
        if eff_age is None or not norm_cands:
            return None
        cls._ensure_ssot_cache_bindings()
        if (cp_cls := cls._ssot_current_price_cls) is None:
            return None
        clean_custom = _clean_fs_path(price_cache_path)
        price_path = (
            clean_custom
            if clean_custom
            else cls._resolve_cache_path(CACHE_CURRENT_PRICE_FILENAME)
        )
        return cp_cls.read_ssot_current_price_candidates(
            norm_cands,
            price_path,
            eff_age,
            use_memory_manager=(clean_custom is None),
            reader_fn=cls._ssot_current_price_reader,
        )

    def _cached_current_price(
        self, symbol: str, max_age_sec: Optional[float] = None
    ) -> Optional[float]:
        """Read fresh current price for ``symbol`` from CacheCurrentPriceManager / cache_current_price.json."""
        default_age = (
            PRICE_FRESHNESS_MAX_AGE_SEC
            if self._SSOT_PRICE_MAX_AGE_SEC is None
            else self._SSOT_PRICE_MAX_AGE_SEC
        )
        eff_age = resolve_positive_max_age(default_age if max_age_sec is None else max_age_sec, default_age)
        if eff_age is None or not (candidates := self._prepare_ssot_price_candidates(symbol)):
            return None
        custom_path = _clean_fs_path(getattr(self, "_ssot_price_cache_path", None))
        return self.read_ssot_spot_price(
            candidates,
            max_age_sec=eff_age,
            price_cache_path=custom_path,
        )

    def _cached_price_history(
        self,
        symbol: str,
        lookback_hours: float,
        max_latest_age_sec: float = 120.0,
    ) -> Optional[list[dict]]:
        """Read 24h tick history from Cache24PriceManager when fresh and covering ``lookback_hours``."""
        if not (candidates := self._prepare_ssot_price_candidates(symbol)) or (p24_cls := self._ssot_price24_cls) is None:
            return None
        return p24_cls.read_ssot_price_history(
            candidates,
            lookback_hours,
            max_latest_age_sec=max_latest_age_sec,
            custom_dir=_clean_fs_path(getattr(self, "_ssot_24price_cache_dir", None)),
        )

    def _resolve_module_fills_override(self) -> tuple[Optional[str], bool]:
        """Return ``(module_override_path, is_custom_override)`` for venue fills cache paths."""
        mod_name = type(self).__module__
        mod_path = _clean_fs_path(
            resolve_patched_attr(self._FILLS_CACHE_PATH_MODULE_ATTR, None, modules=(mod_name,))
            if self._FILLS_CACHE_PATH_MODULE_ATTR
            else None
        )
        def_path = _clean_fs_path(
            resolve_patched_attr(self._FILLS_CACHE_DEFAULT_MODULE_ATTR, None, modules=(mod_name,))
            if self._FILLS_CACHE_DEFAULT_MODULE_ATTR
            else None
        )
        return mod_path, bool(mod_path and def_path and mod_path != def_path)

    def _fills_cache_file(self) -> Optional[str]:
        custom = _clean_fs_path(getattr(self, "_ssot_fills_cache_path", None))
        if custom:
            return custom
        mod_path, is_override = self._resolve_module_fills_override()
        if is_override:
            return mod_path
        if self._allow_ssot_price_cache():
            if mod_path:
                return mod_path
            if self._DEFAULT_FILLS_CACHE_FILENAME:
                return self._resolve_cache_path(self._DEFAULT_FILLS_CACHE_FILENAME)
        return None

    def _filled_orders_cache_file(self) -> Optional[str]:
        """Resolve the canonical ``cache_order_filled_<venue>.json`` path unless a module-level test override is active."""
        if not self._DEFAULT_FILLED_ORDERS_CACHE_FILENAME:
            return None
        _, is_override = self._resolve_module_fills_override()
        if is_override:
            return None
        if self._allow_ssot_price_cache():
            return self._resolve_cache_path(self._DEFAULT_FILLED_ORDERS_CACHE_FILENAME)
        return None

    def _fills_from_cache(self, symbol: str) -> Optional[List[dict]]:
        """Read symbol fills from canonical ``cache_order_filled_<venue>.json``, falling back to Stage-1 trade cache."""
        stale_s = resolve_patched_attr("_CACHE_MAX_STALE_S", None, modules=(type(self).__module__,))
        eff_stale = stale_s if stale_s is not None else self._FILLS_CACHE_MAX_STALE_S
        match_fn = getattr(type(self), "_fills_match_fn", None)
        norm_fn = getattr(type(self), "_fills_normalize_fn", None)
        filled_file = self._filled_orders_cache_file()
        trade_file = self._fills_cache_file()
        candidates: list[str] = []
        if filled_file:
            candidates.append(filled_file)
        if trade_file and trade_file not in candidates:
            candidates.append(trade_file)
        for cand_file in candidates:
            rows = self.read_ssot_fills_cache(
                symbol,
                cand_file,
                max_stale_sec=eff_stale,
                match_fn=match_fn,
                normalize_fn=norm_fn,
            )
            if rows is not None:
                return rows
        return None

    def _invalidate_fills_cache(
        self,
        symbol: str,
        *,
        skip_if_order_id: Any = None,
        min_filled_qty: Optional[float] = None,
    ) -> None:
        """Expire ``fetchtime`` for ``symbol`` in both canonical filled-order and Stage-1 reference trade caches."""
        match_fn = getattr(type(self), "_fills_match_fn", None)
        seen: set[str] = set()
        for cache_file in (self._filled_orders_cache_file(), self._fills_cache_file()):
            if cache_file and cache_file not in seen:
                seen.add(cache_file)
                try:
                    self.invalidate_ssot_fills_cache(
                        symbol,
                        cache_file,
                        match_fn=match_fn,
                        skip_if_order_id=skip_if_order_id,
                        min_filled_qty=min_filled_qty,
                    )
                except Exception as exc:  # noqa: BLE001 -- Post-submit cache invalidation is best-effort.
                    print(f"[CACHE] _invalidate_fills_cache({symbol}, {cache_file}) failed (ignored): {exc}")

    def _invalidate_fills_cache_on_terminal_order(
        self,
        symbol: str,
        order_id: Any,
        status: str,
        filled_qty: float,
    ) -> None:
        """Invalidate ``symbol`` fills caches on terminal fill states unless ``order_id`` is already persisted."""
        filled_f = safe_nonneg_float(filled_qty, default=0.0) or 0.0
        if not (status == "closed" or (status in {"canceled", "expired"} and filled_f > 0.0)):
            return
        self._invalidate_fills_cache(
            symbol,
            skip_if_order_id=clean_order_id(order_id),
            min_filled_qty=filled_f if filled_f > 0.0 else None,
        )

    def _resolve_ssot_trade_cache_cls(self, symbol: str, cache_file: str) -> Any:
        if clean_scalar_str(symbol) is None or _clean_fs_path(cache_file) is None:
            return None
        self._ensure_ssot_cache_bindings()
        return self._ssot_trade_cache_cls

    def _resolve_ssot_filled_reader_cls(self, symbol: str, cache_file: str) -> Any:
        if clean_scalar_str(symbol) is None or _clean_fs_path(cache_file) is None:
            return None
        self._ensure_ssot_cache_bindings()
        filled_cls = self._ssot_order_filled_cache_cls
        if filled_cls is not None and callable(getattr(filled_cls, "read_venue_fills_snapshot", None)):
            return filled_cls
        return self._ssot_trade_cache_cls

    @classmethod
    def _mirror_to_order_filled_cache(
        cls,
        cache_file: str,
        fills_by_symbol: dict,
        *,
        is_snapshot: bool = False,
    ) -> None:
        """Mirror Stage-1 venue trade-cache writes into the sibling ``cache_order_filled_<venue>.json``."""
        filled_cls = cls._ssot_order_filled_cache_cls
        if filled_cls is None or not callable(getattr(filled_cls, "merge_venue_filled_orders_snapshot", None)):
            return
        spec = _TRADE_TO_FILLED_MIRROR_MAP.get(os.path.basename(str(cache_file)))
        if spec is None:
            return
        venue_key, filled_fname = spec
        base_dir = os.path.dirname(os.path.abspath(str(cache_file)))
        filled_path = os.path.join(base_dir, filled_fname) if base_dir else cache_path(filled_fname)
        try:
            filled_cls.merge_venue_filled_orders_snapshot(
                filled_path,
                fills_by_symbol,
                venue=venue_key,
                is_snapshot=_parse_bool_flag(is_snapshot, False),
            )
        except Exception:
            pass

    def read_ssot_fills_cache(
        self,
        symbol: str,
        cache_file: str,
        *,
        max_stale_sec: float = 90.0,
        match_fn: Any = None,
        normalize_fn: Any = None,
    ) -> Optional[List[dict]]:
        """Read normalized fills for ``symbol`` from a shared SSOT filled-order or trade cache file (`items` + `fetchtime`)."""
        reader_cls = self._resolve_ssot_filled_reader_cls(symbol, cache_file)
        if reader_cls is None:
            return None
        return reader_cls.read_venue_fills_snapshot(
            symbol,
            cache_file,
            max_stale_sec=max_stale_sec,
            match_fn=match_fn,
            candidate_keys=None if callable(match_fn) else self._ssot_symbol_candidates(symbol),
            normalize_fn=normalize_fn,
        )

    def write_ssot_fills_cache(self, symbol: str, cache_file: str, fills: List[dict]) -> bool:
        """Persist ``fills`` for ``symbol`` into the shared SSOT trade cache and mirror to ``cache_order_filled_<venue>.json``."""
        if fills is not None and not isinstance(fills, (list, tuple)):
            return False
        tm_cls = self._resolve_ssot_trade_cache_cls(symbol, cache_file)
        if tm_cls is None:
            return False
        sym_key = canonical_display_symbol(symbol) or clean_symbol_key(symbol) or str(symbol).strip().upper()
        payload = {sym_key: list(fills or ())}
        ok = bool(
            tm_cls.merge_venue_fills_snapshot(
                cache_file,
                payload,
                is_snapshot=False,
                touch_symbols=(sym_key,),
                touch_create_missing=True,
            )
        )
        if ok:
            self._mirror_to_order_filled_cache(cache_file, payload, is_snapshot=False)
        return ok

    @classmethod
    def merge_ssot_fills_cache(cls, cache_file: str, fills_by_symbol: dict) -> bool:
        """Atomically merge normalized multi-symbol fills into a shared SSOT trade cache and mirror to filled-order cache."""
        if callable(patched := cls._patched_mdp_attr("merge_ssot_fills_cache")):
            return bool(patched(cache_file, fills_by_symbol))
        clean_cf = _clean_fs_path(cache_file)
        if clean_cf is None or not isinstance(fills_by_symbol, dict):
            return False
        cls._ensure_ssot_cache_bindings()
        tm_cls = cls._ssot_trade_cache_cls
        ok = bool(tm_cls.merge_venue_fills_snapshot(clean_cf, fills_by_symbol)) if tm_cls is not None else False
        if ok:
            cls._mirror_to_order_filled_cache(clean_cf, fills_by_symbol, is_snapshot=False)
        return ok

    def invalidate_ssot_fills_cache(
        self,
        symbol: str,
        cache_file: str,
        *,
        match_fn: Any = None,
        skip_if_order_id: Any = None,
        min_filled_qty: Optional[float] = None,
    ) -> None:
        """Expire ``fetchtime`` for ``symbol`` in the shared SSOT filled-order or trade cache after order execution."""
        reader_cls = self._resolve_ssot_filled_reader_cls(symbol, cache_file)
        if reader_cls is not None:
            reader_cls.invalidate_venue_fills_snapshot(
                symbol,
                cache_file,
                match_fn=match_fn,
                candidate_keys=None if callable(match_fn) else self._ssot_symbol_candidates(symbol),
                skip_if_order_id=skip_if_order_id,
                min_filled_qty=min_filled_qty,
            )
