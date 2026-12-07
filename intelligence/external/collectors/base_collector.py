"""Shared base class and SSOT helpers for external microstructure collectors.

Unifies:
- In-memory + disk snapshot caching (`_DiskBackedSymbolCollector`)
- SSOT venue/symbol resolution (`_is_multi_venue_base`, `_has_hyperliquid_instrument`)
- Hyperliquid L1 `metaAndAssetCtxs` lookup (`_fetch_hyperliquid_asset_ctx`)
- Numeric and spread normalization (`_clean_dict_float`, `_clean_snapshot_symbol`, `round_spread_bps`)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial
import importlib
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse

from botcore import (
    LazyPluginRegistryFactory,
    _parse_bool_flag,
    exact_int,
    fetch_json_post,
    is_cache_fresh,
    is_env_defined,
    is_rth_gate_enabled,
    lru_dict_put,
    normalize_epoch_sec,
    resolve_now_ts,
    resolve_patched_attr,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import (
    DEFAULT_USD_QUOTES,
    cache_symbol_variants,
    compatible_quote_suffixes,
    normalize_cache_base_asset,
    resolve_cache_dir_path,
    telemetry_cache_file_path,
)
import instrument_registry as _ir
from instrument_registry import (
    canonical_display_symbol,
    is_equity_symbol,
    is_symbol_market_open,
    resolve_symbol_identity,
    resolve_symbol_market_session,
    venue_for_symbol,
)
from intelligence.macro_sentiment_ssot import (
    _require_feed_csv,
    _require_feed_str,
    fetch_public_json,
    resolve_derived_telemetry_intervals,
)
from cacheprice import resolve_ssot_price_from_cache
from providers.base import MarketDataProvider
from providers.ohlc_utils import (
    extract_yahoo_chart_ohlcv_bars,
    resolve_yahoo_chart_market_state_and_price,
)
from state_io import atomic_write_json, read_json_dict, read_json_dict_recovering, save_json_state

logger = logging.getLogger("intelligence.external.base_collector")

_REGISTRY_SPECS_CACHE: Tuple[float, Tuple[Any, ...]] = (0.0, ())


def _cached_registry_specs() -> Tuple[Any, ...]:
    """Return InstrumentSpec items from ``instrument_registry.load_registry()``, cached by file mtime."""
    global _REGISTRY_SPECS_CACHE
    load_fn = getattr(_ir, "load_registry", None)
    if not callable(load_fn):
        return ()
    def_path = getattr(_ir, "DEFAULT_PATH", None)
    mtime = 0.0
    if getattr(load_fn, "__module__", "") == "instrument_registry" and def_path is not None:
        try:
            mtime = os.path.getmtime(str(def_path))
        except OSError:
            mtime = -1.0
        if mtime > 0.0 and _REGISTRY_SPECS_CACHE[0] == mtime and _REGISTRY_SPECS_CACHE[1]:
            return _REGISTRY_SPECS_CACHE[1]
    reg = load_fn()
    if isinstance(reg, dict):
        specs = tuple(reg.values())
    elif hasattr(reg, "all") and callable(reg.all):
        specs = tuple(reg.all(enabled_only=False))
    else:
        specs = ()
    if mtime > 0.0:
        _REGISTRY_SPECS_CACHE = (mtime, specs)
    return specs


def _is_multi_venue_base(symbol: str) -> bool:
    """Return True when the symbol's base asset is tracked across multiple venues/quotes."""
    if not (base := normalize_cache_base_asset(symbol)):
        return False
    try:
        specs = _cached_registry_specs()
        venues = {
            str(inst.provider).strip().lower()
            for inst in specs
            if str(getattr(inst, "base", "")).upper() == base and getattr(inst, "provider", None)
        }
        if base in ("HYPE", "TAO", "ADA"):
            venues.add("kraken")
        return len(venues) > 1
    except Exception:
        return base in ("HYPE", "TAO", "ADA")


def _has_hyperliquid_instrument(symbol: str) -> bool:
    """Return True when the symbol or its base asset is configured on a native L1 derivatives venue in SSOT."""
    if MarketDataProvider.has_native_l1_derivatives(venue_for_symbol(symbol)):
        return True
    if not (base := normalize_cache_base_asset(symbol)):
        return False
    try:
        specs = _cached_registry_specs()
        return any(
            str(getattr(inst, "base", "")).upper() == base
            and MarketDataProvider.has_native_l1_derivatives(getattr(inst, "provider", ""))
            for inst in specs
        )
    except Exception:
        return base == "HYPE"


def _clean_dict_float(
    data: Dict[str, Any],
    key: str,
    default: float = 0.0,
    alt_key: Optional[str] = None,
    *,
    nonneg: bool = False,
) -> float:
    if not isinstance(data, dict):
        return max(0.0, default) if nonneg else default
    fb = _clean_dict_float(data, alt_key, default) if alt_key else default
    val = safe_float(data.get(key), fb)
    return max(0.0, val) if nonneg else val


def _clean_snapshot_symbol(data: Dict[str, Any], fallback: str = "") -> str:
    raw = (data.get("symbol") if isinstance(data, dict) else None) or fallback
    if not isinstance(raw, str) or not raw.strip():
        return ""
    s = raw.strip()
    return canonical_display_symbol(s) or s


def _clean_snapshot_ts(data: Dict[str, Any], default: float = 0.0) -> float:
    fb = normalize_epoch_sec(default, default=0.0, allow_zero=True, allow_iso=True)
    eff_default = 0.0 if fb is None else fb
    if not isinstance(data, dict):
        return eff_default
    for k in ("ts", "timestamp"):
        ts = normalize_epoch_sec(data.get(k), default=None, allow_zero=True, allow_iso=True)
        if ts is not None:
            return ts
    return eff_default


def round_spread_bps(
    spread_bps: Any = None,
    *,
    best_bid: Any = None,
    best_ask: Any = None,
    mid_price: Any = None,
) -> Optional[float]:
    """Return bid-ask spread in bps rounded to 4 decimals when < 0.1 bps else 2 decimals."""
    sp = safe_pos_float(spread_bps, default=None)
    if sp is None:
        b_bid, b_ask = safe_pos_float(best_bid, default=None), safe_pos_float(best_ask, default=None)
        if b_bid is not None and b_ask is not None and b_ask >= b_bid:
            eff_mid = safe_pos_float(mid_price, default=None) or ((b_bid + b_ask) / 2.0)
            if eff_mid > 0.0:
                sp = ((b_ask - b_bid) / eff_mid) * 10000.0
    return round(sp, 4 if sp < 0.1 else 2) if sp is not None else None


_ORIG_MODULE_FNS: Dict[str, Callable[..., Any]] = {
    "fetch_public_json": fetch_public_json,
    "read_json_dict": read_json_dict,
    "read_json_dict_recovering": read_json_dict_recovering,
    "save_json_state": save_json_state,
}


def _resolve_module_fn(cls_or_self: Any, attr_name: str, default_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Resolve a helper function from the concrete collector's module or `orderbook_depth_collector` if monkeypatched."""
    orig_fn = _ORIG_MODULE_FNS.get(attr_name, default_fn)
    cls = cls_or_self if isinstance(cls_or_self, type) else type(cls_or_self)
    return resolve_patched_attr(
        attr_name,
        default_fn,
        defaults=(orig_fn,),
        modules=(
            getattr(cls, "__module__", ""),
            "intelligence.external.collectors.orderbook_depth_collector",
            "intelligence.external.collectors.orderbook_depth",
            "intelligence.external.collectors.base_collector",
            "intelligence.macro_sentiment_ssot",
        ),
        require_callable=True,
    )


class SyncModeMixin:
    """Shared producer/consumer sync-mode and runtime network/LLM gate state."""

    start_sync: bool = False
    _explicit_start_sync: Optional[bool] = None

    def _init_sync_mode(self, start_sync: Optional[bool] = None) -> None:
        self._explicit_start_sync = None if start_sync is None else _parse_bool_flag(start_sync, False)
        self.start_sync = bool(self._explicit_start_sync)

    def _resolve_allow_sync_flag(self, explicit_flag: Optional[bool] = None) -> bool:
        return (
            _parse_bool_flag(explicit_flag, False)
            if explicit_flag is not None
            else (self._explicit_start_sync if self._explicit_start_sync is not None else True)
        )

    def _check_in_memory_fetch_cache(
        self,
        *,
        force_refresh: bool = False,
        now_ts: Optional[float] = None,
        allow_network: Optional[bool] = None,
        offline_fallback_fn: Optional[Callable[[float], Any]] = None,
    ) -> Tuple[float, bool, Any]:
        """Resolve ``(now, should_fetch_network, cached_or_fallback_snapshot)`` for in-memory TTL collectors."""
        now = resolve_now_ts(now_ts)
        cached = getattr(self, "_cached_snapshot", None)
        if not self._resolve_allow_sync_flag(allow_network):
            self._last_fetch_used_stale_fallback = False
            return now, False, cached or (offline_fallback_fn(now) if callable(offline_fallback_fn) else None)
        if cached and is_cache_fresh(
            getattr(self, "_last_fetch_ts", 0.0),
            now,
            getattr(self, "cache_ttl_sec", 0.0),
            force_refresh=force_refresh,
        ):
            self._last_fetch_used_stale_fallback = False
            return now, False, cached
        return now, True, cached

    def _record_fresh_in_memory_snapshot(self, snapshot: Any, now: float) -> Any:
        self._last_fetch_used_stale_fallback = False
        self._cached_snapshot = snapshot
        self._last_fetch_ts = now
        return snapshot

    def _fallback_stale_in_memory_snapshot(self) -> Any:
        cached = getattr(self, "_cached_snapshot", None)
        self._last_fetch_used_stale_fallback = cached is not None
        return cached

    def used_stale_fallback(self, symbol: Optional[str] = None) -> bool:
        if symbol is not None and (sym_clean := canonical_display_symbol(symbol) or str(symbol).strip().upper()):
            stale_set = getattr(self, "_stale_fallback_symbols", None)
            if isinstance(stale_set, set):
                return sym_clean in stale_set
        return bool(getattr(self, "_last_fetch_used_stale_fallback", False))


def collector_used_stale_fallback(collector: Any, symbol: Optional[str] = None) -> bool:
    """Return True if ``collector`` served a stale fallback on its most recent fetch (globally or for ``symbol``)."""
    check_fn = getattr(collector, "used_stale_fallback", None)
    if callable(check_fn):
        return bool(check_fn(symbol))
    if symbol is not None and (sym_clean := canonical_display_symbol(symbol) or str(symbol).strip().upper()):
        stale_set = getattr(collector, "_stale_fallback_symbols", None)
        if isinstance(stale_set, set):
            return sym_clean in stale_set
    return bool(getattr(collector, "_last_fetch_used_stale_fallback", False))


class TelemetryCacheCollectorInterface(SyncModeMixin, ABC):
    """Pure abstract base contract (Level 1) for cache-backed telemetry collectors.

    Modeled on ``CacheManagerInterface(ABC)``: encapsulates ``cachedb_dir`` resolution,
    JSON reader dispatch (respecting module-level monkeypatches), symbol candidate
    scoping, and the polymorphic ``collect()`` template lifecycle.
    """

    cls_name = "TelemetryCacheCollectorInterface"
    COLLECTOR_ID: str = ""

    def __init__(self, *, start_sync: Optional[bool] = False) -> None:
        if ABC in type(self).__bases__:
            raise TypeError(f"Cannot instantiate abstract class {type(self).__name__}")
        self._init_sync_mode(start_sync)
        init_hook = getattr(self, "_on_collector_init", None)
        if callable(init_hook):
            init_hook()

    @staticmethod
    def resolve_session_policy(symbol: str) -> Any:
        return importlib.import_module("intelligence.sentiment.evaluators.asset_session_policy").resolve_asset_session_policy(symbol)

    @abstractmethod
    def collect(self, cachedb_dir: str, symbol: str = "", **kwargs: Any) -> Any:
        """Collect and normalize cache state for ``symbol`` from ``cachedb_dir``."""

    def read_snapshot(self, cachedb_dir: str = "cachedb", symbol: str = "", **kwargs: Any) -> Any:
        """Read-only consumer entrypoint: read cached state without live network backfill or disk persistence."""
        call_kwargs = {"allow_network": False, "persist": False, "ensure_fresh": False, **kwargs}
        return self.collect(cachedb_dir, symbol, **call_kwargs)


class TelemetryCollectorFactory(LazyPluginRegistryFactory):
    """Singleton registry and factory for price-series, microstructure, external, portfolio, and macro collectors (modeled on ``CacheFactory``)."""

    _instances: Dict[str, TelemetryCacheCollectorInterface] = {}
    _registry: Dict[str, type[TelemetryCacheCollectorInterface]] = {}
    _defaults_loaded: bool = False
    _unknown_id_label: str = "telemetry collector"
    _default_modules: tuple[str, ...] = (
        "intelligence.external.collectors.orderbook_depth_collector",
        "intelligence.external.collectors.derivatives_telemetry_collector",
        "intelligence.external.collectors.whale_positioning_collector",
        "intelligence.external.collectors.bybit_liquidations_collector",
        "intelligence.macro.news_feed_collector",
        "intelligence.sentiment.collectors.microstructure_collector",
        "intelligence.sentiment.collectors.fear_greed_collector",
        "intelligence.sentiment.collectors.market_breadth_collector",
        "intelligence.sentiment.collectors.portfolio_collector",
        "intelligence.sentiment.collectors.macro_telemetry_collector",
        "intelligence.sentiment.collectors.pretrade_telemetry_collector",
    )

    @classmethod
    def create(cls, collector_id: str, *, start_sync: bool = False, **kwargs: Any) -> Any:
        collector_cls = cls._resolve_registered_class(collector_id)
        if kwargs:
            sync_flag = _parse_bool_flag(start_sync, default=False)
            return collector_cls(start_sync=sync_flag, **kwargs)
        return cls.get_collector(collector_cls, start_sync=start_sync)

    _FACTORY_LOCK = threading.RLock()

    @classmethod
    def get_collector(
        cls,
        collector_cls: type[TelemetryCacheCollectorInterface],
        *,
        start_sync: bool = False,
    ) -> Any:
        sync_flag = _parse_bool_flag(start_sync, default=False)
        key = f"{collector_cls.__name__}:producer" if sync_flag else collector_cls.__name__
        with cls._FACTORY_LOCK:
            inst = cls._instances.get(key)
            if inst is None:
                inst = collector_cls(start_sync=sync_flag)
                cls._instances[key] = inst
            return inst

    get_price_series_loader = LazyPluginRegistryFactory.bind_creator("price_series_loader")
    get_fleet_enricher = LazyPluginRegistryFactory.bind_creator("fleet_24h_and_microstructure")
    get_yahoo_chart_collector = LazyPluginRegistryFactory.bind_creator("equity_yahoo_5d_chart")


class _DiskBackedSymbolCollector(TelemetryCacheCollectorInterface, ABC):
    """Shared in-memory and disk snapshot caching base (Level 2) for external symbol telemetry collectors."""

    cls_name = "_DiskBackedSymbolCollector"
    _DISK_FILE_PREFIX: str = ""
    _SNAPSHOT_CLS: Any = None
    _QUOTE_ISOLATED: bool = False
    _DEFAULT_CACHE_TTL_SEC: float = 60.0
    _DEFAULT_DISK_TTL_SEC: float = 120.0
    _FALLBACK_CACHE_TTL_SEC: float = 60.0
    _FALLBACK_DISK_TTL_SEC: float = 120.0
    _SKIP_TOKENIZED_XSTOCKS: bool = False
    start_sync: bool = False

    def __init__(
        self,
        cache_ttl_sec: Any = None,
        cache_dir: Optional[str] = "cachedb",
        disk_ttl_sec: Any = None,
        *,
        start_sync: Optional[bool] = None,
    ) -> None:
        super().__init__(start_sync=start_sync)
        self.cache_ttl_sec = safe_nonneg_float(
            self._DEFAULT_CACHE_TTL_SEC if cache_ttl_sec is None else cache_ttl_sec,
            default=self._FALLBACK_CACHE_TTL_SEC,
        )
        self.cache_dir = cache_dir
        self.disk_ttl_sec = safe_nonneg_float(
            self._DEFAULT_DISK_TTL_SEC if disk_ttl_sec is None else disk_ttl_sec,
            default=self._FALLBACK_DISK_TTL_SEC,
        )
        self._cache: Dict[str, tuple[float, Any]] = {}
        self._stale_fallback_symbols: set[str] = set()
        self._cache_origin_dir: Optional[str] = self._effective_cache_dir()
        self._cache_lock = threading.RLock()
        self.ws_hub: Optional[Any] = None

    def _get_cache_lock(self) -> threading.RLock:
        lock = getattr(self, "_cache_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._cache_lock = lock
        return lock

    def _sync_cache_dir_scope(self) -> Optional[str]:
        """Clear in-memory snapshots whenever the resolved effective cache_dir changes (e.g. MPTRADE_CACHEDB_DIR switch)."""
        with self._get_cache_lock():
            eff_dir = self._effective_cache_dir()
            if "_cache_origin_dir" in self.__dict__ and eff_dir != self._cache_origin_dir:
                self._cache.clear()
                self._stale_fallback_symbols.clear()
            self._cache_origin_dir = eff_dir
            return eff_dir

    def _invoke_fetch_with_cache_dir(
        self,
        symbol_or_cache_dir: str,
        symbol: Optional[str] = None,
        *,
        allow_network: Optional[bool] = None,
        now: Optional[float] = None,
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        fetch_fn = getattr(self, "fetch", None)
        if not callable(fetch_fn):
            return None
        eff_sym = str(symbol) if (symbol is not None and str(symbol).strip()) else str(symbol_or_cache_dir)
        kw_dir = (kwargs or {}).get("cache_dir") or (kwargs or {}).get("cachedb_dir")
        override_dir: Optional[str] = None
        if kw_dir is not None and str(kw_dir).strip():
            override_dir = str(kw_dir).strip()
        elif symbol is not None and str(symbol).strip() and str(symbol_or_cache_dir or "").strip():
            override_dir = str(symbol_or_cache_dir).strip()
        eff_now = now if now is not None else (kwargs or {}).get("now_ts")
        prev_dir = self.cache_dir
        dir_changed = (
            override_dir is not None
            and override_dir != "cachedb"
            and str(override_dir) != str(prev_dir or "")
        )
        if not dir_changed:
            return fetch_fn(eff_sym, allow_network=allow_network, now=eff_now)
        with self._get_cache_lock():
            prev_dir = self.cache_dir
            self.cache_dir = override_dir
            self._sync_cache_dir_scope()
            try:
                return fetch_fn(eff_sym, allow_network=allow_network, now=eff_now)
            finally:
                self.cache_dir = prev_dir
                self._sync_cache_dir_scope()

    def read_snapshot(
        self,
        symbol_or_cache_dir: str = "cachedb",
        symbol: Optional[str] = None,
        *,
        now: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[Any]:
        """Read-only consumer accessor: return fresh snapshot from memory/disk cache in 0 ms without network or disk writes."""
        return self._invoke_fetch_with_cache_dir(
            symbol_or_cache_dir, symbol, allow_network=False, now=now, kwargs=kwargs
        )

    def collect(
        self,
        symbol_or_cache_dir: str,
        symbol: Optional[str] = None,
        *,
        allow_network: Optional[bool] = None,
        now: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[Any]:
        """Polymorphic collector entrypoint delegating to ``fetch(symbol, allow_network=..., now=...)``."""
        return self._invoke_fetch_with_cache_dir(
            symbol_or_cache_dir, symbol, allow_network=allow_network, now=now, kwargs=kwargs
        )

    def _effective_cache_dir(self) -> Optional[str]:
        return resolve_cache_dir_path(self.cache_dir)

    def _resolve_lookup_candidates(self, symbol: str, *, exact_only: bool = False) -> Tuple[str, List[Any]]:
        sym_clean = canonical_display_symbol(symbol) or symbol.strip().upper()
        if exact_only:
            cands_ex = list(dict.fromkeys([sym_clean, sym_clean.upper()]))
            return sym_clean, cands_ex
        quotes = compatible_quote_suffixes(symbol, default_usd=DEFAULT_USD_QUOTES) if self._QUOTE_ISOLATED else None
        raw_vars = cache_symbol_variants(symbol, quotes=quotes) if quotes is not None else cache_symbol_variants(symbol)
        return sym_clean, list(dict.fromkeys([sym_clean, *raw_vars]))

    def _lookup_cached(self, symbol: str, now: float, *, exact_only: bool = False) -> Tuple[Any, Any]:
        with self._get_cache_lock():
            self._sync_cache_dir_scope()
            sym_clean, cands = self._resolve_lookup_candidates(symbol, exact_only=exact_only)
            sym_clean_u = sym_clean.upper()
            first_cached = None
            for c in cands:
                if c not in self._cache:
                    continue
                entry = self._cache[c]
                snap_obj = entry[1] if isinstance(entry, tuple) and len(entry) >= 2 else entry
                if exact_only and str(getattr(snap_obj, "symbol", "") or "").strip().upper() != sym_clean_u:
                    continue
                if first_cached is None:
                    first_cached = entry
                c_ts = entry[0] if isinstance(entry, tuple) and len(entry) >= 2 else getattr(entry, "ts", None)
                if is_cache_fresh(c_ts, now, self.cache_ttl_sec):
                    return entry, snap_obj
            return first_cached, None

    def _read_disk_json(self, path: str) -> Optional[Dict[str, Any]]:
        read_fn = _resolve_module_fn(self, "read_json_dict", read_json_dict)
        if read_fn is not _ORIG_MODULE_FNS["read_json_dict"]:
            return read_fn(path, default=None, recover_previous=True)
        rec_fn = _resolve_module_fn(self, "read_json_dict_recovering", read_json_dict_recovering)
        return rec_fn(path, default=None)

    def _load_from_disk(self, symbol: str, now: float, *, ignore_ttl: bool = False, exact_only: bool = False) -> Optional[Any]:
        ignore_ttl_b = _parse_bool_flag(ignore_ttl, default=False)
        max_age = max(self.cache_ttl_sec, self.disk_ttl_sec)
        sym_clean, cands = self._resolve_lookup_candidates(symbol, exact_only=exact_only)
        sym_clean_u = sym_clean.upper()
        for cand in cands:
            p = telemetry_cache_file_path(self.cache_dir, self._DISK_FILE_PREFIX, cand)
            if not p:
                continue
            try:
                data = self._read_disk_json(p)
                if not isinstance(data, dict):
                    continue
                snapshot = self._SNAPSHOT_CLS.from_dict(data, cand)
                snap_sym = canonical_display_symbol(getattr(snapshot, "symbol", "") or cand) or str(getattr(snapshot, "symbol", "") or cand).strip().upper()
                if exact_only and snap_sym.upper() != sym_clean_u:
                    continue
                if is_cache_fresh(snapshot.ts, now, max_age):
                    if (
                        not ignore_ttl_b
                        and is_equity_symbol(sym_clean)
                        and self._DISK_FILE_PREFIX == "orderbook_depth"
                        and (safe_pos_float(getattr(snapshot, "spread_bps", None), default=0.0) or 0.0) > 200.0
                    ):
                        continue
                    with self._get_cache_lock():
                        if snap_sym:
                            self._cache[snap_sym] = (snapshot.ts, snapshot)
                        if not exact_only or snap_sym.upper() == sym_clean_u:
                            self._cache[sym_clean] = (snapshot.ts, snapshot)
                    return snapshot
                if ignore_ttl_b:
                    return snapshot
            except Exception as e:
                logger.debug("Failed loading %s snapshot from %s: %s", self._DISK_FILE_PREFIX, p, e)
        return None

    def _write_disk_json(self, path: str, payload: Dict[str, Any]) -> None:
        save_fn = _resolve_module_fn(self, "save_json_state", save_json_state)
        if save_fn is not _ORIG_MODULE_FNS["save_json_state"]:
            save_fn(path, payload, indent=2)
            return
        # Ephemeral high-frequency telemetry snapshots (15s-60s cadence) remain 100%
        # POSIX-atomic (tmp + os.replace) without ext4 fsync/jbd2 stalls or .previous churn.
        atomic_write_json(path, payload, indent=2, fsync=False)

    def _save_to_disk(self, snapshot: Any) -> None:
        if p := telemetry_cache_file_path(self.cache_dir, self._DISK_FILE_PREFIX, snapshot.symbol):
            try:
                self._write_disk_json(p, snapshot.to_dict())
            except Exception as e:
                logger.debug("Failed writing %s snapshot to %s: %s", self._DISK_FILE_PREFIX, p, e)

    def _is_exact_venue_symbol(self, sym_clean: str) -> bool:
        venue = venue_for_symbol(sym_clean)
        return bool(
            is_equity_symbol(sym_clean)
            or MarketDataProvider.is_exact_telemetry_symbol_venue(
                venue,
                quote_isolated=self._QUOTE_ISOLATED,
                multi_venue_base=_is_multi_venue_base(sym_clean),
            )
        )

    def _fallback_stale(self, symbol: str, cached: Any) -> Optional[Any]:
        sym_clean = (canonical_display_symbol(symbol) or symbol.strip().upper()) if isinstance(symbol, str) else ""
        res: Optional[Any] = None
        if isinstance(cached, tuple) and len(cached) >= 2:
            res = cached[1]
        elif cached and self._SNAPSHOT_CLS is not None and isinstance(cached, self._SNAPSHOT_CLS):
            res = cached
        else:
            res = self._load_from_disk(symbol, 0.0, ignore_ttl=True, exact_only=self._is_exact_venue_symbol(sym_clean))
        if res is not None and sym_clean:
            with self._get_cache_lock():
                stale_set = getattr(self, "_stale_fallback_symbols", None)
                if isinstance(stale_set, set):
                    stale_set.add(sym_clean)
        return res

    def _warn_and_fallback_stale(
        self,
        logger_inst: logging.Logger,
        label: str,
        symbol: str,
        exc: Exception,
        cached: Any,
    ) -> Any:
        logger_inst.warning("Could not fetch %s for %s: %s", label, symbol, exc)
        return self._fallback_stale(symbol, cached)

    def _prepare_fetch_or_equity(
        self,
        symbol: Any,
        allow_network: Any,
        now: Optional[float],
        equity_fetch_fn: Callable[[str, float, Any], Optional[Any]],
        label: str,
        logger_inst: logging.Logger,
    ) -> Tuple[Optional[str], float, Any, Optional[Any], bool]:
        sym_clean, now_f, cached, ready, should_fetch = self._prepare_fetch(symbol, allow_network, now)
        if not should_fetch or sym_clean is None:
            return None, now_f, cached, ready, False
        if is_equity_symbol(sym_clean):
            try:
                eq_res = equity_fetch_fn(sym_clean, now_f, cached)
            except Exception as eq_exc:
                eq_res = self._warn_and_fallback_stale(logger_inst, label, sym_clean, eq_exc, cached)
            else:
                if eq_res is None:
                    eq_res = self._fallback_stale(sym_clean, cached)
            return None, now_f, cached, eq_res, False
        return sym_clean, now_f, cached, None, True

    @staticmethod
    def _extract_equity_options_oi(
        ctx: Dict[str, Any], mark_px: float
    ) -> Tuple[float, float, float, float, float]:
        ctx_d = ctx if isinstance(ctx, dict) else {}
        px = safe_pos_float(mark_px, default=0.0) or 0.0
        call_oi = safe_nonneg_float(ctx_d.get("call_oi"), default=0.0) or 0.0
        put_oi = safe_nonneg_float(ctx_d.get("put_oi"), default=0.0) or 0.0
        total_opt = call_oi + put_oi
        oi_shares = total_opt * 100.0
        oi_usd = round(oi_shares * px, 2)
        return call_oi, put_oi, total_opt, oi_shares, oi_usd

    def record_snapshot(self, item: Any, save_to_disk: bool = False) -> None:
        self._sync_cache_dir_scope()
        if isinstance(item, dict):
            item = self._SNAPSHOT_CLS.from_dict(item)
        if item is None or not isinstance(getattr(item, "symbol", None), str) or not item.symbol.strip():
            return
        ts_val = safe_pos_float(getattr(item, "ts", None), default=None) or time.time()
        cache_k = canonical_display_symbol(item.symbol) or item.symbol.strip().upper()
        with self._get_cache_lock():
            self._cache[cache_k] = (ts_val, item)
        if _parse_bool_flag(save_to_disk, default=False):
            self._save_to_disk(item)

    def _sync_existing_sibling_disk_file(self, sym_clean: str, snapshot: Any) -> None:
        if not (p_exact := telemetry_cache_file_path(self.cache_dir, self._DISK_FILE_PREFIX, sym_clean)):
            return
        try:
            if not os.path.isfile(p_exact):
                return
            cur_d = self._read_disk_json(p_exact)
            cur_ts = safe_pos_float(cur_d.get("ts") if isinstance(cur_d, dict) else None, default=0.0) or 0.0
            snap_ts = safe_pos_float(getattr(snapshot, "ts", None), default=0.0) or 0.0
            if snap_ts > cur_ts + 5.0 and hasattr(snapshot, "to_dict"):
                d_copy = dict(snapshot.to_dict())
                d_copy["symbol"] = sym_clean
                self._write_disk_json(p_exact, d_copy)
        except Exception:
            pass

    def _prepare_fetch(
        self,
        symbol: Any,
        allow_network: Any,
        now: Optional[float],
    ) -> Tuple[Optional[str], float, Any, Optional[Any], bool]:
        if not isinstance(symbol, str) or not symbol.strip():
            return None, 0.0, None, None, False
        sym_clean = canonical_display_symbol(symbol) or symbol.strip().upper()
        if not sym_clean:
            return None, 0.0, None, None, False
        # BY DESIGN: Kraken spot tokenized equities (SPCXxUSD, ANTxUSD) have no perpetual futures or whale L/S;
        # short-circuit before memory/disk/base-variant lookup so stale/foreign snapshots never leak in.
        if self._SKIP_TOKENIZED_XSTOCKS and resolve_symbol_identity(sym_clean).is_tokenized_equity:
            return None, 0.0, None, None, False
        with self._get_cache_lock():
            stale_set = getattr(self, "_stale_fallback_symbols", None)
            if isinstance(stale_set, set):
                stale_set.discard(sym_clean)
        now_f = resolve_now_ts(now)
        if allow_network is None:
            allow_net_bool = (
                True
                if getattr(self, "_explicit_start_sync", None) is None
                else bool(getattr(self, "start_sync", False))
            )
        else:
            allow_net_bool = _parse_bool_flag(allow_network, default=False)
        if self._is_exact_venue_symbol(sym_clean):
            cached_ex, fresh_ex = self._lookup_cached(sym_clean, now_f, exact_only=True)
            if fresh_ex is not None:
                return sym_clean, now_f, cached_ex, fresh_ex, False
            disk_ex = self._load_from_disk(sym_clean, now_f, exact_only=True)
            if disk_ex is not None:
                return sym_clean, now_f, cached_ex, disk_ex, False
            if (
                is_equity_symbol(sym_clean)
                and is_rth_gate_enabled(getattr(self, "_enforce_rth_gate", None))
            ):
                try:
                    if resolve_symbol_market_session(sym_clean, now_f) not in ("REGULAR", "PRE", "POST"):
                        stale_disk = self._load_from_disk(sym_clean, now_f, ignore_ttl=True, exact_only=True)
                        stale_ts = safe_pos_float(getattr(stale_disk, "ts", None), default=0.0) or 0.0
                        stale_sp = safe_pos_float(getattr(stale_disk, "spread_bps", None), default=0.0) or 0.0
                        share_exec_sec = resolve_derived_telemetry_intervals().get("share_executor_interval_sec", 1800.0)
                        closed_rth_max_age_sec = 192.0 * share_exec_sec  # 192 * 30m = 96h (covers 3-day holiday weekend + overnight)
                        stale_was_open_rth = (
                            allow_net_bool
                            and not is_env_defined("MPTRADE_FORCE_RTH_GATE")
                            and stale_ts > 0.0
                            and bool(is_symbol_market_open(sym_clean, stale_ts))
                        )
                        stale_whale_legacy = self._DISK_FILE_PREFIX == "whale_snapshot" and (
                            (safe_pos_float(getattr(stale_disk, "taker_ratio_5m", None), default=1.0) or 1.0) < 0.176
                            or (safe_pos_float(getattr(stale_disk, "taker_ratio_5m", None), default=1.0) or 1.0) > 5.67
                            or (safe_pos_float(getattr(stale_disk, "top_traders_long_pct", None), default=0.0) or 0.0) <= 0.0
                            or abs(safe_float(getattr(stale_disk, "funding_rate", None), default=0.0) or 0.0) > 0.0
                        )
                        if (
                            stale_disk is not None
                            and 0.0 <= (now_f - stale_ts) < closed_rth_max_age_sec
                            and not stale_was_open_rth
                            and not (allow_net_bool and stale_whale_legacy)
                            and (self._DISK_FILE_PREFIX != "orderbook_depth" or stale_sp <= 200.0)
                        ):
                            with self._get_cache_lock():
                                self._cache[sym_clean] = (now_f, stale_disk)
                            return sym_clean, now_f, cached_ex, stale_disk, False
                except Exception:
                    pass
            if allow_net_bool:
                return sym_clean, now_f, cached_ex, None, True
        cached, fresh = self._lookup_cached(sym_clean, now_f, exact_only=False)
        if fresh is not None:
            if allow_net_bool and not self._QUOTE_ISOLATED and str(getattr(fresh, "symbol", "") or "").strip().upper() != sym_clean.upper():
                self._sync_existing_sibling_disk_file(sym_clean, fresh)
            return sym_clean, now_f, cached, fresh, False
        disk_snap = self._load_from_disk(sym_clean, now_f, exact_only=False)
        if disk_snap is not None:
            if allow_net_bool and not self._QUOTE_ISOLATED and str(getattr(disk_snap, "symbol", "") or "").strip().upper() != sym_clean.upper():
                self._sync_existing_sibling_disk_file(sym_clean, disk_snap)
            return sym_clean, now_f, cached, disk_snap, False
        return sym_clean, now_f, cached, None, allow_net_bool

    def _commit_snapshot(self, symbol: str, now: float, snapshot: Any) -> Any:
        with self._get_cache_lock():
            self._cache[symbol] = (now, snapshot)
        self._save_to_disk(snapshot)
        return snapshot

    def _resolve_ssot_price(
        self,
        symbol: str,
        *,
        max_age_sec: float = 60.0,
        now: Optional[float] = None,
    ) -> Optional[float]:
        """Resolve spot price for ``symbol`` from cacheManager SSOT stores (`cache_current_price.json` / `cache_24_price`)."""
        return resolve_ssot_price_from_cache(
            symbol,
            cache_dir=self.cache_dir,
            max_age_sec=max_age_sec,
            quote_isolated=bool(self._QUOTE_ISOLATED),
            now_ts=now,
        )

    @classmethod
    def _fetch_json_dict(
        cls,
        url: str,
        label: str,
        lookup_sym: str,
        *,
        timeout: float = 5.0,
        user_agent: str = "mptrade-intelligence/1.0",
    ) -> Dict[str, Any]:
        fetch_fn = _resolve_module_fn(cls, "fetch_public_json", fetch_public_json)
        is_hl_info = isinstance(url, str) and url.startswith("https://api.hyperliquid.xyz/info?")
        if fetch_fn is _ORIG_MODULE_FNS["fetch_public_json"] and is_hl_info:
            q_params: Dict[str, Any] = dict(urllib.parse.parse_qsl(url.split("?", 1)[1]))
            for int_k in ("nSigFigs", "mantissa"):
                if (int_v := exact_int(q_params.get(int_k), default=None)) is not None:
                    q_params[int_k] = int_v
            raw_data = fetch_json_post(
                "https://api.hyperliquid.xyz/info",
                q_params,
                timeout=timeout,
                headers={"User-Agent": user_agent},
            )
        else:
            raw_data = fetch_fn(url, timeout=timeout, user_agent=user_agent)
        if is_hl_info and isinstance(raw_data, list):
            return {"result_list": raw_data}
        if not isinstance(raw_data, dict):
            raise ValueError(f"Unexpected {label} payload for {lookup_sym}: {type(raw_data).__name__}")
        return raw_data

    @classmethod
    def _fetch_latest_json_row(
        cls,
        url: str,
        label: str,
        lookup_sym: str,
        *,
        timeout: float = 5.0,
        user_agent: str = "mptrade-whale/1.0",
    ) -> Tuple[Dict[str, Any], List[Any]]:
        fetch_fn = _resolve_module_fn(cls, "fetch_public_json", fetch_public_json)
        rows = fetch_fn(url, timeout=timeout, user_agent=user_agent)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty {label} response for {lookup_sym}")
        dict_rows = [r for r in rows if isinstance(r, dict)]
        if not dict_rows:
            raise ValueError(f"Empty {label} response for {lookup_sym}")
        if len(dict_rows) >= 2:
            ts_vals = [safe_float(r.get("timestamp") if r.get("timestamp") is not None else r.get("ts"), default=None) for r in dict_rows]
            if all(t is not None for t in ts_vals) and any(ts_vals[i] > ts_vals[i + 1] for i in range(len(ts_vals) - 1)):
                dict_rows = [r for _, r in sorted(zip(ts_vals, dict_rows), key=lambda pair: pair[0])]
                rows = dict_rows
        return dict_rows[-1], rows

    def _fetch_hyperliquid_asset_ctx(
        self,
        symbol: str,
        *,
        timeout: float = 4.0,
    ) -> Optional[Dict[str, Any]]:
        """Fetch the Hyperliquid `metaAndAssetCtxs` context dict for `symbol`'s base coin."""
        if not (base_coin := normalize_cache_base_asset(symbol)):
            return None
        raw = self._fetch_json_dict(
            "https://api.hyperliquid.xyz/info?type=metaAndAssetCtxs",
            "metaAndAssetCtxs",
            base_coin,
            timeout=timeout,
        )
        res_list = raw.get("result_list") if isinstance(raw, dict) else None
        if not isinstance(res_list, list) or len(res_list) < 2:
            return None
        meta, ctxs = res_list[0], res_list[1]
        universe = (meta.get("universe") if isinstance(meta, dict) else None) or []
        if not isinstance(universe, list) or not isinstance(ctxs, list):
            return None
        base_cf = base_coin.casefold()
        for idx, asset_info in enumerate(universe):
            if (
                isinstance(asset_info, dict)
                and str(asset_info.get("name") or "").casefold() == base_cf
                and idx < len(ctxs)
                and isinstance(ctxs[idx], dict)
            ):
                return ctxs[idx]
        return None

    _EQUITY_CTX_MEMO: Dict[str, Tuple[float, Optional[Dict[str, Any]]]] = {}
    _EQUITY_OPTIONS_MEMO: Dict[str, Tuple[float, Tuple[float, float, float, float]]] = {}
    _EQUITY_NO_OPTIONS_TS: Dict[str, float] = {}
    _EQUITY_MEMO_LOCK = threading.RLock()
    _EQUITY_TICKER_LOCKS: Dict[str, threading.RLock] = {}
    _OPT_OCC_RE = re.compile(r"\d{6}([CP])\d{8}$")

    @classmethod
    def _equity_ticker_lock(cls, ticker: str) -> threading.RLock:
        with cls._EQUITY_MEMO_LOCK:
            lk = cls._EQUITY_TICKER_LOCKS.get(ticker)
            if lk is None:
                lk = threading.RLock()
                cls._EQUITY_TICKER_LOCKS[ticker] = lk
            return lk

    def _populate_equity_options_context(
        self,
        ticker: str,
        ctx_out: Dict[str, Any],
        now: float,
        *,
        timeout: float = 2.5,
        opt_memo_ttl: float = 180.0,
        no_options_ttl: float = 1800.0,
        allow_cboe_fetch: bool = True,
    ) -> None:
        with self._EQUITY_MEMO_LOCK:
            cached_opt = self._EQUITY_OPTIONS_MEMO.get(ticker)
        if cached_opt is not None and 0.0 <= (now - cached_opt[0]) < opt_memo_ttl:
            c_oi, p_oi, c_vol, p_vol = cached_opt[1]
            ctx_out.update(call_oi=c_oi, put_oi=p_oi, call_vol=c_vol, put_vol=p_vol, _options_loaded=True)
            return

        call_oi = put_oi = call_vol = put_vol = 0.0
        with self._EQUITY_MEMO_LOCK:
            no_opt_ts = self._EQUITY_NO_OPTIONS_TS.get(ticker, 0.0)
        if allow_cboe_fetch and not (no_opt_ts > 0.0 and 0.0 <= (now - no_opt_ts) < no_options_ttl):
            cboe_paths = (
                (f"_{ticker}.json", f"{ticker}.json")
                if ticker in _require_feed_csv("cboe_index_tickers")
                else (f"{ticker}.json",)
            )
            found_opts = False
            got_valid_response = False
            cboe_tpl = _require_feed_str("cboe_delayed_options_url_template")
            for cboe_path in cboe_paths:
                try:
                    cb = self._fetch_json_dict(
                        cboe_tpl.format(option_path=str(cboe_path or "").strip().lstrip("/")),
                        "cboe_options",
                        ticker,
                        timeout=timeout,
                        user_agent="Mozilla/5.0",
                    )
                    if isinstance(cb, dict):
                        got_valid_response = True
                    opts = ((cb.get("data") or {}).get("options") if isinstance(cb, dict) else None) or []
                    if isinstance(opts, list) and opts:
                        found_opts = True
                        for opt in opts:
                            if not isinstance(opt, dict):
                                continue
                            m = self._OPT_OCC_RE.search(str(opt.get("option") or ""))
                            if not m:
                                continue
                            oi_v = safe_nonneg_float(opt.get("open_interest"), default=0.0) or 0.0
                            vol_v = safe_nonneg_float(opt.get("volume"), default=0.0) or 0.0
                            if m.group(1) == "C":
                                call_oi += oi_v
                                call_vol += vol_v
                            else:
                                put_oi += oi_v
                                put_vol += vol_v
                        break
                except Exception as cboe_exc:
                    if getattr(cboe_exc, "code", None) == 404 or "404" in str(cboe_exc):
                        got_valid_response = True
                    continue
            with self._EQUITY_MEMO_LOCK:
                if found_opts:
                    self._EQUITY_NO_OPTIONS_TS.pop(ticker, None)
                    lru_dict_put(self._EQUITY_OPTIONS_MEMO, ticker, (now, (call_oi, put_oi, call_vol, put_vol)), 32)
                elif got_valid_response:
                    lru_dict_put(self._EQUITY_NO_OPTIONS_TS, ticker, now, 64)
                elif cached_opt is not None:
                    call_oi, put_oi, call_vol, put_vol = cached_opt[1]
            ctx_out.update(
                call_oi=call_oi,
                put_oi=put_oi,
                call_vol=call_vol,
                put_vol=put_vol,
                _options_loaded=bool(found_opts or got_valid_response),
            )
            return
        elif not allow_cboe_fetch and cached_opt is not None:
            call_oi, put_oi, call_vol, put_vol = cached_opt[1]

        ctx_out.update(call_oi=call_oi, put_oi=put_oi, call_vol=call_vol, put_vol=put_vol, _options_loaded=True)

    def _fetch_equity_market_context(
        self,
        symbol: str,
        now: float,
        *,
        timeout: float = 5.0,
        include_options: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Fetch and memoize zero-cost equity quote, intraday 5m OHLCV, and Cboe options OI for ``symbol``."""
        ticker = normalize_cache_base_asset(symbol)
        if not ticker:
            return None
        derived_intervals = resolve_derived_telemetry_intervals()
        eq_session = resolve_symbol_market_session(symbol, now)
        is_ext_session = eq_session in ("PRE", "POST")
        ob_itv = derived_intervals.get("orderbook_interval_sec", 15.0)
        pos_memo_ttl = max(120.0, derived_intervals.get("derivatives_interval_sec", 30.0) * 4.0) if is_ext_session else max(8.0, ob_itv * 0.8)
        bars_memo_ttl = max(180.0, derived_intervals.get("whale_interval_sec", 60.0) * 3.0) if is_ext_session else max(60.0, derived_intervals.get("whale_interval_sec", 60.0))
        neg_memo_ttl = derived_intervals.get("whale_interval_sec", 60.0)
        opt_memo_ttl = max(180.0, neg_memo_ttl * 3.0)
        no_options_ttl = derived_intervals.get("share_executor_interval_sec", 1800.0)
        allow_cboe_fetch = (eq_session == "REGULAR") or not is_rth_gate_enabled(getattr(self, "_enforce_rth_gate", None))

        with self._equity_ticker_lock(ticker):
            with self._EQUITY_MEMO_LOCK:
                cached_ctx = self._EQUITY_CTX_MEMO.get(ticker)
            if cached_ctx is not None:
                memo_ttl = neg_memo_ttl if cached_ctx[1] is None else pos_memo_ttl
                if 0.0 <= (now - cached_ctx[0]) < memo_ttl:
                    if cached_ctx[1] is not None and include_options and not cached_ctx[1].get("_options_loaded"):
                        self._populate_equity_options_context(
                            ticker,
                            cached_ctx[1],
                            now,
                            timeout=timeout,
                            opt_memo_ttl=opt_memo_ttl,
                            no_options_ttl=no_options_ttl,
                            allow_cboe_fetch=allow_cboe_fetch,
                        )
                    return cached_ctx[1]

            def _parse_num(val: Any) -> Optional[float]:
                if val is None or isinstance(val, bool):
                    return None
                if isinstance(val, (int, float)):
                    return safe_pos_float(val, default=None)
                s = str(val).strip().replace("$", "").replace(",", "")
                if not s or s.upper() in ("N/A", "NA", "NONE", "-"):
                    return None
                if "x" in s.lower():
                    parts = [p.strip() for p in s.lower().split("x") if p.strip()]
                    if len(parts) == 2:
                        a, b = safe_pos_float(parts[0], default=None), safe_pos_float(parts[1], default=None)
                        if a is not None and b is not None:
                            return a * b
                return safe_pos_float(s, default=None)

            last_px = self._resolve_ssot_price(symbol, max_age_sec=86400.0, now=now) or 0.0
            best_bid = 0.0
            best_ask = 0.0
            bid_size_sh = 0.0
            ask_size_sh = 0.0
            daily_vol_sh = 0.0

            # 1. Nasdaq Public Quote API (L1 top-of-book & daily volume)
            nasdaq_ok = False
            q_ticker = urllib.parse.quote(str(ticker or "").strip())
            try:
                nq = self._fetch_json_dict(
                    _require_feed_str("nasdaq_equity_quote_url_template").format(symbol=q_ticker),
                    "nasdaq_quote",
                    ticker,
                    timeout=timeout,
                    user_agent="Mozilla/5.0",
                )
                pdata = ((nq.get("data") or {}).get("primaryData") if isinstance(nq, dict) else None) or {}
                if isinstance(pdata, dict):
                    if (lp := _parse_num(pdata.get("lastSalePrice"))) is not None:
                        last_px = lp
                        nasdaq_ok = True
                    if (bp := _parse_num(pdata.get("bidPrice"))) is not None:
                        best_bid = bp
                        nasdaq_ok = True
                    if (ap := _parse_num(pdata.get("askPrice"))) is not None:
                        best_ask = ap
                        nasdaq_ok = True
                    if (bs := _parse_num(pdata.get("bidSize"))) is not None:
                        bid_size_sh = bs
                    if (as_ := _parse_num(pdata.get("askSize"))) is not None:
                        ask_size_sh = as_
                    if (dv := _parse_num(pdata.get("volume"))) is not None:
                        daily_vol_sh = dv
            except Exception:
                pass

            # 2. Yahoo 5d/5m Intraday OHLCV + Extended-Hours Quote (reused within bars_memo_ttl while L1 quote refreshes faster)
            prev_ctx = cached_ctx[1] if (cached_ctx is not None and isinstance(cached_ctx[1], dict)) else None
            if not nasdaq_ok and daily_vol_sh <= 0.0 and prev_ctx is not None:
                daily_vol_sh = safe_pos_float(prev_ctx.get("daily_vol_sh"), default=0.0) or 0.0
            prev_bars_ts = safe_pos_float(prev_ctx.get("_bars_ts") if prev_ctx else None, default=0.0) or 0.0
            reuse_bars = bool(
                prev_ctx is not None
                and prev_ctx.get("bars")
                and prev_bars_ts > 0.0
                and 0.0 <= (now - prev_bars_ts) < bars_memo_ttl
            )
            bars: List[Tuple[float, float, float, float, float, float]] = []
            mkt_state = ""
            reg_close: Optional[float] = None
            ext_px: Optional[float] = None
            ext_vs_rth_pct: Optional[float] = None
            bars_ts_out = now
            yahoo_ok = False
            if reuse_bars and prev_ctx is not None:
                bars = list(prev_ctx.get("bars") or ())
                mkt_state = str(prev_ctx.get("market_state") or "")
                reg_close = prev_ctx.get("regular_close_price")
                ext_px = prev_ctx.get("extended_price")
                ext_vs_rth_pct = prev_ctx.get("ext_vs_rth_pct")
                bars_ts_out = prev_bars_ts
                if last_px <= 0.0 and bars:
                    last_px = bars[-1][4]
            else:
                try:
                    yh = self._fetch_json_dict(
                        _require_feed_str("yahoo_equity_chart_5d_url_template").format(symbol=q_ticker),
                        "yahoo_chart_5m",
                        ticker,
                        timeout=timeout,
                        user_agent="Mozilla/5.0",
                    )
                    meta, bars = extract_yahoo_chart_ohlcv_bars(yh)
                    pts_c = [(b[0], b[4]) for b in bars]
                    mkt_state, yh_px, ext_px = resolve_yahoo_chart_market_state_and_price(meta, pts_c, now_ts=now)
                    reg_close = safe_pos_float(meta.get("regularMarketPrice") if isinstance(meta, dict) else None, default=None)
                    yahoo_ok = bool(bars or yh_px is not None or ext_px is not None or reg_close is not None)
                    if mkt_state in ("PRE", "POST", "PREPRE", "POSTPOST", "OVERNIGHT") and ext_px is not None:
                        last_px = yh_px or ext_px
                        if reg_close is not None and reg_close > 0.0 and abs(last_px - reg_close) / reg_close >= 0.0005:
                            ext_vs_rth_pct = round(((last_px - reg_close) / reg_close) * 100.0, 2)
                    elif last_px <= 0.0 and yh_px is not None:
                        last_px = yh_px
                    elif bars and last_px <= 0.0:
                        last_px = bars[-1][4]
                except Exception:
                    if prev_ctx is not None and prev_ctx.get("bars"):
                        bars = list(prev_ctx.get("bars") or ())
                        mkt_state = str(prev_ctx.get("market_state") or "")
                        reg_close = prev_ctx.get("regular_close_price")
                        ext_px = prev_ctx.get("extended_price")
                        ext_vs_rth_pct = prev_ctx.get("ext_vs_rth_pct")
                        bars_ts_out = prev_bars_ts

            if (not nasdaq_ok and not yahoo_ok and not reuse_bars) or (last_px <= 0.0 and not bars):
                if prev_ctx is None:
                    with self._EQUITY_MEMO_LOCK:
                        lru_dict_put(self._EQUITY_CTX_MEMO, ticker, (now, None), 32)
                return None

            ctx_out: Dict[str, Any] = {
                "ticker": ticker,
                "last_price": last_px,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "bid_size_sh": bid_size_sh,
                "ask_size_sh": ask_size_sh,
                "daily_vol_sh": daily_vol_sh,
                "bars": bars,
                "_bars_ts": bars_ts_out,
                "market_state": mkt_state,
                "regular_close_price": reg_close,
                "extended_price": ext_px,
                "ext_vs_rth_pct": ext_vs_rth_pct,
                "call_oi": 0.0,
                "put_oi": 0.0,
                "call_vol": 0.0,
                "put_vol": 0.0,
                "_options_loaded": False,
            }
            with self._EQUITY_MEMO_LOCK:
                lru_dict_put(self._EQUITY_CTX_MEMO, ticker, (now, ctx_out), 32)
            if include_options:
                self._populate_equity_options_context(
                    ticker,
                    ctx_out,
                    now,
                    timeout=timeout,
                    opt_memo_ttl=opt_memo_ttl,
                    no_options_ttl=no_options_ttl,
                    allow_cboe_fetch=allow_cboe_fetch,
                )
            return ctx_out

    def _resolve_equity_context_bars_and_price(
        self,
        symbol: str,
        now: float,
        *,
        include_options: bool = True,
        require_positive_price: bool = True,
    ) -> Optional[Tuple[Dict[str, Any], list, float]]:
        """Fetch equity market context and resolve ``(ctx, bars, mark_px)``."""
        ctx = self._fetch_equity_market_context(
            symbol, now, include_options=include_options
        )
        if not isinstance(ctx, dict):
            return None
        raw_bars = ctx.get("bars")
        bars = [
            b
            for b in (raw_bars if isinstance(raw_bars, (list, tuple)) else ())
            if isinstance(b, (list, tuple)) and len(b) >= 6
        ]
        last_bar_px = safe_pos_float(bars[-1][4], default=0.0) if bars else 0.0
        mark_px = safe_pos_float(ctx.get("last_price"), default=0.0) or last_bar_px or 0.0
        if require_positive_price and mark_px <= 0.0:
            return None
        if not require_positive_price and mark_px <= 0.0 and not bars:
            return None
        return ctx, bars, mark_px


# ============================================================================
# Read-Only Collector Singletons (SSOT for Guards & Pre-Trade Telemetry)
# ============================================================================

_READONLY_COLLECTOR_SINGLETONS: Dict[str, Any] = {
    "_whale_collector": None,
    "_orderbook_collector": None,
    "_derivatives_collector": None,
    "_onchain_flow_collector": None,
}
_READONLY_COLLECTOR_LOCK = threading.RLock()
_ORIG_COLLECTOR_GETTERS: Dict[str, Any] = {}


def _resolve_readonly_collector(
    getter_name: str,
    attr_name: str,
    module_path: str,
    cls_name: str,
) -> Any:
    """Resolve a read-only collector singleton while honoring ``external_order_guard`` overrides."""
    with _READONLY_COLLECTOR_LOCK:
        eog_mod = sys.modules.get("external_order_guard")
        if eog_mod is not None:
            orig_getter = _ORIG_COLLECTOR_GETTERS.get(getter_name)
            patched_getter = eog_mod.__dict__.get(getter_name)
            if callable(patched_getter) and patched_getter is not orig_getter:
                return patched_getter()
            if attr_name in eog_mod.__dict__:
                cur = eog_mod.__dict__.get(attr_name)
                if cur is not None:
                    return cur
        else:
            cur = _READONLY_COLLECTOR_SINGLETONS.get(attr_name)
            if cur is not None:
                return cur

        cls_obj = getattr(importlib.import_module(module_path), cls_name)
        cur = cls_obj(start_sync=False)
        _READONLY_COLLECTOR_SINGLETONS[attr_name] = cur
        if eog_mod is not None:
            setattr(eog_mod, attr_name, cur)
        return cur


get_whale_collector = partial(
    _resolve_readonly_collector,
    "get_whale_collector",
    "_whale_collector",
    "intelligence.external.collectors.whale_positioning_collector",
    "WhalePositioningCollector",
)
get_orderbook_collector = partial(
    _resolve_readonly_collector,
    "get_orderbook_collector",
    "_orderbook_collector",
    "intelligence.external.collectors.orderbook_depth_collector",
    "OrderbookDepthCollector",
)
get_derivatives_collector = partial(
    _resolve_readonly_collector,
    "get_derivatives_collector",
    "_derivatives_collector",
    "intelligence.external.collectors.derivatives_telemetry_collector",
    "DerivativesTelemetryCollector",
)
get_onchain_flow_collector = partial(
    _resolve_readonly_collector,
    "get_onchain_flow_collector",
    "_onchain_flow_collector",
    "intelligence.external.collectors.onchain_flow_collector",
    "OnChainFlowCollector",
)


_ORIG_COLLECTOR_GETTERS.update({
    "get_whale_collector": get_whale_collector,
    "get_orderbook_collector": get_orderbook_collector,
    "get_derivatives_collector": get_derivatives_collector,
    "get_onchain_flow_collector": get_onchain_flow_collector,
})
