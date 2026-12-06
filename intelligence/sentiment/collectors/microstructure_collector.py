"""Spot/perpetual microstructure, 24h/7d price series loader, and reference symbol discovery collector."""
from __future__ import annotations

import glob as _glob
import logging
import math
import os
import threading
import time as _time
from abc import ABC
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from botcore import (
    clean_scale,
    coerce_dict_maps,
    extract_current_price_item,
    first_epoch_sec,
    first_pos_float,
    is_live_network_backfill_enabled,
    is_offline_disk_cache_enabled,
    load_dotenv,
    lru_dict_put,
    normalize_epoch_sec,
    normalize_timestamp_ms,
    obj_attr,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
    safe_pos_int,
    _prices_diverged,
)
from cachepaths import (
    CACHE_CURRENT_PRICE_FILENAME,
    CACHE_DERIVATIVES_TELEMETRY_PREFIX,
    cache_24_price_filename,
    cache_365_price_filename,
    cache_ohlc_24h_filename,
    cache_ohlc_bars_filename,
    cache_path,
    CACHE_ORDERBOOK_DEPTH_PREFIX,
    CACHE_REALIZED_LIQUIDATIONS_FILENAME,
    cache_symbol_variants,
    CACHE_WATCHER_ALL_PRICE_FILENAME,
    CACHE_WHALE_SNAPSHOT_PREFIX,
    cachedb_root_for_file,
    canonical_base_asset,
    clean_symbol_key,
    clean_upper_scalar,
    compatible_quote_suffixes,
    ensure_quote_suffix,
    has_equity_suffix,
    is_equity_venue,
    is_fiat_usd_pair,
    is_shadow_or_paper_state_filename,
    normalize_venue_name,
    price_cache_filename_variants,
    resolve_cache_dir_path,
    resolve_cachedb_filepath,
    resolve_venue_runtime_dir,
)
Cache24PriceManager: Any = None
Cache365PriceManager: Any = None
CacheCurrentPriceManager: Any = None
CachePriceManagerBase: Any = None
CacheSparsePriceManager: Any = None
CacheShortTrendManager: Any = None
CacheLongTrendManager: Any = None
CacheOrderFilledManager: Any = None
CacheOrderOpenManager: Any = None
CacheBalanceManager: Any = None
CacheTradeManager: Any = None
CacheAssetValueManager: Any = None
CacheAccountManagerBase: Any = None
BALANCE_SYNC_INTERVAL_SEC: Any = None
OPEN_ORDER_SYNC_INTERVAL_SEC: Any = None


_CACHEPRICE_BIND_LOCK = threading.RLock()


def ensure_cacheprice_classes_bound() -> None:
    global Cache24PriceManager, Cache365PriceManager, CacheCurrentPriceManager, CachePriceManagerBase, CacheSparsePriceManager
    global CacheShortTrendManager, CacheLongTrendManager, CacheOrderFilledManager, CacheOrderOpenManager, CacheBalanceManager, CacheTradeManager, CacheAssetValueManager
    global CacheAccountManagerBase, BALANCE_SYNC_INTERVAL_SEC, OPEN_ORDER_SYNC_INTERVAL_SEC
    if (
        Cache24PriceManager is not None
        and CacheShortTrendManager is not None
        and CacheOrderFilledManager is not None
        and CacheOrderOpenManager is not None
        and CacheBalanceManager is not None
        and CacheAccountManagerBase is not None
        and BALANCE_SYNC_INTERVAL_SEC is not None
        and OPEN_ORDER_SYNC_INTERVAL_SEC is not None
    ):
        return
    with _CACHEPRICE_BIND_LOCK:
        if (
            Cache24PriceManager is not None
            and CacheShortTrendManager is not None
            and CacheOrderFilledManager is not None
            and CacheOrderOpenManager is not None
            and CacheBalanceManager is not None
            and CacheAccountManagerBase is not None
            and BALANCE_SYNC_INTERVAL_SEC is not None
            and OPEN_ORDER_SYNC_INTERVAL_SEC is not None
        ):
            return
        load_dotenv()
        from cacheaccount import (
            BALANCE_SYNC_INTERVAL_SEC as _BAL_SYNC_ITV,
            CacheAccountManagerBase as _CABase,
            CacheAssetValueManager as _CAV,
            CacheBalanceManager as _CBal,
            CacheOrderFilledManager as _COrdFilled,
            CacheOrderOpenManager as _COrdOpen,
            CacheTradeManager as _CTrd,
            OPEN_ORDER_SYNC_INTERVAL_SEC as _OO_SYNC_ITV,
        )
        from cacheprice import (
            Cache24PriceManager as _C24,
            Cache365PriceManager as _C365,
            CacheCurrentPriceManager as _CCP,
            CachePriceManagerBase as _CPBase,
            CacheSparsePriceManager as _CSparse,
        )
        try:
            from cachetrend import (
                CacheLongTrendManager as _CLT,
                CacheShortTrendManager as _CST,
            )
        except ImportError:
            _CLT = None
            _CST = None

        Cache24PriceManager = _C24
        Cache365PriceManager = _C365
        CacheCurrentPriceManager = _CCP
        CachePriceManagerBase = _CPBase
        CacheSparsePriceManager = _CSparse
        CacheShortTrendManager = _CST
        CacheLongTrendManager = _CLT
        CacheOrderFilledManager = _COrdFilled
        CacheOrderOpenManager = _COrdOpen
        CacheBalanceManager = _CBal
        CacheTradeManager = _CTrd
        CacheAssetValueManager = _CAV
        CacheAccountManagerBase = _CABase
        BALANCE_SYNC_INTERVAL_SEC = _BAL_SYNC_ITV
        OPEN_ORDER_SYNC_INTERVAL_SEC = _OO_SYNC_ITV
        if "CompositeSymbolPriceSeriesLoader" in globals():
            CompositeSymbolPriceSeriesLoader.price_24_cls = _C24
            CompositeSymbolPriceSeriesLoader.price_365_cls = _C365
            CompositeSymbolPriceSeriesLoader.price_sparse_cls = _CSparse
            CompositeSymbolPriceSeriesLoader.current_price_cls = _CCP
from intelligence.external.collectors.base_collector import (
    TelemetryCacheCollectorInterface,
    TelemetryCollectorFactory,
    collector_used_stale_fallback,
    round_spread_bps,
)
from intelligence.external.collectors.derivatives_telemetry_collector import DerivativesTelemetryCollector
from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
from intelligence.external.collectors.whale_positioning_collector import WhalePositioningCollector
from intelligence.macro_sentiment_ssot import (
    SHORT_KINEMATIC_METRIC_KEYS,
    callable_identity_anchor,
    load_cached_btc_24h_change_pct,
    load_microstructure_cycle_history,
    load_venue_balances_state,
    lookup_symbol_cache_items,
    normalize_funding_8h_and_apr,
    resolve_read_json_cached,
    same_callable_anchor,
    save_microstructure_cycle_history,
    parse_ts_px_row,
    _extract_sorted_ts_px,
)
from intelligence.sentiment.evaluators.microstructure_evaluator import (
    first_variant_dict,
    compute_liquidation_clusters,
    enrich_microstructure_cvd,
    evaluate_microstructure_cycle_deltas,
    reconcile_spot_and_orderbook_microstructure,
    rescale_orderbook_walls_to_price,
    should_rescale_usd_sibling_walls,
)
from intelligence.sentiment.evaluators.tca_risk_evaluator import (
    resolve_symbol_price,
)
from providers.ohlc_utils import normalize_ohlc_row, normalize_yahoo_5d_chart_bars
from providers.portfolio_valuation import reprice_position_balance_fields
from intelligence.sentiment.evaluators.asset_session_policy import (
    Continuous24x7SessionPolicy,
    EquityRthSessionPolicy,
    resolve_asset_session_policy,
)
from intelligence.sentiment.evaluators.price_series_evaluator import (
    append_newer_24h_to_7d_vals,
    build_compact_4h_ohlc_bars,
    collapse_watcher_equity_series,
    compute_24h_price_metrics,
    compute_7d_range_metrics,
    compute_atr_multi_horizon,
    compute_series_kinematics,
    compute_session_vwap_metrics,
    compute_va_breakout_hold_min,
    compute_volume_profile_metrics,
    compute_volume_rvol_metrics,
    extract_archive_24h_and_7d_slices,
    override_series_tail_close,
    pct_delta,
    prepend_older_non_diverged_points,
    prune_closed_equity_stale_metrics,
    recalculate_live_price_geometry,
    restore_rth_metric_anchors,
    round_opt_px,
    sort_ts_rows,
    apply_24h_series_enrichment,
    _extract_ohlc_series_points,
    LAST_7D_4H_BARS_BY_SYM,
    LAST_7D_SPAN_MS_BY_SYM,
    _SHORT_SLOPE_OVERRIDE_KEYS,
    OPTIONAL_7D_SWING_METRIC_KEYS,
    STALE_SHORT_24H_KEYS,
)
from instrument_registry import (
    canonical_display_symbol,
    casefold_get,
    coalesce_symbol_case_variants,
    disabled_registry_symbols,
    discover_hyperliquid_spot,
    is_equity_symbol,
    is_symbol_market_open,
    load_registry,
    resolve_symbol_identity,
    resolve_symbol_market_session,
)
from providers import t212_provider as _t212_prov_mod
from providers.base import MarketDataProvider
from providers.market_api import api as mkt
from state_io import (
    cachedb_exists,
    generation_file_lock,
    read_json_dict,
    read_json_dict_recovering as _default_read_json_cached,
    read_json_recovering,
    read_jsonl_or_json_dict_cached,
    read_jsonl_records_since_span,
    read_tail_jsonl_records,
    save_json_state,
)

_ORIG_COMPUTE_24H_METRICS = compute_24h_price_metrics


def _call_compute_24h(
    series: list,
    *,
    is_equity: bool = False,
    series_7d_ts_px: Optional[list] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    if compute_24h_price_metrics is _ORIG_COMPUTE_24H_METRICS:
        return compute_24h_price_metrics(
            series,
            is_equity=is_equity,
            series_7d_ts_px=series_7d_ts_px,
            now_ts=now_ts,
        ) or {}
    return compute_24h_price_metrics(series) or {}

read_json_cached = _default_read_json_cached
_MEMO_LOCK = threading.RLock()
_FALLBACK_PROVIDER_OHLC_FNS: Dict[str, Any] = {}
_FALLBACK_OHLC_SERIES_CACHE: Dict[Tuple[str, Any, str, int], Tuple[float, Any, Any]] = {}
_PRICE_SERIES_MEMO: Dict[Tuple[str, str, bool, Tuple[str, ...]], Tuple[Any, list, list, float]] = {}
_ARCH_FILE_MEMO: Dict[Tuple[str, int, Tuple[str, ...]], Tuple[Tuple[int, int], list]] = {}
EQ_YAHOO_CHART_MEMO: Dict[str, Tuple[float, Any]] = {}

logger = logging.getLogger("intelligence.sentiment.microstructure_collector")

_resolve_read_json_cached = resolve_read_json_cached


def _resolve_now_and_read_json(
    now_ts: Any = None, read_json_fn: Any = None
) -> Tuple[float, Any]:
    if callable(now_ts) and read_json_fn is None:
        read_json_fn, now_ts = now_ts, None
    return resolve_now_ts(now_ts), _resolve_read_json_cached(read_json_fn)


def _filter_ohlc_closes_since(
    series_obj: Any,
    cutoff_ts: float,
    max_ts: Optional[float] = None,
) -> List[float]:
    ts_seq = getattr(series_obj, "timestamps", None) or ()
    cl_seq = getattr(series_obj, "closes", None) or ()
    if not isinstance(ts_seq, (list, tuple)) or not isinstance(cl_seq, (list, tuple)):
        return []
    cutoff_s = normalize_epoch_sec(cutoff_ts, default=0.0, allow_zero=True) or 0.0
    max_s = normalize_epoch_sec(max_ts, default=None, allow_zero=True) if max_ts is not None else None
    timed_out: List[Tuple[float, float]] = []
    for raw_ts, raw_px in zip(ts_seq, cl_seq):
        ts_s = normalize_epoch_sec(raw_ts, default=None)
        px_v = safe_pos_float(raw_px, default=None)
        if ts_s is not None and px_v is not None and ts_s >= cutoff_s and (max_s is None or ts_s <= max_s):
            timed_out.append((ts_s, px_v))
    return [px_v for _, px_v in sorted(timed_out, key=lambda x: x[0])]


def _wrap_cached_ohlc_fn(
    prov_key: str,
    raw_fn_or_factory: Any,
    ttl_sec: float = 60.0,
    *,
    is_factory: bool = False,
) -> Any:
    resolved_fn: Any = None if is_factory else raw_fn_or_factory

    def _cached_ohlc(s_arg: str, interval_min: int) -> Any:
        nonlocal resolved_fn
        with _MEMO_LOCK:
            if resolved_fn is None and is_factory and callable(raw_fn_or_factory):
                resolved_fn = raw_fn_or_factory()
            fn = resolved_fn
        if not callable(fn):
            return None
        fn_id, fn_anchor = callable_identity_anchor(fn)
        ck = (prov_key, fn_id, clean_upper_scalar(s_arg) or "", safe_pos_int(interval_min, default=1) or 1)
        now_s = resolve_now_ts(None)
        with _MEMO_LOCK:
            hit = _FALLBACK_OHLC_SERIES_CACHE.get(ck)
        if hit is not None and len(hit) >= 3 and same_callable_anchor(hit[2], fn_anchor) and 0.0 <= (now_s - hit[0]) < ttl_sec:
            return hit[1]
        res = fn(s_arg, interval_min)
        if res is not None and getattr(res, "closes", None):
            with _MEMO_LOCK:
                lru_dict_put(_FALLBACK_OHLC_SERIES_CACHE, ck, (now_s, res, fn_anchor), 128)
        return res

    return _cached_ohlc


def resolve_fallback_ohlc_fn(sym: str, inst_by_sym: Optional[Dict[str, Any]] = None) -> Optional[Any]:
    sym_u = str(sym or "").strip().upper()
    sym_clean = clean_symbol_key(sym_u)
    inst_map = inst_by_sym or {}
    routed_prov = mkt.resolve_crypto_ohlc_provider(sym_u)
    routed_key = normalize_venue_name(routed_prov)
    inst_obj = (
        (inst_map.get(f"{routed_key}:{sym_clean}") if routed_key else None)
        or inst_map.get(sym)
        or inst_map.get(sym_u)
        or inst_map.get(sym_clean)
    )
    ohlc_fn = getattr(getattr(inst_obj, "_provider", None), "ohlc_series", None)
    if callable(ohlc_fn) or not is_live_network_backfill_enabled():
        return ohlc_fn if callable(ohlc_fn) else None
    try:
        if routed_key:
            with _MEMO_LOCK:
                if routed_key not in _FALLBACK_PROVIDER_OHLC_FNS:
                    _FALLBACK_PROVIDER_OHLC_FNS[routed_key] = _wrap_cached_ohlc_fn(
                        routed_key,
                        lambda pk=routed_key: getattr(mkt.provider_by_name(pk), "ohlc_series", None),
                        is_factory=True,
                    )
                cached_fn = _FALLBACK_PROVIDER_OHLC_FNS.get(routed_key)
            if callable(cached_fn):
                return cached_fn
    except Exception:
        pass
    return None


def load_stitched_7d_ohlc_closes(
    ohlc_fn: Any,
    sym: str,
    now_ts: float,
    m24: Optional[Dict[str, Any]] = None,
    cur_px: float = 0.0,
) -> List[float]:
    if not callable(ohlc_fn):
        return []
    s60, cutoff_7d = ohlc_fn(sym, 60), now_ts - 7 * 86400.0
    s60_ts = sorted(
        ts_s
        for raw_ts in (getattr(s60, "timestamps", None) or ())
        if (ts_s := normalize_epoch_sec(raw_ts, default=None)) is not None
    )
    vals_7d = _filter_ohlc_closes_since(s60, cutoff_7d)
    if s60_ts and (s60_ts[-1] - s60_ts[0]) < 6.75 * 86400.0:
        try:
            s240 = ohlc_fn(sym, 240)
            first_s60 = s60_ts[0] - 1800.0
            older_7d = _filter_ohlc_closes_since(s240, cutoff_7d, max_ts=first_s60)
            if older_7d:
                vals_7d = older_7d + vals_7d
        except Exception:
            pass
    if len(vals_7d) >= 2:
        if isinstance(m24, dict):
            tail_start = max(0, len(vals_7d) - 24)
            l24_ex = safe_pos_float(m24.get("low_24h"), default=None)
            h24_ex = safe_pos_float(m24.get("high_24h"), default=None)
            if l24_ex is not None and not _prices_diverged(l24_ex, vals_7d[-1]):
                min_idx = min(range(tail_start, len(vals_7d)), key=lambda i: vals_7d[i])
                if l24_ex < vals_7d[min_idx]:
                    vals_7d.insert(min_idx, l24_ex)
            if h24_ex is not None and not _prices_diverged(h24_ex, vals_7d[-1]):
                max_idx = max(range(tail_start, len(vals_7d)), key=lambda i: vals_7d[i])
                if h24_ex > vals_7d[max_idx]:
                    vals_7d.insert(max_idx, h24_ex)
        if cur_px > 0 and not _prices_diverged(cur_px, vals_7d[-1]) and abs(cur_px - vals_7d[-1]) > 1e-9:
            vals_7d.append(cur_px)
    return vals_7d


def _extract_cached_items_series(data: Any, cands: list[str]) -> list:
    return (
        lookup_symbol_cache_items(
            data,
            cand_keys=cands,
            allow_base_fallback=False,
            single_item_quote_fallback=True,
            require_list=True,
            unwrap_items=True,
        )
        or []
    )


_REL_CANDIDATE_FILENAME_MEMO: Dict[Tuple[Tuple[str, ...], bool], Tuple[Tuple[bool, str], ...]] = {}


def _candidate_cache_paths(cachedb_dir: str, *basenames: str) -> list[str]:
    return [str(resolve_cachedb_filepath(os.path.join(cachedb_dir, bn))) for bn in basenames]


def _append_file_stat(stat_list: List[Tuple[str, int, int]], cand_sp: str) -> None:
    try:
        st = os.stat(cand_sp)
        stat_list.append((cand_sp, st.st_mtime_ns, st.st_size))
    except OSError:
        pass


def _stat_candidate_price_files(cachedb_dir: str, *basenames: str) -> List[Tuple[str, int, int]]:
    base_dir = str(cachedb_dir)
    norm_base = base_dir.replace("\\", "/").rstrip("/")
    try:
        flat_entries = set(os.listdir(base_dir))
    except OSError:
        flat_entries = set()
    sub_dir = os.path.join(base_dir, "prices")
    sub_entries: set[str] = set()
    has_sub_dir = "prices" in flat_entries and os.path.isdir(sub_dir)
    if has_sub_dir:
        try:
            sub_entries = set(os.listdir(sub_dir))
        except OSError:
            has_sub_dir = False
    if not flat_entries and not sub_entries and not norm_base.endswith("/prices"):
        return []
    stat_list: List[Tuple[str, int, int]] = []
    if norm_base.endswith("/prices") or (
        has_sub_dir
        and any(
            (bn in flat_entries or (bn + ".previous") in flat_entries) and bn not in sub_entries
            for bn in basenames
        )
    ):
        for sp in _candidate_cache_paths(cachedb_dir, *basenames):
            for cand_sp in (sp, sp + ".previous") if Cache24PriceManager.FILE_PREFIX in sp else (sp,):
                _append_file_stat(stat_list, cand_sp)
        return stat_list
    rel_key = (basenames, has_sub_dir)
    with _MEMO_LOCK:
        rel_cands = _REL_CANDIDATE_FILENAME_MEMO.get(rel_key)
    if rel_cands is None:
        built: List[Tuple[bool, str]] = []
        for bn in basenames:
            rel_p = os.path.join("prices", bn) if has_sub_dir else bn
            is_sub = rel_p.replace("\\", "/").startswith("prices/")
            fname = os.path.basename(rel_p)
            built.append((is_sub, fname))
            if Cache24PriceManager.FILE_PREFIX in fname:
                built.append((is_sub, fname + ".previous"))
        rel_cands = tuple(built)
        with _MEMO_LOCK:
            if len(_REL_CANDIDATE_FILENAME_MEMO) > 256:
                _REL_CANDIDATE_FILENAME_MEMO.clear()
            _REL_CANDIDATE_FILENAME_MEMO[rel_key] = rel_cands
    for is_sub, fname in rel_cands:
        if fname in (sub_entries if is_sub else flat_entries):
            _append_file_stat(stat_list, os.path.join(sub_dir if is_sub else base_dir, fname))
    return stat_list


def _read_archive_series_file(
    arch_path: str,
    cands: list[str],
    cands_upper: set[str],
    cands_upper_tup: Tuple[str, ...],
    _rj: Any,
    is_default_rj: bool,
    max_b: int = 1024 * 1024,
    span_ms: Optional[float] = None,
) -> list:
    if not os.path.exists(arch_path):
        return []
    ensure_cacheprice_classes_bound()
    try:
        if arch_path.endswith(".json"):
            aser = sort_ts_rows(_extract_cached_items_series(_rj(arch_path), cands))
            return list(aser) if len(aser) >= 2 else []
        arch_key: Optional[Tuple[str, int, Tuple[str, ...]]] = None
        arch_sig: Optional[Tuple[int, int]] = None
        use_span_seek = False
        try:
            ast = os.stat(arch_path)
            use_span_seek = bool(span_ms is not None and span_ms > 0.0 and ast.st_size > max_b)
            if is_default_rj:
                key_budget = -round(span_ms) if use_span_seek and span_ms is not None else max_b
                arch_key = (os.path.abspath(arch_path), key_budget, cands_upper_tup)
                arch_sig = (ast.st_mtime_ns, ast.st_size)
                with _MEMO_LOCK:
                    hit_arch = _ARCH_FILE_MEMO.get(arch_key)
                if hit_arch is not None and hit_arch[0] == arch_sig:
                    return [list(r) for r in hit_arch[1]]
        except OSError:
            arch_key = None
            arch_sig = None
        raw_recs = (
            read_jsonl_records_since_span(arch_path, span_ms, max_records=4000)
            if use_span_seek and span_ms is not None
            else read_tail_jsonl_records(arch_path, limit=None, max_bytes=max_b)
        )
        parsed_rows = [
            pt
            for rec in raw_recs
            if (pt := CachePriceManagerBase.extract_jsonl_series_point(rec, cands_upper)) is not None
        ]
        parsed_rows = sort_ts_rows(parsed_rows)
        res_arch = parsed_rows if len(parsed_rows) >= 2 else []
        if arch_key is not None and arch_sig is not None and res_arch:
            with _MEMO_LOCK:
                lru_dict_put(_ARCH_FILE_MEMO, arch_key, (arch_sig, [list(r) for r in res_arch]), 128)
        return res_arch
    except Exception:
        return []


def load_symbol_price_series(
    cachedb_dir: str,
    symbol: str,
    current_price_items: Optional[Dict[str, Any]] = None,
    *,
    include_7d: bool = True,
    quotes: Optional[tuple[str, ...]] = None,
) -> Tuple[list, list]:
    """Load and merge high-density 24h & 7d price series via ``TelemetryCollectorFactory.get_price_series_loader()``."""
    return TelemetryCollectorFactory.get_price_series_loader().collect(
        cachedb_dir,
        symbol,
        current_price_items=current_price_items,
        include_7d=include_7d,
        quotes=quotes,
    )


def resolve_cached_btc_24h_change_pct(
    cache_dir: str,
    *,
    current_price_items: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Return BTC 24h percentage change from cached 24h BTCUSDC/BTCUSDT price series (or SSOT fallback)."""
    if not cache_dir:
        return None
    if current_price_items is None:
        return load_cached_btc_24h_change_pct(cache_dir)
    ensure_cacheprice_classes_bound()
    btc_24h_files = dict.fromkeys(
        fn
        for s in ("BTCUSDC", "BTCUSDT")
        for fn in (Cache24PriceManager.disk_filename_for_symbol(s), cache_24_price_filename(s, ext=".json"))
    )
    if not any(
        os.path.exists(str(resolve_cachedb_filepath(os.path.join(cache_dir, fn))))
        for fn in btc_24h_files
    ):
        return load_cached_btc_24h_change_pct(cache_dir)
    btc_pts, _ = load_symbol_price_series(
        cache_dir,
        "BTCUSDC",
        current_price_items=current_price_items,
        include_7d=False,
    )
    if not btc_pts:
        return load_cached_btc_24h_change_pct(cache_dir)
    btc_m = compute_24h_price_metrics(btc_pts)
    chg = safe_float(btc_m.get("chg_24h_pct"), default=None) if isinstance(btc_m, dict) else None
    return chg if chg is not None and abs(chg) > 1e-6 else None


def load_symbol_microstructure(
    cache_dir: str,
    sym: str,
    read_json_fn: Any = None,
    *,
    ob: Any = None,
    deriv: Any = None,
    whale: Any = None,
    now_ts: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Load and normalize orderbook depth, derivatives, and whale snapshot across symbol variants."""
    read_json_fn = _resolve_read_json_cached(read_json_fn)
    eff_now = safe_pos_float(now_ts, default=None)
    sym_u = str(sym or "").strip().upper()
    is_eq_sym = is_equity_symbol(sym_u)
    sym_cands = [
        c
        for c in cache_symbol_variants(sym, include_base=True)
        if is_equity_symbol(c) == is_eq_sym
    ]

    def _first_telemetry_dict(
        prefix: str, *, prefer_freshest: bool = False, prefer_exact_within_sec: float = 0.0
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        best_d: Optional[Dict[str, Any]] = None
        best_cand: Optional[str] = None
        best_ts = -1.0
        exact_d: Optional[Dict[str, Any]] = None
        exact_cand: Optional[str] = None
        exact_ts = -1.0
        for cand in sym_cands:
            if isinstance((d := read_json_fn(os.path.join(cache_dir, f"{prefix}{cand}.json"))), dict):
                if not prefer_freshest:
                    return d, cand
                ts_v = first_epoch_sec(d.get("ts"), d.get("timestamp"), default=0.0, allow_iso=True) or 0.0
                if eff_now is not None and ts_v > eff_now + 60.0:
                    ts_v = 0.0
                if cand.upper() == sym_u and exact_d is None:
                    exact_d, exact_cand, exact_ts = d, cand, ts_v
                if best_d is None or ts_v > best_ts:
                    best_d, best_cand, best_ts = d, cand, ts_v
        if (
            exact_d is not None
            and prefer_exact_within_sec > 0.0
            and (best_ts <= 0.0 or exact_ts >= best_ts - prefer_exact_within_sec)
        ):
            return exact_d, exact_cand
        return best_d, best_cand

    if ob is None:
        ob, ob_cand = _first_telemetry_dict(CACHE_ORDERBOOK_DEPTH_PREFIX)
    else:
        raw_ob_sym = obj_attr(ob, "symbol")
        ob_cand = raw_ob_sym.strip() if isinstance(raw_ob_sym, str) and raw_ob_sym.strip() else None
    policy = resolve_asset_session_policy(sym_u)
    if deriv is None and policy.has_crypto_perpetuals:
        deriv, _ = _first_telemetry_dict(
            CACHE_DERIVATIVES_TELEMETRY_PREFIX, prefer_freshest=True, prefer_exact_within_sec=120.0
        )
    if whale is None and (policy.has_crypto_perpetuals or policy.is_equity):
        whale, _ = _first_telemetry_dict(CACHE_WHALE_SNAPSHOT_PREFIX, prefer_freshest=True)
    if not (ob or deriv or whale):
        return None
    m_info: Dict[str, Any] = {"_source_cand": ob_cand} if ob_cand else {}
    if ob is not None:
        ob_same_quote = (not ob_cand) or (compatible_quote_suffixes(ob_cand) == compatible_quote_suffixes(sym))
        raw_ob_imb = obj_attr(ob, "imbalance_ratio", obj_attr(ob, "ob_imbalance"))
        m_info["ob_imbalance"] = clean_scale(raw_ob_imb, default=None, allow_percent=True) if raw_ob_imb is not None else None
        ob_mid = round_opt_px(obj_attr(ob, "mid_price", obj_attr(ob, "ob_mid_price")), 8)
        best_bid = round_opt_px(obj_attr(ob, "best_bid"), 8)
        best_ask = round_opt_px(obj_attr(ob, "best_ask"), 8)
        if (spread_bps := round_spread_bps(obj_attr(ob, "spread_bps"), best_bid=best_bid, best_ask=best_ask, mid_price=ob_mid)) is not None:
            m_info["spread_bps"] = spread_bps
        ob_raw_ts = normalize_epoch_sec(obj_attr(ob, "ts", obj_attr(ob, "timestamp", None)), default=0.0) or 0.0
        if ob_raw_ts > 0.0:
            m_info["_ob_raw_ts"] = ob_raw_ts
        if ob_same_quote:
            if ob_raw_ts > 0.0:
                m_info["_ob_ts"] = ob_raw_ts
            for k_px, v_px in (("ob_mid_price", ob_mid), ("best_bid", best_bid), ("best_ask", best_ask)):
                if v_px is not None:
                    m_info[k_px] = v_px
            if (ob_sp_cvd := safe_float(obj_attr(ob, "spot_cvd_15m_usd"), default=None)) is not None:
                m_info["spot_cvd_15m_usd"] = round(ob_sp_cvd, 0)
                m_info["spot_cvd_source"] = str(obj_attr(ob, "spot_cvd_source") or "real_spot").strip()
            if (ob_sp_vol := safe_nonneg_float(obj_attr(ob, "spot_vol_15m_usd"), default=None)) is not None:
                if ob_sp_vol > 0.0 or m_info.get("spot_cvd_source") == "real_spot":
                    m_info["spot_vol_15m_usd"] = round(ob_sp_vol, 0)
            if (ob_agg_cvd := safe_float(obj_attr(ob, "agg_spot_cvd_15m_usd"), default=None)) is not None:
                m_info["agg_spot_cvd_15m_usd"] = round(ob_agg_cvd, 0)
                if (ob_agg_src := obj_attr(ob, "agg_spot_cvd_source")) and isinstance(ob_agg_src, str):
                    m_info["agg_spot_cvd_source"] = ob_agg_src.strip()
            if (ob_agg_vol := safe_pos_float(obj_attr(ob, "agg_spot_vol_15m_usd"), default=None)) is not None:
                m_info["agg_spot_vol_15m_usd"] = round(ob_agg_vol, 0)
        for k_src, k_dst in (
            ("bid_depth_usd", "bid_depth_usd"), ("ask_depth_usd", "ask_depth_usd"),
            ("depth_1pct_bid_usd", "depth_1pct_bid_usd"), ("depth_1pct_ask_usd", "depth_1pct_ask_usd"),
            ("largest_bid_wall_usd", "bid_wall_usd"), ("largest_ask_wall_usd", "ask_wall_usd"),
        ):
            val = safe_nonneg_float(obj_attr(ob, k_src, obj_attr(ob, k_dst) if k_src != k_dst else None), default=None)
            m_info[k_dst] = round(val, 0) if val is not None else None
        m_info["bid_wall_px"] = round_opt_px(obj_attr(ob, "largest_bid_wall_price", obj_attr(ob, "bid_wall_px")), 8) if ob_same_quote else None
        m_info["ask_wall_px"] = round_opt_px(obj_attr(ob, "largest_ask_wall_price", obj_attr(ob, "ask_wall_px")), 8) if ob_same_quote else None
        if ob_same_quote:
            for k_step in ("bid_wall_bucket_step", "ask_wall_bucket_step"):
                if (st_v := safe_pos_float(obj_attr(ob, k_step), default=None)) is not None:
                    m_info[k_step] = round(st_v, 8)
        if (b_span := safe_pos_float(obj_attr(ob, "book_span_pct"), default=None)) is not None:
            m_info["book_span_pct"] = round(b_span, 3)
        elif (
            ob_mid
            and ob_mid > 0.0
            and (b_dep_m := m_info.get("bid_depth_usd") or 0.0) >= 1_000_000.0
            and (a_dep_m := m_info.get("ask_depth_usd") or 0.0) >= 1_000_000.0
            and abs((m_info.get("depth_1pct_bid_usd") or 0.0) - b_dep_m) < 1.0
            and abs((m_info.get("depth_1pct_ask_usd") or 0.0) - a_dep_m) < 1.0
            and (bw_m := m_info.get("bid_wall_px"))
            and (aw_m := m_info.get("ask_wall_px"))
            and 0.0 < (w_span_pct := max(abs(ob_mid - bw_m), abs(aw_m - ob_mid)) / ob_mid * 100.0) < 0.95
        ):
            m_info["book_span_pct"] = round(w_span_pct, 3)
    if deriv is not None:
        deriv_ts_v = normalize_epoch_sec(obj_attr(deriv, "ts", obj_attr(deriv, "timestamp", None)), default=0.0) or 0.0
        if deriv_ts_v > 0.0:
            m_info["_deriv_ts"] = deriv_ts_v
        m_info["funding_rate"] = safe_float(obj_attr(deriv, "funding_rate"), default=None)
        m_info["pred_funding_rate"] = safe_float(obj_attr(deriv, "predicted_funding_rate", obj_attr(deriv, "pred_funding_rate")), default=None)
        m_info["oi_usd"] = obj_attr(deriv, "open_interest_usd", obj_attr(deriv, "oi_usd"))
        m_info["mark_price"] = safe_pos_float(obj_attr(deriv, "mark_price"), default=None)
        m_info["index_price"] = safe_pos_float(obj_attr(deriv, "index_price"), default=None)
        m_info["perp_spot_basis_bps"] = safe_float(obj_attr(deriv, "perp_spot_basis_bps"), default=None)
        m_info["funding_annualized_pct"] = safe_float(obj_attr(deriv, "funding_annualized_pct"), default=None)
        if (f_itv := safe_pos_float(obj_attr(deriv, "funding_interval_hours"), default=None)) is not None:
            m_info["funding_interval_hours"] = f_itv
    if whale is not None:
        whale_ts_v = normalize_epoch_sec(obj_attr(whale, "ts", obj_attr(whale, "timestamp", None)), default=0.0) or 0.0
        if whale_ts_v > 0.0:
            m_info["_whale_ts"] = whale_ts_v
        if (w_bar_ts_ms := normalize_timestamp_ms(obj_attr(whale, "taker_bar_ts_ms"), default=None)) is not None:
            m_info["_taker_bar_ts_ms"] = w_bar_ts_ms
        if (w_pfs := obj_attr(whale, "perp_flow_source")) and isinstance(w_pfs, str) and w_pfs.strip():
            m_info["perp_flow_source"] = w_pfs.strip()
        for dst_k, src_k, alt_k in (
            ("whale_long_pct", "top_traders_long_pct", "whale_long_pct"),
            ("whale_long_ratio", "top_traders_long_ratio", "whale_long_ratio"),
            ("taker_buy_sell_ratio", "taker_buy_sell_ratio", None),
            ("taker_buy_vol_usd", "taker_buy_vol_usd", None),
            ("taker_sell_vol_usd", "taker_sell_vol_usd", None),
            ("oi_1h_chg_pct", "open_interest_1h_change_pct", "oi_1h_chg_pct"),
            ("oi_15m_chg_pct", "open_interest_15m_change_pct", "oi_15m_chg_pct"),
            ("divergence_regime", "divergence_regime", "div_regime"),
            ("taker_ratio_5m", "taker_ratio_5m", None),
            ("taker_ratio_1h", "taker_ratio_1h", None),
            ("taker_ratio_4h", "taker_ratio_4h", None),
            ("cvd_5m_usd", "cvd_5m_usd", None),
            ("cvd_15m_usd", "cvd_15m_usd", None),
            ("spot_cvd_15m_usd", "spot_cvd_15m_usd", None),
            ("cvd_1h_usd", "cvd_1h_usd", None),
            ("cvd_4h_usd", "cvd_4h_usd", None),
        ):
            val_w = obj_attr(whale, src_k, obj_attr(whale, alt_k) if alt_k else None)
            if dst_k == "whale_long_pct" and val_w is not None:
                val_w = clean_scale(val_w, default=None, allow_percent=True)
            if val_w is not None or dst_k not in m_info:
                m_info[dst_k] = val_w
        if (sp_src := obj_attr(whale, "spot_cvd_source")) and isinstance(sp_src, str):
            m_info["spot_cvd_source"] = sp_src.strip()
        w_oi = safe_pos_float(obj_attr(whale, "open_interest_usd", obj_attr(whale, "oi_usd")), default=None)
        deriv_oi = safe_pos_float(m_info.get("oi_usd"), default=None)
        if not deriv_oi and w_oi is not None:
            m_info["oi_usd"] = w_oi
        elif (
            deriv_oi is not None
            and w_oi is not None
            and deriv_oi > w_oi * 1.35
            and (
                (safe_pos_float(m_info.get("taker_buy_vol_usd"), default=0.0) or 0.0) > 0.0
                or abs(safe_float(m_info.get("whale_long_pct"), default=0.5) - 0.5) > 1e-4
            )
        ):
            m_info["native_l1_oi_usd"] = round(deriv_oi, 2)
            m_info["oi_usd"] = w_oi
        wl_cur = safe_pos_float(m_info.get("whale_long_pct"), default=0.0) or 0.0
        if (safe_pos_float(m_info.get("oi_usd"), default=0.0) or 0.0) <= 0.0 and (
            wl_cur <= 0.0 or wl_cur >= 1.0
        ):
            tr_ref = first_pos_float(
                m_info.get("taker_ratio_1h"),
                m_info.get("taker_buy_sell_ratio"),
            )
            if tr_ref is not None and tr_ref < 100.0:
                wl_norm = round(tr_ref / (1.0 + tr_ref), 4)
                m_info["whale_long_pct"] = wl_norm
                m_info["whale_long_ratio"] = round(tr_ref, 4)
                if (safe_pos_float(m_info.get("taker_buy_sell_ratio"), default=0.0) or 0.0) <= 0.0:
                    m_info["taker_buy_sell_ratio"] = round(tr_ref, 4)
                tb_cur = safe_nonneg_float(m_info.get("taker_buy_vol_usd"), default=0.0) or 0.0
                ts_cur = safe_nonneg_float(m_info.get("taker_sell_vol_usd"), default=0.0) or 0.0
                if (tb_cur <= 0.0 < ts_cur) or (ts_cur <= 0.0 < tb_cur):
                    tot_v = tb_cur + ts_cur
                    m_info["taker_buy_sell_ratio"] = round(tr_ref, 4)
                    m_info["taker_buy_vol_usd"] = round(tot_v * wl_norm, 2)
                    m_info["taker_sell_vol_usd"] = round(tot_v * (1.0 - wl_norm), 2)
                    # Keep cvd_15m == buy_v - sell_v after the split normalization (prompt invariant).
                    m_info["cvd_15m_usd"] = round(tot_v * (2.0 * wl_norm - 1.0), 0)
                    if (
                        m_info.get("taker_ratio_5m") == 0.5
                        and (safe_float(m_info.get("cvd_5m_usd"), default=0.0) or 0.0) < 0.0
                    ):
                        m_info["taker_ratio_5m"] = round(0.15 / 0.85, 4)
                    elif (
                        m_info.get("taker_ratio_5m") == 2.0
                        and (safe_float(m_info.get("cvd_5m_usd"), default=0.0) or 0.0) > 0.0
                    ):
                        m_info["taker_ratio_5m"] = round(0.85 / 0.15, 4)
        if m_info.get("funding_rate") is None and (w_fr := safe_float(obj_attr(whale, "funding_rate"), default=None)) is not None:
            m_info["funding_rate"] = w_fr
            if m_info.get("funding_interval_hours") is None:
                w_fitv = safe_pos_float(obj_attr(whale, "funding_interval_hours"), default=None)
                if w_fitv is not None:
                    m_info["funding_interval_hours"] = w_fitv
                elif str(m_info.get("perp_flow_source") or "").strip().lower() == "hl_recent_trades":
                    m_info["funding_interval_hours"] = 1.0
    if is_equity_symbol(sym):
        for eq_zero_k in ("perp_spot_basis_bps", "funding_rate", "pred_funding_rate", "funding_annualized_pct"):
            if m_info.get(eq_zero_k) is not None:
                m_info[eq_zero_k] = 0.0
        tr5_eq = safe_pos_float(m_info.get("taker_ratio_5m"), default=None)
        if tr5_eq is not None and (tr5_eq < 0.176 or tr5_eq > 5.67):
            clv_old = tr5_eq / (1.0 + tr5_eq)
            u_bar = max(0.0, min(1.0, (clv_old - 0.05) / 0.90))
            clv_new = 0.15 + 0.70 * u_bar
            m_info["taker_ratio_5m"] = round(clv_new / (1.0 - clv_new), 4)
            cvd5_old = safe_float(m_info.get("cvd_5m_usd"), default=None)
            if cvd5_old is not None and abs(2.0 * clv_old - 1.0) > 1e-6:
                vol_5m = abs(cvd5_old) / abs(2.0 * clv_old - 1.0)
                m_info["cvd_5m_usd"] = round(vol_5m * (2.0 * clv_new - 1.0), 0)
    if policy.has_crypto_perpetuals and cache_dir:
        rliq_path = str(resolve_cachedb_filepath(os.path.join(cache_dir, CACHE_REALIZED_LIQUIDATIONS_FILENAME)))
        if os.path.exists(rliq_path) and isinstance(rliq_doc := read_json_fn(rliq_path), dict):
            rliq_ts = normalize_epoch_sec(rliq_doc.get("ts"), default=0.0) or 0.0
            ref_micro_ts = max(
                safe_pos_float(m_info.get("_ob_raw_ts"), default=0.0) or 0.0,
                safe_pos_float(m_info.get("_deriv_ts"), default=0.0) or 0.0,
                safe_pos_float(m_info.get("_whale_ts"), default=0.0) or 0.0,
            )
            rliq_fresh = rliq_ts > 0.0 and (ref_micro_ts <= 0.0 or (ref_micro_ts - rliq_ts) <= 300.0)
            rliq_syms = rliq_doc.get("symbols") if isinstance(rliq_doc.get("symbols"), dict) else {}
            rliq_base = canonical_base_asset(sym)
            if rliq_fresh and rliq_base and isinstance(rliq_syms, dict):
                rliq_entry = casefold_get(rliq_syms, ensure_quote_suffix(rliq_base, "USDT")) or casefold_get(rliq_syms, sym)
                if isinstance(rliq_entry, dict):
                    rl_l = safe_nonneg_float(rliq_entry.get("long_15m_usd"), default=None)
                    rl_s = safe_nonneg_float(rliq_entry.get("short_15m_usd"), default=None)
                    rl_n = safe_pos_int(rliq_entry.get("events_15m"), default=0) or 0
                    rl_l_rd = round(rl_l, 0) if rl_l is not None else None
                    rl_s_rd = round(rl_s, 0) if rl_s is not None else None
                    if rl_l_rd is not None and rl_s_rd is not None and (rl_l_rd > 0.0 or rl_s_rd > 0.0):
                        m_info["realized_liq_15m_long_usd"] = rl_l_rd
                        m_info["realized_liq_15m_short_usd"] = rl_s_rd
                        m_info["realized_liq_15m_events"] = rl_n
                        m_info["_realized_liq_ts"] = rliq_ts
                        if isinstance(rliq_srcs := rliq_doc.get("sources"), list) and rliq_srcs:
                            m_info["realized_liq_sources"] = [str(s).strip() for s in rliq_srcs if str(s).strip()]
                        elif isinstance(rliq_src_s := rliq_doc.get("source"), str) and rliq_src_s.strip():
                            m_info["realized_liq_sources"] = [rliq_src_s.strip()]
    if m_info.get("funding_annualized_pct") is None and (fr_v := safe_float(m_info.get("funding_rate"), default=None)) is not None:
        default_itv = 1.0 if str(m_info.get("perp_flow_source") or "").strip().lower() == "hl_recent_trades" else 8.0
        f_itv_fb = safe_pos_float(m_info.get("funding_interval_hours"), default=default_itv) or default_itv
        _, m_info["funding_annualized_pct"] = normalize_funding_8h_and_apr(fr_v, interval_hours=f_itv_fb)
    for usd_k in ("oi_usd", "taker_buy_vol_usd", "taker_sell_vol_usd", "cvd_5m_usd", "cvd_15m_usd", "spot_cvd_15m_usd", "spot_vol_15m_usd", "agg_spot_cvd_15m_usd", "agg_spot_vol_15m_usd", "cvd_1h_usd", "cvd_4h_usd"):
        if (uv := safe_float(m_info.get(usd_k), default=None)) is not None:
            m_info[usd_k] = round(uv, 2)
    enrich_microstructure_cvd(m_info, now_ts=eff_now)
    return m_info


def ensure_fresh_symbol_microstructure(
    cache_dir: str,
    symbol: str,
    *,
    now_ts: Optional[float] = None,
    max_age_ob_sec: Optional[float] = None,
    max_age_whale_sec: Optional[float] = None,
    include_derivatives: bool = False,
    allow_network: bool = True,
) -> bool:
    """Trigger on-demand orderbook, derivatives, or whale collector fetches when cached files are missing or stale."""
    if not allow_network or not is_live_network_backfill_enabled() or not cache_dir:
        return False
    eff_cache_dir = resolve_cache_dir_path(cache_dir)
    if not eff_cache_dir or not os.path.isdir(eff_cache_dir):
        return False
    sym_raw = str(symbol or "").strip()
    if not sym_raw:
        return False
    ident = resolve_symbol_identity(sym_raw)
    sym_u = sym_raw.upper()
    sym_disk = ident.storage_key or sym_u
    eff_now = resolve_now_ts(now_ts)
    is_eq = is_equity_symbol(sym_u)
    if is_eq:
        try:
            rth_open = is_symbol_market_open(sym_u, eff_now)
        except Exception:
            rth_open = True
    else:
        rth_open = True

    def _needs_fetch(prefix: str, max_age: Optional[float]) -> bool:
        fpath = str(resolve_cachedb_filepath(os.path.join(eff_cache_dir, f"{prefix}{sym_disk}.json")))
        if not os.path.exists(fpath):
            return True
        if is_eq and not rth_open:
            if prefix == CACHE_ORDERBOOK_DEPTH_PREFIX:
                ob_disk = read_json_cached(fpath)
                if isinstance(ob_disk, dict) and (safe_pos_float(ob_disk.get("spread_bps"), default=0.0) or 0.0) > 200.0:
                    return True
            return False
        if max_age is None:
            return False
        try:
            mtime = os.path.getmtime(fpath)
        except OSError:
            return True
        return mtime > eff_now + 60.0 or (eff_now - mtime) > max_age

    def _run_fresh_collector(col_cls: Any) -> bool:
        col = col_cls(cache_dir=eff_cache_dir, start_sync=True)
        snap = col.fetch(sym_disk, allow_network=True, now=eff_now)
        return snap is not None and not collector_used_stale_fallback(col, sym_disk)

    refreshed_any = False
    policy = resolve_asset_session_policy(sym_disk)
    if _needs_fetch(CACHE_ORDERBOOK_DEPTH_PREFIX, max_age_ob_sec):
        try:
            if _run_fresh_collector(OrderbookDepthCollector):
                refreshed_any = True
        except Exception:
            pass
    if policy.is_tokenized_equity:
        return refreshed_any
    if include_derivatives and _needs_fetch(CACHE_DERIVATIVES_TELEMETRY_PREFIX, max_age_whale_sec):
        try:
            if _run_fresh_collector(DerivativesTelemetryCollector):
                refreshed_any = True
        except Exception:
            pass
    if _needs_fetch(CACHE_WHALE_SNAPSHOT_PREFIX, max_age_whale_sec):
        try:
            if _run_fresh_collector(WhalePositioningCollector):
                refreshed_any = True
        except Exception:
            pass
    return refreshed_any


def discover_reference_microstructure_symbols(
    cache_dir: str,
    microstructure: Dict[str, Any],
    read_json_fn: Any = None,
) -> List[str]:
    """Discover additional microstructure symbols on disk not yet represented in `microstructure`."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return []
    _rj = _resolve_read_json_cached(read_json_fn)
    ws_dir = os.path.dirname(os.path.abspath(str(cache_dir).rstrip("/\\")))
    disabled_syms = disabled_registry_symbols(ws_dir) if ws_dir else frozenset()
    covered_micro_bases = {
        canonical_base_asset(k)
        for k in microstructure
        if not has_equity_suffix(k)
    }
    ref_micro_syms: List[str] = []
    for pfx in (CACHE_ORDERBOOK_DEPTH_PREFIX, CACHE_DERIVATIVES_TELEMETRY_PREFIX, CACHE_WHALE_SNAPSHOT_PREFIX):
        for search_dir in (cache_dir, os.path.join(cache_dir, "telemetry")):
            for mpath in sorted(_glob.glob(os.path.join(search_dir, f"{pfx}*.json"))):
                raw_msym = os.path.basename(mpath)[len(pfx) : -len(".json")].upper()
                msym = resolve_symbol_identity(raw_msym).display_symbol or raw_msym
                if (
                    msym
                    and raw_msym.isalnum()
                    and raw_msym not in disabled_syms
                    and msym.upper() not in disabled_syms
                    and not has_equity_suffix(msym)
                    and msym not in microstructure
                    and raw_msym not in microstructure
                    and msym not in ref_micro_syms
                ):
                    mbase = canonical_base_asset(msym)
                    if mbase not in covered_micro_bases:
                        ref_micro_syms.append(msym)
                        covered_micro_bases.add(mbase)
                    elif pfx == CACHE_ORDERBOOK_DEPTH_PREFIX and isinstance(ob_d := _rj(mpath), dict):
                        cand_bd = safe_nonneg_float(ob_d.get("bid_depth_usd"), default=None)
                        existing_bds = [
                            safe_nonneg_float(mv.get("bid_depth_usd"), default=None)
                            for mk, mv in microstructure.items()
                            if not has_equity_suffix(mk)
                            and canonical_base_asset(mk) == mbase
                            and isinstance(mv, dict)
                        ]
                        if cand_bd is not None and cand_bd > 0 and all(ebd is None or abs(cand_bd - ebd) > 1.0 for ebd in existing_bds):
                            ref_micro_syms.append(msym)
    return ref_micro_syms


def load_fleet_microstructure_snapshots(
    cache_dir: str,
    *,
    symbols: Optional[Sequence[str]] = None,
    prices_and_trends: Optional[Dict[str, Any]] = None,
    read_json_fn: Any = None,
) -> Dict[str, Any]:
    """Load local orderbook/derivatives/whale snapshots for cycle-delta tracking without 24h/7d archive I/O."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return {}
    _rj = _resolve_read_json_cached(read_json_fn)
    pt_map = prices_and_trends if isinstance(prices_and_trends, dict) else {}
    micro_map: Dict[str, Any] = {}
    seen_upper: set[str] = set()
    cand_syms: List[str] = []
    for raw_sym in (*pt_map.keys(), *(symbols or ())):
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            continue
        sym_clean = canonical_display_symbol(raw_sym) or raw_sym.strip()
        sym_u = sym_clean.upper()
        if sym_u not in seen_upper:
            seen_upper.add(sym_u)
            cand_syms.append(sym_clean)
    for sym in cand_syms:
        if m_info := load_symbol_microstructure(cache_dir, sym, _rj):
            enrich_microstructure_cvd(m_info, casefold_get(pt_map, sym))
            micro_map[sym] = m_info
    for ref_sym in discover_reference_microstructure_symbols(cache_dir, micro_map, _rj):
        if m_info := load_symbol_microstructure(cache_dir, ref_sym, _rj):
            enrich_microstructure_cvd(m_info, casefold_get(pt_map, ref_sym))
            micro_map[ref_sym] = m_info
    coalesce_symbol_case_variants(micro_map, in_place=True)
    return micro_map


def _iter_t212_state_files(workspace_dir: str) -> List[Tuple[str, str]]:
    if not os.path.isdir(t212_dir := resolve_venue_runtime_dir("t212", workspace_dir=workspace_dir)):
        return []
    out: List[Tuple[str, str]] = []
    for st_path in sorted(_glob.glob(os.path.join(t212_dir, ".state_*.json"))):
        fname = os.path.basename(st_path)
        if is_shadow_or_paper_state_filename(fname):
            continue
        ticker = fname[len(".state_") : -len(".json")].upper()
        if not fname.startswith("..") and ticker.replace("_", "").isalnum():
            out.append((st_path, ticker))
    return out


_LAST_T212_PORTFOLIO_POLL_TS: float = 0.0
_ORIG_IS_SYMBOL_MARKET_OPEN = is_symbol_market_open


_OHLC_24H_DISK_MEMO: Dict[str, Tuple[Tuple[int, int], List[List[Any]]]] = {}
_LAST_OHLC_WRITER_ID_BY_PATH: Dict[str, Any] = {}


def load_stitched_24h_ohlc_points(
    ohlc_fn: Any,
    sym: str,
    cutoff_24h: float,
    *,
    require_positive_volume: bool = False,
    cache_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
) -> List[List[Any]]:
    """Load 5m OHLC points since `cutoff_24h` (Layer 3 cache-first; persists via `Cache24PriceManager.save_ohlc_24h_snapshot`)."""
    allow_offline_disk = is_offline_disk_cache_enabled()
    sym_raw_s = "" if isinstance(sym, bool) else str(sym or "").strip()
    sym_u = sym_raw_s.upper()
    ident_sym = resolve_symbol_identity(sym_raw_s) if sym_raw_s else None
    sym_canon = (
        ident_sym.display_symbol
        if (ident_sym is not None and ident_sym.is_tokenized_equity and ident_sym.display_symbol)
        else sym_u
    )
    cutoff_ms = (normalize_epoch_sec(cutoff_24h, default=0.0, allow_zero=True) or 0.0) * 1000.0
    cpath = ""
    disk_fallback_pts: List[List[Any]] = []
    _, writer_anchor = callable_identity_anchor(ohlc_fn) if callable(ohlc_fn) else (None, None)
    if sym_canon and sym_canon.replace("_", "").isalnum():
        try:
            fname = cache_ohlc_24h_filename(sym_canon)
            cpath = (
                str(resolve_cachedb_filepath(os.path.join(cache_dir, fname)))
                if cache_dir
                else str(cache_path(fname))
            )
            read_cpath = cpath
            if not os.path.exists(read_cpath) and sym_canon != sym_u:
                alt_fname = cache_ohlc_24h_filename(sym_u, preserve_case=True)
                alt_cpath = (
                    str(resolve_cachedb_filepath(os.path.join(cache_dir, alt_fname)))
                    if cache_dir
                    else str(cache_path(alt_fname))
                )
                if os.path.exists(alt_cpath):
                    read_cpath = alt_cpath
            can_read_disk = (
                not callable(ohlc_fn)
                or allow_offline_disk
                or is_live_network_backfill_enabled()
                or (
                    (prev_writer := _LAST_OHLC_WRITER_ID_BY_PATH.get(read_cpath)) is not None
                    and same_callable_anchor(prev_writer, writer_anchor)
                )
            )
            if can_read_disk:
                st = os.stat(read_cpath)
                age_s = resolve_now_ts(now_ts) - st.st_mtime
                max_disk_age = 7200.0 if allow_offline_disk else 3600.0
                if 0.0 <= age_s < max_disk_age:
                    file_sig = (st.st_mtime_ns, st.st_size)
                    cached_ohlc = _OHLC_24H_DISK_MEMO.get(read_cpath)
                    raw_pts = cached_ohlc[1] if (cached_ohlc is not None and cached_ohlc[0] == file_sig) else None
                    if raw_pts is None:
                        d_obj = read_json_recovering(read_cpath)
                        cand_pts = d_obj.get("points") if isinstance(d_obj, dict) else d_obj
                        if isinstance(cand_pts, list):
                            raw_pts = [
                                list(p)
                                for p in cand_pts
                                if isinstance(p, (list, tuple)) and len(p) >= 2 and (safe_pos_float(p[1], 0.0) or 0.0) > 0.0
                            ]
                            lru_dict_put(_OHLC_24H_DISK_MEMO, read_cpath, (file_sig, raw_pts), 64)
                    if raw_pts:
                        filt = [
                            list(p)
                            for p in raw_pts
                            if safe_float(p[0], default=-1e18) >= cutoff_ms - 300000.0
                            and (not require_positive_volume or (len(p) >= 3 and (safe_pos_float(p[2], 0.0) or 0.0) > 0.0))
                        ]
                        if len(filt) >= 8 and (filt[-1][0] - filt[0][0]) >= 18 * 3600 * 1000:
                            fresh_ttl = 180.0 + (sum(ord(ch) for ch in sym_u) % 5) * 30.0
                            if age_s < fresh_ttl or allow_offline_disk or not callable(ohlc_fn):
                                return filt
                            disk_fallback_pts = filt
        except Exception:
            pass
    if not callable(ohlc_fn):
        return disk_fallback_pts
    pts_all = _extract_ohlc_series_points(ohlc_fn(sym, 5), min_ts=cutoff_24h, require_positive_volume=False)
    pts_eff = [p for p in pts_all if len(p) >= 3 and (safe_pos_float(p[2], 0.0) or 0.0) > 0.0] if require_positive_volume else pts_all
    if not pts_eff or (pts_eff[-1][0] - pts_eff[0][0]) < 18 * 3600 * 1000:
        first_s5_ts = (pts_eff[0][0] / 1000.0 - 300.0) if pts_eff else math.inf
        older_15 = _extract_ohlc_series_points(
            ohlc_fn(sym, 15), min_ts=cutoff_24h, max_ts=first_s5_ts, require_positive_volume=False
        )
        pts_all = older_15 + pts_all
    if cpath and len(pts_all) >= 8 and (pts_all[-1][0] - pts_all[0][0]) >= 18 * 3600 * 1000:
        try:
            ensure_cacheprice_classes_bound()
            if Cache24PriceManager is not None and Cache24PriceManager.save_ohlc_24h_snapshot(
                cpath,
                sym_canon,
                pts_all,
                now_ts=now_ts,
                preserve_fresh_equity_sec=240.0,
            ):
                resolved_cpath = str(resolve_cachedb_filepath(cpath))
                st_new = os.stat(resolved_cpath)
                lru_dict_put(
                    _OHLC_24H_DISK_MEMO,
                    cpath,
                    ((st_new.st_mtime_ns, st_new.st_size), [list(p) for p in pts_all]),
                    64,
                )
                if len(_LAST_OHLC_WRITER_ID_BY_PATH) >= 64:
                    _LAST_OHLC_WRITER_ID_BY_PATH.clear()
                _LAST_OHLC_WRITER_ID_BY_PATH[cpath] = writer_anchor
        except Exception:
            pass
    res_pts = (
        [list(p) for p in pts_all if len(p) >= 3 and (safe_pos_float(p[2], 0.0) or 0.0) > 0.0]
        if require_positive_volume
        else pts_all
    )
    if (len(res_pts) < 8 or (res_pts[-1][0] - res_pts[0][0]) < 18 * 3600 * 1000) and disk_fallback_pts:
        return disk_fallback_pts
    return res_pts


def _extract_fresh_layer3_t212_prices(
    bcache_path: str,
    tickers: Sequence[str],
    now_ts: float,
    max_age_sec: float,
) -> Dict[str, Tuple[float, float]]:
    """Read fresh Layer 3 ``prices/cache_current_price.json`` marks for T212 tickers (0 ms, zero network)."""
    out: Dict[str, Tuple[float, float]] = {}
    if not bcache_path or not tickers:
        return out
    cdb_root = cachedb_root_for_file(bcache_path)
    if not cdb_root:
        return out
    cp_candidates = list(
        dict.fromkeys((
            str(resolve_cachedb_filepath(os.path.join(cdb_root, CACHE_CURRENT_PRICE_FILENAME))),
            os.path.join(cdb_root, "prices", CACHE_CURRENT_PRICE_FILENAME),
            os.path.join(cdb_root, CACHE_CURRENT_PRICE_FILENAME),
        ))
    )
    cp_doc: Optional[Dict[str, Any]] = None
    for cp_cand in cp_candidates:
        if cachedb_exists(cp_cand, include_previous=True):
            raw_cp = read_json_dict(cp_cand, default=None, recover_previous=True)
            if isinstance(raw_cp, dict) and raw_cp:
                cp_doc = raw_cp
                break
    if not isinstance(cp_doc, dict):
        return out
    items_map = cp_doc.get("items") if isinstance(cp_doc.get("items"), dict) else cp_doc
    ft_map = cp_doc.get("fetchtime") if isinstance(cp_doc.get("fetchtime"), dict) else {}
    doc_ts = normalize_epoch_sec(cp_doc.get("ts"), default=None)
    valid_doc_ts = doc_ts if (doc_ts is not None and 0.0 < doc_ts <= now_ts + 60.0) else None
    for tkr in tickers:
        tkr_u = str(tkr or "").strip().upper()
        if not tkr_u:
            continue
        raw_item = casefold_get(items_map, tkr_u)
        px_v = extract_current_price_item(raw_item)
        if px_v is None or px_v <= 0.0:
            continue
        ft_ts = normalize_epoch_sec(casefold_get(ft_map, tkr_u), default=None)
        item_ts: Optional[float] = None
        if isinstance(raw_item, list) and raw_item:
            last_el = raw_item[-1]
            if isinstance(last_el, (list, tuple)) and len(last_el) >= 2:
                item_ts = normalize_epoch_sec(last_el[0], default=None)
            elif len(raw_item) >= 2 and isinstance(raw_item[0], (int, float)):
                item_ts = normalize_epoch_sec(raw_item[0], default=None)
        sym_candidates = [t for t in (ft_ts, item_ts) if t is not None and 0.0 < t <= now_ts + 60.0]
        if sym_candidates:
            eff_ts: Optional[float] = max(sym_candidates)
        elif ft_ts is None and item_ts is None:
            eff_ts = valid_doc_ts
        else:
            eff_ts = None
        if eff_ts is not None and -60.0 <= (now_ts - eff_ts) < max_age_sec:
            out[tkr_u] = (px_v, min(eff_ts, now_ts))
    return out


def refresh_stale_t212_cached_positions(
    cached_bals: Dict[str, Any],
    bcache_path: Optional[str],
    now_ts: float,
    *,
    max_age_sec: float = 180.0,
) -> bool:
    """Refresh stale (`>= max_age_sec`) `pos:t212:*` prices in-memory (Layer 3 cache-first, public T212Provider fallback)."""
    global _LAST_T212_PORTFOLIO_POLL_TS
    if (
        not isinstance(cached_bals, dict)
        or not bcache_path
        or not os.path.exists(bcache_path)
    ):
        return False
    t212_entries: List[Tuple[str, str, Dict[str, Any], float]] = []
    for bkey, bval in cached_bals.items():
        if not (isinstance(bkey, str) and bkey.startswith("pos:t212:") and isinstance(bval, dict)):
            continue
        rticker = str(bval.get("symbol") or bkey.split(":", 2)[-1]).strip().upper()
        if not rticker:
            continue
        prev_ts = normalize_epoch_sec(bval.get("ts"), default=0.0) or 0.0
        t212_entries.append((bkey, rticker, bval, prev_ts))
    if not t212_entries:
        return False
    max_t212_ts = max(entry[3] for entry in t212_entries)
    if max_t212_ts <= 0.0:
        return False

    def _update_t212_pos_price(
        c_pos: Dict[str, Any],
        cur_px: float,
        *,
        ts_missing: bool,
        new_ts: float,
    ) -> bool:
        prev_c_px = safe_pos_float(c_pos.get("price"), default=None)
        prev_c_ts = normalize_epoch_sec(c_pos.get("ts"), default=0.0) or 0.0
        new_c_px = round(cur_px, 4)
        is_stale_ts = prev_c_ts <= 0.0 or not (0.0 <= (now_ts - prev_c_ts) < max_age_sec)
        if prev_c_px is None or abs(new_c_px - round(prev_c_px, 4)) >= 1e-4 or ts_missing or is_stale_ts:
            c_pos["price"] = new_c_px
            reprice_position_balance_fields(c_pos, cur_px)
            if 0.0 < prev_c_ts <= now_ts + 60.0:
                c_pos.setdefault("base_bal_ts", round(prev_c_ts, 3))
                c_pos.setdefault("quote_bal_ts", round(prev_c_ts, 3))
            c_pos["ts"] = new_ts
            return True
        return False

    # Stage 1: Layer 3 cache-first refresh from cachedb/prices/cache_current_price.json (0 ms, zero REST).
    t212_dirty = False
    refreshed_tickers: set[str] = set()
    stale_tickers = [
        rticker
        for _, rticker, _, prev_ts in t212_entries
        if prev_ts <= 0.0 or not (0.0 <= (now_ts - prev_ts) < max_age_sec)
    ]
    if stale_tickers:
        l3_marks = _extract_fresh_layer3_t212_prices(bcache_path, stale_tickers, now_ts, max_age_sec)
        for _, rticker, c_pos, prev_ts in t212_entries:
            if (l3_hit := l3_marks.get(rticker)) is None:
                continue
            px_l3, ts_l3 = l3_hit
            if prev_ts <= 0.0 or prev_ts > now_ts + 60.0 or ts_l3 >= prev_ts:
                if _update_t212_pos_price(c_pos, px_l3, ts_missing=prev_ts <= 0.0, new_ts=round(ts_l3, 3)):
                    t212_dirty = True
                refreshed_tickers.add(rticker)
    remaining_stale = [
        (bkey, rticker, c_pos, prev_ts)
        for bkey, rticker, c_pos, prev_ts in t212_entries
        if rticker not in refreshed_tickers
        and (prev_ts <= 0.0 or not (0.0 <= (now_ts - prev_ts) < max_age_sec))
    ]
    if not remaining_stale:
        return t212_dirty

    # Stage 2: Live fallback via public T212Provider.portfolio_mark_prices() (only during RTH & when unthrottled).
    try:
        is_real_t212 = getattr(_t212_prov_mod.T212Provider, "__module__", "") == "providers.t212_provider"
    except Exception:
        is_real_t212 = False
    if not is_live_network_backfill_enabled() and is_real_t212:
        return t212_dirty
    if is_real_t212 or is_symbol_market_open is not _ORIG_IS_SYMBOL_MARKET_OPEN:
        try:
            if not any(is_symbol_market_open(rt or "NVDA_US_EQ", now_ts) for _, rt, _, _ in remaining_stale):
                return t212_dirty
        except Exception:
            pass
    if 0.0 <= (now_ts - _LAST_T212_PORTFOLIO_POLL_TS) < max_age_sec:
        return t212_dirty
    try:
        _LAST_T212_PORTFOLIO_POLL_TS = now_ts
        mark_map: Dict[str, float] = {}
        try:
            prov_obj = _t212_prov_mod.T212Provider()
            mark_fn = getattr(prov_obj, "portfolio_mark_prices", None)
            if callable(mark_fn):
                raw_marks = mark_fn()
                if isinstance(raw_marks, dict):
                    mark_map = {
                        str(k).strip().upper(): px_m
                        for k, v in raw_marks.items()
                        if str(k or "").strip() and (px_m := safe_pos_float(v, default=None)) is not None
                    }
        except Exception:
            mark_map = {}
        seen_portfolio_tickers: set[str] = set(refreshed_tickers)
        for rticker, cur_px_r in mark_map.items():
            seen_portfolio_tickers.add(rticker)
            tkey = f"pos:t212:{rticker}"
            if isinstance(c_pos := cached_bals.get(tkey), dict):
                if _update_t212_pos_price(
                    c_pos,
                    cur_px_r,
                    ts_missing=safe_pos_float(c_pos.get("ts"), default=None) is None,
                    new_ts=now_ts,
                ):
                    t212_dirty = True
        for _, rticker, c_pos, prev_c_ts in remaining_stale:
            if rticker in seen_portfolio_tickers:
                continue
            try:
                cur_px_fb = MarketDataProvider.resolve_venue_public_price_usd("t212", rticker)
                if cur_px_fb is not None and _update_t212_pos_price(
                    c_pos, cur_px_fb, ts_missing=prev_c_ts <= 0.0, new_ts=now_ts
                ):
                    t212_dirty = True
            except Exception:
                pass
        return t212_dirty
    except Exception:
        return t212_dirty


def upgrade_tpo_vp_from_ohlc(
    sym: str,
    m24: Dict[str, Any],
    cur_px: float,
    now_ts: float,
    *,
    s24_is_live_clock: Optional[bool] = None,
    last_series_pt: Optional[Tuple[float, float]] = None,
    ob_ts_sec: float = 0.0,
    respect_policy_network_gate: bool = False,
    ohlc_fn: Any = None,
    inst_by_sym: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str] = None,
    allow_network: bool = True,
    series_24h_start_ms: Optional[float] = None,
    series_24h: Optional[list] = None,
) -> List[List[Any]]:
    """Upgrade a TPO volume profile in `m24` to REAL_VOL using 24h OHLC bars when available and non-diverged."""
    if not m24 or m24.get("vp_source") != "TPO":
        return []
    policy = resolve_asset_session_policy(sym)
    eff_allow_net = bool(allow_network and (not respect_policy_network_gate or policy.allow_live_vp_ohlc_network))
    if s24_is_live_clock is None:
        s24_is_live_clock = (
            last_series_pt is None
            or abs(now_ts * 1000.0 - last_series_pt[0]) <= policy.ohlc_vp_live_clock_skew_ms
            or (ob_ts_sec > 0.0 and abs(now_ts - ob_ts_sec) <= 30 * 60.0)
        )
    if not s24_is_live_clock:
        return []
    if ohlc_fn is None and eff_allow_net:
        ohlc_fn = resolve_fallback_ohlc_fn(sym, inst_by_sym)
    has_local_ohlc_cache = bool(cache_dir and os.path.isdir(cache_dir))
    if not (
        callable(ohlc_fn)
        or (eff_allow_net and is_live_network_backfill_enabled())
        or is_offline_disk_cache_enabled()
        or has_local_ohlc_cache
    ):
        return []
    try:
        pts_vp = load_stitched_24h_ohlc_points(
            ohlc_fn if eff_allow_net else None,
            sym,
            now_ts - 86400.0,
            require_positive_volume=True,
            cache_dir=cache_dir,
        )
        raw_ohlc_disk_pts: List[List[Any]] = []
        if (len(pts_vp) < 8 or (pts_vp[-1][0] - pts_vp[0][0]) < 18 * 3600 * 1000) and cache_dir and os.path.isdir(cache_dir):
            ident = resolve_symbol_identity(sym)
            for fn_vp in price_cache_filename_variants(
                sym, cache_ohlc_24h_filename, *ident.candidate_cache_symbols(include_base=False)
            ):
                p_vp = str(resolve_cachedb_filepath(os.path.join(cache_dir, fn_vp)))
                if cachedb_exists(p_vp, include_previous=True) and isinstance(d_vp := read_json_recovering(p_vp), dict) and isinstance(d_vp.get("points"), list):
                    cand_vp = [
                        row_vp
                        for r in d_vp["points"]
                        if (row_vp := normalize_ohlc_row(r, require_positive_vol=True)) is not None
                    ]
                    if len(cand_vp) >= 8 and (cand_vp[-1][0] - cand_vp[0][0]) >= 18 * 3600 * 1000:
                        pts_vp = cand_vp
                        raw_ohlc_disk_pts = d_vp["points"]
                        break
        if len(pts_vp) >= 8 and (pts_vp[-1][0] - pts_vp[0][0]) >= 18 * 3600 * 1000:
            vp_last_px = safe_pos_float(pts_vp[-1][1], default=0.0) or 0.0
            vp_tail_fresh = now_ts > 0.0 and abs(now_ts * 1000.0 - pts_vp[-1][0]) <= 1_800_000.0
            max_vp_div = 0.08 if vp_tail_fresh else 0.015
            if cur_px <= 0.0 or (vp_last_px > 0.0 and abs(cur_px - vp_last_px) / max(cur_px, vp_last_px) <= max_vp_div):
                l24_b = safe_pos_float(m24.get("low_24h"), default=None)
                h24_b = safe_pos_float(m24.get("high_24h"), default=None)
                vp_pxs = [px_v for p in pts_vp if len(p) >= 2 and (px_v := safe_pos_float(p[1], default=None)) is not None]
                partial_local_24h = bool(
                    series_24h_start_ms is not None
                    and series_24h_start_ms > 0.0
                    and now_ts > 0.0
                    and (now_ts * 1000.0 - series_24h_start_ms) < 22 * 3_600_000.0
                )
                overlap_pxs = (
                    [
                        px_v
                        for p in pts_vp
                        if len(p) >= 2
                        and p[0] >= series_24h_start_ms - 3_600_000.0
                        and (px_v := safe_pos_float(p[1], default=None)) is not None
                    ]
                    if partial_local_24h
                    else vp_pxs
                )
                check_pxs = overlap_pxs or vp_pxs
                if (
                    l24_b is None
                    or h24_b is None
                    or (check_pxs and min(check_pxs) >= l24_b * 0.985 and max(check_pxs) <= h24_b * 1.015)
                ):
                    if l24_b is not None and h24_b is not None:
                        eff_l24 = min(l24_b, min(vp_pxs)) if (partial_local_24h and vp_pxs) else l24_b
                        eff_h24 = max(h24_b, max(vp_pxs)) if (partial_local_24h and vp_pxs) else h24_b
                        pts_vp = [
                            clamped_r
                            for p in pts_vp
                            if (clamped_r := normalize_ohlc_row(p, clamp_bounds=(eff_l24, eff_h24))) is not None
                        ]
                    if cur_px > 0:
                        pts_vp.append([math.trunc(now_ts * 1000), cur_px, 0.0])
                    if (vp_real := compute_volume_profile_metrics(pts_vp)) and vp_real.get("vp_source") == "REAL_VOL":
                        val_vp = safe_pos_float(vp_real.get("val_px"), default=0.0) or 0.0
                        vah_vp = safe_pos_float(vp_real.get("vah_px"), default=0.0) or 0.0
                        va_reg_vp = vp_real.get("va_regime")
                        if va_reg_vp in ("ABOVE_VAH", "BELOW_VAL") and len(pts_vp) >= 2 and val_vp > 0.0 and vah_vp > val_vp:
                            s24_ts_px = _extract_sorted_ts_px(series_24h) if series_24h else []
                            hit_va_gap = False
                            if not s24_ts_px:
                                for idx_g in range(len(pts_vp) - 2, -1, -1):
                                    if (pts_vp[idx_g + 1][0] - pts_vp[idx_g][0]) > 3_600_000.0:
                                        hit_va_gap = True
                                        break
                                    px_g = safe_pos_float(pts_vp[idx_g][1], default=0.0) or 0.0
                                    if not ((px_g > vah_vp) if va_reg_vp == "ABOVE_VAH" else (px_g < val_vp)):
                                        break
                            if (
                                (hit_va_gap or (partial_local_24h and s24_ts_px))
                                and not raw_ohlc_disk_pts
                                and cache_dir
                                and os.path.isdir(cache_dir)
                            ):
                                ident_h = resolve_symbol_identity(sym)
                                for fn_h in price_cache_filename_variants(
                                    sym, cache_ohlc_24h_filename, *ident_h.candidate_cache_symbols(include_base=False)
                                ):
                                    p_h = str(resolve_cachedb_filepath(os.path.join(cache_dir, fn_h)))
                                    if cachedb_exists(p_h, include_previous=True) and isinstance(d_h := read_json_recovering(p_h), dict) and isinstance(d_h.get("points"), list):
                                        raw_ohlc_disk_pts = d_h["points"]
                                        break
                            if partial_local_24h and raw_ohlc_disk_pts and s24_ts_px:
                                s24_head_ms = s24_ts_px[0][0]
                                hold_ts_px = [
                                    pt_d
                                    for pt_d in _extract_sorted_ts_px(raw_ohlc_disk_pts)
                                    if pt_d[0] < s24_head_ms
                                ] + s24_ts_px
                            elif s24_ts_px:
                                hold_ts_px = s24_ts_px
                            elif hit_va_gap and raw_ohlc_disk_pts:
                                hold_ts_px = _extract_sorted_ts_px(raw_ohlc_disk_pts)
                            else:
                                hold_ts_px = []
                            if hold_ts_px:
                                now_ms_h = now_ts * 1000.0
                                gap_to_now_ms = now_ms_h - hold_ts_px[-1][0]
                                if gap_to_now_ms <= 3_600_000.0:
                                    if cur_px > 0.0 and gap_to_now_ms > 1000.0:
                                        hold_ts_px = list(hold_ts_px) + [(now_ms_h, cur_px)]
                                    end_px_h = hold_ts_px[-1][1]
                                    end_matches_reg = (
                                        (end_px_h > vah_vp) if va_reg_vp == "ABOVE_VAH" else (end_px_h < val_vp)
                                    )
                                    if end_matches_reg and (cont_hold := compute_va_breakout_hold_min(hold_ts_px, val_vp, vah_vp)) is not None:
                                        vp_real["va_hold_min"] = cont_hold
                        for vp_clr_k in ("sec_poc_px", "hvn2_px", "lvn_px"):
                            m24.pop(vp_clr_k, None)
                        m24.update(vp_real)
                    if vol_rvol_vp := compute_volume_rvol_metrics(pts_vp, now_ts=now_ts):
                        for vr_k, vr_v in vol_rvol_vp.items():
                            m24.setdefault(vr_k, vr_v)
                    if vwap_vp := compute_session_vwap_metrics(pts_vp, is_equity=policy.is_equity, cur_px=cur_px, now_ts=now_ts):
                        m24.update(vwap_vp)
                    return list(pts_vp)
    except Exception:
        pass
    return []


def _stitch_symbol_price_path_bars(
    bars_4h: Optional[list],
    ohlc_24h: Optional[list],
    series_24h: Optional[list],
) -> List[List[Any]]:
    """Combine older 7d 4h OHLC bars with fine 24h OHLC/tick rows into a single chronological path (0 extra I/O)."""
    fine: List[List[Any]] = list(ohlc_24h) if ohlc_24h else list(series_24h or ())
    if ohlc_24h and series_24h:
        last_ohlc = parse_ts_px_row(ohlc_24h[-1])
        if last_ohlc is not None:
            for row in series_24h:
                pt = parse_ts_px_row(row)
                if pt is not None and pt[0] > last_ohlc[0]:
                    fine.append(list(row) if isinstance(row, (list, tuple)) else [pt[0], pt[1]])
    if not bars_4h:
        return fine
    first_fine = parse_ts_px_row(fine[0]) if fine else None
    older = [
        list(b)
        for b in bars_4h
        if isinstance(b, (list, tuple))
        and (b_pt := parse_ts_px_row(b)) is not None
        and (first_fine is None or b_pt[0] < first_fine[0])
    ]
    return older + fine


class PriceSeriesCacheCollectorBase(TelemetryCacheCollectorInterface, ABC):
    """Abstract base contract (Level 2) for price-series cache collectors (24h, 365d, sparse, watcher, live, Yahoo 5d)."""

    cls_name = "PriceSeriesCacheCollectorBase"
    _on_collector_init = staticmethod(ensure_cacheprice_classes_bound)


class EquityYahoo5dChartCollector(PriceSeriesCacheCollectorBase):
    """Concrete collector (Level 3) for read-only Yahoo 5d/5m equity chart normalization when disk caches are absent or cold."""

    cls_name = "EquityYahoo5dChartCollector"

    def collect(
        self,
        cachedb_dir: str,
        symbol: str,
        *,
        workspace_dir: str = "",
        raw_series_24h: Optional[list] = None,
        now_ts: Optional[float] = None,
        eq_rth_open: bool = False,
        memo_chart: Optional[Tuple[float, Any]] = None,
        memo_chart_fresh: bool = False,
        allow_network: bool = True,
        persist: bool = False,
        p24_eq_path: str = "",
        **kwargs: Any,
    ) -> Tuple[List[List[Any]], List[List[Any]], List[List[Any]], bool, bool, float, int]:
        if not allow_network and not (memo_chart_fresh and memo_chart is not None):
            return [], [], [], False, False, 0.0, 0
        eff_now = resolve_now_ts(now_ts)
        raw_s24 = list(raw_series_24h or [])
        if memo_chart_fresh and memo_chart is not None:
            chart_res = memo_chart[1]
        else:
            chart_res = mkt.fetch_intraday_chart(
                canonical_base_asset(symbol) or symbol,
                rng="5d",
                interval="5m",
            )
            if is_live_network_backfill_enabled():
                with _MEMO_LOCK:
                    lru_dict_put(EQ_YAHOO_CHART_MEMO, symbol, (eff_now, chart_res), 16)
        return normalize_yahoo_5d_chart_bars(chart_res, raw_s24, eff_now, eq_rth_open=eq_rth_open)


def _extract_local_1h_bar_7d_points(
    doc: Any,
    *,
    anchor_end_ms: Optional[float] = None,
    before_ts_ms: Optional[float] = None,
    window_ms: float = 7.15 * 86400.0 * 1000.0,
) -> list:
    """Extract recent closed 1h bar ``[close_ts_ms, close_px]`` points from local ``cache_ohlc_bars_1h`` doc."""
    if not isinstance(doc, dict):
        return []
    raw_bars = doc.get("bars")
    if not isinstance(raw_bars, list) or not raw_bars:
        return []
    eff_end = anchor_end_ms
    if eff_end is None:
        for row in reversed(raw_bars):
            if isinstance(row, (list, tuple)) and len(row) >= 5:
                t_o = normalize_timestamp_ms(row[0], default=None)
                if t_o is not None and safe_pos_float(row[4], default=None) is not None:
                    eff_end = t_o + 3_600_000.0
                    break
    if eff_end is None:
        return []
    cutoff_ms = eff_end - window_ms
    out: list = []
    for row in reversed(raw_bars):
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        t_o = normalize_timestamp_ms(row[0], default=None)
        c_px = safe_pos_float(row[4], default=None)
        if t_o is None or c_px is None:
            continue
        t_c = t_o + 3_600_000.0
        if t_c < cutoff_ms:
            break
        if t_c > eff_end:
            continue
        if before_ts_ms is not None and t_c >= before_ts_ms:
            continue
        out.append([t_c, c_px])
    if len(out) > 1:
        out.reverse()
        out = sort_ts_rows(out)
    return out


class CompositeSymbolPriceSeriesLoader(PriceSeriesCacheCollectorBase):
    """Concrete composite loader (Level 3) that reads & merges artifacts produced by the ``CachePriceManagerBase`` hierarchy:
    - ``Cache24PriceManager`` (``cache_24_price_<SYM>.json``)
    - ``Cache365PriceManager`` (``cache_365_price_<SYM>.jsonl`` -- dense long-horizon archive)
    - ``CacheSparsePriceManager`` (``cache_sparse_price_<SYM>.jsonl`` -- sparse long-horizon archive)
    - ``CacheCurrentPriceManager`` (``cache_current_price.json`` -- live ticks)
    """

    cls_name = "CompositeSymbolPriceSeriesLoader"
    price_24_cls: Any = None
    price_365_cls: Any = None
    price_sparse_cls: Any = None
    current_price_cls: Any = None

    def collect(
        self,
        cachedb_dir: str,
        symbol: str,
        *,
        current_price_items: Optional[Dict[str, Any]] = None,
        include_7d: bool = True,
        quotes: Optional[Tuple[str, ...]] = None,
        **kwargs: Any,
    ) -> Tuple[list, list]:
        sym_u = str(symbol).strip().upper()
        session_policy = self.resolve_session_policy(sym_u)
        is_eq_sym_load = session_policy.is_equity
        ident = resolve_symbol_identity(symbol)
        is_eq_sym = is_eq_sym_load or ident.is_rth_equity
        eff_quotes = quotes if quotes is not None else compatible_quote_suffixes(symbol)
        cands = list(ident.candidate_cache_symbols(include_base="USD" in eff_quotes, quotes=eff_quotes))
        ensure_cacheprice_classes_bound()
        _rj_cand = _resolve_read_json_cached()
        is_default_rj = _rj_cand is _default_read_json_cached
        _rj = read_json_recovering if is_default_rj else _rj_cand
        memo_key: Optional[Tuple[Any, ...]] = None
        memo_file_sig: Tuple[Any, ...] = ()
        memo_cur_sig: Tuple[Any, ...] = ()
        if is_default_rj:
            try:
                memo_key = (os.path.abspath(str(cachedb_dir)), sym_u, bool(include_7d), tuple(eff_quotes))
                stat_list = _stat_candidate_price_files(
                    cachedb_dir,
                    *(Cache24PriceManager.disk_filename_for_symbol(c) for c in cands),
                    *(cache_24_price_filename(c, ext=".json") for c in cands),
                    *(cache_ohlc_24h_filename(c) for c in cands),
                    *(CacheSparsePriceManager.disk_filename_for_symbol(c) for c in cands),
                    *(Cache365PriceManager.disk_filename_for_symbol(c) for c in cands),
                    *(cache_365_price_filename(c, ext=".json") for c in cands),
                    *((cache_ohlc_bars_filename(c, timeframe="1h") for c in cands) if include_7d else ()),
                )
                if not stat_list:
                    stat_list = _stat_candidate_price_files(cachedb_dir, CACHE_WATCHER_ALL_PRICE_FILENAME)
                cur_list = []
                if isinstance(current_price_items, dict) and current_price_items:
                    for c in cands:
                        ci = casefold_get(current_price_items, c)
                        if isinstance(ci, list) and ci:
                            cur_list.append((c, len(ci), repr(ci[-1])))
                        elif ci is not None:
                            cur_list.append((c, extract_current_price_item(ci)))
                memo_file_sig, memo_cur_sig = tuple(stat_list), tuple(cur_list)
                with _MEMO_LOCK:
                    cached_entry = _PRICE_SERIES_MEMO.get(memo_key)
                if cached_entry is not None and cached_entry[0] == memo_file_sig and cached_entry[1] == memo_cur_sig:
                    with _MEMO_LOCK:
                        LAST_7D_SPAN_MS_BY_SYM[sym_u] = cached_entry[4]
                        lru_dict_put(
                            LAST_7D_4H_BARS_BY_SYM,
                            sym_u,
                            list(cached_entry[5]) if len(cached_entry) >= 6 else [],
                            128,
                        )
                    return list(cached_entry[2]), list(cached_entry[3])
            except Exception:
                memo_key = None

        series_24h: list = []
        span_24h_ms = 0.0
        for cand in cands:
            for p24_path in _candidate_cache_paths(
                cachedb_dir,
                Cache24PriceManager.disk_filename_for_symbol(cand),
                cache_24_price_filename(cand, ext=".json"),
            ):
                if not os.path.exists(p24_path) and not os.path.exists(p24_path + ".previous"):
                    continue
                p24_obj = (
                    read_jsonl_or_json_dict_cached(p24_path)
                    if (is_default_rj and p24_path.endswith(".jsonl"))
                    else _rj(p24_path)
                )
                raw_ser = _extract_cached_items_series(p24_obj, cands)
                raw_sorted_clean = False
                if len(raw_ser) >= 2:
                    raw_ser = sort_ts_rows(raw_ser)
                    raw_sorted_clean = True
                    r0, r1 = parse_ts_px_row(raw_ser[0]), parse_ts_px_row(raw_ser[-1])
                    raw_span_ms = max(0.0, r1[0] - r0[0]) if (r0 and r1) else 0.0
                    if is_eq_sym_load or raw_span_ms < 22 * 3600 * 1000:
                        for ohlc24_path in _candidate_cache_paths(cachedb_dir, cache_ohlc_24h_filename(cand)):
                            if not os.path.exists(ohlc24_path):
                                continue
                            ohlc24_obj = _rj(ohlc24_path)
                            ohlc24_pts = (
                                ohlc24_obj.get("points")
                                if isinstance(ohlc24_obj, dict) and isinstance(ohlc24_obj.get("points"), list)
                                else _extract_cached_items_series(ohlc24_obj, cands)
                            )
                            raw_ser = session_policy.merge_ohlc24_into_raw_series(raw_ser, ohlc24_pts or [])
                            raw_sorted_clean = False
                            break
                ser = (
                    raw_ser
                    if (
                        raw_sorted_clean
                        and not is_eq_sym_load
                        and type(session_policy).clean_raw_24h_series
                        is Continuous24x7SessionPolicy.clean_raw_24h_series
                    )
                    else session_policy.clean_raw_24h_series(raw_ser, symbol)
                )
                if len(ser) >= 2:
                    series_24h = (
                        list(ser)
                        if not series_24h
                        else prepend_older_non_diverged_points(
                            series_24h, ser, threshold=session_policy.price_divergence_threshold
                        )
                    )
                    p0, p1 = parse_ts_px_row(series_24h[0]), parse_ts_px_row(series_24h[-1])
                    span_24h_ms = max(0.0, p1[0] - p0[0]) if (p0 and p1) else 0.0
                    break
            if series_24h and span_24h_ms >= 3600000.0 * 18:
                break
        need_24h_supplement = span_24h_ms < 3600000.0 * 18
        archive_pts: list = []
        sparse_7d_pts: list = []
        sparse_7d_span_ms = 0.0
        min_full_7d_ms = 5.0 * 86400.0 * 1000.0
        cands_upper = {str(c).strip().upper() for c in cands if isinstance(c, str) and str(c).strip()}
        cands_upper_tup = tuple(sorted(cands_upper))
        for cand in (cands if (include_7d or need_24h_supplement or is_eq_sym_load) else ()):
            f_sparse = CacheSparsePriceManager.disk_filename_for_symbol(cand)
            f_365 = Cache365PriceManager.disk_filename_for_symbol(cand)
            f_365_legacy = cache_365_price_filename(cand, ext=".json")
            primary_names = (
                (f_sparse, f_365, f_365_legacy)
                if not need_24h_supplement
                else (f_365, f_365_legacy, f_sparse)
            )
            cand_arch: list = []
            for arch_path in _candidate_cache_paths(cachedb_dir, *primary_names):
                if rows := _read_archive_series_file(arch_path, cands, cands_upper, cands_upper_tup, _rj, is_default_rj):
                    cand_arch = rows
                    break
            if cand_arch:
                archive_pts = (
                    cand_arch
                    if not archive_pts
                    else prepend_older_non_diverged_points(
                        archive_pts, cand_arch, threshold=session_policy.price_divergence_threshold
                    )
                )
                a0, a1 = parse_ts_px_row(archive_pts[0]), parse_ts_px_row(archive_pts[-1])
                arch_span_ms = (a1[0] - a0[0]) if (a0 and a1) else 0.0
                if include_7d and max(arch_span_ms, sparse_7d_span_ms) < min_full_7d_ms:
                    for sp_path in _candidate_cache_paths(
                        cachedb_dir,
                        f_sparse,
                        f_365,
                        f_365_legacy,
                    ):
                        if sp_rows := _read_archive_series_file(
                            sp_path,
                            cands,
                            cands_upper,
                            cands_upper_tup,
                            _rj,
                            is_default_rj,
                            max_b=512 * 1024,
                            span_ms=7.05 * 86400.0 * 1000.0,
                        ):
                            sp_raw1 = parse_ts_px_row(sp_rows[-1])
                            base_sp = (
                                sparse_7d_pts
                                if (sparse_7d_pts and sparse_7d_span_ms >= arch_span_ms)
                                else archive_pts
                            )
                            base_p0 = parse_ts_px_row(base_sp[0]) if base_sp else None
                            if (
                                base_sp
                                and base_p0
                                and a1 is not None
                                and sp_raw1 is not None
                                and sp_raw1[0] < a1[0] - 3_600_000.0
                            ):
                                sp_older = [
                                    r
                                    for r in sp_rows
                                    if (pt_o := parse_ts_px_row(r)) is not None and pt_o[0] <= base_p0[0]
                                ]
                                cand_sp = (
                                    prepend_older_non_diverged_points(
                                        base_sp, sp_older, threshold=session_policy.price_divergence_threshold
                                    )
                                    if sp_older
                                    else []
                                )
                            else:
                                cand_sp = sp_rows
                            if not cand_sp:
                                continue
                            sp0, sp1 = parse_ts_px_row(cand_sp[0]), parse_ts_px_row(cand_sp[-1])
                            cand_sp_span = (sp1[0] - sp0[0]) if (sp0 and sp1) else 0.0
                            extends_earlier = a0 is None or (sp0 is not None and sp0[0] < a0[0] - 600_000.0)
                            if (
                                sp0
                                and sp1
                                and cand_sp_span > max(arch_span_ms, sparse_7d_span_ms)
                                and (extends_earlier or cand_sp_span >= min_full_7d_ms)
                                and (a0 is None or sp1[0] >= a0[0] - 86400.0 * 1000.0)
                                and (
                                    a1 is None
                                    or not _prices_diverged(
                                        sp1[1], a1[1], threshold=session_policy.price_divergence_threshold
                                    )
                                )
                            ):
                                sparse_7d_pts = cand_sp
                                sparse_7d_span_ms = cand_sp_span
                                if sparse_7d_span_ms >= min_full_7d_ms:
                                    break
                if arch_span_ms >= min_full_7d_ms and arch_span_ms > sparse_7d_span_ms:
                    sparse_7d_pts = []
                    sparse_7d_span_ms = 0.0
                if max(arch_span_ms, sparse_7d_span_ms) >= min_full_7d_ms:
                    break

        cur_arch_span_ms = 0.0
        if archive_pts:
            _a0_chk, _a1_chk = parse_ts_px_row(archive_pts[0]), parse_ts_px_row(archive_pts[-1])
            cur_arch_span_ms = (_a1_chk[0] - _a0_chk[0]) if (_a0_chk and _a1_chk) else 0.0
        if include_7d and max(cur_arch_span_ms, sparse_7d_span_ms) < min_full_7d_ms:
            max_bar_seam_gap_ms = 4.5 * 86400.0 * 1000.0
            div_thr_1h = session_policy.price_divergence_threshold
            for cand in cands:
                bar_1h_doc = None
                for bar_path in _candidate_cache_paths(cachedb_dir, cache_ohlc_bars_filename(cand, timeframe="1h")):
                    if not os.path.exists(bar_path) and not os.path.exists(bar_path + ".previous"):
                        continue
                    doc_cand = _rj(bar_path)
                    if isinstance(doc_cand, dict) and isinstance(doc_cand.get("bars"), list) and doc_cand.get("bars"):
                        bar_1h_doc = doc_cand
                        break
                if bar_1h_doc is None:
                    continue
                if archive_pts:
                    _a0, _a1 = parse_ts_px_row(archive_pts[0]), parse_ts_px_row(archive_pts[-1])
                    if _a0 is None or _a1 is None:
                        continue
                    base_sp = (
                        sparse_7d_pts
                        if (sparse_7d_pts and sparse_7d_span_ms > cur_arch_span_ms)
                        else archive_pts
                    )
                    base_p0 = parse_ts_px_row(base_sp[0])
                    if base_p0 is None:
                        continue
                    older_bars = _extract_local_1h_bar_7d_points(
                        bar_1h_doc,
                        anchor_end_ms=_a1[0],
                        before_ts_ms=base_p0[0],
                    )
                    if not older_bars:
                        continue
                    ob_last = parse_ts_px_row(older_bars[-1])
                    if (
                        ob_last is None
                        or (base_p0[0] - ob_last[0]) > max_bar_seam_gap_ms
                        or _prices_diverged(ob_last[1], base_p0[1], threshold=div_thr_1h)
                    ):
                        continue
                    prefix_pts = (
                        older_bars + [r for r in base_sp if (pt_b := parse_ts_px_row(r)) is not None and pt_b[0] < _a0[0]]
                        if base_sp is not archive_pts
                        else older_bars
                    )
                    pf0 = parse_ts_px_row(prefix_pts[0]) if prefix_pts else None
                    cand_span_ms = (_a1[0] - pf0[0]) if pf0 is not None else 0.0
                    if cand_span_ms > max(cur_arch_span_ms, sparse_7d_span_ms):
                        sparse_7d_pts = prefix_pts
                        sparse_7d_span_ms = cand_span_ms
                        if sparse_7d_span_ms >= min_full_7d_ms:
                            break
                else:
                    s24_end = parse_ts_px_row(series_24h[-1]) if series_24h else None
                    bar_pts = _extract_local_1h_bar_7d_points(
                        bar_1h_doc,
                        anchor_end_ms=s24_end[0] if s24_end is not None else None,
                    )
                    if len(bar_pts) < 2:
                        continue
                    bp0, bp1 = parse_ts_px_row(bar_pts[0]), parse_ts_px_row(bar_pts[-1])
                    if bp0 is None or bp1 is None:
                        continue
                    if s24_end is not None and (
                        abs(s24_end[0] - bp1[0]) > max_bar_seam_gap_ms
                        or _prices_diverged(bp1[1], s24_end[1], threshold=div_thr_1h)
                    ):
                        continue
                    archive_pts = bar_pts
                    cur_arch_span_ms = bp1[0] - bp0[0]
                    if cur_arch_span_ms >= min_full_7d_ms:
                        break

        watcher_cutoff_24h: Optional[float] = None
        watcher_7d_pts: list = []
        if not archive_pts and need_24h_supplement and not series_24h:
            for w_path in _candidate_cache_paths(cachedb_dir, CACHE_WATCHER_ALL_PRICE_FILENAME):
                if not os.path.exists(w_path):
                    continue
                w_raw = lookup_symbol_cache_items(
                    _rj(w_path),
                    cand_keys=cands,
                    allow_base_fallback=False,
                    single_item_quote_fallback=False,
                    require_list=True,
                    unwrap_items=True,
                )
                collapsed_w, w_7d, w_cut_24 = collapse_watcher_equity_series(w_raw or [], is_eq_sym_load)
                if collapsed_w:
                    archive_pts = collapsed_w
                    watcher_7d_pts = w_7d
                    watcher_cutoff_24h = w_cut_24
                    break
        series_24h, vals_7d, arch_7d_end_ts, arch_7d_span_ms = extract_archive_24h_and_7d_slices(
            archive_pts, sparse_7d_pts, watcher_7d_pts, series_24h, symbol, need_24h_supplement, watcher_cutoff_24h
        )
        bars_4h_7d = build_compact_4h_ohlc_bars(
            archive_pts,
            sparse_7d_pts,
            watcher_7d_pts,
            threshold=session_policy.price_divergence_threshold,
        )
        with _MEMO_LOCK:
            LAST_7D_SPAN_MS_BY_SYM[sym_u] = arch_7d_span_ms
            lru_dict_put(LAST_7D_4H_BARS_BY_SYM, sym_u, bars_4h_7d, 128)
        if isinstance(current_price_items, dict) and current_price_items:
            last_24_pt = parse_ts_px_row(series_24h[-1]) if series_24h else None
            for cand in cands:
                cur_item = casefold_get(current_price_items, cand)
                if isinstance(cur_item, list) and cur_item:
                    cand_pts = [
                        [pt[0], pt[1]]
                        for pt in cur_item
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2 and parse_ts_px_row(pt) is not None
                    ]
                    cand_last = parse_ts_px_row(cand_pts[-1]) if cand_pts else None
                    if cand_pts and cand_last is not None:
                        if last_24_pt is not None and _prices_diverged(last_24_pt[1], cand_last[1]):
                            continue
                        if (
                            is_eq_sym_load
                            and len(series_24h) >= 2
                            and last_24_pt is not None
                            and abs(cand_last[1] - last_24_pt[1]) <= 1e-6
                            and (
                                cand_last[0] <= last_24_pt[0]
                                or (cand_last[0] - last_24_pt[0]) > 20 * 60 * 1000
                            )
                        ):
                            break
                        series_24h = list(series_24h) + cand_pts
                        break
                if (px_f := extract_current_price_item(cur_item)) is not None and series_24h and last_24_pt is not None:
                    if not _prices_diverged(last_24_pt[1], px_f):
                        if is_eq_sym_load and len(series_24h) >= 2 and abs(px_f - last_24_pt[1]) <= 1e-6:
                            break
                        raw_last_t = (
                            safe_pos_float(series_24h[-1][0], default=None)
                            if isinstance(series_24h[-1], (list, tuple)) and series_24h[-1]
                            else None
                        )
                        next_raw_t = (
                            (raw_last_t + 1.0)
                            if (raw_last_t is not None and raw_last_t < 1e11 - 1.0)
                            else (last_24_pt[0] + 1000.0)
                        )
                        series_24h = list(series_24h) + [[next_raw_t, px_f]]
                        break
        series_24h = session_policy.normalize_24h_series(series_24h, symbol)
        vals_7d = append_newer_24h_to_7d_vals(vals_7d, series_24h, arch_7d_end_ts)

        if memo_key is not None:
            with _MEMO_LOCK:
                lru_dict_put(
                    _PRICE_SERIES_MEMO,
                    memo_key,
                    (
                        memo_file_sig,
                        memo_cur_sig,
                        list(series_24h),
                        list(vals_7d),
                        arch_7d_span_ms,
                        list(bars_4h_7d),
                    ),
                    128,
                )
        return series_24h, vals_7d


def resolve_live_24trend_current_price(
    cachedb_dir: str, sym_u: str, rj_fn
) -> Optional[float]:
    if not cachedb_dir:
        return None
    ensure_cacheprice_classes_bound()
    l24_s = rj_fn(
        os.path.join(
            cachedb_dir,
            CacheShortTrendManager.live_window_relpath_for_symbol(sym_u),
        )
    )
    if not isinstance(l24_s, dict):
        return None
    w_src = l24_s.get("windows") if isinstance(l24_s.get("windows"), dict) else l24_s
    return safe_pos_float(
        ((w_src.get("222") or w_src.get("900") or {}) if isinstance(w_src, dict) else {}).get(
            "current_price"
        ),
        default=None,
    )


class MicrostructureCacheCollectorBase(TelemetryCacheCollectorInterface, ABC):
    """Abstract base contract (Level 2) for orderbook, derivatives, and whale positioning cache collectors."""

    cls_name = "MicrostructureCacheCollectorBase"


class SymbolMicrostructureSnapshotCollector(MicrostructureCacheCollectorBase):
    """Concrete collector (Level 3) for per-symbol orderbook depth, derivatives OI/funding, and whale snapshots."""

    cls_name = "SymbolMicrostructureSnapshotCollector"
    COLLECTOR_ID = "symbol_microstructure_snapshot"

    def collect(
        self,
        cachedb_dir: str,
        symbol: str,
        *,
        read_json_fn: Any = None,
        ensure_fresh: bool = False,
        now_ts: Optional[float] = None,
        allow_network: bool = True,
        ob: Optional[Dict[str, Any]] = None,
        deriv: Optional[Dict[str, Any]] = None,
        whale: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        if ensure_fresh:
            ensure_fresh_symbol_microstructure(
                cachedb_dir,
                symbol,
                now_ts=now_ts,
                allow_network=allow_network,
            )
        return load_symbol_microstructure(
            cachedb_dir,
            symbol,
            read_json_fn=read_json_fn,
            ob=ob,
            deriv=deriv,
            whale=whale,
            now_ts=now_ts,
        )


@dataclass(frozen=True)
class _ResolvedEquityQuote:
    """Atomic equity quote observation binding price, provenance source, timestamp, and session together."""

    price: Optional[float]
    quote_source: str
    quote_ts_sec: Optional[float] = None
    market_state: Optional[str] = None


class Fleet24hAndMicrostructureEnricher(MicrostructureCacheCollectorBase):
    """Concrete collector/enricher (Level 3) that orchestrates fleet-wide 24h/7d series and microstructure enrichment."""

    cls_name = "Fleet24hAndMicrostructureEnricher"
    COLLECTOR_ID = "fleet_24h_and_microstructure"
    _MAX_INFLIGHT_QUOTE_SKEW_SEC: float = 60.0
    _POST_CLOSE_SESSION_GRACE_SEC: float = 60.0

    @staticmethod
    def _prices_match_quote(px_a: float, px_b: float, *, rel_tol: float = 0.0005) -> bool:
        return px_a > 0.0 and px_b > 0.0 and abs(px_a - px_b) / max(px_a, px_b) <= rel_tol

    @classmethod
    def _resolve_equity_quote_session(cls, sym_k: str, quote_ts_sec: float) -> str:
        sess = resolve_symbol_market_session(sym_k, quote_ts_sec)
        if sess == "CLOSED" and quote_ts_sec > cls._POST_CLOSE_SESSION_GRACE_SEC:
            if resolve_symbol_market_session(sym_k, quote_ts_sec - cls._POST_CLOSE_SESSION_GRACE_SEC) == "POST":
                return "POST"
        return sess

    @staticmethod
    def _classify_yahoo_equity_quote_source(
        sym_k: str, quote_ts_sec: float, eff_now: float
    ) -> Tuple[str, Optional[str]]:
        try:
            eq_open = bool(is_symbol_market_open(sym_k, eff_now))
            now_sess = resolve_symbol_market_session(sym_k, eff_now)
            q_sess = Fleet24hAndMicrostructureEnricher._resolve_equity_quote_session(sym_k, quote_ts_sec)
        except Exception:
            eq_open, now_sess, q_sess = False, "", ""
        q_is_recent = -Fleet24hAndMicrostructureEnricher._MAX_INFLIGHT_QUOTE_SKEW_SEC <= (eff_now - quote_ts_sec) <= 20.0 * 60.0
        if eq_open and q_is_recent:
            return "yahoo_rth", None
        if not eq_open and now_sess in ("PRE", "POST") and q_sess == now_sess and q_is_recent:
            return "yahoo_ext", now_sess
        if q_sess in ("PRE", "POST"):
            return "yahoo_ext_cached", None
        return "yahoo_rth_close", None

    @staticmethod
    def _apply_resolved_equity_quote(
        entry: Dict[str, Any],
        quote: _ResolvedEquityQuote,
        *,
        eff_now: float,
        rth_close_px: Optional[float] = None,
        set_price: bool = True,
        preserve_existing_source: bool = False,
        clear_market_state: bool = True,
        clear_close_meta: bool = True,
        allow_ext_vs_rth: bool = True,
    ) -> None:
        """Apply an atomic ``_ResolvedEquityQuote`` so price, source, session, age, and close delta never drift."""
        disp_px = round(quote.price, 4) if (quote.price is not None and quote.price > 0.0) else (safe_pos_float(entry.get("price"), default=0.0) or 0.0)
        if set_price and quote.price is not None and quote.price > 0.0:
            entry["price"] = disp_px
        if preserve_existing_source:
            entry.setdefault("quote_source", quote.quote_source)
        else:
            entry["quote_source"] = quote.quote_source
        if quote.market_state:
            if preserve_existing_source:
                entry.setdefault("market_state", quote.market_state)
            else:
                entry["market_state"] = quote.market_state
        elif clear_market_state:
            entry.pop("market_state", None)
        if (
            quote.quote_ts_sec is not None
            and quote.quote_ts_sec > 0.0
            and -Fleet24hAndMicrostructureEnricher._MAX_INFLIGHT_QUOTE_SKEW_SEC <= (eff_now - quote.quote_ts_sec) <= 14 * 86400.0
        ):
            entry["quote_age_min"] = round(max(0.0, eff_now - quote.quote_ts_sec) / 60.0, 1)
        if (
            rth_close_px is not None
            and rth_close_px > 0.0
            and disp_px > 0.0
            and abs(disp_px - rth_close_px) / max(disp_px, rth_close_px) >= 0.0005
        ):
            entry["t212_close_px"] = rth_close_px
            if allow_ext_vs_rth:
                entry["ext_vs_rth_pct"] = round(((disp_px - rth_close_px) / rth_close_px) * 100.0, 2)
            elif clear_close_meta:
                entry.pop("ext_vs_rth_pct", None)
        elif clear_close_meta:
            entry.pop("t212_close_px", None)
            entry.pop("ext_vs_rth_pct", None)

    @classmethod
    def _apply_yahoo_equity_quote_meta(
        cls,
        pt_map: Dict[str, Any],
        t212_cached_px: Dict[str, float],
        sym_k: str,
        px_cur: float,
        quote_ts_ms: float,
        is_open: bool,
        eff_now: float,
    ) -> None:
        if quote_ts_ms > 1e11:
            q_ts_s: Optional[float] = quote_ts_ms / 1000.0
            q_src, q_mstate = cls._classify_yahoo_equity_quote_source(sym_k, q_ts_s, eff_now)
            eq_sess = q_mstate or resolve_symbol_market_session(sym_k, eff_now)
        else:
            q_ts_s = None
            q_src = "yahoo_rth" if is_open else "yahoo_ext"
            eq_sess = resolve_symbol_market_session(sym_k, eff_now)
            q_mstate = eq_sess if (not is_open and eq_sess in ("PRE", "POST")) else None
        # BY DESIGN: During open US RTH, cached pos:t212:* is a slightly older intraday T212 tick, not an RTH close;
        # only publish t212_close_px outside RTH when T212 stays frozen at 16:00 EST close while Yahoo trades pre/post-market.
        c_t212 = t212_cached_px.get(sym_k) if not is_open else None
        cls._apply_resolved_equity_quote(
            pt_map[sym_k],
            _ResolvedEquityQuote(price=px_cur, quote_source=q_src, quote_ts_sec=q_ts_s, market_state=q_mstate),
            eff_now=eff_now,
            rth_close_px=c_t212,
            set_price=False,
            allow_ext_vs_rth=bool(eq_sess in ("PRE", "POST") or q_src == "yahoo_ext_cached"),
        )

    @classmethod
    def _apply_equity_fallback_quote_meta(
        cls,
        sym: str,
        entry: Dict[str, Any],
        cp_map: Any,
        last_series_pt: Optional[Tuple[float, float]],
        eff_now: float,
        *,
        frozen_t212_px: Optional[float] = None,
    ) -> None:
        if entry.get("quote_source"):
            return
        disp_px_eq = safe_pos_float(entry.get("price"), default=0.0) or 0.0
        cp_raw_eq = casefold_get(cp_map, sym) if isinstance(cp_map, dict) else None
        cp_pt_eq = parse_ts_px_row(cp_raw_eq[-1]) if isinstance(cp_raw_eq, list) and cp_raw_eq else None
        q_cands = [
            pt_cand
            for pt_cand in (cp_pt_eq, last_series_pt)
            if pt_cand is not None and pt_cand[0] > 1e11 and pt_cand[1] > 0.0
        ]
        q_pt_eq = max(
            (
                pt_cand
                for pt_cand in q_cands
                if disp_px_eq <= 0.0 or cls._prices_match_quote(disp_px_eq, pt_cand[1])
            ),
            key=lambda pt_cand: pt_cand[0],
            default=None,
        )
        if q_pt_eq is None and disp_px_eq > 0.0 and q_cands:
            matches_frozen_t212 = bool(
                frozen_t212_px is not None
                and cls._prices_match_quote(disp_px_eq, frozen_t212_px)
            )
            if not matches_frozen_t212:
                q_pt_eq = max(
                    (
                        pt_cand
                        for pt_cand in q_cands
                        if -cls._MAX_INFLIGHT_QUOTE_SKEW_SEC <= (eff_now - (pt_cand[0] / 1000.0)) <= 20.0 * 60.0
                        and not _prices_diverged(disp_px_eq, pt_cand[1], threshold=0.05)
                    ),
                    key=lambda pt_cand: pt_cand[0],
                    default=None,
                )
        if q_pt_eq is not None:
            q_ts_s_eq = q_pt_eq[0] / 1000.0
            if -cls._MAX_INFLIGHT_QUOTE_SKEW_SEC <= (eff_now - q_ts_s_eq) <= 14 * 86400.0:
                q_src_fb, q_mstate_fb = cls._classify_yahoo_equity_quote_source(sym, q_ts_s_eq, eff_now)
                cls._apply_resolved_equity_quote(
                    entry,
                    _ResolvedEquityQuote(
                        price=q_pt_eq[1],
                        quote_source=q_src_fb,
                        quote_ts_sec=q_ts_s_eq if entry.get("quote_age_min") is None else None,
                        market_state=q_mstate_fb,
                    ),
                    eff_now=eff_now,
                    set_price=(disp_px_eq <= 0.0),
                    clear_market_state=False,
                    clear_close_meta=False,
                )

    @staticmethod
    def _seed_t212_positions(
        workspace_dir: str,
        pt_map: Dict[str, Any],
        cp_map: Dict[str, Any],
        inst_map: Dict[str, Any],
        cached_bals: Dict[str, Any],
        bcache_path: str,
        bcache_mtime: float,
        eff_now: float,
        _rj: Any,
        allow_network: bool,
    ) -> Tuple[set[str], Dict[str, float], Dict[str, float]]:
        t212_seeded_from_cache: set[str] = set()
        t212_pos_ts: Dict[str, float] = {}
        t212_cached_px: Dict[str, float] = {}
        t212_seed_tickers = [ticker for _, ticker in _iter_t212_state_files(workspace_dir)]
        for bkey, bval in cached_bals.items():
            if isinstance(bkey, str) and bkey.startswith("pos:t212:") and isinstance(bval, dict):
                bticker = str(bval.get("symbol") or bkey.split(":", 2)[-1]).strip().upper()
                b_free = safe_pos_float(
                    bval.get("free") if bval.get("free") is not None else bval.get("free_base"),
                    default=0.0,
                ) or 0.0
                if bticker and bticker not in t212_seed_tickers and (bticker in pt_map or b_free > 0.0):
                    t212_seed_tickers.append(bticker)
        # Seed registered RTH equity bellwethers (e.g. ANT_US_EQ) when their Kraken tokenized xStock sibling (ANTxUSD)
        # is active in pt_map/cp_map even before any Trading212 balance or .state_*.json exists.
        ws_inst_conf = os.path.join(workspace_dir, "instruments.conf") if workspace_dir else ""
        if ws_inst_conf and os.path.isfile(ws_inst_conf):
            active_tok_bases = {
                canonical_base_asset(k)
                for k in (*pt_map.keys(), *(cp_map.keys() if isinstance(cp_map, dict) else ()))
                if resolve_symbol_identity(k).is_tokenized_equity
            }
            if active_tok_bases:
                try:
                    for spec in load_registry(ws_inst_conf).values():
                        if not spec.enabled or not is_equity_symbol(spec.symbol):
                            continue
                        eq_t = str(spec.symbol).strip().upper()
                        if eq_t and eq_t not in t212_seed_tickers and canonical_base_asset(eq_t) in active_tok_bases:
                            t212_seed_tickers.append(eq_t)
                except Exception:
                    pass
        if (
            allow_network
            and t212_seed_tickers
            and not any(t in inst_map for t in t212_seed_tickers)
            and _rj in (_default_read_json_cached, read_json_recovering, read_json_cached)
        ):
            refresh_stale_t212_cached_positions(cached_bals, bcache_path, eff_now)
        for ticker in t212_seed_tickers:
            cached_pos = cached_bals.get(f"pos:t212:{ticker}")
            cached_t212_px = safe_pos_float(cached_pos.get("price") if isinstance(cached_pos, dict) else None, default=None)
            if cached_t212_px is not None:
                cached_t212_px = round(cached_t212_px, 4)
                t212_cached_px[ticker] = cached_t212_px
            pos_ts_val = safe_pos_float(cached_pos.get("ts") if isinstance(cached_pos, dict) else None, default=None)
            cp_raw = cp_map.get(ticker) if isinstance(cp_map, dict) else None
            cp_pt = parse_ts_px_row(cp_raw[-1]) if isinstance(cp_raw, list) and cp_raw else None
            if (
                pos_ts_val is not None
                and cached_t212_px is not None
                and cp_pt is not None
                and cp_pt[0] > 1e11
                and abs(cached_t212_px - round(cp_pt[1], 4)) < 1e-4
            ):
                cp_ts_sec = cp_pt[0] / 1000.0
                if 0.0 < cp_ts_sec < pos_ts_val:
                    pos_ts_val = cp_ts_sec
            if pos_ts_val is not None:
                t212_pos_ts[ticker] = pos_ts_val
            elif not is_live_network_backfill_enabled() and bcache_mtime > 0.0:
                t212_pos_ts[ticker] = bcache_mtime
            t_entry = pt_map.setdefault(ticker, {"price": cached_t212_px, "trend": 0, "growth_coefficient": 0.0})
            cur_t_px = safe_pos_float(t_entry.get("price"), default=0.0) or 0.0
            cp_ts_s_eq = (cp_pt[0] / 1000.0) if (cp_pt is not None and cp_pt[0] > 1e11) else 0.0
            t_rth_open = False
            eq_sess = ""
            if has_equity_suffix(ticker):
                try:
                    t_rth_open = bool(is_symbol_market_open(ticker, eff_now))
                    eq_sess = resolve_symbol_market_session(ticker, eff_now)
                except Exception:
                    t_rth_open = False
            cp_sess = ""
            if has_equity_suffix(ticker) and cp_ts_s_eq > 0.0:
                try:
                    cp_sess = Fleet24hAndMicrostructureEnricher._resolve_equity_quote_session(ticker, cp_ts_s_eq)
                except Exception:
                    cp_sess = ""
            cp_in_active_ext_sess = bool(
                has_equity_suffix(ticker)
                and not t_rth_open
                and eq_sess in ("PRE", "POST")
                and cp_pt is not None
                and cp_pt[1] > 0.0
                and -Fleet24hAndMicrostructureEnricher._MAX_INFLIGHT_QUOTE_SKEW_SEC <= (eff_now - cp_ts_s_eq) <= 20.0 * 60.0
                and cp_sess == eq_sess
            )
            cp_is_fresher_rth = bool(
                has_equity_suffix(ticker)
                and t_rth_open
                and cp_pt is not None
                and cp_pt[1] > 0.0
                and -Fleet24hAndMicrostructureEnricher._MAX_INFLIGHT_QUOTE_SKEW_SEC
                <= (eff_now - cp_ts_s_eq)
                <= 20.0 * 60.0
                and (pos_ts_val is None or cp_ts_s_eq >= pos_ts_val - 1.0)
            )
            if cp_is_fresher_rth and cp_pt is not None:
                Fleet24hAndMicrostructureEnricher._apply_resolved_equity_quote(
                    t_entry,
                    _ResolvedEquityQuote(
                        price=cp_pt[1],
                        quote_source="yahoo_rth",
                        quote_ts_sec=cp_ts_s_eq,
                        market_state=None,
                    ),
                    eff_now=eff_now,
                    set_price=True,
                )
                continue
            cp_is_fresher_ext = bool(
                cp_in_active_ext_sess
                and cp_ts_s_eq > (pos_ts_val or 0.0) + 1.0
            )
            if cp_is_fresher_ext and cp_pt is not None:
                Fleet24hAndMicrostructureEnricher._apply_resolved_equity_quote(
                    t_entry,
                    _ResolvedEquityQuote(price=cp_pt[1], quote_source="yahoo_ext", quote_ts_sec=cp_ts_s_eq, market_state=eq_sess),
                    eff_now=eff_now,
                    rth_close_px=cached_t212_px,
                    set_price=True,
                )
                continue
            cp_is_fresher_ext_close = bool(
                has_equity_suffix(ticker)
                and not t_rth_open
                and not cp_in_active_ext_sess
                and cp_pt is not None
                and cp_pt[1] > 0.0
                and cp_ts_s_eq > (pos_ts_val or 0.0) + 1.0
                and -Fleet24hAndMicrostructureEnricher._MAX_INFLIGHT_QUOTE_SKEW_SEC <= (eff_now - cp_ts_s_eq) <= 14 * 86400.0
                and cp_sess in ("PRE", "POST")
            )
            if cp_is_fresher_ext_close and cp_pt is not None:
                Fleet24hAndMicrostructureEnricher._apply_resolved_equity_quote(
                    t_entry,
                    _ResolvedEquityQuote(price=cp_pt[1], quote_source="yahoo_ext_cached", quote_ts_sec=cp_ts_s_eq, market_state=None),
                    eff_now=eff_now,
                    rth_close_px=cached_t212_px,
                    set_price=True,
                )
                continue
            if cached_t212_px is not None and (
                ticker not in inst_map
                or cur_t_px <= 0.0
                or abs(round(cur_t_px, 4) - cached_t212_px) < 1e-4
                or (
                    cp_pt is not None
                    and abs(round(cur_t_px, 4) - round(cp_pt[1], 4)) < 1e-4
                    and (pos_ts_val or 0.0) > (cp_pt[0] / 1000.0)
                )
            ):
                t_entry["price"] = cached_t212_px
                t212_seeded_from_cache.add(ticker)
            disp_t_px = safe_pos_float(t_entry.get("price"), default=0.0) or 0.0
            if (
                has_equity_suffix(ticker)
                and disp_t_px > 0.0
                and cached_t212_px is not None
                and Fleet24hAndMicrostructureEnricher._prices_match_quote(disp_t_px, cached_t212_px)
            ):
                t_ts_v = t212_pos_ts.get(ticker, 0.0)
                if (
                    not t_rth_open
                    and not cp_in_active_ext_sess
                    and cp_pt is not None
                    and cp_pt[1] > 0.0
                    and abs(cached_t212_px - round(cp_pt[1], 4)) > 1e-4
                    and (pos_ts_val or 0.0) > cp_ts_s_eq > 0.0
                ):
                    cp_close_px = round(cp_pt[1], 4)
                    t212_cached_px[ticker] = cp_close_px
                    Fleet24hAndMicrostructureEnricher._apply_resolved_equity_quote(
                        t_entry,
                        _ResolvedEquityQuote(
                            price=disp_t_px,
                            quote_source="yahoo_ext_cached",
                            quote_ts_sec=t_ts_v if t_ts_v > 0.0 else None,
                            market_state=eq_sess if eq_sess in ("PRE", "POST") else None,
                        ),
                        eff_now=eff_now,
                        rth_close_px=cp_close_px,
                        set_price=False,
                        preserve_existing_source=True,
                        clear_market_state=False,
                        clear_close_meta=False,
                        allow_ext_vs_rth=bool(eq_sess in ("PRE", "POST")),
                    )
                else:
                    Fleet24hAndMicrostructureEnricher._apply_resolved_equity_quote(
                        t_entry,
                        _ResolvedEquityQuote(
                            price=disp_t_px,
                            quote_source="t212_live" if t_rth_open else "t212_rth_close",
                            quote_ts_sec=t_ts_v if t_ts_v > 0.0 else None,
                            market_state=None,
                        ),
                        eff_now=eff_now,
                        set_price=False,
                        preserve_existing_source=True,
                        clear_market_state=False,
                        clear_close_meta=False,
                    )
        return t212_seeded_from_cache, t212_pos_ts, t212_cached_px

    @staticmethod
    def _seed_hyperliquid_spot(
        cachedb_dir: str,
        workspace_dir: str,
        pt_map: Dict[str, Any],
        cached_bals: Dict[str, Any],
        eff_now: float,
        _rj: Any,
        allow_network: bool,
    ) -> None:
        for hl_sym, hl_base, hl_quote in discover_hyperliquid_spot(workspace_dir):
            ensure_fresh_symbol_microstructure(
                cachedb_dir,
                hl_sym,
                now_ts=eff_now,
                max_age_ob_sec=180.0,
                max_age_whale_sec=360.0,
                include_derivatives=True,
                allow_network=allow_network,
            )
            hl_m_seed = load_symbol_microstructure(cachedb_dir, hl_sym, _rj, now_ts=eff_now) if hl_sym not in pt_map else None
            if hl_sym not in pt_map and (
                any(not has_equity_suffix(k) and canonical_base_asset(k) == hl_base for k in pt_map)
                or hl_m_seed
            ):
                cached_hl_pos = cached_bals.get(f"pos:hyperliquid:{hl_sym}")
                hl_px = (
                    safe_pos_float((hl_m_seed or {}).get("ob_mid_price"), default=0.0)
                    or safe_pos_float(cached_hl_pos.get("price") if isinstance(cached_hl_pos, dict) else None, default=0.0)
                    or resolve_symbol_price(hl_sym, pt_map, explicit_quote=hl_quote)
                )
                pt_map[hl_sym] = {"price": hl_px if hl_px > 0 else None, "trend": 0, "growth_coefficient": 0.0}

    @classmethod
    def _enrich_yahoo_equity_chart(
        cls,
        cachedb_dir: str,
        workspace_dir: str,
        sym: str,
        pt_map: Dict[str, Any],
        inst_map: Dict[str, Any],
        raw_matched_series_24h: list,
        raw_s24_last_ts_ms: float,
        matched_series_24h: list,
        m24: Dict[str, Any],
        sym_px_cur: float,
        active_7d_vals: List[float],
        post_rth_px_override: Optional[float],
        post_rth_series_replaced: bool,
        eq_div_thr: float,
        is_eq_sym: bool,
        t212_seeded_from_cache: set[str],
        t212_pos_ts: Dict[str, float],
        t212_cached_px: Dict[str, float],
        eff_now: float,
    ) -> Tuple[list, Dict[str, Any], float, List[float], Optional[float], bool]:
        is_t212_inst = sym in inst_map and is_equity_venue(getattr(inst_map[sym], "provider_name", ""))
        ensure_cacheprice_classes_bound()
        p24_eq_path = (
            str(resolve_cachedb_filepath(os.path.join(cachedb_dir, Cache24PriceManager.disk_filename_for_symbol(sym))))
            if cachedb_dir and is_eq_sym
            else ""
        )
        if is_eq_sym and is_live_network_backfill_enabled():
            with _MEMO_LOCK:
                memo_chart = EQ_YAHOO_CHART_MEMO.get(sym)
        else:
            memo_chart = None
        memo_ttl_s = 240.0
        eq_rth_open = False
        if is_eq_sym:
            try:
                eq_rth_open = bool(is_symbol_market_open(sym, eff_now))
                if not eq_rth_open and memo_chart is not None:
                    memo_ttl_s = 480.0 if resolve_symbol_market_session(sym, eff_now) in ("PRE", "POST") else 1800.0
            except Exception:
                pass
        memo_chart_fresh = bool(memo_chart is not None and 0.0 <= (eff_now - memo_chart[0]) < memo_ttl_s)
        eq_cache_stale = bool(
            is_eq_sym
            and is_live_network_backfill_enabled()
            and (
                memo_chart is not None
                or eq_rth_open
                or raw_s24_last_ts_ms <= 0.0
                or (math.trunc(eff_now * 1000) - raw_s24_last_ts_ms) > 5 * 60 * 1000
                or "chg_24h_pct" not in m24
                or "chg_1h_pct" not in m24
                or m24.get("vp_source") == "TPO"
                or not p24_eq_path
                or not os.path.exists(p24_eq_path)
            )
        )
        if not ((not m24 and (is_t212_inst or (is_eq_sym and is_live_network_backfill_enabled()))) or eq_cache_stale):
            return matched_series_24h, m24, sym_px_cur, active_7d_vals, post_rth_px_override, post_rth_series_replaced
        try:
            pts_5d, _, pts_24h, rth_bar_fresh, chart_tick_fresh, chart_px, raw_last_5d_ts = (
                TelemetryCollectorFactory.get_yahoo_chart_collector().collect(
                    cachedb_dir,
                    sym,
                    workspace_dir=workspace_dir,
                    raw_series_24h=raw_matched_series_24h,
                    now_ts=eff_now,
                    eq_rth_open=eq_rth_open,
                    memo_chart=memo_chart,
                    memo_chart_fresh=memo_chart_fresh,
                    persist=False,
                )
            )
            if pts_5d:
                if chart_px > 0.0 and (
                    sym_px_cur <= 0.0
                    or abs(sym_px_cur - chart_px) < 1e-4
                    or (
                        (not is_t212_inst or (is_live_network_backfill_enabled() and eq_cache_stale))
                        and chart_tick_fresh
                        and not _prices_diverged(sym_px_cur, chart_px, threshold=eq_div_thr)
                        and (
                            sym not in t212_seeded_from_cache
                            or t212_pos_ts.get(sym, 0.0) <= 0.0
                            or (raw_last_5d_ts / 1000.0) > t212_pos_ts.get(sym, 0.0)
                            or abs(sym_px_cur - chart_px) / max(sym_px_cur, chart_px) > 0.005
                        )
                    )
                ):
                    pt_map[sym]["price"] = sym_px_cur = chart_px
                    if is_eq_sym:
                        cls._apply_yahoo_equity_quote_meta(pt_map, t212_cached_px, sym, sym_px_cur, raw_last_5d_ts, eq_rth_open, eff_now)
                pts_24h_to_save = list(pts_24h)
                px_diff_from_chart = bool(
                    pts_24h
                    and sym_px_cur > 0
                    and not _prices_diverged(sym_px_cur, pts_24h[-1][1], threshold=eq_div_thr)
                    and abs(round(sym_px_cur, 4) - round(pts_24h[-1][1], 4)) > 1e-4
                )
                px_diverged_05pct = bool(
                    pts_24h and sym_px_cur > 0 and abs(sym_px_cur - pts_24h[-1][1]) / max(sym_px_cur, pts_24h[-1][1]) > 0.005
                )
                chart_last_pt = parse_ts_px_row(pts_24h[-1]) if pts_24h else None
                chart_tail_age_min = (
                    EquityRthSessionPolicy.resolve_cross_session_tail_age_min(
                        chart_last_pt[0], eff_now, entry=pt_map.get(sym)
                    )
                    if chart_last_pt is not None
                    else None
                )
                chart_tail_cross_session = chart_tail_age_min is not None
                if px_diff_from_chart and rth_bar_fresh and not px_diverged_05pct:
                    pts_24h = list(pts_24h) + [[math.trunc(pts_24h[-1][0] + 1000), round(sym_px_cur, 4)]]
                    pts_24h_to_save = list(pts_24h)
                    post_rth_series_replaced = False
                elif px_diff_from_chart and px_diverged_05pct and len(pts_24h) >= 2 and not chart_tail_cross_session:
                    post_rth_series_replaced = True
                    pts_24h = override_series_tail_close(pts_24h, round(sym_px_cur, 4))
                else:
                    post_rth_series_replaced = False
                if post_rth_series_replaced or (px_diff_from_chart and px_diverged_05pct) or (eq_cache_stale and len(pts_24h) >= 5):
                    for k_ov in (*_SHORT_SLOPE_OVERRIDE_KEYS, *SHORT_KINEMATIC_METRIC_KEYS):
                        pt_map[sym].pop(k_ov, None)
                pts_24h_for_m24 = pts_24h
                if (
                    px_diff_from_chart
                    and (not rth_bar_fresh or chart_tail_cross_session)
                    and (not px_diverged_05pct or chart_tail_cross_session)
                    and len(pts_24h) >= 2
                ):
                    pts_24h_for_m24 = override_series_tail_close(pts_24h, round(sym_px_cur, 4))
                if m24_new := _call_compute_24h(pts_24h_for_m24, is_equity=True, series_7d_ts_px=pts_5d, now_ts=eff_now):
                    m24 = m24_new
                    if not rth_bar_fresh and px_diff_from_chart:
                        restore_rth_metric_anchors(
                            m24,
                            vp_src=compute_volume_profile_metrics(pts_24h_to_save),
                            vwap_src=compute_session_vwap_metrics(pts_24h_to_save, is_equity=True, cur_px=sym_px_cur, now_ts=eff_now),
                            atr_src=compute_atr_multi_horizon(
                                pts_24h_to_save, series_7d_ts_px=pts_5d, is_equity=True
                            ),
                            live_px=sym_px_cur,
                        )
                    matched_series_24h = pts_24h
                    post_rth_px_override = None
                    if not rth_bar_fresh or px_diverged_05pct:
                        for k_stale in STALE_SHORT_24H_KEYS:
                            m24.pop(k_stale, None)
                        if chart_tail_cross_session:
                            prune_closed_equity_stale_metrics(m24, pt_map[sym], quote_age_min=chart_tail_age_min)
                        if px_diff_from_chart:
                            post_rth_px_override = round(sym_px_cur, 4)
                            if "chg_24h_pct" in m24 and pts_24h[0][1] > 0:
                                m24["chg_24h_pct"] = pct_delta(post_rth_px_override, pts_24h[0][1])
                vals_5d = [pt[1] for pt in pts_5d]
                if post_rth_px_override is not None:
                    vals_5d.append(post_rth_px_override)
                elif rth_bar_fresh and px_diff_from_chart:
                    vals_5d.append(round(sym_px_cur, 4))
                if len(vals_5d) >= 2:
                    for k_7d_opt in OPTIONAL_7D_SWING_METRIC_KEYS:
                        pt_map[sym].pop(k_7d_opt, None)
                    pt_map[sym].update(compute_7d_range_metrics(vals_5d, decimals=4))
                    pt_map[sym].pop("is_partial_7d", None)
                    pt_map[sym].pop("span_7d_hours", None)
                    active_7d_vals = list(vals_5d)
        except Exception:
            pass
        return matched_series_24h, m24, sym_px_cur, active_7d_vals, post_rth_px_override, post_rth_series_replaced

    @classmethod
    def _enrich_primary_symbol_series(
        cls,
        cachedb_dir: str,
        workspace_dir: str,
        sym: str,
        pt_map: Dict[str, Any],
        cp_map: Dict[str, Any],
        inst_map: Dict[str, Any],
        btc_series_24h: list,
        btc_vals_7d: list,
        t212_seeded_from_cache: set[str],
        t212_pos_ts: Dict[str, float],
        t212_cached_px: Dict[str, float],
        eff_now: float,
        allow_network: bool,
        price_path_bars: Optional[Dict[str, List[List[Any]]]] = None,
    ) -> Tuple[list, Optional[Tuple[float, float]], List[float], bool]:
        session_policy = resolve_asset_session_policy(sym)
        is_eq_sym = has_equity_suffix(sym) or session_policy.is_equity
        eq_div_thr = 0.35 if is_eq_sym else session_policy.price_divergence_threshold
        sym_px_cur = safe_float(pt_map[sym].get("price"), 0.0)
        if sym == "BTCUSDC" and btc_series_24h:
            matched_series_24h, arch_vals_7d = list(btc_series_24h), list(btc_vals_7d)
        else:
            matched_series_24h, arch_vals_7d = load_symbol_price_series(cachedb_dir, sym, current_price_items=cp_map)
        raw_matched_series_24h = list(matched_series_24h)
        raw_s24_last_pt = parse_ts_px_row(matched_series_24h[-1]) if matched_series_24h else None
        raw_s24_last_ts_ms = raw_s24_last_pt[0] if raw_s24_last_pt is not None else 0.0
        if sym_px_cur > 0 and matched_series_24h:
            last_24_pt = parse_ts_px_row(matched_series_24h[-1])
            last_24_px = last_24_pt[1] if last_24_pt is not None else safe_float(matched_series_24h[-1][1], 0.0)
            eff_t212_ts = t212_pos_ts.get(sym, 0.0)
            if (
                sym in t212_seeded_from_cache
                and last_24_pt is not None
                and last_24_px > 0.0
                and last_24_pt[0] > 1e11
                and (math.trunc(eff_now * 1000) - last_24_pt[0]) <= 20 * 60 * 1000
                and not _prices_diverged(sym_px_cur, last_24_px, threshold=eq_div_thr)
                and (
                    eff_t212_ts <= 0.0
                    or (last_24_pt[0] / 1000.0) > eff_t212_ts
                    or abs(sym_px_cur - last_24_px) / max(sym_px_cur, last_24_px) > 0.005
                )
            ):
                pt_map[sym]["price"] = sym_px_cur = round(last_24_px, 4)
                if is_eq_sym:
                    try:
                        eq_open_now = bool(is_symbol_market_open(sym, eff_now))
                    except Exception:
                        eq_open_now = False
                    cls._apply_yahoo_equity_quote_meta(pt_map, t212_cached_px, sym, sym_px_cur, last_24_pt[0], eq_open_now, eff_now)
            if _prices_diverged(sym_px_cur, last_24_px, threshold=eq_div_thr):
                matched_series_24h = []
            elif last_24_px > 0 and abs(sym_px_cur - last_24_px) > 1e-9:
                now_ms_24 = math.trunc(eff_now * 1000)
                if not is_eq_sym or (
                    last_24_pt is not None
                    and (now_ms_24 - last_24_pt[0]) <= 20 * 60 * 1000
                    and abs(sym_px_cur - last_24_px) / max(sym_px_cur, last_24_px) <= 0.005
                ):
                    t212_ms = math.trunc(eff_t212_ts * 1000)
                    eq_pt_ts_ms = (
                        t212_ms
                        if is_eq_sym
                        and sym in t212_seeded_from_cache
                        and eff_t212_ts > 0.0
                        and last_24_pt is not None
                        and t212_ms > last_24_pt[0]
                        else now_ms_24
                    )
                    if is_eq_sym and last_24_pt is not None and (eq_pt_ts_ms - last_24_pt[0]) > 300 * 1000:
                        eq_pt_ts_ms = math.trunc(last_24_pt[0] + 1000)
                    matched_series_24h = list(matched_series_24h) + [[eq_pt_ts_ms, sym_px_cur]]
        if sym_px_cur > 0 and arch_vals_7d:
            if _prices_diverged(sym_px_cur, safe_float(arch_vals_7d[-1], 0.0), threshold=eq_div_thr):
                arch_vals_7d = []
            elif abs(sym_px_cur - safe_float(arch_vals_7d[-1], 0.0)) > 1e-9:
                arch_vals_7d = list(arch_vals_7d) + [sym_px_cur]
        if safe_float(pt_map[sym].get("price"), 0.0) <= 0.0:
            if matched_series_24h:
                pt_map[sym]["price"] = matched_series_24h[-1][1]
            elif arch_vals_7d:
                pt_map[sym]["price"] = arch_vals_7d[-1]
        s24_p0 = parse_ts_px_row(matched_series_24h[0]) if len(matched_series_24h) >= 2 else None
        s24_p1 = parse_ts_px_row(matched_series_24h[-1]) if len(matched_series_24h) >= 2 else None
        span_24h_ms = max(0.0, s24_p1[0] - s24_p0[0]) if (s24_p0 and s24_p1) else 0.0
        if arch_vals_7d:
            with _MEMO_LOCK:
                bars_4h_sym = LAST_7D_4H_BARS_BY_SYM.get(sym.upper())
        else:
            bars_4h_sym = None
        m24: Dict[str, Any] = (
            _call_compute_24h(matched_series_24h, is_equity=is_eq_sym, series_7d_ts_px=bars_4h_sym, now_ts=eff_now)
            if matched_series_24h
            else {}
        )
        matched_series_24h, m24, post_rth_px_override, post_rth_series_replaced = session_policy.evaluate_post_rth_override(
            matched_series_24h,
            m24,
            sym_px_cur,
            eff_now,
            entry=pt_map[sym],
        )
        arch_span_7d_ms = LAST_7D_SPAN_MS_BY_SYM.get(sym.upper(), 0.0)
        active_7d_vals: List[float] = []
        if arch_vals_7d and len(arch_vals_7d) >= 2 and (
            is_eq_sym
            or "chg_7d_pct" not in pt_map[sym]
            or arch_span_7d_ms >= 5 * 86400 * 1000
            or (
                pt_map[sym].get("_partial_7d_span_ms") is not None
                and arch_span_7d_ms > safe_float(pt_map[sym].get("_partial_7d_span_ms"), 0.0)
            )
        ):
            for k_7d_opt in OPTIONAL_7D_SWING_METRIC_KEYS:
                pt_map[sym].pop(k_7d_opt, None)
            pt_map[sym].update(compute_7d_range_metrics(arch_vals_7d, decimals=4 if is_eq_sym else None))
            active_7d_vals = list(arch_vals_7d)
            min_full_7d_ms = (48 * 3600 * 1000) if is_eq_sym else (5 * 86400 * 1000)
            if 0.0 <= arch_span_7d_ms < min_full_7d_ms:
                pt_map[sym]["_partial_7d_span_ms"] = arch_span_7d_ms
                eq_has_24h_ctx = (not is_eq_sym) or ("chg_24h_pct" in m24) or (span_24h_ms >= 18 * 3600 * 1000)
                if arch_span_7d_ms > 0.0 and eq_has_24h_ctx:
                    pt_map[sym]["is_partial_7d"] = True
                    pt_map[sym]["span_7d_hours"] = round(arch_span_7d_ms / 3600000.0, 1)
                else:
                    pt_map[sym].pop("is_partial_7d", None)
                    pt_map[sym].pop("span_7d_hours", None)
            else:
                pt_map[sym].pop("_partial_7d_span_ms", None)
                pt_map[sym].pop("is_partial_7d", None)
                pt_map[sym].pop("span_7d_hours", None)
        ohlc_fn = resolve_fallback_ohlc_fn(sym, inst_map) if allow_network else None
        s24_is_live_clock = (
            raw_s24_last_ts_ms <= 0.0
            or abs(eff_now * 1000.0 - raw_s24_last_ts_ms) <= 30 * 60 * 1000.0
            or sym in (inst_map or {})
        )
        if allow_network and callable(ohlc_fn) and s24_is_live_clock:
            if not m24 or (0.0 < span_24h_ms < 18 * 3600 * 1000):
                try:
                    pts_24h = load_stitched_24h_ohlc_points(ohlc_fn, sym, eff_now - 86400.0)
                    if not m24:
                        if m24 := _call_compute_24h(pts_24h, is_equity=is_eq_sym, series_7d_ts_px=bars_4h_sym, now_ts=eff_now):
                            matched_series_24h = pts_24h
                    elif len(pts_24h) >= 8 and (pts_24h[-1][0] - pts_24h[0][0]) >= 18 * 3600 * 1000 and s24_p0 is not None:
                        older_ohlc = [pt for pt in pts_24h if pt[0] < s24_p0[0]]
                        if older_ohlc:
                            matched_series_24h = older_ohlc + list(matched_series_24h)
                            if m24_full := _call_compute_24h(matched_series_24h, is_equity=is_eq_sym, series_7d_ts_px=bars_4h_sym, now_ts=eff_now):
                                m24 = m24_full
                except Exception:
                    pass
            if (
                "chg_7d_pct" not in pt_map[sym]
                or (0.0 < span_24h_ms < 18 * 3600 * 1000)
                or (0.0 < arch_span_7d_ms < 5 * 86400 * 1000)
                or pt_map[sym].get("_partial_7d_span_ms") is not None
            ):
                try:
                    vals_7d = load_stitched_7d_ohlc_closes(ohlc_fn, sym, eff_now, m24, sym_px_cur)
                    if len(vals_7d) >= 2 and ("chg_7d_pct" not in pt_map[sym] or len(vals_7d) >= 24):
                        for k_7d_opt in OPTIONAL_7D_SWING_METRIC_KEYS:
                            pt_map[sym].pop(k_7d_opt, None)
                        pt_map[sym].update(compute_7d_range_metrics(vals_7d))
                        pt_map[sym].pop("_partial_7d_span_ms", None)
                        pt_map[sym].pop("is_partial_7d", None)
                        pt_map[sym].pop("span_7d_hours", None)
                        active_7d_vals = list(vals_7d)
                except Exception:
                    pass
        s24_start_ms = (
            safe_pos_float(matched_series_24h[0][0], default=None)
            if matched_series_24h and isinstance(matched_series_24h[0], (list, tuple)) and len(matched_series_24h[0]) >= 1
            else None
        )
        ohlc_24h_vp = upgrade_tpo_vp_from_ohlc(
            sym,
            m24,
            sym_px_cur,
            eff_now,
            s24_is_live_clock=s24_is_live_clock,
            ohlc_fn=ohlc_fn,
            inst_by_sym=inst_map,
            cache_dir=cachedb_dir,
            allow_network=allow_network,
            series_24h_start_ms=s24_start_ms,
            series_24h=matched_series_24h,
        )
        pt_map[sym].pop("_partial_7d_span_ms", None)
        if allow_network:
            matched_series_24h, m24, sym_px_cur, active_7d_vals, post_rth_px_override, post_rth_series_replaced = cls._enrich_yahoo_equity_chart(
                cachedb_dir,
                workspace_dir,
                sym,
                pt_map,
                inst_map,
                raw_matched_series_24h,
                raw_s24_last_ts_ms,
                matched_series_24h,
                m24,
                sym_px_cur,
                active_7d_vals,
                post_rth_px_override,
                post_rth_series_replaced,
                eq_div_thr,
                is_eq_sym,
                t212_seeded_from_cache,
                t212_pos_ts,
                t212_cached_px,
                eff_now,
            )
        if is_eq_sym and not pt_map[sym].get("quote_source"):
            cls._apply_equity_fallback_quote_meta(
                sym,
                pt_map[sym],
                cp_map,
                raw_s24_last_pt if post_rth_px_override is None else None,
                eff_now,
                frozen_t212_px=t212_cached_px.get(sym),
            )
        if m24:
            if is_eq_sym and not any(k in m24 for k in ("chg_1m_pct", "chg_3m_pct", "chg_5m_pct")):
                for k_stale_15m in ("recent_tape_15m", "low_15m", "high_15m", "pos_15m_pct", "span_15m_pct"):
                    m24.pop(k_stale_15m, None)
            apply_24h_series_enrichment(sym, pt_map[sym], m24, matched_series_24h, btc_series_24h)
            session_policy.prune_stale_short_metrics(
                pt_map[sym],
                m24,
                matched_series_24h,
                eff_now,
                post_rth_series_replaced=post_rth_series_replaced,
                include_kinematics=True,
            )
            if post_rth_px_override is not None:
                recalculate_live_price_geometry(pt_map[sym], post_rth_px_override)
        if price_path_bars is not None:
            if stitched_path := _stitch_symbol_price_path_bars(bars_4h_sym, ohlc_24h_vp, matched_series_24h):
                price_path_bars[sym] = stitched_path
        return matched_series_24h, raw_s24_last_pt, active_7d_vals, is_eq_sym

    @staticmethod
    def _reconcile_primary_symbol_microstructure(
        cachedb_dir: str,
        sym: str,
        pt_map: Dict[str, Any],
        m_map: Dict[str, Any],
        cp_map: Dict[str, Any],
        inst_map: Dict[str, Any],
        matched_series_24h: list,
        raw_s24_last_pt: Optional[Tuple[float, float]],
        active_7d_vals: List[float],
        is_eq_sym: bool,
        eff_now: float,
        _rj: Any,
        allow_network: bool,
    ) -> None:
        is_usd_sym = "USD" in compatible_quote_suffixes(sym)
        if is_eq_sym or is_usd_sym:
            ensure_fresh_symbol_microstructure(
                cachedb_dir,
                sym,
                now_ts=eff_now,
                max_age_ob_sec=180.0,
                max_age_whale_sec=360.0,
                include_derivatives=True,
                allow_network=allow_network,
            )
        if not (m_info := load_symbol_microstructure(cachedb_dir, sym, _rj, now_ts=eff_now)):
            return
        sym_px_m = safe_float((pt_map.get(sym) or {}).get("price"), 0.0)
        ob_ts_m = safe_pos_float(m_info.pop("_ob_ts", None), default=0.0) or 0.0
        src_cand_u = str(m_info.get("_source_cand") or sym).strip().upper()
        is_exact_ob_sym = clean_symbol_key(src_cand_u) == clean_symbol_key(sym)
        cross_venue_collision = (not is_exact_ob_sym) and (src_cand_u in inst_map) and (sym in inst_map)
        cp_raw_sym = casefold_get(cp_map, sym)
        cp_last_pt = parse_ts_px_row(cp_raw_sym[-1]) if isinstance(cp_raw_sym, list) and cp_raw_sym else None
        eff_last_series_pt = (
            cp_last_pt
            if (cp_last_pt is not None and (raw_s24_last_pt is None or cp_last_pt[0] >= raw_s24_last_pt[0]))
            else raw_s24_last_pt
        )
        can_rescale_fiat = bool(
            is_exact_ob_sym
            and (
                bool(matched_series_24h)
                or any(
                    pk != sym
                    and has_equity_suffix(pk) == is_eq_sym
                    and canonical_base_asset(pk) == canonical_base_asset(sym)
                    and (p_sib := safe_pos_float((pv if isinstance(pv, dict) else {}).get("price"), default=None)) is not None
                    and sym_px_m > 0.0
                    and abs(sym_px_m - p_sib) / max(sym_px_m, p_sib) <= 0.01
                    for pk, pv in pt_map.items()
                )
            )
        )
        if isinstance(pt_map.get(sym), dict) or not is_usd_sym or is_eq_sym:
            new_px, adopted_ob_px, action = reconcile_spot_and_orderbook_microstructure(
                sym,
                sym_px_m,
                m_info,
                is_usd_sym=is_usd_sym,
                is_eq_sym=is_eq_sym,
                is_exact_ob_sym=is_exact_ob_sym,
                ob_ts_sec=ob_ts_m,
                now_ts=eff_now,
                last_series_pt=eff_last_series_pt,
                has_live_cp_point=cp_last_pt is not None,
                allow_sibling_live_mid=True,
                cross_venue_collision=cross_venue_collision,
                can_rescale_fiat_usd_walls=can_rescale_fiat,
            )
            if action == "adopted_ob_mid" and adopted_ob_px is not None and isinstance(pt_map.get(sym), dict):
                pt_map[sym]["price"] = adopted_ob_px
                if (
                    active_7d_vals
                    and len(active_7d_vals) >= 2
                    and safe_float(active_7d_vals[0], 0.0) > 0.0
                    and not _prices_diverged(adopted_ob_px, safe_float(active_7d_vals[-1], 0.0))
                ):
                    pt_map[sym]["chg_7d_pct"] = pct_delta(adopted_ob_px, safe_float(active_7d_vals[0], 0.0))
                recalculate_live_price_geometry(pt_map[sym], adopted_ob_px, now_ts=eff_now)
                if matched_series_24h and not is_eq_sym:
                    ob_ts_ms_kin = math.trunc((ob_ts_m if ob_ts_m > 0.0 else eff_now) * 1000.0)
                    last_kin_pt = parse_ts_px_row(matched_series_24h[-1])
                    kin_ser = (
                        list(matched_series_24h) + [[ob_ts_ms_kin, adopted_ob_px]]
                        if (last_kin_pt is None or ob_ts_ms_kin > last_kin_pt[0])
                        else override_series_tail_close(matched_series_24h, adopted_ob_px)
                    )
                    if refreshed_kin := compute_series_kinematics(kin_ser):
                        pt_map[sym].update(refreshed_kin)
            elif action == "rescaled_fiat_walls" and isinstance(pt_map.get(sym), dict):
                pt_map[sym]["price"] = new_px
        enrich_microstructure_cvd(m_info, pt_map.get(sym), now_ts=eff_now)
        m_info.update(compute_liquidation_clusters(pt_map.get(sym), m_info, symbol=sym))
        if m_info.get("spread_bps") is not None and isinstance(pt_map.get(sym), dict):
            pt_map[sym]["spread_bps"] = m_info["spread_bps"]
        m_map[sym] = m_info

    @staticmethod
    def _enrich_reference_microstructure_symbols(
        cachedb_dir: str,
        pt_map: Dict[str, Any],
        m_map: Dict[str, Any],
        cp_map: Dict[str, Any],
        inst_map: Dict[str, Any],
        btc_series_24h: list,
        eff_now: float,
        _rj: Any,
        allow_network: bool,
        price_path_bars: Optional[Dict[str, List[List[Any]]]] = None,
    ) -> None:
        for msym in discover_reference_microstructure_symbols(cachedb_dir, m_map, _rj):
            if allow_network and "USD" in compatible_quote_suffixes(msym) and _rj in (_default_read_json_cached, read_json_recovering, read_json_cached):
                ensure_fresh_symbol_microstructure(
                    cachedb_dir,
                    msym,
                    now_ts=eff_now,
                    max_age_ob_sec=180.0,
                    max_age_whale_sec=360.0,
                    include_derivatives=True,
                    allow_network=allow_network,
                )
            if not (m_info_ref := load_symbol_microstructure(cachedb_dir, msym, _rj, now_ts=eff_now)):
                continue
            ob_ref_ts = safe_pos_float(m_info_ref.pop("_ob_ts", None), default=0.0) or 0.0
            msym_quotes = compatible_quote_suffixes(msym)
            msym_ident = resolve_symbol_identity(msym)
            p_ref = first_variant_dict(
                pt_map,
                list(msym_ident.candidate_cache_symbols(include_base="USD" in msym_quotes, quotes=msym_quotes)),
            )
            if p_ref is not None and msym not in pt_map:
                ob_mid_sib = safe_pos_float(m_info_ref.get("ob_mid_price"), default=None)
                p_ref_px = safe_pos_float(p_ref.get("price"), default=0.0) or 0.0
                ob_sib_rescaled = False
                sib_live_px: Optional[float] = None
                if is_fiat_usd_pair(msym) and ob_mid_sib is not None:
                    sib_live_px = extract_current_price_item(casefold_get(cp_map, msym))
                    if (not sib_live_px or sib_live_px <= 0.0) and cachedb_dir:
                        sib_live_px = resolve_live_24trend_current_price(cachedb_dir, msym, _rj)
                        if not sib_live_px or sib_live_px <= 0.0:
                            if ob_ref_ts <= 0.0:
                                msym_disk = msym_ident.storage_key or msym.upper()
                                ob_ref_d = _rj(os.path.join(cachedb_dir, f"{CACHE_ORDERBOOK_DEPTH_PREFIX}{msym_disk}.json"))
                                if not isinstance(ob_ref_d, dict):
                                    ob_ref_d = _rj(os.path.join(cachedb_dir, "telemetry", f"{CACHE_ORDERBOOK_DEPTH_PREFIX}{msym_disk}.json"))
                                ob_ref_ts = (
                                    normalize_epoch_sec(
                                        (ob_ref_d if isinstance(ob_ref_d, dict) else {}).get("ts"),
                                        default=0.0,
                                    )
                                    or 0.0
                                )
                            if ob_ref_ts > 0.0 and (eff_now - ob_ref_ts) > 120.0:
                                sib_live_px = p_ref_px if p_ref_px > 0.0 else None
                    if should_rescale_usd_sibling_walls(msym, sib_live_px, ob_mid_sib, p_ref_px, ob_ts=ob_ref_ts, now_ts=eff_now):
                        ob_mid_sib = rescale_orderbook_walls_to_price(m_info_ref, sib_live_px, ob_mid_sib)
                        ob_sib_rescaled = True
                ob_ref_fresh = ob_sib_rescaled or p_ref_px <= 0.0 or (ob_ref_ts > 0.0 and -5.0 <= (eff_now - ob_ref_ts) <= 60.0)
                if ob_mid_sib is not None and not _prices_diverged(ob_mid_sib, safe_float(p_ref.get("price"), 0.0)):
                    p_sib = dict(p_ref)
                    if ob_ref_fresh:
                        p_sib["price"] = ob_mid_sib
                        recalculate_live_price_geometry(p_sib, ob_mid_sib, now_ts=eff_now)
                    elif sib_live_px and sib_live_px > 0.0 and not _prices_diverged(sib_live_px, safe_float(p_ref.get("price"), 0.0)):
                        p_sib["price"] = sib_live_px
                        recalculate_live_price_geometry(p_sib, sib_live_px, now_ts=eff_now)
                    if m_info_ref.get("spread_bps") is not None:
                        p_sib["spread_bps"] = m_info_ref["spread_bps"]
                    pt_map[msym] = p_sib
                    p_ref = p_sib
            elif p_ref is None:
                ref_px = safe_pos_float(m_info_ref.get("ob_mid_price"), default=None)
                ser_24h, vals_7d = load_symbol_price_series(cachedb_dir, msym, current_price_items=cp_map)
                if not ser_24h and allow_network and is_fiat_usd_pair(msym) and is_live_network_backfill_enabled():
                    try:
                        krk_ohlc_fn = resolve_fallback_ohlc_fn(msym, inst_map)
                        if callable(krk_ohlc_fn):
                            ser_24h = load_stitched_24h_ohlc_points(krk_ohlc_fn, msym, eff_now - 86400.0)
                            last_ser_px = safe_pos_float(ser_24h[-1][1], default=None) if ser_24h else None
                            if (
                                ref_px is not None
                                and last_ser_px is not None
                                and abs(ref_px - last_ser_px) > 1e-9
                                and not _prices_diverged(ref_px, last_ser_px)
                            ):
                                ser_24h.append([math.trunc(eff_now * 1000), ref_px])
                            if len(vals_7d) < 2:
                                vals_7d = load_stitched_7d_ohlc_closes(krk_ohlc_fn, msym, eff_now, None, ref_px or 0.0)
                    except Exception:
                        pass
                if ref_px is None and ser_24h:
                    ref_px = safe_pos_float(ser_24h[-1][1], default=None)
                if ref_px is not None:
                    is_eq_ref = has_equity_suffix(msym)
                    p_ref = {"price": ref_px, "trend": 0, "growth_coefficient": 0.0}
                    if m_info_ref.get("spread_bps") is not None:
                        p_ref["spread_bps"] = m_info_ref["spread_bps"]
                    if is_eq_ref:
                        ser_ref_last_pt = parse_ts_px_row(ser_24h[-1]) if ser_24h else None
                        Fleet24hAndMicrostructureEnricher._apply_equity_fallback_quote_meta(
                            msym, p_ref, cp_map, ser_ref_last_pt, eff_now
                        )
                    if ser_24h and (m24_ref := _call_compute_24h(ser_24h, is_equity=is_eq_ref, now_ts=eff_now)):
                        apply_24h_series_enrichment(msym, p_ref, m24_ref, ser_24h, btc_series_24h)
                        if is_eq_ref:
                            resolve_asset_session_policy(msym).prune_stale_short_metrics(
                                p_ref, m24_ref, ser_24h, eff_now, include_kinematics=True
                            )
                    if vals_7d and len(vals_7d) >= 2:
                        if not _prices_diverged(ref_px, safe_float(vals_7d[-1], 0.0)) and abs(ref_px - safe_float(vals_7d[-1], 0.0)) > 1e-9:
                            vals_7d = list(vals_7d) + [ref_px]
                        p_ref.update(compute_7d_range_metrics(vals_7d, decimals=4 if is_eq_ref else None))
                    pt_map[msym] = p_ref
                    if price_path_bars is not None and msym not in price_path_bars:
                        if vals_7d:
                            with _MEMO_LOCK:
                                ref_4h = LAST_7D_4H_BARS_BY_SYM.get(msym.upper())
                        else:
                            ref_4h = None
                        if stitched_ref := _stitch_symbol_price_path_bars(ref_4h, None, ser_24h):
                            price_path_bars[msym] = stitched_ref
            enrich_microstructure_cvd(m_info_ref, p_ref, now_ts=eff_now)
            m_info_ref.update(compute_liquidation_clusters(p_ref, m_info_ref, symbol=msym))
            m_map[msym] = m_info_ref

    def collect(
        self,
        cachedb_dir: str,
        symbol: str = "BTCUSDC",
        *,
        workspace_dir: str = "",
        prices_and_trends: Optional[Dict[str, Any]] = None,
        microstructure: Optional[Dict[str, Any]] = None,
        cur_p_items: Optional[Dict[str, Any]] = None,
        inst_by_sym: Optional[Dict[str, Any]] = None,
        now_ts: Optional[float] = None,
        read_json_fn: Any = None,
        allow_network: bool = True,
        persist: bool = True,
        price_path_bars: Optional[Dict[str, List[List[Any]]]] = None,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        pt_map, m_map, cp_map, inst_map = coerce_dict_maps(
            prices_and_trends, microstructure, cur_p_items, inst_by_sym
        )
        coalesce_symbol_case_variants(pt_map, in_place=True)
        coalesce_symbol_case_variants(m_map, in_place=True)
        eff_now, _rj = _resolve_now_and_read_json(now_ts, read_json_fn)
        btc_series_24h, btc_vals_7d = load_symbol_price_series(
            cachedb_dir, symbol or "BTCUSDC", current_price_items=cp_map, include_7d=True
        )
        bcache_path, cached_bals, bcache_mtime = load_venue_balances_state(cachedb_dir, _rj)
        t212_seeded_from_cache, t212_pos_ts, t212_cached_px = self._seed_t212_positions(
            workspace_dir, pt_map, cp_map, inst_map, cached_bals, bcache_path, bcache_mtime, eff_now, _rj, allow_network
        )
        self._seed_hyperliquid_spot(cachedb_dir, workspace_dir, pt_map, cached_bals, eff_now, _rj, allow_network)
        for sym in list(pt_map.keys()):
            matched_series_24h, raw_s24_last_pt, active_7d_vals, is_eq_sym = self._enrich_primary_symbol_series(
                cachedb_dir,
                workspace_dir,
                sym,
                pt_map,
                cp_map,
                inst_map,
                btc_series_24h,
                btc_vals_7d,
                t212_seeded_from_cache,
                t212_pos_ts,
                t212_cached_px,
                eff_now,
                allow_network,
                price_path_bars=price_path_bars,
            )
            self._reconcile_primary_symbol_microstructure(
                cachedb_dir,
                sym,
                pt_map,
                m_map,
                cp_map,
                inst_map,
                matched_series_24h,
                raw_s24_last_pt,
                active_7d_vals,
                is_eq_sym,
                eff_now,
                _rj,
                allow_network,
            )
        self._enrich_reference_microstructure_symbols(
            cachedb_dir,
            pt_map,
            m_map,
            cp_map,
            inst_map,
            btc_series_24h,
            eff_now,
            _rj,
            allow_network,
            price_path_bars=price_path_bars,
        )
        coalesce_symbol_case_variants(pt_map, in_place=True)
        coalesce_symbol_case_variants(m_map, in_place=True)
        return pt_map, m_map


for _micro_collector_cls in (
    ("price_series_loader", CompositeSymbolPriceSeriesLoader),
    ("equity_yahoo_5d_chart", EquityYahoo5dChartCollector),
    (SymbolMicrostructureSnapshotCollector.COLLECTOR_ID, SymbolMicrostructureSnapshotCollector),
    (Fleet24hAndMicrostructureEnricher.COLLECTOR_ID, Fleet24hAndMicrostructureEnricher),
):
    TelemetryCollectorFactory.register(_micro_collector_cls[0], _micro_collector_cls[1])


def enrich_24h_and_microstructure(
    cache_dir: str,
    workspace_dir: str,
    prices_and_trends: Dict[str, Any],
    microstructure: Dict[str, Any],
    cur_p_items: Dict[str, Any],
    inst_by_sym: Dict[str, Any],
    now_ts: float,
    read_json_fn: Any = None,
    *,
    allow_network: bool = True,
    persist: bool = True,
    price_path_bars: Optional[Dict[str, List[List[Any]]]] = None,
) -> None:
    """Enrich prices_and_trends with 24h/7d metrics, fallback OHLC/Yahoo chart series, and microstructure."""
    TelemetryCollectorFactory.get_fleet_enricher(start_sync=allow_network).collect(
        cache_dir,
        "BTCUSDC",
        workspace_dir=workspace_dir,
        prices_and_trends=prices_and_trends,
        microstructure=microstructure,
        cur_p_items=cur_p_items,
        inst_by_sym=inst_by_sym,
        now_ts=now_ts,
        read_json_fn=read_json_fn,
        allow_network=allow_network,
        persist=persist,
        price_path_bars=price_path_bars,
    )


def update_microstructure_cycle_deltas(
    cache_dir: Optional[str],
    microstructure: Dict[str, Any],
    *,
    now_ts: Optional[float] = None,
    persist: bool = True,
    history: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load cycle history via SSOT store, evaluate rolling ``cycle_delta`` metrics in-memory, and optionally persist."""
    if not isinstance(microstructure, dict) or not microstructure:
        return history if isinstance(history, dict) else {}
    if isinstance(history, dict):
        mhist = history
    elif cache_dir:
        mhist = load_microstructure_cycle_history(cache_dir)
    else:
        return {}
    _, mhist, mhist_dirty = evaluate_microstructure_cycle_deltas(microstructure, mhist, now_ts=now_ts)
    if persist and mhist_dirty and cache_dir:
        save_microstructure_cycle_history(cache_dir, mhist)
    return mhist


__all__ = [
    "CompositeSymbolPriceSeriesLoader",
    "EQ_YAHOO_CHART_MEMO",
    "EquityYahoo5dChartCollector",
    "Fleet24hAndMicrostructureEnricher",
    "MicrostructureCacheCollectorBase",
    "PriceSeriesCacheCollectorBase",
    "SymbolMicrostructureSnapshotCollector",
    "_iter_t212_state_files",
    "discover_reference_microstructure_symbols",
    "enrich_24h_and_microstructure",
    "ensure_cacheprice_classes_bound",
    "ensure_fresh_symbol_microstructure",
    "load_fleet_microstructure_snapshots",
    "load_stitched_24h_ohlc_points",
    "load_stitched_7d_ohlc_closes",
    "load_symbol_microstructure",
    "load_symbol_price_series",
    "refresh_stale_t212_cached_positions",
    "resolve_cached_btc_24h_change_pct",
    "resolve_fallback_ohlc_fn",
    "resolve_live_24trend_current_price",
    "update_microstructure_cycle_deltas",
    "upgrade_tpo_vp_from_ohlc",
]
