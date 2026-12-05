"""Stateless microstructure, CVD, liquidation cluster, cross-venue arbitrage, cycle delta, and sibling sync evaluators."""
from __future__ import annotations

import logging
from abc import ABC
from typing import Any, Callable, Dict, List, Optional, Tuple

from botcore import (
    TimedQuote,
    clean_scale,
    coerce_dict_maps,
    first_epoch_sec,
    normalize_epoch_sec,
    normalize_timestamp_ms,
    quote_spread_bps,
    resolve_aligned_quote_pair,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
    _parse_bool_flag,
    _prices_diverged,
)
from cachepaths import (
    cache_symbol_variants,
    canonical_base_asset,
    compatible_quote_suffixes,
    filter_asset_class_variants,
    has_equity_suffix,
    is_fiat_usd_pair,
    is_usd_compatible_pair,
    is_usdc_pair,
)
from intelligence.external.collectors.base_collector import round_spread_bps
from pricewindow import adaptive_thresholds
from providers.base import MarketDataProvider
from intelligence.internal.state.survival import estimate_remaining_trend_hours, is_t_cache_entry_fresh
from intelligence.macro_sentiment_ssot import (
    resolve_derived_telemetry_intervals,
    scan_latest_long_trend_value,
    parse_ts_px_row,
)
from intelligence.sentiment.evaluators.price_series_evaluator import (
    CLOSED_EQUITY_QUOTE_AGE_MIN,
    OPTIONAL_7D_SWING_METRIC_KEYS,
    apply_short_trend_item,
    compute_7d_range_metrics,
    is_unseeded_kalman_state,
    pct_delta,
    recalculate_live_price_geometry,
    TelemetryEvaluatorFactory,
    TelemetryEvaluatorInterface,
    _auto_px_decimals,
    LAST_7D_SPAN_MS_BY_SYM,
)
from instrument_registry import (
    canonical_display_symbol,
    casefold_get,
    coalesce_symbol_case_variants,
    disabled_registry_symbols,
    is_equity_or_tokenized_symbol,
    resolve_symbol_identity,
)
from providers.market_api import api as mkt_api

logger = logging.getLogger("intelligence.sentiment.microstructure_evaluator")

_MICRO_PRICE_ANCHOR_KEYS: frozenset[str] = frozenset({
    "best_bid", "best_ask", "ob_mid_price", "bid_wall_px", "ask_wall_px",
    "long_liq_px", "short_liq_px", "long_liq_deep_px", "short_liq_deep_px",
    "long_liq_dist_pct", "short_liq_dist_pct", "long_liq_deep_dist_pct", "short_liq_deep_dist_pct",
})
MICRO_OB_LOCAL_KEYS: frozenset[str] = frozenset({
    "ob_mid_price", "best_bid", "best_ask", "ob_imbalance", "spread_bps",
    "bid_depth_usd", "ask_depth_usd", "depth_1pct_bid_usd", "depth_1pct_ask_usd",
    "book_span_pct", "bid_wall_usd", "ask_wall_usd", "bid_wall_px", "ask_wall_px",
    "bid_wall_bucket_step", "ask_wall_bucket_step",
    "est_slip_2k_bps", "spot_cvd_15m_usd", "spot_cvd_source", "spot_perp_flow_regime",
    "spot_vol_15m_usd", "spot_vol_1h_usd", "rvol_15m", "rvol_15m_6h", "rvol_1h",
    "agg_spot_cvd_15m_usd", "agg_spot_vol_15m_usd", "agg_spot_cvd_source",
    "_ob_raw_ts", "_ob_ts",
})
_FLOW_HORIZON_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("5m", "taker_ratio_5m", "cvd_5m_usd"),
    ("1h", "taker_ratio_1h", "cvd_1h_usd"),
    ("4h", "taker_ratio_4h", "cvd_4h_usd"),
)
_SHARED_PERP_DERIV_KEYS: Tuple[str, ...] = (
    "oi_usd", "native_l1_oi_usd", "oi_1h_chg_pct", "mark_price", "index_price",
    "perp_spot_basis_bps", "funding_rate", "pred_funding_rate",
    "predicted_funding_rate", "funding_annualized_pct", "funding_interval_hours", "_deriv_ts",
)
_SHARED_PERP_WHALE_KEYS: Tuple[str, ...] = (
    "whale_long_pct", "whale_long_ratio", "taker_buy_sell_ratio",
    "taker_buy_vol_usd", "taker_sell_vol_usd", "oi_1h_chg_pct", "oi_15m_chg_pct",
    "divergence_regime", "taker_ratio_5m", "taker_ratio_1h", "taker_ratio_4h",
    "cvd_5m_usd", "cvd_15m_usd", "cvd_1h_usd", "cvd_4h_usd",
    "_whale_ts", "_taker_bar_ts_ms", "perp_flow_source",
)


def format_spot_cvd_source_tag(minfo: Optional[Dict[str, Any]]) -> str:
    """Return canonical spot-CVD provenance suffix (`[real_spot]`, `[est:ob+15m]`, or `''`)."""
    if not isinstance(minfo, dict):
        return ""
    src = minfo.get("spot_cvd_source")
    if src == "real_spot":
        return "[real_spot]"
    return "[est:ob+15m]" if (src == "est_ob_15m" or minfo.get("_synthetic_spot_cvd")) else ""


def format_spot_volume_rvol_parts(
    minfo: Optional[Dict[str, Any]],
    fmt_usd: Any,
) -> List[str]:
    """Format compact spot total volume (15m/1h) and relative volume (`rvol_15m`, `rvol_1h`) parts."""
    if not isinstance(minfo, dict):
        return []
    parts: List[str] = []
    is_real_spot = minfo.get("spot_cvd_source") == "real_spot"
    v15 = (
        safe_nonneg_float(minfo.get("spot_vol_15m_usd"), default=None)
        if is_real_spot
        else safe_pos_float(minfo.get("spot_vol_15m_usd"), default=None)
    )
    if v15 is not None:
        r15 = safe_nonneg_float(minfo.get("rvol_15m"), default=None)
        r15_6h = safe_nonneg_float(minfo.get("rvol_15m_6h"), default=None)
        r15_bits: List[str] = []
        if r15 is not None:
            r15_bits.append(f"rvol_15m={r15:.2f}x")
        if r15_6h is not None and (r15 is None or abs(r15_6h - r15) >= 0.25):
            r15_bits.append(f"vs_6h={r15_6h:.2f}x")
        parts.append(f"spot_vol_15m={fmt_usd(v15)}" + (f" ({', '.join(r15_bits)})" if r15_bits else ""))
    elif (r15 := safe_pos_float(minfo.get("rvol_15m"), default=None)) is not None:
        parts.append(f"rvol_15m={r15:.2f}x")
    v1h = (
        safe_nonneg_float(minfo.get("spot_vol_1h_usd"), default=None)
        if is_real_spot
        else safe_pos_float(minfo.get("spot_vol_1h_usd"), default=None)
    )
    if v1h is not None:
        r1h = safe_nonneg_float(minfo.get("rvol_1h"), default=None)
        parts.append(f"spot_vol_1h={fmt_usd(v1h)}" + (f" (rvol_1h={r1h:.2f}x)" if r1h is not None else ""))
    elif (r1h := safe_pos_float(minfo.get("rvol_1h"), default=None)) is not None:
        parts.append(f"rvol_1h={r1h:.2f}x")
    return parts


def format_book_window_cap_tag(book_span_pct: Any, *, max_capped_pct: float = 1.45) -> str:
    """Return canonical ``book_window=+/-X%[level_cap]`` tag when REST L2 depth is capped below ``max_capped_pct``."""
    span_f = safe_pos_float(book_span_pct, default=0.0) or 0.0
    return f"book_window=+/-{span_f:g}%[level_cap]" if 0.0 < span_f < max_capped_pct else ""


def format_agg_spot_cvd_part(
    minfo: Optional[Dict[str, Any]],
    fmt_signed_usd: Any,
    fmt_vol_usd: Any,
) -> str:
    """Format ``agg_spot_cvd_15m=<signed>[<src>(, vol=<vol>)]`` when cross-venue spot CVD is present."""
    if not isinstance(minfo, dict):
        return ""
    agg_cvd = safe_float(minfo.get("agg_spot_cvd_15m_usd"), default=None)
    if agg_cvd is None:
        return ""
    agg_src = str(minfo.get("agg_spot_cvd_source") or "usdc+usdt").strip()
    agg_vol = safe_pos_float(minfo.get("agg_spot_vol_15m_usd"), default=None)
    agg_vol_s = f", vol={fmt_vol_usd(agg_vol)}" if agg_vol is not None else ""
    return f"agg_spot_cvd_15m={fmt_signed_usd(agg_cvd)}[{agg_src}{agg_vol_s}]"


def format_realized_liq_sources_tag(
    minfo: Optional[Dict[str, Any]],
    *,
    multi_only: bool = True,
) -> str:
    """Return canonical ``bybit+binance+okx`` provenance string from ``realized_liq_sources``."""
    if not isinstance(minfo, dict):
        return ""
    rl_srcs = minfo.get("realized_liq_sources")
    if not isinstance(rl_srcs, (list, tuple)):
        return ""
    cleaned = [
        s_clean
        for s in rl_srcs
        if (s_clean := str(s or "").strip().replace("_futures_ws", "").replace("_ws", ""))
    ]
    if not cleaned or (multi_only and len(cleaned) <= 1):
        return ""
    return "+".join(cleaned)


def format_flow_horizon_parts(
    minfo: Optional[Dict[str, Any]],
    fmt_cvd_usd: Any,
    *,
    pos_ratio_only: bool = False,
) -> List[str]:
    """Format 5m/1h/4h `tr:<ratio>/cvd:<usd>` parts from `minfo` using `fmt_cvd_usd(val)`."""
    if not isinstance(minfo, dict):
        return []
    ratio_fn = safe_pos_float if pos_ratio_only else safe_float
    return [
        f"{h_lbl}=tr:{tr_v:.2f}/cvd:{fmt_cvd_usd(c_v)}"
        for h_lbl, tr_k, cvd_k in _FLOW_HORIZON_SPECS
        if (tr_v := ratio_fn(minfo.get(tr_k), default=None)) is not None
        and (c_v := safe_float(minfo.get(cvd_k), default=None)) is not None
    ]


def first_variant_dict(mapping: Any, variants: Any, default: Any = None) -> Any:
    """Return the first dict entry in `mapping` matching any candidate key in `variants` (case-insensitive)."""
    if not isinstance(mapping, dict):
        return default
    return next((val for cand in variants if isinstance((val := casefold_get(mapping, cand)), dict)), default)


def align_equity_orderbook_to_spot(m_info: Dict[str, Any], spot_px: float) -> bool:
    """Scale equity orderbook anchors to `spot_px`, clamp stub spreads (>200 bps), and keep walls on their proper side of spot."""
    if not isinstance(m_info, dict) or spot_px <= 0.0:
        return False
    ob_mid_m = safe_pos_float(m_info.get("ob_mid_price"), default=None)
    if ob_mid_m is None or _prices_diverged(spot_px, ob_mid_m, threshold=0.35):
        return False
    px_dec = min(_auto_px_decimals(spot_px), 4)
    changed = False
    if abs(spot_px - ob_mid_m) > 1e-6:
        scale_r = spot_px / ob_mid_m
        raw_bid = safe_pos_float(m_info.get("best_bid"), default=None)
        raw_ask = safe_pos_float(m_info.get("best_ask"), default=None)
        m_info["ob_mid_price"] = round(spot_px, px_dec)
        for k_sc in ("best_bid", "best_ask", "bid_wall_px", "ask_wall_px"):
            if (v_sc := safe_pos_float(m_info.get(k_sc), default=None)) is not None:
                m_info[k_sc] = round(v_sc * scale_r, px_dec)
        if (
            raw_bid is not None
            and raw_ask is not None
            and raw_bid < raw_ask
            and (safe_pos_float(m_info.get("best_bid"), default=0.0) or 0.0)
            >= (safe_pos_float(m_info.get("best_ask"), default=0.0) or 0.0)
        ):
            ba_dec = max(px_dec, 4)
            m_info["best_bid"] = round(raw_bid * scale_r, ba_dec)
            m_info["best_ask"] = round(raw_ask * scale_r, ba_dec)
        changed = True
    slip_invalidated = False
    if (safe_pos_float(m_info.get("spread_bps"), default=0.0) or 0.0) > 200.0:
        half_sp_eq = max(0.005, round(spot_px * 0.001, 4))
        m_info["best_bid"] = round(max(0.01, spot_px - half_sp_eq), max(px_dec, 3))
        m_info["best_ask"] = round(spot_px + half_sp_eq, max(px_dec, 3))
        m_info["ob_mid_price"] = round(spot_px, px_dec)
        m_info["spread_bps"] = round_spread_bps(
            None,
            best_bid=m_info["best_bid"],
            best_ask=m_info["best_ask"],
            mid_price=spot_px,
        )
        slip_invalidated = True
    for d1_k, d_k in (("depth_1pct_bid_usd", "bid_depth_usd"), ("depth_1pct_ask_usd", "ask_depth_usd")):
        if (d_f := safe_pos_float(m_info.get(d_k), default=None)) is not None:
            min_d1 = round(d_f * (1.0 / 1.5), 0)
            if (safe_pos_float(m_info.get(d1_k), default=0.0) or 0.0) < min_d1:
                m_info[d1_k] = min_d1
                slip_invalidated = True
    if slip_invalidated:
        m_info.pop("est_slip_2k_bps", None)
        changed = True
    tick_eq = max(0.001 if spot_px < 5.0 else 0.01, round(spot_px * 0.0015, 3 if spot_px < 5.0 else 2))
    if (bw_eq := safe_pos_float(m_info.get("bid_wall_px"), default=None)) is not None and bw_eq >= spot_px:
        m_info["bid_wall_px"] = max(0.001 if spot_px < 5.0 else 0.01, round(spot_px - tick_eq, px_dec))
        changed = True
    if (aw_eq := safe_pos_float(m_info.get("ask_wall_px"), default=None)) is not None and aw_eq <= spot_px:
        m_info["ask_wall_px"] = round(spot_px + tick_eq, px_dec)
        changed = True
    if abs(safe_float(m_info.get("perp_spot_basis_bps"), default=0.0) or 0.0) > 0.0:
        m_info["perp_spot_basis_bps"] = 0.0
        changed = True
    return changed


def _compute_synthetic_spot_cvd_15m(
    *,
    tot_depth: float,
    tot_vol: float,
    ob_net_pct: float,
    chg_15m: float,
    has_chg_15m: bool,
    cvd_usd: float,
) -> float:
    """Compute bounded synthetic 15m spot CVD from orderbook depth imbalance and 15m velocity."""
    ref_scale = min(tot_depth, max(tot_vol * 0.65, tot_depth * 0.20)) if tot_vol > 0.0 else tot_depth
    base_ob_cvd = ref_scale * ob_net_pct * 0.35
    vel_adj = ref_scale * (chg_15m / 100.0) * 2.5 if has_chg_15m else 0.0
    if ob_net_pct < 0.0 and cvd_usd < 0.0 and vel_adj > 0.0:
        vel_adj = min(vel_adj, abs(base_ob_cvd) * 0.5)
    elif ob_net_pct > 0.0 and cvd_usd > 0.0 and vel_adj < 0.0:
        vel_adj = max(vel_adj, -abs(base_ob_cvd) * 0.5)
    max_spot_cvd = ref_scale * 0.85
    return round(max(-max_spot_cvd, min(max_spot_cvd, base_ob_cvd + vel_adj)), 0)


def extract_bbo_and_mid(minfo: Dict[str, Any]) -> tuple[float, float, float]:
    b_bid = safe_pos_float(minfo.get("best_bid"), default=0.0) or 0.0
    b_ask = safe_pos_float(minfo.get("best_ask"), default=0.0) or 0.0
    ob_mid = safe_pos_float(minfo.get("ob_mid_price"), default=0.0) or 0.0
    if b_bid > 0.0 and b_ask >= b_bid and ob_mid <= 0.0:
        ob_mid = (b_bid + b_ask) / 2.0
    return b_bid, b_ask, ob_mid


def _normalize_funding_rate_8h(minfo: Dict[str, Any]) -> float:
    """Normalize any venue funding cadence (e.g. Hyperliquid 1h, Binance 4h/8h) to canonical 8h-equivalent rate."""
    fr_raw = safe_float(minfo.get("funding_rate"), default=0.0) or 0.0
    funding_ann = safe_float(minfo.get("funding_annualized_pct"), default=None)
    if funding_ann is not None and (funding_ann != 0.0 or fr_raw == 0.0):
        return funding_ann / 109500.0
    if fr_raw != 0.0:
        f_itv = safe_pos_float(minfo.get("funding_interval_hours"), default=None)
        if f_itv is not None:
            return fr_raw * (8.0 / f_itv)
    return fr_raw


_extract_bbo_and_mid = extract_bbo_and_mid


def enrich_microstructure_cvd(
    minfo: Dict[str, Any],
    pinfo: Optional[Dict[str, Any]] = None,
    *,
    now_ts: Optional[float] = None,
) -> None:
    """Populate 1% orderbook depth / $2k slippage and `cvd_15m_usd`, `cvd_15m_base`, `cvd_regime`, and cross-venue spot vs perp flow regime on `minfo`."""
    if not isinstance(minfo, dict):
        return
    b_bid, b_ask, ob_mid = _extract_bbo_and_mid(minfo)
    if b_bid > 0.0 and b_ask >= b_bid:
        if not safe_pos_float(minfo.get("ob_mid_price"), default=None):
            ob_mid = minfo["ob_mid_price"] = round(ob_mid, 6)
        if minfo.get("spread_bps") is None and (
            sp_bps := round_spread_bps(None, best_bid=b_bid, best_ask=b_ask, mid_price=ob_mid if ob_mid > 0.0 else None)
        ) is not None:
            minfo["spread_bps"] = sp_bps
    for d1_k, d_k in (("depth_1pct_bid_usd", "bid_depth_usd"), ("depth_1pct_ask_usd", "ask_depth_usd")):
        if not safe_pos_float(minfo.get(d1_k), default=None) and (d_f := safe_pos_float(minfo.get(d_k), default=None)):
            minfo[d1_k] = round(d_f * (1.0 / 1.5), 0)
    if minfo.get("est_slip_2k_bps") is None:
        d1_b = safe_pos_float(minfo.get("depth_1pct_bid_usd"), default=0.0) or 0.0
        d1_a = safe_pos_float(minfo.get("depth_1pct_ask_usd"), default=0.0) or 0.0
        eff_d1 = min(d1_b, d1_a) if (d1_b > 0.0 and d1_a > 0.0) else max(d1_b, d1_a)
        if eff_d1 > 0.0:
            sp_half = safe_nonneg_float(minfo.get("spread_bps"), default=2.0) * 0.5
            minfo["est_slip_2k_bps"] = round(min(250.0, max(0.5, sp_half + (2000.0 / (2.0 * eff_d1)) * 100.0)), 1)
    p_dict = pinfo if isinstance(pinfo, dict) else {}
    # Reconcile spot 15m/1h total volume & RVOL (runs before perp-CVD early return so spot-only xStocks & equities also get it)
    is_real_spot_m = minfo.get("spot_cvd_source") == "real_spot"
    live_v15 = (
        safe_nonneg_float(minfo.get("spot_vol_15m_usd"), default=None)
        if is_real_spot_m
        else safe_pos_float(minfo.get("spot_vol_15m_usd"), default=None)
    )
    p_v15 = safe_pos_float(p_dict.get("spot_vol_15m_usd"), default=None)
    eff_v15 = live_v15 if live_v15 is not None else p_v15
    if eff_v15 is not None:
        minfo["spot_vol_15m_usd"] = round(eff_v15, 0)
    avg_15m_base = safe_pos_float(p_dict.get("spot_vol_24h_avg_15m_usd"), default=None)
    avg_6h_15m_base = safe_pos_float(p_dict.get("spot_vol_6h_avg_15m_usd"), default=None)
    if eff_v15 is not None and avg_15m_base is not None and avg_15m_base > 0.0:
        minfo["rvol_15m"] = round(eff_v15 / avg_15m_base, 2)
    elif minfo.get("rvol_15m") is None and (p_r15 := safe_pos_float(p_dict.get("rvol_15m"), default=None)) is not None:
        minfo["rvol_15m"] = round(p_r15, 2)
    if eff_v15 is not None and avg_6h_15m_base is not None and avg_6h_15m_base > 0.0:
        minfo["rvol_15m_6h"] = round(eff_v15 / avg_6h_15m_base, 2)
    elif minfo.get("rvol_15m_6h") is None and (p_r15_6h := safe_pos_float(p_dict.get("rvol_15m_6h"), default=None)) is not None:
        minfo["rvol_15m_6h"] = round(p_r15_6h, 2)
    p_v1h = safe_pos_float(p_dict.get("spot_vol_1h_usd"), default=None)
    cur_v1h = safe_pos_float(minfo.get("spot_vol_1h_usd"), default=None)
    base_v1h = cur_v1h if cur_v1h is not None else p_v1h
    eff_v1h = base_v1h
    if eff_v15 is not None and base_v1h is not None:
        if p_v1h is not None and p_v15 is not None:
            reconciled_v1h = max(0.0, p_v1h - p_v15) + eff_v15
            if cur_v1h is not None:
                # Live feed carries its own 1h total: roll the 15m slice (may move down, no ratchet).
                eff_v1h = max(reconciled_v1h, eff_v15)
            else:
                # Lagged-only estimate: the earlier 15m bar is still inside the 1h window, so a
                # cooler live 15m must never shrink it; only lift it (and keep vol_1h >= vol_15m).
                eff_v1h = max(base_v1h, reconciled_v1h, eff_v15)
        else:
            eff_v1h = max(base_v1h, eff_v15)
    if eff_v1h is not None:
        minfo["spot_vol_1h_usd"] = round(eff_v1h, 0)
    p_r1h = safe_pos_float(p_dict.get("rvol_1h"), default=None)
    if (
        eff_v1h is not None
        and base_v1h is not None
        and abs(eff_v1h - base_v1h) > 1e-6
    ):
        if avg_15m_base is not None and avg_15m_base > 0.0:
            minfo["rvol_1h"] = round(eff_v1h / (avg_15m_base * 4.0), 2)
        elif p_r1h is not None and base_v1h > 0.0:
            minfo["rvol_1h"] = round(p_r1h * (eff_v1h / base_v1h), 2)
    elif minfo.get("rvol_1h") is None and p_r1h is not None:
        minfo["rvol_1h"] = round(p_r1h, 2)
    m_px = safe_pos_float(p_dict.get("price"), default=None) or (ob_mid if ob_mid > 0.0 else None)
    funding_r = _normalize_funding_rate_8h(minfo)
    if minfo.get("perp_spot_basis_bps") is None and m_px and m_px > 0.0:
        mark_p = safe_pos_float(minfo.get("mark_price"), default=None)
        if mark_p is not None and mark_p > 0.0:
            minfo["perp_spot_basis_bps"] = round(((mark_p - m_px) / m_px) * 10000.0, 2)
        elif funding_r != 0.0:
            minfo["perp_spot_basis_bps"] = round(funding_r * 10000.0 * 1.5, 2)
    cvd_usd = safe_float(minfo.get("cvd_15m_usd"), default=None)
    if cvd_usd is None:
        tb_v, ts_v = safe_nonneg_float(minfo.get("taker_buy_vol_usd"), default=None), safe_nonneg_float(minfo.get("taker_sell_vol_usd"), default=None)
        if tb_v is not None and ts_v is not None and (tb_v + ts_v) > 0.0:
            cvd_usd = minfo["cvd_15m_usd"] = round(tb_v - ts_v, 0)
    if cvd_usd is None:
        return
    if m_px is not None and m_px > 0.0:
        minfo["cvd_15m_base"] = round(cvd_usd / m_px, 3 if m_px >= 100.0 else (2 if m_px >= 1.0 else 1))
    ob_imb = clean_scale(
        minfo.get("_cross_venue_ob_imbalance")
        if minfo.get("_cross_venue_ob_imbalance") is not None
        else minfo.get("ob_imbalance"),
        default=0.5,
        allow_percent=True,
    )
    has_chg_15m = "chg_15m_pct" in p_dict and p_dict.get("chg_15m_pct") is not None
    chg_15m = safe_float(p_dict.get("chg_15m_pct"), default=0.0) or 0.0
    div_reg = str(minfo.get("divergence_regime") or minfo.get("div_regime") or "").strip().lower()
    if not minfo.get("cvd_regime") or pinfo is not None:
        cvd_1h_cur = safe_float(minfo.get("cvd_1h_usd"), default=0.0) or 0.0
        if cvd_usd > 0.0:
            tr_cur = safe_pos_float(minfo.get("taker_buy_sell_ratio"), default=1.0) or 1.0
            is_ask_absorbing = (
                (
                    chg_15m <= 0.02
                    and not (
                        chg_15m > -0.04
                        and div_reg not in ("distribution", "long_liquidation", "bearish_distribution", "aggressive_shorting")
                        and (
                            (chg_15m >= 0.0 and ob_imb >= 0.54)
                            or (ob_imb >= 0.58 and tr_cur >= 1.15 and cvd_1h_cur > 0.0)
                        )
                    )
                )
                if has_chg_15m
                else (ob_imb <= 0.44)
            )
            minfo["cvd_regime"] = "ask_absorbing" if is_ask_absorbing else "aggressive_buying"
        elif cvd_usd < 0.0:
            tr_cur = safe_pos_float(minfo.get("taker_buy_sell_ratio"), default=None)
            chg_5m_cur = safe_float(p_dict.get("chg_5m_pct"), default=0.0) or 0.0
            cvd_5m_cur = safe_float(minfo.get("cvd_5m_usd"), default=0.0) or 0.0
            own_ob_imb = clean_scale(minfo.get("ob_imbalance"), default=ob_imb, allow_percent=True)
            is_own_venue_heavy_shorting = (
                own_ob_imb < 0.50
                and tr_cur is not None
                and tr_cur <= 0.50
                and div_reg in ("aggressive_shorting", "long_liquidation", "bearish_distribution")
            )
            is_ask_heavy_heavy_dumping = (
                own_ob_imb <= 0.46
                and tr_cur is not None
                and tr_cur <= 0.50
                and div_reg not in ("accumulation", "short_covering", "bullish_absorption")
            )
            is_heavy_venue_dumping = is_own_venue_heavy_shorting or is_ask_heavy_heavy_dumping
            is_bid_absorbing = (
                (
                    (chg_15m >= 0.05 and not is_heavy_venue_dumping)
                    or (
                        chg_15m >= -0.05
                        and (
                            (ob_imb >= 0.54 and not is_heavy_venue_dumping)
                            or div_reg in ("accumulation", "short_covering", "bullish_absorption")
                            or (
                                chg_15m >= -0.02
                                and tr_cur is not None
                                and tr_cur >= 0.90
                                and (chg_5m_cur >= 0.0 or cvd_5m_cur > 0.0)
                                and div_reg not in ("distribution", "long_liquidation", "bearish_distribution", "aggressive_shorting")
                            )
                        )
                    )
                    or (
                        chg_15m >= -0.15
                        and (
                            ob_imb >= 0.65
                            or (ob_imb >= 0.60 and chg_5m_cur >= 0.05)
                            or (ob_imb >= 0.54 and div_reg in ("accumulation", "short_covering", "bullish_absorption"))
                            or (ob_imb >= 0.57 and cvd_1h_cur > 0.0)
                        )
                        and div_reg not in ("long_liquidation", "aggressive_shorting", "bearish_distribution")
                    )
                )
                if has_chg_15m
                else (
                    (ob_imb >= 0.58 and not is_heavy_venue_dumping)
                    or div_reg in ("accumulation", "short_covering", "bullish_absorption")
                )
            )
            minfo["cvd_regime"] = "spot_absorbing" if is_bid_absorbing else "aggressive_market_dumps"
        else:
            minfo["cvd_regime"] = "balanced_flow"

    # Compute Spot vs Perp CVD divergence & Perp-Spot Basis Regime (Layer II.1)
    b_depth = safe_nonneg_float(minfo.get("bid_depth_usd"), default=0.0) or 0.0
    a_depth = safe_nonneg_float(minfo.get("ask_depth_usd"), default=0.0) or 0.0
    tot_depth = b_depth + a_depth
    if (
        minfo.get("spot_cvd_source") != "real_spot"
        and (minfo.get("spot_cvd_15m_usd") is None or pinfo is not None or minfo.get("_synthetic_spot_cvd"))
        and tot_depth > 0.0
        and not minfo.get("_cross_venue_spot_cvd")
    ):
        tb_v = safe_nonneg_float(minfo.get("taker_buy_vol_usd"), default=0.0) or 0.0
        ts_v = safe_nonneg_float(minfo.get("taker_sell_vol_usd"), default=0.0) or 0.0
        minfo["spot_cvd_15m_usd"] = _compute_synthetic_spot_cvd_15m(
            tot_depth=tot_depth,
            tot_vol=tb_v + ts_v,
            ob_net_pct=(b_depth - a_depth) / tot_depth,
            chg_15m=chg_15m,
            has_chg_15m=has_chg_15m,
            cvd_usd=cvd_usd,
        )
        minfo["_synthetic_spot_cvd"] = True
        minfo["spot_cvd_source"] = "est_ob_15m"
    local_spot_cvd = safe_float(minfo.get("spot_cvd_15m_usd"), default=0.0) or 0.0
    agg_spot_cvd = safe_float(minfo.get("agg_spot_cvd_15m_usd"), default=None)
    local_spot_vol = safe_nonneg_float(minfo.get("spot_vol_15m_usd"), default=0.0) or 0.0
    agg_spot_vol = safe_nonneg_float(minfo.get("agg_spot_vol_15m_usd"), default=0.0) or 0.0
    use_agg_spot = (
        agg_spot_cvd is not None
        and (
            local_spot_vol < 25_000.0
            or (agg_spot_vol > 0.0 and agg_spot_vol >= local_spot_vol * 2.0)
        )
    )
    spot_cvd = agg_spot_cvd if use_agg_spot else local_spot_cvd
    eff_spot_vol = agg_spot_vol if use_agg_spot else local_spot_vol
    sync_spot_thr = max(eff_spot_vol * 0.10, 5000.0) if eff_spot_vol > 0.0 else max(abs(cvd_usd) * 0.25, 5000.0)
    local_real_spot_sync = (
        is_real_spot_m
        and local_spot_vol > 0.0
        and local_spot_cvd * spot_cvd > 0.0
        and abs(local_spot_cvd) >= max(local_spot_vol * 0.15, 5000.0)
    )
    real_spot_sync = (is_real_spot_m and abs(spot_cvd) >= sync_spot_thr) or local_real_spot_sync
    if real_spot_sync:
        if (
            cvd_usd < 0.0
            and minfo.get("cvd_regime") == "spot_absorbing"
            and spot_cvd < 0.0
            and local_spot_cvd <= 0.0
            and chg_15m <= 0.15
        ):
            minfo["cvd_regime"] = "aggressive_market_dumps"
        elif (
            cvd_usd > 0.0
            and minfo.get("cvd_regime") == "ask_absorbing"
            and spot_cvd > 0.0
            and local_spot_cvd >= 0.0
            and chg_15m >= -0.15
        ):
            minfo["cvd_regime"] = "aggressive_buying"
    oi_chg = safe_float(minfo.get("oi_1h_chg_pct"), default=0.0) or 0.0
    cvd_5m = safe_float(minfo.get("cvd_5m_usd"), default=0.0) or 0.0
    cvd_1h = safe_float(minfo.get("cvd_1h_usd"), default=0.0) or 0.0

    ref_now_s = normalize_epoch_sec(now_ts, default=None) or normalize_epoch_sec(
        minfo.get("_ob_raw_ts") or minfo.get("_ob_ts") or minfo.get("_whale_ts"),
        default=None,
    )
    bar_ms_cur = normalize_timestamp_ms(
        minfo.get("_taker_bar_ts_ms") or minfo.get("taker_bar_ts_ms"),
        default=None,
    )
    perp_flow_src = str(minfo.get("perp_flow_source") or "").strip().lower()
    # Guard against cross-clock divergence labels when upstream REST 5m perp bars lag >8m behind live spot.
    perp_bar_stale = bool(
        perp_flow_src != "ws_kline_5m"
        and bar_ms_cur is not None
        and bar_ms_cur > 0
        and ref_now_s is not None
        and (ref_now_s - (bar_ms_cur / 1000.0)) > 480.0
    )
    if perp_bar_stale:
        if minfo.get("cvd_regime") in ("ask_absorbing", "spot_absorbing"):
            minfo["cvd_regime"] = "balanced_flow"
    is_multi_horizon_selloff = cvd_usd < 0.0 and cvd_5m < 0.0 and cvd_1h < 0.0 and funding_r >= 0.0
    is_absorbing_cvd = minfo.get("cvd_regime") == "spot_absorbing"
    is_ask_absorbing_cvd = minfo.get("cvd_regime") == "ask_absorbing"
    strong_spot_absorption = (
        not perp_bar_stale
        and is_absorbing_cvd
        and spot_cvd >= max(abs(cvd_usd) * 0.45, 5000.0)
        and (ob_imb >= 0.58 or funding_r < 0.0 or chg_15m >= 0.15)
        and (not is_multi_horizon_selloff or chg_15m >= 0.05)
    )
    strong_perp_trap = (
        not perp_bar_stale
        and spot_cvd <= -max(abs(cvd_usd) * 0.25, 5000.0)
        and (ob_imb <= 0.44 or chg_15m <= 0.02)
    )
    if spot_cvd > 0.0 and cvd_usd < 0.0 and funding_r <= 0.0001 and strong_spot_absorption:
        minfo["spot_perp_flow_regime"] = "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"
    elif spot_cvd < 0.0 and cvd_usd > 0.0 and oi_chg >= 0.25 and strong_perp_trap:
        minfo["spot_perp_flow_regime"] = "RETAIL_PERP_LONG_TRAP"
    elif spot_cvd > 0.0 and cvd_usd > 0.0 and (ob_imb >= 0.54 or spot_cvd >= max(abs(cvd_usd) * 0.15, 5000.0) or real_spot_sync) and not is_ask_absorbing_cvd:
        minfo["spot_perp_flow_regime"] = "SYNCHRONIZED_SPOT_PERP_BUYING"
    elif spot_cvd < 0.0 and cvd_usd < 0.0 and (ob_imb <= 0.46 or abs(spot_cvd) >= max(abs(cvd_usd) * 0.15, 5000.0) or real_spot_sync) and not is_absorbing_cvd:
        minfo["spot_perp_flow_regime"] = "SYNCHRONIZED_SPOT_PERP_SELLING"
    else:
        minfo["spot_perp_flow_regime"] = "BALANCED_CROSS_VENUE_FLOW"


def _blend_structural_liq_anchor(
    cur_px: float,
    base_px: float,
    levels_and_pads: tuple[tuple[Any, float], ...],
    *,
    is_short: bool,
    min_dist: float,
    max_dist: float,
    bound_px: float,
    inner_guard_px: Optional[float] = None,
) -> float:
    """Blend base liquidation distance with validated structural stop/liquidity pool anchors."""
    cands = [
        swept
        for raw_lvl, pad in levels_and_pads
        if (lvl := safe_pos_float(raw_lvl, default=0.0) or 0.0) > 0.0
        and (swept := lvl * pad)
        and (min_dist <= (((swept - cur_px) if is_short else (cur_px - swept)) / cur_px) <= max_dist)
        and (inner_guard_px is None or (swept > inner_guard_px * 1.01 if is_short else swept < inner_guard_px * 0.99))
    ]
    blended = 0.5 * base_px + 0.5 * (sum(cands) / len(cands)) if cands else base_px
    return max(bound_px, blended) if is_short else min(bound_px, blended)


_LIQ_CLUSTER_KEYS: Tuple[str, ...] = (
    "long_liq_px", "long_liq_usd", "long_liq_dist_pct",
    "short_liq_px", "short_liq_usd", "short_liq_dist_pct",
    "long_liq_deep_px", "long_liq_deep_usd", "long_liq_deep_dist_pct",
    "short_liq_deep_px", "short_liq_deep_usd", "short_liq_deep_dist_pct",
    "liq_magnet_bias", "liq_source",
)


def purge_liquidation_cluster_keys(minfo: Optional[Dict[str, Any]]) -> None:
    """Remove all perpetual liquidation cluster keys from ``minfo`` in place."""
    if isinstance(minfo, dict):
        for lk in _LIQ_CLUSTER_KEYS:
            minfo.pop(lk, None)


def compute_liquidation_clusters(
    pinfo: Optional[Dict[str, Any]],
    minfo: Optional[Dict[str, Any]],
    *,
    decimals: Optional[int] = None,
    symbol: str = "",
) -> Dict[str, Any]:
    """Compute symmetric LONG (downside) and SHORT (upside) liquidation heatmap clusters and magnet bias."""
    if not isinstance(minfo, dict):
        return {}
    sym_chk = str(symbol or minfo.get("symbol") or minfo.get("_source_cand") or "").strip()
    if sym_chk and is_equity_or_tokenized_symbol(sym_chk):
        return {}
    p_dict = pinfo if isinstance(pinfo, dict) else {}
    cur_px = safe_pos_float(p_dict.get("price"), default=0.0) or 0.0
    _, _, ob_mid = _extract_bbo_and_mid(minfo)
    if ob_mid > 0.0 and (cur_px <= 0.0 or _prices_diverged(cur_px, ob_mid)):
        cur_px = ob_mid
    if cur_px <= 0.0:
        return {}

    # BY DESIGN: Require real positive perpetual Open Interest (oi_usd > 0); never fabricate OI from spot L2 depth * 12.
    # When a native L1 perpetual venue (e.g. Hyperliquid) carries larger OI than the Binance proxy, scale clusters to native L1 OI.
    oi_usd = max(
        safe_pos_float(minfo.get("oi_usd"), default=0.0) or 0.0,
        safe_pos_float(minfo.get("native_l1_oi_usd"), default=0.0) or 0.0,
    )
    if oi_usd <= 0.0:
        return {}

    raw_long_pct = clean_scale(minfo.get("whale_long_pct"), default=None, allow_percent=True)
    if raw_long_pct is not None:
        raw_ls = min(0.85, max(0.15, raw_long_pct))
        long_share = min(0.75, max(0.25, 0.50 + (raw_ls - 0.58) * 0.65))
    else:
        long_share = 0.50
    funding_8h = _normalize_funding_rate_8h(minfo)
    eff_long_share = min(0.80, max(0.20, long_share + max(-0.25, min(0.25, funding_8h * 1500.0)) * 0.45))
    eff_short_share = 1.0 - eff_long_share

    vol_1h = max(0.35, min(6.0, safe_pos_float(p_dict.get("vol_1h_pct"), default=1.2) or 1.2))
    near_band_pct = max(1.2, min(4.5, vol_1h * 1.65))
    deep_band_pct = max(near_band_pct * 1.85, min(10.0, vol_1h * 3.4))

    long_near_raw = _blend_structural_liq_anchor(
        cur_px, cur_px * (1.0 - near_band_pct / 100.0),
        ((p_dict.get("val_px"), 0.995), (p_dict.get("low_24h"), 0.996), (minfo.get("bid_wall_px"), 0.997)),
        is_short=False, min_dist=0.0045, max_dist=0.065, bound_px=cur_px * (1.0 - 0.0045),
    )
    short_near_raw = _blend_structural_liq_anchor(
        cur_px, cur_px * (1.0 + near_band_pct / 100.0),
        ((p_dict.get("vah_px"), 1.005), (p_dict.get("high_24h"), 1.004), (minfo.get("ask_wall_px"), 1.003)),
        is_short=True, min_dist=0.0045, max_dist=0.065, bound_px=cur_px * (1.0 + 0.0045),
    )
    long_deep_raw = _blend_structural_liq_anchor(
        cur_px, min(cur_px * (1.0 - deep_band_pct / 100.0), long_near_raw * 0.978),
        ((p_dict.get("swing_low_px"), 0.995), (p_dict.get("low_7d"), 0.996)),
        is_short=False, min_dist=0.022, max_dist=0.14, bound_px=long_near_raw * 0.985, inner_guard_px=long_near_raw,
    )
    short_deep_raw = _blend_structural_liq_anchor(
        cur_px, max(cur_px * (1.0 + deep_band_pct / 100.0), short_near_raw * 1.022),
        ((p_dict.get("swing_high_px"), 1.005), (p_dict.get("high_7d"), 1.004)),
        is_short=True, min_dist=0.022, max_dist=0.14, bound_px=short_near_raw * 1.015, inner_guard_px=short_near_raw,
    )

    eff_dec = _auto_px_decimals(cur_px, decimals)
    long_liq_px, short_liq_px, long_liq_deep_px, short_liq_deep_px = (
        round(v, eff_dec) for v in (long_near_raw, short_near_raw, long_deep_raw, short_deep_raw)
    )
    oi_chg_1h = safe_float(minfo.get("oi_1h_chg_pct"), default=0.0) or 0.0
    oi_heat_mult = min(1.25, max(0.85, 1.0 + (oi_chg_1h / 100.0) * 1.5))

    long_liq_usd = round(oi_usd * eff_long_share * 0.014 * oi_heat_mult, 0)
    short_liq_usd = round(oi_usd * eff_short_share * 0.014 * oi_heat_mult, 0)
    long_liq_deep_usd = round(oi_usd * eff_long_share * 0.024 * oi_heat_mult, 0)
    short_liq_deep_usd = round(oi_usd * eff_short_share * 0.024 * oi_heat_mult, 0)

    long_liq_dist_pct, short_liq_dist_pct, long_liq_deep_dist_pct, short_liq_deep_dist_pct = (
        pct_delta(px_v, cur_px)
        for px_v in (long_liq_px, short_liq_px, long_liq_deep_px, short_liq_deep_px)
    )
    short_dist_sq = max(0.35, abs(short_liq_dist_pct)) ** 2
    long_dist_sq = max(0.35, abs(long_liq_dist_pct)) ** 2
    kalman_vel = safe_float(
        p_dict.get(
            "kalman_vel",
            p_dict.get("gradient_recent_fast", p_dict.get("slope_15m", p_dict.get("slope_3_7m"))),
        ),
        default=0.0,
    ) or 0.0
    kalman_std = safe_pos_float(p_dict.get("kalman_vel_std"), default=None)
    chg_15m_v = safe_float(p_dict.get("chg_15m_pct"), default=0.0) or 0.0
    taker_r = safe_nonneg_float(minfo.get("taker_buy_sell_ratio"), default=1.0)
    ob_imb_v = clean_scale(minfo.get("ob_imbalance"), default=0.5, allow_percent=True)
    vel_deadband = max(0.025, 0.5 * kalman_std) if kalman_std is not None and kalman_std > 0.0 else 0.0
    if vel_deadband > 0.0 and abs(kalman_vel) < vel_deadband:
        vel_sign = kalman_vel / vel_deadband
    else:
        vel_sign = 1.0 if kalman_vel > 0.0 else (-1.0 if kalman_vel < 0.0 else 0.0)
    vel_tilt = max(
        -0.35,
        min(
            0.35,
            (chg_15m_v * 0.08) + (vel_sign * 0.06) + ((taker_r - 1.0) * 0.15) + ((ob_imb_v - 0.50) * 0.30),
        ),
    )
    short_gravity = (short_liq_usd / short_dist_sq) * (1.0 + max(-0.30, vel_tilt))
    long_gravity = (long_liq_usd / long_dist_sq) * (1.0 - min(0.30, vel_tilt))
    liq_magnet_bias = (
        "SHORT_SQUEEZE_MAGNET_UP" if short_gravity > long_gravity * 1.15
        else ("LONG_SWEEP_MAGNET_DOWN" if long_gravity > short_gravity * 1.15 else "BALANCED_LIQ_MAGNET")
    )
    if liq_magnet_bias != "BALANCED_LIQ_MAGNET":
        is_bull = liq_magnet_bias == "LONG_SWEEP_MAGNET_DOWN"
        sgn = 1.0 if is_bull else -1.0
        _ok = (lambda v, lo, hi: v >= lo) if is_bull else (lambda v, lo, hi: v <= hi)
        cvd_reg = str(minfo.get("cvd_regime") or "").strip().lower()
        sp_reg = str(minfo.get("spot_perp_flow_regime") or "").strip().upper()
        div_reg = str(minfo.get("div_regime") or minfo.get("divergence_regime") or "").strip().lower()
        d_chg, d_vel = sgn * chg_15m_v, sgn * kalman_vel
        d_sl15 = sgn * (safe_float(p_dict.get("slope_15m"), default=0.0) or 0.0)
        d_sl37 = sgn * (safe_float(p_dict.get("slope_3_7m"), default=0.0) or 0.0)
        d_cvd15 = sgn * (safe_float(minfo.get("cvd_15m_usd"), default=0.0) or 0.0)
        d_spcvd = sgn * (safe_float(minfo.get("spot_cvd_15m_usd"), default=0.0) or 0.0)
        tr_5m_v = safe_pos_float(minfo.get("taker_ratio_5m"), default=None)
        d_cvd5 = sgn * (safe_float(minfo.get("cvd_5m_usd"), default=0.0) or 0.0)
        tr_1h_v = safe_pos_float(minfo.get("taker_ratio_1h"), default=None)
        tr5_burst = tr_5m_v is not None and _ok(tr_5m_v, 1.35, 0.65) and d_cvd5 > 0.0
        sync_sp = "SYNCHRONIZED_SPOT_PERP_BUYING" if is_bull else "SYNCHRONIZED_SPOT_PERP_SELLING"
        div_set = (
            ("accumulation", "short_covering", "bullish_absorption")
            if is_bull
            else ("distribution", "long_liquidation", "bearish_distribution")
        )
        if (
            (
                cvd_reg == ("aggressive_buying" if is_bull else "aggressive_market_dumps")
                and d_chg >= 0.02
                and (
                    (d_vel > 0.0 and d_chg >= 0.05)
                    or (abs(kalman_vel) < 0.025 and _ok(ob_imb_v, 0.54, 0.46) and d_spcvd > 0.0 and (d_sl37 > 0.0 or tr5_burst))
                    or (d_sl15 > 0.0 and _ok(taker_r, 1.15, 0.85) and _ok(ob_imb_v, 0.55, 0.45) and d_chg >= 0.05)
                )
                and (sp_reg == sync_sp or _ok(taker_r, 1.35, 0.74))
            )
            or (
                (cvd_reg in (("aggressive_buying", "ask_absorbing", "spot_absorbing") if is_bull else ("aggressive_market_dumps", "bid_absorbing")) or d_cvd15 > 0.0)
                and _ok(taker_r, 1.25, 0.78)
                and d_chg >= -0.45
                and (
                    sp_reg in (("INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE", sync_sp) if is_bull else ("RETAIL_PERP_LONG_TRAP", sync_sp))
                    or (abs(short_liq_dist_pct) <= abs(long_liq_dist_pct) if is_bull else abs(long_liq_dist_pct) <= abs(short_liq_dist_pct))
                    or (tr_1h_v is not None and _ok(tr_1h_v, 1.15, 0.85))
                    or (_ok(ob_imb_v, 0.58, 0.42) and d_spcvd > 0.0)
                    or tr5_burst
                )
            )
            or (
                d_cvd15 > 0.0 and d_spcvd > 0.0 and _ok(taker_r, 1.0, 1.0)
                and _ok(ob_imb_v, 0.52, 0.48) and d_chg >= -0.15 and tr5_burst
                and (tr_1h_v is None or _ok(tr_1h_v, 1.0, 1.0))
            )
            or (
                d_cvd15 > 0.0 and d_spcvd > 0.0 and _ok(taker_r, 1.15, 0.87)
                and _ok(ob_imb_v, 0.51, 0.49) and d_chg >= -0.05 and d_vel >= 0.0
            )
            or (
                (cvd_reg == ("spot_absorbing" if is_bull else "ask_absorbing") or div_reg in div_set)
                and (d_chg >= 0.05 or (d_chg >= -0.10 and _ok(ob_imb_v, 0.58, 0.42)))
                and _ok(ob_imb_v, 0.54, 0.46) and d_spcvd > 0.0
                and (
                    d_vel > 0.0
                    or (tr_1h_v is not None and _ok(tr_1h_v, 1.10, 0.90))
                    or (is_bull and tr_5m_v is not None and tr_5m_v >= 1.20 and d_cvd5 > 0.0)
                    or div_reg in div_set
                )
            )
        ):
            liq_magnet_bias = "BALANCED_LIQ_MAGNET"
    return {
        "long_liq_px": long_liq_px, "long_liq_usd": long_liq_usd, "long_liq_dist_pct": long_liq_dist_pct,
        "short_liq_px": short_liq_px, "short_liq_usd": short_liq_usd, "short_liq_dist_pct": short_liq_dist_pct,
        "long_liq_deep_px": long_liq_deep_px, "long_liq_deep_usd": long_liq_deep_usd, "long_liq_deep_dist_pct": long_liq_deep_dist_pct,
        "short_liq_deep_px": short_liq_deep_px, "short_liq_deep_usd": short_liq_deep_usd, "short_liq_deep_dist_pct": short_liq_deep_dist_pct,
        "liq_magnet_bias": liq_magnet_bias,
        "liq_source": "model_est",
    }


def _infer_symbol_venue_and_fees_bps(
    sym: str,
    m_dict: Dict[str, Any],
    *,
    fee_spec_resolver: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
) -> Tuple[str, float, float, float]:
    """Infer canonical venue name, live/default maker/taker fee bps, and half-spread bps."""
    venue = mkt_api.infer_symbol_venue(
        sym,
        explicit_venue=(m_dict or {}).get("venue") if isinstance(m_dict, dict) else None,
        fallback_venue="t212",
    )
    _, maker_bps, taker_bps, _ = MarketDataProvider.resolve_venue_default_fee_spec(
        venue, fallback_venue="t212"
    )
    if callable(fee_spec_resolver):
        live_spec = fee_spec_resolver(venue, sym)
        if isinstance(live_spec, dict) and live_spec:
            maker_bps = safe_nonneg_float(live_spec.get("maker_fee_bps"), default=maker_bps)
            taker_bps = safe_nonneg_float(live_spec.get("taker_fee_bps"), default=taker_bps)
    if isinstance(m_dict, dict):
        if (m_ov := safe_nonneg_float(m_dict.get("maker_fee_bps"), default=None)) is not None:
            maker_bps = m_ov
        if (t_ov := safe_nonneg_float(m_dict.get("taker_fee_bps"), default=None)) is not None:
            taker_bps = t_ov
    half_sp = 0.5 * (safe_nonneg_float((m_dict or {}).get("spread_bps"), default=0.0) or 0.0)
    return venue, maker_bps, taker_bps, half_sp


def compute_cross_venue_arb_metrics(
    msym: str,
    minfo: Dict[str, Any],
    p_match: Optional[Dict[str, Any]],
    microstructure: Dict[str, Any],
    prices_and_trends: Dict[str, Any],
    *,
    fee_spec_resolver: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
    now_ts: Optional[float] = None,
) -> None:
    """Populate Cross-Venue Relative Value / Arbitrage Spread using live maker fees (with taker edge alongside)."""
    if not isinstance(minfo, dict) or not isinstance(microstructure, dict):
        return
    prices_and_trends = prices_and_trends if isinstance(prices_and_trends, dict) else {}
    own_ob_ts = first_epoch_sec(minfo.get("_ob_raw_ts"), minfo.get("_ob_ts"), default=None)
    own_ob_q = TimedQuote.from_raw(minfo.get("ob_mid_price"), own_ob_ts, source="ob_mid")
    own_spot_q = TimedQuote.from_raw(
        (p_match or {}).get("price") if isinstance(p_match, dict) else None,
        source="spot",
    )
    if not ((own_ob_q or own_spot_q) and is_usd_compatible_pair(msym)):
        return
    mbase = canonical_base_asset(msym)
    msym_is_eq = has_equity_suffix(msym)
    own_v, own_maker, own_taker, own_hsp = _infer_symbol_venue_and_fees_bps(
        msym, minfo, fee_spec_resolver=fee_spec_resolver
    )
    peer_candidates = [
        (peer_sym, peer_m)
        for peer_sym, peer_m in microstructure.items()
        if peer_sym != msym
        and isinstance(peer_m, dict)
        and has_equity_suffix(peer_sym) == msym_is_eq
        and canonical_base_asset(peer_sym) == mbase
        and is_usd_compatible_pair(peer_sym)
    ]
    peer_candidates.sort(
        key=lambda kv: (0 if (is_usdc_pair(kv[0]) or is_fiat_usd_pair(kv[0])) else 1, str(kv[0]).upper())
    )
    for peer_sym, peer_m in peer_candidates:
        peer_v, peer_maker, peer_taker, peer_hsp = _infer_symbol_venue_and_fees_bps(
            peer_sym, peer_m, fee_spec_resolver=fee_spec_resolver
        )
        if peer_v == own_v:
            continue
        peer_p_dict = casefold_get(prices_and_trends, peer_sym)
        peer_ob_ts = first_epoch_sec(peer_m.get("_ob_raw_ts"), peer_m.get("_ob_ts"), default=None)
        peer_ob_q = TimedQuote.from_raw(peer_m.get("ob_mid_price"), peer_ob_ts, source="ob_mid")
        peer_spot_q = TimedQuote.from_raw(
            peer_p_dict.get("price") if isinstance(peer_p_dict, dict) else None,
            source="spot",
        )
        ob_itv = safe_pos_float(
            resolve_derived_telemetry_intervals().get("orderbook_interval_sec"), default=15.0
        ) or 15.0
        aligned = resolve_aligned_quote_pair(
            own_ob_q,
            peer_ob_q,
            own_spot_q,
            peer_spot_q,
            now_ts=now_ts,
            max_skew_sec=min(4.0, max(2.0, ob_itv * 0.25)),
            max_age_sec=ob_itv * 2.0,
            max_fallback_divergence=0.01,
            max_pair_divergence=0.10,
            max_primary_drift=0.0005,
        )
        if aligned is not None:
            own_q, peer_q = aligned
            arb_bps = quote_spread_bps(own_q, peer_q, decimals=1)
            minfo["cross_venue_peer"] = peer_sym
            minfo["cross_venue_peer_px"] = peer_q.price
            minfo["cross_venue_arb_bps"] = arb_bps
            # Primary edge uses passive maker fees (LIMIT execution does not cross half-spread).
            net_buy_maker_edge = round(peer_maker - (arb_bps + own_maker), 1)
            net_sell_maker_edge = round((arb_bps - own_maker) - (-peer_maker), 1)
            net_buy_taker_edge = round((peer_taker + peer_hsp) - (arb_bps + own_taker + own_hsp), 1)
            net_sell_taker_edge = round((arb_bps - own_taker - own_hsp) - (-peer_taker - peer_hsp), 1)
            minfo["arb_fee_basis"] = "maker"
            minfo["net_buy_edge_vs_peer_bps"] = net_buy_maker_edge
            minfo["net_sell_edge_vs_peer_bps"] = net_sell_maker_edge
            minfo["net_buy_taker_edge_vs_peer_bps"] = net_buy_taker_edge
            minfo["net_sell_taker_edge_vs_peer_bps"] = net_sell_taker_edge
            minfo["best_buy_venue"] = f"{own_v}:{msym}" if net_buy_maker_edge >= 0.0 else f"{peer_v}:{peer_sym}"
            minfo["best_sell_venue"] = f"{own_v}:{msym}" if net_sell_maker_edge >= 0.0 else f"{peer_v}:{peer_sym}"
            break


def _is_unnormalized_zero_oi_whale_snap(snap: Dict[str, Any]) -> bool:
    """Return True if a history snapshot has an unnormalized 0% or 100% whale_long_pct with zero OI."""
    if not isinstance(snap, dict) or snap.get("whale_long_pct") is None:
        return False
    if (safe_pos_float(snap.get("oi_usd"), default=0.0) or 0.0) > 0.0:
        return False
    wl_v = clean_scale(snap.get("whale_long_pct"), default=None, allow_percent=True)
    return wl_v is not None and (wl_v <= 0.0 or wl_v >= 1.0)


def _is_same_cvd_source_bar(
    cur_bar_ts_ms: Optional[int],
    cur_tr: Optional[float],
    cur_cvd: Optional[float],
    cand_snap: Optional[Dict[str, Any]],
) -> bool:
    """Detect when a historical snapshot came from the exact same frozen 5m taker bar (only mark_px jittered)."""
    if not isinstance(cand_snap, dict):
        return False
    cand_bar_ts = normalize_timestamp_ms(cand_snap.get("taker_bar_ts_ms"), default=None)
    if cur_bar_ts_ms is not None and cand_bar_ts is not None:
        return cur_bar_ts_ms == cand_bar_ts
    # Legacy fallback when taker_bar_ts_ms was not yet persisted in cycle history:
    # identical 4-decimal taker_buy_sell_ratio with small same-sign USD drift indicates pure mark_px jitter.
    cand_tr = safe_pos_float(cand_snap.get("taker_buy_sell_ratio"), default=None)
    cand_cvd = safe_float(cand_snap.get("cvd_15m_usd"), None)
    if (
        cur_tr is not None
        and cand_tr is not None
        and abs(cur_tr - cand_tr) <= 1e-6
        and cur_cvd is not None
        and cand_cvd is not None
        and (cur_cvd * cand_cvd) > 0.0
        and abs(cur_cvd - cand_cvd) / max(abs(cur_cvd), abs(cand_cvd), 1.0) <= 0.02
    ):
        return True
    return False


def _resolve_non_static_prev_metric(
    h_list: List[Dict[str, Any]],
    eff_now: float,
    key: str,
    cur_val: Optional[float],
    ref_val: Optional[float],
    *,
    static_tol: float,
    min_diff: float,
) -> Optional[float]:
    """When `ref_val` is nearly identical to `cur_val`, scan recent history (3m-15m) for the last distinct value."""
    is_scale_key = key in ("whale_long_pct", "ob_imbalance")
    if cur_val is not None and ref_val is not None and abs(cur_val - ref_val) < static_tol:
        for cand in reversed(h_list):
            if not isinstance(cand, dict) or (key == "whale_long_pct" and _is_unnormalized_zero_oi_whale_snap(cand)):
                continue
            cand_ts = normalize_epoch_sec(cand.get("ts"), default=0.0) or 0.0
            if cand_ts > 0.0 and 180.0 <= (eff_now - cand_ts) <= 900.0:
                cand_v = (
                    clean_scale(cand.get(key), default=None, allow_percent=True)
                    if is_scale_key
                    else safe_float(cand.get(key), None)
                )
                if cand_v is not None and abs(cur_val - cand_v) >= min_diff:
                    return cand_v
    return ref_val


def evaluate_microstructure_cycle_deltas(
    microstructure: Dict[str, Any],
    history: Optional[Dict[str, Any]] = None,
    *,
    now_ts: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
    """Pure in-memory evaluation of rolling microstructure `cycle_delta` metrics from `history`."""
    mhist: Dict[str, Any] = history if isinstance(history, dict) else {}
    if not isinstance(microstructure, dict) or not microstructure:
        return microstructure if isinstance(microstructure, dict) else {}, mhist, False
    eff_now = resolve_now_ts(now_ts)
    coalesce_symbol_case_variants(microstructure, in_place=True)
    orig_mhist: Dict[str, Any] = dict(mhist)
    mhist_dirty = False

    def _snap_ts(snap: Any) -> float:
        return safe_pos_float(snap.get("ts"), default=0.0) or 0.0 if isinstance(snap, dict) else 0.0

    def _clean_hist_list(raw_seq: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw_seq, list):
            return []
        items: List[Dict[str, Any]] = []
        seen_ts: set[float] = set()
        for x in raw_seq:
            if not isinstance(x, dict):
                continue
            ts_s = normalize_epoch_sec(x.get("ts"))
            if ts_s is None or ts_s > eff_now + 60.0 or ts_s in seen_ts:
                continue
            seen_ts.add(ts_s)
            items.append({**x, "ts": ts_s} if ts_s != x.get("ts") else x)
        items.sort(key=_snap_ts)
        return items

    def _casefold_hist_list(sym_k: str) -> List[Dict[str, Any]]:
        sym_u = str(sym_k).upper()
        combined: List[Any] = []
        for hk, hv in orig_mhist.items():
            if str(hk).upper() == sym_u and isinstance(hv, list):
                combined.extend(hv)
        return _clean_hist_list(combined)

    def _latest_snap_in_age_window(
        seq: List[Dict[str, Any]],
        min_age_s: float,
        max_age_s: float = 7200.0,
        *,
        exclude_zero_oi_whale: bool = False,
    ) -> Optional[Dict[str, Any]]:
        for s in reversed(seq):
            if exclude_zero_oi_whale and _is_unnormalized_zero_oi_whale_snap(s):
                continue
            if min_age_s <= (eff_now - _snap_ts(s)) <= max_age_s:
                return s
        return None

    def _closest_snap_with_metric(
        seq: List[Dict[str, Any]],
        target_age_s: float,
        min_age_s: float,
        max_age_s: float,
        metric_key: str,
    ) -> Optional[float]:
        best_val: Optional[float] = None
        best_err: Optional[float] = None
        for s in seq:
            age_s = eff_now - _snap_ts(s)
            if min_age_s <= age_s <= max_age_s and (v := safe_float(s.get(metric_key), None)) is not None:
                err = abs(age_s - target_age_s)
                if best_err is None or err < best_err:
                    best_err, best_val = err, v
        return best_val

    for msym, minfo in list(microstructure.items()):
        if not isinstance(minfo, dict):
            continue
        cur_ob = clean_scale(minfo.get("ob_imbalance"), default=None, allow_percent=True)
        cur_cvd = safe_float(minfo.get("cvd_15m_usd"), None)
        cur_cvd_5m = safe_float(minfo.get("cvd_5m_usd"), None)
        cur_wl = clean_scale(minfo.get("whale_long_pct"), default=None, allow_percent=True)
        cur_oi = safe_pos_float(minfo.get("oi_usd"), default=None)
        cur_tr = safe_pos_float(minfo.get("taker_buy_sell_ratio"), default=None)
        cur_tr_5m = safe_pos_float(minfo.get("taker_ratio_5m"), default=None)
        cur_fr = safe_float(minfo.get("funding_rate"), None)
        cur_fr_ann = safe_float(minfo.get("funding_annualized_pct"), None)
        cur_basis = safe_float(minfo.get("perp_spot_basis_bps"), None)
        # Realized liquidation aggregates (already merged into minfo by the microstructure collector);
        # persisted per cycle so the 24h history retains the long-liquidation cascade trail for auditing.
        cur_liq_long = safe_nonneg_float(minfo.get("realized_liq_15m_long_usd"), default=None)
        cur_liq_short = safe_nonneg_float(minfo.get("realized_liq_15m_short_usd"), default=None)
        cur_liq_events = safe_nonneg_float(minfo.get("realized_liq_15m_events"), default=None)
        if (
            has_equity_suffix(msym)
            and cur_cvd is None
            and (safe_nonneg_float(minfo.get("taker_buy_vol_usd"), default=0.0) or 0.0) <= 0.0
            and (safe_nonneg_float(minfo.get("taker_sell_vol_usd"), default=0.0) or 0.0) <= 0.0
        ):
            cur_tr = None
            cur_tr_5m = None
            if cur_oi is None:
                cur_wl = None
        cur_bar_ts_ms = normalize_timestamp_ms(
            minfo.get("_taker_bar_ts_ms") or minfo.get("taker_bar_ts_ms"),
            default=None,
        )
        if all(v is None for v in (cur_ob, cur_cvd, cur_cvd_5m, cur_wl, cur_oi, cur_tr, cur_fr, cur_basis)):
            continue
        canon_msym = canonical_display_symbol(msym) or msym
        own_h_list = _casefold_hist_list(canon_msym)
        h_list = own_h_list
        used_variant_hist = False
        if not h_list:
            msym_is_eq_h = has_equity_suffix(canon_msym)
            for ck in cache_symbol_variants(canon_msym, include_base=True):
                if has_equity_suffix(ck) != msym_is_eq_h:
                    continue
                if h_list := _casefold_hist_list(ck):
                    used_variant_hist = True
                    break
        ref_snap: Optional[Dict[str, Any]] = (
            _latest_snap_in_age_window(h_list, 330.0)
            or _latest_snap_in_age_window(h_list, 180.0)
        )
        if ref_snap is None and h_list and 20.0 <= (eff_now - _snap_ts(h_list[0])) <= 7200.0:
            ref_snap = h_list[0]
        if isinstance(ref_snap, dict):
            delta_d: Dict[str, Any] = {"dt_min": round((eff_now - _snap_ts(ref_snap)) / 60.0, 1)}
            if (
                not used_variant_hist
                and cur_ob is not None
                and (p_ob := clean_scale(ref_snap.get("ob_imbalance"), default=None, allow_percent=True)) is not None
            ):
                delta_d["ob_imbalance_delta"] = round(cur_ob - p_ob, 4)
                delta_d["prev_ob_imbalance"] = round(p_ob, 4)
            ref_cvd_raw = safe_float(ref_snap.get("cvd_15m_usd"), None)
            ref_cvd_5m_raw = safe_float(ref_snap.get("cvd_5m_usd"), None)
            ref_bar_ts_ms = normalize_timestamp_ms(ref_snap.get("taker_bar_ts_ms"), default=None)
            same_taker_bar = _is_same_cvd_source_bar(cur_bar_ts_ms, cur_tr, cur_cvd, ref_snap)
            if cur_cvd is not None and same_taker_bar:
                # Never fabricate a 15m lookback disguised under dt_min when no new taker bar arrived.
                p_cvd = cur_cvd
            elif cur_bar_ts_ms is not None and ref_bar_ts_ms is not None:
                p_cvd = ref_cvd_raw
            else:
                p_cvd = _resolve_non_static_prev_metric(
                    h_list, eff_now, "cvd_15m_usd", cur_cvd, ref_cvd_raw,
                    static_tol=0.5, min_diff=0.5,
                )
            if cur_cvd is not None and p_cvd is not None:
                delta_d["cvd_15m_delta_usd"] = round(cur_cvd - p_cvd, 2)
                delta_d["prev_cvd_15m_usd"] = round(p_cvd, 2)
            if cur_cvd_5m is not None:
                p_cvd_5m = cur_cvd_5m if same_taker_bar else ref_cvd_5m_raw
                if p_cvd_5m is not None:
                    delta_d["cvd_5m_delta_usd"] = round(cur_cvd_5m - p_cvd_5m, 2)
                    delta_d["prev_cvd_5m_usd"] = round(p_cvd_5m, 2)
            wl_ref_snap: Optional[Dict[str, Any]] = (
                ref_snap
                if not _is_unnormalized_zero_oi_whale_snap(ref_snap)
                else (
                    _latest_snap_in_age_window(h_list, 180.0, exclude_zero_oi_whale=True)
                    or _latest_snap_in_age_window(h_list, 20.0, exclude_zero_oi_whale=True)
                )
            )
            p_wl = _resolve_non_static_prev_metric(
                h_list,
                eff_now,
                "whale_long_pct",
                cur_wl,
                clean_scale(wl_ref_snap.get("whale_long_pct"), default=None, allow_percent=True)
                if isinstance(wl_ref_snap, dict)
                else None,
                static_tol=1e-5,
                min_diff=1e-4,
            )
            if cur_wl is not None and p_wl is not None:
                delta_d["whale_long_delta_pct"] = round(cur_wl - p_wl, 4)
                delta_d["prev_whale_long_pct"] = round(p_wl, 4)
            if cur_oi is not None and (p_oi := safe_pos_float(ref_snap.get("oi_usd"), default=None)) is not None and p_oi > 0.0:
                l1_oi = safe_pos_float(minfo.get("native_l1_oi_usd"), default=None)
                p_l1_oi = safe_pos_float(ref_snap.get("native_l1_oi_usd"), default=None)
                eff_cur_oi = cur_oi
                eff_p_oi = p_oi
                if (
                    l1_oi is not None
                    and abs(p_oi - l1_oi) / max(p_oi, l1_oi) <= 0.25
                    and abs(cur_oi - p_oi) / max(cur_oi, p_oi) > 0.35
                ):
                    eff_cur_oi = l1_oi
                elif (
                    p_l1_oi is not None
                    and abs(cur_oi - p_l1_oi) / max(cur_oi, p_l1_oi) <= 0.25
                    and abs(cur_oi - p_oi) / max(cur_oi, p_oi) > 0.35
                ):
                    eff_p_oi = p_l1_oi
                oi_d_pct = round(((eff_cur_oi - eff_p_oi) / eff_p_oi) * 100.0, 2)
                if abs(oi_d_pct) <= 80.0:
                    delta_d["oi_delta_pct"] = oi_d_pct
                    delta_d["prev_oi_usd"] = round(eff_p_oi, 2)
            ref_tr_raw = safe_pos_float(ref_snap.get("taker_buy_sell_ratio"), default=None)
            ref_tr_5m_raw = safe_pos_float(ref_snap.get("taker_ratio_5m"), default=None)
            if cur_tr is not None and same_taker_bar:
                p_tr = cur_tr
            elif cur_bar_ts_ms is not None and ref_bar_ts_ms is not None:
                p_tr = ref_tr_raw
            else:
                p_tr = _resolve_non_static_prev_metric(
                    h_list, eff_now, "taker_buy_sell_ratio", cur_tr, ref_tr_raw,
                    static_tol=1e-4, min_diff=0.005,
                )
            if cur_tr is not None and p_tr is not None:
                delta_d["taker_ratio_delta"] = round(cur_tr - p_tr, 4)
                delta_d["prev_taker_ratio"] = round(p_tr, 4)
            if cur_tr_5m is not None:
                p_tr_5m = cur_tr_5m if same_taker_bar else ref_tr_5m_raw
                if p_tr_5m is not None:
                    delta_d["taker_ratio_5m_delta"] = round(cur_tr_5m - p_tr_5m, 4)
                    delta_d["prev_taker_ratio_5m"] = round(p_tr_5m, 4)
            if cur_basis is not None and (p_basis := _closest_snap_with_metric(h_list, 900.0, 480.0, 1800.0, "perp_spot_basis_bps")) is not None:
                b_d15 = round(cur_basis - p_basis, 2) + 0.0
                delta_d["basis_delta_15m_bps"] = b_d15
                minfo["basis_delta_15m_bps"] = b_d15
            def _funding_to_8h_bps(fr_v: Any, fr_ann_v: Any, l1_oi_v: Any) -> Optional[float]:
                ann_f = safe_float(fr_ann_v, None)
                if ann_f is not None:
                    # 8h-equivalent funding in bps: annualized_pct / (3 * 365 / 100) = annualized_pct / 10.95.
                    return ann_f / 10.95
                fr_f = safe_float(fr_v, None)
                if fr_f is None:
                    return None
                has_l1 = (safe_pos_float(l1_oi_v, default=0.0) or 0.0) > 0.0
                return fr_f * 10000.0 * (8.0 if has_l1 else 1.0)

            cur_fr_8h_bps = _funding_to_8h_bps(cur_fr, cur_fr_ann, minfo.get("native_l1_oi_usd"))
            if cur_fr_8h_bps is not None:
                best_fr_bps: Optional[float] = None
                best_fr_err: Optional[float] = None
                for s_fr in h_list:
                    age_s = eff_now - _snap_ts(s_fr)
                    if 2400.0 <= age_s <= 5400.0:
                        cand_fr_bps = _funding_to_8h_bps(
                            s_fr.get("funding_rate"),
                            s_fr.get("funding_annualized_pct"),
                            s_fr.get("native_l1_oi_usd"),
                        )
                        if cand_fr_bps is not None:
                            err_fr = abs(age_s - 3600.0)
                            if best_fr_err is None or err_fr < best_fr_err:
                                best_fr_err, best_fr_bps = err_fr, cand_fr_bps
                if best_fr_bps is not None:
                    f_d1h = round(cur_fr_8h_bps - best_fr_bps, 2) + 0.0
                    f_d1h_ann = round((cur_fr_8h_bps - best_fr_bps) * 10.95, 2) + 0.0
                    delta_d["funding_delta_1h_bps"] = f_d1h
                    delta_d["funding_delta_1h_ann_pct"] = f_d1h_ann
                    minfo["funding_delta_1h_bps"] = f_d1h
                    minfo["funding_delta_1h_ann_pct"] = f_d1h_ann
            if len(delta_d) > 1:
                minfo["cycle_delta"] = delta_d
        stale_case_keys = [hk for hk in list(mhist) if hk != canon_msym and str(hk).upper() == canon_msym.upper()]
        for sk in stale_case_keys:
            mhist.pop(sk, None)
            mhist_dirty = True
        if not own_h_list or (eff_now - _snap_ts(own_h_list[-1])) >= 60.0:
            new_rec: Dict[str, Any] = {"ts": round(eff_now, 2)}
            cur_l1_oi = safe_pos_float(minfo.get("native_l1_oi_usd"), default=None)
            for k_rec, v_rec, dec_r in (
                ("ob_imbalance", cur_ob, 4),
                ("cvd_15m_usd", cur_cvd, 2),
                ("cvd_5m_usd", cur_cvd_5m, 2),
                ("whale_long_pct", cur_wl, 4),
                ("oi_usd", cur_oi, 2),
                ("native_l1_oi_usd", cur_l1_oi, 2),
                ("taker_buy_sell_ratio", cur_tr, 4),
                ("taker_ratio_5m", cur_tr_5m, 4),
                ("funding_rate", cur_fr, 6),
                ("funding_annualized_pct", cur_fr_ann, 4),
                ("perp_spot_basis_bps", cur_basis, 2),
                ("realized_liq_15m_long_usd", cur_liq_long, 0),
                ("realized_liq_15m_short_usd", cur_liq_short, 0),
                ("realized_liq_15m_events", cur_liq_events, 0),
            ):
                if v_rec is not None:
                    new_rec[k_rec] = round(v_rec, dec_r)
            if cur_bar_ts_ms is not None:
                new_rec["taker_bar_ts_ms"] = cur_bar_ts_ms
            mhist[canon_msym] = [x for x in own_h_list if eff_now - _snap_ts(x) <= 14400.0][-89:] + [new_rec]
            mhist_dirty = True
        elif stale_case_keys and canon_msym not in mhist and own_h_list:
            mhist[canon_msym] = [x for x in own_h_list if eff_now - _snap_ts(x) <= 14400.0][-90:]
            mhist_dirty = True
    usd_delta_groups: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for msym, minfo in microstructure.items():
        if isinstance(minfo, dict) and isinstance(minfo.get("cycle_delta"), dict) and is_usd_compatible_pair(msym):
            grp_k = f"EQ:{canonical_base_asset(msym)}" if has_equity_suffix(msym) else canonical_base_asset(msym)
            usd_delta_groups.setdefault(grp_k, []).append((msym, minfo))
    for grp_items in usd_delta_groups.values():
        if len(grp_items) < 2:
            continue
        grp_items.sort(key=lambda kv: (0 if is_usdc_pair(kv[0]) else 1, str(kv[0]).upper()))
        _, prim_m_d = grp_items[0]
        prim_cd = prim_m_d.get("cycle_delta")
        if not isinstance(prim_cd, dict):
            continue
        prim_oi_d = safe_pos_float(prim_m_d.get("oi_usd"), default=None)
        for _, sib_m_d in grp_items[1:]:
            sib_cd = sib_m_d.get("cycle_delta")
            sib_oi_d = safe_pos_float(sib_m_d.get("oi_usd"), default=None)
            if (
                isinstance(sib_cd, dict)
                and prim_oi_d is not None
                and sib_oi_d is not None
                and abs(prim_oi_d - sib_oi_d) / max(prim_oi_d, sib_oi_d) <= 0.05
            ):
                for shared_dk in (
                    "oi_delta_pct", "prev_oi_usd", "cvd_15m_delta_usd", "prev_cvd_15m_usd",
                    "cvd_5m_delta_usd", "prev_cvd_5m_usd",
                    "whale_long_delta_pct", "prev_whale_long_pct", "taker_ratio_delta", "prev_taker_ratio",
                    "taker_ratio_5m_delta", "prev_taker_ratio_5m",
                    "basis_delta_15m_bps", "funding_delta_1h_bps", "funding_delta_1h_ann_pct",
                ):
                    if shared_dk in prim_cd:
                        sib_cd[shared_dk] = prim_cd[shared_dk]
                for shared_mk in ("oi_15m_chg_pct", "basis_delta_15m_bps", "funding_delta_1h_bps", "funding_delta_1h_ann_pct"):
                    if shared_mk in prim_m_d:
                        sib_m_d[shared_mk] = prim_m_d[shared_mk]
    return microstructure, mhist, mhist_dirty


_SIBLING_VP_KEYS: frozenset[str] = frozenset({
    "sec_poc_px", "hvn2_px", "lvn_px", "profile_shape",
    "vah_px", "val_px", "poc_dist_pct", "vah_dist_pct",
    "val_dist_pct", "va_pos_pct", "va_regime", "va_hold_min", "vp_source",
})
_SIBLING_BOTTOM_KEYS: frozenset[str] = frozenset({
    "bottom_structure_6h", "prior_6h_low_px", "recent_1h_low_px",
    "higher_low_vs_prior_pct", "reclaim_above_prior_low_pct",
})


def sibling_structure_presence(
    pinfo: Dict[str, Any],
    sib_pinfo: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, bool]:
    """Return ``(has_own_vp, has_own_bottom)`` for ``pinfo`` before sibling telemetry merge."""
    has_own_vp = pinfo.get("poc_px") is not None
    has_own_bottom = pinfo.get("bottom_structure_6h") is not None
    if not has_own_bottom and isinstance(sib_pinfo, dict) and pinfo.get("chg_6h_pct") is not None:
        p_l15 = safe_pos_float(pinfo.get("low_15m"), default=None)
        p_l24 = safe_pos_float(pinfo.get("low_24h"), default=None)
        s_r1h = safe_pos_float(sib_pinfo.get("recent_1h_low_px"), default=None)
        s_p6h = safe_pos_float(sib_pinfo.get("prior_6h_low_px"), default=None)
        if (p_l15 is not None and s_r1h is not None and s_r1h > p_l15 + 1e-9) or (
            p_l24 is not None
            and s_r1h is not None
            and s_p6h is not None
            and min(s_r1h, s_p6h) < p_l24 - 1e-9
        ):
            has_own_bottom = True
    return has_own_vp, has_own_bottom


def should_skip_sibling_telemetry_key(
    key: str,
    *,
    has_own_vp: bool = False,
    has_own_bottom: bool = False,
) -> bool:
    """Return True when ``key`` belongs to volume-profile or 6h-bottom structure already present on the primary symbol."""
    return (has_own_vp and key in _SIBLING_VP_KEYS) or (has_own_bottom and key in _SIBLING_BOTTOM_KEYS)


def enrich_cross_venue_trends(
    prices_and_trends: Dict[str, Any],
    trends_data: Any,
    kalman_data: Any,
    long_items: Any,
    priceanalysis_data: Any,
    t_trend_map: Any,
    watcher_price_items: Any,
    *,
    allow_network: Optional[bool] = None,
    estimate_t_fn: Optional[Callable[[str], Any]] = None,
) -> None:
    """Enrich every symbol with cross-venue short slopes, Kalman velocity, long trend, Weibull, and 7d range."""
    def _unwrap_items_dict(raw: Any) -> Dict[str, Any]:
        if isinstance(raw, dict):
            return raw["items"] if isinstance(raw.get("items"), dict) else raw
        return {}

    allow_net_flag = None if allow_network is None else _parse_bool_flag(allow_network, False)
    trends_items_map, pa_map = _unwrap_items_dict(trends_data), _unwrap_items_dict(priceanalysis_data)
    long_map = _unwrap_items_dict(long_items)
    pa_root_ts = (
        safe_pos_float(priceanalysis_data.get("timestamp") if isinstance(priceanalysis_data, dict) else None, default=0.0)
        or max(
            (
                safe_pos_float(v.get("timestamp"), default=0.0) or 0.0
                for v in pa_map.values()
                if isinstance(v, dict)
            ),
            default=0.0,
        )
    )
    lt_root_ts = safe_pos_float(long_items.get("timestamp") if isinstance(long_items, dict) else None, default=0.0) or 0.0
    lt_fetch_map = (
        long_items.get("fetchtime")
        if isinstance(long_items, dict) and isinstance(long_items.get("fetchtime"), dict)
        else {}
    )
    pa_cf_keys = {k.casefold(): k for k in pa_map if isinstance(k, str)}
    lt_cf_keys = {k.casefold(): k for k in long_map if isinstance(k, str)}
    disabled_syms = disabled_registry_symbols()

    def _resolve_source_long_trend(
        src_map: Dict[str, Any],
        cf_keys: Dict[str, str],
        cands: Tuple[str, ...],
        root_ts: float,
        *,
        fetchtimes: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], bool, float]:
        if not src_map:
            return None, False, 0.0
        exact_cf = cands[0].casefold() if cands and isinstance(cands[0], str) else ""
        ft_map = fetchtimes if isinstance(fetchtimes, dict) else {}
        ft_cf = {k.casefold(): k for k in ft_map if isinstance(k, str)}
        saw_neutral = False
        neutral_ts = root_ts
        for ck in cands:
            if not ck or not isinstance(ck, str):
                continue
            is_exact = ck.casefold() == exact_cf
            if not is_exact and disabled_syms and ck.upper() in disabled_syms:
                continue
            real_k = ck if ck in src_map else cf_keys.get(ck.casefold())
            if real_k is None:
                continue
            ft_k = real_k if real_k in ft_map else ft_cf.get(real_k.casefold())
            key_ft = (
                normalize_epoch_sec(ft_map.get(ft_k), default=0.0) or 0.0
                if ft_k is not None
                else 0.0
            )
            raw_val = src_map[real_k]
            if raw_val is None or (isinstance(raw_val, list) and raw_val and raw_val[-1] is None):
                saw_neutral = True
                if is_exact and key_ft > neutral_ts:
                    neutral_ts = key_ft
                continue
            parsed = scan_latest_long_trend_value(
                raw_val,
                lambda e: e if e.get("direction") else None,
                stop_on_none=True,
            )
            if isinstance(parsed, dict):
                item_ts = safe_pos_float(parsed.get("timestamp"), default=root_ts) or root_ts
                if not is_exact and saw_neutral and neutral_ts > 0.0 and (item_ts <= 0.0 or neutral_ts - item_ts > 300.0):
                    continue
                return parsed, False, item_ts
        return None, saw_neutral, neutral_ts

    for sym, entry in list((prices_and_trends if isinstance(prices_and_trends, dict) else {}).items()):
        if not isinstance(entry, dict):
            continue
        sym_quotes = compatible_quote_suffixes(sym)
        cand_keys = filter_asset_class_variants(
            sym,
            cache_symbol_variants(sym, include_original=True, include_base=True),
            include_compact_equity=True,
        )
        is_closed_equity = (
            has_equity_suffix(sym)
            and (safe_nonneg_float(entry.get("quote_age_min"), default=0.0) or 0.0) > CLOSED_EQUITY_QUOTE_AGE_MIN
        )
        has_slopes = any(entry.get(k) is not None for k in ("slope_3_7m", "slope_15m", "slope_2_5h"))

        if not has_slopes and not is_closed_equity and trends_items_map:
            for ck in cand_keys[1:]:
                tinfo = casefold_get(trends_items_map, ck)
                if isinstance(tinfo, dict) and apply_short_trend_item(
                    entry, tinfo, require_any_slope=True, allow_price_update=(compatible_quote_suffixes(ck) == sym_quotes)
                ):
                    has_slopes = True
                    break
        if not has_slopes and not is_closed_equity:
            for ck in cand_keys[1:]:
                sib = casefold_get(prices_and_trends, ck)
                if isinstance(sib, dict) and any(sib.get(k) is not None for k in ("slope_3_7m", "slope_15m", "slope_2_5h")):
                    for k_inh in (
                        "slope_90s", "trend_90s", "growth_90s", "slope_3_7m", "trend_3_7m", "growth_3_7m",
                        "slope_15m", "trend_15m", "growth_15m", "slope_2_5h", "trend_2_5h", "growth_2_5h",
                        "gradient_recent_fast", "epsilon", "vol_1h_pct",
                    ):
                        if sib.get(k_inh) is not None and not entry.get(k_inh):
                            entry[k_inh] = sib[k_inh]
                    break

        if safe_pos_float(entry.get("vol_1h_pct"), default=None) is None and trends_items_map:
            for ck in cand_keys:
                if (
                    isinstance(t_vol_info := casefold_get(trends_items_map, ck), dict)
                    and (
                        safe_pos_float(t_vol_info.get("vol_1h_pct"), default=None) is not None
                        or entry.get("vol_1h_pct") is None
                    )
                    and t_vol_info.get("vol_1h_pct") is not None
                ):
                    entry["vol_1h_pct"] = t_vol_info.get("vol_1h_pct")
                    for ak in ("adapt_reentry_pct", "adapt_dca_pct"):
                        if safe_pos_float(entry.get(ak), default=None) is None and t_vol_info.get(ak) is not None:
                            entry[ak] = t_vol_info[ak]
                    if safe_pos_float(entry.get("vol_1h_pct"), default=None) is not None:
                        break

        if isinstance(kalman_data, dict) and isinstance(k_sym := first_variant_dict(kalman_data, cand_keys), dict):
            is_unseeded_cold_kalman = is_unseeded_kalman_state(k_sym)
            cur_is_unseeded = is_unseeded_kalman_state(entry, treat_none_as_unseeded=True)
            if (
                not is_closed_equity
                and cur_is_unseeded
                and (not is_unseeded_cold_kalman or safe_float(entry.get("kalman_vel"), default=None) is None)
            ):
                entry["kalman_vel"], entry["kalman_vel_std"], entry["kalman_trend"] = (
                    k_sym.get("kalman_vel"), k_sym.get("kalman_vel_std"), k_sym.get("kalman_trend")
                )
            cur_vol, k_vol = safe_pos_float(entry.get("vol_1h_pct"), default=None), safe_pos_float(k_sym.get("vol_1h_pct"), default=None)
            vol_matches_kalman = cur_vol is None or (k_vol is not None and abs(cur_vol - k_vol) <= 0.05)
            if cur_vol is None and k_vol is not None:
                entry["vol_1h_pct"] = k_vol
            if vol_matches_kalman:
                for ak in ("adapt_reentry_pct", "adapt_dca_pct"):
                    if entry.get(ak) is None and k_sym.get(ak) is not None:
                        entry[ak] = k_sym[ak]

        if (eff_vol := safe_pos_float(entry.get("vol_1h_pct"), default=None)) is not None:
            calc_re, calc_dca = adaptive_thresholds(eff_vol)
            if calc_re is not None and entry.get("adapt_reentry_pct") is None:
                entry["adapt_reentry_pct"] = calc_re
            if calc_dca is not None and entry.get("adapt_dca_pct") is None:
                entry["adapt_dca_pct"] = calc_dca

        pa_obj, pa_neutral, pa_item_ts = _resolve_source_long_trend(pa_map, pa_cf_keys, cand_keys, pa_root_ts)
        lt_val, lt_neutral, lt_item_ts = _resolve_source_long_trend(
            long_map, lt_cf_keys, cand_keys, lt_root_ts, fetchtimes=lt_fetch_map
        )
        if isinstance(pa_obj, dict) and isinstance(lt_val, dict):
            lt_obj: Optional[Dict[str, Any]] = pa_obj if pa_item_ts >= lt_item_ts else lt_val
        elif isinstance(pa_obj, dict):
            lt_obj = None if (lt_neutral and lt_item_ts > pa_item_ts > 0.0) else pa_obj
        elif isinstance(lt_val, dict):
            lt_obj = None if (pa_neutral and (pa_item_ts >= lt_item_ts or lt_item_ts <= 0.0)) else lt_val
        else:
            lt_obj = None

        if isinstance(lt_obj, dict):
            entry["long_trend_dir"] = lt_obj.get("direction")
            entry["long_trend_hours"] = round(safe_float(lt_obj.get("duration_seconds"), 0.0) / 3600.0, 1)
            entry.pop("long_trend_neutral", None)
            if (est_rem := safe_float(lt_obj.get("estimated_future_hours"), -1.0)) >= 0.0:
                entry["long_trend_est_rem_hours"] = round(est_rem, 1)
            else:
                entry.pop("long_trend_est_rem_hours", None)
        else:
            for k_lt in ("long_trend_dir", "long_trend_hours", "long_trend_est_rem_hours"):
                entry.pop(k_lt, None)
            any_neutral_regime = bool(pa_map or long_map) and all(
                v is None or (isinstance(v, list) and v and v[-1] is None)
                for m in (pa_map, long_map)
                for v in m.values()
            )
            if pa_neutral or lt_neutral or (any_neutral_regime and not has_equity_suffix(sym)):
                entry["long_trend_neutral"] = True
        tt_p_cont: Optional[Dict[str, Any]] = None
        tt = first_variant_dict(t_trend_map, cand_keys) if isinstance(t_trend_map, dict) else None
        if isinstance(tt, dict):
            entry["weibull_median_d"], entry["weibull_p90_d"] = tt.get("median_d"), tt.get("p90_d")
            tt_p_cont = tt.get("p_cont") if isinstance(tt.get("p_cont"), dict) else None
        if (
            not (isinstance(tt, dict) and is_t_cache_entry_fresh(tt, missing_ts_is_fresh=True))
            and callable(estimate_t_fn)
            and (entry.get("weibull_median_d") is None or isinstance(tt, dict))
            and not has_equity_suffix(sym)
            and allow_net_flag is not False
        ):
            try:
                if isinstance(est_tt := estimate_t_fn(sym), dict) and est_tt.get("median_d") is not None:
                    entry["weibull_median_d"], entry["weibull_p90_d"] = est_tt.get("median_d"), est_tt.get("p90_d")
                    tt_p_cont = est_tt.get("p_cont") if isinstance(est_tt.get("p_cont"), dict) else None
                    if isinstance(t_trend_map, dict):
                        t_trend_map[sym] = est_tt
            except Exception:
                pass
        cur_est_rem = safe_float(entry.get("long_trend_est_rem_hours"), default=None)
        if (
            (lt_h := safe_pos_float(entry.get("long_trend_hours"), default=0.0) or 0.0) > 0.0
            and (w_med := safe_pos_float(entry.get("weibull_median_d"), default=None)) is not None
            and (w_p90 := safe_pos_float(entry.get("weibull_p90_d"), default=None)) is not None
            and (cur_est_rem is None or abs(cur_est_rem - lt_h * 0.5) <= 0.15)
        ):
            entry["long_trend_est_rem_hours"] = estimate_remaining_trend_hours(
                lt_h, median_d=w_med, p90_d=w_p90, p_cont=tt_p_cont
            )
        if isinstance(watcher_price_items, dict):
            sym_px_cur = safe_float(entry.get("price"), 0.0)
            for ck in cand_keys:
                cand_ser = casefold_get(watcher_price_items, ck)
                if not isinstance(cand_ser, (list, tuple)) or len(cand_ser) < 2:
                    continue
                last_m_px = safe_float(cand_ser[-1][1], 0.0) if isinstance(cand_ser[-1], (list, tuple)) and len(cand_ser[-1]) > 1 else 0.0
                if ck != sym and (compatible_quote_suffixes(ck) != sym_quotes or _prices_diverged(sym_px_cur, last_m_px)):
                    continue
                w0, w1 = parse_ts_px_row(cand_ser[0]), parse_ts_px_row(cand_ser[-1])
                w_span_ms = (w1[0] - w0[0]) if (w0 is not None and w1 is not None) else -1.0
                is_eq_w7 = has_equity_suffix(sym)
                vals = [safe_float(pt[1], 0.0) for pt in cand_ser if isinstance(pt, (list, tuple)) and len(pt) > 1 and safe_float(pt[1], 0.0) > 0]
                if (
                    not is_eq_w7
                    and w_span_ms >= 5 * 86400 * 1000
                    and sym_px_cur > 0.0
                    and vals
                    and abs(sym_px_cur - vals[-1]) / max(sym_px_cur, vals[-1]) <= 0.01
                    and abs(sym_px_cur - vals[-1]) > 1e-9
                ):
                    vals.append(sym_px_cur)
                dec_7d = 4 if is_eq_w7 else None
                eff_dec_7d = dec_7d if dec_7d is not None else 6
                if "chg_7d_pct" in entry and (
                    is_eq_w7
                    or entry.get("_partial_7d_span_ms") is None
                    or w_span_ms <= safe_float(entry.get("_partial_7d_span_ms"), 0.0)
                ):
                    if (
                        not is_eq_w7
                        and w_span_ms >= 5 * 86400 * 1000
                        and LAST_7D_SPAN_MS_BY_SYM.get(sym.upper(), 0.0) < 5 * 86400 * 1000
                        and sym_px_cur > 0.0
                        and len(vals) >= 2
                        and vals[0] > 0.0
                        and entry.get("high_7d") == round(max(vals), eff_dec_7d)
                        and not _prices_diverged(sym_px_cur, vals[-1])
                    ):
                        entry["chg_7d_pct"] = pct_delta(sym_px_cur, vals[0])
                        entry.pop("is_partial_7d", None)
                        entry.pop("span_7d_hours", None)
                    entry.pop("_partial_7d_span_ms", None)
                    continue
                for k_7d_opt in OPTIONAL_7D_SWING_METRIC_KEYS:
                    entry.pop(k_7d_opt, None)
                entry.update(compute_7d_range_metrics(vals, decimals=dec_7d))
                if 0.0 <= w_span_ms < 5 * 86400 * 1000:
                    entry["_partial_7d_span_ms"] = w_span_ms
                    if not is_eq_w7 and w_span_ms > 0.0 and w0 is not None and w0[0] > 1e11:
                        entry["is_partial_7d"] = True
                        entry["span_7d_hours"] = round(w_span_ms / 3600000.0, 1)
                    else:
                        entry.pop("is_partial_7d", None)
                        entry.pop("span_7d_hours", None)
                else:
                    entry.pop("_partial_7d_span_ms", None)
                    entry.pop("is_partial_7d", None)
                    entry.pop("span_7d_hours", None)
                break


def sync_sibling_symbol_telemetry(
    prices_and_trends: Dict[str, Any],
    microstructure: Dict[str, Any],
    *,
    fee_spec_resolver: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
    now_ts: Optional[float] = None,
    persist_cycle_deltas: bool = False,
    cycle_history: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Pure in-memory cross-venue & sibling symbol synchronization (no disk persistence; collectors own state I/O)."""
    if not isinstance(prices_and_trends, dict):
        prices_and_trends = {}
    if not isinstance(microstructure, dict):
        microstructure = {}
    range_bound_keys = {
        "low_24h", "high_24h", "pos_24h_pct", "dd_24h_high_pct", "bounce_24h_low_pct", "span_24h_pct",
        "low_7d", "high_7d", "pos_7d_pct", "dd_7d_high_pct", "bounce_7d_low_pct", "span_7d_pct",
        "low_15m", "high_15m", "pos_15m_pct", "span_15m_pct", "recent_tape_15m",
        "swing_low_px", "swing_high_px", "major_swing_low_px", "major_swing_high_px",
        "rally_from_swing_low_pct", "pullback_from_swing_high_pct", "rally_from_major_low_pct", "pullback_from_major_high_pct",
        "poc_px", "sec_poc_px", "hvn2_px", "lvn_px", "profile_shape", "vah_px", "val_px", "poc_dist_pct", "vah_dist_pct", "val_dist_pct", "va_pos_pct", "va_regime", "va_hold_min", "vp_source",
        "session_vwap_px", "dist_vs_session_vwap_pct", "session_vwap_sigma_pct", "session_vwap_z", "session_vwap_anchor", "session_extremes", "session_extremes_ref_ms",
        "bottom_structure_6h", "prior_6h_low_px", "recent_1h_low_px", "higher_low_vs_prior_pct", "reclaim_above_prior_low_pct",
    }
    for sym, pinfo in list(prices_and_trends.items()):
        if not isinstance(pinfo, dict):
            continue
        sym_quotes = compatible_quote_suffixes(sym)
        for cand in filter_asset_class_variants(
            sym,
            cache_symbol_variants(sym, include_original=True, include_base=True),
            include_compact_equity=True,
        ):
            if cand == sym:
                continue
            cand_same_quote_family = compatible_quote_suffixes(cand) == sym_quotes
            sib_pinfo = casefold_get(prices_and_trends, cand)
            if isinstance(sib_pinfo, dict):
                p_px, s_px = safe_float(pinfo.get("price"), 0.0), safe_float(sib_pinfo.get("price"), 0.0)
                cand_has_ob = (
                    isinstance(casefold_get(microstructure, cand), dict)
                    and casefold_get(microstructure, cand).get("ob_mid_price") is not None
                )
                sym_has_ob = (
                    isinstance(casefold_get(microstructure, sym), dict)
                    and casefold_get(microstructure, sym).get("ob_mid_price") is not None
                )
                if cand_same_quote_family and s_px > 0.0 and (p_px <= 0.0 or (cand_has_ob and not sym_has_ob and not _prices_diverged(p_px, s_px))):
                    pinfo["price"] = sib_pinfo["price"]
                    p_px = s_px
                px_diverged = (not cand_same_quote_family) or _prices_diverged(p_px, s_px)
                has_own_vp, has_own_bottom = sibling_structure_presence(pinfo, sib_pinfo)
                for k, v in sib_pinfo.items():
                    if v is None or k == "price" or (px_diverged and k in range_bound_keys):
                        continue
                    if should_skip_sibling_telemetry_key(k, has_own_vp=has_own_vp, has_own_bottom=has_own_bottom):
                        continue
                    if k not in pinfo or pinfo.get(k) is None:
                        pinfo[k] = v
                    elif k in ("trend", "growth_coefficient") and pinfo.get(k) in (0, 0.0) and v not in (0, 0.0):
                        pinfo[k] = v
                    elif (
                        not px_diverged
                        and k in ("slope_90s", "growth_90s", "trend_90s", "gradient_recent", "gradient_recent_fast")
                        and abs(safe_float(pinfo.get(k), 0.0)) < 5e-8
                        and abs(safe_float(v, 0.0)) >= 5e-8
                    ):
                        pinfo[k] = v
            sib_micro = casefold_get(microstructure, cand)
            if isinstance(sib_micro, dict) and sib_micro:
                p_px_m = safe_float(pinfo.get("price"), 0.0)
                s_ob_mid = safe_pos_float(sib_micro.get("ob_mid_price"), 0.0) or safe_pos_float(
                    sib_pinfo.get("price") if isinstance(sib_pinfo, dict) else None, 0.0
                )
                micro_px_diverged = (not cand_same_quote_family) or _prices_diverged(p_px_m, s_ob_mid)
                if not isinstance(microstructure.get(sym), dict):
                    microstructure[sym] = {mk: mv for mk, mv in sib_micro.items() if not (micro_px_diverged and mk in _MICRO_PRICE_ANCHOR_KEYS)}
                else:
                    sym_has_own_ob = (
                        microstructure[sym].get("bid_depth_usd") is not None
                        or microstructure[sym].get("ask_depth_usd") is not None
                    )
                    synced_any_micro = False
                    for mk, mv in sib_micro.items():
                        if sym_has_own_ob and mk in MICRO_OB_LOCAL_KEYS:
                            continue
                        if not (micro_px_diverged and mk in _MICRO_PRICE_ANCHOR_KEYS) and mv is not None:
                            if microstructure[sym].get(mk) is None or (
                                mk in ("bid_wall_usd", "ask_wall_usd")
                                and (safe_pos_float(microstructure[sym].get(mk), default=0.0) or 0.0) <= 0.0
                                and (safe_pos_float(mv, default=0.0) or 0.0) > 0.0
                            ):
                                microstructure[sym][mk] = mv
                                synced_any_micro = True
                    if synced_any_micro and sym_has_own_ob:
                        enrich_microstructure_cvd(microstructure[sym], pinfo)
        recalculate_live_price_geometry(pinfo, safe_pos_float(pinfo.get("price"), default=0.0) or 0.0, now_ts=now_ts)

    for msym, minfo in list(microstructure.items()):
        if not isinstance(minfo, dict):
            continue
        msym_quotes = compatible_quote_suffixes(msym)
        p_match = first_variant_dict(
            prices_and_trends,
            filter_asset_class_variants(
                msym,
                cache_symbol_variants(msym, include_original=True, include_base="USD" in msym_quotes, quotes=msym_quotes),
                include_compact_equity=True,
            ),
        )
        enrich_microstructure_cvd(minfo, p_match, now_ts=now_ts)
        if liq_res := compute_liquidation_clusters(p_match, minfo, symbol=msym):
            minfo.update(liq_res)
        elif is_equity_or_tokenized_symbol(msym):
            purge_liquidation_cluster_keys(minfo)
        if isinstance(p_match, dict) and minfo.get("spread_bps") is not None:
            p_match.setdefault("spread_bps", minfo["spread_bps"])
        compute_cross_venue_arb_metrics(
            msym,
            minfo,
            p_match,
            microstructure,
            prices_and_trends,
            fee_spec_resolver=fee_spec_resolver,
            now_ts=now_ts,
        )

    reconcile_sibling_flow_and_liq_regimes(microstructure, prices_and_trends)
    eff_hist = cycle_history if isinstance(cycle_history, dict) else {}
    MicrostructureCycleDeltaEvaluator().evaluate(microstructure, history=eff_hist, now_ts=now_ts)
    return eff_hist


def reconcile_sibling_flow_and_liq_regimes(
    microstructure: Dict[str, Any],
    prices_and_trends: Optional[Dict[str, Any]] = None,
) -> None:
    """Ensure non-diverged USD-family sibling symbols share consistent cross-venue flow, CVD, and liquidation magnet regimes."""
    if not isinstance(microstructure, dict) or len(microstructure) < 2:
        return
    pt_map = prices_and_trends if isinstance(prices_and_trends, dict) else {}
    usd_groups: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for msym, minfo in microstructure.items():
        if isinstance(minfo, dict) and "USD" in compatible_quote_suffixes(msym):
            grp_k = f"EQ:{canonical_base_asset(msym)}" if has_equity_suffix(msym) else canonical_base_asset(msym)
            usd_groups.setdefault(grp_k, []).append((msym, minfo))
    for _, grp in usd_groups.items():
        if len(grp) < 2:
            continue
        grp.sort(
            key=lambda kv: (
                0 if is_usdc_pair(kv[0]) else 1,
                -((safe_nonneg_float(kv[1].get("bid_depth_usd"), 0.0) or 0.0) + (safe_nonneg_float(kv[1].get("ask_depth_usd"), 0.0) or 0.0)),
                str(kv[0]).upper(),
            )
        )
        prim_sym, prim_m = grp[0]
        prim_p_dict = casefold_get(pt_map, prim_sym)
        prim_px = (
            safe_pos_float(prim_m.get("ob_mid_price"), default=None)
            or safe_pos_float(prim_p_dict.get("price") if isinstance(prim_p_dict, dict) else None, default=None)
            or 0.0
        )
        non_div = [
            (s, m)
            for s, m in grp
            if not _prices_diverged(
                prim_px,
                safe_pos_float(m.get("ob_mid_price"), default=None)
                or safe_pos_float((casefold_get(pt_map, s) or {}).get("price") if isinstance(casefold_get(pt_map, s), dict) else None, default=None)
                or 0.0,
            )
        ]
        if len(non_div) < 2:
            continue
        prim_oi_pre = safe_pos_float(prim_m.get("oi_usd"), default=None)
        same_perp_pre = [
            (s, m)
            for s, m in non_div
            if prim_oi_pre is not None
            and (sib_oi := safe_pos_float(m.get("oi_usd"), default=None)) is not None
            and abs(prim_oi_pre - sib_oi) / max(prim_oi_pre, sib_oi) <= 0.05
        ]
        if len(same_perp_pre) >= 2:
            deriv_src_sym, deriv_src_m = max(
                same_perp_pre,
                key=lambda kv: (
                    1 if (safe_pos_float(kv[1].get("native_l1_oi_usd"), default=0.0) or 0.0) > 0.0 else 0,
                    normalize_epoch_sec(kv[1].get("_deriv_ts"), default=0.0) or 0.0,
                    1 if kv[0] == prim_sym else 0,
                ),
            )
            deriv_src_ts = normalize_epoch_sec(deriv_src_m.get("_deriv_ts"), default=0.0) or 0.0
            deriv_src_has_l1 = (safe_pos_float(deriv_src_m.get("native_l1_oi_usd"), default=0.0) or 0.0) > 0.0
            whale_cands = [
                (s, m)
                for s, m in same_perp_pre
                if m.get("taker_buy_sell_ratio") is not None or (normalize_epoch_sec(m.get("_whale_ts"), default=0.0) or 0.0) > 0.0
            ]
            whale_src_sym, whale_src_m = (
                max(
                    whale_cands,
                    key=lambda kv: (normalize_epoch_sec(kv[1].get("_whale_ts"), default=0.0) or 0.0, 1 if kv[0] == prim_sym else 0),
                )
                if whale_cands
                else (None, None)
            )
            whale_src_ts = (normalize_epoch_sec(whale_src_m.get("_whale_ts"), default=0.0) or 0.0) if isinstance(whale_src_m, dict) else 0.0
            for s_k, m_s in same_perp_pre:
                re_enrich_perp = False
                own_deriv_ts = normalize_epoch_sec(m_s.get("_deriv_ts"), default=0.0) or 0.0
                own_has_l1 = (safe_pos_float(m_s.get("native_l1_oi_usd"), default=0.0) or 0.0) > 0.0
                if s_k != deriv_src_sym and (
                    (deriv_src_has_l1 and not own_has_l1)
                    or (deriv_src_has_l1 == own_has_l1 and deriv_src_ts > own_deriv_ts)
                ):
                    for dk in _SHARED_PERP_DERIV_KEYS:
                        if deriv_src_m.get(dk) is not None:
                            m_s[dk] = deriv_src_m[dk]
                    re_enrich_perp = True
                if isinstance(whale_src_m, dict) and s_k != whale_src_sym:
                    own_whale_ts = normalize_epoch_sec(m_s.get("_whale_ts"), default=0.0) or 0.0
                    if (
                        (whale_src_ts > 0.0 and own_whale_ts != whale_src_ts)
                        or (
                            whale_src_m.get("taker_buy_sell_ratio") is not None
                            and m_s.get("taker_buy_sell_ratio") is not None
                            and m_s.get("taker_buy_sell_ratio") != whale_src_m.get("taker_buy_sell_ratio")
                        )
                    ):
                        for wk in _SHARED_PERP_WHALE_KEYS:
                            if whale_src_m.get(wk) is not None:
                                m_s[wk] = whale_src_m[wk]
                        re_enrich_perp = True
                if re_enrich_perp:
                    s_p = casefold_get(pt_map, s_k)
                    p_arg = s_p if isinstance(s_p, dict) else (prim_p_dict if isinstance(prim_p_dict, dict) else None)
                    enrich_microstructure_cvd(m_s, p_arg)
                    if m_s.get("liq_magnet_bias") is not None and isinstance(p_arg, dict):
                        m_s.update(compute_liquidation_clusters(p_arg, m_s, symbol=s_k))
        real_spot_by_venue: Dict[str, Tuple[str, Dict[str, Any], float, Optional[float]]] = {}
        for s_k, m_s in non_div:
            if m_s.get("spot_cvd_source") != "real_spot":
                continue
            loc_c = safe_float(m_s.get("spot_cvd_15m_usd"), default=None)
            if loc_c is None:
                continue
            v_s = mkt_api.infer_symbol_venue(s_k, explicit_venue=m_s.get("venue"), fallback_venue="t212")
            if v_s and v_s not in real_spot_by_venue:
                real_spot_by_venue[v_s] = (s_k, m_s, loc_c, safe_nonneg_float(m_s.get("spot_vol_15m_usd"), default=None))
        if len(real_spot_by_venue) >= 2:
            expected_local_src = "+".join(real_spot_by_venue.keys())
            already_reconciled = all(
                str(item[1].get("agg_spot_cvd_source") or "").strip()
                in (expected_local_src, f"{expected_local_src}+bn_usdt")
                for item in real_spot_by_venue.values()
            )
            if not already_reconciled:
                ext_cvd = 0.0
                ext_vol = 0.0
                ext_tag = ""
                for v_s, (_, m_s, loc_c, loc_v) in real_spot_by_venue.items():
                    raw_agg_src = str(m_s.get("agg_spot_cvd_source") or "").strip()
                    raw_agg_c = safe_float(m_s.get("agg_spot_cvd_15m_usd"), default=None)
                    if raw_agg_c is not None and raw_agg_src in (f"{v_s}+bn_usdt", "usdc+usdt"):
                        ext_cvd = raw_agg_c - loc_c
                        raw_agg_v = safe_nonneg_float(m_s.get("agg_spot_vol_15m_usd"), default=None)
                        if raw_agg_v is not None:
                            ext_vol = max(0.0, raw_agg_v - (loc_v or 0.0))
                        ext_tag = "bn_usdt"
                        break
                tot_agg_cvd = round(sum(item[2] for item in real_spot_by_venue.values()) + ext_cvd, 0)
                has_any_vol = any(item[3] is not None for item in real_spot_by_venue.values()) or ext_vol > 0.0
                tot_agg_vol = (
                    round(sum((item[3] or 0.0) for item in real_spot_by_venue.values()) + ext_vol, 0)
                    if has_any_vol
                    else None
                )
                src_parts = list(real_spot_by_venue.keys()) + (
                    [ext_tag] if ext_tag and ext_tag not in real_spot_by_venue else []
                )
                tot_agg_src = "+".join(src_parts)
                for s_k, m_s, _, _ in real_spot_by_venue.values():
                    m_s["agg_spot_cvd_15m_usd"] = tot_agg_cvd
                    if tot_agg_vol is not None:
                        m_s["agg_spot_vol_15m_usd"] = tot_agg_vol
                    m_s["agg_spot_cvd_source"] = tot_agg_src
                    s_p = casefold_get(pt_map, s_k)
                    enrich_microstructure_cvd(
                        m_s, s_p if isinstance(s_p, dict) else (prim_p_dict if isinstance(prim_p_dict, dict) else None)
                    )
        agg_b = sum(safe_nonneg_float(m_s.get("bid_depth_usd"), 0.0) or 0.0 for _, m_s in non_div)
        agg_a = sum(safe_nonneg_float(m_s.get("ask_depth_usd"), 0.0) or 0.0 for _, m_s in non_div)
        agg_tot = agg_b + agg_a
        if agg_tot > 0.0 and any(m_s.get("_synthetic_spot_cvd") for _, m_s in non_div):
            tb_v = safe_nonneg_float(prim_m.get("taker_buy_vol_usd"), 0.0) or 0.0
            ts_v = safe_nonneg_float(prim_m.get("taker_sell_vol_usd"), 0.0) or 0.0
            agg_ob_net_pct = (agg_b - agg_a) / agg_tot
            p_d = prim_p_dict if isinstance(prim_p_dict, dict) else {}
            has_chg_15m = "chg_15m_pct" in p_d and p_d.get("chg_15m_pct") is not None
            chg_15m = safe_float(p_d.get("chg_15m_pct"), 0.0) or 0.0
            agg_ob_imb = round(agg_b / agg_tot, 4)
            unified_spot_cvd = _compute_synthetic_spot_cvd_15m(
                tot_depth=agg_tot,
                tot_vol=tb_v + ts_v,
                ob_net_pct=agg_ob_net_pct,
                chg_15m=chg_15m,
                has_chg_15m=has_chg_15m,
                cvd_usd=safe_float(prim_m.get("cvd_15m_usd"), 0.0) or 0.0,
            )
            for s_k, m_s in non_div:
                if m_s.get("spot_cvd_source") == "real_spot":
                    continue
                if m_s.get("_synthetic_spot_cvd") or m_s.get("_cross_venue_spot_cvd"):
                    m_s["spot_cvd_15m_usd"] = unified_spot_cvd
                    m_s["_cross_venue_spot_cvd"] = True
                    m_s["spot_cvd_source"] = "est_ob_15m"
                    m_s["_cross_venue_ob_imbalance"] = agg_ob_imb
                    s_p = casefold_get(pt_map, s_k)
                    enrich_microstructure_cvd(m_s, s_p if isinstance(s_p, dict) else (p_d if p_d else None))
            if prim_m.get("spot_cvd_source") != "real_spot":
                prim_m["_cross_venue_spot_cvd"] = True
                if prim_m.get("_synthetic_spot_cvd"):
                    prim_m["spot_cvd_source"] = "est_ob_15m"
            prim_m["_cross_venue_ob_imbalance"] = agg_ob_imb
            enrich_microstructure_cvd(prim_m, p_d if p_d else None)
            if prim_m.get("liq_magnet_bias") is not None and isinstance(prim_p_dict, dict):
                prim_m.update(compute_liquidation_clusters(prim_p_dict, prim_m, symbol=prim_sym))
        prim_mag = prim_m.get("liq_magnet_bias")
        prim_cvd_reg = prim_m.get("cvd_regime")
        if prim_cvd_reg == "spot_absorbing" and any(
            m_s.get("cvd_regime") == "aggressive_market_dumps" for _, m_s in non_div
        ):
            prim_cvd_reg = prim_m["cvd_regime"] = "aggressive_market_dumps"
            if prim_m.get("spot_perp_flow_regime") == "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE":
                prim_m["spot_perp_flow_regime"] = "BALANCED_CROSS_VENUE_FLOW"
        prim_cvd_15m = safe_float(prim_m.get("cvd_15m_usd"), None)
        prim_flow_reg = prim_m.get("spot_perp_flow_regime")
        sp_vals = [safe_float(m_s.get("spot_cvd_15m_usd"), None) for _, m_s in non_div]
        has_pos_sp = any(v is not None and v > 0.0 for v in sp_vals)
        has_neg_sp = any(v is not None and v < 0.0 for v in sp_vals)
        unified_flow_reg = (
            "BALANCED_CROSS_VENUE_FLOW"
            if (has_pos_sp and has_neg_sp)
            or prim_flow_reg == "BALANCED_CROSS_VENUE_FLOW"
            or prim_cvd_reg == "aggressive_market_dumps"
            and prim_flow_reg == "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"
            else prim_flow_reg
        )
        prim_oi_val = safe_pos_float(prim_m.get("oi_usd"), default=None)
        for _, m_sib in non_div:
            sib_oi_val = safe_pos_float(m_sib.get("oi_usd"), default=None)
            if (
                prim_oi_val is not None
                and sib_oi_val is not None
                and abs(prim_oi_val - sib_oi_val) / max(prim_oi_val, sib_oi_val) <= 0.05
            ):
                for shared_oi_k in (
                    "oi_usd", "native_l1_oi_usd", "oi_1h_chg_pct",
                    "perp_spot_basis_bps", "funding_rate", "pred_funding_rate",
                    "predicted_funding_rate", "funding_annualized_pct",
                    "long_liq_usd", "short_liq_usd", "long_liq_deep_usd", "short_liq_deep_usd",
                    "_deriv_ts",
                ):
                    if prim_m.get(shared_oi_k) is not None:
                        m_sib[shared_oi_k] = prim_m[shared_oi_k]
            if prim_mag and m_sib.get("liq_magnet_bias"):
                m_sib["liq_magnet_bias"] = prim_mag
            sib_cvd_15m = safe_float(m_sib.get("cvd_15m_usd"), None)
            same_cvd_sign = (
                prim_cvd_15m is None
                or sib_cvd_15m is None
                or (prim_cvd_15m > 0.0 and sib_cvd_15m > 0.0)
                or (prim_cvd_15m < 0.0 and sib_cvd_15m < 0.0)
                or (prim_cvd_15m == 0.0 and sib_cvd_15m == 0.0)
            )
            if prim_cvd_reg and m_sib.get("cvd_regime") and same_cvd_sign:
                m_sib["cvd_regime"] = prim_cvd_reg
            if unified_flow_reg and m_sib.get("spot_perp_flow_regime") and same_cvd_sign:
                m_sib["spot_perp_flow_regime"] = unified_flow_reg
            if m_sib.get("spot_perp_flow_regime") == "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE":
                m_sib["cvd_regime"] = "spot_absorbing"


def rescale_orderbook_walls_to_price(m_info: Dict[str, Any], target_px: float, ob_mid_px: float) -> float:
    """Rescale orderbook mid price, top-of-book bid/ask, and liquidity walls proportionally to `target_px`."""
    scale_r = target_px / ob_mid_px
    px_dec = _auto_px_decimals(target_px)
    rounded_px = round(target_px, px_dec)
    m_info["ob_mid_price"] = rounded_px
    for k_sc in ("best_bid", "best_ask", "bid_wall_px", "ask_wall_px"):
        if (v_sc := safe_pos_float(m_info.get(k_sc), default=None)) is not None:
            m_info[k_sc] = round(v_sc * scale_r, px_dec)
    return rounded_px


def is_ob_live_and_newer(
    ob_ts_sec: float,
    now_ts: float,
    last_series_pt: Optional[Tuple[float, float]] = None,
    *,
    extra_ts_sec: float = 0.0,
    has_live_cp_point: bool = False,
) -> bool:
    """Return True strictly when `ob_ts_sec` is fresh (`<=60s` old) and at least as new as the live price series."""
    if ob_ts_sec <= 0.0:
        return not has_live_cp_point and extra_ts_sec <= 0.0
    last_ts_s = (normalize_epoch_sec(last_series_pt[0], default=0.0) or 0.0) if last_series_pt is not None else 0.0
    best_series_ts_s = max(safe_pos_float(extra_ts_sec, default=0.0) or 0.0, last_ts_s)
    return -5.0 <= (now_ts - ob_ts_sec) <= 60.0 and (best_series_ts_s <= 0.0 or ob_ts_sec >= best_series_ts_s)


def is_ob_mid_fresher_than_series(
    cur_px: float,
    ob_mid_px: float,
    ob_ts_sec: float,
    now_ts: float,
    last_series_pt: Optional[Tuple[float, float]],
    *,
    is_exact_ob_sym: bool,
    ref_flat_px: Optional[float] = None,
) -> bool:
    """Return True when an exact-symbol orderbook mid price is fresh (`<=60s`) and `>60s` newer than a stalled 24h series tail."""
    _ = ref_flat_px
    if not is_exact_ob_sym or _prices_diverged(cur_px, ob_mid_px):
        return False
    if not (0.0 < ob_ts_sec and -5.0 <= (now_ts - ob_ts_sec) <= 60.0) or last_series_pt is None or last_series_pt[0] <= 0.0:
        return False
    return (ob_ts_sec * 1000.0 - last_series_pt[0]) > 60_000.0


def select_reconciled_spot_or_ob_price(
    cur_px: float,
    ob_mid_px: Optional[float],
    ob_ts_sec: float,
    now_ts: float,
    last_series_pt: Optional[Tuple[float, float]] = None,
    *,
    is_exact_ob_sym: bool = True,
    extra_ts_sec: float = 0.0,
    has_live_cp_point: bool = False,
    allow_sibling_live_mid: bool = False,
) -> Optional[float]:
    """Return `ob_mid_px` strictly when live spot is missing (`<=0`) or `ob_mid_px` is fresh (`<=60s`) and newer than spot/series."""
    if ob_mid_px is None or ob_mid_px <= 0.0:
        return None
    if cur_px <= 0.0:
        if ob_ts_sec > 0.0 and now_ts > 0.0 and ((now_ts - ob_ts_sec) > 300.0 or ob_ts_sec > now_ts + 60.0):
            return None
        return ob_mid_px if (is_exact_ob_sym or allow_sibling_live_mid) else None
    ob_fresh_newer = is_ob_live_and_newer(
        ob_ts_sec, now_ts, last_series_pt, extra_ts_sec=extra_ts_sec, has_live_cp_point=has_live_cp_point
    )
    if (
        (is_exact_ob_sym or allow_sibling_live_mid)
        and ob_fresh_newer
        and abs(cur_px - ob_mid_px) / max(cur_px, ob_mid_px) <= 0.01
    ):
        return ob_mid_px
    if is_ob_mid_fresher_than_series(
        cur_px, ob_mid_px, ob_ts_sec, now_ts, last_series_pt, is_exact_ob_sym=is_exact_ob_sym
    ):
        return ob_mid_px
    return None


def should_rescale_usd_sibling_walls(
    sym_u: str,
    sib_live_px: Optional[float],
    ob_mid: Optional[float],
    ref_px: float,
    *,
    ob_ts: float = 0.0,
    last_pt: Optional[Tuple[float, float]] = None,
    now_ts: float = 0.0,
) -> bool:
    """Return True only when an offline/stale fiat-USD sibling book drifted >1% from live spot without cross-asset divergence."""
    if (
        not is_fiat_usd_pair(sym_u)
        or not sib_live_px
        or sib_live_px <= 0.0
        or ob_mid is None
        or abs(sib_live_px - ob_mid) / max(sib_live_px, ob_mid) <= 0.01
        or _prices_diverged(sib_live_px, ob_mid)
    ):
        return False
    if ob_ts > 0.0 and now_ts > 0.0:
        max_rescale_age = 60.0 if resolve_symbol_identity(sym_u).is_tokenized_equity else 600.0
        if (now_ts - ob_ts) > max_rescale_age or ob_ts > now_ts + 60.0:
            return False
    if 0.0 < ob_ts and last_pt is not None and (ob_ts * 1000.0 - last_pt[0]) > 60_000.0:
        return False
    return not (
        ref_px > 0.0
        and abs(ref_px - ob_mid) / max(ref_px, ob_mid) <= 0.005
        and abs(sib_live_px - ref_px) / max(sib_live_px, ref_px) > 0.01
    )


class MicrostructureEvaluatorBase(TelemetryEvaluatorInterface, ABC):
    """Abstract base contract (Level 2) for orderbook depth, CVD flow, liquidation clusters, and cross-venue evaluators."""

    cls_name = "MicrostructureEvaluatorBase"


class SpotOrderbookPriceReconcilerEvaluator(MicrostructureEvaluatorBase):
    """Concrete evaluator (Level 3) reconciling spot price vs L2 orderbook mid/walls across crypto, tokenized xStocks, and RTH equities."""

    cls_name = "SpotOrderbookPriceReconcilerEvaluator"

    def evaluate(
        self,
        data: Any,
        *,
        symbol: str = "",
        cur_px: float = 0.0,
        is_usd_sym: bool = True,
        is_eq_sym: bool = False,
        is_exact_ob_sym: bool = True,
        ob_ts_sec: float = 0.0,
        now_ts: float = 0.0,
        last_series_pt: Optional[Tuple[float, float]] = None,
        extra_ts_sec: float = 0.0,
        has_live_cp_point: bool = False,
        allow_sibling_live_mid: bool = False,
        cross_venue_collision: bool = False,
        can_rescale_fiat_usd_walls: bool = True,
        **kwargs: Any,
    ) -> Tuple[float, Optional[float], str]:
        m_info = data if isinstance(data, dict) else {}
        ob_mid_m = safe_pos_float(m_info.get("ob_mid_price"), default=None)
        if not is_usd_sym and (not cur_px or cur_px <= 0.0 or _prices_diverged(cur_px, ob_mid_m)):
            for k_strip in _MICRO_PRICE_ANCHOR_KEYS:
                m_info.pop(k_strip, None)
            return cur_px, None, "stripped_non_usd_anchors"
        if is_eq_sym:
            changed = align_equity_orderbook_to_spot(m_info, cur_px)
            return cur_px, None, ("aligned_equity_ob" if changed else "none")
        if is_usd_sym and ob_mid_m is not None and not cross_venue_collision:
            if is_exact_ob_sym or allow_sibling_live_mid:
                adopted_ob_px = select_reconciled_spot_or_ob_price(
                    cur_px,
                    ob_mid_m,
                    ob_ts_sec,
                    now_ts,
                    last_series_pt,
                    is_exact_ob_sym=is_exact_ob_sym,
                    extra_ts_sec=extra_ts_sec,
                    has_live_cp_point=has_live_cp_point,
                    allow_sibling_live_mid=allow_sibling_live_mid,
                )
                if adopted_ob_px is not None:
                    return adopted_ob_px, adopted_ob_px, "adopted_ob_mid"
            ob_age_s = (now_ts - ob_ts_sec) if (ob_ts_sec > 0.0 and now_ts > 0.0) else None
            max_rescale_age = 60.0 if resolve_symbol_identity(symbol).is_tokenized_equity else 300.0
            if (
                can_rescale_fiat_usd_walls
                and (ob_age_s is None or (-60.0 <= ob_age_s <= max_rescale_age))
                and cur_px > 0.0
                and abs(cur_px - ob_mid_m) / max(cur_px, ob_mid_m) > 0.01
                and not _prices_diverged(cur_px, ob_mid_m)
                and is_fiat_usd_pair(symbol)
                and not is_ob_mid_fresher_than_series(
                    cur_px, ob_mid_m, ob_ts_sec, now_ts, last_series_pt, is_exact_ob_sym=is_exact_ob_sym
                )
            ):
                new_px = rescale_orderbook_walls_to_price(m_info, cur_px, ob_mid_m)
                return new_px, None, "rescaled_fiat_walls"
        return cur_px, None, "none"


_SPOT_OB_PRICE_RECONCILER = SpotOrderbookPriceReconcilerEvaluator()


def reconcile_spot_and_orderbook_microstructure(
    symbol: str,
    cur_px: float,
    m_info: Dict[str, Any],
    *,
    is_usd_sym: bool,
    is_eq_sym: bool,
    is_exact_ob_sym: bool,
    ob_ts_sec: float,
    now_ts: float,
    last_series_pt: Optional[Tuple[float, float]] = None,
    extra_ts_sec: float = 0.0,
    has_live_cp_point: bool = False,
    allow_sibling_live_mid: bool = False,
    cross_venue_collision: bool = False,
    can_rescale_fiat_usd_walls: bool = True,
) -> Tuple[float, Optional[float], str]:
    """Pure SSOT reconciliation between live spot/series price and L2 orderbook mid/walls."""
    return _SPOT_OB_PRICE_RECONCILER.evaluate(
        m_info,
        symbol=symbol,
        cur_px=cur_px,
        is_usd_sym=is_usd_sym,
        is_eq_sym=is_eq_sym,
        is_exact_ob_sym=is_exact_ob_sym,
        ob_ts_sec=ob_ts_sec,
        now_ts=now_ts,
        last_series_pt=last_series_pt,
        extra_ts_sec=extra_ts_sec,
        has_live_cp_point=has_live_cp_point,
        allow_sibling_live_mid=allow_sibling_live_mid,
        cross_venue_collision=cross_venue_collision,
        can_rescale_fiat_usd_walls=can_rescale_fiat_usd_walls,
    )


class OrderbookCvdFlowEvaluator(MicrostructureEvaluatorBase):
    """Concrete evaluator (Level 3) for multi-horizon taker flow, synthetic spot CVD, and spot-vs-perp flow regime."""

    cls_name = "OrderbookCvdFlowEvaluator"

    def evaluate(
        self,
        data: Any,
        *,
        now_ts: Optional[float] = None,
        price_info: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        m_info = data if isinstance(data, dict) else {}
        enrich_microstructure_cvd(m_info, price_info)
        return m_info


class LiquidationClusterEvaluator(MicrostructureEvaluatorBase):
    """Concrete evaluator (Level 3) for leverage-tier LONG/SHORT liquidation clusters and structural magnet bias."""

    cls_name = "LiquidationClusterEvaluator"

    def evaluate(
        self,
        data: Any,
        *,
        now_ts: Optional[float] = None,
        micro_info: Optional[Dict[str, Any]] = None,
        symbol: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        p_info = data if isinstance(data, dict) else {}
        return compute_liquidation_clusters(p_info, micro_info, symbol=symbol)


class CrossVenueSiblingArbEvaluator(MicrostructureEvaluatorBase):
    """Concrete evaluator (Level 3) for sibling flow reconciliation and net fee-adjusted cross-venue arbitrage."""

    cls_name = "CrossVenueSiblingArbEvaluator"

    def evaluate(
        self,
        data: Any,
        *,
        now_ts: Optional[float] = None,
        symbol: str = "",
        price_info: Optional[Dict[str, Any]] = None,
        microstructure_map: Optional[Dict[str, Dict[str, Any]]] = None,
        price_trends_map: Optional[Dict[str, Dict[str, Any]]] = None,
        fee_spec_resolver: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        m_info = data if isinstance(data, dict) else {}
        if isinstance(microstructure_map, dict) and isinstance(price_trends_map, dict):
            reconcile_sibling_flow_and_liq_regimes(microstructure_map, price_trends_map)
            if symbol:
                compute_cross_venue_arb_metrics(
                    symbol,
                    m_info,
                    price_info or price_trends_map.get(symbol, {}),
                    microstructure_map,
                    price_trends_map,
                    fee_spec_resolver=fee_spec_resolver,
                    now_ts=now_ts,
                )
        return m_info


class MicrostructureCycleDeltaEvaluator(MicrostructureEvaluatorBase):
    """Concrete evaluator (Level 3) for rolling 5m cycle deltas on orderbook imbalance, CVD, and whale positioning."""

    cls_name = "MicrostructureCycleDeltaEvaluator"

    def evaluate(
        self,
        data: Any,
        *,
        history: Optional[Dict[str, Any]] = None,
        now_ts: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if (
            isinstance(data, dict)
            and isinstance(data.get("microstructure"), dict)
            and history is None
            and ("history" in data or "cycle_history" in data)
        ):
            m_map = data["microstructure"]
            raw_hist = data.get("history") if isinstance(data.get("history"), dict) else data.get("cycle_history")
            eff_hist = raw_hist if isinstance(raw_hist, dict) else {}
        else:
            m_map = data if isinstance(data, dict) else {}
            raw_hist = history if isinstance(history, dict) else kwargs.get("cycle_history")
            eff_hist = raw_hist if isinstance(raw_hist, dict) else {}
        evaluate_microstructure_cycle_deltas(m_map, eff_hist, now_ts=now_ts)
        return m_map


class CrossVenueTrendsEnricherEvaluator(MicrostructureEvaluatorBase):
    """Concrete evaluator (Level 3) enriching symbols with cross-venue short slopes, Kalman velocity, long trend, Weibull, and 7d range."""

    cls_name = "CrossVenueTrendsEnricherEvaluator"

    def evaluate(
        self,
        data: Any,
        *,
        trends_data: Any = None,
        kalman_data: Any = None,
        long_items: Any = None,
        priceanalysis_data: Any = None,
        t_trend_map: Any = None,
        watcher_price_items: Any = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        pt_map = data if isinstance(data, dict) else {}
        enrich_cross_venue_trends(
            pt_map,
            trends_data,
            kalman_data,
            long_items,
            priceanalysis_data,
            t_trend_map,
            watcher_price_items,
        )
        return pt_map


class SiblingSymbolTelemetrySyncEvaluator(MicrostructureEvaluatorBase):
    """Concrete evaluator (Level 3) synchronizing cross-venue & sibling symbol telemetry across Binance, Kraken, Hyperliquid, and T212/xStocks."""

    cls_name = "SiblingSymbolTelemetrySyncEvaluator"

    def evaluate(
        self,
        data: Any,
        *,
        microstructure: Optional[Dict[str, Any]] = None,
        cycle_history: Optional[Dict[str, Any]] = None,
        fee_spec_resolver: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
        now_ts: Optional[float] = None,
        persist_cycle_deltas: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        pt_map, m_map = coerce_dict_maps(data, microstructure)
        raw_hist = cycle_history if isinstance(cycle_history, dict) else kwargs.get("history")
        eff_hist = raw_hist if isinstance(raw_hist, dict) else ({} if not persist_cycle_deltas else None)
        sync_sibling_symbol_telemetry(
            pt_map,
            m_map,
            fee_spec_resolver=fee_spec_resolver,
            now_ts=now_ts,
            persist_cycle_deltas=persist_cycle_deltas,
            cycle_history=eff_hist,
        )
        return pt_map


for _ms_eval_id, _ms_eval_cls in (
    ("micro_orderbook_cvd_flow", OrderbookCvdFlowEvaluator),
    ("micro_liquidation_clusters", LiquidationClusterEvaluator),
    ("micro_cross_venue_sibling_arb", CrossVenueSiblingArbEvaluator),
    ("micro_cycle_delta", MicrostructureCycleDeltaEvaluator),
    ("micro_cross_venue_trends", CrossVenueTrendsEnricherEvaluator),
    ("micro_sibling_symbol_sync", SiblingSymbolTelemetrySyncEvaluator),
    ("micro_spot_ob_reconciler", SpotOrderbookPriceReconcilerEvaluator),
):
    TelemetryEvaluatorFactory.register(_ms_eval_id, _ms_eval_cls)


__all__ = [
    "CrossVenueSiblingArbEvaluator",
    "CrossVenueTrendsEnricherEvaluator",
    "LiquidationClusterEvaluator",
    "MicrostructureCycleDeltaEvaluator",
    "MicrostructureEvaluatorBase",
    "OrderbookCvdFlowEvaluator",
    "SiblingSymbolTelemetrySyncEvaluator",
    "SpotOrderbookPriceReconcilerEvaluator",
    "_LIQ_CLUSTER_KEYS",
    "MICRO_OB_LOCAL_KEYS",
    "_MICRO_PRICE_ANCHOR_KEYS",
    "_blend_structural_liq_anchor",
    "first_variant_dict",
    "_infer_symbol_venue_and_fees_bps",
    "_resolve_non_static_prev_metric",
    "align_equity_orderbook_to_spot",
    "compute_cross_venue_arb_metrics",
    "compute_liquidation_clusters",
    "enrich_cross_venue_trends",
    "enrich_microstructure_cvd",
    "evaluate_microstructure_cycle_deltas",
    "format_agg_spot_cvd_part",
    "format_book_window_cap_tag",
    "format_flow_horizon_parts",
    "format_realized_liq_sources_tag",
    "format_spot_cvd_source_tag",
    "format_spot_volume_rvol_parts",
    "is_ob_live_and_newer",
    "is_ob_mid_fresher_than_series",
    "purge_liquidation_cluster_keys",
    "reconcile_sibling_flow_and_liq_regimes",
    "reconcile_spot_and_orderbook_microstructure",
    "rescale_orderbook_walls_to_price",
    "select_reconciled_spot_or_ob_price",
    "should_rescale_usd_sibling_walls",
    "sync_sibling_symbol_telemetry",
]

