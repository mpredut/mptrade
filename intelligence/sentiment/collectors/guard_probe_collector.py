"""Pure read-only advisory probe of deterministic order guards (0 ms, zero LLM, zero ntfy).

Allows the autonomous AI executor to inspect what deterministic bot guards (G_PROF, G_QLIMIT2,
GI_WHALE, GI_OBOOK, GI_FUNDING, GI_ONCHAIN, GLLM3) would decide for a candidate order without blocking
execution or emitting side-effect alerts, so the AI can consciously heed or override them.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clean_scale,
    fmt_signed,
    normalize_epoch_sec,
    normalize_side,
    obj_attr,
    profit_diff_pct,
    resolve_now_ts,
    safe_float,
    safe_pos_float,
)
from cachepaths import (
    cache_symbol_variants,
    scoped_cache_symbol_variants,
    is_equity_venue_or_suffix,
    matches_asset_scope,
    normalize_venue_name,
)
from guard_hierarchy import (
    GUARD_REGISTRY,
    _load_margins,
    is_category_bypassed,
    is_intelligence_master_off,
    profit_release_active,
    resolve_effective_bypass_guards,
    resolve_qlimit2_sub_bypasses,
    validate_guard_mode_cfg,
)
from instrument_registry import casefold_get, resolve_symbol_identity
from intelligence.external.collectors.base_collector import (
    get_derivatives_collector,
    get_onchain_flow_collector,
    get_orderbook_collector,
    get_whale_collector,
)
from intelligence.external.guards.funding_crowding_guard import FundingCrowdingGuard
from intelligence.external.guards.onchain_flow_guard import build_onchain_flow_guard
from intelligence.external.guards.orderbook_wall_guard import OrderbookWallGuard
from intelligence.external.guards.whale_divergence_guard import WhaleDivergenceGuard
from intelligence.internal.guards.exhaustion_guard import WeibullExhaustionGuard
from intelligence.internal.guards.guard_decision import (
    BrakeAction,
    fetch_guard_snapshot,
    unpack_guard_decision,
)
from intelligence.internal.guards.parabolic_guard import ParabolicSurgeGuard
from intelligence.internal.state.survival import (
    _read_cached_price_history,
    _resolve_trend_direction,
    _resolve_trend_duration,
    resolve_cached_gaussian_horizon,
)
from intelligence.macro.geopolitical_guard import GeopoliticalShockGuard
from intelligence.macro_sentiment_ssot import (
    is_geopolitical_threat_market_absorbed,
    load_cached_geopolitical_raw_dict,
)
from intelligence.sentiment.collectors.macro_telemetry_collector import (
    load_cached_macro_benchmarks,
)


def _safe_load_margins(margins: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    if isinstance(margins, Mapping) and margins:
        return dict(margins)
    try:
        loaded = _load_margins()
        if isinstance(loaded, Mapping):
            return dict(loaded)
    except Exception:
        pass
    return {}


def _mode_enforced(m: Mapping[str, Any], key: str, *, default_enforced: bool = True) -> bool:
    if key not in m:
        return default_enforced
    try:
        return validate_guard_mode_cfg(m[key], key) == "enforce"
    except Exception:
        return str(m.get(key) or "").strip().lower() == "enforce"


def _is_snapshot_fresh(
    snap: Any,
    ts_keys: tuple[str, ...],
    now_ts: float,
    max_age_sec: float,
) -> bool:
    """Return False only when ``snap`` carries a valid timestamp strictly older than ``max_age_sec``."""
    if max_age_sec <= 0.0 or snap is None:
        return True
    for k in ts_keys:
        raw_t = snap.get(k) if isinstance(snap, Mapping) else obj_attr(snap, k)
        ts_s = normalize_epoch_sec(raw_t, default=None, allow_iso=True)
        if ts_s is not None and ts_s > 0.0:
            return -60.0 <= (now_ts - ts_s) <= max_age_sec
    return True


def _compact_reason(raw_reason: str, max_len: int = 64) -> str:
    txt = " ".join(str(raw_reason or "").split()).strip()
    if len(txt) <= max_len:
        return txt
    return txt[: max_len - 3].rstrip() + "..."


def _record_decision_flag(
    flags: list[dict[str, Any]],
    guard_code: str,
    dec: Any,
    default_reason: str,
) -> float:
    allowed, brake, scale, reason = unpack_guard_decision(dec, default_reason=default_reason)
    if allowed and brake not in (BrakeAction.DEFER_WAIT, BrakeAction.DOWNSCALE_QTY) and scale >= 1.0:
        return 1.0
    action = "VETO" if (not allowed or scale <= 0.0) else "SCALE"
    flags.append({
        "guard": guard_code,
        "action": action,
        "scale": 0.0 if action == "VETO" else round(clean_scale(scale, default=1.0), 3),
        "reason": _compact_reason(reason),
    })
    return 0.0 if action == "VETO" else clean_scale(scale, default=1.0)


def _lookup_symbol_entry(
    mapping: Any,
    venue: str,
    symbol: str,
    *,
    require_venue_match: bool = False,
) -> Optional[dict[str, Any]]:
    if not isinstance(mapping, Mapping) or not mapping:
        return None
    ven = normalize_venue_name(clean_scalar_str(venue) or "")
    sym = clean_scalar_str(symbol) or ""
    if not sym:
        return None
    cands: list[str] = []
    if ven:
        cands.append(f"{ven}:{sym}")
    cands.append(sym)
    for var in scoped_cache_symbol_variants(
        sym, venue=ven, quote_isolated=True, include_original=False, include_base=False
    ):
        if ven:
            cands.append(f"{ven}:{var}")
        cands.append(var)
    for key in cands:
        hit = casefold_get(mapping, key)
        if isinstance(hit, dict):
            if require_venue_match and ven and ":" not in key:
                hit_ven = normalize_venue_name(clean_scalar_str(hit.get("venue")) or "")
                if hit_ven and hit_ven != ven:
                    continue
            return hit
    return None


def probe_deterministic_guards(
    symbol: str,
    side: str,
    price: float,
    *,
    venue: str = "",
    margins: Optional[Mapping[str, Any]] = None,
    microstructure_entry: Optional[Mapping[str, Any]] = None,
    price_info: Optional[Mapping[str, Any]] = None,
    geopolitical_assessment: Optional[Any] = None,
    onchain_snapshot: Optional[Any] = None,
    opposite_fill_px: Optional[float] = None,
    price_history: Optional[list[tuple[float, float]]] = None,
    now_ts: Optional[float] = None,
    allow_disk_cache: bool = True,
    bypass_guards: Any = None,
) -> dict[str, Any]:
    """Dry-run local deterministic guards (0 ms, no LLM, no ntfy) and return all advisory flags.

    Evaluates G_PROF, G_QLIMIT2 (Parabolic + Weibull), GI_WHALE, GI_OBOOK, GI_FUNDING, GI_ONCHAIN, and GLLM3.
    """
    side_u = normalize_side(side)
    sym_s = clean_scalar_str(symbol) or ""
    ven_s = normalize_venue_name(clean_scalar_str(venue) or "")
    px_f = safe_pos_float(price, default=0.0) or 0.0
    eff_now = resolve_now_ts(now_ts)

    base_out: dict[str, Any] = {
        "symbol": sym_s,
        "venue": ven_s,
        "side": side_u,
        "price": px_f,
        "overall": "OK",
        "suggested_scale": 1.0,
        "flags": [],
    }
    if side_u not in ("BUY", "SELL") or not sym_s or px_f <= 0.0:
        return base_out

    m = _safe_load_margins(margins)
    bypassed = resolve_effective_bypass_guards(ven_s, bypass_guards=bypass_guards, margins=m)
    flags: list[dict[str, Any]] = []
    min_scale = 1.0
    sym_ident = resolve_symbol_identity(sym_s)
    is_tokenized_eq = bool(sym_ident.is_tokenized_equity)
    is_tok_or_eq = bool(
        is_tokenized_eq or sym_ident.is_rth_equity or is_equity_venue_or_suffix(sym_s, ven_s)
    )

    # 1. G_PROF: Deterministic profit margin vs last opposite fill
    ref_px = safe_pos_float(opposite_fill_px, default=None)
    side_ref_key = f"{ven_s}_{side_u.lower()}_reference" if ven_s else ""
    ref_mode = clean_scalar_str(
        m.get(side_ref_key) if (side_ref_key and side_ref_key in m) else m.get(f"default_{side_u.lower()}_reference")
    )
    profit_depth: Optional[float] = None
    if ref_px is not None:
        prof_pct = safe_pos_float(m.get(ven_s), default=None) or safe_pos_float(m.get("default"), default=1.15) or 1.15
        diff_pct = profit_diff_pct(side_u, px_f, ref_px)
        profit_depth = diff_pct / prof_pct if prof_pct > 0.0 else None
        if (
            not GUARD_REGISTRY["G_PROF"].is_bypassed(bypassed)
            and (ref_mode or "").lower() != "off"
            and diff_pct < prof_pct
        ):
            ref_lbl = (
                f"{ref_px:.8f}".rstrip("0").rstrip(".")
                if (0.0 < abs(ref_px) < 1e-4 or abs(ref_px) >= 1e6)
                else f"{ref_px:g}"
            )
            flags.append({
                "guard": "G_PROF",
                "action": "VETO",
                "scale": 0.0,
                "reason": f"margin={fmt_signed(diff_pct)}%<{prof_pct:.2f}%(ref={ref_lbl})",
            })
            min_scale = 0.0
    release_active = profit_release_active(side_u, profit_depth, m)
    release_scale = clean_scale(m.get("profit_release_scale"), default=0.50, min_positive=True)

    intel_master_on = not is_intelligence_master_off(m) and _mode_enforced(m, "intelligence_guards_mode")

    # 2. G_QLIMIT2: Parabolic surge & Weibull exhaustion
    _, parabolic_only, weibull_only = resolve_qlimit2_sub_bypasses(bypassed)
    qlimit2_full_bypass = is_category_bypassed("internal", bypassed) or (
        GUARD_REGISTRY["G_QLIMIT2"].is_bypassed(bypassed) and not parabolic_only and not weibull_only
    )
    parabolic_bypassed = qlimit2_full_bypass or parabolic_only
    weibull_bypassed = qlimit2_full_bypass or weibull_only
    if intel_master_on and _mode_enforced(m, "internal_guard_mode") and not qlimit2_full_bypass:
        hist = price_history
        if hist is None and allow_disk_cache and not parabolic_bypassed:
            try:
                hist = _read_cached_price_history(sym_s, window_seconds=7200.0, now=eff_now)
            except Exception:
                hist = None
        if hist and not parabolic_bypassed:
            try:
                p_guard = ParabolicSurgeGuard(
                    surge_threshold_pct=safe_pos_float(m.get("parabolic_surge_pct"), default=15.0) or 15.0,
                    pullback_required_pct=safe_float(m.get("parabolic_pullback_pct"), default=2.0),
                )
                p_dec = p_guard.check(sym_s, side_u, px_f, price_history=hist, now=eff_now)
                min_scale = min(min_scale, _record_decision_flag(flags, "G_QLIMIT2:parabolic", p_dec, "parabolic_surge"))
            except Exception:
                pass

        dur_sec = 0.0
        trend_dir: Optional[str] = None
        p90_d: Optional[float] = None
        med_d: Optional[float] = None
        gauss_h: Optional[float] = None
        if not weibull_bypassed:
            if isinstance(price_info, Mapping):
                lt_h = safe_pos_float(price_info.get("long_trend_hours"), default=None)
                if lt_h is not None:
                    dur_sec = lt_h * 3600.0
                trend_dir = clean_scalar_str(price_info.get("long_trend_dir"))
                p90_d = safe_pos_float(price_info.get("weibull_p90_d"), default=None)
                med_d = safe_pos_float(price_info.get("weibull_median_d"), default=None)
            elif allow_disk_cache:
                try:
                    dur_sec = safe_pos_float(_resolve_trend_duration(sym_s), default=0.0) or 0.0
                    trend_dir = _resolve_trend_direction(sym_s)
                    p90_d, med_d, gauss_h = resolve_cached_gaussian_horizon(sym_s)
                except Exception:
                    pass
        if dur_sec > 0.0 and not weibull_bypassed:
            try:
                e_guard = WeibullExhaustionGuard(
                    default_p90_days=safe_pos_float(m.get("weibull_p90_days"), default=7.0) or 7.0,
                    policy=str(m.get("weibull_exhaustion_policy") or "downscale"),
                    exhausted_scale=clean_scale(m.get("weibull_exhausted_scale"), default=0.25, min_positive=True),
                )
                e_dec = e_guard.check(
                    sym_s,
                    side_u,
                    trend_duration_seconds=dur_sec,
                    p90_days=p90_d,
                    median_days=med_d,
                    trend_direction=trend_dir,
                    gaussian_horizon_days=gauss_h,
                )
                min_scale = min(min_scale, _record_decision_flag(flags, "G_QLIMIT2:weibull", e_dec, "weibull_exhausted"))
            except Exception:
                pass

    # 3. External Microstructure & On-Chain Guards (GI_WHALE, GI_OBOOK, GI_FUNDING, GI_ONCHAIN)
    ext_enabled = (
        intel_master_on
        and _mode_enforced(m, "external_guard_mode")
        and not is_category_bypassed("intelligence", bypassed)
    )
    micro = microstructure_entry if isinstance(microstructure_entry, Mapping) else None
    oi_unwinding_floor = safe_float(m.get("whale_accumulation_min_oi_1h_pct"), default=-1.5)
    whale_snap: Any = None

    def _record_ext_flag(guard_code: str, dec: Any, default_reason: str, *, allow_profit_release: bool = False) -> None:
        nonlocal min_scale
        allowed, brake, scale, reason = unpack_guard_decision(dec, default_reason=default_reason)
        if allow_profit_release and release_active and (not allowed or scale <= 0.0) and brake == BrakeAction.DEFER_WAIT:
            flags.append({
                "guard": guard_code,
                "action": "SCALE",
                "scale": round(release_scale, 3),
                "reason": _compact_reason(f"{reason} (profit_release)"),
            })
            min_scale = min(min_scale, release_scale)
            return
        min_scale = min(min_scale, _record_decision_flag(flags, guard_code, dec, default_reason))

    if (
        ext_enabled
        and not is_tokenized_eq
        and _mode_enforced(m, "whale_guard_mode")
        and not GUARD_REGISTRY["GI_WHALE"].is_bypassed(bypassed)
    ):
        if micro is not None and _is_snapshot_fresh(micro, ("_whale_ts",), eff_now, 3600.0) and (
            micro.get("taker_buy_sell_ratio") is not None
            or micro.get("whale_long_pct") is not None
            or micro.get("top_traders_long_pct") is not None
            or micro.get("divergence_regime") is not None
            or micro.get("div_regime") is not None
        ):
            whale_snap = micro
        elif micro is None and allow_disk_cache:
            try:
                whale_snap = fetch_guard_snapshot(get_whale_collector(), sym_s, now=eff_now, allow_network=False)
            except Exception:
                whale_snap = None
        if whale_snap is not None:
            try:
                w_guard = WhaleDivergenceGuard(
                    severe_cascade_oi_pct=safe_float(m.get("severe_cascade_oi_pct"), default=-5.0),
                    min_taker_ratio=safe_pos_float(m.get("min_taker_ratio"), default=0.75) or 0.75,
                    taker_downscale_threshold=safe_pos_float(m.get("taker_downscale_threshold"), default=0.90) or 0.90,
                    taker_downscaled_scale=clean_scale(m.get("taker_downscaled_scale"), default=0.50, min_positive=True),
                    accumulation_min_oi_1h_pct=oi_unwinding_floor,
                )
                w_dec = w_guard.check(sym_s, side_u, snapshot=whale_snap, now=eff_now)
                _record_ext_flag("GI_WHALE", w_dec, "whale_divergence", allow_profit_release=True)
            except Exception:
                pass

    if (
        ext_enabled
        and _mode_enforced(m, "orderbook_wall_guard_mode")
        and not GUARD_REGISTRY["GI_OBOOK"].is_bypassed(bypassed)
    ):
        ob_snap: Any = None
        if micro is not None:
            if (
                not _parse_bool_flag(micro.get("ob_stale_frozen"), False)
                and _is_snapshot_fresh(micro, ("_ob_raw_ts", "_ob_ts"), eff_now, 1800.0)
                and (
                    micro.get("ob_imbalance") is not None
                    or micro.get("ask_wall_usd") is not None
                    or micro.get("bid_wall_usd") is not None
                )
            ):
                ob_snap = micro
        elif allow_disk_cache:
            try:
                ob_snap = fetch_guard_snapshot(get_orderbook_collector(), sym_s, now=eff_now, allow_network=False)
            except Exception:
                ob_snap = None
        if ob_snap is not None:
            try:
                if side_u == "SELL" and dataclasses.is_dataclass(ob_snap) and obj_attr(ob_snap, "oi_1h_chg_pct") is None:
                    w_oi_src = whale_snap
                    if w_oi_src is None and allow_disk_cache:
                        try:
                            w_oi_src = fetch_guard_snapshot(get_whale_collector(), sym_s, now=eff_now, allow_network=False)
                        except Exception:
                            w_oi_src = None
                    oi_1h = safe_float(obj_attr(w_oi_src, "open_interest_1h_change_pct"), default=None) if w_oi_src is not None else None
                    if oi_1h is not None:
                        ob_snap = dataclasses.replace(ob_snap, oi_1h_chg_pct=oi_1h)
                ob_guard = OrderbookWallGuard(
                    min_buy_imbalance=clean_scale(m.get("min_buy_imbalance"), default=0.25, min_positive=True),
                    max_sell_imbalance=clean_scale(m.get("max_sell_imbalance"), default=0.75, min_positive=True),
                    whale_wall_usd_limit=safe_pos_float(m.get("whale_wall_usd_limit"), default=1_000_000.0) or 1_000_000.0,
                    oi_unwinding_floor_pct=oi_unwinding_floor,
                )
                ob_dec = ob_guard.check(sym_s, side_u, snapshot=ob_snap, now=eff_now)
                _record_ext_flag("GI_OBOOK", ob_dec, "orderbook_wall", allow_profit_release=True)
            except Exception:
                pass

    if (
        ext_enabled
        and not is_tok_or_eq
        and _mode_enforced(m, "funding_guard_mode")
        and not GUARD_REGISTRY["GI_FUNDING"].is_bypassed(bypassed)
    ):
        deriv_snap: Any = None
        if micro is not None and _is_snapshot_fresh(micro, ("_deriv_ts",), eff_now, 3600.0) and micro.get("funding_rate") is not None:
            deriv_snap = micro
        elif micro is None and allow_disk_cache:
            try:
                deriv_snap = fetch_guard_snapshot(get_derivatives_collector(), sym_s, now=eff_now, allow_network=False)
            except Exception:
                deriv_snap = None
        if deriv_snap is not None:
            try:
                f_guard = FundingCrowdingGuard(
                    max_long_funding_rate=safe_pos_float(m.get("funding_max_long_rate"), default=0.0005) or 0.0005,
                    min_short_funding_rate=safe_float(m.get("funding_min_short_rate"), default=-0.0005),
                    crowding_policy=str(m.get("funding_crowding_policy") or "downscale"),
                    crowded_scale=clean_scale(m.get("funding_crowded_scale"), default=0.50, min_positive=True),
                )
                f_dec = f_guard.check(sym_s, side_u, telemetry=deriv_snap, now=eff_now)
                min_scale = min(min_scale, _record_decision_flag(flags, "GI_FUNDING", f_dec, "funding_crowding"))
            except Exception:
                pass

    if (
        ext_enabled
        and not is_tok_or_eq
        and _mode_enforced(m, "onchain_flow_guard_mode", default_enforced=False)
        and not GUARD_REGISTRY["GI_ONCHAIN"].is_bypassed(bypassed)
    ):
        oc_snap: Any = onchain_snapshot
        if oc_snap is None and allow_disk_cache:
            try:
                oc_snap = fetch_guard_snapshot(get_onchain_flow_collector(), sym_s, now=eff_now, allow_network=False)
            except Exception:
                oc_snap = None
        if oc_snap is not None:
            try:
                oc_guard = build_onchain_flow_guard(m)
                oc_dec = oc_guard.check(sym_s, side_u, snapshot=oc_snap, now=eff_now)
                min_scale = min(min_scale, _record_decision_flag(flags, "GI_ONCHAIN", oc_dec, "onchain_flow"))
            except Exception:
                pass

    # 4. GLLM3: Cached Geopolitical Shock Shield (0 ms local cache)
    if (
        intel_master_on
        and _mode_enforced(m, "geopolitical_guard_mode")
        and not is_category_bypassed("llm", bypassed)
        and not GUARD_REGISTRY["GLLM3"].is_bypassed(bypassed)
    ):
        geo_assess = geopolitical_assessment
        if geo_assess is None and allow_disk_cache:
            geo_assess = load_cached_geopolitical_raw_dict()
        if geo_assess is not None and _is_snapshot_fresh(geo_assess, ("ts", "timestamp"), eff_now, 86400.0):
            try:
                market_absorbed = (
                    is_geopolitical_threat_market_absorbed(
                        sym_s,
                        geo_assess,
                        eff_now,
                        load_macro_benchmarks_fn=load_cached_macro_benchmarks,
                    )
                    if allow_disk_cache
                    else False
                )
                g_dec = GeopoliticalShockGuard().check(
                    sym_s, side_u, geo_assess, market_absorbed=market_absorbed
                )
                min_scale = min(min_scale, _record_decision_flag(flags, "GLLM3", g_dec, "geopolitical_shock"))
            except Exception:
                pass

    overall = "OK"
    if any(f["action"] == "VETO" for f in flags):
        overall = "VETO"
    elif flags:
        overall = "SCALE"

    base_out["overall"] = overall
    base_out["suggested_scale"] = round(min_scale, 3)
    base_out["flags"] = flags
    return base_out


def summarize_symbol_guard_advisories(
    tradable_positions: Any,
    prices_and_trends: Any,
    microstructure: Any,
    recent_orders: Any,
    geopolitical_threat: Any,
    *,
    now_ts: Optional[float] = None,
    margins: Optional[Mapping[str, Any]] = None,
    scope: str = "all",
    onchain_snapshot: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Build compact non-blocking deterministic guard probe summaries ONLY for flagged symbols in scope."""
    if not isinstance(tradable_positions, list) or not tradable_positions:
        return []
    m = _safe_load_margins(margins)
    eff_now = resolve_now_ts(now_ts)
    scope_norm = (clean_scalar_str(scope) or "all").lower()
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for pos in tradable_positions:
        if not isinstance(pos, Mapping):
            continue
        sym = clean_scalar_str(pos.get("symbol")) or ""
        ven = normalize_venue_name(clean_scalar_str(pos.get("venue")) or "")
        px = safe_pos_float(pos.get("price"), default=0.0) or 0.0
        if not sym or px <= 0.0:
            continue
        if scope_norm != "all" and not matches_asset_scope(sym, ven, scope_norm):
            continue
        key = (ven, sym)
        if key in seen:
            continue
        seen.add(key)

        pinfo = _lookup_symbol_entry(prices_and_trends, ven, sym)
        minfo = _lookup_symbol_entry(microstructure, ven, sym)
        ro = _lookup_symbol_entry(recent_orders, ven, sym, require_venue_match=True)

        side_results: dict[str, list[dict[str, Any]]] = {}
        for side_u in ("BUY", "SELL"):
            opp_key = "last_sell" if side_u == "BUY" else "last_buy"
            opp_entry = ro.get(opp_key) if isinstance(ro, Mapping) else None
            opp_px = safe_pos_float(
                opp_entry.get("price") if isinstance(opp_entry, Mapping) else pos.get(f"{opp_key}_px"),
                default=None,
            )
            probe = probe_deterministic_guards(
                sym,
                side_u,
                px,
                venue=ven,
                margins=m,
                microstructure_entry=minfo,
                price_info=pinfo,
                geopolitical_assessment=geopolitical_threat,
                onchain_snapshot=onchain_snapshot,
                opposite_fill_px=opp_px,
                now_ts=eff_now,
                allow_disk_cache=False,
            )
            if probe["flags"]:
                side_results[side_u] = probe["flags"]

        if side_results:
            out.append({
                "venue": ven,
                "symbol": sym,
                "price": px,
                "BUY": side_results.get("BUY", []),
                "SELL": side_results.get("SELL", []),
            })
    return out


def format_guard_advisory_line(entry: Mapping[str, Any]) -> str:
    """Format a single flagged instrument's non-blocking guard probe for Section 3C."""
    ven = clean_scalar_str(entry.get("venue")) or ""
    sym = clean_scalar_str(entry.get("symbol")) or ""
    if not sym:
        return ""

    def _fmt_side(flags_list: Any) -> str:
        if not isinstance(flags_list, list) or not flags_list:
            return "OK"
        tokens: list[str] = []
        for f in flags_list:
            if not isinstance(f, Mapping):
                continue
            act = str(f.get("action") or "WARN").upper()
            g = str(f.get("guard") or "GUARD")
            sc = safe_pos_float(f.get("scale"), default=None)
            rsn = _compact_reason(str(f.get("reason") or ""), max_len=64)
            if act == "SCALE" and sc is not None and sc < 1.0:
                tokens.append(f"SCALE({sc:g}x):{g}({rsn})")
            else:
                tokens.append(f"{act}:{g}({rsn})")
        return ", ".join(tokens) if tokens else "OK"

    buy_s = _fmt_side(entry.get("BUY"))
    sell_s = _fmt_side(entry.get("SELL"))
    ven_tag = f"[{ven}] " if ven else ""
    return f"    - {ven_tag}{sym}: BUY={buy_s} | SELL={sell_s}"


__all__ = [
    "format_guard_advisory_line",
    "probe_deterministic_guards",
    "summarize_symbol_guard_advisories",
]
