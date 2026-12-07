"""External Market Intelligence Order Guards (GI_OBOOK, GI_WHALE, GI_FUNDING).

Evaluates pre-trade orders against external market microstructure math (NO LLM, 0 ms):
- GI_OBOOK (OrderbookWallGuard): Spot orderbook depth, bid/ask imbalance ratio, and large ask/bid walls.
- GI_WHALE (WhaleDivergenceGuard): Top traders Long/Short ratio, taker volume flow, and OI divergence.
- GI_FUNDING / GI_CROWD (FundingCrowdingGuard): Perpetual derivatives funding rate crowding & squeeze risk.

Executes in 0 ms (reads local cachedb/ telemetry, zero network calls during order placement).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional, Tuple

from botcore import (
    _parse_bool_flag,
    check_cooldown_gate,
    clean_scale,
    clean_scalar_str,
    format_notify_price,
    normalize_side,
    obj_attr,
    resolve_now_ts,
    safe_float,
    safe_pos_float,
)
from cachepaths import clean_symbol_key, is_equity_venue_or_suffix
from guard_hierarchy import (
    GUARD_REGISTRY,
    _load_margins,
    merge_guard_scale,
    preflight_intelligence_guard_entry,
    profit_release_active,
    resolve_cascaded_guard_mode,
    resolve_effective_bypass_guards,
)
from instrument_registry import resolve_symbol_identity
from intelligence.external.collectors.base_collector import (
    _READONLY_COLLECTOR_SINGLETONS,
    get_derivatives_collector,
    get_onchain_flow_collector,
    get_orderbook_collector,
    get_whale_collector,
)
import intelligence.external.guards.funding_crowding_guard as fcg
import intelligence.external.guards.onchain_flow_guard as ofg
import intelligence.external.guards.orderbook_wall_guard as owg
import intelligence.external.guards.whale_divergence_guard as wdg
from intelligence.internal.guards.guard_decision import (
    BrakeAction,
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
    fetch_guard_snapshot,
    normalize_guard_mode,
    tag_defer_wait_reason,
    unpack_guard_decision,
)
import notify_engine.ntfyapi as _ntfyapi

_whale_collector = _READONLY_COLLECTOR_SINGLETONS.get("_whale_collector")
_orderbook_collector = _READONLY_COLLECTOR_SINGLETONS.get("_orderbook_collector")
_derivatives_collector = _READONLY_COLLECTOR_SINGLETONS.get("_derivatives_collector")
_onchain_flow_collector = _READONLY_COLLECTOR_SINGLETONS.get("_onchain_flow_collector")
_MICRO_SHADOW_NOTIFY_COOLDOWN: Dict[Tuple[str, str, str], float] = {}


def check_external_order_guards(
    symbol: str,
    side: str,
    price: float,
    *,
    margins: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
    bypass_guards: Optional[set[str]] = None,
    profit_depth: Optional[float] = None,
) -> Tuple[bool, str, float]:
    """Evaluate external orderbook depth (GI_OBOOK), whale positioning (GI_WHALE), and funding (GI_FUNDING).

    ``profit_depth`` is the SELL profit diff divided by the G_PROF margin threshold (resolved by
    ``profit_guard``). When it reaches ``profit_release_diff_mult``, a GI_WHALE/GI_OBOOK DEFER_WAIT
    veto is downgraded to a partial exit at ``profit_release_scale`` instead of a full block.

    Returns:
        (allowed: bool, reason: str, suggested_scale: float)
    """
    early, order_side, m, bypassed = preflight_intelligence_guard_entry(
        side, margins=margins, load_margins_fn=_load_margins, bypass_guards=bypass_guards
    )
    if early is not None:
        return early

    sym_norm = clean_symbol_key(symbol)

    ext_mode = resolve_cascaded_guard_mode(
        m, "external_guard_mode", optional_keys=frozenset({"external_guard_mode"})
    )
    if ext_mode == "off":
        return True, "external_guards_off", 1.0

    price_f = safe_pos_float(price, 0.0)
    effective_scale, active_reason = 1.0, "ok"
    now_ts = resolve_now_ts(now)
    shadow_notify_enabled = _parse_bool_flag(m.get("shadow_notify"), False)

    release_mult = safe_pos_float(m.get("profit_release_diff_mult"), default=None)
    release_scale = clean_scale(m.get("profit_release_scale"), default=None, min_positive=True)
    depth_f = safe_pos_float(profit_depth, default=None)
    release_active = profit_release_active(order_side, profit_depth, m)

    def _eval_ext_guard(
        mode_key: str,
        guard_id: str,
        collector_fn,
        build_guard,
        kw_name: str,
        log_tag: str,
        notify_key: str,
        *,
        log_scale: bool = False,
        use_brake_value_in_title: bool = False,
        snapshot_enricher=None,
    ) -> Optional[Tuple[bool, str, float]]:
        nonlocal effective_scale, active_reason
        g_mode = resolve_cascaded_guard_mode(
            m, "external_guard_mode", mode_key, optional_keys=frozenset({"external_guard_mode"})
        )
        if g_mode == "off" or GUARD_REGISTRY[guard_id].is_bypassed(bypassed):
            return None
        try:
            snap = fetch_guard_snapshot(collector_fn(), symbol, now=now_ts, allow_network=False)
            if snapshot_enricher is not None and snap is not None:
                snap = snapshot_enricher(snap)
            guard = build_guard()
            dec = guard.check(symbol, order_side, **{kw_name: snap}, now=now_ts)
            d_allowed, d_brake, d_scale, d_reason = unpack_guard_decision(
                dec, default_reason=f"{notify_key}_guard"
            )
            if not d_allowed or d_brake in (BrakeAction.DEFER_WAIT, BrakeAction.DOWNSCALE_QTY) or d_scale < 1.0:
                prefix = f"[{log_tag}_GUARD_SHADOW]" if g_mode == "shadow" else f"[{log_tag}_GUARD_ENFORCE]"
                scale_sfx = f", suggested_scale={d_scale}" if log_scale else ""
                print(f"{prefix} {order_side} {symbol}: {d_reason} (brake={d_brake}{scale_sfx})")
                if g_mode == "shadow" and shadow_notify_enabled:
                    scale_pct = round(d_scale * 100) if d_scale < 1.0 else None
                    action_str = (
                        str(d_brake.value)
                        if use_brake_value_in_title
                        else (f"SCALE {scale_pct}%" if (d_allowed and scale_pct is not None and d_scale > 0.0) else "DEFER")
                    )
                    cd_key = (sym_norm or symbol, order_side, notify_key)
                    if check_cooldown_gate(_MICRO_SHADOW_NOTIFY_COOLDOWN, cd_key, now_ts):
                        try:
                            price_str = f" @ ${format_notify_price(price_f)}" if price_f > 0.0 else ""
                            scale_str = f" (Scale: {scale_pct}%)" if scale_pct is not None else ""
                            _ntfyapi.notify(
                                title=f"\U0001f6e1 [{guard_id}] {action_str} {order_side} {symbol}",
                                body=f"Order: {order_side} {symbol}{price_str}{scale_str}\n{d_reason}",
                                source="order_guard",
                                symbol=symbol,
                            )
                        except Exception:
                            pass
                if g_mode == "enforce":
                    if not d_allowed or d_scale <= 0.0:
                        if (
                            release_active
                            and guard_id in ("GI_WHALE", "GI_OBOOK")
                            and d_brake == BrakeAction.DEFER_WAIT
                        ):
                            print(
                                f"[{log_tag}_GUARD_PROFIT_RELEASE] {order_side} {symbol}: {d_reason} "
                                f"-> partial exit scale={release_scale} "
                                f"(profit_depth={depth_f:.2f}x >= {release_mult:.2f}x)"
                            )
                            effective_scale, active_reason = merge_guard_scale(
                                effective_scale, active_reason, release_scale,
                                f"{d_reason} (profit_release)",
                            )
                            return None
                        return False, tag_defer_wait_reason(d_brake, d_reason), 0.0
                    effective_scale, active_reason = merge_guard_scale(effective_scale, active_reason, d_scale, d_reason)
            return None
        except Exception:
            return None

    # 1. GI_WHALE: Whale Flow & Open Interest Divergence Guard
    if (veto := _eval_ext_guard(
        "whale_guard_mode", "GI_WHALE", get_whale_collector,
        lambda: wdg.WhaleDivergenceGuard(
            severe_cascade_oi_pct=m["severe_cascade_oi_pct"],
            min_taker_ratio=m["min_taker_ratio"],
            taker_downscale_threshold=m["taker_downscale_threshold"],
            taker_downscaled_scale=m["taker_downscaled_scale"],
            accumulation_min_oi_1h_pct=m["whale_accumulation_min_oi_1h_pct"],
        ),
        "snapshot", "WHALE", "whale", use_brake_value_in_title=True,
    )) is not None:
        return veto

    # Bid "support" is cascade fuel while OI unwinds: enrich the orderbook snapshot with the whale OI
    # 1h change (local cache, SELL only) so the wall guard de-weight it symmetrically with GI_WHALE.
    def _enrich_orderbook_oi(snap):
        if order_side != "SELL":
            return snap
        try:
            w_snap = fetch_guard_snapshot(get_whale_collector(), symbol, now=now_ts, allow_network=False)
            oi_1h = safe_float(obj_attr(w_snap, "open_interest_1h_change_pct"), default=None) if w_snap is not None else None
        except Exception:
            oi_1h = None
        return dataclasses.replace(snap, oi_1h_chg_pct=oi_1h) if oi_1h is not None else snap

    # 2. GI_OBOOK: Orderbook Depth & Whale Limit Wall Guard
    if (veto := _eval_ext_guard(
        "orderbook_wall_guard_mode", "GI_OBOOK", get_orderbook_collector,
        lambda: owg.OrderbookWallGuard(
            min_buy_imbalance=m["min_buy_imbalance"],
            max_sell_imbalance=m["max_sell_imbalance"],
            whale_wall_usd_limit=m["whale_wall_usd_limit"],
            oi_unwinding_floor_pct=m["whale_accumulation_min_oi_1h_pct"],
        ),
        "snapshot", "ORDERBOOK", "orderbook", snapshot_enricher=_enrich_orderbook_oi,
    )) is not None:
        return veto

    # 3. GI_FUNDING (GI_CROWD): Perpetual Derivatives Funding Rate Crowding Guard
    if (veto := _eval_ext_guard(
        "funding_guard_mode", "GI_FUNDING", get_derivatives_collector,
        lambda: fcg.FundingCrowdingGuard(
            max_long_funding_rate=m["funding_max_long_rate"],
            min_short_funding_rate=m["funding_min_short_rate"],
            crowding_policy=(clean_scalar_str(m["funding_crowding_policy"]) or "").lower(),
            crowded_scale=m["funding_crowded_scale"],
        ),
        "telemetry", "FUNDING", "funding", log_scale=True,
    )) is not None:
        return veto

    # 4. GI_ONCHAIN: Bitcoin On-Chain Exchange-Inflow & Whale Liquidation Guard (crypto-only, 0 ms cachedb read)
    is_tok_or_eq = bool(
        resolve_symbol_identity(symbol).is_tokenized_equity or is_equity_venue_or_suffix(symbol, "")
    )
    if not is_tok_or_eq and "onchain_flow_guard_mode" in m and (veto := _eval_ext_guard(
        "onchain_flow_guard_mode", "GI_ONCHAIN", get_onchain_flow_collector,
        lambda: ofg.OnChainFlowGuard(
            inflow_elevated_z=m["onchain_inflow_elevated_z"],
            inflow_high_z=m["onchain_inflow_high_z"],
            inflow_elevated_scale=m["onchain_inflow_elevated_scale"],
            inflow_high_scale=m["onchain_inflow_high_scale"],
            whale_warn_btc=m["onchain_whale_warn_btc"],
            whale_critical_btc=m["onchain_whale_critical_btc"],
        ),
        "snapshot", "ONCHAIN", "onchain", log_scale=True, use_brake_value_in_title=True,
    )) is not None:
        return veto

    return True, active_reason if effective_scale < 1.0 else "ok", effective_scale


def is_gi_whale_enforced(bypass_guards: Any = None, *, venue: str = "binance") -> bool:
    """Return True if GI_WHALE is actively enforced and not bypassed in order_guard.conf."""
    if GUARD_REGISTRY["GI_WHALE"].is_bypassed(bypass_guards):
        return False
    try:
        m = _load_margins()
        for mode_key in ("intelligence_guards_mode", "external_guard_mode", "whale_guard_mode"):
            if normalize_guard_mode(m.get(mode_key, "enforce"), default="enforce") != "enforce":
                return False
        bypassed = resolve_effective_bypass_guards(venue, bypass_guards=bypass_guards, margins=m)
        if GUARD_REGISTRY["GI_WHALE"].is_bypassed(bypassed):
            return False
    except Exception:
        pass
    return True


def _is_whale_spread_active(
    bypass_guards: Any = None, *, enforced: Optional[bool] = None, venue: str = "binance"
) -> bool:
    return (
        is_gi_whale_enforced(bypass_guards, venue=venue)
        if enforced is None
        else _parse_bool_flag(enforced, False)
    )


def evaluate_whale_spread_flow(
    symbol: str,
    side: str,
    *,
    bypass_guards: Any = None,
    enforced: Optional[bool] = None,
    venue: str = "binance",
    now: Optional[float] = None,
) -> Tuple[bool, str]:
    """Check if whale taker flow or OI divergence conflicts with initiating a spread round."""
    side_u = normalize_side(side)
    if side_u not in {"BUY", "SELL"}:
        return False, "ok"
    if not _is_whale_spread_active(bypass_guards, enforced=enforced, venue=venue):
        return False, "gi_whale_bypassed_or_off"
    try:
        collector = get_whale_collector()
        if collector is None:
            return False, "no_collector"
        snap = fetch_guard_snapshot(
            collector, symbol, now=resolve_now_ts(now) if now is not None else None, allow_network=False
        )
        if snap is None:
            return False, "no_snapshot"
        ratio = safe_pos_float(obj_attr(snap, "taker_buy_sell_ratio"), 0.0) or 0.0
        raw_oi = obj_attr(snap, "open_interest_1h_change_pct")
        if raw_oi is None:
            raw_oi = obj_attr(snap, "oi_1h_chg_pct")
        oi_pct = safe_float(raw_oi, default=0.0) or 0.0
        raw_reg = clean_scalar_str(obj_attr(snap, "divergence_regime")) or clean_scalar_str(obj_attr(snap, "div_regime"))
        div_regime = (raw_reg or "").lower()
        if side_u == "BUY":
            if 0.0 < ratio < 0.80:
                return True, f"taker_sell_dominance (ratio={ratio:.2f} < 0.80)"
            if div_regime in ("aggressive_shorting", "short_building"):
                return True, f"aggressive_shorting_divergence (OI={oi_pct:+.1f}%)"
        else:
            if ratio > 1.25:
                return True, f"taker_buy_dominance (ratio={ratio:.2f} > 1.25)"
            if div_regime in ("short_squeeze", "short_squeeze_primed"):
                return True, f"short_squeeze_divergence (OI={oi_pct:+.1f}%)"
    except Exception as exc:
        return False, f"error:{exc}"
    return False, "ok"


def resolve_whale_spread_adjustment(
    symbol: str,
    base_adjustment: float,
    *,
    bypass_guards: Any = None,
    enforced: Optional[bool] = None,
    venue: str = "binance",
    now: Optional[float] = None,
) -> float:
    """Widen grid quote adjustment when moderate taker flow pressure exists."""
    if not _is_whale_spread_active(bypass_guards, enforced=enforced, venue=venue):
        return base_adjustment
    try:
        collector = get_whale_collector()
        if collector is not None:
            snap = fetch_guard_snapshot(collector, symbol, now=resolve_now_ts(now) if now is not None else None, allow_network=False)
            ratio = (safe_pos_float(obj_attr(snap, "taker_buy_sell_ratio"), 0.0) or 0.0) if snap is not None else 0.0
            if ratio > 0.0 and (ratio < 0.90 or ratio > (1.0 / 0.90)):
                base_f = safe_float(base_adjustment, default=None)
                if base_f is not None:
                    return base_f * 1.5
    except Exception:
        pass
    return base_adjustment




class ExternalOrderGuardsEvaluator(OrderGuardEvaluatorBase):
    """Concrete evaluator (Level 3) for external microstructure guards (GI_WHALE, GI_OBOOK, GI_FUNDING)."""

    cls_name = "ExternalOrderGuardsEvaluator"
    GUARD_ID = "external_order_guards"

    def evaluate(self, *args: Any, **kwargs: Any) -> Tuple[bool, str, float]:
        return check_external_order_guards(*args, **kwargs)


OrderGuardEvaluatorFactory.register(ExternalOrderGuardsEvaluator.GUARD_ID, ExternalOrderGuardsEvaluator)

