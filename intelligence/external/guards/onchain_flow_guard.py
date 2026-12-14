"""Bitcoin On-Chain Exchange-Inflow Order Guard (GI_ONCHAIN).

Protects BUY orders in 0 ms (passive cachedb read, zero network, NO LLM):
- DOWNSCALE_QTY on BUY when 3-day clean BTC exchange net inflows enter ELEVATED or HIGH territory.
- DOWNSCALE_QTY on BUY while the total USD stablecoin supply shrinks over 7 days.
- Never restricts SELL / exit orders.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from botcore import (
    _parse_bool_flag,
    clean_scale,
    fmt_signed,
    obj_attr,
    resolve_now_ts,
    safe_float,
    safe_pos_float,
)
from intelligence.external.collectors.onchain_flow_collector import (
    OnChainFlowCollector,
    resolve_onchain_flow_max_stale_sec,
)
from intelligence.external.evaluators.onchain_flow_evaluator import (
    OnChainFlowEvalSnapshot,
    is_onchain_snapshot_fresh,
)
from intelligence.internal.guards.guard_decision import (
    GuardDecision,
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
    fetch_guard_snapshot,
)


class OnChainFlowGuard(OrderGuardEvaluatorBase):
    """Downscales BUY orders on heavy BTC exchange net inflows or a shrinking stablecoin supply.

    Uses a single SSOT contract for both freshness (``max_stale_sec``, failing open on missing or stale
    snapshots) and numeric thresholds (the configured z thresholds govern when the z-score is present;
    the pre-computed state label is only a fallback when it is absent). The stablecoin leg is off until
    ``stable_shrink_pct`` is given; when both legs fire, the strictest scale sizes the order. Neither leg
    sizes an order while BTC MVRV is below ``value_zone_mvrv`` (off until given).
    """

    cls_name = "OnChainFlowGuard"
    GUARD_ID = "external_onchain_flow"
    _EMPTY_SNAPSHOT_REASON = "no_onchain_eval_snapshot"

    def __init__(
        self,
        collector: Optional[OnChainFlowCollector] = None,
        inflow_elevated_z: float = 1.0,
        inflow_high_z: float = 2.0,
        inflow_elevated_scale: float = 0.50,
        inflow_high_scale: float = 0.50,
        stable_shrink_pct: Optional[float] = None,
        stable_shrink_scale: float = 0.50,
        value_zone_mvrv: Optional[float] = None,
        max_stale_sec: Optional[float] = None,
    ) -> None:
        super().__init__(collector=collector)
        self.inflow_elevated_z = safe_pos_float(inflow_elevated_z, default=1.0) or 1.0
        self.inflow_high_z = max(self.inflow_elevated_z, safe_pos_float(inflow_high_z, default=2.0) or 2.0)
        self.inflow_elevated_scale = clean_scale(inflow_elevated_scale, default=0.50, min_positive=True, allow_percent=True)
        self.inflow_high_scale = clean_scale(inflow_high_scale, default=0.50, min_positive=True, allow_percent=True)
        self.stable_shrink_pct = safe_float(stable_shrink_pct, default=None)
        self.stable_shrink_scale = clean_scale(stable_shrink_scale, default=0.50, min_positive=True, allow_percent=True)
        self.value_zone_mvrv = safe_pos_float(value_zone_mvrv, default=None)
        self.max_stale_sec = safe_pos_float(max_stale_sec, default=None) or resolve_onchain_flow_max_stale_sec()

    def check(
        self,
        symbol: str,
        side: str,
        snapshot: Optional[Any] = None,
        now: Optional[float] = None,
    ) -> GuardDecision:
        side_norm, early = self._require_buy_sell_side(side)
        if early is not None:
            return early
        if side_norm != "BUY":
            return GuardDecision.allow(guard_name=self.cls_name, reason="sell_exit_unrestricted")

        eff_now = resolve_now_ts(now)
        snap = snapshot
        if snap is None and self.collector is not None:
            snap = fetch_guard_snapshot(self.collector, symbol, now=eff_now, allow_network=False)
        if snap is None:
            return GuardDecision.allow(guard_name=self.cls_name, reason=self._EMPTY_SNAPSHOT_REASON)

        # Single SSOT freshness contract: stale, marked-stale, or corrupt-timestamp snapshots fail open deterministically.
        raw_ts = obj_attr(snap, "ts")
        if raw_ts is None:
            raw_ts = obj_attr(snap, "collected_ts")
        has_ts_key = (
            (isinstance(snap, Mapping) and ("ts" in snap or "collected_ts" in snap))
            or (not isinstance(snap, Mapping) and raw_ts is not None)
        )
        snap_ts = safe_float(raw_ts, default=None)
        marked_stale = _parse_bool_flag(obj_attr(snap, "is_stale"), False)
        if marked_stale or (has_ts_key and not is_onchain_snapshot_fresh(snap, eff_now, self.max_stale_sec)):
            return GuardDecision.allow(
                guard_name=self.cls_name,
                reason="stale_onchain_eval_snapshot",
                snapshot_ts=snap_ts,
                max_stale_sec=self.max_stale_sec,
            )
        return self._evaluate_external_snapshot(side_norm, snap)

    def _evaluate_external_snapshot(
        self,
        side_norm: str,
        snapshot: OnChainFlowEvalSnapshot,
    ) -> GuardDecision:
        if side_norm != "BUY":
            return GuardDecision.allow("OnChainFlowGuard", "sell_exit_unrestricted")

        z_val = safe_float(obj_attr(snapshot, "exchange_flow_zscore"), default=None)
        ef_state = str(obj_attr(snapshot, "exchange_flow_state") or "NEUTRAL").strip().upper()
        stable_pct = safe_float(obj_attr(snapshot, "stablecoin_d7d_pct"), default=None)
        meta = {"exchange_flow_state": ef_state, "exchange_flow_zscore": z_val, "stablecoin_d7d_pct": stable_pct}
        hits = []
        for tier, threshold, scale in (
            ("HIGH", self.inflow_high_z, self.inflow_high_scale),
            ("ELEVATED", self.inflow_elevated_z, self.inflow_elevated_scale),
        ):
            if (z_val >= threshold) if z_val is not None else (ef_state == tier):
                reason = f"{tier.lower()}_btc_exchange_net_inflow"
                hits.append((scale, f"{reason} (z={fmt_signed(z_val)})" if z_val is not None else reason))
                break
        if self.stable_shrink_pct is not None and stable_pct is not None and stable_pct < self.stable_shrink_pct:
            hits.append((self.stable_shrink_scale, f"stablecoin_supply_shrinking (7d={fmt_signed(stable_pct)}%)"))
        mvrv = safe_pos_float(obj_attr(snapshot, "mvrv"), default=None)
        if hits and self.value_zone_mvrv is not None and mvrv is not None and mvrv < self.value_zone_mvrv:
            waived = min(hits, key=lambda hit: hit[0])[1]
            return GuardDecision.allow(
                guard_name="OnChainFlowGuard", reason=f"onchain_value_zone (mvrv={mvrv:.2f}; waived: {waived})", mvrv=mvrv, **meta
            )
        if hits:
            scale, reason = min(hits, key=lambda hit: hit[0])
            return GuardDecision.downscale(guard_name="OnChainFlowGuard", scale=scale, reason=reason, **meta)
        return GuardDecision.allow(guard_name="OnChainFlowGuard", reason=f"onchain_clear (ef={ef_state})", **meta)


def build_onchain_flow_guard(
    margins: Mapping[str, Any],
    *,
    collector: Optional[OnChainFlowCollector] = None,
    max_stale_sec: Optional[float] = None,
) -> OnChainFlowGuard:
    """Single SSOT builder shared by external_order_guard.py and guard_probe_collector.py."""
    return OnChainFlowGuard(
        collector=collector,
        inflow_elevated_z=safe_pos_float(margins.get("onchain_inflow_elevated_z"), default=1.0) or 1.0,
        inflow_high_z=safe_pos_float(margins.get("onchain_inflow_high_z"), default=2.0) or 2.0,
        inflow_elevated_scale=clean_scale(margins.get("onchain_inflow_elevated_scale"), default=0.50, min_positive=True),
        inflow_high_scale=clean_scale(margins.get("onchain_inflow_high_scale"), default=0.50, min_positive=True),
        stable_shrink_pct=safe_float(margins.get("onchain_stable_shrink_pct"), default=None),
        stable_shrink_scale=clean_scale(margins.get("onchain_stable_shrink_scale"), default=0.50, min_positive=True),
        value_zone_mvrv=safe_pos_float(margins.get("onchain_value_zone_mvrv"), default=None),
        max_stale_sec=max_stale_sec,
    )


OrderGuardEvaluatorFactory.register(OnChainFlowGuard.GUARD_ID, OnChainFlowGuard)
