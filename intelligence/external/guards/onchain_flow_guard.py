"""Bitcoin On-Chain Exchange-Inflow & Whale Liquidation Order Guard (GI_ONCHAIN).

Protects BUY orders in 0 ms (passive cachedb read, zero network, NO LLM):
- HARD_VETO on BUY when watched Satoshi-era/whale addresses send confirmed BTC to exchanges.
- DOWNSCALE_QTY on BUY when 3-day clean BTC exchange net inflows enter ELEVATED or HIGH drawdown territory.
- Never restricts SELL / exit orders.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from botcore import (
    _parse_bool_flag,
    clean_scale,
    obj_attr,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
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
    """Downscales or vetoes BUY orders on confirmed on-chain exchange inflow stress or whale dumps.

    Uses a single SSOT contract for both freshness (``max_stale_sec``, failing open on missing or stale
    snapshots) and numeric thresholds (configured thresholds always govern when numeric metrics are present;
    pre-computed labels are only used as fallback if numeric metrics are absent).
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
        inflow_high_scale: float = 0.25,
        whale_warn_btc: float = 50.0,
        whale_critical_btc: float = 250.0,
        max_stale_sec: Optional[float] = None,
    ) -> None:
        super().__init__(collector=collector)
        self.inflow_elevated_z = safe_pos_float(inflow_elevated_z, default=1.0) or 1.0
        self.inflow_high_z = max(self.inflow_elevated_z, safe_pos_float(inflow_high_z, default=2.0) or 2.0)
        self.inflow_elevated_scale = clean_scale(inflow_elevated_scale, default=0.50, min_positive=True, allow_percent=True)
        self.inflow_high_scale = clean_scale(inflow_high_scale, default=0.25, min_positive=True, allow_percent=True)
        self.whale_warn_btc = safe_pos_float(whale_warn_btc, default=50.0) or 50.0
        self.whale_critical_btc = max(self.whale_warn_btc, safe_pos_float(whale_critical_btc, default=250.0) or 250.0)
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
        snap_gate = snap.get("decision_gate") if isinstance(snap, Mapping) and isinstance(snap.get("decision_gate"), Mapping) else {}
        marked_stale = _parse_bool_flag(obj_attr(snap, "is_stale"), False) or _parse_bool_flag(snap_gate.get("is_stale"), False)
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

        whale_state = str(obj_attr(snapshot, "whale_state") or "CLEAR").strip().upper()
        raw_to_ex = obj_attr(snapshot, "whale_to_exchange_24h_btc")
        to_ex_btc = safe_nonneg_float(raw_to_ex, default=None)
        raw_unconf = obj_attr(snapshot, "whale_unconfirmed_outflow_btc")
        if raw_unconf is None:
            pillars = obj_attr(snapshot, "pillars")
            if not isinstance(pillars, Mapping):
                pillars = obj_attr(snapshot, "filters")
            wh_pillar = pillars.get("whale_liquidation") if isinstance(pillars, Mapping) else None
            wh_metrics = obj_attr(wh_pillar, "metrics") if wh_pillar is not None else None
            if isinstance(wh_metrics, Mapping):
                raw_unconf = wh_metrics.get("unconfirmed_out_btc")
        unconf_out_btc = safe_nonneg_float(raw_unconf, default=0.0) or 0.0
        z_val = safe_float(obj_attr(snapshot, "exchange_flow_zscore"), default=None)
        ef_state = str(obj_attr(snapshot, "exchange_flow_state") or "NEUTRAL").strip().upper()

        # 1. Hard veto ONLY on confirmed watched-whale -> exchange dump meeting THIS guard's critical threshold.
        #    When numeric BTC is present, never allow a stale pre-computed label to override configured thresholds.
        is_confirmed_critical = (
            to_ex_btc >= self.whale_critical_btc
            if to_ex_btc is not None
            else (whale_state == "CRITICAL_EXCHANGE_DUMP")
        )
        if is_confirmed_critical:
            amt_v = to_ex_btc if to_ex_btc is not None else 0.0
            return GuardDecision.veto(
                guard_name="OnChainFlowGuard",
                reason=f"confirmed_whale_exchange_dump ({amt_v:.1f} BTC -> CEX)",
                whale_state=whale_state,
                whale_to_exchange_24h_btc=amt_v,
            )

        # 2. High 3-day BTC net exchange inflows (numeric-first) -> aggressive downscale
        is_high_inflow = (z_val >= self.inflow_high_z) if z_val is not None else (ef_state == "HIGH")
        if is_high_inflow:
            return GuardDecision.downscale(
                guard_name="OnChainFlowGuard",
                scale=self.inflow_high_scale,
                reason=f"high_btc_exchange_net_inflow (z={z_val:+.2f})" if z_val is not None else "high_btc_exchange_net_inflow",
                exchange_flow_state=ef_state,
                exchange_flow_zscore=z_val,
            )

        # 3. Confirmed whale outflow warning or unconfirmed mempool whale outflow -> defensive downscale (never HARD_VETO)
        if to_ex_btc is not None and to_ex_btc >= self.whale_warn_btc:
            return GuardDecision.downscale(
                guard_name="OnChainFlowGuard",
                scale=self.inflow_high_scale,
                reason=f"whale_outflow_warning ({to_ex_btc:.1f} BTC confirmed -> CEX)",
                whale_state=whale_state,
                whale_to_exchange_24h_btc=to_ex_btc,
            )
        if unconf_out_btc >= self.whale_warn_btc:
            return GuardDecision.downscale(
                guard_name="OnChainFlowGuard",
                scale=self.inflow_high_scale,
                reason=f"unconfirmed_whale_outflow_warning ({unconf_out_btc:.1f} BTC unconfirmed)",
                whale_state=whale_state,
                whale_unconfirmed_outflow_btc=unconf_out_btc,
            )
        if to_ex_btc is None and unconf_out_btc <= 0.0 and whale_state == "WARNING_OUTFLOW":
            return GuardDecision.downscale(
                guard_name="OnChainFlowGuard",
                scale=self.inflow_high_scale,
                reason="whale_outflow_warning",
                whale_state=whale_state,
            )

        # 4. Elevated 3-day BTC net exchange inflows (numeric-first) -> moderate downscale
        is_elevated_inflow = (z_val >= self.inflow_elevated_z) if z_val is not None else (ef_state == "ELEVATED")
        if is_elevated_inflow:
            return GuardDecision.downscale(
                guard_name="OnChainFlowGuard",
                scale=self.inflow_elevated_scale,
                reason=f"elevated_btc_exchange_net_inflow (z={z_val:+.2f})" if z_val is not None else "elevated_btc_exchange_net_inflow",
                exchange_flow_state=ef_state,
                exchange_flow_zscore=z_val,
            )

        return GuardDecision.allow(
            guard_name="OnChainFlowGuard",
            reason=f"onchain_clear (ef={ef_state}, whale={whale_state})",
            exchange_flow_state=ef_state,
            exchange_flow_zscore=z_val,
            whale_state=whale_state,
        )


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
        inflow_high_scale=clean_scale(margins.get("onchain_inflow_high_scale"), default=0.25, min_positive=True),
        whale_warn_btc=safe_pos_float(margins.get("onchain_whale_warn_btc"), default=50.0) or 50.0,
        whale_critical_btc=safe_pos_float(margins.get("onchain_whale_critical_btc"), default=250.0) or 250.0,
        max_stale_sec=max_stale_sec,
    )


OrderGuardEvaluatorFactory.register(OnChainFlowGuard.GUARD_ID, OnChainFlowGuard)
