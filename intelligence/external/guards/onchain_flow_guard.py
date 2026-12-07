"""Bitcoin On-Chain Exchange-Inflow & Whale Liquidation Order Guard (GI_ONCHAIN).

Protects BUY orders in 0 ms (passive cachedb read, zero network, NO LLM):
- HARD_VETO on BUY when watched Satoshi-era/whale addresses send confirmed BTC to exchanges.
- DOWNSCALE_QTY on BUY when 3-day clean BTC exchange net inflows enter ELEVATED or HIGH drawdown territory.
- Never restricts SELL / exit orders.
"""
from __future__ import annotations

from typing import Optional

from botcore import clean_scale, obj_attr, safe_float, safe_nonneg_float, safe_pos_float
from intelligence.external.collectors.onchain_flow_collector import OnChainFlowCollector
from intelligence.external.evaluators.onchain_flow_evaluator import OnChainFlowEvalSnapshot
from intelligence.internal.guards.guard_decision import (
    GuardDecision,
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
)


class OnChainFlowGuard(OrderGuardEvaluatorBase):
    """Downscales or vetoes BUY orders on confirmed on-chain exchange inflow stress or whale dumps."""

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
    ) -> None:
        super().__init__(collector=collector)
        self.inflow_elevated_z = safe_pos_float(inflow_elevated_z, default=1.0) or 1.0
        self.inflow_high_z = max(self.inflow_elevated_z, safe_pos_float(inflow_high_z, default=2.0) or 2.0)
        self.inflow_elevated_scale = clean_scale(inflow_elevated_scale, default=0.50, min_positive=True, allow_percent=True)
        self.inflow_high_scale = clean_scale(inflow_high_scale, default=0.25, min_positive=True, allow_percent=True)
        self.whale_warn_btc = safe_pos_float(whale_warn_btc, default=50.0) or 50.0
        self.whale_critical_btc = max(self.whale_warn_btc, safe_pos_float(whale_critical_btc, default=250.0) or 250.0)

    def _evaluate_external_snapshot(
        self,
        side_norm: str,
        snapshot: OnChainFlowEvalSnapshot,
    ) -> GuardDecision:
        if side_norm != "BUY":
            return GuardDecision.allow("OnChainFlowGuard", "sell_exit_unrestricted")

        whale_state = str(obj_attr(snapshot, "whale_state") or "CLEAR").strip().upper()
        to_ex_btc = safe_nonneg_float(obj_attr(snapshot, "whale_to_exchange_24h_btc"), default=0.0) or 0.0
        z_val = safe_float(obj_attr(snapshot, "exchange_flow_zscore"), default=None)
        ef_state = str(obj_attr(snapshot, "exchange_flow_state") or "NEUTRAL").strip().upper()

        # 1. Hard veto on confirmed watched-whale -> exchange dump (ignores MIGRATION_NOISE_ONLY)
        if whale_state == "CRITICAL_EXCHANGE_DUMP" or to_ex_btc >= self.whale_critical_btc:
            return GuardDecision.veto(
                guard_name="OnChainFlowGuard",
                reason=f"confirmed_whale_exchange_dump ({to_ex_btc:.1f} BTC -> CEX)",
                whale_state=whale_state,
                whale_to_exchange_24h_btc=to_ex_btc,
            )

        # 2. High 3-day BTC net exchange inflows or whale outflow warning -> aggressive downscale
        if (z_val is not None and z_val >= self.inflow_high_z) or ef_state == "HIGH":
            return GuardDecision.downscale(
                guard_name="OnChainFlowGuard",
                scale=self.inflow_high_scale,
                reason=f"high_btc_exchange_net_inflow (z={z_val:+.2f})" if z_val is not None else "high_btc_exchange_net_inflow",
                exchange_flow_state=ef_state,
                exchange_flow_zscore=z_val,
            )
        if whale_state == "WARNING_OUTFLOW" or to_ex_btc >= self.whale_warn_btc:
            return GuardDecision.downscale(
                guard_name="OnChainFlowGuard",
                scale=self.inflow_high_scale,
                reason=f"whale_outflow_warning ({to_ex_btc:.1f} BTC -> CEX)",
                whale_state=whale_state,
                whale_to_exchange_24h_btc=to_ex_btc,
            )

        # 3. Elevated 3-day BTC net exchange inflows -> moderate downscale
        if (z_val is not None and z_val >= self.inflow_elevated_z) or ef_state == "ELEVATED":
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


OrderGuardEvaluatorFactory.register(OnChainFlowGuard.GUARD_ID, OnChainFlowGuard)
