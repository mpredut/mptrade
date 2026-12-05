"""Whale positioning and Open Interest divergence guard.

Guards against buying false breakout rallies fueled only by short-covering (falling OI)
rather than genuine whale capital accumulation (rising OI).
"""

from __future__ import annotations

import math
from typing import Optional

from botcore import (
    _parse_bool_flag,
    clean_scale,
    obj_attr,
    obj_attr_first,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from intelligence.internal.guards.guard_decision import (
    GuardDecision,
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
)
from intelligence.external.collectors.whale_positioning_collector import (
    WhalePositioningCollector,
    WhalePositioningSnapshot,
)


class WhaleDivergenceGuard(OrderGuardEvaluatorBase):
    """Blocks or defers orders when whale positioning or OI flow contradicts the move."""

    cls_name = "WhaleDivergenceGuard"
    GUARD_ID = "external_whale_divergence"
    _EMPTY_SNAPSHOT_REASON = "no_whale_snapshot_data"

    def __init__(
        self,
        collector: Optional[WhalePositioningCollector] = None,
        block_short_covering_fakeout: bool = True,
        block_aggressive_shorting: bool = True,
        block_liquidation_cascade: bool = True,
        severe_cascade_oi_pct: float = -5.0,
        min_taker_ratio: float = 0.75,
        taker_downscale_threshold: float = 0.90,
        taker_downscaled_scale: float = 0.50,
        accumulation_min_oi_1h_pct: float = -1.5,
    ) -> None:
        super().__init__(collector=collector)
        self.block_short_covering_fakeout = _parse_bool_flag(block_short_covering_fakeout, True)
        self.block_aggressive_shorting = _parse_bool_flag(block_aggressive_shorting, True)
        self.block_liquidation_cascade = _parse_bool_flag(block_liquidation_cascade, True)
        cas_val = safe_float(severe_cascade_oi_pct, default=-5.0)
        self.severe_cascade_oi_pct = -abs(cas_val) if cas_val != 0.0 else -5.0
        # OI 1h floor below which crowded whale longs are unwinding (liquidation fuel), not support.
        self.accumulation_min_oi_1h_pct = safe_float(accumulation_min_oi_1h_pct, default=-1.5)
        self.min_taker_ratio = safe_pos_float(min_taker_ratio, default=0.75) or 0.75
        self.taker_downscale_threshold = safe_pos_float(taker_downscale_threshold, default=0.90) or 0.90
        self.taker_downscaled_scale = clean_scale(
            taker_downscaled_scale,
            default=0.50,
            min_positive=True,
            allow_percent=True,
        )

    def _evaluate_external_snapshot(
        self, side_norm: str, snapshot: WhalePositioningSnapshot
    ) -> GuardDecision:
        regime = str(obj_attr_first(snapshot, "divergence_regime", "div_regime") or "neutral").strip().lower()
        oi_1h = safe_float(
            obj_attr_first(snapshot, "open_interest_1h_change_pct", "oi_1h_chg_pct"), default=0.0
        )
        taker_ratio = safe_nonneg_float(obj_attr(snapshot, "taker_buy_sell_ratio"), default=1.0)
        top_long_pct = clean_scale(
            obj_attr_first(snapshot, "top_traders_long_pct", "whale_long_pct"),
            default=0.5,
            allow_percent=True,
        )

        # 1. Buying into a short-covering fakeout (price up, but OI falling: no new whale money and passive taker flow)
        if side_norm == "BUY" and self.block_short_covering_fakeout and regime == "short_covering":
            return GuardDecision.defer(
                guard_name="WhaleDivergenceGuard",
                reason=f"short_covering_fakeout (OI_1h={oi_1h:+.1f}%, no whale accumulation)",
                open_interest_change=oi_1h,
                divergence_regime=regime,
            )

        # 2. Buying into aggressive whale short expansion (price down, but OI expanding: heavy short momentum)
        if side_norm == "BUY" and self.block_aggressive_shorting and regime in ("aggressive_shorting", "short_building"):
            return GuardDecision.defer(
                guard_name="WhaleDivergenceGuard",
                reason=f"aggressive_whale_shorting (OI_1h={oi_1h:+.1f}% expanding down)",
                open_interest_change=oi_1h,
                divergence_regime=regime,
            )

        # 3. Buying into active severe liquidation cascade (falling price, OI crashing <= severe_cascade_oi_pct, weak taker buy)
        if (
            side_norm == "BUY"
            and self.block_liquidation_cascade
            and regime == "long_liquidation"
            and oi_1h <= self.severe_cascade_oi_pct
            and taker_ratio < 0.85
        ):
            return GuardDecision.defer(
                guard_name="WhaleDivergenceGuard",
                reason=f"liquidation_cascade_active (OI_1h={oi_1h:+.1f}%, taker_ratio={taker_ratio:.2f})",
                open_interest_change=oi_1h,
                divergence_regime=regime,
                taker_ratio=taker_ratio,
            )

        # 4. Severe taker selling panic (< min_taker_ratio, heavy market dumping)
        if side_norm == "BUY" and taker_ratio < self.min_taker_ratio:
            return GuardDecision.defer(
                guard_name="WhaleDivergenceGuard",
                reason=f"severe_taker_selling_dominated (taker_ratio={taker_ratio:.2f} < {self.min_taker_ratio:.2f})",
                taker_ratio=taker_ratio,
                divergence_regime=regime,
            )

        # 4b. Moderate taker selling pressure (< taker_downscale_threshold: downscale buy order)
        if (
            side_norm == "BUY"
            and self.taker_downscale_threshold > self.min_taker_ratio
            and taker_ratio < self.taker_downscale_threshold
        ):
            return GuardDecision.downscale(
                guard_name="WhaleDivergenceGuard",
                scale=self.taker_downscaled_scale,
                reason=f"moderate_taker_selling_pressure (taker_ratio={taker_ratio:.2f} < {self.taker_downscale_threshold:.2f})",
                taker_ratio=taker_ratio,
                divergence_regime=regime,
            )

        # 5. Selling into massive whale accumulation, active short squeeze, or long-liquidation capitulation
        if side_norm == "SELL":
            if (
                self.block_liquidation_cascade
                and regime == "long_liquidation"
                and oi_1h <= self.severe_cascade_oi_pct
            ):
                return GuardDecision.defer(
                    guard_name="WhaleDivergenceGuard",
                    reason=f"selling_into_long_liquidation_capitulation (OI_1h={oi_1h:+.1f}%, taker_ratio={taker_ratio:.2f})",
                    open_interest_change=oi_1h,
                    divergence_regime=regime,
                    taker_ratio=taker_ratio,
                )
            # The squeeze/accumulation veto holds only while the buying impulse is alive: the freshest taker
            # ratio (5m, else the 15m ratio) must show net buying that is not fading below its own 1h baseline.
            flow_now = safe_nonneg_float(obj_attr(snapshot, "taker_ratio_5m"), default=taker_ratio)
            flow_base = max(1.0, safe_nonneg_float(obj_attr(snapshot, "taker_ratio_1h"), default=1.0))
            # De-weight crowded whale longs as "support": longs are genuine accumulation only while open
            # interest is NOT unwinding. Falling OI means those longs are closing / being liquidated, so the
            # same whale_long_pct that protected the HYPE dip (3 Dec, OI rising) becomes long-liquidation
            # fuel at a cascade top (BTC 5 Dec, OI -3.4%/1h). Require OI above the unwinding floor for the
            # accumulation veto; the short-squeeze branch (shorts covering) is left untouched.
            longs_accumulating = (
                regime == "accumulation"
                and top_long_pct >= 0.70
                and oi_1h > self.accumulation_min_oi_1h_pct
            )
            if flow_now > flow_base and (
                longs_accumulating
                or (regime in ("short_squeeze", "short_squeeze_primed") and top_long_pct >= 0.50)
            ):
                return GuardDecision.defer(
                    guard_name="WhaleDivergenceGuard",
                    reason=(
                        f"whale_squeeze_or_accumulation_active (regime={regime}, whales {top_long_pct*100:.1f}% long, "
                        f"taker_ratio={taker_ratio:.2f}, impulse={flow_now:.2f} > {flow_base:.2f})"
                    ),
                    open_interest_change=oi_1h,
                    divergence_regime=regime,
                    top_long_pct=top_long_pct,
                    taker_impulse=flow_now,
                    taker_impulse_base=flow_base,
                )
            max_taker_ratio = (1.0 / self.min_taker_ratio) if self.min_taker_ratio > 0 else math.inf
            if taker_ratio > max_taker_ratio:
                return GuardDecision.defer(
                    guard_name="WhaleDivergenceGuard",
                    reason=f"severe_taker_buying_dominated (taker_ratio={taker_ratio:.2f} > {max_taker_ratio:.2f})",
                    taker_ratio=taker_ratio,
                    divergence_regime=regime,
                )
            max_downscale_ratio = (
                (1.0 / self.taker_downscale_threshold)
                if self.taker_downscale_threshold > self.min_taker_ratio > 0
                else math.inf
            )
            if taker_ratio > max_downscale_ratio:
                return GuardDecision.downscale(
                    guard_name="WhaleDivergenceGuard",
                    scale=self.taker_downscaled_scale,
                    reason=f"moderate_taker_buying_pressure (taker_ratio={taker_ratio:.2f} > {max_downscale_ratio:.2f})",
                    taker_ratio=taker_ratio,
                    divergence_regime=regime,
                )

        return GuardDecision.allow(
            guard_name="WhaleDivergenceGuard",
            reason=f"whale_flow_consistent ({regime})",
            divergence_regime=regime,
            top_long_pct=top_long_pct,
        )


OrderGuardEvaluatorFactory.register(WhaleDivergenceGuard.GUARD_ID, WhaleDivergenceGuard)
