"""Order book depth imbalance and whale limit wall guard.

Prevents buying directly into massive whale sell walls (resistance) or selling directly
into massive whale buy walls (support).

A wall vetoes only when it is whale-sized (``whale_wall_usd_limit``) AND dominates the opposing
wall of the same snapshot by the depth imbalance bound (``max_sell_imbalance``): a bid wall
vetoes a SELL when ``bid_wall / (bid_wall + ask_wall)`` exceeds it, an ask wall vetoes a BUY
when ``ask_wall / (bid_wall + ask_wall)`` exceeds it. Comparing both walls of one snapshot keeps
the test scale-free: venue-aggregated price buckets (e.g. Hyperliquid ``nSigFigs`` zones) inflate
both sides alike, so smooth normal depth no longer vetoes on size alone. A genuine whale wall --
even one hidden across many small orders stacked at one price -- still inflates its own bucket
over the opposing one and vetoes. On fine single-tick books (``ask_wall_bucket_step == 0``:
Binance/Kraken and Hyperliquid top-of-book) the BUY ask-wall veto stays size-only, so a large
resting order directly overhead still blocks an immediate buy (buy protection must not loosen).
"""

from __future__ import annotations

from typing import Optional

from botcore import (
    clean_scale,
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
from intelligence.external.collectors.orderbook_depth_collector import (
    OrderbookDepthCollector,
    OrderbookSnapshot,
)


class OrderbookWallGuard(OrderGuardEvaluatorBase):
    """Defers or downscales orders when order book depth or whale walls oppose the trade."""

    cls_name = "OrderbookWallGuard"
    GUARD_ID = "external_orderbook_wall"
    _EMPTY_SNAPSHOT_REASON = "no_orderbook_snapshot"

    def __init__(
        self,
        collector: Optional[OrderbookDepthCollector] = None,
        min_buy_imbalance: float = 0.25,     # Below 0.25 (asks 3:1 over bids) is unfavorable for BUY
        max_sell_imbalance: float = 0.75,    # Above 0.75 (bids 3:1 over asks) is unfavorable for SELL
        whale_wall_usd_limit: float = 1_000_000.0,
        oi_unwinding_floor_pct: float = -1.5,
    ) -> None:
        super().__init__(collector=collector)
        self.min_buy_imbalance = clean_scale(
            min_buy_imbalance,
            default=0.25,
            min_positive=True,
            allow_percent=True,
        )
        self.max_sell_imbalance = clean_scale(
            max_sell_imbalance,
            default=0.75,
            min_positive=True,
            allow_percent=True,
        )
        self.whale_wall_usd_limit = safe_pos_float(whale_wall_usd_limit, default=1_000_000.0) or 1_000_000.0
        # OI 1h floor below which bid support is long-liquidation cascade fuel (bids pulled/eaten), not
        # genuine support -- symmetric with the whale accumulation OI gate. None OI = no context = keep veto.
        self.oi_unwinding_floor_pct = safe_float(oi_unwinding_floor_pct, default=-1.5)

    def _evaluate_external_snapshot(
        self, side_norm: str, snapshot: OrderbookSnapshot
    ) -> GuardDecision:
        imb = clean_scale(
            obj_attr_first(snapshot, "imbalance_ratio", "ob_imbalance"),
            default=0.5,
            allow_percent=True,
        )
        ask_wall_usd = safe_nonneg_float(
            obj_attr_first(snapshot, "largest_ask_wall_usd", "ask_wall_usd"), default=0.0
        )
        ask_wall_px = safe_nonneg_float(
            obj_attr_first(snapshot, "largest_ask_wall_price", "ask_wall_px"), default=0.0
        )
        bid_wall_usd = safe_nonneg_float(
            obj_attr_first(snapshot, "largest_bid_wall_usd", "bid_wall_usd"), default=0.0
        )
        bid_wall_px = safe_nonneg_float(
            obj_attr_first(snapshot, "largest_bid_wall_price", "bid_wall_px"), default=0.0
        )
        ask_wall_bucket_step = safe_nonneg_float(
            obj_attr_first(snapshot, "ask_wall_bucket_step"), default=0.0
        )

        # 1. Evaluate BUY side against ask walls and heavy ask imbalance
        if side_norm == "BUY":
            if imb < self.min_buy_imbalance:
                return GuardDecision.defer(
                    guard_name="OrderbookWallGuard",
                    reason=f"orderbook_heavily_ask_dominated (imbalance={imb:.2f} < {self.min_buy_imbalance:.2f})",
                    imbalance=imb,
                )
            if ask_wall_usd >= self.whale_wall_usd_limit:
                # A coarse venue-aggregated bucket (Hyperliquid nSigFigs zone, bucket_step > 0) sums many
                # orders, so its absolute size is normal depth, not a whale: require the ask wall to dominate
                # the bid wall of the same snapshot (scale-free, symmetric to the SELL bid-wall test). A whale
                # hidden across small orders stacked at one price still inflates the ask bucket over the bid
                # bucket and vetoes. Fine single-tick books (bucket_step == 0) keep the size-only veto.
                if ask_wall_bucket_step > 0.0:
                    wall_total_usd = bid_wall_usd + ask_wall_usd
                    ask_wall_imb = ask_wall_usd / wall_total_usd if wall_total_usd > 0.0 else 0.5
                    if ask_wall_imb <= self.max_sell_imbalance:
                        return GuardDecision.allow(
                            guard_name="OrderbookWallGuard",
                            reason=(
                                f"orderbook_aggregated_depth_clear (ask_wall=${ask_wall_usd:,.0f} "
                                f"bucket={ask_wall_bucket_step:g}, ask_wall_imbalance={ask_wall_imb:.2f} "
                                f"<= {self.max_sell_imbalance:.2f})"
                            ),
                            imbalance=imb,
                        )
                return GuardDecision.defer(
                    guard_name="OrderbookWallGuard",
                    reason=f"whale_sell_wall_blocking (${ask_wall_usd:,.0f} @ {ask_wall_px:.2f})",
                    wall_usd=ask_wall_usd,
                    wall_price=ask_wall_px,
                )

        # 2. Evaluate SELL side against bid walls and heavy bid imbalance
        if side_norm == "SELL":
            # De-weight bid "support" while OI is unwinding: in a long-liquidation cascade those bids are
            # pulled/eaten, so a bid-heavy book or a dominant bid wall is cascade fuel, not support
            # (BTC 5 Dec). Symmetric with the whale accumulation OI gate; no OI context keeps the veto.
            oi_1h = safe_float(obj_attr_first(snapshot, "oi_1h_chg_pct"), default=None)
            oi_unwinding = oi_1h is not None and oi_1h <= self.oi_unwinding_floor_pct
            if imb > self.max_sell_imbalance and not oi_unwinding:
                return GuardDecision.defer(
                    guard_name="OrderbookWallGuard",
                    reason=f"orderbook_heavily_bid_supported (imbalance={imb:.2f} > {self.max_sell_imbalance:.2f})",
                    imbalance=imb,
                )
            # 0.0 (ask wall only) to 1.0 (bid wall only); same scale as the depth imbalance ratio.
            wall_total_usd = bid_wall_usd + ask_wall_usd
            wall_imb = bid_wall_usd / wall_total_usd if wall_total_usd > 0.0 else 0.5
            if bid_wall_usd >= self.whale_wall_usd_limit and wall_imb > self.max_sell_imbalance and not oi_unwinding:
                return GuardDecision.defer(
                    guard_name="OrderbookWallGuard",
                    reason=(
                        f"whale_buy_wall_supporting (${bid_wall_usd:,.0f} @ {bid_wall_px:.2f}, "
                        f"wall_imbalance={wall_imb:.2f} > {self.max_sell_imbalance:.2f})"
                    ),
                    wall_usd=bid_wall_usd,
                    wall_price=bid_wall_px,
                    wall_imbalance=wall_imb,
                )

        return GuardDecision.allow(
            guard_name="OrderbookWallGuard",
            reason=f"orderbook_liquidity_clear (imbalance={imb:.2f})",
            imbalance=imb,
        )


OrderGuardEvaluatorFactory.register(OrderbookWallGuard.GUARD_ID, OrderbookWallGuard)
