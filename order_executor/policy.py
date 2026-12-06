"""Declarative execution policy registry, refusal classifier, and market-escalation guardrails.

This module is the pure Layer-4 SSOT for:
- Mapping every logical bot/actor owner to its canonical ``ExecutionPolicy``.
- Classifying pre-submit/submit refusal reasons into ``DEFERRED``, ``RETRY_TRANSIENT``,
  ``AMBIGUOUS``, or ``REJECTED_PERMANENT``.
- Pure, deterministic evaluation of opt-in LIMIT -> MARKET timeout escalation with
  drift, profit-guard, remaining-quantity, and passive-protection guardrails.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clean_upper_scalar,
    normalize_side,
    safe_nonneg_float,
    safe_pos_float,
)
from providers.order_id_context import (
    QUANTITY_POLICY_EXEMPT_BUY_BOTS,
    REPRICEABLE_BOTS,
)
from providers.order_ohlc_utils import POST_ONLY_CROSS_TOKENS

from .models import (
    CrossingMode,
    ExecutionPolicy,
    PriorityLane,
    RefusalDisposition,
    RepriceMode,
    RetryMode,
)

# Canonical refusal taxonomy shared across queue/worker/gateway layers.
DEFERRAL_REASONS: frozenset[str] = frozenset({
    "daily_limit",
    "trend_deferred",
    "medium_trend_deferred",
    "account_cache_not_fresh",
    "account_cache_snapshot_changed",
    "retry_price_unfavorable",
    "defer_wait",
    "market_closed",
})

DEFERRAL_SUBSTRINGS: tuple[str, ...] = (
    "defer_wait",
    "trend_deferred",
    "daily_limit",
    "account_cache_not_fresh",
    "account_cache_snapshot_changed",
)

AMBIGUOUS_SUBMIT_REASONS: frozenset[str] = frozenset({
    "submit_pending",
    "submit_ambiguous",
    "response_without_order_id",
})

PERMANENT_REFUSAL_EXACT: frozenset[str] = frozenset({
    "below_min_notional",
    "qty_zero_or_negative",
    "qty_zero_after_policy",
    "invalid_side",
    "invalid_price",
    "invalid_qty",
    "invalid_price_or_qty",
    "execution_disabled",
    "trading_disabled",
    "aborted_by_caller",
    "zero_qty",
    "hard_veto",
})

PERMANENT_REFUSAL_PREFIXES: tuple[str, ...] = (
    "filter_",
    "hard_veto",
    "kalman_gate_",
    "downscaled_to_zero:",
    "downscaled_below_min_",
)

PERMANENT_REFUSAL_SUBSTRINGS: tuple[str, ...] = (
    "_filter_refused:",
    "order minimum not met",
    "volume minimum not met",
    "cost minimum not met",
    "minimum value of",
    "min_notional",
    "notional",
    "invalid price",
    "invalid size",
    "invalid arguments",
    "permission denied",
    "positions limit exceeded",
    "tick size check failed",
    "lot_size",
    "price_filter",
    "hard_veto",
    *POST_ONLY_CROSS_TOKENS,
)

TRANSIENT_RETRY_SUBSTRINGS: tuple[str, ...] = (
    "profit_guard",
    "cooldown",
    "insufficient_funds",
    "insufficient funds",
    "insufficient balance",
    "insufficient margin",
    "no_free_balance",
    "no_free_cash",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "rate limit",
    "too many requests",
    "429",
    "502",
    "503",
    "504",
    "connection reset",
    "connection aborted",
    "connection refused",
    "network",
    "dns",
    "provider_unavailable",
)

_PROTECTIVE_KINDS: frozenset[str] = frozenset({
    "STOP",
    "SL",
    "TRAIL",
    "TRAIL_SELL",
    "EMERGENCY",
    "HARD_STOP",
    "CRASH_EXIT",
})

_PASSIVE_ONLY_OWNERS: frozenset[str] = frozenset({
    "fallbuyer",
    "venue_fee_maintenance",
})

_OWNER_ALIASES: dict[str, str] = {
    "asset_guardian": "assetguardian",
    "monitor_trades": "monitortrades",
    "monitor_order": "monitororder",
    "trailing": "trailing_stop",
    "spot_dca": "trailing_stop",
    "fee_maintenance": "venue_fee_maintenance",
}


def normalize_policy_owner(owner: object) -> str:
    """Normalize a logical order owner name to its canonical policy registry key."""
    raw = (clean_scalar_str(owner) or "").lower()
    if not raw:
        return "unknown"
    return _OWNER_ALIASES.get(raw, raw)


def classify_refusal_disposition(
    reason: object,
    *,
    submit_attempted: bool = False,
) -> RefusalDisposition:
    """Classify an order refusal or failure reason into its canonical lifecycle disposition."""
    attempted = _parse_bool_flag(submit_attempted, False)
    raw = clean_scalar_str(str(reason) if isinstance(reason, BaseException) else reason) or ""
    low = raw.lower()

    if not low:
        return RefusalDisposition.AMBIGUOUS if attempted else RefusalDisposition.RETRY_TRANSIENT
    if low in AMBIGUOUS_SUBMIT_REASONS:
        return RefusalDisposition.AMBIGUOUS
    if low in DEFERRAL_REASONS or any(tok in low for tok in DEFERRAL_SUBSTRINGS):
        return RefusalDisposition.DEFERRED
    if (
        low in PERMANENT_REFUSAL_EXACT
        or low.startswith(PERMANENT_REFUSAL_PREFIXES)
        or any(tok in low for tok in PERMANENT_REFUSAL_SUBSTRINGS)
    ):
        return RefusalDisposition.REJECTED_PERMANENT
    if any(tok in low for tok in TRANSIENT_RETRY_SUBSTRINGS):
        return RefusalDisposition.RETRY_TRANSIENT
    if attempted:
        return RefusalDisposition.AMBIGUOUS
    return RefusalDisposition.RETRY_TRANSIENT


def _reprice_mode_for_owner(owner_key: str) -> RepriceMode:
    return RepriceMode.CHASE if owner_key in REPRICEABLE_BOTS else RepriceMode.NONE


def _qty_exempt_buy_for_owner(owner_key: str) -> bool:
    return owner_key in QUANTITY_POLICY_EXEMPT_BUY_BOTS


POLICY_PROFILES: dict[str, ExecutionPolicy] = {
    "trailing_stop": ExecutionPolicy(
        profile_name="trailing_stop",
        priority_lane=PriorityLane.P0_PROTECTIVE,
        guard_profile="protective_bypass_all",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("trailing_stop"),
        retry_mode=RetryMode.CALLER_OWNED,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("trailing_stop"),
        allow_salvage_loss_bypass=False,
        market_escalation_respect_profit_guard=False,
    ),
    "monitortrades": ExecutionPolicy(
        profile_name="monitortrades",
        priority_lane=PriorityLane.P1_ACTIVE,
        guard_profile="standard",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("monitortrades"),
        retry_mode=RetryMode.QUEUE,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("monitortrades"),
        allow_salvage_loss_bypass=False,
        market_escalation_respect_profit_guard=True,
    ),
    "rtrade": ExecutionPolicy(
        profile_name="rtrade",
        priority_lane=PriorityLane.P1_ACTIVE,
        guard_profile="rtrade_scalp",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("rtrade"),
        retry_mode=RetryMode.CALLER_OWNED,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("rtrade"),
        allow_salvage_loss_bypass=False,
        market_escalation_respect_profit_guard=True,
    ),
    "tradeall": ExecutionPolicy(
        profile_name="tradeall",
        priority_lane=PriorityLane.P1_ACTIVE,
        guard_profile="standard",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("tradeall"),
        retry_mode=RetryMode.QUEUE,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("tradeall"),
        allow_salvage_loss_bypass=False,
        market_escalation_respect_profit_guard=True,
    ),
    "monitororder": ExecutionPolicy(
        profile_name="monitororder",
        priority_lane=PriorityLane.P1_ACTIVE,
        guard_profile="standard",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("monitororder"),
        retry_mode=RetryMode.QUEUE,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("monitororder"),
        allow_salvage_loss_bypass=False,
        market_escalation_respect_profit_guard=True,
    ),
    "assetguardian": ExecutionPolicy(
        profile_name="assetguardian",
        priority_lane=PriorityLane.P1_ACTIVE,
        guard_profile="assetguardian",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("assetguardian"),
        retry_mode=RetryMode.CALLER_OWNED,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("assetguardian"),
        allow_salvage_loss_bypass=False,
        market_escalation_respect_profit_guard=True,
    ),
    "ai_executor": ExecutionPolicy(
        profile_name="ai_executor",
        priority_lane=PriorityLane.P1_ACTIVE,
        guard_profile="ai_autonomous",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("ai_executor"),
        retry_mode=RetryMode.CALLER_OWNED,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("ai_executor"),
        allow_salvage_loss_bypass=False,
        allow_terminal_resubmit=False,
        market_escalation_respect_profit_guard=False,
    ),
    "fallbuyer": ExecutionPolicy(
        profile_name="fallbuyer",
        priority_lane=PriorityLane.P2_PASSIVE,
        guard_profile="passive_grid",
        crossing_mode=CrossingMode.PASSIVE_ONLY,
        reprice_mode=_reprice_mode_for_owner("fallbuyer"),
        retry_mode=RetryMode.CALLER_OWNED,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("fallbuyer"),
        allow_salvage_loss_bypass=False,
        allow_terminal_resubmit=False,
        market_escalation_enabled=False,
        market_escalation_respect_profit_guard=True,
    ),
    "venue_fee_maintenance": ExecutionPolicy(
        profile_name="venue_fee_maintenance",
        priority_lane=PriorityLane.P2_PASSIVE,
        guard_profile="fee_maintenance",
        crossing_mode=CrossingMode.PASSIVE_ONLY,
        reprice_mode=RepriceMode.NONE,
        retry_mode=RetryMode.NONE,
        quantity_policy_exempt_buy=True,
        allow_salvage_loss_bypass=False,
        allow_terminal_resubmit=False,
        market_escalation_enabled=False,
        market_escalation_respect_profit_guard=True,
    ),
    "manual": ExecutionPolicy(
        profile_name="manual",
        priority_lane=PriorityLane.P1_ACTIVE,
        guard_profile="standard",
        crossing_mode=CrossingMode.FEE_AWARE,
        reprice_mode=_reprice_mode_for_owner("manual"),
        retry_mode=RetryMode.QUEUE,
        quantity_policy_exempt_buy=_qty_exempt_buy_for_owner("manual"),
        allow_salvage_loss_bypass=False,
        market_escalation_respect_profit_guard=True,
    ),
}

DEFAULT_EXECUTION_POLICY = ExecutionPolicy(
    profile_name="default",
    priority_lane=PriorityLane.P1_ACTIVE,
    guard_profile="standard",
    crossing_mode=CrossingMode.FEE_AWARE,
    reprice_mode=RepriceMode.NONE,
    retry_mode=RetryMode.QUEUE,
    quantity_policy_exempt_buy=False,
    allow_salvage_loss_bypass=False,
    market_escalation_enabled=False,
    market_escalation_respect_profit_guard=True,
)


def resolve_execution_policy(
    owner: object,
    *,
    kind: object = None,
    is_deep_passive: bool = False,
    is_forced: bool = False,
    ttl_sec: Optional[float] = None,
    market_escalation_sec: Optional[float] = None,
    market_escalation_max_drift_pct: Optional[float] = None,
) -> ExecutionPolicy:
    """Resolve the canonical ``ExecutionPolicy`` for an owner and order intent context."""
    owner_key = normalize_policy_owner(owner)
    base = POLICY_PROFILES.get(owner_key, DEFAULT_EXECUTION_POLICY)
    kind_u = clean_upper_scalar(kind) or ""
    deep_passive = _parse_bool_flag(is_deep_passive, False)
    forced = _parse_bool_flag(is_forced, False)

    priority_lane = base.priority_lane
    crossing_mode = base.crossing_mode
    reprice_mode = base.reprice_mode
    respect_pg = base.market_escalation_respect_profit_guard
    allow_term_resub = base.allow_terminal_resubmit

    if forced or kind_u in _PROTECTIVE_KINDS:
        priority_lane = PriorityLane.P0_PROTECTIVE
        if forced:
            crossing_mode = CrossingMode.MARKET
            reprice_mode = RepriceMode.NONE
            respect_pg = False
    elif deep_passive or owner_key in _PASSIVE_ONLY_OWNERS:
        priority_lane = PriorityLane.P2_PASSIVE
        crossing_mode = CrossingMode.PASSIVE_ONLY
        reprice_mode = RepriceMode.NONE
        allow_term_resub = False

    eff_ttl = safe_pos_float(ttl_sec, default=None)
    if eff_ttl is None:
        eff_ttl = base.default_ttl_sec

    esc_sec = safe_pos_float(market_escalation_sec, default=None)
    esc_drift = safe_pos_float(market_escalation_max_drift_pct, default=None)
    can_enable_escalation = (
        esc_sec is not None
        and esc_drift is not None
        and crossing_mode == CrossingMode.FEE_AWARE
        and not deep_passive
        and owner_key not in _PASSIVE_ONLY_OWNERS
    )

    return replace(
        base,
        priority_lane=priority_lane,
        crossing_mode=crossing_mode,
        reprice_mode=reprice_mode,
        allow_terminal_resubmit=allow_term_resub,
        default_ttl_sec=eff_ttl,
        market_escalation_enabled=can_enable_escalation,
        market_escalation_timeout_sec=esc_sec if can_enable_escalation else None,
        market_escalation_max_drift_pct=esc_drift if can_enable_escalation else None,
        market_escalation_respect_profit_guard=respect_pg,
    )


def should_escalate_to_market(
    policy: ExecutionPolicy,
    *,
    side: str,
    age_sec: float,
    initial_price: float,
    current_price: float,
    remaining_qty: float,
    profit_guard_ok: bool = True,
    crossing_fee_eligible: bool = True,
    allow_high_fee_escalation: bool = False,
) -> tuple[bool, str]:
    """Decide deterministically whether a working LIMIT order should escalate to MARKET.

    Safety invariants enforced unconditionally:
    - Policy must explicitly enable market escalation (passive orders are always blocked).
    - Remaining quantity, initial price, and current price must be strictly positive and finite.
    - Order age must reach ``policy.market_escalation_timeout_sec``.
    - Adverse drift from ``initial_price`` to ``current_price`` must not exceed
      ``policy.market_escalation_max_drift_pct`` (prevents chasing blow-off tops on BUY or
      panic-dumping flash crashes on SELL).
    - SELL escalation honors ``G_PROF`` whenever ``policy.market_escalation_respect_profit_guard`` is True.
    - Venue/symbol must satisfy the near-market fee threshold unless ``allow_high_fee_escalation=True``.
    """
    if not isinstance(policy, ExecutionPolicy):
        return False, "invalid_policy"
    if not policy.market_escalation_enabled:
        return False, "escalation_disabled"
    if policy.crossing_mode == CrossingMode.PASSIVE_ONLY:
        return False, "passive_only_policy"

    side_u = normalize_side(side)
    if side_u not in ("BUY", "SELL"):
        return False, "invalid_side"

    rem_f = safe_pos_float(remaining_qty, default=None)
    if rem_f is None:
        return False, "no_remaining_qty"

    init_f = safe_pos_float(initial_price, default=None)
    curr_f = safe_pos_float(current_price, default=None)
    if init_f is None or curr_f is None:
        return False, "invalid_price"

    age_f = safe_nonneg_float(age_sec, default=None)
    timeout_f = safe_pos_float(policy.market_escalation_timeout_sec, default=None)
    max_drift_f = safe_pos_float(policy.market_escalation_max_drift_pct, default=None)
    if age_f is None or timeout_f is None or max_drift_f is None:
        return False, "invalid_escalation_bounds"

    if age_f < timeout_f:
        return False, "timeout_not_reached"

    if not _parse_bool_flag(crossing_fee_eligible, True) and not _parse_bool_flag(allow_high_fee_escalation, False):
        return False, "high_fee_venue_blocked"

    if side_u == "SELL" and policy.market_escalation_respect_profit_guard and not _parse_bool_flag(profit_guard_ok, True):
        return False, "profit_guard_blocked"

    adverse_drift_pct = (
        ((curr_f - init_f) / init_f) * 100.0
        if side_u == "BUY"
        else ((init_f - curr_f) / init_f) * 100.0
    )
    if adverse_drift_pct > max_drift_f + 1e-9:
        return False, "adverse_drift_exceeded"

    return True, "escalate_market_timeout"


__all__ = [
    "AMBIGUOUS_SUBMIT_REASONS",
    "DEFAULT_EXECUTION_POLICY",
    "DEFERRAL_REASONS",
    "DEFERRAL_SUBSTRINGS",
    "PERMANENT_REFUSAL_EXACT",
    "PERMANENT_REFUSAL_PREFIXES",
    "PERMANENT_REFUSAL_SUBSTRINGS",
    "POLICY_PROFILES",
    "TRANSIENT_RETRY_SUBSTRINGS",
    "classify_refusal_disposition",
    "normalize_policy_owner",
    "resolve_execution_policy",
    "should_escalate_to_market",
]
