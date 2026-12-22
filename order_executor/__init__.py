"""Centralized order execution contract, lifecycle taxonomy, and policy SSOT."""
from __future__ import annotations

from .models import (
    CrossingMode,
    ExecutionPolicy,
    OrderIntent,
    PRIORITY_LANE_RANK,
    PriorityLane,
    RefusalDisposition,
    RepriceMode,
    RetryMode,
)
from .policy import (
    AMBIGUOUS_SUBMIT_REASONS,
    DEFAULT_EXECUTION_POLICY,
    DEFERRAL_REASONS,
    MARKET_ESCALATION_RETRY_TTL_SEC,
    PERMANENT_REFUSAL_EXACT,
    POLICY_PROFILES,
    REPLACE_BYPASS_GUARDS,
    classify_refusal_disposition,
    is_quantity_dust_refusal,
    is_terminal_filter_refusal,
    normalize_policy_owner,
    resolve_execution_policy,
    should_escalate_to_market,
)
from .submission import (
    build_ai_enforce_place_kwargs,
    build_fee_reserve_order_intent_and_kwargs,
    build_intent_place_kwargs,
    build_producer_intent_and_kwargs,
    build_producer_place_kwargs,
)

__all__ = [
    "AMBIGUOUS_SUBMIT_REASONS",
    "CrossingMode",
    "DEFAULT_EXECUTION_POLICY",
    "DEFERRAL_REASONS",
    "ExecutionPolicy",
    "MARKET_ESCALATION_RETRY_TTL_SEC",
    "OrderIntent",
    "PERMANENT_REFUSAL_EXACT",
    "POLICY_PROFILES",
    "PRIORITY_LANE_RANK",
    "PriorityLane",
    "REPLACE_BYPASS_GUARDS",
    "RefusalDisposition",
    "RepriceMode",
    "RetryMode",
    "build_ai_enforce_place_kwargs",
    "build_fee_reserve_order_intent_and_kwargs",
    "build_intent_place_kwargs",
    "build_producer_intent_and_kwargs",
    "build_producer_place_kwargs",
    "classify_refusal_disposition",
    "is_quantity_dust_refusal",
    "is_terminal_filter_refusal",
    "normalize_policy_owner",
    "resolve_execution_policy",
    "should_escalate_to_market",
]
