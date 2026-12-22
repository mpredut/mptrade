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
from providers.order_status_ssot import (
    STALE_ACCOUNT_CACHE_REASONS,
    is_retryable_post_only_venue_status,
    parse_venue_status_reason,
)

from .models import (
    CrossingMode,
    ExecutionPolicy,
    PriorityLane,
    RefusalDisposition,
    RepriceMode,
    RetryMode,
)

# Canonical retry/replacement guardrails shared across monitororder, order_retry, and worker.
MARKET_ESCALATION_RETRY_TTL_SEC: float = 300.0
REPLACE_BYPASS_GUARDS: frozenset[str] = frozenset({
    "G_PROF",
    "math_reference",
    "GT_S",
    "G_QLIMIT1",
    "G_QLIMIT2",
    "intelligence",
    "llm",
    "daily_limit",
})

# Canonical refusal taxonomy shared across queue/worker/gateway layers.
TERMINAL_FILTER_REFUSAL_REASONS: frozenset[str] = frozenset({
    "below_min_notional",
    "qty_zero_or_negative",
})
TERMINAL_FILTER_REFUSAL_PREFIXES: tuple[str, ...] = (
    "binance_filter_refused:",
    "filter_",
)
TERMINAL_FILTER_REFUSAL_SUBSTRINGS: tuple[str, ...] = (
    "order minimum not met",
    "volume minimum not met",
    "cost minimum not met",
    "minimum value of",
    "invalid price",
    "invalid size",
    "invalid arguments",
    "tick size check failed",
)

# Refusals that prove the QUANTITY alone can never pass venue/local filters (dust), at any price. A strict
# subset of the terminal filter refusals: price-band, tick-grid and generic refusals resolve when the price
# moves, so they never prove the rest of a partly sold tier is unplaceable (22 Dec 2026 audit, P2).
QUANTITY_DUST_REFUSAL_REASONS: frozenset[str] = frozenset({
    "below_min_notional",
    "qty_zero_or_negative",
})
QUANTITY_DUST_REFUSAL_PREFIXES: tuple[str, ...] = (
    "filter_lot_size",
    "binance_filter_refused:quantity",
)
QUANTITY_DUST_REFUSAL_SUBSTRINGS: tuple[str, ...] = (
    "order minimum not met",
    "volume minimum not met",
    "cost minimum not met",
    "minimum value of",
    "invalid size",
    "lot_size",
)

DEFERRAL_REASONS: frozenset[str] = STALE_ACCOUNT_CACHE_REASONS | frozenset({
    "daily_limit",
    "trend_deferred",
    "medium_trend_deferred",
    "retry_price_unfavorable",
    "defer_wait",
    "market_closed",
})

DEFERRAL_SUBSTRINGS: tuple[str, ...] = (
    "defer_wait",
    "trend_deferred",
    "daily_limit",
    *sorted(STALE_ACCOUNT_CACHE_REASONS),
)

NON_RETRYABLE_PRE_SUBMIT_REASONS: frozenset[str] = frozenset({
    "execution_disabled",
    "trading_disabled",
    "aborted_by_caller",
    "invalid_price",
})

AMBIGUOUS_SUBMIT_REASONS: frozenset[str] = frozenset({
    "submit_pending",
    "submit_ambiguous",
    "response_without_order_id",
})

PERMANENT_REFUSAL_EXACT: frozenset[str] = TERMINAL_FILTER_REFUSAL_REASONS | frozenset({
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
    *TERMINAL_FILTER_REFUSAL_SUBSTRINGS,
    "_filter_refused:",
    "min_notional",
    "notional",
    "permission denied",
    "positions limit exceeded",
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
    "vexecutor",
    "venue_fee_maintenance",
})

_OWNER_ALIASES: dict[str, str] = {
    "asset_guardian": "assetguardian",
    "monitor_trades": "monitortrades",
    "monitor_order": "monitororder",
    "trailing": "trailing_stop",
    "spot_dca": "trailing_stop",
    "fee_maintenance": "venue_fee_maintenance",
    "fallbuyer": "vexecutor",
}


def normalize_policy_owner(owner: object) -> str:
    """Normalize a logical order owner name to its canonical policy registry key."""
    raw = (clean_scalar_str(owner) or "").lower()
    if not raw:
        return "unknown"
    return _OWNER_ALIASES.get(raw, raw)


def is_protective_exit_kind(kind: object) -> bool:
    """Return whether ``kind`` names a protective exit (stop / trailing / emergency) order."""
    return (clean_upper_scalar(kind) or "") in _PROTECTIVE_KINDS


def is_defer_wait_reason(reason: object) -> bool:
    """Return whether ``reason`` is a canonical ``defer_wait`` or ``DEFER_WAIT:...`` guard deferral."""
    low = (clean_scalar_str(str(reason) if isinstance(reason, BaseException) else reason) or "").lower()
    return low == "defer_wait" or low.startswith("defer_wait:")


def is_terminal_filter_refusal(reason: object) -> bool:
    """Return whether unchanged order parameters can never pass venue/local filters."""
    value = clean_scalar_str(str(reason) if isinstance(reason, BaseException) else reason) or ""
    low = value.lower()
    return (
        low in TERMINAL_FILTER_REFUSAL_REASONS
        or low.startswith(TERMINAL_FILTER_REFUSAL_PREFIXES)
        or any(token in low for token in TERMINAL_FILTER_REFUSAL_SUBSTRINGS)
    )


def is_quantity_dust_refusal(reason: object) -> bool:
    """Return whether the refused QUANTITY can never pass venue/local filters at any price (it is dust).

    ``is_terminal_filter_refusal`` also counts price-band and tick-grid refusals ("invalid price",
    "tick size check failed", PRICE_FILTER/PERCENT_PRICE texts): those resolve when the price moves and
    must not complete a partly sold campaign tier whose rest is still placeable.
    """
    value = clean_scalar_str(str(reason) if isinstance(reason, BaseException) else reason) or ""
    low = value.lower()
    return (
        low in QUANTITY_DUST_REFUSAL_REASONS
        or low.startswith(QUANTITY_DUST_REFUSAL_PREFIXES)
        or any(token in low for token in QUANTITY_DUST_REFUSAL_SUBSTRINGS)
    )


def is_retryable_post_only_venue_refusal(
    reason: object,
    *,
    post_only: object,
    is_market: object = False,
    allow_resubmit: object = True,
) -> bool:
    """Return True when a ``venue_status:*`` refusal is a retryable post-only cross/expiry."""
    if not _parse_bool_flag(allow_resubmit, True) or _parse_bool_flag(is_market, False):
        return False
    if not _parse_bool_flag(post_only, False):
        return False
    tok = parse_venue_status_reason(reason)
    return bool(tok) and is_retryable_post_only_venue_status(tok)


def classify_refusal_disposition(
    reason: object,
    *,
    submit_attempted: bool = False,
) -> RefusalDisposition:
    """Classify an order refusal or failure reason into its canonical lifecycle disposition."""
    attempted = _parse_bool_flag(submit_attempted, False)
    if attempted:
        return RefusalDisposition.AMBIGUOUS
    raw = clean_scalar_str(str(reason) if isinstance(reason, BaseException) else reason) or ""
    low = raw.lower()

    if not low:
        return RefusalDisposition.RETRY_TRANSIENT
    if low in AMBIGUOUS_SUBMIT_REASONS:
        return RefusalDisposition.AMBIGUOUS
    if low in DEFERRAL_REASONS or any(tok in low for tok in DEFERRAL_SUBSTRINGS):
        return RefusalDisposition.DEFERRED
    if (v_tok := parse_venue_status_reason(raw)) is not None:
        if is_retryable_post_only_venue_status(v_tok):
            return RefusalDisposition.RETRY_TRANSIENT
        return RefusalDisposition.REJECTED_PERMANENT
    if (
        low in PERMANENT_REFUSAL_EXACT
        or low.startswith(PERMANENT_REFUSAL_PREFIXES)
        or any(tok in low for tok in PERMANENT_REFUSAL_SUBSTRINGS)
    ):
        return RefusalDisposition.REJECTED_PERMANENT
    if any(tok in low for tok in TRANSIENT_RETRY_SUBSTRINGS):
        return RefusalDisposition.RETRY_TRANSIENT
    return RefusalDisposition.RETRY_TRANSIENT


def resolve_outbox_failure_action(
    reason: object,
    *,
    submission_state: object,
    is_market: bool = False,
    post_only: bool = False,
    allow_post_only_retry: bool = True,
    drop_permanent_disposition: bool = False,
    drop_non_post_only_venue_status: bool = True,
    extra_terminal_reasons: frozenset[str] = frozenset(),
) -> tuple[str, bool]:
    """Resolve canonical ``(claim_outcome, rotate_client_order_id)`` for a failed outbox attempt.

    Ambiguous/in-flight submissions (``submission_state != 'refused'``) are never dropped or deferred.
    """
    sub_lc = (clean_scalar_str(submission_state) or "unknown").lower()
    if sub_lc != "refused":
        return "failure", False
    reason_s = clean_scalar_str(str(reason) if isinstance(reason, BaseException) else reason) or ""
    reason_lc = reason_s.lower()
    is_venue_status_fail = parse_venue_status_reason(reason_s) is not None
    can_retry_po = (
        not _parse_bool_flag(is_market, False)
        and _parse_bool_flag(allow_post_only_retry, True)
        and (
            is_retryable_post_only_venue_refusal(reason_s, post_only=post_only)
            or (
                not is_venue_status_fail
                and any(tok in reason_lc for tok in POST_ONLY_CROSS_TOKENS)
            )
        )
    )
    disposition = classify_refusal_disposition(reason_s, submit_attempted=False)
    venue_status_terminal = (
        is_venue_status_fail
        and not can_retry_po
        and (drop_non_post_only_venue_status or disposition == RefusalDisposition.REJECTED_PERMANENT)
    )
    is_terminal = (
        reason_lc in extra_terminal_reasons
        or is_terminal_filter_refusal(reason_s)
        or venue_status_terminal
        or (drop_permanent_disposition and not can_retry_po and disposition == RefusalDisposition.REJECTED_PERMANENT)
    )
    if is_terminal:
        return "success", False
    if disposition == RefusalDisposition.DEFERRED:
        return "deferred", False
    return "failure", is_venue_status_fail


def _make_profile(
    profile_name: str,
    *,
    priority_lane: PriorityLane = PriorityLane.P1_ACTIVE,
    guard_profile: str = "standard",
    crossing_mode: CrossingMode = CrossingMode.FEE_AWARE,
    retry_mode: RetryMode = RetryMode.QUEUE,
    reprice_mode: Optional[RepriceMode] = None,
    quantity_policy_exempt_buy: Optional[bool] = None,
    allow_terminal_resubmit: bool = True,
    market_escalation_respect_profit_guard: bool = True,
) -> ExecutionPolicy:
    return ExecutionPolicy(
        profile_name=profile_name,
        priority_lane=priority_lane,
        guard_profile=guard_profile,
        crossing_mode=crossing_mode,
        reprice_mode=(
            (RepriceMode.CHASE if profile_name in REPRICEABLE_BOTS else RepriceMode.NONE)
            if reprice_mode is None
            else reprice_mode
        ),
        retry_mode=retry_mode,
        quantity_policy_exempt_buy=(
            (profile_name in QUANTITY_POLICY_EXEMPT_BUY_BOTS)
            if quantity_policy_exempt_buy is None
            else quantity_policy_exempt_buy
        ),
        allow_salvage_loss_bypass=False,
        allow_terminal_resubmit=allow_terminal_resubmit,
        market_escalation_enabled=False,
        market_escalation_respect_profit_guard=market_escalation_respect_profit_guard,
    )


POLICY_PROFILES: dict[str, ExecutionPolicy] = {
    "trailing_stop": _make_profile(
        "trailing_stop",
        priority_lane=PriorityLane.P0_PROTECTIVE,
        guard_profile="protective_bypass_all",
        retry_mode=RetryMode.CALLER_OWNED,
        market_escalation_respect_profit_guard=False,
    ),
    "monitortrades": _make_profile("monitortrades"),
    "rtrade": _make_profile(
        "rtrade",
        guard_profile="rtrade_scalp",
        crossing_mode=CrossingMode.PASSIVE_ONLY,
        retry_mode=RetryMode.CALLER_OWNED,
    ),
    "tradeall": _make_profile("tradeall"),
    "monitororder": _make_profile("monitororder"),
    "assetguardian": _make_profile("assetguardian", guard_profile="assetguardian", retry_mode=RetryMode.CALLER_OWNED),
    "ai_executor": _make_profile(
        "ai_executor",
        guard_profile="ai_autonomous",
        retry_mode=RetryMode.CALLER_OWNED,
        allow_terminal_resubmit=False,
        market_escalation_respect_profit_guard=False,
    ),
    "vexecutor": _make_profile(
        "vexecutor",
        priority_lane=PriorityLane.P2_PASSIVE,
        guard_profile="passive_grid",
        crossing_mode=CrossingMode.PASSIVE_ONLY,
        retry_mode=RetryMode.CALLER_OWNED,
        allow_terminal_resubmit=False,
    ),
    # The rise entry of VExecutor: near the market, may cross, cancelled by its owner after minutes. It is
    # never repriced or escalated; the deep bid above stays passive-only.
    "vexecutor_rise": _make_profile(
        "vexecutor_rise",
        guard_profile="rise_entry",
        retry_mode=RetryMode.CALLER_OWNED,
        allow_terminal_resubmit=False,
    ),
    "venue_fee_maintenance": _make_profile(
        "venue_fee_maintenance",
        priority_lane=PriorityLane.P2_PASSIVE,
        guard_profile="fee_maintenance",
        crossing_mode=CrossingMode.PASSIVE_ONLY,
        reprice_mode=RepriceMode.NONE,
        retry_mode=RetryMode.NONE,
        allow_terminal_resubmit=False,
    ),
    "manual": _make_profile(
        "manual",
        allow_terminal_resubmit=False,
        market_escalation_respect_profit_guard=False,
    ),
}

DEFAULT_EXECUTION_POLICY = _make_profile(
    "default",
    reprice_mode=RepriceMode.NONE,
    quantity_policy_exempt_buy=False,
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

    if forced or is_protective_exit_kind(kind_u):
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
        and reprice_mode == RepriceMode.CHASE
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


def compute_adverse_drift_pct(
    side: str,
    initial_price: float,
    current_price: float,
) -> Optional[float]:
    """Return signed adverse drift (%) from ``initial_price`` to ``current_price``.

    Positive values indicate adverse market movement (BUY spot rose above initial;
    SELL spot fell below initial). Negative values indicate favorable movement.
    """
    side_u = normalize_side(side)
    if side_u not in ("BUY", "SELL"):
        return None
    init_f = safe_pos_float(initial_price, default=None)
    curr_f = safe_pos_float(current_price, default=None)
    if init_f is None or curr_f is None:
        return None
    return ((curr_f - init_f) / init_f) * 100.0 if side_u == "BUY" else ((init_f - curr_f) / init_f) * 100.0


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

    if policy.market_escalation_respect_profit_guard and not _parse_bool_flag(profit_guard_ok, True):
        return False, "profit_guard_blocked"

    adverse_drift_pct = compute_adverse_drift_pct(side_u, init_f, curr_f)
    if adverse_drift_pct is None or adverse_drift_pct > max_drift_f + 1e-9:
        return False, "adverse_drift_exceeded"

    return True, "escalate_market_timeout"


__all__ = [
    "AMBIGUOUS_SUBMIT_REASONS",
    "DEFAULT_EXECUTION_POLICY",
    "DEFERRAL_REASONS",
    "DEFERRAL_SUBSTRINGS",
    "MARKET_ESCALATION_RETRY_TTL_SEC",
    "NON_RETRYABLE_PRE_SUBMIT_REASONS",
    "PERMANENT_REFUSAL_EXACT",
    "PERMANENT_REFUSAL_PREFIXES",
    "PERMANENT_REFUSAL_SUBSTRINGS",
    "POLICY_PROFILES",
    "REPLACE_BYPASS_GUARDS",
    "TERMINAL_FILTER_REFUSAL_PREFIXES",
    "TERMINAL_FILTER_REFUSAL_REASONS",
    "TERMINAL_FILTER_REFUSAL_SUBSTRINGS",
    "TRANSIENT_RETRY_SUBSTRINGS",
    "classify_refusal_disposition",
    "compute_adverse_drift_pct",
    "is_defer_wait_reason",
    "is_protective_exit_kind",
    "is_retryable_post_only_venue_refusal",
    "is_terminal_filter_refusal",
    "normalize_policy_owner",
    "resolve_execution_policy",
    "resolve_outbox_failure_action",
    "should_escalate_to_market",
]
