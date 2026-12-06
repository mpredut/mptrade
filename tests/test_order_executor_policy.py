"""Unit tests for the centralized order_executor domain models, policy registry, and escalation guardrails."""
from __future__ import annotations

import pytest

from order_executor import (
    ACTIVE_EXECUTION_STATES,
    CrossingMode,
    ExecutionPolicy,
    ExecutionState,
    OrderIntent,
    PRIORITY_LANE_RANK,
    PriorityLane,
    RefusalDisposition,
    RepriceMode,
    RetryMode,
    TERMINAL_EXECUTION_STATES,
    classify_refusal_disposition,
    execution_state_to_ledger_state,
    is_active_execution_state,
    is_deferred_execution_state,
    is_terminal_execution_state,
    normalize_policy_owner,
    resolve_execution_policy,
    should_escalate_to_market,
)
from providers.order_id_context import (
    QUANTITY_POLICY_EXEMPT_BUY_BOTS,
    REPRICEABLE_BOTS,
)
from providers.order_ledger import OrderLedgerState


def test_execution_state_partition_and_ledger_projection() -> None:
    all_states = set(ExecutionState)
    assert ACTIVE_EXECUTION_STATES | TERMINAL_EXECUTION_STATES == all_states
    assert ACTIVE_EXECUTION_STATES.isdisjoint(TERMINAL_EXECUTION_STATES)

    for st in ACTIVE_EXECUTION_STATES:
        assert is_active_execution_state(st) is True
        assert is_terminal_execution_state(st) is False
        assert isinstance(execution_state_to_ledger_state(st), OrderLedgerState)

    for st in TERMINAL_EXECUTION_STATES:
        assert is_terminal_execution_state(st) is True
        assert is_active_execution_state(st) is False
        assert isinstance(execution_state_to_ledger_state(st), OrderLedgerState)

    assert is_deferred_execution_state(ExecutionState.DEFERRED) is True
    assert is_deferred_execution_state("DEFERRED") is True
    assert is_deferred_execution_state(ExecutionState.OPEN) is False
    assert execution_state_to_ledger_state(ExecutionState.SUBMIT_AMBIGUOUS) == OrderLedgerState.SUBMIT_UNKNOWN
    assert execution_state_to_ledger_state(ExecutionState.REJECTED_PERMANENT) == OrderLedgerState.REJECTED
    assert execution_state_to_ledger_state(ExecutionState.REPLACED) == OrderLedgerState.REPLACED


def test_priority_lane_ordering() -> None:
    assert PRIORITY_LANE_RANK[PriorityLane.P0_PROTECTIVE] < PRIORITY_LANE_RANK[PriorityLane.P1_ACTIVE]
    assert PRIORITY_LANE_RANK[PriorityLane.P1_ACTIVE] < PRIORITY_LANE_RANK[PriorityLane.P2_PASSIVE]


@pytest.mark.parametrize(
    ("reason", "submit_attempted", "expected"),
    [
        ("trend_deferred", False, RefusalDisposition.DEFERRED),
        ("medium_trend_deferred", False, RefusalDisposition.DEFERRED),
        ("daily_limit", False, RefusalDisposition.DEFERRED),
        ("account_cache_not_fresh", False, RefusalDisposition.DEFERRED),
        ("DEFER_WAIT: whale_imbalance", False, RefusalDisposition.DEFERRED),
        ("cooldown_active: 120s remaining", False, RefusalDisposition.RETRY_TRANSIENT),
        ("submit_ambiguous", True, RefusalDisposition.AMBIGUOUS),
        ("submit_pending", False, RefusalDisposition.AMBIGUOUS),
        ("response_without_order_id", True, RefusalDisposition.AMBIGUOUS),
        ("", True, RefusalDisposition.AMBIGUOUS),
        ("below_min_notional", False, RefusalDisposition.REJECTED_PERMANENT),
        ("binance_filter_refused:LOT_SIZE", False, RefusalDisposition.REJECTED_PERMANENT),
        ("HARD_VETO: sentiment_shock", False, RefusalDisposition.REJECTED_PERMANENT),
        ("EOrder:Post only order", False, RefusalDisposition.REJECTED_PERMANENT),
        ("Order failed: BadAloPx", False, RefusalDisposition.REJECTED_PERMANENT),
        ("profit_guard", False, RefusalDisposition.RETRY_TRANSIENT),
        ("insufficient_funds", False, RefusalDisposition.RETRY_TRANSIENT),
        ("insufficient balance", False, RefusalDisposition.RETRY_TRANSIENT),
        ("Read timed out", False, RefusalDisposition.RETRY_TRANSIENT),
        ("HTTP 429 rate limit exceeded", False, RefusalDisposition.RETRY_TRANSIENT),
        ("provider_unavailable", False, RefusalDisposition.RETRY_TRANSIENT),
        ("unknown_guard_condition", False, RefusalDisposition.RETRY_TRANSIENT),
        ("unknown_post_submit_error", True, RefusalDisposition.AMBIGUOUS),
    ],
)
def test_classify_refusal_disposition(
    reason: str,
    submit_attempted: bool,
    expected: RefusalDisposition,
) -> None:
    assert classify_refusal_disposition(reason, submit_attempted=submit_attempted) == expected


def test_policy_registry_matches_repriceable_and_qty_exempt_ssot() -> None:
    for bot in REPRICEABLE_BOTS:
        pol = resolve_execution_policy(bot)
        assert pol.reprice_mode == RepriceMode.CHASE
        assert pol.allow_salvage_loss_bypass is False

    for bot in QUANTITY_POLICY_EXEMPT_BUY_BOTS:
        pol = resolve_execution_policy(bot)
        assert pol.quantity_policy_exempt_buy is True

    for non_repriceable in ("vexecutor", "assetguardian", "rtrade", "trailing_stop", "ai_executor", "monitortrades"):
        pol = resolve_execution_policy(non_repriceable)
        assert pol.reprice_mode == RepriceMode.NONE


def test_resolve_execution_policy_lanes_and_passive_isolation() -> None:
    assert normalize_policy_owner("asset_guardian") == "assetguardian"
    assert normalize_policy_owner("spot_dca") == "trailing_stop"

    # Protective exits route to P0_PROTECTIVE
    p_trail = resolve_execution_policy("trailing_stop", kind="TRAIL_SELL")
    assert p_trail.priority_lane == PriorityLane.P0_PROTECTIVE
    assert p_trail.retry_mode == RetryMode.CALLER_OWNED

    p_mt_stop = resolve_execution_policy("monitortrades", kind="STOP", is_forced=True)
    assert p_mt_stop.priority_lane == PriorityLane.P0_PROTECTIVE
    assert p_mt_stop.crossing_mode == CrossingMode.MARKET
    assert p_mt_stop.market_escalation_enabled is False

    # Active near-market intent may opt into 3-minute market escalation
    p_ta = resolve_execution_policy(
        "tradeall",
        market_escalation_sec=180.0,
        market_escalation_max_drift_pct=1.5,
    )
    assert p_ta.priority_lane == PriorityLane.P1_ACTIVE
    assert p_ta.crossing_mode == CrossingMode.FEE_AWARE
    assert p_ta.reprice_mode == RepriceMode.CHASE
    assert p_ta.market_escalation_enabled is True
    assert p_ta.market_escalation_timeout_sec == pytest.approx(180.0)
    assert p_ta.market_escalation_max_drift_pct == pytest.approx(1.5)

    # Passive owners and deep-passive AI limits NEVER enable market escalation even if requested
    for owner, deep in (("vexecutor", False), ("venue_fee_maintenance", False), ("ai_executor", True)):
        p_passive = resolve_execution_policy(
            owner,
            is_deep_passive=deep,
            market_escalation_sec=180.0,
            market_escalation_max_drift_pct=1.5,
        )
        assert p_passive.priority_lane == PriorityLane.P2_PASSIVE
        assert p_passive.crossing_mode == CrossingMode.PASSIVE_ONLY
        assert p_passive.reprice_mode == RepriceMode.NONE
        assert p_passive.market_escalation_enabled is False
        assert p_passive.market_escalation_timeout_sec is None


def test_order_intent_round_trip_and_fail_fast_validation() -> None:
    pol = resolve_execution_policy(
        "tradeall",
        ttl_sec=7200.0,
        market_escalation_sec=180.0,
        market_escalation_max_drift_pct=1.5,
    )
    intent = OrderIntent(
        intent_id="ta_intent_1",
        owner="TradeAll",
        venue="BINANCE",
        symbol="TAOUSDC",
        side="buy",
        order_type="limit",
        policy=pol,
        qty=1.25,
        limit_price=200.16,
        reference_price=200.0,
        client_order_id="TA_12345",
        kind="trend_signal",
        motivation="upward_breakout",
        created_ts=1796560000.0,
        bypass_guards=frozenset({"GT_S"}),
    )
    assert intent.side == "BUY"
    assert intent.order_type == "LIMIT"
    assert intent.owner == "tradeall"
    assert intent.effective_ttl_sec == pytest.approx(7200.0)

    serialized = intent.to_dict()
    rebuilt = OrderIntent.from_dict(serialized)
    assert rebuilt == intent

    # Fail-fast validation invariants
    with pytest.raises(ValueError):
        OrderIntent(
            intent_id="bad_1",
            owner="tradeall",
            venue="binance",
            symbol="TAOUSDC",
            side="BUY",
            order_type="LIMIT",
            policy=pol,
            limit_price=None,
        )
    with pytest.raises(ValueError):
        OrderIntent(
            intent_id="bad_2",
            owner="tradeall",
            venue="binance",
            symbol="TAOUSDC",
            side="HOLD",
            order_type="MARKET",
            policy=pol,
        )
    with pytest.raises(ValueError):
        ExecutionPolicy(
            profile_name="bad_passive_esc",
            priority_lane=PriorityLane.P2_PASSIVE,
            guard_profile="passive_grid",
            crossing_mode=CrossingMode.PASSIVE_ONLY,
            reprice_mode=RepriceMode.NONE,
            retry_mode=RetryMode.NONE,
            market_escalation_enabled=True,
            market_escalation_timeout_sec=180.0,
            market_escalation_max_drift_pct=1.5,
        )


def test_should_escalate_to_market_guardrails() -> None:
    pol = resolve_execution_policy(
        "tradeall",
        market_escalation_sec=180.0,
        market_escalation_max_drift_pct=1.5,
    )

    # 1. Timeout not yet reached -> wait
    ok, reason = should_escalate_to_market(
        pol, side="BUY", age_sec=179.9, initial_price=100.0, current_price=100.4, remaining_qty=1.0
    )
    assert (ok, reason) == (False, "timeout_not_reached")

    # 2. Timeout reached within drift cap -> escalate BUY
    ok, reason = should_escalate_to_market(
        pol, side="BUY", age_sec=180.0, initial_price=100.0, current_price=101.2, remaining_qty=0.5
    )
    assert (ok, reason) == (True, "escalate_market_timeout")

    # 3. BUY spiked +2.5% (> 1.5% cap) -> refuse to chase blow-off top
    ok, reason = should_escalate_to_market(
        pol, side="BUY", age_sec=200.0, initial_price=100.0, current_price=102.5, remaining_qty=0.5
    )
    assert (ok, reason) == (False, "adverse_drift_exceeded")

    # 4. BUY price moved favorably down -2% -> adverse drift is negative, allowed
    ok, reason = should_escalate_to_market(
        pol, side="BUY", age_sec=185.0, initial_price=100.0, current_price=98.0, remaining_qty=0.5
    )
    assert (ok, reason) == (True, "escalate_market_timeout")

    # 5. SELL dropped -2.0% (> 1.5% cap) -> blocked; -1.0% with G_PROF OK -> allowed
    ok, reason = should_escalate_to_market(
        pol, side="SELL", age_sec=185.0, initial_price=100.0, current_price=98.0, remaining_qty=1.0
    )
    assert (ok, reason) == (False, "adverse_drift_exceeded")

    ok, reason = should_escalate_to_market(
        pol, side="SELL", age_sec=185.0, initial_price=100.0, current_price=99.0, remaining_qty=1.0, profit_guard_ok=False
    )
    assert (ok, reason) == (False, "profit_guard_blocked")

    ok, reason = should_escalate_to_market(
        pol, side="SELL", age_sec=185.0, initial_price=100.0, current_price=99.0, remaining_qty=1.0, profit_guard_ok=True
    )
    assert (ok, reason) == (True, "escalate_market_timeout")

    # 6. High-fee venue blocked unless explicitly allowed
    ok, reason = should_escalate_to_market(
        pol,
        side="BUY",
        age_sec=190.0,
        initial_price=100.0,
        current_price=100.5,
        remaining_qty=1.0,
        crossing_fee_eligible=False,
    )
    assert (ok, reason) == (False, "high_fee_venue_blocked")

    # 7. Zero remaining qty or passive policy blocked
    ok, reason = should_escalate_to_market(
        pol, side="BUY", age_sec=190.0, initial_price=100.0, current_price=100.5, remaining_qty=0.0
    )
    assert (ok, reason) == (False, "no_remaining_qty")

    passive_pol = resolve_execution_policy("vexecutor")
    ok, reason = should_escalate_to_market(
        passive_pol, side="BUY", age_sec=500.0, initial_price=100.0, current_price=100.1, remaining_qty=1.0
    )
    assert (ok, reason) == (False, "escalation_disabled")


def test_defer_wait_propagates_from_order_guard_to_order_retry(monkeypatch) -> None:
    import order_guard
    import order_retry
    from types import SimpleNamespace

    prov = SimpleNamespace(name="binance")
    monkeypatch.setattr(order_guard, "check_math_profit_reference", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        order_guard,
        "check_intelligence_guards",
        lambda *_a, **_kw: (False, "DEFER_WAIT:severe_taker_selling_dominated", 0.0),
    )
    verdict = order_guard.evaluate_profit_guard(
        prov, "HYPEUSDC", "BUY", 62.5, 0.01, qty=2.0, evaluate_intelligence=True
    )
    assert verdict.allowed is False
    assert verdict.reason == "defer_wait"
    assert order_retry.is_non_failure_deferral(verdict.reason) is True
    assert classify_refusal_disposition(verdict.reason) == RefusalDisposition.DEFERRED


def test_qlimit2_parabolic_defer_wait_tags_and_propagates_as_deferred(monkeypatch) -> None:
    import order_guard
    import order_retry
    import qlimit_order_guard as qog
    from types import SimpleNamespace
    from intelligence.internal.guards.guard_decision import BrakeAction, tag_defer_wait_reason
    from order_executor.policy import is_defer_wait_reason

    assert tag_defer_wait_reason(BrakeAction.DEFER_WAIT, "parabolic_surge_active") == "DEFER_WAIT:parabolic_surge_active"
    assert tag_defer_wait_reason(BrakeAction.DEFER_WAIT, "DEFER_WAIT:already") == "DEFER_WAIT:already"
    assert tag_defer_wait_reason(BrakeAction.HARD_VETO, "trend_exhausted") == "trend_exhausted"
    assert is_defer_wait_reason("defer_wait") is True
    assert is_defer_wait_reason("DEFER_WAIT:parabolic_surge_active") is True
    assert is_defer_wait_reason("intelligence_guard") is False

    history = [(100.0, 50000.0), (200.0, 52000.0), (300.0, 65000.0)]
    margins = {
        **order_guard._load_margins(),
        "intelligence_guards_mode": "enforce",
        "internal_guard_mode": "enforce",
        "parabolic_surge_pct": 10.0,
        "parabolic_pullback_pct": 2.0,
        "weibull_exhaustion_policy": "off",
    }
    ok, reason, scale = qog.check_qlimit2_order_guards(
        "BTCUSDC", "BUY", 65000.0, price_history=history, margins=margins, now=300.0,
    )
    assert ok is False and scale == 0.0
    assert reason.startswith("DEFER_WAIT:") and "parabolic_surge_active" in reason

    prov = SimpleNamespace(name="binance")
    monkeypatch.setattr(order_guard, "check_math_profit_reference", lambda *_a, **_kw: True)
    monkeypatch.setattr(order_guard, "check_intelligence_guards", lambda *_a, **_kw: (ok, reason, scale))
    verdict = order_guard.evaluate_profit_guard(
        prov, "BTCUSDC", "BUY", 65000.0, 0.01, qty=0.01, evaluate_intelligence=True
    )
    assert verdict.allowed is False
    assert verdict.reason == "defer_wait"
    assert order_retry.is_non_failure_deferral(verdict.reason) is True
    assert classify_refusal_disposition(verdict.reason) == RefusalDisposition.DEFERRED


def test_wave_a_policy_qty_zero_after_policy_and_resolve_outbox_failure_action() -> None:
    from order_executor.policy import is_retryable_post_only_venue_refusal, resolve_outbox_failure_action

    # qty_zero_after_policy is transient (balance/policy can recover), not permanent
    assert classify_refusal_disposition("qty_zero_after_policy") == RefusalDisposition.RETRY_TRANSIENT
    assert is_retryable_post_only_venue_refusal("venue_status:BADALOPXREJECTED", post_only=True) is True
    assert is_retryable_post_only_venue_refusal("venue_status:BADALOPXREJECTED", post_only=False) is False
    assert is_retryable_post_only_venue_refusal("venue_status:MINTRADENTLREJECTED", post_only=True) is False

    # Ambiguous submission_state != 'refused' NEVER drops or defers, regardless of reason
    assert resolve_outbox_failure_action("defer_wait", submission_state="unknown") == ("failure", False)
    assert resolve_outbox_failure_action(
        "below_min_notional", submission_state="unknown", drop_permanent_disposition=True
    ) == ("failure", False)
    # Post-only venue rejection retries with rotated CID; non-post-only venue_status:REJECTED drops
    assert resolve_outbox_failure_action(
        "venue_status:BADALOPXREJECTED", submission_state="refused", post_only=True
    ) == ("failure", True)
    assert resolve_outbox_failure_action(
        "venue_status:REJECTED", submission_state="refused", post_only=False
    ) == ("success", False)
    assert resolve_outbox_failure_action(
        "defer_wait", submission_state="refused", drop_permanent_disposition=True
    ) == ("deferred", False)
    # M4: venue_status:BADALOPXREJECTED must respect post_only=False (consistent with is_retryable_post_only_venue_refusal)
    assert resolve_outbox_failure_action(
        "venue_status:BADALOPXREJECTED", submission_state="refused", post_only=False
    ) == ("success", False)
    # Non-venue_status post-only cross rejection message still retries without CID rotation
    assert resolve_outbox_failure_action(
        "Post only order would have immediately matched", submission_state="refused", post_only=False
    ) == ("failure", False)


