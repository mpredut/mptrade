"""Regression tests for the profit-release guard fixes and structured ProfitGuardVerdict.

1. The intelligence cache key carries the profit-release state, so neither shallow->deep nor deep->shallow
   SELL verdicts leak across the same regime context (even with legacy cache keys).
2. ``profit_release_active`` is the single predicate shared by the cache key and the external guards.
3. ``evaluate_profit_guard`` returns an explicit ``ProfitGuardVerdict`` carrying ``suggested_scale`` even
   when ``regime_context`` is None.
4. ``evaluate_ai_guard_lane`` blocks ``invalid_order`` on both sides, fails closed on BUY ``gate_unavailable``,
   and keeps SELL ``gate_unavailable`` on ``gate_read_failure`` (never ``override``).
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import guard_hierarchy as gh
import order_guard
from providers.ai_survival_guard import (
    GATE_READ_FAILURE_REASONS,
    NON_OVERRIDABLE_GATE_REASONS,
    evaluate_ai_guard_lane,
    resolve_ai_gate_reprice,
)

MARGINS = {"profit_release_diff_mult": 3.0, "profit_release_scale": 0.50}


def test_profit_release_active_requires_sell_depth_at_multiple():
    assert gh.profit_release_active("SELL", 3.0, MARGINS) is True
    assert gh.profit_release_active("SELL", 2.99, MARGINS) is False
    assert gh.profit_release_active("SELL", None, MARGINS) is False
    assert gh.profit_release_active("BUY", 5.0, MARGINS) is False
    assert gh.profit_release_active("SELL", 5.0, {}) is False


def test_intel_cache_key_separates_profit_release_state():
    shallow = gh.make_intel_cache_key("SELL", set(), profit_release=False)
    deep = gh.make_intel_cache_key("SELL", set(), profit_release=True)
    assert shallow != deep
    assert shallow == gh.make_intel_cache_key("SELL", set())
    assert deep[0] == "SELL"


@pytest.mark.parametrize("reason", sorted(GATE_READ_FAILURE_REASONS))
def test_sell_gate_read_failure_proceeds_without_override_label(reason):
    ok, _usd, rsn, metrics = evaluate_ai_guard_lane(
        decision="SELL", symbol="BTC", venue="binance", confidence=0.10, gate_reason=reason,
        effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.85,
    )
    assert ok is True and rsn == ""
    assert metrics["guard_lane"] == "gate_read_failure"


def test_a_refused_buy_names_the_price_that_passes_rounded_down():
    common = dict(symbol="BTC", venue="binance", effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.92)
    ok, _usd, rsn, metrics = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.86, gate_reason="profit_guard", gate_pass_px=45767.55, **common
    )
    assert ok is False
    assert rsn == "ai_guard_lane(BTC@binance:BUY refused by profit_guard, conf=0.86<override=0.92; passes at <=45767.5)"
    assert metrics["gate_pass_px"] == 45767.55
    _ok, _usd, rsn, _metrics = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.99, gate_reason="trend_deferred", gate_pass_px=0.10834567, **common
    )
    assert rsn == "ai_guard_lane(BTC@binance:BUY refused by trend_deferred, not overridable; a resting bid passes at <=0.108345)"
    # A SELL below the profit gate rides the stop-loss lane, and a BUY the gates pass has nothing to name.
    ok, _usd, rsn, metrics = evaluate_ai_guard_lane(
        decision="SELL", confidence=0.50, gate_reason="profit_guard", gate_pass_px=45767.55, **common
    )
    assert ok is True and rsn == "" and "gate_pass_px" not in metrics
    ok, _usd, rsn, metrics = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.86, gate_reason=None, gate_pass_px=45767.55, **common
    )
    assert ok is True and rsn == "" and "gate_pass_px" not in metrics


def test_a_near_miss_resting_bid_is_lowered_onto_the_gate_line():
    """The refusals of 6-7 Dec: bids a hair over the line are moved down onto it instead of costing a cycle."""
    common = dict(decision="BUY", margin_pct=1.15, override_min_confidence=0.92)
    # BTC 45,950 against 45,767.55 and HYPE 61.25 against 61.216: under one margin away, so the line is used
    assert resolve_ai_gate_reprice(
        price=45950.0, gate_reason="profit_guard", gate_pass_px=45767.55, confidence=0.85, **common
    ) == 45767.55
    assert resolve_ai_gate_reprice(
        price=61.25, gate_reason="profit_guard", gate_pass_px=61.216, confidence=0.86, invalidation_px=58.2, **common
    ) == 61.216
    # The short-trend gate has no override lane: a shallow resting bid moves whatever the confidence
    assert resolve_ai_gate_reprice(
        price=61.05, gate_reason="trend_deferred", gate_pass_px=60.9, confidence=0.95, **common
    ) == 60.9
    # A profit refusal at override confidence is the AI's own lane and keeps its price
    assert resolve_ai_gate_reprice(
        price=45950.0, gate_reason="profit_guard", gate_pass_px=45767.55, confidence=0.92, **common
    ) is None
    # A miss of one margin or more is another level: it stays refused (the refusal names the passing price)
    assert resolve_ai_gate_reprice(
        price=46400.0, gate_reason="profit_guard", gate_pass_px=45767.55, confidence=0.85, **common
    ) is None
    # Never up, never to or under the plan's invalidation, never for a SELL, an unreadable gate or disabled lanes
    assert resolve_ai_gate_reprice(
        price=45700.0, gate_reason="profit_guard", gate_pass_px=45767.55, confidence=0.85, **common
    ) is None
    assert resolve_ai_gate_reprice(
        price=45950.0, gate_reason="profit_guard", gate_pass_px=45767.55, confidence=0.85, invalidation_px=45800.0, **common
    ) is None
    assert resolve_ai_gate_reprice(
        price=45950.0, gate_reason="profit_guard", gate_pass_px=45767.55, confidence=0.85, **{**common, "decision": "SELL"}
    ) is None
    for reason in (None, "gate_unavailable", "invalid_order"):
        assert resolve_ai_gate_reprice(
            price=45950.0, gate_reason=reason, gate_pass_px=45767.55, confidence=0.85, **common
        ) is None
    for override in ({"margin_pct": None}, {"override_min_confidence": 0.0}):
        assert resolve_ai_gate_reprice(
            price=45950.0, gate_reason="profit_guard", gate_pass_px=45767.55, confidence=0.85, **{**common, **override}
        ) is None
    assert resolve_ai_gate_reprice(
        price=45950.0, gate_reason="profit_guard", gate_pass_px=None, confidence=0.85, **common
    ) is None


@pytest.mark.parametrize("reason", sorted(NON_OVERRIDABLE_GATE_REASONS))
@pytest.mark.parametrize("side", ("BUY", "SELL"))
def test_non_overridable_reasons_block_both_sides_at_any_confidence(reason, side):
    ok, _usd, rsn, _metrics = evaluate_ai_guard_lane(
        decision=side, symbol="BTC", venue="binance", confidence=0.99, gate_reason=reason,
        effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.85,
    )
    assert ok is False and "not overridable" in rsn


def test_buy_gate_read_failure_fails_closed_at_any_confidence():
    for conf in (0.10, 0.99):
        ok, _usd, rsn, _metrics = evaluate_ai_guard_lane(
            decision="BUY", symbol="BTC", venue="binance", confidence=conf, gate_reason="gate_unavailable",
            effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.85,
        )
        assert ok is False and "fail-closed" in rsn


def test_sell_profit_override_still_labelled_override():
    ok, _usd, _rsn, metrics = evaluate_ai_guard_lane(
        decision="SELL", symbol="BTC", venue="binance", confidence=0.10, gate_reason="profit_guard",
        effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.85,
    )
    assert ok is True
    assert metrics["guard_lane"] == "override"


def test_check_intelligence_guards_shallow_and_deep_sell_isolated_on_same_regime_context(monkeypatch):
    ctx = SimpleNamespace(
        symbol="HYPEUSDC",
        provider="hyperliquid",
        is_valid_for=lambda **kw: True,
        resolved_trend="bull",
    )
    margins = {
        "intelligence_guards_mode": "enforce",
        "internal_guard_mode": "off",
        "external_guard_mode": "enforce",
        "whale_guard_mode": "enforce",
        "orderbook_wall_guard_mode": "off",
        "funding_guard_mode": "off",
        "llm_guard_mode": "off",
        "geopolitical_guard_mode": "off",
        "profit_release_diff_mult": 3.0,
        "profit_release_scale": 0.50,
    }
    monkeypatch.setattr(order_guard, "_load_margins", lambda: margins)

    def _fake_raw(_prov, _sym, side, _px, **kw):
        if gh.profit_release_active(side, kw.get("profit_depth"), margins):
            return True, "whale_squeeze (profit_release)", 0.50
        return False, "whale_squeeze_or_accumulation_active", 0.0

    monkeypatch.setattr(order_guard, "_evaluate_intelligence_guards_raw", _fake_raw)
    monkeypatch.setattr(
        order_guard._llm_order_guard,
        "evaluate_and_merge_high_stake_guard",
        lambda scale, reason, **kw: (True, reason, scale),
    )

    # Order 1: shallow SELL -> blocked, cached under base key ("SELL", frozenset()).
    ok_shallow, rsn_shallow, sc_shallow = order_guard.check_intelligence_guards(
        None, "HYPEUSDC", "SELL", 60.0, regime_context=ctx, qty=10.0, profit_depth=1.5
    )
    assert (ok_shallow, sc_shallow) == (False, 0.0)
    assert "whale_squeeze" in rsn_shallow

    # Order 2: deep SELL on the SAME regime_context -> must NOT inherit shallow legacy cache veto.
    ok_deep, rsn_deep, sc_deep = order_guard.check_intelligence_guards(
        None, "HYPEUSDC", "SELL", 66.0, regime_context=ctx, qty=10.0, profit_depth=4.0
    )
    assert (ok_deep, sc_deep) == (True, 0.50)
    assert "profit_release" in rsn_deep

    # Order 3: fresh regime_context in reverse order (deep -> shallow) must NOT leak release into shallow.
    ctx2 = SimpleNamespace(
        symbol="HYPEUSDC", provider="hyperliquid", is_valid_for=lambda **kw: True, resolved_trend="bull"
    )
    ok_d2, _, sc_d2 = order_guard.check_intelligence_guards(
        None, "HYPEUSDC", "SELL", 66.0, regime_context=ctx2, qty=10.0, profit_depth=4.0
    )
    assert (ok_d2, sc_d2) == (True, 0.50)
    ok_s2, _, sc_s2 = order_guard.check_intelligence_guards(
        None, "HYPEUSDC", "SELL", 60.0, regime_context=ctx2, qty=10.0, profit_depth=1.5
    )
    assert (ok_s2, sc_s2) == (False, 0.0)


def test_evaluate_profit_guard_explicit_scale_applies_without_regime_context(monkeypatch):
    from instrument import Instrument

    prov = SimpleNamespace(
        name="binance",
        last_opposite_fill=lambda sym, side: 100.0,
        round_quantity=lambda sym, q: round(q, 4),
    )
    monkeypatch.setattr(
        order_guard,
        "get_profit_guard_mode_cfg",
        lambda *_a, **_k: "last",
    )
    captured: dict = {}

    def _fake_intel(_prov, _sym, _side, _px, **kw):
        captured["profit_depth"] = kw.get("profit_depth")
        return True, "whale_squeeze (profit_release)", 0.50

    monkeypatch.setattr(order_guard, "check_intelligence_guards", _fake_intel)

    verdict = order_guard.evaluate_profit_guard(
        prov, "BTCUSDC", "SELL", 105.0, 1.0, regime_context=None, qty=2.0
    )
    assert verdict.allowed is True
    assert verdict.suggested_scale == pytest.approx(0.50)
    assert verdict.profit_depth == pytest.approx(5.0)
    assert captured["profit_depth"] == pytest.approx(5.0)

    # Instrument._apply_late_intelligence_scale applies explicit_scale even with regime_context=None.
    inst = Instrument.__new__(Instrument)
    inst._provider = prov
    inst.symbol = "BTCUSDC"
    monkeypatch.setattr("instrument.check_order_filter_refusal", lambda *a, **k: None)
    scaled_qty, new_scale, err = inst._apply_late_intelligence_scale(
        2.0, 105.0, False, False, None, 1.0, side_u="SELL", explicit_scale=verdict.suggested_scale
    )
    assert err is None
    assert scaled_qty == pytest.approx(1.0)
    assert new_scale == pytest.approx(0.50)


def test_is_resting_limit_skips_price_lookup_on_sell():
    from instrument import Instrument

    inst = Instrument.__new__(Instrument)
    inst._provider = SimpleNamespace(name="binance")
    inst.symbol = "BTCUSDC"
    inst.price = MagicMock(side_effect=AssertionError("price() must not be called for SELL"))
    ctx = SimpleNamespace(is_market=False, side_u="SELL", price=100.0)
    assert inst._is_resting_limit(ctx) is False
    inst.price.assert_not_called()


def test_sell_with_misplaced_plan_levels_is_not_blocked_but_a_buy_still_is():
    """A SELL whose plan levels sit on the wrong side of its price drops them; the same mistake still refuses a BUY.

    The four SELL cases are the live refusals of 8-14 Dec 2026: the model wrote its sale price as ``target_px``
    (or a BUY-style invalidation under the price) and each one cost an exit a cycle.
    """
    from providers.ai_survival_guard import evaluate_ai_target_ev_guard

    for symbol, venue, px, plan in (
        ("SPCX_US_EQ", "t212", 134.35, {"target_px": 134.35, "invalidation_px": 127.1}),
        ("ARBUSDC", "binance", 0.1008, {"invalidation_px": 0.0975}),
        ("BTCUSDC", "binance", 47380.0, {"target_px": 47380.0}),
        ("TAOUSDC", "binance", 156.5, {"target_px": 156.5}),
    ):
        intent = {"decision": "SELL", "urgency": "NORMAL", "order_type": "LIMIT", "limit_price": px, **plan}
        allowed, reason, _ = evaluate_ai_target_ev_guard(
            intent, decision="SELL", symbol=symbol, venue=venue, price=px, require_buy_plan=True
        )
        assert allowed and reason == "", (symbol, reason)

    buy = {"decision": "BUY", "order_type": "LIMIT", "limit_price": 47000.0, "target_px": 47000.0, "invalidation_px": 46000.0}
    allowed, reason, _ = evaluate_ai_target_ev_guard(
        buy, decision="BUY", symbol="BTCUSDC", venue="binance", price=47000.0, require_buy_plan=True
    )
    assert not allowed and reason.startswith("ai_invalid_trade_plan(")
