"""Regression tests for the profit-release guard fixes.

1. The intelligence cache key carries the profit-release state, so a deep-profit verdict never leaks to a shallow SELL.
2. ``profit_release_active`` is the single predicate shared by the cache key and the external guards.
3. A failed gate read on a SELL is not labelled as a stop-loss override.
"""
import pytest

import guard_hierarchy as gh
from providers.ai_survival_guard import GATE_READ_FAILURE_REASONS, evaluate_ai_guard_lane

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


def test_sell_trend_deferred_still_blocks_at_any_confidence():
    ok, _usd, rsn, _metrics = evaluate_ai_guard_lane(
        decision="SELL", symbol="BTC", venue="binance", confidence=0.99, gate_reason="trend_deferred",
        effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.85,
    )
    assert ok is False and "not overridable" in rsn


def test_buy_gate_read_failure_keeps_confidence_gate():
    ok, _usd, _rsn, _metrics = evaluate_ai_guard_lane(
        decision="BUY", symbol="BTC", venue="binance", confidence=0.10, gate_reason="gate_unavailable",
        effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.85,
    )
    assert ok is False


def test_sell_profit_override_still_labelled_override():
    ok, _usd, _rsn, metrics = evaluate_ai_guard_lane(
        decision="SELL", symbol="BTC", venue="binance", confidence=0.10, gate_reason="profit_guard",
        effective_usd=800.0, min_notional_usd=10.0, override_min_confidence=0.85,
    )
    assert ok is True
    assert metrics["guard_lane"] == "override"
