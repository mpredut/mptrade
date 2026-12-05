"""FallBuyer: pure trigger math, episode gating and the tracked bid lifecycle."""
import numpy as np
import pytest

import fallbuyer as fb
from order_lifecycle import TrackedOrderResult
from providers import order_id_context


NOW = 1_800_000_000.0


def _series(points):
    """``points``: (minutes_ago, price) pairs, oldest first."""
    return np.array([NOW - m * 60.0 for m, _ in points]), np.array([p for _, p in points])


def test_window_thresholds_derive_from_the_anchor_by_sqrt_time():
    assert fb.window_trigger_pct(fb.FALL_ANCHOR_WINDOW_MIN) == pytest.approx(fb.FALL_TRIGGER_PCT)
    assert fb.window_trigger_pct(fb.FALL_ANCHOR_WINDOW_MIN * 4) == pytest.approx(fb.FALL_TRIGGER_PCT * 2)


def test_no_trigger_on_a_small_fall_or_a_stale_series():
    assert fb.evaluate_fall(*_series([(300, 100.0), (60, 100.0), (0, 97.0)]), NOW) is None
    ts, px = _series([(300, 100.0), (60, 100.0), (0, 90.0)])
    assert fb.evaluate_fall(ts, px, NOW + 3600.0) is None
    assert fb.evaluate_fall(np.array([]), np.array([]), NOW) is None


def test_bid_depth_scales_with_the_observed_fall():
    fall = fb.evaluate_fall(*_series([(61, 100.0), (30, 99.0), (0, 95.0)]), NOW)
    assert fall["window_min"] == 60 and fall["fall_pct"] == pytest.approx(5.0)
    assert fall["bid_price"] == pytest.approx(95.0 * (1 - fb.BID_DEPTH_RATIO * 0.05))
    assert fall["validity_sec"] == pytest.approx(fb.BID_VALIDITY_WINDOWS * 3600.0)


def test_widest_triggered_window_wins():
    fall = fb.evaluate_fall(*_series([(241, 100.0), (61, 95.0), (0, 90.0)]), NOW)
    assert fall["window_min"] == 240 and fall["fall_pct"] == pytest.approx(10.0)


class _Lifecycle:
    def __init__(self):
        self.submitted, self.reconcile_outcome = [], "active"

    def new_intent(self, **kw):
        return {**kw, **kw.pop("metadata")}

    def submit(self, intent, *, persist, submit):
        self.submitted.append(intent)
        persist(intent)
        return TrackedOrderResult("active", intent)

    def reconcile(self, intent, *, persist):
        return TrackedOrderResult(self.reconcile_outcome, intent, object() if self.reconcile_outcome == "terminal" else None)


@pytest.fixture
def harness(monkeypatch):
    lifecycle, saved = _Lifecycle(), []
    monkeypatch.setattr(fb, "_lifecycle", lambda symbol, validity_sec: lifecycle)
    monkeypatch.setattr(fb.FallbuyerStateStore, "save_state", lambda root, path: saved.append(dict(root)))
    monkeypatch.setattr(fb, "_read_series", lambda symbol, symbols, now_ts: _series([(61, 100.0), (0, 95.0)]))

    class _Provider:
        def free_balance(self, asset):
            return 200.0

    monkeypatch.setattr(fb.mkt, "provider_name_for", lambda symbol: "binance")
    monkeypatch.setattr(fb.mkt, "provider_by_name", lambda name: _Provider())
    return lifecycle


def test_one_bid_per_episode_capped_by_budget_and_free_cash(harness):
    root = {}
    fb.evaluate_symbol("BTCUSDC", 500.0, ["BTCUSDC"], root, "state.json", NOW)
    (intent,) = harness.submitted
    assert intent["side"] == "BUY" and intent["client_order_id"].startswith("FB_")
    assert intent["requested_qty"] * intent["requested_price"] == pytest.approx(200.0)
    assert order_id_context.resolve_order_owner(intent["client_order_id"]) == "fallbuyer"
    assert not order_id_context.is_order_repriceable_by_monitororder(intent["client_order_id"])
    assert order_id_context.bot_priority_rank(intent["client_order_id"]) == 0

    # The bid is pending: nothing new is submitted, and once it closes the same episode stays spent.
    fb.evaluate_symbol("BTCUSDC", 500.0, ["BTCUSDC"], root, "state.json", NOW + 60.0)
    harness.reconcile_outcome = "terminal"
    fb.evaluate_symbol("BTCUSDC", 500.0, ["BTCUSDC"], root, "state.json", NOW + 120.0)
    assert "pending" not in root["BTCUSDC"]
    fb.evaluate_symbol("BTCUSDC", 500.0, ["BTCUSDC"], root, "state.json", NOW + 180.0)
    assert len(harness.submitted) == 1


def test_a_continuing_fall_keeps_the_episode_open(harness):
    root = {"BTCUSDC": {"last_trigger_ts": NOW - fb.EPISODE_COOLDOWN_SECONDS + 60.0}}
    fb.evaluate_symbol("BTCUSDC", 500.0, ["BTCUSDC"], root, "state.json", NOW)
    assert not harness.submitted and root["BTCUSDC"]["last_trigger_ts"] == NOW
    root["BTCUSDC"]["last_trigger_ts"] = NOW - fb.EPISODE_COOLDOWN_SECONDS - 60.0
    fb.evaluate_symbol("BTCUSDC", 500.0, ["BTCUSDC"], root, "state.json", NOW)
    assert len(harness.submitted) == 1


def test_only_opted_in_instruments_are_traded():
    assert fb._budgets() == {"BTCUSDC": 500.0}


def test_profit_guard_mode_resolves_for_the_module():
    import order_guard

    assert order_guard.get_profit_guard_mode_cfg("binance", "BUY", module=fb.MODULE) == order_guard.get_profit_guard_mode_cfg("binance", "BUY")
