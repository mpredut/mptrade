"""VExecutor: the bid plan of a fall leg, episode gating, the tracked bid lifecycle and observe-only patterns."""
from types import SimpleNamespace

import numpy as np
import pytest

import vexecutor as vx
import vsignal
import order_guard
from instrument import Instrument
from order_lifecycle import TrackedOrderLifecycle
from providers import order_id_context
from providers.strategy_executor import OrderStatus


NOW = 1_800_000_000.0
STATE = "state.json"
ANCHOR_PCT = 4.0


def _series(points):
    """``points``: (minutes_ago, price) pairs, oldest first."""
    return np.array([NOW - m * 60.0 for m, _ in points]), np.array([p for _, p in points])


def test_window_thresholds_derive_from_the_anchor_by_sqrt_time():
    anchor_min = vx.ANCHOR_WINDOW_MIN
    assert vsignal.window_trigger_pct(ANCHOR_PCT, anchor_min, anchor_min) == pytest.approx(ANCHOR_PCT)
    assert vsignal.window_trigger_pct(ANCHOR_PCT, anchor_min * 4, anchor_min) == pytest.approx(ANCHOR_PCT * 2)


def test_no_trigger_on_a_small_fall_or_a_stale_series():
    assert vx.evaluate_fall(*_series([(300, 100.0), (60, 100.0), (0, 97.0)]), NOW, ANCHOR_PCT) is None
    ts, px = _series([(300, 100.0), (60, 100.0), (0, 90.0)])
    assert vx.evaluate_fall(ts, px, NOW + 3600.0, ANCHOR_PCT) is None
    assert vx.evaluate_fall(np.array([]), np.array([]), NOW, ANCHOR_PCT) is None


def test_the_trigger_is_calibrated_per_instrument():
    series = _series([(300, 100.0), (60, 100.0), (0, 96.8)])
    assert vx.evaluate_fall(*series, NOW, 4.0) is None
    assert vx.evaluate_fall(*series, NOW, 3.0)["fall_pct"] == pytest.approx(3.2)


def test_bid_depth_scales_with_the_observed_fall():
    fall = vx.evaluate_fall(*_series([(61, 100.0), (30, 99.0), (0, 95.0)]), NOW, ANCHOR_PCT)
    assert fall["window_min"] == 60 and fall["fall_pct"] == pytest.approx(5.0)
    assert fall["bid_price"] == pytest.approx(95.0 * (1 - vx.BID_DEPTH_RATIO * 0.05))
    assert fall["validity_sec"] == pytest.approx(vx.BID_VALIDITY_WINDOWS * 3600.0)


def test_a_gap_at_the_window_start_or_a_bad_price_never_triggers():
    # No sample near the start of either window: an old price must not stand in for it.
    assert vx.evaluate_fall(*_series([(300, 100.0), (0, 90.0)]), NOW, ANCHOR_PCT) is None
    # Non-finite and non-positive prices are dropped, so the last good sample is the reference.
    fall = vx.evaluate_fall(*_series([(61, 100.0), (60.5, float("nan")), (60.2, 0.0), (0, 95.0)]), NOW, ANCHOR_PCT)
    assert fall["fall_pct"] == pytest.approx(5.0) and fall["bid_price"] == pytest.approx(95.0 * (1 - vx.BID_DEPTH_RATIO * 0.05))


def test_widest_triggered_window_wins():
    fall = vx.evaluate_fall(*_series([(241, 100.0), (61, 95.0), (0, 90.0)]), NOW, ANCHOR_PCT)
    assert fall["window_min"] == 240 and fall["fall_pct"] == pytest.approx(10.0)


def test_episode_clock_restarts_only_after_a_full_cooldown_without_triggers():
    first = vx._mark_trigger({}, NOW)
    assert first == {"last_trigger_ts": NOW, "episode_ts": NOW}
    later = vx._mark_trigger(first, NOW + vx.EPISODE_COOLDOWN_SECONDS - 60.0)
    assert later["episode_ts"] == NOW and later["last_trigger_ts"] == NOW + vx.EPISODE_COOLDOWN_SECONDS - 60.0
    # Every trigger refreshes the clock, so a slide that keeps triggering stays one episode.
    assert vx._mark_trigger(later, later["last_trigger_ts"] + vx.EPISODE_COOLDOWN_SECONDS - 60.0)["episode_ts"] == NOW
    fresh_ts = later["last_trigger_ts"] + vx.EPISODE_COOLDOWN_SECONDS + 60.0
    assert vx._mark_trigger(later, fresh_ts)["episode_ts"] == fresh_ts
    # State written before episodes were tracked joins the running episode.
    assert vx._mark_trigger({"last_trigger_ts": NOW - 60.0}, NOW)["episode_ts"] == NOW


class _Venue:
    """Fake market API behind the real ``TrackedOrderLifecycle`` and ``mkt.place``."""

    def __init__(self):
        self.now = NOW
        self.refuse_reason = None
        self.ambiguous = False
        self.lookup_error = False
        self.places = []
        self.cancelled = []
        self.status = OrderStatus("open", 0.0, 0.0, 0.0)
        self.falling = True

    def place(self, symbol, side, price, qty, **kwargs):
        self.places.append({"symbol": symbol, "side": side, "price": price, "qty": qty, **kwargs})
        if self.ambiguous:  # No order ID and no refusal.
            return None
        if self.refuse_reason:
            kwargs["_outcome_context"].update(accepted=False, state="refused", reason=self.refuse_reason)
            return None
        return {"orderId": "777", "status": "NEW", "price": price, "origQty": qty}

    def order_by_client_id(self, symbol, client_order_id, *, provider_name=None):
        if self.lookup_error:
            raise ConnectionError("venue lookup timed out")
        return None

    def order_status(self, symbol, order_id, *, provider_name=None):
        return self.status

    def cancel_order(self, symbol, order_id, *, provider_name=None):
        self.cancelled.append(order_id)
        self.status = OrderStatus("canceled", 0.0, 0.0, 0.0)

    def series(self):
        return (
            np.array([self.now - 61 * 60.0, self.now]),
            np.array([100.0, 95.0 if self.falling else 99.0]),
        )

    def step(self, root, seconds=60.0):
        self.now += seconds
        vx.evaluate_symbol("BTCUSDC", 500.0, ANCHOR_PCT, ["BTCUSDC"], root, STATE, self.now)


@pytest.fixture
def venue(monkeypatch):
    v = _Venue()
    monkeypatch.setattr(
        vx, "_lifecycle",
        lambda symbol, validity_sec: TrackedOrderLifecycle(
            v, provider_name="binance", missing_confirmations=vx.ORDER_MISSING_CONFIRMATIONS,
            retry_on_lookup_error=False, max_age_seconds=validity_sec, clock=lambda: v.now,
        ),
    )
    monkeypatch.setattr(vx.VexecutorStateStore, "save_state", lambda root, path: None)
    monkeypatch.setattr(vx, "_read_series", lambda symbol, symbols, now_ts: v.series())
    monkeypatch.setattr(vx.mkt, "place", v.place)
    monkeypatch.setattr(vx.mkt, "provider_name_for", lambda symbol: "binance")
    monkeypatch.setattr(vx.mkt, "provider_by_name", lambda name: SimpleNamespace(free_balance=lambda asset: 200.0))
    return v


def test_one_bid_per_episode_capped_by_budget_and_free_cash(venue):
    root = {}
    venue.step(root)
    (order,) = venue.places
    cid = order["client_order_id"]
    assert order["side"] == "BUY" and order["module"] == vx.MODULE
    assert order["bypass_guards"] == vx.BYPASS_GUARDS == {"G_QLIMIT1", "GI_WHALE", "GLLM1", "GI_OBOOK"}
    # The short-trend gate is left to Instrument.place(), which exempts a resting bid by one shared rule.
    assert order["wait_for_trend"] is True
    # Free cash is 200: the bid takes the reserve share of it, since the 500 budget is larger.
    assert order["qty"] * order["price"] == pytest.approx(200.0 * vx.MAX_FREE_CASH_RATIO)
    assert order["price"] == pytest.approx(95.0 * (1 - vx.BID_DEPTH_RATIO * 0.05))
    assert cid.startswith("VX_") and order_id_context.resolve_order_owner(cid) == "vexecutor"
    assert not order_id_context.is_order_repriceable_by_monitororder(cid)
    assert order_id_context.bot_priority_rank(cid) == 0
    assert root["BTCUSDC"]["pending"]["order_id"] == "777"

    # While the bid rests nothing new is submitted; once it fills the episode stays spent.
    venue.step(root)
    venue.status = OrderStatus("closed", order["qty"], 200.0, 0.2)
    venue.step(root)
    assert "pending" not in root["BTCUSDC"]
    venue.step(root)
    assert len(venue.places) == 1


def test_the_budget_caps_the_bid_when_free_cash_is_plentiful(venue):
    venue.now += 60.0
    vx.evaluate_symbol("BTCUSDC", 40.0, ANCHOR_PCT, ["BTCUSDC"], {}, STATE, venue.now)
    (order,) = venue.places
    assert order["qty"] * order["price"] == pytest.approx(40.0)


def test_a_refused_attempt_leaves_the_episode_open_and_is_retried_under_the_same_id(venue):
    root = {}
    venue.refuse_reason = "qty_zero_after_policy"
    venue.step(root)
    venue.step(root)
    assert len(venue.places) == 2 and "pending" not in root["BTCUSDC"] and "bid_episode_ts" not in root["BTCUSDC"]
    # The fall pauses and comes back hours later inside the same episode: the bid is still owed.
    venue.falling = False
    venue.step(root, 3 * 3600.0)
    assert len(venue.places) == 2
    venue.falling, venue.refuse_reason = True, None
    venue.step(root)
    assert len(venue.places) == 3 and root["BTCUSDC"]["pending"]["order_id"] == "777"
    assert len({p["client_order_id"] for p in venue.places}) == 1
    venue.step(root)
    assert len(venue.places) == 3


def test_an_unfilled_bid_is_cancelled_after_its_validity_and_spends_the_episode(venue):
    root = {}
    venue.step(root)
    validity_sec = root["BTCUSDC"]["pending"]["fall"]["validity_sec"]
    venue.step(root, validity_sec - 120.0)
    assert not venue.cancelled
    venue.step(root, 240.0)
    assert venue.cancelled == ["777"] and "pending" not in root["BTCUSDC"]
    venue.step(root)
    assert len(venue.places) == 1


def test_a_submit_the_venue_never_saw_reopens_the_episode_only_after_clean_misses(venue):
    root = {}
    venue.ambiguous = True
    venue.step(root)
    assert root["BTCUSDC"]["bid_episode_ts"] == root["BTCUSDC"]["episode_ts"]
    # A failed lookup proves nothing: the bid stays tracked and is not submitted again.
    venue.lookup_error = True
    for _ in range(vx.ORDER_MISSING_CONFIRMATIONS + 2):
        venue.step(root)
    assert "pending" in root["BTCUSDC"] and len(venue.places) == 1
    # Clean "not found" answers, one per cycle, confirm the venue never held it.
    venue.lookup_error = False
    for _ in range(vx.ORDER_MISSING_CONFIRMATIONS - 1):
        venue.step(root)
    assert "pending" in root["BTCUSDC"]
    venue.step(root)
    assert "pending" not in root["BTCUSDC"] and "bid_episode_ts" not in root["BTCUSDC"]


def test_a_rise_and_a_v_are_logged_once_and_place_no_order(venue, monkeypatch, capsys):
    monkeypatch.setattr(vx, "_OBSERVED_AT", {})
    root = {}
    # A 5% rise in the last hour, then (same cycle clock) a 5% fall an hour ago that has been fully recovered.
    for series in (
        ([61, 0], [100.0, 105.0]),
        ([181, 120, 0], [100.0, 95.0, 100.0]),
    ):
        minutes, prices = series
        monkeypatch.setattr(
            vx, "_read_series",
            lambda symbol, symbols, now_ts, m=minutes, p=prices: (np.array([now_ts - x * 60.0 for x in m]), np.array(p)),
        )
        venue.step(root)
        venue.step(root)
    out = capsys.readouterr().out
    assert out.count("VSIGNAL RISE 5.00% in 60m") == 1 and out.count("VSIGNAL V 5.00% in 60m") == 1
    assert "100% retraced from 95" in out and "observed, no order" in out
    assert venue.places == [] and root == {}


def test_the_resting_bid_rule_is_the_one_the_instrument_probe_uses():
    margin_pct = order_guard.get_margin_cfg("binance")
    deep, shallow = 100.0 * (1 - (margin_pct + 0.5) / 100.0), 100.0 * (1 - (margin_pct - 0.5) / 100.0)
    assert order_guard.is_resting_bid("binance", "BUY", deep, 100.0)
    assert not order_guard.is_resting_bid("binance", "BUY", shallow, 100.0)
    assert not order_guard.is_resting_bid("binance", "SELL", deep, 100.0)
    assert not order_guard.is_resting_bid("binance", "BUY", deep, None)
    assert not order_guard.is_resting_bid("binance", "BUY", 0.0, 100.0)


def test_only_opted_in_instruments_are_traded():
    assert vx._instruments() == {"BTCUSDC": (5000.0, 3.0), "HYPEUSDC": (2500.0, 4.5)}


def test_registry_validates_vexecutor_paired_keys_and_bounds(tmp_path):
    import instrument_registry as ir

    base = (
        "[btcusdc]\n"
        "provider = binance\n"
        "symbol = BTCUSDC\n"
        "base = BTC\n"
        "quote = USDC\n"
        "enabled = true\n"
        "isolation = own_ledger\n"
        "market_hours = 24x7\n"
        "role.mt = false\n"
        "role.tradeall_fire = false\n"
        "role.kalman_primary = false\n"
        "role.trailing = false\n"
        "role.assetguardian = false\n"
        "role.archive = false\n"
        "role.rtrade = false\n"
        "ai.tradable = true\n"
        "trend.step_wols_power = 2.0\n"
        "trend.fast_window_sec = 90\n"
    )
    for idx, extra in enumerate(
        (
            "vexecutor.budget_usd = 4000\n",
            "vexecutor.fall_pct = 3.0\n",
            "vexecutor.budget_usd = 0\nvexecutor.fall_pct = 3.0\n",
            "vexecutor.budget_usd = 4000\nvexecutor.fall_pct = 100.0\n",
        )
    ):
        cfg = tmp_path / f"bad_{idx}.conf"
        cfg.write_text(base + extra, encoding="utf-8")
        with pytest.raises(ValueError, match="vexecutor"):
            ir.load_registry(cfg)
    ok_cfg = tmp_path / "ok.conf"
    ok_cfg.write_text(base + "vexecutor.budget_usd = 4000\nvexecutor.fall_pct = 3.0\n", encoding="utf-8")
    specs = ir.load_registry(ok_cfg)
    assert specs["btcusdc"].number(vx.BUDGET_KEY) == 4000.0
    assert specs["btcusdc"].number(vx.FALL_PCT_KEY) == 3.0


def test_profit_guard_mode_resolves_for_the_module():
    assert order_guard.get_profit_guard_mode_cfg("binance", "BUY", module=vx.MODULE) == order_guard.get_profit_guard_mode_cfg("binance", "BUY")


def test_quantity_budget_bypass_on_buy_is_limited_to_self_capped_bots():
    prov = SimpleNamespace(
        name="Binance", execution_enabled=True, validate_symbol=lambda _s: None,
        requires_cache_permit=lambda: False, defers_smart_cancellation=lambda: False,
        supports_business_minimum=lambda: True, supports_post_only=lambda: False,
        supports_order_validity=lambda: False, guards_internally=lambda: False,
    )
    inst = Instrument("BTCUSDC", "BTCUSDC", "Binance", api=SimpleNamespace(provider_by_name=lambda _n: prov))

    def gate(module):
        ctx, err = inst._init_and_gate_pre_pipeline("BUY", 40000.0, 0.01, {"module": module, "bypass_guards": {"G_QLIMIT1"}})
        assert err is None
        return ctx.bypass_quantity_policy

    assert order_id_context.QUANTITY_POLICY_EXEMPT_BUY_BOTS == {"assetguardian", "vexecutor"}
    assert gate("vexecutor") is True and gate("assetguardian") is True
    assert gate("tradeall") is False and gate("rtrade") is False and gate(None) is False
