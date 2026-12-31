"""VExecutor: the deep bid of a fall leg, the near-market entry of a rise leg, episode gating and observe-only patterns."""
import copy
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


_AT_LAST_SAMPLE = object()  # The current price equals the last cached sample: the series file is up to date.


class _Venue:
    """Fake market API behind the real ``TrackedOrderLifecycle`` and ``mkt.place``."""

    def __init__(self):
        self.now = NOW
        self.refuse_reason = None
        self.ambiguous = False
        self.lookup_error = False
        self.places = []
        self.accepted = 0
        self.cancelled = []
        self.cancel_fill = 0.0  # What the cancelled order had filled by then.
        self.status = OrderStatus("open", 0.0, 0.0, 0.0)
        self.falling = True
        self.spot = _AT_LAST_SAMPLE
        self.armed = {vsignal.FALL: (500.0, ANCHOR_PCT)}
        self.saved = None  # The state as last written to disk.
        self.fills = []  # The rows of the venue's fill history: ``add_fill``.

    def place(self, symbol, side, price, qty, **kwargs):
        self.places.append({"symbol": symbol, "side": side, "price": price, "qty": qty, **kwargs})
        if self.ambiguous:  # No order ID and no refusal.
            return None
        if self.refuse_reason:
            kwargs["_outcome_context"].update(accepted=False, state="refused", reason=self.refuse_reason)
            return None
        self.accepted += 1  # The first accepted order is 777, the next 778.
        return {"orderId": str(776 + self.accepted), "status": "NEW", "price": price, "origQty": qty}

    def order_by_client_id(self, symbol, client_order_id, *, provider_name=None):
        if self.lookup_error:
            raise ConnectionError("venue lookup timed out")
        return None

    def order_status(self, symbol, order_id, *, provider_name=None):
        return self.status

    def cancel_order(self, symbol, order_id, *, provider_name=None):
        self.cancelled.append(order_id)
        self.status = OrderStatus("canceled", self.cancel_fill, 0.0, 0.0)

    def add_fill(self, side, price, qty, client_order_id):
        self.fills.append({
            "side": side, "price": price, "quantity": qty, "timestamp": self.now * 1000.0, "clientOrderId": client_order_id,
        })

    def provider(self, _name="binance"):
        return SimpleNamespace(
            name="binance", free_balance=lambda asset: 200.0, resolve_venue_instrument_spec=lambda name, symbol: None,
            get_trade_orders=lambda side, symbol, since_s: [row for row in self.fills if row["side"] == side],
        )

    def series(self):
        return (
            np.array([self.now - 61 * 60.0, self.now]),
            np.array([100.0, 95.0 if self.falling else 99.0]),
        )

    def save_state(self, root, path):
        self.saved = copy.deepcopy(root)

    def step(self, root, seconds=60.0):
        self.now += seconds
        before = copy.deepcopy(root)
        vx.evaluate_symbol("BTCUSDC", self.armed, ["BTCUSDC"], root, STATE, self.now)
        # Every cycle reads the state back from disk: what a cycle changes it also has to save.
        assert root == before or root == self.saved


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
    monkeypatch.setattr(vx.VexecutorStateStore, "save_state", v.save_state)
    monkeypatch.setattr(vx, "_read_series", lambda symbol, symbols, now_ts: v.series())
    monkeypatch.setattr(vx.mkt, "place", v.place)
    monkeypatch.setattr(
        vx.mkt, "get_current_price",
        lambda symbol: float(vx._read_series(symbol, [], v.now)[1][-1]) if v.spot is _AT_LAST_SAMPLE else v.spot,
    )
    monkeypatch.setattr(vx.mkt, "provider_name_for", lambda symbol: "binance")
    monkeypatch.setattr(vx.mkt, "provider_by_name", v.provider)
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

    # While the bid rests nothing new is submitted; once it fills the episode stays spent: the only
    # order that follows is the exit of the fill.
    venue.step(root)
    venue.status = OrderStatus("closed", order["qty"], 200.0, 0.2)
    venue.step(root)
    assert "pending" not in root["BTCUSDC"]
    venue.status = OrderStatus("open", 0.0, 0.0, 0.0)
    venue.step(root)
    assert [p["side"] for p in venue.places] == ["BUY", "SELL"]


def test_the_budget_caps_the_bid_when_free_cash_is_plentiful(venue):
    venue.now += 60.0
    vx.evaluate_symbol("BTCUSDC", {vsignal.FALL: (40.0, ANCHOR_PCT)}, ["BTCUSDC"], {}, STATE, venue.now)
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
    # Nothing filled, so no exit is owed either.
    assert len(venue.places) == 1 and set(root) == {"BTCUSDC"}


def _fill_bid(venue, root):
    """Place the deep bid of the default 5% fall, fill it completely and end the fall; return the bid."""
    venue.step(root)
    (bid,) = venue.places
    venue.status = OrderStatus("closed", bid["qty"], bid["qty"] * bid["price"], 0.0)
    venue.falling = False
    venue.step(root)
    venue.status = OrderStatus("open", 0.0, 0.0, 0.0)
    return bid


def _exit_records(root):
    return {key: record for key, record in root.items() if ":EXIT:" in key}


def test_the_bid_plan_carries_the_price_the_fall_started_from():
    fall = vx.evaluate_fall(*_series([(61, 100.0), (30, 99.0), (0, 95.0)]), NOW, ANCHOR_PCT)
    assert fall["exit_price"] == pytest.approx(100.0)
    # The reference of the widest triggered window, the one the fall is measured on.
    wide = vx.evaluate_fall(*_series([(241, 100.0), (61, 95.0), (0, 90.0)]), NOW, ANCHOR_PCT)
    assert wide["window_min"] == 240 and wide["exit_price"] == pytest.approx(100.0)


def test_a_filled_bid_rests_its_exit_at_the_price_the_fall_started_from(venue):
    root = {}
    bid = _fill_bid(venue, root)
    _, sell = venue.places
    ((key, record),) = _exit_records(root).items()
    assert key == f"BTCUSDC:EXIT:{int(root['BTCUSDC']['bid_episode_ts'])}"
    assert sell["side"] == "SELL" and sell["module"] == vx.MODULE and sell["kind"] == "VEXECUTOR_EXIT"
    assert sell["qty"] == pytest.approx(bid["qty"]) and sell["price"] == pytest.approx(100.0)
    # A passive limit that skips the guards: it is the second leg of an order they passed at entry.
    assert sell["post_only"] is True and sell["force"] is False and sell["wait_for_trend"] is False
    assert sell["bypass_guards"] == vx.EXIT_BYPASS_GUARDS == {"all"}
    assert sell["ttl_sec"] == pytest.approx(vx.EXIT_VALIDITY_SECONDS)
    cid = sell["client_order_id"]
    assert cid.startswith("VX_") and cid != bid["client_order_id"]
    assert order_id_context.resolve_order_owner(cid) == "vexecutor"
    assert not order_id_context.is_order_repriceable_by_monitororder(cid)
    assert order_id_context.bot_priority_rank(cid) == 0
    assert record["pending"]["order_id"] == "778" and record["qty"] == pytest.approx(bid["qty"])
    assert record["deadline_ts"] == pytest.approx(venue.now + vx.EXIT_VALIDITY_SECONDS)

    # While it rests nothing else is placed; once it fills the record is gone and nothing follows.
    venue.step(root)
    assert len(venue.places) == 2
    venue.status = OrderStatus("closed", sell["qty"], sell["qty"] * 100.0, 0.0)
    venue.step(root)
    venue.step(root)
    assert len(venue.places) == 2 and not _exit_records(root)


def test_an_exit_cancelled_early_is_put_back_for_the_time_it_has_left(venue):
    root = {}
    bid = _fill_bid(venue, root)
    ((key, record),) = _exit_records(root).items()
    deadline_ts = record["deadline_ts"]
    venue.status = OrderStatus("canceled", bid["qty"] * 0.25, 0.0, 0.0)  # Cancelled on the venue, a quarter filled.
    venue.step(root, 3600.0)
    venue.status = OrderStatus("open", 0.0, 0.0, 0.0)
    first, second = venue.places[1:]
    assert second["kind"] == "VEXECUTOR_EXIT" and second["price"] == pytest.approx(100.0)
    assert second["qty"] == pytest.approx(bid["qty"] * 0.75)
    assert second["ttl_sec"] == pytest.approx(deadline_ts - venue.now)
    # The venue held the first order, so the next one has its own client order ID.
    assert second["client_order_id"] != first["client_order_id"]
    assert root[key]["pending"]["order_id"] == "779" and root[key]["deadline_ts"] == deadline_ts
    venue.step(root)
    assert len(venue.places) == 3


def test_after_its_validity_the_exit_is_cancelled_and_the_rest_sold_at_the_market(venue):
    root = {}
    bid = _fill_bid(venue, root)
    venue.cancel_fill = bid["qty"] * 0.25
    venue.step(root, vx.EXIT_VALIDITY_SECONDS - 600.0)
    assert not venue.cancelled and len(venue.places) == 2
    venue.step(root, 600.0)
    assert venue.cancelled == ["778"]
    close = venue.places[2]
    assert close["side"] == "SELL" and close["kind"] == "VEXECUTOR_EXIT_CLOSE"
    assert close["force"] is True and close["post_only"] is False and close["bypass_guards"] == {"all"}
    assert close["qty"] == pytest.approx(bid["qty"] * 0.75)
    venue.status = OrderStatus("closed", close["qty"], close["qty"] * 90.0, 0.0)
    venue.step(root)
    venue.step(root)
    assert len(venue.places) == 3 and not _exit_records(root)


def test_a_refused_exit_is_retried_and_ends_when_nothing_sellable_is_left(venue):
    root = {}
    venue.step(root)
    (bid,) = venue.places
    venue.status = OrderStatus("closed", bid["qty"], bid["qty"] * bid["price"], 0.0)
    venue.falling = False
    # A refusal before the limit only delays the exit, and the attempt is retried under the same ID.
    venue.refuse_reason = "balance_unavailable"
    venue.step(root)
    venue.step(root)
    ((key, record),) = _exit_records(root).items()
    assert "pending" not in record and [p["side"] for p in venue.places] == ["BUY", "SELL", "SELL"]
    assert venue.places[1]["client_order_id"] == venue.places[2]["client_order_id"]
    # A remainder under the venue minimum can never be sold: the record ends.
    venue.refuse_reason = "below_min_notional"
    venue.step(root)
    assert not _exit_records(root)
    venue.step(root)
    assert len(venue.places) == 4


def test_an_exit_ends_once_the_wallet_has_not_held_the_lot_for_the_confirmations(venue):
    """The AI stop-loss or another bot sold the lot: the exit is not kept open to sell what is bought later."""
    root = {}
    _fill_bid(venue, root)
    venue.status = OrderStatus("canceled", 0.0, 0.0, 0.0)  # Someone cancelled the resting exit and took the lot.
    venue.refuse_reason = "balance_unavailable"
    for _ in range(vx.ORDER_MISSING_CONFIRMATIONS - 1):
        venue.step(root)
        assert len(_exit_records(root)) == 1
    venue.step(root)
    assert not _exit_records(root)
    attempts = len(venue.places)
    venue.refuse_reason = None  # The wallet holds the asset again: it is another bot's.
    venue.step(root)
    assert len(venue.places) == attempts


def test_an_exit_never_sells_more_than_is_left_of_its_lot(venue):
    """30 Dec 2026: 7.7546 TAO bought at 161.2 were sold in profit by the AI and tradeall while the exit rested at
    176.6. Kept, it would have sold as much of tradeall's lots at the market, at a loss, 72 hours after the buy."""
    root = {}
    bid = _fill_bid(venue, root)
    qty, px = bid["qty"], bid["price"]
    venue.step(root)
    assert not venue.cancelled  # The history does not show the bid yet: nothing is known, nothing changes.
    venue.add_fill("BUY", px, qty, bid["client_order_id"])
    venue.add_fill("BUY", px * 0.99, qty, "TA_OR_0001")
    venue.step(root)
    assert not venue.cancelled and len(venue.places) == 2
    # Sold in profit: first the cheaper lot of tradeall, then a quarter of this one. The exit is cut to the rest.
    venue.add_fill("SELL", px * 1.03, qty * 1.25, "AI_intent_1")
    venue.step(root)
    assert venue.cancelled == ["778"] and len(venue.places) == 3
    rest = venue.places[-1]
    assert rest["kind"] == "VEXECUTOR_EXIT" and rest["qty"] == pytest.approx(qty * 0.75)
    venue.status = OrderStatus("open", 0.0, 0.0, 0.0)
    venue.add_fill("BUY", px * 1.02, qty, "TA_OR_0002")  # Another bot's lot: not this exit's to sell.
    venue.add_fill("SELL", px * 1.025, qty * 0.75, "TA_OR_0003")
    venue.step(root)
    assert venue.cancelled == ["778", "779"] and not _exit_records(root)
    venue.step(root, vx.EXIT_VALIDITY_SECONDS)
    assert len(venue.places) == 3


def test_one_balance_refusal_does_not_end_an_exit_before_or_after_its_validity(venue):
    root = {}
    _fill_bid(venue, root)
    venue.status = OrderStatus("canceled", 0.0, 0.0, 0.0)
    venue.refuse_reason = "insufficient_funds"  # One balance read that failed, or a balance not yet released.
    venue.step(root)
    venue.refuse_reason = None
    venue.status = OrderStatus("open", 0.0, 0.0, 0.0)
    venue.step(root)
    ((key, record),) = _exit_records(root).items()
    assert record["pending"]["order_id"] == "779" and record["missing"] == 0
    # The same at the market close: the lot is closed by the attempt that follows the refused one.
    venue.refuse_reason = "balance_unavailable"
    venue.step(root, vx.EXIT_VALIDITY_SECONDS)
    assert venue.cancelled == ["779"] and venue.places[-1]["kind"] == "VEXECUTOR_EXIT_CLOSE"
    assert _exit_records(root)[key]["missing"] == 1
    venue.refuse_reason = None
    venue.step(root)
    assert venue.places[-1]["kind"] == "VEXECUTOR_EXIT_CLOSE" and root[key]["pending"]["order_id"] == "780"


def test_exit_attempts_share_one_lifecycle_so_a_refusal_that_repeats_is_audited_once(venue, monkeypatch):
    """The time an exit has left differs every cycle; a lifecycle per remaining time would audit every attempt."""
    events, lifecycles = [], {}

    def lifecycle(symbol, validity_sec):
        if validity_sec not in lifecycles:
            lifecycles[validity_sec] = TrackedOrderLifecycle(
                venue, provider_name="binance", missing_confirmations=vx.ORDER_MISSING_CONFIRMATIONS,
                max_age_seconds=validity_sec, clock=lambda: venue.now,
                audit=SimpleNamespace(record=lambda event, **fields: events.append((event, fields["side"]))),
            )
        return lifecycles[validity_sec]

    monkeypatch.setattr(vx, "_lifecycle", lifecycle)
    root = {}
    _fill_bid(venue, root)
    venue.status = OrderStatus("canceled", 0.0, 0.0, 0.0)
    venue.refuse_reason = "account_cache_not_fresh"
    for _ in range(4):
        venue.step(root)
    assert [p["side"] for p in venue.places].count("SELL") == 5 and len(_exit_records(root)) == 1
    assert events.count(("submit_refused", "SELL")) == 1


def test_a_lot_keeps_its_exit_after_its_instrument_is_disarmed(venue, monkeypatch):
    """The owner removes vexecutor.fall_usd while a lot is open: its SELL is still followed and closed at the limit."""
    root = {}
    bid = _fill_bid(venue, root)
    monkeypatch.setattr(vx, "_instruments", lambda: {})
    monkeypatch.setattr(vx.VexecutorStateStore, "default_path", lambda: STATE)
    monkeypatch.setattr(vx.VexecutorStateStore, "load_state", lambda path: copy.deepcopy(venue.saved))
    monkeypatch.setattr(vx.time, "time", lambda: venue.now)
    assert vx.run_cycle() == {"status": "ok"} and len(venue.places) == 2 and not venue.cancelled
    venue.now += vx.EXIT_VALIDITY_SECONDS
    assert vx.run_cycle() == {"status": "ok"}
    assert venue.cancelled == ["778"]
    close = venue.places[-1]
    assert close["kind"] == "VEXECUTOR_EXIT_CLOSE" and close["qty"] == pytest.approx(bid["qty"])
    venue.status = OrderStatus("closed", close["qty"], close["qty"] * 90.0, 0.0)
    venue.now += 60.0
    assert vx.run_cycle() == {"status": "ok"} and not _exit_records(venue.saved)
    # Nothing is left to follow, and nothing new is bought: the instrument is no longer armed.
    venue.now += 60.0
    assert vx.run_cycle() == {"status": "ok"} and len(venue.places) == 3


def test_a_bid_cancelled_after_a_partial_fill_exits_what_it_filled(venue):
    root = {}
    venue.step(root)
    (bid,) = venue.places
    venue.cancel_fill = bid["qty"] * 0.4
    venue.falling = False
    venue.step(root, root["BTCUSDC"]["pending"]["fall"]["validity_sec"])
    assert venue.cancelled == ["777"]
    sell = venue.places[1]
    assert sell["side"] == "SELL" and sell["qty"] == pytest.approx(bid["qty"] * 0.4)


def test_only_the_deep_bid_is_followed_by_an_exit(venue, monkeypatch):
    monkeypatch.setattr(vx, "allows_near_market_crossing", lambda venue_name, symbol: False)
    _rising(monkeypatch)
    venue.armed = {vsignal.RISE: (40.0, ANCHOR_PCT)}
    root = {}
    venue.step(root)
    (entry,) = venue.places
    venue.status = OrderStatus("closed", entry["qty"], 40.0, 0.0)
    venue.step(root)
    venue.step(root)
    assert len(venue.places) == 1 and set(root) == {"BTCUSDC:RISE"}


def test_the_order_monitor_keeps_the_exit_for_its_validity_under_the_global_cap():
    import monitororder

    assert 0.0 < vx.EXIT_VALIDITY_SECONDS <= monitororder.MAX_GLOBAL_ORDER_TTL_SEC
    assert monitororder.resolve_effective_order_ttl("5", "VX_deadbeef", owner=vx.MODULE) == vx.EXIT_VALIDITY_SECONDS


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
    # A reversal is reported once per extreme, however long it stays in the lookback.
    venue.step(root, 2 * 3600.0)
    assert "VSIGNAL V" not in capsys.readouterr().out
    assert "100% retraced from 95" in out and "observed, no order" in out
    assert venue.places == [] and root == {}


def _rising(monkeypatch, minutes=(61, 0), prices=(100.0, 105.0)):
    monkeypatch.setattr(
        vx, "_read_series",
        lambda symbol, symbols, now_ts: (np.array([now_ts - m * 60.0 for m in minutes]), np.array(prices)),
    )


def test_an_armed_rise_places_one_crossing_entry_near_the_market_under_its_own_owner(venue, monkeypatch, capsys):
    monkeypatch.setattr(vx, "_OBSERVED_AT", {})
    monkeypatch.setattr(vx, "allows_near_market_crossing", lambda venue_name, symbol: True)
    monkeypatch.setattr(vx, "resolve_dynamic_reprice_bounds", lambda symbol, price, **kw: (0.1, 1.0, 2.0, 3.0))
    _rising(monkeypatch)
    venue.armed = {vsignal.RISE: (150.0, ANCHOR_PCT)}
    root = {}
    venue.step(root)
    (order,) = venue.places
    cid = order["client_order_id"]
    assert order["side"] == "BUY" and order["module"] == vx.RISE_OWNER == "vexecutor_rise"
    assert order["kind"] == "VEXECUTOR_RISE_ENTRY" and order["bypass_guards"] == vx.BYPASS_GUARDS
    # A limit one near-market step through the trigger price that may cross; the short-trend gate still applies.
    assert order["price"] == pytest.approx(105.0 * 1.001) and order["post_only"] is False
    assert order["wait_for_trend"] is True and order["caller_owns_retry"] is True
    # Free cash is 200: its reserve share (130) is under the 150 budget.
    assert order["qty"] * order["price"] == pytest.approx(200.0 * vx.MAX_FREE_CASH_RATIO)
    assert order["ttl_sec"] == pytest.approx(vx.RISE_VALIDITY_SECONDS)
    assert cid.startswith("VR_") and order_id_context.resolve_order_owner(cid) == "vexecutor_rise"
    assert not order_id_context.is_order_repriceable_by_monitororder(cid)
    # The rise episode has its own state key; the deep-bid key of the symbol stays untouched.
    assert set(root) == {"BTCUSDC:RISE"} and root["BTCUSDC:RISE"]["pending"]["order_id"] == "777"

    # One entry per episode: nothing new while it rests, and it is cancelled once its short validity is over,
    # with or without a current price.
    venue.step(root)
    assert len(venue.places) == 1 and not venue.cancelled
    venue.spot = None
    venue.step(root, vx.RISE_VALIDITY_SECONDS)
    assert venue.cancelled == ["777"] and "pending" not in root["BTCUSDC:RISE"]
    # The rise goes on, the episode has had its order: the log says so, once per anchor window.
    venue.spot = _AT_LAST_SAMPLE
    capsys.readouterr()
    venue.step(root)
    venue.step(root)
    assert len(venue.places) == 1
    assert capsys.readouterr().out.count("RISE trigger in the episode opened") == 1


def test_a_rise_entry_rests_at_the_trigger_price_where_crossing_is_not_fee_eligible(venue, monkeypatch):
    monkeypatch.setattr(vx, "allows_near_market_crossing", lambda venue_name, symbol: False)
    _rising(monkeypatch)
    venue.armed = {vsignal.RISE: (40.0, ANCHOR_PCT)}
    venue.step({})
    (order,) = venue.places
    assert order["price"] == pytest.approx(105.0) and order["post_only"] is True
    assert order["qty"] * order["price"] == pytest.approx(40.0)


def test_a_rise_is_measured_and_its_entry_priced_at_the_current_price(venue, monkeypatch):
    monkeypatch.setattr(vx, "allows_near_market_crossing", lambda venue_name, symbol: False)
    _rising(monkeypatch)
    venue.armed = {vsignal.RISE: (40.0, ANCHOR_PCT)}
    root = {}
    # The series file ends on 105, a 5% rise, but it trails the feed: the market is back at 100, then has no price.
    venue.spot = 100.0
    venue.step(root)
    venue.spot = None
    venue.step(root)
    assert venue.places == [] and root == {}
    # At 104.5 the rise stands (the 4% trigger sits at 104); the entry is priced there, not at the cached 105.
    venue.spot = 104.5
    venue.step(root)
    (order,) = venue.places
    assert order["price"] == pytest.approx(104.5) and order["qty"] * order["price"] == pytest.approx(40.0)


def test_a_fall_is_measured_and_its_bid_priced_at_the_current_price(venue):
    root = {}
    # The series file ends on 95, a 5% fall the market has already undone: no episode, no bid.
    venue.spot = 99.5
    venue.step(root)
    assert venue.places == [] and root == {}
    # At 94 the fall is 6%, and the depth of the bid follows it.
    venue.spot = 94.0
    venue.step(root)
    (bid,) = venue.places
    assert bid["price"] == pytest.approx(94.0 * (1.0 - vx.BID_DEPTH_RATIO * 6.0 / 100.0))


def test_a_rise_entry_is_owed_only_at_the_first_trigger_of_its_episode(venue, monkeypatch, capsys):
    monkeypatch.setattr(vx, "_OBSERVED_AT", {})
    monkeypatch.setattr(vx, "allows_near_market_crossing", lambda venue_name, symbol: False)
    _rising(monkeypatch)
    venue.armed = {vsignal.RISE: (40.0, ANCHOR_PCT)}
    root = {}
    venue.refuse_reason = "trend_deferred"
    venue.step(root)
    venue.step(root, vx.RISE_VALIDITY_SECONDS)
    attempts = len(venue.places)
    assert attempts >= 1
    # The rise still triggers after the refusals clear, but its entry window is over: nothing is bought late.
    venue.refuse_reason = None
    venue.step(root)
    venue.step(root, 3 * 3600.0)
    assert len(venue.places) == attempts and "pending" not in root["BTCUSDC:RISE"]
    assert "no order, it is owed only within 5m of the first trigger" in capsys.readouterr().out


def test_fall_and_rise_episodes_of_one_instrument_are_independent(venue, monkeypatch):
    monkeypatch.setattr(vx, "allows_near_market_crossing", lambda venue_name, symbol: False)
    venue.armed = {vsignal.FALL: (500.0, ANCHOR_PCT), vsignal.RISE: (40.0, ANCHOR_PCT)}
    root = {}
    venue.step(root)  # The default series falls 5% in an hour: only the deep bid is owed.
    assert [p["kind"] for p in venue.places] == ["VEXECUTOR_DEEP_BID"] and set(root) == {"BTCUSDC"}
    venue.status = OrderStatus("closed", venue.places[0]["qty"], 200.0, 0.2)
    venue.step(root)
    _rising(monkeypatch)
    venue.status = OrderStatus("open", 0.0, 0.0, 0.0)
    venue.step(root)
    # The filled bid is followed by its exit; the rise entry of the same instrument is a separate episode.
    assert [p["kind"] for p in venue.places] == ["VEXECUTOR_DEEP_BID", "VEXECUTOR_EXIT", "VEXECUTOR_RISE_ENTRY"]
    assert root["BTCUSDC"]["bid_episode_ts"] == root["BTCUSDC"]["episode_ts"]
    assert root["BTCUSDC:RISE"]["bid_episode_ts"] == root["BTCUSDC:RISE"]["episode_ts"] != root["BTCUSDC"]["episode_ts"]


def test_an_instrument_armed_for_the_rise_only_still_reports_the_unarmed_fall(venue, monkeypatch, capsys):
    monkeypatch.setattr(vx, "_OBSERVED_AT", {})
    venue.armed = {vsignal.RISE: (40.0, ANCHOR_PCT)}
    root = {}
    venue.step(root)
    assert venue.places == [] and root == {}
    assert capsys.readouterr().out.count("VSIGNAL FALL 5.00% in 60m at 95: observed, no order") == 1


def test_the_rise_entry_has_an_active_policy_no_profit_gate_and_a_short_ttl():
    import monitororder
    from order_executor import resolve_execution_policy
    from order_executor.models import CrossingMode, PriorityLane, RepriceMode, RetryMode

    rise = resolve_execution_policy(vx.RISE_OWNER, ttl_sec=vx.RISE_VALIDITY_SECONDS)
    assert rise.crossing_mode == CrossingMode.FEE_AWARE and rise.priority_lane == PriorityLane.P1_ACTIVE
    assert rise.retry_mode == RetryMode.CALLER_OWNED and rise.reprice_mode == RepriceMode.NONE
    assert rise.market_escalation_enabled is False and rise.quantity_policy_exempt_buy is True
    # The deep bid keeps its passive-only policy.
    deep = resolve_execution_policy(vx.MODULE)
    assert deep.crossing_mode == CrossingMode.PASSIVE_ONLY and deep.priority_lane == PriorityLane.P2_PASSIVE
    # A sharp rise is above the recent sells by construction: the gate is off for this owner only, by config.
    assert order_guard.get_profit_guard_mode_cfg("binance", "BUY", module=vx.RISE_OWNER) == "off"
    assert order_guard.get_profit_guard_mode_cfg("hyperliquid", "BUY", module=vx.RISE_OWNER) == "off"
    assert monitororder.resolve_effective_order_ttl("5", "VR_deadbeef", owner=vx.RISE_OWNER) == vx.RISE_VALIDITY_SECONDS


def test_the_resting_bid_rule_is_the_one_the_instrument_probe_uses():
    margin_pct = order_guard.get_margin_cfg("binance")
    deep, shallow = 100.0 * (1 - (margin_pct + 0.5) / 100.0), 100.0 * (1 - (margin_pct - 0.5) / 100.0)
    assert order_guard.is_resting_bid("binance", "BUY", deep, 100.0)
    assert not order_guard.is_resting_bid("binance", "BUY", shallow, 100.0)
    assert not order_guard.is_resting_bid("binance", "SELL", deep, 100.0)
    assert not order_guard.is_resting_bid("binance", "BUY", deep, None)
    assert not order_guard.is_resting_bid("binance", "BUY", 0.0, 100.0)


def test_only_opted_in_instruments_are_traded():
    assert vx._instruments() == {
        "BTCUSDC": {"FALL": (5000.0, 3.0)},
        "TAOUSDC": {"FALL": (2500.0, 5.0), "RISE": (500.0, 7.0)},
        "HYPEUSDC": {"FALL": (2500.0, 4.5), "RISE": (500.0, 6.0)},
        "ARBUSDC": {"RISE": (500.0, 6.0)},
    }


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
            "vexecutor.fall_usd = 4000\n",
            "vexecutor.fall_pct = 3.0\n",
            "vexecutor.fall_usd = 0\nvexecutor.fall_pct = 3.0\n",
            "vexecutor.fall_usd = 4000\nvexecutor.fall_pct = 100.0\n",
            "vexecutor.rise_usd = 500\n",
            "vexecutor.rise_pct = 6.0\n",
            "vexecutor.rise_usd = -1\nvexecutor.rise_pct = 6.0\n",
            "vexecutor.rise_usd = 500\nvexecutor.rise_pct = 0\n",
        )
    ):
        cfg = tmp_path / f"bad_{idx}.conf"
        cfg.write_text(base + extra, encoding="utf-8")
        with pytest.raises(ValueError, match="vexecutor"):
            ir.load_registry(cfg)
    ok_cfg = tmp_path / "ok.conf"
    ok_cfg.write_text(
        base + "vexecutor.fall_usd = 4000\nvexecutor.fall_pct = 3.0\n"
        "vexecutor.rise_usd = 500\nvexecutor.rise_pct = 6.0\n",
        encoding="utf-8",
    )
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

    assert order_id_context.QUANTITY_POLICY_EXEMPT_BUY_BOTS == {"assetguardian", "rtrade", "vexecutor", "vexecutor_rise"}
    assert gate("vexecutor") is True and gate("vexecutor_rise") is True and gate("assetguardian") is True
    assert gate("rtrade") is True
    assert gate("tradeall") is False and gate("monitortrades") is False and gate(None) is False
