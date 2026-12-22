"""BUY email alert for SELL-only positions (Kraken EU tokenized xStocks): pure evaluator, gateway dedupe, email path."""
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from notify_engine import ntfymailer as mailer
from notify_engine.ntfyapi import _category_for_title_and_source
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
from providers.ai_survival_guard import (
    evaluate_manual_buy_alert,
    evaluate_manual_buy_peak_alert,
    is_manual_buy_alert_rearmed,
)
from providers.ohlc_bar_archive import ohlc_bar_archive_path
from state_stores.manual_buy_alert_state import ManualBuyAlertStateStore

MARGIN_PCT = 1.15
SELL_PX = 135.30
SELL_TS_MS = 1796775240000
FIRST_LINE_PX = SELL_PX * (1.0 - MARGIN_PCT / 100.0)  # 133.74405
BUY_PX = 133.00
BUY_TS_MS = SELL_TS_MS + 3_600_000
ADR_PCT = 4.4  # Under a BUY the step is 0.75 x 4.4% = 3.3%: lines at 128.611, then 3.3% under the alerted price.


def _position(price, **overrides):
    pos = {
        "venue": "kraken",
        "symbol": "SPCXxUSD",
        "quote": "USD",
        "price": price,
        "free_quote": 2472.02,
        "last_action_side": "SELL",
        "last_sell_px": SELL_PX,
        "last_sell_ts_ms": SELL_TS_MS,
    }
    pos.update(overrides)
    return pos


def _summary(price, **overrides):
    return {
        "tradable_positions": [
            {"venue": "binance", "symbol": "BTCUSDC", "price": 40000.0, "last_action_side": "SELL", "last_sell_px": 47000.0},
            _position(price, **overrides),
        ],
        "recent_orders": {
            "SPCXxUSD": {
                "venue": "kraken",
                "last_action_side": "SELL",
                "last_action_actor": "AI",
                "last_buy": {"price": 134.84, "qty": 12.136, "ts_ms": SELL_TS_MS - 86_400_000, "actor": "MANUAL"},
                "last_sell": {"price": SELL_PX, "qty": 6.001478, "ts_ms": SELL_TS_MS, "actor": "AI"},
            },
        },
    }


def test_alert_is_due_one_profit_margin_under_the_last_sale():
    assert evaluate_manual_buy_alert(_position(134.00), margin_pct=MARGIN_PCT) is None
    assert evaluate_manual_buy_alert(_position(FIRST_LINE_PX + 0.01), margin_pct=MARGIN_PCT) is None

    alert = evaluate_manual_buy_alert(_position(133.74), margin_pct=MARGIN_PCT)
    assert alert == {
        "venue": "kraken",
        "symbol": "SPCXxUSD",
        "price": 133.74,
        "ref_side": "SELL",
        "ref_px": SELL_PX,
        "ref_ts_ms": SELL_TS_MS,
        "drop_pct": 1.15,
        "next_alert_px": pytest.approx(133.74 * (1.0 - MARGIN_PCT / 100.0)),
    }


def test_alert_needs_a_sell_only_position_with_a_known_last_fill():
    # A pair the venue API can BUY is the bots' and the AI's to buy back, at any depth under its sale.
    crypto = _position(40000.0, venue="binance", symbol="BTCUSDC", last_sell_px=47000.0)
    assert evaluate_manual_buy_alert(crypto, margin_pct=MARGIN_PCT) is None
    assert evaluate_manual_buy_alert(_position(120.0, venue="binance"), margin_pct=MARGIN_PCT) is None
    # After a BUY the sale is no reference any more, and a purchase without a known price is none either.
    assert evaluate_manual_buy_alert(_position(120.0, last_action_side="BUY"), margin_pct=MARGIN_PCT) is None
    for missing in ({"last_sell_px": None}, {"price": None}, {"last_action_side": None}):
        assert evaluate_manual_buy_alert({**_position(120.0), **missing}, margin_pct=MARGIN_PCT) is None
    assert evaluate_manual_buy_alert(_position(120.0), margin_pct=0.0) is None
    assert evaluate_manual_buy_alert(None, margin_pct=MARGIN_PCT) is None


def test_alert_repeats_a_further_margin_lower_and_restarts_on_a_newer_sale():
    prior = {"sell_ts_ms": SELL_TS_MS, "sell_px": SELL_PX, "alert_px": 133.74}
    second_line_px = 133.74 * (1.0 - MARGIN_PCT / 100.0)  # 132.20199

    assert evaluate_manual_buy_alert(_position(133.00), margin_pct=MARGIN_PCT, prior_alert=prior) is None
    # A bounce over the line and back under it stays silent: the step is measured from the alerted price.
    assert evaluate_manual_buy_alert(_position(133.70), margin_pct=MARGIN_PCT, prior_alert=prior) is None
    assert evaluate_manual_buy_alert(_position(second_line_px + 0.01), margin_pct=MARGIN_PCT, prior_alert=prior) is None
    lower = evaluate_manual_buy_alert(_position(132.20), margin_pct=MARGIN_PCT, prior_alert=prior)
    assert lower is not None and lower["drop_pct"] == 2.29

    # A newer sale is a new reference: its first line counts again, whatever was alerted for the old one.
    newer_sale = _position(127.00, last_sell_px=128.50, last_sell_ts_ms=SELL_TS_MS + 3_600_000)
    again = evaluate_manual_buy_alert(newer_sale, margin_pct=MARGIN_PCT, prior_alert={**prior, "alert_px": 120.0})
    assert again is not None and again["ref_px"] == 128.50 and again["drop_pct"] == 1.17


def test_a_held_position_is_judged_from_its_last_buy():
    held = {"last_action_side": "BUY", "last_buy_px": BUY_PX, "last_buy_ts_ms": BUY_TS_MS}
    assert evaluate_manual_buy_alert(_position(128.62, **held), margin_pct=3.3) is None
    alert = evaluate_manual_buy_alert(_position(128.60, **held), margin_pct=3.3)
    assert alert is not None
    assert (alert["ref_side"], alert["ref_px"], alert["ref_ts_ms"], alert["drop_pct"]) == ("BUY", BUY_PX, BUY_TS_MS, 3.31)

    prior = {"buy_ts_ms": BUY_TS_MS, "buy_px": BUY_PX, "alert_px": 128.60}
    assert evaluate_manual_buy_alert(_position(124.40, **held), margin_pct=3.3, prior_alert=prior) is None
    assert evaluate_manual_buy_alert(_position(124.35, **held), margin_pct=3.3, prior_alert=prior) is not None
    # The alert kept for the sale before the purchase does not count for it, even at the same price and time.
    sale = {"sell_ts_ms": BUY_TS_MS, "sell_px": BUY_PX, "alert_px": 120.0}
    assert evaluate_manual_buy_alert(_position(128.60, **held), margin_pct=3.3, prior_alert=sale) is not None

    assert is_manual_buy_alert_rearmed(_position(133.01, **held), prior) is True
    assert is_manual_buy_alert_rearmed(_position(133.00, **held), prior) is False


def test_price_back_over_the_sale_rearms_the_alert():
    prior = {"sell_ts_ms": SELL_TS_MS, "sell_px": SELL_PX, "alert_px": 131.90, "alert_ts": 1796780000.0}
    assert is_manual_buy_alert_rearmed(_position(135.31), prior) is True
    assert is_manual_buy_alert_rearmed(_position(135.30), prior) is False  # at the sale, not over it
    assert is_manual_buy_alert_rearmed(_position(134.50), prior) is False  # a bounce under the sale keeps the steps
    assert is_manual_buy_alert_rearmed(_position(140.00, last_action_side="BUY"), prior) is False
    assert is_manual_buy_alert_rearmed(_position(140.00), None) is False
    assert is_manual_buy_alert_rearmed(_position(140.00), {"alert_ts": 1796780000.0}) is False


def test_over_the_last_fill_the_alert_counts_from_the_high_since_it():
    peak = (150.0, SELL_TS_MS + 7_200_000)  # The step of 3.3% draws the line at 145.05.

    def due(price, prior=None, peak=peak, **overrides):
        return evaluate_manual_buy_peak_alert(_position(price, **overrides), peak=peak, margin_pct=3.3, prior_alert=prior)

    assert due(145.06) is None
    alert = due(145.04)
    assert alert is not None
    assert (alert["ref_side"], alert["ref_px"], alert["ref_ts_ms"], alert["drop_pct"]) == ("PEAK", *peak, 3.31)
    # At the fill and under it the other rule decides; without a known high there is nothing to count from.
    assert due(SELL_PX) is None and due(120.0) is None and due(SELL_PX + 0.01) is not None
    assert due(140.0, peak=None) is None
    # After a purchase the same rule holds over its price.
    assert due(140.0, last_action_side="BUY", last_buy_px=BUY_PX, last_buy_ts_ms=BUY_TS_MS) is not None

    prior = {"peak_px": 150.0, "peak_ts_ms": peak[1], "alert_px": 145.0}
    assert due(140.30, prior) is None and due(140.20, prior) is not None
    # A lower high (old bars left the archive) is the alerted one still; a higher one starts over.
    assert due(144.0, prior, peak=(149.0, peak[1])) is None
    assert due(144.0, prior, peak=(150.5, peak[1] + 3_600_000)) is not None
    # So does a newer sale, whose high is lower than the one alerted before it.
    assert due(136.0, prior, peak=(142.0, peak[1] + 7_200_000), last_sell_ts_ms=peak[1] + 3_600_000) is not None


@pytest.fixture
def gateway(tmp_path):
    ws = tmp_path / "workspace"
    (ws / "cachedb").mkdir(parents=True)
    (ws / "statedb" / "orders").mkdir(parents=True)
    (ws / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 1\n",
        encoding="utf-8",
    )
    with patch("orchestratorTrade.autonomous_intent_gateway.get_margin_cfg", return_value=MARGIN_PCT):
        yield AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb")


def _state_path(gw):
    return ManualBuyAlertStateStore.resolve_path(gw.cache_dir)


def test_gateway_emails_once_per_price_step_and_remembers_it(gateway):
    with patch("orchestratorTrade.autonomous_intent_gateway._ntfyapi.notify") as notify:
        # Above the first line nothing is sent and no state file appears.
        assert gateway.dispatch_manual_buy_alerts(_summary(134.50)) == []
        assert not os.path.exists(_state_path(gateway))

        titles = gateway.dispatch_manual_buy_alerts(_summary(133.60), now_ts=1796780000.0)
        assert titles == ["MANUAL BUY SPCX@133.60 ~802 $~ [kraken:auto_cryptotrade_executor]"]
        sent = notify.call_args.kwargs
        assert sent["title"] == titles[0] and sent["symbol"] == "SPCXxUSD" and sent["source"] == "llm_trader"
        assert sent["email"] is True
        assert "1.26% under the last SELL at 135.30 (AI, " in sent["body"]
        assert "the kraken API cannot BUY this pair: buy it by hand in the app" in sent["body"]
        assert "free USD: 2472.02" in sent["body"] and "next alert at 132.06" in sent["body"]
        assert "(qty: 6.001478)" in sent["body"]
        assert _category_for_title_and_source(titles[0], "llm_trader") == "TRADES"

        # The next cycles are silent at the same price, on a bounce, and until a further margin lower.
        assert gateway.dispatch_manual_buy_alerts(_summary(133.60)) == []
        assert gateway.dispatch_manual_buy_alerts(_summary(133.72)) == []
        assert gateway.dispatch_manual_buy_alerts(_summary(132.50)) == []
        assert notify.call_count == 1

        assert gateway.dispatch_manual_buy_alerts(_summary(131.90), now_ts=1796790000.0) == [
            "MANUAL BUY SPCX@131.90 ~792 $~ [kraken:auto_cryptotrade_executor]"
        ]
        assert notify.call_count == 2

    state = ManualBuyAlertStateStore.load_state_file(_state_path(gateway), fail_closed=False)
    assert state == {
        "kraken:SPCXxUSD": {"sell_ts_ms": SELL_TS_MS, "sell_px": SELL_PX, "alert_px": 131.90, "alert_ts": 1796790000.0}
    }
    assert os.sep.join(("statedb", "orders", "manual_buy_alert_state.json")) in _state_path(gateway)


def test_gateway_starts_over_after_the_price_climbed_back_over_the_sale(gateway):
    t0 = 1796780000.0
    day = 86400.0
    with patch("orchestratorTrade.autonomous_intent_gateway._ntfyapi.notify") as notify:
        assert len(gateway.dispatch_manual_buy_alerts(_summary(133.60), now_ts=t0)) == 1
        assert len(gateway.dispatch_manual_buy_alerts(_summary(131.90), now_ts=t0 + 7200.0)) == 1

        # A bounce that stays under the sale keeps the steps: 133.70 was already covered by the 131.90 alert.
        assert gateway.dispatch_manual_buy_alerts(_summary(134.90), now_ts=t0 + day) == []
        assert gateway.dispatch_manual_buy_alerts(_summary(133.70), now_ts=t0 + day + 360.0) == []

        # Back over the sale the buy-back window is closed and the kept alert goes with it.
        assert gateway.dispatch_manual_buy_alerts(_summary(136.00), now_ts=t0 + 2 * day) == []
        assert ManualBuyAlertStateStore.load_state_file(_state_path(gateway), fail_closed=False) == {}

        # The next fall starts at the first line again, above the 131.90 alerted before the rally.
        assert gateway.dispatch_manual_buy_alerts(_summary(133.70), now_ts=t0 + 3 * day) == [
            "MANUAL BUY SPCX@133.70 ~802 $~ [kraken:auto_cryptotrade_executor]"
        ]
        assert notify.call_count == 3


def _held_summary(price):
    summary = _summary(price, last_action_side="BUY", last_buy_px=BUY_PX, last_buy_ts_ms=BUY_TS_MS)
    summary["recent_orders"]["SPCXxUSD"]["last_buy"] = {
        "price": BUY_PX, "qty": 6.0, "ts_ms": BUY_TS_MS, "actor": "MANUAL",
    }
    return summary


def test_gateway_follows_a_manual_buy_back_with_the_wider_step_of_a_held_position(gateway):
    """Sold at 135.30, bought back at 133.00: the next emails count from the purchase, by the daily range."""
    assert "SPCXXUSD" in gateway.hold_bias_symbols and gateway.hold_bias_profit_adr_mult == 0.75
    gateway._load_long_horizon_record = lambda symbol: {"adr_7d_pct": ADR_PCT}
    with patch("orchestratorTrade.autonomous_intent_gateway._ntfyapi.notify") as notify:
        assert len(gateway.dispatch_manual_buy_alerts(_summary(133.60), now_ts=1796780000.0)) == 1

        # 131.00 is a venue margin under the purchase, 128.62 almost its step: an ordinary day, no email.
        assert gateway.dispatch_manual_buy_alerts(_held_summary(131.00)) == []
        assert gateway.dispatch_manual_buy_alerts(_held_summary(128.62)) == []

        # No size in the title: how much to add is the owner's call.
        assert gateway.dispatch_manual_buy_alerts(_held_summary(128.60), now_ts=1796790000.0) == [
            "MANUAL BUY SPCX@128.60 [kraken:auto_cryptotrade_executor]"
        ]
        sent = notify.call_args.kwargs
        assert sent["email"] is True and "3.31% under the last BUY at 133" in sent["body"]
        assert "(MANUAL, " in sent["body"] and "qty" not in sent["body"]
        assert "next alert at 124.36" in sent["body"]
        assert _category_for_title_and_source(sent["title"], "llm_trader") == "TRADES"

        assert gateway.dispatch_manual_buy_alerts(_held_summary(125.00)) == []
        assert len(gateway.dispatch_manual_buy_alerts(_held_summary(124.30), now_ts=1796795000.0)) == 1
        assert notify.call_count == 3

    state = ManualBuyAlertStateStore.load_state_file(_state_path(gateway), fail_closed=False)
    assert state == {
        "kraken:SPCXxUSD": {"buy_ts_ms": BUY_TS_MS, "buy_px": BUY_PX, "alert_px": 124.30, "alert_ts": 1796795000.0}
    }


def _write_hourly_highs(gw, highs):
    """An hourly archive: a 170 wick in the hour of the sale itself, then one bar per value of ``highs``."""
    hour = 3_600_000
    first = SELL_TS_MS - SELL_TS_MS % hour
    bars = [[first + i * hour, hi - 1.0, hi, hi - 2.0, hi - 1.0, 10.0] for i, hi in enumerate((170.0, *highs))]
    path = ohlc_bar_archive_path(gw.cache_dir, "SPCXxUSD", timeframe="1h")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"schema_version": 1, "symbol": "SPCXxUSD", "timeframe": "1h", "interval_min": 60, "bars": bars}, fh)


def test_gateway_emails_the_pullback_of_a_sold_pair_that_ran_away(gateway):
    """SPCX, 22 Dec 2026: sold out, then 8% higher. Only a fall back under the sale would have been alerted."""
    gateway._load_long_horizon_record = lambda symbol: {"adr_7d_pct": ADR_PCT}
    with patch("orchestratorTrade.autonomous_intent_gateway._ntfyapi.notify") as notify:
        assert gateway.dispatch_manual_buy_alerts(_summary(144.0)) == []  # no archive, no high to count from
        _write_hourly_highs(gateway, (145.0, 150.0, 148.0))
        # The wick of the hour that contains the sale may be older than the sale: it is not the high since it.
        assert gateway.dispatch_manual_buy_alerts(_summary(145.10)) == []
        assert not os.path.exists(_state_path(gateway))

        assert gateway.dispatch_manual_buy_alerts(_summary(145.00), now_ts=1796790000.0) == [
            "MANUAL BUY SPCX@145.00 [kraken:auto_cryptotrade_executor]"
        ]
        sent = notify.call_args.kwargs
        assert sent["email"] is True and "3.33% under the high at 150.00 (" in sent["body"]
        assert "7.17% over the last SELL at 135.30 (AI, " in sent["body"] and "qty" not in sent["body"]
        assert _category_for_title_and_source(sent["title"], "llm_trader") == "TRADES"
        assert "next alert at 140.22" in sent["body"]
        assert gateway.dispatch_manual_buy_alerts(_summary(144.00)) == []
        # One more step would end under the sale, so the email names the first line under the sale instead.
        assert len(gateway.dispatch_manual_buy_alerts(_summary(139.00), now_ts=1796792000.0)) == 1
        assert "next alert at 133.74" in notify.call_args.kwargs["body"]

        # Down through the sale: its own rule takes over, and the way back up repeats neither alert.
        assert len(gateway.dispatch_manual_buy_alerts(_summary(133.60), now_ts=1796795000.0)) == 1
        assert "under the last SELL" in notify.call_args.kwargs["body"]
        assert gateway.dispatch_manual_buy_alerts(_summary(138.50)) == []
        assert notify.call_count == 3

        # A higher high starts the steps over.
        _write_hourly_highs(gateway, (145.0, 150.0, 148.0, 156.0))
        assert gateway.dispatch_manual_buy_alerts(_summary(151.00)) == []
        assert len(gateway.dispatch_manual_buy_alerts(_summary(150.80), now_ts=1796799000.0)) == 1

    state = ManualBuyAlertStateStore.load_state_file(_state_path(gateway), fail_closed=False)
    assert set(state) == {"kraken:SPCXxUSD:peak"}  # over the sale its own alert was dropped
    assert (state["kraken:SPCXxUSD:peak"]["peak_px"], state["kraken:SPCXxUSD:peak"]["alert_px"]) == (156.0, 150.80)


def test_step_under_a_buy_is_the_hold_bias_floor_and_never_less_than_the_venue_margin(gateway):
    for rec, expected in (({"adr_7d_pct": ADR_PCT}, 3.3), ({"adr_7d_pct": 1.0}, MARGIN_PCT), ({}, MARGIN_PCT), (None, MARGIN_PCT)):
        gateway._load_long_horizon_record = lambda symbol, rec=rec: rec
        assert gateway._manual_buy_step_pct("kraken", "SPCXxUSD", "BUY") == pytest.approx(expected)
        assert gateway._manual_buy_step_pct("kraken", "SPCXxUSD", "SELL") == MARGIN_PCT
    gateway._load_long_horizon_record = lambda symbol: {"adr_7d_pct": 10.0}
    assert gateway._manual_buy_step_pct("kraken", "TAOUSD", "BUY") == MARGIN_PCT  # not a hold-bias symbol


def test_gateway_stays_silent_over_the_step_or_with_notifications_off(gateway):
    with patch("orchestratorTrade.autonomous_intent_gateway._ntfyapi.notify") as notify:
        assert gateway.dispatch_manual_buy_alerts(_held_summary(132.00)) == []
        assert gateway.dispatch_manual_buy_alerts(None) == []
        assert gateway.dispatch_manual_buy_alerts({"tradable_positions": None}) == []
        gateway.notify_enabled = False
        assert gateway.dispatch_manual_buy_alerts(_summary(130.0)) == []
        assert notify.call_count == 0
    assert not os.path.exists(_state_path(gateway))


def test_gateway_alert_reaches_the_owner_by_email(gateway, tmp_path):
    """The real notify path: a BUY title is not email-mirrored by itself, the alert forces the copy."""
    sent = []
    env = {
        "DISABLE_EXTERNAL_NOTIFICATIONS": "0",
        "MPTRADE_ORCHESTRATED": "",
        "NTFY_TOPIC_ERROR": "t-error",
        "NTFY_TOPIC_DEADMAN": "t-deadman",
        "NTFY_TOPIC_TRADES": "t-trades",
        "SMTP_USERNAME": "bot@example.com",
        "SMTP_PASSWORD": "abcd efgh ijkl mnop",
        "ALERT_TO_EMAIL": "owner@example.com",
        "SMTP_SERVER": "smtp.gmail.com",
        "NOTIFICATION_STATE_FILE": str(tmp_path / "notification_delivery_state.json"),
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch.object(mailer, "_smtp_send", lambda msg, cfg: sent.append(msg)),
        patch("requests.post", return_value=SimpleNamespace(status_code=200, headers={}, text="", raise_for_status=lambda: None)),
    ):
        assert len(gateway.dispatch_manual_buy_alerts(_summary(133.60))) == 1

    assert len(sent) == 1
    assert sent[0]["Subject"] == "MANUAL BUY SPCX@133.60 ~802 $~ [kraken:auto_cryptotrade_executor]"
    assert sent[0]["To"] == "owner@example.com"
    assert "under the last SELL at 135.30" in sent[0].get_payload(decode=True).decode("utf-8")


def test_every_step_reaches_the_inbox_and_a_close_one_waits_in_the_batch(gateway, tmp_path, monkeypatch):
    """10 Dec 2026: the second step came 29m58s after the first and the mail gate dropped its email as a repeat.

    A trade email keeps the trade rule of the push channel: the gate may hold it a few minutes for the next
    batch, it never drops it because an earlier one had the same subject with other numbers.
    """
    from notify_engine.ntfydispatcher import NtfyDispatcher

    sent = []
    clock = {"t": 1796780000.0}
    monkeypatch.setattr(time, "time", lambda: clock["t"])
    env = {
        "DISABLE_EXTERNAL_NOTIFICATIONS": "0",
        "MPTRADE_ORCHESTRATED": "",
        "NTFY_TOPIC_ERROR": "t-error",
        "NTFY_TOPIC_DEADMAN": "t-deadman",
        "NTFY_TOPIC_TRADES": "t-trades",
        "SMTP_USERNAME": "bot@example.com",
        "SMTP_PASSWORD": "abcd efgh ijkl mnop",
        "ALERT_TO_EMAIL": "owner@example.com",
        "SMTP_SERVER": "smtp.gmail.com",
        "NOTIFICATION_STATE_FILE": str(tmp_path / "notification_delivery_state.json"),
        # Batching windows like the live ones (180 s / 300 s); a test value equal to config.env counts as unset
        # and the gate then runs without batching.
        "NOTIFICATION_GATE_SECONDS": "200",
        "NOTIFICATION_TOPIC_BULK_SECONDS": "320",
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch.object(mailer, "_smtp_send", lambda msg, cfg: sent.append(msg["Subject"])),
        patch("requests.post", return_value=SimpleNamespace(status_code=200, headers={}, text="", raise_for_status=lambda: None)),
    ):
        assert len(gateway.dispatch_manual_buy_alerts(_summary(133.60))) == 1
        clock["t"] += 600.0  # ten minutes later, a further margin lower: sent at once
        assert len(gateway.dispatch_manual_buy_alerts(_summary(131.90))) == 1
        assert len(sent) == 2

        clock["t"] += 120.0  # two minutes after an email the gate is closed: this one is queued, not dropped
        assert len(gateway.dispatch_manual_buy_alerts(_summary(130.30))) == 1
        assert len(sent) == 2
        clock["t"] += 320.0
        assert NtfyDispatcher().flush_pending_bulk() is True
        assert len(sent) == 3

        # An ops email still goes out once per repeat window, whatever numbers its subject carries.
        clock["t"] += 600.0
        assert mailer.send_email("PIA VPN Down -> Direct ISP Fallback (12s)", "first") is True
        clock["t"] += 600.0
        assert mailer.send_email("PIA VPN Down -> Direct ISP Fallback (47s)", "second") is True

        # The copy of a SELL on the pair follows the trade rule too (8 Dec: re-anchored six minutes later, email lost).
        clock["t"] += 600.0
        assert mailer.send_email("PLACED SELL SPCX@136.90 ~821 $~ [kraken:auto_cryptotrade_executor]", "limit 136.90") is True
        clock["t"] += 360.0
        assert mailer.send_email("PLACED SELL SPCX@136.48 ~818 $~ [kraken:auto_cryptotrade_executor]", "limit 136.48") is True

    assert sent == [
        "MANUAL BUY SPCX@133.60 ~802 $~ [kraken:auto_cryptotrade_executor]",
        "MANUAL BUY SPCX@131.90 ~792 $~ [kraken:auto_cryptotrade_executor]",
        "MANUAL BUY SPCX@130.30 ~782 $~ [kraken:auto_cryptotrade_executor]",
        "PIA VPN Down -> Direct ISP Fallback (12s)",
        "PLACED SELL SPCX@136.90 ~821 $~ [kraken:auto_cryptotrade_executor]",
        "PLACED SELL SPCX@136.48 ~818 $~ [kraken:auto_cryptotrade_executor]",
    ]


def test_trade_email_outranks_a_vpn_storm_in_a_full_batch_queue(tmp_path, monkeypatch):
    """A full queue used to drop the newcomer of equal rank: ten VPN emails waiting would have cost the alert."""
    from notify_engine.ntfydispatcher import NtfyDispatcher

    sent = []
    clock = {"t": 1796780000.0}
    monkeypatch.setattr(time, "time", lambda: clock["t"])
    env = {
        "DISABLE_EXTERNAL_NOTIFICATIONS": "0",
        "MPTRADE_ORCHESTRATED": "",
        "NTFY_TOPIC_ERROR": "t-error",
        "SMTP_USERNAME": "bot@example.com",
        "SMTP_PASSWORD": "abcd efgh ijkl mnop",
        "ALERT_TO_EMAIL": "owner@example.com",
        "SMTP_SERVER": "smtp.gmail.com",
        "NOTIFICATION_STATE_FILE": str(tmp_path / "notification_delivery_state.json"),
        "NOTIFICATION_GATE_SECONDS": "200",
        "NOTIFICATION_TOPIC_BULK_SECONDS": "320",
        "NOTIFICATION_TOPIC_BULK_MAX_ITEMS": "3",
    }
    alert = "MANUAL BUY SPCX@133.60 ~802 $~ [kraken:auto_cryptotrade_executor]"
    with patch.dict(os.environ, env, clear=False), patch.object(mailer, "_smtp_send", lambda msg, cfg: sent.append(msg)):
        assert mailer.send_email("Fleet restarted (trading)", "opens the batch window") is True
        for subject in ("PIA VPN: Attempting Reconnect", "PIA VPN: Dedicated IPs Failed", "High sustained process resource usage"):
            clock["t"] += 5.0
            assert mailer.send_email(subject, "queued") is True
        clock["t"] += 5.0
        assert mailer.send_email(alert, "1.26% under the last SELL at 135.30") is True  # evicts a VPN email
        clock["t"] += 5.0
        assert mailer.send_email("PIA: Delayed alert (trading)", "full queue, lowest rank") is True  # dropped
        clock["t"] += 320.0
        assert NtfyDispatcher().flush_pending_bulk() is True

    assert len(sent) == 2
    bulk = sent[1].get_payload(decode=True).decode("utf-8")
    assert "MANUAL BUY SPCX@133.60" in sent[1]["Subject"] + bulk
    assert "High sustained process resource usage" in bulk and "Delayed alert" not in bulk
    assert ("Attempting Reconnect" in bulk) != ("Dedicated IPs Failed" in bulk)


def test_ai_cycle_sends_the_alert_even_when_the_delta_gate_skips_the_llm(tmp_path, monkeypatch):
    """The alert is deterministic code in the executor cycle: it must not wait for an LLM turn."""
    import json
    import time

    from intelligence.sentiment.llm_client import LlmClient
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler, TelemetrySensorSnapshot

    llm_calls = []
    hold_cli = LlmClient(
        custom_runner=lambda prompt, model, timeout: (
            llm_calls.append(model),
            json.dumps({
                "summary": "quiet hold",
                "market_trading_decisions": [{"decision": "HOLD", "symbol": "SPCXxUSD", "confidence": 0.9}],
            }),
        )[1]
    )
    sup = AutonomousAIReconciler(
        workspace_dir=str(tmp_path), cache_dir=str(tmp_path), mode="shadow", gemini_auditor=hold_cli, notify_enabled=True
    )
    sup.intent_gateway.notify_enabled = True
    now_t = time.time()
    cur_px = {"px": 134.20}

    def _snapshot(**_kwargs):
        return TelemetrySensorSnapshot(
            ts=now_t,
            prices_and_trends={"SPCXxUSD": {"price": cur_px["px"], "atr_15m_pct": 0.4}},
            portfolio_summary={**_summary(cur_px["px"]), "open_limit_orders": []},
            source_timestamps={},
        )

    monkeypatch.setattr(sup, "harvest_sensors_telemetry", _snapshot)
    monkeypatch.setattr("orchestratorOS.supervisor.autonomous_ai_reconciler.has_pending_ui_turn", lambda *_a, **_k: False)
    monkeypatch.setenv("AI_DELTA_GATE_ENABLED", "true")

    with patch("orchestratorTrade.autonomous_intent_gateway._ntfyapi.notify") as notify:
        first = sup.run_cycle(topic_key="auto_cryptotrade_executor")
        assert first.model_used != "delta_gate_skip" and len(llm_calls) == 1
        assert notify.call_count == 0  # 134.20 is 0.81% under the 135.30 sale: not enough yet

        cur_px["px"] = 133.70  # -0.37% since the last cycle: the delta gate keeps the LLM asleep
        skipped = sup.run_cycle(topic_key="auto_cryptotrade_executor")
        assert skipped.model_used == "delta_gate_skip" and len(llm_calls) == 1
        assert notify.call_count == 1
        assert notify.call_args.kwargs["title"].startswith("MANUAL BUY SPCX@133.70 ")
        assert notify.call_args.kwargs["email"] is True

        sup.run_cycle(topic_key="auto_cryptotrade_executor")
        assert notify.call_count == 1  # the same price step is not emailed again
