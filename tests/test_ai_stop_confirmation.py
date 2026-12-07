"""A filled AI trade plan is invalidated by a closed bar, not by a wick, and no by=AI stop-loss goes out right after the US cash open.

The price path is the TAOUSDC sequence of 7 Dec 2026: a BUY at 158.40 with the stop at 152.20, a touch of the
stop at 16:27 EET, a wick to 151.40 at the US cash open (16:30-16:32) and a 15-minute close at 153.05.
"""
from __future__ import annotations

import os
from datetime import datetime
from unittest.mock import patch

import pytest

from botcore import ET, load_key_value_conf, us_rth_open_age_min
from intelligence.sentiment.evaluators.prompt_invariants_evaluator import audit_rendered_prompt_text
from orchestratorOS.supervisor.crypto_executor_delta_gate import _evaluate_delta_gate_trade_plans
from orchestratorOS.supervisor.prompt_formatters import (
    _format_crypto_supervisor_rules,
    _format_equity_supervisor_rules,
)
from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
from providers.ai_attribution import evaluate_ai_attribution
from providers.ai_circuit_breaker import parse_intent_circuit_breaker_config
from providers.ai_survival_guard import (
    evaluate_ai_calibration_feedback,
    evaluate_ai_decision_scorecard,
    evaluate_ai_ping_pong_guard,
    evaluate_ai_stop_loss_deferral,
)
from providers.intent_state import extract_intent_notional
from providers.intent_telemetry import (
    evaluate_trade_plan_path_status,
    evaluate_trade_plan_status,
    summarize_active_ai_trade_plans,
)
from tests.test_autonomous_intent_gateway import _lane_intent, _make_mock_inst, temp_workspace  # noqa: F401

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T_OPEN = 1_796_653_800.0  # 2026-12-07 16:30:00 EET = 09:30:00 New York, a 15-minute boundary
T_FILL = T_OPEN - 5 * 3600.0
INV, TGT = 152.2, 172.0


def _bar(end_offset_s: float, close: float, high: float, low: float) -> list:
    """A 5-minute OHLC row as the 24h cache stores it: ``[close_ts_ms, close, volume, high, low]``."""
    return [int((T_OPEN + end_offset_s) * 1000) - 1, close, 100.0, high, low]


WICK_BARS = [
    _bar(-300.0, 153.00, 153.40, 152.70),  # 16:20-16:25
    _bar(0.0, 152.55, 152.90, 152.20),     # 16:25-16:30, the low touches the stop
    _bar(300.0, 152.35, 152.55, 151.40),   # 16:30-16:35, the wick under the stop
    _bar(600.0, 152.30, 153.05, 152.15),   # 16:35-16:40
    _bar(900.0, 153.05, 153.20, 152.15),   # 16:40-16:45, the 15-minute bar closes above the stop
]


def _status(bars, spot, **kw):
    return evaluate_trade_plan_path_status("BUY", spot, INV, TGT, start_ts=T_FILL, price_bars=bars, **kw)


def test_a_wick_through_the_stop_leaves_the_plan_active_until_a_bar_closes_beyond_it():
    close15 = {"invalidation_close_min": 15.0}
    # The touch, then the wick: the old rule invalidates at once, the closed-bar rule waits
    assert _status(WICK_BARS[:2], 152.20) == "INVALIDATED"
    assert _status(WICK_BARS[:2], 152.20, **close15) == "ACTIVE"
    assert _status(WICK_BARS[:3], 151.80) == "INVALIDATED"
    assert _status(WICK_BARS[:3], 151.80, **close15) == "ACTIVE"
    assert _status(WICK_BARS, 153.05, **close15) == "ACTIVE"

    # A 15-minute bar that closes under the stop invalidates the plan, even after the spot recovers
    closed_under = WICK_BARS[:4] + [_bar(900.0, 151.90, 152.60, 151.80)]
    assert _status(closed_under, 151.90, **close15) == "INVALIDATED"
    assert _status(closed_under + [[int((T_OPEN + 960.0) * 1000), 152.60]], 152.60, **close15) == "INVALIDATED"
    # A close exactly on the level is not beyond it
    assert _status(WICK_BARS[:4] + [_bar(900.0, 152.20, 152.60, 152.00)], 152.20, **close15) == "ACTIVE"

    # Ticks after the last OHLC row: the last tick of a bucket is its close once a tick lands in the next bucket
    ticks = WICK_BARS[:4] + [[int((T_OPEN + 610.0) * 1000), 151.90], [int((T_OPEN + 890.0) * 1000), 151.95]]
    assert _status(ticks, 151.95, **close15) == "ACTIVE"
    assert _status(ticks + [[int((T_OPEN + 901.0) * 1000), 152.50]], 152.50, **close15) == "INVALIDATED"
    only_ticks = [[int((T_OPEN + s) * 1000), px] for s, px in ((30.0, 151.70), (95.0, 151.40), (880.0, 153.05), (905.0, 153.10))]
    assert _status(only_ticks, 153.10, **close15) == "ACTIVE"

    # The target stays a touch; with no price rows at all the spot decides, so a failed read never hides a stop
    assert _status(WICK_BARS + [_bar(1200.0, 171.0, 172.5, 153.0)], 171.0, **close15) == "TARGET_HIT"
    assert _status(None, 151.80, **close15) == "INVALIDATED"
    assert _status([], 151.80, **close15) == "INVALIDATED"
    # Rows from before the fill are not the plan's path
    assert _status([_bar(-6 * 3600.0, 150.0, 151.0, 149.0), _bar(-6 * 3600.0 + 900.0, 150.5, 151.0, 150.0)], 158.0, **close15) == "ACTIVE"
    # Dead/stale bar cache (>1h older than fill) must fall back to spot so it never hides a stop
    dead_bars = [_bar(-5 * 86400.0, 160.0, 161.0, 159.0)]
    assert _status(dead_bars, 151.80, **close15) == "INVALIDATED"


def test_closed_bar_rule_is_symmetric_and_leaves_resting_plans_on_a_touch():
    close15 = {"invalidation_close_min": 15.0}
    sell_wick = [_bar(300.0, 159.0, 161.0, 158.5), _bar(900.0, 159.4, 159.8, 158.9)]
    sell = dict(start_ts=T_FILL)
    assert evaluate_trade_plan_path_status("SELL", 159.4, 160.0, 150.0, price_bars=sell_wick, **sell) == "INVALIDATED"
    assert evaluate_trade_plan_path_status("SELL", 159.4, 160.0, 150.0, price_bars=sell_wick, **sell, **close15) == "ACTIVE"
    sell_closed = [_bar(300.0, 159.0, 161.0, 158.5), _bar(900.0, 160.5, 160.8, 158.9)]
    assert evaluate_trade_plan_path_status("SELL", 160.5, 160.0, 150.0, price_bars=sell_closed, **sell, **close15) == "INVALIDATED"

    # The spot alone: a filled plan is never invalidated by it under the closed-bar rule, a resting one still is
    assert evaluate_trade_plan_status("BUY", 151.8, INV, TGT) == "INVALIDATED"
    assert evaluate_trade_plan_status("BUY", 151.8, INV, TGT, **close15) == "ACTIVE"
    assert evaluate_trade_plan_status("BUY", 151.8, INV, TGT, invalidation_close_min=None) == "INVALIDATED"
    assert evaluate_trade_plan_status("BUY", 172.5, INV, TGT, **close15) == "TARGET_HIT"
    assert evaluate_trade_plan_status("BUY", 151.8, INV, TGT, is_resting=True, **close15) == "INVALIDATED"
    assert evaluate_trade_plan_path_status("BUY", 151.8, INV, TGT, price_bars=WICK_BARS, is_resting=True, **close15) == "INVALIDATED"


def _buy_intent() -> dict:
    return {
        "intent_id": "intent_tao_buy",
        "timestamp": T_FILL,
        "decision": "BUY",
        "symbol": "TAOUSDC",
        "venue": "binance",
        "order_type": "LIMIT",
        "limit_price": 158.4,
        "invalidation_px": INV,
        "target_px": TGT,
        "confidence": 0.92,
        "suggested_notional_usd": 400.0,
        "status": "EXECUTED",
        "execution_payload": {"orderId": "735430438", "status": "FILLED", "avgPrice": "158.4", "executedQty": "2.5252"},
    }


def _plans(bars, spot, now_ts, **kw):
    return summarize_active_ai_trade_plans(
        [_buy_intent()],
        "crypto",
        now_ts,
        extract_intent_notional,
        tradable_positions=[{"venue": "binance", "symbol": "TAOUSDC", "price": spot, "value_usd": 598.0}],
        price_bars_by_symbol={"TAOUSDC": bars},
        **kw,
    )


def test_plan_line_wake_trigger_and_frozen_status_follow_the_closed_bar():
    now_wick = T_OPEN + 167.0  # 16:32:47, the snapshot the AI sold on
    old = _plans(WICK_BARS[:3], 151.8, now_wick)
    assert old[0]["status"] == "INVALIDATED" and "invalidation_close_min" not in old[0]
    new = _plans(WICK_BARS[:3], 151.8, now_wick, invalidation_close_min=15.0)
    assert new[0]["status"] == "ACTIVE" and new[0]["invalidation_close_min"] == 15.0

    old_line = "\n".join(_format_portfolio_section({"active_ai_trade_plans": old}, "crypto"))
    new_line = "\n".join(_format_portfolio_section({"active_ai_trade_plans": new}, "crypto"))
    assert "invalidation=152.2 (+0.26% vs_spot) [INVALIDATED]" in old_line
    assert "invalidation=152.2 (+0.26% vs_spot), no_15m_close_beyond [ACTIVE]" in new_line
    # An ACTIVE plan whose spot sits under the stop is expected under this rule, not a prompt defect
    assert not [v for v in audit_rendered_prompt_text(new_line) if "active_status_breach" in str(v)]
    stale_line = new_line.replace(", no_15m_close_beyond", "")
    assert [v for v in audit_rendered_prompt_text(stale_line) if "active_status_breach" in str(v)]
    # Above the stop the note is gone
    calm = _plans(WICK_BARS, 153.05, T_OPEN + 960.0, invalidation_close_min=15.0)
    assert "no_15m_close_beyond" not in "\n".join(_format_portfolio_section({"active_ai_trade_plans": calm}, "crypto"))

    # The delta gate wakes the AI on the closed-bar status, not on the spot crossing the stop
    prev = {"binance:TAOUSDC:BUY": "ACTIVE"}
    assert _evaluate_delta_gate_trade_plans({"active_ai_trade_plans": new}, {"TAOUSDC": 151.8}, prev) == (
        {"binance:TAOUSDC:BUY": "ACTIVE"},
        "",
    )
    legacy = [{k: v for k, v in new[0].items() if k != "invalidation_close_min"}]
    assert _evaluate_delta_gate_trade_plans({"active_ai_trade_plans": legacy}, {"TAOUSDC": 151.8}, prev)[1] == (
        "trade_plan_invalidated(TAOUSDC)"
    )
    closed_under = WICK_BARS[:4] + [_bar(900.0, 151.90, 152.60, 151.80)]
    confirmed = _plans(closed_under, 151.9, T_OPEN + 905.0, invalidation_close_min=15.0)
    assert confirmed[0]["status"] == "INVALIDATED"
    assert _evaluate_delta_gate_trade_plans({"active_ai_trade_plans": confirmed}, {"TAOUSDC": 151.9}, prev)[1] == (
        "trade_plan_invalidated(TAOUSDC)"
    )
    assert "invalidation=152.2 (+0.20% vs_spot) [INVALIDATED]" in "\n".join(
        _format_portfolio_section({"active_ai_trade_plans": confirmed}, "crypto")
    )

    # The write-once status the calibration freezes follows the same rule
    def _resolved(bars, spot, now_ts, **kw):
        out: dict = {}
        evaluate_ai_calibration_feedback(
            [_buy_intent()], now_ts=now_ts, live_prices={"TAOUSDC": spot}, price_bars_by_symbol={"TAOUSDC": bars},
            scope="crypto", newly_resolved_out=out, **kw,
        )
        return out

    assert _resolved(WICK_BARS[:3], 151.8, now_wick) == {"intent_tao_buy": "INVALIDATED"}
    assert _resolved(WICK_BARS[:3], 151.8, now_wick, invalidation_close_min=15.0) == {}
    assert _resolved(WICK_BARS, 153.05, T_OPEN + 960.0, invalidation_close_min=15.0) == {}
    assert _resolved(closed_under, 151.9, T_OPEN + 905.0, invalidation_close_min=15.0) == {"intent_tao_buy": "INVALIDATED"}


def test_stop_rule_text_names_the_closing_bar_from_config():
    conf = parse_intent_circuit_breaker_config(load_key_value_conf(REPO_ROOT))
    assert conf["plan_invalidation_close_min"] == 15.0 and conf["stop_loss_us_open_grace_min"] == 15.0
    assert "us_open" not in conf["stop_loss_owner_entry_grace_min"]
    assert parse_intent_circuit_breaker_config({})["plan_invalidation_close_min"] == 0.0
    assert parse_intent_circuit_breaker_config({})["stop_loss_us_open_grace_min"] == 0.0

    crypto = dict(override_conf=0.92, budget_nav_pct=45.0, sl_grace_min=60.0, annual_low_pos52w_pct=20.0, xs_exception_sfx="")
    equity = dict(annual_low_pos52w_pct=20.0, annual_low_min_conf=0.92)
    for render, kw in ((_format_crypto_supervisor_rules, crypto), (_format_equity_supervisor_rules, equity)):
        assert "on a 15m close beyond it on volume, SELL with" in render(compact=False, stop_close_min=15.0, **kw)
        assert "stop out on a 15m close beyond `invalidation_px`" in render(compact=True, stop_close_min=15.0, **kw)
        assert "when price closes beyond it on volume, SELL with" in render(compact=False, **kw)
        assert "stop out on a close beyond `invalidation_px`" in render(compact=True, **kw)


def _et_ts(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> float:
    return datetime(year, month, day, hour, minute, second, tzinfo=ET).timestamp()


def test_us_cash_open_age_and_pure_stop_loss_grace():
    assert us_rth_open_age_min(T_OPEN + 287.0) == pytest.approx(4.78, abs=0.01)  # the sale of 7 Dec 2026, 16:34:47 EET
    assert us_rth_open_age_min(T_OPEN) == 0.0
    assert us_rth_open_age_min(T_OPEN - 1.0) is None  # pre-market
    assert us_rth_open_age_min(_et_ts(2026, 7, 6, 9, 31)) == pytest.approx(1.0)  # daylight time: 13:31 UTC
    assert us_rth_open_age_min(_et_ts(2026, 12, 5, 9, 35)) is None  # Saturday
    assert us_rth_open_age_min(_et_ts(2026, 11, 26, 9, 35)) is None  # Thanksgiving
    assert us_rth_open_age_min(_et_ts(2026, 12, 7, 16, 0)) is None  # after the close

    base = dict(symbol="TAOUSDC", venue="binance", now_ts=T_OPEN + 287.0, margin_pct=1.15)
    ok, rsn, m = evaluate_ai_stop_loss_deferral(us_open_age_min=4.78, us_open_grace_min=15.0, **base)
    assert not ok and rsn == "ai_stop_loss_us_open_grace(TAOUSDC@binance: US cash open 4.8m ago < 15m)"
    assert m == {"us_open_age_min": 4.8, "us_open_grace_min": 15.0}
    assert evaluate_ai_stop_loss_deferral(us_open_age_min=15.0, us_open_grace_min=15.0, **base)[0]
    assert evaluate_ai_stop_loss_deferral(us_open_age_min=None, us_open_grace_min=15.0, **base)[0]
    assert evaluate_ai_stop_loss_deferral(us_open_age_min=4.78, us_open_grace_min=0.0, **base)[0]
    assert evaluate_ai_stop_loss_deferral(us_open_age_min=4.78, **base)[0]  # off unless configured


def test_gateway_defers_ai_stop_loss_in_the_first_minutes_after_the_us_cash_open(temp_workspace):  # noqa: F811
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    assert gw.stop_loss_us_open_grace_min == 0.0
    gw.guard_override_min_confidence = 0.92
    gw.stop_loss_us_open_grace_min = 15.0
    inst = _make_mock_inst(price=50000.0, free_balance=0.5, place_return={"orderId": "sl_ord", "status": "NEW"})
    inst.probe_entry_gates.return_value = "profit_guard"  # a SELL below the profit gate rides the stop-loss lane

    def _run(intent, *, open_age):
        with patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(gw, "_resolve_recent_bot_opposite_fill", return_value=None), \
             patch.object(gw, "_resolve_live_kinematics_5m", return_value=(None, None)), \
             patch("orchestratorTrade.autonomous_intent_gateway.us_rth_open_age_min", return_value=open_age) as age_fn:
            return gw.process_intent(intent, instruments_map={"BTC": inst}), age_fn

    rec, _ = _run(_lane_intent("SELL", conf=0.91, px=50100.0), open_age=4.78)
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"] == "ai_stop_loss_us_open_grace(BTCUSDC@binance: US cash open 4.8m ago < 15m)"
    inst.place.assert_not_called()

    # After the grace, and outside the regular session, the stop-loss goes out
    rec, _ = _run(_lane_intent("SELL", conf=0.91, px=50090.0), open_age=15.2)
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "override"
    rec, _ = _run(_lane_intent("SELL", conf=0.91, px=50080.0), open_age=None)
    assert rec["status"] == "EXECUTED"

    # A take-profit (guarded lane) is never deferred, and with the rule off the clock is not even read
    inst.probe_entry_gates.return_value = None
    rec, _ = _run(_lane_intent("SELL", conf=0.88, px=50070.0), open_age=4.78)
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "guarded"
    inst.probe_entry_gates.return_value = "profit_guard"
    gw.stop_loss_us_open_grace_min = 0.0
    rec, age_fn = _run(_lane_intent("SELL", conf=0.91, px=50060.0), open_age=4.78)
    assert rec["status"] == "EXECUTED"
    age_fn.assert_not_called()


def test_scorecard_ping_pong_and_attribution_honor_closed_bar_invalidation():
    # Immature open BUY (20m old < 60m mature_sec): only a confirmed invalidation grades it as an early LOSS
    fresh_ts = T_OPEN - 20 * 60.0
    buy = {**_buy_intent(), "timestamp": fresh_ts}
    now_wick = T_OPEN + 167.0
    closed_under = WICK_BARS[:4] + [_bar(900.0, 151.90, 152.60, 151.80)]

    # 1) Scorecard: old touch rule counts the wick as a LOSS immediately; closed-bar rule stays silent until close/frozen
    sc_touch = evaluate_ai_decision_scorecard([buy], now_ts=now_wick, live_prices={"TAOUSDC": 151.8}, scope="crypto")
    assert sc_touch["losses"] == 1
    sc_wick = evaluate_ai_decision_scorecard(
        [buy], now_ts=now_wick, live_prices={"TAOUSDC": 151.8},
        price_bars_by_symbol={"TAOUSDC": WICK_BARS[:3]}, scope="crypto", invalidation_close_min=15.0,
    )
    assert sc_wick["count"] == 0 and sc_wick["losses"] == 0
    # Unified missing-bars contract: without any price bars, scorecard matches snapshot/path_status (spot decides, never hides a stop)
    sc_no_bars = evaluate_ai_decision_scorecard(
        [buy], now_ts=now_wick, live_prices={"TAOUSDC": 151.8}, scope="crypto", invalidation_close_min=15.0,
    )
    assert sc_no_bars["count"] == 1 and sc_no_bars["losses"] == 1
    assert _plans([], 151.8, now_wick, invalidation_close_min=15.0)[0]["status"] == "INVALIDATED"
    sc_closed = evaluate_ai_decision_scorecard(
        [buy], now_ts=T_OPEN + 905.0, live_prices={"TAOUSDC": 151.9},
        price_bars_by_symbol={"TAOUSDC": closed_under}, scope="crypto", invalidation_close_min=15.0,
    )
    assert sc_closed["losses"] == 1
    sc_frozen = evaluate_ai_decision_scorecard(
        [{**buy, "resolved_plan_status": "INVALIDATED"}], now_ts=now_wick,
        live_prices={"TAOUSDC": 151.8}, scope="crypto", invalidation_close_min=15.0,
    )
    assert sc_frozen["losses"] == 1

    # 2) Ping-pong guard: inside flip cooldown (20m < 45m), a wick below stop (with -1.2% < 2.0% emergency drop)
    #    does not falsely flag plan_invalidation_below_emergency or bypass cooldown unless frozen INVALIDATED
    near_buy = {
        **buy,
        "limit_price": 154.0,
        "invalidation_px": 152.5,
        "execution_payload": {"orderId": "735430438", "status": "FILLED", "avgPrice": "154.0", "executedQty": "2.5"},
    }
    sell_cand = {"intent_id": "intent_sell_test", "decision": "SELL", "symbol": "TAOUSDC", "venue": "binance"}
    pp_touch_ok, _, pp_touch_m = evaluate_ai_ping_pong_guard(
        sell_cand, [near_buy], decision="SELL", symbol="TAOUSDC", venue="binance",
        price=152.2, spot_price=152.2, now_ts=now_wick, flip_cooldown_min=45.0, flip_min_edge_pct=0.40,
    )
    assert not pp_touch_ok and pp_touch_m.get("plan_invalidation_below_emergency") is True
    pp_close_ok, _, pp_close_m = evaluate_ai_ping_pong_guard(
        sell_cand, [near_buy], decision="SELL", symbol="TAOUSDC", venue="binance",
        price=152.2, spot_price=152.2, now_ts=now_wick, flip_cooldown_min=45.0, flip_min_edge_pct=0.40,
        invalidation_close_min=15.0,
    )
    assert not pp_close_ok and "plan_invalidation_below_emergency" not in pp_close_m
    # Once frozen INVALIDATED (and drop >= emergency 2%), bypass still works
    pp_frozen_ok, _, pp_frozen_m = evaluate_ai_ping_pong_guard(
        sell_cand, [{**buy, "resolved_plan_status": "INVALIDATED"}], decision="SELL", symbol="TAOUSDC", venue="binance",
        price=151.9, spot_price=151.9, now_ts=now_wick, flip_cooldown_min=45.0, flip_min_edge_pct=0.40,
        invalidation_close_min=15.0,
    )
    assert pp_frozen_ok and pp_frozen_m.get("flip_bypassed_by_plan") is True

    # 3) Attribution: respects closed-bar invalidation when price bars are provided
    attr_touch = evaluate_ai_attribution(
        [_buy_intent()], now_ts=now_wick, lookback_days=7.0, scope="crypto",
        live_prices={"TAOUSDC": 151.8}, price_bars_by_symbol={"TAOUSDC": WICK_BARS[:3]},
    )
    assert attr_touch["trade_plan_calibration"]["status_counts"]["INVALIDATED"] == 1
    attr_wick = evaluate_ai_attribution(
        [_buy_intent()], now_ts=now_wick, lookback_days=7.0, scope="crypto",
        live_prices={"TAOUSDC": 151.8}, price_bars_by_symbol={"TAOUSDC": WICK_BARS[:3]},
        invalidation_close_min=15.0,
    )
    assert attr_wick["trade_plan_calibration"]["status_counts"]["ACTIVE"] == 1
    assert attr_wick["trade_plan_calibration"]["status_counts"]["INVALIDATED"] == 0
    attr_closed = evaluate_ai_attribution(
        [_buy_intent()], now_ts=T_OPEN + 905.0, lookback_days=7.0, scope="crypto",
        live_prices={"TAOUSDC": 151.9}, price_bars_by_symbol={"TAOUSDC": closed_under},
        invalidation_close_min=15.0,
    )
    assert attr_closed["trade_plan_calibration"]["status_counts"]["INVALIDATED"] == 1


def test_p2_execution_event_ts_parser_order_key_dedupe_and_trigger_venue_normalization():
    """Verify P2 consolidation: single execution-event ts parser (incl. updated_ts), OrderKey dedupe, Trigger venue parity."""
    from intelligence.sentiment.evaluators.prompt_invariants_evaluator import extract_temporal_invariant_anchor
    from orchestratorOS.supervisor.crypto_executor_delta_gate import _extract_delta_gate_latest_fill_ts
    from orchestratorOS.supervisor.prompt_formatters import _build_section0_trigger_context
    from providers.intent_telemetry import (
        build_last_cycle_execution_status,
        extract_latest_execution_event_ts,
    )

    now_ts = 1_796_670_000.0
    fill_ts = now_ts - 120.0
    rej_ts = now_ts - 30.0

    # 1. Producer emits `updated_ts`: both delta gate and NAV invariant anchor MUST parse the same fill timestamp
    ps_fill = {
        "last_cycle_execution_status": {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "side": "BUY",
            "status": "FILLED",
            "updated_ts": fill_ts,
        }
    }
    assert _extract_delta_gate_latest_fill_ts(ps_fill, max_ts=now_ts) == pytest.approx(fill_ts)
    anchor_fill = extract_temporal_invariant_anchor({"ts": now_ts, "scope": "crypto", "portfolio_summary": ps_fill})
    assert anchor_fill["latest_fill_ts"] == pytest.approx(fill_ts)

    # Rejection wakes delta gate (`include_rejections=True`) but is NOT treated as a confirmed fill in NAV audit
    ps_rej = {
        "last_cycle_execution_status": {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "side": "BUY",
            "status": "REJECTED",
            "updated_ts": rej_ts,
        }
    }
    assert _extract_delta_gate_latest_fill_ts(ps_rej, max_ts=now_ts) == pytest.approx(rej_ts)
    assert extract_latest_execution_event_ts(ps_rej, include_rejections=False) == 0.0
    anchor_rej = extract_temporal_invariant_anchor({"ts": now_ts, "scope": "crypto", "portfolio_summary": ps_rej})
    assert anchor_rej["latest_fill_ts"] == 0.0

    # 2. Cross-venue native order_id collision ("12345" on both binance and hyperliquid) MUST retain both open orders
    open_intents = [
        {
            "intent_id": "i_bin",
            "timestamp": now_ts - 400.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 45000.0,
            "suggested_notional_usd": 300.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "12345", "status": "NEW"},
        },
        {
            "intent_id": "i_hl",
            "timestamp": now_ts - 20.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 45100.0,
            "suggested_notional_usd": 300.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "12345", "status": "NEW"},
        },
    ]
    open_orders = [
        {"venue": "binance", "symbol": "BTCUSDC", "orderId": "12345", "side": "BUY", "price": "45000.0", "status": "NEW"},
        {"venue": "hyperliquid", "symbol": "BTCUSDC", "orderId": "12345", "side": "BUY", "price": "45100.0", "status": "NEW"},
    ]
    lces = build_last_cycle_execution_status(
        open_intents,
        "crypto",
        now_ts,
        extract_intent_notional,
        open_orders=open_orders,
        verified_open_venues={"binance", "hyperliquid"},
    )
    assert isinstance(lces, list) and len(lces) == 2
    assert {r["venue"] for r in lces} == {"binance", "hyperliquid"}

    # 3. Trigger line keeps fills on distinct venues for the same symbol AND normalizes legacy vs prefixed recent_orders keys
    ps_multi_venue = {
        "last_cycle_execution_status": [
            {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "status": "FILLED", "fill_px": 46000.0, "age_min": 2.0}
        ],
        "recent_orders": {
            "hyperliquid:BTCUSDC": {
                "venue": "hyperliquid",
                "last_buy": {"ts": now_ts - 90.0, "price": 46050.0, "actor": "BOT"},
            }
        },
    }
    trig_line, trig_syms = _build_section0_trigger_context(
        "new_fill", None, ps_multi_venue, {"BTCUSDC"}, now_ts=now_ts
    )
    assert trig_line is not None
    assert "binance:BTCUSDC BUY FILLED@46000.0" in trig_line
    assert "hyperliquid:BTCUSDC BUY FILLED@46050.0(BOT)" in trig_line
    assert "BTCUSDC" in trig_syms

    # Legacy bare key vs venue-prefixed key for the same venue produces identical deduplicated output
    ps_legacy = {
        "last_cycle_execution_status": [
            {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "status": "FILLED", "fill_px": 46000.0, "age_min": 2.0}
        ],
        "recent_orders": {
            "BTCUSDC": {"venue": "binance", "last_buy": {"ts": now_ts - 90.0, "price": 46000.0, "actor": "AI"}}
        },
    }
    ps_prefixed = {
        "last_cycle_execution_status": ps_legacy["last_cycle_execution_status"],
        "recent_orders": {
            "binance:BTCUSDC": {"venue": "binance", "last_buy": {"ts": now_ts - 90.0, "price": 46000.0, "actor": "AI"}}
        },
    }
    t_leg = _build_section0_trigger_context("new_fill", None, ps_legacy, {"BTCUSDC"}, now_ts=now_ts)
    t_pfx = _build_section0_trigger_context("new_fill", None, ps_prefixed, {"BTCUSDC"}, now_ts=now_ts)
    assert t_leg == t_pfx
    assert t_leg[0].count("BTCUSDC BUY FILLED") == 1


def test_wave2_kraken_bucket_stale_bars_clock_skew_partial_notional_and_wall_trapped_priority():
    """Cover Wave 2 adversarial P0/P1/P2 fixes across intent_telemetry, ai_survival_guard, intent_state, and delta_gate."""
    from orchestratorOS.supervisor.crypto_executor_delta_gate import _collect_open_order_attention
    from providers.intent_state import _intent_executed_notional_usd

    # 1. [P0] Kraken exact-multiple close timestamps (:05:00, :10:00, :15:00) align cleanly to 15m buckets
    def _kbar(offset_s: float, close: float, hi: float, lo: float) -> list:
        return [int((T_OPEN + offset_s) * 1000), close, 10.0, hi, lo]

    k_recover = [_kbar(300.0, 153.0, 153.5, 152.5), _kbar(600.0, 151.0, 152.8, 150.8), _kbar(900.0, 153.5, 153.8, 151.0)]
    assert _status(k_recover, 153.5, invalidation_close_min=15.0) == "ACTIVE"
    k_close_under = [_kbar(300.0, 153.0, 153.5, 152.5), _kbar(600.0, 152.5, 152.8, 152.3), _kbar(900.0, 151.0, 152.6, 150.9)]
    assert _status(k_close_under, 151.0, invalidation_close_min=15.0) == "INVALIDATED"
    assert _status(k_close_under + [_kbar(1200.0, 153.0, 153.2, 151.0)], 153.0, invalidation_close_min=15.0) == "INVALIDATED"

    # 2. [P0] Stale OHLC bars relative to end_ts (feed stalled 2h ago) must fall back to spot on crash
    assert evaluate_trade_plan_path_status(
        "BUY", 80.0, 152.2, 172.0,
        start_ts=T_OPEN - 3 * 3600.0,
        end_ts=T_OPEN,
        price_bars=[_bar(-2 * 3600.0, 158.0, 159.0, 157.0)],
        invalidation_close_min=15.0,
    ) == "INVALIDATED"

    # 3. [P1] Exchange-ahead clock skew (+0.5s) does NOT bypass stop-loss bot/vexecutor entry grace
    ok_skew, rsn_skew, _ = evaluate_ai_stop_loss_deferral(
        symbol="BTCUSDC", venue="binance", now_ts=1000.0,
        recent_bot_buy={"ts": 1000.5, "price": 50000.0}, bot_entry_grace_min=60.0,
    )
    assert not ok_skew and "ai_stop_loss_bot_entry_grace" in rsn_skew

    # 4. [P1] open_order_wall_trapped (prio 2) must NOT be shadowed by open_order_stale_or_far (prio 1)
    oids, flags, wake_rsn = _collect_open_order_attention(
        {
            "open_orders": [
                {
                    "orderId": "555",
                    "venue": "binance",
                    "symbol": "BTCUSDC",
                    "side": "BUY",
                    "price": 50000.0,
                    "status": "NEW",
                    "fill_prob_1h_pct": 3.0,
                    "recommended_front_run_px": 50050.0,
                }
            ]
        },
        prev_order_flags={"555": "open_order_stale_or_far"},
    )
    assert oids == ["binance:BTCUSDC:555"]
    assert flags["binance:BTCUSDC:555"] == "open_order_wall_trapped"
    assert wake_rsn == "open_order_wall_trapped"

    # 5. [P2] Partial fill without explicit quote cost uses executedQty * price, not full clamped_notional_usd
    partial_it = {
        "clamped_notional_usd": 2000.0,
        "limit_price": 50000.0,
        "execution_payload": {
            "status": "PARTIALLY_FILLED",
            "executedQty": "0.008",
            "origQty": "0.04",
            "price": "50000.0",
            "cummulativeQuoteQty": "",
        },
    }
    assert _intent_executed_notional_usd(partial_it) == pytest.approx(400.0)


def test_reverify_yahoo_open_bars_historical_stopout_kraken_migration_and_trigger() -> None:
    """Re-verification regressions A3, A6, A8, A10:
    - Yahoo Finance US equity bar-open 5m timestamps align to true 15m close boundaries.
    - Historical (>24h) stop-out exits without bars in span classify as INVALIDATED (never frozen as CLOSED_EARLY).
    - Delta-gate handles Kraken uppercase legacy IDs and never masks mixed-scope or fallback side flips.
    - Section 0 Trigger surfaces newer legacy bare BOT fills and avoids duplicating unscoped AI fills.
    """
    from orchestratorOS.supervisor.crypto_executor_delta_gate import (
        _collect_open_order_attention,
        _open_order_ids_equivalent,
    )
    from orchestratorOS.supervisor.prompt_formatters import _build_section0_trigger_context
    from providers.ai_survival_guard import evaluate_filled_trade_plans

    # A3: Yahoo Finance US equity bars (stamped at bar OPEN: 14:30, 14:35, 14:40, 14:45)
    t_1430 = 1_796_653_800.0  # 2026-12-07 14:30:00 UTC (exact 15m boundary)
    nvda_bars = [
        [int(t_1430 * 1000), 128.08, 1000.0, 128.50, 127.90],
        [int((t_1430 + 300.0) * 1000), 127.48, 1000.0, 128.10, 127.40],
        [int((t_1430 + 600.0) * 1000), 128.925, 1000.0, 129.00, 127.50],  # true 14:30-14:45 close
        [int((t_1430 + 900.0) * 1000), 129.245, 1000.0, 129.40, 128.90],  # next 15m bucket [14:45, 14:50)
    ]
    assert evaluate_trade_plan_path_status(
        "BUY", 129.245, 128.50, 135.0,
        start_ts=t_1430 - 60.0, end_ts=t_1430 + 1200.0,
        price_bars=nvda_bars, invalidation_close_min=15.0,
        symbol="NVDA_US_EQ", venue="t212",
    ) == "ACTIVE"
    assert evaluate_trade_plan_path_status(
        "BUY", 129.245, 129.00, 135.0,
        start_ts=t_1430 + 60.0, end_ts=t_1430 + 1200.0,
        price_bars=nvda_bars, invalidation_close_min=15.0,
        symbol="NVDA_US_EQ", venue="t212",
    ) == "INVALIDATED"

    # A8: Historical stop-out outside 24h bar coverage classifies as INVALIDATED, not CLOSED_EARLY
    from providers.ai_survival_guard import build_normalized_filled_ai_intent_row

    now_s = t_1430 + 36 * 3600.0
    hist_rows = [
        build_normalized_filled_ai_intent_row(
            {
                "intent_id": "i1",
                "venue": "binance",
                "symbol": "BTCUSDC",
                "decision": "BUY",
                "status": "EXECUTED",
                "timestamp": now_s - 36 * 3600.0,
                "invalidation_px": 95.0,
                "target_px": 110.0,
                "execution_payload": {"orderId": "1", "status": "FILLED", "price": 100.0, "executedQty": 1.0},
            },
            venue="binance",
            symbol="BTCUSDC",
            side="BUY",
            ts_s=now_s - 36 * 3600.0,
            px=100.0,
        ),
        build_normalized_filled_ai_intent_row(
            {
                "intent_id": "i2",
                "venue": "binance",
                "symbol": "BTCUSDC",
                "decision": "SELL",
                "status": "EXECUTED",
                "timestamp": now_s - 30 * 3600.0,
                "execution_payload": {"orderId": "2", "status": "FILLED", "price": 90.0, "executedQty": 1.0},
            },
            venue="binance",
            symbol="BTCUSDC",
            side="SELL",
            ts_s=now_s - 30 * 3600.0,
            px=90.0,
        ),
    ]
    bars_last_24h = {"BTCUSDC": [[int((now_s - 600.0) * 1000), 102.0, 1.0, 103.0, 101.0]]}
    newly_res: dict[str, str] = {}
    res_counts = evaluate_filled_trade_plans(
        hist_rows, now_ts=now_s, price_bars_by_symbol=bars_last_24h,
        invalidation_close_min=15.0, newly_resolved_out=newly_res,
    )[0]
    assert res_counts["INVALIDATED"] == 1 and res_counts["CLOSED_EARLY"] == 0
    assert newly_res.get("i1") == "INVALIDATED"

    # A6: Kraken uppercase legacy order ID migration + mixed-scope & fallback BUY->SELL protection
    assert _open_order_ids_equivalent(["kraken:HYPEUSD:ozkx3k-scpnp-tnhpal"], ["OZKX3K-SCPNP-TNHPAL"]) is True
    assert _open_order_ids_equivalent(
        ["binance:BTCUSDC:1001", "hyperliquid:ETHUSDC:2002"],
        ["1001", "binance:BTCUSDC:2002"],
    ) is False
    assert _open_order_ids_equivalent(
        ["binance:BTCUSDC:1001", "binance:BTCUSDC:SELL:50000"],
        ["1001", "binance:BTCUSDC:BUY:50000"],
    ) is False
    _, k_flags, k_rsn = _collect_open_order_attention(
        {
            "open_orders": [
                {
                    "order_id": "OZKX3K-SCPNP-TNHPAL",
                    "venue": "kraken",
                    "symbol": "HYPEUSD",
                    "side": "BUY",
                    "status": "NEW",
                    "dist_from_spot_pct": -6.0,
                    "fill_prob_1h_pct": 2.0,
                }
            ]
        },
        prev_order_flags={"OZKX3K-SCPNP-TNHPAL": "open_order_stale_or_far"},
    )
    assert k_rsn == "" and k_flags == {"kraken:HYPEUSD:ozkx3k-scpnp-tnhpal": "open_order_stale_or_far"}

    # A10: Trigger surfaces newer bare BOT fill and does not duplicate unscoped AI fill
    ps_bot = {
        "last_cycle_execution_status": [
            {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "status": "FILLED", "fill_px": 50000.0, "age_min": 10.0}
        ],
        "recent_orders": {
            "BTCUSDC": {"last_buy": {"price": 49500.0, "ts": now_s - 60.0, "actor": "BOT"}},
        },
    }
    trig_bot, _ = _build_section0_trigger_context("new_fill", None, ps_bot, ["BTCUSDC"], now_ts=now_s)
    assert trig_bot is not None and "49500" in trig_bot and "(BOT)" in trig_bot

    ps_ai_dup = {
        "last_cycle_execution_status": [
            {"symbol": "BTCUSDC", "side": "BUY", "status": "FILLED", "fill_px": 50000.0, "age_min": 2.0}
        ],
        "recent_orders": {
            "binance:BTCUSDC": {"venue": "binance", "last_buy": {"price": 50000.0, "ts": now_s - 120.0, "actor": "AI"}},
        },
    }
    trig_dup, _ = _build_section0_trigger_context("new_fill", None, ps_ai_dup, ["BTCUSDC"], now_ts=now_s)
    assert trig_dup is not None and trig_dup.count("50000") == 1
