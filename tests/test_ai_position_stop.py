"""The first stop a HOLD names for a held position is kept until a larger BUY rebuilds it and confirmed by a closed bar.

A position the AI did not open (bot or operator lots) has no trade plan, so its stop used to be chosen again every
cycle. The price path is the ARBUSDC sequence of 8 Dec 2026: the AI named 0.1035, 0.0995, 0.1028 and 0.1026 for
one position within a day; the 15-minute bar of 18:45 EET closed at 0.1033, the low was 0.1025 at 19:08 and the
bar of 19:00 closed at 0.1027.
"""
from __future__ import annotations

import json
import os
import time
from unittest.mock import patch

import pytest

from intelligence.sentiment.collectors.macro_telemetry_collector import MarketAndPortfolioSnapshotOrchestrator
from intelligence.sentiment.evaluators.prompt_invariants_evaluator import audit_rendered_prompt_text
from intelligence.sentiment.llm_quota_router import has_active_ai_trade_ownership
from orchestratorOS.supervisor.crypto_executor_delta_gate import _evaluate_delta_gate_trade_plans
from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
from providers.intent_state import extract_hold_invalidation_levels, normalize_trading_decisions
from providers.intent_telemetry import evaluate_position_stop, summarize_position_stop_plans
from state_stores.ai_position_stop_state import AiPositionStopStateStore

MARGIN_PCT = 1.15
T_1845 = 1_796_748_300.0  # 2026-12-08 18:45:00 EET, a 15-minute boundary
T_NAMED = T_1845 - 15.7 * 3600.0  # the HOLD of 03:03 EET that named 0.1035
BUY1_MS = 1_796_644_955_000  # the operator's fill of 7 Dec 14:02 EET
BUY2_MS = 1_796_731_885_000  # the tradeall fill of 8 Dec 14:11 EET
KEY = "binance:ARBUSDC"
HELD_QTY = 51_661.0  # the ARB the four lots of 7-8 Dec added up to
ADD_QTY = 721.9  # the tradeall add of 9 Dec 05:50 EET to a 9,662 ARB position: 7% of it
HELD_LEGEND = (
    "  * Active AI Trade Plans (Persistent Exit/Invalidation Memory; `HELD` = position without a plan of yours, "
    "with the first `invalidation_px` your HOLD named for it (kept until a BUY larger than the position)):"
)


def _position(price, **overrides):
    pos = {
        "venue": "binance",
        "symbol": "ARBUSDC",
        "price": price,
        "free_base": HELD_QTY,
        "value_usd": round(HELD_QTY * price, 2),
        "effective_max_sell_usd": round(HELD_QTY * price, 2),
        "last_buy_px": 0.1061,
        "last_buy_ts_ms": BUY1_MS,
    }
    pos.update(overrides)
    return pos


def _stop(px=0.1035, **overrides):
    return {"invalidation_px": px, "set_ts": T_NAMED, "buy_ts_ms": BUY1_MS, "held_qty": HELD_QTY, **overrides}


def _bar(end_offset_s: float, close: float, high: float, low: float) -> list:
    """A 5-minute OHLC row as the 24h cache stores it: ``[close_ts_ms, close, volume, high, low]``."""
    return [int((T_1845 + end_offset_s) * 1000) - 1, close, 100.0, high, low]


BARS = [
    _bar(0.0, 0.1037, 0.1039, 0.1036),      # 18:40-18:45
    _bar(300.0, 0.1036, 0.10385, 0.1034),   # 18:45-18:50, a wick under 0.1035
    _bar(600.0, 0.1034, 0.1036, 0.10315),   # 18:50-18:55, a 5-minute close under it
    _bar(900.0, 0.1033, 0.1035, 0.1032),    # 18:55-19:00, the 15-minute bar closes at 0.1033
    _bar(1200.0, 0.1029, 0.1034, 0.1028),   # 19:00-19:05
    _bar(1500.0, 0.1026, 0.1030, 0.1025),   # 19:05-19:10, the 24h low
    _bar(1800.0, 0.1027, 0.1029, 0.1025),   # 19:10-19:15, the 15-minute bar closes at 0.1027
    _bar(2100.0, 0.1033, 0.1034, 0.1027),   # 19:15-19:20, the bounce
]


def _hold(symbol="ARBUSDC", venue="binance", **fields):
    return {"decision": "HOLD", "symbol": symbol, "venue": venue, "confidence": 0.85, **fields}


def test_the_first_named_stop_is_kept_until_a_larger_buy_rebuilds_the_position():
    pos = _position(0.1060)
    assert evaluate_position_stop(pos, margin_pct=MARGIN_PCT) is None
    first = evaluate_position_stop(pos, named_px=0.1035, margin_pct=MARGIN_PCT, now_ts=T_NAMED)
    assert first == {"invalidation_px": 0.1035, "set_ts": T_NAMED, "buy_ts_ms": BUY1_MS, "held_qty": HELD_QTY}

    # The later names of that day leave it alone, lower or higher, while the price falls towards it.
    for later, price in ((0.0995, 0.1036), (0.1028, 0.1033), (0.1026, 0.1029), (None, 0.1025)):
        kept = evaluate_position_stop(_position(price), prior_stop=first, named_px=later, margin_pct=MARGIN_PCT)
        assert kept == first and kept is not first

    # A smaller add keeps the stop: the record follows the position, the level and its age stay.
    added = _position(0.1015, free_base=HELD_QTY + ADD_QTY, last_buy_px=0.1015, last_buy_ts_ms=BUY2_MS)
    through_add = evaluate_position_stop(added, prior_stop=first, named_px=0.0990, margin_pct=MARGIN_PCT, now_ts=T_1845)
    assert through_add == {**first, "buy_ts_ms": BUY2_MS, "held_qty": HELD_QTY + ADD_QTY}
    # So does a sale, and an add as large as what is held (it does not outweigh it).
    sold = _position(0.1040, free_base=30_000.0, last_buy_ts_ms=BUY2_MS)
    after_sale = evaluate_position_stop(sold, prior_stop=through_add, named_px=0.0990, margin_pct=MARGIN_PCT)
    assert after_sale == {**first, "buy_ts_ms": BUY2_MS, "held_qty": 30_000.0}
    doubled = _position(0.1040, free_base=40_000.0, locked_base_qty=20_000.0, last_buy_ts_ms=BUY2_MS + 60_000)
    assert evaluate_position_stop(doubled, prior_stop=after_sale, margin_pct=MARGIN_PCT) == {
        **first,
        "buy_ts_ms": BUY2_MS + 60_000,
        "held_qty": 60_000.0,
    }

    # A BUY that adds more than the position held rebuilds it: the stop ends and the HOLD of that cycle names the next.
    rebuilt = _position(0.1071, free_base=60_000.5, last_buy_px=0.107132, last_buy_ts_ms=BUY2_MS + 60_000)
    assert evaluate_position_stop(rebuilt, prior_stop=after_sale, margin_pct=MARGIN_PCT) is None
    renamed = evaluate_position_stop(rebuilt, prior_stop=after_sale, named_px=0.0995, margin_pct=MARGIN_PCT, now_ts=T_1845)
    assert renamed == {"invalidation_px": 0.0995, "set_ts": T_1845, "buy_ts_ms": BUY2_MS + 60_000, "held_qty": 60_000.5}
    # The same quantity without a newer BUY (a transfer in, a late balance read) rebuilds nothing.
    assert evaluate_position_stop({**rebuilt, "last_buy_ts_ms": BUY2_MS}, prior_stop=after_sale, margin_pct=MARGIN_PCT) == {
        **after_sale,
        "held_qty": 60_000.5,
    }

    # A record written before the quantity was tracked takes it on its first pass; a BUY before that ends it.
    legacy = {"invalidation_px": 0.1035, "set_ts": T_NAMED, "buy_ts_ms": BUY1_MS}
    assert evaluate_position_stop(pos, prior_stop=legacy, margin_pct=MARGIN_PCT) == first
    assert evaluate_position_stop(added, prior_stop=legacy, margin_pct=MARGIN_PCT) is None

    # A row that lost its last BUY time or its quantities (a failed read) keeps the stop as it was.
    no_fills = {k: v for k, v in _position(0.1036).items() if k != "last_buy_ts_ms"}
    assert evaluate_position_stop(no_fills, prior_stop=first, named_px=0.0995, margin_pct=MARGIN_PCT) == first
    no_qty = {k: v for k, v in added.items() if k != "free_base"}
    assert evaluate_position_stop(no_qty, prior_stop=first, margin_pct=MARGIN_PCT) == {**first, "buy_ts_ms": BUY2_MS}

    # A flat or dust position carries no stop; inventory locked in resting SELL orders is still a position.
    dust = _position(0.1029, free_base=28.74511, value_usd=2.96, effective_max_sell_usd=0.0)
    assert evaluate_position_stop(dust, prior_stop=first, named_px=0.0995, margin_pct=MARGIN_PCT) is None
    locked = _position(
        0.1029, free_base=0.0, locked_base_qty=HELD_QTY, value_usd=0.0, effective_max_sell_usd=0.0,
        locked_base_usd=5300.0, replace_max_sell_usd=5300.0,
    )
    assert evaluate_position_stop(locked, prior_stop=first, margin_pct=MARGIN_PCT) == first
    assert evaluate_position_stop(None, prior_stop=first, margin_pct=MARGIN_PCT) is None


def test_a_name_counts_only_a_profit_margin_under_the_price():
    pos = _position(0.1060)
    line_px = 0.1060 * (1.0 - MARGIN_PCT / 100.0)  # 0.104781
    assert evaluate_position_stop(pos, named_px=0.1050, margin_pct=MARGIN_PCT) is None  # -0.94%: noise
    assert evaluate_position_stop(pos, named_px=0.1060, margin_pct=MARGIN_PCT) is None
    assert evaluate_position_stop(pos, named_px=106.0, margin_pct=MARGIN_PCT) is None  # a typo above the price
    assert evaluate_position_stop(pos, named_px=line_px + 1e-6, margin_pct=MARGIN_PCT) is None
    assert evaluate_position_stop(pos, named_px=line_px, margin_pct=MARGIN_PCT)["invalidation_px"] == line_px
    for bad in (None, 0.0, -0.1, "abc", True):
        assert evaluate_position_stop(pos, named_px=bad, margin_pct=MARGIN_PCT) is None
    assert evaluate_position_stop(pos, named_px=0.1035, margin_pct=None) is None
    assert evaluate_position_stop({**pos, "price": None}, named_px=0.1035, margin_pct=MARGIN_PCT) is None
    # A stop with no usable level is not a stop: the next name replaces it.
    broken = {"invalidation_px": None, "buy_ts_ms": BUY1_MS}
    assert evaluate_position_stop(pos, prior_stop=broken, named_px=0.1035, margin_pct=MARGIN_PCT)["invalidation_px"] == 0.1035


def test_hold_levels_are_read_from_the_raw_plan():
    plan = {
        "summary": "hold",
        "market_trading_decisions": [
            _hold(invalidation_px=0.1035),
            _hold("HYPEUSDC", "hyperliquid", invalidation_px="57.2"),
            {"decision": "SELL", "symbol": "BTCUSDC", "venue": "binance", "invalidation_px": 48000.0},
            {"decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "invalidation_px": 140.0, "target_px": 170.0},
            _hold("SPCXxUSD", "kraken", invalidation_px=None),
            _hold("TAOUSDC", invalidation_px=-5.0),
            _hold("", invalidation_px=5.0),
            _hold(invalidation_px=0.0995),  # a second HOLD of one symbol: the first one counts
            "not a decision",
        ],
    }
    assert extract_hold_invalidation_levels(plan) == {("binance", "ARBUSDC"): 0.1035, ("hyperliquid", "HYPEUSDC"): 57.2}
    # The normalized decisions validate plan levels against a BUY/SELL side and drop them on a HOLD.
    arb_hold = next(d for d in normalize_trading_decisions(plan) if d.get("symbol") == "ARBUSDC")
    assert arb_hold["decision"] == "HOLD" and "invalidation_px" not in arb_hold
    legacy = {"market_trading_decision": {"action": "hold", "symbol": "arbusdc", "invalidation_px": 0.1035}}
    assert extract_hold_invalidation_levels(legacy) == {("", "ARBUSDC"): 0.1035}
    for empty in (None, {}, {"market_trading_decisions": None}, {"market_trading_decisions": []}, "plan"):
        assert extract_hold_invalidation_levels(empty) == {}


def _records(bars, price, now_ts, **kw):
    return summarize_position_stop_plans(
        kw.pop("stops", {KEY: _stop()}),
        kw.pop("scope", "crypto"),
        now_ts,
        tradable_positions=kw.pop("positions", [_position(price)]),
        price_bars_by_symbol={"ARBUSDC": bars},
        invalidation_close_min=kw.pop("close_min", 15.0),
        **kw,
    )


def _lines(records):
    return _format_portfolio_section({"active_ai_trade_plans": records}, "crypto")


def test_the_kept_stop_is_a_plan_line_confirmed_by_the_closed_bar():
    # 18:57: a wick and a 5-minute close under 0.1035, no 15-minute close yet.
    wick = _records(BARS[:3], 0.1033, T_1845 + 720.0)
    assert wick == [
        {
            "venue": "binance",
            "symbol": "ARBUSDC",
            "side": "BUY",
            "order_state": "HELD",
            "status": "ACTIVE",
            "dist_anchor": "spot",
            "invalidation_px": 0.1035,
            "invalidation_close_min": 15.0,
            "entry_px": 0.1061,
            "spot_px": 0.1033,
            "invalidation_dist_pct": 0.19,
            "age_h": 15.9,
        }
    ]
    wick_lines = _lines(wick)
    assert HELD_LEGEND in wick_lines
    assert (
        "    - [binance] ARBUSDC BUY@0.1061 (HELD, spot=0.1033, age=15.9h): "
        "invalidation=0.1035 (+0.19% vs_spot), no_15m_close_beyond [ACTIVE]"
    ) in wick_lines
    assert not audit_rendered_prompt_text("\n".join(wick_lines))

    # 19:00: the bar of 18:45 closed at 0.1033. The stop is hit and stays hit after the bounce.
    hit = _records(BARS[:4], 0.1034, T_1845 + 920.0)
    assert hit[0]["status"] == "INVALIDATED"
    assert "invalidation=0.1035 (+0.10% vs_spot) [INVALIDATED]" in "\n".join(_lines(hit))
    bounced = _records(BARS + [[int((T_1845 + 5100.0) * 1000), 0.1056]], 0.1056, T_1845 + 5110.0)
    assert bounced[0]["status"] == "INVALIDATED"
    assert "invalidation=0.1035 (-1.99% vs_spot), prior_breach [INVALIDATED]" in "\n".join(_lines(bounced))
    assert not audit_rendered_prompt_text("\n".join(_lines(bounced)))

    # The same day with 0.0995 kept instead: the low of 0.1025 never comes near it.
    wide = _records(BARS, 0.1033, T_1845 + 2110.0, stops={KEY: _stop(0.0995)})
    assert wide[0]["status"] == "ACTIVE" and wide[0]["invalidation_dist_pct"] == -3.68
    assert "invalidation=0.0995 (-3.68% vs_spot) [ACTIVE]" in "\n".join(_lines(wide))

    # Rows from before the stop was named are not its path; without the closed-bar key a touch decides.
    early = [_bar(-16 * 3600.0, 0.1020, 0.1030, 0.1015), _bar(-16 * 3600.0 + 900.0, 0.1022, 0.1030, 0.1018)]
    assert _records(early + BARS[:1], 0.1037, T_1845 + 20.0)[0]["status"] == "ACTIVE"
    touch = _records(BARS[:2], 0.1036, T_1845 + 320.0, close_min=0.0)
    assert touch[0]["status"] == "INVALIDATED" and "invalidation_close_min" not in touch[0]

    # The delta gate wakes the AI once, on the closed bar, as for a plan; a HELD line is not an AI trade to route by.
    prev = {"binance:ARBUSDC:BUY": "ACTIVE"}
    assert _evaluate_delta_gate_trade_plans({"active_ai_trade_plans": wick}, {"ARBUSDC": 0.1033}, prev) == (prev, "")
    assert _evaluate_delta_gate_trade_plans({"active_ai_trade_plans": hit}, {"ARBUSDC": 0.1034}, prev) == (
        {"binance:ARBUSDC:BUY": "INVALIDATED"},
        "trade_plan_invalidated(ARBUSDC)",
    )
    assert _evaluate_delta_gate_trade_plans(
        {"active_ai_trade_plans": bounced}, {"ARBUSDC": 0.1056}, {"binance:ARBUSDC:BUY": "INVALIDATED"}
    )[1] == ""
    assert has_active_ai_trade_ownership({"active_ai_trade_plans": hit}) == (False, "")


def test_the_stop_line_yields_to_a_filled_ai_plan_scope_and_a_larger_buy():
    now = T_1845 + 20.0
    assert len(_records(BARS[:1], 0.1037, now)) == 1
    ai_plan = {"venue": "binance", "symbol": "ARBUSDC", "side": "BUY", "order_state": "FILLED", "status": "ACTIVE"}
    assert _records(BARS[:1], 0.1037, now, active_plans=[ai_plan]) == []
    # A resting AI bid or a plan of another symbol does not carry the position's stop.
    resting = {**ai_plan, "order_state": "RESTING"}
    other = {**ai_plan, "symbol": "TAOUSDC"}
    assert len(_records(BARS[:1], 0.1037, now, active_plans=[resting, other, "junk"])) == 1

    assert _records(BARS[:1], 0.1037, now, scope="equities") == []
    smaller_add = _position(0.1037, free_base=HELD_QTY + ADD_QTY, last_buy_ts_ms=BUY2_MS)
    assert [r["invalidation_px"] for r in _records(BARS[:1], 0.1037, now, positions=[smaller_add])] == [0.1035]
    larger_buy = _position(0.1037, free_base=HELD_QTY * 2 + 1.0, last_buy_ts_ms=BUY2_MS)
    assert _records(BARS[:1], 0.1037, now, positions=[larger_buy]) == []
    assert _records(BARS[:1], 0.1037, now, positions=[_position(0.1037, value_usd=2.96, effective_max_sell_usd=0.0)]) == []
    assert _records(BARS[:1], 0.1037, now, positions=[_position(0.1037, symbol="TAOUSDC")]) == []
    for empty in (None, {}, [], "stops"):
        assert _records(BARS[:1], 0.1037, now, stops=empty) == []
    assert _records(BARS[:1], 0.1037, now, positions=None) == []

    # Without a HELD record the header of the plan block is the one the AI plans always had.
    plain = _lines([{**ai_plan, "entry_px": 0.1061, "spot_px": 0.1037, "invalidation_px": 0.1035}])
    assert "  * Active AI Trade Plans (Persistent Exit/Invalidation Memory):" in plain
    assert not any("HELD" in ln for ln in plain)


@pytest.fixture
def gateway(tmp_path):
    ws = tmp_path / "workspace"
    (ws / "cachedb").mkdir(parents=True)
    (ws / "statedb" / "orders").mkdir(parents=True)
    (ws / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_max_notional_usd = 6000.0\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n",
        encoding="utf-8",
    )
    with patch("orchestratorTrade.autonomous_intent_gateway.get_margin_cfg", return_value=MARGIN_PCT):
        yield AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb")


def _summary(price, **overrides):
    btc = {"venue": "binance", "symbol": "BTCUSDC", "price": 46500.0, "value_usd": 2290.0, "effective_max_sell_usd": 2290.0}
    return {"tradable_positions": [btc, _position(price, **overrides)]}


def _plan(*decisions):
    return {"summary": "cycle", "market_trading_decisions": list(decisions)}


def _saved(gw):
    return AiPositionStopStateStore.read_dict(gw.cache_dir)


def test_gateway_keeps_the_first_stop_across_cycles(gateway):
    path = AiPositionStopStateStore.resolve_path(gateway.cache_dir)
    assert os.sep.join(("statedb", "orders", "ai_position_stop_state.json")) in path

    # No HOLD names a level: nothing is kept.
    assert gateway.record_position_stops(_plan(_hold()), _summary(0.1060), now_ts=T_NAMED - 600.0) == {}
    # 00:18 and 03:03 EET: 0.1035. BTC has no HOLD level of its own and takes none from ARB.
    first = {KEY: {"invalidation_px": 0.1035, "set_ts": T_NAMED, "buy_ts_ms": BUY1_MS, "held_qty": HELD_QTY}}
    assert gateway.record_position_stops(_plan(_hold(invalidation_px=0.1035)), _summary(0.1060), now_ts=T_NAMED) == first
    # 17:25, 18:49, 18:58 EET: the stop the AI names moves, the kept one does not; neither does a SELL or a silent cycle.
    for dec in (
        _hold(invalidation_px=0.0995),
        _hold(invalidation_px=0.1028),
        {"decision": "SELL", "symbol": "ARBUSDC", "venue": "binance", "limit_price": 0.1037, "invalidation_px": 0.1026},
    ):
        assert gateway.record_position_stops(_plan(dec), _summary(0.1036), now_ts=T_1845) == first
    assert gateway.record_position_stops(None, _summary(0.1029), now_ts=T_1845 + 900.0) == first
    assert _saved(gateway) == first
    # A snapshot without the position (a failed balance read) is no evidence that it is flat.
    assert gateway.record_position_stops(_plan(), {"tradable_positions": []}, now_ts=T_1845) == {}
    assert gateway.record_position_stops(_plan(), None, now_ts=T_1845) == {}
    assert _saved(gateway) == first

    # tradeall adds 7% to the position: the stop stays, whatever the HOLD of that cycle names (9 Dec, 05:50 EET).
    added = _summary(0.1015, free_base=HELD_QTY + ADD_QTY, last_buy_px=0.1015, last_buy_ts_ms=BUY2_MS)
    through_add = {KEY: {**first[KEY], "buy_ts_ms": BUY2_MS, "held_qty": HELD_QTY + ADD_QTY}}
    with patch("orchestratorTrade.autonomous_intent_gateway.logger") as log:
        assert gateway.record_position_stops(_plan(_hold(invalidation_px=0.0990)), added, now_ts=T_1845) == through_add
    assert [c.args[0] for c in log.info.call_args_list] == [
        "[LLM TRADER] Position stop held through a smaller BUY: %s invalidation=%s"
    ]
    # A sale only moves the quantity the record remembers, without a log line.
    sold = _summary(0.1040, free_base=30_000.0, last_buy_px=0.1015, last_buy_ts_ms=BUY2_MS)
    with patch("orchestratorTrade.autonomous_intent_gateway.logger") as log:
        assert gateway.record_position_stops(_plan(_hold()), sold, now_ts=T_1845)[KEY]["held_qty"] == 30_000.0
    assert log.info.call_args_list == []

    # A BUY larger than what is held rebuilds the position: the old stop ends and the HOLD names the next one.
    rebuilt = _summary(0.1071, free_base=70_000.0, last_buy_px=0.107132, last_buy_ts_ms=BUY2_MS + 60_000)
    assert gateway.record_position_stops(_plan(_hold()), rebuilt, now_ts=T_1845) == {}
    second = {KEY: {"invalidation_px": 0.0995, "set_ts": T_1845 + 360.0, "buy_ts_ms": BUY2_MS + 60_000, "held_qty": 70_000.0}}
    assert gateway.record_position_stops(_plan(_hold(invalidation_px=0.0995)), rebuilt, now_ts=T_1845 + 360.0) == second
    # The position is sold: the stop goes with it.
    flat = _summary(0.1029, free_base=28.7, value_usd=2.96, effective_max_sell_usd=0.0, last_buy_ts_ms=BUY2_MS + 60_000)
    assert gateway.record_position_stops(_plan(_hold(invalidation_px=0.0904)), flat, now_ts=T_1845 + 2400.0) == {}
    assert _saved(gateway) == {}


def test_snapshot_shows_the_kept_stop_as_a_held_plan_line(gateway):
    """The collector reads the state file and the configured closing bar; a filled AI plan would hide the line."""
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot

    gateway.record_position_stops(_plan(_hold(invalidation_px=0.1035)), _summary(0.1060), now_ts=T_NAMED)

    def _snapshot(bars, price, now_ts):
        snap = TelemetrySensorSnapshot(ts=now_ts, portfolio_summary=_summary(price))
        MarketAndPortfolioSnapshotOrchestrator._enrich_ai_intent_and_guard_telemetry(
            snap,
            None,
            scope="crypto",
            now_ts=now_ts,
            workspace_dir=gateway.workspace_dir,
            recent_orders=None,
            open_orders_list=[],
            eff_verified_venues=None,
            price_bars_by_symbol={"ARBUSDC": bars},
            cache_dir=gateway.cache_dir,
        )
        return snap.portfolio_summary.get("active_ai_trade_plans")

    wick = _snapshot(BARS[:3], 0.1033, T_1845 + 720.0)
    assert [(p["symbol"], p["order_state"], p["status"], p["invalidation_close_min"]) for p in wick] == [
        ("ARBUSDC", "HELD", "ACTIVE", 15.0)
    ]
    assert _snapshot(BARS[:4], 0.1034, T_1845 + 920.0)[0]["status"] == "INVALIDATED"
    assert _snapshot(BARS[:4], 0.1034, T_1845 + 920.0) == _records(BARS[:4], 0.1034, T_1845 + 920.0)

    equities = TelemetrySensorSnapshot(ts=T_1845, portfolio_summary=_summary(0.1033))
    MarketAndPortfolioSnapshotOrchestrator._enrich_ai_intent_and_guard_telemetry(
        equities, None, scope="equities", now_ts=T_1845, workspace_dir=gateway.workspace_dir, recent_orders=None,
        open_orders_list=[], eff_verified_venues=None, price_bars_by_symbol={"ARBUSDC": BARS[:3]}, cache_dir=gateway.cache_dir,
    )
    assert "active_ai_trade_plans" not in equities.portfolio_summary


def test_executor_cycle_records_the_stop_its_hold_names(tmp_path, monkeypatch):
    """Wiring: the raw LLM plan of a crypto executor cycle reaches the stop store; later names do not replace it."""
    from intelligence.sentiment.llm_client import LlmClient
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler, TelemetrySensorSnapshot

    named = {"px": 0.1035}
    hold_cli = LlmClient(
        custom_runner=lambda prompt, model, timeout: json.dumps(
            {"summary": "hold", "market_trading_decisions": [_hold(invalidation_px=named["px"])]}
        )
    )
    sup = AutonomousAIReconciler(
        workspace_dir=str(tmp_path), cache_dir=str(tmp_path), mode="shadow", gemini_auditor=hold_cli, notify_enabled=False
    )
    now_t = time.time()

    def _snapshot(**_kwargs):
        return TelemetrySensorSnapshot(
            ts=now_t,
            prices_and_trends={"ARBUSDC": {"price": 0.1060, "atr_15m_pct": 0.6}},
            portfolio_summary={**_summary(0.1060), "open_limit_orders": []},
            source_timestamps={},
        )

    monkeypatch.setattr(sup, "harvest_sensors_telemetry", _snapshot)
    monkeypatch.setattr("orchestratorOS.supervisor.autonomous_ai_reconciler.has_pending_ui_turn", lambda *_a, **_k: False)
    monkeypatch.setenv("AI_DELTA_GATE_ENABLED", "false")

    sup.run_cycle(topic_key="auto_cryptotrade_executor")
    kept = AiPositionStopStateStore.read_dict(sup.intent_gateway.cache_dir)
    assert set(kept) == {KEY} and kept[KEY]["invalidation_px"] == 0.1035 and kept[KEY]["buy_ts_ms"] == BUY1_MS

    named["px"] = 0.0995
    sup.run_cycle(topic_key="auto_cryptotrade_executor")
    assert AiPositionStopStateStore.read_dict(sup.intent_gateway.cache_dir) == kept
