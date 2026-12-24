"""Regression tests for the prompt audit fixes: equities policy coherence, stale-data guards & warm-turn intent elision.

Covers:
- #1 T212 DAY-validity clause (equities only, cold + warm).
- #2 Equities dip rule references real live T212/RTH kinematics fields (vel_90s/5m, acc_90s/5m, kalman_z, kalman_vel + sparse 15m fallback).
- #3 Equity quote provenance carries SSOT [stale]/[market_closed] tags.
- #4 No crypto "alt RISE" terminology in the equities compact playbook.
- #5 Equities playbook parity: structural stops, anti-chase, Pos52w anti-panic exits.
- #6 recent_ai_intents warm-turn delta elision (G1 Recent_Intents).
- #7 Explicit stale-telemetry policy on cold + warm prompts for both scopes.
- #9 Routine geopolitical summary truncation never cuts mid-word.
- #10 max_sell=$0 below-gateway-min annotation for dust positions.
- #11 Compact crypto dip clause keeps the "when cash ample" qualifier.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from botcore import topic_spec
from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
from intelligence.sentiment.evaluators.price_series_evaluator import format_equity_quote_meta_suffix
from intelligence.sentiment.evaluators.prompt_delta_evaluator import evaluate_prompt_delta_plan
from intelligence.sentiment.evaluators.prompt_view_evaluator import evaluate_tradable_position_prompt_view
from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
from orchestratorOS.supervisor import prompt_sections
from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt

_LOGS = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
_T0 = datetime(2026, 12, 2, 14, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()


def _empty_sensors() -> TelemetrySensorSnapshot:
    snap = TelemetrySensorSnapshot()
    snap.evaluated_at_ts = _T0
    return snap


def _render(scope: str, *, compact: bool, sensors=None, delta_plan=None) -> str:
    tkey = "auto_sharetrade_executor" if scope == "equities" else "auto_cryptotrade_executor"
    return build_supervisor_prompt(
        sensors if sensors is not None else _empty_sensors(),
        _LOGS,
        topic_spec(tkey),
        compact_rules=compact,
        delta_plan=delta_plan,
    )


def test_equities_cold_header_day_validity_and_real_kinematics_fields():
    eq = _render("equities", compact=False)
    assert "T212 limits are DAY-validity" in eq
    assert "expire at the RTH close" in eq
    assert "REGIME FIRST: Classify each ticker" in eq
    assert "PRIORITIES (earlier wins):" in eq
    assert "Do not enter on 90s/5m kinematics (`vel_90s/5m`, `acc_90s/5m`, `kalman_z`" in eq
    assert "`t212_bot` trades the same shares" in eq and "only in profit" in eq
    assert "Do not cancel `by=BOT` or `by=MANUAL` orders" in eq
    assert "ob_proxy[yahoo_5m_vol_profile]" in eq
    assert "CONTRARIAN DIP ACCUMULATION" not in eq
    assert "spot_cvd_15m" not in eq
    assert "[MARKET/" not in eq and "only for `MARKET`" not in eq
    crypto = _render("crypto", compact=False)
    assert "DAY-validity" not in crypto
    # Two-lane crypto policy: short-horizon kinematics are named only as something not to enter on
    assert "Do not enter on 90s/5m kinematics" in crypto and "spot_cvd_15m[real_spot]" in crypto


def test_equities_playbook_parity_and_no_crypto_terminology():
    eq_cold = _render("equities", compact=False)
    assert "Pos52w<=25%" in eq_cold
    assert "atr(4h)" in eq_cold
    assert "chasing 15m/1h impulse highs" in eq_cold
    assert "when cash ample" not in eq_cold
    assert "SPCXxUSD" in eq_cold and "ExtVsRTH" in eq_cold
    eq_warm = _render("equities", compact=True)
    assert "alt RISE" not in eq_warm and "when cash ample" not in eq_warm
    assert "Regime first: DOWN on 4h/1d" in eq_warm
    assert "15m-1h fade" in eq_warm
    assert "Pos52w" in eq_warm
    assert "DAY-validity" in eq_warm
    assert "t212_bot trades alongside" in eq_warm
    crypto_warm = _render("crypto", compact=True)
    # Two-lane crypto policy: the warm playbook is regime-first, without the dip-size or alt-RISE trim rules
    assert "alt RISE" not in crypto_warm and "when cash ample" not in crypto_warm
    assert "Regime first: DOWN on 4h/1d = no BUY" in crypto_warm


def test_stale_telemetry_policy_on_all_prompt_variants():
    for scope in ("crypto", "equities"):
        cold = _render(scope, compact=False)
        warm = _render(scope, compact=True)
        assert "STALE TELEMETRY POLICY" in cold
        assert "no new BUY entries or BUY-limit re-anchors on stale signals" in cold
        assert "Stale feeds (`[stale]`/`STALE_FROZEN`): no new BUY" in warm


def test_equity_quote_meta_suffix_stale_tag_parameter():
    fresh = {"quote_source": "yahoo_ext", "quote_age_min": 2.5, "t212_close_px": 140.0}
    assert format_equity_quote_meta_suffix(fresh) == " [src=yahoo_ext, age=2.5m, t212_close=$140.0]"
    tagged = format_equity_quote_meta_suffix(
        {"quote_source": "t212_live", "quote_age_min": 11512.7}, stale_tag="[stale]"
    )
    assert tagged == " [src=t212_live, age=11512.7m[stale]]"


@pytest.mark.parametrize(
    "rth_open,expected_tag",
    [(True, "[stale]"), (False, "[market_closed]")],
)
def test_equity_bellwether_quote_stale_tag_via_record_builder(monkeypatch, rth_open, expected_tag):
    monkeypatch.setattr(prompt_sections, "is_us_rth_open", lambda *_a, **_k: rth_open)
    pinfo = {"price": 82.56, "quote_source": "t212_live", "quote_age_min": 11512.7}
    rec = prompt_sections._build_market_price_symbol_record(
        "ANT_US_EQ",
        pinfo,
        [],
        btc_entry=None,
        obs_syms=set(),
        compact_observe_only=False,
        active_symbols=None,
    )
    assert f"age=11512.7m{expected_tag}" in rec["eq_qmeta_sfx"]
    fresh_rec = prompt_sections._build_market_price_symbol_record(
        "ANT_US_EQ",
        {"price": 82.56, "quote_source": "t212_live", "quote_age_min": 1.0},
        [],
        btc_entry=None,
        obs_syms=set(),
        compact_observe_only=False,
        active_symbols=None,
    )
    assert "[stale]" not in fresh_rec["eq_qmeta_sfx"]
    assert "[market_closed]" not in fresh_rec["eq_qmeta_sfx"]


def _intents_sensors() -> TelemetrySensorSnapshot:
    snap = _empty_sensors()
    snap.portfolio_summary = {
        "recent_ai_intents": [
            {
                "intent_id": "i1", "symbol": "BTCUSDC", "venue": "binance", "side": "BUY",
                "status": "FILLED", "venue_status": "FILLED", "fill_px": 60000.0,
                "qty": 0.01, "notional_usd": 600.0, "age_h": 1.0,
            },
            {
                "intent_id": "i2", "symbol": "HYPEUSDC", "venue": "hyperliquid", "side": "BUY",
                "status": "FILLED", "venue_status": "FILLED", "fill_px": 41.0,
                "qty": 10.0, "notional_usd": 410.0, "age_h": 2.0,
            },
        ],
    }
    return snap


def test_recent_ai_intents_warm_delta_elision_and_change_wake():
    sensors = _intents_sensors()
    cold = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=_T0, is_warm_resume=False, conversation_id="cid-intents"
    )
    assert cold.action_for("recent_ai_intents") == "SHOW_FULL"
    cold_txt = _render("crypto", compact=False, sensors=sensors, delta_plan=cold)
    assert "Recent Autonomous Intents" in cold_txt

    warm1 = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=_T0 + 360.0, is_warm_resume=True,
        prev_state=cold.next_state, conversation_id="cid-intents",
    )
    assert warm1.action_for("recent_ai_intents") == "OMIT"
    warm1_txt = _render("crypto", compact=True, sensors=sensors, delta_plan=warm1)
    assert "Recent Autonomous Intents" not in warm1_txt
    assert "Recent_Intents(1/3)" in warm1_txt

    # Age-only drift must not wake the block (age_h excluded from the fingerprint).
    sensors.portfolio_summary["recent_ai_intents"][0]["age_h"] = 1.6
    warm2 = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=_T0 + 720.0, is_warm_resume=True,
        prev_state=warm1.next_state, conversation_id="cid-intents",
    )
    assert warm2.action_for("recent_ai_intents") == "OMIT"
    assert "Recent_Intents(2/3)" in _render("crypto", compact=True, sensors=sensors, delta_plan=warm2)

    # Third unchanged warm turn hits the G1 cadence keyframe.
    warm3 = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=_T0 + 1080.0, is_warm_resume=True,
        prev_state=warm2.next_state, conversation_id="cid-intents",
    )
    assert warm3.action_for("recent_ai_intents") == "SHOW_REFRESH"
    assert "Recent Autonomous Intents" in _render("crypto", compact=True, sensors=sensors, delta_plan=warm3)

    # A genuine status change wakes the block immediately.
    sensors.portfolio_summary["recent_ai_intents"][1]["status"] = "PARTIALLY_FILLED"
    sensors.portfolio_summary["recent_ai_intents"][1]["venue_status"] = "PARTIALLY_FILLED"
    warm4 = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=_T0 + 1440.0, is_warm_resume=True,
        prev_state=warm3.next_state, conversation_id="cid-intents",
    )
    assert warm4.action_for("recent_ai_intents") == "SHOW_NEW"


def test_routine_geo_summary_truncation_respects_word_boundaries():
    sensors = _empty_sensors()
    sensors.geopolitical_threat = {"risk_score": 0.2, "summary": "word " * 60, "ts": _T0 - 60.0}
    txt = _render("crypto", compact=False, sensors=sensors)
    geo_line = next(l for l in txt.splitlines() if l.startswith("- Geopolitical Threat Shield:"))
    assert geo_line.endswith("word...")
    assert "wo..." not in geo_line

    sentence_summary = "First sentence ends here. " + ("filler " * 40)
    sensors.geopolitical_threat["summary"] = sentence_summary
    txt2 = _render("crypto", compact=False, sensors=sensors)
    geo_line2 = next(l for l in txt2.splitlines() if l.startswith("- Geopolitical Threat Shield:"))
    assert "summary=First sentence ends here." in geo_line2


def test_max_sell_below_gateway_min_annotation():
    dust_pos = {
        "venue": "t212", "symbol": "RGNT_US_EQ", "base": "RGNT", "quote": "USD",
        "free_base": 3.93, "value_usd": 4.28, "price": 1.09,
        "effective_max_buy_usd": 278.19, "effective_max_sell_usd": 0.0,
    }
    pv = evaluate_tradable_position_prompt_view(dust_pos, max_usd=2000.0, min_usd=10.0)
    assert pv["max_sell_below_min"] is True
    line = prompt_sections._format_tradable_position_line(pv, max_usd=2000.0, min_usd=10.0)
    assert "max_sell=$0.0(below gateway min; dust not AI-exitable)" in line

    flat_pos = {**dust_pos, "free_base": 0.0, "value_usd": 0.0}
    pv_flat = evaluate_tradable_position_prompt_view(flat_pos, max_usd=2000.0, min_usd=10.0)
    assert pv_flat["max_sell_below_min"] is False
    line_flat = prompt_sections._format_tradable_position_line(pv_flat, max_usd=2000.0, min_usd=10.0)
    assert "below gateway min" not in line_flat

    healthy_pos = {**dust_pos, "free_base": 5.0, "value_usd": 700.0, "effective_max_sell_usd": 700.0}
    pv_ok = evaluate_tradable_position_prompt_view(healthy_pos, max_usd=2000.0, min_usd=10.0)
    assert pv_ok["max_sell_below_min"] is False
