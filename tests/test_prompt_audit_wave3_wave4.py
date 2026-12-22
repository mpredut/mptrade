"""Regression tests for Prompt Audit Waves 3 & 4 (P2 behavioral/Delta-Gate/dedup/dust + P3 secondary prompts)."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
import time

import pytest

from intelligence.macro.calendar_ssot import resolve_macro_economic_calendar
from intelligence.macro.geopolitical_analyzer import GeopoliticalThreatAnalyzer
from intelligence.sentiment.evaluators.prompt_invariants_evaluator import (
    audit_rendered_prompt_text,
)
from intelligence.sentiment.guards.high_stake_guard import (
    HighStakeGuard,
    LLM_GUARD_JSON_SCHEMA_FOOTER,
    _HIGH_STAKE_DECISION_CACHE,
    _format_guard_snapshot_value,
)
from intelligence.sentiment.guards.post_stop_reentry_guard import (
    PostStopReentryGuard,
    clear_post_stop_reentry_cache,
)
from intelligence.sentiment.qwen_cli_runner import (
    QWEN_CLI_READONLY_MAX_TOOL_CALLS,
    QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT,
)
from intelligence.sentiment.sentiment_advisor import SentimentAdvisor
from orchestratorOS.supervisor.autonomous_ai_reconciler import (
    LogEventSummary,
    TelemetrySensorSnapshot,
    topic_spec,
)
from orchestratorOS.supervisor.crypto_executor_delta_gate import (
    evaluate_crypto_executor_delta_gate,
)
from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
from orchestratorOS.supervisor.prompt_sections import (
    _format_macro_and_news_section,
    _format_macro_calendar_line,
    _format_portfolio_section,
    _format_recent_order_line,
    _format_venue_cycle_line,
)


from tests.conftest import PEAK_MACRO_CALENDAR_TS, DummyLlmClient


def test_wave3_p2_1_prompt_reframing_tca_rubric_and_size_bounds():
    """Verify P2.1 anti-action-bias Section 5, actionable TCA rules, confidence rubric, and prompt size invariants."""
    sensors = SimpleNamespace(
        evaluated_at_ts=1796000000.0,
        prices_and_trends={"BTCUSDC": {"price": 60000.0}, "SPCX_US_EQ": {"price": 130.0}},
        microstructure={},
        portfolio_summary={},
    )
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)

    cr_cold = build_supervisor_prompt(
        sensors, logs, topic_spec("auto_cryptotrade_executor"), focus_symbols=["BTCUSDC"]
    )
    cr_warm = build_supervisor_prompt(
        sensors, logs, topic_spec("auto_cryptotrade_executor"), compact_rules=True, focus_symbols=["BTCUSDC"]
    )
    eq_cold = build_supervisor_prompt(
        sensors, logs, topic_spec("auto_sharetrade_executor"), focus_symbols=["SPCX_US_EQ"]
    )
    eq_warm = build_supervisor_prompt(
        sensors, logs, topic_spec("auto_sharetrade_executor"), compact_rules=True, focus_symbols=["SPCX_US_EQ"]
    )

    for txt in (cr_cold, eq_cold):
        assert "Trigger-only inspection (NOT a trade mandate)" in txt
        assert "default is HOLD unless 15m/1h flow + structure confirm" in txt
    assert "`conf` rubric: `0.85-0.87`=valid, `0.88-0.91`=regime+structure+flow, `>=0.92`=very sure [Pos52w<=20% loss SELL]" in eq_cold
    assert "`conf` rubric: `0.85-0.87`=valid, `0.88-0.91`=regime+structure+flow, `>=0.92`=very sure" in cr_cold

    # Actionable TCA rules per scope
    assert "knife-gate" not in cr_cold
    assert "the trend gate always refuses a BUY near spot while the short trend falls (a resting bid `>=1.15%` under spot is exempt)" in cr_cold
    assert "when `unf_miss1h>+30bp` & `FR<50%`, place `limit_price` <=15-25bp from spot" in eq_cold

    # Equities header must not mention crypto derivatives in structure/macro rule
    assert "IBIT" not in eq_cold.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    assert "CB_Premium" not in eq_cold.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    assert "BTC_DVOL" not in eq_cold.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    assert "ETH_Options" not in eq_cold.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    assert "Skew_25d" not in eq_cold.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]

    # Header size & WARM/COLD ratio invariants. The bare prompt carries one clock-driven line (the macro calendar),
    # so the clock is pinned to its longest rendering instead of the hour the suite happens to run.
    p_bare_cr = build_supervisor_prompt(
        SimpleNamespace(evaluated_at_ts=PEAK_MACRO_CALENDAR_TS), logs, topic_spec("auto_cryptotrade_executor")
    )
    assert 'us_market_holiday="Martin Luther King Jr. Day (US markets closed)"' in p_bare_cr
    assert len(p_bare_cr) < 9000
    assert len(p_bare_cr.split()) < 1150
    for cold_t, warm_t in ((cr_cold, cr_warm), (eq_cold, eq_warm)):
        fp = cold_t.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
        cp = warm_t.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
        assert len(cp) < len(fp) * 0.35


def test_macro_calendar_line_is_bounded_in_active_windows_and_lists_each_event_once():
    """The clock-driven calendar line must fit the cold-prompt word budget at any hour, release days included."""

    def line_at(year, month, day, hour_utc, minute):
        mc = resolve_macro_economic_calendar(
            now_ts=datetime(year, month, day, hour_utc, minute, tzinfo=timezone.utc).timestamp()
        )
        return mc, _format_macro_calendar_line(mc)

    # Quiet hour (13:05 EET): the next window leads, two transitions follow, one FOMC field.
    mc_quiet, ln_quiet = line_at(2026, 12, 7, 11, 5)
    assert len(mc_quiet["upcoming_windows"]) == 3
    assert "fomc_today" not in ln_quiet and 'next_fomc_date="2026-12-16"' in ln_quiet

    # Active routine window (15:35 EET): it takes the leading slot, so two transitions follow, not three.
    mc_active, ln_active = line_at(2026, 12, 7, 13, 35)
    assert "5m ago \u2014 ACTIVE SESSION WINDOW" in ln_active
    assert len(mc_active["upcoming_windows"]) == 2

    # FOMC day inside an active window: the confirmed release replaces the last routine transition, listed once.
    mc_fomc, ln_fomc = line_at(2026, 12, 16, 13, 35)
    assert len(mc_fomc["upcoming_windows"]) == 2
    assert mc_fomc["upcoming_windows"][-1] == "FOMC Rate Decision [HIGH] at 21:00 EET in 5h25m"
    assert ln_fomc.count("FOMC Rate Decision") == 1
    assert "fomc_today=True" in ln_fomc and "next_fomc_date" not in ln_fomc

    # Eve of a tier-1 release (15:35 EET): tomorrow's release is kept, a routine transition gives way.
    mc_eve, ln_eve = line_at(2026, 12, 22, 13, 35)
    assert mc_eve["upcoming_windows"][-1] == "US Core PCE Price Index [HIGH] at Wed 15:30 EET in 23h55m"
    assert len(mc_eve["upcoming_windows"]) == 2

    # After the release, its confirmed_macro_today entry is the only mention and stays.
    _mc_post, ln_post = line_at(2026, 12, 23, 15, 5)
    assert "confirmed_macro_today=['US Core PCE Price Index [HIGH] at 15:30 EET']" in ln_post

    # Longest rendering (pinned by the word-budget tests): a long holiday name in the session label and its note.
    ln_peak = _format_macro_calendar_line(resolve_macro_economic_calendar(now_ts=PEAK_MACRO_CALENDAR_TS))
    assert 'us_market_holiday="Martin Luther King Jr. Day (US markets closed)"' in ln_peak
    assert len(ln_peak.split()) <= 75
    for ln in (ln_quiet, ln_active, ln_fomc, ln_eve, ln_post):
        assert len(ln.split()) <= len(ln_peak.split())


def test_wave3_p2_1_delta_gate_xstock_and_illiquid_dust_throttling():
    """Verify Delta-Gate raises move threshold for SELL-only xStocks (2.5%) and unexitable illiquid dust (3.0%), unless an open order exists."""
    now_ts = 1796000000.0

    def _base_sensors(prices, open_orders=None):
        return SimpleNamespace(
            evaluated_at_ts=now_ts,
            prices_and_trends=prices,
            microstructure={
                "BTCUSDC": {"spread_bps": 1.0, "est_slip_2k_bps": 1.5, "ob_imbalance": 0.52},
                "SPCXxUSD": {"spread_bps": 15.0, "est_slip_2k_bps": 25.0, "ob_imbalance": 0.50},
                "RGNT_US_EQ": {"spread_bps": 90.0, "est_slip_2k_bps": 211.0, "ob_imbalance": 0.48},
            },
            portfolio_summary={
                "tradable_positions": [
                    {
                        "venue": "binance",
                        "symbol": "BTCUSDC",
                        "free_base": 0.05,
                        "price": 60000.0,
                        "value_usd": 3000.0,
                        "effective_max_sell_usd": 3000.0,
                    },
                    {
                        "venue": "kraken",
                        "symbol": "SPCXxUSD",
                        "free_base": 10.0,
                        "price": 130.0,
                        "value_usd": 1300.0,
                        "effective_max_sell_usd": 1300.0,
                    },
                    {
                        "venue": "t212",
                        "symbol": "RGNT_US_EQ",
                        "free_base": 3.93,
                        "price": 1.09,
                        "value_usd": 4.28,
                        "effective_max_buy_usd": 1500.0,
                        "effective_max_sell_usd": 0.0,
                        "max_sell_below_min": True,
                    },
                ],
                "open_limit_orders": open_orders or [],
                "recent_orders": {},
            },
            macro_context={},
        )

    base_sensors = _base_sensors({"BTCUSDC": {"price": 60000.0}, "SPCXxUSD": {"price": 130.0}, "RGNT_US_EQ": {"price": 1.09}})
    _, _, _, base_meta = evaluate_crypto_executor_delta_gate(
        base_sensors,
        None,
        now_ts=now_ts - 600.0,
        min_price_move_pct=1.0,
        max_idle_sec=3600.0,
    )
    prev_state = {"ts": now_ts - 600.0, "delta_gate_meta": base_meta}

    # 1. SPCXxUSD +1.5% move is skipped (< 2.5% xStock threshold)
    skip_xs_small, _, _, _ = evaluate_crypto_executor_delta_gate(
        _base_sensors({"BTCUSDC": {"price": 60050.0}, "SPCXxUSD": {"price": 131.95}, "RGNT_US_EQ": {"price": 1.09}}),
        prev_state,
        now_ts=now_ts,
        min_price_move_pct=1.0,
        max_idle_sec=3600.0,
    )
    assert skip_xs_small is True

    # 2. SPCXxUSD +2.8% move wakes (>= 2.5% xStock threshold)
    skip_xs_big, reason_xs_big, _, _ = evaluate_crypto_executor_delta_gate(
        _base_sensors({"BTCUSDC": {"price": 60050.0}, "SPCXxUSD": {"price": 133.64}, "RGNT_US_EQ": {"price": 1.09}}),
        prev_state,
        now_ts=now_ts,
        min_price_move_pct=1.0,
        max_idle_sec=3600.0,
    )
    assert skip_xs_big is False
    assert "SPCXxUSD" in reason_xs_big

    # 3. RGNT_US_EQ +2.2% move is skipped (< 3.0% illiquid dust threshold)
    skip_dust_small, _, _, _ = evaluate_crypto_executor_delta_gate(
        _base_sensors({"BTCUSDC": {"price": 60050.0}, "SPCXxUSD": {"price": 130.0}, "RGNT_US_EQ": {"price": 1.114}}),
        prev_state,
        now_ts=now_ts,
        min_price_move_pct=1.0,
        max_idle_sec=3600.0,
    )
    assert skip_dust_small is True

    # 4. RGNT_US_EQ +3.3% move wakes (>= 3.0% illiquid dust threshold)
    skip_dust_big, reason_dust_big, _, _ = evaluate_crypto_executor_delta_gate(
        _base_sensors({"BTCUSDC": {"price": 60050.0}, "SPCXxUSD": {"price": 130.0}, "RGNT_US_EQ": {"price": 1.126}}),
        prev_state,
        now_ts=now_ts,
        min_price_move_pct=1.0,
        max_idle_sec=3600.0,
    )
    assert skip_dust_big is False
    assert "RGNT_US_EQ" in reason_dust_big

    # 5. Active open order on SPCXxUSD restores normal 1.0% threshold
    oo_list = [{"venue": "kraken", "symbol": "SPCXxUSD", "order_id": "oid-1", "side": "SELL", "price": 135.0}]
    _, _, _, base_meta_oo = evaluate_crypto_executor_delta_gate(
        _base_sensors({"BTCUSDC": {"price": 60000.0}, "SPCXxUSD": {"price": 130.0}, "RGNT_US_EQ": {"price": 1.09}}, open_orders=oo_list),
        None,
        now_ts=now_ts - 600.0,
        min_price_move_pct=1.0,
        max_idle_sec=3600.0,
    )
    prev_with_order = {"ts": now_ts - 600.0, "delta_gate_meta": base_meta_oo}
    skip_xs_open, reason_xs_open, _, _ = evaluate_crypto_executor_delta_gate(
        _base_sensors(
            {"BTCUSDC": {"price": 60050.0}, "SPCXxUSD": {"price": 131.95}, "RGNT_US_EQ": {"price": 1.09}},
            open_orders=oo_list,
        ),
        prev_with_order,
        now_ts=now_ts,
        min_price_move_pct=1.0,
        max_idle_sec=3600.0,
    )
    assert skip_xs_open is False
    assert "SPCXxUSD" in reason_xs_open


def test_wave3_p2_3_section1_dedup_section2_scope_and_compact_dust_section3():
    """Verify Section 1 dedup (Last Action + venue_cycles), Section 2 equities macro isolation, and Section 3 compact dust rendering."""
    now_ts = 1796000000.0
    now_ms = int(now_ts) * 1000

    # 1. Direct helpers preserve full backwards-compatible output by default
    ro_full = _format_recent_order_line(
        "BTCUSDC",
        {
            "last_action_side": "BUY",
            "last_action_actor": "AI",
            "last_buy": {"price": 59000.0, "qty": 0.02, "actor": "AI", "ts_ms": now_ms - 3600_000},
            "last_sell": {"price": 61000.0, "qty": 0.01, "actor": "AI", "ts_ms": now_ms - 7200_000},
            "active_avg_buy_px": 59000.0,
            "lifo_realized_pnl_usd": 25.5,
            "buy_markout_bps": 12.0,
        },
        now_ms,
    )
    assert "avg_cost=59000.0" in ro_full
    assert "Sub-Cycle LIFO Realized PnL=+$25.50" in ro_full

    cyc_full = _format_venue_cycle_line(
        "t212",
        "SPCX_US_EQ",
        {
            "qty": 7.75,
            "cost_usd": 1085.0,
            "avg_cost_px": 140.0,
            "last_buy_price": 140.0,
            "last_sell_price": 148.0,
            "last_exit_kind": "REDUCE",
            "dca_buys": 1,
            "dd_pct": -7.14,
            "realized_pnl_usd": 15.25,
        },
    )
    assert "qty=7.75" in cyc_full and "avg_cost=140.0" in cyc_full

    # 2. Full Section 1 deduplicates avg_cost/lifo_pnl in Last Action and repeated anchors in venue_cycles
    ps_eq = {
        "venue_quote_cash": {"t212": {"venue": "t212", "asset": "USD", "free": 1500.0}},
        "tradable_positions": [
            {
                "venue": "t212",
                "symbol": "SPCX_US_EQ",
                "free_base": 7.75,
                "price": 130.0,
                "value_usd": 1007.50,
                "active_avg_buy_px": 140.0,
                "pnl_vs_avg_pct": -7.14,
                "lifo_realized_pnl_usd": 15.25,
                "effective_max_sell_usd": 1007.50,
                "effective_max_buy_usd": 1500.0,
            },
            {
                "venue": "t212",
                "symbol": "RGNT_US_EQ",
                "free_base": 3.93,
                "price": 1.09,
                "value_usd": 4.28,
                "active_avg_buy_px": 1.43,
                "pnl_vs_avg_pct": -23.78,
                "effective_max_sell_usd": 0.0,
                "max_sell_below_min": True,
                "effective_max_buy_usd": 1500.0,
            },
        ],
        "t212_cycles": {
            "SPCX_US_EQ": {
                "qty": 7.75,
                "cost_usd": 1085.0,
                "avg_cost_px": 140.0,
                "last_buy_price": 140.0,
                "last_sell_price": 148.0,
                "last_exit_kind": "REDUCE",
                "dca_buys": 1,
                "dd_pct": -7.14,
                "realized_pnl_usd": 15.25,
            }
        },
        "recent_orders": {
            "SPCX_US_EQ": {
                "last_action_side": "BUY",
                "last_action_actor": "AI",
                "last_buy": {"price": 140.0, "qty": 7.75, "actor": "AI", "ts_ms": now_ms - 3600_000},
                "last_sell": {"price": 148.0, "qty": 2.0, "actor": "AI", "ts_ms": now_ms - 7200_000},
                "active_avg_buy_px": 140.0,
                "lifo_realized_pnl_usd": 15.25,
                "buy_markout_bps": -18.0,
            }
        },
        "open_limit_orders": [],
    }
    sec1_txt = "\n".join(_format_portfolio_section(ps_eq, asset_scope="equities", now_ts=now_ts))
    assert "Trading212 Active Cycle Cost & Drawdown Anchors:" in sec1_txt
    cyc_lines = [ln for ln in sec1_txt.splitlines() if "cost=$1085.0" in ln]
    assert len(cyc_lines) == 1
    assert "dca_buys=1" in cyc_lines[0]
    assert "last_sell=148.0 (REDUCE)" in cyc_lines[0]
    assert "realized_pnl=+$15.25" in cyc_lines[0]
    assert "avg_cost=" not in cyc_lines[0]
    assert "qty=" not in cyc_lines[0]

    ro_lines = [ln for ln in sec1_txt.splitlines() if "SPCX_US_EQ Last Action=" in ln]
    assert len(ro_lines) == 1
    assert "avg_cost=" not in ro_lines[0]
    assert "Sub-Cycle LIFO Realized PnL=" not in ro_lines[0]
    assert "Post-Trade Markout(buy=-18bps)" in ro_lines[0]

    # 3. Section 2 equities hides BTC Skew_25d from Geopolitical live_macro_delta and crypto derivatives from macro line
    macro_bench = {
        "ts": now_ts - 60.0,
        "items": {
            "SPY": {"symbol": "SPY", "price": 580.0, "chg_24h_pct": -0.5},
            "QQQ": {"symbol": "QQQ", "price": 500.0, "chg_24h_pct": -0.7},
            "VIX": {"symbol": "VIX", "price": 22.0, "chg_24h_pct": 5.0, "unit": "index"},
            "IBIT": {"symbol": "IBIT", "price": 46.5, "chg_24h_pct": 1.2},
        },
        "coinbase_premium_bps": 8.0,
        "btc_dvol": 52.0,
        "btc_skew_25d_pct": 6.5,
        "btc_rv_pct": 44.0,
        "btc_vrp_pct": 8.0,
        "btc_pc_oi_ratio": 0.5,
    }
    sensors_geo = SimpleNamespace(
        evaluated_at_ts=now_ts,
        macro_benchmarks=macro_bench,
        geopolitical_threat={
            "ts": now_ts - 1800.0,
            "risk_score": 0.25,
            "threat_level": "NORMAL",
            "summary": "Markets calm and volatility subdued across options surface.",
        },
        breaking_news=[],
    )
    sec2_eq = "\n".join(_format_macro_and_news_section(sensors_geo, asset_scope="equities", now_ts=now_ts))
    sec2_cr = "\n".join(_format_macro_and_news_section(sensors_geo, asset_scope="crypto", now_ts=now_ts))
    assert "Skew_25d=" not in sec2_eq
    assert "IBIT=" not in sec2_eq
    assert "CB_Premium=" not in sec2_eq
    assert "BTC_DVOL=" not in sec2_eq
    assert "Skew_25d=+6.50%" in sec2_cr
    assert "IBIT=" in sec2_cr

    # 4. Section 3 compact dust/illiquid rendering for RGNT_US_EQ (stays active/tradable in Section 1!)
    sensors_dust = SimpleNamespace(
        evaluated_at_ts=now_ts,
        portfolio_summary=ps_eq,
        macro_benchmarks=macro_bench,
        prices_and_trends={
            "SPCX_US_EQ": {
                "price": 130.0,
                "chg_24h_pct": 1.5,
                "chg_7d_pct": -2.0,
                "low_24h": 127.0,
                "high_24h": 131.0,
                "poc_px": 129.0,
                "val_px": 128.0,
                "vah_px": 130.5,
            },
            "RGNT_US_EQ": {
                "price": 1.09,
                "chg_24h_pct": -1.8,
                "chg_7d_pct": -6.2,
                "low_24h": 1.05,
                "high_24h": 1.12,
                "poc_px": 1.08,
                "val_px": 1.06,
                "vah_px": 1.11,
            },
        },
        microstructure={
            "SPCX_US_EQ": {
                "spread_bps": 12.0,
                "est_slip_2k_bps": 18.0,
                "ob_imbalance": 0.55,
                "bid_depth_usd": 50000.0,
                "ask_depth_usd": 45000.0,
                "bid_wall_px": 129.5,
                "bid_wall_usd": 15000.0,
                "ask_wall_px": 130.5,
                "ask_wall_usd": 14000.0,
                "taker_buy_sell_ratio": 1.12,
                "taker_buy_vol_usd": 200000.0,
                "taker_sell_vol_usd": 178571.0,
            },
            "RGNT_US_EQ": {
                "spread_bps": 88.0,
                "est_slip_2k_bps": 211.0,
                "ob_imbalance": 0.45,
                "bid_depth_usd": 2000.0,
                "ask_depth_usd": 2500.0,
                "bid_wall_px": 1.07,
                "bid_wall_usd": 500.0,
                "ask_wall_px": 1.11,
                "ask_wall_usd": 600.0,
            },
        },
    )
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    eq_prompt = build_supervisor_prompt(sensors_dust, logs, topic_spec("auto_sharetrade_executor"))
    # Active in Section 1
    assert "[t212] RGNT_US_EQ: free_RGNT=3.93 ($4.28 USD)" in eq_prompt
    # Compact single line in Section 3 (no verbose Trend/Book/Flow)
    sec3_part = eq_prompt.split("### 3. TRADABLE US EQUITIES", 1)[1]
    assert "RGNT_US_EQ [dust/illiquid]: Price=$1.09" in sec3_part
    assert "spread=88bps, slip_2k=211bps (dust not AI-exitable)" in sec3_part
    assert "RGNT_US_EQ: Price=" not in sec3_part
    assert audit_rendered_prompt_text(eq_prompt) == []

    # When RGNT_US_EQ is a priority trigger symbol, it expands to full telemetry
    eq_prompt_focus = build_supervisor_prompt(
        sensors_dust, logs, topic_spec("auto_sharetrade_executor"), focus_symbols=["RGNT_US_EQ"]
    )
    sec3_focus = eq_prompt_focus.split("### 3. TRADABLE US EQUITIES", 1)[1]
    assert "RGNT_US_EQ [dust/illiquid]:" not in sec3_focus
    assert "RGNT_US_EQ: Price=$1.09" in sec3_focus
    assert audit_rendered_prompt_text(eq_prompt_focus) == []


def test_wave4_p3_five_secondary_ai_prompts(tmp_path):
    """Verify P3 upgrades across Geopolitical, SentimentAdvisor, HighStakeGuard, PostStopReentryGuard, and SRE prompts."""
    _HIGH_STAKE_DECISION_CACHE.clear()
    clear_post_stop_reentry_cache()
    now_ts = time.time()

    # 1. GeopoliticalThreatAnalyzer: emerging_crisis_terms + <=220 chars + risk_score anchors
    geo_client = DummyLlmClient({
        "threat_level": "ELEVATED",
        "risk_score": 0.52,
        "summary": "Escalating Red Sea shipping strikes lifted Brent while ES=F dipped modestly.",
        "recommended_brake": "DOWNSCALE_50",
        "emerging_crisis_terms": ["red sea blockade"],
    })
    geo = GeopoliticalThreatAnalyzer(
        llm_client=geo_client,
        state_file=str(tmp_path / "geo.json"),
    )
    headlines = [
        SimpleNamespace(
            title="Red Sea missile strike hits tanker",
            source="Reuters",
            published_ts=now_ts - 300.0,
            severity="HIGH",
            is_high_severity=True,
            matched_keywords=("missile", "strike"),
        )
    ]
    geo.assess(SimpleNamespace(headlines=headlines), force_refresh=True, now_ts=now_ts, allow_llm=True)
    assert '"emerging_crisis_terms"' in geo_client.last_prompt
    assert "<=220 chars" in geo_client.last_prompt
    assert "NORMAL 0.0-0.35, ELEVATED 0.36-0.69, CRITICAL_SHOCK 0.70-1.0" in geo_client.last_prompt

    # 2. SentimentAdvisor: hysteresis rule against intraday chop
    sa_client = DummyLlmClient({
        "market_bias": "NEUTRAL",
        "risk_level": "MODERATE",
        "confidence": 0.80,
        "summary": "BTC flat near $60k with balanced flow.",
        "key_risks": ["Macro event risk"],
        "recommended_action": "HOLD",
    })
    advisor = SentimentAdvisor(llm_client=sa_client, cache_file=str(tmp_path / "sent.json"))
    advisor.review(
        fear_greed=SimpleNamespace(value=50, classification="Neutral"),
        breadth=SimpleNamespace(advance_ratio=0.50, mean_change_pct=0.1, regime="NEUTRAL"),
        force_refresh=True,
        now_ts=now_ts,
        allow_llm=True,
    )
    assert "HYSTERESIS & SIGNAL STABILITY" in sa_client.last_prompt
    assert "[TOPIC MEMORY]" in sa_client.last_prompt
    assert "confirmed 1h-4h" in sa_client.last_prompt

    # 3. HighStakeGuard: schema footer, clean dict formatting, equities scope isolation, stale rule
    assert "1.0 for APPROVED, 0.1-0.9 for DOWNSCALE, 0.0 for REJECTED" in LLM_GUARD_JSON_SCHEMA_FOOTER
    fmt_nested = _format_guard_snapshot_value({"spread_bps": 12.5, "walls": {"bid": 100.0}})
    assert "'" not in fmt_nested and "{" not in fmt_nested
    assert "spread_bps=12.5" in fmt_nested and "walls(bid=100.0)" in fmt_nested

    hsg_client = DummyLlmClient({"decision": "APPROVED", "suggested_scale": 1.0, "reason": "Strong RTH flow"})
    hsg = HighStakeGuard(llm_client=hsg_client, min_notional_usd=500.0, notify_enabled=False)
    hsg.check(
        "NVDA_US_EQ",
        "BUY",
        price=140.0,
        qty=10.0,
        telemetry={"Book Snapshot": {"spread_bps": 4.2, "rvol_1h": 1.6}},
        now=now_ts,
    )
    p_eq_buy = hsg_client.last_prompt
    assert "CORE RISK POLICIES & PRIORITY RULES (US CASH EQUITIES):" in p_eq_buy
    assert "RTH INTRADAY FLOW & VOLUME PARTICIPATION" in p_eq_buy
    assert "STALE TELEMETRY POLICY" in p_eq_buy
    assert "Book Snapshot: spread_bps=4.2, rvol_1h=1.6" in p_eq_buy
    assert "Whale Taker Flow" not in p_eq_buy
    assert "CB_Premium" not in p_eq_buy
    assert "BTC_DVOL" not in p_eq_buy
    assert "do NOT veto a crypto BUY" not in p_eq_buy

    p_eq_sell = hsg._build_high_stake_prompt("SELL", 1200.0, "- RTH Flow: strong", symbol="NVDA_US_EQ", ccy_sym="$", ccy_code="USD")
    assert "CORE RISK POLICIES & PRIORITY RULES (US CASH EQUITIES):" in p_eq_sell
    assert "STALE TELEMETRY POLICY" in p_eq_sell
    assert "CB_Premium" not in p_eq_sell

    p_cr_buy = hsg._build_high_stake_prompt("BUY", 1200.0, "- Whale Taker Flow: 1.2", symbol="BTCUSDC", ccy_sym="$", ccy_code="USDC")
    assert "WHALE TAKER FLOW SUPREMACY" in p_cr_buy
    assert "STALE TELEMETRY POLICY" in p_cr_buy

    # 4. PostStopReentryGuard: currency resolution + equities persona/policies + stale rule
    psg_client = DummyLlmClient({"decision": "APPROVED", "suggested_scale": 1.0, "reason": "Confirmed reclaim"})
    psg = PostStopReentryGuard(llm_client=psg_client, notify_enabled=False)
    psg.check(
        symbol="SPCX_US_EQ",
        current_price=132.0,
        last_sell_price=130.0,
        trough=126.0,
        bounce_pct=0.0476,
        qty=5.0,
        telemetry={"RTH Flow": "taker_ratio=1.18"},
        now=now_ts,
    )
    p_psg_eq = psg_client.last_prompt
    assert "principal quantitative equities and multi-asset risk officer" in p_psg_eq
    assert "Estimated Notional Value: 660.00 USD" in p_psg_eq
    assert "660.00 EUR" not in p_psg_eq
    assert "CB_Premium" not in p_psg_eq
    assert "STALE TELEMETRY POLICY" in p_psg_eq

    clear_post_stop_reentry_cache()
    psg.check(
        symbol="BTCEUR",
        current_price=55000.0,
        last_sell_price=54000.0,
        trough=52500.0,
        bounce_pct=0.0476,
        qty=0.02,
        telemetry={"Whale Taker Flow": "1.22"},
        now=now_ts + 10.0,
    )
    assert "Previous Stop-Loss Exit Price: €54000.0000" in psg_client.last_prompt
    assert "Estimated Notional Value: 1,100.00 EUR" in psg_client.last_prompt
    assert "STALE TELEMETRY POLICY" in psg_client.last_prompt

    # 5. auto_technical_repair Task 3 & QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT
    sre_prompt = build_supervisor_prompt(
        TelemetrySensorSnapshot(),
        LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0),
        topic_spec("auto_technical_repair"),
    )
    assert "Every `search_block` MUST match verbatim and uniquely (exactly 1 occurrence" in sre_prompt
    assert "3-5 surrounding context lines" in sre_prompt
    assert f"at most {QWEN_CLI_READONLY_MAX_TOOL_CALLS} read-only tool calls" in QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT
    assert "Romanian Markdown SRE report" in QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT


def test_buy_gate_lines_reach_the_crypto_prompt_from_the_gateway_reader():
    """The prompt shows, per crypto symbol, the resting BUY price the profit and short-trend gates pass now."""
    from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway

    class _Inst:
        def __init__(self, symbol, venue, spot, line):
            self.symbol, self.provider_name, self._spot, self._line = symbol, venue, spot, line

        def entry_gate_pass_price(self, side, price, gate_reason, *, spot_price=None, qty=None):
            assert (side, gate_reason) == ("BUY", "trend_deferred") and price == spot_price == self._spot
            assert abs(qty - 700.0 / self._spot) < 1e-9  # The line of the order size the prompt names.
            if self._line is None:
                raise RuntimeError("history unavailable")
            return self._line

        def floor_price_to_tick(self, price):
            return round(price - 0.005, 2)

    insts = {
        "btc": _Inst("BTCUSDC", "binance", 47000.0, 41755.279),
        "tao": _Inst("TAOUSDC", "binance", 155.2, None),  # unreadable line: left out, never guessed
        "spcx": _Inst("SPCXxUSD", "kraken", 130.0, 128.0),  # tokenized equity: outside the two-lane scope
    }
    gw = AutonomousIntentGateway.__new__(AutonomousIntentGateway)
    gw.guard_override_min_confidence = 0.92
    gw.buy_line_notional_usd = 700.0
    gw.load_tradable_instruments = lambda **kw: insts if kw == {"asset_scope": "crypto"} else {}
    gw._get_live_price = lambda inst: inst._spot
    assert gw.resolve_buy_pass_prices() == {"BTCUSDC": 41755.27}

    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    base = dict(evaluated_at_ts=1796000000.0, prices_and_trends={"BTCUSDC": {"price": 47000.0}}, microstructure={}, portfolio_summary={})
    with_lines = build_supervisor_prompt(
        SimpleNamespace(buy_pass_px={"BTCUSDC": 41755.27, "ARBUSDC": 0.094}, buy_pass_notional_usd=700.0, **base),
        logs, topic_spec("auto_cryptotrade_executor"),
    )
    assert (
        "- BUY gate lines (a resting bid of up to $700 at or under `buy_pass_px` passes the profit and short-trend "
        "gates now; a larger one may need a lower price, named in its refusal): "
        "ARBUSDC buy_pass_px=0.094, BTCUSDC buy_pass_px=41755.27"
    ) in with_lines
    without = build_supervisor_prompt(SimpleNamespace(**base), logs, topic_spec("auto_cryptotrade_executor"))
    assert "BUY gate lines" not in without


def test_sell_lots_reach_the_crypto_prompt_from_the_gate_lot_book():
    """A position line shows the lots the profit gate judges a SELL by, not a lot view of the prompt's own."""
    from orchestratorOS.supervisor.prompt_sections import _format_tradable_position_line
    from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway

    class _Inst:
        enabled = True

        def __init__(self, symbol, base, lots):
            self.symbol, self.base, self.quote, self.provider_name, self._lots = symbol, base, "USDC", "binance", lots

        def open_lots(self, side):
            assert side == "SELL"
            if self._lots is None:
                raise RuntimeError("history unavailable")
            return self._lots

    tao_lots = [[0.6344, 147.3, "tradeall", {}], [2.3656, 153.9, "manual", {}]]
    arb_lots = [[q, px, "tradeall", {}] for q, px in ((500.0, 0.09), (700.0, 0.095), (900.0, 0.098), (100.0, 0.099), (50.0, 0.1), (60.0, 0.1041))]
    insts = {
        "tao": _Inst("TAOUSDC", "TAO", tao_lots),
        "arb": _Inst("ARBUSDC", "ARB", arb_lots),
        "btc": _Inst("BTCUSDC", "BTC", None),  # unreadable book: the row keeps the lot view it had
        "hype": _Inst("HYPEUSDC", "HYPE", []),  # empty book (nothing held): no empty list on the line
    }
    gw = AutonomousIntentGateway.__new__(AutonomousIntentGateway)
    gw.guard_override_min_confidence = 0.92
    gw.workspace_dir = "."
    gw.hold_bias_symbols = frozenset()
    gw.load_tradable_instruments = lambda **kw: insts if kw == {"asset_scope": "crypto"} else {}
    lifo = [{"lot_id": "L1", "qty": 2.0, "entry_px": 160.0}, {"lot_id": "L2", "qty": 1.0, "entry_px": 148.8}]
    rows = [
        {"venue": "binance", "symbol": "TAOUSDC", "base": "TAO", "quote": "USDC", "free_base": 3.0, "value_usd": 465.45,
         "price": 155.15, "active_avg_buy_px": 152.5, "open_lots": lifo},
        {"venue": "binance", "symbol": "ARBUSDC", "base": "ARB", "quote": "USDC", "free_base": 2310.0, "value_usd": 233.77,
         "price": 0.1012, "active_avg_buy_px": 0.0955},
        {"venue": "binance", "symbol": "BTCUSDC", "base": "BTC", "quote": "USDC", "free_base": 0.01, "value_usd": 470.0,
         "price": 47000.0, "active_avg_buy_px": 46000.0},
        {"venue": "t212", "symbol": "NVDA_US_EQ", "free_base": 1.0, "price": 180.0},  # no instrument of this scope
        {"venue": "binance", "symbol": "HYPEUSDC", "base": "HYPE", "quote": "USDC", "free_base": 0.0, "price": 62.0},
    ]
    summary = {"tradable_positions": rows}
    with patch("orchestratorTrade.autonomous_intent_gateway.get_margin_cfg", return_value=1.15), patch(
        "orchestratorTrade.autonomous_intent_gateway.sell_margin_cfg", return_value=1.15
    ), patch("orchestratorTrade.autonomous_intent_gateway.get_profit_guard_mode_cfg", return_value="lots"):
        gw.attach_sell_lots(summary, asset_scope="crypto")
        gw.attach_sell_lots(None)  # no snapshot: nothing to annotate
    # TAO at 155.15: the 147.3 lot is 1.15% in profit, the 153.9 one sells from 153.9 * 1.0115, rounded up
    assert rows[0]["sell_lots"] == {
        "lots": [[0.6344, 147.3], [2.3656, 153.9]], "sellable_usd": 98.43, "next_pass_px": 155.67, "hold_bias": False,
    }
    # ARB at 0.1012: every lot but the dearest is in profit (0.1 * 1.0115 = 0.10115)
    assert rows[1]["sell_lots"]["sellable_usd"] == pytest.approx(2250.0 * 0.1012, abs=0.01)
    assert rows[1]["sell_lots"]["next_pass_px"] == 0.105298  # 0.1041 * 1.0115 = 0.10529715, rounded up
    assert not any("sell_lots" in row for row in rows[2:])

    tao_line = _format_tradable_position_line(rows[0])
    assert "sell_lots=[0.6344@147.3, 2.3656@153.9], sellable_usd=$98.43, next_pass_px=155.67" in tao_line
    assert not any(name in tao_line for name in ("open_lifo_lots", "profitable_lifo_usd", "older_core_qty", "lifo_avg"))
    arb_line = _format_tradable_position_line(rows[1])
    assert "sell_lots=[500@0.09, 700@0.095, 900@0.098, 100@0.099, +2 to 0.1041], sellable_usd=$227.70, next_pass_px=0.105298" in arb_line
    # Every lot in profit: nothing is held back, so no amount and no next price
    rows[0]["price"] = 160.0
    with patch("orchestratorTrade.autonomous_intent_gateway.get_margin_cfg", return_value=1.15), patch(
        "orchestratorTrade.autonomous_intent_gateway.sell_margin_cfg", return_value=1.15
    ), patch("orchestratorTrade.autonomous_intent_gateway.get_profit_guard_mode_cfg", return_value="lots"):
        gw.attach_sell_lots(summary, asset_scope="crypto")
    assert rows[0]["sell_lots"]["next_pass_px"] is None
    all_line = _format_tradable_position_line(rows[0])
    assert "sell_lots=[0.6344@147.3, 2.3656@153.9], " in all_line and "sellable_usd" not in all_line and "next_pass_px" not in all_line
    # Without the gate's book the line keeps the LIFO lot view
    assert "open_lifo_lots=[2@160.0" in _format_tradable_position_line({**rows[0], "sell_lots": None})

    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    base = dict(evaluated_at_ts=1796000000.0, prices_and_trends={"TAOUSDC": {"price": 160.0}}, microstructure={})
    legend = (
        "- SELL lots (`sell_lots` on a position are the buys a SELL of it may close, cheapest first: the book the "
        "profit gate judges by. Where `sellable_usd` is shown only that much is in profit now and the next lot "
        "sells from `next_pass_px`; a larger SELL is cut to it, your own stopped lots aside)."
    )
    with_lots = build_supervisor_prompt(SimpleNamespace(portfolio_summary=summary, **base), logs, topic_spec("auto_cryptotrade_executor"))
    assert legend in with_lots and "sell_lots=[0.6344@147.3, 2.3656@153.9]" in with_lots
    bare = build_supervisor_prompt(
        SimpleNamespace(portfolio_summary={"tradable_positions": [rows[3]]}, **base), logs, topic_spec("auto_cryptotrade_executor")
    )
    assert legend not in bare


def test_sell_lots_of_a_hold_bias_symbol_show_what_the_hold_bias_lets_through():
    """On a hold-bias symbol the line never calls sellable a lot whose by=AI sale the gateway then refuses."""
    from orchestratorOS.supervisor.prompt_sections import _format_tradable_position_line
    from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway

    class _Inst:
        def __init__(self, lots):
            self._lots = lots

        def open_lots(self, side):
            assert side == "SELL"
            return self._lots

    insts = {
        # A venue's average fill price comes with float noise; the line shows it rounded.
        "HYPEUSDC": _Inst([[7.0, 59.116, "assetguardian", {}], [3.0, 61.370000000000005, "manual", {}]]),
        "SPCX_US_EQ": _Inst([[1.0, 130.0, "manual", {}], [0.64, 156.47, "manual", {}]]),
    }
    ranges = {"HYPEUSDC": {"adr_7d_pct": 9.0, "high_2d": 64.0}, "SPCX_US_EQ": {"adr_7d_pct": 4.67, "high_2d": 149.0}}
    gw = AutonomousIntentGateway.__new__(AutonomousIntentGateway)
    gw.guard_override_min_confidence = 0.92
    gw.workspace_dir = "."
    gw.hold_bias_symbols, gw.hold_bias_firm_symbols = frozenset({"HYPEUSDC", "SPCXUSEQ"}), frozenset()
    gw.hold_bias_profit_adr_mult, gw.hold_bias_fall_adr_mult = 0.75, 1.0
    gw.load_tradable_instruments = lambda **kw: insts
    gw.resolve_instrument = lambda symbol, venue, insts_map: insts_map[symbol]
    gw._load_long_horizon_record = lambda symbol: ranges.get(symbol)
    gw._resolve_tokenized_equity_cost_basis = lambda venue, symbol, now_ts=None: 139.549  # the share's cost basis
    hype = {"venue": "binance", "symbol": "HYPEUSDC", "base": "HYPE", "quote": "USDC", "free_base": 10.0, "price": 60.9}
    spcx = {"venue": "t212", "symbol": "SPCX_US_EQ", "free_base": 1.64, "price": 142.85}
    summary = {"tradable_positions": [hype, spcx]}

    sellers_floor = {}  # symbol -> the gate's SELL margin where the sellers' floor raises it over the venue's 1.15%

    def _attach(hype_px, spcx_px):
        hype["price"], spcx["price"] = hype_px, spcx_px
        with patch("orchestratorTrade.autonomous_intent_gateway.get_margin_cfg", return_value=1.15), patch(
            "orchestratorTrade.autonomous_intent_gateway.sell_margin_cfg",
            side_effect=lambda venue, symbol, price, long_horizon_rec=None: sellers_floor.get(symbol, 1.15),
        ), patch("orchestratorTrade.autonomous_intent_gateway.get_profit_guard_mode_cfg", return_value="lots"):
            gw.attach_sell_lots(summary)
        return hype["sell_lots"], spcx["sell_lots"]

    # HYPE at 60.9: the 59.116 lot is 3% in profit, over the 1.15% margin, yet under the floor of 0.75 x 9% = 6.75%
    # over the lot a sale of it answers to; nothing is sellable and the sale passes from 59.116 * 1.0675, rounded up.
    # The share at 142.85 is 2.4% over its cost basis of 139.549, under 0.75 x 4.67% = 3.5%: it passes from 144.437.
    hype_lots, spcx_lots = _attach(60.9, 142.85)
    assert hype_lots == {"lots": [[7.0, 59.116], [3.0, 61.37]], "sellable_usd": 0.0, "next_pass_px": 63.1064, "hold_bias": True}
    assert "sell_lots=[7@59.116, 3@61.37], sellable_usd=$0.00, next_pass_px=63.1064 (hold_bias floor)" in _format_tradable_position_line(hype)
    assert (spcx_lots["sellable_usd"], spcx_lots["next_pass_px"], spcx_lots["hold_bias"]) == (0.0, 144.437, True)
    assert "next_pass_px=144.437 (hold_bias floor)" in _format_tradable_position_line(spcx)
    # The gateway refuses a by=AI SELL at those prices with the same line.
    assert "passes at >=63.1064)" in gw._hold_bias_verdict("HYPEUSDC", "binance", 60.9, 59.116, ranges["HYPEUSDC"])[1]

    # HYPE at 63.2 clears the floor of the cheap lot; the dearer one sells from 61.37 * 1.0675.
    # The share at 139.0 is under its cost basis, a loss exit the hold bias leaves alone: the lot rule alone decides.
    hype_lots, spcx_lots = _attach(63.2, 139.0)
    assert (hype_lots["sellable_usd"], hype_lots["next_pass_px"], hype_lots["hold_bias"]) == (442.4, 65.5125, True)
    assert (spcx_lots["sellable_usd"], spcx_lots["next_pass_px"], spcx_lots["hold_bias"]) == (139.0, 158.27, False)
    assert "next_pass_px=158.27" in _format_tradable_position_line(spcx) and "hold_bias" not in _format_tradable_position_line(spcx)

    # An explosive fall (more than one daily range under the two-day high) lifts the floor: the margin decides again.
    ranges["HYPEUSDC"]["high_2d"] = 70.0
    hype_lots, _ = _attach(60.9, 142.85)
    assert (hype_lots["sellable_usd"], hype_lots["next_pass_px"], hype_lots["hold_bias"]) == (426.3, 62.0758, False)
    # An unknown daily range holds nothing back either, as in the gateway.
    hype_range = ranges.pop("HYPEUSDC")
    assert _attach(60.9, 142.85)[0] == hype_lots
    # On a firm symbol neither lifts it: the fall keeps the floor, and without a range no price sells it.
    gw.hold_bias_firm_symbols = frozenset({"HYPEUSDC"})
    firm_lots = _attach(60.9, 142.85)[0]
    assert (firm_lots["sellable_usd"], firm_lots["next_pass_px"]) == (0.0, None)
    assert "sell_lots=[7@59.116, 3@61.37], sellable_usd=$0.00" in _format_tradable_position_line(hype)
    ranges["HYPEUSDC"] = hype_range
    firm_lots = _attach(60.9, 142.85)[0]
    assert (firm_lots["sellable_usd"], firm_lots["next_pass_px"], firm_lots["hold_bias"]) == (0.0, 63.1064, True)
    gw.hold_bias_firm_symbols = frozenset()

    # The sellers' floor of the profit gate itself (order_guard.sell_margin_cfg, 2.7% here) is on the row too: the
    # share at 147 clears the by=AI floor over its cost basis, the 130 lot sells, the dearer one from 156.47 * 1.027.
    sellers_floor["SPCX_US_EQ"] = 2.7
    _, spcx_lots = _attach(60.9, 147.0)
    assert (spcx_lots["sellable_usd"], spcx_lots["next_pass_px"], spcx_lots["hold_bias"]) == (147.0, 160.695, True)
    assert "next_pass_px=160.695 (hold_bias floor)" in _format_tradable_position_line(spcx)
