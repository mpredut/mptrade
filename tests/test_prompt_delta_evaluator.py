"""Unit and integration tests for Warm-Turn Multi-Group Delta & Keyframe prompt elision."""
from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Dict, List
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
from intelligence.sentiment.evaluators.prompt_delta_evaluator import (
    PROMPT_DELTA_GROUP_CADENCES,
    evaluate_prompt_delta_plan,
)
from intelligence.sentiment.llm_client import LlmClient
from orchestratorOS.agy.topics import get_topic_thread_state
from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler
from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
from intelligence.sentiment.evaluators.prompt_invariants_evaluator import audit_rendered_prompt_text


def _make_rich_sensors(ts: float, *, anchor_ts: float | None = None) -> TelemetrySensorSnapshot:
    """Build a realistic crypto trading telemetry snapshot covering G0, G1, G2, and G3 blocks."""
    base_ts = anchor_ts if anchor_ts is not None else ts
    snap = TelemetrySensorSnapshot()
    snap.evaluated_at_ts = ts
    snap.source_ages_sec = {"prices": 3.0, "orderbook": 8.0, "macro": 45.0}
    snap.fear_greed = {
        "value": 24,
        "classification": "Extreme Fear",
        "trend_7d_change": -6,
        "historical_values": [24, 26, 28, 30, 31, 29, 30],
        "ts": base_ts - 300.0,
    }
    snap.onchain_flow = {
        "ts": base_ts - 300.0,
        "exchange_flow_zscore": 1.14,
        "exchange_flow_state": "ELEVATED",
        "whale_state": "CLEAR",
        "filters": {
            "exchange_flow": {"metrics": {"netflow_trailing_btc": 19827.44, "trailing_days": 3, "latest_daily_date": "2026-11-25"}},
            "onchain_context": {"metrics": {"mvrv": 1.1158}},
        },
    }
    snap.market_breadth = {
        "advance_ratio": 0.4138,
        "median_change_pct": -0.8,
        "mean_change_pct": -0.6,
        "dispersion_std": 2.1,
        "advancing": 12,
        "total_symbols": 29,
        "ts": ts - 60.0,
    }
    snap.sentiment_advisor = {
        "confidence": 0.72,
        "summary": "BTC consolidating near $60.8k POC after ETF outflow stabilization.",
        "live_flow_divergence": "(taker_ratio=1.04, cvd_15m=-$1.2M vs 20.0m-old summary)",
        "ts": base_ts - 1200.0,
    }
    snap.geopolitical_threat = {
        "risk_score": 0.25,
        "summary": "Calm macro backdrop with no acute escalation events.",
        "ts": base_ts - 1800.0,
    }
    snap.macro_calendar = {
        "session_label": "EU/US_OVERLAP",
        "next_high_impact_event": "US Core PCE (2026-11-27 13:30 UTC)",
        "next_event_is_high_impact": True,
        "pre_event_risk_window": False,
        "fomc_today": False,
        "next_fomc_date": "2026-12-16",
    }
    snap.macro_and_sentiment = {
        "etf_flows": {
            "summary_line": "BTC +$125M, ETH +$32M (5d net +$410M)",
            "ts": base_ts - 3600.0,
        },
        "macro_benchmarks": {
            "summary_line": "SPY -0.15%, QQQ -0.22%, VIX 17.4, DXY 104.2",
            "ts": ts - 120.0,
        },
    }
    snap.breaking_news = [
        {"title": "Bitcoin ETF inflows steady ahead of US holiday session", "ts": base_ts - 600.0},
        {"title": "Fed officials reiterate data-dependent path on rates", "ts": base_ts - 1200.0},
        {"title": "Ethereum staking queue remains balanced across validators", "ts": base_ts - 1800.0},
    ]
    snap.prices_and_trends = {
        "BTCUSDC": {
            "price": 60500.0,
            "chg_24h_pct": -0.5,
            "low_24h": 59500.0,
            "high_24h": 61500.0,
            "poc_px": 60200.0,
            "val_px": 59800.0,
            "vah_px": 61100.0,
        },
        "HYPEUSDC": {
            "price": 41.2,
            "chg_24h_pct": 1.8,
            "low_24h": 39.8,
            "high_24h": 42.1,
        },
    }
    snap.microstructure = {
        "BTCUSDC": {
            "venue": "binance",
            "ob_imbalance": 0.542,
            "bid_depth_usd": 450000.0,
            "ask_depth_usd": 380000.0,
            "bid_wall_px": 60350.0,
            "bid_wall_usd": 220000.0,
            "ask_wall_px": 60700.0,
            "ask_wall_usd": 210000.0,
            "spread_bps": 0.4,
            "best_bid": 60499.0,
            "best_ask": 60501.0,
            "ob_mid_price": 60500.0,
            "whale_long_pct": 0.61,
            "taker_buy_sell_ratio": 1.04,
            "taker_buy_vol_usd": 1200000.0,
            "taker_sell_vol_usd": 1150000.0,
            "cvd_15m_usd": 50000.0,
            "oi_usd": 1500000000.0,
            "oi_1h_chg_pct": 0.4,
            "_ob_raw_ts": ts - 4.0,
            "_deriv_ts": ts - 20.0,
            "_whale_ts": ts - 25.0,
        },
    }
    snap.portfolio_summary = {
        "portfolio_risk_engine": {
            "unified_nav_usd": 10000.0,
            "invested_exposure_usd": 6000.0,
            "global_free_cash_usd": 4000.0,
            "global_free_cash_pct": 40.0,
            "venue_nav_breakdown_usd": {"binance": 7340.0, "hyperliquid": 2660.0},
            "portfolio_btc_beta": 0.92,
            "avg_corr_vs_btc_24h": 0.85,
            "intraday_var_95_usd": 180.0,
            "intraday_var_95_pct": 1.8,
        },
        "venue_quote_cash": {
            "binance": {"venue": "binance", "asset": "USDC", "free": 2500.0},
            "hyperliquid": {"venue": "hyperliquid", "asset": "USDC", "free": 1500.0},
        },
        "tradable_positions": [
            {
                "venue": "binance",
                "symbol": "BTCUSDC",
                "base": "BTC",
                "quote": "USDC",
                "free_base": 0.08,
                "value_usd": 4840.0,
                "free_quote": 2500.0,
                "price": 60500.0,
                "maker_fee_bps": 0.0,
                "taker_fee_bps": 7.5,
                "fee_tier": "VIP0",
                "min_notional_usd": 10.0,
            },
            {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "base": "HYPE",
                "quote": "USDC",
                "free_base": 28.0,
                "value_usd": 1153.6,
                "free_quote": 1500.0,
                "price": 41.2,
                "maker_fee_bps": 1.5,
                "taker_fee_bps": 4.5,
                "fee_tier": "T0",
                "min_notional_usd": 10.0,
            },
        ],
        "ai_decision_scorecard": {
            "window_trades": 5,
            "lookback_hours": 48.0,
            "count": 3,
            "total_outcomes": 3,
            "wins": 2,
            "losses": 1,
            "win_rate_pct": 66.7,
            "net_usd": 14.5,
            "avg_net_pct": 0.65,
            "by_side": {"BUY->SELL": {"wins": 2, "losses": 1}},
        },
        "ai_calibration_feedback": {
            "lookback_days": 7.0,
            "planned_filled": 4,
            "resolved_hit_rate_pct": 66.7,
            "by_side": {
                "BUY": {"TARGET_HIT": 2, "INVALIDATED": 1, "CLOSED_EARLY": 0, "ACTIVE": 1},
            },
        },
        "kraken_xstocks": {
            "pair_lbl": "SPCXxUSD",
            "t212_sibling": "SPCX_US_EQ",
            "ipo_lbl": "",
            "payload": {
                "SPCXxUSD": {"qty": 10.0, "avg_cost_px": 15.0, "price": 16.5, "pnl_pct": 10.0},
            },
        },
        "cross_market_context": {
            "equity_bellwethers": {
                "NVDA_US_EQ": {"price": 142.5, "quote_source": "yahoo", "market_state": "REGULAR"},
                "SPCX_US_EQ": {"price": 16.5, "quote_source": "t212", "market_state": "REGULAR"},
            },
        },
        "hyperliquid_readonly": {
            "engine": "hyperliquid_spot",
            "paper": False,
            "qty": 28.0,
            "cash_usd": 1500.0,
        },
        "recent_orders": {
            "BTCUSDC": {
                "last_action_side": "BUY",
                "last_action_actor": "ai",
                "last_buy": {"price": 59900.0, "qty": 0.02, "ts_ms": round((base_ts - 7200.0) * 1000.0)},
                "last_sell": {"price": 61200.0, "qty": 0.01, "ts_ms": round((base_ts - 18000.0) * 1000.0)},
                "open_lots": [{"qty": 0.02, "price": 59900.0}],
                "lifo_realized_pnl_usd": 12.5,
            },
            "HYPEUSDC": {
                "last_action_side": "SELL",
                "last_action_actor": "bot",
                "last_buy": {"price": 39.5, "qty": 10.0, "ts_ms": round((base_ts - 14400.0) * 1000.0)},
                "last_sell": {"price": 41.0, "qty": 5.0, "ts_ms": round((base_ts - 3600.0) * 1000.0)},
                "open_lots": [{"qty": 5.0, "price": 39.5}],
                "lifo_realized_pnl_usd": 7.5,
            },
        },
    }
    return snap


def test_multigroup_cadence_and_transparent_rendering() -> None:
    """Verify G1(3t), G2(5t), and G3(event_only) cadence, transparency markers, and prompt invariants."""
    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    sensors = _make_rich_sensors(t0)
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)

    # Turn 1: Cold keyframe -> all blocks shown, all counters initialized to 0
    plan1 = evaluate_prompt_delta_plan(
        sensors,
        asset_scope="crypto",
        now_ts=t0,
        is_warm_resume=False,
        conversation_id="cid-alpha",
        compacted_at_step=0,
    )
    assert plan1.mode == "FULL_KEYFRAME"
    assert plan1.reason == "cold_turn"
    assert plan1.next_state["blocks"]["macro_calendar"]["turns_omitted"] == 0
    assert plan1.next_state["blocks"]["fear_greed"]["turns_omitted"] == 0

    full_prompt = build_supervisor_prompt(sensors, logs, compact_rules=False, delta_plan=plan1)
    assert "### 0. CLOCK & SNAPSHOT: 2026-11-26 12:00:00 EET (Thu)" in full_prompt
    assert "  * Live: " in full_prompt and "  * Macro: " in full_prompt
    s0_i = full_prompt.index("### 0. CLOCK & SNAPSHOT:")
    s1_i = full_prompt.index("### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:")
    s2_i = full_prompt.index("### 2. MACRO, REGIME & CROSS-MARKET:")
    s3_i = full_prompt.index("### 3. TRADABLE MARKETS (UNIFIED PRICE, BOOK & FLOW \u2014 ALL COINS):")
    assert s0_i < s1_i < s2_i < s3_i
    # Cross-market US equities table is omitted on crypto scope (broad SPY/QQQ/VIX/DXY already in Macro Benchmarks)
    assert "Cross-Market US Equities Telemetry" not in full_prompt
    assert "PILLAR 2" not in full_prompt
    # Unified 3-line card under BTCUSDC with Trend / Book / Flow
    assert "    - Trend: " in full_prompt and "    - Book: " in full_prompt and "    - Flow: " in full_prompt
    assert "Raport Execu\u021bie [YYYY-MM-DD HH:MM:SS EET]" in full_prompt
    assert "- Snapshot Mode: FULL_KEYFRAME (reason=cold_turn)" in full_prompt
    assert "Fear & Greed:" in full_prompt
    assert "Live Breaking News Feed" in full_prompt
    assert "BTC consolidating near $60.8k POC" in full_prompt
    assert (
        "- BTC On-Chain (CoinMetrics daily; netflow>0 = net deposits to exchanges): "
        "exch_netflow_3d=+19.8K BTC (z=+1.14 ELEVATED, as_of=2026-11-25) | MVRV=1.12 (age=5.0m)"
    ) in full_prompt
    assert audit_rendered_prompt_text(full_prompt) == []

    # Turn 2: Unchanged warm turn -> G1 (1/3), G2 (1/5), G3 omitted; G0 + live deltas preserved
    t2 = t0 + 360.0
    sensors_t2 = _make_rich_sensors(t2, anchor_ts=t0)
    plan2 = evaluate_prompt_delta_plan(
        sensors_t2,
        asset_scope="crypto",
        now_ts=t2,
        is_warm_resume=True,
        prev_state=plan1.next_state,
        conversation_id="cid-alpha",
        compacted_at_step=0,
    )
    assert plan2.mode == "WARM_DELTA"
    assert plan2.action_for("macro_calendar") == "OMIT"
    assert plan2.action_for("scorecard") == "OMIT"
    assert plan2.action_for("fear_greed") == "OMIT"
    assert plan2.action_for("etf_flows") == "OMIT"
    assert plan2.action_for("onchain_flow") == "OMIT"
    assert plan2.action_for("kraken_xstocks") == "OMIT"
    assert plan2.action_for("breaking_news") == "OMIT"
    assert plan2.action_for("sentiment_advisor_summary") == "OMIT"
    assert plan2.action_for("geopolitical_summary") == "OMIT"
    assert plan2.recent_order_actions["BTCUSDC"] == "OMIT"
    assert plan2.recent_order_actions["HYPEUSDC"] == "OMIT"

    warm_prompt_t2 = build_supervisor_prompt(sensors_t2, logs, compact_rules=True, delta_plan=plan2)
    assert "- Snapshot Mode: WARM_DELTA (" in warm_prompt_t2
    assert "- Unchanged in thread (active from prior turn):" in warm_prompt_t2
    assert "Calendar(1/3)" in warm_prompt_t2
    assert "ETF_Flows(1/5)" in warm_prompt_t2
    assert "OnChain(1/5)" in warm_prompt_t2 and "- BTC On-Chain (" not in warm_prompt_t2
    assert "News(3 prior)" in warm_prompt_t2
    assert "Recent_Fills[2](1/3)" in warm_prompt_t2
    # Elided blocks absent, while live G0 + advisor/geo live deltas remain present
    assert "- Fear & Greed" not in warm_prompt_t2
    assert "Live Breaking News Feed" not in warm_prompt_t2
    assert "BTC consolidating near $60.8k POC" not in warm_prompt_t2
    assert "summary=[unchanged in thread]" in warm_prompt_t2
    assert "live_btc_flow_delta=" in warm_prompt_t2
    assert "Market Breadth:" in warm_prompt_t2
    assert "US Equities, Futures & Macro Rates Benchmarks" in warm_prompt_t2
    assert "Raport Execu\u021bie [YYYY-MM-DD HH:MM:SS EET]" in warm_prompt_t2
    assert len(warm_prompt_t2) < len(full_prompt)
    assert audit_rendered_prompt_text(warm_prompt_t2) == []

    # Compact prefix stays well below the 35% ratio invariant against full prefix
    full_prefix = full_prompt.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    compact_prefix = warm_prompt_t2.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    assert len(compact_prefix) < len(full_prefix) * 0.35

    # Turn 3: G1 (2/3), G2 (2/5) still OMIT
    t3 = t2 + 360.0
    plan3 = evaluate_prompt_delta_plan(
        _make_rich_sensors(t3, anchor_ts=t0),
        asset_scope="crypto",
        now_ts=t3,
        is_warm_resume=True,
        prev_state=plan2.next_state,
        conversation_id="cid-alpha",
        compacted_at_step=0,
    )
    assert plan3.action_for("macro_calendar") == "OMIT"
    assert plan3.action_for("etf_flows") == "OMIT"
    assert "Calendar(2/3)" in " ".join(plan3.format_section0_lines())

    # Turn 4: G1 hits cadence K=3 -> SHOW_REFRESH & counter resets to 0; G2 is (3/5) OMIT; G3 stays OMIT
    assert PROMPT_DELTA_GROUP_CADENCES["G1"] == 3
    t4 = t3 + 360.0
    sensors_t4 = _make_rich_sensors(t4, anchor_ts=t0)
    plan4 = evaluate_prompt_delta_plan(
        sensors_t4,
        asset_scope="crypto",
        now_ts=t4,
        is_warm_resume=True,
        prev_state=plan3.next_state,
        conversation_id="cid-alpha",
        compacted_at_step=0,
    )
    assert plan4.action_for("macro_calendar") == "SHOW_REFRESH"
    assert plan4.action_for("scorecard") == "SHOW_REFRESH"
    assert plan4.recent_order_actions["BTCUSDC"] == "SHOW_REFRESH"
    assert plan4.action_for("fear_greed") == "OMIT"
    assert plan4.action_for("etf_flows") == "OMIT"
    assert plan4.action_for("breaking_news") == "OMIT"
    assert plan4.action_for("sentiment_advisor_summary") == "OMIT"
    assert plan4.next_state["blocks"]["macro_calendar"]["turns_omitted"] == 0

    warm_prompt_t4 = build_supervisor_prompt(sensors_t4, logs, compact_rules=True, delta_plan=plan4)
    assert "- Macro Economic Calendar & Session Window [REFRESH]:" in warm_prompt_t4
    assert "BTCUSDC Last Action=BUY (by=AI) [REFRESH]:" in warm_prompt_t4
    assert "ETF_Flows(3/5)" in warm_prompt_t4

    # Turn 5: G1 (1/3) OMIT, G2 (4/5) OMIT -> Turn 6: G2 hits K=5 -> SHOW_REFRESH
    t5 = t4 + 360.0
    plan5 = evaluate_prompt_delta_plan(
        _make_rich_sensors(t5, anchor_ts=t0),
        asset_scope="crypto",
        now_ts=t5,
        is_warm_resume=True,
        prev_state=plan4.next_state,
        conversation_id="cid-alpha",
        compacted_at_step=0,
    )
    assert plan5.action_for("fear_greed") == "OMIT"
    assert "Fear&Greed(4/5)" in " ".join(plan5.format_section0_lines())

    t6 = t5 + 360.0
    sensors_t6 = _make_rich_sensors(t6, anchor_ts=t0)
    plan6 = evaluate_prompt_delta_plan(
        sensors_t6,
        asset_scope="crypto",
        now_ts=t6,
        is_warm_resume=True,
        prev_state=plan5.next_state,
        conversation_id="cid-alpha",
        compacted_at_step=0,
    )
    assert plan6.action_for("fear_greed") == "SHOW_REFRESH"
    assert plan6.action_for("etf_flows") == "SHOW_REFRESH"
    assert plan6.action_for("kraken_xstocks") == "SHOW_REFRESH"
    assert plan6.action_for("macro_calendar") == "OMIT"
    warm_prompt_t6 = build_supervisor_prompt(sensors_t6, logs, compact_rules=True, delta_plan=plan6)
    assert "- Fear & Greed [REFRESH]:" in warm_prompt_t6
    assert "- US Spot Crypto ETF Net Flows (Farside Daily) [REFRESH]:" in warm_prompt_t6


def test_local_changes_and_category_coupling() -> None:
    """Verify per-symbol fill delta + execution coupling, macro pre-event coupling, and SpaceX news xstocks coupling."""
    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    base = _make_rich_sensors(t0)
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    p1 = evaluate_prompt_delta_plan(base, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-1")

    # 1. Single-symbol fill change -> emits ONLY changed symbol + forces execution category (scorecard/calibration/HL)
    t2 = t0 + 300.0
    s_fill = copy.deepcopy(base)
    s_fill.evaluated_at_ts = t2
    s_fill.portfolio_summary["recent_orders"]["BTCUSDC"]["last_buy"]["price"] = 60120.0
    s_fill.portfolio_summary["recent_orders"]["BTCUSDC"]["last_buy"]["ts_ms"] = round((t2 - 60.0) * 1000.0)
    p_fill = evaluate_prompt_delta_plan(
        s_fill, asset_scope="crypto", now_ts=t2, is_warm_resume=True, prev_state=p1.next_state, conversation_id="cid-1"
    )
    assert p_fill.recent_order_actions["BTCUSDC"] == "SHOW_NEW"
    assert p_fill.recent_order_actions["HYPEUSDC"] == "OMIT"
    assert p_fill.action_for("scorecard") == "SHOW_NEW"
    assert p_fill.action_for("calibration") == "SHOW_NEW"
    # Hyperliquid is already in tradable_positions -> duplicate hyperliquid_readonly is omitted
    assert "hyperliquid_readonly" not in p_fill.block_actions
    assert p_fill.action_for("fear_greed") == "OMIT"
    txt_fill = build_supervisor_prompt(s_fill, logs, compact_rules=True, delta_plan=p_fill)
    assert "Hyperliquid Spot/Perp Equity Summary" not in txt_fill
    assert "BTCUSDC Last Action=BUY (by=AI) [NEW]:" in txt_fill
    assert "HYPEUSDC Last Action=" not in txt_fill
    assert "Recent_Fills[1](1/3)" in txt_fill

    # When Hyperliquid is NOT in tradable_positions, hyperliquid_readonly still couples on execution fill changes
    base_no_hl = copy.deepcopy(base)
    base_no_hl.portfolio_summary["tradable_positions"] = [
        p for p in base_no_hl.portfolio_summary["tradable_positions"] if p.get("venue") != "hyperliquid"
    ]
    p1_no_hl = evaluate_prompt_delta_plan(base_no_hl, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-nohl")
    s_fill_no_hl = copy.deepcopy(base_no_hl)
    s_fill_no_hl.evaluated_at_ts = t2
    s_fill_no_hl.portfolio_summary["recent_orders"]["BTCUSDC"]["last_buy"]["price"] = 60120.0
    s_fill_no_hl.portfolio_summary["recent_orders"]["BTCUSDC"]["last_buy"]["ts_ms"] = round((t2 - 60.0) * 1000.0)
    p_fill_no_hl = evaluate_prompt_delta_plan(
        s_fill_no_hl, asset_scope="crypto", now_ts=t2, is_warm_resume=True, prev_state=p1_no_hl.next_state, conversation_id="cid-nohl"
    )
    assert p_fill_no_hl.action_for("hyperliquid_readonly") == "SHOW_NEW"

    # 2. Breaking news delta -> emits ONLY new headlines; SpaceX headline couples kraken_xstocks; high geo risk couples geo summary
    s_news = copy.deepcopy(base)
    s_news.evaluated_at_ts = t2
    s_news.geopolitical_threat["risk_score"] = 0.65
    s_news.breaking_news.insert(0, {"title": "SpaceX valuation update triggers sharp xStocks move", "ts": t2 - 30.0})
    p_news = evaluate_prompt_delta_plan(
        s_news, asset_scope="crypto", now_ts=t2, is_warm_resume=True, prev_state=p1.next_state, conversation_id="cid-1"
    )
    assert p_news.action_for("breaking_news") == "SHOW_NEW"
    assert p_news.action_for("kraken_xstocks") == "SHOW_NEW"
    assert p_news.action_for("geopolitical_summary") == "SHOW_NEW"
    txt_news = build_supervisor_prompt(s_news, logs, compact_rules=True, delta_plan=p_news)
    assert "- Live Breaking News Feed [1 NEW; 3 prior unchanged in thread]:" in txt_news
    assert "SpaceX valuation update triggers sharp xStocks move" in txt_news
    assert "Bitcoin ETF inflows steady ahead of US holiday session" not in txt_news
    assert "Kraken Tokenized Equities / xStocks" in txt_news
    assert "context) [NEW]:" in txt_news

    # 3. Pre-event macro risk window forces macro category refresh
    s_macro = copy.deepcopy(base)
    s_macro.evaluated_at_ts = t2
    s_macro.macro_calendar["pre_event_risk_window"] = True
    s_macro.macro_calendar["pre_event_risk_reason"] = "US Core PCE in 15m"
    p_macro = evaluate_prompt_delta_plan(
        s_macro, asset_scope="crypto", now_ts=t2, is_warm_resume=True, prev_state=p1.next_state, conversation_id="cid-1"
    )
    assert p_macro.action_for("macro_calendar") == "SHOW_NEW"
    assert p_macro.action_for("fear_greed") == "SHOW_NEW"
    assert p_macro.action_for("etf_flows") == "SHOW_NEW"
    assert p_macro.action_for("sentiment_advisor_summary") == "SHOW_NEW"
    assert p_macro.action_for("geopolitical_summary") == "SHOW_NEW"


@pytest.mark.parametrize(
    ("trigger_kwargs", "expected_reason"),
    [
        ({"is_warm_resume": False}, "cold_turn"),
        ({"prev_state": {}}, "no_prior_delta_state"),
        ({"conversation_id": "cid-rotated"}, "thread_rotated"),
        ({"compacted_at_step": 12}, "thread_compacted"),
        ({"now_ts": datetime(2026, 11, 27, 0, 5, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()}, "day_rollover"),
        ({"extreme_escalation": True}, "extreme_escalation"),
        ({"urgent_escalation": True}, "urgent_escalation"),
        ({"escalate_high_effort": True}, "high_effort_escalation"),
        ({"ui_turn_pending": True}, "ui_turn"),
        ({"focus_symbols": ["BTCUSDC"]}, "focus_symbols"),
        ({"prev_eval_was_actionable": True}, "post_action"),
    ],
)
def test_global_full_keyframe_triggers_reset_all_counters(
    trigger_kwargs: Dict[str, Any], expected_reason: str
) -> None:
    """Every global invalidation trigger must force FULL_KEYFRAME and zero all cadence counters."""
    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    s0 = _make_rich_sensors(t0)
    p1 = evaluate_prompt_delta_plan(
        s0, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-base", compacted_at_step=4
    )
    # Advance one warm delta turn so counters are > 0 in prior state
    t1 = t0 + 360.0
    p2 = evaluate_prompt_delta_plan(
        _make_rich_sensors(t1),
        asset_scope="crypto",
        now_ts=t1,
        is_warm_resume=True,
        prev_state=p1.next_state,
        conversation_id="cid-base",
        compacted_at_step=4,
    )
    assert p2.next_state["blocks"]["fear_greed"]["turns_omitted"] == 1

    call_kwargs: Dict[str, Any] = {
        "asset_scope": "crypto",
        "now_ts": t1 + 360.0,
        "is_warm_resume": True,
        "prev_state": p2.next_state,
        "conversation_id": "cid-base",
        "compacted_at_step": 4,
    }
    call_kwargs.update(trigger_kwargs)
    plan = evaluate_prompt_delta_plan(_make_rich_sensors(call_kwargs["now_ts"]), **call_kwargs)
    assert plan.mode == "FULL_KEYFRAME"
    assert plan.reason == expected_reason
    assert all(b["turns_omitted"] == 0 for b in plan.next_state["blocks"].values())
    assert all(r["turns_omitted"] == 0 for r in plan.next_state["recent_orders"].values())


def test_reconciler_persists_warm_vs_fallback_and_preserves_state_on_failure(tmp_path) -> None:
    """Reconciler persists warm state only when warm resume ran, resets on fallback, and preserves prior state on failure."""
    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    sensors = _make_rich_sensors(t0)
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)

    p1 = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-live", compacted_at_step=2
    )

    class _StubClient:
        model = "gemini-test"
        fallback_models = ()
        _explicit_model = True
        last_model_used = "gemini-test"
        last_used_warm_resume = True

        def __init__(self) -> None:
            self.calls: List[Dict[str, Any]] = []
            self.response: Any = {"summary": "HOLD.", "market_trading_decisions": [{"decision": "HOLD", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.9}]}

        def query_json(self, prompt: str, **kwargs: Any) -> Any:
            self.calls.append({"prompt": prompt, "kwargs": kwargs})
            return self.response

    stub = _StubClient()
    reconciler = AutonomousAIReconciler(
        mode="shadow",
        workspace_dir=str(tmp_path),
        gemini_auditor=stub,
        notify_enabled=False,
    )

    # 1. Warm resume succeeded -> persists warm_delta_plan (turns_omitted=1) stamped with post-turn thread state
    with patch(
        "orchestratorOS.supervisor.autonomous_ai_reconciler.get_topic_thread_state",
        side_effect=[("cid-live", 2, True), ("cid-live", 2, True)],
    ):
        reconciler.synthesize_and_diagnose(
            sensors,
            logs,
            topic_key="auto_cryptotrade_executor",
            prev_prompt_delta_state=p1.next_state,
            urgent_escalation=False,
            extreme_escalation=False,
        )
    assert reconciler._last_query_succeeded is True
    assert reconciler._last_prompt_delta_state["blocks"]["fear_greed"]["turns_omitted"] == 1
    assert "Snapshot Mode: WARM_DELTA" in stub.calls[-1]["kwargs"]["resume_prompt"]
    assert "Snapshot Mode: FULL_KEYFRAME" in stub.calls[-1]["prompt"]

    # 2. Warm resume fell back to detached full prompt (last_used_warm_resume=False) -> persists FULL state (0 omitted)
    stub.last_used_warm_resume = False
    with patch(
        "orchestratorOS.supervisor.autonomous_ai_reconciler.get_topic_thread_state",
        side_effect=[("cid-live", 2, True), ("cid-new", 0, False)],
    ):
        reconciler.synthesize_and_diagnose(
            sensors,
            logs,
            topic_key="auto_cryptotrade_executor",
            prev_prompt_delta_state=p1.next_state,
            urgent_escalation=False,
            extreme_escalation=False,
        )
    assert reconciler._last_query_succeeded is True
    assert reconciler._last_prompt_delta_state["blocks"]["fear_greed"]["turns_omitted"] == 0
    assert reconciler._last_prompt_delta_state["conversation_id"] == "cid-new"
    assert reconciler._last_prompt_delta_state["compacted_at_step"] == 0

    # 3. Query fails -> _last_query_succeeded is False and delta state is not mutated
    stub.response = None
    with patch(
        "orchestratorOS.supervisor.autonomous_ai_reconciler.get_topic_thread_state",
        return_value=("cid-live", 2, True),
    ):
        reconciler.synthesize_and_diagnose(
            sensors,
            logs,
            topic_key="auto_cryptotrade_executor",
            prev_prompt_delta_state=p1.next_state,
            urgent_escalation=False,
            extreme_escalation=False,
        )
    assert reconciler._last_query_succeeded is False
    assert reconciler._last_prompt_delta_state == {}


def test_llm_client_warm_resume_flag_and_topic_thread_state(tmp_path) -> None:
    """Verify LlmClient initializes/resets last_used_warm_resume and get_topic_thread_state handles empty/unknown topics."""
    client = LlmClient(model="gemini-test", custom_runner=lambda p, m, t: '{"ok": true}')
    assert client.last_used_warm_resume is False
    client.last_used_warm_resume = True
    out = client.query_text("hello", cache_ttl_sec=0.0)
    assert out == '{"ok": true}'
    assert client.last_used_warm_resume is False

    reg_path = str(tmp_path / "missing_registry.json")
    assert get_topic_thread_state("unknown_topic_xyz", registry_path=reg_path) == ("", 0, False)
    assert get_topic_thread_state("auto_cryptotrade_executor", registry_path=reg_path) == ("", 0, False)


def test_wave1_tables_units_and_venue_specs_g2_elision() -> None:
    """Verify Wave 1 tables (Venue Specs G2, Open Orders, Equities), minutes>=120s, compact 3B USD, and true whale_long_pct."""
    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    sensors = _make_rich_sensors(t0)
    sensors.prices_and_trends["BTCUSDC"].update(
        {
            "slope_90s": 0.00454,
            "slope_3_7m": -0.05656,
            "slope_15m": -0.016,
            "slope_2_5h": -0.04089,
            "growth_90s": 0.00454,
            "vel_90s_pct_min": -0.0378,
            "accel_90s_pct_min2": -0.0516,
            "kalman_vel": -0.00094,
            "kalman_vel_std": 0.031,
        }
    )
    sensors.source_ages_sec["sentiment_advisor"] = 540.0
    sensors.source_ages_sec["geopolitical_threat"] = 4200.0
    sensors.microstructure["BTCUSDC"]["whale_long_pct"] = 0.655
    sensors.portfolio_summary["open_limit_orders"] = [
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "side": "BUY",
            "order_type": "LIMIT",
            "order_id": "990011",
            "actor": "AI",
            "price": 59680.0,
            "qty": 0.015,
            "filled_qty": 0.0,
            "status": "NEW",
            "age": "2.5h",
            "dist_from_spot_pct": -1.35,
            "fill_prob_1h_pct": 25,
            "recommended_front_run_px": 60200.0,
        }
    ]
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)

    p1 = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="w1-cid"
    )
    full_txt = build_supervisor_prompt(sensors, logs, compact_rules=False, delta_plan=p1)
    assert "sentiment_advisor=9.0m" in full_txt
    assert "geopolitical_threat=70.0m" in full_txt
    assert "whale_long_pct=65.5%" in full_txt
    assert "depth_1pct=(bid=$300.0K/ask=$253.3K, slip_2k=0.6bps)" in full_txt
    assert "bid_depth=$450.0K, ask_depth=$380.0K" not in full_txt
    assert "oi_usd=$1.50B" in full_txt
    assert "2W/0BE/1L" in full_txt
    assert "| Venue | Symbol | Tier | Fee/Leg (M/T bps) | MinNotional | MinQty | Step | Tick |" in full_txt
    assert "| binance | BTCUSDC | VIP0 |" in full_txt
    assert "| Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Note |" in full_txt
    assert "| binance | BTCUSDC | BUY | 59680.0 | 0.015 | 0 | 990011 | AI | 2.5h | -1.35% | 25% | front_run=60200.0 |" in full_txt
    # Cross-market US equities table is omitted on crypto scope (still shown on scope="equities"/"all")
    assert "| Symbol | Px | 24h | 7d | Pos24h | ExtVsRTH | Close | Source (Age) |" not in full_txt
    from orchestratorOS.supervisor.prompt_sections import _format_macro_and_news_section
    all_sec2 = "\n".join(_format_macro_and_news_section(sensors, asset_scope="all", include_cross_market=True))
    assert "| Symbol | Px | 24h | 7d | Pos24h | ExtVsRTH | Close | Source (Age) |" in all_sec2
    assert "slopes(" not in full_txt
    assert "g_coeff(" not in full_txt
    assert "`slopes`" not in full_txt
    assert "kinematics(vel_90s=-0.0378%/m, acc_90s=-0.0516%/m^2, kalman_z=-0.03)" in full_txt
    assert "kalman_vel=-0.00094" not in full_txt
    assert audit_rendered_prompt_text(full_txt) == []

    # Warm Turn 2: Venue_Specs omitted (1/5), while open_limit_orders table (G0) stays visible
    t2 = t0 + 360.0
    sensors_t2 = _make_rich_sensors(t2, anchor_ts=t0)
    sensors_t2.portfolio_summary["open_limit_orders"] = sensors.portfolio_summary["open_limit_orders"]
    p2 = evaluate_prompt_delta_plan(
        sensors_t2,
        asset_scope="crypto",
        now_ts=t2,
        is_warm_resume=True,
        prev_state=p1.next_state,
        conversation_id="w1-cid",
    )
    assert p2.action_for("venue_specs") == "OMIT"
    warm_txt = build_supervisor_prompt(sensors_t2, logs, compact_rules=True, delta_plan=p2)
    assert "Venue_Specs(1/5)" in warm_txt
    assert "Venue Specs & Fees" not in warm_txt
    assert "| 990011 |" in warm_txt
    assert audit_rendered_prompt_text(warm_txt) == []

    # Invariant verifier catches non-positive precision inside the new Venue Specs table
    bad_tbl = full_txt.replace(
        "| hyperliquid | HYPEUSDC | T0 | 4.5 (1.5/4.5) | $10 | 0.01 | 0.01 | 0.001 |",
        "| hyperliquid | HYPEUSDC | T0 | 4.5 (1.5/4.5) | $10 | 0.01 | 0.01 | 0 |",
    )
    assert bad_tbl != full_txt
    assert any(v.code == "PROMPT_VENUE_PRECISION" for v in audit_rendered_prompt_text(bad_tbl))

    # Invariant verifier catches OB imbalance math corruption inside a unified multi-line symbol card
    bad_ob = full_txt.replace(
        "ob_imbalance=0.542,",
        "ob_imbalance=0.95 (bid_depth=$450.0K, ask_depth=$380.0K),",
    )
    assert bad_ob != full_txt
    assert any(v.code == "PROMPT_OB_IMBALANCE_MATH" for v in audit_rendered_prompt_text(bad_ob))


def test_trigger_promotion_inline_rr_partial_fill_and_warm_source_age() -> None:
    """Verify Trigger line + Section 3 symbol promotion, inline plan R:R & front_run R:R, partial-fill rem, shared cash note, and WARM_DELTA src_age."""
    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    sensors = _make_rich_sensors(t0)
    sensors.prices_and_trends["HYPEUSDC"] = {"price": 60.41, "chg_24h_pct": 1.8, "low_24h": 58.0, "high_24h": 62.0}
    sensors.portfolio_summary["tradable_positions"][1]["price"] = 60.41
    hype_new_val = round(28.0 * 60.41, 2)
    hype_delta = round(hype_new_val - sensors.portfolio_summary["tradable_positions"][1]["value_usd"], 2)
    sensors.portfolio_summary["tradable_positions"][1]["value_usd"] = hype_new_val
    pre = sensors.portfolio_summary["portfolio_risk_engine"]
    pre["invested_exposure_usd"] = round(pre["invested_exposure_usd"] + hype_delta, 2)
    pre["unified_nav_usd"] = round(pre["unified_nav_usd"] + hype_delta, 2)
    pre["global_free_cash_pct"] = round((pre["global_free_cash_usd"] / pre["unified_nav_usd"]) * 100.0, 1)
    pre["intraday_var_95_pct"] = round((pre["intraday_var_95_usd"] / pre["unified_nav_usd"]) * 100.0, 2)
    pre["venue_nav_breakdown_usd"]["hyperliquid"] = round(pre["venue_nav_breakdown_usd"]["hyperliquid"] + hype_delta, 2)
    sensors.source_ages_sec["fear_greed"] = 1680.0
    sensors.portfolio_summary["open_limit_orders"] = [
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "side": "BUY",
            "order_type": "LIMIT",
            "order_id": "617202101915",
            "actor": "AI",
            "price": 59.5,
            "qty": 16.8,
            "filled_qty": 6.8,
            "status": "PARTIALLY_FILLED",
            "age": "1.9h",
            "dist_from_spot_pct": -1.5,
            "fill_prob_1h_pct": 40,
            "recommended_front_run_px": 60.0,
        }
    ]
    sensors.portfolio_summary["active_ai_trade_plans"] = [
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "side": "BUY",
            "order_state": "RESTING",
            "entry_px": 59.5,
            "target_px": 61.4,
            "target_dist_pct": 3.19,
            "invalidation_px": 58.2,
            "invalidation_dist_pct": -2.18,
            "status": "ACTIVE",
        }
    ]
    sensors.portfolio_summary["cross_market_context"]["equity_bellwethers"]["NVDA_US_EQ"]["quote_age_min"] = 706.0
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)

    p1 = evaluate_prompt_delta_plan(
        sensors, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="trig-cid"
    )
    txt = build_supervisor_prompt(
        sensors,
        logs,
        compact_rules=False,
        delta_plan=p1,
        wake_reason="open_order_partial_fill",
    )
    assert "- Trigger: open_order_partial_fill | HYPEUSDC partial_fill 6.8/16.8(rem=10)" in txt
    assert "6.8(rem=10)" in txt
    assert "RR@limit=1.46x [ACTIVE]" in txt
    assert "front_run=60.0(RR=0.78x)" in txt
    assert "[per-order max_buy <= $2000; simultaneous BUYs share venue free cash above]" in txt
    # HYPEUSDC promoted ahead of BTCUSDC in Section 3 because of partial fill trigger
    s3_body = txt[txt.index("### 3. TRADABLE MARKETS"):]
    assert s3_body.index("  * HYPEUSDC:") < s3_body.index("  * BTCUSDC:")
    assert audit_rendered_prompt_text(txt) == []

    # Warm turn shows [src_age=...] for unrefreshed external feeds while live-verified blocks stay untagged
    t2 = t0 + 360.0
    sensors_t2 = _make_rich_sensors(t2, anchor_ts=t0)
    sensors_t2.prices_and_trends["HYPEUSDC"] = {"price": 60.41, "chg_24h_pct": 1.8, "low_24h": 58.0, "high_24h": 62.0}
    sensors_t2.portfolio_summary["tradable_positions"][1]["price"] = 60.41
    sensors_t2.portfolio_summary["tradable_positions"][1]["value_usd"] = hype_new_val
    pre2 = sensors_t2.portfolio_summary["portfolio_risk_engine"]
    pre2["invested_exposure_usd"] = round(pre2["invested_exposure_usd"] + hype_delta, 2)
    pre2["unified_nav_usd"] = round(pre2["unified_nav_usd"] + hype_delta, 2)
    pre2["global_free_cash_pct"] = round((pre2["global_free_cash_usd"] / pre2["unified_nav_usd"]) * 100.0, 1)
    pre2["intraday_var_95_pct"] = round((pre2["intraday_var_95_usd"] / pre2["unified_nav_usd"]) * 100.0, 2)
    pre2["venue_nav_breakdown_usd"]["hyperliquid"] = round(pre2["venue_nav_breakdown_usd"]["hyperliquid"] + hype_delta, 2)
    sensors_t2.source_ages_sec["fear_greed"] = 2040.0
    sensors_t2.portfolio_summary["cross_market_context"]["equity_bellwethers"]["NVDA_US_EQ"]["quote_age_min"] = 712.0
    p2 = evaluate_prompt_delta_plan(
        sensors_t2,
        asset_scope="crypto",
        now_ts=t2,
        is_warm_resume=True,
        prev_state=p1.next_state,
        conversation_id="trig-cid",
    )
    warm_txt = build_supervisor_prompt(sensors_t2, logs, compact_rules=True, delta_plan=p2)
    assert "Fear&Greed(1/5)[src_age=34.0m]" in warm_txt
    assert "US_Equities(" not in warm_txt
    assert "Scorecard(1/3)" in warm_txt and "Scorecard(1/3)[src_age=" not in warm_txt
    assert audit_rendered_prompt_text(warm_txt) == []

    # On asset_scope="all", US_Equities warm elision still tracks src_age=712.0m
    p1_all = evaluate_prompt_delta_plan(
        sensors, asset_scope="all", now_ts=t0, is_warm_resume=False, conversation_id="trig-cid-all"
    )
    p2_all = evaluate_prompt_delta_plan(
        sensors_t2, asset_scope="all", now_ts=t2, is_warm_resume=True, prev_state=p1_all.next_state, conversation_id="trig-cid-all"
    )
    warm_txt_all = build_supervisor_prompt(sensors_t2, logs, compact_rules=True, delta_plan=p2_all, asset_scope="all")
    assert "US_Equities(1/3)[src_age=712.0m]" in warm_txt_all

    # Invariant verifier catches corrupted R:R and corrupted rem= math inside open_limit_orders table
    bad_rr = txt.replace("RR@limit=1.46x [ACTIVE]", "RR@limit=2.99x [ACTIVE]")
    assert bad_rr != txt
    assert any(v.code == "PROMPT_OPEN_ORDER_RR_MATH" for v in audit_rendered_prompt_text(bad_rr))
    bad_fr_rr = txt.replace("front_run=60.0(RR=0.78x)", "front_run=60.0(RR=1.90x)")
    assert bad_fr_rr != txt
    assert any(v.code == "PROMPT_OPEN_ORDER_RR_MATH" for v in audit_rendered_prompt_text(bad_fr_rr))
    bad_rem = txt.replace("| 6.8(rem=10) |", "| 6.8(rem=5) |")
    assert bad_rem != txt
    assert any(v.code == "PROMPT_OPEN_ORDER_REM_MATH" for v in audit_rendered_prompt_text(bad_rem))

    # Normalized partially-filled open orders store remaining qty in `qty` and original size in `orig_qty`:
    # both >50% filled and <50% filled orders must render orig_qty and exact remaining qty without PROMPT_OPEN_ORDER_REM_MATH.
    sensors_pf = _make_rich_sensors(t0)
    sensors_pf.portfolio_summary["open_limit_orders"] = [
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "side": "SELL",
            "price": 100500.0,
            "qty": 0.02,
            "orig_qty": 0.1,
            "filled_qty": 0.08,
            "remaining_qty": 0.02,
            "status": "PARTIALLY_FILLED",
            "order_id": "norm-gt50",
            "actor": "AI",
            "age": "12m",
            "dist_from_spot_pct": 0.5,
            "fill_prob_1h_pct": 65.0,
        },
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "side": "BUY",
            "price": 59.5,
            "qty": 6.0,
            "orig_qty": 10.0,
            "filled_qty": 4.0,
            "remaining_qty": 6.0,
            "status": "PARTIALLY_FILLED",
            "order_id": "norm-lt50",
            "actor": "AI",
            "age": "8m",
            "dist_from_spot_pct": -0.8,
            "fill_prob_1h_pct": 70.0,
        },
    ]
    sensors_pf.portfolio_summary["active_ai_trade_plans"] = []
    pf_txt = build_supervisor_prompt(
        sensors_pf,
        logs,
        compact_rules=False,
        wake_reason="open_order_partial_fill",
    )
    assert "BTCUSDC partial_fill 0.08/0.1(rem=0.02)" in pf_txt
    assert "HYPEUSDC partial_fill 4.0/10.0(rem=6)" in pf_txt
    assert "| 0.1 | 0.08(rem=0.02) |" in pf_txt
    assert "| 10.0 | 4.0(rem=6) |" in pf_txt
    assert not any(v.code == "PROMPT_OPEN_ORDER_REM_MATH" for v in audit_rendered_prompt_text(pf_txt))

    # Sibling trigger promotion (HYPEUSD -> HYPEUSDC card promoted ahead of BTCUSDC) + new_fill extraction + unlinked FILLED plan R:R
    sensors_sib = _make_rich_sensors(t0)
    sensors_sib.prices_and_trends["HYPEUSD"] = {"price": 41.25, "chg_24h_pct": 1.8}
    sensors_sib.portfolio_summary["open_limit_orders"] = []
    sensors_sib.portfolio_summary["last_cycle_execution_status"] = [
        {"venue": "kraken", "symbol": "HYPEUSD", "side": "BUY", "status": "FILLED", "fill_px": 41.0, "age_min": 3.0}
    ]
    sensors_sib.portfolio_summary["active_ai_trade_plans"] = [
        {
            "venue": "kraken",
            "symbol": "HYPEUSD",
            "side": "BUY",
            "order_state": "FILLED",
            "entry_px": 41.0,
            "spot_px": 41.2,
            "target_px": 43.2,
            "target_dist_pct": 4.85,
            "invalidation_px": 40.2,
            "invalidation_dist_pct": -2.43,
            "status": "ACTIVE",
        }
    ]
    txt_sib = build_supervisor_prompt(sensors_sib, logs, compact_rules=False, wake_reason="new_fill")
    assert "- Trigger: new_fill | HYPEUSD BUY FILLED@41.0" in txt_sib
    assert "RR@spot=2.00x [ACTIVE]" in txt_sib
    s3_sib = txt_sib[txt_sib.index("### 3. TRADABLE MARKETS"):]
    assert s3_sib.index("  * HYPEUSDC") < s3_sib.index("  * BTCUSDC:")
    assert audit_rendered_prompt_text(txt_sib) == []


def test_warm_delta_ignores_macro_countdowns_and_cycle_xstock_price_ticks() -> None:
    """Warm turns must not cache-bust Calendar/macro, Cycle_Anchors, xStocks, or Venue_Specs on routine ticks."""
    t0 = datetime(2026, 11, 26, 18, 10, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    s0 = _make_rich_sensors(t0)
    s0.macro_calendar = {
        "session_label": "European Evening Close & Profit-Taking (18:00-20:30 EET)",
        "next_high_impact_event": "European London 4PM Fix & Intraday Profit-Taking at 18:00 EET (10m ago \u2014 ACTIVE VOLATILITY WINDOW)",
        "pre_event_risk_window": False,
        "us_market_holiday": "Thanksgiving Day",
    }
    s0.portfolio_summary["hyperliquid_cycles"] = {
        "HYPEUSDC": {
            "_spot_px": 60.50,
            "avg_cost_px": 59.50,
            "cost_usd": 999.60,
            "qty": 16.8,
            "dca_buys": 0,
            "pos_peak": 61.20,
            "dd_from_peak_pct": -1.14,
            "realized_pnl_usd": 0.0,
        }
    }
    s0.portfolio_summary["kraken_xstocks"] = {
        "listed_pair": "SPCXxUSD",
        "alloc_price": 134.844,
        "live_price": 129.50,
        "pnl_vs_alloc_pct": -3.96,
        "underlying": "SPCX",
        "underlying_live_price": 128.95,
        "underlying_session": "EXT_CLOSE",
        "xstock_vs_underlying_pct": 0.43,
        "holdings": {"SPCXx": 12.135889},
        "t212_sibling": "SPCX_US_EQ",
        "t212_sibling_cycle": {
            "qty": 2.222965,
            "cost_usd": 318.18,
            "avg_cost_px": 143.1331,
            "dd_from_peak_pct": -21.68,
            "pos_peak": 164.64,
        },
    }
    p0 = evaluate_prompt_delta_plan(s0, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-tick")

    # Turn 2 (+3m): countdown ticks 10m->13m, _spot_px/live_price/dd_from_peak/xstock_vs_underlying tick, positions reorder
    t1 = t0 + 180.0
    s1 = copy.deepcopy(s0)
    s1.evaluated_at_ts = t1
    s1.macro_calendar["next_high_impact_event"] = (
        "European London 4PM Fix & Intraday Profit-Taking at 18:00 EET (13m ago \u2014 ACTIVE VOLATILITY WINDOW)"
    )
    s1.portfolio_summary["hyperliquid_cycles"]["HYPEUSDC"]["_spot_px"] = 60.85
    s1.portfolio_summary["hyperliquid_cycles"]["HYPEUSDC"]["dd_from_peak_pct"] = -0.57
    s1.portfolio_summary["kraken_xstocks"]["live_price"] = 129.92
    s1.portfolio_summary["kraken_xstocks"]["pnl_vs_alloc_pct"] = -3.65
    s1.portfolio_summary["kraken_xstocks"]["underlying_live_price"] = 129.10
    s1.portfolio_summary["kraken_xstocks"]["xstock_vs_underlying_pct"] = 0.64
    s1.portfolio_summary["kraken_xstocks"]["t212_sibling_cycle"]["dd_from_peak_pct"] = -21.59
    s1.portfolio_summary["tradable_positions"].reverse()

    p1 = evaluate_prompt_delta_plan(
        s1, asset_scope="crypto", now_ts=t1, is_warm_resume=True, prev_state=p0.next_state, conversation_id="cid-tick"
    )
    assert p1.mode == "WARM_DELTA"
    assert p1.action_for("macro_calendar") == "OMIT"
    assert p1.action_for("fear_greed") == "OMIT"
    assert p1.action_for("etf_flows") == "OMIT"
    assert p1.action_for("geopolitical_summary") == "OMIT"
    assert p1.action_for("venue_cycles") == "OMIT"
    assert p1.action_for("kraken_xstocks") == "OMIT"
    assert p1.action_for("venue_specs") == "OMIT"

    # Turn 3 (+6m): real structural changes (exiting active release window, new DCA fill, holdings change) trigger SHOW_NEW
    t2 = t1 + 180.0
    s2 = copy.deepcopy(s1)
    s2.evaluated_at_ts = t2
    s2.macro_calendar["next_high_impact_event"] = "European Frankfurt/London Institutional Open at Fri 08:00 EET in 13h44m"
    s2.portfolio_summary["hyperliquid_cycles"]["HYPEUSDC"]["dca_buys"] = 1
    s2.portfolio_summary["kraken_xstocks"]["holdings"]["SPCXx"] = 14.0
    p2 = evaluate_prompt_delta_plan(
        s2, asset_scope="crypto", now_ts=t2, is_warm_resume=True, prev_state=p1.next_state, conversation_id="cid-tick"
    )
    assert p2.action_for("macro_calendar") == "SHOW_NEW"
    assert p2.action_for("fear_greed") == "SHOW_NEW"
    assert p2.action_for("venue_cycles") == "SHOW_NEW"
    assert p2.action_for("kraken_xstocks") == "SHOW_NEW"
    assert p2.action_for("venue_specs") == "OMIT"


def test_post_compaction_cold_resume_reports_thread_compacted_and_hour_elapsed_header() -> None:
    """Post-compaction turns (is_warm_resume=False on same cid with higher compacted_at_step) report thread_compacted; long Δt renders in hours/days."""
    from botcore import topic_spec

    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    s0 = _make_rich_sensors(t0)
    p0 = evaluate_prompt_delta_plan(
        s0, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-cmp", compacted_at_step=28
    )
    assert p0.reason == "cold_turn"

    p_after_compact = evaluate_prompt_delta_plan(
        s0,
        asset_scope="crypto",
        now_ts=t0 + 300.0,
        is_warm_resume=False,
        prev_state=p0.next_state,
        conversation_id="cid-cmp",
        compacted_at_step=54,
    )
    assert p_after_compact.mode == "FULL_KEYFRAME"
    assert p_after_compact.reason == "thread_compacted"

    # Clock header renders hours (>=1h) and days (>=48h) cleanly instead of raw 1185.0m
    p_hr = build_supervisor_prompt(
        s0,
        LogEventSummary(),
        topic_spec("auto_sharetrade_executor"),
        iteration_num=10,
        prev_eval_elapsed_sec=19.75 * 3600.0,
    )
    assert "| Iter #10 (+19.8h vs prev)" in p_hr
    p_day = build_supervisor_prompt(
        s0,
        LogEventSummary(),
        topic_spec("auto_sharetrade_executor"),
        iteration_num=11,
        prev_eval_elapsed_sec=2.5 * 86400.0,
    )
    assert "| Iter #11 (+2.5d vs prev)" in p_day


def test_zero_source_age_and_mixed_case_xstock_tca_preservation() -> None:
    """Zero domain source_age suppresses stale fallback src_age, and TCA preserves mixed-case xStock identity."""
    from intelligence.sentiment.evaluators.tca_risk_evaluator import enrich_open_limit_orders_tca

    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    s0 = _make_rich_sensors(t0)
    s0.source_ages_sec["fear_greed"] = 0.0
    s0.fear_greed["ts"] = t0 - 3600.0
    p0 = evaluate_prompt_delta_plan(s0, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-z0")
    s1 = _make_rich_sensors(t0 + 180.0, anchor_ts=t0)
    s1.source_ages_sec["fear_greed"] = 0.0
    s1.fear_greed["ts"] = t0 - 3600.0
    p1 = evaluate_prompt_delta_plan(
        s1, asset_scope="crypto", now_ts=t0 + 180.0, is_warm_resume=True, prev_state=p0.next_state, conversation_id="cid-z0"
    )
    fg_tok = next(tok for tok in p1.omitted_summary_tokens if tok.startswith("Fear&Greed("))
    assert "[src_age=" not in fg_tok

    seen_syms: list[str] = []
    orig_resolver = __import__(
        "intelligence.sentiment.evaluators.tca_risk_evaluator", fromlist=["resolve_asset_session_policy"]
    ).resolve_asset_session_policy

    def _spy_resolver(sym: str):
        seen_syms.append(sym)
        return orig_resolver(sym)

    orders = [{"venue": "kraken", "symbol": "TSLAxUSD", "side": "SELL", "price": 100.5}]
    prices = {"TSLAxUSD": {"price": 100.0, "vol_1h_pct": 1.0}}
    micro = {
        "TSLAxUSD": {
            "best_bid": 99.95,
            "best_ask": 100.05,
            "ask_wall_px": 100.4,
            "ask_wall_usd": 20_000.0,
            "ask_depth_usd": 50_000.0,
            "_ob_ts": t0,
        }
    }
    tradable_positions = [{"venue": "kraken", "symbol": "TSLAxUSD", "tick_size": 0.05}]
    with patch("intelligence.sentiment.evaluators.tca_risk_evaluator.resolve_asset_session_policy", side_effect=_spy_resolver):
        enrich_open_limit_orders_tca(orders, prices, micro, now_ts=t0, tradable_positions=tradable_positions)
    assert seen_syms == ["TSLAxUSD"]
    assert orders[0]["recommended_front_run_px"] == pytest.approx(100.35)


def test_pass17_open_lots_inplace_diff_ms_now_ts_delta_gate_and_reconciler_future_ts(tmp_path, monkeypatch) -> None:
    """Pure invariants + dependent cross-checks for Pass #17 delta evaluator, delta gate, reconciler, and repair SSOT."""
    from intelligence.sentiment.evaluators.prompt_delta_evaluator import _resolve_block_age_sec
    from orchestratorOS.lib.technical_repair_ssot import gather_system_and_vpn_telemetry
    from orchestratorOS.supervisor.crypto_executor_delta_gate import evaluate_crypto_executor_delta_gate

    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()

    # 1. Pure invariant: _resolve_block_age_sec falls back past "0" ts to valid timestamp
    assert _resolve_block_age_sec({}, "fear_greed", {"ts": "0", "timestamp": t0 - 300.0}, t0) == pytest.approx(300.0)

    # 2. Pure invariant + cross-check: epoch-ms now_ts normalizes cleanly (no OverflowError) and in-place open_lots trim triggers SHOW_NEW
    s0 = _make_rich_sensors(t0)
    s0.portfolio_summary["recent_orders"]["BTCUSDC"]["open_lots"] = [
        {"qty": 0.010, "price": 59000.0},
        {"qty": 0.005, "price": 60000.0},
    ]
    p0 = evaluate_prompt_delta_plan(s0, asset_scope="crypto", now_ts=t0 * 1000.0, is_warm_resume=False, conversation_id="cid-lots")
    assert p0.mode == "FULL_KEYFRAME"

    t1 = t0 + 360.0
    s1 = _make_rich_sensors(t1, anchor_ts=t0)
    # Same lot count (2), but second lot trimmed in place (0.005 -> 0.002) with unchanged last_buy/last_sell
    s1.portfolio_summary["recent_orders"]["BTCUSDC"]["open_lots"] = [
        {"qty": 0.010, "price": 59000.0},
        {"qty": 0.002, "price": 60000.0},
    ]
    p1 = evaluate_prompt_delta_plan(
        s1, asset_scope="crypto", now_ts=t1, is_warm_resume=True, prev_state=p0.next_state, conversation_id="cid-lots"
    )
    assert p1.recent_order_actions["BTCUSDC"] == "SHOW_NEW"
    assert p1.block_actions["recent_orders"] == "SHOW_NEW"

    # 3. Delta-gate cross-check: corrupt far-future prev_meta geo_ts / macro_ts / latest_fill_ts must NOT blind wakeup
    s_geo = _make_rich_sensors(t1, anchor_ts=t0)
    s_geo.geopolitical_threat = {"threat_level": "CRITICAL_SHOCK", "risk_score": 0.9, "ts": t1 - 5.0}
    prev_eval_poisoned = {
        "ts": t0,
        "model_used": "gemini-4-neon-medium",
        "market_trading_decision": {"decision": "HOLD"},
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": s_geo.prices_and_trends["BTCUSDC"]["price"]},
            "geo_ts": t1 + 86400.0,
            "geo_verdict": "NORMAL|NONE",
            "macro_ts": t1 + 86400.0,
            "macro_verdict": "NEUTRAL|MEDIUM|HOLD|DECOUPLED",
            "latest_fill_ts": t1 + 86400.0,
            "open_order_ids": [],
            "order_attention_flags": {},
            "plan_states": {},
        },
    }
    skip_geo, reason_geo, esc_geo, _ = evaluate_crypto_executor_delta_gate(s_geo, prev_eval_poisoned, now_ts=t1)
    assert skip_geo is False
    assert reason_geo == "geo_update"
    assert esc_geo is True

    # 4. Reconciler cross-check: corrupt far-future _prompt_invariant_alert_ts must NOT silence ntfy alerts forever
    reconciler = AutonomousAIReconciler(mode="shadow", workspace_dir=str(tmp_path), notify_enabled=True)
    reconciler.ntfy_topic_error = "test-err"
    reconciler._prompt_invariant_alert_ts = {"auto_cryptotrade_executor:PROMPT_NUMERIC_HYGIENE": t1 + 86400.0}
    sent_alerts: list[str] = []
    with (
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.time.time", return_value=t1),
        patch(
            "orchestratorOS.supervisor.autonomous_ai_reconciler.send_supervisor_ntfy_http",
            side_effect=lambda title, *_a, **_k: sent_alerts.append(title) or True,
        ),
    ):
        viols = reconciler._validate_runtime_prompt_invariants(
            s0,
            "LIVE TELEMETRY SNAPSHOT:\n### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n  * Live Tradable Spot Instruments:\n    - [binance] BTCUSDC: free_BTC=6e-05 ($3.70 USD), px=60000.0\n",
            None,
            topic_key="auto_cryptotrade_executor",
            min_usd=10.0,
        )
    assert viols
    assert len(sent_alerts) == 1
    assert reconciler._prompt_invariant_alert_ts["auto_cryptotrade_executor:PROMPT_NUMERIC_HYGIENE"] == pytest.approx(t1)

    # 5. technical_repair_ssot cross-check: corrupt far-future resource watchdog last_run must NOT emit stale offenders
    with (
        patch("orchestratorOS.lib.technical_repair_ssot.time.time", return_value=t1),
        patch(
            "orchestratorOS.lib.technical_repair_ssot.OsResourcesWatchdogStateStore.inspect_workspace",
            return_value=(
                None,
                {"last_run": t1 + 7200.0, "tracked": {"bot.py": {"high": 5, "alerted": True, "last_reasons": ["rss"]}}},
                0.0,
            ),
        ),
        patch("orchestratorOS.lib.technical_repair_ssot.audit_llm_model_catalog_and_binaries", return_value={}),
    ):
        sys_tel = gather_system_and_vpn_telemetry(str(tmp_path), base_resources={})
    assert "resource_watchdog_offenders" not in sys_tel


def test_pass29_delta_open_lots_entry_px_tca_future_ob_and_rth_bar_invariants() -> None:
    """Pass 29 pure invariants and dependent cross-checks:
    1. prompt_delta_evaluator hashes open_lots using entry_px (not only legacy price) and skips '0' ts shadowing.
    2. OpenLimitOrdersTcaEvaluator rejects far-future created_ts (no fake 0.0m), skips '0' _ob_raw_ts shadowing,
       and flags far-future _ob_ts as [ob_stale] even when now_ts=None.
    3. EquityRthSessionPolicy treats far-future bar timestamps as stale in evaluate_post_rth_override & prune_stale_short_metrics.
    """
    import time as _time
    from intelligence.sentiment.evaluators.asset_session_policy import EquityRthSessionPolicy
    from intelligence.sentiment.evaluators.tca_risk_evaluator import enrich_open_limit_orders_tca

    t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()

    # 1a. Pure invariant + warm-turn cross-check: open_lots entry_px rotation triggers SHOW_NEW even with identical qty
    s0 = _make_rich_sensors(t0)
    s0.portfolio_summary["recent_orders"]["BTCUSDC"]["open_lots"] = [
        {"qty": 0.010, "entry_px": 59000.0},
    ]
    s0.sentiment_advisor["ts"] = "0"
    s0.sentiment_advisor["timestamp"] = t0 - 1200.0
    s0.geopolitical_threat["ts"] = 0
    s0.geopolitical_threat["timestamp"] = t0 - 1800.0
    p0 = evaluate_prompt_delta_plan(s0, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="cid-p29")
    assert p0.mode == "FULL_KEYFRAME"

    t1 = t0 + 240.0
    s1 = _make_rich_sensors(t1, anchor_ts=t0)
    s1.portfolio_summary["recent_orders"]["BTCUSDC"]["open_lots"] = [
        {"qty": 0.010, "entry_px": 60450.0},
    ]
    s1.sentiment_advisor["ts"] = "0"
    s1.sentiment_advisor["timestamp"] = t0 - 600.0
    s1.geopolitical_threat["ts"] = 0
    s1.geopolitical_threat["timestamp"] = t0 - 900.0
    p1 = evaluate_prompt_delta_plan(
        s1, asset_scope="crypto", now_ts=t1, is_warm_resume=True, prev_state=p0.next_state, conversation_id="cid-p29"
    )
    assert p1.recent_order_actions["BTCUSDC"] == "SHOW_NEW"
    assert p1.block_actions["recent_orders"] == "SHOW_NEW"
    assert p1.block_actions["sentiment_advisor_summary"] == "SHOW_NEW"
    assert p1.block_actions["geopolitical_summary"] == "SHOW_NEW"

    # 1b. Cross-check: unchanged entry_px + unchanged fallback timestamps omit cleanly on warm turn
    t2 = t1 + 240.0
    s2 = copy.deepcopy(s1)
    s2.evaluated_at_ts = t2
    p2 = evaluate_prompt_delta_plan(
        s2, asset_scope="crypto", now_ts=t2, is_warm_resume=True, prev_state=p1.next_state, conversation_id="cid-p29"
    )
    assert p2.recent_order_actions["BTCUSDC"] == "OMIT"
    assert p2.block_actions["sentiment_advisor_summary"] == "OMIT"
    assert p2.block_actions["geopolitical_summary"] == "OMIT"

    # 2. TCA pure invariants + dependent cross-check
    prices_tca = {"BTCUSDC": {"price": 60500.0, "vol_1h_pct": 1.0}}
    micro_zero_shadow = {
        "BTCUSDC": {
            "best_bid": 60495.0,
            "best_ask": 60505.0,
            "ask_wall_px": 60700.0,
            "ask_wall_usd": 200_000.0,
            "ask_depth_usd": 400_000.0,
            "_ob_raw_ts": "0",
            "_ob_ts": t0 - 120.0,
        }
    }
    orders_corrupt = [
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "side": "SELL",
            "price": 60900.0,
            "created_ts": t0 + 7200.0,
            "age_min": 99.0,
            "age": "1.6h",
        }
    ]
    enrich_open_limit_orders_tca(orders_corrupt, prices_tca, micro_zero_shadow, now_ts=t0, ob_stale_sec=30.0)
    assert "age_min" not in orders_corrupt[0]
    assert "age" not in orders_corrupt[0]
    assert orders_corrupt[0].get("ob_flag") == "[ob_stale]"
    assert orders_corrupt[0].get("ob_age_s") == pytest.approx(120.0)
    assert "recommended_front_run_px" not in orders_corrupt[0]

    # Far-future _ob_ts flagged as [ob_stale] even when now_ts=None
    now_wall = _time.time()
    micro_future_wall = {
        "BTCUSDC": {
            "best_bid": 60495.0,
            "best_ask": 60505.0,
            "ask_wall_px": 60700.0,
            "ask_wall_usd": 200_000.0,
            "ask_depth_usd": 400_000.0,
            "_ob_ts": now_wall + 7200.0,
        }
    }
    orders_wall = [{"venue": "binance", "symbol": "BTCUSDC", "side": "SELL", "price": 60900.0}]
    enrich_open_limit_orders_tca(orders_wall, prices_tca, micro_future_wall, now_ts=None, ob_stale_sec=30.0)
    assert orders_wall[0].get("ob_flag") == "[ob_stale]"
    assert "recommended_front_run_px" not in orders_wall[0]

    # Cross-check: valid created_ts + fresh _ob_ts behind "_ob_raw_ts": "0" computes age & front-run cleanly
    micro_fresh = dict(micro_zero_shadow["BTCUSDC"], _ob_ts=t0 - 5.0)
    orders_ok = [{"venue": "binance", "symbol": "BTCUSDC", "side": "SELL", "price": 60900.0, "created_ts": t0 - 900.0}]
    enrich_open_limit_orders_tca(orders_ok, prices_tca, {"BTCUSDC": micro_fresh}, now_ts=t0, ob_stale_sec=30.0)
    assert orders_ok[0]["age_min"] == pytest.approx(15.0)
    assert orders_ok[0]["age"] == "15.0m"
    assert "ob_flag" not in orders_ok[0]
    assert orders_ok[0].get("wall_queue_pos") == "BEHIND_ASK_WALL"

    # 3. EquityRthSessionPolicy pure invariant + cross-check for far-future bar timestamps
    pol = EquityRthSessionPolicy()
    fut_ms = int((t0 + 3600.0) * 1000)
    fresh_ms = int((t0 - 60.0) * 1000)
    assert pol._is_series_tail_stale_ms(fut_ms, t0) is True
    assert pol._is_series_tail_stale_ms(fresh_ms, t0) is False

    ser_fut = [[int((t0 - 3600.0) * 1000), 100.0], [fut_ms, 101.0]]
    m24_fut = {"chg_1m_pct": 0.4, "chg_5m_pct": 0.6, "chg_15m_pct": 0.9, "chg_24h_pct": 1.0}
    entry_fut = {"slope_90s": 0.2, "slope_3_7m": 0.15, "gradient_recent_fast": 0.1, "chg_24h_pct": 1.0}
    _, m24_after, _, replaced = pol.evaluate_post_rth_override(ser_fut, m24_fut, 101.0, t0, entry=entry_fut)
    assert replaced is False
    assert "chg_1m_pct" not in m24_after and "chg_5m_pct" not in m24_after and "chg_15m_pct" not in m24_after
    pol.prune_stale_short_metrics(entry_fut, m24_after, ser_fut, t0)
    assert "slope_90s" not in entry_fut and "slope_3_7m" not in entry_fut and "gradient_recent_fast" not in entry_fut

    # Cross-check: fresh bar retains short metrics and short slopes
    ser_fresh = [[int((t0 - 3600.0) * 1000), 100.0], [fresh_ms, 101.0]]
    m24_fresh = {"chg_1m_pct": 0.4, "chg_5m_pct": 0.6, "chg_15m_pct": 0.9, "chg_24h_pct": 1.0}
    entry_fresh = {"slope_90s": 0.2, "slope_3_7m": 0.15, "gradient_recent_fast": 0.1, "chg_24h_pct": 1.0}
    _, m24_f_after, _, _ = pol.evaluate_post_rth_override(ser_fresh, m24_fresh, 101.0, t0, entry=entry_fresh)
    assert "chg_1m_pct" in m24_f_after and "chg_15m_pct" in m24_f_after
    pol.prune_stale_short_metrics(entry_fresh, m24_f_after, ser_fresh, t0)
    assert entry_fresh.get("slope_90s") == pytest.approx(0.2)
    assert entry_fresh.get("slope_3_7m") == pytest.approx(0.15)


def test_phase2_topic_memory_noise_diet_and_crypto_prompt_deduplication(tmp_path) -> None:
    """Verify Phase 2 prompt optimization: compact topic memory, clickbait news filter, Section 1/2/3 noise diet, and zero invariant violations."""
    import json
    from intelligence.macro.lexicon_ssot import is_off_topic_general_news_title
    from intelligence.sentiment.evaluators.long_horizon_evaluator import format_long_horizon_section_lines
    from orchestratorOS.agy.topics import _compact_history_entry_summary, format_topic_history_prefix

    # 1. Topic memory compaction strips redundant HOLD:* tokens on actionable turns and single-HOLD turns
    act_raw = (
        "trade=BUY:BTCUSDC, HOLD:TAOUSDC, HOLD:ARBUSDC, HOLD:HYPEUSDC, HOLD:SPCXxUSD; "
        + "summary=" + ("A" * 240)
    )
    act_cmp = _compact_history_entry_summary(act_raw)
    assert "trade=BUY:BTCUSDC;" in act_cmp
    assert "HOLD:" not in act_cmp
    assert len(act_cmp.split("summary=", 1)[1]) <= 180

    hold_raw = "trade=HOLD:BTCUSDC, HOLD:TAOUSDC, HOLD:ARBUSDC; summary=Quiet range, waiting for VAL pullback."
    hold_cmp = _compact_history_entry_summary(hold_raw)
    assert hold_cmp.startswith("trade=HOLD; summary=")
    assert "HOLD:BTCUSDC" not in hold_cmp

    # Non-trading entries pass through intact (with bounded summary)
    assert _compact_history_entry_summary("SRE check: all services healthy") == "SRE check: all services healthy"

    reg_path = tmp_path / "topic_reg.json"
    reg_path.write_text(
        json.dumps({
            "auto_cryptotrade_executor": {
                "rolling_history": [
                    {"utc": "2026-12-02 10:00 UTC", "summary": act_raw},
                    {"utc": "2026-12-02 10:06 UTC", "summary": hold_raw},
                ]
            }
        }),
        encoding="utf-8",
    )
    hist_prefix = format_topic_history_prefix("auto_cryptotrade_executor", registry_path=str(reg_path))
    assert "trade=BUY:BTCUSDC;" in hist_prefix
    assert "HOLD:TAOUSDC" not in hist_prefix
    assert "trade=HOLD;" in hist_prefix

    # 2. First-person financial advice clickbait filter fires before generic finance keywords
    assert is_off_topic_general_news_title(
        "I have a $700,000 investment account. My adviser wants me to sell my mutual funds and start tax-loss harvesting. Is that wise?"
    ) is True
    assert is_off_topic_general_news_title("Fed cuts interest rates by 25 bps amid cooling inflation") is False
    assert is_off_topic_general_news_title("Bitcoin ETF inflows top $400M as BTC holds support") is False

    # 3. Long-Horizon table omits 3y Range and Swings columns on crypto scope, retains full columns on equities scope
    lh_snap = {
        "months": 36,
        "items": {
            "BTCUSDC": {
                "price": 60500.0,
                "ytd_pct": 12.5,
                "chg_30d_pct": 4.2,
                "chg_90d_pct": -3.1,
                "low_52w": 45000.0,
                "high_52w": 74000.0,
                "pos_52w_pct": 53.4,
                "low_3y": 25000.0,
                "high_3y": 74000.0,
                "pos_3y_pct": 72.4,
                "dist_ma50_pct": 1.8,
                "dist_ma200_pct": 8.4,
                "major_swings": [{"type": "high", "date": "2026-03-14", "price": 74000.0}],
            }
        },
    }
    lh_crypto = "\n".join(format_long_horizon_section_lines(lh_snap, asset_scope="crypto"))
    lh_eq = "\n".join(format_long_horizon_section_lines(lh_snap, asset_scope="equities"))
    assert "52w Range (Pos52w)" in lh_crypto and "vs MA200" in lh_crypto
    assert "3y Range (Pos)" not in lh_crypto and "Swings (3y" not in lh_crypto
    assert "3y Range (Pos)" in lh_eq and "Swings (3y" in lh_eq

    # 4. Full crypto prompt Section 1/2/3 deduplication, noise diet, and invariant cleanliness
    t0 = datetime(2026, 12, 2, 14, 0, 0, tzinfo=ZoneInfo("Europe/Bucharest")).timestamp()
    sensors = _make_rich_sensors(t0)
    sensors.geopolitical_threat["risk_score"] = 0.25
    sensors.geopolitical_threat["summary"] = "Routine diplomatic note " + ("x" * 340)
    sensors.breaking_news.append({
        "title": "I have a $700,000 investment account. My adviser wants me to sell my mutual funds and start tax-loss harvesting. Is that wise?",
        "ts": t0 - 120.0,
    })
    sensors.long_horizon = lh_snap
    sensors.portfolio_summary["recent_ai_intents"] = [
        {"intent_id": f"i{k}", "symbol": "BTCUSDC", "side": "BUY", "status": "SKIPPED", "reason": f"r{k}"}
        for k in range(8)
    ]
    sensors.portfolio_summary["recent_orders"]["ADAUSDC"] = {
        "last_action_side": "SELL",
        "last_action_actor": "ai",
        "last_sell": {"price": 0.41, "qty": 100.0, "ts_ms": round((t0 - 3600.0) * 1000.0)},
    }
    sensors.prices_and_trends["BTCUSDC"].update({
        "chg_1m_pct": 0.05,
        "chg_3m_pct": 0.11,
        "chg_5m_pct": 0.18,
        "chg_15m_pct": 0.32,
        "chg_30m_pct": 0.44,
        "chg_1h_pct": 0.85,
        "chg_3h_pct": 1.02,
        "chg_6h_pct": 1.25,
        "chg_12h_pct": -0.20,
        "recent_tape_15m": ["-15m:60300", "-5m:60400", "now:60500"],
        "low_15m": 60300.0,
        "high_15m": 60550.0,
        "pos_15m_pct": 80.0,
        "session_extremes": {"asia": [59800.0, 60800.0], "ldn": [60000.0, 60700.0]},
        "swing_low_px": 58000.0,
        "swing_high_px": 62000.0,
        "rally_from_swing_low_pct": 4.31,
        "pullback_from_swing_high_pct": -2.42,
        "recent_swings_7d": [-3.1, 4.3],
        "avg_swing_amp_7d_pct": 3.7,
        "vel_90s_pct_min": 0.015,
        "accel_90s_pct_min2": 0.004,
        "kalman_vel": 0.008,
        "kalman_vel_std": 0.02,
    })
    sensors.microstructure["BTCUSDC"]["cvd_15m_base"] = 0.82

    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    p1 = evaluate_prompt_delta_plan(sensors, asset_scope="crypto", now_ts=t0, is_warm_resume=False, conversation_id="p2-cid")
    cold_txt = build_supervisor_prompt(sensors, logs, compact_rules=False, delta_plan=p1)

    # Section 1 deduplication & caps
    assert "Hyperliquid Spot/Perp Equity Summary" not in cold_txt
    assert "ADAUSDC Last Action=" not in cold_txt
    assert "reason=r7" in cold_txt and "reason=r4" in cold_txt and "reason=r0" not in cold_txt and "reason=r3" not in cold_txt

    # Section 2 noise diet
    assert "Cross-Market US Equities Telemetry" not in cold_txt
    assert "tax-loss harvesting" not in cold_txt
    assert "Routine diplomatic note " in cold_txt and ("x" * 260) not in cold_txt
    assert "3y Range (Pos)" not in cold_txt

    # Section 3 micro-noise diet
    assert "15m=+0.32% 1h=+0.85% 6h=+1.25% 24h=-0.50%" in cold_txt
    for omitted_tok in (
        "1m=+0.05%", "3m=+0.11%", "5m=+0.18%", "30m=+0.44%", "3h=+1.02%", "12h=-0.20%",
        "tape_15m=", "15m_range=", "pos_15m=", "sessions(", "swings_7d=", "kalman_vel=",
        "bid_depth=", "ask_depth=", "buy_v=", "sell_v=", "+0.82 BTC",
    ):
        assert omitted_tok not in cold_txt, f"Unexpected noisy token kept in prompt: {omitted_tok}"
    assert "avg_amp=3.7%" in cold_txt
    assert "kinematics(" in cold_txt
    assert "depth_1pct=" in cold_txt
    assert "cvd_15m=+$50.0K" in cold_txt
    assert audit_rendered_prompt_text(cold_txt) == []

    # Elevated geopolitical risk (>= 0.6) preserves full summary without 240-char truncation
    sensors_hi_geo = copy.deepcopy(sensors)
    sensors_hi_geo.geopolitical_threat["risk_score"] = 0.75
    sensors_hi_geo.geopolitical_threat["summary"] = "Major escalation alert " + ("Z" * 300)
    hi_txt = build_supervisor_prompt(sensors_hi_geo, logs, compact_rules=False)
    assert ("Z" * 300) in hi_txt
