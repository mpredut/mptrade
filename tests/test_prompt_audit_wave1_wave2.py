"""Regression tests for AI prompt audit Wave 1 (P0) and Wave 2 (P1) fixes.

Covers:
- P0.1: In-memory weekly_bars hydration from bar_archive, active_ai_trade_plans + binance_cycles support,
        and event-driven Charts_12m decoupling from G2 long_horizon cadence.
- P0.2: Headless stateless prompt alignment (no workspace tools / chart_view / thread rules on qwen_cli),
        updated QWEN_CLI_HEADLESS_SYSTEM_PROMPT, ui_turn_pending bypass of stateless primary_route,
        and high_effort / extreme escalation propagation on qwen_cli -> agy fallback.
- P0.3: Equities kinematics header alignment to live RTH vel_90s/5m, acc_90s/5m, kalman_z (+ 15m fallback).
- P0.4: Equities WARM Price_Alerts phantom-tag elimination, deterministic now_ts propagation in equity
        staleness tags, and SSOT [stale]/[market_closed] tags in Cross-Market US Equities table.
- P1.1: Hard annual-low loss SELL breaker thresholds (Pos52w<=20%, conf>=0.92, urgency="HIGH") in prompts.
- P1.2: 30m by=BOT flip cooldown clarity in prompt and accurate <30m rejection reason in ai_survival_guard.
- P1.3: Concrete numeric limit_price in JSON schema, venue default fee fallback for resilient T212
        crossing LIMIT, and omission of stale order_ttl_sec on DAY-validity venues (t212).
- P1.4: Scoped operator_regime_note ([GLOBAL]/[CRYPTO]/[EQUITIES] + safe symbol-prefix inference)
        across collector, delta evaluator, Section 0, and Section 2.
- P1.5: Uniform concise English requirement in JSON summary & thesis while keeping Part 1 in Romanian.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from botcore import topic_spec
from intelligence.macro_sentiment_ssot import (
    TelemetrySensorSnapshot,
    load_cached_long_horizon_snapshot,
)
from intelligence.sentiment.collectors.long_horizon_collector import (
    load_hydrated_long_horizon_snapshot,
)
from intelligence.sentiment.evaluators.long_horizon_evaluator import (
    evaluate_symbol_long_horizon,
    format_conditional_12m_ascii_charts,
    parse_operator_regime_note_text,
    resolve_operator_regime_note_for_scope,
)
from intelligence.sentiment.evaluators.prompt_delta_evaluator import evaluate_prompt_delta_plan
from intelligence.sentiment.llm_client import LlmClient
from intelligence.sentiment.qwen_cli_runner import QWEN_CLI_HEADLESS_SYSTEM_PROMPT
from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
from orchestratorOS.supervisor import prompt_sections
from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler
from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
from providers.ai_survival_guard import evaluate_ai_ping_pong_guard
from providers.base import MarketDataProvider
from providers.intent_execution import resolve_intent_execution_price

_LOGS = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
_T0 = datetime(2026, 12, 2, 16, 0, 0, tzinfo=timezone.utc).timestamp()


def _make_daily_bars(start_dt: datetime, closes: list[float]) -> list[list[float]]:
    out: list[list[float]] = []
    for idx, c in enumerate(closes):
        ts_ms = (start_dt + timedelta(days=idx)).timestamp() * 1000.0
        out.append([ts_ms, c * 0.998, c * 1.01, c * 0.99, c, 1000.0])
    return out


def test_p0_1_hydrate_weekly_bars_active_ai_plans_binance_cycles_and_event_driven_warm_charts(tmp_path: Path) -> None:
    start = datetime(2025, 12, 1, tzinfo=timezone.utc)
    btc_bars = _make_daily_bars(start, [95000.0 - i * 100.0 for i in range(320)] + [55100.0] + [59900.0] * 44)
    tao_bars = _make_daily_bars(start, [150.0 + i * 0.6 for i in range(330)] + [320.0] * 35)

    ev_btc = evaluate_symbol_long_horizon("BTCUSDC", btc_bars, months=12, now_ts=_T0, include_bars=False)
    ev_tao = evaluate_symbol_long_horizon("TAOUSDC", tao_bars, months=12, now_ts=_T0, include_bars=False)
    assert ev_btc is not None and ev_tao is not None
    ev_btc["bar_archive"] = "cache_ohlc_bars_1d_BTCUSDC.json"
    ev_tao["bar_archive"] = "cache_ohlc_bars_1d_TAOUSDC.json"

    cdb = tmp_path / "cachedb"
    (cdb / "macro").mkdir(parents=True)
    (cdb / "prices").mkdir(parents=True)
    (cdb / "macro" / "long_horizon_collect.json").write_text(
        json.dumps({"ts": _T0 - 60.0, "months": 12, "horizon_label": "1y", "items": {"BTCUSDC": ev_btc, "TAOUSDC": ev_tao}}),
        encoding="utf-8",
    )
    (cdb / "prices" / "cache_ohlc_bars_1d_BTCUSDC.json").write_text(json.dumps({"bars": btc_bars}), encoding="utf-8")
    (cdb / "prices" / "cache_ohlc_bars_1d_TAOUSDC.json").write_text(json.dumps({"bars": tao_bars}), encoding="utf-8")

    # Default load preserves slim snapshot; load_hydrated_long_horizon_snapshot populates weekly_bars in memory
    raw_snap = load_cached_long_horizon_snapshot(str(cdb))
    assert raw_snap is not None and "weekly_bars" not in raw_snap["items"]["BTCUSDC"]
    hyd_snap = load_hydrated_long_horizon_snapshot(str(cdb))
    assert hyd_snap is not None
    assert len(hyd_snap["items"]["BTCUSDC"]["weekly_bars"]) >= 50
    assert len(hyd_snap["items"]["TAOUSDC"]["weekly_bars"]) >= 50

    prices = {
        "BTCUSDC": {"price": 59900.0, "chg_24h_pct": -1.0},
        "TAOUSDC": {"price": 320.0, "chg_24h_pct": 1.0},
    }
    # binance_cycles PnL + active_ai_trade_plans SSOT key both trigger conditional 12m charts
    ps_bn = {
        "tradable_positions": [
            {"venue": "binance", "symbol": "TAOUSDC", "free_base": 5.0, "value_usd": 1600.0, "price": 320.0},
        ],
        "binance_cycles": {"TAOUSDC": {"pnl_vs_avg_pct": -2.4, "avg_cost_px": 328.0}},
        "active_ai_trade_plans": [
            {"symbol": "TAOUSDC", "side": "BUY", "invalidation_px": 314.0, "target_px": 360.0},
        ],
    }
    chart_txt = "\n".join(
        format_conditional_12m_ascii_charts(hyd_snap, portfolio_summary=ps_bn, prices_and_trends=prices, asset_scope="crypto")
    )
    assert "[TAOUSDC | pnl=-2.4%, near_inv=$314.00]" in chart_txt
    assert "=== TAOUSDC (1w," in chart_txt

    # Event-driven WARM turn: initially healthy TAOUSDC has no chart; when it goes underwater on Turn 2,
    # Charts_12m wakes immediately (SHOW_NEW) even while G2 long_horizon table stays OMIT!
    ps_healthy = {
        "tradable_positions": [
            {"venue": "binance", "symbol": "TAOUSDC", "free_base": 5.0, "value_usd": 1600.0, "price": 320.0, "avg_cost_px": 250.0},
        ],
    }
    s1 = TelemetrySensorSnapshot(evaluated_at_ts=_T0, prices_and_trends=prices, long_horizon=hyd_snap, portfolio_summary=ps_healthy)
    p1 = evaluate_prompt_delta_plan(s1, asset_scope="crypto", now_ts=_T0, is_warm_resume=False, conversation_id="ch-1")
    cold_txt = build_supervisor_prompt(s1, _LOGS, spec=topic_spec("auto_cryptotrade_executor"), compact_rules=False, delta_plan=p1)
    assert "12-Month Annual Support Charts" not in cold_txt

    s2 = TelemetrySensorSnapshot(evaluated_at_ts=_T0 + 300.0, prices_and_trends=prices, long_horizon=hyd_snap, portfolio_summary=ps_bn)
    p2 = evaluate_prompt_delta_plan(s2, asset_scope="crypto", now_ts=_T0 + 300.0, is_warm_resume=True, prev_state=p1.next_state, conversation_id="ch-1")
    assert p2.action_for("long_horizon") == "OMIT"
    assert p2.action_for("annual_support_charts") == "SHOW_NEW"
    warm_txt = build_supervisor_prompt(s2, _LOGS, spec=topic_spec("auto_cryptotrade_executor"), compact_rules=True, delta_plan=p2)
    assert "12-Month Annual Support Charts [NEW]" in warm_txt
    assert "=== TAOUSDC (1w," in warm_txt
    assert "Multi-Month & Annual Structure" not in warm_txt


def test_p0_2_headless_prompt_alignment_ui_turn_bypass_and_fallback_escalation(tmp_path: Path, monkeypatch) -> None:
    # 1. System prompt no longer contradicts 2-part Markdown+JSON format with "JSON-only"
    assert "JSON-only" not in QWEN_CLI_HEADLESS_SYSTEM_PROMPT
    assert "exact output format requested by the user prompt" in QWEN_CLI_HEADLESS_SYSTEM_PROMPT

    # 2. stateless_headless=True strips workspace tool/chart_view/thread-chat clauses while stateful retains them
    start = datetime(2025, 12, 1, tzinfo=timezone.utc)
    ev_btc = evaluate_symbol_long_horizon("BTCUSDC", _make_daily_bars(start, [60000.0] * 40), months=12, now_ts=_T0)
    snap = TelemetrySensorSnapshot(
        evaluated_at_ts=_T0,
        long_horizon={"ts": _T0 - 60.0, "months": 12, "horizon_label": "1y", "items": {"BTCUSDC": ev_btc}},
    )
    headless = build_supervisor_prompt(snap, _LOGS, spec=topic_spec("auto_cryptotrade_executor"), stateless_headless=True)
    assert "FULL READ ACCESS" not in headless
    assert "verify_tools/chart_view.py" not in headless
    assert "INTERACTIVE THREAD RULES" not in headless
    assert "STATELESS DECISION RULES" in headless

    stateful = build_supervisor_prompt(snap, _LOGS, spec=topic_spec("auto_cryptotrade_executor"), stateless_headless=False)
    assert "FULL READ ACCESS" in stateful
    assert "verify_tools/chart_view.py" in stateful
    assert "INTERACTIVE THREAD RULES" in stateful

    # 3. ui_turn_pending=True bypasses stateless qwen_cli primary route to stateful agy thread
    fake_qwen = tmp_path / "qwen"
    fake_qwen.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_qwen.chmod(0o755)
    monkeypatch.setenv("QWEN_CLI_BIN", str(fake_qwen))
    monkeypatch.setenv("QWEN_CLI_AUTH_TYPE", "qwen-subscription")
    monkeypatch.setenv("QWEN_CLI_MODELS", "qwen4-max")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("LLM_HIGH_STAKE_MODEL", "gemini-4-neon-high")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)

    captured: list[dict] = []

    class _MockAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = ("gemini-4-neon-medium", "claude-sonnet-5-5-medium")
        last_model_used = "gemini-4-neon-medium"

        def query_json(self, prompt, **kwargs):
            captured.append({"prompt": prompt, "kwargs": dict(kwargs)})
            return {"summary": "HOLD", "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.0, "thesis": "flat"}]}

    sys_dir = tmp_path / "cachedb" / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    (sys_dir / "llm_quota_status.json").write_text(
        json.dumps({"available_credits": 100.0, "buckets": {"gemini-4-neon-high": 0.9, "gemini-4-neon-medium": 0.9}}),
        encoding="utf-8",
    )
    rec = AutonomousAIReconciler(
        workspace_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cachedb"),
        mode="shadow",
        gemini_auditor=_MockAuditor(),
        notify_enabled=False,
    )
    sensors = SimpleNamespace(
        evaluated_at_ts=_T0,
        prices_and_trends={"BTCUSDC": {"price": 60000.0}},
        portfolio_summary={"positions": []},
        microstructure={},
        geopolitical_threat={},
        sentiment_advisor={},
        source_timestamps={},
    )
    # Normal cycle -> qwen_cli with stateless_headless prompt AND escalate_high_effort forwarded for fallback
    rec.synthesize_and_diagnose(sensors, _LOGS, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, ui_turn_pending=False)
    assert captured[-1]["kwargs"]["model"] == "qwen_cli:qwen4-max"
    assert captured[-1]["kwargs"]["allow_cli_fallback"] is True
    assert captured[-1]["kwargs"]["escalate_high_effort"] is True
    assert "STATELESS DECISION RULES" in captured[-1]["prompt"]

    # Pending Web UI turn -> bypasses qwen_cli completely, stays stateful, uses INTERACTIVE THREAD RULES
    rec.synthesize_and_diagnose(sensors, _LOGS, topic_key="auto_cryptotrade_executor", escalate_high_effort=False, ui_turn_pending=True)
    assert not str(captured[-1]["kwargs"].get("model") or "").startswith("qwen_cli:")
    assert "INTERACTIVE THREAD RULES" in captured[-1]["prompt"]

    # 4. LlmClient._resolve_agy_cli_fallback_model preserves high-effort escalation on qwen_cli failure
    client = LlmClient(model="gemini-4-neon-medium", fallback_models=("gemini-4-neon-medium",))
    q_snap = {"available_credits": 100.0, "buckets": {"gemini-4-neon-high": 0.85, "gemini-4-neon-medium": 0.85}}
    fb_high = client._resolve_agy_cli_fallback_model(
        base_cli_model="gemini-4-neon-medium",
        quota_snapshot=q_snap,
        escalate_high_effort=True,
        now=_T0,
    )
    assert fb_high == "gemini-4-neon-high"


def test_p0_4_equities_warm_no_phantom_price_alerts_and_cross_market_stale_tags(monkeypatch) -> None:
    # Crypto-only price watcher alert must NOT create a phantom Price_Alerts tag in equities WARM
    sensors = TelemetrySensorSnapshot(
        evaluated_at_ts=_T0,
        price_watcher_alerts={
            "window_hours": 24.0,
            "alerts": [{"symbol": "BTC", "direction": "RISE", "pct": 4.2, "tier": 1, "ts": _T0 - 600.0}],
        },
    )
    p1 = evaluate_prompt_delta_plan(sensors, asset_scope="equities", now_ts=_T0, is_warm_resume=False, conversation_id="eq-pw")
    assert "price_watcher_alerts" not in p1.next_state.get("blocks", {})
    p2 = evaluate_prompt_delta_plan(sensors, asset_scope="equities", now_ts=_T0 + 300.0, is_warm_resume=True, prev_state=p1.next_state, conversation_id="eq-pw")
    warm_eq = build_supervisor_prompt(sensors, _LOGS, spec=topic_spec("auto_sharetrade_executor"), compact_rules=True, delta_plan=p2)
    assert "Price_Alerts" not in warm_eq

    # Cross-market US equities table attaches SSOT [stale]/[market_closed] tag using explicit now_ts
    seen_ts: list[float] = []

    def _fake_rth(ts_v):
        seen_ts.append(ts_v)
        return False

    monkeypatch.setattr(prompt_sections, "is_us_rth_open", _fake_rth)
    tbl = "\n".join(
        prompt_sections._format_cross_market_equities_table(
            {"SPCX_US_EQ": {"price": 139.0, "quote_source": "t212_live", "quote_age_min": 45.0}},
            scope_s="equities",
            now_ts=_T0,
        )
    )
    assert "t212_live (45m[market_closed])" in tbl
    assert seen_ts == [_T0]

    # _build_market_price_symbol_record propagates explicit now_ts instead of wall clock
    seen_ts.clear()
    rec = prompt_sections._build_market_price_symbol_record(
        "SPCX_US_EQ",
        {"price": 139.0, "quote_source": "t212_live", "quote_age_min": 45.0},
        [],
        btc_entry=None,
        obs_syms=set(),
        compact_observe_only=False,
        active_symbols=None,
        now_ts=_T0,
    )
    assert "[market_closed]" in rec["eq_qmeta_sfx"]
    assert seen_ts == [_T0]


def test_p1_1_p1_2_p1_3_p1_5_prompt_gateway_and_guard_alignment() -> None:
    # P1.1 & P1.2 & P1.3 & P1.5 in COLD + WARM prompts
    snap = TelemetrySensorSnapshot(evaluated_at_ts=_T0)
    for topic, exp_lim in (("auto_cryptotrade_executor", '"limit_price": 59200.0'), ("auto_sharetrade_executor", '"limit_price": 150.5')):
        cold = build_supervisor_prompt(snap, _LOGS, spec=topic_spec(topic), compact_rules=False)
        warm = build_supervisor_prompt(snap, _LOGS, spec=topic_spec(topic), compact_rules=True)
        assert 'urgency:"HIGH"' in cold
        if topic == "auto_sharetrade_executor":
            assert "conf>=0.92" in cold
            assert "Pos52w<=20%" in cold and "Pos52w<=20%-loss-SELL(conf>=0.92+HIGH)" in warm
        else:  # crypto lanes: a loss exit is the stop-loss lane, never confidence-gated
            assert "confidence>=0.9" in cold
            assert "Code sells at a loss only lots you bought, once a closed bar confirms their stop" in cold
            assert "loss-SELL(conf" not in warm
        assert "30m `by=BOT`" not in cold and "30m-BOT" not in warm  # flip cooldown minutes are deterministic, out of the prompt
        assert exp_lim in cold and exp_lim in warm
        assert "concise English" in cold and "concise English rationale" in cold
        assert "concise English in `summary`/`thesis`" in warm
        assert "Concise Markdown in **Romanian**" in warm

    # P1.2: by=BOT flip cooldown error message reports <30m (not <120m)
    ok_bot, rsn_bot, m_bot = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_sell", "order_type": "LIMIT"},
        [],
        symbol="BTCUSDC",
        venue="binance",
        decision="SELL",
        price=60000.0,
        spot_price=60000.0,
        now_ts=_T0,
        flip_cooldown_min=120.0,
        recent_bot_fill={"side": "BUY", "ts": _T0 - 600.0, "price": 60000.0},
    )
    assert ok_bot is False
    assert "by=BOT, dt=10.0m<30m" in rsn_bot
    assert m_bot["flip_cooldown_min"] == pytest.approx(30.0)

    # P1.3: T212 default fee fallback enables resilient crossing LIMIT and omits stale order_ttl_sec
    assert MarketDataProvider.uses_day_order_validity("t212") is True
    assert MarketDataProvider.uses_day_order_validity("binance") is False
    t212_intent = {"order_type": "LIMIT", "limit_price": 140.20, "urgency": "NORMAL", "venue": "t212"}
    ok_t, px_t, is_lim_t = resolve_intent_execution_price(
        t212_intent,
        intent_id="t212_cross",
        decision="BUY",
        symbol="SPCX_US_EQ",
        live_price=140.0,
        now_ts=_T0,
        venue="t212",
        fee_spec={},  # simulates missing/stale cache_fee_schedule.json
    )
    assert ok_t is True and is_lim_t is True
    assert px_t == pytest.approx(140.20)
    assert t212_intent["post_only"] is False
    assert "order_ttl_sec" not in t212_intent


def test_p1_4_scoped_operator_regime_note_isolates_crypto_and_equities() -> None:
    note_txt = (
        "TTL: 14d\n"
        "[GLOBAL]\n"
        "FOMC week: keep 20% cash buffer.\n"
        "[CRYPTO]\n"
        "BTC: Buy dips near $56,000.\n"
        "SPCXxUSD: High-conviction hold (Kraken SELL-only).\n"
        "[EQUITIES]\n"
        "NVDA_US_EQ: Trim into earnings.\n"
    )
    parsed_all = parse_operator_regime_note_text(note_txt, mtime_ts=_T0 - 60.0, now_ts=_T0)
    assert parsed_all is not None
    crypto_note = resolve_operator_regime_note_for_scope(parsed_all, "crypto")
    eq_note = resolve_operator_regime_note_for_scope(parsed_all, "equities")
    assert crypto_note is not None and eq_note is not None
    assert "FOMC week" in crypto_note["text"] and "BTC:" in crypto_note["text"] and "SPCXxUSD:" in crypto_note["text"]
    assert "NVDA_US_EQ:" not in crypto_note["text"]
    assert "FOMC week" in eq_note["text"] and "NVDA_US_EQ:" in eq_note["text"]
    assert "BTC:" not in eq_note["text"] and "SPCXxUSD:" not in eq_note["text"]

    # Crypto-only note yields None for equities (0 tokens, no phantom Operator_Note tag in WARM)
    crypto_only_txt = "TTL: 14d\n[CRYPTO]\nBTC: Hold support.\nSPCXxUSD: Never trim small.\n"
    parsed_co = parse_operator_regime_note_text(crypto_only_txt, mtime_ts=_T0 - 60.0, now_ts=_T0)
    assert parse_operator_regime_note_text(crypto_only_txt, mtime_ts=_T0 - 60.0, now_ts=_T0, asset_scope="equities") is None
    sensors = TelemetrySensorSnapshot(evaluated_at_ts=_T0, operator_regime_note=parsed_co)
    p1 = evaluate_prompt_delta_plan(sensors, asset_scope="equities", now_ts=_T0, is_warm_resume=False, conversation_id="op-eq")
    assert "operator_regime_note" not in p1.next_state.get("blocks", {})
    cold_eq = build_supervisor_prompt(sensors, _LOGS, spec=topic_spec("auto_sharetrade_executor"), compact_rules=False, delta_plan=p1)
    assert "Operator Strategic Note" not in cold_eq
    cold_cr = build_supervisor_prompt(sensors, _LOGS, spec=topic_spec("auto_cryptotrade_executor"), compact_rules=False)
    assert "Operator Strategic Note" in cold_cr and "SPCXxUSD:" in cold_cr
