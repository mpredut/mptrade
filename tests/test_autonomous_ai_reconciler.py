"""Unit tests for AutonomousAIReconciler and FleetHealthMonitor."""
import assetguardian as ag
import base64
import importlib
import json
import kraken.kraken_client as kc
import math
import monitororder
import numpy as np
import order_retry as oq
import os
import pytest
import subprocess
import time
import types
import verify_tools.check_cache_coherence as ccc
from botcore import (
    evaluate_heartbeat_files_freshness,
    extract_current_price_item,
    obj_attr,
    safe_float,
    safe_pos_float,
)
from cachepaths import (
    cache_symbol_variants,
    canonical_base_asset,
    compatible_quote_suffixes,
    normalize_cache_base_asset,
    normalize_venue_name,
    resolve_binance_lookup_symbol,
    split_symbol_assets,
)
from datetime import datetime, timezone
from instrument import resolve_instrument_live_price
from instrument_registry import discover_kraken_cache_pairs, resolve_instrument_spec, select_instruments
from intelligence.external.collectors.derivatives_telemetry_collector import (
    DerivativesTelemetry,
    DerivativesTelemetryCollector,
)
from intelligence.external.collectors.orderbook_depth_collector import (
    OrderbookDepthCollector,
    OrderbookSnapshot,
    round_spread_bps,
)
from intelligence.external.collectors.whale_positioning_collector import (
    WhalePositioningCollector,
    WhalePositioningSnapshot,
)
from intelligence.external.guards.funding_crowding_guard import FundingCrowdingGuard
from intelligence.external.guards.orderbook_wall_guard import OrderbookWallGuard
from intelligence.external.guards.whale_divergence_guard import WhaleDivergenceGuard
from intelligence.internal.guards.guard_decision import clean_guard_symbol_key
from intelligence.macro.calendar_ssot import (
    compute_dynamic_sentiment_interval,
    parse_live_macro_release_surprises,
    resolve_macro_economic_calendar,
)
from intelligence.macro.geopolitical_analyzer import GeopoliticalThreatAnalyzer
from intelligence.macro.lexicon_ssot import (
    discover_dynamic_terms_from_headlines,
    filter_valid_severity_keywords,
    has_financial_or_geopolitical_context,
    headlines_are_semantic_duplicates,
    is_excluded_reference_news_item,
    is_off_topic_general_news_title,
)
from intelligence.macro.news_feed_collector import NewsFeedCollector, NewsFeedSnapshot, NewsHeadline
from intelligence.sentiment.collectors.macro_telemetry_collector import (
    apply_asset_scope_filter,
    build_cycle_fallback_prices,
    collect_macro_benchmarks_snapshot,
    compute_deribit_options_surface,
    format_macro_benchmarks_summary_line,
    harvest_macro_and_news_sensors,
)
from intelligence.sentiment.collectors.market_breadth_collector import MarketBreadthCollector
from intelligence.sentiment.collectors.microstructure_collector import (
    enrich_24h_and_microstructure,
    load_symbol_microstructure,
    load_symbol_price_series,
)
from intelligence.sentiment.collectors.portfolio_collector import (
    _normalize_open_orders_list,
    harvest_bot_runtime_states,
    harvest_kraken_xstocks,
    harvest_recent_orders_and_enrich_positions,
    harvest_tradable_positions_and_orders,
    parse_venue_cycle_state,
)
from intelligence.sentiment.evaluators.microstructure_evaluator import (
    compute_liquidation_clusters,
    enrich_cross_venue_trends,
    enrich_microstructure_cvd,
    sync_sibling_symbol_telemetry,
)
from intelligence.sentiment.evaluators.portfolio_evaluator import extract_symbol_recent_fills
from intelligence.sentiment.evaluators.price_series_evaluator import (
    compute_kalman_from_series,
    compute_short_slopes_from_series,
    compute_24h_price_metrics,
    compute_cross_btc_metrics,
    compute_swing_wave_metrics,
    compute_volume_profile_metrics,
    format_multi_window_slopes_core,
)
from intelligence.sentiment.evaluators.tca_risk_evaluator import (
    build_cross_market_context,
    compute_enterprise_portfolio_risk_metrics,
    enrich_open_limit_orders_tca,
    resolve_symbol_price,
    resolve_venue_fee_and_limits,
)
from intelligence.sentiment.llm_client import LlmClient
from intelligence.sentiment.guards.high_stake_guard import HighStakeGuard, collect_pretrade_telemetry
from intelligence.sentiment.guards.post_stop_reentry_guard import PostStopReentryGuard
from intelligence.sentiment.sentiment_advisor import SentimentAdvisor
from market_regime import ClosedPriceSeries
from orchestratorOS.agy.topics import topic_spec
from orchestratorOS.lib.technical_repair_ssot import (
    ALL_DIAGNOSED_CATEGORIES,
    ALL_REPAIR_ACTIONS,
    apply_code_patch_safely,
    build_sensor_health_summary,
    build_system_admin_command,
    fleet_script_basenames,
    harvest_heartbeats_and_state_files,
    harvest_log_anomalies_from_dirs,
    normalize_repair_action,
    parse_procs_manifest,
    read_json_recovering,
    recent_log_lines,
    resolve_manifest_process,
    resolve_patchable_target,
    submit_supervisor_trading_decisions,
    summarize_fleet_sensor_status,
)
from orchestratorOS.livecheck.fleet_health_monitor import FleetHealthMonitor, FleetHealthReport
from orchestratorOS.supervisor.autonomous_ai_reconciler import (
    AutonomousAIReconciler,
    LogEventSummary,
    SupervisorAuditReport,
    TelemetrySensorSnapshot,
)
from orchestratorOS.supervisor.prompt_formatters import (
    _format_macro_and_news_section,
    _format_market_prices_section,
    _format_microstructure_section,
    _format_portfolio_section,
    build_supervisor_prompt,
)
from orchestratorOS.supervisor.prompt_sections import (
    _fmt_slope_val,
    _format_recent_order_line,
    _format_tradable_position_line,
    _format_venue_cycle_line,
)
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
from order_retry import _same_deferred_stream
from providers.base import extract_order_price, normalize_side
from providers.execution_audit import (
    AuditedStrategyExecutor,
    _resolve_intent_execution_details,
    build_last_cycle_execution_status,
    cancel_existing_ai_open_orders,
    execute_enforce_intent_order,
    extract_intent_notional,
    intent_client_order_id,
    new_intent_id,
    normalize_trading_decisions,
    preflight_intent_and_resolve_price,
    reconcile_intents_from_execution_audit,
    summarize_recent_ai_intents,
)
from providers.kraken_provider import KrakenProvider, _kraken_balance_asset_candidates, kraken_pair_matches
from providers.market_api import BinanceProvider, api as market_api
from providers.order_ohlc_utils import (
    extract_executed_qty,
    extract_order_side,
    extract_remaining_qty,
    normalize_open_order,
    normalize_order,
)
from providers.quantity import clamp_notional_to_wallet_balance, resolve_assets
from providers.replay_provider import ReplayMarketDataProvider
from providers.strategy_executor import PairPrecision
from providers.t212_provider import T212Provider
from state_io import save_json_state
from strategies.rtrade_pair import OrderTicket, anchored_exit_price
from strategies.spot_engine import StratParams, Strategy
from tests.conftest import PEAK_MACRO_CALENDAR_TS, DummyLlmClient, llm_transport_doubles
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from verify_tools import (
    kraken_pnl_backfill,
    monitor_night,
    parse_shadow,
    pnl_report,
    watch_trade_decisions,
)
from visuals import drawprices




@pytest.fixture
def temp_env(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    cache_dir = workspace / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = workspace / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return str(workspace), str(cache_dir), str(logs_dir)


def _reconciler(workspace, **kwargs):
    kwargs.setdefault("cache_dir", "cachedb")
    kwargs.setdefault("logs_dirs", ["logs"])
    return AutonomousAIReconciler(workspace_dir=str(workspace), **kwargs)


def _publish_venue_balances_for_test(reconciler, *, symbols=None):
    from cachepaths import resolve_cachedb_filepath
    from cacheprice import Cache24PriceManager
    from instrument_registry import is_equity_symbol
    from intelligence.globaltelemetry_collector import GlobalTelemetryCollector

    with patch(
        "intelligence.globaltelemetry_collector.load_tradable_instruments",
        side_effect=lambda *_a, **_kw: reconciler.intent_gateway.load_tradable_instruments(),
    ):
        col = GlobalTelemetryCollector(
            symbols=symbols or [],
            cache_dir=reconciler.cache_dir,
            skip_external=True,
        )
        if symbols:
            for sym_item in symbols:
                if is_equity_symbol(sym_item):
                    p24_target = str(
                        resolve_cachedb_filepath(
                            os.path.join(
                                reconciler.cache_dir,
                                Cache24PriceManager.disk_filename_for_symbol(sym_item),
                            )
                        )
                    )
                    eq_mgr = Cache24PriceManager(
                        30,
                        [sym_item],
                        p24_target,
                        current_price_getter=lambda *_a, **_kw: None,
                        data_sync_mode="producer",
                    )
                    if eq_mgr.refresh_equity_ohlc_series(force=True):
                        eq_mgr.save_state_to_file()
            with (
                patch.dict(os.environ, {"MPTRADE_ALLOW_LIVE_BACKFILL": "1"}),
                patch(
                    "intelligence.sentiment.collectors.pretrade_telemetry_collector._ensure_fresh_pretrade_microstructure"
                ),
            ):
                col.update_pretrade_caches(force=True)
        col.update_venue_balances(force=True)


def test_reconciler_initialization_defaults(temp_env):
    workspace, cache_dir, _ = temp_env
    reconciler = _reconciler(workspace)
    assert reconciler.mode == "enforce"
    assert reconciler.lookback_hours == 24.0
    assert reconciler.cache_dir == cache_dir


def test_reconciler_invalid_supervisor_mode_fails_fast(temp_env):
    workspace, _, _ = temp_env
    with pytest.raises(ValueError, match="Invalid supervisor_mode"):
        _reconciler(workspace, mode="invalid_mode")


def test_harvest_sensors_telemetry(temp_env):
    workspace, cache_dir, _ = temp_env
    fg_file = os.path.join(cache_dir, "fear_greed_collect.json")
    with open(fg_file, "w", encoding="utf-8") as f:
        json.dump({"value": 72, "classification": "Greed"}, f)

    mb_file = os.path.join(cache_dir, "market_breadth_collect.json")
    with open(mb_file, "w", encoding="utf-8") as f:
        json.dump({"advance_ratio": 0.65, "regime": "bull"}, f)

    hb_file = os.path.join(cache_dir, "macro_analyzer.heartbeat")
    with open(hb_file, "w", encoding="utf-8") as f:
        json.dump({"status": "alive"}, f)

    reconciler = _reconciler(workspace)
    snapshot = reconciler.harvest_sensors_telemetry()

    assert snapshot.fear_greed is not None
    assert snapshot.fear_greed["value"] == 72
    assert snapshot.market_breadth is not None
    assert snapshot.market_breadth["advance_ratio"] == 0.65
    assert "macro_analyzer.heartbeat" in snapshot.active_heartbeats


def test_harvest_log_anomalies(temp_env):
    workspace, _, logs_dir = temp_env
    sample_log = os.path.join(logs_dir, "rtrade_test.log")
    now = time.time()
    stamp = lambda ago: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - ago))  # noqa: E731
    with open(sample_log, "w", encoding="utf-8") as f:
        f.write(f"{stamp(7200)} [ERROR] Stale DNS failure from two hours ago\n")
        f.write(f"{stamp(1500)} [INFO] Bot started\n")
        f.write(f"{stamp(1200)} [ERROR] Connection timeout to Binance\n")
        f.write(f"{stamp(900)} [TAOUSDC] BUY BLOCKED (fail-closed): guard vetoed\n")
        f.write(f"{stamp(600)} [HIGH-STAKE GUARD] vetoed: funding is elevated\n")
        f.write(f"{stamp(300)} [INFO] Autonomous AI Supervisor cycle complete: fail-closed guardrails active, 0 errors\n")
        f.write(f"{stamp(300)} [ENFORCE] auto_technical_repair: fail-closed guardrails active, 0 recvWindow errors\n")
        f.write(f"{stamp(200)} [WARNING] mailer: Email delivery skipped for '[cacheManager] Critical Errors' (SMTP auth rejected)\n")
        f.write(f"{stamp(190)} [INFO] Orchestrator: Dispatched ntfy alert to [ntfy-error-1978]: [cacheManager] Critical Errors\n")

    reconciler = _reconciler(workspace)
    summary = reconciler.harvest_log_anomalies(lookback_hours=1.0)

    assert summary.total_scanned_files == 1
    assert summary.error_count == 2
    assert summary.warning_count == 1
    assert len(summary.critical_events) >= 1
    assert any("BUY BLOCKED" in evt for evt in summary.critical_events)
    assert not any("Stale DNS" in evt for evt in summary.critical_events)
    assert not any("auto_technical_repair" in evt or "Supervisor cycle complete" in evt for evt in summary.critical_events)


def test_recent_log_lines_handles_clock_only_stamps_and_midnight_wrap():

    mtime = datetime(2026, 10, 23, 0, 10, 0).timestamp()
    lines = [
        "14:54:17 Error: APIError(code=-1021): recvWindow\n",   # yesterday 14:54 -> outside 1h window
        "23:50:00 [ERROR] just before midnight\n",
        "Traceback (most recent call last):\n",                 # inherits the next later stamp
        "00:05:00 ERROR after midnight\n",
    ]
    picked = recent_log_lines(lines, mtime, mtime - 3600)
    assert picked == lines[1:]

    # DST fallback hour in Europe/Bucharest (2026-10-25 03:00-04:00 fold=0 -> fold=1):
    old_tz = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "Europe/Bucharest"
        if hasattr(time, "tzset"):
            time.tzset()
        dt_fold1 = datetime(2026, 10, 25, 3, 15, 0, fold=1)
        mtime_dst = dt_fold1.timestamp()
        dst_lines = [
            "2026-10-25 01:00:00 [ERROR] outside 1h window\n",
            "2026-10-25 03:45:00 [ERROR] fold=0 (30m before 03:15 fold=1)\n",
            "03:50:00 [ERROR] clock-only fold=0 (25m before 03:15 fold=1)\n",
            "2026-10-25 03:10:00 [ERROR] fold=1 (5m before 03:15 fold=1)\n",
        ]
        picked_dst = recent_log_lines(dst_lines, mtime_dst, mtime_dst - 3600)
        assert picked_dst == dst_lines[1:]
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        if hasattr(time, "tzset"):
            time.tzset()


def test_only_trade_executor_topic_reaches_gateway_bounded_by_supervisor_mode(temp_env):
    workspace, _, _ = temp_env
    plan = {"summary": "s", "venue_actions": [],
            "code_remediation": {"has_fix": True, "target_file": "x.py", "search_block": "a", "replace_block": "b"},
            "market_trading_decision": {"decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "confidence": 0.95}}
    auditor = DummyLlmClient(plan)
    gateway = MagicMock()
    gateway.min_confidence, gateway.max_notional_usd = 0.85, 2000.0
    gateway.submit.return_value = {"status": "OBSERVED_SHADOW"}
    reconciler = _reconciler(
        workspace, gemini_auditor=auditor, mode="shadow", notify_enabled=False, intent_gateway=gateway
    )
    with patch.object(reconciler, "_apply_code_patch_safely") as patcher:
        repair = reconciler.run_cycle(topic_key="auto_technical_repair")
        gateway.submit.assert_not_called()
        assert repair.market_trading_decision == {} and repair.intent_emitted is None

        trade = reconciler.run_cycle(topic_key="auto_trade_executor", focus_symbols=["TAOUSDC"])
        patcher.assert_not_called()   # shadow never patches; the trade topic has no self-heal capability anyway
    gateway.submit.assert_called_once()
    assert gateway.submit.call_args.kwargs == {"source": "auto_trade_executor", "max_mode": "shadow"}
    assert trade.intent_emitted == {"status": "OBSERVED_SHADOW"} and trade.code_remediation == {}


def test_unknown_topic_fails_fast(temp_env):
    workspace, _, _ = temp_env
    reconciler = _reconciler(workspace)
    with pytest.raises(KeyError):
        reconciler.run_cycle(topic_key="supervisor_nightly")


def test_code_remediation_can_be_disabled_in_enforce(temp_env):
    workspace, _, _ = temp_env
    reconciler = _reconciler(workspace, mode="enforce")
    plan = {"venue_actions": [], "code_remediation": {
        "has_fix": True, "target_file": "x.py", "search_block": "a", "replace_block": "b"}}
    with patch.object(reconciler, "_apply_code_patch_safely") as patcher:
        executed, tests_passed = reconciler.apply_reconciliation(plan, allow_code_remediation=False)
    patcher.assert_not_called()
    assert executed is False and tests_passed is None


def test_synthesize_and_diagnose_mocked(temp_env):
    workspace, _, _ = temp_env

    mock_resp = {
        "summary": "1 transient network timeout diagnosed; all open orders aligned.",
        "diagnosed_issues": [
            {
                "severity": "LOW",
                "category": "BOT_EXCEPTION",
                "description": "Transient REST socket timeout",
                "root_cause": "Binance gateway latency spike",
            }
        ],
        "venue_actions": [
            {
                "action": "CANCEL_ORDER",
                "venue": "binance",
                "symbol": "BTCUSDC",
                "order_id": "99999",
                "reason": "Stale order",
            }
        ],
        "code_remediation": {
            "has_fix": False,
        },
    }

    auditor = DummyLlmClient(mock_resp)
    reconciler = _reconciler(workspace, gemini_auditor=auditor, mode="shadow")

    sensors = TelemetrySensorSnapshot()
    logs = LogEventSummary(
        total_scanned_files=2,
        error_count=1,
        warning_count=0,
        critical_events=["Connection timeout"],
        guard_interventions=[],
    )

    diagnosis = reconciler.synthesize_and_diagnose(sensors, logs, topic_key="auto_technical_repair")
    assert diagnosis["summary"] == mock_resp["summary"]
    assert len(diagnosis["diagnosed_issues"]) == 1
    assert len(diagnosis["venue_actions"]) == 1


def test_shadow_mode_does_not_execute_destructive_actions(temp_env):
    workspace, _, _ = temp_env
    reconciler = _reconciler(workspace, mode="shadow")

    plan = {
        "summary": "Shadow audit",
        "venue_actions": [
            {"action": "CANCEL_ORDER", "venue": "binance", "symbol": "BTCUSDC", "order_id": "123", "reason": "stale"}
        ],
        "code_remediation": {
            "has_fix": True,
            "target_file": "some_file.py",
            "search_block": "a = 1",
            "replace_block": "a = 2",
        },
    }

    executed, tests_passed = reconciler.apply_reconciliation(plan)
    assert executed is False
    assert tests_passed is None


def test_dispatch_notification_via_urllib(temp_env):
    workspace, _, _ = temp_env
    reconciler = _reconciler(workspace, mode="shadow", notify_enabled=True)

    report = SupervisorAuditReport(
        ts=time.time(),
        mode="shadow",
        summary="Audit completed: 0 issues.",
        diagnosed_issues=[{"severity": "INFO", "description": "All healthy"}],
        venue_actions=[],
        code_remediation={"has_fix": False},
        actions_executed=False,
    )

    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.code = 200
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        ok = reconciler.dispatch_notification(report)
        assert ok is True
        mock_urlopen.assert_called_once()
        req = mock_urlopen.call_args[0][0]
        assert req.headers["Title"].decode("utf-8") if isinstance(req.headers["Title"], bytes) else req.headers["Title"]


def test_the_daily_technical_run_audits_the_lot_books_and_sends_the_line(temp_env):
    """The self-healing run reads the lot books once (the look-back of its log scan) and its notification
    carries the result; a run without notifications does not read them."""
    workspace, _, _ = temp_env
    mock_resp = {"summary": "Daily audit clean.", "diagnosed_issues": [], "venue_actions": [], "code_remediation": {"has_fix": False}}
    audit = {"books": [{"symbol": "TAOUSDC", "venue": "binance", "book_qty": 4.6, "held_qty": 4.6}], "breaches": []}
    http_ok = MagicMock(status=200, code=200)
    http_ok.__enter__.return_value = http_ok
    reconciler = _reconciler(workspace, gemini_auditor=DummyLlmClient(mock_resp), mode="shadow", notify_enabled=True)
    with patch("orchestratorOS.supervisor.autonomous_ai_reconciler.audit_lot_books", return_value=audit) as lot_audit, \
            patch.object(reconciler.intent_gateway, "load_tradable_instruments", return_value={"TAO": "inst"}) as insts, \
            patch("urllib.request.urlopen", return_value=http_ok) as http:
        before = time.time()
        report = reconciler.run_cycle(topic_key="auto_technical_repair")
    line = "OK, no sale closed another owner's lot under the margin (books read: 1)"
    assert report.sensor_health["lot_audit"] == line and report.notification_sent is True
    assert f"Lot audit: {line}".encode() in http.call_args[0][0].data
    insts.assert_called_once_with(include_closed_rth=True)
    (audited, intents, since_ts), _ = lot_audit.call_args
    assert list(audited) == ["inst"] and intents == []
    assert before - 24.0 * 3600.0 - 5.0 <= since_ts <= time.time() - 24.0 * 3600.0

    quiet = _reconciler(workspace, gemini_auditor=DummyLlmClient(mock_resp), mode="shadow", notify_enabled=False)
    with patch("orchestratorOS.supervisor.autonomous_ai_reconciler.audit_lot_books") as unread:
        assert "lot_audit" not in quiet.run_cycle(topic_key="auto_technical_repair").sensor_health
    unread.assert_not_called()


def test_full_run_cycle_and_artifacts(temp_env):
    workspace, cache_dir, _ = temp_env

    mock_resp = {
        "summary": "Daily audit clean.",
        "diagnosed_issues": [],
        "venue_actions": [],
        "code_remediation": {"has_fix": False},
    }

    auditor = DummyLlmClient(mock_resp)
    reconciler = _reconciler(workspace, gemini_auditor=auditor, mode="shadow", notify_enabled=False)

    report = reconciler.run_cycle(topic_key="auto_technical_repair")

    assert report.mode == "shadow"
    assert report.actions_executed is False
    assert report.sensor_health is not None

    state_file = os.path.join(cache_dir, "auto_technical_repair_eval.json")
    heartbeat_file = os.path.join(cache_dir, "auto_technical_repair.heartbeat")

    assert os.path.exists(state_file)
    assert os.path.exists(heartbeat_file)

    with open(heartbeat_file, "r", encoding="utf-8") as f:
        hb = json.load(f)
    assert hb["status"] == "alive"
    assert hb["mode"] == "shadow"

    # The trade topic writes its own artifacts and leaves the repair report untouched.
    nightly_mtime = os.path.getmtime(state_file)
    reconciler._intent_gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0)
    reconciler.run_cycle(topic_key="auto_trade_executor")
    assert os.path.exists(os.path.join(cache_dir, "auto_trade_executor_eval.json"))
    assert os.path.exists(os.path.join(cache_dir, "auto_trade_executor.heartbeat"))
    assert os.path.getmtime(state_file) == nightly_mtime


def test_harvest_prices_and_trends(temp_env):
    workspace, cache_dir, _ = temp_env

    cp_file = os.path.join(cache_dir, "cache_current_price.json")
    with open(cp_file, "w", encoding="utf-8") as f:
        json.dump({"items": {"BTCUSDC": [[123456, 85000.0]]}}, f)

    it_file = os.path.join(cache_dir, "cache_short_trend.json")
    with open(it_file, "w", encoding="utf-8") as f:
        json.dump({
            "BTCUSDC": {
                "current_price": 85000.0,
                "final_trend": 1,
                "growth_coefficient": 0.05,
                "slope_full": 0.02,
            }
        }, f)

    reconciler = _reconciler(workspace)
    snapshot = reconciler.harvest_sensors_telemetry()

    assert "BTCUSDC" in snapshot.prices_and_trends
    assert snapshot.prices_and_trends["BTCUSDC"]["price"] == 85000.0
    assert snapshot.prices_and_trends["BTCUSDC"]["trend"] == 1
    assert snapshot.prices_and_trends["BTCUSDC"]["growth_coefficient"] == 0.05


@pytest.fixture
def mock_workspace(tmp_path):
    procs_file = tmp_path / "procs.conf"
    procs_file.write_text(
        "bot1.py|$ROOT|python bot1.py|bot1|logs/bot1.log|600|bot\n"
        "fleet1.py|$ROOT|python fleet1.py|fleet1|cachedb/fleet1.heartbeat|180|fleet\n"
    )

    cachedb = tmp_path / "cachedb"
    cachedb.mkdir(parents=True, exist_ok=True)
    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    (logs / "bot1.log").write_text("heartbeat")
    (cachedb / "fleet1.heartbeat").write_text("heartbeat")

    (cachedb / "geopolitical_eval.json").write_text(json.dumps({
        "threat_level": "ELEVATED",
        "risk_score": 0.65,
        "summary": "Active conflict attrition",
        "ts": time.time(),
    }))

    (cachedb / "auto_cryptotrade_executor_eval.json").write_text(json.dumps({
        "mode": "enforce",
        "summary": "Core execution nominal",
        "market_trading_decision": {"decision": "HOLD", "confidence": 0.52},
        "ts": time.time(),
    }))

    (tmp_path / "order_guard.conf").write_text(
        "llm_guard_mode = enforce\nsupervisor_mode = enforce\nautonomous_trading_mode = enforce\n"
    )

    return tmp_path


def test_monitor_procs_inventory_parsing(mock_workspace):
    monitor = FleetHealthMonitor(workspace_dir=str(mock_workspace))
    procs = parse_procs_manifest(monitor.workspace_dir)
    assert len(procs) == 2
    assert procs[0]["name"] == "bot1"
    assert procs[1]["name"] == "fleet1"


def test_monitor_gather_sensor_status(mock_workspace):
    monitor = FleetHealthMonitor(workspace_dir=str(mock_workspace))
    sensors = monitor.gather_sensor_status()
    assert sensors["geopolitical_threat"]["threat_level"] == "ELEVATED"
    assert sensors["supervisor_eval"]["mode"] == "enforce"
    assert sensors["supervisor_eval"]["decision"] == "HOLD"


def test_monitor_run_cycle_report(mock_workspace, monkeypatch):
    monitor = FleetHealthMonitor(workspace_dir=str(mock_workspace))
    monkeypatch.setattr(monitor, "check_dev_backtest_progress", lambda: {
        "reachable": True,
        "running": True,
        "current_step": "STEP 0A",
        "last_log_line": "Starting simulation in mode: FULL_COMPOSITE ...",
    })
    monkeypatch.setattr(monitor, "_is_process_running", lambda pat: True)

    report = monitor.run_cycle(persist=True)
    assert isinstance(report, FleetHealthReport)
    assert report.fleet_healthy is True
    assert report.dev_backtest_status["running"] is True
    assert report.autonomous_ai_mode == "enforce"

    status_file = mock_workspace / "cachedb" / "fleet_health_status.json"
    assert status_file.exists()
    data = json.loads(status_file.read_text())
    assert data["autonomous_ai_mode"] == "enforce"
    assert data["fleet_healthy"] is True


def test_none_venue_actions_and_routine_hold_do_not_trigger_executed_or_notify_spam(temp_env):
    workspace, cache_dir, _ = temp_env
    with open(os.path.join(cache_dir, "cache_24_price_TAOUSDC.json"), "w", encoding="utf-8") as f:
        json.dump({"items": {"TAOUSDC": [[1000000, 250.0], [1900000, 255.0]]}}, f)
    with open(os.path.join(cache_dir, "cache_short_trend.json"), "w", encoding="utf-8") as f:
        json.dump({"TAOUSDC": {"current_price": 255.0, "final_trend": 1, "growth_coefficient": 0.01,
                               "dynamic": {"900": {"slope_full": 0.005, "final_trend": 1}}}}, f)
    with open(os.path.join(cache_dir, "cache_order_binance.json"), "w", encoding="utf-8") as f:
        json.dump({"items": {"TAOUSDC": [{"side": "SELL", "price": 258.9, "quantity": 8.68, "timestamp": 123}]}}, f)

    plan = {
        "summary": "Routine 5m check",
        "diagnosed_issues": [{"severity": "INFO", "category": "HEALTHY", "description": "ok", "root_cause": "ok"}],
        "venue_actions": [{"action": "NONE", "venue": "binance", "symbol": "TAOUSDC", "reason": "aligned"}],
        "market_trading_decision": {"decision": "HOLD", "symbol": "TAOUSDC", "venue": "binance", "confidence": 0.6},
    }
    auditor = DummyLlmClient(plan)
    gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0)
    gateway.submit.return_value = None
    reconciler = _reconciler(
        workspace, gemini_auditor=auditor, mode="enforce", notify_enabled=True, intent_gateway=gateway
    )
    snap = reconciler.harvest_sensors_telemetry()
    assert snap.prices_and_trends["TAOUSDC"]["chg_15m_pct"] == 2.0
    assert snap.prices_and_trends["TAOUSDC"]["slope_15m"] == 0.005
    assert snap.portfolio_summary["recent_orders"]["TAOUSDC"]["last_action_side"] == "SELL"

    with patch.object(reconciler, "dispatch_notification") as mock_notify:
        report = reconciler.run_cycle(topic_key="auto_trade_executor", focus_symbols=["TAOUSDC"])
    assert report.actions_executed is False
    assert report.notification_sent is False
    mock_notify.assert_not_called()


def test_intent_gateway_inherits_workspace_dir_and_null_plan_fields_are_safe(temp_env):
    workspace, _, _ = temp_env
    null_plan = {
        "summary": None,
        "diagnosed_issues": None,
        "venue_actions": None,
        "code_remediation": None,
        "market_trading_decision": None,
    }
    auditor = DummyLlmClient(null_plan)
    reconciler = _reconciler(workspace, gemini_auditor=auditor, mode="shadow", notify_enabled=False)
    assert os.path.abspath(reconciler.intent_gateway.workspace_dir) == os.path.abspath(workspace)
    report = reconciler.run_cycle(topic_key="auto_trade_executor")
    assert report.summary == "Audit complete."
    assert report.diagnosed_issues == []
    assert report.venue_actions == []
    assert report.market_trading_decision == {}


def test_extract_symbol_recent_fills_sorts_by_timestamp(temp_env):
    workspace, cache_dir, _ = temp_env
    with open(os.path.join(cache_dir, "cache_order_binance.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "items": {
                    "TAOUSDC": [
                        {"side": "SELL", "price": 265.0, "quantity": 1.0, "timestamp": 2000},
                        {"side": "BUY", "price": 250.0, "quantity": 1.0, "timestamp": 1000},
                    ]
                }
            },
            f,
        )
    reconciler = _reconciler(workspace)
    snap = reconciler.harvest_sensors_telemetry()
    recent = snap.portfolio_summary["recent_orders"]["TAOUSDC"]
    assert recent["last_action_side"] == "SELL"
    assert recent["last_action_actor"] == "BOT"
    assert recent["last_sell"] == {"price": 265.0, "qty": 1.0, "ts_ms": 2000, "actor": "BOT"}
    assert recent["last_buy"] == {"price": 250.0, "qty": 1.0, "ts_ms": 1000, "actor": "BOT"}


def test_apply_code_patch_safely_guards_workspace_boundary_and_restores_in_memory_on_failure(temp_env, tmp_path):
    workspace, _, _ = temp_env
    reconciler = _reconciler(workspace, mode="enforce")

    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    assert reconciler._apply_code_patch_safely(str(outside), "x = 1", "x = 2", "outside") is False
    assert outside.read_text(encoding="utf-8") == "x = 1\n"

    inside = os.path.join(workspace, "module_a.py")
    with open(inside, "w", encoding="utf-8") as f:
        f.write("val = 10\n")

    # No-op patch rejected
    assert reconciler._apply_code_patch_safely(inside, "val = 10", "val = 10", "noop") is False

    # Failed pytest restores exact pre-patch content even in a non-git workspace
    with patch(
        "subprocess.run",
        side_effect=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="failed"),
    ):
        assert reconciler._apply_code_patch_safely(inside, "val = 10", "val = 20", "bad fix") is False
    with open(inside, "r", encoding="utf-8") as f:
        assert f.read() == "val = 10\n"


def test_intent_gateway_and_advisors_reject_nan_bool_and_null_json_fields(temp_env, tmp_path):

    workspace, _, _ = temp_env
    gw = AutonomousIntentGateway(workspace_dir=workspace, mode="shadow", min_confidence=0.80, max_notional_usd=2000.0)

    for bad_conf in (float("nan"), "NaN", True, False, None):
        assert gw.submit(
            {"decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "confidence": bad_conf},
            source="auto_trade_executor",
            max_mode="shadow",
        ) is None
        res = gw.process_intent(
            {"intent_id": "test_bad", "decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "confidence": bad_conf}
        )
        assert res["status"] == "REJECTED_LOW_CONFIDENCE"

    null_resp_client = DummyLlmClient(
        {
            "threat_level": None,
            "risk_score": None,
            "summary": None,
            "recommended_brake": None,
            "market_bias": None,
            "risk_level": None,
            "confidence": True,
            "key_risks": None,
            "recommended_action": None,
        }
    )
    geo = GeopoliticalThreatAnalyzer(
        llm_client=null_resp_client,
        state_file=str(tmp_path / "geo.json"),
    )
    snap = NewsFeedSnapshot(
        headlines=(
            NewsHeadline(
                title="Major offensive reported in Strait",
                source="Test",
                pub_date="2026-10-24",
                url="https://example.com/1",
                matched_keywords=("war",),
                is_high_severity=True,
            ),
        ),
        high_severity_count=1,
        total_fetched=1,
        has_critical_shock_keywords=False,
        ts=100.0,
    )
    geo_res = geo.assess(snap, force_refresh=True, now_ts=100.0)
    assert geo_res.threat_level == "NORMAL"
    assert geo_res.risk_score == 0.5
    assert geo_res.recommended_brake == "NONE"

    adv = SentimentAdvisor(llm_client=null_resp_client, cache_file=str(tmp_path / "sent.json"))
    adv_res = adv.review(force_refresh=True, now_ts=100.0)
    assert adv_res is not None
    assert adv_res.market_bias == "NEUTRAL"
    assert adv_res.risk_level == "MODERATE"
    assert adv_res.confidence == 0.5
    assert adv_res.key_risks == []
    assert adv_res.recommended_action == "HOLD"


def test_enforce_executes_cancel_order_sync_position_and_restart_bot(mock_workspace):
    gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0)
    mock_inst = MagicMock()
    mock_inst.symbol = "TAOUSDC"
    mock_inst.provider_name = "binance"
    gateway.resolve_instrument.return_value = mock_inst

    reconciler = _reconciler(mock_workspace, mode="enforce", notify_enabled=False, intent_gateway=gateway)

    plan = {
        "venue_actions": [
            {"action": "CANCEL_ORDER", "venue": "binance", "symbol": "TAOUSDC", "order_id": "778899", "reason": "orphan"},
            {"action": "SYNC_POSITION", "venue": "binance", "symbol": "TAOUSDC", "reason": "reconcile"},
            {"action": "RESTART_BOT", "venue": "fleet", "symbol": "bot1", "reason": "stale heartbeat"},
            {"action": "RESTART_BOT", "venue": "fleet", "symbol": "unauthorized_evil_proc", "reason": "must refuse"},
        ]
    }
    with patch("subprocess.run") as mock_subproc:
        executed, tests_passed = reconciler.apply_reconciliation(plan, allow_code_remediation=True)

    assert executed is True
    assert tests_passed is None
    mock_inst._api.cancel_order.assert_called_once_with("TAOUSDC", "778899", provider_name="binance")
    mock_inst._api.open_orders.assert_called_once_with("TAOUSDC", provider_name="binance")
    mock_subproc.assert_called_once_with(["pkill", "-f", "bot1.py"], check=False)


def test_dispatch_notification_routes_system_and_bot_errors_to_ntfy_error(temp_env):
    workspace, _, _ = temp_env
    reconciler = _reconciler(workspace, mode="enforce", notify_enabled=True)
    reconciler.ntfy_url = "https://ntfy.sh/legacy-phone-alert-url"
    reconciler.ntfy_topic_server = "ntfy-server-1978"
    reconciler.ntfy_topic_error = "ntfy-error-1978"

    mock_resp = MagicMock(status=200, code=200)
    mock_resp.__enter__.return_value = mock_resp

    # 1. Healthy report routes to ntfy-server-1978
    healthy_report = SupervisorAuditReport(
        ts=time.time(),
        mode="enforce",
        summary="All fleet bots and venues healthy.",
        diagnosed_issues=[{"severity": "INFO", "category": "HEALTHY", "description": "0 anomalies"}],
        venue_actions=[],
        code_remediation={"has_fix": False},
        actions_executed=False,
    )
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen, \
         patch("notify_engine.ntfypolicy.pass_common_gate", return_value=(True, "ok", "fp", None)):
        assert reconciler.dispatch_notification(healthy_report) is True
        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "https://ntfy.sh/ntfy-server-1978"
        title_str = req.headers["Title"].encode("latin-1").decode("utf-8")
        assert title_str == "🛠 [auto_technical_repair] Issues: 0 | Actions: 0"

    # 2. Linux OS / VPN / Memory / Disk issue routes to ntfy-server-1978 (with high priority)
    sys_error_report = SupervisorAuditReport(
        ts=time.time(),
        mode="enforce",
        summary="Disk usage elevated at 88% and VPN wgpia0 reconnected.",
        diagnosed_issues=[{"severity": "HIGH", "category": "OS_RESOURCE", "description": "Disk usage 88%"}],
        venue_actions=[],
        code_remediation={"has_fix": False},
        actions_executed=False,
    )
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen, \
         patch("notify_engine.ntfypolicy.pass_common_gate", return_value=(True, "ok", "fp", None)):
        assert reconciler.dispatch_notification(sys_error_report) is True
        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "https://ntfy.sh/ntfy-server-1978"
        title_str = req.headers["Title"].encode("latin-1").decode("utf-8")
        assert title_str == "🚨 [auto_technical_repair] SYSTEM Issues: 1 | Actions: 0"
        assert req.headers["Priority"] == "high"

    # 3. Fleet bot error / order / Python code repair routes to ntfy-error-1978
    error_report = SupervisorAuditReport(
        ts=time.time(),
        mode="enforce",
        summary="Bot rtrade threw unhandled exception; restarted.",
        diagnosed_issues=[{"severity": "HIGH", "category": "BOT_EXCEPTION", "description": "Socket hang in rtrade"}],
        venue_actions=[{"action": "RESTART_BOT", "venue": "fleet", "symbol": "rtrade", "reason": "hung"}],
        code_remediation={"has_fix": False},
        actions_executed=True,
    )
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen, \
         patch("notify_engine.ntfypolicy.pass_common_gate", return_value=(True, "ok", "fp", None)):
        assert reconciler.dispatch_notification(error_report) is True
        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "https://ntfy.sh/ntfy-error-1978"
        title_str = req.headers["Title"].encode("latin-1").decode("utf-8")
        assert title_str == "🚨 [auto_technical_repair] ERROR Issues: 1 | Actions: 1"
        assert req.headers["Priority"] == "high"

    # 4. LOW-severity note with 0 repair actions stays on ntfy-server-1978 with default priority (no false alarm)
    low_note_report = SupervisorAuditReport(
        ts=time.time(),
        mode="enforce",
        summary="All healthy; minor HTTP 429 rate-limit note handled by cache fallback.",
        diagnosed_issues=[{"severity": "LOW", "category": "BOT_EXCEPTION", "description": "CMC HTTP 429 fallback"}],
        venue_actions=[],
        code_remediation={"has_fix": False},
        actions_executed=False,
    )
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen, \
         patch("notify_engine.ntfypolicy.pass_common_gate", return_value=(True, "ok", "fp", None)):
        assert reconciler.dispatch_notification(low_note_report) is True
        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "https://ntfy.sh/ntfy-server-1978"
        title_str = req.headers["Title"].encode("latin-1").decode("utf-8")
        assert title_str == "🛠 [auto_technical_repair] Issues: 1 | Actions: 0"
        assert req.headers["Priority"] == "default"



def test_multi_coin_trading_decisions_and_full_telemetry_prompt_context(temp_env):
    workspace, cache_dir, _ = temp_env

    with open(os.path.join(cache_dir, "sentiment_eval.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "market_bias": "BEARISH",
                "risk_level": "HIGH",
                "recommended_action": "DEFENSIVE",
                "confidence": 0.88,
                "summary": "Broad washout risk",
                "key_risks": ["Breadth collapse"],
            },
            f,
        )
    with open(os.path.join(cache_dir, "geopolitical_eval.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "threat_level": "ELEVATED",
                "risk_score": 0.62,
                "recommended_brake": "DOWNSCALE_QTY",
                "summary": "Regional energy tension",
            },
            f,
        )
    with open(os.path.join(cache_dir, "market_breadth_collect.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "advance_ratio": 0.18,
                "median_change_pct": -3.1,
                "regime": "BEARISH_BREADTH",
                "advancing": 12,
                "total_symbols": 66,
            },
            f,
        )
    krk_dir = os.path.join(workspace, "statedb", "bots", "kraken")
    os.makedirs(krk_dir, exist_ok=True)
    with open(os.path.join(krk_dir, ".state_HYPEUSD.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "qty": 13.68,
                "cost": 1079.47,
                "entry_price": 80.30,
                "last_buy_price": 75.55,
                "last_sell_price": 80.75,
                "last_exit_kind": "TP",
                "dca_buys": 2,
            },
            f,
        )

    # Extra cachedb telemetry feeds: breaking news, 24trend/live_*, kalman_state, cache_T_trend, 7d range, retry queue
    with open(os.path.join(cache_dir, "news_feed_collect.json"), "w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    "title": "Sudden escalation alert in Strait of Hormuz",
                    "source": "Bloomberg",
                    "matched_keywords": ["escalation"],
                    "is_high_severity": True,
                    "first_seen_ts": time.time() - 120.0,
                }
            ],
            f,
        )
    os.makedirs(os.path.join(cache_dir, "24trend"), exist_ok=True)
    with open(os.path.join(cache_dir, "24trend", "live_HYPEUSD.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "222": {"final_trend": -1, "growth_coefficient": -0.04, "slope_full": -0.025, "current_price": 75.50},
                "900": {"final_trend": -1, "growth_coefficient": -0.03, "slope_full": -0.018, "current_price": 75.50},
                "9000": {"final_trend": -1, "growth_coefficient": -0.01, "slope_full": -0.009, "current_price": 75.50},
            },
            f,
        )
    with open(os.path.join(cache_dir, "cache_kalman_trend.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "HYPEUSD": {
                    "kalman_vel": -0.031,
                    "kalman_vel_std": 0.012,
                    "kalman_trend": -1,
                    "vol_1h_pct": 0.74,
                    "adapt_reentry_pct": 1.48,
                }
            },
            f,
        )
    with open(os.path.join(cache_dir, "cache_long_trend.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "items": {
                    "HYPEUSD": [
                        {"direction": "down", "duration_seconds": 36000.0, "estimated_future_hours": 42.5}
                    ]
                }
            },
            f,
        )
    with open(os.path.join(cache_dir, "cache_T_trend.json"), "w", encoding="utf-8") as f:
        json.dump({"HYPEUSD": {"median_d": 3.0, "p90_d": 6.2}}, f)
    with open(os.path.join(cache_dir, "cache_watcher_all_price.json"), "w", encoding="utf-8") as f:
        json.dump({"items": {"HYPE": [[1000, 80.0], [2000, 74.5], [3000, 76.0]]}}, f)
    with open(os.path.join(cache_dir, "order_retry_queue.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "provider_name": "Binance",
            "symbol": "TAOUSDC",
            "side": "SELL",
            "qty": 3.31,
            "requested_price": 250.45,
            "kind": "monitor_order_replace",
            "attempts": 2,
            "last_failure_reason": "profit_guard",
            "lifecycle": "submit_pending",
            "expires_at_ts": time.time() + 3600.0,
        }) + "\n")

    plan = {
        "summary": "Multi-coin protective de-risking on BTCUSDC and HYPEUSD.",
        "diagnosed_issues": [],
        "venue_actions": [],
        "market_trading_decisions": [
            {
                "decision": "SELL",
                "symbol": "HYPEUSD",
                "venue": "kraken",
                "confidence": 0.89,
                "suggested_notional_usd": 800.0,
                "thesis": "Breakdown below 76 support",
            },
            {
                "decision": "SELL",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "confidence": 0.94,
                "suggested_notional_usd": 1800.0,
                "thesis": "Protective sell against cascading flush",
            },
        ],
    }

    auditor = DummyLlmClient(plan)
    captured_prompts = auditor.prompts
    gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    gateway.submit.side_effect = [
        {"intent_id": "i_btc", "symbol": "BTCUSDC", "status": "EXECUTED"},
        {"intent_id": "i_hype", "symbol": "HYPEUSD", "status": "EXECUTED"},
    ]
    reconciler = _reconciler(
        workspace, gemini_auditor=auditor, mode="enforce", notify_enabled=False, intent_gateway=gateway
    )
    report = reconciler.run_cycle(topic_key="auto_trade_executor")

    assert len(captured_prompts) == 1
    prompt_text = captured_prompts[0]
    assert "conf=0.88" in prompt_text
    assert "summary=Broad washout risk" in prompt_text
    assert "key_risks=" not in prompt_text
    assert "risk_score=0.62" in prompt_text
    assert "Sudden escalation alert in Strait of Hormuz" in prompt_text
    assert "median_chg=-3.1%" in prompt_text
    assert "7d=-5.00% 7d_range=[74.5, 80.0]" in prompt_text
    assert "vol_1h=0.74%" in prompt_text
    assert "adapt_reentry=" not in prompt_text
    assert "est_rem=42.5h, med_d=3.0d/p90=6.2d" in prompt_text
    assert "order_retry_queue.jsonl" in prompt_text
    assert "[kraken] HYPEUSD: qty=13.68" in prompt_text
    assert "PRIORITIES (earlier wins): 1) preserve capital" in prompt_text
    assert "ZERO PROFIT OR STRATEGY GUARDS" not in prompt_text
    assert "between 10 and 2000 USD" in prompt_text
    assert "Code breakers (no need to reason about them)" in prompt_text
    assert "1. Formulate symmetric autonomous trading decisions" in prompt_text
    assert "Explain the technical root cause of any bot exceptions" not in prompt_text
    assert "LOG ANOMALIES & GUARD VETOES" not in prompt_text
    assert "FLEET PROCESSES" not in prompt_text
    assert "LINUX SYSTEM RESOURCES & VPN TUNNEL HEALTH" not in prompt_text
    assert "diagnosed_issues" not in prompt_text
    assert "bullet points for: Piața Live & Pante" in prompt_text
    assert "Starea Flotei" not in prompt_text

    # Highest-confidence actionable decision (BTCUSDC @ 0.94) executes first and becomes primary summary
    assert gateway.submit.call_count == 2
    assert gateway.submit.call_args_list[0].args[0]["symbol"] == "BTCUSDC"
    assert gateway.submit.call_args_list[1].args[0]["symbol"] == "HYPEUSD"
    assert report.actions_executed is True
    assert report.market_trading_decision["symbol"] == "BTCUSDC"
    assert len(report.market_trading_decisions) == 2
    assert len(report.intents_emitted) == 2
    assert report.venue_actions == []

    # Verify auto_technical_repair receives ONLY fleet, bot heartbeats, Linux system resources, internet/VPN (wgpia0),
    # config audit, and persistent log anomalies -- NEVER market prices, slopes, portfolio balances, or active positions.
    reconciler.run_cycle(topic_key="auto_technical_repair")
    repair_prompt = captured_prompts[-1]
    assert "LOG ANOMALIES & GUARD VETOES" in repair_prompt
    assert "LINUX SYSTEM RESOURCES & VPN TUNNEL HEALTH" in repair_prompt
    assert "VPN Tunnel (wgpia0):" in repair_prompt
    assert "Internet & DNS Connectivity:" in repair_prompt
    assert "Configuration Files Audit:" in repair_prompt
    assert "Starea Flotei, Boților, Sistemului Linux & VPN (wgpia0) & Loguri" in repair_prompt
    assert "diagnosed_issues" in repair_prompt
    assert "MARKET PRICES & TRENDS" not in repair_prompt
    assert "PORTFOLIO, OPEN ORDERS & TRADE PLANS" not in repair_prompt
    assert "Portofoliu, Solduri & Poziții Active" not in repair_prompt
    assert "Piața Live & Pante (Toate Monedele)" not in repair_prompt


def test_auto_technical_repair_persistent_errors_config_patching_and_system_reboots(temp_env):
    workspace, _, logs_dir = temp_env

    # 1. Persistent unresolved errors in logs & config audit
    with open(os.path.join(workspace, "order_guard.conf"), "w", encoding="utf-8") as f:
        f.write("supervisor_mode = enforce\nsupervisor_notify = false\nmalformed_line_without_equals\n")
    with open(os.path.join(workspace, "procs.conf"), "w", encoding="utf-8") as f:
        f.write("rtrade.py|$ROOT|python rtrade.py|rtrade|cachedb/rtrade.heartbeat|180|fleet\n")
    with open(os.path.join(workspace, "instruments.conf"), "w", encoding="utf-8") as f:
        f.write("[BINANCE_BTC]\nprovider = binance\nsymbol = BTCUSDC\nenabled = yes\n")

    now = time.time()
    stamp = lambda ago: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - ago))  # noqa: E731
    with open(os.path.join(logs_dir, "rtrade.log"), "w", encoding="utf-8") as f:
        f.write(f"{stamp(600)} [ERROR] Unhandled KeyError in rtrade execution loop\n")
        f.write(f"{stamp(300)} [ERROR] Unhandled KeyError in rtrade execution loop\n")
        f.write(f"{stamp(60)} [ERROR] Unhandled KeyError in rtrade execution loop\n")

    reconciler = _reconciler(workspace, mode="enforce", notify_enabled=False)
    logs = reconciler.harvest_log_anomalies(lookback_hours=1.0)
    assert len(logs.persistent_errors) == 1
    assert logs.persistent_errors[0]["file"] == "rtrade.log"
    assert logs.persistent_errors[0]["count"] == 3
    assert logs.persistent_errors[0]["unresolved_at_tail"] is True

    sensors = reconciler.harvest_sensors_telemetry(include_fleet=True)
    cfg_audit = sensors.system_and_vpn.get("config_audit", {})
    assert "order_guard.conf" in cfg_audit.get("checked_files", [])
    assert "instruments.conf" in cfg_audit.get("checked_files", [])
    assert not any("instruments.conf" in iss for iss in cfg_audit.get("issues", []))
    assert any("malformed_line_without_equals" in iss for iss in cfg_audit.get("issues", []))

    # 2. _apply_code_patch_safely allows fixing config files (order_guard.conf, procs.conf) while protecting .env
    env_secret = os.path.join(workspace, ".env")
    with open(env_secret, "w", encoding="utf-8") as f:
        f.write("API_SECRET=topsecret\n")
    assert reconciler._apply_code_patch_safely(env_secret, "topsecret", "hacked", "must refuse .env") is False

    og_conf = os.path.join(workspace, "order_guard.conf")
    with patch("subprocess.run", return_value=subprocess.CompletedProcess(["pytest"], 0, stdout="", stderr="")):
        assert reconciler._apply_code_patch_safely(
            og_conf,
            "malformed_line_without_equals\n",
            "",
            "Remove malformed line in order_guard.conf",
        ) is True
    with open(og_conf, "r", encoding="utf-8") as f:
        assert "malformed_line_without_equals" not in f.read()

    # 3. _execute_venue_or_fleet_action executes RESTART_MODULE, RESTART_FLEET, RESTART_VPN, PIN_DNS, and REBOOT_SYSTEM
    plan = {
        "venue_actions": [
            {"action": "RESTART_MODULE", "venue": "fleet", "symbol": "rtrade", "reason": "hung module"},
            {"action": "RESTART_FLEET", "venue": "fleet", "symbol": "FLEET", "reason": "fleet wedge"},
            {"action": "RESTART_VPN", "venue": "system", "symbol": "wgpia0", "reason": "vpn down"},
            {"action": "PIN_DNS", "venue": "system", "symbol": "dns", "reason": "dns failure"},
            {"action": "REBOOT_SYSTEM", "venue": "system", "symbol": "SYSTEM", "reason": "kernel deadlock"},
        ]
    }
    with patch("subprocess.run", return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="", stderr="")) as mock_run:
        executed, _ = reconciler.apply_reconciliation(plan, allow_code_remediation=True)
    assert executed is True
    assert mock_run.call_count == 5
    cmds = [c.args[0] for c in mock_run.call_args_list]
    assert cmds[0] == ["pkill", "-f", "rtrade.py"]
    assert any("restart" in cmd for cmd in cmds[1:])
    assert any("reboot" in cmd for cmd in cmds[1:])


def test_auto_trade_executor_never_dispatches_sre_notifications_or_executes_venue_actions(temp_env):
    workspace, _, _ = temp_env
    plan = {
        "summary": "Trade execution turn with incidental venue_actions from LLM.",
        "diagnosed_issues": [{"severity": "HIGH", "category": "ORPHAN_ORDER", "description": "Queued retry"}],
        "venue_actions": [{"action": "CANCEL_ORDER", "venue": "binance", "symbol": "TAOUSDC", "order_id": "123"}],
        "market_trading_decisions": [
            {"decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "confidence": 0.92, "suggested_notional_usd": 400.0}
        ],
    }
    auditor = DummyLlmClient(plan)
    gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0, notify_enabled=True)
    gateway.submit.return_value = {"intent_id": "i_tao", "symbol": "TAOUSDC", "status": "EXECUTED"}
    reconciler = _reconciler(
        workspace, gemini_auditor=auditor, mode="enforce", notify_enabled=True, intent_gateway=gateway
    )
    with patch.object(reconciler, "dispatch_notification") as mock_sre_notify, \
         patch.object(reconciler, "apply_reconciliation") as mock_reconcile:
        report = reconciler.run_cycle(topic_key="auto_trade_executor")

    mock_sre_notify.assert_not_called()
    mock_reconcile.assert_not_called()
    assert report.venue_actions == []
    assert report.actions_executed is True
    assert report.notification_sent is True


def test_recent_log_lines_handles_invalid_glog_and_year_wrap():

    jan1_mtime = datetime(2027, 1, 1, 0, 10, 0).timestamp()
    cutoff = jan1_mtime - 3600.0  # 1 hour lookback (includes Dec 31 23:50, excludes Dec 31 20:00)
    lines = [
        "E1231 20:00:00 [ERROR] old dec 31 error\n",
        "E9999 99:99:99 [ERROR] malformed glog timestamp\n",
        "E1231 23:50:00 [ERROR] recent dec 31 error\n",
    ]
    picked = recent_log_lines(lines, jan1_mtime, cutoff)
    assert len(picked) == 2
    assert "E1231 23:50:00 [ERROR] recent dec 31 error\n" in picked
    assert "E1231 20:00:00 [ERROR] old dec 31 error\n" not in picked

    # Un-timestamped continuation lines belonging to an expired entry (< cutoff) must not leak
    # into the lookback window when a newer entry (>= cutoff) is appended later.
    multiline_old = [
        "[2026-10-26 10:30:06] [manage_agy] ERROR: Failed to recover daemon.\n",
        "W1026 10:30:02.942368 1 composite_token_storage.go:419] Failed to load token\n",
        "Error: failed to start service: exit status 1\n",
        "See systemctl --user status antigravity-cli-daemon.service for details.\n",
        "[2026-10-26 11:33:01] [manage_agy] ui-sync: restarting to surface threads.\n",
        "Remote-control daemon started.\n",
    ]
    noon_mtime = datetime(2026, 10, 26, 12, 0, 0).timestamp()
    picked_multi = recent_log_lines(multiline_old, noon_mtime, noon_mtime - 0.6 * 3600.0)
    assert picked_multi == multiline_old[4:]


def test_monitor_check_processes_requires_all_heartbeat_files_fresh(tmp_path, monkeypatch):
    (tmp_path / "procs.conf").write_text(
        "rtrade.py|$ROOT|python rtrade.py|rtrade|cachedb/rtrade.heartbeat,logs/rtrade.log|180|fleet\n"
    )
    (tmp_path / "cachedb").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    hb = tmp_path / "cachedb" / "rtrade.heartbeat"
    lg = tmp_path / "logs" / "rtrade.log"
    hb.write_text("hb")
    lg.write_text("log")
    now = 1_800_000_000.0
    # Log is fresh (now), but heartbeat is stale (now - 300s > 180s)
    os.utime(hb, (now - 300.0, now - 300.0))
    os.utime(lg, (now, now))

    monitor = FleetHealthMonitor(workspace_dir=str(tmp_path))
    monkeypatch.setattr(monitor, "_is_process_running", lambda pat: True)
    res = monitor.check_processes(now=now)
    assert len(res) == 1
    assert res[0].heartbeat_fresh is False
    assert res[0].age_seconds == 300.0


def test_harvest_and_synthesize_surfaces_active_avg_buy_tranches_and_open_orders(temp_env):
    workspace, cache_dir, _ = temp_env
    with open(os.path.join(workspace, "instruments.conf"), "w", encoding="utf-8") as f:
        f.write("TAOUSDC|binance|TAOUSDC|TAO|USDC|1\n")

    now_ms = int(time.time() * 1000)
    with open(os.path.join(cache_dir, "cache_order_binance.json"), "w", encoding="utf-8") as f:
        json.dump({
            "items": {
                "TAOUSDC": [
                    {"orderId": 1, "side": "BUY", "status": "FILLED", "executedQty": "3.0", "cummulativeQuoteQty": "780.0", "time": now_ms - 7200_000},
                    {"orderId": 2, "side": "BUY", "status": "FILLED", "executedQty": "1.0", "cummulativeQuoteQty": "240.0", "time": now_ms - 3600_000},
                ]
            }
        }, f)

    mock_inst = MagicMock()
    mock_inst.symbol = "TAOUSDC"
    mock_inst.provider_name = "binance"
    mock_inst.base = "TAO"
    mock_inst.quote = "USDC"
    mock_inst.params = {}
    mock_inst._provider.get_current_price.return_value = 255.0
    mock_inst._provider.free_balance.side_effect = lambda a: 4.0 if a == "TAO" else 500.0
    mock_inst.open_orders.return_value = [
        {"orderId": "999111", "side": "BUY", "price": "248.0", "origQty": "0.5", "executedQty": "0.0"}
    ]

    gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    gateway.load_tradable_instruments.return_value = {"TAOUSDC": mock_inst}

    auditor = DummyLlmClient({"summary": "ok"})
    captured_prompts = auditor.prompts
    reconciler = _reconciler(
        workspace, gemini_auditor=auditor, mode="shadow", notify_enabled=False, intent_gateway=gateway
    )
    _publish_venue_balances_for_test(reconciler)
    sensors = reconciler.harvest_sensors_telemetry()
    ps = sensors.portfolio_summary
    assert ps["recent_orders"]["TAOUSDC"]["active_avg_buy_px"] == 255.0
    assert len(ps["recent_orders"]["TAOUSDC"]["recent_buys"]) == 2
    assert ps["open_orders"][0]["orderId"] == "999111"
    pos = ps["tradable_positions"][0]
    assert pos["active_avg_buy_px"] == 255.0
    assert pos["last_buy_px"] == 240.0
    assert pos["pnl_vs_last_buy_pct"] == 6.25

    reconciler.synthesize_and_diagnose(sensors, reconciler.harvest_log_anomalies(), topic_key="auto_trade_executor")
    assert len(captured_prompts) == 1
    prompt_text = captured_prompts[0]
    assert "avg_cost=255.0" in prompt_text
    assert "last_buy_px=240.0 (pnl_vs_last_buy=6.25%)" in prompt_text
    assert "Active Open Orders on Exchange (Locking Liquidity)" in prompt_text
    assert "Recent BUY Tranches=[3.0@260.0, 1.0@240.0]" in prompt_text


def test_verify_tools_monitor_night_snapshot_and_watch_decisions():

    # 1. monitor_night.load_procs resolves fleet labels and comma-separated hb_log paths
    procs_text = (
        "market_monitor/price_watcher.py|$ROOT|python market_monitor/price_watcher.py|price_watcher|cachedb/price_watcher.heartbeat,logs/price_watcher.log|180|fleet\n"
        "hyperliquid/bot.py|$ROOT/hyperliquid|python bot.py|HL-bot|cachedb/HL-bot.heartbeat,logs/HL-bot.log|600|bot\n"
    )
    with patch.object(monitor_night, "run", return_value=procs_text):
        procs = monitor_night.load_procs(MagicMock())
    assert len(procs) == 2
    assert procs[0].log == "logs/price_watcher.log"
    assert procs[1].log == "logs/HL-bot.log"

    # 3. watch_trade_decisions.position picks latest BUY by timestamp
    now_ms = int(time.time() * 1000)
    fake_buys = [
        {"qty": "1.0", "price": "220.0", "timestamp": now_ms - 7200_000},
        {"qty": "1.0", "price": "260.0", "timestamp": now_ms - 1800_000},
    ]
    with patch.object(
        watch_trade_decisions.apiorders,
        "get_trade_orders",
        side_effect=lambda side, sym, maxage: fake_buys if side == "BUY" else [],
    ):
        avg_px, net_qty, n_sells, last_buy = watch_trade_decisions.position("TAOUSDC")
        assert avg_px == 240.0
        assert net_qty == 2.0
        assert n_sells == 0
        assert last_buy == 260.0

    # 4. parse_shadow, kraken_pnl_backfill, and visuals.drawprices edge-case guards

    assert parse_shadow.safe_float(None) == 0.0
    assert parse_shadow.safe_float(True) == 0.0
    assert parse_shadow.safe_float(float("nan")) == 0.0
    assert parse_shadow.safe_int(None) == 0
    assert parse_shadow.safe_int(True) == 0
    assert parse_shadow._last_valid_record(['{"pair": "HYPEUSD"}', "{bad json"]) == {"pair": "HYPEUSD"}

    assert kraken_pnl_backfill.safe_pos_float(None) == 0.0
    assert kraken_pnl_backfill.safe_pos_float(True) == 0.0
    assert kraken_pnl_backfill.safe_pos_float(float("nan")) == 0.0

    ts_arr, px_arr, dt_list = drawprices.to_series([(1700000000000, float("nan")), (True, 100.0), (1700000001000, 50.0)])
    assert len(px_arr) == 1 and px_arr[0] == 50.0
    scaled_empty, vmin, vmax = drawprices.min_max_scale(np.array([], dtype=np.float64))
    assert len(scaled_empty) == 0
    lin_one = drawprices.forecast_linear(ts_arr, px_arr, horizon=3)
    assert list(lin_one) == [50.0, 50.0, 50.0]



def test_harvest_and_synthesize_enriches_hyperliquid_and_t212_cycles(temp_env):
    workspace, cache_dir, _ = temp_env
    with open(os.path.join(workspace, "instruments.conf"), "w", encoding="utf-8") as f:
        f.write("")

    hl_dir = os.path.join(workspace, "statedb", "bots", "hyperliquid")
    os.makedirs(hl_dir, exist_ok=True)
    with open(os.path.join(hl_dir, ".state_HYPE.json"), "w", encoding="utf-8") as f:
        json.dump({
            "qty": 10.0,
            "cost": 380.0,
            "entry_price": 38.0,
            "last_buy_price": 38.0,
            "last_sell_price": 41.2,
            "last_exit_kind": "TP",
            "dca_buys": 1,
        }, f)
    # Backup and paper state files in hyperliquid/ must be ignored
    with open(os.path.join(hl_dir, ".state_HYPE.pre_fee_reconcile_20260822_084538.json"), "w", encoding="utf-8") as f:
        json.dump({"qty": 99.0, "cost": 9999.0}, f)
    with open(os.path.join(hl_dir, ".state_HYPE_long.json"), "w", encoding="utf-8") as f:
        json.dump({"qty": 0.0, "cost": 0.0}, f)

    t212_dir = os.path.join(workspace, "statedb", "bots", "t212")
    os.makedirs(t212_dir, exist_ok=True)
    with open(os.path.join(t212_dir, ".state_SPCX_US_EQ.json"), "w", encoding="utf-8") as f:
        json.dump({
            "qty": 5.0,
            "cost_usd": 150.0,
            "entry_price": 30.0,
            "last_buy_price": 30.0,
            "last_sell_price": 31.5,
            "last_exit_kind": "TP",
            "dca_buys": 0,
            "pos_peak": 32.0,
        }, f)

    hl_inst = MagicMock()
    hl_inst.symbol = "HYPEUSDC"
    hl_inst.provider_name = "hyperliquid"
    hl_inst.base = "HYPE"
    hl_inst.quote = "USDC"
    hl_inst.params = {}
    hl_inst._provider.get_current_price.return_value = 40.0
    hl_inst._provider.free_balance.side_effect = lambda a: 10.0 if a == "HYPE" else 200.0
    hl_inst.open_orders.return_value = []

    t212_inst = MagicMock()
    t212_inst.symbol = "SPCX_US_EQ"
    t212_inst.provider_name = "t212"
    t212_inst.base = "SPCX_US_EQ"
    t212_inst.quote = "USD"
    t212_inst.params = {}
    t212_inst._provider.get_current_price.return_value = 30.9
    t212_inst._provider.free_balance.side_effect = lambda a: 5.0 if a == "SPCX_US_EQ" else 120.0
    t212_inst.open_orders.return_value = []

    gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    gateway.load_tradable_instruments.return_value = {
        "HYPERLIQUID_HYPE": hl_inst,
        "T212_SPCX": t212_inst,
    }

    auditor = DummyLlmClient({"summary": "ok"})
    captured_prompts = auditor.prompts
    reconciler = _reconciler(
        workspace, gemini_auditor=auditor, mode="shadow", notify_enabled=False, intent_gateway=gateway
    )
    _publish_venue_balances_for_test(reconciler)
    sensors = reconciler.harvest_sensors_telemetry()
    ps = sensors.portfolio_summary
    assert list(ps["hyperliquid_cycles"].keys()) == ["HYPEUSDC"]
    assert "SPCX_US_EQ" in ps["t212_cycles"]

    pos_by_sym = {p["symbol"]: p for p in ps["tradable_positions"]}
    assert pos_by_sym["HYPEUSDC"]["active_avg_buy_px"] == 38.0
    assert pos_by_sym["HYPEUSDC"]["pnl_vs_avg_pct"] == 5.26
    assert pos_by_sym["SPCX_US_EQ"]["active_avg_buy_px"] == 30.0
    assert pos_by_sym["SPCX_US_EQ"]["pnl_vs_avg_pct"] == 3.0
    assert pos_by_sym["SPCX_US_EQ"]["trailing_peak"] == 32.0
    assert pos_by_sym["SPCX_US_EQ"]["dd_from_peak_pct"] == -3.44

    reconciler.synthesize_and_diagnose(sensors, reconciler.harvest_log_anomalies(), topic_key="auto_cryptotrade_executor")
    crypto_prompt = captured_prompts[0]
    assert "Hyperliquid Active Cycle Cost & Drawdown Anchors:" in crypto_prompt
    assert "| hyperliquid | HYPEUSDC |" in crypto_prompt
    assert "| 7 (4/7) |" in crypto_prompt
    assert '"venue": "binance" | "kraken" | "hyperliquid"' in crypto_prompt

    reconciler.synthesize_and_diagnose(sensors, reconciler.harvest_log_anomalies(), topic_key="auto_sharetrade_executor")
    share_prompt = captured_prompts[1]
    assert "Trading212 Active Cycle Cost & Drawdown Anchors:" in share_prompt
    assert "| t212 | SPCX_US_EQ | INVEST_RTH | 15 (15/15) |" in share_prompt
    assert '"venue": "t212"' in share_prompt
    assert "- US Equity & Macro Regime:" in share_prompt
    assert "- Fear & Greed:" not in share_prompt
    assert "- Market Breadth:" not in share_prompt
    assert "- Macro Sentiment Advisor:" not in share_prompt

    # Outside US RTH, auto_sharetrade_executor skips LLM evaluation unless force_rth_open=True
    with patch("orchestratorOS.supervisor.autonomous_ai_reconciler.is_us_rth_open", return_value=False):
        closed_rep = reconciler.run_cycle(topic_key="auto_sharetrade_executor")
    assert "closed; cycle skipped" in closed_rep.summary
    assert len(captured_prompts) == 2

    with patch("orchestratorOS.supervisor.autonomous_ai_reconciler.is_us_rth_open", return_value=False):
        forced_rep = reconciler.run_cycle(topic_key="auto_sharetrade_executor", force_rth_open=True)
    assert forced_rep.summary == "ok"
    assert len(captured_prompts) == 3

    # Verify scope="equities" vs scope="crypto" filters recent_ai_intents and active_retry_queue
    now_ts = time.time()
    with open(os.path.join(cache_dir, "autonomous_trade_intents_state.json"), "w", encoding="utf-8") as f:
        json.dump([
            {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "status": "EXECUTED", "suggested_notional_usd": 100.0, "timestamp": now_ts},
            {"decision": "BUY", "symbol": "SPCX_US_EQ", "venue": "t212", "status": "EXECUTED", "suggested_notional_usd": 50.0, "timestamp": now_ts},
        ], f)
    with open(os.path.join(cache_dir, "order_retry_queue.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"lifecycle": "pending", "expires_at_ts": now_ts + 3600, "provider_name": "binance", "symbol": "BTCUSDC", "side": "BUY", "qty": 0.001, "requested_price": 65000.0, "kind": "DCA", "attempts": 1}) + "\n")
        f.write(json.dumps({"lifecycle": "pending", "expires_at_ts": now_ts + 3600, "provider_name": "t212", "symbol": "SPCX_US_EQ", "side": "BUY", "qty": 2.0, "requested_price": 30.5, "kind": "DCA", "attempts": 1}) + "\n")

    eq_snap = reconciler.harvest_sensors_telemetry(asset_scope="equities")
    assert [i["venue"] for i in eq_snap.portfolio_summary.get("recent_ai_intents", [])] == ["t212"]
    assert [r["venue"] for r in eq_snap.portfolio_summary.get("active_retry_queue", [])] == ["t212"]
    assert eq_snap.fear_greed is None
    assert eq_snap.market_breadth is None
    assert eq_snap.sentiment_advisor is None

    cr_snap = reconciler.harvest_sensors_telemetry(asset_scope="crypto")
    assert [i["venue"] for i in cr_snap.portfolio_summary.get("recent_ai_intents", [])] == ["binance"]
    assert [r["venue"] for r in cr_snap.portfolio_summary.get("active_retry_queue", [])] == ["binance"]


def test_reconciler_monitor_and_verify_tools_nan_bool_and_quote_hardening(temp_env, tmp_path, monkeypatch):

    workspace, cache_dir, _ = temp_env

    # 1. AutonomousAIReconciler constructor validates lookback_hours, mode, and string supervisor_notify
    for bad_lb in (True, False, 0, -5, float("nan"), float("inf")):
        try:
            AutonomousAIReconciler(workspace_dir=workspace, lookback_hours=bad_lb)
            raise AssertionError(f"Expected ValueError for lookback_hours={bad_lb!r}")
        except ValueError:
            pass
    try:
        AutonomousAIReconciler(workspace_dir=workspace, mode=True)
        raise AssertionError("Expected ValueError for boolean mode")
    except ValueError:
        pass

    with open(os.path.join(workspace, "order_guard.conf"), "w", encoding="utf-8") as f:
        f.write("supervisor_mode = \"shadow\"\nsupervisor_notify = true\n")
    rec_str_notify = _reconciler(workspace)
    assert rec_str_notify.mode == "shadow"
    assert rec_str_notify.notify_enabled is True

    # 2. normalize_trading_decisions ignores boolean confidence when sorting
    decs = normalize_trading_decisions({
        "market_trading_decisions": [
            {"venue": "binance", "symbol": "BTCUSDC", "decision": "BUY", "confidence": True},
            {"venue": "binance", "symbol": "TAOUSDC", "decision": "BUY", "confidence": 0.91},
        ]
    })
    assert [d["symbol"] for d in decs] == ["TAOUSDC", "BTCUSDC"]

    # 3. cache_current_price.json picks the latest sample item[-1] and write_audit_artifact sanitizes NaN
    with open(os.path.join(cache_dir, "cache_current_price.json"), "w", encoding="utf-8") as f:
        json.dump({"items": {"TAOUSDC": [[1000, 200.0], [2000, 265.5]]}}, f)
    snap = rec_str_notify.harvest_sensors_telemetry()
    assert snap.prices_and_trends["TAOUSDC"]["price"] == 265.5

    rec_str_notify.state_file = os.path.join(cache_dir, "auto_cryptotrade_executor_eval.json")
    rec_str_notify.heartbeat_file = os.path.join(cache_dir, "auto_cryptotrade_executor.heartbeat")
    nan_report = SupervisorAuditReport(
        ts=time.time(),
        mode="shadow",
        summary="NaN guard test",
        market_trading_decision={"symbol": "TAOUSDC", "confidence": float("nan")},
    )
    rec_str_notify.write_audit_artifact(nan_report)
    with open(rec_str_notify.state_file, "r", encoding="utf-8") as f:
        persisted = json.load(f)
    assert persisted["market_trading_decision"]["confidence"] is None

    # 4. FleetHealthMonitor sanitizes sensor floats, strips quotes in order_guard.conf, and parses latest_overnight.log
    with open(os.path.join(cache_dir, "geopolitical_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"threat_level": None, "risk_score": True, "summary": None}, f)
    with open(os.path.join(cache_dir, "fear_greed_collect.json"), "w", encoding="utf-8") as f:
        json.dump({"value": "bad_val"}, f)
    mon = FleetHealthMonitor(workspace_dir=workspace)
    assert mon.get_autonomous_modes()["supervisor_mode"] == "shadow"
    s_stat = mon.gather_sensor_status()
    assert s_stat["geopolitical_threat"] == {"threat_level": "NORMAL", "risk_score": 0.0, "summary": ""}
    assert s_stat["fear_greed"] is None

    fake_ssh_out = (
        "RUNNING\n"
        "==> /home/predut/mptrade/logs/overnight_runs/latest_overnight.log <==\n"
        "[2026-10-26 23:10:00] [STAGE 5A] Running Core Strategy Unit Tests\n"
        "1876 passed in 14.2s\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=fake_ssh_out, stderr=""),
    )
    dev_prog = mon.check_dev_backtest_progress()
    assert dev_prog["running"] is True
    assert dev_prog["current_step"] == "[2026-10-26 23:10:00] [STAGE 5A] Running Core Strategy Unit Tests"
    assert dev_prog["last_log_line"] == "1876 passed in 14.2s"

    # 5. verify_tools: pnl_report.binance_symbol and watch_trade_decisions.position
    fake_bn = SimpleNamespace(
        fetch_remote_trades_with_client=lambda sym, st, strict=False: [
            "bad",
            {"side": "BUY", "price": "200.0", "qty": "1.5", "time": 1000},
            {"side": "BUY", "price": "-5.0", "qty": "1.0", "time": 1500},
            {"side": "SELL", "price": "220.0", "qty": "0.5", "time": 2000},
        ]
    )
    monkeypatch.setattr(pnl_report.mkt, "provider_by_name", lambda name: fake_bn if name == "binance" else None)
    monkeypatch.setattr(pnl_report.mkt, "get_current_price", lambda sym: "230.0")
    res_pnl = pnl_report.binance_symbol("TAOUSDC")
    assert res_pnl["realized"] == 10.0
    assert res_pnl["pos"] == 1.0
    assert res_pnl["unreal"] == 30.0

    raw_orders = [
        {"executedQty": "2.0", "cummulativeQuoteQty": "500.0", "time": 1000},
        {"executedQty": "1.0", "price": "280.0", "updateTime": 2000},
    ]
    monkeypatch.setattr(
        watch_trade_decisions.apiorders,
        "get_trade_orders",
        lambda side, sym, maxage: raw_orders if side == "BUY" else [],
    )
    avg_w, net_w, sells_w, last_w = watch_trade_decisions.position("TAOUSDC")
    assert round(avg_w, 2) == 260.0
    assert net_w == 3.0
    assert last_w == 280.0


def test_vs_btc_relative_telemetry_and_capital_rotation_prompt(temp_env):
    workspace, cache_dir, _ = temp_env

    # 1. compute_24h_price_metrics computes 1m/3m/5m/6h/12h/24h changes, 15m tape, and 24h range geometry
    now_ms = 1_700_000_000_000.0
    series_24h = [
        [now_ms - 24 * 3600 * 1000, 100.0],
        [now_ms - 12 * 3600 * 1000, 102.0],
        [now_ms - 6 * 3600 * 1000, 104.0],
        [now_ms - 3 * 3600 * 1000, 105.0],
        [now_ms - 1 * 3600 * 1000, 108.0],
        [now_ms - 15 * 60 * 1000, 112.0],
        [now_ms - 5 * 60 * 1000, 111.0],
        [now_ms - 3 * 60 * 1000, 109.5],
        [now_ms - 1 * 60 * 1000, 109.8],
        [now_ms, 110.0],
    ]
    m24 = compute_24h_price_metrics(series_24h)
    assert m24.get("chg_24h_pct") == 10.0
    assert m24.get("chg_12h_pct") == 7.84
    assert m24.get("chg_6h_pct") == 5.77
    assert m24.get("chg_1h_pct") == 1.85
    assert m24.get("chg_5m_pct") == -0.9
    assert m24.get("chg_3m_pct") == 0.46
    assert m24.get("chg_1m_pct") == 0.18
    assert m24.get("dd_24h_high_pct") == -1.79
    assert m24.get("bounce_24h_low_pct") == 10.0
    assert m24.get("span_24h_pct") == 12.0
    assert m24.get("pos_24h_pct") == 83.3
    assert isinstance(m24.get("recent_tape_15m"), list) and len(m24["recent_tape_15m"]) >= 4

    # 1A. load_symbol_price_series reads cache_365_price_<SYM>.jsonl and overlays cache_current_price.json
    arch_365 = os.path.join(cache_dir, "cache_365_price_SOLUSDC.jsonl")
    with open(arch_365, "w", encoding="utf-8") as f:
        for h_back in (48, 24, 12, 6, 3, 1):
            f.write(json.dumps({"s": "SOLUSDC", "i": [now_ms - h_back * 3600_000, 150.0 + (48 - h_back) * 0.5]}) + "\n")
    cur_items = {
        "SOLUSDC": [
            [now_ms - 180_000, 173.0],
            [now_ms - 60_000, 173.5],
            [now_ms, 174.0],
        ]
    }
    sol_24h, sol_7d = load_symbol_price_series(cache_dir, "SOLUSDC", current_price_items=cur_items)
    assert len(sol_24h) >= 7
    assert len(sol_7d) >= 6
    sol_m24 = compute_24h_price_metrics(sol_24h)
    assert "chg_24h_pct" in sol_m24 and "chg_1m_pct" in sol_m24

    # Series shorter than 4h omits 6h/12h/24h
    series_short = [
        [now_ms - 3 * 3600 * 1000, 100.0],
        [now_ms, 105.0],
    ]
    m_short = compute_24h_price_metrics(series_short)
    assert "chg_24h_pct" not in m_short
    assert "chg_12h_pct" not in m_short
    assert "chg_6h_pct" not in m_short

    # 1B. compute_cross_btc_metrics computes ALT/BTC 24h range position, beta, and correlation
    btc_pts = [[now_ms - (10 - i) * 300_000, 80000.0 * (1.0 + 0.002 * i)] for i in range(11)]
    alt_pts = [[now_ms - (10 - i) * 300_000, 250.0 * (1.0 + 0.004 * i)] for i in range(11)]
    cross = compute_cross_btc_metrics(alt_pts, btc_pts)
    assert cross.get("alt_btc_pos_24h_pct") == 100.0
    assert cross.get("beta_btc_24h") is not None and cross["beta_btc_24h"] > 1.5
    assert cross.get("corr_btc_24h") is not None and cross["corr_btc_24h"] > 0.95

    # 2. Test synthesize_and_diagnose prompt generation with multi-horizon vs_btc, alt_btc_24h, and zero prescriptive rules
    auditor = DummyLlmClient({
        "summary": "Market rotation test",
        "market_trading_decisions": [{"decision": "HOLD", "symbol": "TAOUSDC", "venue": "binance", "confidence": 0.9}],
    })
    captured_prompts = auditor.prompts
    reconciler = _reconciler(workspace, cache_dir=cache_dir, logs_dirs=[], gemini_auditor=auditor, mode="shadow")

    sensors = TelemetrySensorSnapshot(
        prices_and_trends={
            "BTCUSDC": {
                "price": 85000.0,
                "trend": 1,
                "growth_coefficient": 0.02,
                "chg_15m_pct": 0.5,
                "chg_30m_pct": 0.8,
                "chg_1h_pct": 2.0,
                "chg_3h_pct": 3.0,
                "chg_6h_pct": 3.5,
                "chg_12h_pct": 4.2,
                "chg_24h_pct": 5.0,
                "chg_7d_pct": 6.0,
                "low_24h": 80000.0,
                "high_24h": 86000.0,
                "low_7d": 78000.0,
                "high_7d": 86000.0,
            },
            "TAOUSDC": {
                "price": 260.0,
                "trend": 1,
                "growth_coefficient": 0.01,
                "chg_15m_pct": 0.2,
                "chg_30m_pct": 0.4,
                "chg_1h_pct": 1.0,
                "chg_3h_pct": 2.5,
                "chg_6h_pct": 4.5,
                "chg_12h_pct": 6.2,
                "chg_24h_pct": 8.0,
                "chg_7d_pct": 18.0,
                "low_24h": 240.0,
                "high_24h": 270.0,
                "low_7d": 215.0,
                "high_7d": 270.0,
                "alt_btc_pos_24h_pct": 74.5,
                "alt_btc_dd_24h_high_pct": -1.2,
                "alt_btc_bounce_24h_low_pct": 3.4,
                "beta_btc_24h": 1.42,
                "corr_btc_24h": 0.65,
            },
            "AAPL_US_EQ": {
                "price": 230.0,
                "trend": 0,
                "growth_coefficient": 0.0,
                "chg_15m_pct": 0.1,
                "chg_30m_pct": 0.2,
                "chg_1h_pct": 0.5,
                "chg_3h_pct": 0.6,
                "chg_24h_pct": 1.0,
                "low_24h": 228.0,
                "high_24h": 232.0,
            },
            "XBTUSD": {
                "price": 85010.0,
                "trend": 1,
                "growth_coefficient": 0.02,
                "chg_15m_pct": 0.5,
                "chg_1h_pct": 2.0,
                "chg_24h_pct": 5.0,
            },
        }
    )

    trade_spec = topic_spec("auto_trade_executor")
    reconciler.synthesize_and_diagnose(sensors, trade_spec, topic_key="auto_cryptotrade_executor")
    assert len(captured_prompts) == 1
    prompt = captured_prompts[0]

    # Verify full multi-horizon vs_btc and alt_btc_24h range geometry + beta/corr on TAOUSDC
    assert "vs_btc(15m=-0.30%, 1h=-1.00%, 6h=+1.00%, 24h=+3.00%, 7d=+12.00%)" in prompt
    assert "alt_btc_24h(pos=74.5%, dd_high=-1.20%, bounce_low=+3.40%, beta=1.42, corr=0.65)" in prompt
    assert "dd_high=-3.70%, bounce_low=+8.33%, span=12.5%" in prompt
    # Verify BTC and XBT do not have vs_btc
    btc_line = [ln for ln in prompt.splitlines() if "BTCUSDC" in ln][0]
    assert "vs_btc" not in btc_line
    xbt_line = [ln for ln in prompt.splitlines() if "XBTUSD" in ln][0]
    assert "vs_btc" not in xbt_line
    # Verify equities do not have vs_btc
    eq_line = [ln for ln in prompt.splitlines() if "AAPL_US_EQ" in ln][0]
    assert "vs_btc" not in eq_line
    # Verify prescriptive rotation cliches and pre-judged BULL/BEAR trend labels were removed
    assert "INTER-MARKET CAPITAL ROTATION PRINCIPLE" not in prompt
    assert "Phase 1 (BTC Breakout" not in prompt
    assert "Trend=BULL" not in prompt
    assert "Trend=BEAR" not in prompt
    assert "Growth=" not in prompt
    assert "[T=" not in prompt


def test_xbt_alias_7d_archive_with_24h_present_and_cross_venue_inheritance(tmp_path):
    """Verifies XBT<->BTC alias resolution, 7d archive extraction when 24h cache is full,
    cross-venue trends_data['items'] inheritance, and gateway price fallback to cache_24_price.
    """

    assert "BTCUSDC" in cache_symbol_variants("XBTUSD")
    assert "XBTUSD" in cache_symbol_variants("BTCUSDC")
    assert resolve_binance_lookup_symbol("XBTUSD") == "BTCUSDT"

    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    now_ms = 1_760_000_000_000

    # 1. Write full 24h series in cache_24_price_BTCUSDC.json AND 7d history in cache_365_price_BTCUSDC.jsonl
    pts_24h = [[now_ms - (24 - i) * 3600 * 1000, 80000.0 + i * 200.0] for i in range(25)]
    (cache_dir / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps({"items": {"BTCUSDC": pts_24h}}), encoding="utf-8"
    )
    arch_lines = [
        json.dumps({"s": "OTHERCOIN", "i": [int((now_ms - 6 * 86400 * 1000) / 1000), 999999.0]}),
        json.dumps({"s": "BTCUSDC", "i": [int((now_ms - 6 * 86400 * 1000) / 1000), 75000.0]}),
        json.dumps({"s": "BTCUSDC", "i": [int((now_ms - 3 * 86400 * 1000) / 1000), 78000.0]}),
        json.dumps({"s": "BTCUSDC", "i": [int(now_ms / 1000), 84800.0]}),
    ]
    (cache_dir / "cache_365_price_BTCUSDC.jsonl").write_text("\n".join(arch_lines) + "\n", encoding="utf-8")

    # Single-tick current price item for BTCUSDC, looked up via XBTUSD
    s24, v7d = load_symbol_price_series(
        str(cache_dir), "XBTUSD", current_price_items={"BTCUSDC": [[now_ms + 5000, 85000.0]]}
    )
    assert len(s24) >= 25
    assert s24[-1][1] == 85000.0
    # Ensure OTHERCOIN row was filtered out and 7d values end with latest live price
    assert 999999.0 not in v7d
    assert v7d[0] == 75000.0
    assert v7d[-1] == 85000.0

    # 2. Verify harvest_sensors_telemetry inherits slopes from trends_data['items'] and microstructure for XBTUSD
    (cache_dir / "cache_short_trend.json").write_text(
        json.dumps({
            "items": {
                "BTCUSDC": {
                    "current_price": None,
                    "final_trend": 1,
                    "slope_full": 0.0012,
                    "gradient_recent_fast": 0.0025,
                    "epsilon": 0.0005,
                    "vol_1h_pct": 1.4,
                    "dynamic": {
                        "222": {"slope_full": 0.003, "final_trend": 1},
                        "900": {"slope_full": 0.002, "final_trend": 1},
                        "9000": {"slope_full": 0.001, "final_trend": 1},
                    },
                },
                "XBTUSD": {"current_price": None},
            }
        }),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_BTCUSDC.json").write_text(
        json.dumps({"imbalance_ratio": 0.42, "bid_depth_usd": 500000, "ask_depth_usd": 250000}),
        encoding="utf-8",
    )
    kraken_dir = tmp_path / "statedb" / "bots" / "kraken"
    kraken_dir.mkdir(parents=True, exist_ok=True)
    (kraken_dir / ".state_XBTUSD.json").write_text(
        json.dumps({"qty": 0.01, "cost": 800.0, "entry_price": 80000.0}),
        encoding="utf-8",
    )

    reconciler = _reconciler(tmp_path, mode="shadow", notify_enabled=False)
    snap = reconciler.harvest_sensors_telemetry(include_fleet=False, asset_scope="crypto")
    assert snap.prices_and_trends["BTCUSDC"]["price"] == 84800.0
    assert snap.prices_and_trends["XBTUSD"]["price"] == 84800.0
    assert snap.prices_and_trends["XBTUSD"]["slope_15m"] == 0.002
    assert snap.prices_and_trends["XBTUSD"]["chg_7d_pct"] == round(((84800.0 - 75000.0) / 75000.0) * 100.0, 2)
    assert snap.microstructure["XBTUSD"]["ob_imbalance"] == 0.42
    assert snap.portfolio_summary["kraken_cycles"]["XBTUSD"]["dd_pct"] == 6.0

    # 3. Verify gateway resolves BTCUSD -> XBTUSD on Kraken and falls back to cache_24_price when cache_current_price is absent
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path), mode="shadow", notify_enabled=False)
    fake_kraken_xbt = SimpleNamespace(
        name="KRAKEN_XBT",
        provider_name="kraken",
        symbol="XBTUSD",
        base="XBT",
        quote="USD",
        enabled=True,
        _provider=SimpleNamespace(),
    )
    resolved = gw.resolve_instrument("BTCUSD", venue="kraken", instruments_map={"KRAKEN_XBT": fake_kraken_xbt})
    assert resolved is fake_kraken_xbt
    assert gw._get_live_price(fake_kraken_xbt) == 84800.0


def test_kraken_tradable_pairs_xstocks_and_hyperliquid_long_state_symmetry(tmp_path):
    """Verify:
    1. KRAKEN_TRADABLE_PAIRS=HYPEUSD restricts Kraken tradable pairs to HYPEUSD (+ listed xStocks)
       while keeping KRAKEN_CACHE_PAIRS=HYPEUSD,TAOUSD,ADAUSD for reference data collection.
    2. Hyperliquid .state_HYPE_long.json is harvested into hyperliquid_cycles['HYPEUSDC'] with
       last_buy_price from last_open_price and resting_orders from orders.
    3. Kraken xStock holdings (SPCXx.T) and allocation parameters are harvested into kraken_xstocks
       and exposed in both crypto and equities (t212) scopes, linked with SPCX_US_EQ.
    """

    assert normalize_cache_base_asset("SPCXx.T") == "SPCX"
    assert canonical_base_asset("XBTUSD") == "BTC"
    assert canonical_base_asset("XXBTZUSD") == "BTC"
    assert canonical_base_asset("BTCUSDC") == "BTC"
    assert canonical_base_asset("HYPEUSDC") == "HYPE"
    assert canonical_base_asset("SPCXx.T") == "SPCX"
    assert canonical_base_asset("NVDA_US_EQ") == "NVDA"
    assert split_symbol_assets("XXBTZUSD") == ("XBT", "USD")
    assert split_symbol_assets("NVDA_US_EQ") == ("NVDA", "USD")
    assert split_symbol_assets("SPCXx.TUSD") == ("SPCX", "USD")
    assert "SPCX_US_EQ" in cache_symbol_variants("SPCXUSD")
    assert "SPCXUSD" in cache_symbol_variants("SPCX_US_EQ")

    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kraken_dir = tmp_path / "kraken"
    kraken_dir.mkdir(parents=True, exist_ok=True)
    hl_dir = tmp_path / "hyperliquid"
    hl_dir.mkdir(parents=True, exist_ok=True)
    hl_state_dir = tmp_path / "statedb" / "bots" / "hyperliquid"
    hl_state_dir.mkdir(parents=True, exist_ok=True)
    t212_dir = tmp_path / "statedb" / "bots" / "t212"
    t212_dir.mkdir(parents=True, exist_ok=True)

    (kraken_dir / "kraken_bot.conf").write_text(
        "KRAKEN_PAIR=HYPEUSD\n"
        "KRAKEN_CACHE_PAIRS=HYPEUSD,TAOUSD,ADAUSD\n"
        "KRAKEN_TRADABLE_PAIRS=HYPEUSD\n"
        "XSTOCK_REGEX=SPCX|SPACEX\n"
        "XSTOCK_ALLOC_PRICE=141.75\n"
        "XSTOCK_TP_ALERT_PCT=41\n"
        "XSTOCK_TP2_ALERT_PCT=81\n"
        "XSTOCK_SL_ALERT_PCT=12\n"
        "XSTOCK_YAHOO=SPCX\n",
        encoding="utf-8",
    )
    (kraken_dir / "xstock_state.json").write_text(
        json.dumps({
            "known_assets": {"SPCXx.T": 15.74655, "AAPLx.T": 2e-06, "USDC": 2020.0},
            "allocated": {"asset": "SPCXx.T", "qty": 4.2786, "ts": 1781276702.0},
            "pair": None,
        }),
        encoding="utf-8",
    )
    (hl_state_dir / ".state_HYPE_long.json").write_text(
        json.dumps({
            "qty": 1.66,
            "cost": 98.027928,
            "entry_price": 59.052968,
            "dca_buys": 0,
            "last_open_price": 59.052968,
            "realized_pnl": 18.45,
            "tp_sold": [1, 2],
            "orders": [{"oid": 359202348244, "side": "sell", "px": 59.347, "sz": 1.66, "role": "close"}],
        }),
        encoding="utf-8",
    )
    (hl_dir / "signal.json").write_text(
        json.dumps({"regime": "BULLISH_FLOW", "score": 0.78}),
        encoding="utf-8",
    )
    (hl_state_dir / ".state_dn_HYPE.json").write_text(
        json.dumps({"qty": 999.0, "cost": 99999.0}),
        encoding="utf-8",
    )
    (t212_dir / ".state_SPCX_US_EQ.json").write_text(
        json.dumps({
            "qty": 2.442965,
            "cost_usd": 386.54,
            "entry_price": 158.2257,
            "last_buy_price": 158.2257,
            "dca_buys": 0,
        }),
        encoding="utf-8",
    )
    (t212_dir / ".state_NVDA_US_EQ.json").write_text(
        json.dumps({
            "qty": 3.0,
            "cost_usd": 360.0,
            "entry_price": 120.0,
            "last_buy_price": 120.0,
            "dca_buys": 1,
        }),
        encoding="utf-8",
    )
    now_ms = int(time.time() * 1000)
    (cache_dir / "cache_current_price.json").write_text(
        json.dumps({
            "items": {
                "BTCUSDC": 85000.0,
                "TAOUSDC": 340.0,
                "HYPEUSD": 62.0,
                "HYPEUSDC": 62.062,
                "SPCX_US_EQ": 170.1,
                "NVDA_US_EQ": 132.0,
            }
        }),
        encoding="utf-8",
    )
    for sym_s, base_px, pct_step in (
        ("BTCUSDC", 82000.0, 0.0015),
        ("TAOUSDC", 310.0, 0.0030),
        ("HYPEUSDC", 58.0, 0.0025),
        ("NVDA_US_EQ", 125.0, 0.0020),
        ("SPCX_US_EQ", 162.0, 0.0010),
    ):
        pts = [
            [now_ms - (24 - i) * 3_600_000, round(base_px * (1.0 + i * pct_step), 4)]
            for i in range(25)
        ]
        (cache_dir / f"cache_24_price_{sym_s}.json").write_text(
            json.dumps({"items": {sym_s: pts}}),
            encoding="utf-8",
        )
    (cache_dir / "orderbook_depth_HYPEUSD.json").write_text(
        json.dumps({"imbalance_ratio": 0.61, "bid_depth_usd": 120000, "ask_depth_usd": 78000}),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_ADAUSD.json").write_text(
        json.dumps({"imbalance_ratio": 0.44, "bid_depth_usd": 90000, "ask_depth_usd": 110000}),
        encoding="utf-8",
    )

    assert discover_kraken_cache_pairs(str(tmp_path)) == [("HYPEUSD", "HYPE", "USD")]

    reconciler = _reconciler(tmp_path, mode="shadow", notify_enabled=False)
    snap_crypto = reconciler.harvest_sensors_telemetry(include_fleet=False, asset_scope="crypto")
    hl_cyc = snap_crypto.portfolio_summary.get("hyperliquid_cycles", {})
    assert "HYPEUSDC" in hl_cyc
    assert "DN_HYPEUSDC" not in hl_cyc
    assert hl_cyc["HYPEUSDC"]["qty"] == 1.66
    assert hl_cyc["HYPEUSDC"]["last_buy_price"] == 59.052968
    assert hl_cyc["HYPEUSDC"]["realized_pnl_usd"] == 18.45
    assert hl_cyc["HYPEUSDC"]["tp_sold_levels"] == [1, 2]
    assert hl_cyc["HYPEUSDC"]["resting_orders"][0]["px"] == 59.347
    assert "hyperliquid_signal" not in snap_crypto.portfolio_summary

    # Reference microstructure for ADAUSD is harvested even when ADAUSD is not traded
    assert snap_crypto.microstructure["ADAUSD"]["ob_imbalance"] == 0.44
    assert snap_crypto.microstructure["HYPEUSDC"]["ob_imbalance"] == 0.61

    xs_crypto = snap_crypto.portfolio_summary.get("kraken_xstocks", {})
    assert xs_crypto["underlying"] == "SPCX"
    assert xs_crypto["t212_sibling"] == "SPCX_US_EQ"
    assert xs_crypto["holdings"]["SPCXx.T"] == 15.74655
    assert xs_crypto["alloc_price"] == 141.75
    assert xs_crypto["live_price"] == 170.1
    assert xs_crypto["pnl_vs_alloc_pct"] == 20.0
    assert xs_crypto["t212_sibling_cycle"]["qty"] == 2.442965

    # Verify cross_market_context provides raw multi-horizon telemetry without pre-judged correlations or sync labels
    cmc_crypto = snap_crypto.portfolio_summary.get("cross_market_context", {})
    assert "market_sync_pattern" not in cmc_crypto
    assert "cross_asset_correlations_24h" not in cmc_crypto
    assert "NVDA_US_EQ" in cmc_crypto.get("equity_bellwethers", {})
    assert cmc_crypto["equity_bellwethers"]["NVDA_US_EQ"]["t212_cycle"]["qty"] == 3.0
    assert "chg_24h_pct" in cmc_crypto["equity_bellwethers"]["NVDA_US_EQ"]

    snap_eq = reconciler.harvest_sensors_telemetry(include_fleet=False, asset_scope="equities")
    assert "kraken_xstocks" in snap_eq.portfolio_summary
    assert snap_eq.portfolio_summary["kraken_xstocks"]["holdings"]["SPCXx.T"] == 15.74655
    cmc_eq = snap_eq.portfolio_summary.get("cross_market_context", {})
    assert "BTC" in cmc_eq.get("crypto_bellwethers", {})
    assert "TAO" in cmc_eq.get("crypto_bellwethers", {})
    assert "chg_24h_pct" in cmc_eq["crypto_bellwethers"]["TAO"]
    assert "cross_asset_correlations_24h" not in cmc_eq

    # Verify prompt deduplicates HYPEUSDC + HYPEUSD in Sections 3 and 3B while showing sibling venue price & raw cross-market context
    reconciler.gemini_auditor = DummyLlmClient({"summary": "ok", "trade_intents": []})
    reconciler.synthesize_and_diagnose(snap_crypto, LogEventSummary(0, 0, 0), topic_key="auto_cryptotrade_executor")
    u_prompt = reconciler.gemini_auditor.last_prompt
    assert "* HYPEUSDC (sibling venue: HYPEUSD=$62.00 [-0.10%]): Price=$62.06" in u_prompt
    assert "\n  * HYPEUSD: Price=" not in u_prompt
    assert "    - Book: ob_imbalance=0.61" in u_prompt
    # KRAKEN_ADA disabled: renders as a compact observe-only bellwether row, not a full tradable card.
    assert "| ADAUSD |" in u_prompt
    assert "  * ADAUSD:\n    - Book:" not in u_prompt
    assert "realized_pnl=+$18.45, tp_sold=[1, 2]" in u_prompt
    assert "API-TRADABLE 24/7 on 'kraken' at 0bps maker/taker fee" in u_prompt
    assert "Cross-Market US Equities Telemetry" not in u_prompt
    assert "Realized 24h Cross-Asset Correlation" not in u_prompt
    assert "Hyperliquid Bot Signal Telemetry" not in u_prompt

    reconciler.synthesize_and_diagnose(snap_eq, LogEventSummary(0, 0, 0), topic_key="auto_sharetrade_executor")
    eq_prompt = reconciler.gemini_auditor.last_prompt
    assert "Cross-Market Live Crypto Telemetry (Raw 24/7 Prices, Multi-Horizon Deltas & Microstructure)" in eq_prompt
    assert "TAO decentralized AI proxy" not in eq_prompt


def test_technical_repair_ssot_normalization_and_manifest_unification(tmp_path):
    """Verify Single Source of Truth (SSOT) normalization across all auto_technical_repair targets and actions."""

    (tmp_path / "procs.conf").write_text(
        "rtrade.py|$ROOT|python rtrade.py|rtrade|cachedb/rtrade.heartbeat|180|fleet\n"
        "hyperliquid/hl_bot.py|$ROOT/hyperliquid|python hl_bot.py|HL-bot|cachedb/HL-bot.heartbeat|600|bot\n"
        "market_monitor/price_watcher.py|$ROOT|python market_monitor/price_watcher.py|price_watcher|cachedb/price_watcher.heartbeat|180|fleet\n",
        encoding="utf-8",
    )

    manifest = parse_procs_manifest(str(tmp_path), include_stdout_with_heartbeat_file=True)
    assert len(manifest) == 3
    assert fleet_script_basenames(str(tmp_path)) == {"rtrade.py", "price_watcher.py"}
    # Dedicated .heartbeat file also appends logs/<stem>.log when include_stdout_with_heartbeat_file=True
    assert any(p.endswith("logs/rtrade.log") for p in manifest[0]["hb_files"])

    # Alias/stem resolution for bots and modules
    assert resolve_manifest_process("hl_bot", str(tmp_path))["name"] == "HL-bot"
    assert resolve_manifest_process("hyperliquid/hl_bot.py", str(tmp_path))["name"] == "HL-bot"
    assert resolve_manifest_process("price_watcher.py", str(tmp_path))["name"] == "price_watcher"

    # Synonym & target alias normalization (RESTART_BOT + FLEET/wgpia0/dns/SYSTEM -> canonical actions)
    n_bot = normalize_repair_action({"action": "REBOOT_BOT", "bot": "hl_bot.py", "reason": "stale"}, str(tmp_path))
    assert n_bot["action"] == "RESTART_BOT"
    assert n_bot["symbol"] == "HL-bot"
    assert n_bot["venue"] == "fleet"
    assert n_bot["matched_process"]["clean_pattern"] == "hyperliquid/hl_bot.py"

    n_fleet = normalize_repair_action({"action": "RESTART_BOT", "symbol": "all_bots", "reason": "all wedged"}, str(tmp_path))
    assert n_fleet["action"] == "RESTART_FLEET"
    assert n_fleet["venue"] == "fleet"

    n_vpn = normalize_repair_action({"action": "RESTART_MODULE", "target": "wgpia0", "reason": "tunnel down"}, str(tmp_path))
    assert n_vpn["action"] == "RESTART_VPN"
    assert n_vpn["venue"] == "system"

    n_dns = normalize_repair_action({"action": "FIX_DNS", "target": "systemd-resolved"}, str(tmp_path))
    assert n_dns["action"] == "PIN_DNS"

    n_sys = normalize_repair_action({"action": "RESTART_BOT", "symbol": "full_system"}, str(tmp_path))
    assert n_sys["action"] == "REBOOT_SYSTEM"
    assert n_sys["venue"] == "system"

    n_cancel = normalize_repair_action(
        {"action": "CANCEL_STALE_ORDER", "provider": "Trading212", "symbol": "SPCX_US_EQ", "orderId": 778899.0},
        str(tmp_path),
    )
    assert n_cancel["action"] == "CANCEL_STALE_ORDER"
    assert n_cancel["venue"] == "t212"
    assert n_cancel["order_id"] == "778899"

    # check_cache_coherence supports scalar + fetchtime, dict, and list currentprice entries + cross-venue variants
    now_s = time.time()
    with (
        patch.object(ccc, "expected_symbols", return_value=["BTCUSDC", "HYPEUSD", "SPCX_US_EQ"]),
        patch.object(
            ccc,
            "read_json_dict",
            side_effect=lambda path, **_kw: (
                {
                    "items": {
                        "BTCUSDC": {"ts": now_s - 5, "current_price": 65000.0, "gradient_recent": 0.1},
                        "HYPEUSDC": {"ts": now_s - 5, "current_price": 42.5, "gradient_recent": 0.2},
                        "SPCX": {"ts": now_s - 5, "current_price": 12.3, "gradient_recent": 0.05},
                    }
                }
                if str(path).endswith("cache_short_trend.json")
                else {
                    "fetchtime": {"BTCUSDC": now_s - 1.2, "HYPEUSDC": now_s - 1.5},
                    "items": {
                        "BTCUSDC": 65000.0,
                        "HYPEUSDC": {"price": 42.5, "ts": now_s - 1.5},
                        "SPCX": [[(now_s - 1.0) * 1000.0, 12.3]],
                    },
                }
            ),
        ),
    ):
        assert ccc.main() == 0

    for sys_act in ("RESTART_FLEET", "RESTART_VPN", "PIN_DNS", "REBOOT_SYSTEM"):
        cmd_desc = build_system_admin_command(sys_act, admin_bin="/nonexistent/trading-admin")
        assert cmd_desc is not None
        assert cmd_desc[0][:2] == ["sudo", "-n"]

    # Patch target boundary & secret file protection
    cfg_file = tmp_path / "order_guard.conf"
    cfg_file.write_text("supervisor_mode = enforce\n", encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("SECRET=1\n", encoding="utf-8")
    ok_path, err = resolve_patchable_target("order_guard.conf", str(tmp_path))
    assert ok_path == os.path.realpath(str(cfg_file)) and err is None
    bad_env, env_err = resolve_patchable_target(".env", str(tmp_path))
    assert bad_env is None and "protected secret" in env_err
    assert "REBOOT_SYSTEM" in ALL_REPAIR_ACTIONS
    assert "CONFIG_ERROR" in ALL_DIAGNOSED_CATEGORIES

    # Heartbeat freshness evaluation and fleet sensor status SSOT
    now_t = 1_700_000_000.0
    hb1 = tmp_path / "hb1.heartbeat"
    hb1.write_text("ok", encoding="utf-8")
    os.utime(str(hb1), (now_t - 5.0, now_t - 5.0))
    hb2 = tmp_path / "hb2.heartbeat"
    hb2.write_text("ok", encoding="utf-8")
    os.utime(str(hb2), (now_t - 15.0, now_t - 15.0))

    is_fresh, age_s, max_stale, st_path = evaluate_heartbeat_files_freshness(
        [str(hb1), str(hb2)], 20.0, now_t
    )
    assert is_fresh is True
    assert age_s == 15.0

    is_fresh, _, max_stale, st_path = evaluate_heartbeat_files_freshness(
        [str(hb1), str(hb2)], 10.0, now_t
    )
    assert is_fresh is False
    assert max_stale == 15.0
    assert st_path == str(hb2)

    is_fresh, _, max_stale, st_path = evaluate_heartbeat_files_freshness(
        [str(hb1), str(tmp_path / "missing.heartbeat")], 20.0, now_t, fallback_start_ts=now_t - 30.0
    )
    assert is_fresh is False
    assert max_stale == 30.0

    (tmp_path / "geopolitical_eval.json").write_text(
        json.dumps({"threat_level": "ELEVATED", "risk_score": 0.65, "summary": "Middle East tensions"}),
        encoding="utf-8",
    )
    (tmp_path / "fear_greed_collect.json").write_text(json.dumps({"value": 28.0}), encoding="utf-8")
    sensors = summarize_fleet_sensor_status(str(tmp_path))
    assert sensors["geopolitical_threat"]["threat_level"] == "ELEVATED"
    assert sensors["geopolitical_threat"]["risk_score"] == 0.65
    assert sensors["fear_greed"] == 28.0



def test_extract_current_price_item_instrument_resolution_and_trailing_state_normalization(tmp_path):
    """Verify extract_current_price_item, canonical base priority in resolve_instrument, and trailing_state key normalization."""

    # 1. extract_current_price_item handles scalar, 1-element list, [ts, px] series, and dicts
    assert extract_current_price_item(85123.5) == 85123.5
    assert extract_current_price_item([85123.5]) == 85123.5
    assert extract_current_price_item([[1700000000000, 84000.0], [1700000060000, 85500.0]]) == 85500.0
    assert extract_current_price_item({"price": "86000.25"}) == 86000.25
    assert extract_current_price_item({"c": 86100.0}) == 86100.0
    assert extract_current_price_item(True) is None
    assert extract_current_price_item(-5.0) is None
    assert extract_current_price_item([]) is None

    # 2. resolve_instrument prefers exact canonical base asset (ETH -> ETHUSDC) over prefix match (ETHFIUSDC)
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path), notify_enabled=False)
    inst_ethfi = MagicMock(symbol="ETHFIUSDC", provider_name="binance", base="ETHFI", quote="USDC")
    inst_eth = MagicMock(symbol="ETHUSDC", provider_name="binance", base="ETH", quote="USDC")
    instruments = {"ETHFIUSDC": inst_ethfi, "ETHUSDC": inst_eth}
    assert gw.resolve_instrument("ETH", "binance", instruments) is inst_eth
    assert gw.resolve_instrument("ETHFI", "binance", instruments) is inst_ethfi

    # 3. load_symbol_price_series appends scalar current_price_items entry onto 24h series
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    now_ms = 1_700_000_000_000.0
    (cache_dir / "cache_24_price_ETHUSDC.json").write_text(
        json.dumps({"items": [[now_ms - 3600_000, 3000.0], [now_ms - 60_000, 3050.0]]}),
        encoding="utf-8",
    )
    s24, _ = load_symbol_price_series(str(cache_dir), "ETHUSDC", current_price_items={"ETHUSDC": 3120.0})
    assert s24[-1][1] == 3120.0
    m24 = compute_24h_price_metrics(s24)
    assert m24["chg_1h_pct"] == 4.0

    # 4. Kraken trailing_state_kraken.json with non-USD quote or bare base resolves cleanly without TAOUSDCUSD corruption
    (tmp_path / "instruments.conf").write_text("", encoding="utf-8")
    bots_dir = tmp_path / "statedb" / "bots"
    bots_dir.mkdir(parents=True, exist_ok=True)
    (bots_dir / "trailing_state_kraken.json").write_text(
        json.dumps({"HYPE": 64.0, "TAOUSDC": 520.0}),
        encoding="utf-8",
    )
    (cache_dir / "cache_current_price.json").write_text(
        json.dumps({"items": {"HYPEUSD": 60.8, "TAOUSDC": 494.0}}),
        encoding="utf-8",
    )
    inst_hype = MagicMock(symbol="HYPEUSD", provider_name="kraken", base="HYPE", quote="USD", params={})
    inst_hype._provider.get_current_price.return_value = 60.8
    inst_hype._provider.free_balance.side_effect = lambda a: 5.0 if a == "HYPE" else 100.0
    inst_hype.open_orders.return_value = []

    inst_tao = MagicMock(symbol="TAOUSDC", provider_name="binance", base="TAO", quote="USDC", params={})
    inst_tao._provider.get_current_price.return_value = 494.0
    inst_tao._provider.free_balance.side_effect = lambda a: 2.0 if a == "TAO" else 100.0
    inst_tao.open_orders.return_value = []

    mock_gw = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    mock_gw.load_tradable_instruments.return_value = {"KRAKEN_HYPE": inst_hype, "TAOUSDC": inst_tao}

    reconciler = _reconciler(tmp_path, mode="shadow", notify_enabled=False, intent_gateway=mock_gw)
    snap = reconciler.harvest_sensors_telemetry(include_fleet=False, asset_scope="crypto")
    pos_by_sym = {p["symbol"]: p for p in snap.portfolio_summary["tradable_positions"]}
    assert pos_by_sym["HYPEUSD"]["trailing_peak"] == 64.0
    assert pos_by_sym["HYPEUSD"]["dd_from_peak_pct"] == -5.0
    assert pos_by_sym["TAOUSDC"]["trailing_peak"] == 520.0
    assert pos_by_sym["TAOUSDC"]["dd_from_peak_pct"] == -5.0


def test_venue_alias_decision_dedup_kraken_pair_matching_and_cross_venue_fills(tmp_path):

    # 1. Venue alias normalization
    assert normalize_venue_name("trading212") == "t212"
    assert normalize_venue_name("TRADING_212") == "t212"
    assert normalize_venue_name("212") == "t212"
    assert normalize_venue_name("hl") == "hyperliquid"
    assert normalize_venue_name("Hyper_Liquid") == "hyperliquid"
    assert normalize_venue_name("krk") == "kraken"
    assert normalize_venue_name("bin") == "binance"

    # 2. normalize_trading_decisions sorts by confidence before deduplicating canonical base + venue alias
    plan = {
        "trading_decisions": [
            {"venue": "hl", "symbol": "HYPE", "action": "BUY", "confidence": 0.88, "notional_usd": 40.0},
            {"venue": "hyperliquid", "symbol": "HYPEUSDC", "decision": "BUY", "confidence": 0.96, "notional_usd": 80.0},
            {"venue": "trading212", "symbol": "SPCX_US_EQ", "side": "SELL", "confidence": 0.91, "notional_usd": 50.0},
        ]
    }
    decs = normalize_trading_decisions(plan)
    assert len(decs) == 2
    assert decs[0]["venue"] == "hyperliquid"
    assert decs[0]["symbol"] == "HYPEUSDC"
    assert decs[0]["decision"] == "BUY"
    assert decs[0]["confidence"] == 0.96
    assert decs[1]["venue"] == "t212"
    assert decs[1]["decision"] == "SELL"

    # 3. kraken_pair_matches prevents substring collision (ETHUSD vs WETHUSD, BTCUSD vs WBTCUSD)
    assert kraken_pair_matches("ETHUSD", "WETHUSD") is False
    assert kraken_pair_matches("WETHUSD", "ETHUSD") is False
    assert kraken_pair_matches("BTCUSD", "WBTCUSD") is False
    assert kraken_pair_matches("HYPEUSD", "HYPE") is True
    assert kraken_pair_matches("HYPE", "HYPEUSD") is True
    assert kraken_pair_matches("DOGEUSD", "XXDGZUSD") is True
    assert kraken_pair_matches("BTCUSD", "XXBTZUSD") is True
    assert kraken_pair_matches("XTZUSD", "XTZUSD") is True
    assert kraken_pair_matches("XTZUSD", "XTUSD") is False
    assert kraken_pair_matches("CHZUSD", "CHUSD") is False
    assert kraken_pair_matches("XAUTUSD", "AUTUSD") is False
    assert kraken_pair_matches("XRPUSD", "XXRPZUSD") is True

    assert canonical_base_asset("XXDGZUSD") == "DOGE"
    assert normalize_cache_base_asset("XXRPZUSD") == "XRP"
    assert normalize_cache_base_asset("XTZUSD") == "XTZ"
    assert normalize_cache_base_asset("CHZUSD") == "CHZ"
    assert normalize_cache_base_asset("XAUTUSD") == "XAUT"

    # 4. Cross-venue extract_symbol_recent_fills (Kraken + Hyperliquid)
    now_s = 1_700_000_000.0
    orders_list = [
        {
            "closetm": now_s - 600,
            "descr": {"type": "buy", "price": "40.0"},
            "vol_exec": "2.5",
            "cost": "100.0",
        },
        {
            "time": int((now_s - 300) * 1000),
            "dir": "Close Long",
            "px": "44.0",
            "sz": "2.5",
        },
    ]
    fills_summary = extract_symbol_recent_fills(orders_list)
    assert fills_summary is not None
    assert fills_summary["last_action_side"] == "SELL"
    assert fills_summary["last_buy"]["price"] == 40.0
    assert fills_summary["last_buy"]["qty"] == 2.5
    assert fills_summary["last_sell"]["price"] == 44.0
    assert fills_summary["last_sell"]["qty"] == 2.5

    # 5. Provider free_balance & resolve_assets symmetry (Kraken DOGE/xStocks, T212 short base, Hyperliquid symbol)

    assert resolve_assets("SPCX_US_EQ") == ("SPCX_US_EQ", "USD")
    krk_p = KrakenProvider()
    krk_p._cli = MagicMock()
    krk_p._cli.balance.return_value = {"XXDG": "1500.0", "SPCXx.T": "15.75"}
    assert krk_p.free_balance("DOGE") == 1500.0
    assert krk_p.free_balance("SPCX") == 15.75
    assert krk_p.free_balance("SPCXx.T") == 15.75

    t212_p = T212Provider(
        client=MagicMock(get_portfolio=lambda: [{"ticker": "SPCX_US_EQ", "quantity": 4.25}], list_active_orders=lambda: [])
    )
    assert t212_p.free_balance("SPCX") == 4.25
    assert t212_p.free_balance("SPCX_US_EQ") == 4.25

    # 6. Venue-isolated recent_orders prevents Kraken HYPEUSD from polluting Hyperliquid HYPEUSDC cost basis
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (tmp_path / "instruments.conf").write_text("", encoding="utf-8")
    hl_dir = tmp_path / "statedb" / "bots" / "hyperliquid"
    hl_dir.mkdir(parents=True, exist_ok=True)
    (hl_dir / ".state_HYPE.json").write_text(
        json.dumps({"qty": 10.0, "cost": 380.0, "entry_price": 38.0, "last_buy_price": 38.0}),
        encoding="utf-8",
    )
    (cache_dir / "cache_trade_kraken.json").write_text(
        json.dumps({
            "items": {
                "HYPEUSD": [{"closetm": now_s - 3600, "descr": {"type": "buy", "price": "25.0"}, "vol_exec": "2.0", "cost": "50.0"}]
            }
        }),
        encoding="utf-8",
    )
    hl_inst = MagicMock(symbol="HYPEUSDC", provider_name="hyperliquid", base="HYPE", quote="USDC", params={})
    hl_inst._provider.get_current_price.return_value = 41.8
    hl_inst._provider.free_balance.side_effect = lambda a: 10.0 if a == "HYPE" else 200.0
    hl_inst._provider.get_orders.return_value = []
    hl_inst.open_orders.return_value = []

    krk_inst = MagicMock(symbol="HYPEUSD", provider_name="kraken", base="HYPE", quote="USD", params={})
    krk_inst._provider.get_current_price.return_value = 41.8
    krk_inst._provider.free_balance.side_effect = lambda a: 2.0 if a == "HYPE" else 100.0
    krk_inst.open_orders.return_value = []

    mock_gw = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    mock_gw.load_tradable_instruments.return_value = {"HYPERLIQUID_HYPE": hl_inst, "KRAKEN_HYPE": krk_inst}
    reconciler = _reconciler(tmp_path, mode="shadow", notify_enabled=False, intent_gateway=mock_gw)
    snap = reconciler.harvest_sensors_telemetry(include_fleet=False, asset_scope="crypto")
    pos_by_venue_sym = {(p["venue"], p["symbol"]): p for p in snap.portfolio_summary["tradable_positions"]}
    assert pos_by_venue_sym[("hyperliquid", "HYPEUSDC")]["active_avg_buy_px"] == 38.0
    assert pos_by_venue_sym[("hyperliquid", "HYPEUSDC")]["last_buy_px"] == 38.0
    assert pos_by_venue_sym[("kraken", "HYPEUSD")]["active_avg_buy_px"] == 25.0
    assert pos_by_venue_sym[("kraken", "HYPEUSD")]["last_buy_px"] == 25.0

    # 7. alt_btc_24h range geometry is populated without beta/corr, and submit() honors notional_usd + TOPIC_ALIASES
    now_ms = int(now_s * 1000)
    (cache_dir / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps({"items": [[now_ms - i * 300_000, 80000.0 + i * 50.0] for i in range(10, -1, -1)]}),
        encoding="utf-8",
    )
    (cache_dir / "cache_24_price_HYPEUSDC.json").write_text(
        json.dumps({"items": [[now_ms - i * 300_000, 40.0 + i * 0.2] for i in range(10, -1, -1)]}),
        encoding="utf-8",
    )
    snap2 = reconciler.harvest_sensors_telemetry(include_fleet=False, asset_scope="crypto")
    hype_pinfo = snap2.prices_and_trends["HYPEUSDC"]
    assert hype_pinfo.get("alt_btc_pos_24h_pct") is not None
    assert hype_pinfo.get("beta_btc_24h") is not None
    assert hype_pinfo.get("corr_btc_24h") is not None

    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path), mode="shadow", notify_enabled=False)
    submitted = gw.submit(
        {"action": "BUY", "symbol": "HYPEUSDC", "venue": "hl", "confidence": 0.94, "notional_usd": 55.0},
        source="auto_trade_executor",
        max_mode="shadow",
        instruments_map={"HYPERLIQUID_HYPE": hl_inst},
    )
    assert submitted is not None
    assert submitted["suggested_notional_usd"] == 55.0
    assert submitted["venue"] == "hyperliquid"
    assert submitted["status"] == "OBSERVED_SHADOW"

    # 8. ExecutionAudit, MarketApi.provider_by_name, resolve_assets, and Kraken balance candidates normalize venue/asset aliases

    hl_intent = new_intent_id("hl", "HYPEUSDC", "buy")
    assert hl_intent.startswith("hyperliquid-HYPEUSDC-buy-")
    assert intent_client_order_id("hl", hl_intent).startswith("0x")
    assert intent_client_order_id("bin", hl_intent).startswith("SD_")
    assert len(intent_client_order_id("krk", hl_intent)) == 32
    assert intent_client_order_id("trading212", hl_intent) is None

    for alias, expected_name in (("hl", "Hyperliquid"), ("krk", "Kraken"), ("bin", "Binance"), ("trading212", "T212"), ("212", "T212")):
        prov_obj = market_api.provider_by_name(alias)
        if prov_obj is not None:
            assert prov_obj.name == expected_name

    assert resolve_assets("XXBTZUSD") == ("XXBT", "USD")
    assert resolve_assets("XXDGZUSD") == ("XXDG", "USD")
    assert resolve_assets("XETHZUSD") == ("XETH", "USD")
    assert resolve_assets("SPCXx.T") == ("SPCXx.T", "USD")
    assert "ETH" in _kraken_balance_asset_candidates("XETH")
    assert "USD" in _kraken_balance_asset_candidates("ZUSD")
    assert "SPCX" in _kraken_balance_asset_candidates("SPCXx.T")

    assert normalize_side("long") == "BUY"
    assert normalize_side("short") == "SELL"
    assert normalize_side("INVALID") == ""
    assert normalize_side("HOLD") == ""
    assert clean_guard_symbol_key("hype/usdc") == "HYPEUSDC"
    assert obj_attr({"x": 42}, "x") == 42
    assert safe_float("3.5", 0.0) == 3.5
    assert safe_pos_float("-1.0", 2.0) == 2.0

    # 9. instrument_registry, order_retry, rtrade_pair, and t212 normalize venue, side, and T212 ticker aliases

    assert set(select_instruments("trading212", only_enabled=False)) == set(
        select_instruments("t212", only_enabled=False)
    )
    assert set(select_instruments("hl", only_enabled=False)) == set(
        select_instruments("hyperliquid", only_enabled=False)
    )
    assert _same_deferred_stream(
        {
            "lifecycle": "submit_pending",
            "last_failure_reason": "trend_deferred",
            "provider_name": "trading212",
            "symbol": "SPCX_US_EQ",
            "side": "BUY",
            "kind": "ENTRY",
        },
        {
            "lifecycle": "submit_pending",
            "last_failure_reason": "trend_deferred",
            "provider_name": "t212",
            "symbol": "SPCX_US_EQ",
            "side": "BUY",
            "kind": "ENTRY",
        },
    )
    t_long = OrderTicket(order_id="oid-long", side="long", price=100.0, qty=1.0)
    t_short = OrderTicket(order_id="oid-short", side="short", price=100.0, qty=1.0)
    assert t_long.side == "BUY"
    assert t_short.side == "SELL"
    assert anchored_exit_price("short", 100.0, 90.0, 0.01, 0.01) == anchored_exit_price(
        "SELL", 100.0, 90.0, 0.01, 0.01
    )


def test_swing_wave_metrics_fast_trends_execution_audit_and_unbiased_autonomy(tmp_path):

    # 1. Pure objective ZigZag swing wave extraction on rally (+8.68%) and subsequent drop (-7.82%)
    series_rally = [
        [1000, 0.1750],
        [2000, 0.1636],  # swing low (-6.51%)
        [3000, 0.1700],
        [4000, 0.1778],  # +8.68% rally peak
    ]
    m_up = compute_swing_wave_metrics(series_rally)
    assert m_up["swing_low_px"] == 0.1636
    assert m_up["swing_high_px"] == 0.1778
    assert m_up["rally_from_swing_low_pct"] == 8.68
    assert m_up["pullback_from_swing_high_pct"] == 0.0
    assert "swing_action_zone" not in m_up
    assert m_up["recent_swings_7d"] == ["-6.5%", "+8.7%"]

    series_drop = series_rally + [[5000, 0.1639]]  # -7.82% pullback from 0.1778
    m_dn = compute_swing_wave_metrics(series_drop)
    assert m_dn["swing_high_px"] == 0.1778
    assert m_dn["pullback_from_swing_high_pct"] == -7.82
    assert "swing_action_zone" not in m_dn
    assert m_dn["recent_swings_7d"] == ["-6.5%", "+8.7%", "-7.8%"]

    # 2. End-to-end prompt formatting includes raw swing_wave, 90s fast trend slopes & g_coeff,
    #    execution audit log records, and unbiased autonomous freedom (with tool/API/log access)
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (tmp_path / "instruments.conf").write_text("", encoding="utf-8")
    (cache_dir / "cache_watcher_all_price.json").write_text(
        json.dumps({"items": {"ARBUSDC": series_rally}}),
        encoding="utf-8",
    )
    (cache_dir / "cache_current_price.json").write_text(
        json.dumps({"items": {"ARBUSDC": 0.1778}}),
        encoding="utf-8",
    )
    (cache_dir / "cache_short_trend.json").write_text(
        json.dumps({
            "items": {
                "ARBUSDC": {
                    "current_price": 0.1778,
                    "final_trend": 1,
                    "slope_full": 0.00045,
                    "gradient_recent": 0.0012,
                    "gradient_recent_fast": 0.0018,
                    "epsilon": 0.0004,
                    "vol_1h_pct": 0.85,
                    "adapt_reentry_pct": 1.70,
                    "adapt_dca_pct": 2.10,
                    "dynamic": {
                        "90": {"slope_full": 0.00092, "final_trend": 1, "growth_coefficient": 0.00081},
                        "222": {"slope_full": 0.00064, "final_trend": 1, "growth_coefficient": 0.00055},
                        "900": {"slope_full": 0.00045, "final_trend": 1, "growth_coefficient": 0.00038},
                        "9000": {"slope_full": 0.00021, "final_trend": 1, "growth_coefficient": 0.00019},
                    },
                }
            }
        }),
        encoding="utf-8",
    )
    audit_dir = tmp_path / "logger" / "execution_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "execution_audit_2026-10-29.jsonl").write_text(
        json.dumps({
            "event": "submit_accepted",
            "venue": "Binance",
            "symbol": "ARBUSDC",
            "side": "sell",
            "qty": 500.0,
            "price": 0.1778,
            "ts_utc": "2026-10-29T12:00:00+00:00",
        }) + "\n",
        encoding="utf-8",
    )

    arb_inst = MagicMock(symbol="ARBUSDC", provider_name="binance", base="ARB", quote="USDC", params={})
    arb_inst._provider.get_current_price.return_value = 0.1778
    arb_inst._provider.free_balance.side_effect = lambda a: 5000.0 if a == "ARB" else 400.0
    arb_inst.open_orders.return_value = []

    mock_gw = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    mock_gw.load_tradable_instruments.return_value = {"ARBUSDC": arb_inst}

    auditor = DummyLlmClient({"summary": "ok", "market_trading_decisions": []})
    captured = auditor.prompts
    reconciler = _reconciler(
        tmp_path, mode="shadow", notify_enabled=False, gemini_auditor=auditor, intent_gateway=mock_gw
    )
    _publish_venue_balances_for_test(reconciler)
    reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    assert len(captured) == 1
    prompt_out = captured[0]
    assert "swing_wave(low=0.1636, high=0.1778, rally_low=+8.68%, pullback_high=+0.00%)" in prompt_out
    assert "swings_7d=" not in prompt_out
    assert "avg_amp=7.59%" in prompt_out
    assert "slopes(" not in prompt_out
    assert "g_coeff(" not in prompt_out
    assert "vol_1h=0.85%" in prompt_out
    assert "FULL READ ACCESS TO `cachedb/` & `statedb/`" in prompt_out
    assert "ENTRIES: Your BUY passes the same profit and trend gates as a bot order" in prompt_out
    assert "Take-profit: trim into resistance, exhaustion or fading flow" in prompt_out
    assert "parallel bots are advisory only" not in prompt_out
    assert "providers.market_api" in prompt_out
    assert "cachedb_catalog" not in prompt_out
    assert "STRONG_SELL_HARVEST_ZONE" not in prompt_out
    assert "SWING_3_8_RULE" not in prompt_out
    assert "do NOT call tools, shell commands, or file readers" not in prompt_out

    # 3. normalize_trading_decisions deduplicates per (venue, symbol) so conflicting BUY+SELL on the same coin
    #    cannot both fire in one cycle, and normalizes percentage confidence & LONG/SHORT aliases

    deduped = normalize_trading_decisions({
        "market_trading_decisions": [
            {"venue": "binance", "symbol": "TAOUSDC", "decision": "BUY", "confidence": "88%", "suggested_notional_usd": "$200"},
            {"venue": "binance", "symbol": "TAOUSDC", "decision": "SELL", "confidence": "94%", "suggested_notional_usd": "$650"},
            {"venue": "binance", "symbol": "TAOUSDC", "decision": "HOLD", "confidence": 0.99},
        ]
    })
    assert len(deduped) == 1
    assert deduped[0]["decision"] == "SELL"
    assert deduped[0]["confidence"] == pytest.approx(0.94)
    assert deduped[0]["suggested_notional_usd"] == pytest.approx(650.0)

    # 4. recent_ai_intents filters by scope BEFORE slicing [-8:] so T212 intents are never pushed out by >8 crypto intents
    now_ts = time.time()
    mixed_intents = [
        {"decision": "SELL", "symbol": "NVDA_US_EQ", "venue": "trading212", "status": "EXECUTED",
         "suggested_notional_usd": 500.0, "clamped_notional_usd": 142.5, "timestamp": now_ts - 1800},
    ] + [
        {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "status": "EXECUTED",
         "suggested_notional_usd": 100.0, "timestamp": now_ts - 60 * i}
        for i in range(12)
    ]
    (cache_dir / "autonomous_trade_intents_state.json").write_text(json.dumps(mixed_intents), encoding="utf-8")
    eq_snap = reconciler.harvest_sensors_telemetry(asset_scope="equities")
    eq_intents = eq_snap.portfolio_summary.get("recent_ai_intents", [])
    assert len(eq_intents) == 1
    assert eq_intents[0]["venue"] == "t212"
    assert eq_intents[0]["notional_usd"] == pytest.approx(142.5)
    assert eq_intents[0]["age_h"] == pytest.approx(0.5, abs=0.05)


def test_prompt_telemetry_accuracy_and_cross_venue_isolation(tmp_path, monkeypatch):
    """Verify prompt data accuracy across T212 Yahoo fallback, orderbook wall distances,
    venue-isolated trailing peaks/cycles/orders, realized_net PnL, and clean None formatting."""

    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (tmp_path / "instruments.conf").write_text("", encoding="utf-8")

    # 1. parse_venue_cycle_state extracts realized_net, uses fallback_prices for dd_pct,
    #    rounds float noise, and _format_venue_cycle_line omits (None) / dd=None%
    cyc_ada = parse_venue_cycle_state(
        {
            "qty": 202.0,
            "cost_usd": 45.4,
            "entry_price": 0.22928099985954736,
            "last_buy_price": 0.2248,
            "last_sell_price": 239.99,
            "last_exit_kind": None,
            "dca_buys": 1,
            "realized_net": -3.194,
        },
        "ADAUSD",
        {},
        avg_decimals=6,
        fallback_prices={"ADAUSD": 0.1975},
    )
    assert cyc_ada["entry_price"] == 0.229281
    assert cyc_ada["realized_pnl_usd"] == -3.19
    assert cyc_ada["dd_pct"] == -12.13
    fmt_line = _format_venue_cycle_line("kraken", "ADAUSD", cyc_ada)
    assert "(None)" not in fmt_line
    assert "pnl_vs_cost=-12.13%" in fmt_line
    assert "realized_pnl=-$3.19" in fmt_line

    # 2. Cross-venue isolation: Hyperliquid HYPEUSDC & TAOUSDC do not inherit Kraken's stale trailing_peak
    #    or Binance's cache_order.json cost basis, and orderbook wall dist uses ob_mid_price when cur_px diverges
    bots_dir = tmp_path / "statedb" / "bots"
    bots_dir.mkdir(parents=True, exist_ok=True)
    (bots_dir / "trailing_state_kraken.json").write_text(
        json.dumps({"HYPE": {"peak": 82.23}, "TAO": {"peak": 290.75}}),
        encoding="utf-8",
    )
    hl_dir = tmp_path / "statedb" / "bots" / "hyperliquid"
    hl_dir.mkdir(parents=True, exist_ok=True)
    (hl_dir / ".state_TAO_LONG.json").write_text(
        json.dumps({
            "qty": 1.0,
            "cost": 248.46,
            "entry_price": 248.46,
            "last_buy_price": 248.46,
            "last_sell_price": 239.99,
            "pos_peak": 248.725,
            "realized_net": -3.19,
        }),
        encoding="utf-8",
    )
    now_ms = int(time.time() * 1000)
    (cache_dir / "cache_order_binance.json").write_text(
        json.dumps({
            "items": {
                "TAOUSDC": [
                    {
                        "side": "BUY",
                        "status": "FILLED",
                        "price": "241.9",
                        "executedQty": "1.0",
                        "cummulativeQuoteQty": "241.9",
                        "time": now_ms - 3600_000,
                    }
                ]
            }
        }),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_HYPEUSD.json").write_text(
        json.dumps({
            "mid_price": 78.865,
            "imbalance_ratio": -0.35,
            "bid_depth_usd": 45000.0,
            "ask_depth_usd": 93000.0,
            "largest_bid_wall_price": 78.39,
            "largest_bid_wall_usd": 36000.0,
            "largest_ask_wall_price": 79.00,
            "largest_ask_wall_usd": 90000.0,
        }),
        encoding="utf-8",
    )

    hl_hype = MagicMock(symbol="HYPEUSDC", provider_name="hyperliquid", base="HYPE", quote="USDC", params={})
    hl_hype._provider.get_current_price.return_value = 93.35
    hl_hype._provider.free_balance.side_effect = lambda a: 0.0 if a == "HYPE" else 32.5
    hl_hype._provider.get_orders.return_value = []
    hl_hype.open_orders.return_value = []

    hl_tao = MagicMock(symbol="TAOUSDC", provider_name="hyperliquid", base="TAO", quote="USDC", params={})
    hl_tao._provider.get_current_price.return_value = 228.5
    hl_tao._provider.free_balance.side_effect = lambda a: 1.0 if a == "TAO" else 32.5
    hl_tao._provider.get_orders.return_value = []
    hl_tao.open_orders.return_value = []

    mock_gw = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    mock_gw.load_tradable_instruments.return_value = {"HL_HYPE": hl_hype, "HL_TAO": hl_tao}

    auditor = DummyLlmClient({"summary": "ok", "market_trading_decisions": []})
    captured_prompts = auditor.prompts
    reconciler = _reconciler(
        tmp_path, mode="shadow", notify_enabled=False, gemini_auditor=auditor, intent_gateway=mock_gw
    )
    _publish_venue_balances_for_test(reconciler)
    reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    crypto_prompt = captured_prompts[-1]

    # Hyperliquid HYPEUSDC must NOT have Kraken's 82.23 peak or positive dd_from_peak
    assert "dd_from_peak=13." not in crypto_prompt
    # Hyperliquid TAOUSDC must use its own cycle anchor (248.46) rather than Binance's 241.9
    assert "[hyperliquid] TAOUSDC: free_TAO=1.0 ($228.5 USD), px=228.5, avg_cost=248.46" in crypto_prompt
    assert "hyperliquid USDC=$32.50" in crypto_prompt
    # Orderbook wall distance uses ob_mid_price (78.865) instead of mismatched 93.35 (-16%)
    assert "bid_wall=78.39 ($36.0K, dist=-0.60%)" in crypto_prompt
    assert "ask_wall=79.0 ($90.0K, dist=+0.17%)" in crypto_prompt
    # Missing last_sell formats as Last SELL=none rather than Last SELL=None @ None (age=Noneh)
    assert "Last SELL=none" in crypto_prompt
    assert "Last SELL=None @ None" not in crypto_prompt

    # 3. T212 Yahoo Finance 5d/5m chart fallback runs even when T212Provider has inherited ohlc_series,
    #    and rate-limited free_balance=None falls back to .state_NVDA_US_EQ.json qty
    t212_dir = tmp_path / "statedb" / "bots" / "t212"
    t212_dir.mkdir(parents=True, exist_ok=True)
    (t212_dir / ".state_NVDA_US_EQ.json").write_text(
        json.dumps({"qty": 0.21, "cost_usd": 42.34, "entry_price": 201.62, "last_buy_price": 201.62, "dca_buys": 0}),
        encoding="utf-8",
    )
    real_t212_prov = T212Provider(client=MagicMock())
    # Simulate HTTP 429 rate-limit returning None on free_balance("NVDA_US_EQ")
    monkeypatch.setattr(real_t212_prov, "free_balance", lambda asset: 105.08 if asset == "USD" else None)
    monkeypatch.setattr(real_t212_prov, "get_current_price", lambda sym: 214.47)
    nvda_inst = MagicMock(
        symbol="NVDA_US_EQ",
        provider_name="t212",
        base="NVDA_US_EQ",
        quote="USD",
        params={},
        _provider=real_t212_prov,
    )
    nvda_inst.open_orders.return_value = []
    mock_gw.load_tradable_instruments.return_value = {"T212_NVDA": nvda_inst}

    now_s = int(time.time())
    fake_bars = [(now_s - (20 - i) * 300, 200.0 + i * 0.7, 1000.0) for i in range(21)]
    fake_md = types.ModuleType("market_data")
    fake_md._chart = lambda sym, rng="5d", interval="5m": ({"regularMarketPrice": 214.0}, fake_bars)
    monkeypatch.setitem(os.sys.modules, "market_data", fake_md)
    monkeypatch.setitem(os.sys.modules, "t212.market_data", fake_md)

    _publish_venue_balances_for_test(reconciler, symbols=["NVDA_US_EQ"])
    reconciler.run_cycle(topic_key="auto_sharetrade_executor", force_rth_open=True)
    eq_prompt = captured_prompts[-1]
    assert "free_NVDA_US_EQ=0.21 ($45.04 USD)" in eq_prompt
    assert "($None USD)" not in eq_prompt
    assert "24h_range=" in eq_prompt
    assert "swing_wave(" in eq_prompt


def test_volume_profile_liquidation_clusters_and_venue_fee_limits_telemetry(tmp_path) -> None:
    """Verify Volume Profile (POC/VAH/VAL), symmetric LONG/SHORT Liquidation Clusters, and Maker/Taker/Spread/Limits telemetry."""

    # 1. Volume Profile (POC, VAL, VAH, symmetric % distances, and regime)
    now_ms = int(time.time() * 1000)
    # Build a 24h series heavily concentrated around $80,500 (POC), spanning $79,200 to $81,800, ending at $81,600
    vp_series = []
    for i in range(60):
        tms = now_ms - (60 - i) * 60_000
        if i < 10:
            px = 79_200.0 + i * 100.0
        elif i < 50:
            px = 80_400.0 + (i % 5) * 50.0
        else:
            px = 81_200.0 + (i - 50) * 60.0
        vp_series.append([tms, px, 100.0 if 10 <= i < 50 else 20.0])

    vp = compute_volume_profile_metrics(vp_series)
    assert vp["val_px"] <= vp["poc_px"] <= vp["vah_px"]
    assert 80_200.0 <= vp["poc_px"] <= 80_800.0
    assert vp["va_regime"] in ("ABOVE_VAH", "INSIDE_VA_UPPER")
    assert vp["poc_dist_pct"] < 0.0

    # 2. Symmetric Liquidation Clusters (LONG downside & SHORT upside)
    pinfo_btc = {
        "price": 80_500.0,
        "low_24h": 79_600.0,
        "high_24h": 81_500.0,
        "val_px": vp["val_px"],
        "vah_px": vp["vah_px"],
        "poc_px": vp["poc_px"],
        "swing_low_px": 77_500.0,
        "swing_high_px": 83_800.0,
        "vol_1h_pct": 1.2,
    }
    minfo_btc = {
        "ob_mid_price": 80_500.0,
        "oi_usd": 600_000_000.0,
        "whale_long_pct": 0.44,
        "funding_rate": -0.0001,
        "oi_1h_chg_pct": 2.5,
        "bid_wall_px": 79_650.0,
        "ask_wall_px": 81_450.0,
    }
    liq = compute_liquidation_clusters(pinfo_btc, minfo_btc)
    assert liq["long_liq_deep_px"] < liq["long_liq_px"] < 80_500.0 < liq["short_liq_px"] < liq["short_liq_deep_px"]
    assert liq["long_liq_dist_pct"] < 0.0 < liq["short_liq_dist_pct"]
    assert liq["short_liq_usd"] > liq["long_liq_usd"] > 0.0
    assert liq["liq_magnet_bias"] == "SHORT_SQUEEZE_MAGNET_UP"

    # 3. OrderbookSnapshot spread_bps and resolve_venue_fee_and_limits across venues
    ob_snap = OrderbookSnapshot.from_dict({
        "symbol": "BTCUSDC",
        "mid_price": 80_500.0,
        "best_bid": 80_480.0,
        "best_ask": 80_520.0,
        "bid_depth_usd": 500_000.0,
        "ask_depth_usd": 450_000.0,
        "imbalance_ratio": 0.53,
        "largest_bid_wall_usd": 150_000.0,
        "largest_bid_wall_price": 79_650.0,
        "largest_ask_wall_usd": 200_000.0,
        "largest_ask_wall_price": 81_450.0,
        "ts": time.time(),
    })
    assert ob_snap.spread_bps == pytest.approx(4.97, abs=0.05)

    hl_specs = resolve_venue_fee_and_limits(
        "hyperliquid", "HYPEUSDC", price=60.0, free_quote=500.0, free_base=10.0, spread_bps=3.2
    )
    assert hl_specs["fee_tier"] == "SPOT_TIER0"
    assert hl_specs["maker_fee_bps"] == 4.0
    assert hl_specs["taker_fee_bps"] == 7.0
    assert hl_specs["spread_bps"] == 3.2
    assert hl_specs["effective_max_buy_usd"] == 475.0
    assert hl_specs["effective_max_sell_usd"] == 600.0

    krk_specs = resolve_venue_fee_and_limits(
        "kraken", "HYPEUSD", price=60.0, free_quote=100.0, free_base=5.0, spread_bps=12.5
    )
    assert krk_specs["fee_tier"] == "PRO_TIER0"
    assert krk_specs["maker_fee_bps"] == 16.0
    assert krk_specs["taker_fee_bps"] == 26.0
    assert krk_specs["maker_rebate_edge_bps"] == 10.0

    t212_specs = resolve_venue_fee_and_limits(
        "t212", "NVDA_US_EQ", price=215.0, free_quote=400.0, free_base=1.0
    )
    assert t212_specs["fee_tier"] == "INVEST_RTH"
    assert t212_specs["maker_fee_bps"] == 15.0
    assert t212_specs["taker_fee_bps"] == 15.0
    assert t212_specs["step_size"] == 0.01
    assert t212_specs["min_qty"] == 0.01
    assert t212_specs["tick_size"] == 0.01

    assert abs(liq["long_liq_dist_pct"]) >= 1.2
    assert abs(liq["short_liq_dist_pct"]) >= 1.2

    # 4. End-to-end prompt integration in Section 3A, 3B, 3C
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (tmp_path / "order_guard.conf").write_text("supervisor_mode = shadow\nsupervisor_notify = false\n", encoding="utf-8")
    (tmp_path / "config.env").write_text("ntfy_topic_guard=test_topic\n", encoding="utf-8")
    (tmp_path / "instruments.conf").write_text("BTCUSDC = binance\n", encoding="utf-8")
    (cache_dir / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps({"items": {"BTCUSDC": [[pt[0], pt[1]] for pt in vp_series]}}),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_BTCUSDC.json").write_text(
        json.dumps(ob_snap.to_dict()),
        encoding="utf-8",
    )
    (cache_dir / "derivatives_telemetry_BTCUSDC.json").write_text(
        json.dumps({"funding_rate": -0.0001, "predicted_funding_rate": -0.0001, "open_interest_usd": 600_000_000.0}),
        encoding="utf-8",
    )
    (cache_dir / "whale_snapshot_BTCUSDC.json").write_text(
        json.dumps({
            "top_traders_long_pct": 0.44,
            "top_traders_long_ratio": 0.79,
            "taker_buy_sell_ratio": 1.15,
            "open_interest_1h_change_pct": 2.5,
            "divergence_regime": "bullish_accumulation",
        }),
        encoding="utf-8",
    )

    btc_inst = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    btc_inst._provider.get_current_price.return_value = 81_740.0
    btc_inst._provider.free_balance.side_effect = lambda a: 0.05 if a == "BTC" else 1000.0
    btc_inst.open_orders.return_value = []
    mock_gw = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    mock_gw.load_tradable_instruments.return_value = {"BIN_BTC": btc_inst}

    auditor = DummyLlmClient({"summary": "ok", "market_trading_decisions": []})
    reconciler = _reconciler(
        tmp_path, mode="shadow", notify_enabled=False, gemini_auditor=auditor, intent_gateway=mock_gw
    )
    _publish_venue_balances_for_test(reconciler)
    reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    full_prompt = auditor.last_prompt
    assert "vol_profile(POC=" in full_prompt
    # Synthetic model_est liquidation clusters are suppressed from the AI prompt.
    assert "liq_clusters(" not in full_prompt
    assert "spread=4.97bps (bid=80480.0/ask=80520.0)" in full_prompt
    assert "| binance | BTCUSDC | VIP0 | 10 (10/10) | $5 |" in full_prompt
    assert "max_buy=$995.0, max_sell=$2000.0" in full_prompt


def test_telemetry_bugfixes_and_api_normalization(tmp_path):
    """Verifies bug fixes across spread rounding, 24h range decimation, VP timestamp filtering,
    canceled order exclusion, multi-fill aggregation, T212 sell dust cap, and flat trailing peak cleanup.
    """

    # 1. round_spread_bps precision & inverted book protection
    assert round_spread_bps(best_bid=100_000.0, best_ask=100_000.5) == 0.05
    assert round_spread_bps(best_bid=100.0, best_ask=100.1) == 10.0
    assert round_spread_bps(best_bid=100.1, best_ask=100.0) is None

    # 2. compute_24h_price_metrics preserves final point in low_24h/high_24h on 1,000-point series
    now_ms = 1_760_000_000_000
    series_1000 = [[now_ms - (1000 - i) * 60_000, 100.0 + (i % 10)] for i in range(999)]
    series_1000.append([now_ms, 125.0])  # Index 999 (skipped by [::2] step if decimated early)
    m24 = compute_24h_price_metrics(series_1000)
    assert m24 is not None
    assert m24["high_24h"] == 125.0
    assert m24["dd_24h_high_pct"] == 0.0
    assert m24["pos_24h_pct"] == 100.0

    # 3. compute_volume_profile_metrics filters invalid boolean timestamps and sorts chronologically
    unsorted_vp = (
        [[True, 999999.0], [now_ms, 108.0]]
        + [[now_ms - (20 - i) * 60_000, 100.0 + (i % 3)] for i in range(15)]
    )
    vp = compute_volume_profile_metrics(unsorted_vp)
    assert vp["poc_px"] < 200.0
    assert vp["va_regime"] == "ABOVE_VAH"

    # 4. compute_liquidation_clusters keeps live cur_px when cur_px moves past nearby orderbook walls
    liq = compute_liquidation_clusters(
        {"price": 82_000.0, "vol_1h_pct": 1.2},
        {"ob_mid_price": 80_500.0, "bid_wall_px": 80_000.0, "ask_wall_px": 81_000.0, "oi_usd": 100_000_000.0},
    )
    assert liq["long_liq_px"] < 82_000.0 < liq["short_liq_px"]

    # 5. extract_symbol_recent_fills ignores unfilled CANCELED orders & aggregates partial fills by orderId
    fills = extract_symbol_recent_fills([
        {"orderId": 101, "side": "BUY", "status": "PARTIALLY_FILLED", "price": "50.0", "executedQty": "1.0", "time": 1000},
        {"orderId": 101, "side": "BUY", "status": "FILLED", "price": "52.0", "executedQty": "1.0", "time": 1005},
        {"orderId": 102, "side": "SELL", "status": "CANCELED", "price": "60.0", "origQty": "5.0", "executedQty": "0.0", "time": 2000},
    ])
    assert fills is not None
    assert fills["last_action_side"] == "BUY"
    assert fills["last_sell"] is None
    assert len(fills["recent_buys"]) == 1
    assert fills["recent_buys"][0]["qty"] == 2.0
    assert fills["recent_buys"][0]["price"] == 51.0

    # 6. resolve_venue_fee_and_limits applies t212_sell_balance_cap for 3rd-decimal fractional dust
    t212_dust_specs = resolve_venue_fee_and_limits(
        "t212", "NVDA_US_EQ", price=200.0, free_quote=500.0, free_base=0.155
    )
    # 0.155 shares @ $200 has 0.005 dust ($1.00 < $6.00), so $6 buffer (0.03 shares) caps sellable qty to 0.12 shares = $24.0
    assert t212_dust_specs["effective_max_sell_usd"] == 24.0

    # 7. Flat cycle position clears stale trailing_peak and Hyperliquid does not overwrite Binance recent_orders
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "cache_order_binance.json").write_text(
        json.dumps({
            "items": {
                "TAOUSDC": [
                    {"orderId": 1, "side": "BUY", "status": "FILLED", "price": "300.0", "executedQty": "1.0", "time": 1000}
                ]
            }
        }),
        encoding="utf-8",
    )
    hl_inst = MagicMock(symbol="TAOUSDC", provider_name="hyperliquid")
    hl_inst._provider.get_orders.return_value = [
        {"oid": 2, "side": "B", "px": "310.0", "sz": "1.0", "time": 2000}
    ]
    positions = [
        {
            "venue": "kraken",
            "symbol": "HYPEUSD",
            "base": "HYPE",
            "quote": "USD",
            "price": 43.877,
            "free_base": 0.0,
            "free_quote": 85.0,
            "trailing_peak": 43.877,
            "dd_from_peak_pct": 0.0,
        }
    ]
    ro_map = harvest_recent_orders_and_enrich_positions(
        cache_dir=str(cache_dir),
        inst_by_sym={"HL_TAO": hl_inst},
        tradable_positions=positions,
        prices_and_trends={"HYPEUSD": {"price": 43.877}},
        kraken_cycles={"HYPEUSD": {"qty": 0.0, "cost_usd": 0.0, "last_sell_price": 42.1}},
        hyperliquid_cycles={},
        t212_cycles={},
    )
    assert ro_map["TAOUSDC"]["last_buy"]["price"] == 300.0
    assert ro_map["hyperliquid:TAOUSDC"]["last_buy"]["price"] == 310.0
    assert "trailing_peak" not in positions[0]
    assert "dd_from_peak_pct" not in positions[0]

    # 8. extract_executed_qty & build_last_cycle_execution_status report OPEN_RESTING (not PARTIALLY_FILLED) on unfilled resting limit orders

    assert extract_executed_qty({"status": "NEW", "origQty": "0.005", "executedQty": "0.0"}) == 0.0
    assert extract_executed_qty({"status": "WORKING", "orderedQuantity": 2.0, "filledQuantity": 0.0}) == 0.0
    assert extract_executed_qty({"status": "resting", "sz": "10.0", "origSz": "10.0"}) == 0.0
    assert extract_executed_qty({"status": "PARTIALLY_FILLED", "origQty": "0.005", "executedQty": "0.002"}) == 0.002

    resting_status = build_last_cycle_execution_status(
        [
            {
                "timestamp": 1793306000.0,
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 78500.0,
                "reference_price": 79200.0,
                "suggested_notional_usd": 392.5,
                "status": "EXECUTED",
                "execution_payload": {
                    "orderId": "990011",
                    "status": "NEW",
                    "price": "78500.0",
                    "origQty": "0.005",
                    "executedQty": "0.0",
                },
            }
        ],
        "crypto",
        1793306060.0,
        extract_intent_notional,
        open_orders=[
            {
                "venue": "binance",
                "symbol": "BTCUSDC",
                "side": "BUY",
                "order_type": "LIMIT",
                "order_id": "990011",
                "price": 78500.0,
                "orig_qty": 0.005,
                "filled_qty": 0.0,
                "remaining_qty": 0.005,
                "status": "NEW",
            }
        ],
    )
    assert resting_status["status"] == "OPEN_RESTING"
    assert resting_status["fill_px"] is None
    assert resting_status["filled_qty"] is None
    assert resting_status["slippage_bps"] is None

    krk_inst = MagicMock(symbol="HYPEUSD")
    krk_inst.open_orders.return_value = [
        {"ordertxid": "OKRK_AI_1", "descr": {"type": "buy", "ordertype": "limit", "price": "42.0"}},
        {"ordertxid": "OKRK_SELL_KEEP", "descr": {"type": "sell", "ordertype": "limit", "price": "48.0"}},
    ]
    canceled = cancel_existing_ai_open_orders(
        krk_inst,
        "BUY",
        intents=[{"history": [{"order_id": "OKRK_AI_1"}]}],
    )
    assert canceled == ["OKRK_AI_1"]


def test_open_limit_orders_macro_benchmarks_and_last_cycle_execution_status(tmp_path):
    """Verify open_limit_orders, SPY/QQQ/DXY/US10Y/Futures 24h delta macro benchmarks, and last_cycle_execution_status."""

    workspace = str(tmp_path)
    cache_dir = os.path.join(workspace, "cachedb")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.join(workspace, "logs"), exist_ok=True)
    os.makedirs(os.path.join(workspace, "t212"), exist_ok=True)
    with open(os.path.join(workspace, "instruments.conf"), "w", encoding="utf-8") as f:
        f.write("BTCUSDC|binance|BTC|USDC|1|own_ledger|24x7|\n")

    now_ts = time.time()
    # 1. Test collect_macro_benchmarks_snapshot with mocked Yahoo Finance chart payloads
    def _fake_fetch(url, timeout=3.5, headers=None):
        sym_map = {
            "SPY": (582.40, -0.85, "POST"),
            "QQQ": (501.20, -1.40, "POST"),
            "ES%3DF": (5845.00, -0.90, "REGULAR"),
            "NQ%3DF": (20310.00, -1.55, "REGULAR"),
            "DX-Y.NYB": (104.25, 0.32, "REGULAR"),
            "%5ETNX": (4.28, 1.12, "REGULAR"),
        }
        for key, (px, chg24, mstate) in sym_map.items():
            if key in url:
                p_1h = round(px / 1.002, 4)
                p_15m = round(px / 1.001, 4)
                return {
                    "chart": {
                        "result": [
                            {
                                "meta": {
                                    "regularMarketPrice": px,
                                    "fulldayPrice": px,
                                    "fulldayChangePercent": chg24,
                                    "marketState": mstate,
                                },
                                "timestamp": [int(now_ts - 3600), int(now_ts - 900), int(now_ts)],
                                "indicators": {"quote": [{"close": [p_1h, p_15m, px]}]},
                            }
                        ]
                    }
                }
        return {}

    mb_snap = collect_macro_benchmarks_snapshot(
        cache_dir, now_ts=None, persist=True, fetch_fn=_fake_fetch
    )
    assert mb_snap is not None
    assert "SPY=$582.40 (-0.85% 24h" in mb_snap["summary_line"]
    assert "QQQ=$501.20 (-1.40% 24h" in mb_snap["summary_line"]
    assert "ES=F=$5,845.00 (-0.90% 24h" in mb_snap["summary_line"]
    assert "NQ=F=$20,310.00 (-1.55% 24h" in mb_snap["summary_line"]
    assert "DXY=104.25 (+0.32% 24h" in mb_snap["summary_line"]
    assert "US10Y=4.28% (+1.12% 24h" in mb_snap["summary_line"]

    # 2. Test T212Provider.open_orders filtering by ticker
    fake_t212_cli = MagicMock()
    fake_t212_cli.list_active_orders.return_value = [
        {"id": 8801, "ticker": "NVDA_US_EQ", "orderedQuantity": -1.5, "filledQuantity": 0.5, "limitPrice": 135.0, "status": "PARTIALLY_FILLED", "type": "LIMIT"},
        {"id": 8802, "ticker": "SPCX_US_EQ", "orderedQuantity": 2.0, "filledQuantity": 0.0, "limitPrice": 110.0, "status": "NEW", "type": "LIMIT"},
    ]
    t212_prov = T212Provider(client=fake_t212_cli, live_enabled=True)
    nvda_open = t212_prov.open_orders("NVDA_US_EQ")
    assert len(nvda_open) == 1
    assert nvda_open[0]["orderId"] == "8801"
    assert nvda_open[0]["side"] == "SELL"
    assert nvda_open[0]["price"] == 135.0
    assert nvda_open[0]["origQty"] == 1.5
    assert nvda_open[0]["executedQty"] == 0.5

    # 3. Test last_cycle_execution_status (FILLED with slippage_bps) & open_limit_orders in telemetry + prompt
    intents_state = [
        {
            "intent_id": "intent_1_buy_btcusdc",
            "timestamp": now_ts - 600.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.92,
            "suggested_notional_usd": 400.0,
            "clamped_notional_usd": 396.07,
            "order_type": "MARKET",
            "reference_price": 79204.89,
            "requested_price": 79204.89,
            "status": "EXECUTED",
            "execution_payload": {
                "orderId": 555001,
                "status": "FILLED",
                "executedQty": "0.005",
                "cummulativeQuoteQty": "396.07195",
            },
            "history": [
                {"ts": now_ts - 600.0, "action": "EXECUTED", "price": 79204.89, "qty": 0.005, "notional_usd": 396.07}
            ],
        }
    ]
    with open(os.path.join(cache_dir, "autonomous_trade_intents_state.json"), "w", encoding="utf-8") as f:
        json.dump(intents_state, f)

    mock_btc_inst, reconciler, captured_prompts = _make_btc_shadow_reconciler(
        workspace,
        price=79300.0,
        btc_balance=0.025,
        usdc_balance=1200.0,
        open_orders=[
            {
                "orderId": "777888",
                "side": "BUY",
                "type": "LIMIT",
                "price": "78500.0",
                "origQty": "0.005",
                "executedQty": "0.002",
                "status": "PARTIALLY_FILLED",
            }
        ],
    )
    _publish_venue_balances_for_test(reconciler)
    sensors = reconciler.harvest_sensors_telemetry(asset_scope="crypto")
    ps = sensors.portfolio_summary

    assert len(ps["open_limit_orders"]) == 1
    oo = ps["open_limit_orders"][0]
    assert oo["venue"] == "binance"
    assert oo["symbol"] == "BTCUSDC"
    assert oo["order_id"] == "777888"
    assert oo["price"] == 78500.0
    assert oo["orig_qty"] == 0.005
    assert oo["filled_qty"] == 0.002
    assert oo["remaining_qty"] == 0.003
    assert oo["qty"] == 0.003
    assert oo["status"] == "PARTIALLY_FILLED"

    last_exec = ps["last_cycle_execution_status"]
    assert last_exec["symbol"] == "BTCUSDC"
    assert last_exec["venue"] == "binance"
    assert last_exec["status"] == "FILLED"
    assert last_exec["fill_px"] == 79214.39
    assert last_exec["ref_px"] == 79204.89
    assert last_exec["slippage_bps"] == 1.2

    reconciler.synthesize_and_diagnose(sensors, reconciler.harvest_log_anomalies(), topic_key="auto_cryptotrade_executor")
    prompt_text = captured_prompts[-1]
    assert "open_limit_orders:" in prompt_text
    assert "| 777888 |" in prompt_text
    assert "last_cycle_execution_status:" in prompt_text
    assert "fill_px=79214.39" in prompt_text
    assert "slippage_bps=1.2" in prompt_text
    assert "SPY=$582.40 (-0.85% 24h" in prompt_text
    assert "US10Y=4.28% (+1.12% 24h" in prompt_text

    # 4. When no open orders exist on the exchange, Section 3C explicitly shows open_limit_orders: [] (none resting)
    mock_btc_inst.open_orders.return_value = []
    _publish_venue_balances_for_test(reconciler)
    sensors_empty_oo = reconciler.harvest_sensors_telemetry(asset_scope="crypto")
    assert sensors_empty_oo.portfolio_summary["open_limit_orders"] == []
    reconciler.synthesize_and_diagnose(
        sensors_empty_oo, reconciler.harvest_log_anomalies(), topic_key="auto_cryptotrade_executor"
    )
    prompt_empty_oo = captured_prompts[-1]
    assert "Active Open Limit Orders on Exchange — open_limit_orders: [] (none resting)" in prompt_empty_oo
    assert "BOT & OPERATOR ORDERS (`by=BOT`/`by=MANUAL`): not yours to cancel or replace; code ignores such requests." in prompt_empty_oo
    assert "by=AI" in prompt_empty_oo


def _make_btc_shadow_reconciler(workspace, *, price, btc_balance, usdc_balance, open_orders):
    mock_btc_inst = MagicMock()
    mock_btc_inst.symbol = "BTCUSDC"
    mock_btc_inst.provider_name = "binance"
    mock_btc_inst.base = "BTC"
    mock_btc_inst.quote = "USDC"
    mock_btc_inst.params = {}
    mock_btc_inst._provider.get_current_price.return_value = price
    mock_btc_inst._provider.free_balance.side_effect = lambda asset: btc_balance if asset == "BTC" else usdc_balance
    mock_btc_inst.open_orders.return_value = open_orders

    gateway = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    gateway.load_tradable_instruments.return_value = {"BTCUSDC": mock_btc_inst}
    gateway.reconcile_intents.return_value = False

    auditor = DummyLlmClient({"summary": "ok"})
    reconciler = _reconciler(
        workspace, gemini_auditor=auditor, mode="shadow", notify_enabled=False, intent_gateway=gateway
    )
    return mock_btc_inst, reconciler, auditor.prompts


def test_bot_vs_ai_fill_attribution_and_reversal_prompt(temp_env):
    """Verify interim bot fills are tagged by=BOT vs AI fills by=AI so the AI can audit and reverse unwanted bot trades."""
    workspace, cache_dir, _ = temp_env
    now_ms = int(time.time() * 1000)

    # AI bought BTCUSDC 2h ago (orderId 9001 in autonomous_trade_intents_state.json),
    # then a deterministic bot sold BTCUSDC 6m ago (orderId 9002, clientOrderId MT_STOP_1).
    with open(os.path.join(cache_dir, "autonomous_trade_intents_state.json"), "w") as f:
        json.dump([
            {
                "intent_id": "intent_ai_buy_9001",
                "timestamp": (now_ms - 7_200_000) / 1000.0,
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "MARKET",
                "confidence": 0.92,
                "suggested_notional_usd": 400.0,
                "status": "EXECUTED",
                "execution_payload": {"orderId": "9001", "status": "FILLED", "price": "78500.0", "executedQty": "0.005"},
            }
        ], f)

    with open(os.path.join(cache_dir, "cache_order_binance.json"), "w") as f:
        json.dump({
            "items": {
                "BTCUSDC": [
                    {
                        "orderId": "9001",
                        "side": "BUY",
                        "price": 78500.0,
                        "executedQty": 0.005,
                        "status": "FILLED",
                        "timestamp": now_ms - 7_200_000,
                    },
                    {
                        "orderId": "9002",
                        "clientOrderId": "MT_STOP_1",
                        "side": "SELL",
                        "price": 78100.0,
                        "executedQty": 0.005,
                        "status": "FILLED",
                        "timestamp": now_ms - 360_000,
                    },
                ]
            }
        }, f)

    with open(os.path.join(workspace, "instruments.conf"), "w") as f:
        f.write("BTCUSDC = binance:BTC/USDC\n")

    _mock_btc_inst, reconciler, captured_prompts = _make_btc_shadow_reconciler(
        workspace,
        price=78200.0,
        btc_balance=0.0,
        usdc_balance=2000.0,
        open_orders=[
            {"orderId": "bot_rest_1", "clientOrderId": "TO_123", "side": "BUY", "price": "76000.0", "origQty": "0.005", "executedQty": "0.0"},
            {"orderId": "ai_rest_1", "clientOrderId": "AI_123", "side": "BUY", "price": "77900.0", "origQty": "0.005", "executedQty": "0.0"},
        ],
    )
    _publish_venue_balances_for_test(reconciler)
    sensors = reconciler.harvest_sensors_telemetry(asset_scope="crypto")
    ro = sensors.portfolio_summary["recent_orders"]["BTCUSDC"]
    assert ro["last_action_side"] == "SELL"
    assert ro["last_action_actor"] == "BOT"
    assert ro["last_buy"]["actor"] == "AI"
    assert ro["last_sell"]["actor"] == "BOT"

    open_lim = {o["order_id"]: o["actor"] for o in sensors.portfolio_summary["open_limit_orders"]}
    assert open_lim == {"bot_rest_1": "BOT", "ai_rest_1": "AI"}

    reconciler.synthesize_and_diagnose(sensors, reconciler.harvest_log_anomalies(), topic_key="auto_cryptotrade_executor")
    prompt_text = captured_prompts[-1]
    assert "BTCUSDC Last Action=SELL (by=BOT" in prompt_text
    assert "by=AI)" in prompt_text
    assert "by=BOT" in prompt_text
    assert "Only a stop-loss SELL (`urgency:\"HIGH\"`, `confidence>=0.92`) may free inventory locked in their SELL orders" in prompt_text
    assert "Code sells at a loss only lots you bought, once a closed bar confirms their stop" in prompt_text
    assert "A stop-loss is deferred during a sharp 5m fall and right after the US cash open." in prompt_text
    assert 'A standalone `"decision":"CANCEL"` removes only your own (`by=AI`) orders.' in prompt_text
    assert "If a bot SOLD prematurely" not in prompt_text


def test_harvest_recent_orders_multi_venue_cache_and_symbol_collision(temp_env):

    _, cache_dir, _ = temp_env
    with open(os.path.join(cache_dir, "cache_order_binance.json"), "w") as f:
        json.dump(
            {
                "items": {
                    "BTCUSDC": [
                        {"orderId": "b1", "side": "BUY", "price": "70000.0", "executedQty": "0.01", "time": 1700000001000}
                    ]
                }
            },
            f,
        )
    with open(os.path.join(cache_dir, "cache_trade_hyperliquid.json"), "w") as f:
        json.dump(
            {
                "items": {
                    "BTCUSDC": [
                        {"orderId": "hl1", "side": "BUY", "price": "71000.0", "executedQty": "0.02", "time": 1700000002000}
                    ]
                }
            },
            f,
        )
    with open(os.path.join(cache_dir, "cache_trade_t212.json"), "w") as f:
        json.dump(
            {
                "items": {
                    "NVDA_US_EQ": [
                        {"orderId": "t1", "side": "BUY", "price": "125.5", "executedQty": "2.0", "time": 1700000003000}
                    ]
                }
            },
            f,
        )

    positions = [
        {"symbol": "BTCUSDC", "venue": "hyperliquid", "free_base": 0.02, "price": 71500.0},
        {"symbol": "NVDA_US_EQ", "venue": "t212", "free_base": 2.0, "price": 128.0},
    ]
    recent = harvest_recent_orders_and_enrich_positions(
        cache_dir,
        {},
        positions,
        {},
        {},
        {},
        {},
    )
    assert recent["BTCUSDC"]["last_buy"]["price"] == 70000.0
    assert recent["hyperliquid:BTCUSDC"]["last_buy"]["price"] == 71000.0
    assert recent["NVDA_US_EQ"]["last_buy"]["price"] == 125.5
    assert positions[0]["last_buy_px"] == 71000.0
    assert positions[1]["last_buy_px"] == 125.5


def test_bot_module_rule_tag_cvd_15m_and_depth_1pct_in_prompt(temp_env):

    _, cache_dir, _ = temp_env
    with open(os.path.join(cache_dir, "execution_audit_2026_10_30.jsonl"), "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "order_id": "9901",
                    "client_order_id": "AGB1700000001",
                    "kind": "SL_PANIC",
                }
            )
            + "\n"
        )
    with open(os.path.join(cache_dir, "cache_order_binance.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "items": {
                    "BTCUSDC": [
                        {
                            "orderId": "9900",
                            "clientOrderId": "TA_OR_1700000000",
                            "side": "BUY",
                            "price": "68000.0",
                            "executedQty": "0.01",
                            "time": 1700000000000,
                            "rule": "kalman_primary_up",
                        },
                        {
                            "orderId": "9901",
                            "clientOrderId": "AGB1700000001",
                            "side": "SELL",
                            "price": "67500.0",
                            "executedQty": "0.01",
                            "time": 1700000005000,
                        },
                    ]
                }
            },
            f,
        )

    recent = harvest_recent_orders_and_enrich_positions(cache_dir, {}, [], {}, {}, {}, {})
    btc_ro = recent["BTCUSDC"]
    assert btc_ro["last_buy"]["actor"] == "BOT"
    assert btc_ro["last_buy"]["module"] == "tradeall"
    assert btc_ro["last_buy"]["rule"] == "kalman_primary_up"
    assert btc_ro["last_sell"]["actor"] == "BOT"
    assert btc_ro["last_sell"]["module"] == "assetguardian"
    assert btc_ro["last_sell"]["rule"] == "SL_PANIC"
    assert btc_ro["last_action_actor_tag"] == "BOT(module=assetguardian, rule=SL_PANIC)"


    sensors = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 68000.0, "chg_15m_pct": 0.08}},
        microstructure={
            "BTCUSDC": {
                "ob_imbalance": 0.62,
                "bid_depth_usd": 67500.0,
                "ask_depth_usd": 78000.0,
                "depth_1pct_bid_usd": 45000.0,
                "depth_1pct_ask_usd": 52000.0,
                "spread_bps": 2.0,
                "bid_wall_px": 67500.0,
                "bid_wall_usd": 25000.0,
                "ask_wall_px": 68500.0,
                "ask_wall_usd": 30000.0,
                "whale_long_pct": 0.58,
                "divergence_regime": "BULLISH_ABSORPTION",
                "taker_buy_sell_ratio": 1.14,
                "taker_buy_vol_usd": 1_360_000.0,
                "taker_sell_vol_usd": 680_000.0,
                "funding_rate": 0.0001,
                "pred_funding_rate": 0.0001,
                "oi_usd": 50_000_000.0,
                "oi_1h_chg_pct": 1.2,
            }
        },
        portfolio_summary={
            "total_value_usdc": 2000.0,
            "tradable_positions": [],
            "recent_orders": recent,
        },
    )
    prompt = build_supervisor_prompt(sensors, [])
    assert "by=BOT(module=assetguardian, rule=SL_PANIC)" in prompt
    assert "by=BOT(module=tradeall, rule=kalman_primary_up)" in prompt
    assert "depth_1pct=(bid=$45.0K/ask=$52.0K, slip_2k=3.2bps)" in prompt
    assert "cvd_15m=+$680.0K" in prompt
    assert "+10 BTC" not in prompt


def test_pretrade_telemetry_without_24h_series_and_gateway_max_usd_forwarding(tmp_path):
    """Verify collect_pretrade_telemetry populates microstructure/liquidation clusters without 24h series and gateway_max_usd forwards."""

    # 1. build_cycle_fallback_prices falls back to (best_bid + best_ask) / 2.0 when ob_mid_price is absent
    fb_px = build_cycle_fallback_prices(
        {"BTCUSDC": {"best_bid": 80_000.0, "best_ask": 80_200.0}},
        {},
    )
    assert fb_px["BTCUSDC"] == 80_100.0

    # 1b. resolve_venue_fee_and_limits reads Kraken _cli / AssetPairs tuple cache and _minqty
    krk_inst = MagicMock(symbol="HYPEUSD", provider_name="kraken", params={})
    krk_inst._provider._minqty = {"HYPEUSD": 0.1}
    krk_inst._provider._cli._CACHE = {
        ("AssetPairs", (("pair", "HYPEUSD"),)): (
            9999999999.0,
            {
                "HYPEUSD": {
                    "fees_maker": [[0, 0.12]],
                    "fees": [[0, 0.22]],
                    "costmin": "1.5",
                    "lot_decimals": 2,
                    "pair_decimals": 3,
                }
            },
        )
    }
    krk_limits = resolve_venue_fee_and_limits("kraken", "HYPEUSD", krk_inst, price=45.0)
    assert krk_limits["maker_fee_bps"] == 12.0
    assert krk_limits["taker_fee_bps"] == 22.0
    assert krk_limits["min_qty"] == 0.1
    assert krk_limits["exchange_min_notional_usd"] == 1.5
    assert krk_limits["step_size"] == 0.01
    assert krk_limits["tick_size"] == 0.001

    # 2. harvest_tradable_positions_and_orders forwards gateway_max_usd to resolve_venue_fee_and_limits
    inst_mock = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    inst_mock._provider.free_balance.side_effect = lambda a: 1.0 if a == "BTC" else 5000.0
    inst_mock.open_orders.return_value = []
    positions, _, _, _ = harvest_tradable_positions_and_orders(
        {"BTCUSDC": inst_mock},
        {"BTCUSDC": {"price": 80_000.0}},
        {},
        {},
        gateway_max_usd=1250.0,
    )
    assert len(positions) == 1
    assert positions[0]["effective_max_buy_usd"] == 1250.0
    assert positions[0]["effective_max_sell_usd"] == 1250.0

    # 3. collect_pretrade_telemetry populates spread, 1% depth, CVD, and deep liquidation clusters even without 24h series
    telem_dir = tmp_path / "telemetry"
    telem_dir.mkdir(parents=True, exist_ok=True)
    (telem_dir / "orderbook_depth_BTCUSDC.json").write_text(
        json.dumps({
            "symbol": "BTCUSDC",
            "imbalance_ratio": 0.60,
            "best_bid": 79_990.0,
            "best_ask": 80_010.0,
            "bid_depth_usd": 600_000.0,
            "ask_depth_usd": 450_000.0,
            "depth_1pct_bid_usd": 400_000.0,
            "depth_1pct_ask_usd": 300_000.0,
            "largest_bid_wall_price": 79_500.0,
            "largest_bid_wall_usd": 180_000.0,
            "largest_ask_wall_price": 80_600.0,
            "largest_ask_wall_usd": 210_000.0,
        }),
        encoding="utf-8",
    )
    (telem_dir / "derivatives_telemetry_BTCUSDC.json").write_text(
        json.dumps({
            "symbol": "BTCUSDC",
            "funding_rate": 0.0001,
            "predicted_funding_rate": 0.00012,
            "open_interest_usd": 120_000_000.0,
        }),
        encoding="utf-8",
    )
    (telem_dir / "whale_snapshot_BTCUSDC.json").write_text(
        json.dumps({
            "symbol": "BTCUSDC",
            "top_traders_long_pct": 0.56,
            "top_traders_long_ratio": 1.27,
            "taker_buy_sell_ratio": 1.20,
            "taker_buy_vol_usd": 900_000.0,
            "taker_sell_vol_usd": 500_000.0,
            "open_interest_1h_change_pct": 1.5,
            "divergence_regime": "BULLISH_FLOW",
        }),
        encoding="utf-8",
    )
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "autonomous_trade_intents_state.json").write_text(
        json.dumps([
            {"status": "EXECUTED", "execution_payload": {"orderId": "777001"}}
        ]),
        encoding="utf-8",
    )
    orders_dir = tmp_path / "orders"
    orders_dir.mkdir(parents=True, exist_ok=True)
    (orders_dir / "cache_order_binance.json").write_text(
        json.dumps({
            "items": {
                "BTCUSDC": [
                    {"orderId": "777001", "side": "BUY", "status": "FILLED", "price": "79800.0", "executedQty": "0.01", "time": 1000},
                ]
            }
        }),
        encoding="utf-8",
    )
    telem = collect_pretrade_telemetry("BTCUSDC", cachedb_dir=str(tmp_path))
    assert "Orderbook Depth Imbalance" in telem
    assert "$210,000 @ $80,600.00" in telem["Orderbook Ask Wall Ahead"]
    assert "$180,000 @ $79,500.00" in telem["Orderbook Bid Wall Ahead"]
    assert "Perpetual Funding Rate" in telem
    assert "Derivatives Open Interest" in telem
    assert "Whale Positioning" in telem
    assert "Whale Taker Flow" in telem
    assert "Orderbook Bid-Ask Spread" in telem
    assert "Orderbook Depth Within 1%" in telem
    assert "15m Cumulative Volume Delta (CVD)" in telem
    assert "Liquidation Clusters (LONG vs SHORT)" in telem
    assert "deep_LONG=" in telem["Liquidation Clusters (LONG vs SHORT)"]
    assert "deep_SHORT=" in telem["Liquidation Clusters (LONG vs SHORT)"]
    assert "(by=AI)" in telem["Recent Venue Fills"]


    hl_inst = SimpleNamespace(
        params={},
        _provider=SimpleNamespace(
            _spot_pair="@107",
            _client=SimpleNamespace(
                _meta_cache={},
                info=SimpleNamespace(
                    name_to_coin={"HYPE/USDC": "@107"},
                    coin_to_asset={"@107": 10107},
                    asset_to_sz_decimals={10107: 2},
                ),
            ),
        ),
    )
    hl_limits = resolve_venue_fee_and_limits("hyperliquid", "HYPEUSDC", hl_inst, price=42.5)
    assert hl_limits["step_size"] == pytest.approx(0.01)
    assert hl_limits["min_qty"] == pytest.approx(0.01)
    assert hl_limits["tick_size"] == pytest.approx(0.001)

    m_from_objs = load_symbol_microstructure(
        str(tmp_path),
        "UNLISTEDUSDC",
        ob=SimpleNamespace(
            imbalance_ratio=0.61,
            mid_price=50.0,
            best_bid=49.98,
            best_ask=50.02,
            spread_bps=8.0,
            bid_depth_usd=150000.0,
            ask_depth_usd=95000.0,
            depth_1pct_bid_usd=100000.0,
            depth_1pct_ask_usd=65000.0,
            largest_bid_wall_usd=45000.0,
            largest_ask_wall_usd=30000.0,
            largest_bid_wall_price=49.5,
            largest_ask_wall_price=50.5,
        ),
        deriv=SimpleNamespace(funding_rate=0.0001, predicted_funding_rate=0.00012, open_interest_usd=25000000.0),
        whale=SimpleNamespace(
            top_traders_long_pct=0.58,
            top_traders_long_ratio=1.38,
            taker_buy_sell_ratio=1.18,
            taker_buy_vol_usd=300000.0,
            taker_sell_vol_usd=180000.0,
            open_interest_1h_change_pct=1.2,
            divergence_regime="BULLISH_ACCUMULATION",
        ),
    )
    assert m_from_objs is not None
    assert m_from_objs["ob_imbalance"] == pytest.approx(0.61)
    assert m_from_objs["cvd_15m_usd"] == pytest.approx(120000.0)
    assert m_from_objs["oi_usd"] == pytest.approx(25000000.0)


    (tmp_path / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps(
            {
                "BTCUSDC": [
                    [1000.0, 80000.0, 12.5],
                    [2000.0, 80100.0, 45.0],
                ]
            }
        ),
        encoding="utf-8",
    )
    series_24h, _ = load_symbol_price_series(
        str(tmp_path),
        "BTCUSDC",
        current_price_items={"BTCUSDC": [[2000.0, 80120.0]]},
    )
    assert series_24h[-1] == [2000000.0, 80120.0, 45.0]

    (tmp_path / "fear_greed_collect.json").write_text(
        json.dumps({"value": 24, "classification": "Extreme Fear"}),
        encoding="utf-8",
    )
    (tmp_path / "market_breadth_collect.json").write_text(
        json.dumps({"advance_ratio": 0.35, "regime": "WEAK"}),
        encoding="utf-8",
    )
    (tmp_path / "sentiment_eval.json").write_text(
        json.dumps({"market_bias": "NEUTRAL", "risk_level": "MODERATE"}),
        encoding="utf-8",
    )
    macro_map, _ = harvest_macro_and_news_sensors(str(tmp_path), now_ts=1793300000.0)
    assert macro_map["fear_greed"]["value"] == 24
    assert macro_map["market_breadth"]["advance_ratio"] == pytest.approx(0.35)
    assert macro_map["sentiment_advisor"]["market_bias"] == "NEUTRAL"


    assert extract_order_side({"type": "limit", "descr": {"type": "buy"}}) == "BUY"
    assert extract_order_side({"dir": "Spot", "isBuyer": True}) == "BUY"
    assert extract_executed_qty({"oid": 12345, "sz": "10.0", "origSz": "10.0"}) == 0.0
    assert extract_executed_qty({"oid": 12345, "sz": "6.0", "origSz": "10.0"}) == pytest.approx(4.0)
    hl_partial = normalize_open_order(
        {"oid": 12345, "sz": "6.0", "origSz": "10.0", "limitPx": "40.0", "side": "B"},
        venue="hyperliquid",
        symbol="HYPEUSDC",
    )
    assert hl_partial is not None
    assert hl_partial["filled_qty"] == pytest.approx(4.0)
    assert hl_partial["remaining_qty"] == pytest.approx(6.0)
    assert hl_partial["status"] == "PARTIALLY_FILLED"


    w_col = WhalePositioningCollector(cache_ttl_sec=60.0, cache_dir=str(tmp_path))
    with patch.object(
        WhalePositioningCollector,
        "_fetch_latest_json_row",
        side_effect=[
            ({"longShortRatio": "1.80", "longAccount": "0.64"}, [{"longShortRatio": "1.80", "longAccount": "0.64"}]),
            ({"buySellRatio": "1.10", "buyVol": "110.0", "sellVol": "100.0"}, [{"buySellRatio": "1.10", "buyVol": "110.0", "sellVol": "100.0"}]),
            (
                {"sumOpenInterest": "1000.0", "sumOpenInterestValue": "80000000.0"},
                [
                    {"sumOpenInterest": "990.0", "sumOpenInterestValue": "79000000.0"},
                    {"sumOpenInterest": "1000.0", "sumOpenInterestValue": "80000000.0"},
                ],
            ),
        ],
    ):
        w_snap = w_col.fetch("BTCUSDC", price_1h_change_pct=0.5, allow_network=True, now=1793300000.0)
    assert w_snap is not None
    assert w_snap.taker_buy_vol_usd == pytest.approx(8_800_000.0)
    assert w_snap.taker_sell_vol_usd == pytest.approx(8_000_000.0)


    mock_inst = MagicMock(symbol="BTCUSDC", provider_name="binance")
    mock_inst.place.return_value = {"orderId": "ok_cid"}
    for iid in (
        "intent_1793317660_sell_btcusdc",
        "intent_1793317661_sell_btcusdc",
        "intent_1793317660_sell_nvda_us_eq_1",
        "intent_1793317661_sell_nvda_us_eq_1",
    ):
        execute_enforce_intent_order(
            mock_inst,
            {"intent_id": iid},
            intent_id=iid,
            decision="SELL",
            target_qty=0.025,
            price=80000.0,
            effective_usd=2000.0,
            guard_allowed=True,
            guard_reason="PASSED",
            thesis="test",
            trade_tag="[auto_cryptotrade_executor]",
            now_ts=1793317660.0,
            bypass_guards=frozenset(),
        )
    cids = [c.kwargs["client_order_id"] for c in mock_inst.place.call_args_list]
    assert len(set(cids)) == 4
    assert all(len(c) <= 36 and c.startswith("AI_") for c in cids)

    flat_pos = [{"venue": "kraken", "symbol": "SOLUSD", "price": 150.0, "free_base": 0.0, "free_quote": 500.0}]
    krk_cyc = {
        "SOLUSD": {
            "qty": 0.0,
            "cost_usd": 0.0,
            "avg_cost_px": None,
            "entry_price": 140.0,
            "last_buy_price": 140.0,
            "pos_peak": 165.0,
            "resting_orders": [{"side": "buy", "px": 135.0, "sz": 1.0}],
        }
    }
    harvest_recent_orders_and_enrich_positions(
        str(tmp_path), {}, flat_pos, {"SOLUSD": {"price": 150.0}}, krk_cyc, {}, {}
    )
    assert "active_avg_buy_px" not in flat_pos[0]
    assert "trailing_peak" not in flat_pos[0]
    assert flat_pos[0]["last_buy_px"] == 140.0

    ro_line = _format_recent_order_line(
        "BTCUSDC",
        {"last_action_side": "BUY", "last_buy": {"qty": 0.1, "price": 80000.0, "ts_ms": 1793300000.0}},
        1793303600000,
    )
    assert "age=1.0h" in ro_line


    # 1. apply_asset_scope_filter filters recent_orders by scope (preserving equities for equities scope)
    p_eq = {
        "recent_orders": {
            "BTCUSDC": {"last_action_side": "BUY"},
            "NVDA_US_EQ": {"last_action_side": "BUY"},
            "t212:AAPL_US_EQ": {"last_action_side": "SELL"},
        },
        "positions": [],
        "open_orders": [],
    }
    p_cr = {
        "recent_orders": dict(p_eq["recent_orders"]),
        "positions": [],
        "open_orders": [],
    }
    apply_asset_scope_filter({}, {}, p_eq, "equities", {}, {})
    apply_asset_scope_filter({}, {}, p_cr, "crypto", {}, {})
    assert set(p_eq["recent_orders"].keys()) == {"NVDA_US_EQ", "t212:AAPL_US_EQ"}
    assert set(p_cr["recent_orders"].keys()) == {"BTCUSDC"}

    # 2. submit_supervisor_trading_decisions enforces asset scope isolation on BUY/SELL decisions
    submitted_payloads = []
    mock_gw = MagicMock()
    mock_gw.submit.side_effect = lambda p, **kw: submitted_payloads.append(p) or {"status": "SHADOW_LOGGED"}
    plan_cross = {
        "market_trading_decisions": [
            {"decision": "BUY", "venue": "binance", "symbol": "BTCUSDC", "target_usd": 100.0, "confidence": 0.9},
            {"decision": "BUY", "venue": "t212", "symbol": "NVDA_US_EQ", "target_usd": 100.0, "confidence": 0.9},
        ]
    }
    submit_supervisor_trading_decisions(
        plan_cross,
        SimpleNamespace(can_trade=True, asset_scope="crypto"),
        topic_key="auto_cryptotrade_executor",
        mode="shadow",
        now_ts=1793300000.0,
        intent_gateway=mock_gw,
        is_rth_open_fn=lambda _: True,
    )
    assert [p["symbol"] for p in submitted_payloads] == ["BTCUSDC"]
    submitted_payloads.clear()
    submit_supervisor_trading_decisions(
        plan_cross,
        SimpleNamespace(can_trade=True, asset_scope="equities"),
        topic_key="auto_sharetrade_executor",
        mode="shadow",
        now_ts=1793300000.0,
        intent_gateway=mock_gw,
        is_rth_open_fn=lambda _: True,
    )
    assert [p["symbol"] for p in submitted_payloads] == ["NVDA_US_EQ"]

    # 3. summarize_fleet_sensor_status reads fallback state files and resolve_instrument_live_price uses ob_mid_price
    (tmp_path / "fear_greed_collect.json").unlink(missing_ok=True)
    (tmp_path / "fear_greed_state.json").write_text(json.dumps({"value": 33.0}), encoding="utf-8")
    (tmp_path / "orderbook_depth_ADAUSD.json").write_text(
        json.dumps({"best_bid": 0.70, "best_ask": 0.72, "mid_price": 0.71}),
        encoding="utf-8",
    )
    f_stat = summarize_fleet_sensor_status(str(tmp_path))
    assert f_stat["fear_greed"] == 33.0
    ada_inst = MagicMock(symbol="ADAUSD", base="ADA", _provider=None)
    assert resolve_instrument_live_price(ada_inst, str(tmp_path)) == pytest.approx(0.71)

    # 4. Iteration 16: resting LIMIT without open_orders/AI fill stays OPEN_RESTING, ignores BOT fills, normalizes seconds ts_ms

    lim_intent = [
        {
            "intent_id": "lim_new_1",
            "timestamp": 1793300000.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 78000.0,
            "reference_price": 79000.0,
            "suggested_notional_usd": 390.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "L1", "status": "NEW", "price": "78000.0", "origQty": "0.005", "executedQty": "0.0"},
        }
    ]
    ro_bot = {"binance:BTCUSDC": {"last_buy": {"price": 78900.0, "qty": 0.01, "ts_ms": 1793300005.0, "actor": "BOT"}}}
    st_unfilled = build_last_cycle_execution_status(
        lim_intent, "crypto", 1793300060.0, extract_intent_notional, recent_orders=ro_bot, open_orders=[]
    )
    assert st_unfilled["status"] == "OPEN_RESTING"
    assert st_unfilled["fill_px"] is None
    assert st_unfilled["filled_qty"] is None

    ro_ai_sec = {"binance:BTCUSDC": {"last_buy": {"price": 77950.0, "qty": 0.005, "ts_ms": 1793300010.0, "actor": "AI"}}}
    st_filled_sec = build_last_cycle_execution_status(
        lim_intent, "crypto", 1793300060.0, extract_intent_notional, recent_orders=ro_ai_sec, open_orders=[]
    )
    assert st_filled_sec["status"] == "FILLED"
    assert st_filled_sec["fill_px"] == pytest.approx(77950.0)
    assert st_filled_sec["filled_qty"] == pytest.approx(0.005)

    # 5. enrich_microstructure_cvd derives ob_mid_price/spread_bps and uses chg_15m_pct for cvd_regime
    m_sample = {
        "best_bid": 99.9,
        "best_ask": 100.1,
        "ob_imbalance": 0.60,
        "taker_buy_vol_usd": 500_000.0,
        "taker_sell_vol_usd": 200_000.0,
    }
    enrich_microstructure_cvd(m_sample, {"price": 100.0, "chg_15m_pct": 1.4})
    assert m_sample["ob_mid_price"] == pytest.approx(100.0)
    assert m_sample["spread_bps"] == pytest.approx(20.0)
    assert m_sample["cvd_regime"] == "aggressive_buying"

    # 6. parse_venue_cycle_state omits pos_peak on qty=0 and closed cycle does not overwrite live position anchors
    closed_cyc = parse_venue_cycle_state(
        {"qty": 0.0, "cost": 0.0, "entry_price": 140.0, "pos_peak": 165.0},
        "SOLUSD",
        {"SOLUSD": {"price": 150.0}},
    )
    assert "pos_peak" not in closed_cyc
    live_pos_with_closed_cyc = [{"venue": "kraken", "symbol": "SOLUSD", "price": 150.0, "free_base": 2.0, "free_quote": 500.0}]
    harvest_recent_orders_and_enrich_positions(
        str(tmp_path), {}, live_pos_with_closed_cyc, {"SOLUSD": {"price": 150.0}}, {"SOLUSD": closed_cyc}, {}, {}
    )
    assert "active_avg_buy_px" not in live_pos_with_closed_cyc[0]
    assert "trailing_peak" not in live_pos_with_closed_cyc[0]

    # 7. Iteration 17: Hyperliquid msg='resting' / 'filled <qty> @ <px>' parsing & extract_remaining_qty without status

    assert extract_remaining_qty({"origQty": "10.0"}) == pytest.approx(10.0)
    assert extract_order_price({"orderId": 124, "ok": True, "msg": "filled 32.5 @ 61.42"}) == pytest.approx(61.42)
    assert extract_executed_qty({"orderId": 124, "ok": True, "msg": "filled 32.5 @ 61.42"}) == pytest.approx(32.5)
    assert extract_executed_qty({"orderId": 123, "ok": True, "msg": "resting"}) == 0.0

    hl_rest_st = build_last_cycle_execution_status(
        [
            {
                "intent_id": "hl_lim_1",
                "timestamp": 1793300000.0,
                "decision": "BUY",
                "symbol": "HYPEUSDC",
                "venue": "hyperliquid",
                "order_type": "LIMIT",
                "limit_price": 60.5,
                "reference_price": 61.0,
                "suggested_notional_usd": 302.5,
                "status": "EXECUTED",
                "execution_payload": {"orderId": 123, "ok": True, "msg": "resting"},
            }
        ],
        "crypto",
        1793300060.0,
        extract_intent_notional,
        open_orders=[],
    )
    assert hl_rest_st["status"] == "OPEN_RESTING"
    assert hl_rest_st["fill_px"] is None
    assert hl_rest_st["filled_qty"] is None

    hl_fill_st = build_last_cycle_execution_status(
        [
            {
                "intent_id": "hl_mkt_1",
                "timestamp": 1793300000.0,
                "decision": "BUY",
                "symbol": "HYPEUSDC",
                "venue": "hyperliquid",
                "order_type": "MARKET",
                "reference_price": 61.40,
                "suggested_notional_usd": 1996.15,
                "status": "EXECUTED",
                "execution_payload": {"orderId": 124, "ok": True, "msg": "filled 32.5 @ 61.42"},
            }
        ],
        "crypto",
        1793300060.0,
        extract_intent_notional,
        open_orders=[],
    )
    assert hl_fill_st["status"] == "FILLED"
    assert hl_fill_st["fill_px"] == pytest.approx(61.42)
    assert hl_fill_st["filled_qty"] == pytest.approx(32.5)


def test_iteration18_normalize_order_partial_fills_and_pretrade_freshest_venue(tmp_path):

    # 1. normalize_order and extract_symbol_recent_fills use executed qty on partial fills and skip resting HL orders
    norm_partial = normalize_order(
        {"orderId": "501", "side": "BUY", "price": "100.0", "qty": "10.0", "executedQty": "4.0", "time": 1000}
    )
    assert norm_partial["qty"] == pytest.approx(4.0)

    hl_fills = extract_symbol_recent_fills(
        [
            {"oid": 701, "side": "B", "limitPx": "50.0", "origSz": "10.0", "sz": "10.0", "timestamp": 1000},
            {"oid": 702, "side": "B", "limitPx": "52.0", "origSz": "10.0", "sz": "6.0", "status": "OPEN", "timestamp": 2000},
        ]
    )
    assert hl_fills is not None
    assert len(hl_fills["recent_buys"]) == 1
    assert hl_fills["last_buy"]["price"] == pytest.approx(52.0)
    assert hl_fills["last_buy"]["qty"] == pytest.approx(4.0)

    # 2. harvest_recent_orders_and_enrich_positions clears stale active_avg_buy_px when cyc_flat is True
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "cache_trade_kraken.json").write_text(
        json.dumps(
            {
                "items": {
                    "SOLUSDC": [
                        {"ordertxid": "K1", "type": "buy", "price": "150.0", "vol_exec": "2.0", "time": 1000}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    positions = [{"symbol": "SOLUSDC", "venue": "kraken", "free_base": 0.0, "free_quote": 500.0, "price": 140.0}]
    ro_map = harvest_recent_orders_and_enrich_positions(
        str(cache_dir),
        {},
        positions,
        {"SOLUSDC": {"price": 140.0}},
        {"SOLUSDC": {"qty": 0.0, "resting_orders": [], "last_buy_price": 150.0}},
        {},
        {},
    )
    assert "active_avg_buy_px" not in positions[0]
    assert "lowest_buy_px" not in positions[0]
    assert "active_avg_buy_px" not in ro_map["SOLUSDC"]

    # 3. collect_pretrade_telemetry selects the freshest venue fills across all 4 order caches
    (cache_dir / "cache_order_binance.json").write_text(
        json.dumps(
            {
                "items": {
                    "TAOUSDC": [
                        {"orderId": 1, "side": "BUY", "status": "FILLED", "price": "280.0", "executedQty": "1.0", "time": 1000}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "cache_trade_hyperliquid.json").write_text(
        json.dumps(
            {
                "items": {
                    "TAOUSDC": [
                        {"oid": 2, "side": "A", "px": "325.0", "sz": "1.5", "time": 5000}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    tel = collect_pretrade_telemetry("TAOUSDC", cachedb_dir=str(cache_dir))
    assert "Last Action=SELL" in tel.get("Recent Venue Fills", "")
    assert "325.0" in tel.get("Recent Venue Fills", "")


def test_iteration19_sibling_diverged_micro_px_and_lazy_prompt_vp_liq_formatting():

    # 1. sync_sibling_symbol_telemetry does not copy USD ob_mid_price/walls onto a >10% diverged EUR sibling
    prices = {
        "BTCUSDC": {"price": 82000.0, "vol_1h_pct": 1.2},
        "BTCEUR": {"price": 74000.0, "vol_1h_pct": 1.2},
    }
    micro = {
        "BTCUSDC": {
            "ob_imbalance": 0.62,
            "ob_mid_price": 82000.0,
            "best_bid": 81995.0,
            "best_ask": 82005.0,
            "bid_wall_px": 81000.0,
            "ask_wall_px": 83000.0,
            "oi_usd": 500_000_000.0,
            "whale_long_pct": 0.58,
            "funding_rate": 0.0001,
        }
    }
    sync_sibling_symbol_telemetry(prices, micro)
    assert "BTCEUR" in micro
    assert "ob_mid_price" not in micro["BTCEUR"]
    assert micro["BTCEUR"]["long_liq_px"] < 74000.0 < micro["BTCEUR"]["short_liq_px"]

    # 2. _format_market_prices_section and _format_microstructure_section lazily compute missing VP and liq cluster metrics
    lines_3a = _format_market_prices_section(
        {"SOLUSDC": {"price": 155.0, "poc_px": 150.0, "val_px": 145.0, "vah_px": 153.0}}
    )
    joined_3a = "\n".join(lines_3a)
    assert "vol_profile(POC=150.0[-3.23%], VAL=145.0[-6.45%], VAH=153.0[-1.29%], va_pos=125.0%)" in joined_3a

    lines_3b = _format_microstructure_section(
        {"XBTUSD": {"ob_imbalance": 0.55, "oi_usd": 200_000_000.0, "whale_long_pct": 0.60, "funding_rate": 0.0001}},
        {"BTCUSDC": {"price": 80000.0, "vol_1h_pct": 1.5}},
    )
    joined_3b = "\n".join(lines_3b)
    assert "liq_clusters(" not in joined_3b


def test_iteration20_apply_asset_scope_filter_positions_and_cash():

    ps_eq = {
        "tradable_positions": [
            {"venue": "binance", "symbol": "BTCUSDC"},
            {"venue": "Trading212", "symbol": "NVDA_US_EQ"},
        ],
        "venue_quote_cash": {
            "binance:USDC": {"venue": "binance", "asset": "USDC", "free": 1200.0},
            "t212:USD": {"venue": "Trading212", "asset": "USD", "free": 850.0},
        },
        "assetguardian_state": {"BTCUSDC": {"mode": "protect"}},
        "smart_stop_loss_state": {"BTCUSDC": {"active": True}},
    }
    pt_eq, _ = apply_asset_scope_filter(
        {"BTCUSDC": {"price": 80000.0}, "NVDA_US_EQ": {"price": 135.0}},
        {},
        ps_eq,
        "equities",
        {},
        {},
    )
    assert list(pt_eq.keys()) == ["NVDA_US_EQ"]
    assert [p["symbol"] for p in ps_eq["tradable_positions"]] == ["NVDA_US_EQ"]
    assert list(ps_eq["venue_quote_cash"].keys()) == ["t212:USD"]
    assert "assetguardian_state" not in ps_eq
    assert "smart_stop_loss_state" not in ps_eq


def test_iteration21_execution_audit_kraken_xbt_variant_resolution():

    st_fill = build_last_cycle_execution_status(
        [
            {
                "intent_id": "kr_btc_1",
                "timestamp": 1793300000.0,
                "decision": "BUY",
                "symbol": "BTCUSD",
                "venue": "kraken",
                "order_type": "LIMIT",
                "limit_price": 81500.0,
                "reference_price": 81600.0,
                "suggested_notional_usd": 815.0,
                "status": "EXECUTED",
                "execution_payload": {"status": "OPEN"},
            }
        ],
        "crypto",
        1793300060.0,
        extract_intent_notional,
        recent_orders={
            "kraken:XBTUSD": {
                "last_buy": {"price": 81490.0, "qty": 0.01, "ts_ms": 1793300010000, "actor": "AI"}
            }
        },
        open_orders=[],
    )
    assert st_fill["status"] == "FILLED"
    assert st_fill["fill_px"] == pytest.approx(81490.0)
    assert st_fill["filled_qty"] == pytest.approx(0.01)


def test_iteration22_diverged_fiat_series_overlay_and_micro_strip(tmp_path):

    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    now_ts = 1793300000.0
    now_ms = int(now_ts * 1000)

    # 1. Only BTCUSDC 24h series and orderbook exist on disk; cur_p_items has both BTCEUR (74000) and BTCUSDC (82000)
    (cache_dir / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [
                        [now_ms - 3600_000, 81500.0],
                        [now_ms - 900_000, 81800.0],
                        [now_ms - 60_000, 82000.0],
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_BTCUSDC.json").write_text(
        json.dumps(
            {
                "imbalance_ratio": 0.62,
                "mid_price": 82000.0,
                "best_bid": 81995.0,
                "best_ask": 82005.0,
                "spread_bps": 1.22,
                "bid_depth_usd": 450000.0,
                "ask_depth_usd": 300000.0,
                "largest_bid_wall_price": 81000.0,
                "largest_ask_wall_price": 83000.0,
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "derivatives_telemetry_BTCUSDC.json").write_text(
        json.dumps({"funding_rate": 0.0001, "open_interest_usd": 500_000_000.0}),
        encoding="utf-8",
    )

    prices = {
        "BTCUSDC": {"price": 82000.0, "vol_1h_pct": 1.2},
        "BTCEUR": {"price": 74000.0, "vol_1h_pct": 1.2},
    }
    micro = {}
    cur_p_items = {"BTCEUR": 74000.0, "BTCUSDC": 82000.0}

    enrich_24h_and_microstructure(
        str(cache_dir), str(tmp_path), prices, micro, cur_p_items, {}, now_ts
    )
    sync_sibling_symbol_telemetry(prices, micro)

    # BTCEUR must not suffer a fake -9.76% crash from appending 74000 EUR onto 82000 USD series
    assert prices["BTCEUR"]["price"] == pytest.approx(74000.0)
    assert prices["BTCEUR"]["chg_15m_pct"] == pytest.approx(prices["BTCUSDC"]["chg_15m_pct"])
    assert prices["BTCEUR"]["chg_15m_pct"] > 0.0
    assert "low_24h" not in prices["BTCEUR"]
    assert "poc_px" not in prices["BTCEUR"]
    assert "ob_mid_price" not in micro["BTCEUR"]
    assert micro["BTCEUR"]["long_liq_px"] < 74000.0 < micro["BTCEUR"]["short_liq_px"]

    # 2. build_cross_market_context resolves T212 cycles keyed by base ticker via first_variant_dict
    ctx = build_cross_market_context(
        {"NVDA_US_EQ": {"price": 138.5, "chg_1h_pct": 1.2}},
        {},
        {"NVDA": {"qty": 10.0, "avg_cost_px": 130.0, "dd_pct": 6.54}},
    )
    assert ctx["equity_bellwethers"]["NVDA_US_EQ"]["t212_cycle"]["qty"] == pytest.approx(10.0)


def test_iteration23_execution_audit_cross_venue_recent_orders_isolation(tmp_path):

    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    # Binance has BTCUSDC @ 80000, Kraken has XBTUSD @ 81490
    (cache_dir / "cache_order_binance.json").write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [
                        {"orderId": 1, "side": "BUY", "status": "FILLED", "price": "80000.0", "executedQty": "0.05", "time": 1793300010000}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "cache_trade_kraken.json").write_text(
        json.dumps(
            {
                "items": {
                    "XBTUSD": [
                        {"ordertxid": "K_AI_1", "type": "buy", "price": "81490.0", "vol_exec": "0.01", "time": 1793300010.0}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    ro_map = harvest_recent_orders_and_enrich_positions(
        str(cache_dir), {}, [], {}, {}, {}, {}, known_ai_order_ids={"1", "K_AI_1"}
    )
    assert ro_map["BTCUSDC"]["venue"] == "binance"
    assert ro_map["XBTUSD"]["venue"] == "kraken"

    st_fill = build_last_cycle_execution_status(
        [
            {
                "intent_id": "kr_btc_2",
                "timestamp": 1793300000.0,
                "decision": "BUY",
                "symbol": "BTCUSD",
                "venue": "kraken",
                "order_type": "LIMIT",
                "limit_price": 81500.0,
                "reference_price": 81600.0,
                "suggested_notional_usd": 815.0,
                "status": "EXECUTED",
                "execution_payload": {"status": "OPEN"},
            }
        ],
        "crypto",
        1793300060.0,
        extract_intent_notional,
        recent_orders=ro_map,
        open_orders=[],
    )
    assert st_fill["status"] == "FILLED"
    assert st_fill["fill_px"] == pytest.approx(81490.0)
    assert st_fill["filled_qty"] == pytest.approx(0.01)


def test_iteration24_prompt_formatters_lazy_position_limits_and_partial_liq():

    # 1. _format_tradable_position_line populates limits(...) lazily via resolve_venue_fee_and_limits
    line_pos = _format_tradable_position_line(
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "base": "HYPE",
            "quote": "USDC",
            "price": 40.0,
            "free_base": 5.0,
            "value_usd": 200.0,
            "free_quote": 100.0,
        }
    )
    assert "tier=SPOT_TIER0, maker=4bps/taker=7bps" in line_pos
    assert "limits(min_notional=$10, min_qty=0.01, step=0.01, tick=0.001, max_buy=$95.0, max_sell=$200.0)" in line_pos

    # 2. _format_microstructure_section computes missing dist_pct and never emits $None when deep_liq is absent
    lines_3b = _format_microstructure_section(
        {
            "TAOUSDC": {
                "ob_imbalance": 0.58,
                "long_liq_px": 290.0,
                "long_liq_usd": 1_500_000.0,
                "short_liq_px": 310.0,
                "short_liq_usd": 2_000_000.0,
                "liq_source": "coinglass",
            }
        },
        {"TAOUSDC": {"price": 300.0}},
    )
    joined_3b = "\n".join(lines_3b)
    assert "long_liq=$290.0[$1.50M, -3.33%]" in joined_3b
    assert "short_liq=$310.0[$2.00M, +3.33%]" in joined_3b
    assert "deep_long=$None" not in joined_3b
    assert "deep_short=$None" not in joined_3b


def test_iteration25_cache_symbol_variants_quote_priority_and_fiat_live_price(tmp_path):

    # 1. cache_symbol_variants prioritizes same-quote cross-venue equivalents and USD family before EUR
    v_xbtusd = cache_symbol_variants("XBTUSD")
    assert v_xbtusd.index("BTCUSD") < v_xbtusd.index("XBTEUR")
    assert v_xbtusd.index("BTCUSDC") < v_xbtusd.index("XBTEUR")

    v_btceur = cache_symbol_variants("BTCEUR")
    assert v_btceur.index("XBTEUR") < v_btceur.index("BTCUSDC")

    # 2. resolve_instrument_live_price isolates quote currency families (USD vs EUR)
    (tmp_path / "cache_current_price.json").write_text(
        json.dumps({"items": {"BTCUSDC": 82000.0, "XBTEUR": 74000.0}}),
        encoding="utf-8",
    )
    inst_btceur = SimpleNamespace(symbol="BTCEUR", base="BTC", quote="EUR", _provider=None)
    assert resolve_instrument_live_price(inst_btceur, str(tmp_path)) == pytest.approx(74000.0)

    inst_xbtusd = SimpleNamespace(symbol="XBTUSD", base="XBT", quote="USD", _provider=None)
    assert resolve_instrument_live_price(inst_xbtusd, str(tmp_path)) == pytest.approx(82000.0)

    # 3. Non-USD fiat instrument does not fall back to USD price when only USD cache entries exist
    (tmp_path / "cache_current_price.json").write_text(
        json.dumps({"items": {"BTCUSDC": 82000.0}}),
        encoding="utf-8",
    )
    (tmp_path / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps({"items": {"BTCUSDC": [[1000, 81900.0], [2000, 82000.0]]}}),
        encoding="utf-8",
    )
    (tmp_path / "orderbook_depth_BTCUSDC.json").write_text(
        json.dumps({"symbol": "BTCUSDC", "ob_mid_price": 82005.0}),
        encoding="utf-8",
    )
    assert math.isnan(resolve_instrument_live_price(inst_btceur, str(tmp_path)))

    # 4. USD instrument does not fall back to EUR price when only EUR cache entries exist
    (tmp_path / "cache_current_price.json").write_text(
        json.dumps({"items": {"BTCEUR": 74000.0}}),
        encoding="utf-8",
    )
    (tmp_path / "cache_24_price_BTCUSDC.json").unlink()
    (tmp_path / "orderbook_depth_BTCUSDC.json").unlink()
    assert math.isnan(resolve_instrument_live_price(inst_xbtusd, str(tmp_path)))


def test_iteration26_compatible_quote_suffixes_and_unpriced_fiat_isolation(tmp_path):

    # 1. compatible_quote_suffixes and resolve_symbol_price isolate USD vs EUR valuation families
    assert compatible_quote_suffixes("BTCUSDC") == ("USDC", "USDT", "USD")
    assert compatible_quote_suffixes("BTCEUR") == ("EUR",)
    assert compatible_quote_suffixes("TLV.RO", quote="RON") == ("RON",)

    prices_mixed = {"BTCUSDC": {"price": 82000.0}, "XBTEUR": {"price": 74000.0}}
    assert resolve_symbol_price("BTCEUR", prices_mixed) == pytest.approx(74000.0)
    assert resolve_symbol_price("XBTUSD", prices_mixed) == pytest.approx(82000.0)
    assert resolve_symbol_price("BTCEUR", {"BTCUSDC": {"price": 82000.0}}) == 0.0
    assert resolve_symbol_price("XBTUSD", {"BTCEUR": {"price": 74000.0}}) == 0.0

    # 2. parse_venue_cycle_state on XBTEUR does not compute a fake +10.8% profit from BTCUSDC USD price
    cyc_eur = parse_venue_cycle_state(
        {"qty": 0.1, "cost_usd": 7400.0, "avg_cost": 74000.0},
        "XBTEUR",
        {"BTCUSDC": {"price": 82000.0}},
    )
    assert cyc_eur["dd_pct"] is None

    # 3. Unpriced BTCEUR does not inherit USD price, USD range_bound_keys, or USD liquidation clusters from BTCUSDC
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    now_ts = 1793300000.0
    (cache_dir / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [
                        [int((now_ts - 3600) * 1000), 81000.0, 10.0],
                        [int((now_ts - 900) * 1000), 81500.0, 12.0],
                        [int((now_ts - 60) * 1000), 82000.0, 15.0],
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_BTCUSDC.json").write_text(
        json.dumps(
            {
                "symbol": "BTCUSDC",
                "imbalance_ratio": 0.62,
                "best_bid": 81990.0,
                "best_ask": 82010.0,
                "ob_mid_price": 82000.0,
                "bid_depth_usd": 500000.0,
                "ask_depth_usd": 300000.0,
            }
        ),
        encoding="utf-8",
    )
    prices = {
        "BTCUSDC": {"price": 82000.0, "vol_1h_pct": 1.2},
        "BTCEUR": {"price": None, "vol_1h_pct": 1.2},
    }
    micro = {}
    enrich_24h_and_microstructure(str(cache_dir), str(tmp_path), prices, micro, {}, {}, now_ts)
    sync_sibling_symbol_telemetry(prices, micro)

    assert prices["BTCEUR"]["price"] is None
    assert prices["BTCEUR"]["chg_1h_pct"] == pytest.approx(prices["BTCUSDC"]["chg_1h_pct"])
    assert "low_24h" not in prices["BTCEUR"]
    assert "poc_px" not in prices["BTCEUR"]
    assert "ob_mid_price" not in micro["BTCEUR"]
    assert "long_liq_px" not in micro["BTCEUR"]


def test_iteration27_position_enrichment_and_audit_quote_isolation(tmp_path):

    # 1. harvest_tradable_positions_and_orders does not attach USD trailing_peak to EUR position
    eur_inst = MagicMock(symbol="XBTEUR", provider_name="kraken", base="XBT", quote="EUR", params={})
    eur_inst._provider.free_balance.side_effect = lambda a: 0.1 if a == "XBT" else 1000.0
    eur_inst.open_orders.return_value = []
    positions, _, _, inst_by_sym = harvest_tradable_positions_and_orders(
        {"XBTEUR": eur_inst},
        {"XBTEUR": {"price": 74000.0}, "XBTUSD": {"price": 82000.0}},
        {},
        {"kraken": {"XBTUSD": {"peak": 83500.0}}},
    )
    assert len(positions) == 1
    assert "trailing_peak" not in positions[0]

    # 2. harvest_recent_orders_and_enrich_positions isolates USD vs EUR recent_orders and cycle states on the same venue
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "cache_trade_kraken.json").write_text(
        json.dumps(
            {
                "items": {
                    "XBTUSD": [
                        {"ordertxid": "K_USD_1", "type": "buy", "price": "82000.0", "vol_exec": "0.1", "time": 1793300010}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    ro_map = harvest_recent_orders_and_enrich_positions(
        str(cache_dir),
        inst_by_sym,
        positions,
        {"XBTEUR": {"price": 74000.0}, "XBTUSD": {"price": 82000.0}},
        {"XBTUSD": {"qty": 0.1, "avg_cost_px": 82000.0, "last_buy_price": 82000.0, "pos_peak": 83500.0}},
        {},
        {},
    )
    assert "active_avg_buy_px" not in positions[0]
    assert "last_buy_px" not in positions[0]
    assert "cycle_avg_cost_px" not in positions[0]

    # 3. _resolve_intent_execution_details does not match XBTUSD open orders or fills onto an XBTEUR intent
    st_eur = build_last_cycle_execution_status(
        [
            {
                "timestamp": 1793300000.0,
                "venue": "kraken",
                "symbol": "XBTEUR",
                "decision": "BUY",
                "order_type": "LIMIT",
                "limit_price": 73800.0,
                "reference_price": 74000.0,
                "suggested_notional_usd": 738.0,
                "status": "EXECUTED",
                "execution_payload": {"status": "OPEN"},
            }
        ],
        "crypto",
        1793300060.0,
        extract_intent_notional,
        recent_orders=ro_map,
        open_orders=[{"venue": "kraken", "symbol": "XBTUSD", "side": "BUY", "price": 81500.0, "executedQty": 0.05}],
    )
    assert st_eur["status"] == "OPEN_RESTING"
    assert st_eur["fill_px"] is None
    assert st_eur["filled_qty"] is None


def test_iteration28_pretrade_telemetry_quote_isolation_and_mock_base_quote_derivation(tmp_path):

    # 1. harvest_tradable_positions_and_orders derives clean base/quote when the instrument names neither
    mock_inst = MagicMock(symbol="SOLUSD", provider_name="kraken", params={}, base=None, quote=None)
    mock_inst._provider.free_balance.side_effect = lambda a: 2.0 if a == "SOL" else 500.0
    mock_inst.open_orders.return_value = []
    positions, _, cash_map, _ = harvest_tradable_positions_and_orders(
        {"SOLUSD": mock_inst},
        {"SOLUSD": {"price": 150.0}},
        {},
        {"kraken": {"SOLUSD": {"peak": 160.0}}},
    )
    assert positions[0]["base"] == "SOL"
    assert positions[0]["quote"] == "USD"
    assert "kraken:USD" in cash_map
    assert positions[0]["trailing_peak"] == pytest.approx(160.0)

    # 2. collect_pretrade_telemetry on BTCEUR anchors liquidation clusters on EUR price and skips USD recent fills/walls
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "cache_current_price.json").write_text(
        json.dumps({"items": {"BTCEUR": 74000.0, "BTCUSDC": 82000.0}}),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_BTCUSDC.json").write_text(
        json.dumps(
            {
                "symbol": "BTCUSDC",
                "imbalance_ratio": 0.60,
                "best_bid": 81990.0,
                "best_ask": 82010.0,
                "ob_mid_price": 82000.0,
                "bid_depth_usd": 600000.0,
                "ask_depth_usd": 400000.0,
                "largest_ask_wall_usd": 250000.0,
                "largest_ask_wall_price": 82500.0,
                "largest_bid_wall_usd": 220000.0,
                "largest_bid_wall_price": 81500.0,
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "derivatives_telemetry_BTCUSDC.json").write_text(
        json.dumps({"funding_rate": 0.0001, "open_interest_usd": 100000000.0}),
        encoding="utf-8",
    )
    (cache_dir / "cache_order_binance.json").write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [
                        {"orderId": 1, "side": "BUY", "status": "FILLED", "price": "82000.0", "executedQty": "0.1", "time": 1000}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    telem_eur = collect_pretrade_telemetry("BTCEUR", cachedb_dir=str(cache_dir))
    assert "Orderbook Ask Wall Ahead" not in telem_eur
    assert "Recent Venue Fills" not in telem_eur
    assert "Liquidation Clusters (LONG vs SHORT)" in telem_eur
    assert telem_eur["Liquidation Clusters (LONG vs SHORT)"].startswith("LONG liq=$72")


def test_iteration29_prompt_sections_3a_and_3b_quote_family_grouping():

    # 1. Section 3A groups USD siblings (BTCUSDC, XBTUSD) separately from EUR siblings (BTCEUR, XBTEUR)
    lines_3a = _format_market_prices_section(
        {
            "BTCUSDC": {"price": 82000.0, "chg_15m_pct": 0.5, "poc_px": 81800.0, "val_px": 81200.0, "vah_px": 82300.0},
            "XBTUSD": {"price": 82010.0, "chg_15m_pct": 0.5},
            "BTCEUR": {"price": 74000.0, "chg_15m_pct": 0.5},
            "XBTEUR": {"price": 74005.0, "chg_15m_pct": 0.5},
        }
    )
    joined_3a = "\n".join(lines_3a)
    assert "BTCUSDC (sibling venue: XBTUSD=$82,010.00 [+0.01%])" in joined_3a
    assert "BTCEUR (sibling venue: XBTEUR=$74,005.00 [+0.01%])" in joined_3a
    assert "[-9.76%]" not in joined_3a
    assert "[+10.81%]" not in joined_3a

    # 2. Section 3B prioritizes USD-family microstructure (XBTUSD) over stripped non-USD entry (BTCEUR)
    lines_3b = _format_microstructure_section(
        {
            "BTCEUR": {"ob_imbalance": 0.61, "bid_depth_usd": 500000.0, "ask_depth_usd": 300000.0},
            "XBTUSD": {
                "ob_imbalance": 0.61,
                "bid_depth_usd": 500000.0,
                "ask_depth_usd": 300000.0,
                "bid_wall_px": 81500.0,
                "bid_wall_usd": 200000.0,
                "ask_wall_px": 82500.0,
                "ask_wall_usd": 250000.0,
                "oi_usd": 100000000.0,
            },
        },
        {"XBTUSD": {"price": 82000.0}, "BTCEUR": {"price": 74000.0}},
    )
    joined_3b = "\n".join(lines_3b)
    assert "* XBTUSD (BTCEUR):" in joined_3b
    assert "bid_wall=81500.0 ($200.0K, dist=-0.61%)" in joined_3b
    assert "ask_wall=82500.0 ($250.0K, dist=+0.61%)" in joined_3b


def test_iteration30_submit_decisions_scope_xstock_guard_and_instrument_quote_resolution(tmp_path):

    # 1. submit_supervisor_trading_decisions blocks cross-scope and read-only Kraken xStocks
    gw = MagicMock()
    gw.submit.side_effect = lambda d, **kw: {"status": "EXECUTED", "symbol": d.get("symbol"), "venue": d.get("venue")}

    eq_spec = SimpleNamespace(can_trade=True, asset_scope="equities")
    decs_eq, _, emitted_eq, _, _ = submit_supervisor_trading_decisions(
        {
            "market_trading_decisions": [
                {"decision": "BUY", "venue": "binance", "symbol": "NVDA_US_EQ", "confidence": 0.9, "suggested_notional_usd": 100.0},
                {"decision": "BUY", "venue": "t212", "symbol": "BTCUSDC", "confidence": 0.9, "suggested_notional_usd": 100.0},
                {"decision": "BUY", "venue": "t212", "symbol": "NVDA_US_EQ", "confidence": 0.9, "suggested_notional_usd": 100.0},
            ]
        },
        eq_spec,
        topic_key="auto_sharetrade_executor",
        mode="enforce",
        now_ts=1793300000.0,
        intent_gateway=gw,
        is_rth_open_fn=lambda _: True,
    )
    assert len(decs_eq) == 1
    assert decs_eq[0]["symbol"] == "NVDA_US_EQ"
    assert decs_eq[0]["venue"] == "t212"
    assert len(emitted_eq) == 1

    crypto_spec = SimpleNamespace(can_trade=True, asset_scope="crypto")
    decs_cr, _, emitted_cr, _, _ = submit_supervisor_trading_decisions(
        {
            "market_trading_decisions": [
                {"decision": "SELL", "venue": "kraken", "symbol": "SPCXx.T", "confidence": 0.95, "suggested_notional_usd": 50.0},
                {"decision": "BUY", "venue": "t212", "symbol": "NVDA", "confidence": 0.95, "suggested_notional_usd": 50.0},
                {"decision": "BUY", "venue": "kraken", "symbol": "XBTUSD", "confidence": 0.95, "suggested_notional_usd": 150.0},
            ]
        },
        crypto_spec,
        topic_key="auto_cryptotrade_executor",
        mode="enforce",
        now_ts=1793300000.0,
        intent_gateway=gw,
        is_rth_open_fn=lambda _: True,
    )
    assert len(decs_cr) == 1
    assert decs_cr[0]["symbol"] == "XBTUSD"
    assert len(emitted_cr) == 1

    # 2. resolve_instrument_spec isolates USD vs EUR quote families and rejects read-only Kraken xStocks
    usd_inst = MagicMock(symbol="XBTUSD", provider_name="kraken", base="XBT", quote="USD", enabled=True)
    eur_inst = MagicMock(symbol="XBTEUR", provider_name="kraken", base="XBT", quote="EUR", enabled=True)
    inst_map = {"KRAKEN_XBT": usd_inst, "KRAKEN_XBTEUR": eur_inst}

    assert resolve_instrument_spec("BTCEUR", venue="kraken", instruments_map=inst_map) is eur_inst
    assert resolve_instrument_spec("BTCUSDC", venue="kraken", instruments_map=inst_map) is usd_inst
    assert resolve_instrument_spec("BTCEUR", venue="kraken", instruments_map={"KRAKEN_XBT": usd_inst}) is None
    assert resolve_instrument_spec("SPCXx.T", venue="kraken", instruments_map=inst_map) is None

    # 3. summarize_fleet_sensor_status normalizes taxonomy aliases & build_sensor_health_summary reports macro/micro counts
    sensors_status = summarize_fleet_sensor_status(
        str(tmp_path),
        read_json_fn=lambda p: (
            {"threat_level": "CRITICAL", "risk_score": 0.9, "summary": "shock"}
            if p.endswith("geopolitical_eval.json")
            else (
                {"market_bias": "BULL", "risk_level": "ELEVATED", "action": "BUY"}
                if p.endswith("macro_sentiment_state.json")
                else None
            )
        ),
    )
    assert sensors_status["geopolitical_threat"]["threat_level"] == "CRITICAL_SHOCK"
    assert sensors_status["sentiment_advisor"]["market_bias"] == "BULLISH"
    assert sensors_status["sentiment_advisor"]["risk_level"] == "HIGH"
    assert sensors_status["sentiment_advisor"]["action"] == "ACCUMULATE"

    sh = build_sensor_health_summary(
        SimpleNamespace(
            fear_greed={"value": 50},
            market_breadth=None,
            sentiment_advisor={},
            geopolitical_threat={},
            macro_benchmarks={"SPY": {}},
            prices_and_trends={"BTCUSDC": {}},
            microstructure={"BTCUSDC": {}, "TAOUSDC": {}},
            active_heartbeats={"b1": {}},
        )
    )
    assert sh["macro_benchmarks_present"] is True
    assert sh["microstructure_count"] == 2


def test_iteration31_binance_lookup_orderbook_quote_isolation_and_audit_dedup(tmp_path):

    # 1. resolve_binance_lookup_symbol converts bare base assets ('BTC', 'TAO', 'HYPE') to '<BASE>USDT'
    assert resolve_binance_lookup_symbol("BTC") == "BTCUSDT"
    assert resolve_binance_lookup_symbol("TAO") == "TAOUSDT"
    assert resolve_binance_lookup_symbol("HYPE") == "HYPEUSDT"
    assert resolve_binance_lookup_symbol("USDCUSDT") == "USDCUSDT"

    # 2. OrderbookDepthCollector isolates USD vs EUR snapshots in memory & on disk; OrderbookSnapshot.from_dict accepts ob_mid_price
    ob_col = OrderbookDepthCollector(cache_ttl_sec=60.0, disk_ttl_sec=60.0, cache_dir=str(tmp_path))
    usd_snap = OrderbookSnapshot.from_dict(
        {
            "symbol": "BTCUSDC",
            "ob_mid_price": 82000.0,
            "best_bid": 81990.0,
            "best_ask": 82010.0,
            "bid_depth_usd": 500000.0,
            "ask_depth_usd": 400000.0,
            "ob_imbalance": 0.556,
            "bid_wall_usd": 200000.0,
            "bid_wall_px": 81500.0,
            "ask_wall_usd": 250000.0,
            "ask_wall_px": 82500.0,
            "ts": 1793300000.0,
        }
    )
    assert usd_snap.mid_price == 82000.0
    assert usd_snap.largest_bid_wall_price == 81500.0
    ob_col.record_snapshot(usd_snap, save_to_disk=True)

    assert ob_col.fetch("XBTUSD", allow_network=False, now=1793300010.0) is not None
    assert ob_col.fetch("BTCEUR", allow_network=False, now=1793300010.0) is None

    # 3. load_symbol_microstructure accepts pre-normalized alias keys (ob_mid_price, bid_wall_px, oi_usd, whale_long_pct)
    m_norm = load_symbol_microstructure(
        str(tmp_path),
        "BTCUSDC",
        ob={"ob_imbalance": 0.58, "ob_mid_price": 82000.0, "bid_wall_usd": 150000.0, "bid_wall_px": 81500.0},
        deriv={"funding_rate": 0.0001, "pred_funding_rate": 0.00015, "oi_usd": 95000000.0},
        whale={"whale_long_pct": 0.62, "whale_long_ratio": 1.63, "oi_1h_chg_pct": 1.2},
    )
    assert m_norm["ob_mid_price"] == 82000.0
    assert m_norm["bid_wall_usd"] == 150000.0
    assert m_norm["bid_wall_px"] == 81500.0
    assert m_norm["oi_usd"] == 95000000.0
    assert m_norm["whale_long_pct"] == 0.62

    # 4. normalize_trading_decisions preserves distinct quote-family decisions (XBTUSD vs XBTEUR) on the same venue
    decs = normalize_trading_decisions(
        {
            "market_trading_decisions": [
                {"venue": "kraken", "symbol": "XBTUSD", "decision": "BUY", "confidence": 0.90, "suggested_notional_usd": 200.0},
                {"venue": "kraken", "symbol": "XBTEUR", "decision": "SELL", "confidence": 0.88, "suggested_notional_usd": 150.0},
            ]
        }
    )
    assert [d["symbol"] for d in decs] == ["XBTUSD", "XBTEUR"]

    # 5. _resolve_intent_execution_details does not match open_orders by order_id across different venues
    st_cross_oid = build_last_cycle_execution_status(
        [
            {
                "timestamp": 1793300000.0,
                "venue": "binance",
                "symbol": "TAOUSDC",
                "decision": "BUY",
                "order_type": "LIMIT",
                "limit_price": 300.0,
                "reference_price": 302.0,
                "suggested_notional_usd": 300.0,
                "status": "EXECUTED",
                "execution_payload": {"orderId": "101", "status": "FILLED", "price": "300.0", "executedQty": "1.0"},
            }
        ],
        "crypto",
        1793300060.0,
        extract_intent_notional,
        open_orders=[{"venue": "hyperliquid", "orderId": "101", "symbol": "TAOUSDC", "side": "BUY", "price": 295.0, "executedQty": 0.0}],
    )
    assert st_cross_oid["status"] == "FILLED"
    assert st_cross_oid["fill_px"] == 300.0


def test_iteration32_resolve_assets_usdt_and_prompt_formatters_max_usd_and_eur_3b():

    # 1. resolve_assets and clamp_notional_to_wallet_balance support USDT pairs with no base/quote named
    assert resolve_assets("BTCUSDT") == ("BTC", "USDT")
    assert resolve_assets("HYPEUSDT", None, None) == ("HYPE", "USDT")
    mock_usdt_inst = MagicMock(symbol="BTCUSDT", provider_name="binance", base=None, quote=None)
    mock_usdt_inst._provider.free_balance.side_effect = lambda a: 500.0 if a == "USDT" else 0.0
    ok, clamped_usd, _ = clamp_notional_to_wallet_balance(mock_usdt_inst, "BUY", 82000.0, 1000.0)
    assert ok is True
    assert clamped_usd == pytest.approx(500.0 * 0.998)

    # 2. _format_microstructure_section renders separate 3B entry when non-USD pair has its own EUR orderbook anchors
    lines_3b_eur = _format_microstructure_section(
        {
            "XBTUSD": {"ob_imbalance": 0.60, "ob_mid_price": 82000.0, "bid_wall_px": 81500.0, "bid_wall_usd": 200000.0},
            "XBTEUR": {"ob_imbalance": 0.55, "ob_mid_price": 74000.0, "bid_wall_px": 73500.0, "bid_wall_usd": 150000.0},
        },
        {"XBTUSD": {"price": 82000.0}, "XBTEUR": {"price": 74000.0}},
    )
    joined_3b_eur = "\n".join(lines_3b_eur)
    assert "* XBTUSD:" in joined_3b_eur
    assert "* XBTEUR:" in joined_3b_eur
    assert "bid_wall=73500.0 ($150.0K, dist=-0.68%)" in joined_3b_eur

    # 3. build_supervisor_prompt forwards max_usd to lazy resolve_venue_fee_and_limits in Section 3C
    sensors = SimpleNamespace(
        macro_and_sentiment={},
        fear_greed=None,
        market_breadth=None,
        sentiment_advisor=None,
        geopolitical_threat=None,
        macro_benchmarks=None,
        breaking_news=[],
        prices_and_trends={"BTCUSDC": {"price": 80000.0}},
        microstructure={},
        portfolio_summary={
            "tradable_positions": [
                {
                    "venue": "binance",
                    "symbol": "BTCUSDC",
                    "base": "BTC",
                    "quote": "USDC",
                    "free_base": 0.05,
                    "value_usd": 4000.0,
                    "free_quote": 5000.0,
                    "price": 80000.0,
                }
            ]
        },
    )
    prompt_1k = build_supervisor_prompt(
        sensors,
        SimpleNamespace(),
        max_usd=1000.0,
        topic_key="auto_cryptotrade_executor",
    )
    assert "max_buy=$1000.0, max_sell=$1000.0" in prompt_1k

    # 4. _format_recent_order_line clamps negative age_h on slightly ahead exchange timestamps
    ro_line = _format_recent_order_line(
        "BTCUSDC",
        {
            "last_action_side": "BUY",
            "last_buy": {"qty": 0.01, "price": 82000.0, "ts_ms": 1793300010000, "actor": "AI"},
        },
        now_ms=1793300000000,
    )
    assert "age=0.0h" in ro_line


def test_iteration33_cross_market_bellwether_quote_isolation_and_collector_aliases():

    # 1. build_cross_market_context prefers USD-quoted bellwether over EUR-quoted even when EUR has more keys
    ctx = build_cross_market_context(
        prices_and_trends={
            "BTCUSDC": {"price": 82000.0, "rsi": 55.0},
            "XBTEUR": {"price": 74000.0, "rsi": 54.0, "adx": 28.0, "atr_pct": 1.2, "ret_1h_pct": 0.5, "poc": 73800.0},
        },
        microstructure={
            "BTCUSDC": {"funding_rate": 0.0001, "long_liq_px": 80500.0, "short_liq_px": 83500.0},
        },
    )
    btc_bw = ctx["crypto_bellwethers"]["BTC"]
    assert btc_bw["symbol"] == "BTCUSDC"
    assert btc_bw["price"] == 82000.0
    assert btc_bw.get("long_liq_px") == 80500.0

    # And when only XBTEUR is present in prices, USD liquidation clusters are NOT grafted onto EUR bellwether
    ctx_eur_only = build_cross_market_context(
        prices_and_trends={"XBTEUR": {"price": 74000.0, "rsi": 54.0}},
        microstructure={"BTCUSDC": {"funding_rate": 0.0001, "long_liq_px": 80500.0, "short_liq_px": 83500.0}},
    )
    btc_bw_eur = ctx_eur_only["crypto_bellwethers"]["BTC"]
    assert btc_bw_eur["symbol"] == "XBTEUR"
    assert btc_bw_eur["price"] == 74000.0
    assert btc_bw_eur.get("funding_rate") == 0.0001
    assert "long_liq_px" not in btc_bw_eur
    assert "short_liq_px" not in btc_bw_eur

    # 2. DerivativesTelemetry.from_dict and WhalePositioningSnapshot.from_dict accept normalized alias keys
    dt = DerivativesTelemetry.from_dict(
        {"pred_funding_rate": -0.00025, "oi_usd": 1250000000.0, "ts": 1700000000.0},
        symbol="BTCUSDC",
    )
    assert dt is not None
    assert dt.symbol == "BTCUSDC"
    assert dt.predicted_funding_rate == -0.00025
    assert dt.open_interest_usd == 1250000000.0

    wp = WhalePositioningSnapshot.from_dict(
        {
            "whale_long_ratio": 1.5,
            "whale_long_pct": 0.60,
            "oi_usd": 980000000.0,
            "oi_1h_chg_pct": 3.25,
            "ts": 1700000000.0,
        },
        symbol="ETHUSDC",
    )
    assert wp is not None
    assert wp.symbol == "ETHUSDC"
    assert wp.top_traders_long_ratio == 1.5
    assert wp.top_traders_long_pct == 0.60
    assert wp.open_interest_usd == 980000000.0
    assert wp.open_interest_1h_change_pct == 3.25


def test_iteration34_microstructure_quote_isolation_near_parity_and_audit_reconcile(tmp_path):

    # 1. load_symbol_microstructure strips USD price anchors when loading BTCUSDC orderbook for XBTEUR
    # even when EUR/USD is 1.05 (78,000 EUR vs 82,000 USD, <10% difference)
    ob_usd = {
        "symbol": "BTCUSDC",
        "imbalance_ratio": 0.62,
        "mid_price": 82000.0,
        "best_bid": 81995.0,
        "best_ask": 82005.0,
        "bid_depth_usd": 450000.0,
        "ask_depth_usd": 300000.0,
        "largest_bid_wall_price": 81500.0,
        "largest_bid_wall_usd": 180000.0,
        "largest_ask_wall_price": 82500.0,
        "largest_ask_wall_usd": 140000.0,
    }
    m_eur = load_symbol_microstructure(str(tmp_path), "XBTEUR", ob=ob_usd)
    assert m_eur is not None
    assert m_eur["ob_imbalance"] == 0.62
    assert m_eur.get("spread_bps") is not None
    assert m_eur["bid_wall_usd"] == 180000.0
    assert "ob_mid_price" not in m_eur
    assert "best_bid" not in m_eur
    assert m_eur.get("bid_wall_px") is None
    assert m_eur.get("ask_wall_px") is None

    # 2. sync_sibling_symbol_telemetry never copies USD price anchors onto XBTEUR even at 5% EUR/USD spread
    prices = {
        "BTCUSDC": {"price": 82000.0, "vol_1h_pct": 1.2},
        "XBTEUR": {"price": 78000.0, "vol_1h_pct": 1.2},
    }
    micro = {
        "BTCUSDC": {
            "ob_imbalance": 0.60,
            "ob_mid_price": 82000.0,
            "bid_wall_px": 81500.0,
            "oi_usd": 500000000.0,
            "funding_rate": 0.0001,
            "long_liq_px": 80500.0,
            "short_liq_px": 83500.0,
        }
    }
    sync_sibling_symbol_telemetry(prices, micro)
    assert "XBTEUR" in micro
    assert micro["XBTEUR"].get("ob_mid_price") is None
    assert micro["XBTEUR"].get("bid_wall_px") is None
    # Liquidation clusters for XBTEUR are computed around EUR 78,000, not inherited from USD 82,000
    assert micro["XBTEUR"]["long_liq_px"] < 78000.0
    assert micro["XBTEUR"]["short_liq_px"] < 81000.0

    # 3. enrich_cross_venue_trends does not overwrite XBTEUR 7d range with BTCUSDC watcher_price_items at 5% EUR/USD spread
    p_trends = {"XBTEUR": {"price": 78000.0}}
    enrich_cross_venue_trends(
        p_trends,
        {},
        {},
        {},
        {},
        {},
        {"BTCUSDC": [[1000, 81000.0], [2000, 82000.0]]},
    )
    assert "low_7d" not in p_trends["XBTEUR"]

    # 4. apply_asset_scope_filter excludes non-T212 instruments from equities prices_and_trends
    p_filtered, _ = apply_asset_scope_filter(
        {"BTCUSDC": {"price": 82000.0}, "NVDA_US_EQ": {"price": 135.0}},
        {},
        {},
        "equities",
        {"BTCUSDC": SimpleNamespace(provider_name="binance"), "NVDA_US_EQ": SimpleNamespace(provider_name="t212")},
        {},
    )
    assert "BTCUSDC" not in p_filtered
    assert "NVDA_US_EQ" in p_filtered

    # 5. reconcile_intents_from_execution_audit preserves price and keeps submit_accepted LIMIT as NEW/OPEN_RESTING
    audit_file = tmp_path / "execution_audit_20261030.jsonl"
    audit_file.write_text(
        json.dumps(
            {
                "intent_id": "intent_lim_1",
                "event": "submit_accepted",
                "order_id": "oid_77",
                "symbol": "BTCUSDC",
                "side": "BUY",
                "price": 81500.0,
                "ts": 1700000000.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    intents = [
        {
            "intent_id": "intent_lim_1",
            "status": "FAILED",
            "order_type": "LIMIT",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "decision": "BUY",
            "limit_price": 81500.0,
            "timestamp": 1700000000.0,
        }
    ]
    assert reconcile_intents_from_execution_audit(intents, str(tmp_path)) is True
    assert intents[0]["execution_payload"]["status"] == "NEW"
    assert intents[0]["execution_payload"]["price"] == 81500.0
    det = _resolve_intent_execution_details(
        intents[0],
        1700000060.0,
        extract_intent_notional,
        open_orders=[{"venue": "binance", "symbol": "ETHUSDC", "orderId": "oid_77", "filled": 0.5}],
    )
    assert det["exec_status"] == "OPEN_RESTING"
    assert det["filled_qty"] is None


def test_iteration35_kraken_xstock_discovery_filter_and_external_guard_aliases(tmp_path):

    # 1. discover_kraken_cache_pairs excludes read-only Kraken xStocks (.T / X.T)
    kr_dir = tmp_path / "kraken"
    kr_dir.mkdir(parents=True, exist_ok=True)
    (kr_dir / "kraken_bot.conf").write_text(
        "KRAKEN_CACHE_PAIRS=TAOUSD,SPCXx.T/USD,NVDAX.TUSD,XBTUSD\n",
        encoding="utf-8",
    )
    pairs = discover_kraken_cache_pairs(str(tmp_path))
    assert [p[0] for p in pairs] == ["TAOUSD", "XBTUSD"]

    # 2. resolve_instrument_spec enforces quote compatibility on exact/variant loops even for bare symbols
    inst_eur = SimpleNamespace(symbol="BTC", base="BTC", quote="EUR", provider_name="kraken", enabled=True)
    inst_usd = SimpleNamespace(symbol="XBTUSD", base="BTC", quote="USD", provider_name="kraken", enabled=True)
    inst_xstock = SimpleNamespace(symbol="SPCXX.T/USD", base="SPCXX.T", quote="USD", provider_name="kraken", enabled=True)
    imap = {"KR_EUR": inst_eur, "KR_USD": inst_usd, "KR_X": inst_xstock}
    assert resolve_instrument_spec("BTC", "kraken", imap) is inst_usd
    assert resolve_instrument_spec("BTCEUR", "kraken", imap) is inst_eur
    assert resolve_instrument_spec("SPCXX.T/USD", "kraken", imap) is None

    # 3. OrderbookWallGuard, WhaleDivergenceGuard, and FundingCrowdingGuard accept normalized telemetry aliases
    ob_guard = OrderbookWallGuard(min_buy_imbalance=0.25, whale_wall_usd_limit=1_000_000.0)
    dec_ob = ob_guard.check(
        "BTCUSDC",
        "BUY",
        snapshot={"ob_imbalance": 0.40, "ask_wall_usd": 1_500_000.0, "ask_wall_px": 83000.0},
    )
    assert not dec_ob.allowed
    assert "whale_sell_wall_blocking" in dec_ob.reason

    w_guard = WhaleDivergenceGuard(severe_cascade_oi_pct=-5.0)
    dec_w = w_guard.check(
        "BTCUSDC",
        "BUY",
        snapshot={"divergence_regime": "long_liquidation", "oi_1h_chg_pct": -6.2, "taker_buy_sell_ratio": 0.70, "whale_long_pct": 62.0},
    )
    assert not dec_w.allowed
    assert "liquidation_cascade_active" in dec_w.reason

    f_guard = FundingCrowdingGuard(max_long_funding_rate=0.0005, crowding_policy="defer")
    dec_f = f_guard.check("BTCUSDC", "BUY", snapshot={"funding_rate": 0.0008})
    assert not dec_f.allowed
    assert "long_crowding_extreme" in dec_f.reason


def test_iteration37_prompt_sibling_merge_max_usd_clamp_and_bare_btc_preflight():

    # 1. Section 3A & 3B merge missing telemetry from collapsed sibling entries and Section 3C clamps precomputed max_buy/max_sell to max_usd
    sensors = SimpleNamespace(
        prices_and_trends={
            "BTCUSDC": {"price": 82000.0, "chg_15m_pct": 0.25},
            "XBTUSD": {"price": 82010.0, "poc_px": 81500.0, "val_px": 81000.0, "vah_px": 82200.0},
        },
        microstructure={
            "BTCUSDC": {"ob_imbalance": 0.64, "bid_wall_px": 81500.0, "bid_wall_usd": 450000.0, "ask_wall_px": 82500.0, "ask_wall_usd": 380000.0},
            "BTCUSDT": {"funding_rate": 0.00012, "oi_usd": 95000000.0, "whale_long_pct": 0.61},
        },
        portfolio_summary={
            "tradable_positions": [
                {
                    "venue": "binance",
                    "symbol": "BTCUSDC",
                    "base": "BTC",
                    "quote": "USDC",
                    "free_base": 0.05,
                    "value_usd": 4100.0,
                    "free_quote": 1800.0,
                    "price": 82000.0,
                    "effective_max_buy_usd": 1800.0,
                    "effective_max_sell_usd": 2000.0,
                }
            ]
        },
    )
    prompt = build_supervisor_prompt(sensors, [], max_usd=500.0)
    assert "vol_profile(POC=81500.0" in prompt
    assert "funding=0.00012" in prompt
    assert "oi_usd=$95.00M" in prompt
    assert "max_buy=$500.0, max_sell=$500.0" in prompt

    # 2. normalize_trading_decisions uppercases/strips symbol and strips boolean symbol
    decs = normalize_trading_decisions(
        {
            "market_trading_decisions": [
                {"decision": "buy", "symbol": "  hypeusdc ", "venue": "hyperliquid", "confidence": 0.91},
                {"decision": "hold", "symbol": True, "venue": "binance"},
            ]
        }
    )
    assert decs[0]["symbol"] == "HYPEUSDC"
    assert "symbol" not in decs[1]

    # 3. preflight_intent_and_resolve_price allows bare 'BTC' USD-quoted instrument while rejecting 'TAOBTC'
    inst_btc = SimpleNamespace(symbol="BTC", base="BTC", quote="USDC", provider_name="hyperliquid", enabled=True)
    inst_taobtc = SimpleNamespace(symbol="TAOBTC", base="TAO", quote="BTC", provider_name="binance", enabled=True)
    intent_ok = {"intent_id": "i_btc", "decision": "BUY", "symbol": "BTC", "venue": "hyperliquid", "confidence": 0.92, "suggested_notional_usd": 300.0}
    ok_btc, *_ = preflight_intent_and_resolve_price(
        intent_ok,
        min_confidence=0.85,
        min_notional_usd=10.0,
        max_notional_usd=2000.0,
        resolve_instrument_fn=lambda s, venue=None, instruments_map=None: inst_btc,
        get_live_price_fn=lambda inst: 82000.0,
        instruments_map=None,
        now_ts=1700000000.0,
    )
    assert ok_btc is True

    intent_bad = {"intent_id": "i_taobtc", "decision": "BUY", "symbol": "TAOBTC", "venue": "binance", "confidence": 0.92, "suggested_notional_usd": 300.0}
    ok_bad, *_ = preflight_intent_and_resolve_price(
        intent_bad,
        min_confidence=0.85,
        min_notional_usd=10.0,
        max_notional_usd=2000.0,
        resolve_instrument_fn=lambda s, venue=None, instruments_map=None: inst_taobtc,
        get_live_price_fn=lambda inst: 0.005,
        instruments_map=None,
        now_ts=1700000000.0,
    )
    assert ok_bad is False
    assert intent_bad["status"] == "REJECTED_UNKNOWN_INSTRUMENT"


def test_iteration38_whale_oi_fallback_kraken_cache_alias_and_orderbook_from_dict(tmp_path):

    # 1. load_symbol_microstructure populates oi_usd and funding_rate from whale snapshot when deriv is absent
    m_info = load_symbol_microstructure(
        str(tmp_path),
        "BTCUSDC",
        whale={
            "top_traders_long_pct": 0.63,
            "top_traders_long_ratio": 1.70,
            "taker_buy_sell_ratio": 1.25,
            "taker_buy_vol_usd": 1_200_000.0,
            "taker_sell_vol_usd": 960_000.0,
            "open_interest_usd": 85_000_000.0,
            "open_interest_1h_change_pct": 1.8,
            "divergence_regime": "accumulation",
            "funding_rate": 0.00015,
        },
    )
    assert m_info is not None
    assert m_info["oi_usd"] == 85_000_000.0
    assert m_info["funding_rate"] == 0.00015

    # 2. resolve_venue_fee_and_limits resolves Kraken 'BTCUSD' / 'HYPE/USD' against 'XBTUSD' / 'HYPEUSD' in _CACHE
    fake_cli = SimpleNamespace(
        _CACHE={
            "pair:XBTUSD": (
                1700000000.0,
                {
                    "fees_maker": [[0, 0.12]],
                    "fees": [[0, 0.22]],
                    "ordermin": "0.0002",
                    "costmin": "2.0",
                    "lot_decimals": 5,
                    "pair_decimals": 1,
                },
            )
        }
    )
    fake_inst = SimpleNamespace(params={}, _provider=SimpleNamespace(_cli=fake_cli, _minqty={"XBTUSD": 0.0002}))
    fees = resolve_venue_fee_and_limits(
        "kraken", "BTCUSD", fake_inst, price=82000.0, free_quote=1500.0, gateway_max_usd=None
    )
    assert fees["maker_fee_bps"] == 12.0
    assert fees["taker_fee_bps"] == 22.0
    assert fees["min_qty"] == 0.0002
    assert fees["exchange_min_notional_usd"] == 2.0
    assert fees["step_size"] == 1e-05
    assert fees["tick_size"] == 0.1
    assert fees["effective_max_buy_usd"] == round(1500.0 * 0.995, 2)

    # 3. OrderbookSnapshot.from_dict accepts optional symbol fallback
    ob_snap = OrderbookSnapshot.from_dict({"mid_price": 82000.0, "imbalance_ratio": 0.58}, symbol="BTCUSDC")
    assert ob_snap.symbol == "BTCUSDC"


def test_iteration39_cross_quote_trend_price_isolation_resolve_assets_and_bare_base_price(tmp_path):

    # 1. enrich_cross_venue_trends inherits dimensionless slopes from BTCUSDC for XBTEUR without copying USD current_price
    pt = {
        "XBTEUR": {"price": None, "trend": 0, "growth_coefficient": 0.0},
        "BTCUSD": {"price": None, "trend": 0, "growth_coefficient": 0.0},
    }
    trends_data = {
        "items": {
            "BTCUSDC": {
                "current_price": 82000.0,
                "final_trend": 1,
                "slope_full": 0.0012,
                "dynamic": {
                    "222": {"slope_full": 0.0012, "final_trend": 1},
                    "900": {"slope_full": 0.0008, "final_trend": 1},
                    "9000": {"slope_full": 0.0004, "final_trend": 1},
                },
            }
        }
    }
    enrich_cross_venue_trends(pt, trends_data, {}, {}, {}, {}, {})
    assert pt["XBTEUR"]["slope_3_7m"] == 0.0012
    assert pt["XBTEUR"]["price"] is None  # Must not leak USD price into EUR entry
    assert pt["BTCUSD"]["price"] == 82000.0  # Compatible USD-family quote updates price

    # 2. resolve_symbol_price resolves bare base key ('HYPE') for USD-family pairs ('HYPEUSDC') but not EUR pairs ('XBTEUR')
    assert resolve_symbol_price("HYPEUSDC", {"HYPE": {"price": 24.5}}) == 24.5
    assert resolve_symbol_price("XBTEUR", {"BTC": {"price": 82000.0}}) == 0.0
    assert resolve_symbol_price("BTC", {"BTCUSDC": {"price": 82000.0}}, explicit_quote="EUR") == 0.0

    # 3. harvest_tradable_positions_and_orders reuses resolve_assets (preserving T212 full ticker base)
    t212_inst = SimpleNamespace(
        symbol="NVDA_US_EQ",
        provider_name="t212",
        base=None,
        quote=None,
        params={},
        _provider=SimpleNamespace(
            get_current_price=lambda s: 120.0,
            free_balance=lambda a: 2.0 if a == "NVDA_US_EQ" else (500.0 if a == "USD" else 0.0),
        ),
        open_orders=lambda: [],
    )
    positions, _, _, _ = harvest_tradable_positions_and_orders(
        {"T212_NVDA": t212_inst},
        {},
        {},
        {},
    )
    assert len(positions) == 1
    assert positions[0]["base"] == "NVDA_US_EQ"
    assert positions[0]["quote"] == "USD"
    assert positions[0]["free_base"] == 2.0

    # 4. harvest_recent_orders_and_enrich_positions matches bare Hyperliquid fills ('HYPE') for 'HYPEUSDC' position
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "cache_trade_hyperliquid.json").write_text(
        '{"items": {"HYPE": [{"oid": 11, "side": "B", "px": "22.0", "sz": "5.0", "time": 1700000000000}]}}',
        encoding="utf-8",
    )
    hl_pos = [
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "base": "HYPE",
            "quote": "USDC",
            "price": 0.0,
            "free_base": 5.0,
            "free_quote": 100.0,
        }
    ]
    harvest_recent_orders_and_enrich_positions(
        str(cache_dir),
        {},
        hl_pos,
        {"HYPE": {"price": 24.5}},
        {},
        {},
        {},
    )
    assert hl_pos[0]["price"] == 24.5
    assert hl_pos[0]["active_avg_buy_px"] == 22.0
    assert hl_pos[0]["effective_max_sell_usd"] == 122.5


def test_iteration40_monolithic_cache24_isolation_and_bare_base_series_micro_pretrade(tmp_path):

    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(exist_ok=True)
    # Monolithic legacy cache_24_price.json containing only BTCUSDC must not leak into SOLUSDC or XBTEUR
    (cache_dir / "cache_24_price.json").write_text(
        json.dumps({"items": {"BTCUSDC": [[1700000000000, 82000.0], [1700003600000, 82500.0]]}}),
        encoding="utf-8",
    )
    sol_24h, _ = load_symbol_price_series(str(cache_dir), "SOLUSDC", include_7d=False)
    assert sol_24h == []
    eur_24h, _ = load_symbol_price_series(str(cache_dir), "XBTEUR", include_7d=False)
    assert eur_24h == []

    # Bare-base Hyperliquid files ('cache_24_price_HYPE.json', 'orderbook_depth_HYPE.json', 'cache_short_trend.json', 'cache_trade_hyperliquid.json')
    # resolve cleanly for 'HYPEUSDC' while keeping EUR pairs isolated
    (cache_dir / "cache_24_price_HYPE.json").write_text(
        json.dumps({"items": {"HYPE": [[1700000000000, 24.0, 100.0], [1700003600000, 25.2, 150.0]]}}),
        encoding="utf-8",
    )
    (cache_dir / "orderbook_depth_HYPE.json").write_text(
        json.dumps({
            "symbol": "HYPE",
            "mid_price": 25.2,
            "best_bid": 25.19,
            "best_ask": 25.21,
            "imbalance_ratio": 0.62,
            "bid_depth_usd": 150000.0,
            "ask_depth_usd": 90000.0,
        }),
        encoding="utf-8",
    )
    (cache_dir / "cache_short_trend.json").write_text(
        json.dumps({
            "items": {
                "HYPE": {
                    "current_price": 25.2,
                    "final_trend": 1,
                    "slope_full": 0.0025,
                    "dynamic": {
                        "222": {"slope_full": 0.0025, "final_trend": 1},
                        "900": {"slope_full": 0.0018, "final_trend": 1},
                        "9000": {"slope_full": 0.0009, "final_trend": 1},
                    },
                }
            }
        }),
        encoding="utf-8",
    )
    (cache_dir / "cache_trade_hyperliquid.json").write_text(
        json.dumps({
            "items": {
                "HYPE": [
                    {"oid": 77, "side": "B", "px": "23.5", "sz": "10.0", "time": 1700001000000}
                ]
            }
        }),
        encoding="utf-8",
    )

    hype_24h, _ = load_symbol_price_series(str(cache_dir), "HYPEUSDC", include_7d=False)
    assert len(hype_24h) == 2
    assert hype_24h[-1][1] == 25.2

    m_hype = load_symbol_microstructure(str(cache_dir), "HYPEUSDC")
    assert m_hype is not None
    assert m_hype["ob_mid_price"] == 25.2
    assert m_hype["ob_imbalance"] == 0.62

    telem = collect_pretrade_telemetry("HYPEUSDC", cachedb_dir=str(cache_dir))
    assert "Dynamic Multi-Window Slopes" in telem
    assert "+0.00250" in telem["Dynamic Multi-Window Slopes"]
    assert "Recent Venue Fills" in telem
    assert "23.5" in telem["Recent Venue Fills"]


def test_intraday_6h_bottom_structure_and_smt_divergence_formatting():

    t0 = 1_793_300_000_000
    hr = 3_600_000
    # Simulate a 2-wave overnight crash:
    # - BTC: drops from 80,500 (-5h) to 76,740 (-2h), then sweeps 76,387 (-25m) and reclaims 77,208 (now)
    btc_series = [
        [t0 - 5 * hr, 80500.0],
        [t0 - 3 * hr, 78900.0],
        [t0 - 2 * hr, 76739.78],
        [t0 - 90 * 60000, 77400.0],
        [t0 - 25 * 60000, 76387.17],
        [t0, 77208.86],
    ]
    # - TAO: drops from 250.0 (-5h) to 220.0 (-2h), then holds a higher low at 226.1 (-25m) and bounces to 231.8 (now)
    tao_series = [
        [t0 - 5 * hr, 250.0],
        [t0 - 3 * hr, 238.0],
        [t0 - 2 * hr, 220.0],
        [t0 - 90 * 60000, 229.0],
        [t0 - 25 * 60000, 226.1],
        [t0, 231.8],
    ]

    btc_m = compute_24h_price_metrics(btc_series)
    tao_m = compute_24h_price_metrics(tao_series)

    assert btc_m["bottom_structure_6h"] == "LIQUIDITY_SWEEP_RECLAIM"
    assert btc_m["prior_6h_low_px"] == 76739.78
    assert btc_m["recent_1h_low_px"] == 76387.17
    assert btc_m["reclaim_above_prior_low_pct"] == 0.61

    assert tao_m["bottom_structure_6h"] == "HIGHER_LOW_DOUBLE_BOTTOM"
    assert tao_m["prior_6h_low_px"] == 220.0
    assert tao_m["recent_1h_low_px"] == 226.1
    assert tao_m["higher_low_vs_prior_pct"] == 2.77

    lines = _format_market_prices_section({
        "BTCUSDC": {"price": 77208.86, **btc_m},
        "TAOUSDC": {"price": 231.8, **tao_m},
    })
    joined = "\n".join(lines)
    assert "bottom_6h(prior_low=76739.78, 1h_low=76387.17, reclaim=+0.61%)" in joined
    assert "bottom_6h(prior_low=220.0, 1h_low=226.1, higher_low_pct=+2.77%)" in joined


def test_all_ai_agent_modules_propagate_6h_bottom_smt_and_contrarian_rules(tmp_path):

    t0 = 1_793_300_000_000
    hr = 3_600_000
    save_json_state(
        str(tmp_path / "cache_24_price_BTCUSDC.json"),
        {
            "items": {
                "BTCUSDC": [
                    [t0 - 5 * hr, 80500.0],
                    [t0 - 3 * hr, 78900.0],
                    [t0 - 2 * hr, 76739.78],
                    [t0 - 90 * 60000, 77400.0],
                    [t0 - 25 * 60000, 76387.17],
                    [t0, 77208.86],
                ]
            }
        },
    )
    save_json_state(
        str(tmp_path / "cache_24_price_TAOUSDC.json"),
        {
            "items": {
                "TAOUSDC": [
                    [t0 - 5 * hr, 250.0],
                    [t0 - 3 * hr, 238.0],
                    [t0 - 2 * hr, 220.0],
                    [t0 - 90 * 60000, 229.0],
                    [t0 - 25 * 60000, 226.1],
                    [t0, 231.8],
                ]
            }
        },
    )

    telem = collect_pretrade_telemetry("TAOUSDC", cachedb_dir=str(tmp_path))
    assert "6h Intraday Bottom Structure" in telem
    assert "prior_6h_low=$220.0, 1h_low=$226.1, higher_low_pct=+2.77%" in telem["6h Intraday Bottom Structure"]

    # 1. HighStakeGuard (BUY & SELL)
    hs_buy_client = DummyLlmClient({"decision": "APPROVED", "suggested_scale": 1.0, "reason": "Verified 6h double bottom"})
    hs_guard = HighStakeGuard(
        llm_client=hs_buy_client,
        min_notional_eur=100.0,
        cache_ttl_sec=0.0,
    )
    hs_guard.check("TAOUSDC", "BUY", 2.0, 231.8, telemetry=telem, notional_eur=463.6)
    assert "prior_6h_low=$220.0, 1h_low=$226.1, higher_low_pct=+2.77%" in hs_buy_client.last_prompt
    assert "CONTRARIAN BOTTOM ACCUMULATION" in hs_buy_client.last_prompt

    hs_sell_client = DummyLlmClient({"decision": "REJECTED", "suggested_scale": 0.0, "reason": "Do not sell into 6h double bottom"})
    hs_sell_guard = HighStakeGuard(
        llm_client=hs_sell_client,
        min_notional_eur=100.0,
        cache_ttl_sec=0.0,
    )
    hs_sell_guard.check("TAOUSDC", "SELL", 2.0, 231.8, telemetry=telem, notional_eur=463.6)
    assert "CAPITULATION & SQUEEZE PROTECTION (6H DOUBLE-BOTTOM & RECLAIM DEFENSE)" in hs_sell_client.last_prompt

    # 2. PostStopReentryGuard
    ps_client = DummyLlmClient({"decision": "APPROVED", "suggested_scale": 1.0, "reason": "Confirmed 6h higher low"})
    ps_guard = PostStopReentryGuard(
        llm_client=ps_client,
        notify_enabled=False,
        cache_ttl_sec=0.0,
    )
    ps_guard.check(
        "TAOUSDC",
        current_price=231.8,
        last_sell_price=230.0,
        trough=226.1,
        bounce_pct=0.025,
        qty=2.0,
        telemetry=telem,
        notional_eur=463.6,
    )
    assert "GENUINE ACCUMULATION & 6H BOTTOM STRUCTURE CONFIRMATION" in ps_client.last_prompt
    assert "prior_6h_low=$220.0, 1h_low=$226.1, higher_low_pct=+2.77%" in ps_client.last_prompt

    # 3. SentimentAdvisor
    sent_client = DummyLlmClient(
        {
            "market_bias": "NEUTRAL",
            "risk_level": "MODERATE",
            "confidence": 0.82,
            "summary": "Intraday liquidity sweep reclaim underway.",
            "key_risks": ["Residual volatility"],
            "recommended_action": "ACCUMULATE",
        }
    )
    advisor = SentimentAdvisor(
        llm_client=sent_client,
        cache_file=str(tmp_path / "sentiment_eval.json"),
    )
    advisor.review(
        fear_greed={"value": 25, "classification": "Extreme Fear", "trend_7d_change": -10},
        breadth={
            "advance_ratio": 0.146,
            "median_change_pct": -3.59,
            "regime": "BEARISH_BREADTH",
        },
        whale_telemetry={"BTCUSDC": {"divergence_regime": "accumulation", "taker_buy_sell_ratio": 1.14}},
        force_refresh=True,
        now_ts=t0 / 1000.0,
    )
    assert "BTC Intraday Structure:" in sent_client.last_prompt
    assert "bottom_6h(prior_6h_low=$76739.78, 1h_low=$76387.17)" in sent_client.last_prompt
    assert "'divergence_regime': 'accumulation'" not in sent_client.last_prompt
    assert "LAGGING 24H BREADTH VS INTRADAY BOTTOM ACCUMULATION" in sent_client.last_prompt

    # 4. GeopoliticalThreatAnalyzer
    geo_client = DummyLlmClient(
        {
            "threat_level": "ELEVATED",
            "risk_score": 0.55,
            "summary": "Ongoing priced-in headlines.",
            "recommended_brake": "DOWNSCALE_50",
        }
    )
    geo = GeopoliticalThreatAnalyzer(
        llm_client=geo_client,
        state_file=str(tmp_path / "geopolitical_threat_eval.json"),
    )
    geo.assess(
        {
            "headlines": [
                {
                    "title": "Ongoing diplomatic statements on regional sanctions and conflict",
                    "source": "Reuters",
                    "published_ts": t0 / 1000.0,
                    "matched_keywords": ["sanctions", "conflict"],
                    "is_high_severity": True,
                }
            ],
            "high_severity_count": 1,
            "has_critical_shock_keywords": False,
            "ts": t0 / 1000.0,
        },
        force_refresh=True,
        now_ts=t0 / 1000.0,
    )
    assert "CRITICAL CALIBRATION — FRESH UNPRICED SHOCK VS ONGOING / PRICED-IN HEADLINES" in geo_client.last_prompt


def test_per_topic_neon_high_vs_medium_vs_low_routing_and_120s_timeouts():
    from botcore import load_dotenv
    load_dotenv()
    cfg_high = os.environ["LLM_HIGH_STAKE_MODEL"].strip()
    cfg_med = os.environ["LLM_DEFAULT_MODEL"].strip()
    cfg_low = os.environ["LLM_LOW_STAKE_MODEL"].strip()
    cfg_compact = os.environ["LLM_COMPACT_MODEL"].strip()
    cfg_repair = os.environ.get("LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR", "").strip()
    cfg_fbs = [m.strip() for m in os.environ["LLM_FALLBACK_MODELS"].split(",") if m.strip()]

    # 1. Nightly auto_technical_repair uses explicit override when set, otherwise LLM_HIGH_STAKE_MODEL (agy fallback), with 30m long-running timeout
    repair_spec = topic_spec("auto_technical_repair")
    assert repair_spec.preferred_model == (cfg_repair or cfg_high)
    assert repair_spec.default_timeout_sec == 1800.0
    assert repair_spec.long_running is True

    # macro_sentiment is non-latency-critical (30m long-running); guard_high_stake is inline pre-trade (240s)
    assert topic_spec("macro_sentiment").preferred_model == cfg_high
    assert topic_spec("macro_sentiment").default_timeout_sec == 1800.0
    assert topic_spec("macro_sentiment").long_running is True
    assert topic_spec("guard_high_stake").preferred_model == cfg_high
    assert topic_spec("guard_high_stake").default_timeout_sec == 240.0
    assert topic_spec("guard_high_stake").long_running is False

    # 2. Crypto/share executors (dynamic medium base -> high on strong signals, 30m on xhigh) and post-stop guard use LLM_DEFAULT_MODEL
    for med_120_topic in ("auto_cryptotrade_executor", "auto_sharetrade_executor", "guard_post_stop"):
        spec = topic_spec(med_120_topic)
        assert spec.preferred_model == cfg_med
        assert spec.default_timeout_sec == 240.0

    # 3. RSS news triage (macro_geopolitical) uses LLM_LOW_STAKE_MODEL and 30m background long-running timeout
    geo_spec = topic_spec("macro_geopolitical")
    assert geo_spec.preferred_model == cfg_low
    assert geo_spec.default_timeout_sec == 1800.0
    assert geo_spec.long_running is True

    # 4. Weak -low and Flash models are permanently excluded from LLM_FALLBACK_MODELS; the chain leads
    #    with the configured medium and is deduplicated. Family-agnostic: the self-heal rotates the model
    #    family and the agy catalog may retire cross-family slugs, so derive expectations from config.
    assert cfg_fbs and cfg_fbs[0] == cfg_med
    assert all(not m.endswith("-low") and "flash" not in m for m in cfg_fbs)
    assert len(cfg_fbs) == len(set(cfg_fbs))

    # 5. LlmClient fallback chain deduplicates primary model, excludes weak models, and preserves /compact on LLM_COMPACT_MODEL
    observed = {}

    def _runner(prompt, model, timeout):
        observed["model"] = model
        observed["timeout"] = timeout
        return '{"ok": true}'

    client = LlmClient(custom_runner=_runner, project_id="autonommptrade")
    primary_base = cfg_med.rsplit("-", 1)[0]
    xhigh_chain = client.get_model_candidates(f"{primary_base}-xhigh")
    # Family ladder (xhigh -> high -> medium) followed by the configured fallback chain, deduplicated.
    expected_xhigh = [f"{primary_base}-xhigh", f"{primary_base}-high", f"{primary_base}-medium"]
    for fb_m in cfg_fbs:
        if fb_m not in expected_xhigh:
            expected_xhigh.append(fb_m)
    assert xhigh_chain == expected_xhigh
    assert "gpt-oss-120b-medium" not in xhigh_chain

    high_chain = client.get_model_candidates(cfg_high)
    assert high_chain == [cfg_high, *cfg_fbs]
    assert "gpt-oss-120b-medium" not in high_chain

    med_chain = client.get_model_candidates(cfg_med)
    assert med_chain == [cfg_med, *[fb for fb in cfg_fbs if fb != cfg_med]]

    low_chain = client.get_model_candidates(cfg_low)
    assert low_chain == [cfg_low, *cfg_fbs]

    compact_chain = client.get_compact_model_candidates(med_chain, 0)
    assert compact_chain[0] == cfg_compact
    assert compact_chain[1:] == med_chain

    client.query_json("test guard", topic_key="guard_high_stake", timeout_sec=120.0)
    assert observed["model"] == cfg_high
    assert observed["timeout"] == 120.0
    assert client.last_model_used == cfg_high

    client.query_json("test repair", topic_key="auto_technical_repair", timeout_sec=240.0)
    assert observed["model"] == (cfg_repair or cfg_high)
    assert observed["timeout"] == 240.0
    assert client.last_model_used == (cfg_repair or cfg_high)

    client.query_json("test geo", topic_key="macro_geopolitical", timeout_sec=120.0)
    assert observed["model"] == cfg_low
    assert observed["timeout"] == 120.0

    client.query_json("test exec", topic_key="auto_cryptotrade_executor", timeout_sec=90.0)
    assert observed["model"] == cfg_med
    assert observed["timeout"] == 90.0

    assert HighStakeGuard(llm_client=client).timeout_sec == 240.0
    assert PostStopReentryGuard(llm_client=client, notify_enabled=False).timeout_sec == 240.0


def test_config_only_llm_model_migration_and_catalog_audit_auto_update(tmp_path, monkeypatch):
    """Verify future model switches require only config.env edits, new families stay notify-only, and retired models auto-repair."""
    import subprocess
    from orchestratorOS.lib.technical_repair_ssot import (
        audit_llm_model_catalog_and_binaries,
        build_llm_config_env_remediation,
        build_sensor_health_summary,
        compute_recommended_llm_config_updates,
        format_supervisor_ntfy_notification,
        parse_agy_models_output,
        persist_llm_model_catalog_state,
    )
    from orchestratorOS.supervisor.prompt_sections import _format_sre_and_fleet_section

    # 1. Switching to a brand-new Gemini + Claude generation purely via env vars (0 Python edits); Flash excluded from /compact
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR", raising=False)
    monkeypatch.delenv("LLM_TOPIC_FALLBACK_MODELS_AUTO_TECHNICAL_REPAIR", raising=False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "gemini-5-aurora-medium")
    monkeypatch.setenv("LLM_HIGH_STAKE_MODEL", "gemini-5-aurora-xhigh")
    monkeypatch.setenv("LLM_LOW_STAKE_MODEL", "gemini-5-aurora-low")
    monkeypatch.setenv("LLM_COMPACT_MODEL", "gemini-5-aurora-low")
    monkeypatch.setenv(
        "LLM_FALLBACK_MODELS",
        "gemini-5-aurora-medium,claude-sonnet-6-medium",
    )
    monkeypatch.setenv("LLM_TOPIC_MODEL_GUARD_POST_STOP", "gemini-5-aurora-high")

    assert topic_spec("auto_technical_repair").preferred_model == "gemini-5-aurora-xhigh"
    assert topic_spec("auto_cryptotrade_executor").preferred_model == "gemini-5-aurora-medium"
    assert topic_spec("auto_sharetrade_executor").preferred_model == "gemini-5-aurora-medium"
    assert topic_spec("macro_sentiment").preferred_model == "gemini-5-aurora-xhigh"
    assert topic_spec("macro_geopolitical").preferred_model == "gemini-5-aurora-low"
    assert topic_spec("guard_post_stop").preferred_model == "gemini-5-aurora-high"

    dyn_client = LlmClient(project_id="autonommptrade")
    assert dyn_client.model == "gemini-5-aurora-medium"
    xhigh_cands = dyn_client.get_model_candidates("gemini-5-aurora-xhigh")
    assert xhigh_cands == [
        "gemini-5-aurora-xhigh",
        "gemini-5-aurora-high",
        "gemini-5-aurora-medium",
        "claude-sonnet-6-medium",
    ]
    med_cands = dyn_client.get_model_candidates("gemini-5-aurora-medium")
    assert dyn_client.get_compact_model_candidates(med_cands, 0) == [
        "gemini-5-aurora-low",
        "gemini-5-aurora-medium",
        "claude-sonnet-6-medium",
    ]
    paid_pool, flash_pool, claude_pool = LlmClient._resolve_model_pools()
    assert "gemini-5-aurora-xhigh" in paid_pool and "gemini-5-aurora-low" in paid_pool
    assert flash_pool == ()
    assert "claude-sonnet-6-medium" in claude_pool

    # 2. Spinner-prefixed `agy models` parser
    raw_models_out = (
        "\rFetching available models...\rgemini-5-aurora-xhigh   Gemini 5 Aurora (XHigh)\n"
        "gemini-5-aurora-high    Gemini 5 Aurora (High)\n"
        "gemini-5-aurora-medium  Gemini 5 Aurora (Medium)\n"
        "gemini-5-aurora-low     Gemini 5 Aurora (Low)\n"
        "gemini-pro-orchestrator-aurora Orchestrator (Aurora)\n"
        "claude-sonnet-6-medium  Claude Sonnet 6 (Medium)\n"
        "claude-sonnet-6-low     Claude Sonnet 6 (Low)\n"
        "gemini-4.2-flash-medium Gemini 4.2 Flash (Medium)\n"
        "gemini-4.2-flash-low    Gemini 4.2 Flash (Low)\n"
        "gpt-oss-120b-medium     GPT-OSS 120B (Medium)\n"
    )
    parsed = parse_agy_models_output(raw_models_out)
    assert parsed[0] == "gemini-5-aurora-xhigh"
    assert len(parsed) == 10

    # 3. Periodic catalog & binary audit: baseline silent -> new family stays notify-only while configured family is valid
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    cfg_file = ws_dir / "config.env"
    cfg_file.write_text(
        "LLM_DEFAULT_MODEL=gemini-5-aurora-medium # medium tier\n"
        "LLM_HIGH_STAKE_MODEL=gemini-5-aurora-high # high tier\n"
        "LLM_LOW_STAKE_MODEL=gemini-5-aurora-low # low tier\n"
        "LLM_COMPACT_MODEL=gemini-4.2-flash-low  # compact\n"
        "LLM_FALLBACK_MODELS=gemini-5-aurora-medium,claude-sonnet-6-medium # fallbacks\n"
        "LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR=gemini-5-aurora-xhigh # repair xhigh\n",
        encoding="utf-8",
    )
    cat_path = str(tmp_path / "llm_model_catalog.json")
    catalog_state = {"stdout": raw_models_out}

    def _fake_runner(cmd, **kwargs):
        if "models" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=catalog_state["stdout"], stderr="")
        if "rclone" in str(cmd[0]):
            return subprocess.CompletedProcess(cmd, 0, stdout="rclone v1.74.3\n- os/version: ubuntu", stderr="")
        if "piactl" in str(cmd[0]):
            return subprocess.CompletedProcess(cmd, 0, stdout="3.7.2+08420\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="1.5.12\n", stderr="")

    res1 = audit_llm_model_catalog_and_binaries(str(ws_dir), catalog_path=cat_path, runner=_fake_runner, force_refresh=True)
    assert res1["agy_models_ok"] is True
    assert res1["baseline_initialized"] is True
    assert res1["new_families"] == []
    assert res1["recommended_config_updates"] == {}
    assert res1["missing_configured_models"] == []
    assert res1["binary_versions"] == {"agy": "1.5.12", "rclone": "rclone v1.74.3", "piactl": "3.7.2+08420"}

    # Non-eligible orchestrator/image/lite additions produce NO config.env update
    assert compute_recommended_llm_config_updates(
        [*parsed, "gemini-pro-orchestrator-v9", "gemini-6-image-high"],
        {"LLM_DEFAULT_MODEL": "gemini-5-aurora-medium"},
        new_family_names=["gemini-pro-orchestrator-v9", "gemini-6-image"],
    ) == {}

    # Bug 5A guard: New family arrives (e.g. weaker Hydrogen or slower Carbon) while configured Aurora is STILL valid ->
    # notify-only advisory (new_families populated), ZERO silent auto-rewrite of config.env!
    catalog_state["stdout"] = (
        "gemini-4-hydrogen-high    Gemini 4 Hydrogen (High)\n"
        "gemini-4-hydrogen-medium  Gemini 4 Hydrogen (Medium)\n"
        "gemini-4-hydrogen-low     Gemini 4 Hydrogen (Low)\n"
        "gemini-6-xenon-xhigh      Gemini 6 Xenon (XHigh)\n"
        "gemini-6-xenon-high       Gemini 6 Xenon (High)\n"
        "gemini-6-xenon-medium     Gemini 6 Xenon (Medium)\n"
        "gemini-6-xenon-low        Gemini 6 Xenon (Low)\n"
    ) + raw_models_out
    res_advisory = audit_llm_model_catalog_and_binaries(str(ws_dir), catalog_path=cat_path, runner=_fake_runner, force_refresh=True)
    assert res_advisory["baseline_initialized"] is False
    assert "gemini-6-xenon (low/medium/high/xhigh)" in res_advisory["new_families"]
    assert res_advisory["missing_configured_models"] == []
    assert res_advisory["recommended_config_updates"] == {}

    # Configured Aurora family is actually retired/removed -> auto-update migrates cleanly, preserves xhigh override,
    # and NEVER re-injects weak -low or Flash models into LLM_FALLBACK_MODELS!
    catalog_state["stdout"] = (
        "gemini-6-xenon-xhigh      Gemini 6 Xenon (XHigh)\n"
        "gemini-6-xenon-high       Gemini 6 Xenon (High)\n"
        "gemini-6-xenon-medium     Gemini 6 Xenon (Medium)\n"
        "gemini-6-xenon-low        Gemini 6 Xenon (Low)\n"
        "claude-sonnet-6-medium    Claude Sonnet 6 (Medium)\n"
        "claude-sonnet-6-low       Claude Sonnet 6 (Low)\n"
        "gemini-4.2-flash-medium   Gemini 4.2 Flash (Medium)\n"
        "gemini-4.2-flash-low      Gemini 4.2 Flash (Low)\n"
    )
    res2 = audit_llm_model_catalog_and_binaries(str(ws_dir), catalog_path=cat_path, runner=_fake_runner, force_refresh=True)
    assert "gemini-5-aurora-medium" in res2["missing_configured_models"]
    assert res2["recommended_config_updates"] == {
        "LLM_DEFAULT_MODEL": "gemini-6-xenon-medium",
        "LLM_HIGH_STAKE_MODEL": "gemini-6-xenon-high",
        "LLM_LOW_STAKE_MODEL": "gemini-6-xenon-low",
        "LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR": "gemini-6-xenon-xhigh",
        "LLM_FALLBACK_MODELS": "gemini-6-xenon-medium,claude-sonnet-6-medium",
    }

    # build_llm_config_env_remediation builds an exact, comment-preserving config.env patch
    patch_obj = build_llm_config_env_remediation(str(ws_dir), res2["recommended_config_updates"])
    assert patch_obj is not None and patch_obj["has_fix"] is True and patch_obj["target_file"] == "config.env"
    orig_txt = cfg_file.read_text(encoding="utf-8")
    assert orig_txt.count(patch_obj["search_block"]) == 1
    patched_txt = orig_txt.replace(patch_obj["search_block"], patch_obj["replace_block"], 1)
    assert "LLM_DEFAULT_MODEL=gemini-6-xenon-medium # medium tier" in patched_txt
    assert "LLM_HIGH_STAKE_MODEL=gemini-6-xenon-high # high tier" in patched_txt
    assert "LLM_LOW_STAKE_MODEL=gemini-6-xenon-low # low tier" in patched_txt
    assert "LLM_COMPACT_MODEL=gemini-4.2-flash-low  # compact" in patched_txt
    assert "LLM_FALLBACK_MODELS=gemini-6-xenon-medium,claude-sonnet-6-medium # fallbacks" in patched_txt
    assert "LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR=gemini-6-xenon-xhigh # repair xhigh" in patched_txt

    # End-to-end auto_technical_repair run_cycle automatically applies patch to config.env and persists new catalog baseline
    (ws_dir / "order_guard.conf").write_text("supervisor_mode=enforce\nsupervisor_notify_enabled=false\n", encoding="utf-8")
    applied_patches = []

    def _fake_apply_patch(target_file, search_block, replace_block, rationale):
        applied_patches.append((target_file, rationale))
        p = ws_dir / target_file
        p.write_text(p.read_text(encoding="utf-8").replace(search_block, replace_block, 1), encoding="utf-8")
        return True

    sup = AutonomousAIReconciler(
        workspace_dir=str(ws_dir),
        cache_dir=str(tmp_path / "cache"),
        mode="enforce",
        notify_enabled=False,
        gemini_auditor=LlmClient(custom_runner=lambda *_: '{"summary":"ok","diagnosed_issues":[],"venue_actions":[],"code_remediation":{"has_fix":false}}'),
    )
    sensors_live = TelemetrySensorSnapshot(
        system_and_vpn={"llm_catalog_audit": res2, "config_audit": {"checked_files": ["config.env"], "issues": []}},
    )
    monkeypatch.setattr(sup, "harvest_sensors_telemetry", lambda **_kw: sensors_live)
    monkeypatch.setattr(sup, "harvest_log_anomalies", lambda *_a, **_kw: LogEventSummary())
    monkeypatch.setattr(sup, "_apply_code_patch_safely", _fake_apply_patch)

    rep = sup.run_cycle(topic_key="auto_technical_repair")
    assert rep.actions_executed is True
    assert rep.tests_passed is True
    assert rep.model_used == "gemini-5-aurora-xhigh"
    assert len(applied_patches) == 1 and applied_patches[0][0] == "config.env"
    assert "LLM_DEFAULT_MODEL=gemini-6-xenon-medium" in cfg_file.read_text(encoding="utf-8")

    # After successful auto-update, catalog baseline was persisted so next run is a clean no-op
    res3 = audit_llm_model_catalog_and_binaries(str(ws_dir), catalog_path=cat_path, runner=_fake_runner, force_refresh=True)
    assert res3["new_families"] == []
    assert res3["recommended_config_updates"] == {}

    # Configured model disappears -> flagged as missing_configured_models and rendered in SRE Section 2C
    catalog_state["stdout"] = "claude-sonnet-6-low Claude Sonnet 6 (Low)\n"
    res4 = audit_llm_model_catalog_and_binaries(str(ws_dir), catalog_path=cat_path, runner=_fake_runner, force_refresh=True)
    assert "gemini-6-xenon-medium" in res4["missing_configured_models"]
    sensors_stub = SimpleNamespace(
        fear_greed=None, market_breadth=None, sentiment_advisor=None, geopolitical_threat=None, macro_benchmarks=None,
        prices_and_trends={}, microstructure={}, active_heartbeats={}, state_files={}, fleet_processes=[],
        system_and_vpn={"llm_catalog_audit": res4, "config_audit": {"checked_files": ["config.env"], "issues": []}},
    )
    sre_lines = _format_sre_and_fleet_section(sensors_stub, LogEventSummary(), 24.0)
    assert any("MISSING_CONFIGURED_MODELS" in ln and "gemini-6-xenon-medium" in ln for ln in sre_lines)

    # Notification helper renders new model families cleanly on ntfy-server
    sh_new = build_sensor_health_summary(SimpleNamespace(**{**sensors_stub.__dict__, "system_and_vpn": {"llm_catalog_audit": res_advisory}}))
    _, body, priority, target_topic, is_err = format_supervisor_ntfy_notification(
        SupervisorAuditReport(ts=time.time(), mode="shadow", summary="System healthy.", sensor_health=sh_new),
        "auto_technical_repair", "ntfy-error", "ntfy-server", "ntfy-server",
    )
    assert is_err is False and target_topic == "ntfy-server" and priority == "default"
    assert "gemini-6-xenon (low/medium/high/xhigh)" in body

    # The line of the daily lot audit rides the same notification word for word; no audit, no line
    lot_line = "OK, no sale closed another owner's lot under the margin (books read: 7)"
    sh_lot = build_sensor_health_summary(SimpleNamespace(**{**sensors_stub.__dict__, "system_and_vpn": {"lot_audit": lot_line}}))
    _, body_lot, *_rest = format_supervisor_ntfy_notification(
        SupervisorAuditReport(ts=time.time(), mode="shadow", summary="System healthy.", sensor_health=sh_lot),
        "auto_technical_repair", "ntfy-error", "ntfy-server", "ntfy-server",
    )
    assert body_lot.endswith(f"Lot audit: {lot_line}") and "lot_audit" not in sh_new and "Lot audit" not in body


def test_package_a_model_used_shadow_downgrade_rest_tokens_and_paid_vs_flash_quota_isolation(tmp_path, monkeypatch):
    """Verify Package A: model_used attribution, enforce->shadow downgrade on degraded models, REST 4096 cap, and Paid vs Flash pool isolation."""
    from intelligence.sentiment.llm_quota_router import is_degraded_trading_model
    from orchestratorOS.lib.technical_repair_ssot import submit_supervisor_trading_decisions

    # 1. Degraded trading model classifier
    assert is_degraded_trading_model("gemini-4-neon-medium") is False
    assert is_degraded_trading_model("gemini-4-neon-high") is False
    assert is_degraded_trading_model("claude-sonnet-5-5-medium") is False
    assert is_degraded_trading_model("gemini-4-neon-low") is True
    assert is_degraded_trading_model("claude-sonnet-5-5-low") is True
    assert is_degraded_trading_model("gemini-3.8-flash-medium") is True
    assert is_degraded_trading_model("gemini-3.8-flash-low") is True
    assert is_degraded_trading_model("gemini-2.5-flash") is True
    assert is_degraded_trading_model("") is False

    # 2. Degraded fallback model auto-downgrades enforce -> shadow and preserves model_used attribution
    submitted = []

    class _StubGateway:
        def submit(self, dec, *, source, max_mode):
            submitted.append((dict(dec), source, max_mode))
            return {"status": "OBSERVED_SHADOW" if max_mode == "shadow" else "EXECUTED", "model_used": dec.get("model_used")}

    plan = {
        "summary": "Buy setup",
        "market_trading_decisions": [
            {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.92, "suggested_notional_usd": 500.0}
        ],
    }
    spec_crypto = topic_spec("auto_cryptotrade_executor")

    _, _, intents_deg, _, exec_deg = submit_supervisor_trading_decisions(
        plan, spec_crypto, topic_key="auto_cryptotrade_executor", mode="enforce",
        now_ts=time.time(), intent_gateway=_StubGateway(), is_rth_open_fn=lambda _ts: True,
        model_used="gemini-3.8-flash-low",
    )
    assert exec_deg is False
    assert submitted[-1][2] == "shadow"
    assert submitted[-1][0]["model_used"] == "gemini-3.8-flash-low"
    assert intents_deg[0]["model_used"] == "gemini-3.8-flash-low"

    _, _, intents_ok, _, exec_ok = submit_supervisor_trading_decisions(
        plan, spec_crypto, topic_key="auto_cryptotrade_executor", mode="enforce",
        now_ts=time.time(), intent_gateway=_StubGateway(), is_rth_open_fn=lambda _ts: True,
        model_used="gemini-4-neon-medium",
    )
    assert exec_ok is True
    assert submitted[-1][2] == "enforce"
    assert submitted[-1][0]["model_used"] == "gemini-4-neon-medium"
    assert intents_ok[0]["model_used"] == "gemini-4-neon-medium"

    # 3. REST fallback uses maxOutputTokens=4096 and records last_model_used
    rest_bodies = []

    def _fake_fetch_post(url, body, timeout=15.0):
        rest_bodies.append((url, body))
        return {"candidates": [{"content": {"parts": [{"text": '{"decision":"HOLD"}'}]}}]}

    monkeypatch.setattr("intelligence.sentiment.llm_client.fetch_json_post", _fake_fetch_post)
    rest_client = LlmClient(api_key="test-key", cli_path="/nonexistent/agy-bot")
    rest_client._allow_unmocked_queries = True
    out = rest_client.query_json("Evaluate BTC")
    assert out == {"decision": "HOLD"}
    assert rest_bodies and rest_bodies[0][1]["generationConfig"]["maxOutputTokens"] == 4096
    assert rest_client.last_model_used == "gemini-2.5-pro"

    # 4. Bug 5B: Paid Neon vs Flash quota pool isolation (probe & runtime exhaustion).
    # The live config retired gemini-3.8-flash slugs (AI-SUPERVISOR self-heal 318cfbae); inject a
    # flash family explicitly so the pool-isolation mechanics stay covered regardless of config naming.
    monkeypatch.setenv("LLM_COMPACT_MODEL", "gemini-2.5-flash")
    q_dir = tmp_path / "quota_iso"
    q_dir.mkdir(parents=True, exist_ok=True)
    (q_dir / "antigravity-oauth-token").write_text(
        json.dumps({"token": {"access_token": "tok-iso", "expiry_timestamp": int((time.time() + 3600) * 1000)}}),
        encoding="utf-8",
    )
    q_state = q_dir / "llm_quota_status.json"
    monkeypatch.setattr(LlmClient, "_get_quota_state_path", staticmethod(lambda: str(q_state)))
    monkeypatch.setattr("intelligence.sentiment.llm_quota_router.resolve_bot_cli_base", lambda: str(q_dir))
    LlmClient._QUOTA_MEM_CACHE = {}

    # Derive the paid model family from live config (the self-heal rotates it); the probe expands the
    # family bucket into the configured per-tier keys, so the pool-isolation mechanics stay covered
    # regardless of which paid family is current.
    from botcore import load_key_value_conf
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _paid_fam = load_key_value_conf(_repo_root, root_dir=_repo_root).get("llm_default_model", "").rsplit("-", 1)[0]

    def _mock_iso_post(url, *args, **kwargs):
        if "loadCodeAssist" in url:
            return {"paidTier": {"id": "g1-ultra-tier", "availableCredits": []}}
        return {
            "buckets": [
                {"modelId": _paid_fam, "remainingFraction": 0.0},
                {"modelId": "gemini-2.5-flash-tiered", "remainingFraction": 1.0},
            ]
        }

    monkeypatch.setattr("intelligence.sentiment.llm_quota_router.fetch_json_post", _mock_iso_post)
    snap_iso = LlmClient.probe_live_model_quota(bot_cli_base=str(q_dir), force_refresh=True)
    assert snap_iso is not None
    # Paid family bucket is 0.0 (must NOT falsely inherit 1.0 from Flash!) while Flash stays 1.0
    assert snap_iso["buckets"][f"{_paid_fam}-medium"] == 0.0
    assert snap_iso["buckets"][f"{_paid_fam}-high"] == 0.0
    assert snap_iso["buckets"]["gemini-2.5-flash-low"] == 1.0

    # Runtime exhaustion on the paid family must NOT poison gemini-2.5-flash-low used for /compact
    LlmClient._record_model_quota_exhausted(f"{_paid_fam}-medium", ttl_sec=120.0)
    saved_iso = json.loads(q_state.read_text(encoding="utf-8"))
    assert saved_iso["buckets"][f"{_paid_fam}-high"] == 0.0
    assert saved_iso["runtime_exhausted"].get(f"{_paid_fam}-medium", 0.0) > time.time()
    assert "gemini-2.5-flash-low" not in saved_iso["runtime_exhausted"]
    assert saved_iso["buckets"]["gemini-2.5-flash-low"] == 1.0


def test_six_prompt_telemetry_and_news_lexicon_refinements(tmp_path):
    """Verify the 6 telemetry & news lexicon refinements:
    1. Sub-$1 coin (ARBUSDC) slopes, g_coeff, grad_fast/eps scientific notation when < 1e-4.
    2. cvd_15m regime correlated with chg_15m_pct and CVD sign (ask_absorbing vs spot_absorbing vs aggressive_buying vs aggressive_market_dumps).
    3. Section 3B ob_mid display and bid_wall/ask_wall dist anchored to ob_mid.
    4. Section 3C signed pnl_vs_cost=+/-X.XX%, plus dd_from_peak on peak_px.
    5. build_last_cycle_execution_status preserves active OPEN_RESTING limit orders from earlier cycles on other symbols.
    6. News severity keyword filter strips generic stopwords, publisher names, and substring stem false positives.
    """

    # 1. Sub-$1 coin slopes scientific formatting (< 1e-4) stays in pretrade helper, omitted from Section 3 prompt
    arb_slope_entry = {
        "price": 0.163,
        "trend": 0,
        "slope_90s": -8.04e-6,
        "slope_3_7m": 1.12e-5,
        "slope_15m": -1.50e-6,
        "slope_2_5h": 1.74e-7,
        "gradient_recent_fast": 4.20e-6,
        "epsilon": 3.50e-5,
        "growth_90s": -8.04e-6,
        "growth_3_7m": 1.12e-5,
        "growth_15m": -1.50e-6,
        "growth_2_5h": 1.74e-7,
        "kalman_velocity": 0.14083,
    }
    assert format_multi_window_slopes_core(arb_slope_entry, fallback_full=False) == (
        "90s=-8.04e-06, 3.7m=+1.12e-05, 15m=-1.50e-06, 2.5h=+1.74e-07"
    )
    lines_3a = _format_market_prices_section({"ARBUSDC": arb_slope_entry})
    joined_3a = "\n".join(lines_3a)
    assert "slopes(" not in joined_3a
    assert "g_coeff(" not in joined_3a

    # 2. cvd_15m regime correlation with chg_15m_pct and CVD sign
    m_pos_rally = {"cvd_15m_usd": 758_000.0, "ob_imbalance": 0.62}
    enrich_microstructure_cvd(m_pos_rally, {"price": 0.25, "chg_15m_pct": 0.18})
    assert m_pos_rally["cvd_regime"] == "aggressive_buying"

    m_pos_stalled = {"cvd_15m_usd": 360_500.0, "ob_imbalance": 0.58}
    enrich_microstructure_cvd(m_pos_stalled, {"price": 0.163, "chg_15m_pct": -0.05})
    assert m_pos_stalled["cvd_regime"] == "ask_absorbing"

    m_neg_rally = {"cvd_15m_usd": -3_870_000.0, "ob_imbalance": 0.48, "div_regime": "short_covering"}
    enrich_microstructure_cvd(m_neg_rally, {"price": 93.0, "chg_15m_pct": 0.74})
    assert m_neg_rally["cvd_regime"] == "spot_absorbing"

    m_neg_dump = {"cvd_15m_usd": -1_200_000.0, "ob_imbalance": 0.42}
    enrich_microstructure_cvd(m_neg_dump, {"price": 90.0, "chg_15m_pct": -0.65})
    assert m_neg_dump["cvd_regime"] == "aggressive_market_dumps"

    # 3. Section 3B ob_mid display and bid_wall/ask_wall dist anchored to ob_mid
    lines_3b = _format_microstructure_section(
        {
            "BTCUSDC": {
                "ob_imbalance": 0.55,
                "spread_bps": 0.0013,
                "best_bid": 77746.99,
                "best_ask": 77747.00,
                "ob_mid_price": 77746.995,
                "bid_wall_px": 77746.99,
                "bid_wall_usd": 120000.0,
                "ask_wall_px": 77900.0,
                "ask_wall_usd": 150000.0,
                "cvd_15m_usd": 758000.0,
                "cvd_15m_base": 9.75,
                "cvd_regime": "spot_absorbing",
            }
        },
        {"BTCUSDC": {"price": 77660.41, "chg_15m_pct": 0.15}},
    )
    joined_3b = "\n".join(lines_3b)
    assert "spread=0.0013bps (bid=77746.99/ask=77747.0), ob_mid=77746.995" in joined_3b
    assert "bid_wall=77746.99 ($120.0K, dist=+0.00%)" in joined_3b
    assert "cvd_15m=+$758.0K" in joined_3b
    assert "+9.75 BTC" not in joined_3b

    # 4. Section 3C signed pnl_vs_cost (+6.89% / -17.89%) + dd_from_peak on peak_px
    cyc_hl = parse_venue_cycle_state(
        {"qty": 0.90913, "cost_usd": 79.19, "avg_cost": 87.109854, "pos_peak": 95.0, "realized_pnl": 179.25},
        "HYPEUSDC",
        {"HYPEUSDC": {"price": 93.11}},
    )
    assert cyc_hl["pnl_vs_avg_pct"] == pytest.approx(6.89, abs=0.01)
    assert cyc_hl["dd_from_peak_pct"] == pytest.approx(-1.99, abs=0.01)
    line_hl = _format_venue_cycle_line("hyperliquid", "HYPEUSDC", cyc_hl)
    assert "pnl_vs_cost=+6.89%" in line_hl
    assert "peak_px=95.0 (dd_from_peak=-1.99%)" in line_hl

    line_krk = _format_venue_cycle_line(
        "kraken",
        "TAOUSD",
        {"qty": 1.5, "cost_usd": 500.0, "avg_cost_px": 333.33, "dd_pct": -17.89},
    )
    assert "pnl_vs_cost=-17.89%" in line_krk

    # 5. build_last_cycle_execution_status preserves resting open order on HYPEUSDC when a later cycle updates BTCUSDC
    intents_multi = [
        {
            "intent_id": "hl_hype_1",
            "timestamp": 1793300000.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 91.5,
            "reference_price": 92.0,
            "suggested_notional_usd": 50.0,
            "status": "EXECUTED",
            "execution_payload": {"status": "RESTING", "oid": "1001"},
        },
        {
            "intent_id": "hl_btc_1",
            "timestamp": 1793300010.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 76500.0,
            "reference_price": 77000.0,
            "suggested_notional_usd": 100.0,
            "status": "EXECUTED",
            "execution_payload": {"status": "RESTING", "oid": "1002"},
        },
        {
            "intent_id": "hl_btc_2",
            "timestamp": 1793300660.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 76800.0,
            "reference_price": 77100.0,
            "suggested_notional_usd": 100.0,
            "status": "EXECUTED",
            "execution_payload": {"status": "RESTING", "oid": "1003"},
        },
    ]
    open_ords = [
        {"venue": "hyperliquid", "symbol": "HYPEUSDC", "side": "BUY", "order_id": "1001", "price": 91.5},
        {"venue": "hyperliquid", "symbol": "BTCUSDC", "side": "BUY", "order_id": "1003", "price": 76800.0},
    ]
    st_carried = build_last_cycle_execution_status(
        intents_multi,
        "crypto",
        1793300700.0,
        extract_intent_notional,
        recent_orders={},
        open_orders=open_ords,
    )
    assert isinstance(st_carried, list)
    assert len(st_carried) == 2
    assert [x["symbol"] for x in st_carried] == ["HYPEUSDC", "BTCUSDC"]
    assert [x["order_id"] for x in st_carried] == ["1001", "1003"]
    assert all(x["status"] == "OPEN_RESTING" for x in st_carried)

    # 6. News severity keyword filter strips generic lifestyle stopwords & substring stem collisions
    assert list(filter_valid_severity_keywords(["more than", "was heartbroken", "leave everything", "financial times", "new york", "yahoo finance"])) == []
    assert list(filter_valid_severity_keywords(["more than", "sanctions"])) == ["sanctions"]

    collector = NewsFeedCollector(history_file=str(tmp_path / "news_hist.json"))
    coerced_lifestyle = collector._coerce_headline(
        {
            "title": "Gen Z is ditching bars for run clubs — and finding more than friends along the way",
            "source": "Yahoo",
            "is_high_severity": True,
            "matched_keywords": ["more than"],
            "first_seen_ts": 1793300000.0,
        }
    )
    assert coerced_lifestyle is not None
    assert coerced_lifestyle.is_high_severity is False
    assert list(coerced_lifestyle.matched_keywords) == []

    # Substring stem collision ('ban' in 'husband'/'abandoned') must not discover lifestyle bigrams
    discovered = discover_dynamic_terms_from_headlines(
        [
            "He was heartbroken: My husband's kids abandoned him when he was dying - Financial Times",
            "She was heartbroken after her husband abandoned the house - Yahoo Finance",
        ]
    )
    assert "was heartbroken" not in discovered
    assert "financial times" not in discovered
    assert "yahoo finance" not in discovered
    assert "more than" not in discovered

    # harvest_macro_and_news_sensors demotes cached false-alarm [HIGH-SEV] items
    (tmp_path / "news_feed_collect.json").write_text(
        json.dumps(
            [
                {
                    "title": "What killed Weil Gotshal? - Financial Times",
                    "source": "FT",
                    "is_high_severity": True,
                    "matched_keywords": ["financial times"],
                    "first_seen_ts": 1793300000.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    _, b_news = harvest_macro_and_news_sensors(str(tmp_path), 1793300060.0)
    assert len(b_news) == 1
    assert b_news[0]["is_high_severity"] is False
    assert b_news[0]["keywords"] == []

    # Corporate M&A 'strikes ... deal' idiom must not discover dynamic crisis bigrams
    corp_discovered = discover_dynamic_terms_from_headlines(
        [
            {"title": "DoorDash strikes $17 billion deal for US rival Instacart in mega grocery delivery bet - Reuters", "source": "Reuters"},
            {"title": "DoorDash strikes $17 billion deal for rival Instacart in grocery delivery - CNBC", "source": "CNBC"},
        ],
        persist=False,
    )
    assert corp_discovered == ()

    # 7. enrich_cross_venue_trends keeps adapt_reentry_pct/adapt_dca_pct aligned with fresh vol_1h_pct
    pt_hype = {"HYPEUSDC": {"price": 91.50, "vol_1h_pct": 1.62}}
    enrich_cross_venue_trends(
        pt_hype,
        trends_data={"items": {"HYPEUSDC": {"vol_1h_pct": 1.62}}},
        kalman_data={"HYPE": {"kalman_vel": 0.08, "kalman_vel_std": 0.06, "kalman_trend": 1, "vol_1h_pct": 0.316, "adapt_reentry_pct": 0.632, "adapt_dca_pct": 0.316}},
        long_items={},
        priceanalysis_data={},
        t_trend_map={},
        watcher_price_items={},
    )
    assert pt_hype["HYPEUSDC"]["vol_1h_pct"] == 1.62
    assert pt_hype["HYPEUSDC"]["adapt_reentry_pct"] == 3.24
    assert pt_hype["HYPEUSDC"]["adapt_dca_pct"] == 1.62

    # 8. harvest_tradable_positions_and_orders falls back to cached venue_balances_state.json when API fails
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "venue_balances_state.json").write_text(
        json.dumps({"binance:BTC": 0.0085, "binance:USDC": 1450.25}),
        encoding="utf-8",
    )

    down_inst = SimpleNamespace(
        symbol="BTCUSDC",
        provider_name="binance",
        base="BTC",
        quote="USDC",
        params={},
        _provider=SimpleNamespace(free_balance=lambda _asset: None),
    )

    pos_fb, _, cash_fb, _ = harvest_tradable_positions_and_orders(
        {"BTCUSDC": down_inst},
        {"BTCUSDC": {"price": 77500.0}},
        {},
        {},
        cache_dir=str(tmp_path),
    )
    assert len(pos_fb) == 1
    assert pos_fb[0]["free_base"] == 0.0085
    assert pos_fb[0]["free_quote"] == 1450.25
    assert cash_fb["binance:USDC"]["free"] == 1450.25


def test_iteration40_kraken_bot_fallback_unfilled_limit_status_dust_peak_and_retry_ttl(tmp_path):
    """Verify:
    1. KrakenProvider open_orders / order_status fall back to BOT client when auto-created SPARE client raises Permission denied or returns empty {}.
    2. _resolve_intent_execution_details treats Kraken add_order payload without explicit 'status' as OPEN_RESTING (not FILLED), and marks >10m missing limit orders as CANCELED_OR_EXPIRED.
    3. Dust balances below venue min_notional_usd ($1.08 ARB < $5.0 on Binance) do not retain stale trailing_peak / dd_from_peak_pct.
    4. order_retry does not wipe accumulated ttl_started_ts when transitioning out of a transient non-failure deferral at attempts > 0.
    5. monitororder.MODULE_ORDER_TTLS grants ai_executor a 24h default TTL instead of the 4h fallback.
    """

    # 1. KrakenProvider falls back to _bot_fallback_cli on Permission denied / missing order in SPARE
    kp = KrakenProvider()
    spare_cli = SimpleNamespace(
        api_key="spare_k",
        open_orders=lambda: (_ for _ in ()).throw(RuntimeError("EGeneral:Permission denied")),
        query_orders=lambda oid: {},
    )
    bot_cli = SimpleNamespace(
        api_key="bot_k",
        open_orders=lambda: {
            "OWZ3YO-EKP5O-IPKB2Y": {
                "status": "open",
                "vol": "4.87693127",
                "vol_exec": "0.00000000",
                "descr": {"pair": "HYPEUSD", "type": "sell", "ordertype": "limit", "price": "93.85"},
            }
        },
        query_orders=lambda oid: {
            oid: {
                "status": "open",
                "vol": "4.87693127",
                "vol_exec": "0.00000000",
                "cost": "0.00000",
                "fee": "0.00000",
            }
        },
    )
    kp._cli = spare_cli
    kp._auto_cli = spare_cli
    kp._bot_fallback_cli = bot_cli

    oo_list = kp.open_orders("HYPEUSD")
    assert len(oo_list) == 1
    assert oo_list[0]["orderId"] == "OWZ3YO-EKP5O-IPKB2Y"
    assert oo_list[0]["price"] == 93.85
    st_ord = kp.order_status("HYPEUSD", "OWZ3YO-EKP5O-IPKB2Y")
    assert st_ord.status == "open"
    assert st_ord.orig_qty == pytest.approx(4.87693127)

    # 2. Kraken add_order payload without 'status' field is OPEN_RESTING, and stale >10m missing limit is CANCELED_OR_EXPIRED
    krk_intent = {
        "intent_id": "krk_lim_sell",
        "timestamp": 1793360000.0,
        "decision": "SELL",
        "symbol": "HYPEUSD",
        "venue": "kraken",
        "order_type": "LIMIT",
        "limit_price": 93.85,
        "reference_price": 92.61,
        "suggested_notional_usd": 457.70,
        "status": "EXECUTED",
        "execution_payload": {
            "txid": ["OWZ3YO-EKP5O-IPKB2Y"],
            "descr": {"order": "sell 4.87693127 HYPEUSD @ limit 93.85"},
        },
    }
    st_krk = build_last_cycle_execution_status(
        [krk_intent],
        "crypto",
        1793360060.0,
        extract_intent_notional,
        recent_orders={},
        open_orders=[],
    )
    assert st_krk["status"] == "OPEN_RESTING"
    assert st_krk["fill_px"] is None
    assert st_krk["filled_qty"] is None
    assert st_krk["slippage_bps"] is None

    stale_btc_intent = {
        "intent_id": "bin_lim_stale",
        "timestamp": 1793340000.0,
        "decision": "BUY",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "order_type": "LIMIT",
        "limit_price": 76450.0,
        "reference_price": 77100.0,
        "suggested_notional_usd": 449.53,
        "status": "EXECUTED",
        "execution_payload": {
            "orderId": "10685631358",
            "status": "NEW",
            "price": "76450.0",
            "origQty": "0.00588",
            "executedQty": "0.0",
        },
    }
    sum_stale = summarize_recent_ai_intents(
        [stale_btc_intent],
        "crypto",
        1793360000.0,
        extract_intent_notional,
        recent_orders={},
        open_orders=[],
    )
    assert sum_stale[0]["venue_status"] == "CANCELED_OR_EXPIRED"

    # 3. Dust balance ($1.08 ARB < $5.0 min_notional on Binance) strips trailing_peak / dd_from_peak_pct
    arb_inst = SimpleNamespace(
        symbol="ARBUSDC",
        provider_name="binance",
        base="ARB",
        quote="USDC",
        params={},
        _provider=SimpleNamespace(free_balance=lambda asset: 6.66268 if asset == "ARB" else 1500.0),
    )

    pos_arb, _, _, inst_by_sym = harvest_tradable_positions_and_orders(
        {"ARBUSDC": arb_inst},
        {"ARBUSDC": {"price": 0.1624}},
        {"ARBUSDC": 0.1636},
        {},
    )
    assert len(pos_arb) == 1
    assert pos_arb[0]["value_usd"] == pytest.approx(1.08, abs=0.02)
    assert "trailing_peak" not in pos_arb[0]
    assert "dd_from_peak_pct" not in pos_arb[0]

    pos_arb[0]["trailing_peak"] = 0.1636
    pos_arb[0]["dd_from_peak_pct"] = -0.73
    harvest_recent_orders_and_enrich_positions(
        str(tmp_path), inst_by_sym, pos_arb, {"ARBUSDC": {"price": 0.1624}}, {}, {}, {}
    )
    assert "trailing_peak" not in pos_arb[0]
    assert "dd_from_peak_pct" not in pos_arb[0]

    # 4. order_retry complete_claim preserves prior elapsed TTL when attempts > 0 transitions out of deferral
    rec_existing = {
        "id": "r_tao_1",
        "symbol": "TAOUSDC",
        "side": "BUY",
        "qty": 1.0,
        "place_kwargs": {"client_order_id": "MT_OR_r_tao_1_0"},
        "revision": 0,
        "claim_token": "tok1",
        "claim_until": 20100.0,
        "claim_revision": 0,
        "created_ts": 1000.0,
        "ttl_started_ts": 1000.0,
        "attempts": 10,
        "last_attempt_ts": 19700.0,
        "last_failure_reason": "account_cache_not_fresh",
        "submission_state": "refused",
        "safe_to_discard": True,
    }
    oq.rewrite([rec_existing])
    oq.complete_claim(
        rec_existing,
        "failure",
        now=20000.0,
        failure_reason="qty_zero_after_policy",
        submission_state="refused",
    )
    updated_rec = oq.load_all()[0]
    assert updated_rec["attempts"] == 11
    # Only shifted by the 300s deferral window (19700 -> 20000), not reset to 20000.0
    assert updated_rec["ttl_started_ts"] == pytest.approx(1300.0)

    # 5. monitororder grants ai_executor the configured AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC (4m = 240s) default TTL
    assert monitororder.resolve_effective_order_ttl("1", "AI_intent_123_buy_btcusdc") == 240.0

    # 6. harvest_bot_runtime_states & assetguardian._sell_campaign_tier clear dust (<$5) sell campaigns

    ag_file = tmp_path / "assetguardian_state.json"
    ag_file.write_text(
        json.dumps(
            {
                "version": 3,
                "symbols": {
                    "ARBUSDC": {"sell": {"initial_qty": 6596.16, "completed_tiers": [9.0]}},
                    "BTCUSDC": {"buy": {"initial_cash": 3000.0, "completed_tiers": [7.0]}},
                },
            }
        ),
        encoding="utf-8",
    )
    bot_states = harvest_bot_runtime_states(
        str(tmp_path),
        1793365000.0,
        tradable_positions=pos_arb,
    )
    assert "ARBUSDC" not in bot_states.get("assetguardian_state", {})
    assert "BTCUSDC" in bot_states.get("assetguardian_state", {})

    ag_mem = ag.AssetGuardianState(str(ag_file), fail_closed=False)
    old_ag_state = ag.STATE
    try:
        ag.STATE = ag_mem
        tier_dust, camp_dust, _ = ag._sell_campaign_tier(
            "ARBUSDC",
            0.1625,
            {"price": 0.1479, "timestamp": 1793319542.0},
            6.66268,
            SimpleNamespace(open_orders=lambda _s: []),
        )
        assert tier_dust is None
        assert camp_dust == {}
    finally:
        ag.STATE = old_ag_state

    # 7. Filled MARKET/LIMIT intents normalize venue_status ("NEW"/"RESTING" -> "FILLED")
    t212_mkt_intent = {
        "intent_id": "t212_mkt_1",
        "timestamp": 1793367352.0,
        "decision": "BUY",
        "symbol": "SPCX_US_EQ",
        "venue": "t212",
        "order_type": "MARKET",
        "reference_price": 137.69,
        "suggested_notional_usd": 150.0,
        "status": "EXECUTED",
        "execution_payload": {"id": "59656394943", "status": "NEW"},
    }
    hl_lim_filled_intent = {
        "intent_id": "hl_lim_filled_1",
        "timestamp": 1793355669.0,
        "decision": "BUY",
        "symbol": "HYPEUSDC",
        "venue": "hyperliquid",
        "order_type": "LIMIT",
        "limit_price": 90.85,
        "reference_price": 91.74,
        "suggested_notional_usd": 250.0,
        "status": "EXECUTED",
        "execution_payload": {"orderId": "590563846044", "status": "RESTING"},
    }
    sum_eq = summarize_recent_ai_intents(
        [t212_mkt_intent],
        "equities",
        1793380000.0,
        extract_intent_notional,
        recent_orders={"t212:SPCX_US_EQ": {"venue": "t212", "last_buy": {"price": 137.69, "qty": 1.08, "ts_ms": 1793367355000, "actor": "AI"}}},
        open_orders=[],
    )
    assert sum_eq[0]["venue_status"] == "FILLED"

    sum_hl = summarize_recent_ai_intents(
        [hl_lim_filled_intent],
        "crypto",
        1793380000.0,
        extract_intent_notional,
        recent_orders={"hyperliquid:HYPEUSDC": {"venue": "hyperliquid", "last_buy": {"price": 90.85, "qty": 2.75, "ts_ms": 1793360000000, "actor": "AI"}}},
        open_orders=[],
    )
    assert sum_hl[0]["venue_status"] == "FILLED"

    # 8. _fmt_slope_val zeroes sub-5e-8 IEEE-754 polyfit noise while keeping low-price slopes >= 5e-8

    assert _fmt_slope_val(-1.22e-8) == "+0.00000"
    assert _fmt_slope_val(2.72e-7) == "+2.72e-07"

    # 9. compute_kalman_from_series derives kalman_vel for non-Binance symbols from 24h series
    synth_series = [[(1793375000 + i * 60) * 1000, 90.0 + i * 0.05] for i in range(30)]
    k_res = compute_kalman_from_series(synth_series)
    assert isinstance(k_res, dict)
    assert k_res["kalman_vel"] > 0

    # 10. Fast short-window impulse kinds (accel_surge_up) honor place_kwargs.hours TTL and expire from active_retry_queue
    surge_rec = {
        "id": "surge123",
        "provider_name": "Binance",
        "symbol": "TAOUSDC",
        "side": "BUY",
        "kind": "accel_surge_up",
        "qty": 1.0794,
        "requested_price": 237.1626,
        "created_ts": 1793340806.0,
        "ttl_started_ts": 1793377545.0,
        "attempts": 99,
        "last_failure_reason": "qty_zero_after_policy",
        "lifecycle": "submit_pending",
        "place_kwargs": {"hours": 0.3, "kind": "accel_surge_up", "module": "tradeall"},
    }
    assert oq.resolve_record_ttl(surge_rec) == pytest.approx(1080.0)
    assert oq.is_expired(surge_rec, 1793381000.0) is True
    (tmp_path / "order_retry_queue.jsonl").write_text(json.dumps(surge_rec) + "\n", encoding="utf-8")
    bot_states_after_exp = harvest_bot_runtime_states(str(tmp_path), 1793381000.0)
    assert "active_retry_queue" not in bot_states_after_exp

    # 11. harvest_recent_orders_and_enrich_positions reconciles stale .state_*.json cycles against newer exit+rebuy fills

    (tmp_path / "cache_trade_kraken.json").write_text(
        json.dumps({
            "items": {
                "TAOUSD": [
                    {
                        "symbol": "TAOUSD",
                        "id": "T_SELL_OLD",
                        "orderId": "T_SELL_OLD",
                        "price": 226.016729,
                        "qty": 7.40379,
                        "time": 1793319677319,
                        "isBuyer": False,
                        "side": "SELL",
                    },
                    {
                        "symbol": "TAOUSD",
                        "id": "T_BUY_NEW",
                        "orderId": "T_BUY_NEW",
                        "price": 235.741094,
                        "qty": 3.70189,
                        "time": 1793331231572,
                        "isBuyer": True,
                        "side": "BUY",
                    },
                ]
            }
        }),
        encoding="utf-8",
    )
    stale_tao_cyc = parse_venue_cycle_state(
        {
            "qty": 7.38813,
            "cost": 2105.506352,
            "entry_price": 305.469,
            "last_buy_price": 256.0432,
            "last_sell_price": 291.14414,
            "dca_buys": 5,
            "entry_ts": 1791188569.638,
        },
        "TAOUSD",
        {"TAOUSDC": {"price": 233.10}},
        avg_decimals=6,
        include_meta=True,
    )
    krk_cycles = {"TAOUSD": stale_tao_cyc}
    harvest_recent_orders_and_enrich_positions(
        str(tmp_path),
        {},
        [],
        {"TAOUSDC": {"price": 233.10}},
        krk_cycles,
        {},
        {},
    )
    assert "_entry_ts_ms" not in krk_cycles["TAOUSD"]
    assert krk_cycles["TAOUSD"]["qty"] == pytest.approx(3.70189)
    assert krk_cycles["TAOUSD"]["cost_usd"] == pytest.approx(872.69)
    assert krk_cycles["TAOUSD"]["avg_cost_px"] == pytest.approx(235.741094)
    assert krk_cycles["TAOUSD"]["last_sell_price"] == pytest.approx(226.016729)
    assert krk_cycles["TAOUSD"]["dca_buys"] == 0
    assert krk_cycles["TAOUSD"]["dd_pct"] == pytest.approx(-1.12)


def test_t212_client_cross_process_shared_disk_cache(tmp_path, monkeypatch):
    """Verify T212Client shares fresh portfolio/order snapshots across processes and falls back on HTTP 429."""
    t212_mod = importlib.import_module("t212.t212_client")
    T212Client = t212_mod.T212Client

    shared_file = str(tmp_path / ".t212_shared_cache_live_test.json")
    http_calls = []

    def _fake_http_get(url, headers=None):
        http_calls.append(url)
        if url.endswith("/equity/portfolio"):
            return 200, json.dumps([{"ticker": "NVDA_US_EQ", "quantity": 0.21, "currentPrice": 202.35}]).encode("utf-8")
        if url.endswith("/equity/orders"):
            return 200, json.dumps([{"id": 991, "ticker": "SPCX_US_EQ", "quantity": 1.0, "limitPrice": 135.0}]).encode("utf-8")
        return 404, b""

    monkeypatch.setattr(t212_mod, "http_get", _fake_http_get)

    # 1. Producer process (T212-bot) fetches and populates shared disk cache
    producer = T212Client("test_key", "test_sec", "live", min_gap_sec=0.0, portfolio_ttl_sec=6.0, order_min_gap_sec=0.0)
    producer._shared_cache_path = shared_file
    producer._enable_shared_disk_cache = True
    assert producer.get_portfolio() == [{"ticker": "NVDA_US_EQ", "quantity": 0.21, "currentPrice": 202.35}]
    assert producer.list_active_orders() == [{"id": 991, "ticker": "SPCX_US_EQ", "quantity": 1.0, "limitPrice": 135.0}]
    assert len(http_calls) == 2

    # 2. Consumer process (auto_sharetrade_executor) reuses fresh (<6s) shared disk cache with 0 HTTP calls
    consumer = T212Client("test_key", "test_sec", "live", min_gap_sec=0.0, portfolio_ttl_sec=6.0, order_min_gap_sec=0.0)
    consumer._shared_cache_path = shared_file
    consumer._enable_shared_disk_cache = True
    assert consumer.get_portfolio() == [{"ticker": "NVDA_US_EQ", "quantity": 0.21, "currentPrice": 202.35}]
    assert consumer.list_active_orders() == [{"id": 991, "ticker": "SPCX_US_EQ", "quantity": 1.0, "limitPrice": 135.0}]
    assert len(http_calls) == 2

    # 3. When shared disk cache is >6s old (<60s) and consumer hits HTTP 429, it falls back to the <60s shared cache
    with open(shared_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    for k in payload:
        payload[k]["ts"] = time.time() - 12.0
    with open(shared_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    monkeypatch.setattr(t212_mod, "http_get", lambda url, headers=None: (429, b"rate limit"))
    consumer2 = T212Client("test_key", "test_sec", "live", min_gap_sec=0.0, portfolio_ttl_sec=6.0, order_min_gap_sec=0.0)
    consumer2._shared_cache_path = shared_file
    consumer2._enable_shared_disk_cache = True
    assert consumer2.get_portfolio() == [{"ticker": "NVDA_US_EQ", "quantity": 0.21, "currentPrice": 202.35}]
    assert consumer2.list_active_orders() == [{"id": 991, "ticker": "SPCX_US_EQ", "quantity": 1.0, "limitPrice": 135.0}]

    # 4. Cache invalidation soft-marks entries (forcing fresh fetch on next read) and keeps http_ts for pacing;
    # an invalidated pre-order snapshot is never served on HTTP 429, from disk or from an older in-memory copy
    with producer._lock:
        producer._invalidate_order_caches_locked()
    assert os.path.exists(shared_file)
    with open(shared_file, "r", encoding="utf-8") as fh:
        inv_payload = json.load(fh)
    assert inv_payload["_pf_cache"]["invalidated"] is True
    assert inv_payload["_ord_cache"]["invalidated"] is True
    monkeypatch.setattr(t212_mod, "http_get", _fake_http_get)
    http_before = len(http_calls)
    assert producer.get_portfolio() == [{"ticker": "NVDA_US_EQ", "quantity": 0.21, "currentPrice": 202.35}]
    assert len(http_calls) == http_before + 1
    with producer._lock:
        producer._invalidate_order_caches_locked()
    monkeypatch.setattr(t212_mod, "http_get", lambda url, headers=None: (429, b"rate limit"))
    consumer3 = T212Client("test_key", "test_sec", "live", min_gap_sec=0.0, portfolio_ttl_sec=6.0, order_min_gap_sec=0.0)
    consumer3._shared_cache_path = shared_file
    consumer3._enable_shared_disk_cache = True
    assert consumer3.get_portfolio() is None
    consumer._pf_cache = (time.monotonic() - 12.0, consumer._pf_cache[1])
    assert consumer.get_portfolio() is None


def test_reconcile_executed_intents_from_audit_and_kraken_t212_fill_attribution(tmp_path):
    """Verify EXECUTED intents are enriched with terminal cost/filled_qty, T212 cycle realized_net_usd is parsed, and Kraken/T212 fills are attributed to AI."""

    audit_dir = tmp_path / "logger" / "execution_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. T212 market order initially recorded as status="NEW" and Kraken market order without cost/price
    intents = [
        {
            "intent_id": "intent_1793367352_buy_spcx_us_eq",
            "timestamp": 1793367352.98,
            "decision": "BUY",
            "symbol": "SPCX_US_EQ",
            "venue": "t212",
            "order_type": "MARKET",
            "suggested_notional_usd": 150.0,
            "clamped_notional_usd": 150.0,
            "reference_price": 137.69,
            "requested_price": 137.69,
            "status": "EXECUTED",
            "execution_payload": {
                "id": 59656394943,
                "orderId": "59656394943",
                "type": "MARKET",
                "ticker": "SPCX_US_EQ",
                "quantity": 1.08,
                "filledQuantity": 0,
                "status": "NEW",
            },
            "history": [{"ts": 1793367356.99, "action": "EXECUTED", "price": 137.69, "qty": 1.0894}],
        },
        {
            "intent_id": "intent_1793365871_buy_hypeusd",
            "timestamp": 1793365871.08,
            "decision": "BUY",
            "symbol": "HYPEUSD",
            "venue": "kraken",
            "order_type": "MARKET",
            "suggested_notional_usd": 450.0,
            "reference_price": 91.17,
            "status": "EXECUTED",
            "execution_payload": {
                "txid": ["OX463P-YOSTO-S5NMAZ"],
                "descr": {"order": "buy 4.93583 HYPEUSD @ market"},
            },
            "history": [{"ts": 1793365874.83, "action": "EXECUTED", "price": 91.17, "qty": 4.93583416}],
        },
    ]

    audit_file = audit_dir / "execution_audit_2026-10-30.jsonl"
    audit_file.write_text(
        "\n".join([
            json.dumps({
                "event": "order_terminal",
                "intent_id": "intent_1793367352_buy_spcx_us_eq",
                "client_order_id": "AI_intent_1793367352_buy_spcx_us_eq",
                "order_id": "59656394943",
                "symbol": "SPCX_US_EQ",
                "venue": "t212",
                "side": "buy",
                "status": "closed",
                "venue_status": "FILLED",
                "filled_qty": 1.08,
                "cost": 148.5864,
                "fee": 1.07,
                "ts": 1793367696.36,
            }),
            json.dumps({
                "event": "order_terminal",
                "intent_id": "intent_1793365871_buy_hypeusd",
                "client_order_id": "AI_intent_1793365871_buy_hypeusd",
                "order_id": "OX463P-YOSTO-S5NMAZ",
                "symbol": "HYPEUSD",
                "venue": "kraken",
                "side": "buy",
                "status": "closed",
                "venue_status": "CLOSED",
                "filled_qty": 4.93583415,
                "cost": 450.19743,
                "fee": 1.57569,
                "ts": 1793366203.03,
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    assert reconcile_intents_from_execution_audit(intents, str(audit_dir)) is True
    # Running a second time is idempotent
    assert reconcile_intents_from_execution_audit(intents, str(audit_dir)) is False

    eq_status = build_last_cycle_execution_status(intents, "equities", 1793370000.0, extract_intent_notional)
    assert eq_status["fill_px"] == pytest.approx(137.58)
    assert eq_status["ref_px"] == pytest.approx(137.69)
    assert eq_status["filled_qty"] == pytest.approx(1.08)
    assert eq_status["notional_usd"] == pytest.approx(148.59)
    assert eq_status["slippage_bps"] == pytest.approx(-7.99)

    krk_summary = summarize_recent_ai_intents(intents, "crypto", 1793370000.0, extract_intent_notional)
    assert len(krk_summary) == 1
    assert krk_summary[0]["venue_status"] == "FILLED"
    assert krk_summary[0]["fill_px"] == pytest.approx(91.21, abs=1e-4)
    assert krk_summary[0]["slippage_bps"] == pytest.approx(4.39, abs=0.05)

    # 2. Kraken Ledgers fill with trade refid TZHKJT-VEG3G-YZAXLQ is attributed to AI via ai_intents
    krk_fills = extract_symbol_recent_fills(
        [
            {
                "symbol": "HYPEUSD",
                "id": "TEUGID-NDEDW-YJAF2M",
                "orderId": "TEUGID-NDEDW-YJAF2M",
                "price": 93.30,
                "qty": 11.7548,
                "timestamp": 1793287711318,
                "side": "SELL",
            },
            {
                "symbol": "HYPEUSD",
                "id": "TZHKJT-VEG3G-YZAXLQ",
                "orderId": "TZHKJT-VEG3G-YZAXLQ",
                "price": 91.209992,
                "qty": 4.9358342,
                "timestamp": 1793365875456,
                "side": "BUY",
            },
        ],
        known_ai_order_ids={"OX463P-YOSTO-S5NMAZ"},
        ai_intents=intents,
    )
    assert krk_fills["last_action_side"] == "BUY"
    assert krk_fills["last_action_actor"] == "AI"
    assert krk_fills["last_buy"]["actor"] == "AI"
    assert krk_fills["last_sell"]["actor"] == "BOT"

    # 3. T212 cycle state parses realized_net_usd and harvest_recent_orders synthesizes T212 fills from execution_audit
    t212_cyc = parse_venue_cycle_state(
        {
            "qty": 5.922965,
            "cost_usd": 893.90,
            "entry_price": 146.8203,
            "last_buy_price": 137.5833,
            "last_sell_price": 150.0015,
            "realized_pnl_usd": -44.01,
            "realized_net_usd": -50.3231,
            "pos_peak": 166.0119,
        },
        "SPCX_US_EQ",
        {"SPCX_US_EQ": {"price": 135.97}},
        avg_decimals=4,
    )
    assert t212_cyc["realized_pnl_usd"] == pytest.approx(-50.32)

    t212_pos = [{"venue": "t212", "symbol": "SPCX_US_EQ", "base": "SPCX", "quote": "USD", "price": 135.97, "free_base": 5.922965}]
    ro_out = harvest_recent_orders_and_enrich_positions(
        str(cache_dir),
        {},
        t212_pos,
        {"SPCX_US_EQ": {"price": 135.97}},
        {},
        {},
        {"SPCX_US_EQ": t212_cyc},
        known_ai_order_ids={"59656394943"},
        ai_intents=intents,
    )
    assert "SPCX_US_EQ" in ro_out
    assert ro_out["SPCX_US_EQ"]["last_action_actor"] == "AI"
    assert ro_out["SPCX_US_EQ"]["last_buy"]["price"] == pytest.approx(137.58)
    assert t212_pos[0]["active_avg_buy_px"] == pytest.approx(150.921)

    # 4. Reconcile observe_only cycle where entry_ts was recorded after external BUY fill
    (cache_dir / "cache_trade_kraken.json").write_text(
        json.dumps({
            "items": {
                "HYPEUSD": [
                    {
                        "symbol": "HYPEUSD",
                        "id": "TEUGID-NDEDW-YJAF2M",
                        "orderId": "TEUGID-NDEDW-YJAF2M",
                        "price": 93.299997,
                        "qty": 11.7548,
                        "timestamp": 1793287711318,
                        "side": "SELL",
                    },
                    {
                        "symbol": "HYPEUSD",
                        "id": "TZHKJT-VEG3G-YZAXLQ",
                        "orderId": "TZHKJT-VEG3G-YZAXLQ",
                        "price": 91.209992,
                        "qty": 4.9358342,
                        "timestamp": 1793365871000,
                        "side": "BUY",
                    },
                ]
            }
        }),
        encoding="utf-8",
    )
    hype_cyc = parse_venue_cycle_state(
        {
            "qty": 4.9358342,
            "cost": 448.864762,
            "entry_price": 90.94,
            "last_buy_price": 90.94,
            "last_sell_price": 91.21,
            "dca_buys": 0,
            "entry_ts": 1793369041.459,
        },
        "HYPEUSD",
        {"HYPEUSD": {"price": 90.36}},
        avg_decimals=6,
        include_meta=True,
    )
    krk_hype_cycles = {"HYPEUSD": hype_cyc}
    harvest_recent_orders_and_enrich_positions(
        str(cache_dir),
        {},
        [],
        {"HYPEUSD": {"price": 90.36}},
        krk_hype_cycles,
        {},
        {},
    )
    assert krk_hype_cycles["HYPEUSD"]["avg_cost_px"] == pytest.approx(91.209992)
    assert krk_hype_cycles["HYPEUSD"]["entry_price"] == pytest.approx(91.209992)
    assert krk_hype_cycles["HYPEUSD"]["last_buy_price"] == pytest.approx(91.209992)
    assert krk_hype_cycles["HYPEUSD"]["last_sell_price"] == pytest.approx(93.299997)
    assert krk_hype_cycles["HYPEUSD"]["cost_usd"] == pytest.approx(450.20)


def test_orderbook_usdc_spot_priority_and_kraken_private_network_resilience(tmp_path, monkeypatch):
    """Verify OrderbookDepthCollector queries native <BASE>USDC spot first and KrakenClient._private fails closed on (0, b'')."""

    # 1. OrderbookDepthCollector queries symbol=BTCUSDC before symbol=BTCUSDT
    fetched_urls = []

    def _fake_fetch_json(url, label, lookup_sym, **kwargs):
        fetched_urls.append(url)
        return {
            "bids": [["76400.00", "1.5"], ["76390.00", "2.0"]],
            "asks": [["76401.00", "1.5"], ["76410.00", "2.0"]],
        }

    ob_col = OrderbookDepthCollector(cache_dir=str(tmp_path), cache_ttl_sec=0.0)
    monkeypatch.setattr(ob_col, "_fetch_json_dict", _fake_fetch_json)
    snap = ob_col.fetch("BTCUSDC", allow_network=True)
    assert snap is not None
    assert snap.best_bid == pytest.approx(76400.0)
    assert fetched_urls[0] == "https://api.binance.com/api/v3/depth?symbol=BTCUSDC&limit=500"
    fetched_urls.clear()
    snap_arb = ob_col.fetch("ARBUSD", allow_network=True)
    assert snap_arb is not None
    assert fetched_urls[0] == "https://api.binance.com/api/v3/depth?symbol=ARBUSDC&limit=500"
    fetched_urls.clear()
    snap_hype_krk = ob_col.fetch("HYPEUSD", allow_network=True)
    assert snap_hype_krk is not None
    assert fetched_urls[0] == "https://api.kraken.com/0/public/Depth?pair=HYPEUSD&count=200"
    fetched_urls.clear()
    snap_hype_hl = ob_col.fetch("HYPEUSDC", allow_network=True)
    assert snap_hype_hl is not None
    assert fetched_urls[0] == "https://api.hyperliquid.xyz/info?type=l2Book&coin=HYPE"

    # 2. KrakenClient._private retries transient (0, b"") on Balance and raises KrakenError if all attempts fail
    kc._CACHE.clear()
    cli = kc.KrakenClient(api_key="k", api_secret=base64.b64encode(b"secret").decode())
    post_calls = []

    def _flaky_post(url, data, headers=None):
        post_calls.append(url)
        if len(post_calls) == 1:
            return 0, b""
        return 200, b'{"error":[],"result":{"HYPE":"4.9358342"}}'

    monkeypatch.setattr(kc, "http_post_form", _flaky_post)
    monkeypatch.setattr(kc.time, "sleep", lambda _s: None)
    assert cli.balance() == {"HYPE": "4.9358342"}
    assert len(post_calls) == 2

    kc._CACHE.clear()
    monkeypatch.setattr(kc, "http_post_form", lambda url, data, headers=None: (0, b""))
    kp = KrakenProvider(client=cli)
    assert kp.free_balance("HYPE") is None


def test_whale_5m_window_breadth_ascii_volume_filter_ob_mid_sync_and_locked_quote_usd(tmp_path, monkeypatch):
    """Verify:
    1. WhalePositioningCollector uses 5m intervals (limit=3 for 15m taker flow, limit=13 for 60m OI delta) and 60s/180s TTLs.
    2. MarketBreadthCollector filters out non-ASCII symbols and requires >= $10M 24h volume for top_gainers/top_losers.
    3. enrich_24h_and_microstructure + harvest_recent_orders_and_enrich_positions synchronize Price (3A), ob_mid (3B), and px (3C).
    4. harvest_tradable_positions_and_orders + _format_portfolio_section surface locked_quote_usd & replace_max_buy (and symmetric locked_base & replace_max_sell).
    """

    # 1. WhalePositioningCollector 5m rolling windows
    wc = WhalePositioningCollector(cache_dir=str(tmp_path))
    assert wc.cache_ttl_sec == 60.0
    assert wc.disk_ttl_sec == 180.0
    called_urls = []

    def _mock_rows(url, label, lookup_sym):
        called_urls.append(url)
        if "topLongShortPositionRatio" in url:
            rows = [{"longShortRatio": "1.78", "longAccount": "0.64"}]
            return rows[-1], rows
        if "takerlongshortRatio" in url:
            rows = [
                {"buySellRatio": "1.10", "buyVol": "100.0", "sellVol": "90.0"},
                {"buySellRatio": "1.20", "buyVol": "120.0", "sellVol": "100.0"},
                {"buySellRatio": "1.30", "buyVol": "130.0", "sellVol": "100.0"},
            ]
            return rows[-1], rows
        if "openInterestHist" in url:
            rows = [{"sumOpenInterest": str(1000 + i * 5), "sumOpenInterestValue": str((1000 + i * 5) * 80000)} for i in range(13)]
            return rows[-1], rows
        return None, []

    monkeypatch.setattr(wc, "_fetch_latest_json_row", _mock_rows)
    w_snap = wc.fetch("BTCUSDC", allow_network=True, now=1793627000.0)
    assert w_snap is not None
    assert any("period=5m&limit=48" in u or "period=5m&limit=3" in u for u in called_urls)
    assert any("period=5m&limit=13" in u for u in called_urls)
    # 350 buyVol / 290 sellVol = 1.2069
    assert w_snap.taker_buy_sell_ratio == pytest.approx(round(350.0 / 290.0, 4))
    # OI change across 13 bars (1000 -> 1060 = +6.0%)
    assert w_snap.open_interest_1h_change_pct == pytest.approx(6.0)

    # 2. MarketBreadthCollector filters out non-ASCII symbols and sub-$10M microcaps from top_gainers
    mb_snap = MarketBreadthCollector.parse_tickers(
        [
            {"symbol": "牛来USDT", "quoteVolume": "15000000", "priceChangePercent": "45.0"},
            {"symbol": "RAREUSDT", "quoteVolume": "6000000", "priceChangePercent": "25.0"},
            {"symbol": "BTCUSDT", "quoteVolume": "900000000", "priceChangePercent": "2.5"},
            {"symbol": "ETHUSDT", "quoteVolume": "450000000", "priceChangePercent": "3.1"},
            {"symbol": "SOLUSDT", "quoteVolume": "250000000", "priceChangePercent": "4.2"},
            {"symbol": "ADAUSDT", "quoteVolume": "80000000", "priceChangePercent": "-1.5"},
        ],
        min_volume_usd=5_000_000.0,
        now_ts=1793627000.0,
    )
    assert mb_snap is not None
    # Non-ASCII symbol is completely excluded; 'RAREUSDT' ($6M) counts in breadth (5 symbols total) but is excluded from top_gainers (< $10M)
    assert mb_snap.total_count == 5
    gainer_syms = [g[0] for g in mb_snap.top_gainers]
    assert "牛来USDT" not in gainer_syms
    assert "RAREUSDT" not in gainer_syms
    assert gainer_syms == ["SOLUSDT", "ETHUSDT", "BTCUSDT"]

    # 3. Price synchronization across Section 3A (Price), Section 3B (ob_mid), and Section 3C (px) + locked_quote_usd in Section 3C
    (tmp_path / "orderbook_depth_HYPEUSD.json").write_text(
        json.dumps(
            {
                "symbol": "HYPEUSD",
                "mid_price": 85.33,
                "best_bid": 85.32,
                "best_ask": 85.34,
                "spread_bps": 2.34,
                "imbalance_ratio": 0.56,
                "bid_depth_usd": 200000.0,
                "ask_depth_usd": 180000.0,
            }
        ),
        encoding="utf-8",
    )
    hl_inst = SimpleNamespace(
        symbol="HYPEUSDC",
        provider_name="hyperliquid",
        base="HYPE",
        quote="USDC",
        params={},
        _provider=SimpleNamespace(
            get_current_price=lambda _s: 85.2685,
            free_balance=lambda a: 12.264586 if a == "HYPE" else 13.84,
        ),
        open_orders=lambda: [
            {"oid": 592351368110, "side": "B", "limitPx": "83.45", "sz": "3.13", "origSz": "3.13", "status": "OPEN"},
            {"oid": 592351368111, "side": "A", "limitPx": "90.00", "sz": "2.00", "origSz": "2.00", "status": "OPEN"},
        ],
    )
    prices_and_trends = {"HYPEUSD": {"price": 85.27, "trend": 0, "growth_coefficient": 0.0}}
    microstructure = {}
    positions, open_orders, venue_cash, inst_by_sym = harvest_tradable_positions_and_orders(
        {"HYPERLIQUID_HYPE": hl_inst},
        prices_and_trends,
        {},
        {},
        known_ai_order_ids={"592351368110", "592351368111"},
        gateway_max_usd=2000.0,
    )
    enrich_24h_and_microstructure(
        str(tmp_path), str(tmp_path), prices_and_trends, microstructure, {}, inst_by_sym, 1793627000.0
    )
    sync_sibling_symbol_telemetry(prices_and_trends, microstructure)
    harvest_recent_orders_and_enrich_positions(
        str(tmp_path), inst_by_sym, positions, prices_and_trends, {}, {}, {}, gateway_max_usd=2000.0
    )

    assert prices_and_trends["HYPEUSDC"]["price"] == pytest.approx(85.33)
    assert prices_and_trends["HYPEUSD"]["price"] == pytest.approx(85.33)
    assert positions[0]["price"] == pytest.approx(85.33)
    assert positions[0]["locked_quote_usd"] == pytest.approx(261.20)
    assert positions[0]["locked_base_qty"] == pytest.approx(2.0)
    assert positions[0]["effective_max_buy_usd"] == pytest.approx(13.15)
    assert positions[0]["replace_max_buy_usd"] == pytest.approx(261.29)
    assert venue_cash["hyperliquid:USDC"]["locked_quote_usd"] == pytest.approx(261.20)

    s_3a = "\n".join(_format_market_prices_section(prices_and_trends))
    s_3b = "\n".join(_format_microstructure_section(microstructure, prices_and_trends))
    s_3c = "\n".join(
        _format_portfolio_section(
            {
                "venue_quote_cash": venue_cash,
                "tradable_positions": positions,
                "open_limit_orders": open_orders,
            },
            "crypto",
            max_usd=2000.0,
        )
    )
    assert "HYPEUSDC (sibling venue: HYPEUSD=$85.33): Price=$85.33" in s_3a
    assert "ob_mid=85.33" in s_3b
    assert "px=85.33" in s_3c
    assert "locked_base_qty=2" in s_3c
    assert "locked_quote_usd=$261.20" in s_3c
    assert "max_buy=$13.15, replace_max_buy=$261.29" in s_3c

    # 4. Macro Economic Calendar sensor in Section 1 (next_high_impact_event countdown + live macro headlines)

    # Monday 2026-11-02 15:20 EET is 13:20 UTC -> 10 minutes before 15:30 EET US Macro release window
    ts_1520_eet = datetime(2026, 11, 2, 13, 20, tzinfo=timezone.utc).timestamp()
    mc_1520 = resolve_macro_economic_calendar(
        now_ts=ts_1520_eet,
        breaking_news=[{"title": "US CPI inflation report and Jobless Claims preview ahead of Fed FOMC"}],
    )
    assert "15:30 EET in 10m" in mc_1520["next_high_impact_event"]
    assert "CPI" in mc_1520["next_high_impact_event"]
    assert mc_1520["detected_macro_headlines"] == [
        "US CPI inflation report and Jobless Claims preview ahead of Fed FOMC"
    ]
    sec1_lines = _format_macro_and_news_section(SimpleNamespace(macro_calendar=mc_1520, breaking_news=[]))
    sec1_text = "\n".join(sec1_lines)
    assert "- Macro Economic Calendar & Session Window:" in sec1_text
    assert 'next_high_impact_event="US CPI / PPI / NFP / Jobless Claims / Retail Sales (08:30 EST Release) at 15:30 EET in 10m"' in sec1_text


def test_top_of_hour_open_orders_cache_recovery_and_false_canceled_guard(tmp_path):
    """Verify open_orders/positions cache fallback, verified_open_venues guard against false CANCELED_OR_EXPIRED,
    same-symbol BUY+SELL resting order preservation, and Hyperliquid HYPEUSDC seeding when inst_map fails."""

    now_ts = 1793631619.0
    prices_and_trends = {
        "BTCUSDC": {"price": 76867.99, "trend": 0, "growth_coefficient": 0.0},
        "TAOUSDC": {"price": 225.70, "trend": 0, "growth_coefficient": 0.0},
        "HYPEUSD": {"price": 84.33, "trend": 0, "growth_coefficient": 0.0},
        "HYPEUSDC": {"price": 84.38, "trend": 0, "growth_coefficient": 0.0},
    }

    bin_btc = MagicMock(symbol="BTCUSDC", base="BTC", quote="USDC", provider_name="binance", params={})
    bin_btc._provider = MagicMock(free_balance=lambda a: 0.0005 if a == "BTC" else 2274.29)
    bin_btc.open_orders.return_value = [
        {"orderId": "10699014858", "clientOrderId": "AI_btc_buy", "side": "BUY", "type": "LIMIT", "price": "76620.0", "origQty": "0.01566", "executedQty": "0.0", "status": "NEW"}
    ]

    krk_hype = MagicMock(symbol="HYPEUSD", base="HYPE", quote="USD", provider_name="kraken", params={})
    krk_hype._provider = MagicMock(
        free_balance=lambda a: 0.597 if a == "HYPE" else 1384.61,
        usd_cash_breakdown=lambda: {"ZUSD": 27.99, "USDC": 1356.62},
    )
    krk_hype.open_orders.return_value = [
        {"orderId": "OWZ3YO-EKP5O-IPKB2Y", "side": "SELL", "type": "LIMIT", "price": "93.85", "origQty": "4.877", "executedQty": "0.0", "status": "OPEN"}
    ]

    known_ai_oids = {"10699014858", "OWZ3YO-EKP5O-IPKB2Y", "720911979", "720922115", "592351368110"}
    bcache_file = tmp_path / "state" / "venue_balances_state.json"
    bcache_file.parent.mkdir(parents=True, exist_ok=True)
    bcache_file.write_text("{}", encoding="utf-8")

    # 1. Initial healthy cycle populates venue_balances_state.json with balances, breakdown, positions, and open_orders
    verified_v1: set[str] = set()
    pos1, oo1, cash1, _ = harvest_tradable_positions_and_orders(
        {"BTCUSDC": bin_btc, "KRAKEN_HYPE": krk_hype},
        prices_and_trends,
        {},
        {},
        known_ai_order_ids=known_ai_oids,
        cache_dir=str(tmp_path),
        verified_open_venues=verified_v1,
    )
    assert verified_v1 == {"binance", "kraken"}
    assert len(oo1) == 2
    assert cash1["kraken:USD"]["breakdown"] == {"ZUSD": 27.99, "USDC": 1356.62}

    # 2. Simulate Kraken timeout on open_orders() and usd_cash_breakdown(): recovers from cache and marks kraken unverified
    krk_hype.open_orders.side_effect = RuntimeError("Kraken API timeout at :00")
    krk_hype._provider.usd_cash_breakdown.side_effect = RuntimeError("Kraken API timeout at :00")
    verified_v2: set[str] = set()
    pos2, oo2, cash2, _ = harvest_tradable_positions_and_orders(
        {"BTCUSDC": bin_btc, "KRAKEN_HYPE": krk_hype},
        prices_and_trends,
        {},
        {},
        known_ai_order_ids=known_ai_oids,
        cache_dir=str(tmp_path),
        verified_open_venues=verified_v2,
    )
    assert verified_v2 == {"binance"}
    assert any(o["order_id"] == "OWZ3YO-EKP5O-IPKB2Y" and o["actor"] == "AI" for o in oo2)
    assert cash2["kraken:USD"]["breakdown"] == {"ZUSD": 27.99, "USDC": 1356.62}

    # 3. Simulate total instrument load failure (inst_map={}) with allow_empty_inst_recovery=True
    verified_v3: set[str] = set()
    pos3, oo3, cash3, _ = harvest_tradable_positions_and_orders(
        {},
        prices_and_trends,
        {},
        {},
        known_ai_order_ids=known_ai_oids,
        cache_dir=str(tmp_path),
        verified_open_venues=verified_v3,
        allow_empty_inst_recovery=True,
    )
    assert verified_v3 == set()
    assert len(pos3) == 2
    assert len(oo3) == 2
    assert "binance:USDC" in cash3 and "kraken:USD" in cash3

    # 4. Even if open_orders=[] when verified_open_venues is empty, resting LIMIT orders >10m old are NEVER marked CANCELED_OR_EXPIRED
    intents = [
        {
            "intent_id": "i_krk_hype",
            "timestamp": now_ts - 260000.0,
            "decision": "SELL",
            "symbol": "HYPEUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 93.85,
            "suggested_notional_usd": 457.7,
            "status": "EXECUTED",
            "execution_payload": {"txid": ["OWZ3YO-EKP5O-IPKB2Y"], "descr": {"order": "sell"}},
        },
        *[
            {
                "intent_id": f"i_tao_cancel_{idx}",
                "timestamp": now_ts - 18000.0 + idx * 60.0,
                "decision": "SELL",
                "symbol": "TAOUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 238.80,
                "suggested_notional_usd": 500.0,
                "status": "EXECUTED",
                "execution_payload": {"orderId": f"72089000{idx}", "status": "NEW"},
            }
            for idx in range(7)
        ],
        {
            "intent_id": "i_tao_buy_active",
            "timestamp": now_ts - 12000.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 223.80,
            "suggested_notional_usd": 600.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "720911979", "status": "NEW", "price": "223.80", "origQty": "2.6809"},
        },
        {
            "intent_id": "i_tao_sell_active",
            "timestamp": now_ts - 9000.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 238.80,
            "suggested_notional_usd": 500.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "720922115", "status": "NEW", "price": "238.80", "origQty": "2.0938"},
        },
    ]
    unverified_summary = summarize_recent_ai_intents(
        intents, "crypto", now_ts, extract_intent_notional, recent_orders={}, open_orders=[], verified_open_venues=set()
    )
    assert all(item.get("venue_status") != "CANCELED_OR_EXPIRED" for item in unverified_summary)

    # 5. With live open_orders, both TAOUSDC BUY + SELL and older Kraken HYPEUSD SELL are carried in last_cycle_execution_status and recent_ai_intents
    live_open = [
        {"venue": "kraken", "symbol": "HYPEUSD", "side": "SELL", "price": 93.85, "order_id": "OWZ3YO-EKP5O-IPKB2Y", "status": "OPEN"},
        {"venue": "binance", "symbol": "TAOUSDC", "side": "BUY", "price": 223.80, "order_id": "720911979", "status": "NEW"},
        {"venue": "binance", "symbol": "TAOUSDC", "side": "SELL", "price": 238.80, "order_id": "720922115", "status": "NEW"},
    ]
    verified_summary = summarize_recent_ai_intents(
        intents,
        "crypto",
        now_ts,
        extract_intent_notional,
        recent_orders={},
        open_orders=live_open,
        verified_open_venues={"binance", "kraken"},
    )
    assert verified_summary[0]["order_id"] == "OWZ3YO-EKP5O-IPKB2Y"
    assert verified_summary[0]["venue_status"] == "OPEN"
    assert verified_summary[-2]["order_id"] == "720911979" and verified_summary[-2]["venue_status"] == "NEW"
    assert verified_summary[-1]["order_id"] == "720922115" and verified_summary[-1]["venue_status"] == "NEW"

    last_st = build_last_cycle_execution_status(
        intents,
        "crypto",
        now_ts,
        extract_intent_notional,
        recent_orders={},
        open_orders=live_open,
        verified_open_venues={"binance", "kraken"},
    )
    assert isinstance(last_st, list)
    assert [(x["venue"], x["symbol"], x["side"], x["status"]) for x in last_st] == [
        ("kraken", "HYPEUSD", "SELL", "OPEN_RESTING"),
        ("binance", "TAOUSDC", "BUY", "OPEN_RESTING"),
        ("binance", "TAOUSDC", "SELL", "OPEN_RESTING"),
    ]

    # 6. enrich_24h_and_microstructure seeds HYPEUSDC from hyperliquid/hl_bot.conf even if inst_by_sym is empty
    hl_dir = tmp_path / "hyperliquid"
    hl_dir.mkdir(parents=True, exist_ok=True)
    (hl_dir / "hl_bot.conf").write_text("HL_LIVE_ORDERS=true\nHL_SPOT_TOKEN=HYPE\n", encoding="utf-8")
    pt_hl = {"HYPEUSD": {"price": 84.33, "trend": 0, "growth_coefficient": 0.0}}
    micro_hl: dict = {}
    enrich_24h_and_microstructure(str(tmp_path), str(tmp_path), pt_hl, micro_hl, {}, {}, now_ts)
    assert "HYPEUSDC" in pt_hl
    assert pt_hl["HYPEUSDC"]["price"] == pytest.approx(84.33)

    # 7. _format_macro_and_news_section includes age=...m on Market Breadth line

    snap_mb = SimpleNamespace(
        fear_greed=None,
        market_breadth={
            "advance_ratio": 0.3582,
            "regime": "BEARISH_BREADTH",
            "median_change_pct": -0.52,
            "mean_change_pct": -1.12,
            "dispersion_std": 3.41,
            "advancing": 24,
            "total_symbols": 67,
            "top_gainers": [["TAOUSDC", 4.5]],
            "top_losers": [["ARBUSDC", -3.8]],
            "age_min": 2.4,
        },
        macro_benchmarks=None,
        macro_calendar=None,
        sentiment_advisor=None,
        geopolitical_threat=None,
        breaking_news=[],
    )
    sec2 = "\n".join(_format_macro_and_news_section(snap_mb))
    assert "Market Breadth: advance_ratio=0.3582," in sec2
    assert "age=2.4m" in sec2

    # 8. Reference microstructure with mid_price (e.g. ADAUSD) seeds prices_and_trends & liquidation clusters,
    #    and summarize_recent_ai_intents deduplicates superseded CANCELED_OR_EXPIRED intents per (venue, symbol, side)
    assert [x["order_id"] for x in verified_summary] == [
        "OWZ3YO-EKP5O-IPKB2Y",
        "720911979",
        "720922115",
    ]
    (tmp_path / "orderbook_depth_ADAUSD.json").write_text(
        json.dumps({"mid_price": 0.18775, "imbalance_ratio": 0.633, "bid_depth_usd": 152000, "ask_depth_usd": 88000, "spread_bps": 5.33}),
        encoding="utf-8",
    )
    (tmp_path / "derivatives_telemetry_ADAUSD.json").write_text(
        json.dumps({"funding_rate": 0.00004, "open_interest_usd": 36690601.0}),
        encoding="utf-8",
    )
    pt_ada = {"BTCUSDC": {"price": 85000.0, "trend": 0, "growth_coefficient": 0.0}}
    micro_ada: dict = {}
    enrich_24h_and_microstructure(str(tmp_path), str(tmp_path), pt_ada, micro_ada, {}, {}, now_ts)
    assert "ADAUSD" in pt_ada
    assert pt_ada["ADAUSD"]["price"] == pytest.approx(0.18775)
    assert "long_liq_px" in micro_ada["ADAUSD"]


def test_audited_executor_observe_only_locked_sell_qty_and_retry_filter(tmp_path):
    """Verify AuditedStrategyExecutor open_orders delegation, observe_only locked SELL qty reconciliation, and terminal AI retry filtering."""

    prov = SimpleNamespace(
        name="Kraken",
        free_hype=0.0617,
        open_rows=[{"side": "SELL", "qty": 4.876931, "price": 93.85}],
        pair_precision=lambda symbol: PairPrecision(price_decimals=2, volume_decimals=6, order_min=0.01, base_asset="HYPE"),
        free_balance=lambda asset: 0.0617 if asset == "HYPE" else 2000.0,
        open_orders=lambda symbol: [{"side": "SELL", "qty": 4.876931, "price": 93.85}],
        get_current_price=lambda symbol: 83.42,
        ohlc_closes=lambda symbol, interval_min: [83.0] * 35,
    )
    audited = AuditedStrategyExecutor(prov, venue="Kraken")
    assert audited._inner is prov
    assert len(audited.open_orders("HYPEUSD")) == 1

    params = StratParams.from_dict(StratParams._DEFAULT_DICT_FIELDS)
    init_state = {
        "cycle": 18,
        "qty": 0.0617,
        "cost": 0.0617 * 91.21,
        "spent": 0.0617 * 91.21,
        "dca_buys": 0,
        "entry_price": 91.21,
        "last_buy_price": 91.21,
        "orders": [],
    }
    strat = Strategy(
        audited,
        "HYPEUSD",
        params,
        dry_run=False,
        initial_state=init_state,
        state_dir=str(tmp_path),
        observe_only=True,
    )
    strat.step(83.42, timestamp=1793655000.0)
    assert strat.s["qty"] == pytest.approx(4.938631)
    assert strat.s["cost"] == pytest.approx(4.938631 * 91.21)
    assert strat.s["dca_buys"] == 0
    assert strat.s["last_buy_price"] == pytest.approx(91.21)

    # Subsequent tick keeps qty stable at free + locked without false BUY/SELL reconciliation
    strat.step(83.50, timestamp=1793655060.0)
    assert strat.s["qty"] == pytest.approx(4.938631)
    assert strat.s["dca_buys"] == 0

    # Portfolio collector restores cycle qty/cost when state file only had free_base, and preserves limit_px
    krk_cycles = {
        "HYPEUSD": {
            "qty": 0.0617,
            "cost_usd": 5.63,
            "avg_cost_px": 91.209992,
            "entry_price": 91.209992,
            "last_buy_price": 91.209992,
            "dca_buys": 0,
            "dd_pct": -8.54,
        }
    }
    positions = [
        {
            "venue": "kraken",
            "symbol": "HYPEUSD",
            "base": "HYPE",
            "quote": "USD",
            "price": 83.425,
            "free_base": 0.0617,
            "locked_base_qty": 4.876931,
            "free_quote": 2060.16,
        }
    ]
    harvest_recent_orders_and_enrich_positions(
        str(tmp_path),
        {},
        positions,
        {"HYPEUSD": {"price": 83.425}},
        krk_cycles,
        {},
        {},
    )
    assert krk_cycles["HYPEUSD"]["qty"] == pytest.approx(4.938631)
    assert krk_cycles["HYPEUSD"]["cost_usd"] == pytest.approx(450.45, abs=0.02)

    # Terminal AI intents in autonomous_trade_intents_state.json are filtered out of active_retry_queue
    (tmp_path / "autonomous_trade_intents_state.json").write_text(
        json.dumps([{"intent_id": "intent_1_dead", "status": "FAILED"}]),
        encoding="utf-8",
    )
    (tmp_path / "order_retry_queue.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "r1",
                        "intent_id": "intent_1_dead",
                        "provider_name": "kraken",
                        "symbol": "HYPEUSD",
                        "side": "BUY",
                        "qty": 9.81,
                        "requested_price": 81.5,
                        "lifecycle": "submit_pending",
                        "last_failure_reason": "response_without_order_id",
                    }
                ),
                json.dumps(
                    {
                        "id": "r2",
                        "intent_id": "bot_dca_1",
                        "provider_name": "binance",
                        "symbol": "TAOUSDC",
                        "side": "BUY",
                        "qty": 1.0,
                        "requested_price": 220.0,
                        "lifecycle": "pending",
                        "last_failure_reason": "trend_deferred",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runtime_st = harvest_bot_runtime_states(str(tmp_path), 1793655000.0)
    assert len(runtime_st["active_retry_queue"]) == 1
    assert runtime_st["active_retry_queue"][0]["symbol"] == "TAOUSDC"

    st_lim = build_last_cycle_execution_status(
        [
            {
                "timestamp": 1793652176.0,
                "decision": "SELL",
                "symbol": "ARBUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 0.1598,
                "reference_price": 0.155,
                "suggested_notional_usd": 600.0,
                "status": "EXECUTED",
                "execution_payload": {"orderId": "562352955", "status": "NEW"},
            }
        ],
        "crypto",
        1793652200.0,
        extract_intent_notional,
        open_orders=[{"venue": "binance", "symbol": "ARBUSDC", "side": "SELL", "order_id": "562352955", "price": 0.1598}],
    )
    assert st_lim["limit_px"] == pytest.approx(0.1598)
    assert st_lim["ref_px"] == pytest.approx(0.155)


def test_cross_market_telemetry_sparse_7d_t212_audit_submit_ts_and_no_qty_format(tmp_path):
    """Verify sparse 7d preference, cached T212 price seeding in crypto scope, T212 submit_accepted ts ordering across >500 audit lines, and clean Last SELL formatting when qty is None."""

    cache_dir = tmp_path / "cachedb"
    prices_dir = cache_dir / "prices"
    state_dir = cache_dir / "state"
    t212_dir = tmp_path / "statedb" / "bots" / "t212"
    audit_dir = tmp_path / "logger" / "execution_audit"
    for d in (prices_dir, state_dir, t212_dir, audit_dir):
        d.mkdir(parents=True, exist_ok=True)

    now_s = 1_793_655_000.0
    now_ms = int(now_s * 1000)

    # 1. load_symbol_price_series prefers cache_sparse_price_<SYM>.jsonl for 7d when 24h series is >= 18h
    (prices_dir / "cache_24_price_HYPEUSD.json").write_text(
        json.dumps({"items": {"HYPEUSD": [[now_ms - 20 * 3600_000, 82.0], [now_ms, 84.5]]}}),
        encoding="utf-8",
    )
    # 365_price only has recent 2-day points starting at 90.0 (-6.1%), while sparse_price has full 7-day starting at 78.0 (+8.3%)
    (prices_dir / "cache_365_price_HYPEUSD.jsonl").write_text(
        "\n".join([
            json.dumps({"s": "HYPEUSD", "i": [now_ms - 2 * 86400_000, 90.0]}),
            json.dumps({"s": "HYPEUSD", "i": [now_ms, 84.5]}),
        ]) + "\n",
        encoding="utf-8",
    )
    (prices_dir / "cache_sparse_price_HYPEUSD.jsonl").write_text(
        "\n".join([
            json.dumps({"s": "HYPEUSD", "i": [now_ms - 6 * 86400_000, 78.0]}),
            json.dumps({"s": "HYPEUSD", "i": [now_ms, 84.5]}),
        ]) + "\n",
        encoding="utf-8",
    )
    _, vals_7d = load_symbol_price_series(str(cache_dir), "HYPEUSDC")
    assert vals_7d[0] == pytest.approx(78.0)
    assert vals_7d[-1] == pytest.approx(84.5)

    # 2. enrich_24h_and_microstructure seeds T212 state tickers from venue_balances_state.json when inst_by_sym is crypto-only
    (t212_dir / ".state_NVDA_US_EQ.json").write_text(json.dumps({"qty": 2.33, "cost": 480.46}), encoding="utf-8")
    (state_dir / "venue_balances_state.json").write_text(
        json.dumps({"pos:t212:NVDA_US_EQ": {"symbol": "NVDA_US_EQ", "price": 202.54}}),
        encoding="utf-8",
    )
    pt_map = {}
    enrich_24h_and_microstructure(str(cache_dir), str(tmp_path), pt_map, {}, {}, {}, now_s)
    assert pt_map["NVDA_US_EQ"]["price"] == pytest.approx(202.54)

    # 3. harvest_recent_orders_and_enrich_positions reads >500 audit lines and orders T212 fills by submit_accepted ts
    audit_lines = [
        json.dumps({"ts": now_s - 3600, "event": "submit_accepted", "venue": "t212", "symbol": "SPCX_US_EQ", "side": "buy", "order_id": "OID_SPCX_EARLY", "price": 138.01}),
        json.dumps({"ts": now_s - 3590, "event": "order_terminal", "venue": "t212", "symbol": "SPCX_US_EQ", "side": "buy", "order_id": "OID_SPCX_EARLY", "cost": 28.9821, "filled_qty": 0.21}),
        json.dumps({"ts": now_s - 3000, "event": "submit_accepted", "venue": "t212", "symbol": "NVDA_US_EQ", "side": "buy", "order_id": "OID_NVDA_1", "price": 203.66}),
        json.dumps({"ts": now_s - 2000, "event": "submit_accepted", "venue": "t212", "symbol": "NVDA_US_EQ", "side": "buy", "order_id": "OID_NVDA_2", "price": 203.99}),
        json.dumps({"ts": now_s - 1990, "event": "order_terminal", "venue": "t212", "symbol": "NVDA_US_EQ", "side": "buy", "order_id": "OID_NVDA_2", "cost": 28.5586, "filled_qty": 0.14}),
    ]
    # Add 520 non-T212 noise lines so early T212 fills sit >500 lines from the tail
    for i in range(520):
        audit_lines.append(json.dumps({"ts": now_s - 1000 + i, "event": "order_status", "venue": "binance", "symbol": "BTCUSDC"}))
    # OID_NVDA_1 terminal arrives at the very end after status_error backoff
    audit_lines.append(json.dumps({"ts": now_s - 10, "event": "order_terminal", "venue": "t212", "symbol": "NVDA_US_EQ", "side": "buy", "order_id": "OID_NVDA_1", "cost": 28.5124, "filled_qty": 0.14}))
    (audit_dir / "execution_audit_2026-11-02.jsonl").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    ro = harvest_recent_orders_and_enrich_positions(
        str(cache_dir), {}, [], {"SPCX_US_EQ": {"price": 137.05}, "NVDA_US_EQ": {"price": 202.54}}, {}, {}, {}
    )
    assert ro["SPCX_US_EQ"]["last_buy"]["price"] == pytest.approx(138.01)
    assert ro["NVDA_US_EQ"]["last_buy"]["price"] == pytest.approx(203.99)

    # 4. _format_recent_order_line omits dangling '@ ' when qty is None
    line_fmt = _format_recent_order_line(
        "NVDA_US_EQ",
        {
            "last_action_side": "BUY",
            "last_action_actor": "AI",
            "last_buy": {"qty": 0.14, "price": 203.99, "ts_ms": now_ms - 3600_000, "actor": "AI"},
            "last_sell": {"qty": None, "price": 239.99, "ts_ms": now_ms - 7200_000, "actor": "BOT"},
        },
        now_ms,
    )
    assert "Last BUY=0.14 @ 203.99" in line_fmt
    assert "Last SELL=239.99 (age=2.0h, by=BOT)" in line_fmt
    assert "Last SELL=@" not in line_fmt


def test_harvest_heartbeats_and_state_files_supports_mtime_rtrade_heartbeat_and_resource_watchdog_state(tmp_path):

    cache_dir = tmp_path / "cachedb"
    hb_dir = cache_dir / "system" / "heartbeat"
    hb_dir.mkdir(parents=True, exist_ok=True)
    now_ts = 1_800_000_000.0

    # 1. JSON heartbeats + mtime-touched rtrade.heartbeat in subdomain directory (including explicit read_json_recovering)
    (hb_dir / "macro_analyzer.heartbeat").write_text(json.dumps({"status": "alive", "ts": now_ts}), encoding="utf-8")
    rtrade_hb = hb_dir / "rtrade.heartbeat"
    rtrade_hb.write_text("", encoding="utf-8")
    os.utime(rtrade_hb, (now_ts - 12.0, now_ts - 12.0))

    # 2. Active os_resources_watchdog_state.json in canonical statedb/system/
    rw_state = tmp_path / "statedb" / "system" / "os_resources_watchdog_state.json"
    rw_state.parent.mkdir(parents=True, exist_ok=True)
    rw_state.write_text(json.dumps({"ts": now_ts}), encoding="utf-8")
    os.utime(rw_state, (now_ts - 60.0, now_ts - 60.0))

    active_hb, state_files = harvest_heartbeats_and_state_files(str(cache_dir), str(tmp_path), now_ts, read_json_recovering)
    assert "macro_analyzer.heartbeat" in active_hb
    assert "rtrade.heartbeat" in active_hb
    assert active_hb["rtrade.heartbeat"]["status"] == "alive"
    assert active_hb["rtrade.heartbeat"]["age_seconds"] == pytest.approx(12.0, abs=1.0)
    assert "os_resources_watchdog_state.json" in state_files
    assert state_files["os_resources_watchdog_state.json"]["age_hours"] == pytest.approx(60.0 / 3600.0, abs=1e-3)

    # 3. Stale rtrade.heartbeat (>300s) is excluded from active_heartbeats
    os.utime(rtrade_hb, (now_ts - 600.0, now_ts - 600.0))
    active_hb_stale, _ = harvest_heartbeats_and_state_files(str(cache_dir), str(tmp_path), now_ts)
    assert "rtrade.heartbeat" not in active_hb_stale


def test_harvest_bot_runtime_states_awaiting_cancel_and_pretrade_ai_intent_fills(tmp_path):

    cache_dir = tmp_path / "cachedb"
    (cache_dir / "orders").mkdir(parents=True, exist_ok=True)
    (cache_dir / "state").mkdir(parents=True, exist_ok=True)
    now_ts = 1_800_000_000.0

    # 1. awaiting_cancel and non-failure deferred records remain visible in active_retry_queue
    retry_records = [
        {
            "id": "r1",
            "provider_name": "kraken",
            "symbol": "HYPEUSD",
            "side": "BUY",
            "qty": 5.0,
            "requested_price": 32.0,
            "kind": "monitor_order_replace",
            "attempts": 0,
            "created_ts": now_ts - 7200.0,
            "ttl_started_ts": now_ts - 7200.0,
            "expires_at_ts": now_ts - 60.0,
            "lifecycle": "awaiting_cancel",
            "replaces_order_id": "O-OLD-1",
            "replaces_original_qty": 5.0,
        },
        {
            "id": "r2",
            "provider_name": "binance",
            "symbol": "TAOUSDC",
            "side": "BUY",
            "qty": 0.25,
            "requested_price": 230.0,
            "kind": "trend_signal",
            "attempts": 0,
            "created_ts": now_ts - 60.0,
            "ttl_started_ts": now_ts - 60.0,
            "last_failure_reason": "trend_deferred",
        },
    ]
    (cache_dir / "orders" / "order_retry_queue.jsonl").write_text(
        "\n".join(json.dumps(r) for r in retry_records) + "\n",
        encoding="utf-8",
    )
    runtime_st = harvest_bot_runtime_states(str(cache_dir), now_ts)
    active_q = runtime_st.get("active_retry_queue", [])
    assert len(active_q) == 2
    assert {item["symbol"] for item in active_q} == {"HYPEUSD", "TAOUSDC"}

    # 2. collect_pretrade_telemetry attributes Kraken fill to AI via ai_intents when order_id differs
    (cache_dir / "state" / "autonomous_trade_intents_state.json").write_text(
        json.dumps([
            {
                "intent_id": "ai-krk-1",
                "status": "EXECUTED",
                "venue": "kraken",
                "symbol": "HYPEUSD",
                "decision": "BUY",
                "order_type": "MARKET",
                "timestamp": now_ts - 30.0,
                "execution_payload": {"order_id": "O-SUB-1", "executed_qty": 2.0},
            }
        ]),
        encoding="utf-8",
    )
    (cache_dir / "orders" / "cache_trade_kraken.json").write_text(
        json.dumps({
            "items": {
                "HYPEUSD": [
                    {
                        "symbol": "HYPEUSD",
                        "ordertxid": "T-FILL-999",
                        "side": "buy",
                        "price": 33.5,
                        "vol_exec": 2.0,
                        "time": now_ts - 28.0,
                    }
                ]
            }
        }),
        encoding="utf-8",
    )
    telem = collect_pretrade_telemetry("HYPEUSD", cachedb_dir=str(cache_dir))
    assert "by=AI" in telem.get("Recent Venue Fills", "")


def test_symbol_less_order_cross_symbol_isolation_and_audit_dedup_and_kraken_cancel_fallback(tmp_path, monkeypatch):
    """Verify:
    1. Symbol-less order rows in cache_order.json do not inherit AI attribution from another symbol's MARKET intent.
    2. Multi-fill Kraken AI limit order (split across two Ledger trade IDs) is attributed to AI when summed qty matches.
    3. Duplicate order_terminal / order_terminal_retry records in execution_audit_*.jsonl are deduplicated (not doubled)
       and used as fallback in collect_pretrade_telemetry for T212 / Hyperliquid.
    4. KrakenProvider.cancel_order_by_id uses _query_with_bot_fallback when primary client fails with permission/nonce error.
    """

    now_ts = 1793650000.0
    now_ms = int(now_ts * 1000)

    # 1. Symbol-less BTCUSDC order in cache_order.json must NOT match ARBUSDC AI MARKET intent
    arb_ai_intents = [
        {
            "intent_id": "ai-arb-mkt",
            "status": "EXECUTED",
            "venue": "binance",
            "symbol": "ARBUSDC",
            "decision": "BUY",
            "order_type": "MARKET",
            "timestamp": now_ts - 15.0,
            "execution_payload": {"order_id": "999001", "executed_qty": 500.0},
        }
    ]
    btc_orders_no_symbol = [
        {
            "orderId": 123456,
            "price": 68500.0,
            "quantity": 0.005,
            "timestamp": now_ms - 10000,
            "side": "BUY",
        }
    ]
    btc_fills = extract_symbol_recent_fills(
        btc_orders_no_symbol,
        ai_intents=arb_ai_intents,
        symbol="BTCUSDC",
    )
    assert btc_fills is not None
    assert btc_fills["last_action_actor"] == "BOT"
    assert btc_fills["last_buy"]["actor"] == "BOT"

    # 2. Multi-fill Kraken AI limit order across two Ledger trade IDs (T-PART-1 + T-PART-2) summing to intent qty
    eth_ai_intents = [
        {
            "intent_id": "ai-eth-lmt",
            "status": "EXECUTED",
            "venue": "kraken",
            "symbol": "ETHUSD",
            "decision": "BUY",
            "order_type": "LIMIT",
            "timestamp": now_ts - 120.0,
            "execution_payload": {"order_id": "O-ETH-LIMIT-1", "executed_qty": 0.0446},
        }
    ]
    eth_ledger_fills = [
        {
            "symbol": "ETHUSD",
            "id": "T-PART-1",
            "orderId": "T-PART-1",
            "price": 2131.69,
            "qty": 0.0200,
            "timestamp": int((now_ts - 115.0) * 1000),
            "side": "BUY",
        },
        {
            "symbol": "ETHUSD",
            "id": "T-PART-2",
            "orderId": "T-PART-2",
            "price": 2131.69,
            "qty": 0.0246,
            "timestamp": int((now_ts - 114.0) * 1000),
            "side": "BUY",
        },
    ]
    eth_fills = extract_symbol_recent_fills(eth_ledger_fills, ai_intents=eth_ai_intents, symbol="ETHUSD")
    assert eth_fills is not None
    assert eth_fills["last_action_actor"] == "AI"
    assert eth_fills["last_buy"]["actor"] == "AI"
    assert all(b["actor"] == "AI" for b in eth_fills["recent_buys"])

    # 3. Duplicate order_terminal + order_terminal_retry in execution_audit_*.jsonl are deduplicated and visible in pretrade telemetry
    cache_dir = tmp_path / "cachedb"
    (cache_dir / "orders").mkdir(parents=True, exist_ok=True)
    (cache_dir / "state").mkdir(parents=True, exist_ok=True)
    audit_dir = tmp_path / "logger" / "execution_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    (cache_dir / "state" / "autonomous_trade_intents_state.json").write_text(
        json.dumps([
            {
                "intent_id": "ai-t212-1",
                "status": "EXECUTED",
                "venue": "t212",
                "symbol": "NVDA_US_EQ",
                "decision": "BUY",
                "order_type": "LIMIT",
                "timestamp": now_ts - 60.0,
                "execution_payload": {"order_id": "T212-OID-77", "executed_qty": 1.5},
            }
        ]),
        encoding="utf-8",
    )
    audit_records = [
        {
            "ts": now_ts - 59.0,
            "event": "submit_accepted",
            "venue": "t212",
            "symbol": "NVDA_US_EQ",
            "side": "BUY",
            "order_id": "T212-OID-77",
        },
        {
            "ts": now_ts - 50.0,
            "event": "order_terminal",
            "venue": "t212",
            "symbol": "NVDA_US_EQ",
            "side": "BUY",
            "order_id": "T212-OID-77",
            "filled_qty": 1.5,
            "price": 140.0,
        },
        {
            "ts": now_ts - 45.0,
            "event": "order_terminal_retry",
            "venue": "t212",
            "symbol": "NVDA_US_EQ",
            "side": "BUY",
            "order_id": "T212-OID-77",
            "filled_qty": 1.5,
            "price": 140.0,
        },
    ]
    (audit_dir / "execution_audit_2026-11-03.jsonl").write_text(
        "\n".join(json.dumps(r) for r in audit_records) + "\n",
        encoding="utf-8",
    )

    ro_t212 = harvest_recent_orders_and_enrich_positions(
        str(cache_dir), {}, [], {}, {}, {}, {}, known_ai_order_ids={"T212-OID-77"}
    )
    assert "NVDA_US_EQ" in ro_t212
    assert ro_t212["NVDA_US_EQ"]["last_buy"]["qty"] == pytest.approx(1.5)
    assert ro_t212["NVDA_US_EQ"]["last_buy"]["actor"] == "AI"

    t212_telem = collect_pretrade_telemetry("NVDA_US_EQ", cachedb_dir=str(cache_dir))
    assert "Last BUY=1.5 @ 140.0 (by=AI)" in t212_telem.get("Recent Venue Fills", "")

    # 4. KrakenProvider.cancel_order_by_id falls back to BOT client on permission error
    cancelled_ids = []
    fb_cli = SimpleNamespace(cancel_order=lambda order_id: cancelled_ids.append(order_id) or {"count": 1})
    prov = KrakenProvider(
        client=SimpleNamespace(
            cancel_order=lambda _order_id: (_ for _ in ()).throw(RuntimeError("Kraken error: EGeneral:Permission denied"))
        )
    )
    monkeypatch.setattr(prov, "_order_query_fallback_client", lambda: fb_cli)
    prov.cancel_order("TAOUSD", "O-CANCEL-ME-1")
    assert cancelled_ids == ["O-CANCEL-ME-1"]


def test_iteration51_long_trend_freshness_neutral_override_and_parse_rss_valid_keywords(tmp_path):
    """Verify:
    1. enrich_cross_venue_trends respects an explicit neutral (None) or newer timestamp in priceanalysis.json
       over a stale 10-minute-old entry in cache_long_trend.json, and stops on a trailing None in long_items.
    2. NewsFeedCollector.parse_rss_xml filters emerging_terms through filter_valid_severity_keywords so
       non-stem neighbor bigrams (like 'intel stock') are not attached to matched_keywords.
    """

    # 1a. Explicit None in fresher priceanalysis.json overrides stale cache_long_trend.json entry
    prices_and_trends = {
        "BTCUSDC": {"price": 77500.0, "long_trend_dir": "down", "long_trend_hours": 100.0, "long_trend_est_rem_hours": 50.0},
        "XBTUSDC": {"price": 77500.0},
        "ETHUSDC": {"price": 2350.0},
        "SOLUSDC": {"price": 152.0},
    }
    long_items = {
        "timestamp": 1793678092,
        "items": {
            "BTCUSDC": [{"direction": "down", "duration_seconds": 360000.0, "timestamp": 1793678000}],
            "ETHUSDC": [{"direction": "down", "duration_seconds": 360000.0, "timestamp": 1793678000}],
            "SOLUSDC": [{"direction": "up", "duration_seconds": 180000.0, "timestamp": 1793678000}, None],
        },
    }
    priceanalysis_data = {
        "timestamp": 1793678598,
        "items": {
            "BTCUSDC": None,
            "ETHUSDC": {
                "direction": "down",
                "duration_seconds": 396000.0,
                "estimated_future_hours": 55.0,
                "timestamp": 1793678598,
            },
        },
    }
    enrich_cross_venue_trends(prices_and_trends, {}, {}, long_items, priceanalysis_data, {}, {})

    assert "long_trend_dir" not in prices_and_trends["BTCUSDC"]
    assert "long_trend_hours" not in prices_and_trends["BTCUSDC"]
    assert "long_trend_est_rem_hours" not in prices_and_trends["BTCUSDC"]
    assert "long_trend_dir" not in prices_and_trends["XBTUSDC"]
    assert "long_trend_dir" not in prices_and_trends["SOLUSDC"]
    assert prices_and_trends["ETHUSDC"]["long_trend_dir"] == "down"
    assert prices_and_trends["ETHUSDC"]["long_trend_hours"] == pytest.approx(110.0)
    assert prices_and_trends["ETHUSDC"]["long_trend_est_rem_hours"] == pytest.approx(55.0)

    # 2. parse_rss_xml filters out non-stem neighbor bigrams ('intel stock') from matched_keywords
    t0 = 1_793_678_000.0
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>News</title>
  <item>
    <title>Intel stock plunges 28% on weak outlook</title>
    <pubDate>Tue, 03 Nov 2026 04:00:00 GMT</pubDate>
    <source>Reuters</source>
  </item>
  <item>
    <title>Intel stock collapse triggers tech selloff</title>
    <pubDate>Tue, 03 Nov 2026 04:05:00 GMT</pubDate>
    <source>Bloomberg</source>
  </item>
</channel></rss>"""
    snap = NewsFeedCollector.parse_rss_xml(rss_xml, now_ts=t0, cache_dir=str(tmp_path))
    assert snap is not None
    for hl in snap.headlines:
        assert "intel stock" not in hl.matched_keywords


def test_harvest_log_anomalies_ignores_supervisor_gated_ntfy_and_patch_rollback_preserves_uncommitted(tmp_path, monkeypatch):

    log_dir = tmp_path / "logger"
    log_dir.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    reconciler_log = log_dir / "autonomous_ai_reconciler_2026-11-03.log"
    reconciler_log.write_text(
        f"{now_str} [INFO] Supervisor ntfy gated by common policy (buffered_for_bulk): 🚨 [auto_technical_repair] ERROR Issues: 1 | Actions: 0\n"
        f"{now_str} [INFO] [SHADOW WOULD EXECUTE] Venue/fleet action RESTART_BOT for kraken_bot (fleet): Exception in poll\n"
        f"{now_str} [INFO] [ENFORCE ATTEMPTING PATCH] Applying self-healing patch on foo.py: fix RuntimeError\n",
        encoding="utf-8",
    )
    summary = harvest_log_anomalies_from_dirs([str(log_dir)], lookback_hours=1.0)
    assert summary.error_count == 0
    assert summary.critical_events == []
    assert summary.persistent_errors == []

    # Verify apply_code_patch_safely restores exact pre-patch content via atomic_write_text without running git checkout --
    target_py = tmp_path / "sample_mod.py"
    original_uncommitted = "VALUE = 42  # uncommitted local edit\n"
    target_py.write_text(original_uncommitted, encoding="utf-8")

    git_calls = []

    def _fake_run(cmd, *args, **kwargs):
        git_calls.append(list(cmd))
        return SimpleNamespace(returncode=1, stdout="", stderr="failed test")

    monkeypatch.setattr("orchestratorOS.lib.technical_repair_ssot.subprocess.run", _fake_run)
    ok = apply_code_patch_safely(
        target_file="sample_mod.py",
        search_block="VALUE = 42",
        replace_block="VALUE = 99",
        rationale="test rollback",
        workspace_dir=str(tmp_path),
    )
    assert ok is False
    assert target_py.read_text(encoding="utf-8") == original_uncommitted
    assert not any(c[:2] == ["git", "checkout"] for c in git_calls)


def test_audit_remediations_a_through_g_and_crypto_completeness(tmp_path, monkeypatch):
    """Verify Audit Remediations A-G and Section 3 (HYPEUSDC/HYPEUSD native L1 telemetry & ETH/BTC + BTCDOM rotation)."""

    # --- A. Kraken Partial Sell Reconciliation Preserves Remaining Cycle Qty & Cost ---
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    entry_ts_s = 1793369007.4793
    sell_ts_ms = int((entry_ts_s + 350000.0) * 1000)

    fake_krk_prov = SimpleNamespace(
        name="kraken",
        recent_orders=lambda symbol, limit=10: [
            {
                "id": "OBUY-INIT-1",
                "side": "BUY",
                "price": 91.209992,
                "executedQty": 2.835368,
                "status": "CLOSED",
                "time": int(entry_ts_s * 1000),
            },
            {
                "id": "OSELL-PART-2",
                "side": "SELL",
                "price": 87.12,
                "executedQty": 2.295092,
                "status": "CLOSED",
                "time": sell_ts_ms,
                "clientOrderId": "AI_intent_1793719000_sell_hypeusd",
            },
        ],
    )
    inst_map = {"kraken:HYPEUSD": SimpleNamespace(_provider=fake_krk_prov, provider_name="kraken")}
    tradable_positions = [
        {
            "venue": "kraken",
            "symbol": "HYPEUSD",
            "base": "HYPE",
            "quote": "USD",
            "free_base": 0.540276,
            "free_quote": 2861.30,
            "price": 86.25,
            "value_usd": 46.60,
        }
    ]
    prices_and_trends = {"HYPEUSD": {"price": 86.25, "trend": 0, "growth_coefficient": 0.0}}
    kraken_cycles = {
        "HYPEUSD": {
            "qty": 0.540276,
            "cost_usd": 49.28,
            "avg_cost_px": 91.209992,
            "entry_price": 91.209992,
            "last_buy_price": 91.209992,
            "last_sell_price": 87.12,
            "dca_buys": 0,
            "dd_pct": -5.44,
            "entry_ts": entry_ts_s,
            "last_sell_ts": sell_ts_ms / 1000.0,
        }
    }
    harvest_recent_orders_and_enrich_positions(
        str(cache_dir),
        inst_map,
        tradable_positions,
        prices_and_trends,
        kraken_cycles,
        {},
        {},
        known_ai_order_ids={"OSELL-PART-2"},
    )
    assert kraken_cycles["HYPEUSD"]["qty"] == pytest.approx(0.540276)
    assert kraken_cycles["HYPEUSD"]["cost_usd"] == pytest.approx(49.28)
    assert kraken_cycles["HYPEUSD"]["avg_cost_px"] == pytest.approx(91.209992)
    assert tradable_positions[0]["active_avg_buy_px"] == pytest.approx(91.209992)

    # --- B & D. Neutral Long Trend + Weibull Stats and vp_source=TPO|REAL_VOL in Section 3A ---
    vp_tpo = compute_volume_profile_metrics([[1000 + i * 1000, 100.0 + (i % 5)] for i in range(20)])
    assert vp_tpo.get("vp_source") == "TPO"
    vp_real = compute_volume_profile_metrics([[1000 + i * 1000, 100.0 + (i % 5), 15.0 + i] for i in range(20)])
    assert vp_real.get("vp_source") == "REAL_VOL"

    s_ohlc = ClosedPriceSeries.from_raw_candles(
        [
            [1700000000000, "100.0", "101.0", "99.0", "100.5", "42.5"],
            [1700000300000, "100.5", "102.0", "100.0", "101.0", "10.0"],
        ],
        5,
        lambda r: float(r[4]),
        lambda r: float(r[0]),
        vol_getter=lambda r: float(r[5]),
    )
    assert s_ohlc.volumes == (42.5,)

    pt_b = {"BTCUSDC": {"price": 78000.0, "trend": 0, "growth_coefficient": 0.0, **vp_real}}
    enrich_cross_venue_trends(
        pt_b,
        trends_data={},
        kalman_data={},
        long_items={"BTCUSDC": None},
        priceanalysis_data={"items": {"BTCUSDC": None}, "timestamp": 1793700000.0},
        t_trend_map={"BTCUSDC": {"median_d": 3.0, "p90_d": 6.5}},
        watcher_price_items={},
    )
    assert pt_b["BTCUSDC"].get("long_trend_neutral") is True
    assert pt_b["BTCUSDC"].get("weibull_median_d") == 3.0
    sec_3a = "\n".join(_format_market_prices_section(pt_b))
    assert "long_trend=NEUTRAL(med_d=3.0d/p90=6.5d)" in sec_3a
    assert "vp_source=REAL_VOL" in sec_3a

    # --- E & 3.2. Macro Sentiment Advisor Live Flow Override & Market Breadth ETH/BTC + BTCDOM ---
    tickers = [
        {"symbol": "BTCUSDT", "lastPrice": "78000.0", "priceChangePercent": "1.20", "quoteVolume": "500000000"},
        {"symbol": "ETHUSDT", "lastPrice": "2730.0", "priceChangePercent": "3.50", "quoteVolume": "250000000"},
        {"symbol": "SOLUSDT", "lastPrice": "180.0", "priceChangePercent": "4.10", "quoteVolume": "150000000"},
        {"symbol": "TAOUSDT", "lastPrice": "235.0", "priceChangePercent": "5.20", "quoteVolume": "50000000"},
        {"symbol": "ARBUSDT", "lastPrice": "0.165", "priceChangePercent": "2.80", "quoteVolume": "30000000"},
        {"symbol": "ADAUSDT", "lastPrice": "0.195", "priceChangePercent": "1.90", "quoteVolume": "20000000"},
    ]
    mb_snap = MarketBreadthCollector(min_volume_usd=1_000_000.0).parse_tickers(tickers)
    assert mb_snap is not None
    assert mb_snap.eth_btc_ratio == pytest.approx(2730.0 / 78000.0, rel=1e-4)
    assert mb_snap.btc_vol_share_pct == pytest.approx(50.0)
    assert mb_snap.alt_vol_share_pct == pytest.approx(25.0)
    assert mb_snap.rotation_regime == "ETH_OUTPERFORMING"

    cached_adv = SimpleNamespace(ts=1000.0, is_fallback=False, market_bias="DEFENSIVE", recommended_action="TRIM_PROFITS")
    itv_sec, itv_reason = compute_dynamic_sentiment_interval(
        base_interval_sec=1800.0,
        last_eval_ts=1000.0,
        now_ts=1600.0,
        cached_assessment=cached_adv,
        btc_taker_ratio=1.74,
        prev_btc_taker_ratio=0.45,
    )
    assert itv_sec <= 300.0
    assert "btc_whale_flow_regime_flip" in itv_reason

    snap_macro = SimpleNamespace(
        fear_greed=None,
        market_breadth={
            "advance_ratio": mb_snap.advance_ratio,
            "regime": mb_snap.regime,
            "median_change_pct": mb_snap.median_change_pct,
            "mean_change_pct": mb_snap.mean_change_pct,
            "dispersion_std": mb_snap.dispersion_std,
            "advancing": mb_snap.advancing_count,
            "total_symbols": mb_snap.total_count,
            "eth_btc_ratio": mb_snap.eth_btc_ratio,
            "eth_btc_chg_24h_pct": mb_snap.eth_btc_chg_24h_pct,
            "eth_price": mb_snap.eth_price,
            "eth_chg_24h_pct": mb_snap.eth_chg_24h_pct,
            "btc_vol_share_pct": mb_snap.btc_vol_share_pct,
            "alt_vol_share_pct": mb_snap.alt_vol_share_pct,
            "rotation_regime": mb_snap.rotation_regime,
        },
        sentiment_advisor={
            "market_bias": "DEFENSIVE",
            "risk_level": "HIGH",
            "recommended_action": "TRIM_PROFITS",
            "confidence": 0.82,
            "age_min": 36.4,
            "summary": "Prior bearish flow",
            "live_flow_divergence": "STALE_ADVISOR_BULLISH_REVERSAL(live_btc_taker_ratio=1.7456, cvd_15m=+$26,570,000)",
        },
        geopolitical_threat=None,
        macro_benchmarks=None,
        breaking_news=[],
    )
    sec_1 = "\n".join(_format_macro_and_news_section(snap_macro))
    assert "ETH/BTC=" in sec_1
    assert "BTC_vol_share=50.0%" in sec_1
    assert "Alt_vol_share=25.0%" in sec_1
    assert "live_btc_flow_delta=(live_btc_taker_ratio=1.7456, cvd_15m=+$26,570,000)" in sec_1

    # --- F. Open LIMIT Order Age Normalization ---
    now_oo = 1793652348.0
    norm_orders = _normalize_open_orders_list(
        [
            {
                "id": "101",
                "side": "SELL",
                "price": 79000.0,
                "origQty": 0.01,
                "executedQty": 0.0,
                "status": "NEW",
                "clientOrderId": "AI_intent_1793651508_sell_btcusdc",
            },
            {
                "id": "OWZ3YO-1",
                "side": "SELL",
                "price": 93.85,
                "origQty": 4.87,
                "executedQty": 0.0,
                "status": "NEW",
                "clientOrderId": "7a1312da8cc631eb9d091260fdf540bb",
            },
        ],
        "kraken",
        "HYPEUSD",
        {"101", "OWZ3YO-1"},
        now_ts=now_oo,
        order_ts_map={"OWZ3YO-1": now_oo - 3600.0},
    )
    assert len(norm_orders) == 2
    assert norm_orders[0]["age_min"] == pytest.approx(14.0, abs=0.2)
    assert norm_orders[0]["age"] == "14.0m"
    assert norm_orders[1]["age_min"] == pytest.approx(60.0, abs=0.2)
    assert norm_orders[1]["age"] == "1.0h"

    # --- G & 3.1. Rolling Microstructure Cycle Delta, Distinct HYPEUSDC vs HYPEUSD in 3B, and Portfolio Age ---
    micro_g = {
        "HYPEUSDC": {
            "ob_imbalance": 0.55,
            "bid_depth_usd": 320000.0,
            "ask_depth_usd": 260000.0,
            "best_bid": 86.40,
            "best_ask": 86.42,
            "ob_mid_price": 86.41,
            "whale_long_pct": 0.68,
            "taker_buy_sell_ratio": 1.25,
            "taker_buy_vol_usd": 2500000.0,
            "taker_sell_vol_usd": 2000000.0,
            "oi_usd": 380000000.0,
            "funding_rate": 0.0000125,
        },
        "HYPEUSD": {
            "ob_imbalance": 0.42,
            "bid_depth_usd": 18000.0,
            "ask_depth_usd": 25000.0,
            "best_bid": 86.35,
            "best_ask": 86.45,
            "ob_mid_price": 86.40,
        },
    }
    pt_g = {
        "HYPEUSDC": {"price": 86.41, "chg_15m_pct": 0.25},
        "HYPEUSD": {"price": 86.40, "chg_15m_pct": 0.20},
    }
    hist_g: dict[str, Any] = {}
    sync_sibling_symbol_telemetry(pt_g, micro_g, now_ts=1000.0, cycle_history=hist_g)
    micro_g["HYPEUSDC"]["ob_imbalance"] = 0.64
    micro_g["HYPEUSDC"]["cvd_15m_usd"] = 850000.0
    micro_g["HYPEUSDC"]["taker_buy_vol_usd"] = 2850000.0
    micro_g["HYPEUSDC"]["taker_sell_vol_usd"] = 2000000.0
    sync_sibling_symbol_telemetry(pt_g, micro_g, now_ts=1600.0, cycle_history=hist_g)
    assert "cycle_delta" in micro_g["HYPEUSDC"]
    sec_3b = "\n".join(_format_microstructure_section(micro_g, pt_g))
    assert "* HYPEUSDC:" in sec_3b
    assert "* HYPEUSD:" in sec_3b
    assert "cycle_delta(" in sec_3b

    # Verify Hyperliquid L1 l2Book & metaAndAssetCtxs collectors for HYPEUSDC
    ob_col = OrderbookDepthCollector(cache_dir=str(cache_dir), cache_ttl_sec=0.0, disk_ttl_sec=0.0)
    monkeypatch.setattr(
        ob_col,
        "_fetch_json_dict",
        lambda url, label, lookup_sym, **kw: (
            (_ for _ in ()).throw(RuntimeError("400"))
            if "binance.com" in url
            else {
                "coin": "HYPE",
                "levels": [
                    [{"px": "86.40", "sz": "1000.0", "n": 5}],
                    [{"px": "86.42", "sz": "800.0", "n": 4}],
                ],
            }
        ),
    )
    hl_ob = ob_col.fetch("HYPEUSDC", allow_network=True, now=2000.0)
    assert hl_ob is not None
    assert hl_ob.best_bid == pytest.approx(86.40)
    assert hl_ob.best_ask == pytest.approx(86.42)

    deriv_col = DerivativesTelemetryCollector(cache_dir=str(cache_dir), cache_ttl_sec=0.0, disk_ttl_sec=0.0)
    monkeypatch.setattr(
        deriv_col,
        "_fetch_json_dict",
        lambda url, label, lookup_sym, **kw: {
            "result_list": [
                {"universe": [{"name": "BTC"}, {"name": "HYPE"}]},
                [
                    {"funding": "0.00001", "openInterest": "1000", "markPx": "78000"},
                    {"funding": "0.000025", "openInterest": "4500000", "markPx": "86.41"},
                ],
            ]
        },
    )
    hl_deriv = deriv_col.fetch("HYPEUSDC", allow_network=True, now=2000.0)
    assert hl_deriv is not None
    assert hl_deriv.funding_rate == pytest.approx(0.000025)
    assert hl_deriv.open_interest == pytest.approx(4500000.0)

    whale_col = WhalePositioningCollector(cache_dir=str(cache_dir), cache_ttl_sec=0.0, disk_ttl_sec=0.0)
    monkeypatch.setattr(
        whale_col,
        "_fetch_latest_json_row",
        lambda url, label, lookup_sym, **kw: (_ for _ in ()).throw(RuntimeError("fapi unavailable")),
    )
    monkeypatch.setattr(
        whale_col,
        "_fetch_json_dict",
        lambda url, label, lookup_sym, **kw: (
            {
                "result_list": [
                    {"px": "86.40", "sz": "100.0", "side": "B"},
                    {"px": "86.41", "sz": "50.0", "side": "A"},
                ]
            }
            if "recentTrades" in url
            else {
                "result_list": [
                    {"universe": [{"name": "HYPE"}]},
                    [{"funding": "0.000025", "openInterest": "4500000", "markPx": "86.41"}],
                ]
            }
        ),
    )
    hl_whale = whale_col.fetch("HYPEUSDC", allow_network=True, now=2000.0)
    assert hl_whale is not None
    assert hl_whale.taker_buy_sell_ratio == pytest.approx((86.40 * 100.0) / (86.41 * 50.0), rel=1e-3)

    sec_3c = "\n".join(
        _format_portfolio_section(
            {
                "total_value_usdc": 10915.49,
                "total_value_usdc_age_min": 6.5,
                "live_binance_equity_usdc": 11024.80,
            },
            {},
        )
    )
    assert "snapshot_age=6.5m" in sec_3c
    assert "live_reconciled=$11,024.80 USDC" in sec_3c


def test_production_deep_audit_cross_btc_alignment_sell_tranches_and_slopes(tmp_path):
    """Verify deep production audit fixes (Bugs H-O):
    - compute_cross_btc_metrics aligns 5m OHLC candle close timestamps (k*300s) with 1s tick timestamps (k*300s - 1s)
    - compute_short_slopes_from_series derives multi-horizon slopes & growth coefficients from 24h series
    - _format_recent_order_line formats Recent SELL Tranches alongside Recent BUY Tranches
    - harvest_kraken_xstocks discovers .xstock_state.json (dotfile) as well as xstock_state.json
    """

    # 1. 5m OHLC close at k*300_000 ms vs 1s tick at k*300_000 - 1000 ms
    base_ms = 1_793_700_000_000
    btc_1s = []
    alt_5m = []
    for k in range(24):
        ret = 0.004 * (1 if k % 2 == 0 else -0.8)
        b_px = 77000.0 * (1.0 + ret * (k + 1) * 0.1)
        a_px = 0.19 * (1.0 + ret * (k + 1) * 0.12)
        btc_1s.append([base_ms + k * 300_000 - 1000, b_px])
        alt_5m.append([base_ms + k * 300_000, a_px])
    cross = compute_cross_btc_metrics(alt_5m, btc_1s)
    assert cross.get("beta_btc_24h", 0.0) > 0.5
    assert cross.get("corr_btc_24h", 0.0) > 0.5

    # 2. Fallback multi-horizon slopes from 24h series
    slopes = compute_short_slopes_from_series(alt_5m)
    assert "slope_3_7m" in slopes and "slope_15m" in slopes and "slope_2_5h" in slopes
    assert "growth_15m" in slopes

    # 3. Recent SELL Tranches in _format_recent_order_line
    fills = extract_symbol_recent_fills(
        [
            {"side": "BUY", "price": 91.21, "executedQty": 4.9358, "time": 1_793_369_007_000, "orderId": "B1"},
            {"side": "SELL", "price": 86.80, "executedQty": 0.3926, "time": 1_793_700_000_000, "orderId": "S1"},
            {"side": "SELL", "price": 87.66, "executedQty": 1.7105, "time": 1_793_710_000_000, "orderId": "S2"},
            {"side": "SELL", "price": 87.12, "executedQty": 2.2951, "time": 1_793_720_000_000, "orderId": "S3"},
        ],
        known_ai_order_ids={"B1", "S1", "S2", "S3"},
        symbol="HYPEUSD",
    )
    line = _format_recent_order_line("HYPEUSD", fills, 1_793_725_000_000)
    assert "Recent SELL Tranches=[0.3926@86.8, 1.7105@87.66, 2.2951@87.12]" in line

    # 4. .xstock_state.json dotfile discovery
    krk_dir = tmp_path / "kraken"
    krk_dir.mkdir()
    (krk_dir / ".xstock_state.json").write_text('{"known_assets": {"SPCXX.T": 2.5}, "pair": "SPCXUSD"}', encoding="utf-8")
    xst = harvest_kraken_xstocks(str(krk_dir), {"SPCXUSD": {"price": 141.5}}, {}, lambda p: __import__("json").loads(open(p, encoding="utf-8").read()))
    assert xst is not None
    assert xst["holdings"] == {"SPCXX.T": 2.5}


def test_enterprise_telemetry_upgrades_calendar_dedup_liq_gravity_and_tactical_cost(tmp_path):

    # 1. Macro calendar uses routine session description when no macro release headlines are detected
    cal_routine = resolve_macro_economic_calendar(
        now_ts=datetime(2026, 11, 3, 18, 45, tzinfo=timezone.utc).timestamp(),  # 20:45 EET (15m before 21:00 EET)
        breaking_news=[{"title": "Bitcoin holds $77,600 as spot volume stabilizes"}],
    )
    assert cal_routine["macro_release_confirmed"] is False
    assert "Afternoon Treasury Auction & Liquidity Window" in cal_routine["next_high_impact_event"]
    assert "FOMC Rate Decision" not in cal_routine["next_high_impact_event"]

    # 2. Reference sources (Britannica/Wikipedia) are filtered and syndicated wire rewrites deduplicate
    assert is_excluded_reference_news_item("Declaration of Independence | Summary", "Britannica") is True
    assert headlines_are_semantic_duplicates(
        "Core Scientific stock gains on Q1 revenue beat as shift to AI, HPC gathers steam",
        "Core Scientific stock climbs after Q1 revenue beat as AI and HPC pivot gathers steam",
    ) is True
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>News</title>
  <item>
    <title>Declaration of Independence | Summary, Definition, Date, &amp; Text</title>
    <pubDate>Tue, 03 Nov 2026 18:00:00 GMT</pubDate>
    <source>Britannica</source>
  </item>
  <item>
    <title>Core Scientific stock gains on Q1 revenue beat as shift to AI, HPC gathers steam</title>
    <pubDate>Tue, 03 Nov 2026 18:01:00 GMT</pubDate>
    <source>Yahoo Finance</source>
  </item>
  <item>
    <title>Core Scientific stock climbs after Q1 revenue beat as AI and HPC pivot gathers steam</title>
    <pubDate>Tue, 03 Nov 2026 18:05:00 GMT</pubDate>
    <source>Seeking Alpha</source>
  </item>
</channel></rss>"""
    snap = NewsFeedCollector.parse_rss_xml(rss_xml, now_ts=1_793_729_400.0, cache_dir=str(tmp_path))
    assert snap is not None
    assert len(snap.headlines) == 1
    assert "Core Scientific" in snap.headlines[0].title

    # 3. Liquidation gravity uses inverse-square distance so a nearby +1.2% short cluster beats a distant -2.34% long cluster
    tao_liq = compute_liquidation_clusters(
        {"price": 225.30, "low_24h": 220.40, "high_24h": 227.60, "vol_1h_pct": 0.45},
        {"whale_long_pct": 0.6591, "funding_rate": 0.00005, "oi_usd": 31_765_430.0},
    )
    assert tao_liq["liq_magnet_bias"] == "SHORT_SQUEEZE_MAGNET_UP"

    # Bimodal volume profile exposes sec_poc_px
    bimodal_prices = [0.1605] * 40 + [0.1620] * 10 + [0.1642] * 38
    vp = compute_volume_profile_metrics(bimodal_prices)
    assert vp.get("poc_px") is not None
    assert vp.get("sec_poc_px") is not None

    # 4. Tactical sub-cycle avg buy price & Kraken partial-sell remainder cycle preservation
    fills = extract_symbol_recent_fills(
        [
            {"symbol": "TAOUSDC", "orderId": "1", "side": "BUY", "price": 244.40, "qty": 12.198, "time": 1000, "status": "FILLED"},
            {"symbol": "TAOUSDC", "orderId": "2", "side": "SELL", "price": 226.40, "qty": 4.3077, "time": 2000, "status": "FILLED"},
            {"symbol": "TAOUSDC", "orderId": "3", "side": "BUY", "price": 223.00, "qty": 4.4843, "time": 3000, "status": "FILLED"},
            {"symbol": "TAOUSDC", "orderId": "4", "side": "BUY", "price": 224.00, "qty": 4.1983, "time": 4000, "status": "FILLED"},
        ],
        symbol="TAOUSDC",
    )
    assert fills is not None
    assert fills["active_avg_buy_px"] == pytest.approx(234.675, rel=1e-2)
    assert fills["tactical_avg_buy_px"] == pytest.approx(223.4837, rel=1e-3)
    line_ro = _format_recent_order_line("TAOUSDC", fills, now_ms=5000)
    assert "Tactical Sub-Cycle Avg BUY=" in line_ro

    # Loss-making exit normalizes last_exit_kind from TP to REDUCE and preserves live wallet remainder
    (tmp_path / "cache_trade_kraken.json").write_text(
        json.dumps({
            "items": {
                "HYPEUSD": [
                    {"symbol": "HYPEUSD", "orderId": "B1", "price": 91.21, "qty": 4.9358, "time": 1793365875456, "side": "BUY"},
                    {"symbol": "HYPEUSD", "orderId": "S1", "price": 87.12, "qty": 2.2952, "time": 1793721326834, "side": "SELL"},
                ]
            }
        }),
        encoding="utf-8",
    )
    hype_cyc = parse_venue_cycle_state(
        {
            "qty": 0.540276,
            "cost": 49.27857,
            "entry_price": 91.209992,
            "last_buy_price": 91.209992,
            "last_sell_price": 87.12,
            "last_exit_kind": "TP",
            "realized_net": -189.93,
            "entry_ts": 1793369007.4793,
        },
        "HYPEUSD",
        {"HYPEUSD": {"price": 85.37}},
        include_meta=True,
    )
    assert hype_cyc["last_exit_kind"] == "REDUCE"
    krk_cycles = {"HYPEUSD": hype_cyc}
    tradable = [{"venue": "kraken", "symbol": "HYPEUSD", "base": "HYPE", "quote": "USD", "price": 85.37, "free_base": 0.540276, "free_quote": 387.66}]
    harvest_recent_orders_and_enrich_positions(
        str(tmp_path), {}, tradable, {"HYPEUSD": {"price": 85.37}}, krk_cycles, {}, {}
    )
    assert krk_cycles["HYPEUSD"]["qty"] == pytest.approx(0.540276)
    assert krk_cycles["HYPEUSD"]["avg_cost_px"] == pytest.approx(91.209992)
    assert krk_cycles["HYPEUSD"]["last_exit_kind"] == "REDUCE"
    pos_line = _format_tradable_position_line(
        {**tradable[0], "active_avg_buy_px": 234.67, "pnl_vs_avg_pct": -4.0, "tactical_avg_buy_px": 223.48, "pnl_vs_tactical_avg_pct": 0.8}
    )
    assert "tactical_avg_px=223.48 (pnl_vs_tactical=0.8%)" in pos_line


def test_institutional_quant_desk_layers_tca_risk_engine_basis_and_kraken_pairs(tmp_path):
    """Verify Institutional Quant Desk Layers (II.1 - II.5) & Discrepancies 1-8 end-to-end."""

    # 1. Live Macro Calendar FOMC date recognition + Actual vs Consensus Surprise Z-Score (Layer II.2)
    fomc_day_cal = resolve_macro_economic_calendar(
        now_ts=datetime(2026, 11, 5, 18, 30, tzinfo=timezone.utc).timestamp(),  # 2026-11-05 is an official FOMC date
        breaking_news=[{"title": "US CPI YoY Actual 2.9% vs Consensus 3.1%, Prior 3.2%"}],
    )
    assert fomc_day_cal["fomc_today"] is True
    assert "FOMC Rate Decision" in fomc_day_cal["next_high_impact_event"]
    prints = parse_live_macro_release_surprises(
        [{"title": "US CPI YoY Actual 2.9% vs Consensus 3.1%, Prior 3.2%"}]
    )
    assert len(prints) == 1
    assert prints[0]["event"] == "US CPI"
    assert prints[0]["surprise_zscore"] == pytest.approx(-2.0)
    assert prints[0]["stance"] == "DOVISH_TAILWIND"

    # 2. Spot vs Perp CVD Divergence, Perp-Spot Basis, Multi-Horizon Flow & Cross-Venue Arbitrage (Layer II.1 & Discrepancy 3)
    prices = {
        "HYPEUSDC": {"price": 85.37, "chg_15m_pct": 0.65, "vol_1h_pct": 1.2},
        "HYPEUSD": {"price": 85.62, "chg_15m_pct": 0.68, "vol_1h_pct": 1.2},
    }
    micro = {
        "HYPEUSDC": {
            "ob_mid_price": 85.37,
            "best_bid": 85.35,
            "best_ask": 85.39,
            "spread_bps": 4.69,
            "ob_imbalance": 0.64,
            "bid_depth_usd": 340000.0,
            "ask_depth_usd": 190000.0,
            "bid_wall_px": 85.00,
            "bid_wall_usd": 95000.0,
            "ask_wall_px": 86.20,
            "ask_wall_usd": 120000.0,
            "taker_buy_sell_ratio": 0.88,
            "taker_buy_vol_usd": 440000.0,
            "taker_sell_vol_usd": 500000.0,
            "taker_ratio_5m": 1.18,
            "cvd_5m_usd": 45000.0,
            "taker_ratio_1h": 1.09,
            "cvd_1h_usd": 180000.0,
            "taker_ratio_4h": 1.14,
            "cvd_4h_usd": 620000.0,
            "funding_rate": -0.00012,
            "funding_annualized_pct": -13.14,
            "mark_price": 85.31,
            "oi_usd": 45000000.0,
            "oi_1h_chg_pct": 1.5,
            "whale_long_pct": 0.61,
        },
        "HYPEUSD": {
            "ob_mid_price": 85.62,
            "best_bid": 85.55,
            "best_ask": 85.69,
            "spread_bps": 16.35,
            "ob_imbalance": 0.58,
            "bid_depth_usd": 62000.0,
            "ask_depth_usd": 45000.0,
            "bid_wall_px": 85.10,
            "bid_wall_usd": 18000.0,
            "ask_wall_px": 86.50,
            "ask_wall_usd": 22000.0,
        },
    }
    enrich_microstructure_cvd(micro["HYPEUSDC"], prices["HYPEUSDC"])
    assert micro["HYPEUSDC"]["spot_perp_flow_regime"] == "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"
    assert micro["HYPEUSDC"]["perp_spot_basis_bps"] == pytest.approx(-7.03, abs=0.1)
    sync_sibling_symbol_telemetry(prices, micro)
    assert micro["HYPEUSD"].get("cross_venue_peer") == "HYPEUSDC"
    assert micro["HYPEUSD"].get("cross_venue_arb_bps") == pytest.approx(29.3, abs=0.5)
    sec_3b = "\n".join(_format_microstructure_section(micro, prices))
    assert "flow_horizons(5m=tr:1.18/cvd:+$45.0K" in sec_3b
    assert "spot_cvd_15m=+" in sec_3b
    assert "arb_vs_HYPEUSDC=+29.3bps" in sec_3b

    # 3. Sub-Cycle Lot Accounting without intervening SELL (Discrepancy 7 & Layer II.4)
    t0 = 1_793_000_000_000
    t_swing = t0 + 5 * 86_400_000  # 5 days later
    tao_fills = extract_symbol_recent_fills(
        [
            {"symbol": "TAOUSDC", "orderId": "L1", "side": "BUY", "price": 295.00, "qty": 2.0, "time": t0, "status": "FILLED"},
            {"symbol": "TAOUSDC", "orderId": "S1", "side": "BUY", "price": 223.30, "qty": 1.0, "time": t_swing, "status": "FILLED"},
            {"symbol": "TAOUSDC", "orderId": "S2", "side": "BUY", "price": 221.00, "qty": 1.0, "time": t_swing + 60000, "status": "FILLED"},
            {"symbol": "TAOUSDC", "orderId": "S3", "side": "BUY", "price": 227.00, "qty": 1.0, "time": t_swing + 120000, "status": "FILLED"},
            {"symbol": "TAOUSDC", "orderId": "S4", "side": "BUY", "price": 226.90, "qty": 1.0, "time": t_swing + 180000, "status": "FILLED"},
        ],
        symbol="TAOUSDC",
    )
    assert tao_fills is not None
    assert tao_fills["active_avg_buy_px"] == pytest.approx(248.0333, rel=1e-3)
    assert tao_fills["swing_subcycle_avg_px"] == pytest.approx(224.55, rel=1e-3)
    assert tao_fills["tactical_avg_buy_px"] == pytest.approx(224.55, rel=1e-3)
    assert len(tao_fills["open_lots"]) == 5

    # 4. Execution TCA Wall Queue Position (Layer II.3): the wall is reported, no price is recommended
    open_orders = [
        {"venue": "hyperliquid", "symbol": "HYPEUSDC", "side": "SELL", "price": 86.50, "orig_qty": 2.0, "remaining_qty": 2.0},
    ]
    enrich_open_limit_orders_tca(open_orders, prices, micro)
    assert open_orders[0]["wall_queue_pos"] == "BEHIND_ASK_WALL"
    assert "recommended_front_run_px" not in open_orders[0]
    assert 0.0 < open_orders[0]["fill_prob_1h_pct"] < 100.0

    # 5. Enterprise Global Portfolio Risk Engine (Layer II.5)
    ps = {
        "tradable_positions": [
            {"venue": "binance", "symbol": "BTCUSDC", "base": "BTC", "quote": "USDC", "value_usd": 3500.0, "locked_base_usd": 0.0},
            {"venue": "binance", "symbol": "TAOUSDC", "base": "TAO", "quote": "USDC", "value_usd": 2200.0, "locked_base_usd": 0.0},
            {"venue": "hyperliquid", "symbol": "HYPEUSDC", "base": "HYPE", "quote": "USDC", "value_usd": 1800.0, "locked_base_usd": 0.0},
            {"venue": "kraken", "symbol": "ADAUSD", "base": "ADA", "quote": "USD", "value_usd": 813.0, "locked_base_usd": 0.0},
            {"venue": "kraken", "symbol": "TAOUSD", "base": "TAO", "quote": "USD", "value_usd": 838.0, "locked_base_usd": 0.0},
        ],
        "venue_quote_cash": {
            "binance": {"venue": "binance", "asset": "USDC", "free": 2500.0, "locked_quote_usd": 0.0},
            "kraken": {"venue": "kraken", "asset": "USD", "free": 387.66, "locked_quote_usd": 0.0},
        },
        "recent_orders": {"TAOUSDC": {"lifo_realized_pnl_usd": 42.50, "recent_buys": [{"qty": 1.0, "price": 224.0}]}},
    }
    p_trends = {
        "BTCUSDC": {"price": 77600.0, "vol_1h_pct": 0.9},
        "TAOUSDC": {"price": 226.0, "vol_1h_pct": 1.4, "beta_btc_24h": 1.35, "corr_btc_24h": 0.91},
        "HYPEUSDC": {"price": 85.37, "vol_1h_pct": 1.5, "beta_btc_24h": 1.40, "corr_btc_24h": 0.89},
        "ADAUSD": {"price": 0.42, "vol_1h_pct": 1.2, "beta_btc_24h": 1.20, "corr_btc_24h": 0.88},
        "TAOUSD": {"price": 226.2, "vol_1h_pct": 1.4, "beta_btc_24h": 1.35, "corr_btc_24h": 0.91},
    }
    risk_eng = compute_enterprise_portfolio_risk_metrics(ps, p_trends, micro)
    assert risk_eng["unified_nav_usd"] == pytest.approx(12038.66)
    assert risk_eng["concentration_regime"] == "HIGH_CORR_CONCENTRATED_BETA"
    assert risk_eng["intraday_var_95_usd"] > 0.0
    assert "intraday_cvar_975_usd" not in risk_eng
    assert "vol_target_tranche_usd" not in risk_eng
    assert "avg_entry_markout_bps" not in risk_eng
    assert "cross_venue_routing" not in risk_eng
    ps["portfolio_risk_engine"] = risk_eng
    sec_3c_lines = "\n".join(_format_portfolio_section(ps, "crypto"))
    assert "Portfolio Risk Engine (Crypto Scope: binance + kraken + hyperliquid; excl. T212 equities):" in sec_3c_lines
    assert "portfolio_btc_beta=" in sec_3c_lines
    assert "subcycle_lifo_pnl=+$42.50" in sec_3c_lines
    assert "cvar_975=" not in sec_3c_lines
    assert "vol_target_tranche=" not in sec_3c_lines
    assert "post_trade_edge(" not in sec_3c_lines
    assert "smart_routing(" not in sec_3c_lines

    # 6. Deribit Options Surface (RV, VRP, Put/Call OI, 25d Skew -- without fake GammaPin/DealerGamma)

    opt_surf = compute_deribit_options_surface(
        [
            {"instrument_name": "BTC-13NOV26-80000-C", "open_interest": 1200.0, "mark_iv": 37.5, "underlying_price": 77700.0},
            {"instrument_name": "BTC-13NOV26-74000-P", "open_interest": 900.0, "mark_iv": 40.5, "underlying_price": 77700.0},
            {"instrument_name": "BTC-13NOV26-78000-C", "open_interest": 2500.0, "mark_iv": 38.0, "underlying_price": 77700.0},
        ],
        btc_dvol=39.9,
        btc_rv=32.1,
    )
    assert opt_surf["btc_rv_pct"] == 32.1
    assert opt_surf["btc_vrp_pct"] == pytest.approx(7.8)
    assert opt_surf["btc_pc_oi_ratio"] == pytest.approx(900.0 / 3700.0, abs=0.01)
    assert opt_surf["btc_skew_25d_pct"] == pytest.approx(3.0)
    assert "btc_gamma_pin_strike" not in opt_surf
    assert "dealer_gamma_regime" not in opt_surf
    mb_line = format_macro_benchmarks_summary_line({"items": {"SPY": {"price": 754.2, "chg_24h_pct": 0.28}}, "btc_dvol": 39.9, **opt_surf})
    assert "BTC_Options(RV15d=32.1%, VRP=+7.8%, PC_OI=0.24, Skew_25d=+3.00%)" in mb_line


def test_prompt_deanchoring_and_cognitive_noise_optimizations(tmp_path):
    """Verify the 5 AI prompt de-anchoring and cognitive noise optimizations."""

    # 1 & 4. Section 1 omits directive labels (bias/risk/action/level/brake) and distinguishes routine session windows
    s1_routine = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor={
                    "market_bias": "BEARISH",
                    "risk_level": "HIGH",
                    "recommended_action": "DEFENSIVE",
                    "confidence": 0.85,
                    "summary": "Factual flow summary, so maintaining HOLD posture.",
                    "key_risks": ["Risk A"],
                },
                geopolitical_threat={
                    "threat_level": "ELEVATED",
                    "risk_score": 0.52,
                    "recommended_brake": "DOWNSCALE_50",
                    "summary": "Geopolitical summary, so maintain a 50 % downscale on new exposure.",
                },
                macro_calendar={
                    "session_label": "US Afternoon",
                    "next_high_impact_event": "US Wall Street Cash Close at 23:00 EET in 1h",
                    "macro_release_confirmed": True,
                    "fomc_today": True,
                    "next_event_is_high_impact": False,
                    "upcoming_windows": [
                        "US Wall Street Cash Close at 23:00 EET in 1h",
                        "Asian Tokyo Open at 02:00 EET in 4h",
                    ],
                },
                breaking_news=[],
            )
        )
    )
    assert "action=" not in s1_routine
    assert "brake=" not in s1_routine
    assert "level=" not in s1_routine
    assert "downscale on new exposure" not in s1_routine
    assert "maintaining HOLD posture" not in s1_routine
    assert "summary=Factual flow summary." in s1_routine
    assert "summary=Geopolitical summary." in s1_routine
    assert "conf=0.85" in s1_routine
    assert "risk_score=0.52" in s1_routine
    assert 'next_routine_session_window="US Wall Street Cash Close at 23:00 EET in 1h"' in s1_routine
    assert "routine_session_transitions=" in s1_routine

    # 2. Position & cycle lines expose open_lifo_lots and pnl_vs_last_buy
    pos_line = _format_tradable_position_line(
        {
            "venue": "binance",
            "symbol": "TAOUSDC",
            "base": "TAO",
            "quote": "USDC",
            "free_base": 10.38,
            "value_usd": 2251.42,
            "free_quote": 2114.1,
            "price": 216.9,
            "active_avg_buy_px": 222.44,
            "pnl_vs_avg_pct": -2.49,
            "last_buy_px": 215.1,
            "pnl_vs_last_buy_pct": 0.84,
            "open_lots": [
                {"lot_id": "L1", "qty": 8.0, "entry_px": 234.0},
                {"lot_id": "L2", "qty": 2.38, "entry_px": 215.1},
            ],
        }
    )
    assert "open_lifo_lots=[8@234.0(-7.31%), 2.38@215.1(+0.84%)]" in pos_line
    assert "profitable_lifo_usd=$516.22(2.38_TAO@+0.84%)" in pos_line
    assert "last_buy_px=215.1 (pnl_vs_last_buy=0.84%)" in pos_line

    # When last_buy_px lot has already been harvested (not in open_lots), label as chg_vs_last_buy + lot_harvested
    pos_line_harvested = _format_tradable_position_line(
        {
            "venue": "binance",
            "symbol": "TAOUSDC",
            "base": "TAO",
            "quote": "USDC",
            "free_base": 9.801456,
            "value_usd": 2207.78,
            "free_quote": 6751.44,
            "price": 225.25,
            "active_avg_buy_px": 243.794951,
            "pnl_vs_avg_pct": -7.61,
            "last_buy_px": 213.2,
            "pnl_vs_last_buy_pct": 5.65,
            "open_lots": [
                {"lot_id": "L1", "qty": 4.6774, "entry_px": 258.5},
                {"lot_id": "L2", "qty": 1.1717, "entry_px": 232.3},
            ],
        }
    )
    assert "last_buy_px=213.2 (chg_vs_last_buy=5.65%, lot_harvested)" in pos_line_harvested

    # When LIFO harvest leaves a single remaining lot whose entry_px != active_avg_buy_px, still emit open_lifo_lots + profitable_lifo_usd
    pos_line_single_rem = _format_tradable_position_line(
        {
            "venue": "binance",
            "symbol": "TAOUSDC",
            "base": "TAO",
            "quote": "USDC",
            "free_base": 6.0,
            "value_usd": 1401.6,
            "free_quote": 6751.44,
            "price": 233.6,
            "active_avg_buy_px": 248.3,
            "pnl_vs_avg_pct": -5.92,
            "last_buy_px": 220.0,
            "pnl_vs_last_buy_pct": 6.18,
            "open_lots": [
                {"lot_id": "L1", "qty": 6.0, "entry_px": 232.3},
            ],
        }
    )
    assert "last_buy_px=220.0 (chg_vs_last_buy=6.18%, lot_harvested)" in pos_line_single_rem
    assert "open_lifo_lots=[6@232.3(+0.56%)]" in pos_line_single_rem
    assert "profitable_lifo_usd=$1401.60(6_TAO@+0.56%)" in pos_line_single_rem

    # Verify tactical_avg_buy_px >= active_avg_buy_px is suppressed so true position profitability is not obscured
    pos_line_arb = _format_tradable_position_line(
        {
            "venue": "binance",
            "symbol": "ARBUSDC",
            "base": "ARB",
            "quote": "USDC",
            "free_base": 4195.16,
            "value_usd": 669.13,
            "free_quote": 3391.16,
            "price": 0.1595,
            "active_avg_buy_px": 0.155995,
            "pnl_vs_avg_pct": 2.25,
            "tactical_avg_buy_px": 0.159156,
            "pnl_vs_tactical_avg_pct": 0.22,
            "mt_gain_pct": 7.5,
            "mt_lost_pct": 3.7188,
        }
    )
    assert "avg_cost=0.155995 (pnl_vs_cost=2.25%)" in pos_line_arb
    assert "tactical_avg_px=" not in pos_line_arb
    assert "bot_ref_gain=" not in pos_line_arb

    pos_line_clipped = _format_tradable_position_line(
        {
            "venue": "binance",
            "symbol": "TAOUSDC",
            "base": "TAO",
            "quote": "USDC",
            "free_base": 5.38,
            "value_usd": 1166.92,
            "free_quote": 2114.1,
            "price": 216.9,
            "open_lots": [
                {"lot_id": "L0", "qty": 0.001, "entry_px": 250.0},
                {"lot_id": "L1", "qty": 8.0, "entry_px": 234.0},
                {"lot_id": "L2", "qty": 2.38, "entry_px": 215.1},
            ],
        }
    )
    assert "open_lifo_lots=[3@234.0(-7.31%), 2.38@215.1(+0.84%)]" in pos_line_clipped
    assert "profitable_lifo_usd=$516.22(2.38_TAO@+0.84%)" in pos_line_clipped

    # Contiguous top-of-stack LIFO check + venue-resolved round-trip fee threshold (Kraken 26bps * 2 = 0.52%)
    pos_line_kraken_lifo = _format_tradable_position_line(
        {
            "venue": "kraken",
            "symbol": "SOLUSD",
            "base": "SOL",
            "quote": "USD",
            "free_base": 3.0,
            "value_usd": 300.9,
            "free_quote": 500.0,
            "price": 100.3,
            "open_lots": [
                {"lot_id": "L1", "qty": 1.0, "entry_px": 95.0},   # +5.58%, but buried under L2/L3
                {"lot_id": "L2", "qty": 1.0, "entry_px": 105.0},  # -4.48% underwater blocker
                {"lot_id": "L3", "qty": 1.0, "entry_px": 100.0},  # +0.30% < 0.52% Kraken round-trip fee
            ],
        }
    )
    assert "profitable_lifo_usd=" not in pos_line_kraken_lifo

    cyc_line = _format_venue_cycle_line(
        "kraken",
        "HYPEUSD",
        {
            "qty": 18.99,
            "cost_usd": 1535.72,
            "avg_cost_px": 80.87,
            "entry_price": 82.0,
            "last_buy_price": 76.50,
            "last_sell_price": 83.0,
            "dca_buys": 1,
            "dd_pct": -3.33,
        },
    )
    assert "last_buy=76.5 (pnl_vs_last_buy=+2.19%)" in cyc_line

    cyc_line_harvested = _format_venue_cycle_line(
        "kraken",
        "HYPEUSD",
        {
            "qty": 10.0,
            "cost_usd": 808.7,
            "avg_cost_px": 80.87,
            "entry_price": 82.0,
            "last_buy_price": 76.50,
            "last_sell_price": 83.0,
            "dca_buys": 1,
            "dd_pct": -3.33,
            "_open_lots": [{"lot_id": "L1", "qty": 10.0, "entry_px": 82.0}],
        },
    )
    assert "last_buy=76.5 (chg_vs_last_buy=+2.19%, lot_harvested)" in cyc_line_harvested
    ro_line_harvested = _format_recent_order_line(
        "ARBUSDC",
        {
            "last_action_side": "SELL",
            "last_action_actor": "AI",
            "last_buy": {"price": 0.1505, "qty": 2325.5, "actor": "AI"},
            "last_sell": {"price": 0.165, "qty": 6643.8, "actor": "AI"},
            "active_avg_buy_px": 0.155995,
            "open_lots": [{"lot_id": "L1", "qty": 195.86, "entry_px": 0.1595}],
        },
        1_793_800_000_000,
    )
    assert "Last BUY=2325.5 @ 0.1505 (by=AI, lot_harvested)" in ro_line_harvested

    # 3. Section 3C filters HOLD / stale canceled intents and inactive pending=False assetguardian entries
    s3c = "\n".join(
        _format_portfolio_section(
            {
                "assetguardian_state": {
                    "ARBUSDC": {"buy": {"pending": False, "last_price": 0.15}, "sell": {"pending": False}},
                    "TAOUSDC": {"buy": {"completed_tiers": ["tier10"], "terminal_orders": {"1": {"status": "closed"}}}},
                    "SOLUSDC": {"buy": {"open_orders": {}}},
                },
                "recent_ai_intents": [
                    {"decision": "HOLD", "symbol": "BTCUSDC", "venue": "binance", "age_h": 0.1},
                    {"side": "BUY", "symbol": "TAOUSDC", "venue": "binance", "venue_status": "CANCELED_OR_EXPIRED", "age_h": 2.5},
                    {"side": "BUY", "symbol": "BTCUSDC", "venue": "binance", "status": "FAILED", "age_h": 6.7},
                    {"side": "BUY", "symbol": "ARBUSDC", "venue": "binance", "status": "EXECUTED", "venue_status": "FILLED", "age_h": 0.2},
                ],
            },
            include_macro_benchmarks=False,
        )
    )
    assert "Active AssetGuardian State" not in s3c
    assert "HOLD" not in s3c
    assert "CANCELED_OR_EXPIRED" not in s3c
    assert "ARBUSDC" in s3c

    # 5. Section 3A omits raw $/s slopes and g_coeff in favor of scale-invariant kinematics
    s3a = "\n".join(
        _format_market_prices_section(
            {
                "TAOUSDC": {
                    "price": 216.9,
                    "slope_90s": 0.00308,
                    "slope_3_7m": 0.0012,
                    "slope_15m": 0.0007,
                    "slope_2_5h": -0.0005,
                    "growth_90s": 0.00308,
                    "growth_3_7m": 0.0012,
                    "growth_15m": 0.0007,
                    "growth_2_5h": -0.0005,
                }
            }
        )
    )
    assert "slopes(" not in s3a
    assert "g_coeff(" not in s3a

    # 6. live_btc_flow_delta strips '-old ACCUMULATE' -> '-old summary' and appends CB_Prem,
    #    and lexicon_ssot filters value-trap / running-out-of-gas filler

    assert not has_financial_or_geopolitical_context(
        "Sandisk Stock Is Down 45% Over the Past Four Months. Is It a Bargain or a Value Trap?"
    )
    assert is_off_topic_general_news_title(
        "Sandisk Stock Is Down 45% Over the Past Four Months. Is It a Bargain or a Value Trap?"
    )
    assert not has_financial_or_geopolitical_context(
        "Yes, Trump Was Already Running Out of Gas Before the Iran War"
    )
    assert is_off_topic_general_news_title(
        "Yes, Trump Was Already Running Out of Gas Before the Iran War"
    )

    s1_compound_posture = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor={
                    "confidence": 0.80,
                    "age_min": 18.0,
                    "summary": "Balanced flow.",
                    "live_flow_divergence": "LIVE_SELL_REVERSAL (taker_ratio=0.55 vs 18.0m-old CAUTION/HOLD (advisor ratio=1.10))",
                },
                geopolitical_threat=None,
                macro_benchmarks={"coinbase_premium_bps": -8.4},
                breaking_news=[],
            )
        )
    )
    assert "CB_Prem=-8.4bps vs 18.0m-old summary (advisor ratio=1.10)" in s1_compound_posture
    assert "CAUTION" not in s1_compound_posture
    assert "/HOLD" not in s1_compound_posture

    # 7. harvest_log_anomalies_from_dirs collapses tick-level float variations in guard_interventions samples
    tmp_d = tmp_path / "guard_dedup"
    tmp_d.mkdir(parents=True, exist_ok=True)
    guard_log = tmp_d / "guard_dedup.log"
    guard_log.write_text(
        "\n".join(
            [
                "20:54:04 [order_guard.py:2174] [GUARD] BUY TAOUSDC: dynamic mode (24.0h window, trend='flat') found recent sell ref 216.2, price 216.8, diff -0.28%, threshold 1.15%",
                "20:57:04 [order_guard.py:2174] [GUARD] BUY TAOUSDC: dynamic mode (24.0h window, trend='flat') found recent sell ref 216.2, price 216.4, diff -0.09%, threshold 1.15%",
                "20:58:04 [order_guard.py:1727] [GUARD] BUY TAOUSDC: dynamic mode (24.0h window, trend='flat') recent sell ref 216.2, price 213.2, diff 1.39% >= 1.15%. Permitted.",
                "21:00:04 [order_guard.py:2174] [GUARD] BUY ARBUSDC: dynamic mode (24.0h window, trend='flat') found recent sell ref 0.1180, price 0.1182, diff -0.17%, threshold 1.05%",
                "21:01:04 [llm_order_guard.py:153] [LLM_GUARD_ENFORCE] BUY TAOUSDC €1079.15: Gemini downscaled high-stake BUY (brake=DOWNSCALE_QTY, suggested_scale=0.35)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    g_res = harvest_log_anomalies_from_dirs([str(tmp_d)], lookback_hours=24.0)
    assert g_res.warning_count == 4
    assert len(g_res.guard_interventions) == 3
    assert "price 216.4, diff -0.09%" in g_res.guard_interventions[0]
    assert "Permitted." not in " ".join(g_res.guard_interventions)
    assert "ARBUSDC" in g_res.guard_interventions[1]
    assert "BUY TAOUSDC $1079.15:" in g_res.guard_interventions[2]

    # 8. compute_24h_price_metrics preserves 6h bottom structure during extended 24h selloff when 6h range contracts to -1.38%
    now_ms_b24 = 1_793_860_000_000
    btc_ext_bottom = [
        [now_ms_b24 - 18 * 3_600_000, 77427.71],
        [now_ms_b24 - 5 * 3_600_000, 76583.02],
        [now_ms_b24 - 3 * 3_600_000, 75605.27],
        [now_ms_b24 - 2 * 3_600_000, 75850.00],
        [now_ms_b24 - 30 * 60_000, 75680.00],
        [now_ms_b24, 75525.005],
    ]
    m_btc_ext = compute_24h_price_metrics(btc_ext_bottom)
    assert m_btc_ext.get("bottom_structure_6h") == "FRESH_6H_LOW_TEST"
    assert m_btc_ext.get("prior_6h_low_px") == 75605.27
    assert m_btc_ext.get("recent_1h_low_px") == 75525.01

    # 9. compute_kalman_from_series backward-anchored subsampling avoids 15s tail-step velocity discontinuity

    base_10s = [[(1_793_860_000 + i * 10) * 1000, 100.0 - i * 0.01] for i in range(180)]
    k_14s = compute_kalman_from_series(base_10s + [[(1_793_860_000 + 180 * 10 + 4) * 1000, 98.20]])
    k_16s = compute_kalman_from_series(base_10s + [[(1_793_860_000 + 180 * 10 + 6) * 1000, 98.20]])
    assert k_14s is not None and k_16s is not None
    assert k_14s["kalman_vel"] < 0.0 and k_16s["kalman_vel"] < 0.0
    assert abs(k_14s["kalman_vel"] - k_16s["kalman_vel"]) < 0.005

    # 10. live_btc_flow_delta synthesized for sa_age >= 5.0 includes full 5m/15m/1h taker & CVD metrics
    s1_synth_delta = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor={
                    "confidence": 0.68,
                    "age_min": 13.8,
                    "summary": "BTC 5m flow flipped positive.",
                },
                geopolitical_threat=None,
                macro_benchmarks={"coinbase_premium_bps": -3.9},
                microstructure={
                    "BTCUSDC": {
                        "taker_buy_sell_ratio": 1.02,
                        "cvd_15m_usd": 1_740_000.0,
                        "taker_ratio_5m": 0.72,
                        "cvd_5m_usd": -7_540_000.0,
                        "taker_ratio_1h": 0.94,
                        "cvd_1h_usd": -33_970_000.0,
                    }
                },
                breaking_news=[],
            )
        )
    )
    assert (
        "live_btc_flow_delta=(taker_ratio=1.02, cvd_15m=+1.74M, 5m_tr=0.72, cvd_5m=-7.54M, 1h_tr=0.94, cvd_1h=-33.97M, CB_Prem=-3.9bps vs 13.8m-old summary)"
        in s1_synth_delta
    )

    # 11. Transient '! network error GET: The read operation timed out' recovered by '[STRAT] price=...' is not flagged
    tmp_net = tmp_path / "net_logs"
    tmp_net.mkdir(parents=True, exist_ok=True)
    t212_log = tmp_net / "T212-bot.log"
    t212_log.write_text(
        "\n".join(
            [
                "[02:05:26] [nvda]   [STRAT] price=182.21  qty=0.41  avg=205.83  deployed=84USD  NET=+27.39USD  ord=0",
                "[02:05:27]   ! network error GET: The read operation timed out",
                "[02:05:27] [spcx]   [STRAT] price unavailable — retrying",
                "[02:05:46] [spcx]   [STRAT] price=123.52  qty=7.04  avg=144.99  deployed=1021USD  NET=-179.69USD  ord=0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rtrade_log = tmp_net / "rtrade_2026-11-07.log"
    rtrade_log.write_text(
        "\n".join(
            [
                "00:00:54 [ws_async.py:216] [STDERR] 2026-11-07 00:00:54,992 [ERROR] WS error: sent 1011 (internal error) keepalive ping timeout; no close frame received",
                "00:01:00 get_free_balance: Error for USDC: HTTPSConnectionPool(host='api.binance.com', port=443): Max retries exceeded (Caused by NameResolutionError(\"Failed to resolve 'api.binance.com' ([Errno -3] Temporary failure in name resolution)\"))",
                "00:01:33 [TAOUSDC] Current price: 224.90",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xstock_log = tmp_net / "xStock-watch.log"
    xstock_log.write_text(
        "\n".join(
            [
                ".[00:00:55]   ! network error POST: <urlopen error timed out>",
                "[00:01:05]   price 134.27000427246094 vs allocation 141.75 (-5.3%)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    kraken_ws_log = tmp_net / "Kraken-cache.log"
    kraken_ws_log.write_text(
        "\n".join(
            [
                "[11:14:32] [kraken_cache][ws] error: Connection to remote host was lost.",
                "[11:14:34] [kraken_cache][ws] subscribed ownTrades",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    kraken_trail_log = tmp_net / "Kraken-trailing.log"
    kraken_trail_log.write_text(
        "\n".join(
            [
                "Traceback (most recent call last):",
                '  File "/home/predut/mptrade/kraken/trailing_stop.py", line 1709, in <module>',
                "SyntaxError: invalid syntax",
                "[09:33:30] === TRAILING STOP KRAKEN started — ACTIVE ===",
                "[18:54:24]   ! [TRAIL-K] BalanceEx failed (KrakenError: network error/empty response in BalanceEx (HTTP 0))",
                "[18:55:00] [TRAIL-K] heartbeat",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    order_retry_log = tmp_net / "order_retry.log"
    order_retry_log.write_text(
        "\n".join(
            [
                "[18:48:15]   ! network error POST: <urlopen error [Errno -3] Temporary failure in name resolution>",
                "18:48:58 [order_retry] {'attempted': 0, 'succeeded': 0, 'reconciled': 0, 'observed': 3, 'filled': 0}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    auto_exec_log = tmp_net / "auto_trade_executor.log"
    auto_exec_log.write_text(
        "\n".join(
            [
                "2026-11-10 18:28:16,015 [WARNING] agy CLI with model 'gemini-4-argon-medium' failed (code 1): Error: authentication required.",
                "error: authentication failed or timed out",
                "2026-11-10 18:35:00,000 [INFO] Starting Autonomous AI Supervisor cycle",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_res = harvest_log_anomalies_from_dirs([str(tmp_net)], lookback_hours=24.0)
    assert net_res.error_count == 0
    assert not net_res.persistent_errors

    # 12. ProviderBase.get_trades and BinanceProvider/ReplayProvider/T212Provider.get_orders accept authoritative/publish_cache

    with patch("providers.market_api._get_allorders") as mock_ao:
        mock_ao.return_value.get_trade_orders.return_value = [
            {"side": "BUY", "price": "220.0", "executedQty": "1.0", "time": 1700000000000}
        ]
        bp = BinanceProvider()
        trades = bp.get_trades("TAOUSDC", 3600.0)
        assert len(trades) == 1
        assert trades[0]["side"] == "BUY"
        assert len(bp.get_orders("TAOUSDC", "BUY", 3600.0, authoritative=True, publish_cache=False)) == 1

    rp = ReplayMarketDataProvider({"TAOUSDC": []})
    assert rp.get_trades("TAOUSDC", 3600.0, authoritative=True) == []


def test_current_price_realtime_cadence_surfaced_in_monitors(tmp_path, monkeypatch):
    """Verify summarize_fleet_sensor_status and check_cache_coherence enforce the unified <3.0s SSOT SLA."""
    import botcore

    # Friday 22:00 UTC (after US RTH close at 21:00 UTC) so RTH equities are closed while crypto is 24x7 open.
    now_s = 1_700_258_400.0
    monkeypatch.setattr("orchestratorOS.lib.technical_repair_ssot.time.time", lambda: now_s)
    assert ccc.CURRENT_PRICE_STALE_S == pytest.approx(botcore.PRICE_FRESHNESS_MAX_AGE_SEC)
    assert ccc.CURRENT_PRICE_STREAM_STALE_S == pytest.approx(botcore.PRICE_FRESHNESS_MAX_AGE_SEC)
    assert ccc.SHORT_TREND_STALE_S == pytest.approx(botcore.SHORT_TREND_FRESHNESS_MAX_AGE_SEC)

    cp_path = tmp_path / "cache_current_price.json"
    st_path = tmp_path / "cache_short_trend.json"
    st_path.write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": {"ts": now_s - 2.0, "current_price": 95000.0, "gradient_recent": 0.01},
                    "HYPEUSD": {"ts": now_s - 2.0, "current_price": 42.0, "gradient_recent": 0.02},
                    "SPCX_US_EQ": {"ts": now_s - 7200.0, "current_price": 12.5, "gradient_recent": 0.0},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ccc, "CACHEDB", str(tmp_path))
    monkeypatch.setattr(ccc, "expected_symbols", lambda: ["BTCUSDC", "HYPEUSD", "SPCX_US_EQ"])
    monkeypatch.setattr(ccc.time, "time", lambda: now_s)

    # 1) 3.5s old price (>= 3.0s SSOT SLA) fails both technical_repair_ssot and check_cache_coherence.
    cp_path.write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [[(now_s - 3.5) * 1000.0, 95000.0]],
                    "HYPEUSD": [[(now_s - 3.5) * 1000.0, 42.0]],
                    "SPCX_US_EQ": [[(now_s - 7200.0) * 1000.0, 12.5]],
                },
                "fetchtime": {
                    "BTCUSDC": (now_s - 3.5) * 1000.0,
                    "HYPEUSD": (now_s - 3.5) * 1000.0,
                    "SPCX_US_EQ": (now_s - 7200.0) * 1000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    sensors_stale = summarize_fleet_sensor_status(str(tmp_path))
    assert sensors_stale["current_price_cache"]["symbols_count"] == 3
    assert sensors_stale["current_price_cache"]["max_allowed_age_seconds"] == pytest.approx(
        botcore.PRICE_FRESHNESS_MAX_AGE_SEC
    )
    assert sensors_stale["current_price_cache"]["freshest_age_seconds"] == pytest.approx(3.5)
    assert sensors_stale["current_price_cache"]["ws_realtime_fresh"] is False
    assert ccc.main() == 1

    # 2) Partial staleness: BTCUSDC is 0.5s fresh, but HYPEUSD is 3.4s stale -> BOTH monitors fail!
    cp_path.write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [[(now_s - 0.5) * 1000.0, 95010.0]],
                    "HYPEUSD": [[(now_s - 3.4) * 1000.0, 42.1]],
                    "SPCX_US_EQ": [[(now_s - 7200.0) * 1000.0, 12.5]],
                },
                "fetchtime": {
                    "BTCUSDC": (now_s - 0.5) * 1000.0,
                    "HYPEUSD": (now_s - 3.4) * 1000.0,
                    "SPCX_US_EQ": (now_s - 7200.0) * 1000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    sensors_partial = summarize_fleet_sensor_status(str(tmp_path))
    assert sensors_partial["current_price_cache"]["freshest_age_seconds"] == pytest.approx(0.5)
    assert sensors_partial["current_price_cache"]["oldest_open_age_seconds"] == pytest.approx(3.4)
    assert sensors_partial["current_price_cache"]["ws_realtime_fresh"] is False
    assert ccc.main() == 1

    # 3) All open-market symbols < 3.0s fresh (closed RTH equity SPCX_US_EQ preserved from close) -> BOTH pass!
    cp_path.write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [[(now_s - 0.8) * 1000.0, 95010.0]],
                    "HYPEUSD": [[(now_s - 1.1) * 1000.0, 42.2]],
                    "SPCX_US_EQ": [[(now_s - 7200.0) * 1000.0, 12.5]],
                },
                "fetchtime": {
                    "BTCUSDC": (now_s - 0.8) * 1000.0,
                    "HYPEUSD": (now_s - 1.1) * 1000.0,
                    "SPCX_US_EQ": (now_s - 7200.0) * 1000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    sensors_fresh = summarize_fleet_sensor_status(str(tmp_path))
    assert sensors_fresh["current_price_cache"]["ws_realtime_fresh"] is True
    assert sensors_fresh["current_price_cache"]["oldest_open_age_seconds"] == pytest.approx(1.1)
    assert ccc.main() == 0


def test_supervisor_run_cycle_uses_passive_read_snapshot_without_mutating_telemetry_caches(tmp_path, monkeypatch) -> None:
    """AutonomousAIReconciler defaults to read_snapshot(allow_network=False, persist=False) and never mutates producer caches."""
    import inspect
    from pathlib import Path
    from cachepaths import resolve_cachedb_filepath

    sig = inspect.signature(AutonomousAIReconciler.harvest_sensors_telemetry)
    assert sig.parameters["allow_network"].default is False
    assert sig.parameters["persist"].default is False

    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)

    now_s = time.time()
    now_ms = int(now_s * 1000)
    save_json_state(
        str(resolve_cachedb_filepath(str(cache_dir / "cache_current_price.json"))),
        {"items": {"BTCUSDC": [[now_ms, 95000.0]]}, "fetchtime": {"BTCUSDC": now_ms}},
    )
    mb_path = Path(resolve_cachedb_filepath(str(cache_dir / "market_breadth_collect.json")))
    save_json_state(str(mb_path), {"advance_ratio": 0.61, "regime": "BULLISH_BREADTH", "ts": now_s - 3600.0})
    vb_path = Path(resolve_cachedb_filepath(str(cache_dir / "venue_balances_state.json")))
    save_json_state(
        str(vb_path),
        {
            "pos:binance:BTCUSDC": {
                "venue": "binance",
                "symbol": "BTCUSDC",
                "base": "BTC",
                "quote": "USDC",
                "price": 95000.0,
                "free_base": 0.5,
                "value_usd": 47500.0,
                "free_quote": 250.0,
                "ts": now_s - 10.0,
            },
            "cash:binance:USDC": {"venue": "binance", "asset": "USDC", "free": 250.0},
        },
    )
    save_json_state(
        str(tmp_path / "cachedb" / "orders" / "cache_order_open_binance.json"),
        {"items": {"BTCUSDC": []}, "fetchtime": {"BTCUSDC": int((now_s - 10.0) * 1000)}, "verified_ts": now_s - 10.0},
    )
    mb_before = mb_path.read_text(encoding="utf-8")
    vb_before = vb_path.read_text(encoding="utf-8")

    btc_inst = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    btc_inst._provider.free_balance.side_effect = AssertionError("Supervisor must not query live free_balance")
    btc_inst.open_orders.side_effect = AssertionError("Supervisor must not query live open_orders")
    monkeypatch.setattr(
        MarketBreadthCollector,
        "fetch",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Supervisor must not fetch live market breadth")),
    )

    mock_gw = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    mock_gw.load_tradable_instruments.return_value = {"BIN_BTC": btc_inst}
    auditor = DummyLlmClient({"summary": "ok", "market_trading_decisions": []})
    reconciler = _reconciler(
        tmp_path,
        mode="shadow",
        notify_enabled=False,
        gemini_auditor=auditor,
        intent_gateway=mock_gw,
    )

    snap = reconciler.harvest_sensors_telemetry(asset_scope="crypto")
    assert snap.source == "cachedb_read_only"
    assert snap.market_breadth["advance_ratio"] == pytest.approx(0.61)
    assert any(
        p.get("symbol") == "BTCUSDC" and p.get("free_base") == pytest.approx(0.5)
        for p in snap.portfolio_summary.get("tradable_positions", [])
    )

    reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    assert mb_path.read_text(encoding="utf-8") == mb_before
    assert vb_path.read_text(encoding="utf-8") == vb_before
    assert "free_BTC=0.5" in auditor.prompts[-1]


def test_proposal3_static_first_prompt_compact_resume_and_hold_output_diet():
    """Verify 3.1 Static-First KV-cache prefix stability, 3.2 compact resume prompt, and 3.3 HOLD output diet."""
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot

    empty_logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    s1 = TelemetrySensorSnapshot(
        prices_and_trends={"BTCUSDC": {"price": 90000.0, "chg_1h_pct": 0.1}},
        microstructure={},
        portfolio_summary={},
        evaluated_at_ts=1_795_000_000.0,
    )
    s2 = TelemetrySensorSnapshot(
        prices_and_trends={"BTCUSDC": {"price": 91250.0, "chg_1h_pct": 1.4}},
        microstructure={},
        portfolio_summary={},
        evaluated_at_ts=1_795_000_360.0,
    )

    p1 = build_supervisor_prompt(s1, empty_logs, topic_spec("auto_cryptotrade_executor"))
    p2 = build_supervisor_prompt(s2, empty_logs, topic_spec("auto_cryptotrade_executor"))

    # 3.1 Static-First: policy, interactive rules, and JSON schema precede LIVE TELEMETRY SNAPSHOT / Section 0
    marker = "LIVE TELEMETRY SNAPSHOT:\n"
    assert marker in p1 and marker in p2
    prefix1, dyn1 = p1.split(marker, 1)
    prefix2, dyn2 = p2.split(marker, 1)
    assert prefix1 == prefix2
    assert "INTERACTIVE THREAD RULES:" in prefix1
    assert '"market_trading_decisions":' in prefix1
    assert "### 0. CLOCK & SNAPSHOT" not in prefix1
    assert dyn1.startswith("### 0. CLOCK & SNAPSHOT")
    assert "$90,000.00" in dyn1 and "$91,250.00" in dyn2

    # SRE topic is also Static-First
    p_sre = build_supervisor_prompt(s1, empty_logs, topic_spec("auto_technical_repair"))
    sre_prefix, sre_dyn = p_sre.split(marker, 1)
    assert '"code_remediation":' in sre_prefix
    assert sre_dyn.startswith("### 0. CLOCK & SNAPSHOT")

    # 3.3 Output-Token Diet on routine pure HOLD turns
    assert "ULTRA-COMPACT" in prefix1
    assert "2-3 short bullet lines" in prefix1

    # 3.2 Compact continuation prompt cuts static overhead by >65% while preserving schema & telemetry
    p_compact = build_supervisor_prompt(
        s1, empty_logs, topic_spec("auto_cryptotrade_executor"), compact_rules=True
    )
    compact_prefix, compact_dyn = p_compact.split(marker, 1)
    assert "CONTINUATION TURN" in compact_prefix
    assert '"market_trading_decisions":' in compact_prefix
    assert compact_dyn.startswith("### 0. CLOCK & SNAPSHOT")
    assert len(compact_prefix) < len(prefix1) * 0.35

    # SRE ignores compact_rules and always sends full SRE instructions
    p_sre_compact = build_supervisor_prompt(
        s1, empty_logs, topic_spec("auto_technical_repair"), compact_rules=True
    )
    assert "Lead SRE and Autonomous Technical Repair Supervisor" in p_sre_compact


@llm_transport_doubles("cli")
def test_proposal3_warm_resume_lifecycle_and_detached_rest_fallback_safety(tmp_path, monkeypatch):
    """Verify 3.2 uses compact resume_prompt ONLY on active uncompacted warm turns, and full prompt otherwise."""
    import sqlite3
    import subprocess
    from datetime import datetime, timezone
    from pathlib import Path
    from intelligence.sentiment import llm_client as gc
    from orchestratorOS.agy.paths import resolve_bot_cli_base, resolve_ui_cli_base
    from orchestratorOS.agy.topics import (
        has_pending_ui_turn,
        is_topic_resume_warm,
        record_topic_turn,
    )
    from tests.conftest import setup_isolated_agy_stores

    setup_isolated_agy_stores(tmp_path, monkeypatch)
    monkeypatch.setenv("AGY_BOT_HOME", str(tmp_path / "bot_home"))
    bot_base = Path(resolve_bot_cli_base())
    (bot_base / "conversations").mkdir(parents=True, exist_ok=True)
    db_path = bot_base / "conversation_summaries.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE conversation_summaries ("
        "conversation_id text primary key, title text, preview text, "
        "last_modified_time datetime, project_id text, step_count integer, status text)"
    )
    conn.commit()
    conn.close()

    def _set_steps(cid: str, steps: int) -> None:
        (bot_base / "conversations" / f"{cid}.db").write_text("db", encoding="utf-8")
        c = sqlite3.connect(str(db_path))
        c.execute(
            "INSERT OR REPLACE INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cid, "t", "p", datetime.now(timezone.utc).isoformat(), "autonommptrade", steps, "CASCADE_RUN_STATUS_IDLE"),
        )
        c.commit()
        c.close()

    fake_bin = tmp_path / "agy-bot"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("LLM_TOPIC_COMPACT_STEPS", "18")
    monkeypatch.setenv("LLM_TOPIC_MAX_STEPS", "96")

    topic = "auto_cryptotrade_executor"
    cid = "cid-prop3-warm-1"
    full_prompt = "FULL_POLICY_MARKER\nLIVE TELEMETRY SNAPSHOT:\nBTC=90000"
    resume_prompt = "COMPACT_RESUME_MARKER\nLIVE TELEMETRY SNAPSHOT:\nBTC=90000"

    # 1. Fresh topic -> NOT warm
    assert is_topic_resume_warm(topic, cli_base=str(bot_base)) is False

    # 2. Record Turn 1 (uncompacted) -> thread becomes warm
    _set_steps(cid, 3)
    record_topic_turn(topic, cid, '{"summary": "turn1", "market_trading_decisions": []}', compacted=False, cli_base=str(bot_base))
    assert is_topic_resume_warm(topic, cli_base=str(bot_base), conversation_id=cid) is True

    # 3. LlmClient sends resume_prompt on warm resume turn
    seen_cli: list[tuple[Optional[str], str]] = []

    def _run_ok(cmd, **kwargs):
        p_txt = cmd[cmd.index("-p") + 1]
        conv = cmd[cmd.index("--conversation") + 1] if "--conversation" in cmd else None
        seen_cli.append((conv, p_txt))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"response": '{"summary": "warm", "market_trading_decisions": []}', "conversation_id": cid}),
            stderr="",
        )

    client = gc.LlmClient(cli_path=str(fake_bin), api_key="dummy-rest-key")
    with patch.object(gc.subprocess, "run", side_effect=_run_ok), \
         patch.object(gc, "prepare_topic_session", return_value=gc.TopicSession(cid, "", False)), \
         patch.object(gc, "record_topic_turn"):
        res = client.query_json(full_prompt, topic_key=topic, resume_prompt=resume_prompt, timeout_sec=60.0)
    assert res and res["summary"] == "warm"
    assert len(seen_cli) == 1
    assert seen_cli[0][0] == cid
    assert "COMPACT_RESUME_MARKER" in seen_cli[0][1]
    assert "FULL_POLICY_MARKER" not in seen_cli[0][1]

    # 4. If resuming warm thread fails, detached one-off fallback MUST send FULL prompt
    seen_fallback: list[tuple[Optional[str], str]] = []

    def _run_detached(cmd, **kwargs):
        p_txt = cmd[cmd.index("-p") + 1]
        conv = cmd[cmd.index("--conversation") + 1] if "--conversation" in cmd else None
        seen_fallback.append((conv, p_txt))
        if conv is not None:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="transient resume failure")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"response": '{"summary": "detached", "market_trading_decisions": []}', "conversation_id": "cid-detached-2"}),
            stderr="",
        )

    with patch.object(gc.subprocess, "run", side_effect=_run_detached), \
         patch.object(gc, "prepare_topic_session", return_value=gc.TopicSession(cid, "", False)), \
         patch.object(gc, "record_topic_turn"):
        res_det = client.query_json(full_prompt, topic_key=topic, resume_prompt=resume_prompt, timeout_sec=60.0)
    assert res_det and res_det["summary"] == "detached"
    assert len(seen_fallback) == 2
    assert seen_fallback[0][0] == cid and "COMPACT_RESUME_MARKER" in seen_fallback[0][1]
    assert seen_fallback[1][0] is None and "FULL_POLICY_MARKER" in seen_fallback[1][1]
    assert "COMPACT_RESUME_MARKER" not in seen_fallback[1][1]

    # 5. REST API fallback ALWAYS receives FULL prompt
    rest_seen: list[str] = []

    def _fake_rest(url, body, timeout=15.0):
        rest_seen.append(body["contents"][0]["parts"][0]["text"])
        return {"candidates": [{"content": {"parts": [{"text": '{"summary": "rest_ok"}'}]}}]}

    with patch.object(gc.subprocess, "run", return_value=subprocess.CompletedProcess(["agy"], 1, stdout="", stderr="cli down")), \
         patch.object(gc, "prepare_topic_session", return_value=gc.TopicSession(cid, "", False)), \
         patch.object(gc, "fetch_json_post", side_effect=_fake_rest), \
         llm_transport_doubles("cli", "rest"):
        res_rest = client.query_json(full_prompt, topic_key=topic, resume_prompt=resume_prompt, timeout_sec=60.0)
    assert res_rest and res_rest["summary"] == "rest_ok"
    assert rest_seen and "FULL_POLICY_MARKER" in rest_seen[0]
    assert "COMPACT_RESUME_MARKER" not in rest_seen[0]

    # 6. After /compact, thread is NO LONGER warm (even if a Web UI chat adds steps before the next bot turn)
    _set_steps(cid, 20)
    record_topic_turn(topic, cid, '{"summary": "pre_compact"}', compacted=True, cli_base=str(bot_base))
    assert is_topic_resume_warm(topic, cli_base=str(bot_base), conversation_id=cid) is False
    _set_steps(cid, 22)  # simulated Web UI user chat turn right after /compact
    assert is_topic_resume_warm(topic, cli_base=str(bot_base), conversation_id=cid) is False

    # 7. Next uncompacted full turn re-warms the thread
    _set_steps(cid, 24)
    record_topic_turn(topic, cid, '{"summary": "post_compact_full"}', compacted=False, cli_base=str(bot_base))
    assert is_topic_resume_warm(topic, cli_base=str(bot_base), conversation_id=cid) is True

    # 7b. Scheduled slow-turn rotation (pending_rotation=True) marks thread COLD so next turn sends full policy
    record_topic_turn(topic, cid, '{"summary": "slow_turn"}', compacted=False, schedule_rotation=True, cli_base=str(bot_base))
    assert is_topic_resume_warm(topic, cli_base=str(bot_base), conversation_id=cid) is False
    record_topic_turn(topic, cid, '{"summary": "post_slow_clear"}', compacted=False, cli_base=str(bot_base))
    assert is_topic_resume_warm(topic, cli_base=str(bot_base), conversation_id=cid) is True

    # 8. has_pending_ui_turn detects newer user steps in Web UI summary store (read-only)
    ui_base = Path(resolve_ui_cli_base())
    (ui_base / "conversations").mkdir(parents=True, exist_ok=True)
    ui_db_path = ui_base / "conversation_summaries.db"
    uconn = sqlite3.connect(str(ui_db_path))
    uconn.execute(
        "CREATE TABLE IF NOT EXISTS conversation_summaries ("
        "conversation_id text primary key, title text, preview text, "
        "last_modified_time datetime, project_id text, step_count integer, status text)"
    )
    uconn.execute(
        "INSERT OR REPLACE INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?)",
        (cid, "t", "p", datetime.now(timezone.utc).isoformat(), "autonommptrade", 24, "CASCADE_RUN_STATUS_IDLE"),
    )
    uconn.commit()
    uconn.close()
    assert has_pending_ui_turn(topic, cli_base=str(bot_base), ui_cli_base=str(ui_base)) is False
    uconn2 = sqlite3.connect(str(ui_db_path))
    uconn2.execute("UPDATE conversation_summaries SET step_count = 26 WHERE conversation_id = ?", (cid,))
    uconn2.commit()
    uconn2.close()
    assert has_pending_ui_turn(topic, cli_base=str(bot_base), ui_cli_base=str(ui_base)) is True


@llm_transport_doubles("cli")
def test_proposal3_delta_gate_and_dynamic_high_effort_escalation(tmp_path, monkeypatch):
    """Verify 3.4 Smart No-Op Delta-Gate skips quiet flat cycles (heartbeat-only) and escalates high-signal cycles."""
    from types import SimpleNamespace
    from state_io import read_json_dict
    from orchestratorOS.supervisor.crypto_executor_delta_gate import (
        evaluate_crypto_executor_delta_gate,
        is_extreme_stakes_delta_gate_wakeup,
    )
    from orchestratorOS.supervisor import autonomous_ai_reconciler as aar_mod
    from tests.conftest import setup_isolated_agy_stores

    setup_isolated_agy_stores(tmp_path, monkeypatch)
    monkeypatch.setenv("AGY_BOT_HOME", str(tmp_path / "bot_home"))
    monkeypatch.setenv("AI_DELTA_GATE_ENABLED", "true")
    monkeypatch.setenv("AI_DELTA_GATE_MAX_IDLE_MULT", "3.0")
    monkeypatch.setenv("AI_DELTA_GATE_MIN_PRICE_MOVE_PCT", "0.35")
    monkeypatch.setenv("AI_HIGH_EFFORT_PRICE_MOVE_PCT", "1.0")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    high_model = os.environ["LLM_HIGH_STAKE_MODEL"].strip()

    t0 = 1_795_000_000.0
    base_sensors = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 90000.0}, "TAOUSDC": {"price": 300.0}},
        portfolio_summary={"open_limit_orders": [], "recent_orders": {}},
        sentiment_advisor={"ts": t0 - 600.0},
        geopolitical_threat={"ts": t0 - 600.0, "threat_level": "LOW", "risk_score": 0.15},
        source_timestamps={},
    )
    prev_hold = {
        "ts": t0,
        "mode": "shadow",
        "model_used": "gemini-4-neon-medium",
        "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.5}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 90000.0, "TAOUSDC": 300.0},
            "macro_ts": t0 - 600.0,
            "geo_ts": t0 - 600.0,
            "latest_fill_ts": 0.0,
            "open_order_ids": [],
        },
    }

    # 1. Pure unit checks on evaluate_crypto_executor_delta_gate
    skip, rsn, hi, _ = evaluate_crypto_executor_delta_gate(base_sensors, prev_hold, now_ts=t0 + 360.0)
    assert skip is True and "quiet_flat" in rsn and hi is False

    # Empty prices never skip
    skip_empty, rsn_empty, _, _ = evaluate_crypto_executor_delta_gate(
        SimpleNamespace(prices_and_trends={}, portfolio_summary={}), prev_hold, now_ts=t0 + 360.0
    )
    assert skip_empty is False and rsn_empty == "no_price_baseline"

    # Cumulative move >= 0.35% wakes up (medium effort if < 1.0%)
    moved_med = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 90400.0}, "TAOUSDC": {"price": 300.0}},
        portfolio_summary={"open_limit_orders": [], "recent_orders": {}},
        sentiment_advisor={"ts": t0 - 600.0},
        geopolitical_threat={"ts": t0 - 600.0, "threat_level": "LOW", "risk_score": 0.15},
    )
    skip_m, rsn_m, hi_m, _ = evaluate_crypto_executor_delta_gate(moved_med, prev_hold, now_ts=t0 + 360.0)
    assert skip_m is False and "price_move" in rsn_m and hi_m is False

    # Large move >= 1.0% wakes up AND escalates to high effort
    moved_hi = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 91100.0}, "TAOUSDC": {"price": 300.0}},
        portfolio_summary={"open_limit_orders": [], "recent_orders": {}},
        sentiment_advisor={"ts": t0 - 600.0},
        geopolitical_threat={"ts": t0 - 600.0, "threat_level": "LOW", "risk_score": 0.15},
    )
    skip_h, _, hi_h, _ = evaluate_crypto_executor_delta_gate(moved_hi, prev_hold, now_ts=t0 + 360.0)
    assert skip_h is False and hi_h is True

    # Max idle elapsed (>= 1080s) wakes up
    skip_idle, rsn_idle, _, _ = evaluate_crypto_executor_delta_gate(base_sensors, prev_hold, now_ts=t0 + 1080.0)
    assert skip_idle is False and "max_idle_elapsed" in rsn_idle

    # New fill wakes up AND escalates to high effort
    fill_sensors = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 90000.0}, "TAOUSDC": {"price": 300.0}},
        portfolio_summary={"open_limit_orders": [], "recent_orders": {"BTCUSDC": {"last_buy": {"ts_ms": int((t0 + 120.0) * 1000)}}}},
        sentiment_advisor={"ts": t0 - 600.0},
        geopolitical_threat={"ts": t0 - 600.0, "threat_level": "LOW", "risk_score": 0.15},
    )
    skip_f, rsn_f, hi_f, _ = evaluate_crypto_executor_delta_gate(fill_sensors, prev_hold, now_ts=t0 + 360.0)
    assert skip_f is False and rsn_f == "new_fill" and hi_f is True
    # New fill preempts simultaneous price_move and max_idle_elapsed so Section 0 Trigger always surfaces the fill
    fill_with_move_sensors = SimpleNamespace(
        **{
            **fill_sensors.__dict__,
            "prices_and_trends": {"BTCUSDC": {"price": 90600.0}, "TAOUSDC": {"price": 300.0}},
        }
    )
    assert evaluate_crypto_executor_delta_gate(fill_with_move_sensors, prev_hold, now_ts=t0 + 1200.0)[:3] == (
        False,
        "new_fill",
        True,
    )
    # INVALIDATED trade plan preempts TARGET_HIT on another symbol so extreme-stakes (-xhigh) escalation is never masked
    mixed_plan_sensors = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "portfolio_summary": {
                "open_limit_orders": [],
                "recent_orders": {},
                "active_ai_trade_plans": [
                    {
                        "venue": "binance",
                        "symbol": "BTCUSDC",
                        "side": "BUY",
                        "order_state": "FILLED",
                        "invalidation_px": 88000.0,
                        "target_px": 89900.0,
                        "status": "ACTIVE",
                    },
                    {
                        "venue": "binance",
                        "symbol": "TAOUSDC",
                        "side": "BUY",
                        "order_state": "FILLED",
                        "invalidation_px": 305.0,
                        "target_px": 330.0,
                        "status": "ACTIVE",
                    },
                ],
            },
        }
    )
    skip_mp, rsn_mp, hi_mp, _ = evaluate_crypto_executor_delta_gate(mixed_plan_sensors, prev_hold, now_ts=t0 + 360.0)
    assert (skip_mp, rsn_mp, hi_mp) == (False, "trade_plan_invalidated(TAOUSDC)", True)
    assert is_extreme_stakes_delta_gate_wakeup(rsn_mp, sensors=mixed_plan_sensors, prev_eval=prev_hold) is True
    # Partial fill attention flag preempts lower-priority stale_or_far on an earlier open order
    prev_two_orders = {
        **prev_hold,
        "delta_gate_meta": {**prev_hold["delta_gate_meta"], "open_order_ids": ["ord-stale", "ord-part"]},
    }
    mixed_attn_sensors = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "portfolio_summary": {
                "open_limit_orders": [
                    {"order_id": "ord-stale", "dist_from_spot_pct": -6.0, "fill_prob_1h_pct": 2.0},
                    {"order_id": "ord-part", "status": "PARTIALLY_FILLED", "filled_qty": 0.25},
                ],
                "recent_orders": {},
            },
        }
    )
    assert evaluate_crypto_executor_delta_gate(mixed_attn_sensors, prev_two_orders, now_ts=t0 + 360.0)[:2] == (
        False,
        "open_order_partial_fill",
    )

    # Macro update, geo shock, near-fill/stale/wall-trapped open order, UI turn, and focus_symbols all wake up
    macro_upd = SimpleNamespace(**{**base_sensors.__dict__, "sentiment_advisor": {"ts": t0 + 100.0}})
    assert evaluate_crypto_executor_delta_gate(macro_upd, prev_hold, now_ts=t0 + 360.0)[:2] == (False, "macro_update")

    geo_upd = SimpleNamespace(**{**base_sensors.__dict__, "geopolitical_threat": {"ts": t0 + 100.0, "threat_level": "CRITICAL", "risk_score": 0.9}})
    assert evaluate_crypto_executor_delta_gate(geo_upd, prev_hold, now_ts=t0 + 360.0)[:3] == (False, "geo_update", True)
    geo_crit_low_score = SimpleNamespace(
        **{**base_sensors.__dict__, "geopolitical_threat": {"ts": t0 + 100.0, "threat_level": "CRITICAL_SHOCK", "risk_score": 0.55}}
    )
    assert evaluate_crypto_executor_delta_gate(geo_crit_low_score, prev_hold, now_ts=t0 + 360.0)[:3] == (False, "geo_update", True)

    # Resting LIMIT approaching fill (<=0.50% from spot) is the intended outcome and must NOT wake the LLM (0% conversion noise)
    prev_with_order = {**prev_hold, "delta_gate_meta": {**prev_hold["delta_gate_meta"], "open_order_ids": ["ord-1"]}}
    near_fill_s = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "portfolio_summary": {
                "open_limit_orders": [{"order_id": "ord-1", "dist_from_spot_pct": 0.25, "fill_prob_1h_pct": 65.0}],
                "recent_orders": {},
            },
        }
    )
    assert evaluate_crypto_executor_delta_gate(near_fill_s, prev_with_order, now_ts=t0 + 360.0)[0] is True

    # An order resting behind a wall is reported in its Note and never wakes the LLM by itself; a flag the
    # retired wall-trapped wake left in the persisted state is dropped without a wakeup.
    behind_wall_s = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "portfolio_summary": {
                "open_limit_orders": [{
                    "order_id": "ord-1", "dist_from_spot_pct": 1.8, "fill_prob_1h_pct": 25.0,
                    "wall_queue_pos": "BEHIND_ASK_WALL", "ask_wall_ahead_px": 91500.0,
                }],
                "recent_orders": {},
            },
        }
    )
    prev_retired_flag = {
        **prev_hold,
        "delta_gate_meta": {**prev_with_order["delta_gate_meta"], "order_attention_flags": {"ord-1": "open_order_wall_trapped"}},
    }
    for prev_bw in (prev_with_order, prev_retired_flag):
        skip_bw, _, _, bw_meta = evaluate_crypto_executor_delta_gate(behind_wall_s, prev_bw, now_ts=t0 + 360.0)
        assert skip_bw is True and bw_meta["order_attention_flags"] == {}
    # Deep passive capitulation bids (DEEP_PASSIVE_BID / FAR_ABOVE_ASK_WALL) do not wake the LLM either
    deep_passive_s = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "portfolio_summary": {
                "open_limit_orders": [
                    {
                        "order_id": "ord-1",
                        "dist_from_spot_pct": -3.09,
                        "fill_prob_1h_pct": 10.2,
                        "wall_queue_pos": "DEEP_PASSIVE_BID",
                        "bid_wall_ahead_px": 0.1455,
                    }
                ],
                "recent_orders": {},
            },
        }
    )
    skip_dp, _, _, dp_meta = evaluate_crypto_executor_delta_gate(deep_passive_s, prev_with_order, now_ts=t0 + 360.0)
    assert skip_dp is True and dp_meta["order_attention_flags"] == {}
    # Nor does a bid behind a near-spot top-of-book wall (BEHIND_BID_WALL)
    near_spot_wall_s = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "portfolio_summary": {
                "open_limit_orders": [
                    {
                        "order_id": "ord-1",
                        "dist_from_spot_pct": -1.31,
                        "fill_prob_1h_pct": 28.4,
                        "wall_queue_pos": "BEHIND_BID_WALL",
                        "bid_wall_ahead_px": 60409.92,
                        "bid_wall_ahead_usd": 428546.0,
                    }
                ],
                "recent_orders": {},
            },
        }
    )
    skip_nsw, _, _, nsw_meta = evaluate_crypto_executor_delta_gate(near_spot_wall_s, prev_with_order, now_ts=t0 + 360.0)
    assert skip_nsw is True and nsw_meta["order_attention_flags"] == {}

    # Identical-verdict macro_update / geo_update refreshes do NOT wake the LLM, whereas real verdict shifts DO wake it
    prev_with_verdicts = {
        **prev_hold,
        "delta_gate_meta": {
            **prev_hold["delta_gate_meta"],
            "macro_verdict": "CAUTION|HIGH|HOLD|COUPLED_RISK_OFF",
            "geo_verdict": "NORMAL|NONE",
        },
    }
    same_macro_s = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "sentiment_advisor": {
                "ts": t0 + 180.0,
                "market_bias": "CAUTION",
                "risk_level": "HIGH",
                "recommended_action": "HOLD",
                "cross_asset_regime": "COUPLED_RISK_OFF",
            },
            "geopolitical_threat": {"ts": t0 + 180.0, "threat_level": "NORMAL", "recommended_brake": "NONE", "risk_score": 0.15},
        }
    )
    assert evaluate_crypto_executor_delta_gate(same_macro_s, prev_with_verdicts, now_ts=t0 + 360.0)[0] is True
    changed_macro_s = SimpleNamespace(
        **{
            **same_macro_s.__dict__,
            "sentiment_advisor": {
                "ts": t0 + 180.0,
                "market_bias": "BEARISH",
                "risk_level": "EXTREME",
                "recommended_action": "DEFENSIVE",
                "cross_asset_regime": "COUPLED_RISK_OFF",
            },
        }
    )
    assert evaluate_crypto_executor_delta_gate(changed_macro_s, prev_with_verdicts, now_ts=t0 + 360.0)[:2] == (False, "macro_update")
    changed_geo_s = SimpleNamespace(
        **{
            **same_macro_s.__dict__,
            "geopolitical_threat": {"ts": t0 + 180.0, "threat_level": "ELEVATED", "recommended_brake": "DOWNSCALE_50", "risk_score": 0.55},
        }
    )
    assert evaluate_crypto_executor_delta_gate(changed_geo_s, prev_with_verdicts, now_ts=t0 + 360.0)[:2] == (False, "geo_update")

    assert evaluate_crypto_executor_delta_gate(base_sensors, prev_hold, now_ts=t0 + 360.0, ui_turn_pending=True)[:2] == (False, "ui_turn_pending")
    skip_foc, rsn_foc, hi_foc, _ = evaluate_crypto_executor_delta_gate(
        base_sensors, prev_hold, now_ts=t0 + 360.0, focus_symbols=["BTCUSDC"]
    )
    assert skip_foc is False and "focus_symbols" in rsn_foc and hi_foc is True
    # Standalone HOLD with cancel_bot_open_orders=True but empty cancel_order_ids is a gateway no-op (not actionable),
    # whereas HOLD with explicit cancel_order_ids IS actionable and wakes the next Delta-Gate cycle.
    prev_noop_hold_cancel = {
        **prev_hold,
        "market_trading_decisions": [{"decision": "HOLD", "symbol": "BTCUSDC", "cancel_bot_open_orders": True, "cancel_order_ids": []}],
    }
    assert evaluate_crypto_executor_delta_gate(base_sensors, prev_noop_hold_cancel, now_ts=t0 + 360.0)[0] is True
    prev_real_hold_cancel = {
        **prev_hold,
        "market_trading_decisions": [{"decision": "HOLD", "symbol": "BTCUSDC", "cancel_bot_open_orders": True, "cancel_order_ids": ["567278998"]}],
    }
    assert evaluate_crypto_executor_delta_gate(base_sensors, prev_real_hold_cancel, now_ts=t0 + 360.0)[:2] == (
        False,
        "prev_eval_actionable",
    )
    # Unactionable zero-capacity symbols (e.g. flat SELL-only xStock ANTxUSD) do not trigger Delta-Gate price_move wakeups
    unactionable_xstock_s = SimpleNamespace(
        **{
            **base_sensors.__dict__,
            "prices_and_trends": {"BTCUSDC": {"price": 90010.0}, "ANTxUSD": {"price": 88.50}},
            "portfolio_summary": {
                "tradable_positions": [
                    {"venue": "binance", "symbol": "BTCUSDC", "price": 90010.0, "effective_max_buy_usd": 2000.0, "effective_max_sell_usd": 2000.0},
                    {"venue": "kraken", "symbol": "ANTxUSD", "price": 88.50, "effective_max_buy_usd": 0.0, "effective_max_sell_usd": 0.0},
                ],
                "open_limit_orders": [],
                "recent_orders": {},
            },
        }
    )
    prev_with_antx = {
        **prev_hold,
        "delta_gate_meta": {**prev_hold["delta_gate_meta"], "eval_prices": {"BTCUSDC": 90000.0, "ANTxUSD": 87.20}},
    }
    skip_unact, rsn_unact, hi_unact, _ = evaluate_crypto_executor_delta_gate(
        unactionable_xstock_s, prev_with_antx, now_ts=t0 + 360.0
    )
    assert skip_unact is True and "quiet_flat" in rsn_unact and hi_unact is False

    # Same-call pool exhaustion skips sibling models (neon-medium after neon-high 429) and marks Claude pool symmetrically
    import subprocess as _sp
    from intelligence.sentiment.llm_client import LlmClient
    from state_io import atomic_write_json

    q_state = tmp_path / "quota_pool_test.json"
    atomic_write_json(
        str(q_state),
        {
            "checked_ts": t0,
            "available_credits": 0.0,
            "buckets": {
                "gemini-4-neon-high": 0.0,
                "gemini-4-neon-medium": 0.0,
                "claude-sonnet-5-5-medium": 0.5,
                "claude-sonnet-5-5-high": 0.5,
            },
            "runtime_exhausted": {},
        },
    )
    monkeypatch.setattr(LlmClient, "_get_quota_state_path", staticmethod(lambda: str(q_state)))
    LlmClient._record_model_quota_exhausted("claude-sonnet-5-5-medium")
    assert LlmClient._QUOTA_MEM_CACHE["buckets"]["claude-sonnet-5-5-medium"] == 0.0
    assert LlmClient._QUOTA_MEM_CACHE["buckets"]["claude-sonnet-5-5-high"] == 0.0

    seen_429_models: list[str] = []
    client_429 = LlmClient(
        cli_path="/bin/false",
        api_key="",
        fallback_models=["gemini-4-neon-medium", "claude-sonnet-5-5-medium"],
    )
    monkeypatch.setattr(
        client_429,
        "probe_live_model_quota",
        lambda **_kw: {
            "checked_ts": time.time(),
            "available_credits": 0.0,
            "buckets": {"gemini-4-neon-high": 0.0, "gemini-4-neon-medium": 0.0, "claude-sonnet-5-5-medium": 0.0},
            "runtime_exhausted": {
                "gemini-4-neon-high": time.time() + 60.0,
                "gemini-4-neon-medium": time.time() + 60.0,
                "claude-sonnet-5-5-medium": time.time() + 60.0,
            },
        },
    )
    monkeypatch.setattr(
        client_429,
        "_execute_cli",
        lambda _cid, _txt, _to, cli_m, *_rest, **_kw: (
            seen_429_models.append(cli_m)
            or _sp.CompletedProcess(
                ["agy"], returncode=3, stdout="", stderr="error: Your AI credits balance is too low to continue."
            )
        ),
    )
    assert client_429.query_text("ping", model="gemini-4-neon-high", cache_ttl_sec=0.0) is None
    assert seen_429_models == ["gemini-4-neon-high", "claude-sonnet-5-5-medium"]

    # 2. End-to-end AutonomousAIReconciler.run_cycle verification (heartbeat-only skip + effort escalation)
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    mock_gw = MagicMock(min_confidence=0.85, max_notional_usd=2000.0, min_notional_usd=10.0)
    mock_gw.submit.return_value = None
    auditor = DummyLlmClient({"summary": "HOLD quiet", "market_trading_decisions": [{"decision": "HOLD", "symbol": "BTCUSDC", "confidence": 0.9}]})
    reconciler = _reconciler(tmp_path, mode="shadow", notify_enabled=False, gemini_auditor=auditor, intent_gateway=mock_gw)

    cycle_clock = [t0]
    cycle_sensors = [base_sensors]
    ui_pending = [False]
    monkeypatch.setattr(aar_mod.time, "time", lambda: cycle_clock[0])
    monkeypatch.setattr(reconciler, "harvest_sensors_telemetry", lambda **_kw: cycle_sensors[0])
    monkeypatch.setattr(aar_mod, "has_pending_ui_turn", lambda _tk: ui_pending[0])

    # Cycle 1: No prev eval -> runs LLM, writes eval + heartbeat, records delta_gate_meta
    rep1 = reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    assert auditor.call_count == 1
    assert "model" not in auditor.calls[-1][1]
    assert "resume_prompt" in auditor.calls[-1][1]
    assert rep1.delta_gate_meta["eval_prices"]["BTCUSDC"] == 90000.0
    eval_path = cache_dir / "auto_cryptotrade_executor_eval.json"
    hb_path = cache_dir / "auto_cryptotrade_executor.heartbeat"
    eval_before_bytes = eval_path.read_bytes()
    eval_before_mtime = eval_path.stat().st_mtime

    # Cycle 2: Quiet flat (+0.10%, 6m later) -> SKIPS LLM, refreshes ONLY heartbeat (eval untouched!)
    cycle_clock[0] = t0 + 360.0
    cycle_sensors[0] = SimpleNamespace(
        **{**base_sensors.__dict__, "prices_and_trends": {"BTCUSDC": {"price": 90090.0}, "TAOUSDC": {"price": 300.2}}}
    )
    rep2 = reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    assert auditor.call_count == 1
    assert rep2.model_used == "delta_gate_skip"
    assert eval_path.read_bytes() == eval_before_bytes
    assert eval_path.stat().st_mtime == eval_before_mtime
    hb2 = read_json_dict(str(hb_path))
    assert hb2["ts"] == pytest.approx(t0 + 360.0)
    assert hb2["delta_gate_skipped"] is True

    # Cycle 3: Pending Web UI user chat turn wakes up even on flat prices
    ui_pending[0] = True
    cycle_clock[0] = t0 + 500.0
    reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    assert auditor.call_count == 2
    assert "model" not in auditor.calls[-1][1]
    ui_pending[0] = False

    # Cycle 4: Large price move (+1.3%) wakes up AND escalates to LLM_HIGH_STAKE_MODEL
    cycle_clock[0] = t0 + 620.0
    cycle_sensors[0] = SimpleNamespace(
        **{**base_sensors.__dict__, "prices_and_trends": {"BTCUSDC": {"price": 91300.0}, "TAOUSDC": {"price": 300.2}}}
    )
    reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    assert auditor.call_count == 3
    assert auditor.calls[-1][1].get("model") == high_model

    # Cycle 5: Explicit LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR override disables auto-escalation
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", "gemini-4-neon-medium")
    cycle_clock[0] = t0 + 700.0
    reconciler.run_cycle(topic_key="auto_cryptotrade_executor", focus_symbols=["BTCUSDC"])
    assert auditor.call_count == 4
    assert "model" not in auditor.calls[-1][1]

    # Cycle 6: Production cachedb/system/ subdomain routing resolves prev_eval cleanly (never falls into no_prev_eval)
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    sys_dir = cache_dir / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    sub_eval_path = sys_dir / "auto_cryptotrade_executor_eval.json"
    eval_path.replace(sub_eval_path)
    assert not eval_path.exists()
    cycle_clock[0] = t0 + 820.0
    cycle_sensors[0] = SimpleNamespace(
        **{**base_sensors.__dict__, "prices_and_trends": {"BTCUSDC": {"price": 91320.0}, "TAOUSDC": {"price": 300.2}}}
    )
    rep6 = reconciler.run_cycle(topic_key="auto_cryptotrade_executor")
    assert auditor.call_count == 4
    assert rep6.model_used == "delta_gate_skip"

    # Cycle 7: Near-zero primary quota (<= LLM_QUOTA_LOW_WARN_FRACTION) suppresses -high escalation to conserve pool
    (sys_dir / "llm_quota_status.json").write_text(
        json.dumps({"available_credits": 0.0, "buckets": {high_model: 0.075}}),
        encoding="utf-8",
    )
    cycle_clock[0] = t0 + 860.0
    reconciler.run_cycle(topic_key="auto_cryptotrade_executor", focus_symbols=["BTCUSDC"])
    assert auditor.call_count == 5
    assert "model" not in auditor.calls[-1][1]


def test_proposal4a_structured_trade_plans_3c_memory_and_delta_gate_trigger():
    """Verify 4A invalidation_px/target_px extraction, Section 3C memory persistence, and Delta-Gate high-effort trigger."""
    from types import SimpleNamespace
    from orchestratorOS.supervisor.crypto_executor_delta_gate import evaluate_crypto_executor_delta_gate
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section
    from providers.intent_state import (
        extract_intent_notional,
        extract_intent_trade_plan_levels,
        normalize_trading_decisions,
        validate_and_build_intent_dict,
    )
    from providers.intent_telemetry import summarize_active_ai_trade_plans

    # 1. Prompt schema includes invalidation_px & target_px and stays within compression bounds
    #    (clock pinned to the longest macro calendar line so the word budget does not depend on the hour of the run)
    p_full = build_supervisor_prompt(
        SimpleNamespace(evaluated_at_ts=PEAK_MACRO_CALENDAR_TS),
        LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0),
        topic_spec("auto_cryptotrade_executor"),
    )
    assert '"invalidation_px": 57800.0, "target_px": 62500.0' in p_full
    assert len(p_full) < 9000
    assert len(p_full.split()) < 1150

    # 2. Geometric extraction & validation (drops inverted/hallucinated levels cleanly; target_price stays limit_price alias)
    assert extract_intent_trade_plan_levels(
        {"decision": "BUY", "limit_price": 90000.0, "invalidation_px": 88500.0, "target_px": 93000.0}
    ) == (88500.0, 93000.0)
    assert extract_intent_trade_plan_levels(
        {"decision": "BUY", "limit_price": 90000.0, "invalidation_px": 91000.0, "target_px": 88000.0}
    ) == (None, None)
    assert extract_intent_trade_plan_levels(
        {"decision": "SELL", "limit_price": 90000.0, "invalidation_px": 91500.0, "target_px": 86500.0}
    ) == (91500.0, 86500.0)
    # Legacy target_price must NOT be misread as target_px
    assert extract_intent_trade_plan_levels(
        {"decision": "BUY", "target_price": 90000.0}
    ) == (None, None)

    decs = normalize_trading_decisions({
        "market_trading_decisions": [{
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 89500.0,
            "invalidation_px": 88100.0,
            "target_px": 92200.0,
            "confidence": 0.91,
            "suggested_notional_usd": 500.0,
        }]
    })
    assert decs[0]["invalidation_px"] == 88100.0 and decs[0]["target_px"] == 92200.0

    rec = validate_and_build_intent_dict(
        decs[0],
        source="auto_cryptotrade_executor",
        min_confidence=0.85,
        min_notional_usd=10.0,
        max_notional_usd=2000.0,
        existing_intents=[],
        now_ts=1_795_000_000.0,
    )
    assert rec is not None and rec["invalidation_px"] == 88100.0 and rec["target_px"] == 92200.0

    # 3. Active trade plan telemetry retains active/triggered plans, clears closed/superseded plans, and renders in Section 3C
    t0 = 1_795_000_000.0
    intents_hist = [
        {
            "intent_id": "buy_btc_1",
            "timestamp": t0 - 7200.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 89500.0,
            "invalidation_px": 88100.0,
            "target_px": 92200.0,
            "suggested_notional_usd": 500.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "b1", "status": "FILLED", "avgPrice": "89500.0", "executedQty": "0.0056"},
        },
        {
            "intent_id": "buy_tao_1",
            "timestamp": t0 - 5400.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 300.0,
            "invalidation_px": 285.0,
            "target_px": 330.0,
            "suggested_notional_usd": 300.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "t1", "status": "FILLED", "avgPrice": "300.0", "executedQty": "1.0"},
        },
        {
            # Exited TAO via newer AI SELL with no reload plan -> supersedes buy_tao_1
            "intent_id": "sell_tao_2",
            "timestamp": t0 - 1800.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 318.0,
            "suggested_notional_usd": 318.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "t2", "status": "FILLED", "avgPrice": "318.0", "executedQty": "1.0"},
        },
        {
            # Exited ARB externally (value_usd == 0 in tradable_positions) -> zombie plan omitted
            "intent_id": "buy_arb_1",
            "timestamp": t0 - 3600.0,
            "decision": "BUY",
            "symbol": "ARBUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 1.0,
            "invalidation_px": 0.90,
            "target_px": 1.15,
            "suggested_notional_usd": 200.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "a1", "status": "FILLED", "avgPrice": "1.0", "executedQty": "200.0"},
        },
    ]
    positions = [
        {"venue": "binance", "symbol": "BTCUSDC", "price": 90000.0, "value_usd": 504.0},
        {"venue": "binance", "symbol": "TAOUSDC", "price": 315.0, "value_usd": 0.0},
        {"venue": "binance", "symbol": "ARBUSDC", "price": 1.02, "value_usd": 0.0},
    ]
    plans = summarize_active_ai_trade_plans(
        intents_hist, "crypto", t0, extract_intent_notional, tradable_positions=positions
    )
    assert len(plans) == 1
    assert plans[0]["symbol"] == "BTCUSDC"
    assert plans[0]["status"] == "ACTIVE"
    assert plans[0]["target_px"] == 92200.0 and plans[0]["invalidation_px"] == 88100.0

    sec3c = "\n".join(_format_portfolio_section({"active_ai_trade_plans": plans}, "crypto"))
    assert "Active AI Trade Plans (Persistent Exit/Invalidation Memory):" in sec3c
    assert "[binance] BTCUSDC BUY@89500" in sec3c
    assert "target=92200" in sec3c and "invalidation=88100" in sec3c and "[ACTIVE]" in sec3c

    # 4. Delta-Gate synergy: crossing invalidation_px/target_px wakes immediately + escalates to high effort
    prev_eval = {
        "ts": t0,
        "mode": "shadow",
        "model_used": "gemini-4-neon-medium",
        "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.5}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 88200.0},
            "macro_ts": 0.0,
            "geo_ts": 0.0,
            "latest_fill_ts": 0.0,
            "open_order_ids": [],
            "plan_states": {"binance:BTCUSDC:BUY": "ACTIVE"},
        },
    }
    # Tiny -0.17% tick (88200 -> 88050, below 0.35% threshold) breaches invalidation_px=88100 -> instant high-effort wakeup!
    breach_sensors = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 88050.0}},
        portfolio_summary={
            "open_limit_orders": [],
            "recent_orders": {},
            "active_ai_trade_plans": plans,
        },
        sentiment_advisor=None,
        geopolitical_threat=None,
        source_timestamps={},
    )
    skip_b, rsn_b, hi_b, meta_b = evaluate_crypto_executor_delta_gate(breach_sensors, prev_eval, now_ts=t0 + 360.0)
    assert skip_b is False
    assert rsn_b == "trade_plan_invalidated(BTCUSDC)"
    assert hi_b is True
    assert meta_b["plan_states"]["binance:BTCUSDC:BUY"] == "INVALIDATED"

    # Anti-spam: if AI consciously HOLDs after breach, next flat cycle at same price does NOT re-trigger repeatedly
    prev_after_breach = {
        **prev_eval,
        "ts": t0 + 360.0,
        "delta_gate_meta": meta_b,
    }
    skip_repeat, rsn_repeat, hi_repeat, _ = evaluate_crypto_executor_delta_gate(
        breach_sensors, prev_after_breach, now_ts=t0 + 720.0
    )
    assert skip_repeat is True and "quiet_flat" in rsn_repeat and hi_repeat is False

    # Target hit transition (92100 -> 92250, +0.16% < 0.35%) also wakes immediately + escalates to high effort
    prev_near_tgt = {
        **prev_eval,
        "delta_gate_meta": {**prev_eval["delta_gate_meta"], "eval_prices": {"BTCUSDC": 92100.0}},
    }
    tgt_sensors = SimpleNamespace(
        **{**breach_sensors.__dict__, "prices_and_trends": {"BTCUSDC": {"price": 92250.0}}}
    )
    skip_t, rsn_t, hi_t, _ = evaluate_crypto_executor_delta_gate(tgt_sensors, prev_near_tgt, now_ts=t0 + 360.0)
    assert skip_t is False and rsn_t == "trade_plan_target_hit(BTCUSDC)" and hi_t is True


def test_advisory_guard_probe_and_scorecard_surfaced_in_section_3c(capsys):
    """Verify read-only deterministic guard probing (0 ms, no side effects), CLI probe, and Section 3C rendering."""
    from intelligence.sentiment.collectors.guard_probe_collector import (
        format_guard_advisory_line,
        probe_deterministic_guards,
        summarize_symbol_guard_advisories,
    )
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
    from verify_tools import probe_order_guards as probe_cli

    t0 = 1_795_200_000.0
    test_margins = {
        "default": 1.15,
        "binance": 1.15,
        "internal_guard_mode": "enforce",
        "parabolic_surge_pct": 15.0,
        "parabolic_pullback_pct": 2.0,
        "weibull_exhaustion_policy": "downscale",
        "weibull_exhausted_scale": 0.25,
        "weibull_p90_days": 7.0,
        "external_guard_mode": "enforce",
        "whale_guard_mode": "enforce",
        "severe_cascade_oi_pct": -5.0,
        "min_taker_ratio": 0.75,
        "taker_downscale_threshold": 0.90,
        "taker_downscaled_scale": 0.50,
        "orderbook_wall_guard_mode": "enforce",
        "whale_wall_usd_limit": 1_000_000.0,
        "min_buy_imbalance": 0.25,
        "max_sell_imbalance": 0.75,
        "funding_guard_mode": "enforce",
        "funding_max_long_rate": 0.0005,
        "funding_min_short_rate": -0.0005,
        "funding_crowding_policy": "downscale",
        "funding_crowded_scale": 0.50,
        "geopolitical_guard_mode": "enforce",
    }

    # 1. Clean instrument -> OK with empty flags (0 stdout, 0 prompt noise)
    clean_res = probe_deterministic_guards(
        "BTCUSDC",
        "BUY",
        70000.0,
        venue="binance",
        margins=test_margins,
        microstructure_entry={
            "taker_buy_sell_ratio": 1.15,
            "whale_long_pct": 0.55,
            "ob_imbalance": 0.52,
            "ask_wall_usd": 200_000.0,
            "bid_wall_usd": 200_000.0,
            "funding_rate": 0.0001,
        },
        geopolitical_assessment={"threat_level": "NORMAL", "recommended_brake": "NONE", "risk_score": 0.1},
        opposite_fill_px=72000.0,  # +2.78% favorable below last sell
        now_ts=t0,
        allow_disk_cache=False,
    )
    assert clean_res["overall"] == "OK" and clean_res["flags"] == [] and clean_res["suggested_scale"] == 1.0
    assert capsys.readouterr().out == ""

    # 2. Multi-guard conflict: G_PROF + GI_WHALE + GI_OBOOK + GI_FUNDING + GLLM3 all reported individually
    flagged_res = probe_deterministic_guards(
        "TAOUSDC",
        "BUY",
        210.0,
        venue="binance",
        margins=test_margins,
        microstructure_entry={
            "taker_buy_sell_ratio": 0.62,
            "whale_long_pct": 0.40,
            "ob_imbalance": 0.18,
            "ask_wall_usd": 1_500_000.0,
            "ask_wall_px": 211.0,
            "funding_rate": 0.0008,
        },
        geopolitical_assessment={"threat_level": "ELEVATED", "recommended_brake": "DOWNSCALE_50", "risk_score": 0.7, "summary": "oil shock"},
        opposite_fill_px=208.0,  # buying above prior sell -> G_PROF VETO
        now_ts=t0,
        allow_disk_cache=False,
    )
    assert flagged_res["overall"] == "VETO"
    flagged_codes = {f["guard"] for f in flagged_res["flags"]}
    assert {"G_PROF", "GI_WHALE", "GI_OBOOK", "GI_FUNDING", "GLLM3"}.issubset(flagged_codes)
    assert capsys.readouterr().out == ""

    # 3. summarize_symbol_guard_advisories emits ONLY flagged instruments in scope (omits clean BTCUSDC & out-of-scope T212 equity)
    advisories = summarize_symbol_guard_advisories(
        tradable_positions=[
            {"venue": "binance", "symbol": "BTCUSDC", "price": 70000.0},
            {"venue": "binance", "symbol": "TAOUSDC", "price": 210.0},
            {"venue": "t212", "symbol": "NVDA_US_EQ", "price": 160.0},
        ],
        prices_and_trends={},
        microstructure={
            "BTCUSDC": {"taker_buy_sell_ratio": 1.1, "ob_imbalance": 0.5, "funding_rate": 0.0001},
            "TAOUSDC": {"taker_buy_sell_ratio": 0.62, "ob_imbalance": 0.18, "funding_rate": 0.0008},
            "NVDA_US_EQ": {"ob_imbalance": 0.10, "ask_wall_usd": 2_000_000.0, "ask_wall_px": 161.0},
        },
        recent_orders={"TAOUSDC": {"last_sell": {"price": 208.0}}},
        geopolitical_threat={"threat_level": "NORMAL", "recommended_brake": "NONE", "risk_score": 0.1},
        now_ts=t0,
        margins=test_margins,
        scope="crypto",
    )
    assert len(advisories) == 1 and advisories[0]["symbol"] == "TAOUSDC"
    adv_line = format_guard_advisory_line(advisories[0])
    assert "[binance] TAOUSDC: BUY=" in adv_line and "GI_WHALE" in adv_line and "| SELL=OK" in adv_line
    # Verify full numeric whale taker ratio is preserved without mid-number truncation
    whale_line = format_guard_advisory_line({
        "venue": "binance",
        "symbol": "BTCUSDC",
        "BUY": [],
        "SELL": [{"guard": "GI_WHALE", "action": "SCALE", "scale": 0.5, "reason": "moderate_taker_buying_pressure (taker_ratio=1.14 > 1.11)"}],
    })
    assert "taker_ratio=1.14 > 1.11" in whale_line

    # 4. Section 3C + prompt policy surface AI Decision Scorecard while avoiding rigid deterministic guard labels in the live prompt
    snap = TelemetrySensorSnapshot(
        prices_and_trends={"TAOUSDC": {"price": 210.0}},
        portfolio_summary={
            "ai_decision_scorecard": {
                "count": 4,
                "wins": 1,
                "scratches": 0,
                "losses": 3,
                "net_usd": -195.0,
                "avg_edge_pct": -1.45,
                "loss_streak": 3,
                "status": "BUY_SHADOW_COOLDOWN",
                "cooldown_remaining_h": 3.4,
            },
            "advisory_guard_probes": advisories,
        },
        evaluated_at_ts=t0,
    )
    prompt_txt = build_supervisor_prompt(
        snap,
        LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0),
        topic_spec("auto_cryptotrade_executor"),
    )
    assert "AI Decision Scorecard (48h, n=4): 1W/0BE/3L, avg=-1.45%, net=-$195, streak=3L [BUY_SHADOW_COOLDOWN: 3.4h left]" in prompt_txt
    assert "check it against `AI Decision Scorecard` and `Plan Calibration`" in prompt_txt
    assert "Advisory Deterministic Guard Probes" not in prompt_txt
    assert "verify_tools/probe_order_guards.py" not in prompt_txt
    assert "[binance] TAOUSDC: BUY=" not in prompt_txt

    # 5. CLI verify_tools/probe_order_guards.py prints valid JSON payload
    rc = probe_cli.main(["--venue", "binance", "--symbol", "BTCUSDC", "--side", "BUY", "--price", "70000", "--opposite-fill-px", "69000"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["symbol"] == "BTCUSDC" and cli_payload["side"] == "BUY"
    assert any(f["guard"] == "G_PROF" for f in cli_payload["flags"])


def test_crypto_executor_delta_gate_atr_15m_scaling():
    """Verify per-symbol ATR-15m Delta-Gate threshold scales between min_price_move_pct and high_effort_price_move_pct."""
    from types import SimpleNamespace
    from orchestratorOS.supervisor.crypto_executor_delta_gate import evaluate_crypto_executor_delta_gate

    t0 = 1_795_000_000.0
    prev_hold = {
        "ts": t0,
        "mode": "enforce",
        "model_used": "gemini-4-neon-medium",
        "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.6}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 62000.0, "HYPEUSDC": 100.0},
            "macro_ts": t0 - 600.0,
            "geo_ts": t0 - 600.0,
            "latest_fill_ts": 0.0,
            "open_order_ids": [],
        },
    }

    def _sensors(pt):
        return SimpleNamespace(
            prices_and_trends=pt,
            portfolio_summary={"open_limit_orders": [], "recent_orders": {}},
            sentiment_advisor={"ts": t0 - 600.0},
            geopolitical_threat={"ts": t0 - 600.0, "threat_level": "LOW", "risk_score": 0.1},
            source_timestamps={},
        )

    # 1. Volatile HYPEUSDC (atr_15m=0.80% -> thresh=0.60%) moving 0.45% skips instead of waking on static 0.35%
    s_quiet = _sensors({"BTCUSDC": {"price": 62062.0, "atr_15m_pct": 0.40}, "HYPEUSDC": {"price": 100.45, "atr_15m_pct": 0.80}})
    skip, rsn, hi, _ = evaluate_crypto_executor_delta_gate(s_quiet, prev_hold, now_ts=t0 + 360.0)
    assert skip is True and hi is False and "max_move=0.45%<0.60%" in rsn

    # 2. Same HYPEUSDC moving 0.65% (>= 0.60% ATR threshold) wakes up on medium effort
    s_wake = _sensors({"BTCUSDC": {"price": 62062.0, "atr_15m_pct": 0.40}, "HYPEUSDC": {"price": 100.65, "atr_15m_pct": 0.80}})
    skip_w, rsn_w, hi_w, _ = evaluate_crypto_executor_delta_gate(s_wake, prev_hold, now_ts=t0 + 360.0)
    assert skip_w is False and hi_w is False and "price_move(HYPEUSDC:0.65%>=0.60%)" in rsn_w

    # 3. Tight-ATR BTCUSDC (atr_15m=0.40% -> floor 0.35%) moving 0.40% wakes even while HYPEUSDC (+0.45%) is below its 0.60% threshold
    s_btc = _sensors({"BTCUSDC": {"price": 62248.0, "atr_15m_pct": 0.40}, "HYPEUSDC": {"price": 100.45, "atr_15m_pct": 0.80}})
    skip_b, rsn_b, hi_b, _ = evaluate_crypto_executor_delta_gate(s_btc, prev_hold, now_ts=t0 + 360.0)
    assert skip_b is False and hi_b is False and "price_move(BTCUSDC:0.40%>=0.35%)" in rsn_b

    # 4. Extreme ATR (2.5% -> 1.875% capped at high_effort_price_move_pct=1.0%) still wakes & escalates at 1.05%
    s_ext = _sensors({"BTCUSDC": {"price": 62000.0, "atr_15m_pct": 0.40}, "HYPEUSDC": {"price": 101.05, "atr_15m_pct": 2.50}})
    skip_e, rsn_e, hi_e, _ = evaluate_crypto_executor_delta_gate(s_ext, prev_hold, now_ts=t0 + 360.0)
    assert skip_e is False and hi_e is True and "price_move(HYPEUSDC:1.05%>=1.00%)" in rsn_e


def test_faza4_quota_soft_conservation_routing_policy_and_reconciler(tmp_path, monkeypatch):
    """Verify Faza 4A quota soft-conservation routing: routine -high suppression, urgent preservation, and healthy Claude fallback."""
    from types import SimpleNamespace
    from intelligence.sentiment.llm_quota_router import (
        resolve_crypto_executor_model_override,
        resolve_quota_soft_conserve_fraction,
    )
    from orchestratorOS.supervisor.crypto_executor_delta_gate import is_urgent_delta_gate_wakeup

    monkeypatch.setenv("LLM_QUOTA_LOW_WARN_FRACTION", "0.10")
    monkeypatch.setenv("LLM_QUOTA_SOFT_CONSERVE_FRACTION", "0.25")
    assert resolve_quota_soft_conserve_fraction() == pytest.approx(0.25)

    assert is_urgent_delta_gate_wakeup("focus_symbols(BTCUSDC)") is True
    assert is_urgent_delta_gate_wakeup("trade_plan_invalidated(HYPEUSDC)") is True
    assert is_urgent_delta_gate_wakeup("new_fill") is True
    assert is_urgent_delta_gate_wakeup("price_move(HYPEUSDC:1.25%>=1.00%)") is False
    assert is_urgent_delta_gate_wakeup(
        "price_move(HYPEUSDC:1.25%>=1.00%)",
        sensors=SimpleNamespace(
            geopolitical_threat={},
            portfolio_summary={"recent_orders": {"BTCUSDC": {"ts": 1_795_400_100.0}}},
        ),
        prev_eval={"ts": 1_795_400_000.0, "delta_gate_meta": {"latest_fill_ts": 1_795_399_900.0}},
    ) is True
    assert is_urgent_delta_gate_wakeup(
        "price_move(HYPEUSDC:1.25%>=1.00%)",
        sensors=SimpleNamespace(geopolitical_threat={"threat_level": "CRITICAL_SHOCK", "risk_score": 0.85}),
    ) is True

    soft_snap = {
        "available_credits": 0.0,
        "buckets": {
            "gemini-4-neon-high": 0.20,
            "gemini-4-neon-medium": 0.20,
            "claude-sonnet-5-5-medium": 0.99,
            "gemini-3.8-flash-low": 1.0,
        },
    }
    fallbacks = ("gemini-4-neon-medium", "gemini-3.8-flash-low", "claude-sonnet-5-5-medium")

    # 1. Soft conservation (20% <= 25%): routine -high suppressed; urgent -high preserved; routine medium shifts to healthy Claude (skipping Flash/same-family)
    ov_routine_hi, rsn_rh = resolve_crypto_executor_model_override(
        soft_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=True,
        urgent_escalation=False,
    )
    assert ov_routine_hi is None and rsn_rh.startswith("suppress_soft_conserve(")

    ov_urgent_hi, rsn_uh = resolve_crypto_executor_model_override(
        soft_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=True,
        urgent_escalation=True,
    )
    assert ov_urgent_hi == "gemini-4-neon-high" and rsn_uh == "escalate_high_effort"

    ov_routine_med, rsn_rm = resolve_crypto_executor_model_override(
        soft_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=False,
        urgent_escalation=False,
    )
    assert ov_routine_med == "claude-sonnet-5-5-medium" and rsn_rm.startswith("soft_conserve_fallback(")

    # 2. Runtime-exhausted Claude or degraded-only fallbacks are never chosen; top-up credits disable throttling
    exhausted_claude_snap = {**soft_snap, "runtime_exhausted": {"claude-sonnet-5-5-medium": 2_000_000_000.0}}
    assert resolve_crypto_executor_model_override(
        exhausted_claude_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=False,
        now_ts=1_795_400_000.0,
    ) == (None, "")
    assert resolve_crypto_executor_model_override(
        soft_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models="claude-sonnet-5-5-medium",
        escalate_high_effort=False,
    ) == (None, "")
    assert resolve_crypto_executor_model_override(
        {**soft_snap, "available_credits": 25.0},
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=True,
        urgent_escalation=False,
    ) == ("gemini-4-neon-high", "escalate_high_effort")

    # 3. Hard low quota (<= 10%): suppresses -high even on urgent catalysts
    hard_low_snap = {**soft_snap, "buckets": {**soft_snap["buckets"], "gemini-4-neon-high": 0.08}}
    ov_hard, rsn_hard = resolve_crypto_executor_model_override(
        hard_low_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=True,
        urgent_escalation=True,
    )
    assert ov_hard is None and rsn_hard.startswith("suppress_low_quota(")

    # 4. End-to-end AutonomousAIReconciler.synthesize_and_diagnose respects soft conservation + urgent override
    sys_dir = tmp_path / "cachedb" / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    (sys_dir / "llm_quota_status.json").write_text(json.dumps(soft_snap), encoding="utf-8")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    monkeypatch.setenv("LLM_HIGH_STAKE_MODEL", "gemini-4-neon-high")

    captured_models = []

    class _MockAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = fallbacks
        last_model_used = "claude-sonnet-5-5-medium"

        def query_json(self, prompt, **kwargs):
            captured_models.append(kwargs.get("model"))
            return {"summary": "HOLD", "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.0, "thesis": "flat"}]}

    reconciler = AutonomousAIReconciler(
        mode="shadow",
        workspace_dir=str(tmp_path),
        gemini_auditor=_MockAuditor(),
        notify_enabled=False,
    )
    snap_s = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 70000.0}},
        portfolio_summary={},
        microstructure={},
        geopolitical_threat={},
        sentiment_advisor={},
        source_timestamps={},
    )
    empty_logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)

    # Routine non-escalated -> shifts to Claude
    reconciler.synthesize_and_diagnose(snap_s, empty_logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=False)
    # Routine price-move escalation (urgent=False) -> suppresses -high (model=None -> default medium)
    reconciler.synthesize_and_diagnose(snap_s, empty_logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, urgent_escalation=False)
    # Urgent escalation (focus_symbols) -> preserves -high
    reconciler.synthesize_and_diagnose(snap_s, empty_logs, topic_key="auto_cryptotrade_executor", focus_symbols=["BTCUSDC"], escalate_high_effort=True)

    assert captured_models == ["claude-sonnet-5-5-medium", None, "gemini-4-neon-high"]


def test_acknowledged_geo_shock_and_vol_scaled_impulse_filter_do_not_over_escalate(tmp_path, monkeypatch):
    """Verify static already-evaluated risk_score>=0.70 geo snapshots and sub-ATR chop do not force -high wakeups."""
    from types import SimpleNamespace
    from cachepaths import KINEMATIC_IMPULSE_SIGNAL_FILENAME, resolve_cachedb_filepath
    from intelligence.globaltelemetry_collector import (
        GlobalTelemetryCollector,
        _filter_actionable_impulse_symbols,
        _filter_unmoved_since_eval_symbols,
    )
    from orchestratorOS.supervisor.crypto_executor_delta_gate import (
        evaluate_crypto_executor_delta_gate,
        is_urgent_delta_gate_wakeup,
    )
    from state_io import save_json_state

    t0 = 1_795_206_900.0
    prev_eval = {
        "ts": t0 + 60.0,
        "model_used": "gemini-4-neon-high",
        "market_trading_decisions": [{"decision": "BUY", "symbol": "HYPEUSDC"}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 58300.0, "HYPEUSDC": 60.20},
            "macro_ts": t0 - 300.0,
            "geo_ts": t0,
            "latest_fill_ts": 0.0,
            "open_order_ids": ["O-1"],
            "order_attention_flags": {},
            "plan_states": {},
        },
    }
    sensors_same_geo = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 58350.0}, "HYPEUSDC": {"price": 60.30}},
        portfolio_summary={"open_limit_orders": [{"order_id": "O-1", "dist_from_spot_pct": 1.2, "fill_prob_1h_pct": 45.0}], "recent_orders": {}},
        sentiment_advisor={"ts": t0 - 300.0},
        geopolitical_threat={"ts": t0, "threat_level": "ELEVATED", "risk_score": 0.70},
        source_timestamps={},
    )
    skip, reason, esc_hi, _ = evaluate_crypto_executor_delta_gate(sensors_same_geo, prev_eval, now_ts=t0 + 420.0)
    assert (skip, reason, esc_hi) == (False, "prev_eval_actionable", False)
    assert is_urgent_delta_gate_wakeup(reason, sensors=sensors_same_geo, prev_eval=prev_eval) is False

    # Fresh geo update with risk_score>=0.70 still escalates and marks urgent once
    sensors_new_geo = SimpleNamespace(
        **{**sensors_same_geo.__dict__, "geopolitical_threat": {"ts": t0 + 300.0, "threat_level": "ELEVATED", "risk_score": 0.75}}
    )
    prev_hold = {**prev_eval, "market_trading_decisions": [{"decision": "HOLD", "symbol": "HYPEUSDC"}]}
    skip_n, reason_n, esc_n, _ = evaluate_crypto_executor_delta_gate(sensors_new_geo, prev_hold, now_ts=t0 + 420.0)
    assert (skip_n, reason_n, esc_n) == (False, "geo_update", True)
    assert is_urgent_delta_gate_wakeup(reason_n, sensors=sensors_new_geo, prev_eval=prev_hold) is True

    # Volatility-scaled _filter_unmoved_since_eval_symbols suppresses 0.51% move when vol_1h_pct=1.64% (thresh=0.615%)
    pt_vol = {
        "HYPEUSDC": {"price": 60.507, "vol_1h_pct": 1.64},
        "BTCUSDC": {"price": 58560.0, "vol_1h_pct": 0.90},
    }
    assert _filter_unmoved_since_eval_symbols(
        ["HYPEUSDC", "BTCUSDC"],
        pt_vol,
        prev_hold,
        eff_now=t0 + 180.0,
        max_idle_sec=1080.0,
        min_move_pct=0.35,
        high_move_pct=1.0,
    ) == ["BTCUSDC"]

    # Symmetric replace_max_sell_usd keeps locked-base resting SELL orders actionable
    vb_sell_locked = {
        "pos:binance:TAOUSDC": {
            "venue": "binance",
            "symbol": "TAOUSDC",
            "effective_max_buy_usd": 0.0,
            "effective_max_sell_usd": 0.0,
            "replace_max_sell_usd": 400.0,
        }
    }
    assert _filter_actionable_impulse_symbols(["TAOUSDC"], vb_sell_locked) == ["TAOUSDC"]

    #Persisted kinematic_impulse_signal.json seeds _last_ai_impulse_ts across collector restarts
    cdb = tmp_path / "cachedb"
    cdb.mkdir(parents=True, exist_ok=True)
    sig_file = resolve_cachedb_filepath(str(cdb / KINEMATIC_IMPULSE_SIGNAL_FILENAME))
    save_json_state(str(sig_file), {"ts": t0 + 100.0, "symbols": ["HYPEUSDC"]})
    gtc = object.__new__(GlobalTelemetryCollector)
    gtc.cache_dir = str(cdb)
    gtc.crypto_executor_interval_sec = 360.0
    gtc.ai_impulse_cooldown_sec = 150.0
    gtc._last_ai_impulse_ts = 0.0
    gtc._active_cycle_ts = None
    monkeypatch.setenv("AI_IMPULSE_REQUIRE_ACTIVE_CRON", "false")
    assert gtc.maybe_trigger_kinematic_ai_wakeup(now=t0 + 160.0) is None
    assert gtc._last_ai_impulse_ts == pytest.approx(t0 + 100.0)


def test_quota_soft_conserve_openai_compat_routing_and_threshold_bounds(tmp_path, monkeypatch):
    """Verify <=25% / <=10% Z.ai GLM soft-conserve routing, remote-key gating, Flash exclusion, and healthy_alt_min fix."""
    from intelligence.sentiment.llm_quota_router import (
        is_degraded_trading_model,
        resolve_configured_openai_compat_model,
        resolve_crypto_executor_model_override,
    )
    from intelligence.sentiment.openai_compat_rest import resolve_openai_compat_config

    # 1. Remote URL without API key stays dormant; loopback URL without key stays allowed; Flash models skipped
    monkeypatch.setenv("OPENAI_COMPAT_FALLBACK_URL", "https://api.z.ai/api/coding/paas/v4")
    monkeypatch.setenv("OPENAI_COMPAT_FALLBACK_MODEL", "glm-4.7-flash,glm-5.4,glm-5.3")
    monkeypatch.delenv("OPENAI_COMPAT_FALLBACK_API_KEY", raising=False)
    assert resolve_openai_compat_config() is None
    assert resolve_configured_openai_compat_model() == ""
    assert resolve_openai_compat_config(url="http://127.0.0.1:11434/v1", models="glm-5.4") is not None

    monkeypatch.setenv("OPENAI_COMPAT_FALLBACK_API_KEY", "sk-zai-coding-test")
    assert is_degraded_trading_model("openai_compat:glm-4.7-flash") is True
    assert is_degraded_trading_model("openai_compat:glm-5.3-flash") is True
    assert is_degraded_trading_model("openai_compat:glm-5.4") is False
    assert resolve_configured_openai_compat_model() == "openai_compat:glm-5.4"

    fallbacks = ("gemini-4-neon-medium", "claude-sonnet-5-5-medium")
    healthy_snap = {
        "available_credits": 0.0,
        "buckets": {
            "gemini-4-neon-xhigh": 0.60,
            "gemini-4-neon-high": 0.60,
            "gemini-4-neon-medium": 0.60,
            "claude-sonnet-5-5-medium": 1.0,
        },
    }
    soft_snap = {
        "available_credits": 0.0,
        "buckets": {
            "gemini-4-neon-xhigh": 0.20,
            "gemini-4-neon-high": 0.20,
            "gemini-4-neon-medium": 0.20,
            "claude-sonnet-5-5-medium": 0.99,
        },
    }
    low_snap = {
        "available_credits": 0.0,
        "buckets": {
            "gemini-4-neon-xhigh": 0.08,
            "gemini-4-neon-high": 0.08,
            "gemini-4-neon-medium": 0.08,
            "claude-sonnet-5-5-medium": 0.99,
        },
    }

    # 2. >25% Gemini: never shifts to openai_compat (stays on Gemini -xhigh / -high / default -medium)
    assert resolve_crypto_executor_model_override(
        healthy_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        xhigh_model="gemini-4-neon-xhigh",
        escalate_high_effort=True,
        urgent_escalation=True,
        escalate_xhigh=True,
        openai_compat_model="openai_compat:glm-5.4",
    ) == ("gemini-4-neon-xhigh", "escalate_xhigh_effort")
    assert resolve_crypto_executor_model_override(
        healthy_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=False,
        openai_compat_model="openai_compat:glm-5.4",
    ) == (None, "")

    # 3. 10%-25% soft-conserve: urgent/extreme stays on Gemini -high (-xhigh suppressed); routine high & medium shift to GLM
    assert resolve_crypto_executor_model_override(
        soft_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        xhigh_model="gemini-4-neon-xhigh",
        escalate_high_effort=True,
        urgent_escalation=True,
        escalate_xhigh=True,
        openai_compat_model="openai_compat:glm-5.4",
    ) == ("gemini-4-neon-high", "escalate_high_effort")
    ov_rhi, rsn_rhi = resolve_crypto_executor_model_override(
        soft_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        escalate_high_effort=True,
        urgent_escalation=False,
        openai_compat_model="openai_compat:glm-5.4",
    )
    assert ov_rhi == "openai_compat:glm-5.4" and rsn_rhi.startswith("soft_conserve_fallback(")
    ov_rmed, rsn_rmed = resolve_crypto_executor_model_override(
        soft_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=False,
        openai_compat_model="openai_compat:glm-5.4",
    )
    assert ov_rmed == "openai_compat:glm-5.4" and rsn_rmed.startswith("soft_conserve_fallback(")

    # 4. <=10% hard low quota: even urgent/extreme catalysts shift to openai_compat:glm-5.4
    ov_low_urg, rsn_low_urg = resolve_crypto_executor_model_override(
        low_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        xhigh_model="gemini-4-neon-xhigh",
        escalate_high_effort=True,
        urgent_escalation=True,
        escalate_xhigh=True,
        openai_compat_model="openai_compat:glm-5.4",
    )
    assert ov_low_urg == "openai_compat:glm-5.4" and rsn_low_urg.startswith("soft_conserve_fallback(")

    # 5. Fixed healthy_alt_min bound works even when soft_conserve_fraction >= 0.50 without openai_compat
    high_band_snap = {
        "available_credits": 0.0,
        "buckets": {"gemini-4-neon-medium": 0.45, "claude-sonnet-5-5-medium": 0.90},
    }
    ov_hb, rsn_hb = resolve_crypto_executor_model_override(
        high_band_snap,
        high_model="gemini-4-neon-high",
        default_model="gemini-4-neon-medium",
        fallback_models=fallbacks,
        escalate_high_effort=False,
        soft_conserve_fraction=0.50,
    )
    assert ov_hb == "claude-sonnet-5-5-medium" and rsn_hb.startswith("soft_conserve_fallback(")

    # 6. End-to-end AutonomousAIReconciler passes model='openai_compat:glm-5.4' and allow_cli_fallback=True
    sys_dir = tmp_path / "cachedb" / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    (sys_dir / "llm_quota_status.json").write_text(json.dumps(soft_snap), encoding="utf-8")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    monkeypatch.setenv("LLM_HIGH_STAKE_MODEL", "gemini-4-neon-high")
    captured_calls = []

    class _MockAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = fallbacks
        last_model_used = "openai_compat:glm-5.4"

        def query_json(self, prompt, **kwargs):
            captured_calls.append(kwargs)
            return {"summary": "HOLD", "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.0, "thesis": "flat"}]}

    rec = AutonomousAIReconciler(
        workspace_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cachedb"),
        mode="shadow",
        gemini_auditor=_MockAuditor(),
        notify_enabled=False,
    )
    sensors = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 70000.0}},
        portfolio_summary={"positions": []},
        microstructure={},
        geopolitical_threat={},
        sentiment_advisor={},
        source_timestamps={},
    )
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=False)
    assert captured_calls[-1]["model"] == "openai_compat:glm-5.4"
    assert captured_calls[-1]["allow_cli_fallback"] is True
    assert rec._last_model_used == "openai_compat:glm-5.4"

    # 7. _load_cached_quota_snapshot honors checked_ts with now_ts in live unmocked mode (skips fresh, refreshes stale)
    import orchestratorOS.supervisor.autonomous_ai_reconciler as rec_mod

    probe_calls = []

    class _ProbingAuditor(_MockAuditor):
        def probe_live_model_quota(self):
            probe_calls.append(1)
            return {"checked_ts": time.time(), "available_credits": 0.0, "buckets": {"gemini-4-neon-medium": 1.0}}

    rec_live = AutonomousAIReconciler(
        workspace_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cachedb"),
        mode="shadow",
        gemini_auditor=_ProbingAuditor(),
        notify_enabled=False,
    )
    monkeypatch.setattr(rec_mod, "is_unmocked_llm_query_allowed", lambda *_a, **_kw: True)
    (sys_dir / "llm_quota_status.json").write_text(
        json.dumps({"checked_ts": time.time(), "available_credits": 0.0, "buckets": {"gemini-4-neon-medium": 0.22}}),
        encoding="utf-8",
    )
    fresh_snap = rec_live._load_cached_quota_snapshot()
    assert fresh_snap["buckets"]["gemini-4-neon-medium"] == pytest.approx(0.22)
    assert len(probe_calls) == 0

    (sys_dir / "llm_quota_status.json").write_text(
        json.dumps({"checked_ts": time.time() - 600.0, "available_credits": 0.0, "buckets": {"gemini-4-neon-medium": 0.22}}),
        encoding="utf-8",
    )
    refreshed_snap = rec_live._load_cached_quota_snapshot()
    assert refreshed_snap["buckets"]["gemini-4-neon-medium"] == pytest.approx(1.0)
    assert len(probe_calls) == 1


def test_delta_gate_wakes_once_on_unassessed_acute_geo_headline() -> None:
    """Delta-Gate wakes once on a newly arrived acute unassessed geopolitical headline, then sleeps until changed."""
    from orchestratorOS.supervisor.crypto_executor_delta_gate import evaluate_crypto_executor_delta_gate

    t0 = 1_795_678_000.0
    note_acute = (
        "UNASSESSED_FRESH_HIGH_SEV (1 headline(s) arrived after shield eval: "
        "Strait of Hormuz blockade halts crude oil tanker traffic after naval clash)"
    )
    note_non_acute = (
        "UNASSESSED_FRESH_HIGH_SEV (1 headline(s) arrived after shield eval: "
        "Two Libyan sailors die after Ukrainian drone strike on Russian warship in Benghazi)"
    )

    def _mk_sensors(unassessed_note: str):
        return SimpleNamespace(
            prices_and_trends={"BTCUSDC": {"price": 60500.0}},
            portfolio_summary={"tradable_positions": [], "open_limit_orders": [], "recent_orders": {}},
            sentiment_advisor={"ts": t0 - 600.0, "market_bias": "NEUTRAL", "recommended_action": "HOLD"},
            geopolitical_threat={
                "ts": t0 - 1200.0,
                "threat_level": "NORMAL",
                "recommended_brake": "NONE",
                "risk_score": 0.15,
                **({"live_unassessed_high_sev_note": unassessed_note} if unassessed_note else {}),
            },
            source_timestamps={},
        )

    prev_hold = {
        "ts": t0 - 300.0,
        "model_used": "gemini-4-neon-medium",
        "market_trading_decisions": [{"decision": "HOLD", "symbol": "BTCUSDC"}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 60500.0},
            "macro_ts": t0 - 600.0,
            "macro_verdict": "NEUTRAL||HOLD|",
            "geo_ts": t0 - 1200.0,
            "geo_verdict": "NORMAL|NONE",
            "latest_fill_ts": 0.0,
            "open_order_ids": [],
            "order_attention_flags": {},
            "plan_states": {},
        },
    }

    # 1. Non-acute unassessed note stays quiet_flat (no LLM spam)
    skip_na, rsn_na, _, _ = evaluate_crypto_executor_delta_gate(_mk_sensors(note_non_acute), prev_hold, now_ts=t0)
    assert skip_na is True and "quiet_flat" in rsn_na

    # 2. First arrival of an acute unassessed breaking headline wakes LLM once and persists geo_unassessed_note
    skip_1, rsn_1, _, meta_1 = evaluate_crypto_executor_delta_gate(_mk_sensors(note_acute), prev_hold, now_ts=t0)
    assert skip_1 is False and rsn_1 == "geo_unassessed_acute_headline"
    assert meta_1["geo_unassessed_note"] == note_acute

    # 3. Subsequent flat cycle seeing the exact same already-acknowledged note returns quiet_flat
    prev_ack = {**prev_hold, "ts": t0, "delta_gate_meta": meta_1}
    skip_2, rsn_2, _, _ = evaluate_crypto_executor_delta_gate(_mk_sensors(note_acute), prev_ack, now_ts=t0 + 360.0)
    assert skip_2 is True and "quiet_flat" in rsn_2


def test_monotonic_peak_px_warmup_intraday_post_action_trigger_and_iter_header(tmp_path) -> None:
    """Regression coverage for:
    1. Warmup-frozen trailing_state does not regress persisted trailing_peak as spot drops.
    2. Intraday OHLC 24h archive + 15m high heal post-entry peak_px for <12h positions without leaking pre-entry highs.
    3. Section 0 enriches prev_eval_actionable with the concrete order, promotes its symbol first in Section 3, and renders Iter #N (+Δt).
    """
    from cachepaths import cache_ohlc_24h_filename
    from intelligence.macro_sentiment_ssot import scan_cached_price_archive_high_since
    from intelligence.sentiment.collectors.portfolio_collector import _resolve_effective_trailing_raw_peak
    from intelligence.sentiment.evaluators.portfolio_evaluator import PositionCostBasisEnrichmentEvaluator
    from orchestratorOS.agy.topics import get_topic_turn_count, save_topic_registry
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt

    # 1. Warmup-frozen Binance trailing state must preserve higher persisted trailing_peak (TAO 182.10 -> spot 182.00)
    t_state_warmup = {"peak": 180.6, "is_flat": False, "warmup_at": 189.63}
    prev_pos_held = {"free_base": 5.54, "locked_base_qty": 0.0, "trailing_peak": 182.10}
    eff_pk = _resolve_effective_trailing_raw_peak(t_state_warmup, prev_pos_held, px_f=182.00, min_notional=5.0)
    assert eff_pk == pytest.approx(182.10)
    # Flat prior snapshot must not carry stale peak across cycles
    eff_pk_flat = _resolve_effective_trailing_raw_peak(t_state_warmup, {"free_base": 0.0, "trailing_peak": 250.0}, px_f=182.00, min_notional=5.0)
    assert eff_pk_flat == pytest.approx(180.6)

    # 2. scan_cached_price_archive_high_since reads 5m cache_ohlc_24h strictly after oldest_ts_ms (no pre-entry wick leak)
    now_ms = 1_795_714_000_000
    entry_ts_ms = now_ms - 2 * 3600 * 1000  # 2h-old position (< 12h)
    ohlc_file = tmp_path / cache_ohlc_24h_filename("TAOUSDC")
    ohlc_file.write_text(
        json.dumps({
            "ts": now_ms / 1000.0,
            "symbol": "TAOUSDC",
            "points": [
                # Pre-entry candle (3h ago) with huge high 199.0 -> MUST be ignored
                [entry_ts_ms - 3600 * 1000, 196.0, 10.0, 199.0, 195.0, 196.0],
                # Entry 5m candle (close 1m after entry): high 188.0 could be pre-entry -> only close 181.9 counts
                [entry_ts_ms + 60_000, 181.9, 10.0, 188.0, 180.5, 181.0],
                # Fully post-entry 5m candle (10m after entry): high 182.50 MUST be captured
                [entry_ts_ms + 600_000, 182.2, 12.0, 182.50, 181.8, 181.9],
            ],
        }),
        encoding="utf-8",
    )
    arch_hi = scan_cached_price_archive_high_since(str(tmp_path), ("TAOUSDC",), entry_ts_ms)
    assert arch_hi == pytest.approx(182.50)

    # Evaluator heals a 2h-old position whose trailing_peak was clamped to spot 182.00 without leaking pre-entry high_24h=195.0
    pos_tao = {"venue": "binance", "symbol": "TAOUSDC", "price": 182.00, "free_base": 5.54, "trailing_peak": 182.00, "dd_from_peak_pct": 0.0}
    ro_tao = {"active_avg_buy_px": 180.60, "open_lots": [{"qty": 5.54, "entry_px": 180.60, "ts_ms": entry_ts_ms}]}
    PositionCostBasisEnrichmentEvaluator._enrich_position_from_recent_orders(
        pos_tao,
        ro_tao,
        p_sym="TAOUSDC",
        p_quote_variants=(),
        pos_px_f=182.00,
        held_cur=5.54,
        is_flat_balance=False,
        is_flat_after_exit=False,
        prices_and_trends={"TAOUSDC": {"price": 182.00, "high_24h": 195.0, "high_15m": 182.40}},
        cycle_high_memo={},
        now_ms=now_ms,
        archive_high_resolver=lambda cands, oms, base_hi: scan_cached_price_archive_high_since(str(tmp_path), cands, oms, baseline_high=base_hi),
    )
    assert pos_tao["trailing_peak"] == pytest.approx(182.50)
    assert pos_tao["dd_from_peak_pct"] == pytest.approx(-0.27, abs=0.02)

    # A brand-new 5m-old position must NOT leak high_15m (which spans 10m before entry)
    pos_brand_new = {"venue": "binance", "symbol": "ARBUSDC", "price": 0.1127, "free_base": 1000.0, "trailing_peak": 0.1127, "dd_from_peak_pct": 0.0}
    PositionCostBasisEnrichmentEvaluator._enrich_position_from_recent_orders(
        pos_brand_new,
        {"active_avg_buy_px": 0.1125, "open_lots": [{"qty": 1000.0, "entry_px": 0.1125, "ts_ms": now_ms - 5 * 60 * 1000}]},
        p_sym="ARBUSDC",
        p_quote_variants=(),
        pos_px_f=0.1127,
        held_cur=1000.0,
        is_flat_balance=False,
        is_flat_after_exit=False,
        prices_and_trends={"ARBUSDC": {"price": 0.1127, "high_15m": 0.1150, "high_24h": 0.1200}},
        cycle_high_memo={},
        now_ms=now_ms,
    )
    assert pos_brand_new["trailing_peak"] == pytest.approx(0.1127)

    # 3. Section 0: Iter #N (+Δt) header, concrete post_action Trigger line, and TAOUSDC promoted ahead of BTCUSDC
    reg_path = str(tmp_path / "topics.json")
    save_topic_registry({"auto_cryptotrade_executor": {"conversation_id": "cid-1", "turn_count": 167}}, registry_path=reg_path)
    assert get_topic_turn_count("auto_cryptotrade_executor", registry_path=reg_path) == 167
    assert get_topic_turn_count("unknown_topic_xyz", registry_path=reg_path) == 0

    sensors_pa = TelemetrySensorSnapshot(
        evaluated_at_ts=now_ms / 1000.0,
        prices_and_trends={
            "BTCUSDC": {"price": 59000.0, "trend": 0},
            "ETHUSDC": {"price": 2100.0, "trend": 0},
            "TAOUSDC": {"price": 182.00, "trend": 1},
        },
        portfolio_summary={
            "tradable_positions": [
                {"venue": "binance", "symbol": "BTCUSDC", "price": 59000.0, "free_base": 0.02, "value_usd": 1180.0},
                {"venue": "binance", "symbol": "TAOUSDC", "price": 182.00, "free_base": 0.005, "locked_base_qty": 5.5387, "value_usd": 1.0},
            ],
            "last_cycle_execution_status": [
                {
                    "venue": "binance",
                    "symbol": "TAOUSDC",
                    "side": "SELL",
                    "order_type": "LIMIT",
                    "limit_px": 184.8,
                    "status": "OPEN_RESTING",
                    "age_min": 3.4,
                }
            ],
        },
    )
    prompt_pa = build_supervisor_prompt(
        sensors_pa,
        LogEventSummary(),
        topic_spec("auto_cryptotrade_executor"),
        wake_reason="prev_eval_actionable",
        iteration_num=168,
        prev_eval_elapsed_sec=207.0,
    )
    assert "| Iter #168 (+3.5m vs prev)" in prompt_pa
    assert "- Trigger: post_action | Binance:TAOUSDC SELL LIMIT@184.8 OPEN_RESTING" in prompt_pa
    sec3_block = prompt_pa.split("### 3.", 1)[1]
    assert sec3_block.index("TAOUSDC") < sec3_block.index("BTCUSDC")

    # Fallback to bare prev_eval_actionable when last_cycle_execution_status is empty
    sensors_pa_empty = TelemetrySensorSnapshot(
        evaluated_at_ts=now_ms / 1000.0,
        prices_and_trends={"BTCUSDC": {"price": 59000.0, "trend": 0}},
        portfolio_summary={"tradable_positions": []},
    )
    prompt_pa_empty = build_supervisor_prompt(
        sensors_pa_empty,
        LogEventSummary(),
        topic_spec("auto_cryptotrade_executor"),
        wake_reason="prev_eval_actionable",
    )
    assert "- Trigger: prev_eval_actionable" in prompt_pa_empty

    # Fresh (<=5m) FILLED execution also surfaces alongside focus_symbols(...) and promotes filled symbol into Section 3
    sensors_focus_fill = TelemetrySensorSnapshot(
        evaluated_at_ts=now_ms / 1000.0,
        prices_and_trends={
            "BTCUSDC": {"price": 59000.0, "trend": 0},
            "ARBUSDC": {"price": 0.11295, "trend": 0},
            "ADAUSDC": {"price": 0.14935, "trend": 1},
        },
        portfolio_summary={
            "tradable_positions": [],
            "last_cycle_execution_status": [
                {
                    "venue": "binance",
                    "symbol": "ADAUSDC",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "fill_px": 0.1496,
                    "status": "FILLED",
                    "age_min": 0.8,
                }
            ],
        },
    )
    prompt_ff = build_supervisor_prompt(
        sensors_focus_fill,
        LogEventSummary(),
        topic_spec("auto_cryptotrade_executor"),
        focus_symbols=["ARBUSDC"],
        wake_reason="focus_symbols(ARBUSDC)",
    )
    assert "- Trigger: focus_symbols(ARBUSDC) | ADAUSDC BUY FILLED@0.1496" in prompt_ff
    sec3_ff = prompt_ff.split("### 3.", 1)[1]
    assert sec3_ff.index("ADAUSDC") < sec3_ff.index("BTCUSDC")


def test_delta_gate_multi_venue_partial_fill_and_unactionable_baseline_invariant():
    """Invariant & cross-check: Delta-Gate detects multi-venue partial fill keys and refuses unactionable baseline masking."""
    from orchestratorOS.supervisor.crypto_executor_delta_gate import (
        _extract_open_order_filled_qty,
        evaluate_crypto_executor_delta_gate,
    )

    # Pure invariants on explicit executed-qty extraction across venue shapes (never falling back to orig qty).
    assert _extract_open_order_filled_qty({"order_id": "1", "qty": 2.5, "origQty": "2.5"}) == 0.0
    assert _extract_open_order_filled_qty({"order_id": "1", "executedQty": "0.25", "origQty": "1.0"}) == pytest.approx(0.25)
    assert _extract_open_order_filled_qty({"order_id": "2", "vol_exec": "0.3", "vol": "1.0"}) == pytest.approx(0.3)
    assert _extract_open_order_filled_qty({"order_id": "3", "filledQuantity": -0.4, "quantity": -1.0}) == pytest.approx(0.4)
    assert _extract_open_order_filled_qty({"order_id": "4", "origSz": "10.0", "sz": "6.5"}) == pytest.approx(3.5)
    assert _extract_open_order_filled_qty({"order_id": "5", "filled": {"totalSz": "0.75"}}) == pytest.approx(0.75)

    t0 = 1796000000.0
    prev_eval_open = {
        "ts": t0,
        "model_used": "gemini-4-neon-high",
        "market_trading_decisions": [{"decision": "HOLD", "symbol": "BTCUSDC"}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 90000.0},
            "open_order_ids": ["krk-1"],
            "order_attention_flags": {},
            "macro_ts": t0,
            "macro_verdict": "NEUTRAL|LOW|HOLD|NEUTRAL",
            "geo_ts": t0,
            "geo_verdict": "NORMAL|NONE",
            "latest_fill_ts": 0.0,
        },
    }

    # Cross-check 1: Kraken-shaped open order carrying vol_exec (without filled_qty or PARTIALLY_FILLED status) wakes Delta-Gate.
    s_partial_1 = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 90010.0}},
        portfolio_summary={
            "tradable_positions": [
                {"venue": "binance", "symbol": "BTCUSDC", "price": 90010.0, "effective_max_buy_usd": 1000.0, "effective_max_sell_usd": 1000.0},
            ],
            "open_limit_orders": [
                {"order_id": "krk-1", "venue": "kraken", "symbol": "BTCUSDC", "side": "BUY", "status": "OPEN", "vol": "1.0", "vol_exec": "0.25"},
            ],
            "recent_orders": {},
        },
        sentiment_advisor={"ts": t0, "market_bias": "NEUTRAL", "risk_level": "LOW", "recommended_action": "HOLD", "cross_asset_regime": "NEUTRAL"},
        geopolitical_threat={"ts": t0, "threat_level": "NORMAL", "risk_score": 0.1},
        source_timestamps={},
    )
    skip1, rsn1, _, meta1 = evaluate_crypto_executor_delta_gate(s_partial_1, prev_eval_open, now_ts=t0 + 180.0)
    assert (skip1, rsn1) == (False, "open_order_partial_fill")
    assert meta1["open_order_ids"] == ["kraken:BTCUSDC:krk-1"]
    assert meta1["order_attention_flags"]["kraken:BTCUSDC:krk-1"] == "open_order_partial_fill:0.25"

    # Cross-check 2: Colliding native order_id across two venues stays distinct in open_order_ids & order_attention_flags,
    # and canceling one venue's order wakes Delta-Gate with open_orders_changed even when the other venue keeps the same bare ID.
    s_collide = SimpleNamespace(
        **{
            **s_partial_1.__dict__,
            "portfolio_summary": {
                **s_partial_1.portfolio_summary,
                "open_limit_orders": [
                    {"order_id": "12345", "venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "status": "PARTIALLY_FILLED", "filled_qty": 0.1},
                    {"order_id": "12345", "venue": "hyperliquid", "symbol": "ETHUSDC", "side": "BUY", "status": "NEW", "dist_from_spot_pct": -6.0, "fill_prob_1h_pct": 2.0},
                ],
            },
        }
    )
    prev_collide = {
        **prev_eval_open,
        "delta_gate_meta": {
            **prev_eval_open["delta_gate_meta"],
            "open_order_ids": ["binance:BTCUSDC:12345", "hyperliquid:ETHUSDC:12345"],
            "order_attention_flags": {},
        },
    }
    skip_col, rsn_col, _, meta_col = evaluate_crypto_executor_delta_gate(s_collide, prev_collide, now_ts=t0 + 180.0)
    assert (skip_col, rsn_col) == (False, "open_order_partial_fill")
    assert meta_col["open_order_ids"] == ["binance:BTCUSDC:12345", "hyperliquid:ETHUSDC:12345"]
    assert meta_col["order_attention_flags"] == {
        "binance:BTCUSDC:12345": "open_order_partial_fill:0.1",
        "hyperliquid:ETHUSDC:12345": "open_order_stale_or_far",
    }
    s_after_cancel = SimpleNamespace(
        **{
            **s_collide.__dict__,
            "portfolio_summary": {
                **s_collide.portfolio_summary,
                "open_limit_orders": [s_collide.portfolio_summary["open_limit_orders"][1]],
            },
        }
    )
    skip_can, rsn_can, _, meta_can = evaluate_crypto_executor_delta_gate(
        s_after_cancel, {**prev_eval_open, "delta_gate_meta": meta_col}, now_ts=t0 + 240.0
    )
    assert (skip_can, rsn_can) == (False, "open_orders_changed")
    assert meta_can["open_order_ids"] == ["hyperliquid:ETHUSDC:12345"]

    # Cross-check 3: Legacy persisted bare open_order_ids + bare attention flag migrate seamlessly without spurious wakeup.
    prev_legacy_bare = {
        **prev_eval_open,
        "delta_gate_meta": {
            **prev_eval_open["delta_gate_meta"],
            "open_order_ids": ["12345"],
            "order_attention_flags": {"12345": "open_order_stale_or_far"},
        },
    }
    skip_mig, rsn_mig, _, meta_mig = evaluate_crypto_executor_delta_gate(s_after_cancel, prev_legacy_bare, now_ts=t0 + 240.0)
    assert skip_mig is True and rsn_mig.startswith("quiet_flat")
    assert meta_mig["open_order_ids"] == ["hyperliquid:ETHUSDC:12345"]
    assert meta_mig["order_attention_flags"] == {"hyperliquid:ETHUSDC:12345": "open_order_stale_or_far"}

    # Incremental partial fill on the same orderId (0.25 -> 0.60) wakes again even with identical open_order_ids.
    prev_after_p1 = {**prev_eval_open, "delta_gate_meta": meta1}
    s_partial_2 = SimpleNamespace(
        **{
            **s_partial_1.__dict__,
            "portfolio_summary": {
                **s_partial_1.portfolio_summary,
                "open_limit_orders": [
                    {"order_id": "krk-1", "venue": "kraken", "symbol": "BTCUSDC", "side": "BUY", "status": "OPEN", "vol": "1.0", "vol_exec": "0.60"},
                ],
            },
        }
    )
    skip2, rsn2, _, _ = evaluate_crypto_executor_delta_gate(s_partial_2, prev_after_p1, now_ts=t0 + 300.0)
    assert (skip2, rsn2) == (False, "open_order_partial_fill")

    # Cross-check 2: Unactionable sibling (ANTxUSD) present in prev_prices MUST NOT mask missing baseline on actionable BTCUSDC.
    prev_only_unactionable = {
        **prev_eval_open,
        "delta_gate_meta": {
            **prev_eval_open["delta_gate_meta"],
            "eval_prices": {"ANTxUSD": 87.20},
            "open_order_ids": [],
        },
    }
    s_mixed_missing = SimpleNamespace(
        **{
            **s_partial_1.__dict__,
            "prices_and_trends": {"BTCUSDC": {"price": 90010.0}, "ANTxUSD": {"price": 87.25}},
            "portfolio_summary": {
                "tradable_positions": [
                    {"venue": "binance", "symbol": "BTCUSDC", "price": 90010.0, "effective_max_buy_usd": 1000.0, "effective_max_sell_usd": 1000.0},
                    {"venue": "kraken", "symbol": "ANTxUSD", "price": 87.25, "effective_max_buy_usd": 0.0, "effective_max_sell_usd": 0.0},
                ],
                "open_limit_orders": [],
                "recent_orders": {},
            },
        }
    )
    skip_m, rsn_m, _, _ = evaluate_crypto_executor_delta_gate(s_mixed_missing, prev_only_unactionable, now_ts=t0 + 180.0)
    assert (skip_m, rsn_m) == (False, "no_price_baseline")

    # Conversely, when ALL symbols are unactionable and overlap prev_prices, quiet_flat is preserved.
    s_all_unactionable = SimpleNamespace(
        **{
            **s_partial_1.__dict__,
            "prices_and_trends": {"ANTxUSD": {"price": 88.50}},
            "portfolio_summary": {
                "tradable_positions": [
                    {"venue": "kraken", "symbol": "ANTxUSD", "price": 88.50, "effective_max_buy_usd": 0.0, "effective_max_sell_usd": 0.0},
                ],
                "open_limit_orders": [],
                "recent_orders": {},
            },
        }
    )
    skip_u, rsn_u, _, _ = evaluate_crypto_executor_delta_gate(s_all_unactionable, prev_only_unactionable, now_ts=t0 + 180.0)
    assert skip_u is True and "quiet_flat" in rsn_u


def test_pass28_delta_gate_wakeup_and_prompt_partial_fill_timestamp_invariants():
    """Pass 28 invariants + cross-checks: bounded wakeup timestamps, venue-shaped partial fills in Section 0 & Section 1, and zero/future recent_orders timestamps."""
    from orchestratorOS.supervisor.crypto_executor_delta_gate import (
        evaluate_crypto_executor_delta_gate,
        is_extreme_stakes_delta_gate_wakeup,
        is_urgent_delta_gate_wakeup,
    )
    from orchestratorOS.supervisor.prompt_formatters import _build_section0_trigger_context
    from orchestratorOS.supervisor.prompt_sections import (
        _format_open_limit_orders_table,
        _format_recent_order_line,
    )

    t0 = 1_795_800_000.0
    prev_eval = {
        "ts": t0 - 300.0,
        "model_used": "gemini-3.1-pro-high",
        "market_trading_decisions": [{"decision": "HOLD"}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 90000.0},
            "geo_ts": t0 - 600.0,
            "geo_verdict": "CRITICAL_SHOCK|HALT",
            "latest_fill_ts": t0 - 600.0,
            "open_order_ids": [],
            "order_attention_flags": {},
            "plan_states": {},
        },
    }

    # 1. Pure invariant + cross-check: corrupt far-future geo_ts / fill ts_ms must NOT escalate urgent/extreme wakeups.
    corrupt_future_sensors = SimpleNamespace(
        evaluated_at_ts=t0,
        prices_and_trends={"BTCUSDC": {"price": 90010.0}},
        portfolio_summary={
            "tradable_positions": [
                {"venue": "binance", "symbol": "BTCUSDC", "price": 90010.0, "effective_max_buy_usd": 1000.0, "effective_max_sell_usd": 1000.0}
            ],
            "open_limit_orders": [],
            "recent_orders": {
                "BTCUSDC": {
                    "ts_ms": (t0 + 86400.0) * 1000.0,
                    "last_buy": {"price": 89000.0, "ts_ms": (t0 + 86400.0) * 1000.0},
                }
            },
        },
        geopolitical_threat={"threat_level": "CRITICAL_SHOCK", "recommended_brake": "HALT", "ts": t0 + 86400.0},
        sentiment_advisor={},
        source_timestamps={},
    )
    skip_cf, rsn_cf, _, _ = evaluate_crypto_executor_delta_gate(corrupt_future_sensors, prev_eval, now_ts=t0)
    assert skip_cf is True and "quiet_flat" in rsn_cf
    assert is_urgent_delta_gate_wakeup("", sensors=corrupt_future_sensors, prev_eval=prev_eval, now_ts=t0) is False
    assert is_extreme_stakes_delta_gate_wakeup("", sensors=corrupt_future_sensors, prev_eval=prev_eval, now_ts=t0) is False

    # Valid recent fill still escalates consistently across delta gate + urgent + extreme.
    fresh_fill_sensors = SimpleNamespace(
        **{
            **corrupt_future_sensors.__dict__,
            "geopolitical_threat": {"threat_level": "NORMAL", "recommended_brake": "NONE", "ts": t0 - 600.0},
            "portfolio_summary": {
                **corrupt_future_sensors.portfolio_summary,
                "recent_orders": {
                    "BTCUSDC": {
                        "ts_ms": (t0 - 60.0) * 1000.0,
                        "last_buy": {"price": 89500.0, "ts_ms": (t0 - 60.0) * 1000.0},
                    }
                },
            },
        }
    )
    skip_ff, rsn_ff, esc_ff, _ = evaluate_crypto_executor_delta_gate(fresh_fill_sensors, prev_eval, now_ts=t0)
    assert (skip_ff, rsn_ff, esc_ff) == (False, "new_fill", True)
    assert is_urgent_delta_gate_wakeup("", sensors=fresh_fill_sensors, prev_eval=prev_eval, now_ts=t0) is True
    assert is_extreme_stakes_delta_gate_wakeup("", sensors=fresh_fill_sensors, prev_eval=prev_eval, now_ts=t0) is True

    # 2. Pure invariant + cross-check: venue-shaped partial fills appear in Section 0 trigger AND Section 1 open orders table.
    venue_partial_orders = [
        {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "price": 89000.0, "origQty": "0.02", "executedQty": "0.005", "orderId": "bn-1"},
        {"venue": "hyperliquid", "symbol": "HYPEUSDC", "side": "SELL", "price": 66.0, "origSz": "10.0", "sz": "6.5", "order_id": "hl-1"},
        {"venue": "kraken", "symbol": "SOLUSDC", "side": "BUY", "price": 72.0, "qty": "5.0", "vol_exec": "0.0", "order_id": "kr-1"},
    ]
    trig_line, trig_syms = _build_section0_trigger_context(
        "open_order_partial_fill",
        None,
        {"open_limit_orders": venue_partial_orders},
        {"BTCUSDC", "HYPEUSDC", "SOLUSDC"},
        now_ts=t0,
    )
    assert trig_line is not None
    assert "BTCUSDC partial_fill 0.005/0.02(rem=0.015)" in trig_line
    assert "HYPEUSDC partial_fill 3.5/10.0(rem=6.5)" in trig_line
    assert "SOLUSDC partial_fill" not in trig_line
    assert trig_syms == {"BTCUSDC", "HYPEUSDC"}

    tbl_lines = "\n".join(_format_open_limit_orders_table(venue_partial_orders))
    assert "0.005(rem=0.015)" in tbl_lines
    assert "3.5(rem=6.5)" in tbl_lines
    assert "| kraken | SOLUSDC | BUY | 72.0 | 5.0 | 0 |" in tbl_lines

    # 3. Pure invariant + cross-check: "0" in ts_ms falls through to valid ts, and far-future ts_ms never fabricates age=0.0h or lot_harvested.
    trig_zero, trig_zero_syms = _build_section0_trigger_context(
        "new_fill",
        None,
        {
            "recent_orders": {
                "ETHUSDC": {
                    "last_buy": {"price": 1750.0, "ts_ms": "0", "ts": t0 - 120.0, "actor": "BOT"},
                }
            }
        },
        {"ETHUSDC"},
        now_ts=t0,
    )
    assert trig_zero is not None and "ETHUSDC BUY FILLED@1750.0(BOT)" in trig_zero
    assert "ETHUSDC" in trig_zero_syms

    line_future = _format_recent_order_line(
        "BTCUSDC",
        {
            "last_buy": {"price": 89000.0, "qty": 0.01, "ts_ms": (t0 + 86400.0) * 1000.0},
            "last_sell": {"price": 91000.0, "qty": 0.01, "ts_ms": (t0 + 172800.0) * 1000.0},
            "open_lots": [{"entry_px": 89000.0, "qty": 0.01}],
        },
        now_ms=t0 * 1000.0,
    )
    assert "age=0.0h" not in line_future
    assert "lot_harvested" not in line_future

    line_zero_fb = _format_recent_order_line(
        "ETHUSDC",
        {
            "last_buy": {"price": 1750.0, "qty": 1.0, "ts_ms": "0", "ts": t0 - 7200.0},
        },
        now_ms=t0 * 1000.0,
    )
    assert "age=2.0h" in line_zero_fb


def test_qwen_cli_variant3_primary_crypto_executor_and_disabled_zai_config(tmp_path, monkeypatch):
    """Verify Variant 3 primary routing for auto_cryptotrade_executor, Z.ai removal from config.env, and catalog audit exemption."""
    import subprocess
    from core.config import parse_dotenv
    from intelligence.sentiment.llm_quota_router import resolve_qwen_cli_primary_model
    from intelligence.sentiment.openai_compat_rest import resolve_openai_compat_config
    from orchestratorOS.lib.technical_repair_ssot import audit_llm_model_catalog_and_binaries

    # 1. Versioned config.env disables Z.ai by default while preserving portable OpenAI-compat infrastructure
    root_cfg = parse_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.env"))
    assert root_cfg.get("OPENAI_COMPAT_FALLBACK_URL", "") == ""
    assert root_cfg.get("OPENAI_COMPAT_FALLBACK_MODEL", "") == ""
    assert root_cfg.get("QWEN_CLI_MODELS", "") == "qwen4-max"
    assert root_cfg.get("QWEN_CLI_PRIMARY_TOPICS", "") == ""
    assert root_cfg.get("CLAUDE_CODE_MODELS", "") == "opus,sonnet"
    assert root_cfg.get("CLAUDE_CODE_EXTREME_MODEL", "") == "claude-fable-5-2"
    assert root_cfg.get("CLAUDE_CODE_PRIMARY_TOPICS", "") == "all"
    assert root_cfg.get("LLM_PRIMARY_ROTATION_MODELS", "") == "claude_code:opus,gemini-4-neon-medium"
    assert root_cfg.get("LLM_PRIMARY_ROTATION_BLOCK_HOURS", "") == "12"
    assert root_cfg.get("LLM_PRIMARY_ROTATION_STICKY_ACTIVE_TRADE", "") == "true"
    assert (
        root_cfg.get("LLM_TOPIC_ROTATION_MODELS_AUTO_TECHNICAL_REPAIR", "")
        == "gemini-4-neon-xhigh,claude_code:claude-fable-5-2"
    )
    assert resolve_openai_compat_config(url=root_cfg.get("OPENAI_COMPAT_FALLBACK_URL"), models=root_cfg.get("OPENAI_COMPAT_FALLBACK_MODEL")) is None

    # 2. AutonomousAIReconciler routes auto_cryptotrade_executor to qwen_cli:qwen4-max with allow_cli_fallback=True
    fake_qwen = tmp_path / "qwen"
    fake_qwen.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_qwen.chmod(0o755)
    monkeypatch.setenv("QWEN_CLI_BIN", str(fake_qwen))
    monkeypatch.setenv("QWEN_CLI_AUTH_TYPE", "qwen-subscription")
    monkeypatch.setenv("QWEN_CLI_MODELS", "qwen4-max,qwen3.8-max")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "auto_cryptotrade_executor")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_SHARETRADE_EXECUTOR", raising=False)

    assert resolve_qwen_cli_primary_model("auto_cryptotrade_executor") == "qwen_cli:qwen4-max"
    assert resolve_qwen_cli_primary_model("auto_sharetrade_executor") == ""

    captured = []

    class _MockQAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = ("gemini-4-neon-medium", "claude-sonnet-5-5-medium")
        last_model_used = "qwen_cli:qwen4-max"

        def query_json(self, prompt, **kwargs):
            captured.append((kwargs.get("topic_key"), kwargs.get("model"), kwargs.get("allow_cli_fallback")))
            return {"summary": "HOLD", "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.0, "thesis": "flat"}]}

    rec = AutonomousAIReconciler(
        workspace_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cachedb"),
        mode="shadow",
        gemini_auditor=_MockQAuditor(),
        notify_enabled=False,
    )
    sensors = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 70000.0}},
        portfolio_summary={"positions": []},
        microstructure={},
        geopolitical_threat={},
        sentiment_advisor={},
        source_timestamps={},
    )
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True)
    assert captured[-1] == ("auto_cryptotrade_executor", "qwen_cli:qwen4-max", True)
    assert rec._last_model_used == "qwen_cli:qwen4-max"

    # auto_sharetrade_executor stays on normal agy/Gemini routing
    sys_dir = tmp_path / "cachedb" / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    (sys_dir / "llm_quota_status.json").write_text(
        json.dumps({"available_credits": 0.0, "buckets": {"gemini-4-neon-high": 0.8, "gemini-4-neon-medium": 0.8}}),
        encoding="utf-8",
    )
    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_sharetrade_executor", escalate_high_effort=False)
    assert captured[-1][0] == "auto_sharetrade_executor"
    assert captured[-1][1] is None

    # 2b. Generic external transport primary routing also works for openai_compat via OPENAI_COMPAT_PRIMARY_TOPICS
    monkeypatch.setenv("QWEN_CLI_BIN", "")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "")
    monkeypatch.setenv("OPENAI_COMPAT_FALLBACK_URL", "https://api.example.test/v1")
    monkeypatch.setenv("OPENAI_COMPAT_FALLBACK_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_COMPAT_FALLBACK_MODEL", "glm-5.1")
    monkeypatch.setenv("OPENAI_COMPAT_PRIMARY_TOPICS", "auto_cryptotrade_executor")
    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=False)
    assert captured[-1] == ("auto_cryptotrade_executor", "openai_compat:glm-5.1", True)

    # 3. audit_llm_model_catalog_and_binaries skips external transport prefixes (qwen_cli:, openai_compat:)
    ws = tmp_path / "ws_cat"
    ws.mkdir()
    (ws / "config.env").write_text(
        "LLM_DEFAULT_MODEL=gemini-4-neon-medium\n"
        "LLM_HIGH_STAKE_MODEL=gemini-4-neon-high\n"
        "LLM_LOW_STAKE_MODEL=gemini-4-neon-low\n"
        "LLM_COMPACT_MODEL=gemini-3.8-flash-low\n"
        "LLM_FALLBACK_MODELS=gemini-4-neon-medium,claude-sonnet-5-5-medium\n"
        "LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR=qwen_cli:qwen4-max\n",
        encoding="utf-8",
    )

    def _fake_cat_runner(cmd, **_kw):
        if "models" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "gemini-4-neon-high Gemini 4 Neon (High)\n"
                    "gemini-4-neon-medium Gemini 4 Neon (Medium)\n"
                    "gemini-4-neon-low Gemini 4 Neon (Low)\n"
                    "gemini-3.8-flash-low Gemini 3.8 Flash (Low)\n"
                    "claude-sonnet-5-5-medium Claude Sonnet 5.5 (Medium)\n"
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="1.0.0\n", stderr="")

    cat_res = audit_llm_model_catalog_and_binaries(
        str(ws),
        catalog_path=str(tmp_path / "cat.json"),
        runner=_fake_cat_runner,
        force_refresh=True,
    )
    assert cat_res["missing_configured_models"] == []






