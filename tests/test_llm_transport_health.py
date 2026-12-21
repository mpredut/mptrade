"""External LLM transport failure health: cooldown persistence, routing gating, alert suppression lift, and recovery.

Regression for the 2026-12-03 incident: qwen_cli:qwen4-max failed all morning with session_changed
(expired subscription OAuth session) while every cycle blindly retried it, fell through claude 429s
onto the last gemini-4-neon quota, and agy low-quota alerts stayed suppressed because the external
primary was merely *configured* (transport_ready=True) instead of actually healthy.
"""
from __future__ import annotations

import json
import subprocess
import time
from types import SimpleNamespace

import pytest

from cachepaths import LLM_QUOTA_STATUS_FILENAME, cache_path
from intelligence.sentiment import llm_client as gc_mod
from intelligence.sentiment import llm_quota_router as lqr_mod
from intelligence.sentiment.llm_client import LlmClient
from intelligence.sentiment.llm_quota_router import (
    LlmQuotaRouterMixin,
    resolve_topic_primary_route,
    resolve_transport_failure_cooldown_sec,
    should_suppress_agy_low_quota_alert,
)
from state_io import read_json_dict
from tests.conftest import llm_transport_doubles
from intelligence.sentiment.qwen_cli_runner import (
    QwenCliConfig,
    classify_qwen_cli_failure,
    query_qwen_cli_chat,
)


@pytest.fixture
def qwen_primary_env(tmp_path, monkeypatch):
    """Isolated qwen_cli primary transport config + quota state + captured ntfy alerts."""
    fake_bin = tmp_path / "qwen"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("QWEN_CLI_BIN", str(fake_bin))
    monkeypatch.setenv("QWEN_CLI_MODELS", "qwen4-max")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "gemini-4-neon-medium")
    monkeypatch.setenv("LLM_HIGH_STAKE_MODEL", "gemini-4-neon-high")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-4-neon-medium,claude-sonnet-5-5-medium")
    monkeypatch.setenv("LLM_QUOTA_ALERT_SCOPE", "active_primary")
    monkeypatch.setenv("NTFY_TOPIC_ERROR", "ntfy-error-test")
    monkeypatch.setenv("NTFY_TOPIC_SERVER", "ntfy-server-test")
    monkeypatch.delenv("LLM_TRANSPORT_FAILURE_COOLDOWN_SEC", raising=False)
    monkeypatch.setattr(LlmClient, "_QUOTA_MEM_CACHE", {})
    monkeypatch.setattr(LlmQuotaRouterMixin, "_QUOTA_MEM_CACHE", {})
    alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "orchestratorOS.lib.watchdog_common.send_ntfy",
        lambda title, msg, **kw: alerts.append((title, msg)) or True,
    )
    return SimpleNamespace(bin=fake_bin, alerts=alerts)


def _read_health() -> dict:
    data = read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})
    return data.get("external_transport_health") or {}


def test_classify_qwen_cli_failure_tokens():
    assert classify_qwen_cli_failure("session_changed") == "auth_expired"
    assert classify_qwen_cli_failure("Your login credentials are no longer valid. Run /auth to sign in again.") == "auth_expired"
    assert classify_qwen_cli_failure("invalid_grant during refresh") == "auth_expired"
    assert classify_qwen_cli_failure("The selected model, qwen4-max, is no longer available. Run /model to choose another model.") == "model_unavailable"
    assert classify_qwen_cli_failure("Unknown model: foo") == "model_unavailable"
    assert classify_qwen_cli_failure("RESOURCE_EXHAUSTED (code 429): Resource has been exhausted") == "transient"
    assert classify_qwen_cli_failure("Too many requests. Please try again later.") == "transient"
    assert classify_qwen_cli_failure("Command timed out after 240s") == "transient"
    assert classify_qwen_cli_failure("Could not load Qwen Subscription models. Your account is still signed in.") == "transient"
    assert classify_qwen_cli_failure("") == ""
    assert classify_qwen_cli_failure(None) == ""
    assert classify_qwen_cli_failure("some unrecognized failure") == ""


def test_auth_failure_cooldown_gates_primary_route_and_lifts_alert_suppression(qwen_primary_env):
    route_before = resolve_topic_primary_route("auto_cryptotrade_executor")
    assert route_before.transport == "qwen_cli"
    assert route_before.transport_ready is True
    suppressed_before, _ = should_suppress_agy_low_quota_alert()
    assert suppressed_before is True

    assert LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed") is True

    health = _read_health()
    entry = health.get("qwen_cli")
    assert entry is not None
    assert entry["reason"] == "auth_expired"
    assert entry["model"] == "qwen4-max"
    assert entry["consecutive_failures"] == 1
    assert entry["cooldown_until_ts"] > time.time()

    # During cooldown the external primary is skipped and the route falls through to the agy default.
    route_after = resolve_topic_primary_route("auto_cryptotrade_executor")
    assert route_after.is_external is False
    assert route_after.transport == "agy"
    suppressed_after, reason_after = should_suppress_agy_low_quota_alert()
    assert suppressed_after is False
    assert reason_after == "agy_primary_active"

    assert len(qwen_primary_env.alerts) == 1
    title, msg = qwen_primary_env.alerts[0]
    assert "Session Expired" in title
    assert "/auth" in msg
    assert "session_changed" in msg


def test_success_clears_cooldown_and_notifies_recovery(qwen_primary_env):
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
    assert LlmClient.external_transport_failure_active("qwen_cli") is True
    qwen_primary_env.alerts.clear()

    assert LlmClient.record_external_transport_success("qwen_cli") is True
    assert _read_health() == {}
    assert LlmClient.external_transport_failure_active("qwen_cli") is False
    route = resolve_topic_primary_route("auto_cryptotrade_executor")
    assert route.transport_ready is True
    suppressed, _ = should_suppress_agy_low_quota_alert()
    assert suppressed is True
    assert len(qwen_primary_env.alerts) == 1
    assert "Restored" in qwen_primary_env.alerts[0][0]
    # Idempotent: no entry left to clear -> no duplicate recovery alert.
    assert LlmClient.record_external_transport_success("qwen_cli") is False
    assert len(qwen_primary_env.alerts) == 1


def test_transient_failure_short_cooldown_without_alert(qwen_primary_env, monkeypatch):
    now = time.time()
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "429 Too many requests", now_ts=now)
    entry = _read_health()["qwen_cli"]
    assert entry["reason"] == "transient"
    default_ttl = resolve_transport_failure_cooldown_sec()
    assert entry["cooldown_until_ts"] == pytest.approx(now + max(60.0, default_ttl / 10.0))
    assert qwen_primary_env.alerts == []
    # Transient failures never gate routing: a last-resort qwen rescue must stay possible.
    assert LlmClient.external_transport_failure_active("qwen_cli") is False
    assert resolve_topic_primary_route("auto_cryptotrade_executor").transport == "qwen_cli"

    monkeypatch.setenv("LLM_TRANSPORT_FAILURE_COOLDOWN_SEC", "600")
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "timed out", now_ts=now)
    entry = _read_health()["qwen_cli"]
    assert entry["cooldown_until_ts"] == pytest.approx(now + 60.0)


def test_failure_cooldown_expiry_and_alert_dedup(qwen_primary_env):
    now = time.time()
    ttl = resolve_transport_failure_cooldown_sec()
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed", now_ts=now)
    # Second failure inside the active cooldown updates the entry but must not re-alert.
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed", now_ts=now + 10.0)
    assert len(qwen_primary_env.alerts) == 1
    entry = _read_health()["qwen_cli"]
    assert entry["consecutive_failures"] == 2
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=now + ttl - 1.0) is True
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=now + 10.0 + ttl + 1.0) is False
    # After cooldown expiry a new failure re-gates routing but must not re-alert inside the 4h alert cadence.
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed", now_ts=now + ttl + 20.0)
    assert len(qwen_primary_env.alerts) == 1
    entry = _read_health()["qwen_cli"]
    assert entry["consecutive_failures"] == 3
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=now + ttl + 21.0) is True


def test_probe_preserves_active_transport_health(qwen_primary_env, tmp_path, monkeypatch):
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
    cli_base = tmp_path / "agy_cli"
    cli_base.mkdir()
    (cli_base / "antigravity-oauth-token").write_text(
        json.dumps({"access_token": "tok-test", "expiry_timestamp": time.time() + 3600.0}),
        encoding="utf-8",
    )

    def _fake_post(url, payload=None, **kw):
        if "retrieveUserQuota" in url:
            return {"buckets": [{"modelId": "gemini-4-neon-medium", "remainingFraction": 0.03}]}
        return {}

    monkeypatch.setattr(lqr_mod, "fetch_json_post", _fake_post)
    snap = LlmClient.probe_live_model_quota(bot_cli_base=str(cli_base), force_refresh=True)
    assert isinstance(snap, dict)
    assert snap["buckets"]["gemini-4-neon-medium"] == pytest.approx(0.03)
    assert snap["external_transport_health"]["qwen_cli"]["reason"] == "auth_expired"
    assert _read_health()["qwen_cli"]["reason"] == "auth_expired"
    # Gating survives the probe refresh.
    assert resolve_topic_primary_route("auto_cryptotrade_executor").transport == "agy"

    # Expired cooldowns are dropped by the probe.
    LlmClient.record_external_transport_failure(
        "qwen_cli", "qwen4-max", "session_changed",
        now_ts=time.time() - resolve_transport_failure_cooldown_sec() - 10.0,
    )
    snap2 = LlmClient.probe_live_model_quota(bot_cli_base=str(cli_base), force_refresh=True)
    assert isinstance(snap2, dict)
    assert "external_transport_health" not in snap2


def test_runner_failure_sink_surfaces_auth_error():
    cfg = QwenCliConfig(bin_path="/usr/local/bin/qwen", models=("qwen4-max",))
    seen: list[tuple[str, str]] = []

    def _fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv,
            returncode=0,
            stdout=json.dumps([{"type": "result", "is_error": True, "error": {"message": "session_changed"}}]),
            stderr="",
        )

    text, model_id = query_qwen_cli_chat(
        "Evaluate market",
        cfg,
        run_fn=_fake_run,
        failure_sink=lambda slug, detail: seen.append((slug, detail)),
    )
    assert text is None and model_id is None
    assert seen == [("qwen4-max", "session_changed")]


@llm_transport_doubles("cli")
def test_client_cooldown_skips_qwen_subprocess_and_recovers(qwen_primary_env, monkeypatch):
    client = LlmClient(
        cli_path="/bin/sh",
        model="gemini-4-neon-medium",
        fallback_models=("gemini-4-neon-medium", "claude-sonnet-5-5-medium"),
    )
    client._explicit_model = False

    qwen_runs: list[list[str]] = []

    def _fake_subprocess_run(argv, **kwargs):
        qwen_runs.append(list(argv))
        return subprocess.CompletedProcess(
            argv,
            returncode=0,
            stdout=json.dumps([{"type": "result", "is_error": True, "error": {"message": "session_changed"}}]),
            stderr="",
        )

    monkeypatch.setattr(gc_mod.subprocess, "run", _fake_subprocess_run)
    agy_models: list[str] = []
    monkeypatch.setattr(
        client,
        "_execute_cli",
        lambda resume, text, call_timeout, cli_model, *a, **kw: (
            agy_models.append(str(cli_model)),
            SimpleNamespace(returncode=0, stdout=json.dumps({"response": '{"ok": "agy"}'}), stderr=""),
        )[1],
    )

    # Cycle 1: qwen primary attempted once, fails with session_changed, agy fallback answers.
    out1 = client.query_text("crypto prompt one", topic_key="auto_cryptotrade_executor")
    assert out1 == '{"ok": "agy"}'
    assert len(qwen_runs) == 1
    assert agy_models == ["gemini-4-neon-medium"]
    assert _read_health()["qwen_cli"]["reason"] == "auth_expired"
    assert len(qwen_primary_env.alerts) == 1

    # Cycle 2 (inside cooldown): primary route reports not ready -> no qwen subprocess at all.
    out2 = client.query_text("crypto prompt two", topic_key="auto_cryptotrade_executor")
    assert out2 == '{"ok": "agy"}'
    assert len(qwen_runs) == 1
    assert agy_models == ["gemini-4-neon-medium", "gemini-4-neon-medium"]

    # Resilience fallback (step 3b) is also gated during cooldown.
    assert client._query_external_transport(
        "qwen_cli", "direct", timeout_sec=5.0, cache_ttl_sec=0.0, now=time.time(), require_json=False,
    ) is None
    assert len(qwen_runs) == 1

    # Recovery: success clears the cooldown and the next cycle routes to qwen again.
    LlmClient.record_external_transport_success("qwen_cli")

    def _ok_subprocess_run(argv, **kwargs):
        qwen_runs.append(list(argv))
        return subprocess.CompletedProcess(
            argv,
            returncode=0,
            stdout=json.dumps([{"type": "result", "is_error": False, "result": '{"ok": "qwen"}'}]),
            stderr="",
        )

    monkeypatch.setattr(gc_mod.subprocess, "run", _ok_subprocess_run)
    out3 = client.query_text("crypto prompt three", topic_key="auto_cryptotrade_executor")
    assert out3 == '{"ok": "qwen"}'
    assert len(qwen_runs) == 2
    assert client.last_model_used == "qwen_cli:qwen4-max"
    assert _read_health() == {}


@llm_transport_doubles("cli")
def test_qwen_weekly_quota_exhaustion_skips_subprocess_with_parsed_reset(qwen_primary_env, monkeypatch):
    from intelligence.sentiment.llm_transport_base import parse_quota_reset_cooldown_sec

    err_msg = (
        "[API Error: You've used up your weekly credits. Your credits are expected to reset "
        "in 4 days and 22 hours. Please try again after the reset. (request_id: 99bff2be)]"
    )
    assert classify_qwen_cli_failure(err_msg) == "quota_exhausted"
    expected_sec = 4 * 86400.0 + 22 * 3600.0
    assert parse_quota_reset_cooldown_sec(err_msg) == pytest.approx(expected_sec)

    client = LlmClient(
        cli_path="/bin/sh",
        model="gemini-4-neon-medium",
        fallback_models=("gemini-4-neon-medium", "claude-sonnet-5-5-medium"),
    )
    client._explicit_model = False

    qwen_runs: list[list[str]] = []

    def _fake_subprocess_run(argv, **kwargs):
        qwen_runs.append(list(argv))
        return subprocess.CompletedProcess(
            argv,
            returncode=0,
            stdout=json.dumps([{"type": "result", "is_error": True, "error": {"message": err_msg}}]),
            stderr="",
        )

    monkeypatch.setattr(gc_mod.subprocess, "run", _fake_subprocess_run)
    agy_models: list[str] = []
    monkeypatch.setattr(
        client,
        "_execute_cli",
        lambda resume, text, call_timeout, cli_model, *a, **kw: (
            agy_models.append(str(cli_model)),
            SimpleNamespace(returncode=0, stdout=json.dumps({"response": '{"ok": "agy"}'}), stderr=""),
        )[1],
    )

    # Cycle 1: qwen fails with weekly credit exhaustion -> model-scoped skip until the parsed reset & one alert.
    out1 = client.query_text("crypto prompt 1", topic_key="auto_cryptotrade_executor")
    assert out1 == '{"ok": "agy"}'
    assert len(qwen_runs) == 1
    full_state = read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})
    exp_ts = full_state["runtime_exhausted"]["qwen_cli:qwen4-max"]
    assert exp_ts == pytest.approx(time.time() + expected_sec, abs=5.0)
    assert "qwen_cli" not in (full_state.get("external_transport_health") or {})
    assert "qwen_cli" not in (full_state.get("transport_quotas") or {})
    assert len(qwen_primary_env.alerts) == 1
    assert "Model Quota Exhausted" in qwen_primary_env.alerts[0][0]
    assert "4d 22h" in qwen_primary_env.alerts[0][1]

    # Cycle 2: skips qwen subprocess immediately (zero delay!) and routes straight to fallback.
    out2 = client.query_text("crypto prompt 2", topic_key="auto_cryptotrade_executor")
    assert out2 == '{"ok": "agy"}'
    assert len(qwen_runs) == 1
    assert LlmClient.external_transport_failure_active("qwen_cli") is True
    assert resolve_topic_primary_route("auto_cryptotrade_executor").transport == "agy"

    # Model-scoped exhaustion survives a transport success (siblings may serve while one model is
    # exhausted); the single-model qwen transport stays gated until the parsed reset horizon.
    assert LlmClient.record_external_transport_success("qwen_cli") is False  # no transport-wide cooldown to clear
    assert LlmClient.external_transport_failure_active("qwen_cli") is True
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=exp_ts + 60.0) is False


def test_agy_probe_reads_iso_expiry_and_monitor_audits_before_probing(qwen_primary_env, tmp_path, monkeypatch):
    from orchestratorOS.admin import monitor_llm_models

    cli_base = tmp_path / "agy_iso"
    cli_base.mkdir()
    future_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600.0))
    (cli_base / "antigravity-oauth-token").write_text(
        json.dumps(
            {
                "id_token_email": "bot@example.com",
                "token": {
                    "access_token": "tok-iso",
                    "expiry": future_iso,
                },
            }
        ),
        encoding="utf-8",
    )

    def _fake_post(url, payload=None, **kw):
        if "loadCodeAssist" in url:
            return {"paidTier": {"id": "g1-ultra-lite-tier"}, "cloudaicompanionProject": "proj-1"}
        if "retrieveUserQuota" in url:
            return {
                "buckets": [
                    {
                        "modelId": "gemini-4-neon-medium",
                        "remainingFraction": 0.98,
                        "resetTime": "2026-12-06T01:45:17Z",
                    }
                ]
            }
        return {}

    monkeypatch.setattr(lqr_mod, "fetch_json_post", _fake_post)
    snap = LlmClient.probe_live_model_quota(bot_cli_base=str(cli_base), force_refresh=True)
    assert isinstance(snap, dict)
    assert snap["tier_id"] == "g1-ultra-lite-tier"
    assert snap["buckets"]["gemini-4-neon-medium"] == pytest.approx(0.98)
    assert snap["bucket_resets"]["gemini-4-neon-medium"] == "2026-12-06T01:45:17Z"
    assert snap["transport_quotas"]["agy"]["primary_rem"] == pytest.approx(0.98)

    # Expired ISO `expiry` must be rejected rather than sending a stale token.
    past_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 600.0))
    (cli_base / "antigravity-oauth-token").write_text(
        json.dumps({"token": {"access_token": "tok-expired", "expiry": past_iso}}),
        encoding="utf-8",
    )
    assert LlmClient.probe_live_model_quota(bot_cli_base=str(cli_base), force_refresh=True) is None

    # Monitor must call catalog audit (which refreshes agy-bot OAuth token) BEFORE probe_live_model_quota.
    call_order: list[str] = []
    monkeypatch.setattr(monitor_llm_models, "load_env_stack", lambda *_a, **_k: None)
    monkeypatch.setattr(
        monitor_llm_models,
        "audit_llm_model_catalog_and_binaries",
        lambda *_a, **_k: (call_order.append("audit"), {"agy_models_ok": True, "available_models": [], "missing_configured_models": []})[1],
    )
    monkeypatch.setattr(
        LlmClient,
        "probe_live_model_quota",
        classmethod(lambda cls, **_k: (call_order.append("probe_agy"), None)[1]),
    )
    monkeypatch.setattr(
        LlmClient,
        "probe_external_transports_quota",
        classmethod(lambda cls, **_k: (call_order.append("probe_ext"), {})[1]),
    )
    monitor_llm_models.run_llm_model_monitor(str(tmp_path), force_refresh=True, notify=False)
    assert call_order == ["audit", "probe_agy", "probe_ext"]


def test_cross_process_disk_update_invalidates_quota_mem_cache_and_summary_respects_snapshot(qwen_primary_env):
    from intelligence.sentiment.llm_quota_router import summarize_llm_providers_status
    from state_io import save_json_state

    state_path = cache_path(LLM_QUOTA_STATUS_FILENAME)
    now = time.time()
    # Process A starts with a healthy AGY transport_quotas snapshot cached in memory.
    save_json_state(
        state_path,
        {
            "checked_ts": now,
            "buckets": {"gemini-4-neon-medium": 0.99},
            "transport_quotas": {"agy": {"checked_ts": now, "remaining_fraction": 0.99}},
        },
    )
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=now) is False

    # Process B writes a qwen_cli quota exhaustion directly to disk (simulated via save_json_state).
    save_json_state(
        state_path,
        {
            "checked_ts": now + 1.0,
            "buckets": {"gemini-4-neon-medium": 0.99},
            "external_transport_health": {
                "qwen_cli": {
                    "reason": "quota_exhausted",
                    "detail": "weekly credits exhausted",
                    "model": "qwen4-max",
                    "failed_ts": now + 1.0,
                    "cooldown_until_ts": now + 7200.0,
                    "consecutive_failures": 1,
                }
            },
            "transport_quotas": {
                "agy": {"checked_ts": now, "remaining_fraction": 0.99},
                "qwen_cli": {"checked_ts": now + 1.0, "source": "runtime_error", "exhausted_until_ts": now + 7200.0},
            },
        },
    )
    # Process A must immediately observe the disk change via stat signature rather than stale memcache.
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=now + 2.0) is True
    assert LlmQuotaRouterMixin.external_transport_failure_active("qwen_cli", now_ts=now + 2.0) is True

    # summarize_llm_providers_status must honor an explicitly passed clean snapshot without leaking disk state.
    clean_snap = {
        "checked_ts": now + 2.0,
        "available_credits": 0.0,
        "buckets": {"gemini-4-neon-medium": 0.99},
        "external_transport_health": {},
        "transport_quotas": {"agy": {"checked_ts": now + 2.0, "remaining_fraction": 0.99}},
    }
    summary = summarize_llm_providers_status(quota_snapshot=clean_snap)
    assert summary["transports"]["qwen_cli"]["ready"] is True
    assert summary["transports"]["qwen_cli"]["failure_reason"] == ""
    assert summary["topic_routes"]["auto_cryptotrade_executor"]["transport"] == "qwen_cli"


def test_failure_classification_numeric_boundaries_and_full_detail_reset_parsing(qwen_primary_env):
    from intelligence.sentiment.claude_code_runner import ClaudeCodeTransport

    # Numeric token "401" embedded inside a UUID or token count must NOT false-positive as auth_expired.
    assert ClaudeCodeTransport.classify_failure("transient blip (request_id: 6693eb05-401c-433f-8c9a)") == ""
    assert ClaudeCodeTransport.classify_failure("prompt exceeded 4012 tokens") == ""
    assert ClaudeCodeTransport.classify_failure("HTTP 401 Unauthorized") == "auth_expired"
    assert ClaudeCodeTransport.classify_failure("status=401") == "auth_expired"

    # A >200-char error whose reset duration sits past index 200 must still classify and parse the full ETA.
    long_prefix = "x" * 210
    long_err = f"{long_prefix} You've used up your weekly credits. Your credits are expected to reset in 4 days and 21 hours."
    now = time.time()
    assert LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", long_err, now_ts=now) is True
    full_state = read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})
    assert full_state["runtime_exhausted"]["qwen_cli:qwen4-max"] == pytest.approx(now + (4 * 86400 + 21 * 3600))
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=now + 60.0) is True


def test_openai_compat_filter_models_drops_degraded_and_claude_probe_zero_without_reset(tmp_path):
    from intelligence.sentiment.claude_code_runner import ClaudeCodeTransport
    from intelligence.sentiment.llm_quota_router import is_degraded_trading_model
    from intelligence.sentiment.openai_compat_rest import OpenAICompatConfig, OpenAiCompatTransport

    cfg_deg = OpenAICompatConfig(url="https://api.example.com/v1/chat/completions", api_key="k", models=("gemini-2.5-flash",))
    assert OpenAiCompatTransport.filter_models(cfg_deg, is_degraded=is_degraded_trading_model) is None
    cfg_mix = OpenAICompatConfig(
        url="https://api.example.com/v1/chat/completions", api_key="k", models=("gemini-2.5-flash", "glm-5.4")
    )
    filtered = OpenAiCompatTransport.filter_models(cfg_mix, is_degraded=is_degraded_trading_model)
    assert filtered is not None and filtered.models == ("glm-5.4",)

    now = 1_800_000_000.0
    creds_file = tmp_path / "creds.json"
    creds_file.write_text(
        json.dumps({"claudeAiOauth": {"accessToken": "tok", "expiresAt": now + 3600.0}}),
        encoding="utf-8",
    )
    res = ClaudeCodeTransport.probe_quota(
        now_ts=now,
        credentials_path=str(creds_file),
        fetch_fn=lambda *_a, **_k: {
            "five_hour": {"utilization": 100.0, "resets_at": None},
            "extra_usage": {"is_enabled": False},
        },
    )
    assert res is not None
    assert res["remaining_fraction"] == 0.0
    assert res["exhausted_until_ts"] > now


def test_owner_is_alerted_once_when_every_primary_llm_is_out_of_quota(qwen_primary_env, monkeypatch):
    """One exhausted primary stays a per-model alert; the last one falling sends the critical alert, once."""
    from intelligence.sentiment.llm_quota_router import EXTERNAL_TRANSPORT_BY_NAME
    from notify_engine.ntfyapi import is_critical_email_alert

    monkeypatch.setattr(
        EXTERNAL_TRANSPORT_BY_NAME["claude_code"], "resolve_config",
        classmethod(lambda cls: SimpleNamespace(models=("opus", "sonnet"), primary_topics=())),
    )

    def critical() -> list[str]:
        return [title for title, _ in qwen_primary_env.alerts if is_critical_email_alert(title)]

    snapshot = {
        "available_credits": 0.0,
        "buckets": {"gemini-4-neon-medium": 0.0, "gemini-4-neon-high": 0.0},
    }
    future = time.time() + 3600.0
    # agy and qwen are out, claude still has sonnet: no critical alert.
    snapshot["runtime_exhausted"] = {"qwen_cli:qwen4-max": future, "claude_code:opus": future}
    LlmClient._maybe_notify_all_primaries_exhausted(snapshot)
    assert critical() == []
    # claude and qwen are out, agy still has quota: no critical alert.
    snapshot["runtime_exhausted"]["claude_code:sonnet"] = future
    LlmClient._maybe_notify_all_primaries_exhausted({**snapshot, "buckets": {"gemini-4-neon-medium": 0.05}})
    # Unknown agy quota is not an exhausted one.
    LlmClient._maybe_notify_all_primaries_exhausted({**snapshot, "buckets": {}})
    assert critical() == []

    LlmClient._maybe_notify_all_primaries_exhausted(snapshot)
    LlmClient._maybe_notify_all_primaries_exhausted(snapshot)
    assert critical() == ["\U0001f6d1 ERROR: ALL PRIMARY LLM OUT OF QUOTA (claude_code, qwen_cli, agy)"]
    assert read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})["all_primaries_alert_ts"] > 0
