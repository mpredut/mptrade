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
from intelligence.sentiment import gemini_client as gc_mod
from intelligence.sentiment import llm_quota_router as lqr_mod
from intelligence.sentiment.gemini_client import GeminiClient
from intelligence.sentiment.llm_quota_router import (
    GeminiQuotaRouterMixin,
    resolve_topic_primary_route,
    resolve_transport_failure_cooldown_sec,
    should_suppress_agy_low_quota_alert,
)
from state_io import read_json_dict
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
    monkeypatch.setattr(GeminiClient, "_QUOTA_MEM_CACHE", {})
    monkeypatch.setattr(GeminiQuotaRouterMixin, "_QUOTA_MEM_CACHE", {})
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

    assert GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed") is True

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
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
    assert GeminiClient.external_transport_failure_active("qwen_cli") is True
    qwen_primary_env.alerts.clear()

    assert GeminiClient.record_external_transport_success("qwen_cli") is True
    assert _read_health() == {}
    assert GeminiClient.external_transport_failure_active("qwen_cli") is False
    route = resolve_topic_primary_route("auto_cryptotrade_executor")
    assert route.transport_ready is True
    suppressed, _ = should_suppress_agy_low_quota_alert()
    assert suppressed is True
    assert len(qwen_primary_env.alerts) == 1
    assert "Restored" in qwen_primary_env.alerts[0][0]
    # Idempotent: no entry left to clear -> no duplicate recovery alert.
    assert GeminiClient.record_external_transport_success("qwen_cli") is False
    assert len(qwen_primary_env.alerts) == 1


def test_transient_failure_short_cooldown_without_alert(qwen_primary_env, monkeypatch):
    now = time.time()
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "429 Too many requests", now_ts=now)
    entry = _read_health()["qwen_cli"]
    assert entry["reason"] == "transient"
    default_ttl = resolve_transport_failure_cooldown_sec()
    assert entry["cooldown_until_ts"] == pytest.approx(now + max(60.0, default_ttl / 10.0))
    assert qwen_primary_env.alerts == []
    # Transient failures never gate routing: a last-resort qwen rescue must stay possible.
    assert GeminiClient.external_transport_failure_active("qwen_cli") is False
    assert resolve_topic_primary_route("auto_cryptotrade_executor").transport == "qwen_cli"

    monkeypatch.setenv("LLM_TRANSPORT_FAILURE_COOLDOWN_SEC", "600")
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "timed out", now_ts=now)
    entry = _read_health()["qwen_cli"]
    assert entry["cooldown_until_ts"] == pytest.approx(now + 60.0)


def test_failure_cooldown_expiry_and_alert_dedup(qwen_primary_env):
    now = time.time()
    ttl = resolve_transport_failure_cooldown_sec()
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed", now_ts=now)
    # Second failure inside the active cooldown updates the entry but must not re-alert.
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed", now_ts=now + 10.0)
    assert len(qwen_primary_env.alerts) == 1
    entry = _read_health()["qwen_cli"]
    assert entry["consecutive_failures"] == 2
    assert GeminiClient.external_transport_failure_active("qwen_cli", now_ts=now + ttl - 1.0) is True
    assert GeminiClient.external_transport_failure_active("qwen_cli", now_ts=now + 10.0 + ttl + 1.0) is False
    # After cooldown expiry a new failure re-gates routing but must not re-alert inside the 4h alert cadence.
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed", now_ts=now + ttl + 20.0)
    assert len(qwen_primary_env.alerts) == 1
    entry = _read_health()["qwen_cli"]
    assert entry["consecutive_failures"] == 3
    assert GeminiClient.external_transport_failure_active("qwen_cli", now_ts=now + ttl + 21.0) is True


def test_probe_preserves_active_transport_health(qwen_primary_env, tmp_path, monkeypatch):
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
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
    snap = GeminiClient.probe_live_model_quota(bot_cli_base=str(cli_base), force_refresh=True)
    assert isinstance(snap, dict)
    assert snap["buckets"]["gemini-4-neon-medium"] == pytest.approx(0.03)
    assert snap["external_transport_health"]["qwen_cli"]["reason"] == "auth_expired"
    assert _read_health()["qwen_cli"]["reason"] == "auth_expired"
    # Gating survives the probe refresh.
    assert resolve_topic_primary_route("auto_cryptotrade_executor").transport == "agy"

    # Expired cooldowns are dropped by the probe.
    GeminiClient.record_external_transport_failure(
        "qwen_cli", "qwen4-max", "session_changed",
        now_ts=time.time() - resolve_transport_failure_cooldown_sec() - 10.0,
    )
    snap2 = GeminiClient.probe_live_model_quota(bot_cli_base=str(cli_base), force_refresh=True)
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


def test_client_cooldown_skips_qwen_subprocess_and_recovers(qwen_primary_env, monkeypatch):
    client = GeminiClient(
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
    assert client._query_qwen_cli_fallback(
        "direct", timeout_sec=5.0, cache_ttl_sec=0.0, now=time.time(), require_json=False,
    ) is None
    assert len(qwen_runs) == 1

    # Recovery: success clears the cooldown and the next cycle routes to qwen again.
    GeminiClient.record_external_transport_success("qwen_cli")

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
