"""Claude Code subscription transport: headless runner, registry, and fallback-chain integration.

The claude_code transport is a subscription-backed fallback: tried after a failed/cooled-down
qwen_cli primary and before agy, plus last-resort resilience after agy failure. It must stay
dormant when unconfigured and must never alter routing while the qwen primary is healthy.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

from intelligence.sentiment import gemini_client as gc_mod
from intelligence.sentiment.claude_code_runner import (
    CLAUDE_CODE_MODEL_PREFIX,
    ClaudeCodeConfig,
    build_claude_code_command,
    classify_claude_code_failure,
    extract_claude_code_text,
    format_claude_code_model_id,
    query_claude_code_chat,
    resolve_claude_code_config,
    strip_claude_code_prefix,
)
from intelligence.sentiment.gemini_client import GeminiClient
from intelligence.sentiment.llm_quota_router import (
    GeminiQuotaRouterMixin,
    is_external_transport_model,
    parse_model_transport,
    resolve_claude_code_fallback_model,
)


def _make_bin(tmp_path, name):
    bin_path = tmp_path / name
    bin_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bin_path.chmod(0o755)
    return bin_path


@pytest.fixture
def dual_transport_env(tmp_path, monkeypatch):
    """Isolated qwen primary + claude_code fallback config with captured ntfy alerts."""
    qwen_bin = _make_bin(tmp_path, "qwen")
    claude_bin = _make_bin(tmp_path, "claude")
    monkeypatch.setenv("QWEN_CLI_BIN", str(qwen_bin))
    monkeypatch.setenv("QWEN_CLI_MODELS", "qwen4-max")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("CLAUDE_CODE_BIN", str(claude_bin))
    monkeypatch.setenv("CLAUDE_CODE_MODELS", "sonnet,opus")
    monkeypatch.delenv("CLAUDE_CODE_PRIMARY_TOPICS", raising=False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "gemini-4-neon-medium")
    monkeypatch.setenv("LLM_HIGH_STAKE_MODEL", "gemini-4-neon-high")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-4-neon-medium,claude-sonnet-5-5-medium")
    monkeypatch.setenv("LLM_QUOTA_ALERT_SCOPE", "active_primary")
    monkeypatch.setenv("NTFY_TOPIC_ERROR", "ntfy-error-test")
    monkeypatch.setenv("NTFY_TOPIC_SERVER", "ntfy-server-test")
    monkeypatch.delenv("LLM_TRANSPORT_FAILURE_COOLDOWN_SEC", raising=False)
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    monkeypatch.setattr(GeminiClient, "_QUOTA_MEM_CACHE", {})
    monkeypatch.setattr(GeminiQuotaRouterMixin, "_QUOTA_MEM_CACHE", {})
    alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "orchestratorOS.lib.watchdog_common.send_ntfy",
        lambda title, msg, **kw: alerts.append((title, msg)) or True,
    )
    return SimpleNamespace(qwen_bin=qwen_bin, claude_bin=claude_bin, alerts=alerts)


def _wire_client(monkeypatch, *, qwen="ok", claude="ok", agy="ok"):
    """Return (client, calls, behavior) with subprocess.run dispatched by binary name and a mocked agy runner."""
    client = GeminiClient(
        cli_path="/bin/sh",
        model="gemini-4-neon-medium",
        fallback_models=("gemini-4-neon-medium", "claude-sonnet-5-5-medium"),
    )
    client._explicit_model = False
    calls = {"qwen": [], "claude": [], "agy": []}
    behavior = {"qwen": qwen, "claude": claude, "agy": agy}

    def _fake_run(argv, **kwargs):
        prog = os.path.basename(str(argv[0]))
        if prog == "qwen":
            calls["qwen"].append(list(argv))
            if behavior["qwen"] != "ok":
                return subprocess.CompletedProcess(
                    argv, 0,
                    json.dumps([{"type": "result", "is_error": True, "error": {"message": "session_changed"}}]),
                    "",
                )
            return subprocess.CompletedProcess(
                argv, 0, json.dumps([{"type": "result", "is_error": False, "result": '{"ok":"qwen"}'}]), "",
            )
        if prog == "claude":
            calls["claude"].append(list(argv))
            if behavior["claude"] != "ok":
                return subprocess.CompletedProcess(
                    argv, 0,
                    json.dumps({"type": "result", "is_error": True, "error": {"message": "Please run /login"}}),
                    "",
                )
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"type": "result", "is_error": False, "result": '{"ok":"claude"}'}), "",
            )
        raise AssertionError(f"Unexpected subprocess command: {argv}")

    monkeypatch.setattr(gc_mod.subprocess, "run", _fake_run)

    def _fake_execute_cli(resume, text, call_timeout, cli_model, *a, **kw):
        calls["agy"].append(str(cli_model))
        if behavior["agy"] != "ok":
            return SimpleNamespace(returncode=1, stdout="", stderr="agy down")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"response": '{"ok":"agy"}'}), stderr="")

    monkeypatch.setattr(client, "_execute_cli", _fake_execute_cli)
    return client, calls, behavior


def test_classify_claude_code_failure_tokens():
    assert classify_claude_code_failure("Please run /login") == "auth_expired"
    assert classify_claude_code_failure("Invalid API key provided") == "auth_expired"
    assert classify_claude_code_failure("401 Unauthorized") == "auth_expired"
    assert classify_claude_code_failure("model not found: foo") == "model_unavailable"
    assert classify_claude_code_failure("usage limit reached, resets in 5h") == "transient"
    assert classify_claude_code_failure("429 rate limit") == "transient"
    assert classify_claude_code_failure("Overloaded") == "transient"
    assert classify_claude_code_failure("") == ""
    assert classify_claude_code_failure(None) == ""


def test_extract_claude_code_text_and_command():
    ok = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": '{"decision":"HOLD"}'})
    assert extract_claude_code_text(ok) == ('{"decision":"HOLD"}', None)
    err = json.dumps({"type": "result", "is_error": True, "error": {"message": "Please run /login"}})
    assert extract_claude_code_text(err) == (None, "Please run /login")
    assert extract_claude_code_text("") == (None, None)
    assert extract_claude_code_text("not json") == ("not json", None)

    cfg = ClaudeCodeConfig(bin_path="/usr/local/bin/claude", models=("sonnet",))
    cmd = build_claude_code_command(cfg, "sonnet")
    assert cmd[0] == "/usr/local/bin/claude"
    assert "-p" in cmd and "--output-format" in cmd and "json" in cmd
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert cmd[cmd.index("--max-turns") + 1] == "1"
    assert "--disallowedTools" in cmd and "Bash" in cmd and "Write" in cmd
    assert "--append-system-prompt" in cmd


def test_runner_candidates_sink_and_json_gate(tmp_path):
    cfg = ClaudeCodeConfig(bin_path=str(_make_bin(tmp_path, "claude")), models=("sonnet", "opus"))
    seen: list[tuple[str, str]] = []
    attempts: list[str] = []

    def _fake_run(argv, **kwargs):
        slug = argv[argv.index("--model") + 1]
        attempts.append(slug)
        if slug == "sonnet":
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"type": "result", "is_error": True, "error": {"message": "usage limit reached"}}), "",
            )
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({"type": "result", "is_error": False, "result": "plain text"}), "",
        )

    text, model_id = query_claude_code_chat(
        "Evaluate", cfg, run_fn=_fake_run, failure_sink=lambda s, d: seen.append((s, d)),
    )
    assert attempts == ["sonnet", "opus"]
    assert seen == [("sonnet", "usage limit reached")]
    assert text == "plain text" and model_id == "claude_code:opus"

    text2, model2 = query_claude_code_chat("Evaluate", cfg, require_json=True, run_fn=_fake_run)
    assert text2 is None and model2 is None


def test_config_resolution_and_registry(dual_transport_env, monkeypatch):
    cfg = resolve_claude_code_config()
    assert cfg is not None
    assert cfg.models == ("sonnet", "opus")
    assert cfg.primary_topics == ()
    assert resolve_claude_code_fallback_model() == "claude_code:sonnet"

    assert is_external_transport_model("claude_code:sonnet") is True
    assert parse_model_transport("claude_code:sonnet") == ("claude_code", "sonnet", True)
    assert strip_claude_code_prefix("claude_code:opus") == (True, "opus")
    assert strip_claude_code_prefix("gemini-4-neon-medium") == (False, "gemini-4-neon-medium")
    assert format_claude_code_model_id("sonnet") == f"{CLAUDE_CODE_MODEL_PREFIX}sonnet"

    monkeypatch.setenv("CLAUDE_CODE_BIN", "")
    assert resolve_claude_code_config() is None
    assert resolve_claude_code_fallback_model() == ""


def test_claude_health_cooldown_gates_fallback(dual_transport_env):
    assert GeminiClient.record_external_transport_failure("claude_code", "sonnet", "Please run /login") is True
    assert resolve_claude_code_fallback_model() == ""
    assert GeminiClient.external_transport_failure_active("claude_code") is True
    assert len(dual_transport_env.alerts) == 1
    title, msg = dual_transport_env.alerts[0]
    assert "claude_code" in title and "Session Expired" in title
    assert "/login" in msg
    assert GeminiClient.record_external_transport_success("claude_code") is True
    assert resolve_claude_code_fallback_model() == "claude_code:sonnet"


def test_qwen_healthy_leaves_claude_dormant(dual_transport_env, monkeypatch):
    client, calls, _ = _wire_client(monkeypatch)
    out = client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor")
    assert out == '{"ok":"qwen"}'
    assert client.last_model_used == "qwen_cli:qwen4-max"
    assert len(calls["qwen"]) == 1
    assert calls["claude"] == [] and calls["agy"] == []


def test_qwen_failure_falls_to_claude_before_agy(dual_transport_env, monkeypatch):
    client, calls, _ = _wire_client(monkeypatch, qwen="fail")
    out = client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor")
    assert out == '{"ok":"claude"}'
    assert client.last_model_used == "claude_code:sonnet"
    assert len(calls["qwen"]) == 1
    assert len(calls["claude"]) == 1
    assert calls["agy"] == []


def test_qwen_and_claude_failure_falls_to_agy(dual_transport_env, monkeypatch):
    client, calls, _ = _wire_client(monkeypatch, qwen="fail", claude="fail")
    out = client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor")
    assert out == '{"ok":"agy"}'
    assert calls["agy"] == ["gemini-4-neon-medium"]
    assert GeminiClient.external_transport_failure_active("qwen_cli") is True
    assert GeminiClient.external_transport_failure_active("claude_code") is True


def test_qwen_cooldown_routes_claude_before_agy(dual_transport_env, monkeypatch):
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
    client, calls, _ = _wire_client(monkeypatch)
    out = client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor")
    assert out == '{"ok":"claude"}'
    assert client.last_model_used == "claude_code:sonnet"
    assert calls["qwen"] == []
    assert len(calls["claude"]) == 1
    assert calls["agy"] == []


def test_claude_cooldown_skips_to_agy(dual_transport_env, monkeypatch):
    GeminiClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
    GeminiClient.record_external_transport_failure("claude_code", "sonnet", "Please run /login")
    client, calls, _ = _wire_client(monkeypatch)
    out = client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor")
    assert out == '{"ok":"agy"}'
    assert calls["qwen"] == [] and calls["claude"] == []
    assert calls["agy"] == ["gemini-4-neon-medium"]


def test_agy_failure_claude_last_resort_without_qwen(dual_transport_env, monkeypatch):
    monkeypatch.setenv("QWEN_CLI_BIN", "")
    client, calls, _ = _wire_client(monkeypatch, agy="fail")
    out = client.query_text("macro prompt", topic_key="macro_sentiment")
    assert out == '{"ok":"claude"}'
    assert client.last_model_used == "claude_code:sonnet"
    assert calls["qwen"] == []
    assert len(calls["claude"]) == 1
    assert len(calls["agy"]) >= 1


def test_unconfigured_claude_keeps_legacy_chain(dual_transport_env, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_BIN", "")
    client, calls, _ = _wire_client(monkeypatch, qwen="fail")
    out = client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor")
    assert out == '{"ok":"agy"}'
    assert calls["claude"] == []
    assert calls["agy"] == ["gemini-4-neon-medium"]
