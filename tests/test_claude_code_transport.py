"""Claude Code subscription transport: headless runner, registry, and fallback-chain integration.

The claude_code transport is a subscription-backed fallback: tried after a failed/cooled-down
qwen_cli primary and before agy, plus last-resort resilience after agy failure. It must stay
dormant when unconfigured and must never alter routing while the qwen primary is healthy.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from intelligence.sentiment import claude_code_runner as runner_mod
from intelligence.sentiment import llm_client as gc_mod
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
from intelligence.sentiment.llm_client import LlmClient
from intelligence.sentiment.llm_quota_router import (
    LlmQuotaRouterMixin,
    is_external_transport_model,
    parse_model_transport,
    resolve_claude_code_fallback_model,
)
from tests.conftest import llm_doubles, llm_transport_doubles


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
    monkeypatch.setattr(LlmClient, "_QUOTA_MEM_CACHE", {})
    monkeypatch.setattr(LlmQuotaRouterMixin, "_QUOTA_MEM_CACHE", {})
    alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "orchestratorOS.lib.watchdog_common.send_ntfy",
        lambda title, msg, **kw: alerts.append((title, msg)) or True,
    )
    return SimpleNamespace(qwen_bin=qwen_bin, claude_bin=claude_bin, alerts=alerts)


def _wire_client(monkeypatch, *, qwen="ok", claude="ok", agy="ok"):
    """Return (client, calls, behavior) with subprocess.run dispatched by binary name and a mocked agy runner."""
    client = LlmClient(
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
    monkeypatch.setattr(LlmClient, "transport_doubles", llm_doubles("cli"))
    return client, calls, behavior


def test_classify_claude_code_failure_tokens():
    assert classify_claude_code_failure("Please run /login") == "auth_expired"
    assert classify_claude_code_failure("Invalid API key provided") == "auth_expired"
    assert classify_claude_code_failure("401 Unauthorized") == "auth_expired"
    assert classify_claude_code_failure(
        "Claude Code can't use your Claude subscription, usually because a payment is past due "
        "\u00b7 Pay or renew at https://claude.ai/settings/billing (if you just paid, try again shortly), "
        "or use an Anthropic API key instead"
    ) == "auth_expired"
    assert classify_claude_code_failure("model not found: foo") == "model_unavailable"
    assert classify_claude_code_failure("usage limit reached, resets in 5h") == "quota_exhausted"
    assert classify_claude_code_failure("You've hit your limit, resets 3pm") == "quota_exhausted"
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


def test_the_one_year_token_takes_over_only_once_the_sign_in_has_ended(tmp_path, monkeypatch):
    credentials = tmp_path / ".credentials.json"
    monkeypatch.setattr(runner_mod, "_default_claude_credentials_path", lambda: str(credentials))
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    config = ClaudeCodeConfig(bin_path="/opt/claude", models=("opus",))
    now_ms = time.time() * 1000

    def token_given(login, stored):
        credentials.write_text(json.dumps({"claudeAiOauth": login}), encoding="utf-8")
        monkeypatch.setenv("CLAUDE_CODE_TOKEN", stored)
        seen = []
        run = lambda _cmd, **kw: seen.append(kw["env"].get("CLAUDE_CODE_OAUTH_TOKEN")) or SimpleNamespace(
            returncode=0, stdout=json.dumps({"type": "result", "result": "OK"}), stderr="")
        assert query_claude_code_chat("p", config, run_fn=run)[0] == "OK"
        return seen[0]

    assert token_given({"refreshToken": "r", "refreshTokenExpiresAt": now_ms + 60_000}, "year") is None
    assert token_given({"refreshToken": "r"}, "year") is None  # an older CLI records no end date
    ended = {"refreshToken": "r", "refreshTokenExpiresAt": now_ms - 60_000}
    assert token_given(ended, "year") == "year"
    assert token_given(None, "year") == "year"  # signed out
    assert token_given(ended, "") is None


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
    assert LlmClient.record_external_transport_failure("claude_code", "sonnet", "Please run /login") is True
    assert resolve_claude_code_fallback_model() == ""
    assert LlmClient.external_transport_failure_active("claude_code") is True
    assert len(dual_transport_env.alerts) == 1
    title, msg = dual_transport_env.alerts[0]
    assert "claude_code" in title and "Session Expired" in title
    assert "/login" in msg
    assert LlmClient.record_external_transport_success("claude_code") is True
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
    assert LlmClient.external_transport_failure_active("qwen_cli") is True
    assert LlmClient.external_transport_failure_active("claude_code") is True


def test_qwen_cooldown_routes_claude_before_agy(dual_transport_env, monkeypatch):
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
    client, calls, _ = _wire_client(monkeypatch)
    out = client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor")
    assert out == '{"ok":"claude"}'
    assert client.last_model_used == "claude_code:sonnet"
    assert calls["qwen"] == []
    assert len(calls["claude"]) == 1
    assert calls["agy"] == []


def test_claude_cooldown_skips_to_agy(dual_transport_env, monkeypatch):
    LlmClient.record_external_transport_failure("qwen_cli", "qwen4-max", "session_changed")
    LlmClient.record_external_transport_failure("claude_code", "sonnet", "Please run /login")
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


def test_a_replaced_transport_runs_only_once_the_test_declares_it(dual_transport_env, monkeypatch):
    """Replacing a transport opens nothing by itself: a query runs only through the declared doubles."""
    client, calls, _ = _wire_client(monkeypatch, qwen="fail", claude="fail")
    monkeypatch.setattr(LlmClient, "transport_doubles", frozenset())
    assert client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor") is None
    assert calls == {"qwen": [], "claude": [], "agy": []}

    with llm_transport_doubles("qwen_cli"):
        assert client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor") is None
    assert len(calls["qwen"]) == 1 and calls["claude"] == [] and calls["agy"] == []

    with llm_transport_doubles("cli"):
        assert client.query_text("crypto prompt", topic_key="auto_cryptotrade_executor") == '{"ok":"agy"}'
    assert len(calls["claude"]) == 1 and calls["agy"] == ["gemini-4-neon-medium"]


def test_an_installed_llm_client_cannot_be_started_from_a_test(tmp_path, monkeypatch):
    """The suite refuses to start a program registered as a real LLM client and reports the attempt."""
    guard = sys.modules["conftest"]  # The copy pytest loaded as a plugin owns the installed guard.
    program = _make_bin(tmp_path, "claude")
    assert subprocess.run([str(program)], check=False).returncode == 0
    monkeypatch.setattr(guard, "_REAL_LLM_CLI_PATHS", {os.path.realpath(program)})
    reported = len(guard._BLOCKED_NETWORK_ATTEMPTS)
    with pytest.raises(guard.OutboundNetworkBlockedError):
        subprocess.run([str(program)], check=False)
    assert guard._BLOCKED_NETWORK_ATTEMPTS[reported].startswith("spawn ")
    del guard._BLOCKED_NETWORK_ATTEMPTS[reported:]  # The refusal is what this test asks for.


def test_claude_code_live_usage_probe_and_proactive_exhaustion_gating(dual_transport_env, tmp_path, monkeypatch):
    from cachepaths import LLM_QUOTA_STATUS_FILENAME, cache_path
    from intelligence.sentiment.claude_code_runner import ClaudeCodeTransport, probe_claude_code_quota
    from state_io import read_json_dict

    now = 1_800_000_000.0
    cred_file = tmp_path / "claude_creds.json"
    cred_file.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "test-oauth-tok",
                    "expiresAt": int((now + 3600.0) * 1000),
                    "subscriptionType": "pro",
                    "rateLimitTier": "default_claude_ai",
                }
            }
        ),
        encoding="utf-8",
    )

    state = {
        "payload": {
            "five_hour": {"utilization": 6.0, "utilization_precise": 5.7, "resets_at": "2027-01-15T12:00:00+00:00"},
            "seven_day": {"utilization": 1.0, "utilization_precise": 0.6, "resets_at": "2027-01-22T00:00:00+00:00"},
            "extra_usage": {"is_enabled": False},
        }
    }

    def _fake_probe(cls, *, now_ts=None, **kw):
        return probe_claude_code_quota(
            now_ts=now_ts,
            credentials_path=str(cred_file),
            fetch_fn=lambda url, **fkw: state["payload"],
        )

    monkeypatch.setattr(ClaudeCodeTransport, "probe_quota", classmethod(_fake_probe))

    # 1. Healthy usage probe -> persisted to unified llm_quota_status.json, Claude Code stays ready.
    probed = LlmClient.probe_external_transports_quota(now_ts=now)
    assert "claude_code" in probed
    assert probed["claude_code"]["remaining_fraction"] == pytest.approx(0.943)
    assert probed["claude_code"]["windows"]["five_hour"]["utilization_pct"] == pytest.approx(5.7)
    assert probed["claude_code"]["windows"]["seven_day"]["utilization_pct"] == pytest.approx(0.6)
    disk = read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})
    assert disk["transport_quotas"]["claude_code"]["subscription_type"] == "pro"
    assert LlmClient.external_transport_failure_active("claude_code", now_ts=now) is False
    assert resolve_claude_code_fallback_model() == "claude_code:sonnet"

    # 2. Exhausted 5h window (100% used, extra_usage disabled) -> proactively gates routing until reset.
    reset_ts = now + 7200.0
    reset_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(reset_ts))
    state["payload"] = {
        "five_hour": {"utilization": 100.0, "utilization_precise": 100.0, "resets_at": reset_iso},
        "seven_day": {"utilization": 12.0, "utilization_precise": 12.0, "resets_at": "2027-01-22T00:00:00+00:00"},
        "extra_usage": {"is_enabled": False},
    }
    probed2 = LlmClient.probe_external_transports_quota(now_ts=now)
    assert probed2["claude_code"]["remaining_fraction"] == pytest.approx(0.0)
    assert probed2["claude_code"]["exhausted_until_ts"] == pytest.approx(reset_ts, abs=2.0)
    assert LlmClient.external_transport_failure_active("claude_code", now_ts=now + 60.0) is True
    assert LlmClient.external_transport_failure_active("claude_code", now_ts=reset_ts + 60.0) is False

    # 3. Window resets -> next probe clears quota_exhausted health automatically.
    state["payload"] = {
        "five_hour": {"utilization": 5.0, "utilization_precise": 5.0, "resets_at": "2027-01-15T18:00:00+00:00"},
        "seven_day": {"utilization": 12.0, "utilization_precise": 12.0, "resets_at": "2027-01-22T00:00:00+00:00"},
        "extra_usage": {"is_enabled": False},
    }
    LlmClient.probe_external_transports_quota(now_ts=now + 100.0)
    assert LlmClient.external_transport_failure_active("claude_code", now_ts=now + 100.0) is False
    disk_after = read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})
    assert "claude_code" not in (disk_after.get("external_transport_health") or {})


def test_topic_override_external_transport_always_falls_back_on_exhaustion(dual_transport_env, monkeypatch):
    """An explicit LLM_TOPIC_MODEL_* override pinned to an external transport must NEVER blackout a production topic."""
    # Pin crypto executor override to qwen_cli:qwen4-max and exhaust qwen_cli.
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", "qwen_cli:qwen4-max")
    LlmClient.record_external_transport_failure(
        "qwen_cli", "qwen4-max", "You've used up your weekly credits. Resets in 4 days."
    )
    client, calls, _ = _wire_client(monkeypatch, qwen="fail", claude="ok", agy="ok")

    # Even with explicit topic override (and even if caller passed allow_cli_fallback=False on a topic),
    # production topic routes straight to Claude Code fallback without blackout.
    out = client.query_text(
        "crypto prompt with override", topic_key="auto_cryptotrade_executor", allow_cli_fallback=False
    )
    assert out == '{"ok":"claude"}'
    assert client.last_model_used == "claude_code:sonnet"
    assert calls["qwen"] == []
    assert len(calls["claude"]) == 1
    assert calls["agy"] == []

    # If Claude Code also fails, topic falls all the way through to AGY rather than blacking out.
    client2, calls2, _ = _wire_client(monkeypatch, qwen="fail", claude="fail", agy="ok")
    out2 = client2.query_text("crypto prompt override both fail", topic_key="auto_cryptotrade_executor")
    assert out2 == '{"ok":"agy"}'
    assert calls2["agy"] == ["gemini-4-neon-medium"]

    # Reverse direction: override pinned to claude_code when claude_code fails falls back to healthy qwen_cli before AGY.
    # Model-scoped quota exhaustion survives a transport success (siblings may serve while one model
    # is exhausted); recovery happens at the reset horizon, so expire the qwen entry explicitly here.
    LlmClient.record_external_transport_failure(
        "qwen_cli", "qwen4-max", "usage limit reached. Resets in 60 seconds.", now_ts=time.time() - 120.0
    )
    LlmClient.record_external_transport_success("claude_code")
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", "claude_code:sonnet")
    client3, calls3, _ = _wire_client(monkeypatch, qwen="ok", claude="fail", agy="ok")
    out3 = client3.query_text("crypto prompt claude override fails", topic_key="auto_cryptotrade_executor")
    assert out3 == '{"ok":"qwen"}'
    assert client3.last_model_used == "qwen_cli:qwen4-max"
    assert len(calls3["claude"]) == 1  # only the override model (sonnet); auth failure gates the transport
    assert len(calls3["qwen"]) == 1
    assert calls3["agy"] == []


def test_agy_topic_override_not_hijacked_when_qwen_primary_all_is_exhausted(dual_transport_env, monkeypatch):
    """Explicit AGY override (auto_technical_repair=gemini-4-neon-xhigh) must NOT be hijacked to claude_code when qwen_cli(all) is in cooldown."""
    from intelligence.sentiment.llm_quota_router import resolve_topic_execution_route

    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR", "gemini-4-neon-xhigh")
    LlmClient.record_external_transport_failure(
        "qwen_cli", "qwen4-max", "You've used up your weekly credits. Resets in 4 days."
    )

    rep_route = resolve_topic_execution_route("auto_technical_repair")
    assert rep_route.transport == "agy"
    assert rep_route.model == "gemini-4-neon-xhigh"
    assert rep_route.source == "topic_override"
    assert rep_route.is_external is False

    # Non-overridden topic owned by qwen_cli(all) DOES step to claude_code secondary fallback.
    crypto_route = resolve_topic_execution_route("auto_cryptotrade_executor")
    assert crypto_route.transport == "claude_code"
    assert crypto_route.model == "claude_code:sonnet"
    assert crypto_route.source == "transport_secondary_fallback"

    # End-to-end query for auto_technical_repair stays on AGY gemini-4-neon-xhigh (full workspace tools), never claude_code headless.
    client, calls, _ = _wire_client(monkeypatch, qwen="fail", claude="ok", agy="ok")
    out = client.query_text("nightly SRE audit", topic_key="auto_technical_repair")
    assert out == '{"ok":"agy"}'
    assert calls["agy"] == ["gemini-4-neon-xhigh"]
    assert calls["claude"] == []
    assert calls["qwen"] == []


@llm_transport_doubles("cli")
def test_auto_technical_repair_opus_fallback_and_claude_readonly_tools(dual_transport_env, tmp_path, monkeypatch):
    """auto_technical_repair uses Opus-tier AGY fallbacks, then Claude Code Opus-first with read-only tools, then Qwen4-Max read-only; trading topics stay Sonnet headless."""
    from intelligence.sentiment.claude_code_runner import (
        CLAUDE_CODE_READONLY_EXCLUDED_TOOLS,
        CLAUDE_CODE_READONLY_MAX_TURNS,
        CLAUDE_CODE_READONLY_SRE_SYSTEM_PROMPT,
        CLAUDE_CODE_READONLY_TOOLS,
    )
    from orchestratorOS.lib.technical_repair_ssot import compute_recommended_llm_config_updates

    # 1. Command builder: headless default vs read-only SRE mode
    cfg = ClaudeCodeConfig(bin_path=str(dual_transport_env.claude_bin), models=("sonnet", "opus"))
    ro_cmd = build_claude_code_command(cfg, "opus", allow_readonly_tools=True)
    assert ro_cmd[ro_cmd.index("--model") + 1] == "opus"
    assert ro_cmd[ro_cmd.index("--effort") + 1] == "high"
    assert ro_cmd[ro_cmd.index("--permission-mode") + 1] == "plan"
    assert "--no-session-persistence" in ro_cmd
    assert ro_cmd[ro_cmd.index("--max-turns") + 1] == str(CLAUDE_CODE_READONLY_MAX_TURNS)
    assert ro_cmd[ro_cmd.index("--tools") + 1] == ",".join(CLAUDE_CODE_READONLY_TOOLS)
    assert "--allowedTools" in ro_cmd and "Read" in ro_cmd and "Glob" in ro_cmd and "Grep" in ro_cmd
    dis_idx = ro_cmd.index("--disallowedTools")
    sys_idx = ro_cmd.index("--append-system-prompt")
    dis_tools = ro_cmd[dis_idx + 1 : sys_idx]
    assert set(dis_tools) == set(CLAUDE_CODE_READONLY_EXCLUDED_TOOLS)
    assert "Bash" in dis_tools and "Edit" in dis_tools and "Write" in dis_tools
    assert not (set(CLAUDE_CODE_READONLY_TOOLS) & set(dis_tools))
    assert ro_cmd[sys_idx + 1] == CLAUDE_CODE_READONLY_SRE_SYSTEM_PROMPT

    # 2. AGY candidate chain: auto_technical_repair gets Opus/Sonnet-high fallbacks; trading topic keeps medium fallbacks
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR", "gemini-4-neon-xhigh")
    monkeypatch.setenv("LLM_TOPIC_FALLBACK_MODELS_AUTO_TECHNICAL_REPAIR", "claude-opus-5-5-high,claude-sonnet-5-5-high")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "auto_cryptotrade_executor")
    prod_client = LlmClient(cli_path="/bin/sh")
    assert prod_client.get_model_candidates("gemini-4-neon-xhigh", topic_key="auto_technical_repair") == [
        "gemini-4-neon-xhigh",
        "gemini-4-neon-high",
        "claude-opus-5-5-high",
        "claude-sonnet-5-5-high",
    ]
    assert prod_client.get_model_candidates("gemini-4-neon-medium", topic_key="auto_cryptotrade_executor") == [
        "gemini-4-neon-medium",
        "claude-sonnet-5-5-medium",
    ]

    # 3. End-to-end AGY outage on auto_technical_repair -> AGY tries xhigh->high->opus-high->sonnet-high,
    #    then external fallback hits claude_code FIRST with opus prioritized & read-only tools in repo root (before qwen_cli).
    seen_agy: list[str] = []
    seen_ext: list[tuple[str, list[str], str | None]] = []
    ext_behavior = {"claude": "ok", "qwen": "ok"}

    def _fake_exec(resume, text, call_timeout, cli_model, *a, **kw):
        seen_agy.append(str(cli_model))
        return SimpleNamespace(returncode=1, stdout="", stderr="agy down")

    def _fake_sub(argv, **kwargs):
        prog = os.path.basename(str(argv[0]))
        seen_ext.append((prog, list(argv), kwargs.get("cwd")))
        if prog == "claude":
            if ext_behavior["claude"] != "ok":
                return subprocess.CompletedProcess(
                    argv, 0, json.dumps({"type": "result", "is_error": True, "error": {"message": "usage limit reached"}}), ""
                )
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"type": "result", "is_error": False, "result": '{"summary":"claude opus ro"}'}), ""
            )
        return subprocess.CompletedProcess(
            argv, 0, json.dumps([{"type": "result", "is_error": False, "result": '{"summary":"qwen ro"}'}]), ""
        )

    monkeypatch.setattr(prod_client, "_execute_cli", _fake_exec)
    monkeypatch.setattr(gc_mod.subprocess, "run", _fake_sub)

    out_cc = prod_client.query_text("nightly SRE audit", topic_key="auto_technical_repair")
    assert out_cc == '{"summary":"claude opus ro"}'
    assert prod_client.last_model_used == "claude_code:opus"
    assert seen_agy == [
        "gemini-4-neon-xhigh",
        "gemini-4-neon-high",
        "claude-opus-5-5-high",
        "claude-sonnet-5-5-high",
    ]
    assert len(seen_ext) == 1
    prog0, argv0, cwd0 = seen_ext[0]
    assert prog0 == "claude"
    assert argv0[argv0.index("--model") + 1] == "opus"
    assert argv0[argv0.index("--permission-mode") + 1] == "plan"
    assert argv0[argv0.index("--tools") + 1] == "Read,Glob,Grep"
    assert cwd0 is not None and os.path.abspath(cwd0) == os.path.abspath(gc_mod._ROOT_DIR)

    # 4. If Claude Code fails too, auto_technical_repair cascades to qwen_cli:qwen4-max with read-only tools.
    seen_agy.clear()
    seen_ext.clear()
    ext_behavior["claude"] = "fail"
    out_qw = prod_client.query_text("nightly SRE audit #2", topic_key="auto_technical_repair")
    assert out_qw == '{"summary":"qwen ro"}'
    assert prod_client.last_model_used == "qwen_cli:qwen4-max"
    # First tried claude opus -> claude sonnet, then qwen qwen4-max with read-only plan mode
    claude_models_tried = [a[a.index("--model") + 1] for p, a, _ in seen_ext if p == "claude"]
    assert claude_models_tried == ["opus", "sonnet"]
    qwen_calls = [(a, c) for p, a, c in seen_ext if p == "qwen"]
    assert len(qwen_calls) == 1
    assert qwen_calls[0][0][qwen_calls[0][0].index("--approval-mode") + 1] == "plan"
    assert qwen_calls[0][1] is not None and os.path.abspath(qwen_calls[0][1]) == os.path.abspath(gc_mod._ROOT_DIR)

    # 5. Catalog auto-heal remaps retired claude-opus-* and LLM_TOPIC_FALLBACK_MODELS_AUTO_TECHNICAL_REPAIR cleanly
    updates = compute_recommended_llm_config_updates(
        [
            "gemini-4-neon-low",
            "gemini-4-neon-medium",
            "gemini-4-neon-high",
            "gemini-4-neon-xhigh",
            "claude-opus-6-medium",
            "claude-opus-6-high",
            "claude-sonnet-6-low",
            "claude-sonnet-6-medium",
            "claude-sonnet-6-high",
        ],
        {
            "LLM_DEFAULT_MODEL": "gemini-4-neon-medium",
            "LLM_HIGH_STAKE_MODEL": "gemini-4-neon-high",
            "LLM_LOW_STAKE_MODEL": "gemini-4-neon-low",
            "LLM_COMPACT_MODEL": "gemini-4-neon-low",
            "LLM_FALLBACK_MODELS": "gemini-4-neon-medium,claude-sonnet-5-5-medium",
            "LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR": "gemini-4-neon-xhigh",
            "LLM_TOPIC_FALLBACK_MODELS_AUTO_TECHNICAL_REPAIR": "claude-opus-5-5-high,claude-sonnet-5-5-high",
        },
    )
    assert updates["LLM_FALLBACK_MODELS"] == "gemini-4-neon-medium,claude-sonnet-6-medium"
    assert updates["LLM_TOPIC_FALLBACK_MODELS_AUTO_TECHNICAL_REPAIR"] == "claude-opus-6-high,claude-sonnet-6-high"

    # 6. Flash models completely excluded from REST mapping and auto-migration; Neon/Carbon prioritized ahead of Hydrogen
    from intelligence.sentiment.llm_quota_router import canonical_rest_model

    assert canonical_rest_model("gemini-4-neon-high") == "gemini-2.5-pro"
    assert canonical_rest_model("gemini-2.5-flash") == "gemini-2.5-pro"
    assert canonical_rest_model("") == "gemini-2.5-pro"
    neon_carbon_updates = compute_recommended_llm_config_updates(
        [
            "gemini-4-hydrogen-low",
            "gemini-4-hydrogen-medium",
            "gemini-4-hydrogen-high",
            "gemini-4-carbon-low",
            "gemini-4-carbon-medium",
            "gemini-4-carbon-high",
            "gemini-3.8-flash-low",
            "gemini-3.8-flash-medium",
            "claude-sonnet-5-5-medium",
        ],
        {
            "LLM_DEFAULT_MODEL": "gemini-4-neon-medium",
            "LLM_HIGH_STAKE_MODEL": "gemini-4-neon-high",
            "LLM_LOW_STAKE_MODEL": "gemini-4-neon-low",
            "LLM_COMPACT_MODEL": "gemini-3.5-flash-low",
            "LLM_FALLBACK_MODELS": "gemini-4-neon-medium,gemini-4-carbon-medium,claude-sonnet-5-5-medium",
        },
    )
    assert neon_carbon_updates["LLM_DEFAULT_MODEL"] == "gemini-4-carbon-medium"
    assert neon_carbon_updates["LLM_HIGH_STAKE_MODEL"] == "gemini-4-carbon-high"
    assert neon_carbon_updates["LLM_COMPACT_MODEL"] == "gemini-4-carbon-low"
    assert all("flash" not in v and "hydrogen" not in v for v in neon_carbon_updates.values())
    # A lapsed subscription leaves only Hydrogen in the catalog: config.env is never downgraded onto it.
    assert compute_recommended_llm_config_updates(
        ["gemini-4-hydrogen-low", "gemini-4-hydrogen-medium", "gemini-4-hydrogen-high", "gemini-4-hydrogen-xhigh"],
        {
            "LLM_DEFAULT_MODEL": "gemini-4-neon-medium",
            "LLM_HIGH_STAKE_MODEL": "gemini-4-neon-high",
            "LLM_LOW_STAKE_MODEL": "gemini-4-neon-low",
            "LLM_COMPACT_MODEL": "gemini-4-neon-low",
            "LLM_FALLBACK_MODELS": "gemini-4-neon-medium,gemini-4-carbon-medium,claude-sonnet-5-5-medium",
            "LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR": "gemini-4-neon-xhigh",
            "LLM_TOPIC_FALLBACK_MODELS_AUTO_TECHNICAL_REPAIR": "claude-opus-5-5-high,gemini-4-carbon-high",
        },
    ) == {}
    # Rotation slots are audited against the agy catalog too (external transports are not agy models).
    from core.llm_topics import resolve_configured_llm_models
    from orchestratorOS.lib.technical_repair_ssot import _is_agy_catalog_model

    rot_models = resolve_configured_llm_models({"LLM_PRIMARY_ROTATION_MODELS": "claude_code:opus,gemini-9-x-medium"})
    assert [m for m in rot_models if _is_agy_catalog_model(m)] == ["gemini-9-x-medium"]


def test_claude_code_primary_opus_regular_fable_extreme_and_fallback_chain(dual_transport_env, tmp_path, monkeypatch):
    """Claude Code primary routes regular cycles to opus, extreme triggers to claude-fable-5-2, with opus/sonnet -> qwen -> agy fallback."""
    from intelligence.sentiment.llm_quota_router import (
        resolve_topic_execution_route,
        resolve_transport_extreme_model,
    )
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler, LogEventSummary

    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "")
    monkeypatch.setenv("CLAUDE_CODE_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR", "gemini-4-neon-xhigh")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_SHARETRADE_EXECUTOR", raising=False)

    # 1. Extreme model resolution honors config and blocks degraded -low/Flash slugs
    assert resolve_transport_extreme_model("claude_code") == "claude_code:claude-fable-5-2"
    assert resolve_transport_extreme_model("qwen_cli") == ""
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-sonnet-5-5-low")
    assert resolve_transport_extreme_model("claude_code") == ""
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")

    # 2. auto_technical_repair explicit AGY override is never hijacked by CLAUDE_CODE_PRIMARY_TOPICS=all
    rep_route = resolve_topic_execution_route("auto_technical_repair")
    assert rep_route.transport == "agy" and rep_route.model == "gemini-4-neon-xhigh"
    crypto_route = resolve_topic_execution_route("auto_cryptotrade_executor")
    assert crypto_route.transport == "claude_code" and crypto_route.model == "claude_code:opus"

    # 3. Reconciler routes regular/high-signal to claude_code:opus and extreme triggers to claude_code:claude-fable-5-2
    captured: list[tuple[str, str | None, bool | None, bool | None]] = []

    class _MockAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = ("gemini-4-neon-medium", "gemini-4-carbon-medium", "claude-sonnet-5-5-medium")
        last_model_used = "claude_code:opus"

        def query_json(self, prompt, **kwargs):
            captured.append((
                kwargs.get("topic_key"),
                kwargs.get("model"),
                kwargs.get("allow_cli_fallback"),
                kwargs.get("escalate_xhigh"),
            ))
            self.last_model_used = kwargs.get("model") or "claude_code:opus"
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

    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=False, extreme_escalation=False)
    assert captured[-1] == ("auto_cryptotrade_executor", "claude_code:opus", True, None)

    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, extreme_escalation=False)
    assert captured[-1] == ("auto_cryptotrade_executor", "claude_code:opus", True, None)

    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, extreme_escalation=True)
    assert captured[-1] == ("auto_cryptotrade_executor", "claude_code:claude-fable-5-2", True, True)

    rec.synthesize_and_diagnose(sensors, logs, topic_key="auto_sharetrade_executor", escalate_high_effort=False, extreme_escalation=True)
    assert captured[-1] == ("auto_sharetrade_executor", "claude_code:claude-fable-5-2", True, True)

    # 4. End-to-end extreme failure cascade: fable alone -> qwen_cli -> agy (gemini-4-neon-xhigh).
    #    The explicit extreme model is attempted alone; a claude auth failure gates the whole
    #    transport, so no same-subscription sibling is retried before the cross-account qwen rescue.
    client, calls, _ = _wire_client(monkeypatch, qwen="fail", claude="fail", agy="ok")
    out = client.query_text(
        "extreme catalyst prompt",
        model="claude_code:claude-fable-5-2",
        topic_key="auto_cryptotrade_executor",
        allow_cli_fallback=True,
        escalate_high_effort=True,
        urgent_escalation=True,
        escalate_xhigh=True,
    )
    assert out == '{"ok":"agy"}'
    claude_models = [argv[argv.index("--model") + 1] for argv in calls["claude"]]
    assert claude_models == ["claude-fable-5-2"]
    assert len(calls["qwen"]) == 1
    assert calls["agy"] == ["gemini-4-neon-xhigh"]


def test_zero_conflict_primary_model_rotation_stickiness_and_failover(dual_transport_env, tmp_path, monkeypatch):
    """12h crypto / 24h equities primary rotation with zero-conflict AI trade stickiness, family-local extreme escalation, and sibling failover."""
    from intelligence.sentiment.llm_quota_router import (
        has_active_ai_trade_ownership,
        resolve_primary_rotation_model,
    )
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler, LogEventSummary

    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "")
    monkeypatch.setenv("CLAUDE_CODE_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_MODELS", "claude_code:opus,gemini-4-neon-high")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_BLOCK_HOURS", "12")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_STICKY_ACTIVE_TRADE", "true")
    # This test exercises the sibling-failover mechanism; fill behavior has its own dedicated test.
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_FILL_MODEL", "")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_SHARETRADE_EXECUTOR", raising=False)

    healthy_q = {
        "available_credits": 0.0,
        "buckets": {
            "gemini-4-neon-high": 0.80,
            "gemini-4-neon-xhigh": 0.80,
            "gemini-4-neon-medium": 0.80,
        },
        "runtime_exhausted": {},
    }
    # Even 12h block -> slot 0 (claude_code:opus); Odd 12h block -> slot 1 (gemini-4-neon-high)
    t_block0 = 40000.0 * 43200.0 + 600.0
    t_block1 = 40001.0 * 43200.0 + 600.0
    t_block2 = 40002.0 * 43200.0 + 600.0

    # 1. Pure 12h alternation on crypto (no open AI orders / trade plans)
    m0, r0 = resolve_primary_rotation_model(healthy_q, now_ts=t_block0, asset_scope="crypto")
    m1, r1 = resolve_primary_rotation_model(healthy_q, now_ts=t_block1, asset_scope="crypto")
    m2, _ = resolve_primary_rotation_model(healthy_q, now_ts=t_block2, asset_scope="crypto")
    assert m0 == "claude_code:opus" and "rotation_block_12h" in r0
    assert m1 == "gemini-4-neon-high" and "rotation_block_12h" in r1
    assert m2 == "claude_code:opus"

    # 2. Equities uses >=24h block so US RTH (always 14:30-21:00 UTC) rotates cleanly across trading days
    eq_day0_pm = 20000.0 * 86400.0 + 16.0 * 3600.0
    eq_day1_pm = 20001.0 * 86400.0 + 16.0 * 3600.0
    eq_m0, _ = resolve_primary_rotation_model(healthy_q, now_ts=eq_day0_pm, asset_scope="equities")
    eq_m1, _ = resolve_primary_rotation_model(healthy_q, now_ts=eq_day1_pm, asset_scope="equities")
    assert eq_m0 == "claude_code:opus"
    assert eq_m1 == "gemini-4-neon-high"

    # 3. Active AI order or active AI trade plan holds owning slot sticky across 12h boundary (zero conflict)
    ps_ai_order = {"open_limit_orders": [{"actor": "AI", "symbol": "BTCUSDC", "side": "BUY"}]}
    ps_bot_only = {"open_limit_orders": [{"actor": "BOT", "symbol": "BTCUSDC", "side": "BUY"}]}
    ps_ai_plan = {"active_ai_trade_plans": [{"venue": "binance", "symbol": "HYPEUSDC", "order_state": "FILLED"}]}
    assert has_active_ai_trade_ownership(ps_ai_order) == (True, "open_ai_order")
    assert has_active_ai_trade_ownership(ps_bot_only) == (False, "")
    assert has_active_ai_trade_ownership(ps_ai_plan) == (True, "active_ai_trade_plan")

    # Even if prior turn escalated to claude-fable-5-2, stickiness maps back to claude_code:opus slot
    m_sticky_cc, r_sticky_cc = resolve_primary_rotation_model(
        healthy_q,
        now_ts=t_block1,
        asset_scope="crypto",
        prev_model_used="claude_code:claude-fable-5-2",
        portfolio_summary=ps_ai_order,
    )
    assert m_sticky_cc == "claude_code:opus" and "rotation_sticky" in r_sticky_cc

    # Deterministic BOT orders never block AI rotation
    m_bot_free, _ = resolve_primary_rotation_model(
        healthy_q,
        now_ts=t_block1,
        asset_scope="crypto",
        prev_model_used="claude_code:opus",
        portfolio_summary=ps_bot_only,
    )
    assert m_bot_free == "gemini-4-neon-high"

    # Reverse stickiness: Gemini slot held across boundary when AI trade plan is active (even after xhigh turn)
    m_sticky_gem, r_sticky_gem = resolve_primary_rotation_model(
        healthy_q,
        now_ts=t_block2,
        asset_scope="crypto",
        prev_model_used="gemini-4-neon-xhigh",
        portfolio_summary=ps_ai_plan,
    )
    assert m_sticky_gem == "gemini-4-neon-high" and "rotation_sticky" in r_sticky_gem

    # 4. Extreme triggers escalate within the active slot's own family
    m_ext_cc, r_ext_cc = resolve_primary_rotation_model(
        healthy_q, now_ts=t_block0, asset_scope="crypto", escalate_extreme=True
    )
    m_ext_gem, r_ext_gem = resolve_primary_rotation_model(
        healthy_q, now_ts=t_block1, asset_scope="crypto", escalate_extreme=True
    )
    assert m_ext_cc == "claude_code:claude-fable-5-2" and r_ext_cc.endswith("+extreme")
    assert m_ext_gem == "gemini-4-neon-xhigh" and r_ext_gem.endswith("+extreme")

    # 5. Unhealthy slot automatically fails over to healthy sibling primary
    low_agy_q = {
        "available_credits": 0.0,
        "buckets": {"gemini-4-neon-high": 0.05, "gemini-4-neon-xhigh": 0.05},
        "runtime_exhausted": {},
    }
    m_fo_cc, r_fo_cc = resolve_primary_rotation_model(low_agy_q, now_ts=t_block1, asset_scope="crypto")
    assert m_fo_cc == "claude_code:opus" and "rotation_failover" in r_fo_cc

    LlmClient.record_external_transport_failure("claude_code", "opus", "usage limit reached, resets in 4h")
    m_fo_gem, r_fo_gem = resolve_primary_rotation_model(healthy_q, now_ts=t_block0, asset_scope="crypto")
    assert m_fo_gem == "gemini-4-neon-high" and "rotation_failover" in r_fo_gem
    # Both slots unhealthy -> returns (None, "rotation_all_slots_unhealthy") so caller falls through to qwen/agy
    m_both_bad, r_both_bad = resolve_primary_rotation_model(low_agy_q, now_ts=t_block0, asset_scope="crypto")
    assert m_both_bad is None and r_both_bad == "rotation_all_slots_unhealthy"
    LlmClient.record_external_transport_success("claude_code")

    # 6. End-to-end reconciler integration (honors sticky trade lock + Web UI stateful bypass)
    captured: list[tuple[str, str | None, bool | None]] = []

    class _MockRotAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = ("gemini-4-neon-medium", "gemini-4-carbon-medium", "claude-sonnet-5-5-medium")
        last_model_used = ""

        def query_json(self, prompt, **kwargs):
            captured.append((kwargs.get("topic_key"), kwargs.get("model"), kwargs.get("allow_cli_fallback")))
            self.last_model_used = kwargs.get("model") or self.model
            return {"summary": "HOLD", "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.0, "thesis": "flat"}]}

    sys_dir = tmp_path / "cachedb" / "llm"
    sys_dir.mkdir(parents=True, exist_ok=True)
    (sys_dir / "llm_quota_status.json").write_text(json.dumps(healthy_q), encoding="utf-8")

    rec = AutonomousAIReconciler(
        workspace_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cachedb"),
        mode="shadow",
        gemini_auditor=_MockRotAuditor(),
        notify_enabled=False,
    )
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    s_b1_free = SimpleNamespace(
        evaluated_at_ts=t_block1,
        prices_and_trends={"BTCUSDC": {"price": 70000.0}},
        portfolio_summary={"positions": []},
        microstructure={},
        geopolitical_threat={},
        sentiment_advisor={},
        source_timestamps={},
    )
    s_b1_sticky = SimpleNamespace(
        evaluated_at_ts=t_block1,
        prices_and_trends={"BTCUSDC": {"price": 70000.0}},
        portfolio_summary={"positions": [], "active_ai_trade_plans": ps_ai_plan["active_ai_trade_plans"]},
        microstructure={},
        geopolitical_threat={},
        sentiment_advisor={},
        source_timestamps={},
    )
    rec.synthesize_and_diagnose(
        s_b1_sticky, logs, topic_key="auto_cryptotrade_executor", prev_model_used="claude_code:opus"
    )
    assert captured[-1] == ("auto_cryptotrade_executor", "claude_code:opus", True)

    rec.synthesize_and_diagnose(
        s_b1_free, logs, topic_key="auto_cryptotrade_executor", prev_model_used="claude_code:opus"
    )
    assert captured[-1] == ("auto_cryptotrade_executor", "gemini-4-neon-high", None)

    rec.synthesize_and_diagnose(
        s_b1_free, logs, topic_key="auto_cryptotrade_executor", extreme_escalation=True, prev_model_used="gemini-4-neon-high"
    )
    assert captured[-1] == ("auto_cryptotrade_executor", "gemini-4-neon-xhigh", None)

    # Pending Web UI turn bypasses rotation and stays on stateful AGY thread
    s_b0 = SimpleNamespace(**{**s_b1_free.__dict__, "evaluated_at_ts": t_block0})
    rec.synthesize_and_diagnose(s_b0, logs, topic_key="auto_cryptotrade_executor", ui_turn_pending=True)
    assert captured[-1][1] in (None, "gemini-4-neon-medium", "gemini-4-neon-high")


def test_rotation_fill_model_takes_dead_primary_blocks(dual_transport_env, monkeypatch):
    """qwen fill takes the unavailable primary's 12h block; the healthy primary keeps its own blocks.

    Both primaries down -> fill serves 24/7; fill also down -> sibling failover; all down -> None.
    Zero-conflict stickiness is preserved for primary owners and extended to a fill model that
    opened an AI trade.
    """
    from intelligence.sentiment.llm_quota_router import resolve_primary_rotation_model

    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "")
    monkeypatch.setenv("CLAUDE_CODE_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_MODELS", "claude_code:opus,gemini-4-neon-medium")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_BLOCK_HOURS", "12")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_FILL_MODEL", "qwen_cli:qwen4-max")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)

    t_block0 = 40000.0 * 43200.0 + 600.0  # even block -> claude_code:opus scheduled
    t_block1 = 40001.0 * 43200.0 + 600.0  # odd block  -> gemini-4-neon-medium scheduled
    future = time.time() + 86400.0

    def _snap(*, neon=0.80, claude_dead=False, qwen_dead=False):
        rt_ex = {}
        if claude_dead:
            rt_ex["claude_code:opus"] = future
        if qwen_dead:
            rt_ex["qwen_cli:qwen4-max"] = future
        return {
            "available_credits": 0.0,
            "buckets": {"gemini-4-neon-medium": neon},
            "runtime_exhausted": rt_ex,
            "external_transport_health": {},
            "transport_quotas": {},
        }

    kw = dict(
        rotation_models="claude_code:opus,gemini-4-neon-medium",
        block_hours=12.0,
        sticky_active_trade=False,
    )

    # neon dead: its block goes to the qwen fill; claude keeps its own block (interleaved 12h).
    s = _snap(neon=0.0)
    m0, r0 = resolve_primary_rotation_model(s, now_ts=t_block0, **kw)
    m1, r1 = resolve_primary_rotation_model(s, now_ts=t_block1, **kw)
    assert m0 == "claude_code:opus" and "rotation_block" in r0
    assert m1 == "qwen_cli:qwen4-max"
    assert r1 == "rotation_fill(gemini-4-neon-medium->qwen_cli:qwen4-max)"

    # Extreme escalation on a fill block stays on the fill model (qwen has no extreme variant).
    m, r = resolve_primary_rotation_model(s, now_ts=t_block1, escalate_extreme=True, **kw)
    assert m == "qwen_cli:qwen4-max" and "+extreme" not in r

    # Both primaries dead -> qwen 24/7 (every block).
    s_both = _snap(neon=0.0, claude_dead=True)
    for t in (t_block0, t_block1):
        m, r = resolve_primary_rotation_model(s_both, now_ts=t, **kw)
        assert m == "qwen_cli:qwen4-max" and "rotation_fill" in r

    # qwen also down -> sibling primary failover (claude serves both blocks).
    s_noq = _snap(neon=0.0, qwen_dead=True)
    m, r = resolve_primary_rotation_model(s_noq, now_ts=t_block1, **kw)
    assert m == "claude_code:opus" and "rotation_failover" in r

    # All three down -> rotation reports all unhealthy (caller falls through to the per-call chain).
    s_all = _snap(neon=0.0, claude_dead=True, qwen_dead=True)
    m, r = resolve_primary_rotation_model(s_all, now_ts=t_block1, **kw)
    assert m is None and r == "rotation_all_slots_unhealthy"

    # Fill disabled -> legacy sibling failover.
    m, r = resolve_primary_rotation_model(s, now_ts=t_block1, fill_model="", **kw)
    assert m == "claude_code:opus" and "rotation_failover" in r

    # Zero-conflict: a healthy primary owning an AI trade keeps the block even when the scheduled
    # dead slot would otherwise go to the qwen fill.
    ps_ai = {"open_limit_orders": [{"actor": "AI", "symbol": "ARBUSDC", "side": "BUY"}]}
    sticky_kw = dict(rotation_models="claude_code:opus,gemini-4-neon-medium", block_hours=12.0, sticky_active_trade=True)
    m, r = resolve_primary_rotation_model(
        s, now_ts=t_block1, prev_model_used="claude_code:opus", portfolio_summary=ps_ai, **sticky_kw
    )
    assert m == "claude_code:opus" and "rotation_sticky" in r

    # A qwen fill that opened an AI trade stays sticky while healthy (owner keeps managing its trade).
    m, r = resolve_primary_rotation_model(
        _snap(neon=0.80), now_ts=t_block0, prev_model_used="qwen_cli:qwen4-max", portfolio_summary=ps_ai, **sticky_kw
    )
    assert m == "qwen_cli:qwen4-max"
    assert r == "rotation_sticky(qwen_cli:qwen4-max;open_ai_order)"


def test_three_tier_effort_scaling_and_daily_repair_rotation(dual_transport_env, tmp_path, monkeypatch):
    """Verify 3-tier effort scaling (calm=medium, high=high, extreme=xhigh/fable) and 24h auto_technical_repair rotation (AGY xhigh <-> Fable max)."""
    from intelligence.sentiment.llm_quota_router import resolve_primary_rotation_model
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler, LogEventSummary

    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "")
    monkeypatch.setenv("CLAUDE_CODE_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_MODELS", "claude_code:opus,gemini-4-neon-medium")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_BLOCK_HOURS", "12")
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR", "gemini-4-neon-xhigh")
    monkeypatch.setenv("LLM_TOPIC_ROTATION_MODELS_AUTO_TECHNICAL_REPAIR", "gemini-4-neon-xhigh,claude_code:claude-fable-5-2")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)

    healthy_q = {
        "available_credits": 0.0,
        "buckets": {
            "gemini-4-neon-medium": 0.80,
            "gemini-4-neon-high": 0.80,
            "gemini-4-neon-xhigh": 0.80,
        },
        "runtime_exhausted": {},
    }
    t_block0 = 40000.0 * 43200.0 + 600.0  # claude_code:opus
    t_block1 = 40001.0 * 43200.0 + 600.0  # gemini-4-neon-medium

    # 1. Gemini Neon slot scales across medium (calm) -> high (high-signal) -> xhigh (extreme)
    assert resolve_primary_rotation_model(healthy_q, now_ts=t_block1, asset_scope="crypto")[0] == "gemini-4-neon-medium"
    m_hi, r_hi = resolve_primary_rotation_model(
        healthy_q, now_ts=t_block1, asset_scope="crypto", escalate_high_effort=True
    )
    assert m_hi == "gemini-4-neon-high" and r_hi.endswith("+high")
    m_xh, r_xh = resolve_primary_rotation_model(
        healthy_q, now_ts=t_block1, asset_scope="crypto", escalate_high_effort=True, escalate_extreme=True
    )
    assert m_xh == "gemini-4-neon-xhigh" and r_xh.endswith("+extreme")

    # 2. Claude Code CLI receives exact --effort flags: calm=medium, high=high, extreme=fable+xhigh
    client, calls, _ = _wire_client(monkeypatch, qwen="ok", claude="ok", agy="ok")
    client.query_text("calm", model="claude_code:opus", topic_key="auto_cryptotrade_executor", allow_cli_fallback=True)
    argv_calm = calls["claude"][-1]
    assert argv_calm[argv_calm.index("--model") + 1] == "opus"
    assert argv_calm[argv_calm.index("--effort") + 1] == "medium"

    client.query_text(
        "high-signal",
        model="claude_code:opus",
        topic_key="auto_cryptotrade_executor",
        allow_cli_fallback=True,
        escalate_high_effort=True,
    )
    argv_high = calls["claude"][-1]
    assert argv_high[argv_high.index("--model") + 1] == "opus"
    assert argv_high[argv_high.index("--effort") + 1] == "high"

    client.query_text(
        "extreme",
        model="claude_code:claude-fable-5-2",
        topic_key="auto_cryptotrade_executor",
        allow_cli_fallback=True,
        escalate_high_effort=True,
        escalate_xhigh=True,
    )
    argv_ext = calls["claude"][-1]
    assert argv_ext[argv_ext.index("--model") + 1] == "claude-fable-5-2"
    assert argv_ext[argv_ext.index("--effort") + 1] == "xhigh"

    # 3. auto_technical_repair alternates every 24h between AGY gemini-4-neon-xhigh and Claude Code claude-fable-5-2 (--effort max)
    day0 = 20000.0 * 86400.0 + 3.5 * 3600.0
    day1 = 20001.0 * 86400.0 + 3.5 * 3600.0
    captured: list[tuple[str, str | None, bool | None]] = []

    class _MockRepAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = ("gemini-4-neon-medium",)
        last_model_used = ""

        def query_json(self, prompt, **kwargs):
            captured.append((kwargs.get("topic_key"), kwargs.get("model"), kwargs.get("allow_cli_fallback")))
            self.last_model_used = kwargs.get("model") or self.model
            return {"summary": "OK"}

    sys_dir = tmp_path / "cachedb" / "llm"
    sys_dir.mkdir(parents=True, exist_ok=True)
    (sys_dir / "llm_quota_status.json").write_text(json.dumps(healthy_q), encoding="utf-8")

    rec = AutonomousAIReconciler(
        workspace_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cachedb"),
        mode="shadow",
        gemini_auditor=_MockRepAuditor(),
        notify_enabled=False,
    )
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot

    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    s_day0 = TelemetrySensorSnapshot(evaluated_at_ts=day0)
    s_day1 = TelemetrySensorSnapshot(evaluated_at_ts=day1)
    rec.synthesize_and_diagnose(s_day0, logs, topic_key="auto_technical_repair")
    assert captured[-1] == ("auto_technical_repair", "gemini-4-neon-xhigh", None)

    rec.synthesize_and_diagnose(s_day1, logs, topic_key="auto_technical_repair")
    assert captured[-1] == ("auto_technical_repair", "claude_code:claude-fable-5-2", True)

    # 4. On Claude Fable repair night: runs --effort max with read-only tools, and falls back to AGY xhigh BEFORE qwen_cli
    client_rep, calls_rep, _ = _wire_client(monkeypatch, qwen="ok", claude="ok", agy="ok")
    out_ok = client_rep.query_text(
        "nightly audit",
        model="claude_code:claude-fable-5-2",
        topic_key="auto_technical_repair",
        allow_cli_fallback=True,
    )
    assert out_ok == '{"ok":"claude"}'
    argv_rep = calls_rep["claude"][-1]
    assert argv_rep[argv_rep.index("--model") + 1] == "claude-fable-5-2"
    assert argv_rep[argv_rep.index("--effort") + 1] == "max"
    assert argv_rep[argv_rep.index("--permission-mode") + 1] == "plan"

    client_fail, calls_fail, _ = _wire_client(monkeypatch, qwen="ok", claude="fail", agy="ok")
    out_fb = client_fail.query_text(
        "nightly audit fail",
        model="claude_code:claude-fable-5-2",
        topic_key="auto_technical_repair",
        allow_cli_fallback=True,
    )
    assert out_fb == '{"ok":"agy"}'
    assert calls_fail["qwen"] == []
    assert calls_fail["agy"] == ["gemini-4-neon-xhigh"]


@llm_transport_doubles("cli")
def test_long_running_30m_timeout_policy_across_topics_xhigh_and_transports(dual_transport_env, tmp_path, monkeypatch):
    """Verify 30m (1800s) timeouts for long-running topics and xhigh/max calls vs 240s for latency-critical paths."""
    from core.llm_topics import (
        is_xhigh_effort_call,
        resolve_llm_call_timeout_sec,
        resolve_llm_hard_timeout_sec,
        topic_spec,
    )
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
    from intelligence.sentiment.llm_client import query_topic_json
    from orchestratorOS.agy import topics as agy_topics
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler, LogEventSummary

    monkeypatch.setenv("LLM_DEFAULT_TIMEOUT_SEC", "240")
    monkeypatch.setenv("LLM_LONG_RUNNING_TIMEOUT_SEC", "1800")
    monkeypatch.setenv("LLM_SOFT_TIMEOUT_EXTEND_MULT", "3.0")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "")
    monkeypatch.setenv("CLAUDE_CODE_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_MODELS", "claude_code:opus,gemini-4-neon-medium")
    monkeypatch.setenv("LLM_PRIMARY_ROTATION_BLOCK_HOURS", "12")
    monkeypatch.setenv("LLM_TOPIC_MODEL_AUTO_TECHNICAL_REPAIR", "gemini-4-neon-xhigh")
    monkeypatch.setenv("LLM_TOPIC_ROTATION_MODELS_AUTO_TECHNICAL_REPAIR", "gemini-4-neon-xhigh,claude_code:claude-fable-5-2")
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_CRYPTOTRADE_EXECUTOR", raising=False)
    monkeypatch.delenv("LLM_TOPIC_MODEL_AUTO_SHARETRADE_EXECUTOR", raising=False)

    # 1. SSOT topic tiering & xhigh/max effort detection
    for long_key in ("auto_technical_repair", "macro_sentiment", "macro_geopolitical"):
        sp = topic_spec(long_key)
        assert sp.long_running is True
        assert sp.default_timeout_sec == pytest.approx(1800.0)
        assert sp.hard_timeout_sec == pytest.approx(1800.0)
        assert resolve_llm_call_timeout_sec(long_key) == pytest.approx(1800.0)

    for short_key in ("auto_cryptotrade_executor", "auto_sharetrade_executor", "guard_high_stake", "guard_post_stop"):
        sp = topic_spec(short_key)
        assert sp.long_running is False
        assert sp.default_timeout_sec == pytest.approx(240.0)
        assert sp.hard_timeout_sec == pytest.approx(720.0)
        assert resolve_llm_call_timeout_sec(short_key) == pytest.approx(240.0)

    assert is_xhigh_effort_call(model="gemini-4-neon-xhigh") is True
    assert is_xhigh_effort_call(effort="xhigh") is True
    assert is_xhigh_effort_call(effort="max") is True
    assert is_xhigh_effort_call(escalate_xhigh=True) is True
    assert is_xhigh_effort_call(model="gemini-4-neon-high", effort="high") is False
    assert resolve_llm_call_timeout_sec("auto_cryptotrade_executor", model="gemini-4-neon-xhigh") == pytest.approx(1800.0)
    assert resolve_llm_call_timeout_sec("auto_sharetrade_executor", model="claude_code:claude-fable-5-2", escalate_xhigh=True) == pytest.approx(1800.0)
    assert resolve_llm_hard_timeout_sec(1800.0, long_running=True) == pytest.approx(1800.0)
    assert resolve_llm_hard_timeout_sec(240.0, long_running=False) == pytest.approx(720.0)

    # 2. Reconciler passes 1800s for repair (both AGY & Claude nights) and xhigh trading escalations, 240s for calm/high
    healthy_q = {
        "available_credits": 0.0,
        "buckets": {"gemini-4-neon-medium": 0.80, "gemini-4-neon-high": 0.80, "gemini-4-neon-xhigh": 0.80},
        "runtime_exhausted": {},
    }
    sys_dir = tmp_path / "cachedb" / "llm"
    sys_dir.mkdir(parents=True, exist_ok=True)
    (sys_dir / "llm_quota_status.json").write_text(json.dumps(healthy_q), encoding="utf-8")

    captured: list[tuple[str | None, str | None, float | None]] = []

    class _MockTimeoutAuditor:
        _explicit_model = False
        model = "gemini-4-neon-medium"
        fallback_models = ("gemini-4-neon-medium",)
        last_model_used = ""

        def query_json(self, prompt, **kwargs):
            captured.append((kwargs.get("topic_key"), kwargs.get("model"), kwargs.get("timeout_sec")))
            self.last_model_used = kwargs.get("model") or self.model
            return {"summary": "OK", "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.0, "thesis": "flat"}]}

    rec = AutonomousAIReconciler(
        workspace_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cachedb"),
        mode="shadow",
        gemini_auditor=_MockTimeoutAuditor(),
        notify_enabled=False,
    )
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    t_block0 = 40000.0 * 43200.0 + 600.0  # claude_code:opus
    t_block1 = 40001.0 * 43200.0 + 600.0  # gemini-4-neon-medium
    day0 = 20000.0 * 86400.0 + 3.5 * 3600.0
    day1 = 20001.0 * 86400.0 + 3.5 * 3600.0

    rec.synthesize_and_diagnose(TelemetrySensorSnapshot(evaluated_at_ts=day0), logs, topic_key="auto_technical_repair")
    assert captured[-1] == ("auto_technical_repair", "gemini-4-neon-xhigh", 1800.0)
    rec.synthesize_and_diagnose(TelemetrySensorSnapshot(evaluated_at_ts=day1), logs, topic_key="auto_technical_repair")
    assert captured[-1] == ("auto_technical_repair", "claude_code:claude-fable-5-2", 1800.0)

    s_cc = SimpleNamespace(
        evaluated_at_ts=t_block0,
        prices_and_trends={"BTCUSDC": {"price": 70000.0}},
        portfolio_summary={"positions": []},
        microstructure={},
        geopolitical_threat={},
        sentiment_advisor={},
        source_timestamps={},
    )
    s_agy = SimpleNamespace(**{**s_cc.__dict__, "evaluated_at_ts": t_block1})
    rec.synthesize_and_diagnose(s_cc, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=False, extreme_escalation=False)
    assert captured[-1] == ("auto_cryptotrade_executor", "claude_code:opus", 240.0)
    rec.synthesize_and_diagnose(s_cc, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, extreme_escalation=False)
    assert captured[-1] == ("auto_cryptotrade_executor", "claude_code:opus", 240.0)
    rec.synthesize_and_diagnose(s_cc, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, extreme_escalation=True)
    assert captured[-1] == ("auto_cryptotrade_executor", "claude_code:claude-fable-5-2", 1800.0)
    rec.synthesize_and_diagnose(s_agy, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, extreme_escalation=False)
    assert captured[-1] == ("auto_cryptotrade_executor", "gemini-4-neon-high", 240.0)
    rec.synthesize_and_diagnose(s_agy, logs, topic_key="auto_cryptotrade_executor", escalate_high_effort=True, extreme_escalation=True)
    assert captured[-1] == ("auto_cryptotrade_executor", "gemini-4-neon-xhigh", 1800.0)

    # 3. End-to-end headless Claude Code + AGY CLI subprocess timeout propagation
    seen_timeouts: list[tuple[str, float]] = []
    cli = LlmClient(cli_path="/bin/sh", model="gemini-4-neon-medium", fallback_models=("gemini-4-neon-medium",))
    cli._explicit_model = False

    def _spy_run(argv, **kwargs):
        prog = os.path.basename(str(argv[0]))
        seen_timeouts.append((prog, float(kwargs.get("timeout", -1.0))))
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({"type": "result", "is_error": False, "result": '{"decision":"HOLD"}'}), "",
        )

    monkeypatch.setattr(gc_mod.subprocess, "run", _spy_run)
    assert query_topic_json(cli, "macro_sentiment", "synthesize macro") == {"decision": "HOLD"}
    assert seen_timeouts[-1] == ("claude", 1800.0)
    assert query_topic_json(cli, "macro_geopolitical", "assess headlines") == {"decision": "HOLD"}
    assert seen_timeouts[-1] == ("claude", 1800.0)
    assert query_topic_json(cli, "guard_high_stake", "vet large buy") == {"decision": "HOLD"}
    assert seen_timeouts[-1] == ("claude", 240.0)
    assert query_topic_json(cli, "auto_cryptotrade_executor", "calm tick") == {"decision": "HOLD"}
    assert seen_timeouts[-1] == ("claude", 240.0)
    assert query_topic_json(
        cli, "auto_cryptotrade_executor", "extreme tick", model="claude_code:claude-fable-5-2", escalate_xhigh=True
    ) == {"decision": "HOLD"}
    assert seen_timeouts[-1] == ("claude", 1800.0)
    assert query_topic_json(
        cli, "auto_technical_repair", "nightly sre", model="claude_code:claude-fable-5-2"
    ) == {"decision": "HOLD"}
    assert seen_timeouts[-1] == ("claude", 1800.0)

    # 4. AGY _execute_cli caps soft-extend at long-running timeout (exact 1800s, never 5400s) while keeping 240s -> 720s
    bot_base = tmp_path / "agy_bot_base"
    bot_base.mkdir()
    soft_extend_calls: list[tuple[float, float]] = []
    direct_run_timeouts: list[float] = []

    def _spy_soft_extend(cmd, *, soft_timeout, extend_mult, **_kw):
        soft_extend_calls.append((soft_timeout, extend_mult))
        return subprocess.CompletedProcess(cmd, 0, '{"response":"ok"}', ""), False

    def _spy_direct_run(cmd, **kw):
        direct_run_timeouts.append(float(kw.get("timeout", -1.0)))
        return subprocess.CompletedProcess(cmd, 0, '{"response":"ok"}', "")

    monkeypatch.setattr(cli, "_run_subprocess_with_soft_extend", _spy_soft_extend)
    monkeypatch.setattr(gc_mod.subprocess, "run", _spy_direct_run)

    cli._execute_cli("cid-1", "long prompt", 1800.0, "gemini-4-neon-xhigh", str(bot_base), {}, allow_soft_extend=True)
    assert soft_extend_calls == []
    assert direct_run_timeouts == [1800.0]

    cli._execute_cli("cid-1", "short prompt", 240.0, "gemini-4-neon-medium", str(bot_base), {}, allow_soft_extend=True)
    assert soft_extend_calls == [(240.0, 3.0)]

    # 5. /compact after an xhigh crypto turn stays on the topic's base 240s budget (never holds 6m lock for an extra 30m)
    compact_timeouts: list[float] = []
    monkeypatch.setattr(
        cli,
        "_execute_cli",
        lambda resume, text, call_timeout, cli_model, *a, **kw: (
            compact_timeouts.append(call_timeout),
            subprocess.CompletedProcess(["agy-bot"], 0, json.dumps({"response": "COMPACT_OK", "conversation_id": resume}), ""),
        )[1],
    )
    monkeypatch.setattr(gc_mod, "snapshot_conversation_state", lambda *_a, **_k: None)
    monkeypatch.setattr(gc_mod, "record_topic_turn", lambda **kw: None)
    cli._finalize_topic_turn(
        topic_key="auto_cryptotrade_executor",
        session=agy_topics.TopicSession("cid-xh", "", True),
        turn_cid="cid-xh",
        output='{"decision":"HOLD"}',
        replaced_conversation=False,
        timeout_sec=1800.0,
        models_to_try=["gemini-4-neon-xhigh"],
        attempt_idx=0,
        enable_pre_quota=False,
        bot_cli_base=str(bot_base),
        run_env={},
        include_repo_rules=False,
        topic_lock=None,
        effective_model_used="gemini-4-neon-xhigh",
    )
    assert compact_timeouts == [240.0]


def test_fable_limit_error_extraction_and_classification():
    """Claude CLI error results carry the human message in ``result`` and the code in ``api_error`` (no ``error`` field)."""
    payload = {
        "type": "result",
        "is_error": True,
        "subtype": "success",
        "api_error": "usage_limit_reached",
        "api_error_status": 429,
        "result": (
            "You've hit your Fable limit · resets Dec 12, 5pm (Europe/Bucharest). "
            "Switch to another model, or manage usage credits at https://claude.ai/settings/usage, to continue."
        ),
    }
    text, detail = extract_claude_code_text(json.dumps(payload))
    assert text is None
    assert detail.startswith("usage_limit_reached: You've hit your Fable limit")
    assert classify_claude_code_failure(detail) == "quota_exhausted"

    # Explicit error.message wins over result; the api_error code stays prefixed for classification.
    _, detail2 = extract_claude_code_text(json.dumps({
        "type": "result", "is_error": True,
        "error": {"message": "Please run /login"}, "result": "ignored", "api_error": "usage_limit_reached",
    }))
    assert detail2 == "usage_limit_reached: Please run /login"

    # Legacy subtype fallback stays intact when no message is present anywhere.
    _, detail3 = extract_claude_code_text(json.dumps({
        "type": "result", "is_error": True, "subtype": "error_during_execution",
    }))
    assert detail3 == "error_during_execution"


def test_calendar_reset_hint_parsing():
    import datetime as dt

    from intelligence.sentiment.llm_transport_base import (
        MAX_QUOTA_RESET_COOLDOWN_SEC,
        parse_quota_reset_cooldown_sec,
    )

    now = dt.datetime(2026, 12, 10, 19, 0, tzinfo=dt.timezone.utc).timestamp()
    detail = (
        "usage_limit_reached: You've hit your Fable limit · resets Dec 12, 5pm (Europe/Bucharest). "
        "Switch to another model."
    )
    # Dec 12 17:00 Europe/Bucharest == 15:00 UTC -> 44h remaining.
    assert parse_quota_reset_cooldown_sec(detail, now_ts=now) == pytest.approx(44 * 3600.0, abs=2.0)

    # Year rollover when the calendar date has already passed this year.
    now_eoy = dt.datetime(2026, 12, 30, 10, 0, tzinfo=dt.timezone.utc).timestamp()
    expected = dt.datetime(2027, 1, 2, 7, 0, tzinfo=dt.timezone.utc).timestamp() - now_eoy
    assert parse_quota_reset_cooldown_sec("resets Jan 2, 9am (Europe/Bucharest)", now_ts=now_eoy) == pytest.approx(expected, abs=2.0)

    # Unknown timezone falls back to host-local interpretation; still a bounded positive horizon.
    local = parse_quota_reset_cooldown_sec("resets Dec 12, 5pm (Not/AZone)", now_ts=now)
    assert local is not None and 0.0 < local <= MAX_QUOTA_RESET_COOLDOWN_SEC

    # Horizons beyond the max clamp; garbage month yields None.
    far_now = dt.datetime(2026, 12, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp()
    assert parse_quota_reset_cooldown_sec("resets Dec 12, 5pm (Europe/Bucharest)", now_ts=far_now) == MAX_QUOTA_RESET_COOLDOWN_SEC
    assert parse_quota_reset_cooldown_sec("resets Foober 32, 99pm", now_ts=now) is None


def test_model_scoped_fable_exhaustion_skips_extreme_only(dual_transport_env, monkeypatch):
    """An exhausted extreme variant is skipped model-scoped: opus keeps serving, rotation stays on the base slot."""
    from cachepaths import LLM_QUOTA_STATUS_FILENAME, cache_path
    from intelligence.sentiment.llm_quota_router import (
        resolve_primary_rotation_model,
        resolve_transport_extreme_model,
    )
    from state_io import read_json_dict

    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")
    monkeypatch.setenv("CLAUDE_CODE_PRIMARY_TOPICS", "all")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "")

    now = time.time()
    detail = "usage_limit_reached: You've hit your Fable limit. Resets in 44 hours."
    assert LlmClient.record_external_transport_failure("claude_code", "claude-fable-5-2", detail, now_ts=now) is True
    disk = read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})
    assert disk["runtime_exhausted"]["claude_code:claude-fable-5-2"] == pytest.approx(now + 44 * 3600.0, abs=2.0)
    # Model-scoped exhaustion must NOT write transport-wide gating state.
    assert "claude_code" not in (disk.get("external_transport_health") or {})
    assert "claude_code" not in (disk.get("transport_quotas") or {})

    # Siblings keep serving: transport not gated, opus remains primary/fallback, extreme variant skipped.
    assert LlmClient.external_transport_failure_active("claude_code", now_ts=now + 60.0) is False
    assert resolve_claude_code_fallback_model() == "claude_code:opus"
    assert resolve_transport_extreme_model("claude_code") == ""

    # Rotation extreme escalation stays on the base slot instead of retrying the dead variant.
    snap = read_json_dict(cache_path(LLM_QUOTA_STATUS_FILENAME), default={})
    rot_now = (int(now // 43200) // 2) * 2 * 43200 + 3600.0  # even 12h block -> scheduled slot claude_code:opus
    rot_kw = dict(
        rotation_models="claude_code:opus,gemini-4-neon-medium",
        block_hours=12.0,
        sticky_active_trade=False,
        now_ts=rot_now,
        escalate_extreme=True,
    )
    model, reason = resolve_primary_rotation_model(snap, **rot_kw)
    assert model == "claude_code:opus" and "+extreme" not in reason

    # Control: with a clean snapshot the same rotation escalates to the extreme variant.
    clean_snap = {"available_credits": 0.0, "buckets": {}, "transport_quotas": {}}
    model2, reason2 = resolve_primary_rotation_model(clean_snap, **rot_kw)
    assert model2 == "claude_code:claude-fable-5-2" and reason2.endswith("+extreme")

    # One alert per exhaustion event; repeat failures while exhausted do not spam.
    assert len(dual_transport_env.alerts) == 1
    title, msg = dual_transport_env.alerts[0]
    assert "Model Quota Exhausted" in title and "claude-fable-5-2" in title
    assert "keep serving" in msg
    LlmClient.record_external_transport_failure("claude_code", "claude-fable-5-2", detail, now_ts=now + 60.0)
    assert len(dual_transport_env.alerts) == 1


def test_model_exhaustion_expires_after_reset(dual_transport_env, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")
    from intelligence.sentiment.llm_quota_router import resolve_transport_extreme_model

    LlmClient.record_external_transport_failure(
        "claude_code", "claude-fable-5-2", "usage_limit_reached: Resets in 90 seconds.",
        now_ts=time.time() - 200.0,
    )
    assert resolve_transport_extreme_model("claude_code") == "claude_code:claude-fable-5-2"


def test_all_models_exhausted_gates_transport_and_steps_to_qwen(dual_transport_env, monkeypatch):
    from intelligence.sentiment.llm_quota_router import resolve_secondary_external_fallback

    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    monkeypatch.setenv("QWEN_CLI_PRIMARY_TOPICS", "all")
    now = time.time()
    for slug in ("opus", "sonnet"):
        assert LlmClient.record_external_transport_failure(
            "claude_code", slug, "usage limit reached. Resets in 4 hours.", now_ts=now
        ) is True
    assert LlmClient.external_transport_failure_active("claude_code", now_ts=now + 60.0) is True
    assert resolve_claude_code_fallback_model() == ""
    assert resolve_secondary_external_fallback("claude_code") == ("qwen_cli", "qwen_cli:qwen4-max")
    assert LlmClient.external_transport_failure_active("qwen_cli", now_ts=now + 60.0) is False


@llm_transport_doubles("cli")
def test_qwen_rescue_precedes_same_subscription_sonnet(dual_transport_env, monkeypatch):
    """opus quota failure -> cross-account qwen rescue BEFORE the same-subscription sonnet sibling."""
    monkeypatch.setenv("CLAUDE_CODE_MODELS", "opus,sonnet")
    calls = {"claude": [], "qwen": []}
    behavior = {"qwen": "ok"}

    def _fake_run(argv, **kw):
        prog = os.path.basename(str(argv[0]))
        model = argv[argv.index("--model") + 1] if "--model" in argv else ""
        if prog == "claude":
            calls["claude"].append(model)
            if model == "opus":
                return subprocess.CompletedProcess(argv, 0, json.dumps({
                    "type": "result", "is_error": True,
                    "error": {"message": "usage limit reached. Resets in 4 hours."},
                }), "")
            return subprocess.CompletedProcess(argv, 0, json.dumps({
                "type": "result", "is_error": False, "result": '{"ok":"claude-sonnet"}',
            }), "")
        if prog == "qwen":
            calls["qwen"].append(model)
            if behavior["qwen"] != "ok":
                return subprocess.CompletedProcess(argv, 0, json.dumps([
                    {"type": "result", "is_error": True, "error": {"message": "session_changed"}},
                ]), "")
            return subprocess.CompletedProcess(argv, 0, json.dumps([
                {"type": "result", "is_error": False, "result": '{"ok":"qwen"}'},
            ]), "")
        raise AssertionError(f"Unexpected subprocess command: {argv}")

    monkeypatch.setattr(gc_mod.subprocess, "run", _fake_run)
    client = LlmClient(cli_path="/bin/sh", model="gemini-4-neon-medium", fallback_models=("gemini-4-neon-medium",))
    client._explicit_model = False

    # opus hits its quota -> qwen (separate account) rescues before sonnet is ever tried.
    out = client.query_text("p1", model="claude_code:opus", topic_key="auto_cryptotrade_executor", allow_cli_fallback=True)
    assert out == '{"ok":"qwen"}'
    assert calls["claude"] == ["opus"]
    assert len(calls["qwen"]) == 1

    # qwen also down -> the chain revisits claude_code for its next untried model (sonnet).
    behavior["qwen"] = "fail"
    calls["claude"].clear()
    calls["qwen"].clear()
    out2 = client.query_text("p2", model="claude_code:opus", topic_key="auto_cryptotrade_executor", allow_cli_fallback=True)
    assert out2 == '{"ok":"claude-sonnet"}'
    assert calls["claude"] == ["opus", "sonnet"]
    assert len(calls["qwen"]) == 1


def test_quota_refresh_preserves_external_model_exhaustion_after_agy_topup(dual_transport_env, tmp_path, monkeypatch):
    """External-model exhaustion is independent of the agy OAuth account: an agy credit top-up must not clear it."""
    import orchestratorOS.lib.watchdog_common as wc_mod
    from intelligence.sentiment.llm_quota_router import resolve_transport_extreme_model

    q_dir = tmp_path / "q_topup"
    q_dir.mkdir(parents=True, exist_ok=True)
    tok_file = q_dir / "antigravity-oauth-token"
    q_state_file = q_dir / "llm_quota_status.json"
    monkeypatch.setattr(LlmQuotaRouterMixin, "_get_quota_state_path", staticmethod(lambda: str(q_state_file)))
    monkeypatch.setattr("intelligence.sentiment.llm_quota_router.resolve_bot_cli_base", lambda: str(q_dir))
    monkeypatch.setattr(wc_mod, "send_ntfy", lambda title, msg, **kw: True)
    LlmClient._QUOTA_MEM_CACHE = {}

    monkeypatch.setenv("CLAUDE_CODE_EXTREME_MODEL", "claude-fable-5-2")
    LlmClient.record_external_transport_failure(
        "claude_code", "claude-fable-5-2", "usage_limit_reached: Resets in 44 hours."
    )
    paid_model = os.environ["LLM_DEFAULT_MODEL"].strip()
    LlmClient._record_model_quota_exhausted(paid_model, ttl_sec=600.0)

    mock_state = {"credits": 0.0}

    def _mock_post(url, *args, **kwargs):
        if "loadCodeAssist" in url:
            return {
                "currentTier": {"id": "g1-pro-tier"},
                "paidTier": {
                    "id": "g1-pro-tier",
                    "availableCredits": [{"remainingCredits": mock_state["credits"]}],
                },
            }
        return {
            "buckets": [
                {"modelId": paid_model, "remainingFraction": 1.0 if mock_state["credits"] > 0 else 0.0},
            ]
        }

    monkeypatch.setattr("intelligence.sentiment.llm_quota_router.fetch_json_post", _mock_post)
    tok_file.write_text(
        json.dumps({
            "id_token_email": "bot@example.com",
            "token": {"access_token": "ya29.tok", "refresh_token": "1//rt", "expires_in": 3599},
        }),
        encoding="utf-8",
    )

    snap1 = LlmClient.probe_live_model_quota(bot_cli_base=str(q_dir), force_refresh=True)
    assert snap1 is not None
    assert "claude_code:claude-fable-5-2" in snap1["runtime_exhausted"]
    assert paid_model in snap1["runtime_exhausted"]

    # agy credits top up -> agy exhaustion clears, external model exhaustion survives.
    mock_state["credits"] = 50.0
    snap2 = LlmClient.probe_live_model_quota(bot_cli_base=str(q_dir), force_refresh=True)
    assert snap2 is not None
    assert "claude_code:claude-fable-5-2" in snap2["runtime_exhausted"]
    assert paid_model not in snap2["runtime_exhausted"]
    assert resolve_transport_extreme_model("claude_code") == ""
