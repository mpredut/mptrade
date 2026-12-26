"""Decoupled headless Claude Code CLI runner for subscription-backed autonomous LLM fallback.

Runs ``claude -p`` strictly in isolated non-interactive one-shot mode (``--output-format json``,
``--max-turns 1``, all file/shell/network tools disallowed) from an isolated working directory so
trading and diagnostic reasoning never touches repository files or injects repo coding instructions.
Also supports live read-only Anthropic OAuth subscription usage probing (5-hour and 7-day windows)
so ``llm_quota_status.json`` tracks Claude Code quota alongside AGY and Qwen CLI.
Zero side effects when unconfigured or when the ``claude`` binary is absent.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import time
from typing import Any, Callable, Optional

from botcore import (
    ROOT_DIR,
    clean_scalar_str,
    fetch_public_json,
    folder_or_env_value,
    is_unmocked_llm_query_allowed,
    normalize_epoch_sec,
    safe_float,
    safe_pos_float,
)
from intelligence.sentiment.llm_transport_base import (
    HEADLESS_ANALYTICAL_SYSTEM_PROMPT,
    HeadlessCliTransportBase,
    extract_cli_dict_payload,
    extract_cli_result_event,
    resolve_headless_cli_config,
    strip_think_blocks,
)
from state_io import parse_json_payload, read_json_dict

logger = logging.getLogger("intelligence.sentiment.claude_code_runner")

CLAUDE_CODE_MODEL_PREFIX: str = "claude_code:"
CLAUDE_CODE_USAGE_API_URL: str = "https://api.anthropic.com/api/oauth/usage"
CLAUDE_CODE_OAUTH_BETA_HEADER: str = "oauth-2025-04-20"
CLAUDE_CODE_USAGE_USER_AGENT: str = "claude-code/2.1.334"
CLAUDE_CODE_HEADLESS_SYSTEM_PROMPT: str = HEADLESS_ANALYTICAL_SYSTEM_PROMPT
CLAUDE_CODE_EXCLUDED_TOOLS: tuple[str, ...] = (
    "Bash",
    "Edit",
    "Write",
    "Read",
    "Glob",
    "Grep",
    "WebFetch",
    "WebSearch",
    "Task",
    "NotebookEdit",
)
CLAUDE_CODE_READONLY_TOOLS: tuple[str, ...] = ("Read", "Glob", "Grep")
CLAUDE_CODE_READONLY_EXCLUDED_TOOLS: tuple[str, ...] = tuple(
    t for t in CLAUDE_CODE_EXCLUDED_TOOLS if t not in CLAUDE_CODE_READONLY_TOOLS
)
CLAUDE_CODE_READONLY_MAX_TURNS: int = 10
CLAUDE_CODE_EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
CLAUDE_CODE_READONLY_SRE_SYSTEM_PROMPT: str = (
    "You are the Lead SRE and Autonomous Technical Repair Supervisor for MPTrade. "
    "You have read-only workspace inspection tools (Read, Glob, Grep) "
    f"with a strict budget of at most {CLAUDE_CODE_READONLY_MAX_TURNS} turns -- "
    "prioritize targeted Grep/Read lookups across source files, configs, cachedb/, statedb/, and logs/ "
    "to verify exact context (3-5 surrounding lines so search_block matches uniquely) before crafting any code_remediation patch. "
    "You MUST NOT edit files directly or invoke shell commands -- all patches and restarts are applied "
    "atomically with pytest verification and automatic rollback by the MPTrade reconciler. "
    "Format your response in TWO parts as requested by the user prompt: "
    "1) concise Romanian Markdown SRE report, followed by 2) the exact single fenced JSON object schema."
)


def _prioritize_opus_models(models: tuple[str, ...]) -> tuple[str, ...]:
    """Place Opus-tier slugs first while preserving relative order of all configured candidates."""
    opus = tuple(m for m in models if "opus" in m.lower())
    rest = tuple(m for m in models if "opus" not in m.lower())
    return (*opus, *rest)

CLAUDE_CODE_AUTH_FAILURE_TOKENS: tuple[str, ...] = (
    "please run /login",
    "not logged in",
    "login required",
    "invalid api key",
    "unauthorized",
    "401",
    "oauth token",
    "authentication",
    "payment is past due",
    "claude.ai/settings/billing",
)
CLAUDE_CODE_MODEL_UNAVAILABLE_TOKENS: tuple[str, ...] = (
    "model not found",
    "unknown model",
    "invalid model",
    "no longer available",
)
CLAUDE_CODE_QUOTA_EXHAUSTED_TOKENS: tuple[str, ...] = (
    "usage limit",
    "limit reached",
    "hit your limit",
    "quota exceeded",
    "credit limit",
    "weekly limit",
    "session limit",
    "out of extra usage",
    "usage_limit_reached",
)
CLAUDE_CODE_TRANSIENT_FAILURE_TOKENS: tuple[str, ...] = (
    "rate limit",
    "429",
    "quota",
    "overloaded",
    "529",
    "timeout",
    "timed out",
    "500",
    "502",
    "503",
)


@dataclass(frozen=True)
class ClaudeCodeConfig:
    """Resolved runtime configuration for the headless Claude Code CLI runner."""

    bin_path: str
    models: tuple[str, ...]
    primary_topics: tuple[str, ...] = ()


def _default_claude_credentials_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".claude", ".credentials.json")


def _parse_claude_usage_window(raw_win: Any) -> Optional[dict[str, Any]]:
    if not isinstance(raw_win, dict):
        return None
    util_raw = raw_win.get("utilization_precise")
    if util_raw is None:
        util_raw = raw_win.get("utilization")
    util_pct = safe_float(util_raw, default=None)
    if util_pct is None:
        return None
    util_clamped = max(0.0, min(100.0, util_pct))
    rem_frac = round(max(0.0, min(1.0, (100.0 - util_clamped) / 100.0)), 4)
    resets_at = clean_scalar_str(raw_win.get("resets_at")) or None
    resets_at_ts = normalize_epoch_sec(resets_at, default=None, allow_iso=True) if resets_at else None
    out: dict[str, Any] = {
        "utilization_pct": round(util_clamped, 2),
        "remaining_fraction": rem_frac,
    }
    if resets_at:
        out["resets_at"] = resets_at
    if resets_at_ts is not None:
        out["resets_at_ts"] = resets_at_ts
    return out


class ClaudeCodeTransport(HeadlessCliTransportBase):
    """Level 3 concrete headless Claude Code CLI transport with live OAuth usage probing."""

    name: str = "claude_code"
    label: str = "Claude Code"
    prefix: str = CLAUDE_CODE_MODEL_PREFIX
    is_external: bool = True
    supports_readonly_tools: bool = True
    restrict_explicit_to_single_model: bool = True
    env_prefix: str = "CLAUDE_CODE"
    transport_label: str = "Claude Code"
    auth_failure_tokens: tuple[str, ...] = CLAUDE_CODE_AUTH_FAILURE_TOKENS
    model_unavailable_tokens: tuple[str, ...] = CLAUDE_CODE_MODEL_UNAVAILABLE_TOKENS
    quota_exhausted_tokens: tuple[str, ...] = CLAUDE_CODE_QUOTA_EXHAUSTED_TOKENS
    transient_failure_tokens: tuple[str, ...] = CLAUDE_CODE_TRANSIENT_FAILURE_TOKENS
    auth_remediation: str = (
        "Re-authenticate the headless Claude Code CLI on the trading host (run `claude`, then `/login`)."
    )
    model_remediation: str = "Verify `CLAUDE_CODE_MODELS` against the Claude Code catalog (`claude` `/model`)."
    quota_remediation: str = (
        "Claude Code subscription window limit reached; routing automatically skips Claude Code until reset "
        "and falls back to agy."
    )

    @classmethod
    def resolve_config(
        cls,
        *,
        bin_path: Optional[str] = None,
        models: Optional[str | tuple[str, ...] | list[str]] = None,
        primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
        require_executable: bool = True,
        allow_empty_models: bool = False,
    ) -> Optional[ClaudeCodeConfig]:
        resolved = resolve_headless_cli_config(
            env_prefix=cls.env_prefix,
            strip_fn=cls.strip_prefix,
            bin_path=bin_path,
            models=models,
            primary_topics=primary_topics,
            require_executable=require_executable,
            allow_empty_models=allow_empty_models,
        )
        if resolved is None:
            return None
        eff_bin, eff_models, eff_topics = resolved
        return ClaudeCodeConfig(
            bin_path=eff_bin,
            models=eff_models,
            primary_topics=eff_topics,
        )

    @classmethod
    def resolve_explicit_config(cls) -> Optional[ClaudeCodeConfig]:
        return cls.resolve_config(allow_empty_models=True)

    @classmethod
    def resolve_runtime_config(cls, client: Any, *, explicit_slug: str = "") -> Optional[ClaudeCodeConfig]:
        return cls.resolve_config(
            bin_path=getattr(client, "_claude_code_bin", None),
            models=getattr(client, "_claude_code_models", None),
            allow_empty_models=bool(explicit_slug),
        )

    @classmethod
    def execute(
        cls,
        prompt: str,
        config: Any,
        *,
        explicit_model: str = "",
        timeout_sec: float = 240.0,
        require_json: bool = False,
        failure_sink: Optional[Callable[[str, str], None]] = None,
        query_fn: Optional[Callable[..., tuple[Optional[str], Optional[str]]]] = None,
        run_fn: Optional[Callable[..., Any]] = None,
        post_fn: Optional[Callable[..., Any]] = None,
        exec_cwd: Optional[str] = None,
        allow_readonly_tools: bool = False,
        effort: str = "",
    ) -> tuple[Optional[str], Optional[str]]:
        eff_query = query_fn if callable(query_fn) else query_claude_code_chat
        return eff_query(
            prompt,
            config,
            explicit_model=explicit_model,
            timeout_sec=timeout_sec,
            require_json=require_json,
            exec_cwd=exec_cwd,
            allow_readonly_tools=allow_readonly_tools,
            effort=effort,
            run_fn=run_fn,
            failure_sink=failure_sink,
        )

    @classmethod
    def extract_text(cls, raw_stdout: Any) -> tuple[Optional[str], Optional[str]]:
        raw = str(raw_stdout or "").strip()
        if not raw:
            return None, None
        payload = parse_json_payload(raw, default=None)
        if isinstance(payload, dict):
            return extract_cli_dict_payload(payload, error_label="claude_code_error")
        if isinstance(payload, list):
            for item in reversed(payload):
                if isinstance(item, dict) and item.get("type") == "result":
                    return extract_cli_result_event(item, error_label="claude_code_error")
            return None, None
        return strip_think_blocks(raw) or None, None

    @classmethod
    def build_command(
        cls,
        config: ClaudeCodeConfig,
        model_slug: str,
        *,
        allow_readonly_tools: bool = False,
        effort: str = "",
    ) -> list[str]:
        eff = (clean_scalar_str(effort) or "").lower()
        valid_eff = eff if eff in CLAUDE_CODE_EFFORT_LEVELS else ""
        if allow_readonly_tools:
            return [
                config.bin_path,
                "-p",
                "--output-format",
                "json",
                "--model",
                model_slug,
                "--effort",
                valid_eff or "high",
                "--permission-mode",
                "plan",
                "--no-session-persistence",
                "--max-turns",
                str(CLAUDE_CODE_READONLY_MAX_TURNS),
                "--tools",
                ",".join(CLAUDE_CODE_READONLY_TOOLS),
                "--allowedTools",
                *CLAUDE_CODE_READONLY_TOOLS,
                "--disallowedTools",
                *CLAUDE_CODE_READONLY_EXCLUDED_TOOLS,
                "--append-system-prompt",
                CLAUDE_CODE_READONLY_SRE_SYSTEM_PROMPT,
            ]
        cmd = [
            config.bin_path,
            "-p",
            "--output-format",
            "json",
            "--model",
            model_slug,
        ]
        if valid_eff:
            cmd.extend(["--effort", valid_eff])
        cmd.extend(
            [
                "--max-turns",
                "1",
                "--disallowedTools",
                *CLAUDE_CODE_EXCLUDED_TOOLS,
                "--append-system-prompt",
                CLAUDE_CODE_HEADLESS_SYSTEM_PROMPT,
            ]
        )
        return cmd

    @classmethod
    def child_env(cls) -> dict[str, str]:
        """The one-year token of the root ``.env``, once the monthly sign-in has ended or is missing."""
        login = read_json_dict(_default_claude_credentials_path(), default={}).get("claudeAiOauth")
        if isinstance(login, dict) and login.get("refreshToken"):
            ends = normalize_epoch_sec(login.get("refreshTokenExpiresAt"), default=None)
            if ends is None or ends > time.time():
                return {}
        token = folder_or_env_value(ROOT_DIR, "CLAUDE_CODE_TOKEN", respect_empty_env=True)
        return {"CLAUDE_CODE_OAUTH_TOKEN": token} if token else {}

    @classmethod
    def probe_quota(
        cls,
        *,
        now_ts: Optional[float] = None,
        credentials_path: Optional[str] = None,
        fetch_fn: Optional[Callable[..., Any]] = None,
        read_fn: Optional[Callable[..., Any]] = None,
        timeout_sec: float = 5.0,
    ) -> Optional[dict[str, Any]]:
        """Query Anthropic OAuth subscription usage endpoint for 5h/7d window utilization and reset times."""
        if fetch_fn is None and not is_unmocked_llm_query_allowed():
            return None
        eff_now = safe_pos_float(now_ts, default=None) or time.time()
        cred_path = (
            credentials_path.strip()
            if isinstance(credentials_path, str) and credentials_path.strip()
            else _default_claude_credentials_path()
        )
        eff_read = read_fn if callable(read_fn) else read_json_dict
        creds = eff_read(cred_path, default={})
        if not isinstance(creds, dict):
            return None
        oauth = creds.get("claudeAiOauth")
        if not isinstance(oauth, dict):
            return None
        access_token = clean_scalar_str(oauth.get("accessToken")) or ""
        if not access_token:
            return None
        exp_ts = normalize_epoch_sec(oauth.get("expiresAt"), default=0.0, allow_iso=True) or 0.0
        if exp_ts > 0.0 and exp_ts <= eff_now + 10.0:
            return None

        headers = {
            "Authorization": f"Bearer {access_token}",
            "anthropic-beta": CLAUDE_CODE_OAUTH_BETA_HEADER,
        }
        eff_fetch = fetch_fn if callable(fetch_fn) else fetch_public_json
        try:
            payload = eff_fetch(
                CLAUDE_CODE_USAGE_API_URL,
                timeout=safe_pos_float(timeout_sec, default=5.0) or 5.0,
                user_agent=CLAUDE_CODE_USAGE_USER_AGENT,
                headers=headers,
            )
        except Exception as exc:
            logger.debug("Live Claude Code OAuth usage probe failed (non-fatal): %s", exc)
            return None
        if not isinstance(payload, dict):
            return None

        windows: dict[str, dict[str, Any]] = {}
        for win_key in ("five_hour", "seven_day"):
            parsed_win = _parse_claude_usage_window(payload.get(win_key))
            if parsed_win is not None:
                windows[win_key] = parsed_win
        if not windows:
            return None

        extra_usage = payload.get("extra_usage") if isinstance(payload.get("extra_usage"), dict) else {}
        extra_enabled = bool(extra_usage.get("is_enabled"))
        min_rem = min(w["remaining_fraction"] for w in windows.values())
        exhausted_until = 0.0
        if not extra_enabled:
            for w in windows.values():
                if w["remaining_fraction"] <= 0.0:
                    rt = safe_pos_float(w.get("resets_at_ts"), default=0.0) or 0.0
                    # If Anthropic omits resets_at (or reports a past reset) on a 100%-utilized window,
                    # still apply a fallback exhaustion horizon so routing gates out the empty window.
                    cand_until = rt if rt > eff_now else (eff_now + 900.0)
                    if cand_until > exhausted_until:
                        exhausted_until = cand_until

        return {
            "checked_ts": eff_now,
            "source": "anthropic_oauth_usage",
            "subscription_type": clean_scalar_str(oauth.get("subscriptionType")) or "",
            "rate_limit_tier": clean_scalar_str(oauth.get("rateLimitTier")) or "",
            "extra_usage_enabled": extra_enabled,
            "remaining_fraction": round(min_rem, 4),
            "exhausted_until_ts": exhausted_until if exhausted_until > eff_now else 0.0,
            "windows": windows,
        }


classify_claude_code_failure = ClaudeCodeTransport.classify_failure
strip_claude_code_prefix = ClaudeCodeTransport.strip_prefix
format_claude_code_model_id = ClaudeCodeTransport.format_model_id
resolve_claude_code_config = ClaudeCodeTransport.resolve_config
extract_claude_code_text = ClaudeCodeTransport.extract_text
build_claude_code_command = ClaudeCodeTransport.build_command
probe_claude_code_quota = ClaudeCodeTransport.probe_quota


def query_claude_code_chat(
    prompt: str,
    config: Optional[ClaudeCodeConfig],
    *,
    explicit_model: str = "",
    timeout_sec: float = 240.0,
    require_json: bool = False,
    exec_cwd: Optional[str] = None,
    allow_readonly_tools: bool = False,
    effort: str = "",
    run_fn: Optional[Callable[..., Any]] = None,
    failure_sink: Optional[Callable[[str, str], None]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Query Claude Code CLI across candidate models via stdin (headless by default, or read-only Opus-first SRE mode)."""
    eff_cfg = config
    if allow_readonly_tools and not explicit_model and config is not None and config.models:
        prioritized = _prioritize_opus_models(config.models)
        if prioritized != config.models:
            eff_cfg = ClaudeCodeConfig(
                bin_path=config.bin_path,
                models=prioritized,
                primary_topics=config.primary_topics,
            )
    return ClaudeCodeTransport.query_chat(
        prompt,
        eff_cfg,
        explicit_model=explicit_model,
        timeout_sec=timeout_sec,
        require_json=require_json,
        exec_cwd=exec_cwd,
        run_fn=run_fn,
        failure_sink=failure_sink,
        logger=logger,
        command_kwargs={"allow_readonly_tools": allow_readonly_tools, "effort": effort},
    )


__all__ = [
    "CLAUDE_CODE_EFFORT_LEVELS",
    "CLAUDE_CODE_EXCLUDED_TOOLS",
    "CLAUDE_CODE_HEADLESS_SYSTEM_PROMPT",
    "CLAUDE_CODE_MODEL_PREFIX",
    "CLAUDE_CODE_QUOTA_EXHAUSTED_TOKENS",
    "CLAUDE_CODE_READONLY_EXCLUDED_TOOLS",
    "CLAUDE_CODE_READONLY_MAX_TURNS",
    "CLAUDE_CODE_READONLY_SRE_SYSTEM_PROMPT",
    "CLAUDE_CODE_READONLY_TOOLS",
    "CLAUDE_CODE_USAGE_API_URL",
    "ClaudeCodeConfig",
    "ClaudeCodeTransport",
    "build_claude_code_command",
    "classify_claude_code_failure",
    "extract_claude_code_text",
    "format_claude_code_model_id",
    "probe_claude_code_quota",
    "query_claude_code_chat",
    "resolve_claude_code_config",
    "strip_claude_code_prefix",
]
