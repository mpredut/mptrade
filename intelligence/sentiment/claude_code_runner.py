"""Decoupled headless Claude Code CLI runner for subscription-backed autonomous LLM fallback.

Runs ``claude -p`` strictly in isolated non-interactive one-shot mode (``--output-format json``,
``--max-turns 1``, all file/shell/network tools disallowed) from an isolated working directory so
trading and diagnostic reasoning never touches repository files or injects repo coding instructions.
Zero side effects when unconfigured or when the ``claude`` binary is absent.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable, Optional

from botcore import clean_scalar_str
from intelligence.sentiment.llm_cli_common import (
    extract_cli_dict_payload,
    extract_cli_result_event,
    resolve_headless_cli_config,
    run_headless_cli_chat,
)
from intelligence.sentiment.openai_compat_rest import strip_think_blocks
from state_io import parse_json_payload

logger = logging.getLogger("intelligence.sentiment.claude_code_runner")

CLAUDE_CODE_MODEL_PREFIX: str = "claude_code:"
CLAUDE_CODE_HEADLESS_SYSTEM_PROMPT: str = (
    "You are a stateless analytical engine. "
    "You have NO shell, NO filesystem access, and NO tools. "
    "Analyze strictly the telemetry, [TOPIC MEMORY], and data provided in the user prompt. "
    "Never emit tool calls or pseudo-tool invocations. "
    "Follow the exact output format requested by the user prompt and always finish with "
    "the exact single JSON object schema requested."
)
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

CLAUDE_CODE_AUTH_FAILURE_TOKENS: tuple[str, ...] = (
    "please run /login",
    "not logged in",
    "login required",
    "invalid api key",
    "unauthorized",
    "401",
    "oauth token",
    "authentication",
)
CLAUDE_CODE_MODEL_UNAVAILABLE_TOKENS: tuple[str, ...] = (
    "model not found",
    "unknown model",
    "invalid model",
    "no longer available",
)
CLAUDE_CODE_TRANSIENT_FAILURE_TOKENS: tuple[str, ...] = (
    "usage limit",
    "rate limit",
    "429",
    "quota",
    "limit reached",
    "overloaded",
    "529",
    "timeout",
    "timed out",
    "500",
    "502",
    "503",
)


def classify_claude_code_failure(detail: Any) -> str:
    """Classify a Claude Code failure detail as ``auth_expired``, ``model_unavailable``, ``transient``, or ``""``."""
    txt = (clean_scalar_str(detail) or "").lower()
    if not txt:
        return ""
    if any(tok in txt for tok in CLAUDE_CODE_AUTH_FAILURE_TOKENS):
        return "auth_expired"
    if any(tok in txt for tok in CLAUDE_CODE_MODEL_UNAVAILABLE_TOKENS):
        return "model_unavailable"
    if any(tok in txt for tok in CLAUDE_CODE_TRANSIENT_FAILURE_TOKENS):
        return "transient"
    return ""


@dataclass(frozen=True)
class ClaudeCodeConfig:
    """Resolved runtime configuration for the headless Claude Code CLI runner."""

    bin_path: str
    models: tuple[str, ...]
    primary_topics: tuple[str, ...] = ()


def strip_claude_code_prefix(model_name: Any) -> tuple[bool, str]:
    """Return ``(is_claude_code, stripped_model_slug)`` while preserving model slug case."""
    txt = clean_scalar_str(model_name) or ""
    if not txt:
        return False, ""
    if txt.lower().startswith(CLAUDE_CODE_MODEL_PREFIX):
        return True, txt[len(CLAUDE_CODE_MODEL_PREFIX) :].strip()
    return False, txt


def format_claude_code_model_id(model_slug: Any) -> str:
    """Return canonical attribution identifier ``claude_code:<model_slug>``."""
    _, slug = strip_claude_code_prefix(model_slug)
    return f"{CLAUDE_CODE_MODEL_PREFIX}{slug}" if slug else ""


def resolve_claude_code_config(
    *,
    bin_path: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
    require_executable: bool = True,
    allow_empty_models: bool = False,
) -> Optional[ClaudeCodeConfig]:
    """Resolve headless Claude Code configuration from explicit args or optional environment variables."""
    resolved = resolve_headless_cli_config(
        env_prefix="CLAUDE_CODE",
        strip_fn=strip_claude_code_prefix,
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


def extract_claude_code_text(raw_stdout: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract final response text or error reason from ``claude -p --output-format json`` stdout."""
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


def build_claude_code_command(config: ClaudeCodeConfig, model_slug: str) -> list[str]:
    """Build deterministic ``claude`` CLI invocation flags (strictly headless, prompt via stdin)."""
    return [
        config.bin_path,
        "-p",
        "--output-format",
        "json",
        "--model",
        model_slug,
        "--max-turns",
        "1",
        "--disallowedTools",
        *CLAUDE_CODE_EXCLUDED_TOOLS,
        "--append-system-prompt",
        CLAUDE_CODE_HEADLESS_SYSTEM_PROMPT,
    ]


def query_claude_code_chat(
    prompt: str,
    config: Optional[ClaudeCodeConfig],
    *,
    explicit_model: str = "",
    timeout_sec: float = 240.0,
    require_json: bool = False,
    run_fn: Optional[Callable[..., Any]] = None,
    failure_sink: Optional[Callable[[str, str], None]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Query Claude Code CLI across candidate models via stdin (strictly headless one-shot).

    Returns ``(response_text, canonical_model_used)`` on success or ``(None, None)`` on failure.
    ``failure_sink(model_slug, detail)`` is invoked for each failed transport attempt (not for
    non-JSON content rejections) so callers can persist transport health cooldowns.
    """
    if config is None:
        return None, None
    return run_headless_cli_chat(
        prompt,
        bin_path=config.bin_path,
        explicit_model=explicit_model,
        config_models=config.models,
        strip_fn=strip_claude_code_prefix,
        build_command=lambda slug: build_claude_code_command(config, slug),
        extract_text=extract_claude_code_text,
        format_model_id=format_claude_code_model_id,
        transport_label="Claude Code",
        logger=logger,
        timeout_sec=timeout_sec,
        require_json=require_json,
        run_fn=run_fn,
        failure_sink=failure_sink,
    )


__all__ = [
    "CLAUDE_CODE_EXCLUDED_TOOLS",
    "CLAUDE_CODE_HEADLESS_SYSTEM_PROMPT",
    "CLAUDE_CODE_MODEL_PREFIX",
    "ClaudeCodeConfig",
    "build_claude_code_command",
    "classify_claude_code_failure",
    "extract_claude_code_text",
    "format_claude_code_model_id",
    "query_claude_code_chat",
    "resolve_claude_code_config",
    "strip_claude_code_prefix",
]
