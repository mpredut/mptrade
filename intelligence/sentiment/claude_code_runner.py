"""Decoupled headless Claude Code CLI runner for subscription-backed autonomous LLM fallback.

Runs ``claude -p`` strictly in isolated non-interactive one-shot mode (``--output-format json``,
``--max-turns 1``, all file/shell/network tools disallowed) from an isolated working directory so
trading and diagnostic reasoning never touches repository files or injects repo coding instructions.
Zero side effects when unconfigured or when the ``claude`` binary is absent.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import subprocess
import tempfile
from typing import Any, Callable, Optional

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clone_process_env,
    optional_env,
    safe_pos_float,
)
from core.llm_topics import parse_topic_list
from intelligence.sentiment.openai_compat_rest import (
    normalize_prefixed_model_slugs,
    strip_think_blocks,
)
from state_io import extract_json_object, parse_json_payload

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


def _normalize_claude_models_tuple(raw_models: Any) -> tuple[str, ...]:
    return normalize_prefixed_model_slugs(raw_models, strip_claude_code_prefix)


def _expand_claude_bin_path(raw_path: Any) -> str:
    txt = clean_scalar_str(raw_path) or ""
    if not txt:
        return ""
    return os.path.expanduser(os.path.expandvars(txt))


def resolve_claude_code_config(
    *,
    bin_path: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
    require_executable: bool = True,
    allow_empty_models: bool = False,
) -> Optional[ClaudeCodeConfig]:
    """Resolve headless Claude Code configuration from explicit args or optional environment variables."""
    eff_bin = _expand_claude_bin_path(
        bin_path if (isinstance(bin_path, str) and bin_path.strip()) else optional_env("CLAUDE_CODE_BIN", "")
    )
    if not eff_bin:
        return None
    if _parse_bool_flag(require_executable, True):
        if not (os.path.isfile(eff_bin) and os.access(eff_bin, os.X_OK)):
            return None
    eff_models = _normalize_claude_models_tuple(
        models if models is not None else optional_env("CLAUDE_CODE_MODELS", "")
    )
    if not eff_models and not _parse_bool_flag(allow_empty_models, False):
        return None
    eff_topics = parse_topic_list(
        primary_topics if primary_topics is not None else optional_env("CLAUDE_CODE_PRIMARY_TOPICS", "")
    )
    return ClaudeCodeConfig(
        bin_path=eff_bin,
        models=eff_models,
        primary_topics=eff_topics,
    )


def _extract_result_event(obj: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    if obj.get("is_error") is True:
        err_obj = obj.get("error")
        err_msg = (
            clean_scalar_str(err_obj.get("message"))
            if isinstance(err_obj, dict)
            else clean_scalar_str(err_obj)
        )
        return None, (err_msg or clean_scalar_str(obj.get("subtype")) or "claude_code_error")
    res_txt = strip_think_blocks(obj.get("result")) if isinstance(obj.get("result"), str) else ""
    return (res_txt or None), None


def extract_claude_code_text(raw_stdout: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract final response text or error reason from ``claude -p --output-format json`` stdout."""
    raw = str(raw_stdout or "").strip()
    if not raw:
        return None, None
    payload = parse_json_payload(raw, default=None)
    if isinstance(payload, dict):
        if payload.get("type") == "result" or "is_error" in payload or "result" in payload:
            return _extract_result_event(payload)
        if "error" in payload:
            err_obj = payload.get("error")
            err_msg = (
                clean_scalar_str(err_obj.get("message"))
                if isinstance(err_obj, dict)
                else clean_scalar_str(err_obj)
            )
            return None, (err_msg or "claude_code_error")
        return None, None
    if isinstance(payload, list):
        for item in reversed(payload):
            if isinstance(item, dict) and item.get("type") == "result":
                return _extract_result_event(item)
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
    if config is None or not config.bin_path or not isinstance(prompt, str) or not prompt.strip():
        return None, None

    candidates: list[str] = []
    _, exp_slug = strip_claude_code_prefix(explicit_model)
    if exp_slug:
        candidates.append(exp_slug)
    for m_slug in config.models:
        if m_slug and m_slug not in candidates:
            candidates.append(m_slug)
    if not candidates:
        return None, None

    eff_run = run_fn if callable(run_fn) else subprocess.run
    eff_timeout = safe_pos_float(timeout_sec, default=240.0) or 240.0
    bin_dir = os.path.dirname(os.path.abspath(config.bin_path))
    run_env = clone_process_env()
    cur_path = run_env.get("PATH", "")
    if bin_dir and bin_dir not in cur_path.split(os.pathsep):
        run_env["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir

    for model_slug in candidates:
        cmd = build_claude_code_command(config, model_slug)
        try:
            proc = eff_run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
                env=run_env,
                cwd=tempfile.gettempdir(),
            )
            rc = getattr(proc, "returncode", 1)
            text, err_msg = extract_claude_code_text(getattr(proc, "stdout", ""))
            if rc != 0 or not text:
                stderr_snippet = (clean_scalar_str(getattr(proc, "stderr", "")) or "")[:200]
                detail = err_msg or stderr_snippet or f"rc={rc}"
                logger.warning("Claude Code attempt with model '%s' failed (%s); trying next.", model_slug, detail)
                if callable(failure_sink):
                    failure_sink(model_slug, detail)
                continue
            if require_json:
                parsed_obj = extract_json_object(text)
                if parsed_obj is None:
                    logger.warning("Claude Code model '%s' returned non-JSON output; trying next.", model_slug)
                    continue
            return text, format_claude_code_model_id(model_slug)
        except Exception as exc:
            logger.warning("Claude Code attempt with model '%s' failed: %s", model_slug, exc)
            if callable(failure_sink):
                failure_sink(model_slug, str(exc))
    return None, None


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
