"""Decoupled headless Qwen Code CLI runner for subscription-backed autonomous LLM execution.

Runs ``qwen`` strictly in isolated non-interactive one-shot mode (``--bare``,
``--chat-recording false``, ``--output-format json``, ``--max-tool-calls 0``, and
all file/shell/goal tools excluded) from an isolated working directory so trading and
diagnostic reasoning never touches repository files or injects repo coding instructions.
Zero side effects when unconfigured or when the ``qwen`` binary is absent.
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

logger = logging.getLogger("intelligence.sentiment.qwen_cli_runner")

QWEN_CLI_MODEL_PREFIX: str = "qwen_cli:"
DEFAULT_QWEN_CLI_AUTH_TYPE: str = "qwen-subscription"
QWEN_CLI_HEADLESS_SYSTEM_PROMPT: str = (
    "You are a stateless analytical engine. "
    "You have NO shell, NO filesystem access, and NO tools. "
    "Analyze strictly the telemetry, [TOPIC MEMORY], and data provided in the user prompt. "
    "Never emit tool calls, pseudo-tool invocations (such as run_shell_command or read_file), "
    "or JSON blocks containing shell commands. "
    "Follow the exact output format requested by the user prompt and always finish with "
    "the exact single JSON object schema requested."
)
QWEN_CLI_READONLY_TOOLS: tuple[str, ...] = (
    "read_file",
    "grep_search",
    "glob",
    "list_directory",
)
QWEN_CLI_READONLY_MAX_TOOL_CALLS: int = 8
QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT: str = (
    "You are the Lead SRE and Autonomous Technical Repair Supervisor for MPTrade. "
    "You have read-only workspace inspection tools (read_file, grep_search, glob, list_directory) "
    f"with a strict budget of at most {QWEN_CLI_READONLY_MAX_TOOL_CALLS} read-only tool calls -- "
    "prioritize targeted grep_search/read_file lookups across source files, configs, cachedb/, statedb/, and logs/ "
    "to verify exact context (3-5 surrounding lines so search_block matches uniquely) before crafting any code_remediation patch. "
    "You MUST NOT edit files directly or invoke shell commands -- all patches and restarts are applied "
    "atomically with pytest verification and automatic rollback by the MPTrade reconciler. "
    "Format your response in TWO parts as requested by the user prompt: "
    "1) concise Romanian Markdown SRE report, followed by 2) the exact single fenced JSON object schema."
)
_HALLUCINATED_TOOL_CALL_KEYS: frozenset[str] = frozenset({
    "command",
    "description",
    "directory",
    "cwd",
    "timeout",
    "file_path",
    "path",
    "old_string",
    "new_string",
    "pattern",
    "glob",
    "offset",
    "limit",
    "tool",
    "tool_name",
    "arguments",
})
QWEN_CLI_EXCLUDED_TOOLS: tuple[str, ...] = (
    "read_file",
    "edit",
    "write_file",
    "notebook_edit",
    "run_shell_command",
    "get_goal",
    "update_goal",
    "grep_search",
    "glob",
    "list_directory",
    "web_fetch",
    "web_search",
    "task",
    "skill",
    "todo_write",
)
QWEN_CLI_READONLY_EXCLUDED_TOOLS: tuple[str, ...] = tuple(
    t for t in QWEN_CLI_EXCLUDED_TOOLS if t not in QWEN_CLI_READONLY_TOOLS
)

QWEN_CLI_AUTH_FAILURE_TOKENS: tuple[str, ...] = (
    "session_changed",
    "credentials are no longer valid",
    "sign in again",
    "invalid_grant",
    "invalid_token",
    "subscription_sign_in_required",
)
QWEN_CLI_MODEL_UNAVAILABLE_TOKENS: tuple[str, ...] = (
    "no longer available",
    "unknown model",
    "model not found",
    "not recognized as a known model",
    "invalid model selection",
)
QWEN_CLI_TRANSIENT_FAILURE_TOKENS: tuple[str, ...] = (
    "429",
    "too many requests",
    "rate limit",
    "resource_exhausted",
    "timeout",
    "timed out",
    "overloaded",
    "502",
    "503",
    "could not load qwen subscription models",
)


def classify_qwen_cli_failure(detail: Any) -> str:
    """Classify a Qwen CLI failure detail as ``auth_expired``, ``model_unavailable``, ``transient``, or ``""``."""
    txt = (clean_scalar_str(detail) or "").lower()
    if not txt:
        return ""
    if any(tok in txt for tok in QWEN_CLI_AUTH_FAILURE_TOKENS):
        return "auth_expired"
    if any(tok in txt for tok in QWEN_CLI_MODEL_UNAVAILABLE_TOKENS):
        return "model_unavailable"
    if any(tok in txt for tok in QWEN_CLI_TRANSIENT_FAILURE_TOKENS):
        return "transient"
    return ""


@dataclass(frozen=True)
class QwenCliConfig:
    """Resolved runtime configuration for the headless Qwen Code CLI runner."""

    bin_path: str
    models: tuple[str, ...]
    auth_type: str = DEFAULT_QWEN_CLI_AUTH_TYPE
    primary_topics: tuple[str, ...] = ()


def strip_qwen_cli_prefix(model_name: Any) -> tuple[bool, str]:
    """Return ``(is_qwen_cli, stripped_model_slug)`` while preserving model slug case."""
    txt = clean_scalar_str(model_name) or ""
    if not txt:
        return False, ""
    if txt.lower().startswith(QWEN_CLI_MODEL_PREFIX):
        return True, txt[len(QWEN_CLI_MODEL_PREFIX) :].strip()
    return False, txt


def format_qwen_cli_model_id(model_slug: Any) -> str:
    """Return canonical attribution identifier ``qwen_cli:<model_slug>``."""
    _, slug = strip_qwen_cli_prefix(model_slug)
    return f"{QWEN_CLI_MODEL_PREFIX}{slug}" if slug else ""


def _normalize_qwen_models_tuple(raw_models: Any) -> tuple[str, ...]:
    return normalize_prefixed_model_slugs(raw_models, strip_qwen_cli_prefix)


def _expand_qwen_bin_path(raw_path: Any) -> str:
    txt = clean_scalar_str(raw_path) or ""
    if not txt:
        return ""
    return os.path.expanduser(os.path.expandvars(txt))


def resolve_qwen_cli_config(
    *,
    bin_path: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    auth_type: Optional[str] = None,
    primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
    require_executable: bool = True,
    allow_empty_models: bool = False,
) -> Optional[QwenCliConfig]:
    """Resolve headless Qwen CLI configuration from explicit args or optional environment variables."""
    eff_bin = _expand_qwen_bin_path(
        bin_path if (isinstance(bin_path, str) and bin_path.strip()) else optional_env("QWEN_CLI_BIN", "")
    )
    if not eff_bin:
        return None
    if _parse_bool_flag(require_executable, True):
        if not (os.path.isfile(eff_bin) and os.access(eff_bin, os.X_OK)):
            return None
    eff_models = _normalize_qwen_models_tuple(
        models if models is not None else optional_env("QWEN_CLI_MODELS", "")
    )
    if not eff_models and not _parse_bool_flag(allow_empty_models, False):
        return None
    eff_auth = (
        clean_scalar_str(
            auth_type
            if (isinstance(auth_type, str) and auth_type.strip())
            else optional_env("QWEN_CLI_AUTH_TYPE", DEFAULT_QWEN_CLI_AUTH_TYPE)
        )
        or DEFAULT_QWEN_CLI_AUTH_TYPE
    )
    eff_topics = parse_topic_list(
        primary_topics if primary_topics is not None else optional_env("QWEN_CLI_PRIMARY_TOPICS", "")
    )
    return QwenCliConfig(
        bin_path=eff_bin,
        models=eff_models,
        auth_type=eff_auth,
        primary_topics=eff_topics,
    )


def _extract_assistant_event_text(events: list[Any]) -> str:
    for item in reversed(events):
        if not isinstance(item, dict) or item.get("type") != "assistant":
            continue
        msg = item.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str) and content.strip():
            return strip_think_blocks(content)
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    txt = block.get("text")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
            if parts:
                return strip_think_blocks("\n".join(parts))
    return ""


def _extract_result_event(obj: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    if obj.get("is_error") is True:
        err_obj = obj.get("error")
        err_msg = (
            clean_scalar_str(err_obj.get("message"))
            if isinstance(err_obj, dict)
            else clean_scalar_str(err_obj)
        )
        return None, (err_msg or clean_scalar_str(obj.get("subtype")) or "qwen_cli_error")
    res_txt = strip_think_blocks(obj.get("result")) if isinstance(obj.get("result"), str) else ""
    return (res_txt or None), None


def extract_qwen_cli_text(raw_stdout: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract final response text or error reason from ``qwen --output-format json`` stdout."""
    raw = str(raw_stdout or "").strip()
    if not raw:
        return None, None
    payload = parse_json_payload(raw, default=None)
    if isinstance(payload, list):
        for item in reversed(payload):
            if isinstance(item, dict) and item.get("type") == "result":
                text_out, err_msg = _extract_result_event(item)
                if err_msg:
                    return None, err_msg
                if text_out:
                    return text_out, None
                break
        fallback_txt = _extract_assistant_event_text(payload)
        return (fallback_txt or None), None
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
            return None, (err_msg or "qwen_cli_error")
        return None, None
    return strip_think_blocks(raw) or None, None


def is_hallucinated_tool_call_payload(parsed: Any) -> bool:
    """Return True when a parsed JSON dict looks like a fake CLI tool-call payload (e.g. ``{"command": ...}``)."""
    if not isinstance(parsed, dict) or not parsed:
        return False
    keys = {str(k).strip().lower() for k in parsed}
    return bool(keys) and keys.issubset(_HALLUCINATED_TOOL_CALL_KEYS)


def build_qwen_cli_command(
    config: QwenCliConfig,
    model_slug: str,
    *,
    allow_readonly_tools: bool = False,
) -> list[str]:
    """Build deterministic ``qwen`` CLI invocation flags (strictly headless by default, or read-only SRE mode)."""
    if allow_readonly_tools:
        return [
            config.bin_path,
            "--bare",
            "--auth-type",
            config.auth_type,
            "--chat-recording",
            "false",
            "--output-format",
            "json",
            "--approval-mode",
            "plan",
            "--max-tool-calls",
            str(QWEN_CLI_READONLY_MAX_TOOL_CALLS),
            f"--allowed-tools={','.join(QWEN_CLI_READONLY_TOOLS)}",
            f"--exclude-tools={','.join(QWEN_CLI_READONLY_EXCLUDED_TOOLS)}",
            "--system-prompt",
            QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT,
            "-m",
            model_slug,
        ]
    return [
        config.bin_path,
        "--bare",
        "--auth-type",
        config.auth_type,
        "--chat-recording",
        "false",
        "--output-format",
        "json",
        "--max-tool-calls",
        "0",
        f"--exclude-tools={','.join(QWEN_CLI_EXCLUDED_TOOLS)}",
        "--system-prompt",
        QWEN_CLI_HEADLESS_SYSTEM_PROMPT,
        "-m",
        model_slug,
    ]


def query_qwen_cli_chat(
    prompt: str,
    config: Optional[QwenCliConfig],
    *,
    explicit_model: str = "",
    timeout_sec: float = 240.0,
    require_json: bool = False,
    exec_cwd: Optional[str] = None,
    allow_readonly_tools: bool = False,
    run_fn: Optional[Callable[..., Any]] = None,
    failure_sink: Optional[Callable[[str, str], None]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Query Qwen Code CLI across candidate models via stdin (headless by default, or read-only SRE mode).

    Returns ``(response_text, canonical_model_used)`` on success or ``(None, None)`` on failure.
    ``failure_sink(model_slug, detail)`` is invoked for each failed transport attempt (not for
    non-JSON/hallucinated content rejections) so callers can persist transport health cooldowns.
    """
    if config is None or not config.bin_path or not isinstance(prompt, str) or not prompt.strip():
        return None, None

    candidates: list[str] = []
    _, exp_slug = strip_qwen_cli_prefix(explicit_model)
    if exp_slug:
        candidates.append(exp_slug)
    for m_slug in config.models:
        if m_slug and m_slug not in candidates:
            candidates.append(m_slug)
    if not candidates:
        return None, None

    eff_run = run_fn if callable(run_fn) else subprocess.run
    eff_timeout = safe_pos_float(timeout_sec, default=240.0) or 240.0
    eff_cwd = (
        exec_cwd
        if isinstance(exec_cwd, str) and exec_cwd.strip() and os.path.isdir(exec_cwd)
        else tempfile.gettempdir()
    )
    bin_dir = os.path.dirname(os.path.abspath(config.bin_path))
    run_env = clone_process_env()
    cur_path = run_env.get("PATH", "")
    if bin_dir and bin_dir not in cur_path.split(os.pathsep):
        run_env["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir

    for model_slug in candidates:
        cmd = build_qwen_cli_command(config, model_slug, allow_readonly_tools=allow_readonly_tools)
        try:
            proc = eff_run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
                env=run_env,
                cwd=eff_cwd,
            )
            rc = getattr(proc, "returncode", 1)
            text, err_msg = extract_qwen_cli_text(getattr(proc, "stdout", ""))
            if rc != 0 or not text:
                stderr_snippet = (clean_scalar_str(getattr(proc, "stderr", "")) or "")[:200]
                detail = err_msg or stderr_snippet or f"rc={rc}"
                logger.warning("Qwen CLI attempt with model '%s' failed (%s); trying next.", model_slug, detail)
                if callable(failure_sink):
                    failure_sink(model_slug, detail)
                continue
            if require_json:
                parsed_obj = extract_json_object(text)
                if parsed_obj is None:
                    logger.warning("Qwen CLI model '%s' returned non-JSON output; trying next.", model_slug)
                    continue
                if is_hallucinated_tool_call_payload(parsed_obj):
                    logger.warning(
                        "Qwen CLI model '%s' returned hallucinated tool-call JSON (%s); trying next.",
                        model_slug,
                        ",".join(sorted(str(k) for k in parsed_obj)),
                    )
                    continue
            return text, format_qwen_cli_model_id(model_slug)
        except Exception as exc:
            logger.warning("Qwen CLI attempt with model '%s' failed: %s", model_slug, exc)
            if callable(failure_sink):
                failure_sink(model_slug, str(exc))
    return None, None


__all__ = [
    "DEFAULT_QWEN_CLI_AUTH_TYPE",
    "QWEN_CLI_EXCLUDED_TOOLS",
    "QWEN_CLI_HEADLESS_SYSTEM_PROMPT",
    "QWEN_CLI_MODEL_PREFIX",
    "QWEN_CLI_READONLY_EXCLUDED_TOOLS",
    "QWEN_CLI_READONLY_MAX_TOOL_CALLS",
    "QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT",
    "QWEN_CLI_READONLY_TOOLS",
    "QwenCliConfig",
    "build_qwen_cli_command",
    "classify_qwen_cli_failure",
    "extract_qwen_cli_text",
    "format_qwen_cli_model_id",
    "is_hallucinated_tool_call_payload",
    "query_qwen_cli_chat",
    "resolve_qwen_cli_config",
    "strip_qwen_cli_prefix",
]
