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
from typing import Any, Callable, Optional

from botcore import clean_scalar_str, optional_env
from intelligence.sentiment.llm_transport_base import (
    HEADLESS_ANALYTICAL_SYSTEM_PROMPT,
    HeadlessCliTransportBase,
    extract_cli_dict_payload,
    extract_cli_result_event,
    resolve_headless_cli_config,
    strip_think_blocks,
)
from state_io import parse_json_payload

logger = logging.getLogger("intelligence.sentiment.qwen_cli_runner")

QWEN_CLI_MODEL_PREFIX: str = "qwen_cli:"
DEFAULT_QWEN_CLI_AUTH_TYPE: str = "qwen-subscription"
QWEN_CLI_HEADLESS_SYSTEM_PROMPT: str = HEADLESS_ANALYTICAL_SYSTEM_PROMPT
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
QWEN_CLI_QUOTA_EXHAUSTED_TOKENS: tuple[str, ...] = (
    "used up your weekly credits",
    "weekly credits",
    "credits are expected to reset",
    "out of credits",
    "credit limit",
    "quota exceeded",
    "usage limit",
    "daily credits",
    "monthly credits",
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


@dataclass(frozen=True)
class QwenCliConfig:
    """Resolved runtime configuration for the headless Qwen Code CLI runner."""

    bin_path: str
    models: tuple[str, ...]
    auth_type: str = DEFAULT_QWEN_CLI_AUTH_TYPE
    primary_topics: tuple[str, ...] = ()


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


def is_hallucinated_tool_call_payload(parsed: Any) -> bool:
    """Return True when a parsed JSON dict looks like a fake CLI tool-call payload (e.g. ``{"command": ...}``)."""
    if not isinstance(parsed, dict) or not parsed:
        return False
    keys = {str(k).strip().lower() for k in parsed}
    return bool(keys) and keys.issubset(_HALLUCINATED_TOOL_CALL_KEYS)


class QwenCliTransport(HeadlessCliTransportBase):
    """Level 3 concrete headless Qwen Code CLI transport."""

    name: str = "qwen_cli"
    label: str = "Qwen CLI"
    prefix: str = QWEN_CLI_MODEL_PREFIX
    is_external: bool = True
    supports_readonly_tools: bool = True
    env_prefix: str = "QWEN_CLI"
    transport_label: str = "Qwen CLI"
    auth_failure_tokens: tuple[str, ...] = QWEN_CLI_AUTH_FAILURE_TOKENS
    model_unavailable_tokens: tuple[str, ...] = QWEN_CLI_MODEL_UNAVAILABLE_TOKENS
    quota_exhausted_tokens: tuple[str, ...] = QWEN_CLI_QUOTA_EXHAUSTED_TOKENS
    transient_failure_tokens: tuple[str, ...] = QWEN_CLI_TRANSIENT_FAILURE_TOKENS
    auth_remediation: str = (
        "Re-authenticate the headless Qwen CLI on the trading host "
        "(run `qwen`, then `/auth`, choose qwen-subscription)."
    )
    model_remediation: str = "Verify `QWEN_CLI_MODELS` via `qwen` `/model` and sign-in via `/auth`."
    quota_remediation: str = (
        "Qwen subscription credits are exhausted; routing automatically skips Qwen CLI until reset "
        "and falls back to Claude Code / agy."
    )

    @classmethod
    def resolve_config(
        cls,
        *,
        bin_path: Optional[str] = None,
        models: Optional[str | tuple[str, ...] | list[str]] = None,
        auth_type: Optional[str] = None,
        primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
        require_executable: bool = True,
        allow_empty_models: bool = False,
    ) -> Optional[QwenCliConfig]:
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
        eff_auth = (
            clean_scalar_str(
                auth_type
                if (isinstance(auth_type, str) and auth_type.strip())
                else optional_env("QWEN_CLI_AUTH_TYPE", DEFAULT_QWEN_CLI_AUTH_TYPE)
            )
            or DEFAULT_QWEN_CLI_AUTH_TYPE
        )
        return QwenCliConfig(
            bin_path=eff_bin,
            models=eff_models,
            auth_type=eff_auth,
            primary_topics=eff_topics,
        )

    @classmethod
    def resolve_explicit_config(cls) -> Optional[QwenCliConfig]:
        return cls.resolve_config(allow_empty_models=True)

    @classmethod
    def resolve_runtime_config(cls, client: Any, *, explicit_slug: str = "") -> Optional[QwenCliConfig]:
        return cls.resolve_config(
            bin_path=getattr(client, "_qwen_cli_bin", None),
            models=getattr(client, "_qwen_cli_models", None),
            auth_type=getattr(client, "_qwen_cli_auth_type", None),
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
        eff_query = query_fn if callable(query_fn) else query_qwen_cli_chat
        return eff_query(
            prompt,
            config,
            explicit_model=explicit_model,
            timeout_sec=timeout_sec,
            require_json=require_json,
            exec_cwd=exec_cwd,
            allow_readonly_tools=allow_readonly_tools,
            run_fn=run_fn,
            failure_sink=failure_sink,
        )

    @classmethod
    def extract_text(cls, raw_stdout: Any) -> tuple[Optional[str], Optional[str]]:
        raw = str(raw_stdout or "").strip()
        if not raw:
            return None, None
        payload = parse_json_payload(raw, default=None)
        if isinstance(payload, list):
            for item in reversed(payload):
                if isinstance(item, dict) and item.get("type") == "result":
                    text_out, err_msg = extract_cli_result_event(item, error_label="qwen_cli_error")
                    if err_msg:
                        return None, err_msg
                    if text_out:
                        return text_out, None
                    break
            fallback_txt = _extract_assistant_event_text(payload)
            return (fallback_txt or None), None
        if isinstance(payload, dict):
            return extract_cli_dict_payload(payload, error_label="qwen_cli_error")
        if raw.startswith('[{"type":'):
            # Undecodable CLI event stream: fail the attempt so the next transport answers.
            return None, "qwen_cli_unparseable_event_stream"
        return strip_think_blocks(raw) or None, None

    @classmethod
    def reject_json_payload(cls, model_slug: str, parsed_obj: Any) -> bool:
        if not is_hallucinated_tool_call_payload(parsed_obj):
            return False
        logger.warning(
            "Qwen CLI model '%s' returned hallucinated tool-call JSON (%s); trying next.",
            model_slug,
            ",".join(sorted(str(k) for k in parsed_obj)),
        )
        return True

    @classmethod
    def build_command(
        cls,
        config: QwenCliConfig,
        model_slug: str,
        *,
        allow_readonly_tools: bool = False,
    ) -> list[str]:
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


classify_qwen_cli_failure = QwenCliTransport.classify_failure
strip_qwen_cli_prefix = QwenCliTransport.strip_prefix
format_qwen_cli_model_id = QwenCliTransport.format_model_id
resolve_qwen_cli_config = QwenCliTransport.resolve_config
extract_qwen_cli_text = QwenCliTransport.extract_text
build_qwen_cli_command = QwenCliTransport.build_command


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
    """Query Qwen Code CLI across candidate models via stdin (headless by default, or read-only SRE mode)."""
    return QwenCliTransport.query_chat(
        prompt,
        config,
        explicit_model=explicit_model,
        timeout_sec=timeout_sec,
        require_json=require_json,
        exec_cwd=exec_cwd,
        run_fn=run_fn,
        failure_sink=failure_sink,
        logger=logger,
        command_kwargs={"allow_readonly_tools": allow_readonly_tools},
    )


__all__ = [
    "DEFAULT_QWEN_CLI_AUTH_TYPE",
    "QWEN_CLI_EXCLUDED_TOOLS",
    "QWEN_CLI_HEADLESS_SYSTEM_PROMPT",
    "QWEN_CLI_MODEL_PREFIX",
    "QWEN_CLI_QUOTA_EXHAUSTED_TOKENS",
    "QWEN_CLI_READONLY_EXCLUDED_TOOLS",
    "QWEN_CLI_READONLY_MAX_TOOL_CALLS",
    "QWEN_CLI_READONLY_SRE_SYSTEM_PROMPT",
    "QWEN_CLI_READONLY_TOOLS",
    "QwenCliConfig",
    "QwenCliTransport",
    "build_qwen_cli_command",
    "classify_qwen_cli_failure",
    "extract_qwen_cli_text",
    "format_qwen_cli_model_id",
    "is_hallucinated_tool_call_payload",
    "query_qwen_cli_chat",
    "resolve_qwen_cli_config",
    "strip_qwen_cli_prefix",
]
