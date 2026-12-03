"""Shared config-resolution and attempt-loop seams for headless subscription CLI transports.

Runners keep their own public API, prefix/classification helpers, command builders,
and payload extraction; this module owns only the duplicated transport mechanics.
"""
from __future__ import annotations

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
from state_io import extract_json_object


def extract_cli_result_event(obj: dict[str, Any], *, error_label: str) -> tuple[Optional[str], Optional[str]]:
    """Extract ``(text, error)`` from a CLI JSON ``result`` event."""
    if obj.get("is_error") is True:
        err_obj = obj.get("error")
        err_msg = (
            clean_scalar_str(err_obj.get("message"))
            if isinstance(err_obj, dict)
            else clean_scalar_str(err_obj)
        )
        return None, (err_msg or clean_scalar_str(obj.get("subtype")) or error_label)
    res_txt = strip_think_blocks(obj.get("result")) if isinstance(obj.get("result"), str) else ""
    return (res_txt or None), None


def extract_cli_dict_payload(payload: dict[str, Any], *, error_label: str) -> tuple[Optional[str], Optional[str]]:
    """Extract ``(text, error)`` from a single CLI JSON dict payload (result event or error)."""
    if payload.get("type") == "result" or "is_error" in payload or "result" in payload:
        return extract_cli_result_event(payload, error_label=error_label)
    if "error" in payload:
        err_obj = payload.get("error")
        err_msg = (
            clean_scalar_str(err_obj.get("message"))
            if isinstance(err_obj, dict)
            else clean_scalar_str(err_obj)
        )
        return None, (err_msg or error_label)
    return None, None


def resolve_headless_cli_config(
    *,
    env_prefix: str,
    strip_fn: Callable[[Any], tuple[bool, str]],
    bin_path: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
    require_executable: bool = True,
    allow_empty_models: bool = False,
) -> Optional[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    """Resolve ``(bin_path, models, primary_topics)`` from explicit args or ``<env_prefix>_*`` env vars."""
    raw_bin = bin_path if (isinstance(bin_path, str) and bin_path.strip()) else optional_env(f"{env_prefix}_BIN", "")
    eff_bin = os.path.expanduser(os.path.expandvars(clean_scalar_str(raw_bin) or ""))
    if not eff_bin:
        return None
    if _parse_bool_flag(require_executable, True):
        if not (os.path.isfile(eff_bin) and os.access(eff_bin, os.X_OK)):
            return None
    eff_models = normalize_prefixed_model_slugs(
        models if models is not None else optional_env(f"{env_prefix}_MODELS", ""),
        strip_fn,
    )
    if not eff_models and not _parse_bool_flag(allow_empty_models, False):
        return None
    eff_topics = parse_topic_list(
        primary_topics if primary_topics is not None else optional_env(f"{env_prefix}_PRIMARY_TOPICS", "")
    )
    return eff_bin, eff_models, eff_topics


def run_headless_cli_chat(
    prompt: str,
    *,
    bin_path: str,
    explicit_model: Any,
    config_models: tuple[str, ...],
    strip_fn: Callable[[Any], tuple[bool, str]],
    build_command: Callable[[str], list[str]],
    extract_text: Callable[[Any], tuple[Optional[str], Optional[str]]],
    format_model_id: Callable[[str], str],
    transport_label: str,
    logger: logging.Logger,
    timeout_sec: float = 240.0,
    require_json: bool = False,
    exec_cwd: Optional[str] = None,
    run_fn: Optional[Callable[..., Any]] = None,
    failure_sink: Optional[Callable[[str, str], None]] = None,
    reject_json_payload: Optional[Callable[[str, Any], bool]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Attempt a headless CLI query across candidate models via stdin.

    Returns ``(response_text, canonical_model_used)`` or ``(None, None)`` on failure.
    ``failure_sink(model_slug, detail)`` fires per failed transport attempt (not for content
    rejections); ``reject_json_payload(model_slug, parsed)`` may veto JSON and owns its logging.
    """
    if not bin_path or not isinstance(prompt, str) or not prompt.strip():
        return None, None
    candidates: list[str] = []
    _, exp_slug = strip_fn(explicit_model)
    if exp_slug:
        candidates.append(exp_slug)
    for m_slug in config_models:
        if m_slug and m_slug not in candidates:
            candidates.append(m_slug)
    if not candidates:
        return None, None

    eff_run = run_fn if callable(run_fn) else subprocess.run
    eff_timeout = safe_pos_float(timeout_sec, default=240.0) or 240.0
    eff_cwd = exec_cwd if isinstance(exec_cwd, str) and exec_cwd.strip() and os.path.isdir(exec_cwd) else tempfile.gettempdir()
    bin_dir = os.path.dirname(os.path.abspath(bin_path))
    run_env = clone_process_env()
    cur_path = run_env.get("PATH", "")
    if bin_dir and bin_dir not in cur_path.split(os.pathsep):
        run_env["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir

    for model_slug in candidates:
        cmd = build_command(model_slug)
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
            text, err_msg = extract_text(getattr(proc, "stdout", ""))
            if rc != 0 or not text:
                stderr_snippet = (clean_scalar_str(getattr(proc, "stderr", "")) or "")[:200]
                detail = err_msg or stderr_snippet or f"rc={rc}"
                logger.warning(
                    "%s attempt with model '%s' failed (%s); trying next.", transport_label, model_slug, detail
                )
                if callable(failure_sink):
                    failure_sink(model_slug, detail)
                continue
            if require_json:
                parsed_obj = extract_json_object(text)
                if parsed_obj is None:
                    logger.warning("%s model '%s' returned non-JSON output; trying next.", transport_label, model_slug)
                    continue
                if reject_json_payload is not None and reject_json_payload(model_slug, parsed_obj):
                    continue
            return text, format_model_id(model_slug)
        except Exception as exc:
            logger.warning("%s attempt with model '%s' failed: %s", transport_label, model_slug, exc)
            if callable(failure_sink):
                failure_sink(model_slug, str(exc))
    return None, None


__all__ = [
    "extract_cli_dict_payload",
    "extract_cli_result_event",
    "resolve_headless_cli_config",
    "run_headless_cli_chat",
]
