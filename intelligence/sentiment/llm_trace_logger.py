"""intelligence/sentiment/llm_trace_logger.py -- Bounded per-topic LLM prompt/response trace archiver.

Archives full initialization prompts, intermediate/resume prompts, and complete model responses
under ``logs/llm_traces/<topic_key>/`` so stateless transports (e.g. headless Qwen CLI) retain full
human-readable decision history alongside Antigravity threads. The newest files stay readable in place
(ring buffer); older ones move, compressed, to the sibling ``archive`` directory (``logs/archive``), where
``manage_logs.sh`` deletes them after ``LOG_DELETE_AFTER_DAYS``.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import re
import time
from typing import Any, Optional

from botcore import optional_env, safe_nonneg_float, safe_nonneg_int, safe_pos_float
from core.llm_topics import canonical_topic_key
from state_io import atomic_gzip_file, atomic_write_text

logger = logging.getLogger("intelligence.sentiment.llm_trace_logger")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_LLM_TRACE_MAX_FILES: int = 50
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_token(raw: Any, fallback: str) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return fallback
    cleaned = _SAFE_TOKEN_RE.sub("_", txt).strip("._-")
    return cleaned[:64] if cleaned else fallback


def resolve_llm_trace_dir(trace_dir: Optional[str] = None) -> str:
    """Resolve root directory for LLM prompt/response traces (default ``logs/llm_traces``)."""
    raw = (
        trace_dir
        if isinstance(trace_dir, str) and trace_dir.strip()
        else (optional_env("LLM_TRACE_DIR", "") or "").strip()
    )
    if raw:
        return os.path.abspath(os.path.expanduser(raw))
    return os.path.join(_REPO_ROOT, "logs", "llm_traces")


def resolve_llm_trace_max_files(max_files: Optional[int] = None) -> int:
    """Return bounded ring-buffer retention per topic (0 disables trace archival)."""
    if max_files is not None:
        return safe_nonneg_int(max_files, DEFAULT_LLM_TRACE_MAX_FILES)
    raw = (optional_env("LLM_TRACE_MAX_FILES_PER_TOPIC", "") or "").strip()
    if not raw:
        return DEFAULT_LLM_TRACE_MAX_FILES
    return safe_nonneg_int(raw, DEFAULT_LLM_TRACE_MAX_FILES)


def record_llm_trace(
    *,
    topic_key: Optional[str],
    prompt: str,
    response: Optional[str],
    requested_model: str,
    model_used: Optional[str],
    prompt_mode: str = "full",
    status: str = "OK",
    latency_sec: float = 0.0,
    now_ts: Optional[float] = None,
    trace_dir: Optional[str] = None,
    max_files: Optional[int] = None,
) -> Optional[str]:
    """Write a timestamped LLM prompt/response trace file and prune oldest files beyond retention."""
    retention = resolve_llm_trace_max_files(max_files)
    if retention <= 0:
        return None
    if not isinstance(prompt, str) or not prompt.strip():
        return None

    ts = safe_pos_float(now_ts, default=None) or time.time()
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    ts_utc_str = dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    ts_file_str = dt.strftime("%Y-%m-%d_%H%M%S") + f"_{dt.microsecond // 1000:03d}"

    resolved_topic = canonical_topic_key(topic_key) if topic_key else ""
    topic_slug = _sanitize_token(resolved_topic or topic_key, "detached")
    eff_model_used = (model_used or "").strip()
    model_slug = _sanitize_token(eff_model_used or requested_model, "unknown")
    status_slug = _sanitize_token(status, "ok").lower()

    root_dir = resolve_llm_trace_dir(trace_dir)
    topic_dir = os.path.join(root_dir, topic_slug)
    filename = f"{ts_file_str}_{model_slug}_{status_slug}.txt"
    target_path = os.path.join(topic_dir, filename)

    resp_text = response if isinstance(response, str) and response.strip() else "<NONE>"
    header_lines = (
        "=" * 80,
        f"TIMESTAMP_UTC:  {ts_utc_str}",
        f"TOPIC:          {resolved_topic or 'detached'}",
        f"PROMPT_MODE:    {prompt_mode}",
        f"REQUESTED:      {requested_model or '<none>'}",
        f"MODEL_USED:     {eff_model_used or '<none>'}",
        f"STATUS:         {status}",
        f"LATENCY_SEC:    {safe_nonneg_float(latency_sec, 0.0):.2f}",
        f"PROMPT_CHARS:   {len(prompt)}",
        f"RESPONSE_CHARS: {len(response) if isinstance(response, str) else 0}",
        "=" * 80,
        "",
        "=== PROMPT ===",
        prompt,
        "",
        "=== RESPONSE ===",
        resp_text,
        "",
    )
    content = "\n".join(header_lines)

    try:
        atomic_write_text(target_path, content, encoding="utf-8", fsync=False)
        _prune_old_traces(topic_dir, retention)
        return target_path
    except Exception as exc:
        logger.debug("Failed archiving LLM trace for topic %s: %s", topic_slug, exc)
        return None


def _prune_old_traces(topic_dir: str, retention: int) -> None:
    try:
        entries = sorted(
            name for name in os.listdir(topic_dir) if name.endswith(".txt")
        )
    except OSError:
        return
    overflow = len(entries) - retention
    if overflow <= 0:
        return
    topic_slug = os.path.basename(topic_dir)
    archive_dir = os.path.join(os.path.dirname(os.path.dirname(topic_dir)), "archive")
    for old_name in entries[:overflow]:
        old_path = os.path.join(topic_dir, old_name)
        try:
            # ``.log.gz``: the age-based log retention deletes it and the nightly backup skips it, like any log.
            atomic_gzip_file(old_path, os.path.join(archive_dir, f"llm_trace_{topic_slug}_{old_name[:-4]}.log.gz"), remove_source=True)
        except Exception:
            try:
                os.remove(old_path)
            except OSError:
                pass


__all__ = [
    "DEFAULT_LLM_TRACE_MAX_FILES",
    "record_llm_trace",
    "resolve_llm_trace_dir",
    "resolve_llm_trace_max_files",
]
