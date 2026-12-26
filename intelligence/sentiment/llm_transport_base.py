"""3-tier polymorphic LLM transport base contracts, failure classification, and shared CLI mechanics.

Hierarchy:
  - Level 1 ABC: ``LlmTransportBase`` (identity, prefix parsing, failure classification, quota reset parsing,
    live quota probing hook, remediation hints).
  - Level 2 ABC: ``HeadlessCliTransportBase(LlmTransportBase)`` (shared headless CLI config resolution,
    JSON result extraction, and isolated stdin subprocess attempt loop).
  - Level 3 concrete leaves: ``QwenCliTransport``, ``ClaudeCodeTransport``, ``OpenAiCompatTransport``,
    and ``AgyTransport`` (registered declaratively in ``llm_quota_router.py``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses
import datetime
import logging
import os
import re
import subprocess
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Optional
from zoneinfo import ZoneInfo

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clone_process_env,
    normalize_epoch_sec,
    optional_env,
    safe_nonneg_int,
    safe_pos_float,
    split_csv,
)
from core.llm_topics import parse_topic_list
from state_io import extract_json_object

ROUTING_GATING_FAILURE_REASONS: tuple[str, ...] = (
    "auth_expired",
    "model_unavailable",
    "quota_exhausted",
)
MAX_QUOTA_RESET_COOLDOWN_SEC: float = 7.0 * 86400.0
MIN_QUOTA_RESET_COOLDOWN_SEC: float = 60.0
HEADLESS_ANALYTICAL_SYSTEM_PROMPT: str = (
    "You are a stateless analytical engine. "
    "You have NO shell, NO filesystem access, and NO tools. "
    "Analyze strictly the telemetry, [TOPIC MEMORY], and data provided in the user prompt. "
    "Never emit tool calls, pseudo-tool invocations (such as run_shell_command or read_file), "
    "or JSON blocks containing shell commands. "
    "Follow the exact output format requested by the user prompt and always finish with "
    "the exact single JSON object schema requested."
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)

_RESET_CONTEXT_RE = re.compile(
    r"(?:reset(?:s)?\s+in|try\s+again\s+in|retry\s+in|wait\s+(?:for\s+)?|available\s+in)\s+"
    r"((?:\d+\s*(?:days?|d|hours?|hrs?|hr|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)(?:\s*(?:,|and)?\s*)?)+)",
    re.IGNORECASE,
)
_DURATION_TOKEN_RE = re.compile(
    r"(\d+)\s*(days?|d|hours?|hrs?|hr|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)\b",
    re.IGNORECASE,
)
_RESET_ISO_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))\b"
)
# Calendar-style reset hints, e.g. Claude's "resets Dec 12, 5pm (Europe/Bucharest)".
_RESET_CALENDAR_RE = re.compile(
    r"reset(?:s)?\s+([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s+"
    r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b(?:\s*\(([^)]+)\))?",
    re.IGNORECASE,
)
_MONTH_NUMBERS: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_UNIT_SECONDS: dict[str, float] = {
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
}


def strip_think_blocks(raw_text: Any) -> str:
    """Strip closed ``<think>...</think>`` and unclosed ``<think>...`` reasoning tails."""
    txt = str(raw_text or "").strip()
    if not txt:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", txt)
    return _UNCLOSED_THINK_RE.sub("", cleaned).strip()


def normalize_prefixed_model_slugs(
    raw_models: Any,
    strip_fn: Callable[[Any], tuple[bool, str]],
) -> tuple[str, ...]:
    """Normalize CSV or sequence of model names, stripping an optional transport prefix and preserving order."""
    items: Iterable[Any]
    if isinstance(raw_models, str):
        items = split_csv(raw_models)
    elif isinstance(raw_models, (list, tuple)):
        items = raw_models
    else:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        _, slug = strip_fn(item)
        if slug and slug not in seen:
            seen.add(slug)
            out.append(slug)
    return tuple(out)


_DIGIT_TOKEN_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _failure_token_matches(txt: str, tok: str) -> bool:
    """Match a failure token against lowercased error text; pure numeric codes require non-alnum boundaries."""
    if not tok:
        return False
    if tok.isdigit():
        pat = _DIGIT_TOKEN_RE_CACHE.get(tok)
        if pat is None:
            pat = re.compile(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])")
            _DIGIT_TOKEN_RE_CACHE[tok] = pat
        return pat.search(txt) is not None
    return tok in txt


def classify_transport_failure(
    detail: Any,
    *,
    auth_tokens: tuple[str, ...] = (),
    model_tokens: tuple[str, ...] = (),
    quota_tokens: tuple[str, ...] = (),
    transient_tokens: tuple[str, ...] = (),
) -> str:
    """Classify a transport error string into ``auth_expired``, ``model_unavailable``, ``quota_exhausted``, ``transient``, or ``""``."""
    txt = (clean_scalar_str(detail) or "").lower()
    if not txt:
        return ""
    if auth_tokens and any(_failure_token_matches(txt, tok) for tok in auth_tokens):
        return "auth_expired"
    if model_tokens and any(_failure_token_matches(txt, tok) for tok in model_tokens):
        return "model_unavailable"
    if quota_tokens and any(_failure_token_matches(txt, tok) for tok in quota_tokens):
        return "quota_exhausted"
    if transient_tokens and any(_failure_token_matches(txt, tok) for tok in transient_tokens):
        return "transient"
    return ""


def _parse_calendar_reset_sec(txt: str, now_ts: float) -> Optional[float]:
    """Parse a calendar reset hint (``resets Dec 12, 5pm (Europe/Bucharest)``) into remaining seconds."""
    m_cal = _RESET_CALENDAR_RE.search(txt)
    if m_cal is None:
        return None
    mon_s, day_s, hour_s, min_s, ampm, tz_s = m_cal.groups()
    month = _MONTH_NUMBERS.get(mon_s[:3].lower())
    if month is None:
        return None
    hour = (safe_nonneg_int(hour_s, 0) % 12) + (12 if ampm.lower() == "pm" else 0)
    tz = None
    if tz_s:
        try:
            tz = ZoneInfo(tz_s.strip())
        except Exception:
            tz = None
    now_dt = datetime.datetime.fromtimestamp(now_ts, tz=tz)
    try:
        target = datetime.datetime(
            now_dt.year, month, safe_nonneg_int(day_s, 0), hour, safe_nonneg_int(min_s or "0", 0), tzinfo=tz
        )
        if target.timestamp() <= now_ts:
            target = target.replace(year=now_dt.year + 1)
    except ValueError:
        return None
    return target.timestamp() - now_ts


def parse_quota_reset_cooldown_sec(
    detail: Any,
    *,
    now_ts: Optional[float] = None,
) -> Optional[float]:
    """Parse a quota reset duration, ISO timestamp, or calendar hint from an API error message.

    Returns remaining seconds clamped to ``[MIN_QUOTA_RESET_COOLDOWN_SEC, MAX_QUOTA_RESET_COOLDOWN_SEC]``,
    or ``None`` when no reset hint is present.
    """
    txt = clean_scalar_str(detail) or ""
    if not txt:
        return None
    eff_now = safe_pos_float(now_ts, default=None) or time.time()

    m_ctx = _RESET_CONTEXT_RE.search(txt)
    if m_ctx:
        total_sec = 0.0
        for num_s, unit_s in _DURATION_TOKEN_RE.findall(m_ctx.group(1)):
            mult = _UNIT_SECONDS.get(unit_s.lower(), 0.0)
            if mult > 0.0:
                total_sec += safe_nonneg_int(num_s, 0) * mult
        if total_sec > 0.0:
            return max(MIN_QUOTA_RESET_COOLDOWN_SEC, min(MAX_QUOTA_RESET_COOLDOWN_SEC, total_sec))

    m_iso = _RESET_ISO_RE.search(txt)
    if m_iso:
        reset_epoch = normalize_epoch_sec(m_iso.group(1), default=None, allow_iso=True)
        if reset_epoch is not None and reset_epoch > eff_now:
            delta = reset_epoch - eff_now
            return max(MIN_QUOTA_RESET_COOLDOWN_SEC, min(MAX_QUOTA_RESET_COOLDOWN_SEC, delta))
    cal_sec = _parse_calendar_reset_sec(txt, eff_now)
    if cal_sec is not None:
        return max(MIN_QUOTA_RESET_COOLDOWN_SEC, min(MAX_QUOTA_RESET_COOLDOWN_SEC, cal_sec))
    return None


def format_duration_human(seconds: float) -> str:
    """Format a duration in seconds as concise human-readable text (e.g. ``4d 22h``, ``5h 10m``, ``15m``)."""
    secs = safe_nonneg_int(round(safe_pos_float(seconds, default=0.0) or 0.0), 0)
    if secs < 60:
        return f"{secs}s"
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    if days > 0:
        return f"{days}d {hours}h" if hours > 0 else f"{days}d"
    if hours > 0:
        return f"{hours}h {minutes}m" if minutes > 0 else f"{hours}h"
    return f"{minutes}m"


class LlmTransportBase(ABC):
    """Level 1 abstract contract for every LLM transport backend (CLI or REST)."""

    name: str = ""
    label: str = ""
    prefix: str = ""
    is_external: bool = True
    supports_readonly_tools: bool = False
    # When True, an explicitly requested model is attempted alone and sibling fallback is deferred
    # to the router's cross-transport chain (so a same-subscription sibling never burns quota before
    # the cross-account rescue). Transports whose configured models are same-account effort variants
    # (e.g. qwen) keep intra-transport sibling fallback and leave this False.
    restrict_explicit_to_single_model: bool = False
    auth_failure_tokens: tuple[str, ...] = ()
    model_unavailable_tokens: tuple[str, ...] = ()
    quota_exhausted_tokens: tuple[str, ...] = ()
    transient_failure_tokens: tuple[str, ...] = ()
    auth_remediation: str = ""
    model_remediation: str = ""
    quota_remediation: str = ""

    @classmethod
    def strip_prefix(cls, model_name: Any) -> tuple[bool, str]:
        """Return ``(matches_transport, stripped_model_slug)`` while preserving model slug case."""
        txt = clean_scalar_str(model_name) or ""
        if not txt:
            return False, ""
        if cls.prefix and txt.lower().startswith(cls.prefix.lower()):
            return True, txt[len(cls.prefix) :].strip()
        return False, txt

    @classmethod
    def format_model_id(cls, model_slug: Any) -> str:
        """Return canonical attribution identifier ``<prefix><model_slug>``."""
        _, slug = cls.strip_prefix(model_slug)
        if not slug:
            return ""
        return f"{cls.prefix}{slug}" if cls.prefix else slug

    @classmethod
    def classify_failure(cls, detail: Any) -> str:
        """Classify a transport error detail into canonical failure reason buckets."""
        return classify_transport_failure(
            detail,
            auth_tokens=cls.auth_failure_tokens,
            model_tokens=cls.model_unavailable_tokens,
            quota_tokens=cls.quota_exhausted_tokens,
            transient_tokens=cls.transient_failure_tokens,
        )

    @classmethod
    def remediation_for(cls, reason: str) -> str:
        """Return operator remediation instructions for a routing-gating failure reason."""
        if reason == "auth_expired":
            return cls.auth_remediation or f"Re-authenticate the '{cls.name}' transport on the trading host."
        if reason == "model_unavailable":
            return cls.model_remediation or f"Verify configured '{cls.name}' model slugs."
        if reason == "quota_exhausted":
            return cls.quota_remediation or (
                f"Subscription quota exhausted for '{cls.name}'; wait for window reset or switch tier/account."
            )
        return ""

    @classmethod
    @abstractmethod
    def resolve_config(cls, **kwargs: Any) -> Any:
        """Resolve transport runtime configuration from env vars or explicit overrides."""

    @classmethod
    def resolve_explicit_config(cls) -> Any:
        """Resolve transport config when an explicit model slug is passed via topic override."""
        return cls.resolve_config()

    @classmethod
    def resolve_runtime_config(cls, client: Any, *, explicit_slug: str = "") -> Any:
        """Resolve runtime transport config from ``LlmClient`` instance overrides or env defaults."""
        return cls.resolve_explicit_config() if explicit_slug else cls.resolve_config()

    @classmethod
    def filter_models(
        cls,
        cfg: Any,
        *,
        explicit_slug: str = "",
        is_degraded: Optional[Callable[[str], bool]] = None,
    ) -> Any:
        """Drop degraded trading models from ``cfg.models`` unless explicitly requested."""
        if cfg is None or not callable(is_degraded):
            return cfg
        if explicit_slug and is_degraded(explicit_slug):
            return cfg
        models = getattr(cfg, "models", ()) or ()
        non_degraded = tuple(m for m in models if not is_degraded(m))
        if not non_degraded and not explicit_slug:
            return None
        return dataclasses.replace(cfg, models=non_degraded)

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
        """Execute a single prompt against this transport using a uniform polymorphic signature."""
        raise NotImplementedError(f"Transport '{cls.name}' does not implement execute()")

    @classmethod
    def resolve_extreme_model(cls) -> str:
        """Return formatted extreme-stakes model ID for this transport when configured, else ``""``."""
        return ""

    @classmethod
    def probe_quota(cls, *, now_ts: Optional[float] = None, **kwargs: Any) -> Optional[dict[str, Any]]:
        """Probe live quota/usage snapshot for this transport, or ``None`` if unsupported/unavailable."""
        return None


def extract_cli_result_event(obj: dict[str, Any], *, error_label: str) -> tuple[Optional[str], Optional[str]]:
    """Extract ``(text, error)`` from a CLI JSON ``result`` event."""
    if obj.get("is_error") is True:
        err_obj = obj.get("error")
        err_msg = (
            clean_scalar_str(err_obj.get("message"))
            if isinstance(err_obj, dict)
            else clean_scalar_str(err_obj)
        )
        # Claude Code reports error results with the human message in ``result`` and the
        # machine code in ``api_error`` (no ``error`` field); keep both for classification.
        if not err_msg:
            err_msg = clean_scalar_str(obj.get("result"))
        api_err = clean_scalar_str(obj.get("api_error"))
        if api_err and api_err not in (err_msg or ""):
            err_msg = f"{api_err}: {err_msg}" if err_msg else api_err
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
    child_env: Optional[Mapping[str, str]] = None,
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
    eff_cwd = (
        exec_cwd
        if isinstance(exec_cwd, str) and exec_cwd.strip() and os.path.isdir(exec_cwd)
        else tempfile.gettempdir()
    )
    bin_dir = os.path.dirname(os.path.abspath(bin_path))
    run_env = clone_process_env(child_env)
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


class HeadlessCliTransportBase(LlmTransportBase):
    """Level 2 abstract base for isolated headless subscription CLI transports (Qwen CLI, Claude Code)."""

    env_prefix: str = ""
    transport_label: str = ""

    @classmethod
    @abstractmethod
    def build_command(cls, config: Any, model_slug: str, **kwargs: Any) -> list[str]:
        """Build deterministic CLI argv for one model attempt."""

    @classmethod
    @abstractmethod
    def extract_text(cls, raw_stdout: Any) -> tuple[Optional[str], Optional[str]]:
        """Extract ``(response_text, error_detail)`` from CLI stdout."""

    @classmethod
    def resolve_extreme_model(cls) -> str:
        """Resolve optional ``<ENV_PREFIX>_EXTREME_MODEL`` formatted for this headless CLI transport."""
        if not cls.env_prefix:
            return ""
        raw = clean_scalar_str(optional_env(f"{cls.env_prefix}_EXTREME_MODEL", "")) or ""
        return cls.format_model_id(raw) if raw else ""

    @classmethod
    def reject_json_payload(cls, model_slug: str, parsed_obj: Any) -> bool:
        """Optional hook to reject invalid/hallucinated JSON payloads before accepting a response."""
        return False

    @classmethod
    def child_env(cls) -> dict[str, str]:
        """Environment variables for the CLI process on top of this process's own (none by default)."""
        return {}

    @classmethod
    def query_chat(
        cls,
        prompt: str,
        config: Any,
        *,
        explicit_model: str = "",
        timeout_sec: float = 240.0,
        require_json: bool = False,
        exec_cwd: Optional[str] = None,
        run_fn: Optional[Callable[..., Any]] = None,
        failure_sink: Optional[Callable[[str, str], None]] = None,
        logger: Optional[logging.Logger] = None,
        command_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        """Run a headless CLI query across configured candidate models using subclass hooks."""
        if config is None:
            return None, None
        cmd_kw = command_kwargs if isinstance(command_kwargs, dict) else {}
        eff_logger = logger or logging.getLogger(cls.__module__)
        return run_headless_cli_chat(
            prompt,
            bin_path=config.bin_path,
            explicit_model=explicit_model,
            config_models=config.models,
            strip_fn=cls.strip_prefix,
            build_command=lambda slug: cls.build_command(config, slug, **cmd_kw),
            extract_text=cls.extract_text,
            format_model_id=cls.format_model_id,
            transport_label=cls.transport_label,
            logger=eff_logger,
            timeout_sec=timeout_sec,
            require_json=require_json,
            exec_cwd=exec_cwd,
            run_fn=run_fn,
            failure_sink=failure_sink,
            reject_json_payload=cls.reject_json_payload,
            child_env=cls.child_env(),
        )


__all__ = [
    "HEADLESS_ANALYTICAL_SYSTEM_PROMPT",
    "HeadlessCliTransportBase",
    "LlmTransportBase",
    "MAX_QUOTA_RESET_COOLDOWN_SEC",
    "MIN_QUOTA_RESET_COOLDOWN_SEC",
    "ROUTING_GATING_FAILURE_REASONS",
    "classify_transport_failure",
    "extract_cli_dict_payload",
    "extract_cli_result_event",
    "format_duration_human",
    "normalize_prefixed_model_slugs",
    "parse_quota_reset_cooldown_sec",
    "resolve_headless_cli_config",
    "run_headless_cli_chat",
    "strip_think_blocks",
]
