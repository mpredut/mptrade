"""LLM quota probing, credit accounting, and dynamic model routing for LlmClient."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import importlib
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence

from botcore import (
    _parse_bool_flag,
    bool_env,
    clean_scalar_str,
    fetch_json_post,
    first_epoch_sec,
    first_pos_float,
    float_env,
    is_cache_fresh,
    is_unmocked_llm_query_allowed,
    normalize_epoch_sec,
    optional_env,
    resolve_llm_timeout_sec,
    resolve_patched_attr,
    safe_float,
    safe_nonneg_int,
    safe_pos_float,
    split_csv,
)
from cachepaths import LLM_QUOTA_STATUS_FILENAME, cache_path
from core.llm_topics import (
    TOPIC_SPECS,
    canonical_topic_key,
    resolve_configured_llm_models,
    topic_spec,
)
from intelligence.sentiment.claude_code_runner import (
    ClaudeCodeTransport,
    resolve_claude_code_config,
)
from intelligence.sentiment.llm_transport_base import (
    LlmTransportBase,
    ROUTING_GATING_FAILURE_REASONS,
    format_duration_human,
    parse_quota_reset_cooldown_sec,
)
from intelligence.sentiment.openai_compat_rest import (
    OpenAiCompatTransport,
    format_openai_compat_model_id,
    resolve_openai_compat_config,
    strip_openai_compat_prefix,
)
from intelligence.sentiment.qwen_cli_runner import (
    QwenCliTransport,
    resolve_qwen_cli_config,
)
from state_io import read_json_dict, save_json_state
from state_stores.llm_quota_status import LlmQuotaStatusStore

_agy_paths = importlib.import_module("orchestratorOS.agy.paths")
resolve_bot_cli_base = _agy_paths.resolve_bot_cli_base

logger = logging.getLogger("intelligence.sentiment.llm_client")

QUOTA_API_URL = "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota"
LOAD_ASSIST_API_URL = "https://daily-cloudcode-pa.googleapis.com/v1internal:loadCodeAssist"
AGY_QUOTA_USER_AGENT = "antigravity/1.4.12"

_ORIG_LLM_DEFAULTS: Dict[str, Any] = {
    "cache_path": cache_path,
    "read_json_dict": read_json_dict,
    "save_json_state": save_json_state,
    "fetch_json_post": fetch_json_post,
    "resolve_bot_cli_base": resolve_bot_cli_base,
    "QUOTA_API_URL": QUOTA_API_URL,
    "LOAD_ASSIST_API_URL": LOAD_ASSIST_API_URL,
}


def _llm_attr(attr_name: str, current_val: Any) -> Any:
    orig = _ORIG_LLM_DEFAULTS.get(attr_name, current_val)
    return resolve_patched_attr(
        attr_name,
        orig,
        local_val=current_val,
        defaults=(orig,),
        modules=("intelligence.sentiment.llm_client", __name__),
    )


_EFFORT_SUFFIXES: tuple[str, ...] = ("-xhigh", "-high", "-medium", "-low")
_FLASH_EFFORT_SUFFIXES: tuple[str, ...] = ("-high", "-medium", "-low")
AGY_TRANSPORT_NAME: str = "agy"
VALID_QUOTA_ALERT_SCOPES: tuple[str, ...] = (
    "active_primary",
    "strict_per_topic",
    "all_configured",
    "off",
)

EXTERNAL_TRANSPORTS: tuple[type[LlmTransportBase], ...] = (
    QwenCliTransport,
    OpenAiCompatTransport,
    ClaudeCodeTransport,
)
EXTERNAL_TRANSPORT_BY_NAME: dict[str, type[LlmTransportBase]] = {
    transport_cls.name: transport_cls for transport_cls in EXTERNAL_TRANSPORTS
}
# Declarative secondary external fallback chains when an external primary is down/exhausted
# (tried before burning AGY quota), and last-resort resilience order after AGY failure.
PRIMARY_EXTERNAL_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    "qwen_cli": ("claude_code",),
    # After the cross-account qwen rescue, revisit claude_code for its next untried configured
    # model (e.g. sonnet after opus) so a sibling fallback never burns the same subscription
    # window before the separate qwen account gets a chance.
    "claude_code": ("qwen_cli", "claude_code"),
    "openai_compat": ("qwen_cli", "claude_code"),
}
# External primaries that, together with agy, make up the primary LLM set of the owner's alert.
PRIMARY_EXTERNAL_TRANSPORTS: tuple[str, ...] = ("claude_code", "qwen_cli")
RESILIENCE_FALLBACK_ORDER: tuple[str, ...] = ("openai_compat", "qwen_cli", "claude_code")
SELF_HEAL_RESILIENCE_FALLBACK_ORDER: tuple[str, ...] = ("claude_code", "qwen_cli", "openai_compat")


@dataclass(frozen=True)
class TopicPrimaryRoute:
    """Resolved primary transport and model for a canonical LLM topic."""

    topic_key: str
    transport: str
    model: str
    source: str
    is_external: bool
    transport_ready: bool


def parse_model_transport(model_name: Any) -> tuple[str, str, bool]:
    """Return ``(transport_name, stripped_slug, is_external)`` from a configured model identifier."""
    cleaned = model_name.strip() if isinstance(model_name, str) else ""
    if not cleaned:
        return "", "", False
    for transport_cls in EXTERNAL_TRANSPORTS:
        matched, slug = transport_cls.strip_prefix(cleaned)
        if matched:
            return transport_cls.name, slug, True
    return AGY_TRANSPORT_NAME, cleaned, False


def is_external_transport_model(model_name: Any) -> bool:
    """Return True when ``model_name`` targets a registered non-agy external transport."""
    return parse_model_transport(model_name)[2]


def normalize_model_identity(model_name: Any) -> str:
    """Return canonical lowercase model leaf slug stripped of transport/vendor prefixes (e.g. ``openai_compat:google/``)."""
    _, slug, _ = parse_model_transport(model_name)
    low = slug.lower()
    if "/" in low:
        low = low.rsplit("/", 1)[-1].strip()
    return low


def model_family_base(model_name: str) -> str:
    """Strip standard effort suffixes (-xhigh/-high/-medium/-low) to obtain the canonical model family."""
    cleaned = normalize_model_identity(model_name)
    for suffix in _EFFORT_SUFFIXES:
        if cleaned.endswith(suffix):
            return cleaned[: -len(suffix)]
    return cleaned


def is_gemini_flash_model(model_name: str) -> bool:
    """Return True for Gemini Flash family slugs (eligible on both paid and free-tier pools)."""
    low = normalize_model_identity(model_name)
    return low.startswith("gemini-") and "flash" in low


def is_gemini_paid_model(model_name: str) -> bool:
    """Return True for non-Flash paid Gemini family slugs (e.g. Neon, Carbon, Pro, future series)."""
    low = normalize_model_identity(model_name)
    return low.startswith("gemini-") and not is_gemini_flash_model(low)


def is_claude_model(model_name: str) -> bool:
    """Return True for Anthropic Claude model slugs."""
    low = normalize_model_identity(model_name)
    return low.startswith("claude-")


def is_degraded_trading_model(model_name: Any) -> bool:
    """Return True for low-effort, Flash, or legacy REST models unsuitable for live enforce trading."""
    low = normalize_model_identity(model_name)
    if not low:
        return False
    return (
        low.endswith("-low")
        or is_gemini_flash_model(low)
        or low.endswith(("-flash", "-flashx"))
        or "-flash-" in low
        or low.startswith(("gemini-2.5", "gemini-2.0", "gemini-1.5"))
    )


def _snapshot_model_exhausted(
    model_id: str,
    quota_snapshot: Optional[Mapping[str, Any]],
    now_ts: float,
) -> bool:
    """Return True when ``model_id`` (canonical prefixed form) has an active runtime_exhausted entry."""
    rt_ex = (
        quota_snapshot.get("runtime_exhausted")
        if isinstance(quota_snapshot, Mapping) and isinstance(quota_snapshot.get("runtime_exhausted"), Mapping)
        else {}
    )
    return _is_model_runtime_exhausted(rt_ex, model_id, now_ts)


def _first_eligible_transport_model(
    models: Iterable[str],
    format_fn: Any,
    *,
    allow_degraded: bool = False,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
    now_ts: Optional[float] = None,
) -> str:
    allow_deg = _parse_bool_flag(allow_degraded, False)
    eff_now = safe_pos_float(now_ts, default=None) or time.time()
    for slug in models:
        if not slug or (not allow_deg and is_degraded_trading_model(slug)):
            continue
        formatted = str(format_fn(slug) or "")
        if formatted and _snapshot_model_exhausted(formatted, quota_snapshot, eff_now):
            continue
        return formatted
    return ""


def _resolve_transport_cls(transport_name: str) -> Optional[type[LlmTransportBase]]:
    key = transport_name.strip().lower() if isinstance(transport_name, str) else ""
    return EXTERNAL_TRANSPORT_BY_NAME.get(key)


def _is_external_transport_ready(
    transport_cls: type[LlmTransportBase],
    *,
    explicit_slug: str = "",
    allow_degraded: bool = False,
    cfg: Any = None,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> tuple[bool, str]:
    """Return ``(is_ready, formatted_model_id)`` for a registered external transport class."""
    if cfg is None:
        cfg = transport_cls.resolve_explicit_config() if explicit_slug else transport_cls.resolve_config()
    if cfg is None:
        return False, ""
    eff_snap = (
        quota_snapshot
        if isinstance(quota_snapshot, Mapping)
        else LlmQuotaRouterMixin._load_current_quota_snapshot()
    )
    if explicit_slug:
        formatted = str(transport_cls.format_model_id(explicit_slug) or "")
        ready = bool(formatted) and not _snapshot_model_exhausted(formatted, eff_snap, time.time())
        model_id = formatted if ready else ""
    else:
        models = getattr(cfg, "models", ()) or ()
        model_id = _first_eligible_transport_model(
            models, transport_cls.format_model_id, allow_degraded=allow_degraded,
            quota_snapshot=eff_snap,
        )
        ready = bool(model_id)
    if ready and LlmQuotaRouterMixin.external_transport_failure_active(
        transport_cls.name, quota_snapshot=quota_snapshot
    ):
        return False, ""
    return ready, model_id


def _resolve_transport_model(
    transport_cls: type[LlmTransportBase],
    cfg: Any,
    *,
    allow_degraded: bool = False,
    topic_key: str = "",
    check_health: bool = False,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return canonical formatted model ID for ``transport_cls`` from ``cfg``, honoring optional topic/health filters."""
    models = getattr(cfg, "models", ()) if cfg is not None else ()
    if not models:
        return ""
    if topic_key:
        resolved = canonical_topic_key(topic_key)
        if not resolved or resolved not in (getattr(cfg, "primary_topics", ()) or ()):
            return ""
    if check_health and LlmQuotaRouterMixin.external_transport_failure_active(
        transport_cls.name, quota_snapshot=quota_snapshot
    ):
        return ""
    eff_snap = (
        quota_snapshot
        if isinstance(quota_snapshot, Mapping)
        else LlmQuotaRouterMixin._load_current_quota_snapshot()
    )
    return _first_eligible_transport_model(
        models, transport_cls.format_model_id, allow_degraded=allow_degraded,
        quota_snapshot=eff_snap,
    )


def resolve_configured_openai_compat_model(
    *,
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    allow_degraded: bool = False,
) -> str:
    """Return canonical ``openai_compat:<slug>`` for the first eligible configured REST fallback model, or ``""``."""
    cfg = resolve_openai_compat_config(url=url, api_key=api_key, models=models)
    return _resolve_transport_model(OpenAiCompatTransport, cfg, allow_degraded=allow_degraded)


def resolve_configured_qwen_cli_model(
    *,
    bin_path: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    auth_type: Optional[str] = None,
    primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
    allow_degraded: bool = False,
    require_executable: bool = True,
) -> str:
    """Return canonical ``qwen_cli:<slug>`` for the first eligible configured Qwen CLI model, or ``""``."""
    cfg = resolve_qwen_cli_config(
        bin_path=bin_path,
        models=models,
        auth_type=auth_type,
        primary_topics=primary_topics,
        require_executable=require_executable,
    )
    return _resolve_transport_model(QwenCliTransport, cfg, allow_degraded=allow_degraded)


def resolve_claude_code_fallback_model(*, quota_snapshot: Optional[Mapping[str, Any]] = None) -> str:
    """Return canonical ``claude_code:<slug>`` for the first healthy configured subscription fallback model, or ``""``."""
    return _resolve_transport_model(
        ClaudeCodeTransport,
        resolve_claude_code_config(),
        check_health=True,
        quota_snapshot=quota_snapshot,
    )


def resolve_transport_extreme_model(
    transport_name: str,
    *,
    allow_degraded: bool = False,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return formatted extreme-stakes model ID for ``transport_name`` when configured, non-degraded, and not quota-exhausted."""
    ext_cls = _resolve_transport_cls(transport_name)
    if ext_cls is None:
        return ""
    model_id = ext_cls.resolve_extreme_model()
    if not model_id:
        return ""
    if not _parse_bool_flag(allow_degraded, False) and is_degraded_trading_model(model_id):
        return ""
    snap = (
        quota_snapshot
        if isinstance(quota_snapshot, Mapping)
        else LlmQuotaRouterMixin._load_current_quota_snapshot()
    )
    if _snapshot_model_exhausted(model_id, snap, time.time()):
        return ""
    return model_id


def resolve_secondary_external_fallback_chain(
    failed_transport: str,
    *,
    tried_models: Iterable[str] = (),
    allow_degraded: bool = False,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> list[tuple[str, str]]:
    """Return ordered ``(transport_name, formatted_model_id)`` secondary fallback candidates.

    Walks ``PRIMARY_EXTERNAL_FALLBACK_ORDER`` for the failed transport, picking the first eligible
    configured model per entry that is healthy and not already in ``tried_models``. A transport may
    appear twice (e.g. claude_code after qwen) so its next untried sibling model is offered later in
    the chain, keeping cross-account rescue ahead of same-subscription sibling fallback.
    """
    key = failed_transport.strip().lower() if isinstance(failed_transport, str) else ""
    tried = {str(m).strip().lower() for m in tried_models if str(m).strip()}
    allow_deg = _parse_bool_flag(allow_degraded, False)
    out: list[tuple[str, str]] = []
    for cand_name in PRIMARY_EXTERNAL_FALLBACK_ORDER.get(key, ()):
        ext_cls = EXTERNAL_TRANSPORT_BY_NAME.get(cand_name)
        if ext_cls is None:
            continue
        cfg = ext_cls.resolve_config()
        if cfg is None:
            continue
        for slug in (getattr(cfg, "models", ()) or ()):
            if not slug or (not allow_deg and is_degraded_trading_model(slug)):
                continue
            model_id = str(ext_cls.format_model_id(slug) or "")
            if not model_id or model_id.lower() in tried:
                continue
            ready, _ = _is_external_transport_ready(
                ext_cls, explicit_slug=slug, allow_degraded=allow_degraded, quota_snapshot=quota_snapshot
            )
            if not ready:
                continue
            out.append((ext_cls.name, model_id))
            tried.add(model_id.lower())
            break
    return out


def resolve_secondary_external_fallback(
    failed_transport: str,
    *,
    allow_degraded: bool = False,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> tuple[str, str]:
    """Return ``(transport_name, formatted_model_id)`` for the first healthy secondary external fallback."""
    chain = resolve_secondary_external_fallback_chain(
        failed_transport, allow_degraded=allow_degraded, quota_snapshot=quota_snapshot
    )
    return chain[0] if chain else ("", "")


def resolve_qwen_cli_primary_model(
    topic_key: str,
    *,
    bin_path: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    auth_type: Optional[str] = None,
    primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
    allow_degraded: bool = False,
    require_executable: bool = True,
) -> str:
    """Return canonical ``qwen_cli:<slug>`` when ``topic_key`` is configured for primary Qwen CLI routing."""
    if not canonical_topic_key(topic_key):
        return ""
    cfg = resolve_qwen_cli_config(
        bin_path=bin_path,
        models=models,
        auth_type=auth_type,
        primary_topics=primary_topics,
        require_executable=require_executable,
    )
    return _resolve_transport_model(
        QwenCliTransport, cfg, allow_degraded=allow_degraded, topic_key=topic_key
    )


def _route_for_configured_model(
    resolved_topic: str,
    raw_model: str,
    *,
    source: str,
    allow_degraded: bool,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> TopicPrimaryRoute:
    t_name, slug, is_ext = parse_model_transport(raw_model)
    if is_ext:
        ext_cls = _resolve_transport_cls(t_name)
        ready, fmt = (
            _is_external_transport_ready(
                ext_cls, explicit_slug=slug, allow_degraded=allow_degraded, quota_snapshot=quota_snapshot
            )
            if ext_cls is not None
            else (False, "")
        )
        return TopicPrimaryRoute(
            topic_key=resolved_topic,
            transport=t_name,
            model=fmt or raw_model,
            source=source,
            is_external=True,
            transport_ready=ready,
        )
    return TopicPrimaryRoute(
        topic_key=resolved_topic,
        transport=AGY_TRANSPORT_NAME,
        model=raw_model,
        source=source,
        is_external=False,
        transport_ready=bool(raw_model),
    )


def resolve_topic_primary_route(
    topic_key: str,
    *,
    allow_degraded: bool = False,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> TopicPrimaryRoute:
    """Resolve the active primary transport & model for ``topic_key`` from topic overrides, transport primary_topics, and LLM_* defaults."""
    resolved = canonical_topic_key(topic_key)
    spec_obj = None
    if resolved:
        try:
            spec_obj = topic_spec(resolved)
        except KeyError:
            spec_obj = None

    if spec_obj is not None and spec_obj.override_env_key:
        ov_val = (optional_env(spec_obj.override_env_key, "") or "").strip()
        if ov_val:
            return _route_for_configured_model(
                resolved,
                ov_val,
                source="topic_override",
                allow_degraded=allow_degraded,
                quota_snapshot=quota_snapshot,
            )

    if resolved:
        for ext_cls in EXTERNAL_TRANSPORTS:
            cfg = ext_cls.resolve_config()
            if cfg is None or resolved not in (getattr(cfg, "primary_topics", ()) or ()):
                continue
            ready, model_id = _is_external_transport_ready(
                ext_cls, allow_degraded=allow_degraded, cfg=cfg, quota_snapshot=quota_snapshot
            )
            if ready and model_id:
                return TopicPrimaryRoute(
                    topic_key=resolved,
                    transport=ext_cls.name,
                    model=model_id,
                    source="transport_primary_topics",
                    is_external=True,
                    transport_ready=True,
                )

    pref_model = ""
    if spec_obj is not None and spec_obj.model_env_key:
        pref_model = (optional_env(spec_obj.model_env_key, "") or "").strip()
    if not pref_model:
        pref_model = (optional_env("LLM_DEFAULT_MODEL", "") or "").strip()
    return _route_for_configured_model(
        resolved,
        pref_model,
        source="model_env",
        allow_degraded=allow_degraded,
        quota_snapshot=quota_snapshot,
    )


def resolve_topic_execution_route(
    topic_key: str,
    *,
    allow_degraded: bool = False,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> TopicPrimaryRoute:
    """Resolve active execution route for ``topic_key``, stepping to secondary external fallback before AGY when primary is cooled down."""
    primary_route = resolve_topic_primary_route(
        topic_key, allow_degraded=allow_degraded, quota_snapshot=quota_snapshot
    )
    if primary_route.is_external and primary_route.transport_ready and primary_route.model:
        return primary_route
    resolved = canonical_topic_key(topic_key)
    # 1. Explicit topic override pinned to an unavailable/exhausted external transport: step to healthy secondary fallback.
    if primary_route.is_external and not primary_route.transport_ready:
        fb_name, fb_model = resolve_secondary_external_fallback(
            primary_route.transport, allow_degraded=allow_degraded, quota_snapshot=quota_snapshot
        )
        if fb_name and fb_model:
            return TopicPrimaryRoute(
                topic_key=resolved,
                transport=fb_name,
                model=fb_model,
                source="transport_secondary_fallback",
                is_external=True,
                transport_ready=True,
            )
    if primary_route.source == "topic_override":
        return primary_route
    # 2. Configured transport primary_topics in failure cooldown: step to healthy secondary external fallback before AGY.
    if resolved:
        for ext_cls in EXTERNAL_TRANSPORTS:
            cfg = ext_cls.resolve_config()
            if cfg is None or resolved not in (getattr(cfg, "primary_topics", ()) or ()):
                continue
            if not _first_eligible_transport_model(
                getattr(cfg, "models", ()) or (), ext_cls.format_model_id, allow_degraded=allow_degraded,
                quota_snapshot=quota_snapshot,
            ):
                continue
            if LlmQuotaRouterMixin.external_transport_failure_active(
                ext_cls.name, quota_snapshot=quota_snapshot
            ):
                fb_name, fb_model = resolve_secondary_external_fallback(
                    ext_cls.name, allow_degraded=allow_degraded, quota_snapshot=quota_snapshot
                )
                if fb_name and fb_model:
                    return TopicPrimaryRoute(
                        topic_key=resolved,
                        transport=fb_name,
                        model=fb_model,
                        source="transport_secondary_fallback",
                        is_external=True,
                        transport_ready=True,
                    )
    return primary_route


def resolve_primary_trading_topics() -> tuple[str, ...]:
    """Return canonical primary trading topics registered in ``TOPIC_SPECS``."""
    return tuple(k for k, sp in TOPIC_SPECS.items() if getattr(sp, "can_trade", False))


def resolve_quota_alert_scope(default: str = "active_primary") -> str:
    """Resolve and validate ``LLM_QUOTA_ALERT_SCOPE``."""
    raw = (optional_env("LLM_QUOTA_ALERT_SCOPE", "") or "").strip().lower()
    if not raw:
        return default
    if raw not in VALID_QUOTA_ALERT_SCOPES:
        raise ValueError(
            f"Invalid LLM_QUOTA_ALERT_SCOPE={raw!r}; expected one of {VALID_QUOTA_ALERT_SCOPES}"
        )
    return raw


def should_suppress_agy_low_quota_alert(
    alert_scope: Optional[str] = None,
    *,
    quota_snapshot: Optional[Mapping[str, Any]] = None,
) -> tuple[bool, str]:
    """Return ``(suppress_alert, reason)`` for agy low-quota notifications under the active routing & alert scope."""
    eff_scope = alert_scope.strip().lower() if isinstance(alert_scope, str) and alert_scope.strip() else resolve_quota_alert_scope()
    if eff_scope not in VALID_QUOTA_ALERT_SCOPES:
        raise ValueError(
            f"Invalid LLM_QUOTA_ALERT_SCOPE={eff_scope!r}; expected one of {VALID_QUOTA_ALERT_SCOPES}"
        )
    if eff_scope == "off":
        return True, "alert_scope_off"
    if eff_scope == "all_configured":
        return False, "alert_scope_all_configured"

    trading_topics = resolve_primary_trading_topics()
    routes = [resolve_topic_primary_route(tk, quota_snapshot=quota_snapshot) for tk in trading_topics]
    ext_routes = [r for r in routes if r.is_external and r.transport_ready]
    if eff_scope == "strict_per_topic":
        if routes and len(ext_routes) == len(routes):
            transports = ",".join(sorted({r.transport for r in ext_routes}))
            return True, f"all_trading_topics_external({transports})"
        return False, "agy_active_on_trading_topic"

    # Default "active_primary": suppress agy-only exhaustion error when any primary trading topic
    # runs on a ready registered external transport (e.g. qwen_cli / openai_compat).
    if ext_routes:
        summary = ",".join(f"{r.topic_key}->{r.transport}" for r in ext_routes)
        return True, f"external_primary_active({summary})"
    return False, "agy_primary_active"


def has_active_qwen_cli_primary(
    *,
    bin_path: Optional[str] = None,
    models: Optional[str | tuple[str, ...] | list[str]] = None,
    auth_type: Optional[str] = None,
    primary_topics: Optional[str | tuple[str, ...] | list[str]] = None,
) -> bool:
    """Return True when Qwen Code CLI is configured, executable, and owns at least one primary topic."""
    cfg = resolve_qwen_cli_config(
        bin_path=bin_path,
        models=models,
        auth_type=auth_type,
        primary_topics=primary_topics,
        require_executable=True,
    )
    if cfg is None or not cfg.models or not cfg.primary_topics:
        return False
    return bool(_resolve_transport_model(QwenCliTransport, cfg))


def _expand_family_variants(
    models: Iterable[str],
    suffixes: tuple[str, ...] = _EFFORT_SUFFIXES,
) -> tuple[str, ...]:
    """Expand configured model slugs into their full family effort-tier set, preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    bases: list[str] = []
    for raw in models:
        m = raw.strip().lower() if isinstance(raw, str) else ""
        if not m:
            continue
        if m not in seen:
            seen.add(m)
            out.append(m)
        base = model_family_base(m)
        if base and base not in bases:
            bases.append(base)
    for base in bases:
        for suf in suffixes:
            cand = f"{base}{suf}"
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return tuple(out)


def resolve_quota_low_warn_fraction(default: float = 0.10) -> float:
    """Return clamped ``LLM_QUOTA_LOW_WARN_FRACTION`` in ``[0.0, 0.5]``."""
    raw = float_env("LLM_QUOTA_LOW_WARN_FRACTION", default=default)
    val = safe_float(raw, default)
    return max(0.0, min(0.5, val if val is not None else default))


def _resolve_oauth_account_fp(
    tok_data: Mapping[str, Any],
    nested_tok: Mapping[str, Any],
    access_token: str,
) -> str:
    """Return a stable OAuth account fingerprint across hourly access_token refreshes.

    Prefers immutable account identifiers (``id_token_email``, then ``refresh_token``) so
    routine token rotation does not mimic an account switch and reset alert cooldowns or
    ``runtime_exhausted`` state; falls back to ``access_token`` when neither is present.
    """
    email = str(tok_data.get("id_token_email") or nested_tok.get("id_token_email") or "").strip().lower()
    if email:
        identity = f"email:{email}"
    else:
        refresh_tok = str(nested_tok.get("refresh_token") or tok_data.get("refresh_token") or "").strip()
        identity = f"refresh:{refresh_tok}" if refresh_tok else access_token
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16] if identity else ""


def resolve_quota_soft_conserve_fraction(default: float = 0.25) -> float:
    """Return clamped ``LLM_QUOTA_SOFT_CONSERVE_FRACTION`` in ``[0.0, 0.8]`` (0.0 disables)."""
    raw = float_env("LLM_QUOTA_SOFT_CONSERVE_FRACTION", default=default)
    val = safe_float(raw, default)
    return max(0.0, min(0.8, val if val is not None else default))


def resolve_latency_demotion_ttl_sec(default: float = 14400.0) -> float:
    """Return bounded ``LLM_LATENCY_DEMOTION_TTL_SEC`` (default 14400s = 4 hours)."""
    raw = float_env("LLM_LATENCY_DEMOTION_TTL_SEC", default=default)
    val = safe_pos_float(raw, default)
    return max(300.0, val if val is not None else default)


def resolve_transport_failure_cooldown_sec(default: float = 900.0) -> float:
    """Return bounded ``LLM_TRANSPORT_FAILURE_COOLDOWN_SEC`` in ``[60, 86400]`` (default 900s = 15 min)."""
    raw = float_env("LLM_TRANSPORT_FAILURE_COOLDOWN_SEC", default=default)
    val = safe_pos_float(raw, default)
    return max(60.0, min(86400.0, val if val is not None else default))


def resolve_quota_alert_cooldown_sec() -> float:
    """Return bounded ``LLM_QUOTA_ALERT_COOLDOWN_SEC`` (min 300s, defaulting to latency demotion TTL)."""
    default_cd = resolve_latency_demotion_ttl_sec()
    return max(300.0, safe_float(float_env("LLM_QUOTA_ALERT_COOLDOWN_SEC", default=default_cd), default_cd))


def _normalize_expiry_ts(raw_val: Any) -> Optional[float]:
    """Normalize an expiry epoch timestamp (seconds or milliseconds) to finite positive epoch seconds."""
    return normalize_epoch_sec(raw_val, default=None)


def _active_latency_demotions(
    quota_snapshot: Optional[Mapping[str, Any]],
    now_ts: float,
) -> Dict[str, Dict[str, Any]]:
    if not isinstance(quota_snapshot, Mapping):
        return {}
    raw_map = quota_snapshot.get("latency_demoted_models")
    if not isinstance(raw_map, Mapping):
        return {}
    active: Dict[str, Dict[str, Any]] = {}
    for model_k, info in raw_map.items():
        if not isinstance(model_k, str) or not model_k.strip() or not isinstance(info, Mapping):
            continue
        fb = str(info.get("fallback_model") or "").strip()
        restore_ts = _normalize_expiry_ts(info.get("restore_after_ts")) or 0.0
        if fb and restore_ts > now_ts:
            active[model_k.strip().lower()] = dict(info)
    return active


def _lookup_bucket_remaining(buckets: Mapping[str, Any], model_name: str) -> Optional[float]:
    cleaned = model_name.strip() if isinstance(model_name, str) else ""
    if not cleaned or not isinstance(buckets, Mapping):
        return None
    if cleaned in buckets:
        raw = buckets.get(cleaned)
    elif cleaned.lower() in buckets:
        raw = buckets.get(cleaned.lower())
    else:
        return None
    return safe_float(raw, default=None)


def _is_model_runtime_exhausted(rt_exhausted: Mapping[str, Any], model_name: str, now_ts: float) -> bool:
    if not isinstance(rt_exhausted, Mapping) or not model_name:
        return False
    exp_raw = _lookup_bucket_remaining(rt_exhausted, model_name)
    exp = _normalize_expiry_ts(exp_raw)
    return exp is not None and exp > now_ts


def _active_transport_failure(
    health_map: Any,
    transport_name: str,
    now_ts: float,
) -> Optional[Dict[str, Any]]:
    """Return the active failure-cooldown entry for ``transport_name`` from a persisted health map, or None."""
    if not isinstance(health_map, Mapping) or not transport_name:
        return None
    info = health_map.get(transport_name)
    if not isinstance(info, Mapping):
        return None
    until = _normalize_expiry_ts(info.get("cooldown_until_ts")) or 0.0
    return dict(info) if until > now_ts else None


def resolve_primary_agy_models(
    extra_models: Iterable[str] = (),
) -> tuple[str, ...]:
    """Derive configured primary agy models dynamically from LLM_DEFAULT_MODEL / LLM_HIGH_STAKE_MODEL / topic overrides."""
    raw_primary: list[str] = []
    for key in ("LLM_DEFAULT_MODEL", "LLM_HIGH_STAKE_MODEL"):
        val = (optional_env(key, "") or "").strip()
        if val and not is_external_transport_model(val):
            raw_primary.append(val)
    for sp in TOPIC_SPECS.values():
        if sp.override_env_key:
            ov = (optional_env(sp.override_env_key, "") or "").strip()
            if ov and not is_external_transport_model(ov):
                raw_primary.append(ov)
    for raw in extra_models:
        if isinstance(raw, str) and raw.strip() and not is_external_transport_model(raw):
            raw_primary.append(raw.strip())
    eligible = [m for m in raw_primary if not is_degraded_trading_model(m)]
    return _expand_family_variants(eligible or raw_primary, _EFFORT_SUFFIXES)


def summarize_quota_pool_remaining(
    snapshot: Optional[Mapping[str, Any]],
    *,
    paid_gemini_models: Iterable[str],
    flash_gemini_models: Iterable[str],
    claude_models: Iterable[str],
    primary_models: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Compute remaining quota fractions for primary, paid Gemini, Claude, and Flash pools plus top-up credits."""
    if not isinstance(snapshot, Mapping):
        return {"available_credits": 0.0, "primary_rem": 0.0, "claude_rem": 0.0, "flash_rem": 0.0}
    buckets = snapshot.get("buckets")
    b_map = buckets if isinstance(buckets, Mapping) else {}
    available_credits = safe_float(snapshot.get("available_credits"), 0.0)
    paid_list = tuple(paid_gemini_models)
    prim_list = tuple(primary_models) if primary_models is not None else ()
    eff_primary = prim_list or paid_list
    primary_rem = max((safe_float(_lookup_bucket_remaining(b_map, m), 0.0) for m in eff_primary), default=0.0)
    claude_keys = set(claude_models) | {k for k in b_map if is_claude_model(k)}
    claude_rem = max((safe_float(_lookup_bucket_remaining(b_map, m), 0.0) for m in claude_keys), default=0.0)
    flash_keys = set(flash_gemini_models) | {k for k in b_map if is_gemini_flash_model(k)}
    flash_rem = max((safe_float(_lookup_bucket_remaining(b_map, m), 0.0) for m in flash_keys), default=0.0)
    return {
        "available_credits": available_credits,
        "primary_rem": primary_rem,
        "claude_rem": claude_rem,
        "flash_rem": flash_rem,
    }


def resolve_exhausted_primary_transports(quota_snapshot: Mapping[str, Any], *, now_ts: float) -> tuple[str, ...]:
    """Return every primary transport name when none of them can serve, else ``()``.

    agy is out when it has no credits and 0% on its primary models; an external transport is out while its
    quota, session or model failure gates routing. Unknown agy quota (no buckets) never counts as exhausted.
    """
    if not isinstance(quota_snapshot.get("buckets"), Mapping) or not quota_snapshot["buckets"]:
        return ()
    paid_gemini_models, flash_gemini_models, claude_models = LlmQuotaRouterMixin._resolve_model_pools()
    pool_rem = summarize_quota_pool_remaining(
        quota_snapshot,
        paid_gemini_models=paid_gemini_models,
        flash_gemini_models=flash_gemini_models,
        claude_models=claude_models,
        primary_models=resolve_primary_agy_models() or paid_gemini_models,
    )
    if pool_rem["available_credits"] > 0.0 or pool_rem["primary_rem"] > 0.0:
        return ()
    configured = [
        name for name in PRIMARY_EXTERNAL_TRANSPORTS if EXTERNAL_TRANSPORT_BY_NAME[name].resolve_config() is not None
    ]
    if not configured or not all(
        LlmQuotaRouterMixin.external_transport_failure_active(name, now_ts=now_ts, quota_snapshot=quota_snapshot)
        for name in configured
    ):
        return ()
    return (*configured, AGY_TRANSPORT_NAME)


def summarize_llm_providers_status(
    quota_snapshot: Optional[Mapping[str, Any]] = None,
    catalog_audit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a unified, model-agnostic health & routing summary across agy and all external transports."""
    warn_thr = resolve_quota_low_warn_fraction(default=0.10)
    paid_gemini_models, flash_gemini_models, claude_models = LlmQuotaRouterMixin._resolve_model_pools()
    primary_agy_models = resolve_primary_agy_models() or paid_gemini_models
    pool_rem = summarize_quota_pool_remaining(
        quota_snapshot,
        paid_gemini_models=paid_gemini_models,
        flash_gemini_models=flash_gemini_models,
        claude_models=claude_models,
        primary_models=primary_agy_models,
    )
    agy_quota_ok = isinstance(quota_snapshot, Mapping) and (
        pool_rem["available_credits"] > 0.0 or pool_rem["primary_rem"] > warn_thr
    )
    avail_models = (
        list(catalog_audit.get("available_models") or [])
        if isinstance(catalog_audit, Mapping) and catalog_audit.get("agy_models_ok")
        else []
    )
    missing_models = (
        list(catalog_audit.get("missing_configured_models") or [])
        if isinstance(catalog_audit, Mapping)
        else []
    )
    transports: Dict[str, Dict[str, Any]] = {
        AGY_TRANSPORT_NAME: {
            "configured": bool(primary_agy_models or paid_gemini_models or claude_models),
            "ready": isinstance(quota_snapshot, Mapping),
            "quota_ok": agy_quota_ok,
            "available_credits": pool_rem["available_credits"] if isinstance(quota_snapshot, Mapping) else None,
            "primary_rem": pool_rem["primary_rem"] if isinstance(quota_snapshot, Mapping) else None,
            "primary_models": list(primary_agy_models),
            "available_models_count": len(avail_models),
            "missing_configured_models": missing_models,
        }
    }
    health_map = quota_snapshot.get("external_transport_health") if isinstance(quota_snapshot, Mapping) else None
    t_quotas = quota_snapshot.get("transport_quotas") if isinstance(quota_snapshot, Mapping) else None
    now_ts = time.time()
    for ext_cls in EXTERNAL_TRANSPORTS:
        cfg = ext_cls.resolve_config()
        models = list(getattr(cfg, "models", ()) or ()) if cfg is not None else []
        p_topics = list(getattr(cfg, "primary_topics", ()) or ()) if cfg is not None else []
        ready, first_model = (
            _is_external_transport_ready(ext_cls, cfg=cfg, quota_snapshot=quota_snapshot)
            if cfg is not None
            else (False, "")
        )
        failure = _active_transport_failure(health_map, ext_cls.name, now_ts)
        q_info = t_quotas.get(ext_cls.name) if isinstance(t_quotas, Mapping) else None
        transports[ext_cls.name] = {
            "configured": cfg is not None,
            "ready": ready,
            "primary_model": first_model,
            "models": models,
            "primary_topics": p_topics,
            "failure_reason": str(failure.get("reason") or "") if failure else "",
            "quota": dict(q_info) if isinstance(q_info, Mapping) else None,
        }

    trading_topics = resolve_primary_trading_topics()
    topic_routes: Dict[str, Dict[str, Any]] = {}
    primary_ok = True
    for tk in trading_topics:
        route = resolve_topic_primary_route(tk, quota_snapshot=quota_snapshot)
        route_ok = route.transport_ready if route.is_external else agy_quota_ok
        if not route_ok:
            primary_ok = False
        topic_routes[tk] = {
            "transport": route.transport,
            "model": route.model,
            "source": route.source,
            "is_external": route.is_external,
            "ready": route_ok,
        }

    suppressed, sup_reason = should_suppress_agy_low_quota_alert(quota_snapshot=quota_snapshot)
    if suppressed and any(r["is_external"] and r["ready"] for r in topic_routes.values()):
        primary_ok = True

    return {
        "primary_ok": primary_ok,
        "alert_scope": resolve_quota_alert_scope(),
        "agy_alert_suppressed": suppressed,
        "agy_alert_suppression_reason": sup_reason,
        "transports": transports,
        "topic_routes": topic_routes,
    }


def evaluate_model_quota_escalation_allowed(
    quota_snapshot: Optional[Mapping[str, Any]],
    model_name: str,
    *,
    min_remaining_fraction: Optional[float] = None,
) -> tuple[bool, Optional[float], float]:
    """Return ``(allowed, remaining_fraction, threshold)`` for high-effort escalation to ``model_name``."""
    eff_thresh = (
        resolve_quota_low_warn_fraction()
        if min_remaining_fraction is None
        else max(0.0, min(1.0, safe_float(min_remaining_fraction, 0.10)))
    )
    cleaned_model = model_name.strip() if isinstance(model_name, str) else ""
    if not isinstance(quota_snapshot, Mapping) or not cleaned_model:
        return True, None, eff_thresh
    q_buckets = quota_snapshot.get("buckets") if isinstance(quota_snapshot.get("buckets"), Mapping) else {}
    q_cred = safe_float(quota_snapshot.get("available_credits"), default=0.0) or 0.0
    rem = _lookup_bucket_remaining(q_buckets, cleaned_model)
    if q_cred <= 0.0 and rem is not None and rem <= eff_thresh:
        return False, rem, eff_thresh
    return True, rem, eff_thresh


def derive_xhigh_model_from_high(
    high_model: str,
    explicit_override: Optional[str] = None,
) -> str:
    """Derive the ``-xhigh`` sibling for paid Gemini high-stake models without hardcoding model generations."""
    ov = explicit_override.strip() if isinstance(explicit_override, str) else ""
    if ov:
        return ov
    clean_hi = high_model.strip() if isinstance(high_model, str) else ""
    if not clean_hi:
        return ""
    low_hi = clean_hi.lower()
    if low_hi.endswith("-xhigh"):
        return clean_hi
    if low_hi.endswith("-high") and is_gemini_paid_model(clean_hi):
        return f"{model_family_base(clean_hi)}-xhigh"
    return ""


def resolve_crypto_executor_model_override(
    quota_snapshot: Optional[Mapping[str, Any]],
    *,
    high_model: str,
    default_model: str,
    fallback_models: Iterable[str] = (),
    escalate_high_effort: bool = False,
    urgent_escalation: bool = False,
    xhigh_model: str = "",
    escalate_xhigh: bool = False,
    openai_compat_model: str = "",
    low_warn_fraction: Optional[float] = None,
    soft_conserve_fraction: Optional[float] = None,
    now_ts: Optional[float] = None,
) -> tuple[Optional[str], str]:
    """Select quota-aware model override for autonomous trading executors.

    Returns ``(model_override, decision_reason)``:
    - Extreme-stakes catalysts (``escalate_xhigh``: ``trade_plan_invalidated``, ``new_fill``, or
      critical geo shock): escalates to ``xhigh_model`` ONLY when quota is above the soft-conserve
      band (or top-up credits exist) and ``xhigh_model`` is neither latency-demoted nor
      runtime-exhausted; otherwise falls through cleanly to normal ``-high`` routing.
    - Hard low quota (``<= low_warn``, default 10%): shifts ALL cycles (including urgent catalysts)
      to ``openai_compat_model`` when configured, or suppresses ``-high`` escalation otherwise.
    - Soft conservation band (``low_warn < rem <= soft_conserve``, default 10%-25%): preserves
      ``-high`` on primary Gemini for urgent/extreme catalysts while shifting routine cycles (both
      routine ``-medium`` and non-urgent high-effort signals) to ``openai_compat_model`` when
      configured, else to the first healthy paid cross-family ``agy`` fallback.
    - Top-up credits (``available_credits > 0``) or missing quota cache never throttle routing.
    """
    eff_low = (
        resolve_quota_low_warn_fraction()
        if low_warn_fraction is None
        else max(0.0, min(0.5, safe_float(low_warn_fraction, 0.10)))
    )
    eff_soft_raw = (
        resolve_quota_soft_conserve_fraction()
        if soft_conserve_fraction is None
        else max(0.0, min(0.8, safe_float(soft_conserve_fraction, 0.25)))
    )
    eff_soft = max(eff_soft_raw, eff_low) if eff_soft_raw > 0.0 else 0.0
    clean_high = high_model.strip() if isinstance(high_model, str) else ""
    clean_xhigh = xhigh_model.strip() if isinstance(xhigh_model, str) else ""
    clean_def = default_model.strip() if isinstance(default_model, str) else ""
    raw_oai = openai_compat_model.strip() if isinstance(openai_compat_model, str) else ""
    clean_oai = ""
    if raw_oai:
        is_oai, oai_slug = strip_openai_compat_prefix(raw_oai)
        cand_oai = format_openai_compat_model_id(oai_slug) if (is_oai or oai_slug) else ""
        if cand_oai and not is_degraded_trading_model(cand_oai):
            clean_oai = cand_oai
    q_snap = quota_snapshot if isinstance(quota_snapshot, Mapping) else {}
    q_buckets = q_snap.get("buckets") if isinstance(q_snap.get("buckets"), Mapping) else {}
    q_cred = safe_float(q_snap.get("available_credits"), default=0.0) or 0.0
    rt_ex = q_snap.get("runtime_exhausted") if isinstance(q_snap.get("runtime_exhausted"), Mapping) else {}
    eff_now = safe_pos_float(now_ts, default=None) or time.time()
    lat_demoted = _active_latency_demotions(q_snap, eff_now)

    if escalate_xhigh and clean_xhigh and not is_degraded_trading_model(clean_xhigh):
        if (
            clean_xhigh.lower() not in lat_demoted
            and not _is_model_runtime_exhausted(rt_ex, clean_xhigh, eff_now)
        ):
            xh_min_frac = eff_soft if eff_soft > 0.0 else eff_low
            xh_ok, _, _ = evaluate_model_quota_escalation_allowed(
                q_snap, clean_xhigh, min_remaining_fraction=xh_min_frac
            )
            if xh_ok:
                return clean_xhigh, "escalate_xhigh_effort"

    if escalate_high_effort and clean_high:
        if (dem_hi := lat_demoted.get(clean_high.lower())) is not None:
            fb_hi = str(dem_hi.get("fallback_model") or "").strip()
            if fb_hi and not is_degraded_trading_model(fb_hi):
                return (
                    (None if fb_hi.lower() == clean_def.lower() else fb_hi),
                    f"suppress_latency_demoted({clean_high}->{fb_hi})",
                )
        low_ok, high_rem, _ = evaluate_model_quota_escalation_allowed(
            q_snap, clean_high, min_remaining_fraction=eff_low
        )
        if not low_ok and high_rem is not None:
            if clean_oai:
                return (
                    clean_oai,
                    f"soft_conserve_fallback({clean_high}:{high_rem * 100.0:.1f}%<={eff_low * 100.0:.1f}%->{clean_oai})",
                )
            return (
                None,
                f"suppress_low_quota({clean_high}:{high_rem * 100.0:.1f}%<={eff_low * 100.0:.1f}%)",
            )
        if not urgent_escalation and eff_soft > 0.0:
            soft_ok, soft_rem, _ = evaluate_model_quota_escalation_allowed(
                q_snap, clean_high, min_remaining_fraction=eff_soft
            )
            if not soft_ok and soft_rem is not None:
                if clean_oai:
                    return (
                        clean_oai,
                        f"soft_conserve_fallback({clean_high}:{soft_rem * 100.0:.1f}%<={eff_soft * 100.0:.1f}%->{clean_oai})",
                    )
                return (
                    None,
                    f"suppress_soft_conserve({clean_high}:{soft_rem * 100.0:.1f}%<={eff_soft * 100.0:.1f}%)",
                )
        return clean_high, "escalate_high_effort"

    if clean_def and (dem_def := lat_demoted.get(clean_def.lower())) is not None:
        fb_def = str(dem_def.get("fallback_model") or "").strip()
        if fb_def and fb_def.lower() != clean_def.lower() and not is_degraded_trading_model(fb_def):
            if not _is_model_runtime_exhausted(rt_ex, fb_def, eff_now):
                return fb_def, f"latency_demoted_fallback({clean_def}->{fb_def})"

    if not escalate_high_effort and eff_soft > 0.0 and q_cred <= 0.0 and clean_def and q_buckets:
        def_rem = _lookup_bucket_remaining(q_buckets, clean_def)
        if def_rem is not None and def_rem <= eff_soft:
            if clean_oai:
                return (
                    clean_oai,
                    f"soft_conserve_fallback({clean_def}:{def_rem * 100.0:.1f}%<={eff_soft * 100.0:.1f}%->{clean_oai})",
                )
            healthy_alt_min = min(0.80, max(0.30, def_rem + 0.15))
            def_fam = model_family_base(clean_def)
            fb_iter = () if isinstance(fallback_models, (str, bytes)) else fallback_models
            for raw_fb in fb_iter:
                fb = raw_fb.strip() if isinstance(raw_fb, str) else ""
                if not fb or is_degraded_trading_model(fb):
                    continue
                if model_family_base(fb) == def_fam:
                    continue
                if _is_model_runtime_exhausted(rt_ex, fb, eff_now):
                    continue
                fb_rem = _lookup_bucket_remaining(q_buckets, fb)
                if fb_rem is not None and fb_rem >= healthy_alt_min:
                    return (
                        fb,
                        f"soft_conserve_fallback({clean_def}:{def_rem * 100.0:.1f}%<={eff_soft * 100.0:.1f}%->{fb}:{fb_rem * 100.0:.1f}%)",
                    )
    return None, ""


def resolve_primary_rotation_config(
    *,
    models: Optional[str | Sequence[str]] = None,
    block_hours: Optional[float] = None,
    sticky_active_trade: Optional[bool] = None,
) -> tuple[tuple[str, ...], float, bool]:
    """Resolve ``(slots, block_hours, sticky_active_trade)`` from env or explicit arguments."""
    raw_models = models if models is not None else optional_env("LLM_PRIMARY_ROTATION_MODELS", "")
    if isinstance(raw_models, str):
        items: Iterable[Any] = split_csv(raw_models)
    elif isinstance(raw_models, (list, tuple)):
        items = raw_models
    else:
        items = ()
    slots: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = clean_scalar_str(item) or ""
        if not cleaned or is_degraded_trading_model(cleaned):
            continue
        key_lc = cleaned.lower()
        if key_lc not in seen:
            seen.add(key_lc)
            slots.append(cleaned)
    raw_hours = (
        block_hours
        if block_hours is not None
        else float_env("LLM_PRIMARY_ROTATION_BLOCK_HOURS", default=12.0)
    )
    eff_hours = max(1.0, safe_pos_float(raw_hours, default=12.0) or 12.0)
    eff_sticky = (
        _parse_bool_flag(sticky_active_trade, True)
        if sticky_active_trade is not None
        else bool_env("LLM_PRIMARY_ROTATION_STICKY_ACTIVE_TRADE", True)
    )
    return tuple(slots), eff_hours, eff_sticky


def resolve_primary_rotation_fill_model(*, fill_model: Optional[str] = None) -> str:
    """Resolve the rotation fill model (``LLM_PRIMARY_ROTATION_FILL_MODEL``); ``""`` disables filling.

    The fill model takes the time block of an unavailable primary slot so the healthy primary keeps
    only its own blocks; when both primaries are down the fill serves 24/7.
    """
    raw = fill_model if fill_model is not None else optional_env("LLM_PRIMARY_ROTATION_FILL_MODEL", "")
    cleaned = clean_scalar_str(raw) or ""
    if not cleaned or is_degraded_trading_model(cleaned):
        return ""
    return cleaned


def has_active_ai_trade_ownership(
    portfolio_summary: Optional[Mapping[str, Any]],
) -> tuple[bool, str]:
    """Return ``(has_active_ai_trade, reason)`` when an AI open limit order or active AI trade plan exists."""
    if not isinstance(portfolio_summary, Mapping):
        return False, ""
    raw_open = portfolio_summary.get("open_limit_orders")
    if not isinstance(raw_open, list):
        raw_open = portfolio_summary.get("open_orders") if isinstance(portfolio_summary.get("open_orders"), list) else []
    for oo in raw_open:
        if isinstance(oo, Mapping) and (clean_scalar_str(oo.get("actor")) or "").upper() == "AI":
            return True, "open_ai_order"
    raw_plans = portfolio_summary.get("active_ai_trade_plans")
    if isinstance(raw_plans, list):
        for pl in raw_plans:
            if not isinstance(pl, Mapping):
                continue
            state_u = (clean_scalar_str(pl.get("order_state")) or "").upper()
            if state_u in ("RESTING", "FILLED", ""):
                return True, "active_ai_trade_plan"
    return False, ""


def _match_rotation_slot(model_id: str, slots: Sequence[str]) -> Optional[str]:
    """Map a prior ``model_used`` (including extreme/effort variants) back to its owning rotation slot."""
    cleaned = clean_scalar_str(model_id) or ""
    if not cleaned:
        return None
    low = cleaned.lower()
    for slot in slots:
        if slot.lower() == low:
            return slot
    prev_t, _, prev_ext = parse_model_transport(cleaned)
    if prev_ext:
        for slot in slots:
            slot_t, _, slot_ext = parse_model_transport(slot)
            if slot_ext and slot_t == prev_t:
                return slot
        return None
    prev_fam = model_family_base(cleaned)
    for slot in slots:
        _, _, slot_ext = parse_model_transport(slot)
        if not slot_ext and model_family_base(slot) == prev_fam:
            return slot
    return None


def _is_rotation_slot_healthy(
    slot_model: str,
    quota_snapshot: Optional[Mapping[str, Any]],
    *,
    now_ts: float,
    low_warn_fraction: Optional[float] = None,
) -> bool:
    """Return True when ``slot_model`` (external or AGY) is executable and above low-quota gating."""
    t_name, slug, is_ext = parse_model_transport(slot_model)
    if is_ext:
        ext_cls = _resolve_transport_cls(t_name)
        if ext_cls is None:
            return False
        ext_snap = (
            quota_snapshot
            if (
                isinstance(quota_snapshot, Mapping)
                and ("external_transport_health" in quota_snapshot or "transport_quotas" in quota_snapshot)
            )
            else None
        )
        ready, _ = _is_external_transport_ready(
            ext_cls, explicit_slug=slug, quota_snapshot=ext_snap
        )
        return ready
    if not isinstance(quota_snapshot, Mapping) or not quota_snapshot:
        return True
    rt_unrec = (
        quota_snapshot.get("runtime_unrecognized")
        if isinstance(quota_snapshot.get("runtime_unrecognized"), Mapping)
        else {}
    )
    if _is_model_runtime_exhausted(rt_unrec, slot_model, now_ts):
        return False
    if slot_model.strip().lower() in _active_latency_demotions(quota_snapshot, now_ts):
        return False
    q_cred = safe_float(quota_snapshot.get("available_credits"), default=0.0) or 0.0
    if q_cred > 0.0:
        return True
    rt_ex = (
        quota_snapshot.get("runtime_exhausted")
        if isinstance(quota_snapshot.get("runtime_exhausted"), Mapping)
        else {}
    )
    if _is_model_runtime_exhausted(rt_ex, slot_model, now_ts):
        return False
    allowed, _, _ = evaluate_model_quota_escalation_allowed(
        quota_snapshot, slot_model, min_remaining_fraction=low_warn_fraction
    )
    return allowed


def resolve_primary_rotation_model(
    quota_snapshot: Optional[Mapping[str, Any]],
    *,
    rotation_models: Optional[str | Sequence[str]] = None,
    block_hours: Optional[float] = None,
    sticky_active_trade: Optional[bool] = None,
    now_ts: Optional[float] = None,
    asset_scope: str = "all",
    prev_model_used: str = "",
    portfolio_summary: Optional[Mapping[str, Any]] = None,
    escalate_high_effort: bool = False,
    escalate_extreme: bool = False,
    low_warn_fraction: Optional[float] = None,
    fill_model: Optional[str] = None,
) -> tuple[Optional[str], str]:
    """Select active primary model across time-block rotation slots with zero-conflict trade stickiness.

    Returns ``(selected_model, reason)`` or ``(None, reason)`` when rotation is disabled or every slot is unhealthy:
    - Rotates across configured slots every ``block_hours`` for 24/7 scopes (or ``max(block_hours, 24h)``
      for single-session ``equities`` so US RTH alternates cleanly across trading days without mid-session flips).
    - When ``sticky_active_trade=True`` and an AI open limit order or active AI trade plan exists, holds the
      owning slot (or fill model) sticky across block boundaries so two models never manage the same position
      concurrently.
    - When the scheduled slot is unavailable, the configured fill model takes that block (the healthy primary
      keeps its own blocks; both primaries down -> fill serves 24/7); if the fill is also down, fails over to
      the next healthy sibling primary slot.
    - Escalates ``escalate_high_effort`` (e.g. ``gemini-4-neon-medium`` -> ``-high``) and ``escalate_extreme``
      within the active slot's own family/transport (e.g. ``claude_code:opus`` during a Claude Code block,
      ``gemini-4-neon-xhigh`` during a Gemini Neon block).
    """
    slots, eff_hours, eff_sticky = resolve_primary_rotation_config(
        models=rotation_models,
        block_hours=block_hours,
        sticky_active_trade=sticky_active_trade,
    )
    if len(slots) < 2:
        return None, ""
    eff_fill = resolve_primary_rotation_fill_model(fill_model=fill_model)
    eff_now = safe_pos_float(now_ts, default=None) or time.time()
    scope_l = (clean_scalar_str(asset_scope) or "").lower()
    eff_block_hours = max(eff_hours, 24.0) if scope_l == "equities" else eff_hours
    block_idx = safe_nonneg_int(eff_now // (eff_block_hours * 3600.0), 0)
    scheduled_slot = slots[block_idx % len(slots)]

    chosen_slot = scheduled_slot
    reason = f"rotation_block_{eff_block_hours:g}h({scheduled_slot})"
    if eff_sticky and prev_model_used:
        prev_slot = _match_rotation_slot(prev_model_used, slots)
        if prev_slot is None and eff_fill:
            # A fill model that opened an AI trade owns it too: keep it sticky while healthy.
            prev_slot = _match_rotation_slot(prev_model_used, (eff_fill,))
        if prev_slot and prev_slot != scheduled_slot:
            has_active, active_reason = has_active_ai_trade_ownership(portfolio_summary)
            if has_active and _is_rotation_slot_healthy(
                prev_slot, quota_snapshot, now_ts=eff_now, low_warn_fraction=low_warn_fraction
            ):
                chosen_slot = prev_slot
                reason = f"rotation_sticky({prev_slot};{active_reason})"

    if not _is_rotation_slot_healthy(
        chosen_slot, quota_snapshot, now_ts=eff_now, low_warn_fraction=low_warn_fraction
    ):
        if (
            eff_fill
            and eff_fill.lower() != chosen_slot.lower()
            and _is_rotation_slot_healthy(
                eff_fill, quota_snapshot, now_ts=eff_now, low_warn_fraction=low_warn_fraction
            )
        ):
            reason = f"rotation_fill({chosen_slot}->{eff_fill})"
            chosen_slot = eff_fill
        else:
            fallback_slot = next(
                (
                    cand
                    for cand in slots
                    if cand != chosen_slot
                    and _is_rotation_slot_healthy(
                        cand, quota_snapshot, now_ts=eff_now, low_warn_fraction=low_warn_fraction
                    )
                ),
                None,
            )
            if not fallback_slot:
                return None, "rotation_all_slots_unhealthy"
            reason = f"rotation_failover({chosen_slot}->{fallback_slot})"
            chosen_slot = fallback_slot

    t_name, _, is_ext = parse_model_transport(chosen_slot)
    if escalate_extreme:
        if is_ext:
            if ext_extreme := resolve_transport_extreme_model(t_name, quota_snapshot=quota_snapshot):
                return ext_extreme, f"{reason}+extreme"
        else:
            high_anchor = (
                f"{model_family_base(chosen_slot)}-high"
                if chosen_slot.lower().endswith("-medium") and is_gemini_paid_model(chosen_slot)
                else chosen_slot
            )
            xhigh_cand = derive_xhigh_model_from_high(
                high_anchor, optional_env("LLM_XHIGH_STAKE_MODEL", "")
            )
            if (
                xhigh_cand
                and xhigh_cand.lower() != chosen_slot.lower()
                and not is_degraded_trading_model(xhigh_cand)
                and _is_rotation_slot_healthy(
                    xhigh_cand, quota_snapshot, now_ts=eff_now, low_warn_fraction=low_warn_fraction
                )
            ):
                return xhigh_cand, f"{reason}+extreme"

    if (
        escalate_high_effort
        and not is_ext
        and chosen_slot.lower().endswith("-medium")
        and is_gemini_paid_model(chosen_slot)
    ):
        high_cand = f"{model_family_base(chosen_slot)}-high"
        if _is_rotation_slot_healthy(
            high_cand, quota_snapshot, now_ts=eff_now, low_warn_fraction=low_warn_fraction
        ):
            return high_cand, f"{reason}+high"

    return chosen_slot, reason


def resolve_stateless_topic_soft_conserve_model(
    quota_snapshot: Optional[Mapping[str, Any]],
    *,
    selected_model: str,
    openai_compat_model: str,
    soft_conserve_fraction: Optional[float] = None,
) -> tuple[Optional[str], str]:
    """Shift non-self-heal stateless topics (macro/guard) to ``openai_compat_model`` when Gemini quota <= soft_conserve."""
    clean_sel = selected_model.strip() if isinstance(selected_model, str) else ""
    if not clean_sel or strip_openai_compat_prefix(clean_sel)[0]:
        return None, ""
    raw_oai = openai_compat_model.strip() if isinstance(openai_compat_model, str) else ""
    if not raw_oai:
        return None, ""
    is_oai, oai_slug = strip_openai_compat_prefix(raw_oai)
    clean_oai = format_openai_compat_model_id(oai_slug) if (is_oai or oai_slug) else ""
    if not clean_oai or is_degraded_trading_model(clean_oai):
        return None, ""
    eff_soft = (
        resolve_quota_soft_conserve_fraction()
        if soft_conserve_fraction is None
        else max(0.0, min(0.8, safe_float(soft_conserve_fraction, 0.25)))
    )
    if eff_soft <= 0.0:
        return None, ""
    q_snap = quota_snapshot if isinstance(quota_snapshot, Mapping) else {}
    q_buckets = q_snap.get("buckets") if isinstance(q_snap.get("buckets"), Mapping) else {}
    q_cred = safe_float(q_snap.get("available_credits"), default=0.0) or 0.0
    if q_cred > 0.0 or not q_buckets:
        return None, ""
    rem = _lookup_bucket_remaining(q_buckets, clean_sel)
    if rem is not None and rem <= eff_soft:
        return (
            clean_oai,
            f"soft_conserve_fallback({clean_sel}:{rem * 100.0:.1f}%<={eff_soft * 100.0:.1f}%->{clean_oai})",
        )
    return None, ""


def canonical_rest_model(model_name: str) -> str:
    """Map arbitrary LLM model names (Gemini, Claude, etc.) to a non-Flash Google AI Studio REST model."""
    if not isinstance(model_name, str) or not model_name.strip():
        return "gemini-2.5-pro"
    base = model_family_base(model_name)
    if base.startswith(("gemini-2.5", "gemini-2.0", "gemini-1.5")) and not is_gemini_flash_model(base):
        return base
    return "gemini-2.5-pro"


class LlmQuotaRouterMixin:
    """Mixin providing unified LLM transport quota probing, credit accounting, and config-driven routing."""

    _QUOTA_LOCK = threading.Lock()
    _QUOTA_MEM_CACHE: Dict[str, Any] = {}
    _QUOTA_MEM_CACHE_SIG: Optional[tuple[str, int, int]] = None

    model: str
    fallback_models: tuple[str, ...]
    _custom_fallbacks: bool

    @classmethod
    def _resolve_model_pools(
        cls,
        extra_models: Iterable[str] = (),
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Derive (paid_gemini_pool, flash_gemini_pool, claude_pool) dynamically from config.env."""
        configured = [
            m
            for m in resolve_configured_llm_models()
            if not is_external_transport_model(m)
        ]
        for raw in extra_models:
            if (
                isinstance(raw, str)
                and raw.strip()
                and not is_external_transport_model(raw)
                and raw.strip() not in configured
            ):
                configured.append(raw.strip())
        paid_gemini = _expand_family_variants(
            (m for m in configured if is_gemini_paid_model(m)),
            _EFFORT_SUFFIXES,
        )
        flash_gemini = _expand_family_variants(
            (m for m in configured if is_gemini_flash_model(m)),
            _FLASH_EFFORT_SUFFIXES,
        )
        claude_models = tuple(m.strip().lower() for m in configured if is_claude_model(m))
        return paid_gemini, flash_gemini, claude_models

    def get_model_candidates(
        self,
        primary_model: Optional[str] = None,
        *,
        topic_key: Optional[str] = None,
    ) -> list[str]:
        """Return an ordered, deduplicated sequence of models to attempt (primary -> fallbacks)."""
        selected = (primary_model.strip() if isinstance(primary_model, str) and primary_model.strip() else None) or self.model
        candidates = [selected]
        custom_fb = _parse_bool_flag(getattr(self, "_custom_fallbacks", False), False)
        effective_fallbacks: tuple[str, ...] = tuple(self.fallback_models)
        if topic_key and not custom_fb:
            try:
                topic_fb = topic_spec(topic_key).preferred_fallback_models
            except Exception:
                topic_fb = ()
            if topic_fb:
                effective_fallbacks = topic_fb
        if selected.endswith("-low") and not custom_fb:
            for fb in effective_fallbacks:
                if fb and fb not in candidates and fb.endswith("-low") and not is_gemini_flash_model(fb):
                    candidates.append(fb)
        if selected.endswith("-xhigh") and not custom_fb:
            high_step = f"{selected[:-6]}-high"
            if high_step not in candidates:
                candidates.append(high_step)
        for fb in effective_fallbacks:
            if not fb or fb in candidates:
                continue
            if not custom_fb and is_gemini_flash_model(fb):
                continue
            candidates.append(fb)
        return candidates

    def get_compact_model_candidates(
        self,
        models_to_try: list[str],
        attempt_idx: int = 0,
        quota_snapshot: Optional[Dict[str, Any]] = None,
    ) -> list[str]:
        """Return ordered models for in-place /compact summarization (configured paid Neon/Carbon LLM_COMPACT_MODEL first, Flash excluded)."""
        idx = safe_nonneg_int(attempt_idx, default=0)
        failed_earlier = {m for m in models_to_try[:idx] if m}
        remaining = [m for m in models_to_try[idx:] if m and not is_gemini_flash_model(m)]
        if _parse_bool_flag(getattr(self, "_custom_fallbacks", False), False):
            return remaining or [m for m in models_to_try[idx:] if m]
        preferred_compact = (optional_env("LLM_COMPACT_MODEL", "") or "").strip()
        allowed = set(remaining)
        low_remaining = [m for m in remaining if m.endswith("-low")]
        ordered_lows = [
            *(m for m in low_remaining if is_gemini_paid_model(m)),
            *(m for m in low_remaining if not is_gemini_paid_model(m)),
        ]
        compact_chain: list[str] = []
        if preferred_compact and not is_gemini_flash_model(preferred_compact) and preferred_compact not in failed_earlier:
            compact_chain.append(preferred_compact)
        for low_m in ordered_lows:
            if low_m and low_m not in compact_chain and (not allowed or low_m in allowed):
                compact_chain.append(low_m)
        for rem_m in remaining:
            if rem_m and rem_m not in compact_chain:
                compact_chain.append(rem_m)
        snap = quota_snapshot
        if snap is None and idx > 0 and isinstance(self._QUOTA_MEM_CACHE, dict):
            snap = self._QUOTA_MEM_CACHE
        if isinstance(snap, dict) and compact_chain:
            now = time.time()
            avail_cred = safe_float(snap.get("available_credits"), 0.0)
            rt_ex = snap.get("runtime_exhausted") if isinstance(snap.get("runtime_exhausted"), dict) else None
            if isinstance(rt_ex, dict) and rt_ex and avail_cred <= 0.0:
                non_exhausted = [m for m in compact_chain if not _is_model_runtime_exhausted(rt_ex, m, now)]
                if non_exhausted:
                    compact_chain = non_exhausted
        return compact_chain or remaining

    @staticmethod
    def _get_quota_state_path() -> str:
        """Return shared SSOT cache path for live LLM model quota & credit status."""
        return _llm_attr("cache_path", cache_path)(LLM_QUOTA_STATUS_FILENAME)

    @classmethod
    def _quota_io(cls) -> tuple[str, Any, Any]:
        """Return ``(state_path, read_json_dict_fn, save_json_state_fn)`` honoring monkeypatched seams."""
        return (
            cls._get_quota_state_path(),
            _llm_attr("read_json_dict", read_json_dict),
            _llm_attr("save_json_state", save_json_state),
        )

    @staticmethod
    def _extract_available_credits(load_assist_payload: Any) -> float:
        """Extract total available paid credits from loadCodeAssist response payload."""
        if not isinstance(load_assist_payload, dict):
            return 0.0
        total = 0.0
        seen_tier_ids: set[str] = set()
        for tier_key in ("paidTier", "currentTier"):
            tier = load_assist_payload.get(tier_key)
            if not isinstance(tier, dict):
                continue
            tid = str(tier.get("id") or "").strip()
            if tid and tid in seen_tier_ids:
                continue
            if not tid and total > 0.0:
                continue
            credits_list = tier.get("availableCredits")
            if not isinstance(credits_list, list):
                continue
            if tid:
                seen_tier_ids.add(tid)
            for item in credits_list:
                if isinstance(item, dict):
                    rem_f = (
                        safe_float(item.get("remainingCredits"), default=None)
                        if item.get("remainingCredits") is not None
                        else None
                    )
                    val = (
                        max(0.0, rem_f)
                        if rem_f is not None
                        else (
                            first_pos_float(
                                item.get("creditAmount"),
                                item.get("amount"),
                                item.get("credits"),
                                default=0.0,
                            )
                            or 0.0
                        )
                    )
                    if val > 0:
                        total += val
                elif isinstance(item, (int, float, str)):
                    val = safe_float(item, 0.0)
                    if val > 0:
                        total += val
        return total

    @classmethod
    def probe_live_model_quota(
        cls,
        bot_cli_base: Optional[str] = None,
        *,
        force_refresh: bool = False,
        restore_expired_demotions: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Query Cloud Code internal quota & credits endpoints (~200ms) with short TTL cache.

        Ensures a model is only invoked when we know it has remaining subscription quota
        (``remainingFraction > 0``) or paid top-up credits (``available_credits > 0``),
        and dynamically restores primary paid models immediately after a top-up or window reset.
        """
        now = time.time()
        ttl_sec = max(5.0, float_env("LLM_QUOTA_CACHE_TTL_SEC", default=30.0) or 30.0)
        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        _fetch_json_post = _llm_attr("fetch_json_post", fetch_json_post)
        _resolve_bot_cli_base = _llm_attr("resolve_bot_cli_base", resolve_bot_cli_base)
        _quota_api_url = _llm_attr("QUOTA_API_URL", QUOTA_API_URL)
        _load_assist_api_url = _llm_attr("LOAD_ASSIST_API_URL", LOAD_ASSIST_API_URL)

        # Read strictly from the bot's own isolated CLI store so a separate human Web UI
        # account can never bleed its quota/credits into autonomous bot routing.
        target_cli_base = (
            bot_cli_base.strip()
            if isinstance(bot_cli_base, str) and bot_cli_base.strip()
            else _resolve_bot_cli_base()
        )
        access_token = ""
        tok_dict: Dict[str, Any] = {}
        nested_tok: Dict[str, Any] = {}
        if target_cli_base:
            tok_path = os.path.join(target_cli_base, "antigravity-oauth-token")
            tok_data = _read_json_dict(tok_path, default={})
            if isinstance(tok_data, dict) and tok_data:
                tok_dict = tok_data
                nested_tok = tok_dict.get("token") if isinstance(tok_dict.get("token"), dict) else {}
                tok = str(nested_tok.get("access_token") or tok_dict.get("access_token") or "").strip()
                exp_ts = (
                    first_epoch_sec(
                        nested_tok.get("expiry_timestamp"),
                        nested_tok.get("expiry"),
                        tok_dict.get("expiry_timestamp"),
                        tok_dict.get("expiry"),
                        default=0.0,
                        allow_iso=True,
                    )
                    or 0.0
                )
                if tok and (exp_ts <= 0.0 or exp_ts > now + 10.0):
                    access_token = tok

        token_fp = _resolve_oauth_account_fp(tok_dict, nested_tok, access_token) if access_token else ""

        with cls._QUOTA_LOCK:
            disk_sig = cls._disk_file_sig(state_path) if _read_json_dict is read_json_dict else None
            mem_fresh_vs_disk = (
                _read_json_dict is not read_json_dict
                or (disk_sig is None and LlmQuotaRouterMixin._QUOTA_MEM_CACHE_SIG is None)
                or (disk_sig is not None and disk_sig == LlmQuotaRouterMixin._QUOTA_MEM_CACHE_SIG)
            )
            for is_disk in (False, True):
                if not is_disk and not mem_fresh_vs_disk:
                    continue
                cand = (
                    cls._read_quota_state_path(state_path, _read_json_dict, default={})
                    if is_disk
                    else cls._get_quota_mem_cache()
                )
                if (
                    isinstance(cand, dict)
                    and isinstance(cand.get("buckets"), dict)
                    and not (token_fp and (c_fp := str(cand.get("oauth_token_fp") or "").strip()) and token_fp != c_fp)
                    and is_cache_fresh(cand.get("checked_ts"), now, ttl_sec, force_refresh=force_refresh)
                ):
                    if is_disk:
                        cls._set_quota_mem_cache(cand, sig=disk_sig)
                    return dict(cand)


        if not access_token:
            return None

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "User-Agent": AGY_QUOTA_USER_AGENT,
        }

        available_credits = 0.0
        tier_id = ""
        companion_project = ""
        load_assist_ok = False
        try:
            assist_payload = _fetch_json_post(_load_assist_api_url, timeout=2.0, headers=headers)
            if isinstance(assist_payload, dict):
                load_assist_ok = True
                available_credits = cls._extract_available_credits(assist_payload)
                paid_tier = assist_payload.get("paidTier") if isinstance(assist_payload.get("paidTier"), dict) else {}
                curr_tier = assist_payload.get("currentTier") if isinstance(assist_payload.get("currentTier"), dict) else {}
                tier_id = str(paid_tier.get("id") or curr_tier.get("id") or "").strip()
                companion_project = str(assist_payload.get("cloudaicompanionProject") or "").strip()
        except Exception as exc:
            logger.debug("Live LLM loadCodeAssist credit check failed (non-fatal): %s", exc)

        buckets: Dict[str, float] = {}
        bucket_resets: Dict[str, str] = {}
        try:
            if companion_project:
                quota_payload = _fetch_json_post(
                    _quota_api_url,
                    {"project": companion_project},
                    timeout=2.5,
                    headers=headers,
                )
            else:
                quota_payload = _fetch_json_post(_quota_api_url, timeout=2.5, headers=headers)
            if not isinstance(quota_payload, dict) or not isinstance(quota_payload.get("buckets"), list):
                return None
            for b in quota_payload.get("buckets", []):
                if not isinstance(b, dict):
                    continue
                mid = str(b.get("modelId") or "").strip()
                if not mid:
                    continue
                rem = max(0.0, safe_float(b.get("remainingFraction"), 0.0))
                buckets[mid] = rem
                rt = b.get("resetTime")
                if isinstance(rt, str) and rt.strip():
                    bucket_resets[mid] = rt.strip()
            # Cloud Code retrieveUserQuota may report paid Gemini and Flash Gemini buckets separately
            # or as a single shared Flash/Pro pool. Compute paid and Flash pools independently so a
            # 100% Flash bucket never masks an exhausted paid Gemini bucket, while preserving shared
            # pool inheritance when only legacy/tiered Flash buckets are advertised on a paid tier.
            gemini_pool_keys = [
                k for k in buckets if k.lower().startswith("gemini-") and not k.lower().endswith("-image")
            ]
            gemini_pool_rem = max(
                (safe_float(buckets.get(k), 0.0) for k in gemini_pool_keys),
                default=0.0,
            )
            paid_gemini_keys = [k for k in gemini_pool_keys if is_gemini_paid_model(k)]
            flash_gemini_keys = [k for k in gemini_pool_keys if is_gemini_flash_model(k)]
            flash_pool_rem = (
                max((safe_float(buckets.get(k), 0.0) for k in flash_gemini_keys), default=0.0)
                if flash_gemini_keys
                else gemini_pool_rem
            )
            paid_pool_rem = (
                max((safe_float(buckets.get(k), 0.0) for k in paid_gemini_keys), default=0.0)
                if paid_gemini_keys
                else gemini_pool_rem
            )
            is_free_tier = tier_id.lower() == "free-tier" and available_credits <= 0.0
            if gemini_pool_keys:
                paid_gemini_models, flash_gemini_models, _ = cls._resolve_model_pools()
                for flash_alias in flash_gemini_models:
                    buckets.setdefault(flash_alias, flash_pool_rem)
                for paid_alias in paid_gemini_models:
                    if is_free_tier:
                        paid_rem_val = 0.0
                    else:
                        alias_fam = model_family_base(paid_alias)
                        fam_keys = [k for k in paid_gemini_keys if model_family_base(k) == alias_fam]
                        paid_rem_val = (
                            max((safe_float(buckets.get(k), 0.0) for k in fam_keys), default=0.0)
                            if fam_keys
                            else paid_pool_rem
                        )
                    buckets.setdefault(paid_alias, paid_rem_val)
        except Exception as exc:
            logger.debug("Live LLM quota check failed (non-fatal): %s", exc)
            return None

        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            prev = cls._read_quota_state_path(state_path, _read_json_dict, default={})
            if not isinstance(prev, dict):
                prev = {}
            prev_fp = str(prev.get("oauth_token_fp") or "").strip()
            same_oauth_account = not (token_fp and prev_fp and token_fp != prev_fp)
            if not load_assist_ok and same_oauth_account:
                available_credits = max(0.0, safe_float(prev.get("available_credits"), 0.0))
                tier_id = str(prev.get("tier_id") or "").strip()
            runtime_exhausted: Dict[str, float] = {}
            prev_exhausted = prev.get("runtime_exhausted")
            if isinstance(prev_exhausted, dict):
                keep_agy_exhausted = same_oauth_account and available_credits <= 0.0
                for m_name, exp_val in prev_exhausted.items():
                    exp_ts = _normalize_expiry_ts(exp_val) or 0.0
                    if exp_ts <= now:
                        continue
                    # External-model exhaustion is independent of the agy OAuth account and credits.
                    if parse_model_transport(str(m_name))[2] or keep_agy_exhausted:
                        runtime_exhausted[str(m_name)] = exp_ts

            runtime_unrecognized: Dict[str, float] = {}
            prev_unrecognized = prev.get("runtime_unrecognized")
            if same_oauth_account and isinstance(prev_unrecognized, dict):
                for m_name, exp_val in prev_unrecognized.items():
                    exp_ts = _normalize_expiry_ts(exp_val) or 0.0
                    if exp_ts > now:
                        runtime_unrecognized[str(m_name)] = exp_ts

            # External transport health & quotas are independent of the agy OAuth account: preserve active state.
            transport_health: Dict[str, Dict[str, Any]] = {}
            prev_health = prev.get("external_transport_health")
            if isinstance(prev_health, dict):
                for t_name, info in prev_health.items():
                    if not isinstance(t_name, str) or not t_name.strip() or not isinstance(info, dict):
                        continue
                    if (_normalize_expiry_ts(info.get("cooldown_until_ts")) or 0.0) > now:
                        transport_health[t_name.strip().lower()] = dict(info)

            transport_quotas: Dict[str, Dict[str, Any]] = {}
            prev_t_quotas = prev.get("transport_quotas")
            if isinstance(prev_t_quotas, dict):
                for t_name, q_info in prev_t_quotas.items():
                    if not isinstance(t_name, str) or not t_name.strip() or not isinstance(q_info, dict):
                        continue
                    ex_until = _normalize_expiry_ts(q_info.get("exhausted_until_ts")) or 0.0
                    if q_info.get("source") == "runtime_error" and ex_until <= now:
                        continue
                    transport_quotas[t_name.strip().lower()] = dict(q_info)

            paid_gemini_models, flash_gemini_models, claude_models = cls._resolve_model_pools()
            agy_pool_rem = summarize_quota_pool_remaining(
                {"buckets": buckets, "available_credits": available_credits},
                paid_gemini_models=paid_gemini_models,
                flash_gemini_models=flash_gemini_models,
                claude_models=claude_models,
                primary_models=resolve_primary_agy_models() or paid_gemini_models,
            )
            transport_quotas[AGY_TRANSPORT_NAME] = {
                "checked_ts": now,
                "source": "cloudcode_retrieve_user_quota",
                "tier_id": tier_id,
                "available_credits": available_credits,
                "primary_rem": round(agy_pool_rem["primary_rem"], 4),
                "claude_rem": round(agy_pool_rem["claude_rem"], 4),
                "flash_rem": round(agy_pool_rem["flash_rem"], 4),
                "remaining_fraction": round(agy_pool_rem["primary_rem"], 4),
            }

            latency_demoted: Dict[str, Dict[str, Any]] = {}
            expired_demoted: list[tuple[str, Dict[str, Any]]] = []
            prev_demoted = prev.get("latency_demoted_models")
            if same_oauth_account and isinstance(prev_demoted, dict):
                warn_thr = resolve_quota_low_warn_fraction(default=0.10)
                for m_name, info in prev_demoted.items():
                    if not isinstance(m_name, str) or not isinstance(info, dict):
                        continue
                    restore_ts = _normalize_expiry_ts(info.get("restore_after_ts")) or 0.0
                    if restore_ts > now or not _parse_bool_flag(restore_expired_demotions, True):
                        latency_demoted[m_name] = dict(info)
                    else:
                        not_exhausted = not _is_model_runtime_exhausted(runtime_exhausted, m_name, now)
                        rem_frac = _lookup_bucket_remaining(buckets, m_name)
                        quota_healthy = (
                            available_credits > 0.0
                            or not buckets
                            or (rem_frac is not None and rem_frac > warn_thr)
                        )
                        if not_exhausted and quota_healthy:
                            expired_demoted.append((m_name, dict(info)))
                        else:
                            latency_demoted[m_name] = dict(info)

            prev_alert_ts = normalize_epoch_sec(prev.get("last_alert_ts"), default=0.0) if same_oauth_account else 0.0
            if prev_alert_ts is None or prev_alert_ts > now + 60.0:
                prev_alert_ts = 0.0
            snapshot: Dict[str, Any] = {
                "checked_ts": now,
                "oauth_token_fp": token_fp,
                "tier_id": tier_id,
                "available_credits": available_credits,
                "buckets": buckets,
                "runtime_exhausted": runtime_exhausted,
                "last_alert_ts": prev_alert_ts,
                "last_alert_tier": str(prev.get("last_alert_tier") or "ok") if same_oauth_account else "ok",
            }
            if prev.get("all_primaries_alert_ts"):
                snapshot["all_primaries_alert_ts"] = prev["all_primaries_alert_ts"]
            if runtime_unrecognized:
                snapshot["runtime_unrecognized"] = runtime_unrecognized
            if bucket_resets:
                snapshot["bucket_resets"] = bucket_resets
            if latency_demoted:
                snapshot["latency_demoted_models"] = latency_demoted
            if transport_health:
                snapshot["external_transport_health"] = transport_health
            if transport_quotas:
                snapshot["transport_quotas"] = transport_quotas
            cls._cache_and_save_quota_state_locked(state_path, snapshot, _save_json_state)

        if expired_demoted:
            cls._finalize_restored_latency_demotions(expired_demoted, notify=True)
        cls._maybe_notify_low_quota(snapshot)
        return snapshot

    @classmethod
    def probe_external_transports_quota(
        cls,
        *,
        now_ts: Optional[float] = None,
        transports: Optional[Iterable[type[LlmTransportBase]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Probe live quotas for all configured external transports (e.g. Claude Code OAuth usage) and persist to ``llm_quota_status.json``."""
        now = safe_pos_float(now_ts, default=None) or time.time()
        target_transports = tuple(transports) if transports is not None else EXTERNAL_TRANSPORTS
        probed: Dict[str, Dict[str, Any]] = {}
        for transport_cls in target_transports:
            if transport_cls.resolve_config() is None:
                continue
            q_data = transport_cls.probe_quota(now_ts=now)
            if isinstance(q_data, dict) and q_data:
                probed[transport_cls.name] = dict(q_data)
        if not probed:
            return {}

        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
            if not isinstance(data, dict):
                data = {}
            t_quotas = dict(data.get("transport_quotas")) if isinstance(data.get("transport_quotas"), dict) else {}
            health = (
                dict(data.get("external_transport_health"))
                if isinstance(data.get("external_transport_health"), dict)
                else {}
            )
            for t_name, q_info in probed.items():
                t_quotas[t_name] = dict(q_info)
                ex_until = _normalize_expiry_ts(q_info.get("exhausted_until_ts")) or 0.0
                rem_frac = safe_float(q_info.get("remaining_fraction"), default=None)
                if ex_until > now:
                    existing = health.get(t_name) if isinstance(health.get(t_name), dict) else {}
                    existing_until = _normalize_expiry_ts(existing.get("cooldown_until_ts")) or 0.0
                    eff_until = max(ex_until, existing_until)
                    health[t_name] = {
                        "reason": "quota_exhausted",
                        "detail": f"Probed {t_name} subscription window exhausted (0% remaining)",
                        "model": str(existing.get("model") or ""),
                        "failed_ts": now,
                        "cooldown_until_ts": eff_until,
                        "reset_eta": format_duration_human(eff_until - now),
                        "consecutive_failures": max(1, safe_nonneg_int(existing.get("consecutive_failures"), 0)),
                    }
                elif rem_frac is not None and rem_frac > 0.0:
                    existing = health.get(t_name)
                    if isinstance(existing, dict) and str(existing.get("reason") or "") == "quota_exhausted":
                        health.pop(t_name, None)
            data["transport_quotas"] = t_quotas
            if health:
                data["external_transport_health"] = health
            else:
                data.pop("external_transport_health", None)
            data.setdefault("checked_ts", now)
            cls._cache_and_save_quota_state_locked(state_path, data, _save_json_state)
        cls._maybe_notify_all_primaries_exhausted(data)
        return probed

    @classmethod
    def _read_quota_state_path(cls, state_path: str, read_fn: Any, *, default: Any = None) -> Any:
        custom_r = read_fn if read_fn is not read_json_dict else None
        return LlmQuotaStatusStore.read_dict_path(state_path, default=default, read_fn=custom_r)

    @classmethod
    @contextlib.contextmanager
    def _quota_state_rmw_lock(cls, state_path: str, save_fn: Any):
        with cls._QUOTA_LOCK, (
            LlmQuotaStatusStore.generation_lock(state_path)
            if save_fn is save_json_state
            else contextlib.nullcontext()
        ):
            yield

    @staticmethod
    def _disk_file_sig(state_path: str) -> Optional[tuple[str, int, int]]:
        """Return ``(resolved_path, mtime_ns, size)`` for disk-change detection, or ``None`` if absent."""
        resolved = LlmQuotaStatusStore._resolve_disk_path(state_path)
        if not resolved:
            return None
        try:
            st = os.stat(resolved)
        except OSError:
            return None
        return (resolved, st.st_mtime_ns, st.st_size)

    @classmethod
    def _get_quota_mem_cache(cls) -> Dict[str, Any]:
        """Read canonical in-memory quota snapshot without creating subclass shadowing."""
        if cls is not LlmQuotaRouterMixin and "_QUOTA_MEM_CACHE" in cls.__dict__:
            sub_val = cls.__dict__.get("_QUOTA_MEM_CACHE")
            if isinstance(sub_val, dict) and sub_val:
                return sub_val
        base_val = LlmQuotaRouterMixin._QUOTA_MEM_CACHE
        return base_val if isinstance(base_val, dict) else {}

    @classmethod
    def _set_quota_mem_cache(
        cls,
        snapshot: Dict[str, Any],
        *,
        sig: Optional[tuple[str, int, int]] = None,
    ) -> None:
        """Update the single canonical quota memcache (and mirror into a subclass only if a test shadowed it)."""
        snap_copy = dict(snapshot)
        LlmQuotaRouterMixin._QUOTA_MEM_CACHE = snap_copy
        LlmQuotaRouterMixin._QUOTA_MEM_CACHE_SIG = sig
        if cls is not LlmQuotaRouterMixin and "_QUOTA_MEM_CACHE" in cls.__dict__:
            cls._QUOTA_MEM_CACHE = snap_copy

    @classmethod
    def _load_current_quota_snapshot(cls) -> Dict[str, Any]:
        """Return the latest quota snapshot, reloading from disk whenever ``llm_quota_status.json`` changed."""
        state_path, _read_json_dict, _ = cls._quota_io()
        cached = cls._get_quota_mem_cache()
        if _read_json_dict is read_json_dict:
            disk_sig = cls._disk_file_sig(state_path)
            if disk_sig is not None:
                if cached and LlmQuotaRouterMixin._QUOTA_MEM_CACHE_SIG == disk_sig:
                    return cached
                disk_data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
                if isinstance(disk_data, dict):
                    cls._set_quota_mem_cache(disk_data, sig=disk_sig)
                    return disk_data
                return {}
            if LlmQuotaRouterMixin._QUOTA_MEM_CACHE_SIG is not None:
                cls._set_quota_mem_cache({}, sig=None)
                return {}
            return cached
        if cached and ("external_transport_health" in cached or "transport_quotas" in cached):
            return cached
        disk_data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
        return disk_data if isinstance(disk_data, dict) else {}

    @classmethod
    def _cache_and_save_quota_state_locked(
        cls, state_path: str, snapshot: Dict[str, Any], save_fn: Any
    ) -> None:
        try:
            custom_w = save_fn if save_fn is not save_json_state else None
            LlmQuotaStatusStore.save_snapshot(state_path, snapshot, save_fn=custom_w)
        except Exception:
            pass
        sig = cls._disk_file_sig(state_path) if save_fn is save_json_state else None
        cls._set_quota_mem_cache(snapshot, sig=sig)

    @classmethod
    def apply_latency_demotions(
        cls,
        candidates: list[str],
        quota_snapshot: Optional[Mapping[str, Any]],
        *,
        now_ts: Optional[float] = None,
    ) -> list[str]:
        """Reorder ``candidates`` so active latency-demoted models step down behind their faster fallback."""
        if not candidates or not isinstance(quota_snapshot, Mapping):
            return list(candidates)
        eff_now = safe_pos_float(now_ts, default=None) or time.time()
        demoted = _active_latency_demotions(quota_snapshot, eff_now)
        if not demoted:
            return list(candidates)
        reordered = list(candidates)
        seen_demoted: set[str] = set()
        for slow_k, info in demoted.items():
            fb = str(info.get("fallback_model") or "").strip()
            if not fb:
                continue
            lows = [m.strip().lower() for m in reordered]
            if slow_k not in lows or slow_k in seen_demoted:
                continue
            seen_demoted.add(slow_k)
            slow_idx = lows.index(slow_k)
            slow_orig = reordered[slow_idx]
            fb_lc = fb.lower()
            if fb_lc in lows:
                fb_idx = lows.index(fb_lc)
                if fb_idx > slow_idx:
                    fb_orig = reordered.pop(fb_idx)
                    reordered.insert(slow_idx, fb_orig)
            else:
                reordered.insert(slow_idx, fb)
            # Move demoted slow model to the tail as last-resort backup
            reordered = [m for m in reordered if m.strip().lower() != slow_k] + [slow_orig]
        return reordered

    @classmethod
    def filter_models_with_confirmed_credits(
        cls,
        candidates: list[str],
        quota_snapshot: Optional[Dict[str, Any]],
    ) -> list[str]:
        """Filter candidate models so only models with confirmed quota or top-up credits are called."""
        if not candidates or not isinstance(quota_snapshot, dict):
            return list(candidates)
        ordered = cls.apply_latency_demotions(candidates, quota_snapshot)
        buckets = quota_snapshot.get("buckets")
        if not isinstance(buckets, dict):
            return ordered
        available_credits = safe_float(quota_snapshot.get("available_credits"), 0.0)
        if not buckets and available_credits <= 0.0:
            return ordered

        now = time.time()
        runtime_exhausted = (
            quota_snapshot.get("runtime_exhausted")
            if isinstance(quota_snapshot.get("runtime_exhausted"), dict)
            else {}
        )
        runtime_unrecognized = (
            quota_snapshot.get("runtime_unrecognized")
            if isinstance(quota_snapshot.get("runtime_unrecognized"), dict)
            else {}
        )

        confirmed: list[str] = []
        for m in ordered:
            if _is_model_runtime_exhausted(runtime_unrecognized, m, now):
                continue
            if _is_model_runtime_exhausted(runtime_exhausted, m, now) and available_credits <= 0.0:
                continue
            if available_credits > 0.0 or (_lookup_bucket_remaining(buckets, m) or 0.0) > 0.0:
                confirmed.append(m)
        if confirmed:
            return confirmed
        non_exhausted = [
            m
            for m in ordered
            if not _is_model_runtime_exhausted(runtime_unrecognized, m, now)
            and not _is_model_runtime_exhausted(runtime_exhausted, m, now)
        ]
        return non_exhausted or ordered

    @classmethod
    def _send_llm_routing_ntfy(cls, title: str, msg: str, *, topic_env_key: str = "NTFY_TOPIC_ERROR") -> bool:
        try:
            watchdog_common = importlib.import_module("orchestratorOS.lib.watchdog_common")
        except Exception:
            return False
        ntfy_mocked = (
            hasattr(watchdog_common.send_ntfy, "_mock_name")
            or getattr(watchdog_common.send_ntfy, "__module__", "") != "orchestratorOS.lib.watchdog_common"
        )
        if (
            not is_unmocked_llm_query_allowed()
            and not ntfy_mocked
            and not bool_env("LLM_FORCE_QUOTA_ALERT_TEST", default=False)
        ):
            return False
        try:
            return bool(watchdog_common.send_ntfy(title, msg, topic_env_key=topic_env_key))
        except TypeError:
            try:
                return bool(watchdog_common.send_ntfy(title, msg))
            except Exception:
                return False
        except Exception as exc:
            logger.debug("Failed sending LLM routing NTFY alert: %s", exc)
            return False

    @classmethod
    def record_model_latency_demotion(
        cls,
        slow_model: str,
        fallback_model: str,
        *,
        topic_key: str = "",
        slow_rotations: int = 2,
        ttl_sec: Optional[float] = None,
        notify: bool = True,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Persist latency step-down from ``slow_model`` to ``fallback_model`` and notify."""
        clean_slow = slow_model.strip() if isinstance(slow_model, str) else ""
        clean_fb = fallback_model.strip() if isinstance(fallback_model, str) else ""
        if not clean_slow or not clean_fb or clean_slow.lower() == clean_fb.lower():
            return False
        now = safe_pos_float(now_ts, default=None) or time.time()
        eff_ttl = (
            resolve_latency_demotion_ttl_sec()
            if ttl_sec is None
            else max(60.0, safe_pos_float(ttl_sec, default=14400.0) or 14400.0)
        )
        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        already_active = False
        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
            if not isinstance(data, dict):
                data = {}
            demoted = data.get("latency_demoted_models")
            if not isinstance(demoted, dict):
                demoted = {}
            existing = demoted.get(clean_slow)
            if (
                isinstance(existing, dict)
                and str(existing.get("fallback_model") or "").strip().lower() == clean_fb.lower()
                and (_normalize_expiry_ts(existing.get("restore_after_ts")) or 0.0) > now
            ):
                already_active = True
            demoted[clean_slow] = {
                "fallback_model": clean_fb,
                "demoted_ts": now,
                "restore_after_ts": now + eff_ttl,
                "topic": str(topic_key or "").strip(),
                "slow_rotations": safe_nonneg_int(slow_rotations, 2),
            }
            data["latency_demoted_models"] = demoted
            data.setdefault("checked_ts", now)
            cls._cache_and_save_quota_state_locked(state_path, data, _save_json_state)

        logger.warning(
            "LLM latency fallback activated for topic '%s': stepping down %s -> %s after %d consecutive slow rotations (auto-restore in %.1fh or next 4h model monitor).",
            topic_key or "global",
            clean_slow,
            clean_fb,
            safe_nonneg_int(slow_rotations, 2),
            eff_ttl / 3600.0,
        )
        if notify and not already_active:
            title = f"\u26a0\ufe0f AI LLM Latency Fallback: {clean_slow} -> {clean_fb}"
            msg = (
                f"Topic '{topic_key or 'llm'}' experienced {safe_nonneg_int(slow_rotations, 2)} consecutive slow thread rotations "
                f"on {clean_slow}. Stepping down to faster model {clean_fb} automatically. "
                f"The 4-hour model/quota monitor will verify tokens, credits, and availability to restore {clean_slow}."
            )
            cls._send_llm_routing_ntfy(title, msg, topic_env_key="NTFY_TOPIC_ERROR")
        return True

    @classmethod
    def external_transport_failure_active(
        cls,
        transport_name: str,
        *,
        now_ts: Optional[float] = None,
        quota_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Return True when ``transport_name`` is inside a routing-gating cooldown (auth/model-unavailable/quota-exhausted).

        Transient failures (429/timeout) are recorded for observability but never gate routing, so a
        last-resort external fallback can still rescue a cycle after a brief rate-limit blip.
        Model-scoped runtime quota exhaustion gates the transport only when every configured model
        is exhausted; a single exhausted model (e.g. an extreme variant) leaves siblings serving.
        """
        t_name = transport_name.strip().lower() if isinstance(transport_name, str) else ""
        if t_name not in EXTERNAL_TRANSPORT_BY_NAME:
            return False
        now = safe_pos_float(now_ts, default=None) or time.time()
        cand: Any = quota_snapshot if isinstance(quota_snapshot, Mapping) else cls._load_current_quota_snapshot()
        if not isinstance(cand, Mapping):
            return False
        health = cand.get("external_transport_health")
        entry = _active_transport_failure(health, t_name, now)
        if entry is not None and str(entry.get("reason") or "") in ROUTING_GATING_FAILURE_REASONS:
            return True
        t_quotas = cand.get("transport_quotas")
        if isinstance(t_quotas, Mapping):
            q_info = t_quotas.get(t_name)
            if isinstance(q_info, Mapping):
                ex_until = _normalize_expiry_ts(q_info.get("exhausted_until_ts")) or 0.0
                if ex_until > now:
                    return True
        transport_cls = EXTERNAL_TRANSPORT_BY_NAME[t_name]
        cfg = transport_cls.resolve_config()
        models = tuple(getattr(cfg, "models", ()) or ()) if cfg is not None else ()
        rt_ex = cand.get("runtime_exhausted") if isinstance(cand.get("runtime_exhausted"), Mapping) else {}
        if models and all(
            _is_model_runtime_exhausted(rt_ex, transport_cls.format_model_id(m), now) for m in models
        ):
            return True
        return False

    @classmethod
    def record_external_transport_failure(
        cls,
        transport_name: str,
        model_name: str,
        detail: str,
        *,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Persist an external transport failure cooldown and alert the operator on auth/model/quota failures.

        Auth and model-unavailable failures cool down for ``LLM_TRANSPORT_FAILURE_COOLDOWN_SEC``;
        quota-exhausted failures on a known model are model-scoped: only that model is skipped (via
        ``runtime_exhausted``) until the reset horizon parsed from the API error (falling back to
        ``LLM_TRANSPORT_FAILURE_COOLDOWN_SEC`` when no reset hint is present), so sibling models on the
        same subscription keep serving; transient/unclassified failures cool down for 1/10 of that
        value (min 60s). While a routing-gating cooldown is active the transport reports
        ``transport_ready=False``, so primary routing skips it without subprocess delay and agy
        low-quota alert suppression is lifted.
        """
        t_name = transport_name.strip().lower() if isinstance(transport_name, str) else ""
        transport_cls = EXTERNAL_TRANSPORT_BY_NAME.get(t_name)
        if transport_cls is None:
            return False
        cleaned_model = model_name.strip() if isinstance(model_name, str) else ""
        raw_detail = detail.strip() if isinstance(detail, str) else ""
        clean_detail = raw_detail[:200]
        now = safe_pos_float(now_ts, default=None) or time.time()
        # Classify and parse reset horizon on the FULL error string before truncating for storage.
        reason = transport_cls.classify_failure(raw_detail)
        cooldown_sec = resolve_transport_failure_cooldown_sec()
        gating = reason in ROUTING_GATING_FAILURE_REASONS
        if reason == "quota_exhausted":
            parsed_reset = parse_quota_reset_cooldown_sec(raw_detail, now_ts=now)
            eff_ttl = parsed_reset if parsed_reset is not None else cooldown_sec
        elif gating:
            eff_ttl = cooldown_sec
        else:
            eff_ttl = max(60.0, cooldown_sec / 10.0)
        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        already_active = False
        failures = 1
        send_alert = False
        alert_cooldown = resolve_quota_alert_cooldown_sec()
        reset_eta = format_duration_human(eff_ttl)
        if reason == "quota_exhausted" and cleaned_model:
            canonical_model = transport_cls.format_model_id(cleaned_model)
            with cls._quota_state_rmw_lock(state_path, _save_json_state):
                data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
                if not isinstance(data, dict):
                    data = {}
                rt_ex = (
                    dict(data.get("runtime_exhausted"))
                    if isinstance(data.get("runtime_exhausted"), dict)
                    else {}
                )
                prev_exp = _normalize_expiry_ts(rt_ex.get(canonical_model)) or 0.0
                already_exhausted = prev_exp > now
                rt_ex[canonical_model] = now + eff_ttl
                data["runtime_exhausted"] = rt_ex
                data.setdefault("checked_ts", now)
                cls._cache_and_save_quota_state_locked(state_path, data, _save_json_state)
            logger.warning(
                "External LLM model '%s' quota exhausted on '%s'; skipping model for %s; sibling models continue.",
                canonical_model, t_name, reset_eta,
            )
            if not already_exhausted:
                title = f"\u26a0\ufe0f AI LLM {t_name} Model Quota Exhausted ({cleaned_model})"
                msg = (
                    f"Model '{canonical_model}' hit its own subscription limit ({clean_detail or 'no detail'}). "
                    f"Routing skips only this model for ~{reset_eta}; sibling models on '{t_name}' keep serving."
                )
                cls._send_llm_routing_ntfy(title, msg, topic_env_key="NTFY_TOPIC_ERROR")
            cls._maybe_notify_all_primaries_exhausted(data)
            return True
        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
            if not isinstance(data, dict):
                data = {}
            health = (
                data.get("external_transport_health")
                if isinstance(data.get("external_transport_health"), dict)
                else {}
            )
            existing = health.get(t_name)
            prev_alert_ts = 0.0
            if isinstance(existing, dict):
                prev_until = _normalize_expiry_ts(existing.get("cooldown_until_ts")) or 0.0
                already_active = prev_until > now and str(existing.get("reason") or "") == (reason or "transient")
                prev_alert_ts = normalize_epoch_sec(existing.get("last_alert_ts"), default=0.0) or 0.0
                if prev_until > now - eff_ttl:
                    failures = safe_nonneg_int(existing.get("consecutive_failures"), 0) + 1
            cooldown_until = now + eff_ttl
            entry: Dict[str, Any] = {
                "reason": reason or "transient",
                "detail": clean_detail,
                "model": cleaned_model,
                "failed_ts": now,
                "cooldown_until_ts": cooldown_until,
                "consecutive_failures": failures,
            }
            if reason == "quota_exhausted":
                entry["reset_eta"] = reset_eta
            send_alert = (
                gating
                and not already_active
                and (prev_alert_ts <= 0.0 or now - prev_alert_ts >= alert_cooldown)
            )
            if send_alert:
                entry["last_alert_ts"] = now
            elif prev_alert_ts > 0.0:
                entry["last_alert_ts"] = prev_alert_ts
            health[t_name] = entry
            data["external_transport_health"] = health
            if reason == "quota_exhausted":
                t_quotas = (
                    dict(data.get("transport_quotas"))
                    if isinstance(data.get("transport_quotas"), dict)
                    else {}
                )
                t_quotas[t_name] = {
                    "checked_ts": now,
                    "source": "runtime_error",
                    "remaining_fraction": 0.0,
                    "exhausted_until_ts": cooldown_until,
                    "reset_eta": reset_eta,
                    "model": cleaned_model,
                }
                data["transport_quotas"] = t_quotas
            data.setdefault("checked_ts", now)
            cls._cache_and_save_quota_state_locked(state_path, data, _save_json_state)

        logger.warning(
            "External LLM transport '%s' failure recorded (model=%s, reason=%s, consecutive=%d); cooldown %.0fs (%s).",
            t_name, cleaned_model, reason or "transient", failures, eff_ttl, reset_eta,
        )
        if send_alert:
            fix = transport_cls.remediation_for(reason)
            if reason == "auth_expired":
                title = f"\U0001f6d1 AI LLM {t_name} Subscription Session Expired"
            elif reason == "quota_exhausted":
                title = f"\u26a0\ufe0f AI LLM {t_name} Quota Exhausted (reset ~{reset_eta})"
            else:
                title = f"\u26a0\ufe0f AI LLM {t_name} Model Unavailable"
                fix = (
                    "Model slug missing from the subscription catalog (or the session expired and the catalog "
                    f"could not load). {fix}"
                )
            msg = (
                f"Primary transport '{t_name}' model '{cleaned_model}' failed ({failures} consecutive): "
                f"{clean_detail or 'unknown error'}. {fix} "
                f"Routing skips '{t_name}' for {reset_eta} and falls back automatically; "
                f"agy low-quota alerts are re-enabled while the external primary is down."
            )
            cls._send_llm_routing_ntfy(title, msg, topic_env_key="NTFY_TOPIC_ERROR")
        cls._maybe_notify_all_primaries_exhausted(data)
        return True

    @classmethod
    def record_external_transport_success(cls, transport_name: str) -> bool:
        """Clear a persisted external transport failure cooldown after a successful call and notify recovery."""
        t_name = transport_name.strip().lower() if isinstance(transport_name, str) else ""
        if t_name not in EXTERNAL_TRANSPORT_BY_NAME:
            return False
        cand = cls._load_current_quota_snapshot()
        if isinstance(cand, dict):
            health = cand.get("external_transport_health")
            t_quotas = cand.get("transport_quotas")
            has_health = isinstance(health, dict) and t_name in health
            has_rt_quota = (
                isinstance(t_quotas, dict)
                and isinstance(t_quotas.get(t_name), dict)
                and t_quotas[t_name].get("source") == "runtime_error"
            )
            if not has_health and not has_rt_quota:
                return False
        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        removed: Optional[Dict[str, Any]] = None
        cleared_any = False
        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
            if not isinstance(data, dict):
                return False
            health = data.get("external_transport_health")
            if isinstance(health, dict) and t_name in health:
                entry = health.pop(t_name)
                removed = dict(entry) if isinstance(entry, dict) else {}
                cleared_any = True
                if health:
                    data["external_transport_health"] = health
                else:
                    data.pop("external_transport_health", None)
            t_quotas = data.get("transport_quotas")
            if (
                isinstance(t_quotas, dict)
                and isinstance(t_quotas.get(t_name), dict)
                and t_quotas[t_name].get("source") == "runtime_error"
            ):
                t_quotas.pop(t_name, None)
                cleared_any = True
                if t_quotas:
                    data["transport_quotas"] = t_quotas
                else:
                    data.pop("transport_quotas", None)
            if not cleared_any:
                return False
            cls._cache_and_save_quota_state_locked(state_path, data, _save_json_state)

        logger.info("External LLM transport '%s' recovered; failure cooldown cleared.", t_name)
        if str((removed or {}).get("reason") or "") in ROUTING_GATING_FAILURE_REASONS:
            cls._send_llm_routing_ntfy(
                f"\u2705 AI LLM {t_name} Primary Restored",
                f"Transport '{t_name}' answered successfully after "
                f"{safe_nonneg_int((removed or {}).get('consecutive_failures'), 1)} recorded failure(s); "
                f"primary routing and agy alert suppression resume.",
                topic_env_key="NTFY_TOPIC_SERVER",
            )
        return True

    @classmethod
    def _finalize_restored_latency_demotions(
        cls,
        restored_items: list[tuple[str, Dict[str, Any]]],
        *,
        notify: bool = True,
    ) -> None:
        if not restored_items:
            return
        topics_to_reset = [
            str(info.get("topic") or "").strip()
            for _, info in restored_items
            if isinstance(info, dict) and str(info.get("topic") or "").strip()
        ]
        try:
            agy_topics = importlib.import_module("orchestratorOS.agy.topics")
            agy_topics.reset_topic_slow_rotations(topics_to_reset or None)
        except Exception:
            pass
        models_str = ", ".join(m for m, _ in restored_items)
        logger.info("Restored latency-demoted LLM model(s) to primary priority: %s", models_str)
        if notify:
            title = f"\u2705 AI LLM Primary Model Restored: {models_str}"
            msg = (
                f"4-hour model/quota monitor confirmed healthy tokens, credits, and model availability. "
                f"Restored primary model(s): {models_str} (consecutive slow rotation counters reset)."
            )
            cls._send_llm_routing_ntfy(title, msg, topic_env_key="NTFY_TOPIC_SERVER")

    @classmethod
    def maybe_restore_latency_demoted_models(
        cls,
        quota_snapshot: Optional[Mapping[str, Any]] = None,
        *,
        available_models: Optional[Iterable[str]] = None,
        force: bool = False,
        notify: bool = True,
        now_ts: Optional[float] = None,
    ) -> list[str]:
        """Restore latency-demoted models when TTL elapsed (or ``force=True`` during 4h monitor) and quota/availability are healthy."""
        now = safe_pos_float(now_ts, default=None) or time.time()
        avail_set = (
            {str(m).strip().lower() for m in available_models if isinstance(m, str) and m.strip()}
            if available_models is not None
            else None
        )
        warn_thr = resolve_quota_low_warn_fraction(default=0.10)
        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        restored_items: list[tuple[str, Dict[str, Any]]] = []
        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
            if not isinstance(data, dict):
                return []
            demoted = data.get("latency_demoted_models")
            if not isinstance(demoted, dict) or not demoted:
                return []
            eff_snap = quota_snapshot if isinstance(quota_snapshot, Mapping) else data
            buckets = eff_snap.get("buckets") if isinstance(eff_snap.get("buckets"), Mapping) else {}
            avail_credits = safe_float(eff_snap.get("available_credits"), 0.0) or 0.0
            rt_ex = eff_snap.get("runtime_exhausted") if isinstance(eff_snap.get("runtime_exhausted"), Mapping) else {}

            remaining: Dict[str, Dict[str, Any]] = {}
            for m_name, info in demoted.items():
                if not isinstance(m_name, str) or not isinstance(info, dict):
                    continue
                restore_ts = _normalize_expiry_ts(info.get("restore_after_ts")) or 0.0
                due = bool(force) or restore_ts <= now
                is_avail = avail_set is None or m_name.strip().lower() in avail_set
                not_exhausted = not _is_model_runtime_exhausted(rt_ex, m_name, now)
                rem_frac = _lookup_bucket_remaining(buckets, m_name)
                quota_healthy = (
                    avail_credits > 0.0
                    or not buckets
                    or (rem_frac is not None and rem_frac > warn_thr)
                )
                if due and is_avail and not_exhausted and quota_healthy:
                    restored_items.append((m_name, dict(info)))
                else:
                    remaining[m_name] = dict(info)

            if restored_items:
                if remaining:
                    data["latency_demoted_models"] = remaining
                else:
                    data.pop("latency_demoted_models", None)
                cls._cache_and_save_quota_state_locked(state_path, data, _save_json_state)

        if restored_items:
            cls._finalize_restored_latency_demotions(restored_items, notify=notify)
        return [m for m, _ in restored_items]

    @classmethod
    def _record_model_quota_exhausted(
        cls,
        model_name: str,
        ttl_sec: Optional[float] = None,
        *,
        model_unrecognized: bool = False,
    ) -> None:
        """Record a runtime quota/credit error or model unavailability and trigger low-quota alert check."""
        if isinstance(model_name, bool) or not isinstance(model_name, str):
            return
        cleaned = model_name.strip()
        if not cleaned:
            return
        unrec = _parse_bool_flag(model_unrecognized, False)
        now = time.time()
        default_ttl = max(60.0, resolve_llm_timeout_sec() / 2.0)
        eff_ttl = safe_pos_float(ttl_sec, default=default_ttl) if ttl_sec is not None else default_ttl
        exp_until = now + max(15.0, eff_ttl)
        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        snapshot: Optional[Dict[str, Any]] = None
        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            data = cls._read_quota_state_path(state_path, _read_json_dict, default={})
            if not isinstance(data, dict):
                data = {}
            buckets = data.get("buckets") if isinstance(data.get("buckets"), dict) else {}
            runtime_exhausted = (
                data.get("runtime_exhausted")
                if isinstance(data.get("runtime_exhausted"), dict)
                else {}
            )
            paid_gemini_models, flash_gemini_models, claude_models = cls._resolve_model_pools(extra_models=(cleaned,))
            cleaned_lc = cleaned.lower()
            if unrec:
                affected: tuple[str, ...] = (cleaned,)
            elif cleaned_lc in paid_gemini_models:
                affected = paid_gemini_models
            elif cleaned_lc in flash_gemini_models:
                affected = flash_gemini_models
            elif cleaned_lc in claude_models or is_claude_model(cleaned_lc):
                affected = tuple(dict.fromkeys((*claude_models, *(k for k in buckets if is_claude_model(k)))))
            else:
                affected = (cleaned,)
            for m_alias in affected:
                buckets[m_alias] = 0.0
                runtime_exhausted[m_alias] = exp_until
            data["buckets"] = buckets
            data["runtime_exhausted"] = runtime_exhausted
            data.setdefault("checked_ts", now)
            if unrec:
                runtime_unrecognized = (
                    data.get("runtime_unrecognized")
                    if isinstance(data.get("runtime_unrecognized"), dict)
                    else {}
                )
                runtime_unrecognized[cleaned] = exp_until
                data["runtime_unrecognized"] = runtime_unrecognized
                data.setdefault("available_credits", 0.0)
            else:
                data["available_credits"] = 0.0
            cls._cache_and_save_quota_state_locked(state_path, data, _save_json_state)
            snapshot = dict(data)
        if not unrec and snapshot is not None:
            cls._maybe_notify_low_quota(snapshot)

    @classmethod
    def _maybe_notify_all_primaries_exhausted(cls, snapshot: Dict[str, Any]) -> None:
        """Alert (push and email) when no primary LLM can serve, once per quota alert cooldown."""
        now = time.time()
        last_alert_ts = normalize_epoch_sec(snapshot.get("all_primaries_alert_ts"), default=0.0) or 0.0
        if resolve_quota_alert_scope() == "off" or 0.0 <= now - last_alert_ts < resolve_quota_alert_cooldown_sec():
            return
        exhausted = resolve_exhausted_primary_transports(snapshot, now_ts=now)
        if not exhausted:
            return
        state_path, _read_json_dict, _save_json_state = cls._quota_io()
        with cls._quota_state_rmw_lock(state_path, _save_json_state):
            cur = cls._read_quota_state_path(state_path, _read_json_dict, default=None)
            merged = dict(cur) if isinstance(cur, dict) else dict(snapshot)
            merged["all_primaries_alert_ts"] = snapshot["all_primaries_alert_ts"] = now
            cls._cache_and_save_quota_state_locked(state_path, merged, _save_json_state)
        cls._send_llm_routing_ntfy(
            f"\U0001f6d1 ERROR: ALL PRIMARY LLM OUT OF QUOTA ({', '.join(exhausted)})",
            "No primary LLM can serve: every configured primary is out of quota or unavailable. AI trading decisions "
            "run on fallback models or stop until one of them resets or is topped up.",
        )

    @classmethod
    def _maybe_notify_low_quota(cls, snapshot: Dict[str, Any]) -> None:
        """Send an alert on NTFY_TOPIC_ERROR when primary paid model quota/credits are near zero."""
        if not isinstance(snapshot, dict):
            return
        buckets = snapshot.get("buckets")
        if not isinstance(buckets, dict) or not buckets:
            return
        cls._maybe_notify_all_primaries_exhausted(snapshot)
        warn_threshold = resolve_quota_low_warn_fraction(default=0.10)
        cooldown_sec = resolve_quota_alert_cooldown_sec()

        paid_gemini_models, flash_gemini_models, claude_models = cls._resolve_model_pools()
        primary_agy_models = resolve_primary_agy_models() or paid_gemini_models
        pool_rem = summarize_quota_pool_remaining(
            snapshot,
            paid_gemini_models=paid_gemini_models,
            flash_gemini_models=flash_gemini_models,
            claude_models=claude_models,
            primary_models=primary_agy_models,
        )
        available_credits = pool_rem["available_credits"]
        primary_rem = pool_rem["primary_rem"]
        claude_rem = pool_rem["claude_rem"]
        flash_rem = pool_rem["flash_rem"]

        suppress_alert, _ = should_suppress_agy_low_quota_alert(quota_snapshot=snapshot)
        alert_updates: Dict[str, Any] = {}
        if available_credits > 0.0 or primary_rem > warn_threshold or suppress_alert:
            if snapshot.get("last_alert_tier") not in (None, "", "ok"):
                alert_updates = {"last_alert_tier": "ok"}
        else:
            has_flash_pool = bool(flash_gemini_models)
            if claude_rem <= warn_threshold and (not has_flash_pool or flash_rem <= warn_threshold):
                alert_tier, severity_rank = "all_exhausted", 3
            elif claude_rem <= warn_threshold:
                alert_tier, severity_rank = "all_paid_low", 2
            else:
                alert_tier, severity_rank = "primary_low", 1

            rank_map = {
                "ok": 0,
                "primary_low": 1,
                "all_paid_low": 2,
                "all_exhausted": 3,
            }
            prev_tier = str(snapshot.get("last_alert_tier") or "ok")
            prev_rank = rank_map.get(prev_tier, 0)
            now = time.time()
            last_alert_ts = normalize_epoch_sec(snapshot.get("last_alert_ts"), default=0.0) or 0.0

            if severity_rank <= prev_rank and last_alert_ts > 0.0 and 0.0 <= (now - last_alert_ts) < cooldown_sec:
                return

            try:
                watchdog_common = importlib.import_module("orchestratorOS.lib.watchdog_common")
            except Exception:
                return

            ntfy_mocked = (
                hasattr(watchdog_common.send_ntfy, "_mock_name")
                or getattr(watchdog_common.send_ntfy, "__module__", "") != "orchestratorOS.lib.watchdog_common"
            )
            if (
                not is_unmocked_llm_query_allowed()
                and not ntfy_mocked
                and not bool_env("LLM_FORCE_QUOTA_ALERT_TEST", default=False)
            ):
                return

            primary_family = (
                model_family_base(primary_agy_models[0])
                if primary_agy_models
                else (model_family_base(paid_gemini_models[0]) if paid_gemini_models else "primary-llm")
            )
            claude_family = model_family_base(claude_models[0]) if claude_models else "claude"
            flash_part = (
                f" | {model_family_base(flash_gemini_models[0])} (fallback): {flash_rem * 100:.0f}%"
                if flash_gemini_models
                else ""
            )
            title = (
                "\U0001f6d1 ERROR: AI LLM Quota Near Zero"
                if primary_rem > 0.0
                else f"\U0001f6d1 ERROR: AI LLM Paid {primary_family} Quota Exhausted (0%)"
            )
            msg = (
                f"Available credits: {available_credits:.0f} | "
                f"{primary_family} (primary): {primary_rem * 100:.0f}% | "
                f"{claude_family} (paid fallback): {claude_rem * 100:.0f}%{flash_part}. "
                f"Automatic routing activated on first model with confirmed quota; "
                f"immediate dynamic recovery to {primary_family} upon top-up/reset."
            )
            try:
                watchdog_common.send_ntfy(title, msg)
                alert_updates = {"last_alert_ts": now, "last_alert_tier": alert_tier}
            except Exception as exc:
                logger.debug("Failed sending low-quota NTFY alert: %s", exc)

        if alert_updates:
            state_path, _read_json_dict, _save_json_state = cls._quota_io()
            with cls._quota_state_rmw_lock(state_path, _save_json_state):
                cur = cls._read_quota_state_path(state_path, _read_json_dict, default=None)
                merged = dict(cur) if isinstance(cur, dict) else dict(snapshot)
                merged.update(alert_updates)
                snapshot.update(alert_updates)
                cls._cache_and_save_quota_state_locked(state_path, merged, _save_json_state)
