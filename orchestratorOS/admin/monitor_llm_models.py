#!/usr/bin/env python3
"""4-hour LLM model, token, and credit health monitor across all configured transports.

Runs periodically (every 4 hours via cron: ``18 */4 * * *``):
  1. Audits available CLI models against ``config.env`` via ``audit_llm_model_catalog_and_binaries(force_refresh=True)``
     FIRST so ``agy-bot models`` refreshes any expired hourly OAuth token before quota probing.
  2. Probes live AGY OAuth quota/credits via ``LlmClient.probe_live_model_quota(force_refresh=True)``
     and probes all external transports with live quota APIs (e.g. Claude Code OAuth usage) via
     ``LlmClient.probe_external_transports_quota()``, unifying all provider state in ``llm_quota_status.json``.
  3. Automatically restores any latency-demoted primary models once tokens, credits, and model availability are healthy.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from botcore import add_store_true_cli_args, load_env_stack, safe_float
from intelligence.sentiment.llm_client import LlmClient
from intelligence.sentiment.llm_quota_router import (
    AGY_TRANSPORT_NAME,
    resolve_latency_demotion_ttl_sec,
    summarize_llm_providers_status,
)
from orchestratorOS.lib.technical_repair_ssot import audit_llm_model_catalog_and_binaries
from state_stores.llm_quota_status import LlmQuotaStatusStore


def run_llm_model_monitor(
    workspace_dir: str = _ROOT,
    *,
    force_refresh: bool = True,
    notify: bool = True,
) -> dict[str, Any]:
    """Run one 4-hour multi-transport LLM quota/token/model check and restore healthy latency-demoted models."""
    load_env_stack()
    monitor_interval_sec = resolve_latency_demotion_ttl_sec()
    # Audit catalog FIRST so `agy-bot models` refreshes the 1-hour OAuth token before live quota probing.
    catalog_audit = audit_llm_model_catalog_and_binaries(
        workspace_dir,
        min_interval_sec=monitor_interval_sec,
        force_refresh=force_refresh,
        persist=True,
    )
    quota_snap = LlmClient.probe_live_model_quota(
        force_refresh=force_refresh,
        restore_expired_demotions=False,
    )
    ext_quotas = LlmClient.probe_external_transports_quota()
    if ext_quotas:
        disk_snap = LlmQuotaStatusStore.read_recovering_path(LlmClient._get_quota_state_path(), default={})
        if isinstance(disk_snap, dict) and disk_snap:
            if isinstance(quota_snap, dict):
                merged = dict(quota_snap)
                if isinstance(disk_snap.get("transport_quotas"), dict):
                    merged["transport_quotas"] = dict(disk_snap["transport_quotas"])
                if isinstance(disk_snap.get("external_transport_health"), dict):
                    merged["external_transport_health"] = dict(disk_snap["external_transport_health"])
                quota_snap = merged
            else:
                quota_snap = disk_snap
    avail_models = (
        catalog_audit.get("available_models")
        if isinstance(catalog_audit, dict) and catalog_audit.get("agy_models_ok")
        else None
    )
    if isinstance(quota_snap, dict) and isinstance(avail_models, list):
        restored = LlmClient.maybe_restore_latency_demoted_models(
            quota_snap,
            available_models=avail_models,
            force=True,
            notify=notify,
        )
    else:
        restored = []
    providers_status = summarize_llm_providers_status(
        quota_snap if isinstance(quota_snap, dict) else None,
        catalog_audit=catalog_audit if isinstance(catalog_audit, dict) else None,
    )
    suppress_alert = bool(providers_status.get("agy_alert_suppressed"))
    suppress_reason = str(providers_status.get("agy_alert_suppression_reason") or "")
    topic_routes = providers_status.get("topic_routes") or {}
    transports = providers_status.get("transports") or {}
    qwen_topics = [
        tk
        for tk, route in topic_routes.items()
        if isinstance(route, dict) and route.get("transport") == "qwen_cli" and route.get("ready")
    ]
    qwen_info = transports.get("qwen_cli") if isinstance(transports, dict) else None
    return {
        "checked_ts": time.time(),
        "quota_ok": isinstance(quota_snap, dict) or bool(providers_status.get("primary_ok")),
        "available_credits": (quota_snap or {}).get("available_credits") if isinstance(quota_snap, dict) else None,
        "available_models_count": len(avail_models) if isinstance(avail_models, list) else 0,
        "missing_configured_models": (
            list(catalog_audit.get("missing_configured_models") or [])
            if isinstance(catalog_audit, dict)
            else []
        ),
        "restored_models": restored,
        "suppress_agy_alert": suppress_alert,
        "suppress_agy_alert_reason": suppress_reason,
        "providers_status": providers_status,
        "external_transport_quotas": ext_quotas,
        # backward-compat keys (derived from providers_status):
        "qwen_cli_primary_active": bool(qwen_topics),
        "qwen_cli_primary_topics": qwen_topics,
        "qwen_cli_models": list(qwen_info.get("models") or []) if isinstance(qwen_info, dict) else [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="4-hour LLM model catalog, quota & primary-model recovery monitor.")
    add_store_true_cli_args(
        parser,
        ("--no-notify", "Suppress NTFY/email notifications"),
    )
    args = parser.parse_args(argv)
    summary = run_llm_model_monitor(_ROOT, force_refresh=True, notify=not args.no_notify)
    ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
    transports = (summary.get("providers_status") or {}).get("transports") or {}
    agy_info = transports.get(AGY_TRANSPORT_NAME) if isinstance(transports, dict) else {}
    agy_rem = safe_float((agy_info or {}).get("primary_rem"), default=None)
    agy_rem_str = f"{agy_rem * 100.0:.0f}%" if agy_rem is not None else "None"
    ext_parts: list[str] = []
    for t_name, info in transports.items():
        if t_name == AGY_TRANSPORT_NAME or not isinstance(info, dict) or not info.get("configured"):
            continue
        q_info = info.get("quota") if isinstance(info.get("quota"), dict) else {}
        rem_f = safe_float(q_info.get("remaining_fraction"), default=None)
        rem_s = f" rem={rem_f * 100.0:.0f}%" if rem_f is not None else ""
        fail_s = f" fail={info.get('failure_reason')}" if info.get("failure_reason") else ""
        p_topics = info.get("primary_topics") or []
        if info.get("ready") and p_topics:
            ext_parts.append(
                f"{t_name}(topics={p_topics} models={info.get('models', [])}{rem_s})"
            )
        elif rem_s or fail_s:
            ext_parts.append(
                f"{t_name}(ready={info.get('ready')}{rem_s}{fail_s} models={info.get('models', [])})"
            )
    ext_suffix = (" " + " ".join(ext_parts)) if ext_parts else ""
    suppress = summary.get("suppress_agy_alert")
    suppress_note = f" suppress_agy_alert={suppress}({summary.get('suppress_agy_alert_reason', '')})" if suppress else ""
    print(
        f"[{ts_str}] [llm_model_monitor] quota_ok={summary['quota_ok']} "
        f"agy_rem={agy_rem_str} credits={summary['available_credits']} avail_models={summary['available_models_count']} "
        f"missing={summary['missing_configured_models']} restored={summary['restored_models']}"
        f"{ext_suffix}{suppress_note}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
