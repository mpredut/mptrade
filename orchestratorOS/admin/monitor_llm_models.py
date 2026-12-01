#!/usr/bin/env python3
"""4-hour LLM model, token, and credit health monitor.

Runs periodically (every 4 hours via cron: ``18 */4 * * *``):
  1. Probes live OAuth token / credits / per-model quota buckets via ``GeminiClient.probe_live_model_quota(force_refresh=True)``.
  2. Audits available CLI models against ``config.env`` via ``audit_llm_model_catalog_and_binaries(force_refresh=True)``.
  3. Automatically restores any latency-demoted primary models once tokens, credits, and model availability are confirmed healthy.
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

from botcore import add_store_true_cli_args, load_dotenv
from intelligence.sentiment.gemini_client import GeminiClient
from intelligence.sentiment.llm_quota_router import (
    AGY_TRANSPORT_NAME,
    resolve_latency_demotion_ttl_sec,
    summarize_llm_providers_status,
)
from orchestratorOS.lib.technical_repair_ssot import audit_llm_model_catalog_and_binaries


def run_llm_model_monitor(
    workspace_dir: str = _ROOT,
    *,
    force_refresh: bool = True,
    notify: bool = True,
) -> dict[str, Any]:
    """Run one 4-hour LLM quota/token/model check and restore healthy latency-demoted models."""
    load_dotenv()
    monitor_interval_sec = resolve_latency_demotion_ttl_sec()
    quota_snap = GeminiClient.probe_live_model_quota(
        force_refresh=force_refresh,
        restore_expired_demotions=False,
    )
    catalog_audit = audit_llm_model_catalog_and_binaries(
        workspace_dir,
        min_interval_sec=monitor_interval_sec,
        force_refresh=force_refresh,
        persist=True,
    )
    avail_models = (
        catalog_audit.get("available_models")
        if isinstance(catalog_audit, dict) and catalog_audit.get("agy_models_ok")
        else None
    )
    if isinstance(quota_snap, dict) and isinstance(avail_models, list):
        restored = GeminiClient.maybe_restore_latency_demoted_models(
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
    ext_parts = [
        f"{t_name}(topics={info.get('primary_topics', [])} models={info.get('models', [])})"
        for t_name, info in transports.items()
        if t_name != AGY_TRANSPORT_NAME
        and isinstance(info, dict)
        and info.get("ready")
        and info.get("primary_topics")
    ]
    ext_suffix = (" " + " ".join(ext_parts)) if ext_parts else ""
    suppress = summary.get("suppress_agy_alert")
    suppress_note = f" suppress_agy_alert={suppress}({summary.get('suppress_agy_alert_reason', '')})" if suppress else ""
    print(
        f"[{ts_str}] [llm_model_monitor] quota_ok={summary['quota_ok']} "
        f"credits={summary['available_credits']} avail_models={summary['available_models_count']} "
        f"missing={summary['missing_configured_models']} restored={summary['restored_models']}"
        f"{ext_suffix}{suppress_note}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
