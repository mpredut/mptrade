#!/usr/bin/env python3
"""Periodic read-only monitor for venue API credentials, agent-wallet expiry, PIA VPN billing/DIP expiry, and AI CLI sign-ins.

Runs decoupled from live trading bots and AI trading agents via cron (``24 */6 * * *``):
  1. Probes all configured ``MarketDataProvider`` adapters polymorphically via ``check_execution_auth_health()``
     (Hyperliquid 180-day API agent wallet, Binance API restrictions/IP whitelist/Ed25519 WS key,
      Kraken API key profile(s), Trading 212 API credentials).
  2. Probes Private Internet Access (PIA) VPN subscription and Dedicated IP token expiration via PIA Client API v2.
  3. Reads the local sign-ins of the Claude Code, agy and Qwen CLIs (expiry date where the CLI records one) and the
     end date of the one-year Claude token (``set_claude_token.py``).
  4. Persists structured status and alert cooldowns in ``statedb/system/credentials_health_state.json`` and
     dispatches ntfy + email alerts via ``notify_engine.ntfyapi``.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Mapping

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import botcore
from botcore import (
    add_store_true_cli_args,
    disable_auto_start_websockets_default,
    json_stdout_guard,
    now_str,
    split_csv,
)

# Never spawn exchange WebSocket threads during an out-of-band read-only cron health probe.
disable_auto_start_websockets_default()

with json_stdout_guard(__name__ == "__main__" and "--json" in sys.argv):
    from notify_engine import ntfyapi
    from orchestratorOS.lib.credentials_health import run_credentials_health_check
    from state_io import encode_json_payload


def dispatch_credential_health_alert(report: Mapping[str, Any]) -> None:
    """Deliver a venue credential or infrastructure account expiry alert via ntfy + email."""
    target = str(report.get("target") or report.get("venue") or "SYSTEM").upper()
    status = str(report.get("status") or "warning").upper()
    message = str(report.get("message") or f"{target} credential/account check reported {status}")
    rem_days = report.get("remaining_days")
    suffix = f" ({rem_days}d left)" if rem_days is not None else ""
    ntfyapi.notify(
        title=f"AUTH ALERT {target}: {status}{suffix}",
        body=message,
        source="credentials_monitor",
        symbol=target,
        email=True,
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_store_true_cli_args(
        parser,
        ("--force", "Run immediately regardless of the configured interval gate."),
        ("--dry-run", "Run probes without mutating disk state or dispatching notifications."),
        ("--no-notify", "Persist status without sending ntfy/email notifications."),
        ("--json", "Print the full structured check result as JSON."),
    )
    parser.add_argument(
        "--target",
        default="",
        help="Optional comma-separated subset of targets (e.g. hyperliquid,binance,kraken,t212,pia_account,pia_dip_frankfurt).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    targets = list(split_csv(args.target, lower=True)) if args.target else None
    handler = None if (args.dry_run or args.no_notify) else dispatch_credential_health_alert
    with json_stdout_guard(bool(args.json)) as json_out:
        botcore.load_env_stack()
        result = run_credentials_health_check(
            ROOT_DIR,
            targets=targets,
            force=bool(args.force),
            dry_run=bool(args.dry_run),
            event_handler=handler,
        )
    if args.json:
        json_out.write(encode_json_payload(result, indent=2, sort_keys=True) + "\n")
    else:
        status = result.get("status")
        if status != "not_due" or args.force or args.dry_run:
            t_map = result.get("targets") or {}
            summary_parts = []
            for name, info in sorted(t_map.items()):
                if not isinstance(info, Mapping):
                    continue
                st = info.get("status", "unknown")
                rem = info.get("remaining_days")
                rem_s = f"({rem}d)" if rem is not None else ""
                summary_parts.append(f"{name}={st}{rem_s}")
            print(
                f"[{now_str()}] [credentials_monitor] status={status} "
                f"alerts={len(result.get('alerts_dispatched') or [])} "
                f"{' '.join(summary_parts)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
