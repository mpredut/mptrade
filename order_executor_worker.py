#!/usr/bin/env python3
"""Unified single-writer Order Executor daemon (absorbs order_retry_worker + monitororder)."""
from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from botcore import add_store_true_cli_args, single_instance
import instrument_registry as sym
import monitororder as mo
from order_executor.engine import OrderExecutorEngine
import order_retry as oq
import order_retry_worker as orw
from providers.market_api import api as mkt


def build_default_engine(*, emit_legacy_heartbeats: bool = True) -> OrderExecutorEngine:
    """Wire the pure ``OrderExecutorEngine`` to the live market API, retry worker, and open-order monitor."""
    return OrderExecutorEngine(
        mkt_api=mkt,
        retry_mod=oq,
        retry_worker_mod=orw,
        monitor_mod=mo,
        symbols_fn=sym.monitored_order_symbols,
        emit_legacy_heartbeats=emit_legacy_heartbeats,
    )


def main(argv: list[str] | None = None) -> int:
    import log  # noqa: F401 -- ensure timestamped stdout and daily logger file from startup

    parser = add_store_true_cli_args(
        argparse.ArgumentParser(description=__doc__),
        ("--once", "run a single unified retry + monitor pass, then exit"),
        ("--no-legacy-heartbeats", "emit only order_executor.heartbeat without legacy monitororder/order_retry heartbeats"),
    )
    args = parser.parse_args(argv)

    engine = build_default_engine(emit_legacy_heartbeats=not bool(args.no_legacy_heartbeats))
    if args.once:
        engine.startup()
        report = engine.run_cycle(force_retry=True, touch_heartbeats=True)
        print(f"[order_executor] single pass: {report.to_heartbeat_status()}")
        return 2 if report.retry_corrupted else 0

    single_instance("order_executor_worker")
    return engine.run_forever()


if __name__ == "__main__":
    raise SystemExit(main())
