#!/usr/bin/env python3
"""Single-writer Order Executor daemon: the retry/deferral outbox first, then the open orders.

One serialized loop does what the monitororder.py and order_retry_worker.py daemons did; both modules
remain as its libraries.
1. Outbox pass (``order_retry_worker.process_once``, P0 > P1 > P2) every ``RETRY_WORKER_POLL_SEC`` and on
   the next tick once the outbox has changed (a producer deferred an order, the open-order pass queued a
   replacement): deferred intents are released when their block clears, and ambiguous or cancelling
   claims are reconciled before a working order is touched.
2. Open-order pass (``monitororder.monitor_open_orders_by_type``) on every tick for each monitored symbol
   and side, on one accepted-order snapshot per tick: TTL expiry, the monotonic near-market chase and
   the timed LIMIT -> MARKET escalation.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from botcore import (
    add_store_true_cli_args,
    is_interval_due,
    resolve_health_label,
    safe_nonneg_int,
    single_instance,
    touch_module_heartbeat,
)
import instrument_registry as sym
import monitororder as mo
import order_retry as oq
import order_retry_worker as orw
from providers.market_api import api as mkt
from providers.ohlc_utils import ProviderError

MODULE = "order_executor"
SIDES = ("SELL", "BUY")
HEARTBEAT_INTERVALS = {"open_order": mo.MONITOR_OPEN_ORDER_INTERVAL, "retry_poll": orw.WORKER_POLL_SEC}


class OrderExecutor:
    """The loop and what it keeps between ticks: when the outbox pass last ran, how it ended and what the
    outbox looked like afterwards."""

    def __init__(self) -> None:
        self.last_retry_ts = 0.0
        self.retry_requested = True  # The first tick always drains the outbox.
        self.outbox_seq = None
        self.retry_stats: dict | None = None
        self.retry_error: str | None = None
        self.retry_corrupted = False

    def startup(self) -> None:
        """Drop superseded deferred records and seed the open orders the venues already hold."""
        if oq.RETRY_ENABLED:
            try:
                removed = oq.consolidate_deferred_streams()
                if removed:
                    print(f"[order_executor] startup consolidation removed {len(removed)} superseded deferred record(s)")
            except Exception as exc:  # noqa: BLE001 -- A damaged queue must not leave the open orders unwatched.
                if isinstance(exc, oq.RetryQueueCorruptionError):
                    orw._alert_queue_corruption(exc)
                print(f"[order_executor] startup consolidation error (continuing): {exc}")
        mo.warmup_open_orders()

    def _outbox_pass(self, now_ts: float) -> bool:
        """Run the outbox pass when it is due and keep its outcome; return True when it ran and failed."""
        due = (
            self.retry_requested
            or now_ts < self.last_retry_ts
            or is_interval_due(now_ts, self.last_retry_ts, orw.WORKER_POLL_SEC)
        )
        if not oq.RETRY_ENABLED or not due:
            return False
        self.retry_requested = False
        self.last_retry_ts = now_ts
        self.retry_stats, self.retry_error, self.retry_corrupted = None, None, False
        try:
            self.retry_stats = orw.process_once(mkt, now=now_ts)
            if any(safe_nonneg_int(self.retry_stats.get(key), 0) for key in ("attempted", "expired", "observed")):
                print(f"[order_executor:retry] {self.retry_stats}")
        except Exception as exc:  # noqa: BLE001 -- The open orders are still checked this tick.
            self.retry_error = f"{exc.__class__.__name__}: {exc}"
            self.retry_corrupted = isinstance(exc, oq.RetryQueueCorruptionError)
            if self.retry_corrupted:
                orw._alert_queue_corruption(exc)
                print(f"[order_executor:retry] queue corruption; pass aborted: {exc}")
            else:
                print(f"[order_executor:retry] pass error (continuing): {exc}")
        self.outbox_seq = oq.outbox_mutation_seq()
        return self.retry_error is not None

    def _open_order_pass(self) -> tuple[list[str], list[str]]:
        """Check the open orders of every monitored symbol and side; return (symbols, errors)."""
        try:
            symbols = list(sym.monitored_order_symbols())
        except Exception as exc:  # noqa: BLE001
            print(f"[order_executor:monitor] Symbol resolution error: {exc}")
            return [], [f"symbols {type(exc).__name__}: {exc}"]
        errors: list[str] = []
        accepted_maps: dict = {}  # One accepted-order snapshot per venue for the whole tick.
        for symbol in symbols:
            for side in SIDES:
                try:
                    mo.monitor_open_orders_by_type(symbol, side, accepted_maps=accepted_maps)
                except Exception as exc:  # noqa: BLE001 -- One pair must not stop the others.
                    label = "Provider API error" if isinstance(exc, ProviderError) else "Error"
                    print(f"[order_executor:monitor] {label} ({symbol} {side}): {exc}")
                    errors.append(f"{symbol} {side} {type(exc).__name__}: {exc}")
        return symbols, errors

    def _health(self, pair_count: int, errors: list[str]) -> dict:
        """Heartbeat status: the label of the tick plus what the last outbox pass and open-order pass reported."""
        if self.retry_corrupted:
            label = "corrupted"
        elif self.retry_error and errors:
            label = "error"
        elif errors:
            label = resolve_health_label(len(errors), pair_count)
        else:
            label = "degraded" if self.retry_error else "ok"
        status: dict = {"status": label, "retry_enabled": oq.RETRY_ENABLED, "monitor_error_count": len(errors)}
        if self.retry_stats is not None:
            status["retry"] = self.retry_stats
        if self.retry_error:
            status["error"] = self.retry_error
        if errors:
            status["last_error"] = errors[-1]
        return status

    def run_cycle(self, now_ts: float) -> tuple[dict, float]:
        """One tick: the outbox when it is due, then every open order; return (status, seconds to sleep)."""
        if self.outbox_seq is not None and oq.outbox_mutation_seq() != self.outbox_seq:
            self.retry_requested = True  # Written since the last pass: by the open-order pass or another process.
        retry_failed = self._outbox_pass(now_ts)
        symbols, errors = self._open_order_pass()
        status = self._health(len(symbols) * len(SIDES), errors)
        touch_module_heartbeat(MODULE, symbols=symbols, status=status, intervals=HEARTBEAT_INTERVALS)
        return status, (mo.TIME_SLEEP_ERROR if (errors or retry_failed) else mo.MONITOR_OPEN_ORDER_INTERVAL)

    def run_forever(self, *, max_cycles: int | None = None) -> None:
        """Run the loop until the market API is stopped (or ``max_cycles`` ticks have run)."""
        self.startup()
        print(
            f"[order_executor] start unified single-writer "
            f"(monitor_interval={mo.MONITOR_OPEN_ORDER_INTERVAL:g}s, retry_poll={orw.WORKER_POLL_SEC:g}s)"
        )
        cycles = 0
        while not mkt.stop:
            try:
                _, sleep_sec = self.run_cycle(time.time())
            except Exception as exc:  # noqa: BLE001 -- The loop outlives any single tick.
                print(f"[order_executor] unexpected cycle error (continuing): {exc}")
                sleep_sec = mo.TIME_SLEEP_ERROR
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                return
            time.sleep(sleep_sec)


def main(argv: list[str] | None = None) -> int:
    import log  # noqa: F401 -- ensure timestamped stdout and daily logger file from startup

    parser = add_store_true_cli_args(
        argparse.ArgumentParser(description=__doc__),
        ("--once", "run a single outbox + open-order pass, then exit"),
    )
    args = parser.parse_args(argv)

    executor = OrderExecutor()
    if args.once:
        executor.startup()
        status, _ = executor.run_cycle(time.time())
        print(f"[order_executor] single pass: {status}")
        return 2 if executor.retry_corrupted else 0

    single_instance("order_executor_worker")
    executor.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
