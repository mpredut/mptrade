"""The single-writer order executor loop: the outbox first, then the open orders, one heartbeat."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import order_executor_worker as oew
from providers.ohlc_utils import ProviderError

POLL_SEC = oew.orw.WORKER_POLL_SEC
TICK_SEC = oew.mo.MONITOR_OPEN_ORDER_INTERVAL
ERROR_SLEEP_SEC = oew.mo.TIME_SLEEP_ERROR


class _CorruptQueueError(RuntimeError):
    pass


@pytest.fixture
def loop(monkeypatch):
    """The worker with its collaborators replaced: what each pass does is set per test on the returned box."""
    box = SimpleNamespace(
        calls=[], heartbeats=[], sleeps=[], alerts=[], seq=[0], now=[1000.0],
        symbols=["TAOUSDC", "BTCUSDC"], retry=None, monitor=None,
    )

    def _process_once(_mkt, now=None):
        box.calls.append(("retry", now))
        if box.retry is not None:
            return box.retry(now)
        return {"attempted": 1, "succeeded": 1, "expired": 0, "observed": 0, "remaining": 0}

    def _monitor(symbol, side, accepted_maps=None):
        box.calls.append(("monitor", (symbol, side, id(accepted_maps))))
        if box.monitor is not None:
            box.monitor(symbol, side)

    monkeypatch.setattr(oew.oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(oew.oq, "RetryQueueCorruptionError", _CorruptQueueError)
    monkeypatch.setattr(oew.oq, "consolidate_deferred_streams", lambda: box.calls.append(("consolidate", None)) or [])
    monkeypatch.setattr(oew.oq, "outbox_mutation_seq", lambda: box.seq[0])
    monkeypatch.setattr(oew.orw, "process_once", _process_once)
    monkeypatch.setattr(oew.orw, "_alert_queue_corruption", box.alerts.append)
    monkeypatch.setattr(oew.mo, "warmup_open_orders", lambda: box.calls.append(("warmup", None)))
    monkeypatch.setattr(oew.mo, "monitor_open_orders_by_type", _monitor)
    monkeypatch.setattr(oew.sym, "monitored_order_symbols", lambda: list(box.symbols))
    monkeypatch.setattr(oew, "touch_module_heartbeat", lambda name, **kw: box.heartbeats.append((name, kw)))
    monkeypatch.setattr(oew, "time", SimpleNamespace(time=lambda: box.now[0], sleep=box.sleeps.append))
    monkeypatch.setattr(oew, "mkt", SimpleNamespace(stop=False))
    return box


def test_the_outbox_runs_before_the_open_orders_and_one_snapshot_serves_the_tick(loop) -> None:
    executor = oew.OrderExecutor()
    executor.startup()
    assert loop.calls == [("consolidate", None), ("warmup", None)]
    loop.calls.clear()

    # First tick: the outbox first, then SELL and BUY of every symbol on one accepted-order snapshot.
    status, sleep_sec = executor.run_cycle(1000.0)
    assert status["status"] == "ok" and status["retry"]["attempted"] == 1 and sleep_sec == TICK_SEC
    assert loop.calls[0] == ("retry", 1000.0)
    monitored = [item[1] for item in loop.calls[1:]]
    assert [(s, side) for s, side, _ in monitored] == [
        ("TAOUSDC", "SELL"), ("TAOUSDC", "BUY"), ("BTCUSDC", "SELL"), ("BTCUSDC", "BUY"),
    ]
    assert len({maps_id for _, _, maps_id in monitored}) == 1
    # One heartbeat for the whole executor.
    ((name, hb),) = loop.heartbeats
    assert name == "order_executor" and hb["symbols"] == ["TAOUSDC", "BTCUSDC"]
    assert hb["intervals"] == {"open_order": TICK_SEC, "retry_poll": POLL_SEC}

    # A tick inside the poll interval checks the open orders only; the outbox runs again once it is due.
    loop.calls.clear()
    status, _ = executor.run_cycle(1000.0 + TICK_SEC)
    assert all(tag == "monitor" for tag, _ in loop.calls) and status["retry"]["attempted"] == 1
    loop.calls.clear()
    executor.run_cycle(1000.0 + POLL_SEC)
    assert loop.calls[0] == ("retry", 1000.0 + POLL_SEC)


def test_an_outbox_written_since_the_last_pass_is_drained_on_the_next_tick(loop) -> None:
    def _queue_replacement(symbol, side):
        if (symbol, side) == ("TAOUSDC", "BUY") and loop.seq[0] == 0:
            loop.seq[0] = 1  # The open-order pass queued a replacement.

    loop.monitor = _queue_replacement
    executor = oew.OrderExecutor()
    executor.run_cycle(1000.0)
    loop.calls.clear()
    executor.run_cycle(1000.0 + TICK_SEC)
    assert loop.calls[0] == ("retry", 1000.0 + TICK_SEC)
    # Nothing new since that pass: the next tick is back on the poll interval.
    loop.calls.clear()
    executor.run_cycle(1000.0 + 2 * TICK_SEC)
    assert all(tag == "monitor" for tag, _ in loop.calls)


def test_a_corrupt_queue_and_a_failing_pair_stop_neither_pass(loop) -> None:
    def _corrupt(_now):
        raise _CorruptQueueError("bad jsonl line")

    def _one_pair_fails(symbol, side):
        if (symbol, side) == ("BTCUSDC", "SELL"):
            raise RuntimeError("venue timeout")

    loop.retry, loop.monitor = _corrupt, _one_pair_fails
    executor = oew.OrderExecutor()
    status, sleep_sec = executor.run_cycle(2000.0)
    assert status["status"] == "corrupted" and executor.retry_corrupted is True
    assert len(loop.alerts) == 1 and "bad jsonl line" in status["error"]
    assert status["monitor_error_count"] == 1 and "BTCUSDC SELL RuntimeError: venue timeout" == status["last_error"]
    assert len([c for c in loop.calls if c[0] == "monitor"]) == 4
    assert sleep_sec == ERROR_SLEEP_SEC


def test_run_forever_and_the_once_cli(loop) -> None:
    executor = oew.OrderExecutor()
    executor.run_forever(max_cycles=2)
    assert loop.sleeps == [TICK_SEC]
    assert loop.calls[:2] == [("consolidate", None), ("warmup", None)]

    # --once runs the startup and a single tick, and reports a corrupt queue through its exit code.
    loop.calls.clear()
    assert oew.main(["--once"]) == 0
    assert [tag for tag, _ in loop.calls][:3] == ["consolidate", "warmup", "retry"]

    def _corrupt(_now):
        raise _CorruptQueueError("bad jsonl line")

    loop.retry = _corrupt
    assert oew.main(["--once"]) == 2


def test_failing_pairs_report_degraded_then_error_then_ok_and_shorten_the_sleep(loop, monkeypatch) -> None:
    tick = {"n": 0}
    visited: list[tuple[int, str, str]] = []

    def _fail(symbol, side):
        visited.append((tick["n"], symbol, side))
        if tick["n"] == 0 and (symbol, side) == ("BTCUSDC", "SELL"):
            raise ProviderError("binance timeout")
        if tick["n"] == 1:
            raise ProviderError("all venues down")

    def _sleep(sec):
        loop.sleeps.append(sec)
        tick["n"] += 1
        loop.now[0] += 5.0

    loop.symbols, loop.monitor = ["BTCUSDC", "ETHUSDC"], _fail
    monkeypatch.setattr(oew.oq, "RETRY_ENABLED", False)
    monkeypatch.setattr(oew.time, "sleep", _sleep)
    oew.OrderExecutor().run_forever(max_cycles=3)

    assert [(s, side) for n, s, side in visited if n == 0] == [
        ("BTCUSDC", "SELL"), ("BTCUSDC", "BUY"), ("ETHUSDC", "SELL"), ("ETHUSDC", "BUY"),
    ]
    statuses = [hb["status"] for _, hb in loop.heartbeats]
    assert [st["status"] for st in statuses] == ["degraded", "error", "ok"]
    assert [st["monitor_error_count"] for st in statuses] == [1, 4, 0]
    assert all(st["retry_enabled"] is False and "retry" not in st for st in statuses)
    assert not any(tag in ("retry", "consolidate") for tag, _ in loop.calls)
    assert loop.sleeps == [ERROR_SLEEP_SEC, ERROR_SLEEP_SEC]


def test_the_heartbeat_keeps_the_outcome_of_the_last_outbox_pass_between_passes(loop) -> None:
    outcomes = iter([
        {"attempted": 0, "expired": 0, "observed": 0},
        RuntimeError("net_down"),
        _CorruptQueueError("bad jsonl"),
        {"attempted": 0, "expired": 0, "observed": 0},
    ])

    def _next_outcome(_now):
        nxt = next(outcomes)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    loop.retry = _next_outcome
    executor = oew.OrderExecutor()
    labels, errors = [], []
    for idx in range(4):
        # The pass tick, then a tick inside the poll interval: the status of the pass must not flap back to ok.
        for offset in (0.0, TICK_SEC):
            status, _ = executor.run_cycle(1000.0 + idx * POLL_SEC + offset)
            labels.append(status["status"])
            errors.append(status.get("error"))
    assert labels == ["ok", "ok", "degraded", "degraded", "corrupted", "corrupted", "ok", "ok"]
    assert "net_down" in errors[2] and errors[2] == errors[3]
    assert "_CorruptQueueError" in errors[4] and errors[6] is None
    assert len(loop.alerts) == 1
