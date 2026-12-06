"""Unit tests for the unified single-writer OrderExecutorEngine and CLI worker."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from order_executor.engine import ExecutorCycleReport, OrderExecutorEngine
import order_executor_worker as oew


class _CorruptQueueError(RuntimeError):
    pass


def _make_engine(
    *,
    retry_enabled: bool = True,
    retry_poll_sec: float = 30.0,
    monitor_interval_sec: float = 3.0,
    symbols: tuple[str, ...] = ("TAOUSDC", "BTCUSDC"),
    retry_side_effect=None,
    monitor_side_effect=None,
    queue_records_fn=None,
):
    call_log: list[tuple[str, object]] = []
    heartbeats: list[tuple[str, dict]] = []
    sleeps: list[float] = []
    now_box = [1000.0]

    def _process_once(mkt_api, now=None):
        call_log.append(("retry", now))
        if callable(retry_side_effect):
            return retry_side_effect(mkt_api, now=now)
        return {"attempted": 1, "succeeded": 1, "expired": 0, "observed": 0, "remaining": 0}

    def _monitor_by_type(symbol, side, _cycle_maps=None):
        call_log.append(("monitor", (symbol, side, id(_cycle_maps))))
        if callable(monitor_side_effect):
            return monitor_side_effect(symbol, side, _cycle_maps)
        return None

    retry_mod = SimpleNamespace(
        RETRY_ENABLED=retry_enabled,
        RetryQueueCorruptionError=_CorruptQueueError,
        consolidate_deferred_streams=lambda: call_log.append(("consolidate", None)) or [],
        load_all=queue_records_fn if callable(queue_records_fn) else (lambda: []),
    )
    corrupt_alerts: list[Exception] = []
    retry_worker_mod = SimpleNamespace(
        WORKER_POLL_SEC=retry_poll_sec,
        process_once=_process_once,
        _alert_queue_corruption=lambda exc: corrupt_alerts.append(exc),
    )
    monitor_mod = SimpleNamespace(
        MONITOR_OPEN_ORDER_INTERVAL=monitor_interval_sec,
        TIME_SLEEP_ERROR=1.0,
        warmup_open_orders=lambda: call_log.append(("warmup", None)),
        monitor_open_orders_by_type=_monitor_by_type,
    )
    mkt_api = SimpleNamespace(stop=False)

    engine = OrderExecutorEngine(
        mkt_api=mkt_api,
        retry_mod=retry_mod,
        retry_worker_mod=retry_worker_mod,
        monitor_mod=monitor_mod,
        symbols_fn=lambda: symbols,
        clock_fn=lambda: now_box[0],
        sleep_fn=lambda sec: sleeps.append(sec),
        heartbeat_fn=lambda name, **kw: heartbeats.append((name, kw)),
    )
    return engine, call_log, heartbeats, sleeps, now_box, corrupt_alerts


def test_engine_runs_retry_before_monitor_and_shares_cycle_maps_per_tick() -> None:
    engine, call_log, heartbeats, _, now_box, _ = _make_engine()
    engine.startup()
    assert call_log == [("consolidate", None), ("warmup", None)]
    call_log.clear()

    # Tick 1 at t=1000: retry runs FIRST, then monitor runs across (SELL, BUY) for every symbol sharing one _cycle_maps list
    rep1 = engine.run_cycle(now=1000.0)
    assert isinstance(rep1, ExecutorCycleReport)
    assert rep1.overall_status == "ok"
    assert rep1.retry_ran is True
    assert rep1.monitor_ran is True
    assert call_log[0][0] == "retry"
    mon_calls = [item[1] for item in call_log[1:]]
    assert [(s, side) for s, side, _ in mon_calls] == [
        ("TAOUSDC", "SELL"),
        ("TAOUSDC", "BUY"),
        ("BTCUSDC", "SELL"),
        ("BTCUSDC", "BUY"),
    ]
    # All monitor calls in one cycle share the exact same _cycle_maps instance
    assert len({cid for _, _, cid in mon_calls}) == 1
    hb_names = [name for name, _ in heartbeats]
    assert hb_names == ["order_executor", "monitororder", "order_retry"]

    # Tick 2 at t=1003 (< 30s retry_poll_sec): monitor runs fast, retry is skipped
    call_log.clear()
    heartbeats.clear()
    rep2 = engine.run_cycle(now=1003.0)
    assert rep2.retry_ran is False
    assert rep2.monitor_ran is True
    assert all(tag == "monitor" for tag, _ in call_log)
    assert [name for name, _ in heartbeats] == ["order_executor", "monitororder"]

    # Tick 3 at t=1030 (>= 30s retry_poll_sec): retry runs again before monitor
    call_log.clear()
    rep3 = engine.run_cycle(now=1030.0)
    assert rep3.retry_ran is True
    assert call_log[0][0] == "retry"


def test_engine_triggers_immediate_retry_when_monitor_enqueues_new_outbox_record() -> None:
    queue_state = {"count": 0}

    def _mon_enqueue(symbol, side, _maps):
        if symbol == "TAOUSDC" and side == "BUY":
            queue_state["count"] = 1

    engine, call_log, _, _, _, _ = _make_engine(
        monitor_side_effect=_mon_enqueue,
        queue_records_fn=lambda: [{"id": f"r{i}"} for i in range(queue_state["count"])],
    )

    rep1 = engine.run_cycle(now=1000.0)
    assert rep1.retry_ran is True
    assert engine._immediate_retry_requested is True

    # Next fast tick 3s later (< 30s poll) MUST run retry immediately to drain the newly enqueued intent!
    call_log.clear()
    rep2 = engine.run_cycle(now=1003.0)
    assert rep2.retry_ran is True
    assert call_log[0][0] == "retry"


def test_engine_isolates_retry_corruption_and_monitor_errors_without_crashing() -> None:
    def _raise_corrupt(_mkt, now=None):
        raise _CorruptQueueError("bad jsonl line")

    def _mon_partial_fail(symbol, side, _maps):
        if symbol == "BTCUSDC" and side == "SELL":
            raise RuntimeError("venue timeout")

    engine, _, heartbeats, _, _, corrupt_alerts = _make_engine(
        retry_side_effect=_raise_corrupt,
        monitor_side_effect=_mon_partial_fail,
    )

    rep = engine.run_cycle(now=2000.0)
    assert rep.retry_corrupted is True
    assert rep.overall_status == "corrupted"
    assert len(corrupt_alerts) == 1
    assert rep.monitor_ran is True
    assert len(rep.monitor_errors) == 1
    assert rep.next_sleep_sec == pytest.approx(1.0)
    retry_hb = dict(heartbeats)["order_retry"]["status"]
    assert retry_hb["status"] == "corrupted"


def test_engine_run_forever_and_worker_once_cli(monkeypatch) -> None:
    engine, call_log, _, sleeps, _, _ = _make_engine()
    rc = engine.run_forever(max_cycles=2)
    assert rc == 0
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(3.0)
    assert ("consolidate", None) in call_log
    assert ("warmup", None) in call_log

    # CLI --once mode runs one unified cycle cleanly without acquiring daemon lock
    ran = []

    class _StubEngine:
        def __init__(self, *, emit_legacy_heartbeats: bool = True):
            ran.append(("init", emit_legacy_heartbeats))

        def startup(self):
            ran.append(("startup", None))

        def run_cycle(self, *, force_retry: bool = False, touch_heartbeats: bool = True):
            ran.append(("run_cycle", force_retry, touch_heartbeats))
            return ExecutorCycleReport(ts=100.0, retry_ran=True, monitor_ran=True, overall_status="ok")

    monkeypatch.setattr(oew, "build_default_engine", lambda *, emit_legacy_heartbeats=True: _StubEngine(emit_legacy_heartbeats=emit_legacy_heartbeats))
    assert oew.main(["--once", "--no-legacy-heartbeats"]) == 0
    assert ran == [("init", False), ("startup", None), ("run_cycle", True, True)]


def test_engine_isolates_monitor_symbol_failure_and_reports_degraded_error_ok_transitions() -> None:
    """Ported from retired monitororder.monitor_orders(): degraded -> error -> ok transitions and error sleep."""
    from providers.ohlc_utils import ProviderError

    cycle_num = {"n": 0}
    visited: list[tuple[int, str, str]] = []

    def _mon_fail(symbol, side, _maps):
        c = cycle_num["n"]
        visited.append((c, symbol, side))
        if c == 0 and symbol == "BTCUSDC" and side == "SELL":
            raise ProviderError("binance timeout")
        if c == 1:
            raise ProviderError("all venues down")

    engine, _, heartbeats, sleeps, now_box, _ = _make_engine(
        symbols=("BTCUSDC", "ETHUSDC"),
        retry_enabled=False,
        monitor_interval_sec=3.0,
        monitor_side_effect=_mon_fail,
    )
    orig_sleep = engine.sleep_fn

    def _advancing_sleep(sec: float) -> None:
        orig_sleep(sec)
        cycle_num["n"] += 1
        now_box[0] += 5.0

    engine.sleep_fn = _advancing_sleep
    assert engine.run_forever(max_cycles=3) == 0

    c0_pairs = [(s, side) for c, s, side in visited if c == 0]
    assert c0_pairs == [("BTCUSDC", "SELL"), ("BTCUSDC", "BUY"), ("ETHUSDC", "SELL"), ("ETHUSDC", "BUY")]

    mon_hbs = [kw for name, kw in heartbeats if name == "monitororder" and not kw.get("force")]
    assert [hb["status"]["status"] for hb in mon_hbs] == ["degraded", "error", "ok"]
    assert mon_hbs[0]["status"]["errors"] == 1
    assert mon_hbs[1]["status"]["errors"] == 4
    assert sleeps == [1.0, 1.0]


def test_engine_reports_retry_ok_error_corrupted_ok_heartbeat_transitions() -> None:
    """Ported from retired order_retry_worker.main(): ok -> error -> corrupted -> ok heartbeat transitions."""
    outcomes = iter([
        {"attempted": 0, "expired": 0, "observed": 0},
        RuntimeError("net_down"),
        RuntimeError("net_still_down"),
        _CorruptQueueError("bad jsonl"),
        {"attempted": 0, "expired": 0, "observed": 0},
    ])

    def _retry_seq(_mkt, now=None):
        nxt = next(outcomes)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    engine, _, heartbeats, _, now_box, _ = _make_engine(
        retry_poll_sec=1.0,
        retry_side_effect=_retry_seq,
    )
    for idx in range(5):
        engine.run_cycle(now=1000.0 + idx * 5.0, force_retry=True)

    retry_hbs = [kw["status"] for name, kw in heartbeats if name == "order_retry" and not kw.get("force")]
    assert [st.get("status") for st in retry_hbs] == [None, "error", "error", "corrupted", None]
    assert "net_down" in retry_hbs[1]["error"]
    assert "_CorruptQueueError" in retry_hbs[3]["error"]
