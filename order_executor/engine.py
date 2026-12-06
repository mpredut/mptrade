"""Single-writer unified Order Executor Engine (retry/deferral outbox + open-order repricing/escalation).

Unifies ``order_retry_worker`` (deferred/retried intent dispatch, venue reconciliation,
fill observation, expiry) and ``monitororder`` (active orderbook TTL enforcement,
monotonic fee-aware crossing chase, configurable LIMIT -> MARKET timeout escalation)
inside ONE serialized single-writer loop:

1. **Outbox pass first (P0 > P1 > P2)**: releases deferred intents as soon as temporary
   context blocks (``DEFER_WAIT``, ``GT_S``, ``daily_limit``, ``profit_guard``) clear and
   reconciles ambiguous/canceling claims before touching working orders.
2. **Orderbook monitor pass second**: reuses the freshly updated accepted-order TTL/owner
   snapshot on every fast tick (``MONITOR_OPEN_ORDER_INTERVAL``) to chase or escalate open
   orders toward fill without cross-process races against the retry worker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Optional, Sequence

from botcore import (
    _parse_bool_flag,
    is_interval_due,
    resolve_health_label,
    resolve_now_ts,
    safe_nonneg_int,
    safe_pos_float,
    touch_module_heartbeat,
)
from providers.ohlc_utils import ProviderError


@dataclass(frozen=True)
class ExecutorCycleReport:
    """Compact telemetry report produced by a single unified ``OrderExecutorEngine.run_cycle()`` pass."""

    ts: float
    retry_ran: bool = False
    retry_stats: Optional[dict[str, Any]] = None
    retry_error: Optional[str] = None
    retry_corrupted: bool = False
    monitor_ran: bool = False
    monitor_symbols: tuple[str, ...] = ()
    monitor_errors: tuple[str, ...] = ()
    overall_status: str = "ok"
    next_sleep_sec: float = 3.0

    def to_heartbeat_status(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.overall_status,
            "retry_ran": self.retry_ran,
            "monitor_ran": self.monitor_ran,
            "monitor_error_count": len(self.monitor_errors),
        }
        if isinstance(self.retry_stats, dict):
            payload["retry"] = dict(self.retry_stats)
        if self.retry_error:
            payload["retry_error"] = self.retry_error
        if self.monitor_errors:
            payload["last_monitor_error"] = self.monitor_errors[-1]
        return payload


@dataclass
class OrderExecutorEngine:
    """Single-writer execution coordinator unifying outbox retries and active orderbook chasing.

    Accepts its concrete runtime collaborators (``mkt_api``, ``retry_mod``, ``retry_worker_mod``,
    ``monitor_mod``, ``symbols_fn``) by dependency injection so the ``order_executor`` package
    remains strictly acyclic below Layer-5 workers while ``order_executor_worker.py`` performs
    live wiring.
    """

    mkt_api: Any
    retry_mod: Any
    retry_worker_mod: Any
    monitor_mod: Any
    symbols_fn: Callable[[], Sequence[str]]
    clock_fn: Callable[[], float] = field(default_factory=lambda: time.time)
    sleep_fn: Callable[[float], None] = field(default_factory=lambda: time.sleep)
    heartbeat_fn: Callable[..., Any] = field(default_factory=lambda: touch_module_heartbeat)
    auth_alert_fn: Optional[Callable[[dict[str, Any]], None]] = None
    auth_check_interval_sec: float = 21600.0
    emit_legacy_heartbeats: bool = True
    _last_retry_ts: float = field(default=0.0, init=False, repr=False)
    _last_auth_check_ts: float = field(default=0.0, init=False, repr=False)
    _last_auth_alert_ts: dict[tuple[str, str], float] = field(default_factory=dict, init=False, repr=False)
    _immediate_retry_requested: bool = field(default=False, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)

    @property
    def monitor_interval_sec(self) -> float:
        return safe_pos_float(getattr(self.monitor_mod, "MONITOR_OPEN_ORDER_INTERVAL", 3.0), default=3.0) or 3.0

    @property
    def error_sleep_sec(self) -> float:
        return safe_pos_float(getattr(self.monitor_mod, "TIME_SLEEP_ERROR", 1.0), default=1.0) or 1.0

    @property
    def retry_poll_sec(self) -> float:
        return safe_pos_float(getattr(self.retry_worker_mod, "WORKER_POLL_SEC", 30.0), default=30.0) or 30.0

    def startup(self) -> None:
        """Perform idempotent single-writer startup: consolidate deferred streams and warm up open orders."""
        if self._started:
            return
        if _parse_bool_flag(getattr(self.retry_mod, "RETRY_ENABLED", True), True):
            consolidate_fn = getattr(self.retry_mod, "consolidate_deferred_streams", None)
            if callable(consolidate_fn):
                try:
                    consolidated = consolidate_fn()
                    if consolidated:
                        print(
                            f"[order_executor] startup consolidation removed {len(consolidated)} "
                            "superseded deferred record(s)"
                        )
                except Exception as exc:  # noqa: BLE001
                    corrupt_cls = getattr(self.retry_mod, "RetryQueueCorruptionError", ())
                    if corrupt_cls and isinstance(exc, corrupt_cls):
                        alert_fn = getattr(self.retry_worker_mod, "_alert_queue_corruption", None)
                        if callable(alert_fn):
                            alert_fn(exc)
                    print(f"[order_executor] startup consolidation error (continuing): {exc}")
        warmup_fn = getattr(self.monitor_mod, "warmup_open_orders", None)
        if callable(warmup_fn):
            warmup_fn()
        self._started = True

    def _run_retry_phase(self, now_ts: float, *, force_retry: bool) -> tuple[bool, Optional[dict[str, Any]], Optional[str], bool]:
        if not _parse_bool_flag(getattr(self.retry_mod, "RETRY_ENABLED", True), True):
            return False, None, None, False
        due = (
            force_retry
            or self._immediate_retry_requested
            or self._last_retry_ts <= 0.0
            or now_ts < self._last_retry_ts
            or is_interval_due(now_ts, self._last_retry_ts, self.retry_poll_sec, force=False)
        )
        if not due:
            return False, None, None, False

        self._immediate_retry_requested = False
        self._last_retry_ts = now_ts
        corrupt_cls = getattr(self.retry_mod, "RetryQueueCorruptionError", None)
        try:
            stats = self.retry_worker_mod.process_once(self.mkt_api, now=now_ts)
            if isinstance(stats, dict) and (
                safe_nonneg_int(stats.get("attempted"), 0)
                or safe_nonneg_int(stats.get("expired"), 0)
                or safe_nonneg_int(stats.get("observed"), 0)
            ):
                print(f"[order_executor:retry] {stats}")
            return True, stats if isinstance(stats, dict) else {}, None, False
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{exc.__class__.__name__}: {exc}"
            is_corrupt = bool(corrupt_cls and isinstance(exc, corrupt_cls))
            if is_corrupt:
                alert_fn = getattr(self.retry_worker_mod, "_alert_queue_corruption", None)
                if callable(alert_fn):
                    alert_fn(exc)
                print(f"[order_executor:retry] queue corruption; pass aborted: {exc}")
            else:
                print(f"[order_executor:retry] pass error (continuing): {exc}")
            return True, None, err_msg, is_corrupt

    def _run_monitor_phase(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        monitored = tuple(self.symbols_fn() or ())
        cycle_maps: list[tuple[dict, dict]] = []
        errors: list[str] = []
        for symbol in monitored:
            for side in ("SELL", "BUY"):
                try:
                    self.monitor_mod.monitor_open_orders_by_type(symbol, side, _cycle_maps=cycle_maps)
                except Exception as exc:  # noqa: BLE001
                    err_prefix = "Provider API error" if isinstance(exc, ProviderError) else "Error"
                    err_detail = f"{symbol} {side} {type(exc).__name__}: {exc}"
                    print(f"[order_executor:monitor] {err_prefix} ({symbol} {side}): {exc}")
                    errors.append(err_detail)
        return monitored, tuple(errors)

    def _touch_heartbeats(self, report: ExecutorCycleReport, *, force: bool = False) -> None:
        intervals = {
            "open_order": self.monitor_interval_sec,
            "retry_poll": self.retry_poll_sec,
        }
        self.heartbeat_fn(
            "order_executor",
            force=force,
            symbols=list(report.monitor_symbols),
            status=report.to_heartbeat_status(),
            intervals=intervals,
        )
        if not self.emit_legacy_heartbeats:
            return
        if report.monitor_ran:
            mon_status: dict[str, Any] = {"status": "ok"}
            if report.monitor_errors:
                total_pairs = max(1, len(report.monitor_symbols) * 2)
                mon_status = {
                    "status": resolve_health_label(len(report.monitor_errors), total_pairs),
                    "errors": len(report.monitor_errors),
                    "last_error": report.monitor_errors[-1],
                }
            self.heartbeat_fn(
                "monitororder",
                force=force,
                symbols=list(report.monitor_symbols),
                status=mon_status,
                intervals={"open_order": self.monitor_interval_sec},
            )
        if report.retry_ran or not _parse_bool_flag(getattr(self.retry_mod, "RETRY_ENABLED", True), True):
            if not _parse_bool_flag(getattr(self.retry_mod, "RETRY_ENABLED", True), True):
                retry_hb: dict[str, Any] = {"retry_enabled": False}
            elif report.retry_corrupted:
                retry_hb = {"retry_enabled": True, "status": "corrupted", "error": report.retry_error}
            elif report.retry_error:
                retry_hb = {"retry_enabled": True, "status": "error", "error": report.retry_error}
            else:
                retry_hb = dict(report.retry_stats or {})
            self.heartbeat_fn(
                "order_retry",
                force=force,
                status=retry_hb,
                intervals={"poll": self.retry_poll_sec},
            )

    def _run_auth_health_check(self, now_ts: float) -> None:
        """Periodically verify venue execution credentials/agent-wallet expiry and dispatch alerts."""
        providers_fn = getattr(self.mkt_api, "providers", None)
        if not callable(providers_fn):
            return
        check_interval = safe_pos_float(self.auth_check_interval_sec, default=21600.0) or 21600.0
        due = (
            self._last_auth_check_ts <= 0.0
            or now_ts < self._last_auth_check_ts
            or is_interval_due(now_ts, self._last_auth_check_ts, check_interval, force=False)
        )
        if not due:
            return
        self._last_auth_check_ts = now_ts
        try:
            providers = list(providers_fn() or ())
        except Exception as exc:  # noqa: BLE001
            print(f"[order_executor:auth] could not enumerate providers (continuing): {exc}")
            return
        for prov in providers:
            check_fn = getattr(prov, "check_execution_auth_health", None)
            if not callable(check_fn):
                continue
            try:
                report = check_fn(now_ts=now_ts)
            except Exception as exc:  # noqa: BLE001
                print(f"[order_executor:auth] health check error for {getattr(prov, 'name', 'venue')}: {exc}")
                continue
            if not isinstance(report, dict) or not _parse_bool_flag(report.get("alert"), False):
                continue
            venue = str(report.get("venue") or getattr(prov, "name", "venue")).lower()
            status = str(report.get("status") or "warning").lower()
            severity = str(report.get("severity") or "warning").lower()
            cooldown = 21600.0 if severity == "critical" else 86400.0
            alert_key = (venue, status)
            prev_ts = self._last_auth_alert_ts.get(alert_key, 0.0)
            if prev_ts > 0.0 and now_ts >= prev_ts and (now_ts - prev_ts) < cooldown:
                continue
            self._last_auth_alert_ts[alert_key] = now_ts
            print(f"[order_executor:auth] ALERT ({venue}/{status}): {report.get('message')}")
            if callable(self.auth_alert_fn):
                try:
                    self.auth_alert_fn(report)
                except Exception as exc:  # noqa: BLE001
                    print(f"[order_executor:auth] alert dispatch failed (continuing): {exc}")

    def run_cycle(
        self,
        *,
        now: Optional[float] = None,
        force_retry: bool = False,
        touch_heartbeats: bool = True,
    ) -> ExecutorCycleReport:
        """Execute one serialized single-writer cycle: outbox pass first, then open-order monitor pass."""
        now_ts = resolve_now_ts(now if now is not None else self.clock_fn())
        self._run_auth_health_check(now_ts)

        retry_ran, retry_stats, retry_err, retry_corrupted = self._run_retry_phase(
            now_ts, force_retry=force_retry
        )
        prev_remaining = (
            safe_nonneg_int(retry_stats.get("remaining"), default=None)
            if isinstance(retry_stats, dict)
            else None
        )

        retry_enabled = _parse_bool_flag(getattr(self.retry_mod, "RETRY_ENABLED", True), True)
        seq_fn = getattr(self.retry_mod, "outbox_mutation_seq", None) if retry_enabled else None
        seq_before = seq_fn() if callable(seq_fn) else None

        monitored, monitor_errors = self._run_monitor_phase()

        # If monitoring wrote/updated any replacement or escalation intent in the outbox,
        # request an immediate retry pass on the next fast tick instead of waiting retry_poll_sec.
        if retry_enabled:
            if callable(seq_fn) and seq_before is not None:
                try:
                    if seq_fn() != seq_before:
                        self._immediate_retry_requested = True
                except Exception:
                    pass
            elif prev_remaining is not None:
                load_all_fn = getattr(self.retry_mod, "load_all", None)
                if callable(load_all_fn):
                    try:
                        cur_records = load_all_fn()
                        if isinstance(cur_records, list) and len(cur_records) > prev_remaining:
                            self._immediate_retry_requested = True
                    except Exception:
                        pass

        total_pairs = len(monitored) * 2
        if retry_corrupted:
            overall = "corrupted"
        elif retry_err and monitor_errors:
            overall = "error"
        elif monitor_errors:
            overall = resolve_health_label(len(monitor_errors), total_pairs)
        elif retry_err:
            overall = "degraded"
        else:
            overall = "ok"

        next_sleep = self.error_sleep_sec if (monitor_errors or retry_err) else self.monitor_interval_sec
        report = ExecutorCycleReport(
            ts=now_ts,
            retry_ran=retry_ran,
            retry_stats=retry_stats,
            retry_error=retry_err,
            retry_corrupted=retry_corrupted,
            monitor_ran=True,
            monitor_symbols=monitored,
            monitor_errors=monitor_errors,
            overall_status=overall,
            next_sleep_sec=next_sleep,
        )
        if touch_heartbeats:
            self._touch_heartbeats(report)
        return report

    def run_forever(self, *, max_cycles: Optional[int] = None) -> int:
        """Run the unified single-writer loop until stopped or ``max_cycles`` completes."""
        self.startup()
        print(
            f"[order_executor] start unified single-writer "
            f"(monitor_interval={self.monitor_interval_sec:g}s, retry_poll={self.retry_poll_sec:g}s)"
        )
        cycles = 0
        while not _parse_bool_flag(getattr(self.mkt_api, "stop", False), False):
            report = self.run_cycle(force_retry=(cycles == 0), touch_heartbeats=True)
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                return 2 if report.retry_corrupted else 0
            self.sleep_fn(report.next_sleep_sec)
        return 0


__all__ = [
    "ExecutorCycleReport",
    "OrderExecutorEngine",
]
