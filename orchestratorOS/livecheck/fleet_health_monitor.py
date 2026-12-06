#!/usr/bin/env python3
"""Autonomous Overnight Fleet & Backtest Monitor.

Continuously tracks:
1. Orchestrator Fleet & Bot Heartbeats (all processes defined in procs.conf).
2. Risk Guards & Telemetry Sensors (Pillars 1-4, Geopolitical, Sentiment, Whale positioning).
3. Autonomous AI Supervisor & Intent Gateway status in ENFORCE mode.
4. DEV Machine Overnight Backtest Sweeps execution and progress.
5. OS Resource Health (CPU load, Memory, Disk space).

Persists periodic health status to cachedb/fleet_health_status.json.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from botcore import (
    add_store_true_cli_args,
    clean_json_value,
    evaluate_heartbeat_files_freshness,
    json_stdout_guard,
    load_key_value_conf,
    parse_pos_cli_float,
    parse_procs_manifest,
    resolve_heartbeat_paths,
    safe_pos_float,
    safe_pos_int,
    _parse_bool_flag,
)
with json_stdout_guard(__name__ == "__main__" and "--once" in sys.argv):
    from cachepaths import resolve_cachedb_filepath
    from state_io import encode_json_payload, read_json_recovering, save_json_state
    from orchestratorOS.lib.technical_repair_ssot import (
        gather_basic_os_resources,
        gather_system_and_vpn_telemetry,
        summarize_fleet_sensor_status,
    )

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fleet_health_monitor")


@dataclass
class ProcessHealth:
    name: str
    pattern: str
    role: str
    is_running: bool
    heartbeat_fresh: bool
    age_seconds: float
    max_stale_seconds: float


@dataclass
class FleetHealthReport:
    ts: float
    fleet_healthy: bool
    total_processes: int
    running_processes: int
    stale_processes: int
    process_details: List[Dict[str, Any]]
    sensor_status: Dict[str, Any]
    autonomous_ai_mode: str
    dev_backtest_status: Dict[str, Any]
    system_resources: Dict[str, Any]


class FleetHealthMonitor:
    """Orchestrates overnight monitoring of production trading fleet and dev backtests."""

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        cachedb_dir: str = "cachedb",
        logs_dir: str = "logs",
        dev_host: str = "192.168.0.138",
        dev_port: int = 32238,
        dev_user: str = "predut",
    ) -> None:
        self.workspace_dir = workspace_dir or ROOT_DIR
        self.cachedb_dir = os.path.join(self.workspace_dir, cachedb_dir)
        self.logs_dir = os.path.join(self.workspace_dir, logs_dir)
        self.procs_conf = os.path.join(self.workspace_dir, "procs.conf")
        self.status_file = str(resolve_cachedb_filepath(os.path.join(self.cachedb_dir, "fleet_health_status.json")))

        self.dev_host = str(dev_host or "192.168.0.138").strip() or "192.168.0.138"
        p_int = safe_pos_int(dev_port, default=32238)
        self.dev_port = p_int if 1 <= p_int <= 65535 else 32238
        self.dev_user = str(dev_user or "predut").strip() or "predut"

    def _is_process_running(self, pattern: str) -> bool:
        """Checks if a process pattern is active using pgrep."""
        try:
            cmd = ["pgrep", "-f", pattern.rstrip("$")]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return res.returncode == 0
        except Exception:
            return False

    def check_processes(self, now: Optional[float] = None) -> List[ProcessHealth]:
        """Audits process running state and heartbeat timestamps."""
        now_ts = safe_pos_float(now, default=None) or time.time()
        results: List[ProcessHealth] = []

        for p in parse_procs_manifest(self.workspace_dir):
            running = self._is_process_running(p["pattern"])
            hb_log = p.get("hb_log", "")
            stale_threshold = p.get("hb_stale_s", 0.0)
            age_sec = 0.0
            fresh = True

            hb_paths = p.get("hb_paths")
            if not isinstance(hb_paths, list):
                hb_paths, _ = resolve_heartbeat_paths(
                    self.workspace_dir,
                    p.get("dir", self.workspace_dir),
                    p.get("name", ""),
                    p.get("pattern", ""),
                    hb_log,
                    stale_threshold,
                )

            fresh, age_sec, _, _ = evaluate_heartbeat_files_freshness(
                hb_paths or [],
                stale_threshold,
                now_ts,
            )

            results.append(ProcessHealth(
                name=p["name"],
                pattern=p["pattern"],
                role=p["role"],
                is_running=running,
                heartbeat_fresh=fresh,
                age_seconds=round(age_sec, 1),
                max_stale_seconds=stale_threshold,
            ))

        return results

    def gather_sensor_status(self) -> Dict[str, Any]:
        """Loads and summarizes real-time risk guards and telemetry files."""
        return summarize_fleet_sensor_status(self.cachedb_dir, read_json_recovering)

    def get_autonomous_modes(self) -> Dict[str, str]:
        """Extracts operational mode settings strictly from order_guard.conf."""
        modes = load_key_value_conf(
            self.workspace_dir,
            ROOT_DIR,
            filenames=("order_guard.conf",),
            lower_values=True,
        )
        if "supervisor_mode" not in modes:
            raise KeyError("Missing required 'supervisor_mode' in order_guard.conf")
        return modes

    def check_dev_backtest_progress(self) -> Dict[str, Any]:
        """Polls the DEV server to check ongoing master suite execution status."""
        status = {
            "reachable": False,
            "running": False,
            "current_step": "N/A",
            "last_log_line": "N/A",
        }
        try:
            ssh_cmd = [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4",
                "-p", str(self.dev_port),
                f"{self.dev_user}@{self.dev_host}",
                "pgrep -f '[r]un_overnight_master_suite.sh' >/dev/null && echo 'RUNNING' || echo 'STOPPED'; "
                "tail -n 5 ~/mptrade/logs/overnight_runs/latest_overnight.log ~/mptrade/logs/overnight_runs/master_suite_current.log 2>/dev/null || true",
            ]
            res = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=8)
            if res.returncode == 0:
                status["reachable"] = True
                lines = [
                    l.strip()
                    for l in res.stdout.strip().split("\n")
                    if l.strip() and not (l.strip().startswith("==>") and l.strip().endswith("<=="))
                ]
                if lines:
                    status["running"] = lines[0] == "RUNNING"
                    if len(lines) > 1:
                        status["last_log_line"] = lines[-1]
                        # Extract step if present
                        for l in reversed(lines):
                            if "[STEP " in l or "[STAGE " in l:
                                status["current_step"] = l
                                break
        except Exception as e:
            status["error"] = str(e)

        return status

    def run_cycle(self, persist: bool = True) -> FleetHealthReport:
        """Executes one comprehensive audit cycle and saves report."""
        now = time.time()
        proc_health = self.check_processes(now=now)
        running_cnt = sum(1 for p in proc_health if p.is_running)
        stale_cnt = sum(1 for p in proc_health if p.is_running and not p.heartbeat_fresh)
        healthy = bool(proc_health) and (running_cnt == len(proc_health)) and (stale_cnt == 0)

        sensors = self.gather_sensor_status()
        modes = self.get_autonomous_modes()
        dev_status = self.check_dev_backtest_progress()
        resources = gather_basic_os_resources(self.workspace_dir)

        report = FleetHealthReport(
            ts=now,
            fleet_healthy=healthy,
            total_processes=len(proc_health),
            running_processes=running_cnt,
            stale_processes=stale_cnt,
            process_details=[asdict(p) for p in proc_health],
            sensor_status=sensors,
            autonomous_ai_mode=modes["supervisor_mode"],
            dev_backtest_status=dev_status,
            system_resources=resources,
        )

        do_persist = _parse_bool_flag(persist, False)

        if do_persist:
            try:
                os.makedirs(os.path.dirname(self.status_file), exist_ok=True)
                save_json_state(self.status_file, clean_json_value(asdict(report)), indent=2)
            except Exception as e:
                logger.warning("Could not persist overnight status: %s", e)

        return report

    def loop(self, interval_seconds: float = 60.0) -> None:
        """Continuous execution loop."""
        sleep_s = safe_pos_float(interval_seconds, default=None)
        if sleep_s is None:
            raise ValueError("interval_seconds must be a positive finite number")
        logger.info("Starting Autonomous Overnight Monitor (interval=%.0fs)...", sleep_s)
        while True:
            try:
                report = self.run_cycle(persist=True)
                dev_run = "RUNNING" if report.dev_backtest_status.get("running") else "IDLE"
                logger.info(
                    "Monitor Tick: Fleet %d/%d running (%d stale) | AI Mode: %s | DEV Backtest: %s | Threat: %s",
                    report.running_processes,
                    report.total_processes,
                    report.stale_processes,
                    report.autonomous_ai_mode,
                    dev_run,
                    report.sensor_status.get("geopolitical_threat", {}).get("threat_level", "NORMAL"),
                )
            except Exception as e:
                logger.error("Error in monitor loop: %s", e, exc_info=True)
            time.sleep(sleep_s)


def harvest_fleet_and_system_telemetry(workspace_dir: str) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect fleet process status via FleetHealthMonitor and Linux OS / VPN / DNS / config audit telemetry."""
    fleet_processes: List[Dict[str, Any]] = []
    base_res: Dict[str, Any] = {}
    try:
        monitor = FleetHealthMonitor(workspace_dir=workspace_dir)
        fleet_processes = [asdict(p) for p in monitor.check_processes()]
        base_res = dict(gather_basic_os_resources(workspace_dir) or {})
    except Exception:
        base_res = {}
    return fleet_processes, gather_system_and_vpn_telemetry(workspace_dir, base_resources=base_res)


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Overnight Fleet & Backtest Monitor")
    add_store_true_cli_args(parser, ("--once", "Run a single check and exit"))
    parser.add_argument("--interval", type=parse_pos_cli_float, default=60.0, help="Loop interval in seconds")
    args = parser.parse_args()

    monitor = FleetHealthMonitor()
    if args.once:
        with json_stdout_guard(True) as json_out:
            rep = monitor.run_cycle(persist=True)
        json_out.write(encode_json_payload(asdict(rep), indent=2) + "\n")
    else:
        monitor.loop(interval_seconds=args.interval)


if __name__ == "__main__":
    main()
