#!/usr/bin/env python3
"""Find AI supervisor cycles that started but never logged an end.

A cycle killed by the outer cron ``timeout`` leaves no message of its own; the only trace is a
start line without an end line. Run this on one console log per topic, because an end line does
not name its topic, for example a copy of ``logs/auto_trade_executor.log``::

    python3 offline/research/supervisor_cycle_audit.py auto_trade_executor.log
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from state_io import read_text_file  # noqa: E402

LOG_LINE_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) \[\w+\] (.*)")
START_PREFIX = "Starting Autonomous AI Supervisor cycle"
COMPLETE_PREFIX = "Autonomous AI Supervisor cycle complete"
SKIP_MARKERS = ("call skipped", "cycle skipped")
LONGEST_SHOWN = 6


@dataclass
class Cycle:
    """One supervisor cycle; ``end`` stays None when no end line was logged."""

    start: dt.datetime
    last: dt.datetime
    last_message: str
    end: dt.datetime | None = None

    @property
    def duration_sec(self) -> float:
        """Seconds from the start line to the last line that belongs to the cycle."""
        return (self.last - self.start).total_seconds()


def parse_cycles(lines: Iterable[str]) -> list[Cycle]:
    """Pair every start line with the first end line before the next start."""
    cycles: list[Cycle] = []
    for line in lines:
        match = LOG_LINE_RE.match(line)
        if match is None:
            continue
        ts, message = dt.datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S,%f"), match[2]
        if message.startswith(START_PREFIX):
            cycles.append(Cycle(start=ts, last=ts, last_message=message))
        elif cycles and cycles[-1].end is None:
            cycles[-1].last, cycles[-1].last_message = ts, message
            if message.startswith(COMPLETE_PREFIX) or any(marker in message for marker in SKIP_MARKERS):
                cycles[-1].end = ts
    return cycles


def format_report(cycles: list[Cycle]) -> str:
    """Return the counts, the longest finished cycles and every cycle without an end."""
    if not cycles:
        return "no supervisor cycles found"
    finished = [cycle for cycle in cycles if cycle.end is not None]
    out = [
        f"{cycles[0].start} .. {cycles[-1].start}: {len(cycles)} started, {len(finished)} ended, "
        f"{len(cycles) - len(finished)} without an end"
    ]
    for cycle in sorted(finished, key=lambda item: item.duration_sec, reverse=True)[:LONGEST_SHOWN]:
        out.append(f"LONGEST {cycle.start} {cycle.duration_sec:.0f}s")
    for index, cycle in enumerate(cycles):
        if cycle.end is None:
            following = cycles[index + 1].start if index + 1 < len(cycles) else "none (may still be running)"
            out.append(
                f"NO END {cycle.start} last line +{cycle.duration_sec:.0f}s, next start {following}: "
                f"{cycle.last_message[:160]}"
            )
    return "\n".join(out)


def main() -> int:
    """Print the report for each log given on the command line."""
    parser = argparse.ArgumentParser(description="Find AI supervisor cycles that never logged an end.")
    parser.add_argument("logs", nargs="+", help="console logs, each holding a single supervisor topic")
    for path in parser.parse_args().logs:
        print(f"== {path}")
        print(format_report(parse_cycles(read_text_file(path, errors="replace").splitlines())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
