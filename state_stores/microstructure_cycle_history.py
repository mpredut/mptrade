"""1:1 SSOT store owner for ``microstructure_cycle_history.json`` (locked read-merge-write)."""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Mapping, Optional

from botcore import normalize_epoch_sec, safe_pos_float, safe_pos_int
from cachepaths import MICROSTRUCTURE_CYCLE_HISTORY_FILENAME
from state_io import generation_file_lock, read_json_dict, read_json_file, save_json_state

from .base import StateStoreBase


def _snap_ts(item: Any) -> float:
    if not isinstance(item, Mapping):
        return 0.0
    return normalize_epoch_sec(item.get("ts"), default=0.0) or 0.0


def _merge_symbol_history_series(
    disk_rows: Any,
    new_rows: Any,
    *,
    max_age_sec: float = 14400.0,
    max_points: int = 90,
    now_ts: Optional[float] = None,
) -> list[dict[str, Any]]:
    eff_now = normalize_epoch_sec(now_ts, default=None)
    if eff_now is not None:
        max_disk_ts: Optional[float] = eff_now + 60.0
        max_new_ts: Optional[float] = eff_now + 60.0
    else:
        wall_cap = time.time() + 60.0
        new_ts_vals = [
            t for r in (new_rows if isinstance(new_rows, list) else ()) if (t := _snap_ts(r)) > 0.0
        ]
        max_new_in = max(new_ts_vals) if new_ts_vals else 0.0
        max_new_ts = None
        max_disk_ts = max(wall_cap, max_new_in + 60.0) if max_new_in > wall_cap else wall_cap

    by_ts: dict[float, dict[str, Any]] = {}
    for src, ts_cap in ((disk_rows, max_disk_ts), (new_rows, max_new_ts)):
        if not isinstance(src, list):
            continue
        for row in src:
            if not isinstance(row, Mapping):
                continue
            ts_v = _snap_ts(row)
            if ts_v <= 0.0:
                continue
            if ts_cap is not None and ts_v > ts_cap:
                continue
            by_ts[round(ts_v, 3)] = dict(row)
    if not by_ts:
        return []
    ordered = [by_ts[k] for k in sorted(by_ts)]
    latest_ts = _snap_ts(ordered[-1])
    if max_age_sec > 0.0 and latest_ts > 0.0:
        cutoff = latest_ts - max_age_sec
        ordered = [r for r in ordered if _snap_ts(r) >= cutoff]
    if max_points > 0 and len(ordered) > max_points:
        ordered = ordered[-max_points:]
    return ordered


class MicrostructureCycleHistoryStore(StateStoreBase):
    """Exclusive 1:1 owner for reading and locked read-merge-write updating ``microstructure_cycle_history.json``."""

    FILENAME = MICROSTRUCTURE_CYCLE_HISTORY_FILENAME
    SUBDOMAIN = "telemetry"
    STORAGE_ROOT = "cachedb"

    @classmethod
    def load_path(
        cls,
        mhist_path: str,
        *,
        read_json_fn: Optional[Callable[..., Any]] = None,
    ) -> dict[str, Any]:
        """Read ``microstructure_cycle_history.json`` from an explicit resolved path."""
        resolved_path = cls._resolve_disk_path(mhist_path)
        if not resolved_path or not cls.has_disk_file(resolved_path):
            return {}
        if callable(read_json_fn):
            try:
                raw = read_json_fn(mhist_path, default={})
            except TypeError:
                raw = read_json_fn(mhist_path)
            return dict(raw) if isinstance(raw, dict) else {}
        raw_d = read_json_dict(resolved_path, default=None, recover_previous=True)
        if isinstance(raw_d, dict):
            return dict(raw_d)
        raw_fb = read_json_file(resolved_path, default={})
        return dict(raw_fb) if isinstance(raw_fb, dict) else {}

    @classmethod
    def upsert_history_locked(
        cls,
        mhist_path: str,
        updates: Mapping[str, Any],
        *,
        max_age_sec: float = 14400.0,
        max_points: int = 90,
        indent: int = 2,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Atomically merge per-symbol cycle history updates under ``generation_file_lock`` (prevents lost updates)."""
        if not mhist_path or not isinstance(updates, Mapping):
            return False
        mhist_path = cls._resolve_disk_path(mhist_path)
        os.makedirs(os.path.dirname(os.path.abspath(mhist_path)), exist_ok=True)
        with generation_file_lock(mhist_path):
            disk_exists = cls.has_disk_file(mhist_path)
            disk_raw = (
                read_json_dict(mhist_path, default=None, recover_previous=True, repair_files=True)
                if disk_exists
                else None
            )
            disk_dict = dict(disk_raw) if isinstance(disk_raw, dict) else {}
            merged: dict[str, Any] = dict(disk_dict)
            for sym_k, rows in updates.items():
                if not isinstance(sym_k, str) or not sym_k.strip():
                    continue
                if isinstance(rows, list):
                    prev_rows_acc: list[Any] = []
                    stale_case_keys = [
                        dk for dk in list(merged)
                        if dk != sym_k and str(dk).upper() == sym_k.upper() and dk not in updates
                    ]
                    for sk in stale_case_keys:
                        sk_val = merged.pop(sk, None)
                        if isinstance(sk_val, list):
                            prev_rows_acc.extend(sk_val)
                    prev_own = merged.get(sym_k)
                    if isinstance(prev_own, list):
                        prev_rows_acc.extend(prev_own)
                    if not rows and prev_own is None and not prev_rows_acc:
                        merged[sym_k] = []
                    else:
                        merged[sym_k] = _merge_symbol_history_series(
                            prev_rows_acc,
                            rows,
                            max_age_sec=safe_pos_float(max_age_sec, default=14400.0) or 14400.0,
                            # max_points<=0 means "no count cap": retention is governed purely by max_age_sec.
                            max_points=safe_pos_int(max_points, default=0),
                            now_ts=now_ts,
                        )
                else:
                    merged[sym_k] = rows
            if disk_exists and merged == disk_dict:
                return True
            save_json_state(mhist_path, merged, indent=indent)
            return True
