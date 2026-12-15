"""VSignal: pure identification of sharp legs and V reversals on a price series.

A leg is the move across one trigger window, point to point: a FALL or, by the same formula with
the sign flipped, a RISE. Its threshold derives from the instrument anchor by the square root of
time. A reversal is a leg measured at its extreme and since retraced by a configured share: a V
(fall, then recovery) or an inverted V (rise, then pullback).

No I/O and no orders here; ``vexecutor.py`` decides what to execute. What each pattern paid on
1-minute history (offline/research/v_patterns/vsignal_study.py) is the reason only the FALL leg
carries an order today.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FALL = "FALL"
RISE = "RISE"
V_REVERSAL = "V"
INVERTED_V_REVERSAL = "INVERTED_V"
_LEG_SIGN = {FALL: -1.0, RISE: 1.0}
_REVERSAL_KIND = {FALL: V_REVERSAL, RISE: INVERTED_V_REVERSAL}


@dataclass(frozen=True)
class VSignalConfig:
    """Detection parameters shared by every instrument; the anchor percent is per instrument."""

    anchor_window_min: float
    windows_min: tuple[float, ...]
    max_gap_sec: float
    reversal_share: float
    trigger_lookback_sec: float = 0.0


def window_trigger_pct(anchor_pct: float, window_min: float, anchor_window_min: float) -> float:
    """Leg threshold of ``window_min``, derived from the instrument anchor by the square root of time."""
    return anchor_pct * math.sqrt(window_min / anchor_window_min)


def _clean_series(ts_sec, px):
    ts_arr, px_arr = np.asarray(ts_sec, dtype=np.float64), np.asarray(px, dtype=np.float64)
    valid = np.isfinite(px_arr) & (px_arr > 0.0)
    return ts_arr[valid], px_arr[valid]


def _price_at(ts_arr, px_arr, when_ts: float, max_gap_sec: float):
    """Last price at or before ``when_ts``; None when the series has a gap there (it would stretch the window)."""
    idx = np.searchsorted(ts_arr, when_ts, side="right") - 1
    if idx < 0 or when_ts - ts_arr[idx] > max_gap_sec:
        return None
    return px_arr[idx]


def detect_leg(ts_sec, px, now_ts: float, anchor_pct: float, cfg: VSignalConfig, kind: str) -> dict | None:
    """Pure: the widest triggered window of a ``kind`` leg as ``{kind, window_min, move_pct, price}``.

    When ``cfg.trigger_lookback_sec > 0``, every sample within that lookback of ``now_ts`` is checked so a
    brief threshold crossing between polls is not missed, provided the last price has not already retraced
    ``cfg.reversal_share`` of the move.
    """
    ts_arr, px_arr = _clean_series(ts_sec, px)
    if not ts_arr.size or now_ts - ts_arr[-1] > cfg.max_gap_sec:
        return None
    last = px_arr[-1]
    if cfg.trigger_lookback_sec > 0.0:
        start = min(np.searchsorted(ts_arr, now_ts - cfg.trigger_lookback_sec, side="left").item(), len(ts_arr) - 1)
        cand_ts, cand_px = ts_arr[start:], px_arr[start:]
    else:
        cand_ts, cand_px = np.array([now_ts], dtype=np.float64), px_arr[-1:]
    for window_min in sorted(cfg.windows_min, reverse=True):
        target = cand_ts - window_min * 60.0
        ref_idx = np.searchsorted(ts_arr, target, side="right") - 1
        valid = (ref_idx >= 0) & ((target - ts_arr[np.maximum(ref_idx, 0)]) <= cfg.max_gap_sec)
        if not np.any(valid):
            continue
        ref_px, c_px = px_arr[ref_idx[valid]], cand_px[valid]
        moves = _LEG_SIGN[kind] * (c_px / ref_px - 1.0) * 100.0
        best = np.argmax(moves)
        if moves[best] < window_trigger_pct(anchor_pct, window_min, cfg.anchor_window_min):
            continue
        if (last - c_px[best]) / (ref_px[best] - c_px[best]) >= cfg.reversal_share:
            continue
        return {
            "kind": kind,
            "window_min": window_min,
            "move_pct": moves[best].item(),
            "price": c_px[best].item(),
        }
    return None


def detect_reversal(ts_sec, px, now_ts: float, anchor_pct: float, cfg: VSignalConfig, leg_kind: str) -> dict | None:
    """Pure: a ``leg_kind`` leg into the extreme of the series, since retraced by ``cfg.reversal_share``.

    A FALL leg gives a V, a RISE leg an inverted V. The leg is the extreme price against the price one
    window before it; ``retraced`` is the share of that leg the last price has given back.
    """
    ts_arr, px_arr = _clean_series(ts_sec, px)
    if not ts_arr.size or now_ts - ts_arr[-1] > cfg.max_gap_sec:
        return None
    at = np.argmin(px_arr) if leg_kind == FALL else np.argmax(px_arr)
    extreme, last = px_arr[at], px_arr[-1]
    for window_min in sorted(cfg.windows_min, reverse=True):
        ref = _price_at(ts_arr[: at + 1], px_arr[: at + 1], ts_arr[at] - window_min * 60.0, cfg.max_gap_sec)
        if ref is None:
            continue
        move_pct = _LEG_SIGN[leg_kind] * (extreme / ref - 1.0) * 100.0
        if move_pct < window_trigger_pct(anchor_pct, window_min, cfg.anchor_window_min):
            continue
        retraced = (last - extreme) / (ref - extreme)
        if retraced < cfg.reversal_share:
            return None
        return {
            "kind": _REVERSAL_KIND[leg_kind],
            "window_min": window_min,
            "move_pct": move_pct,
            "retraced": retraced,
            "extreme_price": extreme,
            "extreme_age_sec": now_ts - ts_arr[at],
            "price": last,
        }
    return None
