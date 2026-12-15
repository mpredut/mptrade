"""Shared loaders for the tradeall entry study: replayed attempts and 1-minute bars per symbol."""
import glob
import os

import numpy as np
import pandas as pd

OUT = os.path.expanduser("~/exp/tradeall_entries/out")   # Written by signals.py on DEV (not in git).
MARGIN = 0.0115            # order_guard.conf profit margin: a lot is sold at its cost plus 1.15% or not at all.
FIRE_MAX_PER_TREND = 3     # config.env TRADEALL_FIRE_MAX_PER_TREND
SMALL = ("small_window_surge_up", "small_window_plunge_down", "accel_surge_up", "accel_plunge_down")


class Bars:
    """Dense 1-minute close / high / low from the first to the last minute (gaps carry the last close)."""

    def __init__(self, symbol, tags):
        parts = [np.load(p) for t in tags for p in sorted(glob.glob(os.path.join(OUT, f"{symbol}_{t}_1m.npy")))]
        a = np.vstack(parts)
        a = a[np.argsort(a[:, 0], kind="stable")]
        a = a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]
        self.m0 = int(a[0, 0])
        n = int(a[-1, 0]) - self.m0 + 1
        idx = (a[:, 0] - self.m0).astype(np.int64)
        c = np.full(n, np.nan)
        c[idx] = a[:, 1]
        c = pd.Series(c).ffill().to_numpy()
        self.c = c
        self.h, self.l = c.copy(), c.copy()
        self.h[idx], self.l[idx] = a[:, 2], a[:, 3]
        self.n = n

    def i(self, ts):
        return int(ts // 60) - self.m0


def load_events(symbol, tags):
    parts = [pd.read_csv(p) for t in tags for p in sorted(glob.glob(os.path.join(OUT, f"{symbol}_{t}_events.csv")))]
    ev = pd.concat(parts, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
    ev["family"] = np.where(ev.reason.isin(SMALL), "small", np.where(ev.reason.str.startswith("kalman_primary"), "primary", "big"))
    return ev


def kalman_gate_ok(side, reason, ktrend):
    """tradeall._kalman_gate_blocks in permissive mode: only the opposite Kalman trend blocks; plunge SELLs bypass."""
    if side == "SELL" and reason in ("accel_plunge_down", "small_window_plunge_down"):
        return True
    return ktrend != (-1 if side == "BUY" else 1)


def trend_state(bars, i, minutes, thr):
    if i - minutes < 0:
        return None
    r = bars.c[i] / bars.c[i - minutes] - 1.0
    return "DOWN" if r <= -thr else "UP" if r >= thr else "FLAT"
