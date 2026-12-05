"""Shared helpers for the 3-4 Dec audit replay (read-only over PROD caches + public klines)."""
import json, bisect
import numpy as np

R = '/home/predut/mptrade/'

def load_px1s(path):
    ts, px = [], []
    with open(path) as fh:
        for line in fh:
            try:
                t, p = json.loads(line)['i'][:2]
            except Exception:
                continue
            ts.append(int(t)); px.append(float(p))
    return np.asarray(ts, dtype=np.int64), np.asarray(px, dtype=np.float64)

def accel_quadratic(ts_ms, px, t_ms, window_sec=300.0, min_span_sec=120.0):
    """Producer-equivalent (pricewindow.calculate_acceleration): quadratic LSQ over the trailing window.

    Returns (vel %/min, acc %/min^2) or None when the window is too thin."""
    i1 = bisect.bisect_right(ts_ms, t_ms)
    i0 = bisect.bisect_left(ts_ms, t_ms - window_sec * 1000.0)
    if i1 - i0 < 3:
        return None
    t = (ts_ms[i0:i1] - ts_ms[i0]) / 60000.0
    if t[-1] * 60.0 < min_span_sec:
        return None
    p = px[i0:i1]
    y = (p - p[0]) * (100.0 / p[0])
    a, b, _c = np.polyfit(t, y, 2)
    return float(2 * a * t[-1] + b), float(2 * a)
