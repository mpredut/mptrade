"""Sensors for the V-reversal research module: 1-second data loading, kinematics and past-only relative scales.

Velocity and acceleration use the same quadratic-fit formula as the production
``pricewindow.calculate_acceleration``: fit y(t) = a*t^2 + b*t + c over the window (y = % move from the
window start, t in minutes); velocity = dy/dt at the window end (%/min), acceleration = 2a (%/min^2).
"""
from __future__ import annotations

import json

import numpy as np

WINDOWS = (15, 30, 90, 300)


def load_series(path: str) -> dict:
    """Load a 1-second series onto a gap-free 1-second grid (float32 arrays to stay light on a shared host).

    Accepts the .npz written by fetch_1s.py and the earlier .json dumps ([t, high, low, close, qv, tb] or
    [t, close, qv, tb]).
    """
    if path.endswith(".npz"):
        z = np.load(path)
        t0 = int(z["t0"])
        idx = z["sec"].astype(np.int64)
        hi, lo, c, qv, tb = z["high"], z["low"], z["close"], z["qv"], z["tb"]
    else:
        k = np.array(json.load(open(path)), dtype=float)
        t0 = int(k[0, 0])
        idx = ((k[:, 0] - t0) // 1000).astype(np.int64)
        if k.shape[1] == 6:
            hi, lo, c, qv, tb = k[:, 1], k[:, 2], k[:, 3], k[:, 4], k[:, 5]
        else:
            c, qv, tb = k[:, 1], k[:, 2], k[:, 3]
            hi = lo = c
    n = int(idx[-1]) + 1
    close = np.full(n, np.nan, dtype=np.float32)
    close[idx] = c
    mask = np.isnan(close)
    if mask.any():                                   # forward-fill seconds without a kline
        last = np.where(~mask, np.arange(n), 0)
        np.maximum.accumulate(last, out=last)
        close = close[last]
    high = close.copy(); low = close.copy()
    high[idx] = hi; low[idx] = lo
    q = np.zeros(n, dtype=np.float32); b = np.zeros(n, dtype=np.float32)
    q[idx] = qv; b[idx] = tb
    return {"t0": t0, "n": n, "close": close, "high": np.maximum(high, close), "low": np.minimum(low, close), "qv": q, "tb": b}


def cut(s: dict, lo: int, hi: int) -> dict:
    """A working slice [lo, hi) in float64 (sensors are numerically safer in double precision)."""
    return {"t0": s["t0"] + lo * 1000, "n": hi - lo, **{k: s[k][lo:hi].astype(np.float64) for k in ("close", "high", "low", "qv", "tb")}}


def sign_flip_placebo(s: dict, seed: int = 11) -> dict:
    """Placebo series: every 1-second log return keeps its size but gets a random sign.

    Volatility clustering (and therefore the flushes that trigger the detectors) survives; any directional
    link between the past and the future is destroyed. A detector that still "earns" on it is an artefact.
    """
    rng = np.random.default_rng(seed)
    lc = np.log(s["close"].astype(np.float64))
    r = np.diff(lc)
    flip = rng.integers(0, 2, size=len(r)).astype(bool)
    r2 = np.where(flip, -r, r)
    lc2 = np.concatenate(([lc[0]], lc[0] + np.cumsum(r2)))
    up = np.log(s["high"].astype(np.float64)) - lc          # >= 0
    dn = lc - np.log(s["low"].astype(np.float64))           # >= 0
    f = np.concatenate(([False], flip))
    up2 = np.where(f, dn, up); dn2 = np.where(f, up, dn)
    out = dict(s)
    out["close"] = np.exp(lc2).astype(np.float32)
    out["high"] = np.exp(lc2 + up2).astype(np.float32)
    out["low"] = np.exp(lc2 - dn2).astype(np.float32)
    out["tb"] = np.where(f, s["qv"] - s["tb"], s["tb"]).astype(np.float32)
    return out


def kinematics(close: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Velocity (%/min) and acceleration (%/min^2) at each second from the last ``win`` one-second closes."""
    n = len(close)
    nf = float(win)
    u = np.arange(win) - 0.5 * (nf - 1.0)
    v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1
    d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    s1 = np.convolve(close, u[::-1], mode="valid")
    s2 = np.convolve(close, (u * u - v1)[::-1], mode="valid")
    scale = 100.0 / close[: len(s1)]
    c1 = scale * s1 / d1
    c2 = scale * s2 / d2
    dt_min = 1.0 / 60.0
    vel = np.full(n, np.nan)
    acc = np.full(n, np.nan)
    vel[win - 1:] = (c1 + c2 * (nf - 1.0)) / dt_min
    acc[win - 1:] = (2.0 * c2) / (dt_min * dt_min)
    return vel, acc


def trailing_scale(x: np.ndarray, lookback: int = 86400, step: int = 1800, sub: int = 5, min_frac: float = 0.25) -> np.ndarray:
    """Mean of |x| over the previous ``lookback`` seconds, refreshed every ``step`` seconds, using past data only.

    The value in force during [k*step, (k+1)*step) is computed from samples strictly before k*step. The mean
    (not the median) is used because thin pairs trade in a minority of seconds: their median is zero.
    """
    n = len(x)
    out = np.full(n, np.nan)
    ax = np.abs(x)
    for start in range(step, n, step):
        lo = max(0, start - lookback)
        w = ax[lo:start:sub]
        w = w[np.isfinite(w)]
        if len(w) >= (lookback // sub) * min_frac:
            m = float(w.mean())
            if m > 0.0:
                out[start:start + step] = m
    return out


LEVELS = (0.999, 0.9997, 0.9999)          # "huge" = beyond the top 0.1% / 0.03% / 0.01% of the previous 24 hours
LEVEL_LABELS = ("top 0.1%", "top 0.03%", "top 0.01%")


def trailing_quantiles(x: np.ndarray, qs=LEVELS, lookback: int = 86400, step: int = 1800, min_frac: float = 0.25) -> list:
    """Quantiles of |x| over the previous ``lookback`` seconds, refreshed every ``step`` seconds, past data only.

    Returns one float32 array per level. A quantile (not a multiple of a mean) keeps "huge" equally rare on a
    liquid pair and on a thin one.
    """
    n = len(x)
    out = [np.full(n, np.nan, dtype=np.float32) for _ in qs]
    ax = np.abs(x)
    for start in range(step, n, step):
        lo = max(0, start - lookback)
        w = ax[lo:start]
        w = w[np.isfinite(w)]
        if len(w) >= lookback * min_frac:
            vals = np.quantile(w, qs)
            for arr, val in zip(out, vals):
                if val > 0.0:
                    arr[start:start + step] = val
    return out


def rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate(([0.0], np.cumsum(x)))
    out = np.full(len(x), np.nan)
    out[w - 1:] = cs[w:] - cs[:-w]
    return out


def past_return(close: np.ndarray, w: int) -> np.ndarray:
    """Percent move over the last ``w`` seconds."""
    out = np.full(len(close), np.nan)
    out[w:] = (close[w:] / close[:-w] - 1.0) * 100.0
    return out


def build_sensors(s: dict) -> dict:
    """All sensors used by the detectors; every threshold uses past data only.

    Raw sensors: v<w>, a<w> (kinematics), r<w> (% move over w seconds), vol30, net10.
    Thresholds: thr[(key, level)] for key in a15, a30, v90, v300, r120, r300; vol30_p99; s300 (usual 5-minute move, %).
    """
    c = s["close"]
    out: dict = {"thr": {}}
    for w in WINDOWS:
        v, a = kinematics(c, w)
        out[f"v{w}"] = v.astype(np.float32)
        out[f"a{w}"] = a.astype(np.float32)
        if w in (15, 30):
            for lvl, arr in enumerate(trailing_quantiles(a)):
                out["thr"][(f"a{w}", lvl)] = arr
        if w in (90, 300):
            for lvl, arr in enumerate(trailing_quantiles(v)):
                out["thr"][(f"v{w}", lvl)] = arr
    for w in (10, 120, 300):
        r = past_return(c, w)
        out[f"r{w}"] = r.astype(np.float32)
        if w in (120, 300):
            for lvl, arr in enumerate(trailing_quantiles(r)):
                out["thr"][(f"r{w}", lvl)] = arr
        if w == 300:
            out["s300"] = trailing_scale(r).astype(np.float32)
    vol30 = rolling_sum(s["qv"], 30)
    out["vol30"] = vol30.astype(np.float32)
    out["vol30_p99"] = trailing_quantiles(vol30, qs=(0.99,))[0]
    out["net10"] = rolling_sum(2.0 * s["tb"] - s["qv"], 10).astype(np.float32)   # taker buy minus taker sell, last 10 s
    return out


def mirror(s: dict) -> dict:
    """Mirror the series in log space (inverted V becomes a V): used to run the BUY detectors as SELL detectors."""
    lc = np.log(s["close"])
    ref = lc[0]
    m = dict(s)
    m["close"] = np.exp(2.0 * ref - lc)
    m["high"] = np.exp(2.0 * ref - np.log(s["low"]))
    m["low"] = np.exp(2.0 * ref - np.log(s["high"]))
    m["tb"] = s["qv"] - s["tb"]
    return m
