"""V-reversal detectors (BUY side). Each returns a boolean array: True at seconds where the pattern holds.

All thresholds are multiples ``k`` of a trailing, past-only median (see vsensors.trailing_scale), never fixed
numbers. Run them on ``vsensors.mirror(series)`` to get the inverted-V (SELL) detectors.
"""
from __future__ import annotations

import numpy as np

LEVELS = (0, 1, 2)     # index into vsensors.LEVELS: top 0.1% / 0.03% / 0.01% of the previous 24 hours

# name -> (description, levels)
GRID = {
    "accel_down_15": ("huge downward acceleration on 15s (owner's first formulation)", LEVELS),
    "accel_down_30": ("huge downward acceleration on 30s", LEVELS),
    "fall_braking": ("huge 90s speed down, 30s fall braking to a stop within 30s", LEVELS),
    "short_turn": ("5m speed still hugely down, 30s already rising and accelerating up", LEVELS),
    "climax_absorb": ("huge 2m drop, volume climax, takers still net selling but price no longer falling", LEVELS),
    "round_touch": ("huge 2m drop into a round price level", LEVELS),
    "big_drop_120": ("plain magnitude: huge 2m drop", LEVELS),
    "big_drop_300": ("plain magnitude: huge 5m drop", LEVELS),
}


def round_step(price: np.ndarray) -> np.ndarray:
    """Round-number grid: one tenth of the price's power of ten (BTC 42,000 -> 1,000; TAO 142 -> 10; ARB 0.105 -> 0.01)."""
    return np.power(10.0, np.floor(np.log10(price))) / 10.0


def detect(name: str, level: int, s: dict, S: dict) -> np.ndarray:
    c = s["close"]
    thr = S["thr"]
    with np.errstate(invalid="ignore", divide="ignore"):
        if name == "accel_down_15":
            return (S["a15"] <= -thr[("a15", level)]) & (S["v15"] < 0)
        if name == "accel_down_30":
            return (S["a30"] <= -thr[("a30", level)]) & (S["v30"] < 0)
        if name == "fall_braking":
            v, a = S["v30"], S["a30"]
            stop_min = np.where(a > 0, -v / a, np.inf)
            return (S["v90"] <= -thr[("v90", level)]) & (v < 0) & (a > 0) & (stop_min <= 0.5)
        if name == "short_turn":
            return (S["v300"] <= -thr[("v300", level)]) & (S["v30"] > 0) & (S["a30"] > 0)
        if name == "climax_absorb":
            return (S["r120"] <= -thr[("r120", level)]) & (S["vol30"] >= S["vol30_p99"]) & (S["net10"] < 0) & (S["r10"] >= 0)
        if name == "round_touch":
            step = round_step(c)
            lvl_px = np.round(c / step) * step
            low5 = np.minimum.reduce([np.roll(s["low"], j) for j in range(5)])
            near = np.abs(low5 / lvl_px - 1.0) <= 0.0003
            return (S["r120"] <= -thr[("r120", level)]) & near & (c >= lvl_px)
        if name == "big_drop_120":
            return S["r120"] <= -thr[("r120", level)]
        if name == "big_drop_300":
            return S["r300"] <= -thr[("r300", level)]
    raise KeyError(name)


def events(sig: np.ndarray, refractory: int = 300) -> np.ndarray:
    """Indices where a signal fires, keeping one event per ``refractory`` seconds (independent events)."""
    idx = np.flatnonzero(sig)
    if len(idx) == 0:
        return idx
    keep = [idx[0]]
    for i in idx[1:]:
        if i - keep[-1] >= refractory:
            keep.append(i)
    return np.array(keep, dtype=np.int64)


def resting_bid_fills(s: dict, S: dict, m: float, ref_lag: int = 30, refractory: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Maker alternative: a bid kept ``m`` times the usual 5-minute move below the price of ``ref_lag`` seconds ago.

    The bid in the book during second t was computed at t-1 from data up to t-1-ref_lag, so no latency applies to
    the fill. Returns (fill indices, fill prices); a fill needs the second's low strictly below the bid.
    """
    c, low = s["close"], s["low"]
    n = len(c)
    s300 = S["s300"].astype(np.float64)
    bid = np.full(n, np.nan)
    bid[ref_lag + 1:] = c[: n - ref_lag - 1] * (1.0 - m * s300[1 + ref_lag:] / 100.0)
    hit = np.isfinite(bid) & (low < bid)
    idx = events(hit, refractory)
    return idx, bid[idx]


def armed_round_bid_fills(s: dict, S: dict, level: int, arm_latency: int = 9, valid: int = 180, premium: float = 0.0002) -> tuple[np.ndarray, np.ndarray]:
    """Hybrid: a huge 2-minute drop arms a limit bid just above the next round level below.

    The order needs the worst-case latency to reach the book (``arm_latency`` seconds), then rests for ``valid``
    seconds; it fills at its own price when a second trades strictly below it. Latency therefore applies to
    placing the bid, not to the fill.
    """
    c, low = s["close"], s["low"]
    n = len(c)
    with np.errstate(invalid="ignore"):
        ev = events(S["r120"] <= -S["thr"][("r120", level)], refractory=60)
    out_i, out_p = [], []
    last_fill = -10**9
    for i in ev:
        step = float(round_step(np.array([c[i]]))[0])
        level = np.floor(c[i] / step) * step
        if c[i] / level - 1.0 < 0.0005:              # already sitting on the level: use the next one down
            level -= step
        bid = level * (1.0 + premium)
        a, b = i + arm_latency, min(n, i + arm_latency + valid)
        if a >= n or low[a - 1] < bid:               # the price was already through the level when the order arrived
            continue
        hit = np.flatnonzero(low[a:b] < bid)
        if len(hit) and a + hit[0] - last_fill >= 300:
            last_fill = a + int(hit[0])
            out_i.append(last_fill); out_p.append(bid)
    return np.array(out_i, dtype=np.int64), np.array(out_p, dtype=float)
