"""Detection quality, independent of any trading rule.

1. After each detector signal: how much further the price fell, how long until that low, and the raw price
   change at fixed delays (no fees, measured from the signal close).
2. True V bottoms, defined after the fact (a 10-minute low reached by a drop of at least D and followed within
   60 seconds by a rebound of at least D, D = ``v_mult`` times the usual 5-minute move): how many of them each
   detector flagged within [-60 s, +10 s] of the bottom, how early, and at what premium over the bottom price;
   and what share of each detector's signals belonged to a true V at all.

Usage: python eventstudy.py DATA_FILE [v_mult]
"""
import datetime as dt
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

import vdetect
import vsensors
from vbacktest import SEG, TAIL, WARM

path = sys.argv[1]
v_mult = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
series = vsensors.load_series(path)
n = series["n"]
DELAYS = (5, 10, 20, 30, 60, 120, 300)
acc = {}          # (name, k) -> lists
vb_total = 0
vb_list = []   # (local time, drop %, rebound %) of each true V bottom
for a in range(WARM, n - TAIL, SEG):
    b = min(a + SEG, n - TAIL)
    lo, hi = a - WARM, min(n, b + TAIL)
    w = vsensors.cut(series, lo, hi)
    S = vsensors.build_sensors(w)
    close, high, low = w["close"], w["high"], w["low"]
    m = len(close)
    # ---- true V bottoms (ex post)
    d = v_mult * S["s300"].astype(np.float64) / 100.0
    win = 300
    is_min = np.zeros(m, dtype=bool)
    lows = swv(low, 2 * win + 1)
    is_min[win:m - win] = low[win:m - win] <= lows.min(axis=1)
    prior_high = np.full(m, np.nan); prior_high[win:] = swv(high, win).max(axis=1)[: m - win]
    next_high = np.full(m, np.nan); next_high[: m - 60] = swv(high, 60).max(axis=1)[1: m - 59]
    vbot = is_min & np.isfinite(d) & (low / prior_high - 1.0 <= -d) & (next_high / low - 1.0 >= d)
    vb_idx = vdetect.events(vbot, refractory=300)
    vb_idx = vb_idx[(vb_idx + lo >= a) & (vb_idx + lo < b)]
    vb_total += len(vb_idx)
    for j in vb_idx:
        when = dt.datetime.fromtimestamp(series["t0"] / 1000 + lo + int(j)).strftime("%m-%d %H:%M:%S")
        vb_list.append((when, (low[j] / prior_high[j] - 1.0) * 100.0, (next_high[j] / low[j] - 1.0) * 100.0))
    for name, (_d, grid) in vdetect.GRID.items():
        for k in grid:
            sig = vdetect.detect(name, k, w, S)
            ev = vdetect.events(sig, refractory=60)
            ev = ev[(ev + lo >= a) & (ev + lo < b) & (ev + 310 < m)]
            r = acc.setdefault((name, k), {"n": 0, "further": [], "t_low": [], "chg": [], "hit": 0, "lead": [], "prem": [], "in_v": 0})
            r["n"] += len(ev)
            for i in ev:
                seg = low[i + 1:i + 301]
                j = int(np.argmin(seg))
                r["further"].append((seg[j] / close[i] - 1.0) * 100.0); r["t_low"].append(j + 1)
                r["chg"].append([(close[i + dl] / close[i] - 1.0) * 100.0 for dl in DELAYS])
            # match signals to true V bottoms
            sig_idx = np.flatnonzero(sig)
            for vb in vb_idx:
                near = sig_idx[(sig_idx >= vb - 60) & (sig_idx <= vb + 10)]
                if len(near):
                    r["hit"] += 1
                    first = near[0]
                    r["lead"].append(vb - first); r["prem"].append((close[first] / low[vb] - 1.0) * 100.0)
            if len(ev) and len(vb_idx):
                dist = np.abs(ev[:, None] - vb_idx[None, :]).min(axis=1)
                r["in_v"] += int(np.sum(dist <= 60))
    del S, w
print(f"{path.split('/')[-1]}: {n / 86400:.1f} days; true V bottoms (drop and 60 s rebound of at least {v_mult:g}x the usual 5-minute move): {vb_total}")
print(f"  on {len({w[:5] for w, _a, _b in vb_list})} distinct days: " + "; ".join(f"{w} ({a:+.2f}% in 5 min, {b:+.2f}% in the next 60 s)" for w, a, b in vb_list))
print("\nAfter each signal (one per minute at most): further fall to the 5-minute low, time to it, raw change from the signal close")
print(f"  {'detector':16} {'k':>4} {'n':>5} | further fall mean / median | median s to low | " + " ".join(f"+{dl}s" for dl in DELAYS))
for (name, k), r in acc.items():
    if r["n"] < 3:
        continue
    chg = np.array(r["chg"]).mean(axis=0)
    print(f"  {name:16} {vsensors.LEVEL_LABELS[k]:>9} {r['n']:5d} | {np.mean(r['further']):+6.2f}% / {np.median(r['further']):+6.2f}% | {np.median(r['t_low']):6.0f} | " + " ".join(f"{x:+.2f}" for x in chg))
print("\nTrue V bottoms: share flagged within [-60 s, +10 s], how early the first flag came, price premium over the bottom at that flag; share of the detector's signals that sat within 60 s of a true V")
print(f"  {'detector':16} {'k':>4} | flagged | median lead s | median premium | signals inside a true V")
for (name, k), r in acc.items():
    if r["n"] < 3:
        continue
    lead = np.median(r["lead"]) if r["lead"] else float("nan")
    prem = np.median(r["prem"]) if r["prem"] else float("nan")
    print(f"  {name:16} {vsensors.LEVEL_LABELS[k]:>9} | {100.0 * r['hit'] / max(vb_total, 1):5.1f}% | {lead:8.0f} | {prem:+8.2f}% | {100.0 * r['in_v'] / r['n']:5.1f}% of {r['n']}")
