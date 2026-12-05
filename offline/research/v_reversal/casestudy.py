"""Case study: what each detector signals around a given flush and what a 2-9 s market order would have got.

Usage: python casestudy.py DATA_FILE "2026-12-05 00:40" "2026-12-05 01:20" [k-index]
Times are local (EET). k-index picks the threshold from each detector's grid (0 = least strict).
"""
import datetime as dt
import sys

import numpy as np

import vdetect
import vsensors
from vbacktest import FEE

path, t_from, t_to = sys.argv[1], sys.argv[2], sys.argv[3]
k_index = int(sys.argv[4]) if len(sys.argv) > 4 else 0
series = vsensors.load_series(path)
to_idx = lambda txt: int((dt.datetime.strptime(txt, "%Y-%m-%d %H:%M").timestamp() * 1000 - series["t0"]) // 1000)
a, b = to_idx(t_from), to_idx(t_to)
lo, hi = max(0, a - 90000), min(series["n"], b + 3700)
w = vsensors.cut(series, lo, hi)
S = vsensors.build_sensors(w)
clock = lambda i: dt.datetime.fromtimestamp((series["t0"] + (lo + i) * 1000) / 1000).strftime("%H:%M:%S")
close, high, low = w["close"], w["high"], w["low"]
i0, i1 = a - lo, b - lo
bottom = i0 + int(np.argmin(low[i0:i1]))
print(f"{path.split('/')[-1]}: window {t_from} -> {t_to}; low {low[bottom]:.6g} at {clock(bottom)}; close at window end {close[i1]:.6g}")
net = lambda px_out, px_in: ((px_out * (1 - FEE)) / (px_in * (1 + FEE)) - 1) * 100
for name, (desc, grid) in vdetect.GRID.items():
    k = grid[min(k_index, len(grid) - 1)]
    ev = vdetect.events(vdetect.detect(name, k, w, S), refractory=60)
    ev = ev[(ev >= i0) & (ev < i1)]
    print(f"\n{name} ({vsensors.LEVEL_LABELS[k]}): {desc} -- {len(ev)} signals")
    for i in ev:
        f2, f9 = i + 2, i + 9
        p2, p9 = high[f2], high[f9]
        mae = (low[f9:f9 + 600].min() / p9 - 1) * 100
        outs = " ".join(f"{h}s {net(low[f9 + h + 5], p9):+5.2f}%" for h in (30, 120, 300, 900))
        print(f"   {clock(i)} signal at {close[i]:9.6g} ({(close[i] / low[bottom] - 1) * 100:+5.2f}% vs the low, {i - bottom:+5d}s) | fill +2s {p2:9.6g} +9s {p9:9.6g} | "
              f"worst within 10 min of the +9s fill {mae:+5.2f}% | net after fees from the +9s fill: {outs}")
for m in (4.0, 6.0, 8.0, 12.0):
    idx, px = vdetect.resting_bid_fills(w, S, m, refractory=60)
    keep = (idx >= i0) & (idx < i1)
    print(f"\nresting bid, {m:g}x the usual 5-minute move below the 30s-old price: {int(keep.sum())} fills")
    for i, p in zip(idx[keep], px[keep]):
        mae = (low[i:i + 600].min() / p - 1) * 100
        outs = " ".join(f"{h}s {net(low[i + h + 5], p):+5.2f}%" for h in (30, 120, 300, 900))
        print(f"   {clock(i)} filled at {p:9.6g} ({(p / low[bottom] - 1) * 100:+5.2f}% vs the low, {i - bottom:+5d}s) | worst within 10 min {mae:+5.2f}% | net after fees: {outs}")
for lvl in (0, 2):
    idx, px = vdetect.armed_round_bid_fills(w, S, lvl)
    keep = (idx >= i0) & (idx < i1)
    print(f"\narmed bid at the next round level, armed by a 2-minute drop in the {vsensors.LEVEL_LABELS[lvl]}: {int(keep.sum())} fills")
    for i, p in zip(idx[keep], px[keep]):
        mae = (low[i:i + 600].min() / p - 1) * 100
        outs = " ".join(f"{h}s {net(low[i + h + 5], p):+5.2f}%" for h in (30, 120, 300, 900))
        print(f"   {clock(i)} filled at {p:9.6g} ({(p / low[bottom] - 1) * 100:+5.2f}% vs the low, {i - bottom:+5d}s) | worst within 10 min {mae:+5.2f}% | net after fees: {outs}")
