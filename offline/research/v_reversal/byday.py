"""Out-of-sample trades by day and inside a chosen episode: where the losses come from (2-9 s latency).

Usage: python byday.py DATA_FILE RESULTS_TRADES_NPZ "2026-12-05 00:30" [split]
"""
import datetime as dt
import sys

import numpy as np

data, trades, episode = sys.argv[1], sys.argv[2], sys.argv[3]
split_frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
z = np.load(trades, allow_pickle=True)
d = np.load(data)
t0, n = int(d["t0"]), len(d["close"])
split = int(n * split_frac)
day = lambda i: dt.datetime.fromtimestamp(t0 / 1000 + int(i)).strftime("%m-%d")
EXITS = ["30s", "2m", "5m", "15m", "60m", "tp.5/sl.5", "tp1/sl.5", "tp1/sl1", "tp2/sl1", "kin"]
ep_lo = int((dt.datetime.strptime(episode, "%Y-%m-%d %H:%M").timestamp() * 1000 - t0) // 1000)
row = lambda net: " ".join(f"{e} {np.nanmean(net[:, j]):+.0f}" for j, e in enumerate(EXITS))
for key in sorted({k.rsplit("|", 1)[0] for k in z.files if "|real|" in k}):
    idx, net = z[key + "|idx"], z[key + "|net"]
    keep = idx >= split
    idx, net = idx[keep], net[keep]
    if len(idx) < 8 or key.startswith("random_entry"):
        continue
    ep = idx >= ep_lo
    days = np.array([day(i) for i in idx])
    print(f"\n{key}: out-of-sample n={len(idx)}; mean net bps: {row(net)}")
    if ep.any():
        print(f"   from {episode} on: n={int(ep.sum())}; mean net bps: {row(net[ep])}")
    if (~ep).any():
        print(f"   before it:         n={int((~ep).sum())}; mean net bps: {row(net[~ep])}")
    print("   per day (n, total bps at the 5-minute hold): " + ", ".join(f"{dd}: {int((days == dd).sum())}, {np.nansum(net[days == dd, 2]):+.0f}" for dd in sorted(set(days))))
