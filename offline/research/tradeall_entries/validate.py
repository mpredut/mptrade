"""Compare the replayed attempts (USDC pairs, public 1s klines) with tradeall's real attempts on PROD.

Real attempts: rows of logger/order_outcomes_<date>.log whose motivation is a tradeall signal. A real attempt is
matched when the replay has an attempt of the same side within TOL seconds, and the other way round.
Usage: python validate.py order_outcomes_2026-12-11.log ...
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

from telib import OUT

TOL = 60
SIGNALS = ("small_window_surge_up", "small_window_plunge_down", "accel_surge_up", "accel_plunge_down",
           "trend_confirmed_up", "trend_confirmed_down", "consistent_or_old_up", "consistent_or_old_down",
           "kalman_primary_up", "kalman_primary_down", "slope<=-5.1_and_old_down", "slope>=5.1_and_old_up")
rows = []
for path in sys.argv[1:]:
    with open(path, errors="replace") as fh:
        for line in fh:
            p = line.rstrip("\n").split("|")
            if len(p) > 8 and p[8] in SIGNALS:
                rows.append((float(p[0]), p[1], p[2], p[8], p[5], p[6].split("(")[0]))
live = pd.DataFrame(rows, columns=["ts", "symbol", "side", "reason", "outcome", "refusal"])
t0, t1 = live.ts.min(), live.ts.max()
for sym in ("BTCUSDC", "TAOUSDC", "ARBUSDC"):
    rep = pd.read_csv(os.path.join(OUT, f"{sym}_val_events.csv"))
    rep = rep[(rep.ts >= t0) & (rep.ts <= t1)]
    lv = live[live.symbol == sym]
    print(f"== {sym}: live attempts {len(lv)}, replay attempts {len(rep)}")
    for side in ("BUY", "SELL"):
        a = np.sort(lv[lv.side == side].ts.to_numpy())
        b = np.sort(rep[rep.side == side].ts.to_numpy())
        def near(x, y):
            if not len(y):
                return np.zeros(len(x), bool)
            i = np.searchsorted(y, x)
            lo = np.abs(x - y[np.clip(i - 1, 0, len(y) - 1)])
            hi = np.abs(x - y[np.clip(i, 0, len(y) - 1)])
            return np.minimum(lo, hi) <= TOL
        m_live, m_rep = near(a, b), near(b, a)
        print(f"   {side}: live {len(a)} matched {m_live.sum()} ({100 * m_live.mean() if len(a) else 0:.0f}%) | "
              f"replay {len(b)} matched {m_rep.sum()} ({100 * m_rep.mean() if len(b) else 0:.0f}%)")
    print("   live reasons  ", dict(Counter(lv.side + " " + lv.reason)))
    print("   replay reasons", dict(Counter(rep.side + " " + rep.reason)))
    print("   live outcomes ", dict(Counter(lv.side + " " + lv.outcome + " " + lv.refusal)))
