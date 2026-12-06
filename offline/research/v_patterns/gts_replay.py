"""Read-only: would the short-trend gate (GT_S) have deferred the rise entry at the archived rise triggers?

Uses the real trend buffer and noise floor from pricewindow on the PROD dense archive. The live gate reads
the 24h cache, a slightly denser series of the same feed, so this is an approximation of its verdict.

Usage (from the repository root): python -m offline.research.v_patterns.gts_replay <dir with arch_<SYMBOL>.npz>
"""
import sys
import time

import numpy as np
import pricewindow as pw
import cachetrend as ct

from offline.research.v_patterns.stale_series_study import STEP, VALID, at, load, replay

FAST_W = 222.0


def gts_buy_waits(t, p, now, symbol):
    lo, hi = np.searchsorted(t, now - FAST_W, side="left"), np.searchsorted(t, now, side="right")
    if hi - lo < 3:
        return None, None, None
    entries = [[int(round(ts * 1000.0)), float(px)] for ts, px in zip(t[lo:hi], p[lo:hi])]
    buf = pw.IncrementalTrendBuffer()
    buf.sync_entries(entries)
    rate = pw.PriceWindow._sample_rate_from_entries(entries)
    ft, gc, sf, gr, eps = buf.eval_slice(
        0, len(entries) - 1, sample_rate_sec=rate, eps_k=ct.CacheShortTrendManager.EPSILON_K,
        window_seconds=FAST_W, symbol=symbol,
    )
    floor = pw.short_trend_noise_floor({"epsilon": eps, "n_samples": len(entries)}, epsilon_k=pw.UPWARD_EPSILON_K)
    waits = (gc < -floor) if floor > 0.0 else (gc < 0)
    return waits, gc, floor


for sym, anchor in (("ARBUSDC", 6.0), ("HYPEUSDC", 6.0)):
    t, p = load(f"{sys.argv[1]}/arch_{sym}.npz")
    print(f"===== {sym}: GT_S verdict for a BUY at the rise triggers (fast window {FAST_W:g}s) =====")
    for episode, _wait, _seen, cur, _fills in replay(t, p, anchor, 0.0):
        line = []
        first_ok = None
        for k in range(0, int(VALID / STEP) + 1):
            now = episode + k * STEP
            px = at(t, p, now)
            still = False
            for win, thr in ((240.0, anchor * 2.0), (60.0, anchor)):
                ref = at(t, p, now - win * 60.0)
                if px is not None and ref is not None and (px / ref - 1.0) * 100.0 >= thr:
                    still = True
            waits, gc, floor = gts_buy_waits(t, p, now, sym)
            mark = ("." if not still else ("D" if waits else "P"))
            line.append(mark)
            if still and waits is False and first_ok is None:
                first_ok = k * STEP
        w0, gc0, fl0 = gts_buy_waits(t, p, episode, sym)
        stamp = time.strftime("%d %b %H:%M", time.gmtime(episode))
        print(
            f"  {stamp} UTC  at trigger: {'DEFERRED' if w0 else 'pass'} (slope {gc0:+.3e}, floor {fl0:.3e})  "
            f"next 5 min every 30s: {''.join(line)}  first entry possible: "
            f"{'never in 5 min' if first_ok is None else f'+{first_ok:g}s'}"
        )
print("legend: P = rise still triggers and GT_S passes, D = triggers but GT_S defers, . = rise no longer triggers")
