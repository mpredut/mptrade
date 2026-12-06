"""What a series that trails the feed costs the rise entry, on the PROD price archive (about 1-second ticks).

VExecutor reads the 24h price series from a file the producer rewrites every 30 s, so the last sample it
sees is 0-30 s old. This replays the live rule (an evaluation every 30 s, the first trigger of an episode,
an entry owed for 5 minutes) with the last sample `lag` seconds old, in two variants:
- stale: the leg is measured at the stale sample, must still stand at the current price, and the limit is
  the stale sample plus the near-market offset (the code before this study);
- current: the leg is measured, and the limit priced, at the current price (lag 0).
A crossing limit fills at once when it reaches the current price, later when the price comes back to it
within the 5 minutes, and is missed otherwise.

Usage: python stale_series_study.py <ticks.jsonl | ticks.npz> <label> <anchor_pct>
"""
import json
import sys
import time

import numpy as np

STEP, VALID, COOLDOWN, MAX_GAP = 30.0, 300.0, 86400.0, 60.0
OFFSETS = (0.05, 0.10, 0.20)


def load(path):
    if path.endswith(".npz"):
        data = np.load(path)
        t, p = data["t"], data["p"]
    else:
        rows = []
        with open(path) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line)["i"][:2])
                except Exception:
                    pass
        arr = np.array(rows, dtype=float)
        t, p = arr[:, 0], arr[:, 1]
    keep = np.isfinite(p) & (p > 0)
    t, p = t[keep], p[keep]
    order = np.argsort(t, kind="stable")
    t, p = t[order], p[order]
    return (t / 1000.0 if t[0] > 1e12 else t), p


def at(t, p, when):
    i = np.searchsorted(t, when, side="right") - 1
    return None if i < 0 or when - t[i] > MAX_GAP else p[i]


def replay(t, p, anchor, lag):
    windows = ((240.0, anchor * 2.0), (60.0, anchor))
    rows, done, last_trigger, episode = [], set(), None, None
    now, end = t[0] + 4 * 3600.0, t[-1] - VALID
    while now < end:
        seen = at(t, p, now - lag)
        floor = None
        if seen is not None:
            for win, thr in windows:
                ref = at(t, p, now - win * 60.0)
                if ref is not None and (seen / ref - 1.0) * 100.0 >= thr:
                    floor = ref * (1.0 + thr / 100.0)
                    break
        if floor is not None:
            if last_trigger is None or now - last_trigger > COOLDOWN:
                episode = now
            last_trigger = now
            cur = at(t, p, now)
            if episode not in done and now - episode <= VALID and cur is not None and cur >= floor:
                done.add(episode)
                lo, hi = np.searchsorted(t, now, side="right"), np.searchsorted(t, now + VALID, side="right")
                low_after = p[lo:hi].min() if hi > lo else cur
                fills = [
                    "now" if seen * (1.0 + off / 100.0) >= cur else ("later" if low_after <= seen * (1.0 + off / 100.0) else "MISS")
                    for off in OFFSETS
                ]
                rows.append((episode, now - episode, seen, cur, fills))
        now += STEP
    return rows


def main():
    path, label, anchor = sys.argv[1], sys.argv[2], float(sys.argv[3])
    t, p = load(path)
    days = (t[-1] - t[0]) / 86400.0
    print(f"===== {label}: rise >= {anchor:g}%/60m, {days:.0f} days, {len(t)} ticks =====")
    for lag in (0.0, 15.0, 30.0, 60.0):
        rows = replay(t, p, anchor, lag)
        name = "current price (lag 0)" if lag == 0.0 else f"last sample {lag:g}s old"
        print(f"-- {name}: {len(rows)} entries; fill of the limit at offsets {OFFSETS}%")
        for episode, wait, seen, cur, fills in rows:
            stamp = time.strftime("%d %b %H:%M", time.gmtime(episode))
            print(
                f"   {stamp} UTC  entered {wait:3.0f}s after the first trigger  sample {seen:.6g}  current {cur:.6g}"
                f"  gap {(cur / seen - 1.0) * 100.0:+.3f}%  {' / '.join(fills)}"
            )


if __name__ == "__main__":
    main()
