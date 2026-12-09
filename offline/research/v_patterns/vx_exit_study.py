"""Exit study for the VExecutor deep bid on 1-minute history.

Fills of the rule as built: first trigger of a fall episode (a new episode needs 24h without any trigger),
bid 0.75 x the fall under the trigger close, valid 4 windows. Each fill is sold once the price has recovered
a share of the way from the fill back to the price the fall started from (the reference of the triggered
window; share 1.0 is that price, the exit VExecutor places), or at the close of the minute its time limit
ends on.

Per cell: sum of the per-fill results in percentage points / fills closed at the limit, of which at a loss /
worst fill / "rnd", the same exit for a buyer at random minutes of the same turbulent days (within 3 days of a
fall trigger), scaled to the number of fills. Costs: 0.20% per round trip.

Usage: python vx_exit_study.py SYMBOL:ANCHOR_PCT ...     (BTCUSDT:3.0 ETHUSDT:4.0 SOLUSDT:4.5 BTCUSDC:3.0)
"""
import sys

import numpy as np
import pandas as pd

from build_vdb import load

COST = 0.20
DAY = 1440
ANCHOR_MIN = 60
WINDOWS = (60, 240)
DEPTH = 0.75
VALID = 4
SHARES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
LIMITS = (1, 3, 7, 30)
BY_YEAR = ((1.0, 3), (1.0, 30), (0.25, 3))


def fills_as_built(d, anchor):
    """Episodes and fills of the deep bid: [(trigger minute, fill minute, fill price, percent back to the pre-fall price)]."""
    c, l = d["c"], d["l"]
    n = len(c)
    trig = np.zeros(n, bool)
    win = np.zeros(n, int)
    fall = np.zeros(n)
    for w in WINDOWS:  # Widest last, so it overrides: the live detector prefers the widest triggered window.
        f = np.zeros(n)
        f[w:] = (1 - c[w:] / c[:-w]) * 100
        m = f >= anchor * np.sqrt(w / ANCHOR_MIN)
        trig |= m
        win[m] = w
        fall[m] = f[m]
    episodes, fills = [], []
    prev = -10**9
    for i in np.flatnonzero(trig):
        new = i - prev > DAY
        prev = i
        if not new or i + VALID * max(WINDOWS) + 31 * DAY >= n:
            continue
        j = int(i)
        episodes.append(j)
        level = c[j] * (1 - DEPTH * fall[j] / 100)
        hit = np.flatnonzero(l[j + 1:j + 1 + VALID * int(win[j])] < level)
        if len(hit):
            fills.append((j, j + 1 + int(hit[0]), level, (c[j - int(win[j])] / level - 1) * 100))
    return episodes, fills


def exit_result(c, h, m, level, target_pct, limit_min):
    up = np.flatnonzero(h[m + 1:m + 1 + limit_min] >= level * (1 + target_pct / 100))
    if len(up):
        return target_pct - COST, True
    return (c[m + limit_min] / level - 1) * 100 - COST, False


def study(sym, anchor):
    d = load(sym)
    c, h = d["c"], d["h"]
    n = len(c)
    years = n / (365.25 * DAY)
    year_of = pd.to_datetime(d["t"], unit="ms").year.to_numpy()
    episodes, fills = fills_as_built(d, anchor)
    back = np.array([f[3] for f in fills])
    print(f"\n==== {sym}  trigger {anchor:g}% per 60 min, {years:.1f} years, {len(episodes)} episodes, {len(fills)} fills; "
          f"from the fill back to the pre-fall price: median {np.median(back):.1f}% p10 {np.percentile(back, 10):.1f}% "
          f"p90 {np.percentile(back, 90):.1f}%")
    turbulent = np.zeros(n, bool)
    for j in episodes:
        turbulent[max(0, j - 3 * DAY):min(n - 31 * DAY, j + 3 * DAY)] = True
    sample = np.flatnonzero(turbulent)
    sample = sample[::max(1, len(sample) // 4000)]
    print("  share \\ limit " + "".join(f"{str(x) + ' d':>34s}" for x in LIMITS))
    for share in SHARES:
        cells = []
        for limit in LIMITS:
            results = [exit_result(c, h, m, level, share * dist, limit * DAY) for _, m, level, dist in fills]
            timed = [r for r, sold in results if not sold]
            target = share * float(np.median(back))
            rnd = np.mean([exit_result(c, h, int(i), c[int(i)], target, limit * DAY)[0] for i in sample]) * len(fills)
            cells.append(f"{sum(r for r, _ in results):+5.0f} /{len(timed):2d},{sum(1 for r in timed if r < 0):2d} "
                         f"/{min(r for r, _ in results):+4.0f} rnd {rnd:+4.0f}")
        print(f"  {share:4.2f}          " + "".join(f"{x:>34s}" for x in cells))
    for share, limit in BY_YEAR:
        acc = {}
        for j, m, level, dist in fills:
            acc.setdefault(int(year_of[j]), []).append(exit_result(c, h, m, level, share * dist, limit * DAY)[0])
        print(f"  by year, share {share:g}, limit {limit} d: " + " ".join(f"{y % 100:02d}:{len(v):2d}/{sum(v):+4.0f}" for y, v in sorted(acc.items())))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        symbol, _, anchor_pct = arg.partition(":")
        study(symbol, float(anchor_pct))
