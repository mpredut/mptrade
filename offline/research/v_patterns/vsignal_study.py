"""Event study for the Vsignal candidates on 1-minute history.

A. RISE: the mirror of the FallBuyer trigger (rise >= anchor in 60 min, sqrt-time scaled for 240 min),
   first trigger of an episode (a new episode needs 24h without any trigger).
   - buy at market (next minute close): forward log return against a same-year, same-volatility baseline;
   - buy the pullback: resting bid depth x rise under the trigger close, valid 4 windows, held 24h;
   - sell the spike: resting ask depth x rise above the trigger close, valid 4 windows, against holding 24h.
B. V: a FallBuyer fall episode whose price then recovers a share R of the fall (pre-fall price to running low),
   bought at market at the confirmation minute; compared with the market buy at the fall trigger itself and
   with the deep bid the module places today.
Costs: 0.20% per round trip. Returns in percent; "exc" is the mean excess over the matched baseline.
"""
import sys

import numpy as np
import pandas as pd

from build_vdb import load

COST = 0.20
DAY = 1440
ANCHOR_MIN = 60
WINDOWS = (60, 240)
HORIZONS = ((60, "1h"), (240, "4h"), (DAY, "24h"), (3 * DAY, "72h"))
ANCHORS = {
    "BTCUSDT": (2.0, 3.0, 4.0),
    "ETHUSDT": (3.0, 4.0, 5.0),
    "SOLUSDT": (3.5, 4.5, 6.0),
    "ARBUSDT": (4.0, 6.0, 8.0),
    "TAOUSDT": (4.0, 6.0, 8.0),
}


def prep(sym):
    d = load(sym)
    c = d["c"]
    n = len(c)
    lc = np.log(c)
    d["lc"] = lc
    d["yr"] = pd.to_datetime(d["t"], unit="ms").year.to_numpy()
    r1 = np.diff(lc, prepend=lc[0])
    vol = pd.Series(r1).rolling(DAY, min_periods=DAY // 2).std().to_numpy()
    d["vol"] = vol
    # Volatility tercile inside each calendar year: the matched baseline cell is (year, tercile).
    cell = np.full(n, -1, dtype=np.int64)
    for y in np.unique(d["yr"]):
        m = (d["yr"] == y) & np.isfinite(vol)
        if m.sum() < 3 * DAY:
            continue
        q1, q2 = np.quantile(vol[m], (1 / 3, 2 / 3))
        cell[m] = (y - 2000) * 3 + (vol[m] > q1).astype(np.int64) + (vol[m] > q2).astype(np.int64)
    d["cell"] = cell
    d["base"] = {}
    for h, _ in HORIZONS:
        fwd = np.full(n, np.nan)
        fwd[: n - h] = (lc[h:] - lc[: n - h]) * 100.0
        ok = (cell >= 0) & np.isfinite(fwd)
        s = pd.Series(fwd[ok]).groupby(cell[ok]).mean()
        d["base"][h] = (fwd, s.to_dict())
    d["move"] = {}
    for w in WINDOWS:
        mv = np.zeros(n)
        mv[w:] = (c[w:] / c[:-w] - 1.0) * 100.0
        d["move"][w] = mv
    return d


def episodes(d, anchor, sign):
    """First trigger of each episode. Returns [(index, window, move_pct)] with the widest triggered window."""
    n = len(d["c"])
    trig = np.zeros(n, bool)
    win = np.zeros(n, int)
    mv = np.zeros(n)
    for w in sorted(WINDOWS):  # the widest window wins, as in the module
        x = sign * d["move"][w]
        m = x >= anchor * np.sqrt(w / ANCHOR_MIN)
        trig |= m
        win[m] = w
        mv[m] = x[m]
    out = []
    prev = -(10**9)
    for i in np.flatnonzero(trig):
        new = i - prev > DAY
        prev = i
        if new and i + 4 * 240 + 3 * DAY + 2 < n and i > 240:
            out.append((int(i), int(win[i]), float(mv[i])))
    return out


def fwd_stats(d, idxs, label):
    """Market buy at the close of the minute after each index: forward log return, matched baseline, excess."""
    idxs = np.asarray(idxs, dtype=np.int64) + 1
    parts = []
    for h, name in HORIZONS:
        fwd, base = d["base"][h]
        f = fwd[idxs]
        b = np.array([base.get(int(k), np.nan) for k in d["cell"][idxs]])
        ok = np.isfinite(f) & np.isfinite(b)
        f, b = f[ok], b[ok]
        if len(f) < 5:
            parts.append(f"{name}: n {len(f)}")
            continue
        exc = f - b
        t = exc.mean() / (exc.std(ddof=1) / np.sqrt(len(exc)))
        parts.append(
            f"{name}: net {f.mean() - COST:+5.2f} exc {exc.mean():+5.2f} t {t:+4.1f} up {100 * np.mean(f > COST):3.0f}%"
        )
    print(f"   {label:<28s} n {len(idxs):3d} | " + " | ".join(parts))


def by_year(d, idxs, h=DAY):
    idxs = np.asarray(idxs, dtype=np.int64) + 1
    fwd, base = d["base"][h]
    rows = {}
    for i in idxs:
        f, b = fwd[i], base.get(int(d["cell"][i]), np.nan)
        if np.isfinite(f) and np.isfinite(b):
            rows.setdefault(int(d["yr"][i]), []).append(f - b)
    return " ".join(f"{y}:{len(v)}/{np.mean(v):+.1f}" for y, v in sorted(rows.items()))


def line(rs):
    rs = np.array(rs)
    if len(rs) < 5:
        return f"n {len(rs):3d}"
    return (
        f"n {len(rs):3d} mean {rs.mean():+5.2f} med {np.median(rs):+5.2f} up {100 * np.mean(rs > 0):3.0f}% "
        f"p5 {np.percentile(rs, 5):+5.1f} worst {rs.min():+6.1f}"
    )


def rise_orders(d, eps, depth):
    """Resting bid under (pullback buy) and resting ask above (spike sell) the trigger close, valid 4 windows."""
    c, lo, hi = d["c"], d["l"], d["h"]
    buy, sell = [], []
    for j, w, mv in eps:
        v = 4 * w
        bid = c[j] * (1 - depth * mv / 100)
        hit = np.flatnonzero(lo[j + 1 : j + 1 + v] < bid)
        if len(hit):
            m = j + 1 + int(hit[0])
            buy.append((c[m + DAY] / bid - 1) * 100 - COST)
        ask = c[j] * (1 + depth * mv / 100)
        hit = np.flatnonzero(hi[j + 1 : j + 1 + v] > ask)
        if len(hit):
            m = j + 1 + int(hit[0])
            sell.append((ask / c[m + DAY] - 1) * 100 - COST)  # > 0: selling there beat holding 24h
    return buy, sell


def v_confirmations(d, eps, share, max_min):
    """For each fall episode: the first minute at which the close has recovered `share` of the fall."""
    c, lo = d["c"], d["l"]
    out, above = [], []
    for j, w, _mv in eps:
        p0 = c[j - w]
        seg_lo = np.minimum.accumulate(lo[j : j + max_min + 1])
        seg_c = c[j : j + max_min + 1]
        span = p0 - seg_lo
        ok = (span > 0) & (seg_c - seg_lo >= share * span)
        ok[0] = False
        hit = np.flatnonzero(ok)
        if len(hit):
            k = int(hit[0])
            out.append(j + k)
            above.append((seg_c[k] / seg_lo[k] - 1) * 100)
    return out, above


def deep_bid(d, eps, depth=0.75):
    c, lo = d["c"], d["l"]
    rs = []
    for j, w, mv in eps:
        level = c[j] * (1 - depth * mv / 100)
        hit = np.flatnonzero(lo[j + 1 : j + 1 + 4 * w] < level)
        if len(hit):
            m = j + 1 + int(hit[0])
            rs.append((c[m + DAY] / level - 1) * 100 - COST)
    return rs


for sym in sys.argv[1:]:
    d = prep(sym)
    years = (d["t"][-1] - d["t"][0]) / (365.25 * 86400e3)
    print(f"\n===== {sym}: {years:.1f} years of 1-minute data =====")
    for anchor in ANCHORS[sym]:
        up = episodes(d, anchor, +1)
        dn = episodes(d, anchor, -1)
        print(f"-- anchor {anchor:g}% / 60m: RISE episodes {len(up)} ({len(up) / years:.1f}/yr), FALL episodes {len(dn)} ({len(dn) / years:.1f}/yr)")
        fwd_stats(d, [j for j, _, _ in up], "A  buy the rise at market")
        print(f"      24h excess by year (n/mean): {by_year(d, [j for j, _, _ in up])}")
        for depth in (0.25, 0.5, 0.75):
            buy, sell = rise_orders(d, up, depth)
            print(f"   A  pullback bid {depth:.2f}x under : {line(buy)}")
            print(f"   A  spike ask    {depth:.2f}x above : {line(sell)}   (>0 = selling beat holding 24h)")
        fwd_stats(d, [j for j, _, _ in dn], "B0 buy the fall at market")
        print(f"   B0 deep bid 0.75x (today)   : {line(deep_bid(d, dn))}")
        for share in (0.5, 1.0):
            for max_min, lab in ((240, "4h"), (DAY, "24h")):
                idx, above = v_confirmations(d, dn, share, max_min)
                tag = f"B  V recovered {share:.0%} in {lab}"
                if len(idx) >= 5:
                    fwd_stats(d, idx, tag)
                    print(
                        f"      share of fall episodes {len(idx) / max(1, len(dn)):.0%}, bought {np.median(above):.1f}% above the low (median); "
                        f"24h excess by year: {by_year(d, idx)}"
                    )
                else:
                    print(f"   {tag:<28s} n {len(idx)}")
