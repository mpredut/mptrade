"""Rise and fall episodes on the owner's own data: the PROD price archive (ticks of the traded pair,
resampled to 1 minute) and Hyperliquid hourly candles. Same trigger as VSignal: a move of at least
`anchor` percent in 60 minutes (2 x anchor in 240), first trigger of an episode (24h without one).
Net of 0.20% per round trip. Samples are small, so every episode is listed.

Usage: python prod_archive_study.py ticks <path.jsonl> <label> <anchor,...>
       python prod_archive_study.py candles <path.csv> <label> <anchor,...>
"""
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

COST = 0.20
DAY = 1440


def load_ticks(path):
    t, p = [], []
    with open(path) as fh:
        for line in fh:
            try:
                item = json.loads(line)["i"]
                t.append(item[0])
                p.append(item[1])
            except Exception:
                pass
    frame = pd.DataFrame({"m": np.array(t, dtype=np.int64) // 60000, "p": np.array(p, dtype=float)})
    frame = frame[frame["p"] > 0].sort_values("m", kind="stable")
    grp = frame.groupby("m")["p"]
    bars = pd.DataFrame({"c": grp.last(), "h": grp.max(), "l": grp.min()})
    bars = bars.reindex(pd.RangeIndex(bars.index[0], bars.index[-1] + 1))
    missing = bars["c"].isna().to_numpy()
    c = bars["c"].ffill().to_numpy()
    h = np.where(missing, c, bars["h"].to_numpy())
    lo = np.where(missing, c, bars["l"].to_numpy())
    return bars.index.to_numpy() * 60, c, h, lo, missing, 1


def load_candles(path):
    frame = pd.read_csv(path)
    return (
        frame["timestamp"].to_numpy() + 3600, frame["close"].to_numpy(), frame["high"].to_numpy(),
        frame["low"].to_numpy(), np.zeros(len(frame), bool), 60,
    )


def episodes(c, missing, anchor, sign, step_min):
    n = len(c)
    out, prev = [], -(10**9)
    cooldown = DAY // step_min
    for w_min in (240, 60):
        pass
    best = {}
    for w_min in (60, 240):
        w = w_min // step_min
        mv = np.zeros(n)
        mv[w:] = sign * (c[w:] / c[:-w] - 1.0) * 100.0
        ok = mv >= anchor * np.sqrt(w_min / 60.0)
        ok[:w] = False
        # A window that starts or ends inside a feed gap would compare a stale price.
        ok &= ~missing
        ok[w:] &= ~missing[:-w]
        for i in np.flatnonzero(ok):
            best[int(i)] = (w_min, float(mv[i]))  # the widest window wins
    for i in sorted(best):
        new = i - prev > cooldown
        prev = i
        if new:
            out.append((i, *best[i]))
    return out


def fwd(c, i, minutes, step_min):
    k = i + minutes // step_min
    return (c[k] / c[i] - 1.0) * 100.0 - COST if k < len(c) else None


def show(label, ts, c, h, lo, missing, step_min, anchors):
    span_days = (ts[-1] - ts[0]) / 86400.0
    hourly = pd.Series(c[:: 60 // step_min])
    sigma = (np.log(hourly).diff().abs().median() * 100.0) if len(hourly) > 48 else float("nan")
    print(f"\n===== {label}: {span_days:.0f} days, step {step_min} min, feed gaps {int(missing.sum())} min, "
          f"median |1h move| {sigma:.2f}% =====")
    for anchor in anchors:
        for sign, name in ((+1, "RISE"), (-1, "FALL")):
            eps = episodes(c, missing, anchor, sign, step_min)
            rows = []
            for i, w_min, mv in eps:
                rows.append((i, w_min, mv, fwd(c, i, 60, step_min), fwd(c, i, 240, step_min), fwd(c, i, DAY, step_min),
                             fwd(c, i, 3 * DAY, step_min)))
            done = [r[5] for r in rows if r[5] is not None]
            stat = (f"24h net mean {np.mean(done):+.2f}% median {np.median(done):+.2f}% up {100 * np.mean(np.array(done) > 0):.0f}% "
                    f"worst {min(done):+.1f}%") if done else "no completed 24h"
            print(f"-- {name} >= {anchor:g}% / 60m: {len(eps)} episodes ({len(eps) / span_days * 365:.0f}/yr); {stat}")
            if name == "RISE" or len(rows) <= 12:
                for i, w_min, mv, f1, f4, f24, f72 in rows:
                    when = dt.datetime.fromtimestamp(int(ts[i])).strftime("%Y-%m-%d %H:%M")
                    fmt = lambda v: "   n/a" if v is None else f"{v:+6.2f}"
                    print(f"     {when}  {mv:5.2f}% in {w_min:3d}m at {c[i]:.6g}  ->  1h {fmt(f1)}  4h {fmt(f4)}  24h {fmt(f24)}  72h {fmt(f72)}")


if __name__ == "__main__":
    kind, path, label, anchors = sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4].split(",")]
    data = load_ticks(path) if kind == "ticks" else load_candles(path)
    show(label, *data[:5], data[5], anchors)
