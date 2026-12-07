"""What does the price do after a sharp fall stops? Public Binance 1-minute klines.

The live rule defers a by=AI stop-loss while the 5-minute speed is at or under -(margin / 5) percent per minute and
lets it through at the first reading above that line. This measures the forward return from that release minute
(the gain from delaying the sale), from minutes inside the fall, and from later minutes with no new sharp reading.
Speed uses the system's quadratic fit over a 5-minute window (six closes), as in the earlier kinematics research.

Usage: python post_flush.py SYMBOL [first_day YYYY-MM-DD] [margin_pct]
"""
import os, sys, datetime as dt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "v_patterns", "data")  # klines downloaded by v_patterns/fetch_1m.py
FWD = (5, 15, 30, 60, 240, 1440)


def quad_vel(W):
    n = W.shape[1]; nf = float(n); u = np.arange(n) - 0.5 * (nf - 1.0); v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1; d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    dp = W - W[:, :1]; sc = 100.0 / W[:, 0]
    c1 = sc * (dp @ u) / d1; c2 = sc * (dp @ (u * u - v1)) / d2
    return c1 + c2 * (nf - 1.0)


def boot(x, days, reps=400, seed=7):
    ud, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(ud)); c = np.bincount(inv, minlength=len(ud)).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(ud), size=(reps, len(ud)))
    m = s[pick].sum(1) / c[pick].sum(1)
    return x.mean(), np.percentile(m, 5), np.percentile(m, 95)


def main(sym, first_day, margin):
    k = np.load(f"{DATA}/{sym}_1m.npz")["k"]
    t = (k[:, 0] // 60000).astype(np.int64); c = k[:, 4]; N = len(c)
    start = int(dt.datetime.strptime(first_day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() // 60)
    v = np.full(N, np.nan); v[5:] = quad_vel(swv(c, 6))
    thr = margin / 5.0
    sharp = v <= -thr
    f = {}
    for h in FWD:
        x = np.full(N, np.nan); x[:N - h] = (c[h:] / c[:N - h] - 1.0) * 100.0; f[h] = x
    # minutes since the last sharp reading (0 inside the fall)
    last = np.where(sharp, np.arange(N), -1); last = np.maximum.accumulate(last)
    since = np.where(last >= 0, np.arange(N) - last, 10**9)
    # depth of the fall: price against the highest close of the previous 4 hours
    hi = np.full(N, np.nan); hi[239:] = swv(c, 240).max(axis=1)
    depth = (c / hi - 1.0) * 100.0
    r7 = np.full(N, np.nan); r7[10080:] = (c[10080:] / c[:-10080] - 1.0) * 100.0
    ok = (t >= start) & np.isfinite(v) & np.isfinite(f[1440]) & np.isfinite(hi)
    day = t // 1440
    print(f"\n=== {sym} from {first_day}, sharp = speed <= -{thr:.3f}%/min; minutes {ok.sum()}, sharp share {100*sharp[ok].mean():.2f}%, "
          f"releases per day {((since == 1) & ok).sum() / max(len(np.unique(day[ok])), 1):.1f}")
    groups = [
        ("all minutes", ok),
        ("inside the fall (sharp)", ok & sharp),
        ("release minute (first not sharp)", ok & (since == 1)),
        ("release, fall >= 2% off the 4h high", ok & (since == 1) & (depth <= -2.0)),
        ("release, fall >= 4% off the 4h high", ok & (since == 1) & (depth <= -4.0)),
        ("release, 7d <= -10%", ok & (since == 1) & (r7 <= -10.0)),
        ("release, fall >= 2% and 7d <= -10%", ok & (since == 1) & (depth <= -2.0) & (r7 <= -10.0)),
        ("3 min after the last sharp reading", ok & (since == 3)),
        ("5 min after", ok & (since == 5)),
        ("10 min after", ok & (since == 10)),
        ("15 min after", ok & (since == 15)),
        ("20 min after", ok & (since == 20)),
        ("30 min after", ok & (since == 30)),
        ("60 min after", ok & (since == 60)),
    ]
    for lab, m in groups:
        if m.sum() < 100:
            print(f"{lab:38s} n={m.sum()}"); continue
        txt = f"{lab:38s} n={m.sum():8d}"
        for h in FWD:
            mean, a, b = boot(f[h][m], day[m])
            txt += f" | +{h}m {mean:+.3f} [{a:+.3f},{b:+.3f}] up{100*np.mean(f[h][m] > 0):3.0f}%"
        print(txt)
    yrs = (day * 86400).astype(np.int64).astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
    for y in np.unique(yrs[ok]):
        m = ok & (since == 1) & (depth <= -2.0) & (yrs == y)
        if m.sum() < 100:
            continue
        print(f"   year {y} release, fall >= 2%: n={m.sum():6d} " + " ".join(f"+{h}m {f[h][m].mean():+.3f}" for h in FWD))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "2021-01-01", float(sys.argv[3]) if len(sys.argv) > 3 else 1.15)
