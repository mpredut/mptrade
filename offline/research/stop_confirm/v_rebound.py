"""Does a strong upward 5-minute speed right after a sharp fall say the price keeps rising?

Tests the proposal to hold a by=AI stop-loss while the speed has turned strongly positive after a sharp fall
("V-rebound in progress"), and the proposal to remember the lowest speed of the last 3-5 minutes.
Forward returns from such minutes on public Binance 1-minute klines; speed from the system's quadratic fit.
Usage: python v_rebound.py SYMBOL [first_day] [margin_pct]
"""
import sys, datetime as dt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from post_flush import quad_vel, boot, DATA

FWD = (5, 15, 60, 240)


def main(sym, first_day, margin):
    k = np.load(f"{DATA}/{sym}_1m.npz")["k"]
    t = (k[:, 0] // 60000).astype(np.int64); c = k[:, 4]; N = len(c)
    start = int(dt.datetime.strptime(first_day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() // 60)
    v = np.full(N, np.nan); v[5:] = quad_vel(swv(c, 6))
    thr = margin / 5.0
    sharp = v <= -thr
    last = np.maximum.accumulate(np.where(sharp, np.arange(N), -1)); since = np.where(last >= 0, np.arange(N) - last, 10**9)
    f = {}
    for h in FWD:
        x = np.full(N, np.nan); x[:N - h] = (c[h:] / c[:N - h] - 1.0) * 100.0; f[h] = x
    day = t // 1440
    ok = (t >= start) & np.isfinite(v) & np.isfinite(f[240])
    print(f"\n=== {sym} from {first_day}, line {thr:.3f}%/min")
    groups = [
        ("all minutes", ok),
        ("1-5 min after a sharp fall, any speed", ok & (since >= 1) & (since <= 5)),
        ("1-5 min after, speed >= +line (V-rebound)", ok & (since >= 1) & (since <= 5) & (v >= thr)),
        ("1-5 min after, speed between the lines", ok & (since >= 1) & (since <= 5) & (v > -thr) & (v < thr)),
        ("speed >= +line, no sharp fall in the last 30m", ok & (since > 30) & (v >= thr)),
    ]
    for lab, m in groups:
        if m.sum() < 100:
            print(f"{lab:48s} n={m.sum()}"); continue
        txt = f"{lab:48s} n={m.sum():8d}"
        for h in FWD:
            mean, a, b = boot(f[h][m], day[m])
            txt += f" | +{h}m {mean:+.3f} [{a:+.3f},{b:+.3f}] up{100*np.mean(f[h][m] > 0):3.0f}%"
        print(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "2021-01-01", float(sys.argv[3]) if len(sys.argv) > 3 else 1.15)
