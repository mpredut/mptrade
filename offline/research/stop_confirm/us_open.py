"""Is a sharp fall at the US cash open different? Forward returns from the release minute (first reading above the
sharp-fall line) inside the first 15 and 30 minutes after 09:30 New York, against releases at other times.
Usage: python us_open.py SYMBOL [first_day] [margin_pct]
"""
import sys, datetime as dt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from post_flush import quad_vel, boot, DATA, FWD


def us_dst(day_ord):
    d = dt.date.fromordinal(day_ord)
    mar1 = dt.date(d.year, 3, 1); start = mar1 + dt.timedelta(days=(6 - mar1.weekday()) % 7 + 7)   # second Sunday of March
    nov1 = dt.date(d.year, 11, 1); end = nov1 + dt.timedelta(days=(6 - nov1.weekday()) % 7)        # first Sunday of November
    return start <= d < end


def main(sym, first_day, margin):
    k = np.load(f"{DATA}/{sym}_1m.npz")["k"]
    t = (k[:, 0] // 60000).astype(np.int64); c = k[:, 4]; N = len(c)
    start = int(dt.datetime.strptime(first_day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() // 60)
    v = np.full(N, np.nan); v[5:] = quad_vel(swv(c, 6))
    sharp = v <= -(margin / 5.0)
    f = {}
    for h in FWD:
        x = np.full(N, np.nan); x[:N - h] = (c[h:] / c[:N - h] - 1.0) * 100.0; f[h] = x
    last = np.maximum.accumulate(np.where(sharp, np.arange(N), -1)); since = np.where(last >= 0, np.arange(N) - last, 10**9)
    hi = np.full(N, np.nan); hi[239:] = swv(c, 240).max(axis=1); depth = (c / hi - 1.0) * 100.0
    day = t // 1440; mod = t % 1440
    epoch_ord = dt.date(1970, 1, 1).toordinal()
    ud = np.unique(day)
    open_min = {int(d): (810 if us_dst(epoch_ord + int(d)) else 870) for d in ud}
    wk = {int(d): dt.date.fromordinal(epoch_ord + int(d)).weekday() < 5 for d in ud}
    om = np.array([open_min[int(d)] for d in day]); wd = np.array([wk[int(d)] for d in day])
    after = mod - om
    ok = (t >= start) & np.isfinite(v) & np.isfinite(f[1440]) & np.isfinite(hi)
    rel = ok & (since == 1)
    print(f"\n=== {sym} from {first_day}")
    groups = [
        ("release, any time", rel),
        ("release, first 15m after the US open", rel & wd & (after >= 0) & (after < 15)),
        ("release, first 30m after the US open", rel & wd & (after >= 0) & (after < 30)),
        ("release, US open 15m, fall >= 2%", rel & wd & (after >= 0) & (after < 15) & (depth <= -2.0)),
        ("release, other times, fall >= 2%", rel & ~(wd & (after >= 0) & (after < 30)) & (depth <= -2.0)),
        ("all minutes, first 15m after the open", ok & wd & (after >= 0) & (after < 15)),
    ]
    for lab, m in groups:
        if m.sum() < 60:
            print(f"{lab:40s} n={m.sum()}"); continue
        txt = f"{lab:40s} n={m.sum():7d}"
        for h in (15, 60, 240, 1440):
            mean, a, b = boot(f[h][m], day[m])
            txt += f" | +{h}m {mean:+.3f} [{a:+.3f},{b:+.3f}] up{100*np.mean(f[h][m] > 0):3.0f}%"
        print(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "2021-01-01", float(sys.argv[3]) if len(sys.argv) > 3 else 1.15)
