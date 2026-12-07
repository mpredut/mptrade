"""Stop on touch versus stop on a closed bar, on public Binance 1-minute klines.

A long is opened every 15 minutes at the close of the minute; its stop level is entry * (1 - d). Entries whose level is
touched within `LIFE_H` hours are kept, and each exit rule is followed for 24 hours from the touch:
  touch    sell `lat` minutes after the first minute whose low reaches the level
  spot     decide at the first minute (from the touch on) that closes below the level, sell `lat` minutes later
  recheck  as `spot`, but the sale goes out only if the price is still below the level at execution time
  close_k  sell `lat` minutes after the first clock-aligned k-minute bar that closes below the level
  hold     never sell
A rule that has not sold by the evaluation time is marked at the price of that time. Returns are from the entry price.

Usage: python touch_vs_close.py SYMBOL [first_day YYYY-MM-DD] [lat_minutes]
"""
import os, sys, datetime as dt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "v_patterns", "data")  # klines downloaded by v_patterns/fetch_1m.py
STOPS = (0.025, 0.03, 0.04)
KS = (5, 15, 60)
STEP = 15
LIFE_H = 24
FOLLOW = 1440  # minutes a rule is followed after the touch
EVALS = (240, 1440)  # evaluation times, minutes after the touch
RULES = ["touch", "spot", "recheck", "close5", "close15", "close60"]
COLS = ["d", "day", "r7", "hour_utc", "mark240", "mark1440"] + [f"{r}_{x}" for r in RULES for x in ("off", "px")]
C = {name: q for q, name in enumerate(COLS)}


def run(sym, first_day, lat):
    k = np.load(f"{DATA}/{sym}_1m.npz")["k"]
    tmin = (k[:, 0] // 60000).astype(np.int64)
    lo, cl = k[:, 3], k[:, 4]
    n = len(k)
    life = LIFE_H * 60
    start = int(dt.datetime.strptime(first_day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() // 60)
    ends = {kk: ((tmin + 1) % kk) == 0 for kk in KS}
    back = 7 * 1440
    r7 = np.full(n, np.nan)
    r7[back:] = cl[back:] / cl[:-back] - 1.0
    idx = np.nonzero((tmin % STEP == 0) & (tmin >= start))[0]
    idx = idx[(idx + 1 + life + FOLLOW + lat + 1 < n) & (idx >= back)]
    rows = []
    for d in STOPS:
        for i in idx:
            p0 = cl[i]
            L = p0 * (1.0 - d)
            hit = np.nonzero(lo[i + 1:i + 1 + life] <= L)[0]
            if hit.size == 0:
                continue
            j = i + 1 + int(hit[0])  # absolute index of the touch minute
            wc = cl[j:j + FOLLOW + lat + 1] / p0  # prices from the touch minute on, relative to the entry
            below = wc[:FOLLOW] < (1.0 - d)
            row = [d, tmin[i] // 1440, r7[i], (tmin[j] // 60) % 24, wc[240], wc[1440]]

            def add(m):  # decision minute m (offset from the touch), sale `lat` minutes later; None = never
                row.extend([np.inf, np.nan] if m is None else [m + lat, wc[m + lat]])

            add(0)
            s = np.nonzero(below)[0]
            add(int(s[0]) if s.size else None)
            both = np.nonzero(below & (wc[lat:FOLLOW + lat] < (1.0 - d)))[0]
            add(int(both[0]) if both.size else None)
            for kk in KS:
                e = np.nonzero(below & ends[kk][j:j + FOLLOW])[0]
                add(int(e[0]) if e.size else None)
            rows.append(row)
    return np.array(rows), len(idx)


def ret(S, rule, ev):
    """Return from entry, in percent, of `rule` evaluated `ev` minutes after the touch."""
    if rule == "hold":
        return (S[:, C[f"mark{ev}"]] - 1.0) * 100
    off, px = S[:, C[f"{rule}_off"]], S[:, C[f"{rule}_px"]]
    return (np.where(off <= ev, px, S[:, C[f"mark{ev}"]]) - 1.0) * 100


def boot(x, days, reps=400, seed=7):
    """Mean of x with a 90% interval from resampling whole entry days."""
    ud, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(ud))
    c = np.bincount(inv, minlength=len(ud)).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(ud), size=(reps, len(ud)))
    m = s[pick].sum(1) / c[pick].sum(1)
    return x.mean(), np.percentile(m, 5), np.percentile(m, 95)


def report(sym, R, n_entries, label):
    print(f"\n=== {sym} {label}: {n_entries} entries per stop distance")
    regimes = (
        ("all", lambda S: np.ones(len(S), bool)),
        ("7d<=-10%", lambda S: S[:, C["r7"]] <= -0.10),
        ("-10<7d<10", lambda S: (S[:, C["r7"]] > -0.10) & (S[:, C["r7"]] < 0.10)),
        ("7d>=+10%", lambda S: S[:, C["r7"]] >= 0.10),
    )
    for d in STOPS:
        D = R[R[:, C["d"]] == d]
        for reg, f in regimes:
            S = D[f(D)]
            if len(S) < 300:
                continue
            days = S[:, C["day"]]
            never15 = np.isinf(S[:, C["close15_off"]]).mean() * 100
            never60 = np.isinf(S[:, C["close60_off"]]).mean() * 100
            print(f"stop {d*100:.1f}% {reg:10s} touched={len(S):6d} ({len(S)/n_entries*100:4.1f}% of entries) "
                  f"no15mClose24h={never15:4.1f}% no1hClose24h={never60:4.1f}%")
            for ev in EVALS:
                base = ret(S, "touch", ev)
                txt = f"   eval +{ev//60:2d}h touch={base.mean():+.2f}%"
                for rule in ("spot", "recheck", "close5", "close15", "close60", "hold"):
                    m, a, b = boot(ret(S, rule, ev) - base, days)
                    txt += f" | {rule}-touch {m:+.3f} [{a:+.3f},{b:+.3f}]"
                print(txt)


if __name__ == "__main__":
    sym = sys.argv[1]
    first_day = sys.argv[2] if len(sys.argv) > 2 else "2021-01-01"
    lat = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    R, n_entries = run(sym, first_day, lat)
    report(sym, R, n_entries, f"from {first_day}, latency {lat}m")
    yrs = (R[:, C["day"]] * 86400).astype(np.int64).astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
    for y in np.unique(yrs):
        S = R[(yrs == y) & (R[:, C["d"]] == 0.03)]
        if len(S) < 300:
            continue
        base = ret(S, "touch", 1440)
        print(f"   year {y} stop 3.0% eval +24h: touched={len(S):6d} " + " ".join(
            f"{rule}-touch={(ret(S, rule, 1440) - base).mean():+.3f}" for rule in ("recheck", "close5", "close15", "close60", "hold")))
