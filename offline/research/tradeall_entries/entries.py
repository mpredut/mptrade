"""Stage 2a: what each tradeall BUY signal paid, by signal and by market state, against random entries.

An attempt counts when the Kalman gate lets it through and its trend has not yet had FIRE_MAX_PER_TREND
counted attempts (the wallet and the profit gate are not modelled here: one fixed amount per attempt).
Outcome, as in the 10 Dec study of the real fills: sold at the entry plus 1.15% when a 1-minute high reaches
it inside 72h, else marked at 72h (`tp72`); the same with 30 days (`tp30d`); plain 24h / 72h returns.
`random` rows are entries at random minutes of the same symbol in the same state: a signal has skill only
where it beats them. Fees (0.1% a side) are not deducted.

Usage: python entries.py SYMBOL:tag,tag [...]      e.g.  python entries.py BTCUSDT:a ARBUSDT:a,b TAOUSDT:a
"""
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from telib import FIRE_MAX_PER_TREND, MARGIN, Bars, kalman_gate_ok, load_events, trend_state

H72, D30 = 72 * 60, 30 * 1440
RNG = np.random.default_rng(7)


def outcome(bars, i, px):
    if i + H72 >= bars.n:
        return None
    seg = bars.h[i + 1:min(i + 1 + D30, bars.n)]
    hit = np.flatnonzero(seg >= px * (1.0 + MARGIN))
    t_hit = int(hit[0]) + 1 if hit.size else None
    full30 = i + D30 < bars.n
    res = {
        "r24": bars.c[i + 1440] / px - 1.0,
        "r72": bars.c[i + H72] / px - 1.0,
        "tp72": MARGIN if (t_hit is not None and t_hit <= H72) else bars.c[i + H72] / px - 1.0,
        "hit72": t_hit is not None and t_hit <= H72,
    }
    if full30:
        res["tp30d"] = MARGIN if t_hit is not None else bars.c[i + D30] / px - 1.0
        res["hit30d"] = t_hit is not None
        end = i + 1 + (t_hit if t_hit is not None else D30)
        res["dd"] = bars.l[i + 1:end].min() / px - 1.0 if end > i + 1 else 0.0
    return res


def show(title, groups, order=None):
    print(f"\n{title}")
    print(f"  {'group':46s} {'n':>7s} {'tp72':>7s} {'hit72':>6s} {'tp30d':>7s} {'hit30d':>6s} {'worst dip':>9s} {'r24':>7s} {'r72':>7s}")
    for key in (order or sorted(groups)):
        recs = groups.get(key)
        if not recs:
            continue
        def avg(k):
            v = [r[k] for r in recs if k in r]
            return 100.0 * float(np.mean(v)) if v else float("nan")
        print(f"  {str(key):46s} {len(recs):7d} {avg('tp72'):+7.2f} {avg('hit72'):6.0f} {avg('tp30d'):+7.2f} {avg('hit30d'):6.0f} "
              f"{avg('dd'):+9.2f} {avg('r24'):+7.2f} {avg('r72'):+7.2f}")


def main():
    all_groups = defaultdict(list)
    for spec in sys.argv[1:]:
        symbol, tags = spec.split(":")
        bars = Bars(symbol, tags.split(","))
        ev = load_events(symbol, tags.split(","))
        g = defaultdict(list)
        per_trend = defaultdict(int)
        n_att = n_gate = n_limit = 0
        for ts, side, reason, px, ktrend, tstart, family in ev[["ts", "side", "reason", "px", "ktrend", "trend_start", "family"]].itertuples(index=False):
            if side != "BUY":
                continue
            n_att += 1
            if not kalman_gate_ok(side, reason, ktrend):
                n_gate += 1
                continue
            if family != "primary":
                key = (family, tstart)
                if per_trend[key] >= FIRE_MAX_PER_TREND:
                    n_limit += 1
                    continue
                per_trend[key] += 1
            i = bars.i(ts)
            st72, st7d = trend_state(bars, i, H72, 0.03), trend_state(bars, i, 7 * 1440, 0.05)
            res = outcome(bars, i, px)
            if res is None or st72 is None or st7d is None:
                continue
            year = datetime.fromtimestamp(ts, tz=timezone.utc).year
            for store in (g, all_groups):
                pre = "" if store is g else "ALL "
                store[(pre + "signal", "any", st72)].append(res)
                store[(pre + "signal", reason, st72)].append(res)
                store[(pre + "signal 7d", "any", st7d)].append(res)
                store[(pre + "year", str(year), st72)].append(res)
                store[(pre + "total", "signal", "")].append(res)
        # Random entries: one minute in fifty, classed the same way.
        for i in RNG.choice(np.arange(7 * 1440, bars.n - H72), size=min(40000, (bars.n - 8 * 1440) // 50), replace=False):
            px = bars.c[i]
            res = outcome(bars, int(i), px)
            st72, st7d = trend_state(bars, int(i), H72, 0.03), trend_state(bars, int(i), 7 * 1440, 0.05)
            year = datetime.fromtimestamp((bars.m0 + int(i)) * 60, tz=timezone.utc).year
            for store in (g, all_groups):
                pre = "" if store is g else "ALL "
                store[(pre + "signal", "random", st72)].append(res)
                store[(pre + "signal 7d", "random", st7d)].append(res)
                store[(pre + "year", f"{year} random", st72)].append(res)
                store[(pre + "total", "random", "")].append(res)
        first = datetime.fromtimestamp(bars.m0 * 60, tz=timezone.utc).date()
        last = datetime.fromtimestamp((bars.m0 + bars.n) * 60, tz=timezone.utc).date()
        show(f"=== {symbol} {first} .. {last}: BUY attempts {n_att}, Kalman gate stops {n_gate}, per-trend limit stops {n_limit}", g)
    if len(sys.argv) > 2:
        show("=== ALL SYMBOLS", all_groups)


if __name__ == "__main__":
    main()
