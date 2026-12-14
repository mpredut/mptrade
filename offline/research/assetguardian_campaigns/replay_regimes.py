"""Campaign policies by calendar year on long 1-minute history, judged on realized plus open mark.

replay_campaigns.py compared the policies on one 150-day falling stretch and by realized profit
alone. A policy that buys more in a decline shows more realized profit and a larger open loss, so
this replay runs each calendar year as its own account of 10000 quote, sized as live sizes it (a
campaign's tiers are shares of the free cash at its creation; replay_campaigns.py handed every
campaign a fresh 10000), marks the lots open at year end at the last close and reports
net = realized + open mark as a percentage of the account. Data: public Binance USDT 1-minute klines (npz with one array `k`, rows open_ms,o,h,l,c,...).

Usage: python replay_regimes.py <klines.npz> <label> [...]
"""
import os
import sys

import numpy as np
import pandas as pd

import replay_campaigns as rc

POLICIES = (
    ("rolling", ("roll", 0, 0, 0.0)),
    ("shipped", ("both", 48 * 60, 10, 0.0)),
    ("shipped_ep50", ("both", 48 * 60, 10, 0.0, 0.50)),
    ("rolling_recycle", ("roll", 0, 0, 0.0, 0.0, True)),
    ("shipped_recycle", ("both", 48 * 60, 10, 0.0, 0.0, True)),
)


def main():
    rows = []
    for path, label in zip(sys.argv[1::2], sys.argv[2::2]):
        k = np.load(path)["k"]
        t = (k[:, 0] // 1000).astype(np.int64)
        c = k[:, 4].astype(float)
        rmax = pd.Series(c).rolling(rc.WINDOW, min_periods=rc.WINDOW).max().to_numpy()
        vol = rc.vol_mult_vectorized(t, c)
        years = pd.to_datetime(t, unit="s").year.to_numpy()
        for year in np.unique(years):
            idx = np.flatnonzero(years == year)
            lo, hi = int(idx[0]), int(idx[-1]) + 1
            if hi - lo < 30 * rc.DAY:
                continue
            move = (c[hi - 1] / c[max(lo, rc.WINDOW)] - 1.0) * 100.0
            for name, pol in POLICIES:
                r = rc.simulate(t, c, vol, rmax, pol, [], lo, hi, finite=True)
                net = r["realized"] + r["stuck_unreal"]
                rows.append({
                    "symbol": label, "year": int(year), "year_move_pct": round(move, 1), "policy": name,
                    "buys": r["buys"], "spent": round(r["spent"]), "max_deployed": round(r["max_deployed"]),
                    "realized": round(r["realized"]), "stuck_n": r["stuck_n"], "open_mark": round(r["stuck_unreal"]),
                    "net": round(net), "net_pct_of_account": round(100.0 * net / rc.CASH, 2),
                })
                print(rows[-1], flush=True)
    out = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out, exist_ok=True)
    name = "regimes_" + "_".join(sys.argv[2::2]) + ".csv"
    pd.DataFrame(rows).to_csv(os.path.join(out, name), index=False)


if __name__ == "__main__":
    main()
