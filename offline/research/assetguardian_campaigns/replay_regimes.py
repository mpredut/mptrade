"""Campaign policies by calendar year on long 1-minute history, judged on realized plus open mark.

replay_campaigns.py compared the policies on one 150-day falling stretch and by realized profit
alone. A policy that buys more in a decline shows more realized profit and a larger open loss, so
this replay runs each calendar year as its own account of 10000 quote, sized as live sizes it (a
campaign's tiers are shares of the free cash at its creation; replay_campaigns.py handed every
campaign a fresh 10000), marks the lots open at year end at the last close and reports
net = realized + open mark as a percentage of the account. Data: public Binance USDT 1-minute klines (npz with one array `k`, rows open_ms,o,h,l,c,...).

Regime variants (a regime known at the minute: close above or below its 200-day mean; the first 200
days of a series count as below). Result of 14 Dec 2026: choosing the anchor or the refill by regime
moves the year by about 0 pp. Buying half or nothing below the mean is the only variant with a large
effect and it cuts both ways: BTC 2022 +5.7 / +57.8 pp, BTC 2026 +8.0 / +23.2, SOL 2023 -16.8 / -56.7,
TAO 2026 +0.2 / -7.2, and nothing in the years where the ladder fills on the first fall from the top
while the price is still above its mean (ETH 2022, ARB 2024 and 2025, TAO 2025). HYPE has under 200
days of history and is left out of the regime runs. Not shipped.

On top of the live stablecoin brake (buy x0.5 while the total supply shrank over 7 days, read one day
late; simulate(size=...), DEV ~/exp/ag_regimes/replay_brakes.py, 20 symbol-years from each series'
second year on), half-size buys below the 200-day mean add +1.7 pp a year on BTC, TAO and ARB. All of
it comes from 2026 (BTC +10.5, ARB +3.3, TAO +1.0) and BTC 2022 (+4.9); the recovery year 2023 pays
for it (BTC -2.7, ETH -2.6, SOL -12.7) and ten symbol-years do not move. Two falling markets are too
few to size a brake on: closed, not shipped.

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


REGIME_DAYS = 200
# name, policy while the close is above its 200-day mean, (mode, refill share, buy scale) while below
REGIME_POLICIES = (
    ("switch_anchor", ("both", 48 * 60, 10, 0.0), ("roll", 0.0, 1.0)),
    ("switch_anchor_ep50", ("both", 48 * 60, 10, 0.0, 0.50), ("roll", 0.0, 1.0)),
    ("rolling_bear_half", ("roll", 0, 0, 0.0), ("roll", 0.0, 0.5)),
    ("rolling_bear_none", ("roll", 0, 0, 0.0), ("roll", 0.0, 0.0)),
    ("switch_ep50_bear_half", ("both", 48 * 60, 10, 0.0, 0.50), ("roll", 0.0, 0.5)),
    ("switch_ep50_bear_none", ("both", 48 * 60, 10, 0.0, 0.50), ("roll", 0.0, 0.0)),
)


def main():
    rows = []
    for path, label in zip(sys.argv[1::2], sys.argv[2::2]):
        k = np.load(path)["k"]
        t = (k[:, 0] // 1000).astype(np.int64)
        c = k[:, 4].astype(float)
        rmax = pd.Series(c).rolling(rc.WINDOW, min_periods=rc.WINDOW).max().to_numpy()
        vol = rc.vol_mult_vectorized(t, c)
        span = REGIME_DAYS * rc.DAY
        bull = c > pd.Series(c).rolling(span, min_periods=span).mean().shift(1).to_numpy()
        years = pd.to_datetime(t, unit="s").year.to_numpy()
        for year in np.unique(years):
            idx = np.flatnonzero(years == year)
            lo, hi = int(idx[0]), int(idx[-1]) + 1
            if hi - lo < 30 * rc.DAY:
                continue
            move = (c[hi - 1] / c[max(lo, rc.WINDOW)] - 1.0) * 100.0
            runs = [(name, pol, None) for name, pol in POLICIES] + list(REGIME_POLICIES)
            for name, pol, bear in runs:
                r = rc.simulate(t, c, vol, rmax, pol, [], lo, hi, finite=True, bull=bull if bear else None, bear=bear)
                net = r["realized"] + r["stuck_unreal"]
                rows.append({
                    "symbol": label, "year": int(year), "year_move_pct": round(move, 1),
                    "bull_share": round(float(bull[lo:hi].mean()), 2), "policy": name,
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
