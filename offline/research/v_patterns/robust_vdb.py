"""Robustness check of "buy the sharp fall" on the V-pattern database (research only; places no orders).

Two things can fake a positive average after a fall: (1) falls cluster in turbulent periods, where an arithmetic mean
return is positive even with no drift (volatility convexity); (2) those periods may simply have been rising markets.
So returns here are log returns, gross of cost, and each trigger is compared with the average of ALL minutes of the
same symbol, same calendar year and same volatility band (20 bands of the trailing 24-hour one-minute sigma).
"abn" is trigger minus that baseline; a star marks a 90% interval, resampled by calendar day, that excludes zero.

Usage: python robust_vdb.py BTCUSDT ETHUSDT ...
"""
import sys, sqlite3
import numpy as np
import pandas as pd
from build_vdb import load, DB
from backtest_vdb import day_interval, DAY, TP

GRID, BANDS, MIN_CELL = 5, 20, 200
KEEP = ((5, 1.0), (5, 2.0), (15, 1.5), (15, 3.0), (60, 2.0), (60, 4.0), (240, 4.0), (240, 8.0))
pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 500)


def star(vals, days):
    lo, hi = day_interval(vals, days)
    return "*" if (lo > 0 or hi < 0) else " "


def run(symbol, con):
    d = load(symbol)
    h, c, t = d["h"], d["c"], d["t"]
    n = len(c)
    r1 = np.zeros(n); r1[1:] = (c[1:] / c[:-1] - 1.0) * 100.0
    sig = pd.Series(r1).rolling(DAY, min_periods=DAY // 2).std().to_numpy()
    lc = np.log(c) * 100.0
    year = pd.to_datetime(t, unit="ms").year.to_numpy()
    grid = np.arange(DAY, n - DAY - 2, GRID)
    grid = grid[~np.isnan(sig[grid])]
    edges = np.quantile(sig[grid], np.linspace(0.0, 1.0, BANDS + 1)[1:-1])
    band = np.searchsorted(edges, np.nan_to_num(sig, nan=0.0))
    fmax = pd.Series(h[::-1]).rolling(DAY, min_periods=DAY).max().to_numpy()[::-1]      # fmax[i] = max(h[i .. i+DAY-1])
    tp_hit = np.zeros(n); tp_hit[: n - DAY - 1] = fmax[1: n - DAY] >= c[: n - DAY - 1] * (1.0 + TP / 100.0)

    def fwd(hz):
        f = np.full(n, np.nan); f[: n - hz] = lc[hz:] - lc[:-hz]
        return f

    def baseline(values):
        g = pd.DataFrame({"y": year[grid], "b": band[grid], "v": values[grid]})
        cell = g.groupby(["y", "b"])["v"].agg(["mean", "size"])
        wide = g.groupby("b")["v"].mean()
        def look(i):
            k = (year[i], band[i])
            return cell.at[k, "mean"] if k in cell.index and cell.at[k, "size"] >= MIN_CELL else wide.get(band[i], np.nan)
        return look

    f24 = fwd(DAY)
    base24, base_tp = baseline(f24), baseline(tp_hit)
    trig = pd.read_sql("SELECT n_min, x_pct, t FROM entry_triggers WHERE symbol = ?", con, params=(symbol,))
    rows = []
    for (n_min, x_pct), g in trig.groupby(["n_min", "x_pct"]):
        if (int(n_min), float(x_pct)) not in KEEP:
            continue
        w = 4 * int(n_min)
        fw = fwd(w)
        basew = baseline(fw)
        idx = ((g["t"].to_numpy() - t[0]) // 60000).astype(np.int64)
        idx = idx[idx + w + DAY + 1 < n]
        days = t[idx] // 86400000
        a_w = fw[idx] - np.array([basew(i) for i in idx])
        a_24 = f24[idx] - np.array([base24(i) for i in idx])
        first = pd.Series(idx).groupby(days).first().to_numpy()
        rows.append({
            "symbol": symbol, "N": int(n_min), "X%": float(x_pct), "n": len(idx), "days": len(np.unique(days)),
            "4N log": f"{fw[idx].mean():+.2f}", "4N abn": f"{a_w.mean():+.2f}{star(a_w, days)}",
            "24h log": f"{f24[idx].mean():+.2f}", "24h median": f"{np.median(f24[idx]):+.2f}", "24h up%": f"{100 * (f24[idx] > 0).mean():.0f}",
            "24h base": f"{np.mean([base24(i) for i in idx]):+.2f}", "24h abn": f"{a_24.mean():+.2f}{star(a_24, days)}",
            "first/day 24h": f"{f24[first].mean():+.2f}", "first/day median": f"{np.median(f24[first]):+.2f}",
            "tp1.15 in 24h %": f"{100 * tp_hit[idx].mean():.0f}", "base tp %": f"{100 * np.mean([base_tp(i) for i in idx]):.0f}",
        })
    return rows


if __name__ == "__main__":
    con = sqlite3.connect(DB)
    out = []
    for s in sys.argv[1:]:
        out.extend(run(s, con))
    print("log returns in percent, gross of cost (subtract about 0.20 per round trip)\n")
    print(pd.DataFrame(out).to_string(index=False))
    con.close()
