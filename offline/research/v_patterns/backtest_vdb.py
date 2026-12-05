"""Backtest the two readings of a sharp fall on the V-pattern database (research only; places no orders).

Every row of `entry_triggers` is a causal moment "the price just fell X% within N minutes". From that minute:
  SELL side  the holder sells at the trigger price and buys back later; the result is the extra coin gained
             against simply holding (positive = selling at the entry of the fall paid).
  BUY side   a flat account buys the fall and sells later; the result is the trade return.
All results are percent, net of COST (two taker fees plus slippage). A star marks a mean whose 90% interval,
resampled by calendar day, excludes zero.

Usage: python backtest_vdb.py BTCUSDT ETHUSDT ...   (writes backtest.csv next to the database)
"""
import os, sys, sqlite3
import numpy as np
import pandas as pd
from build_vdb import load, DB

HERE = os.path.dirname(os.path.abspath(__file__))
COST = 0.20          # round trip, percent: 2 x 0.075 fee + 2 x 0.025 slippage
TP = 1.15            # the fleet's profit margin, percent
DAY = 1440
RNG = np.random.default_rng(7)
pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 500)

ORDER = [
    "sell > rebuy after 4N",
    "sell > rebuy limit -0.5% else 4N", "sell > rebuy limit -1% else 4N", "sell > rebuy limit -2% else 4N",
    "sell > rebuy on 0.5% bounce else 4N", "sell > rebuy on 1% bounce else 4N",
    "buy market > exit 4N", "buy market > exit 24h", "buy market > tp 1.15% else 24h",
    "buy limit -1% > exit 4N", "buy limit -1% > exit 24h", "buy limit -2% > exit 4N", "buy limit -2% > exit 24h",
    "buy on 0.5% bounce > exit 4N", "buy on 0.5% bounce > exit 24h", "buy on 1% bounce > exit 4N", "buy on 1% bounce > exit 24h",
]


def first_true(mask):
    j = int(np.argmax(mask)) if len(mask) else 0
    return j if len(mask) and mask[j] else -1


def trades(symbol, con):
    d = load(symbol)
    h, l, c, t = d["h"], d["l"], d["c"], d["t"]
    n = len(c)
    trig = pd.read_sql("SELECT n_min, x_pct, t FROM entry_triggers WHERE symbol = ?", con, params=(symbol,))
    rec = []
    for (n_min, x_pct), g in trig.groupby(["n_min", "x_pct"]):
        w = 4 * int(n_min)
        prev = -10 ** 9
        for i in ((g["t"].to_numpy() - t[0]) // 60000).astype(np.int64):
            i = int(i)
            first, prev = int(i - prev > DAY), i      # first of an episode: no fall of this size in the previous 24 hours
            if i + w + DAY + 1 >= n:
                continue
            px = c[i]
            lo, cl = l[i + 1:i + 1 + w], c[i + 1:i + 1 + w]
            end = cl[-1]
            out = {"sell > rebuy after 4N": (px / end - 1.0) * 100.0, "buy market > exit 4N": (end / px - 1.0) * 100.0}
            for dpc in (0.5, 1.0, 2.0):
                level = px * (1.0 - dpc / 100.0)
                j = first_true(lo < level)
                out[f"sell > rebuy limit -{dpc:g}% else 4N"] = (px / (level if j >= 0 else end) - 1.0) * 100.0
                if j >= 0 and dpc >= 1.0:
                    k = i + 1 + j
                    out[f"buy limit -{dpc:g}% > exit 4N"] = (c[k + w] / level - 1.0) * 100.0
                    out[f"buy limit -{dpc:g}% > exit 24h"] = (c[k + DAY] / level - 1.0) * 100.0
            run_low = np.minimum.accumulate(np.minimum(lo, px))
            for b in (0.5, 1.0):
                j = first_true(cl >= run_low * (1.0 + b / 100.0))
                out[f"sell > rebuy on {b:g}% bounce else 4N"] = (px / (cl[j] if j >= 0 else end) - 1.0) * 100.0
                if j >= 0:
                    k = i + 1 + j
                    out[f"buy on {b:g}% bounce > exit 4N"] = (c[k + w] / c[k] - 1.0) * 100.0
                    out[f"buy on {b:g}% bounce > exit 24h"] = (c[k + DAY] / c[k] - 1.0) * 100.0
            f24 = (c[i + DAY] / px - 1.0) * 100.0
            out["buy market > exit 24h"] = f24
            out["buy market > tp 1.15% else 24h"] = TP if (h[i + 1:i + 1 + DAY] >= px * (1.0 + TP / 100.0)).any() else f24
            day = int(t[i] // 86400000)
            year = int(pd.Timestamp(int(t[i]), unit="ms").year)
            rec.extend((symbol, int(n_min), float(x_pct), k_, day, year, first, v - COST) for k_, v in out.items())
    return pd.DataFrame(rec, columns=["symbol", "n_min", "x_pct", "strategy", "day", "year", "first", "net"])


def day_interval(vals, days, reps=1000):
    u, inv = np.unique(days, return_inverse=True)
    if len(u) < 5:
        return np.nan, np.nan
    s, k = np.bincount(inv, weights=vals), np.bincount(inv).astype(float)
    pick = RNG.integers(0, len(u), size=(reps, len(u)))
    m = s[pick].sum(1) / k[pick].sum(1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def summarize(tr, triggers):
    rows = []
    for (sym, n_min, x_pct, strat), g in tr.groupby(["symbol", "n_min", "x_pct", "strategy"]):
        v = g["net"].to_numpy()
        lo, hi = day_interval(v, g["day"].to_numpy())
        rows.append(dict(symbol=sym, n_min=n_min, x_pct=x_pct, strategy=strat, n=len(v),
                         taken_pct=100.0 * len(v) / triggers[(sym, n_min, x_pct)], mean=v.mean(), lo=lo, hi=hi,
                         median=float(np.median(v)), win_pct=100.0 * (v > 0).mean(), p5=float(np.percentile(v, 5)), worst=v.min()))
    return pd.DataFrame(rows)


def cell(r):
    star = "*" if (r["lo"] > 0 or r["hi"] < 0) else " "
    return f"{r['mean']:+.2f}{star}/{r['win_pct']:.0f}"


if __name__ == "__main__":
    symbols = sys.argv[1:]
    con = sqlite3.connect(DB)
    tr = pd.concat([trades(s, con) for s in symbols], ignore_index=True)
    triggers = tr[tr["strategy"] == "buy market > exit 4N"].groupby(["symbol", "n_min", "x_pct"]).size().to_dict()
    sm = summarize(tr, triggers)
    sm.to_csv(os.path.join(HERE, "backtest.csv"), index=False)
    sm["cell"] = sm.apply(cell, axis=1)

    print(f"cost {COST:.2f}% round trip; cell = mean net % (star: 90% day-resampled interval excludes 0) / share of trades above zero %\n")
    for s in symbols:
        g = sm[sm["symbol"] == s]
        print("=" * 30, s, "=" * 30)
        nrow = pd.Series({k[1:]: v for k, v in triggers.items() if k[0] == s}).rename("triggers")
        print("triggers per (N minutes, X%):", "  ".join(f"({a},{b:g})={v}" for (a, b), v in nrow.items()))
        print(g.pivot(index="strategy", columns=["n_min", "x_pct"], values="cell").reindex(ORDER).to_string())
        fill = g[g["strategy"].isin(["buy limit -1% > exit 24h", "buy limit -2% > exit 24h", "buy on 1% bounce > exit 24h"])]
        print("share of triggers where the entry happened, %:")
        print(fill.pivot(index="strategy", columns=["n_min", "x_pct"], values="taken_pct").round(0).to_string())
        tail = g[g["strategy"].isin(["buy market > exit 4N", "buy market > exit 24h"])]
        print("worst 5% of trades / worst trade, %:")
        print(tail.assign(c=tail.apply(lambda r: f"{r['p5']:+.1f}/{r['worst']:+.1f}", axis=1))
              .pivot(index="strategy", columns=["n_min", "x_pct"], values="c").to_string())
        print()

    print("=" * 30, "each fall episode counted once (first trigger after 24 quiet hours)", "=" * 30)
    one = tr[tr["first"] == 1]
    sm1 = summarize(one, one[one["strategy"] == "buy market > exit 4N"].groupby(["symbol", "n_min", "x_pct"]).size().to_dict())
    sm1.to_csv(os.path.join(HERE, "backtest_first.csv"), index=False)
    sm1["cell"] = sm1.apply(lambda r: f"{cell(r)}/{r['median']:+.2f}", axis=1)
    short = ["sell > rebuy after 4N", "sell > rebuy limit -1% else 4N", "sell > rebuy on 1% bounce else 4N", "buy market > exit 4N",
             "buy market > exit 24h", "buy market > tp 1.15% else 24h", "buy limit -2% > exit 24h", "buy on 1% bounce > exit 24h"]
    print("cell = mean net % (star as above) / share above zero % / median net %\n")
    for s in symbols:
        g = sm1[sm1["symbol"] == s]
        print(s, " episodes:", "  ".join(f"({int(a)},{b:g})={int(v)}" for (a, b), v in
              g[g["strategy"] == "buy market > exit 4N"].set_index(["n_min", "x_pct"])["n"].items()))
        print(g.pivot(index="strategy", columns=["n_min", "x_pct"], values="cell").reindex(short).to_string())
        print()

    print("=" * 30, "by year (mean net %, n) for the larger falls", "=" * 30)
    keep = [(5, 2.0), (15, 3.0), (60, 4.0), (240, 8.0)]
    for strat in ("buy market > exit 4N", "buy market > exit 24h", "buy market > tp 1.15% else 24h", "sell > rebuy limit -1% else 4N"):
        g = tr[(tr["strategy"] == strat) & tr[["n_min", "x_pct"]].apply(tuple, axis=1).isin(keep)]
        print(f"\n{strat}")
        print(g.groupby(["symbol", "n_min", "x_pct", "year"])["net"].agg(lambda v: f"{v.mean():+.2f} ({len(v)})").unstack("year").fillna("-").to_string())

    print("\n" + "=" * 30, "what is known at the trigger minute that separates a V from a continuing fall?", "=" * 30)
    feats = ["drop_at_trigger", "ret_24h_before", "sigma_1m", "vol_ratio_5", "taker_buy_5", "vel5", "acc5"]
    et = pd.read_sql("SELECT * FROM entry_triggers", con)
    et = et[et["symbol"].isin(symbols)]
    print("rank correlation of each feature with the return over the next 4N minutes (first line) and the next 24 hours (second line)")
    for (n_min, x_pct), g in et[et[["n_min", "x_pct"]].apply(tuple, axis=1).isin([(5, 1.0), (15, 1.5), (60, 2.0)])].groupby(["n_min", "x_pct"]):
        r = g[feats + ["f_4n", "f1440"]].rank()
        print(f"  N={n_min} X={x_pct:g} n={len(g)}")
        print("    4N : " + "  ".join(f"{f} {r[f].corr(r['f_4n']):+.3f}" for f in feats))
        print("    24h: " + "  ".join(f"{f} {r[f].corr(r['f1440']):+.3f}" for f in feats))

    print("\n" + "=" * 30, "bottom candidates, causal subset (fall already at least theta deep)", "=" * 30)
    bc = pd.read_sql("SELECT * FROM bottom_candidates", con)
    bc = bc[bc["symbol"].isin(symbols) & (bc["depth_pct"] >= bc["theta"])]
    for (s, th), g in bc.groupby(["symbol", "theta"]):
        print(f"{s} theta={th:g}%: {len(g)} candidate lows, real bottoms {100 * g['is_bottom'].mean():.1f}% | buy one minute later: "
              f"15 min {g['f15'].mean():+.2f}% (up {100 * (g['f15'] > 0).mean():.0f}%), 60 min {g['f60'].mean():+.2f}% (up {100 * (g['f60'] > 0).mean():.0f}%)")
        for f in ("vol_ratio_5", "bounce_next_pct", "wick_ratio", "acc5", "depth_sigma"):
            q = pd.qcut(g[f], 5, labels=False, duplicates="drop")
            a = g.groupby(q).agg(share=("is_bottom", "mean"), f60=("f60", "mean"))
            print(f"   {f:16s} quintiles: real-bottom share " + " | ".join(f"{100 * x:.0f}%" for x in a["share"])
                  + "  ; mean 60 min after " + " | ".join(f"{x:+.2f}" for x in a["f60"]))
    con.close()
