"""First-pass analysis of the V-pattern database (vdb.sqlite): catalog, entry triggers, bottom identification.

Usage: python analyze_vdb.py [SYMBOL ...]   (default: every symbol in the database)
"""
import os, sys, sqlite3
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
con = sqlite3.connect(os.path.join(HERE, "vdb.sqlite"))
FEE = 0.15            # round trip, percent (two taker fills at 7.5 bps)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)


def auc(score, label):
    m = np.isfinite(score)
    s, y = score[m], label[m].astype(bool)
    if y.sum() < 5 or (~y).sum() < 5:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2.0) / (y.sum() * (~y).sum())


syms = sys.argv[1:] or [r[0] for r in con.execute("select distinct symbol from events order by 1")]
ev = pd.read_sql("select * from events", con)
ev = ev[ev.symbol.isin(syms)].copy()
ev["year"] = pd.to_datetime(ev.t_ext, unit="ms").dt.year
print("=" * 30, "1. CATALOG", "=" * 30)
print("events per symbol (zigzag swing ends with a leg of at most 12h):")
print(ev.groupby(["symbol", "theta", "kind"]).size().unstack(["theta", "kind"], fill_value=0).to_string())
sharp = ev[(ev.leg_min <= 60) & (ev.rec_frac_leg >= 0.6)]
print("\nsharp V (leg <= 60 min, at least 60% retraced within the same time as the leg), per year, bottoms / tops:")
print(sharp.groupby(["symbol", "theta", "kind", "year"]).size().unstack("year", fill_value=0).to_string())
flash = ev[(ev.kind == "bottom") & (ev.theta >= 3.0) & (ev.leg_min <= 30) & (ev.rec_frac_leg >= 0.5)].sort_values("move_pct", ascending=False)
flash = flash.drop_duplicates(["symbol", "t_ext"])
print(f"\nflash V bottoms (fall >= 3% in <= 30 min, half recovered as fast): {len(flash)}; the 12 deepest:")
ft = flash.head(12).copy(); ft["when_utc"] = pd.to_datetime(ft.t_ext, unit="ms")
print(ft[["symbol", "when_utc", "start_px", "ext_px", "move_pct", "leg_min", "rec_frac_leg", "t_rec50_min", "vol_ratio_leg", "f60", "f1440"]].round(2).to_string(index=False))

print("\n" + "=" * 30, "2. ENTRY: after a fall of X% within N minutes, what follows?", "=" * 30)
tr = pd.read_sql("select * from entry_triggers", con)
tr = tr[tr.symbol.isin(syms)].copy()
tr["year"] = pd.to_datetime(tr.t, unit="ms").dt.year
tr["half_back"] = tr.max_rebound_pct >= 0.5 * tr.drop_at_trigger
g = tr.groupby(["symbol", "n_min", "x_pct"])
tab = pd.DataFrame({
    "n": g.size(),
    "lower_after_N_%": g.f_n.apply(lambda s: 100 * (s < 0).mean()),
    "lower_after_4N_%": g.f_4n.apply(lambda s: 100 * (s < 0).mean()),
    "mean_after_N": g.f_n.mean(), "mean_after_4N": g.f_4n.mean(), "mean_60m": g.f60.mean(), "mean_24h": g.f1440.mean(),
    "median_further_drop": g.further_drop_pct.median(), "p90_further_drop": g.further_drop_pct.quantile(0.9),
    "half_back_in_4N_%": g.half_back.apply(lambda s: 100 * s.mean()),
    "back_to_peak_in_4N_%": g.back_to_peak.apply(lambda s: 100 * s.mean()),
    "sell_now_rebuy_at_4N_net": g.f_4n.apply(lambda s: (-s - FEE).mean()),
})
print(tab.round(2).to_string())
print("\nsame, BTC only, by year (lower after 4N %, mean after 4N):")
b = tr[tr.symbol == syms[0]]
print(b.groupby(["n_min", "x_pct", "year"]).f_4n.apply(lambda s: f"{100*(s<0).mean():.0f}% / {s.mean():+.2f} (n={len(s)})").unstack("year").to_string())

print("\n" + "=" * 30, "3. BOTTOM: can the real bottom be told from the earlier lows of the same fall?", "=" * 30)
cd = pd.read_sql("select * from bottom_candidates", con)
cd = cd[cd.symbol.isin(syms)].copy()
feats = ["depth_pct", "depth_sigma", "min_since_peak", "vol_ratio_5", "taker_buy_1", "taker_buy_5", "wick_ratio", "bounce_next_pct", "vel5", "acc5", "round_dist_pct"]
for (sym, th), d in cd.groupby(["symbol", "theta"]):
    y = d.is_bottom.to_numpy()
    print(f"\n{sym} theta={th:g}%: {len(d)} candidate lows in {d.event_id.nunique()} falls; real bottoms {int(y.sum())} ({100*y.mean():.1f}%)")
    print("   AUC per feature (0.5 = no information, 1.0 = perfect): " + ", ".join(f"{f} {auc(d[f].to_numpy(), y):.2f}" for f in feats))
    print(f"   buying one minute after every candidate low: 15 min {d.f15.mean():+.2f}% (up {100*(d.f15>0).mean():.0f}%), 60 min {d.f60.mean():+.2f}% (up {100*(d.f60>0).mean():.0f}%)")
    for f in ("depth_sigma", "vol_ratio_5", "bounce_next_pct", "wick_ratio"):
        q = pd.qcut(d[f], 5, duplicates="drop")
        gg = d.groupby(q, observed=True)
        print(f"   by {f} quintile: real-bottom share " + " | ".join(f"{100*v:.0f}%" for v in gg.is_bottom.mean()) + "  ; mean 60 min after " + " | ".join(f"{v:+.2f}" for v in gg.f60.mean()))
