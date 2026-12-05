"""Condensed view of the backtest JSON outputs: per detector, the level chosen in-sample, out-of-sample results,
and (as an upper bound) the best cell of the whole grid picked with hindsight.

Usage: python summarize.py results/BTCUSDT.json [more.json ...]
"""
import json
import sys

EX = ["hold_30s", "hold_120s", "hold_300s", "hold_900s", "hold_3600s", "tp0.5_sl0.5", "tp1_sl1", "kinematic"]
for path in sys.argv[1:]:
    d = json.load(open(path))
    print(f"\n##### {d['label']}")
    print("BUY side, net bps per trade after fees and slippage. OUT = out-of-sample, level chosen in-sample.")
    print(f"  {'detector [level]':40} {'n in/out':>9} | OUT 2-9s latency: " + " ".join(f"{e.replace('hold_', '').replace('tp', 'tp/sl ').replace('_sl', '/'):>10}" for e in EX) + " | OUT 1s latency: 30s / 5m | hindsight best cell (out, 2-9s)")
    names = sorted({k.split("|")[0] for k in d["buy"]}, key=lambda n: list(d["buy"]).index(n + "|real"))
    for name in names:
        r = d["buy"][name + "|real"]; i = d["buy"][name + "|ideal"]
        st, si = r["oos"], i["oos"]
        if st.get("n", 0) == 0:
            print(f"  {name:40} {r['is'].get('n', 0):4d}/{0:4d} | no out-of-sample events"); continue
        lvl = r["k"]
        cells = [g for g in d["grid_buy"] if g["detector"] == name and g["latency"] == "real" and g["part"] == "oos" and g.get("n", 0) >= 8]
        best = max(((g[e]["mean"], e, g["k"], g["n"]) for g in cells for e in EX + ["tp1_sl0.5", "tp2_sl1"]), default=None)
        best_txt = f"{best[0]:+.1f} ({best[1]}, level {best[2]:g}, n={best[3]})" if best else "n/a"
        print(f"  {name + ' [' + format(lvl, 'g') + ']':40} {r['is'].get('n', 0):4d}/{st['n']:4d} | " + " ".join(f"{st[e]['mean']:+10.1f}" for e in EX)
              + f" | {si['hold_30s']['mean']:+7.1f} / {si['hold_300s']['mean']:+7.1f} | {best_txt}")
    # worst and total for the owner's formulation and the most promising rows
    for name in ("accel_down_15", "fall_braking", "resting_bid"):
        st = d["buy"][name + "|real"]["oos"]
        if st.get("n", 0):
            e = "hold_300s"
            print(f"    {name}: out-of-sample 5m hold, 2-9s latency: mean {st[e]['mean']:+.1f} +/- {st[e]['se']:.1f} bps (day-clustered), win {st[e]['win']:.0f}%, worst {st[e]['worst']:+.0f}, total {st[e]['total']:+.0f} bps over {st['n']} trades on {st['days']} days")
    print("SELL side (inverted V): price move in the seller's favor after the signal, bps, no fees. OUT, 2-9s latency.")
    hs = ["hold_30s", "hold_120s", "hold_300s", "hold_900s", "hold_3600s"]
    for name in sorted({k.split("|")[0] for k in d["sell"]}, key=lambda n: list(d["sell"]).index(n + "|real")):
        st = d["sell"][name + "|real"]["oos"]
        if st.get("n", 0) == 0:
            continue
        print(f"  {name + ' [' + format(d['sell'][name + '|real']['k'], 'g') + ']':40} n={st['n']:4d} | " + " ".join(f"{st[h]['mean']:+8.1f} ({st[h]['win']:3.0f}%)" for h in hs))
