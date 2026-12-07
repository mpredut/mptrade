"""Replay of the AI's real crypto BUY plans (fill price, invalidation, target) on 1-minute klines.

Input: ai_intents.json written by extract_ai_intents.py (executed AI intents with ledger fills) and
data/<SYMBOL>_1m.npz for TAOUSDC, BTCUSDC, ARBUSDC and HYPEUSDT (public Binance klines, v_patterns/fetch_1m.py).
HYPEUSDC trades on Hyperliquid; the Binance HYPEUSDT series stands in for it.
"""
import json, os, datetime as dt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = {"TAOUSDC": "TAOUSDC", "BTCUSDC": "BTCUSDC", "ARBUSDC": "ARBUSDC", "HYPEUSDC": "HYPEUSDT"}
LAT = 3
K = {s: np.load(f"{HERE}/data/{f}_1m.npz")["k"] for s, f in SERIES.items()}
T = {s: (k[:, 0] // 60000).astype(np.int64) for s, k in K.items()}
EET = dt.timezone(dt.timedelta(hours=2))


def at(sym, ts):
    """Index of the minute bar that contains epoch second ts, or None outside the data."""
    t = T[sym]; m = int(ts // 60)
    i = int(np.searchsorted(t, m))
    return i if i < len(t) and t[i] == m else None


def fwd(sym, i, minutes):
    c = K[sym][:, 4]
    return c[i + minutes] if i + minutes < len(c) else None


intents = json.load(open(f"{HERE}/ai_intents.json"))
buys = [x for x in intents if x["side"] == "BUY" and x["fill_ts"] and x["sym"] in SERIES]
print(f"AI crypto BUY fills: {len(buys)} (with a plan: {sum(1 for x in buys if x['inv'] and x['tgt'])})")

# ---- A. which came first, the target or the invalidation; against a no-skill benchmark
rows = []
for x in buys:
    s = x["sym"]; i0 = at(s, x["fill_ts"])
    if i0 is None:
        continue
    k = K[s]; hi, lo, c = k[:, 2], k[:, 3], k[:, 4]
    p0 = x["fill_px"]; inv, tgt = x["inv"], x["tgt"]
    r = dict(x=x, i0=i0, p0=p0, usd=x["fill_px"] * (x["fill_qty"] or 0.0))
    r["f4"] = fwd(s, i0, 240); r["f24"] = fwd(s, i0, 1440); r["now"] = c[-1]
    lane = x["lane"] or ("pre-lane" if x["ts"] < 1796391780 else "none")
    r["lane"] = lane
    if inv and tgt and inv < p0 < tgt:
        end = min(len(c), i0 + 1 + 72 * 60)
        ji = np.nonzero(lo[i0 + 1:end] <= inv)[0]; jt = np.nonzero(hi[i0 + 1:end] >= tgt)[0]
        ji = int(ji[0]) if ji.size else None; jt = int(jt[0]) if jt.size else None
        r["first"] = "open" if ji is None and jt is None else ("target" if ji is None or (jt is not None and jt < ji) else "inv")
        r["p_rw"] = (p0 - inv) / (tgt - inv)
        r["risk"] = (p0 - inv) / p0 * 100; r["reward"] = (tgt - p0) / p0 * 100
        if r["first"] == "inv":
            j = i0 + 1 + ji
            r["t_touch_min"] = ji + 1
            w = c[j:j + 1440 + LAT + 1]
            if len(w) > LAT:
                mark = w[1440] if len(w) > 1440 else w[-1]
                r["touch"] = w[LAT]
                below = w[:1440] < inv
                e15 = np.nonzero(below & (((T[s][j:j + len(below)] + 1) % 15) == 0))[0]
                r["close15"] = w[int(e15[0]) + LAT] if e15.size and int(e15[0]) + LAT < len(w) else mark
                r["wick_only"] = not e15.size
                r["hold"] = mark
    rows.append(r)

print("\n== A. target first or invalidation first, within 72h of the fill (1-minute highs and lows)")
for name, sel in [("all", lambda r: True)] + [(f"lane={l}", (lambda r, l=l: r["lane"] == l)) for l in ("pre-lane", "guarded", "override")] + \
        [(s, (lambda r, s=s: r["x"]["sym"] == s)) for s in SERIES]:
    P = [r for r in rows if "first" in r and sel(r)]
    if not P:
        continue
    n = len(P); tg = sum(r["first"] == "target" for r in P); iv = sum(r["first"] == "inv" for r in P); op = n - tg - iv
    exp = sum(r["p_rw"] for r in P if r["first"] != "open")
    print(f"{name:14s} plans={n:3d} target_first={tg:3d} inv_first={iv:3d} open={op:2d} | no-skill expectation of target_first among resolved: {exp:5.1f} "
          f"| median risk {np.median([r['risk'] for r in P]):.1f}% reward {np.median([r['reward'] for r in P]):.1f}% "
          f"| median minutes to the stop {np.median([r['t_touch_min'] for r in P if 't_touch_min' in r] or [np.nan]):.0f}")

print("\n== B. plans whose invalidation was touched: sell at the touch, at the first 15m close below, or hold 24h (return from the fill)")
P = [r for r in rows if "touch" in r]
for name, sel in [("all", lambda r: True), ("since 4 Dec", lambda r: r["x"]["ts"] >= 1796391780)] + [(s, (lambda r, s=s: r["x"]["sym"] == s)) for s in SERIES]:
    Q = [r for r in P if sel(r)]
    if not Q:
        continue
    def pct(key): return np.mean([(r[key] / r["p0"] - 1) * 100 for r in Q])
    def usd(key): return sum((r[key] / r["p0"] - 1) * r["usd"] for r in Q)
    print(f"{name:12s} n={len(Q):3d} wick_only={sum(r['wick_only'] for r in Q):2d} | touch {pct('touch'):+.2f}% (${usd('touch'):+.0f}) | "
          f"close15 {pct('close15'):+.2f}% (${usd('close15'):+.0f}) | hold24h {pct('hold'):+.2f}% (${usd('hold'):+.0f})")

print("\n== C. every AI BUY fill by lane: price move after the fill")
for name, sel in [("all", lambda r: True)] + [(f"lane={l}", (lambda r, l=l: r["lane"] == l)) for l in ("pre-lane", "guarded", "override", "none")]:
    Q = [r for r in rows if sel(r)]
    if not Q:
        continue
    def stat(key):
        V = [(r[key] / r["p0"] - 1) * 100 for r in Q if r[key] is not None]
        U = sum((r[key] / r["p0"] - 1) * r["usd"] for r in Q if r[key] is not None)
        return f"{np.mean(V):+.2f}% up{100*np.mean(np.array(V) > 0):3.0f}% ${U:+.0f} (n={len(V)})" if V else "n/a"
    print(f"{name:14s} fills={len(Q):3d} usd={sum(r['usd'] for r in Q):7.0f} | +4h {stat('f4')} | +24h {stat('f24')} | to now {stat('now')}")

print("\n== D. AI BUY fills since the lanes went live (4 Dec 15:43 EET)")
for r in rows:
    x = r["x"]
    if x["ts"] < 1796391780:
        continue
    def p(key): return "   n/a" if r[key] is None else f"{(r[key] / r['p0'] - 1) * 100:+6.2f}%"
    print(f"{dt.datetime.fromtimestamp(x['fill_ts'], EET):%m-%d %H:%M} {x['sym']:9s} {r['lane']:8s} conf={x['conf']} px={r['p0']:<10g} usd={r['usd']:6.0f} "
          f"inv={x['inv']} tgt={x['tgt']} first={r.get('first', '-'):6s} +4h {p('f4')} +24h {p('f24')} now {p('now')}")

print("\n== E. AI stop-loss SELLs (loss exits on the override lane): price move after the sale (negative = the sale was right)")
for x in intents:
    if x["side"] != "SELL" or x["lane"] != "override" or x["sym"] not in SERIES:
        continue
    s = x["sym"]; ts = x["fill_ts"] or x["ts"]; i0 = at(s, ts)
    if i0 is None:
        continue
    c = K[s][:, 4]; lo = K[s][:, 3]; p0 = x["fill_px"] or x["ref"]
    def p(m):
        v = fwd(s, i0, m); return "   n/a" if v is None else f"{(v / p0 - 1) * 100:+6.2f}%"
    low30 = lo[max(0, i0 - 30):i0 + 1].min(); back = int(np.argmin(lo[max(0, i0 - 30):i0 + 1][::-1]))
    print(f"{dt.datetime.fromtimestamp(ts, EET):%m-%d %H:%M} {s:9s} conf={x['conf']} px={p0:<10g} usd={x['usd']:7.0f} | over the 30m low by {(p0 / low30 - 1) * 100:+.2f}% "
          f"({back}m after it) | +15m {p(15)} +1h {p(60)} +4h {p(240)} +24h {p(1440)} now {(c[-1] / p0 - 1) * 100:+6.2f}%")
