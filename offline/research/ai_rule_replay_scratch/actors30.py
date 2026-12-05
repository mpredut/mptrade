"""33-day actor comparison on crypto fills: price move after each actor's BUYs / SELLs (24h, 72h),
weekly split. Owners from the execution-audit journal (order_events_*.jsonl)."""
import sys, json, glob, bisect, collections, datetime as dt
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
import gprof_replay as G
KL = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/kl/'
K = {s: json.load(open(KL + f'{s}_1h.json')) for s in ('BTCUSDC', 'TAOUSDC', 'ARBUSDC', 'HYPEUSDC')}
KT = {s: [r[0] for r in v] for s, v in K.items()}
def close_at(sym, t_ms):
    i = bisect.bisect_right(KT[sym], t_ms - 3600000) - 1
    return K[sym][i][3] if 0 <= i < len(K[sym]) else None
owner = {}
for f in sorted(glob.glob('/home/predut/mptrade/statedb/orders/order_events_2026-1[12]-*.jsonl')):
    for l in open(f):
        try: e = json.loads(l)
        except Exception: continue
        if e.get('owner'):
            if e.get('vid'): owner[str(e['vid'])] = e['owner']
            if e.get('cid'): owner['cid:' + str(e['cid'])] = e['owner']
T_START = (G.T0 - 31 * 86400) * 1000; now_ms = KT['BTCUSDC'][-1] + 3600000
rows = []
for (sym, side), orders in G.flat.items():
    if sym not in K: continue
    for o in orders:
        if o['time'] < T_START: continue
        ow = owner.get(o['orderId']) or owner.get('cid:' + o.get('cid', '')) or ('ai_executor' if o.get('cid', '').startswith('AI_') else 'unknown')
        actor = 'AI' if ow == 'ai_executor' else ('MANUAL' if ow == 'manual' else ('BOT' if ow != 'unknown' else 'unknown'))
        px = o['price']; usd = px * o['executedQty']; r = {'t': o['time'], 'sym': sym, 'side': side, 'actor': actor, 'owner': ow, 'usd': usd}
        for h in (24, 72):
            if o['time'] + h * 3600000 <= now_ms:
                c = close_at(sym, o['time'] + h * 3600000 + 3600000)
                if c: r[f'r{h}'] = (c / px - 1) * 100
        r['now'] = (K[sym][-1][3] / px - 1) * 100
        rows.append(r)
print('fills since', dt.datetime.fromtimestamp(T_START / 1000).strftime('%d %b'), ':', len(rows), dict(collections.Counter(r['actor'] for r in rows)))
def line(sel, label):
    for side in ('BUY', 'SELL'):
        s = [r for r in sel if r['side'] == side]
        if not s: continue
        usd = sum(r['usd'] for r in s); out = [f"  {label:22} {side:4} n={len(s):3d} usd={usd:8,.0f}"]
        for h in (24, 72):
            v = [r for r in s if f'r{h}' in r]; u = sum(r['usd'] for r in v)
            if v:
                eff = sum(r['usd'] * r[f'r{h}'] / 100 for r in v) * (1 if side == 'BUY' else -1)
                out.append(f"after {h}h: {sum(r['usd'] * r[f'r{h}'] for r in v) / u:+5.2f}% (effect {eff:+7.0f}$, win {sum(1 for r in v if (r[f'r{h}'] > 0) == (side == 'BUY')) / len(v) * 100:3.0f}%)")
        print(' | '.join(out))
print('\n== whole window (price move after the fill; BUY: + is good, SELL: - is good; "effect" = $ gained by having traded) ==')
for a in ('AI', 'BOT', 'MANUAL'):
    line([r for r in rows if r['actor'] == a], a)
print('\n== by week ==')
wk = lambda r: dt.datetime.fromtimestamp(r['t'] / 1000).strftime('%G-W%V')
for w in sorted({wk(r) for r in rows}):
    first = min(r['t'] for r in rows if wk(r) == w)
    print(f" {w} (from {dt.datetime.fromtimestamp(first / 1000).strftime('%d %b')}) BTC {close_at('BTCUSDC', first + 3600000):,.0f}")
    for a in ('AI', 'BOT'):
        line([r for r in rows if r['actor'] == a and wk(r) == w], a)
print('\n== bots by owner (whole window) ==')
for ow in sorted({r['owner'] for r in rows if r['actor'] == 'BOT'}):
    line([r for r in rows if r['owner'] == ow], ow)

# ---- out-of-sample check of the "underwater add budget" on 33 days of AI BUY fills ----
print('\n== underwater add budget (AI buys only), 33 days: effect measured 72h after each fill ==')
ai = sorted([r for r in rows if r['actor'] == 'AI' and r['side'] == 'BUY'], key=lambda r: r['t'])
for r in ai: r['px'] = None
pxmap = {}
for (sym, side), orders in G.flat.items():
    for o in orders: pxmap[(sym, o['time'])] = o['price']
for r in ai: r['px'] = pxmap[(r['sym'], r['t'])]
def sim(K, underwater_only=True):
    hist = collections.defaultdict(list); kept = []
    for r in ai:
        h = [(t, u, px) for t, u, px in hist[r['sym']] if t > r['t'] - 86400000]
        cost = sum(u for _, u, _ in h); qty = sum(u / px for _, u, px in h)
        under = bool(qty) and r['px'] < cost / qty
        k = r['usd'] if (underwater_only and not under) else max(0.0, min(r['usd'], K - cost))
        kept.append(k / r['usd'])
        if k > 0: hist[r['sym']].append((r['t'], k, r['px']))
    return kept
def eff(kept, h, wsel=None):
    v = [(r, k) for r, k in zip(ai, kept) if f'r{h}' in r and (wsel is None or wk(r) == wsel)]
    return sum(r['usd'] * k for r, k in v), sum(r['usd'] * k * r[f'r{h}'] / 100 for r, k in v), sum(r['usd'] * (1 - k) for r, k in v if r[f'r{h}'] > 0.2), sum(r['usd'] for r, k in v if r[f'r{h}'] > 0.2)
base = [1.0] * len(ai)
for label, kept in (('actual', base), ('budget 15% NAV ($2.6k)', sim(2586)), ('budget 20% NAV ($3.4k)', sim(3448)), ('budget 30% NAV ($5.2k)', sim(5172))):
    u, e, gc, gt = eff(kept, 72)
    wk_s = ' | '.join(f"{w[-3:]}: {eff(kept, 72, w)[1]:+5.0f}" for w in sorted({wk(r) for r in ai}))
    print(f"  {label:24} buys ${u:8,.0f}  72h effect {e:+6.0f}$  good buys cut ${gc:6,.0f} of ${gt:,.0f}   by week -> {wk_s}")

# ---- AI fills by model ----
print('\n== AI fills by LLM model (33 days) ==')
its = {('AI_' + x['intent_id']): x for x in json.load(open('/home/predut/mptrade/statedb/orders/auto_order_intents_state.json'))}
oid2model = {}
for cid, x in its.items():
    oid = str((x.get('execution_payload') or {}).get('orderId') or '')
    if oid: oid2model[oid] = str(x.get('model_used') or 'unknown')
cidmap = {}
for (sym, side), orders in G.flat.items():
    for o in orders: cidmap[(sym, o['time'])] = (o.get('cid', ''), o['orderId'])
def fam(m):
    return 'qwen' if 'qwen' in m else ('gemini' if 'gemini' in m else ('glm' if 'glm' in m else m))
for r in rows:
    if r['actor'] != 'AI': continue
    cid, oid = cidmap[(r['sym'], r['t'])]
    x = its.get(cid); r['model'] = fam(str(x.get('model_used') or 'unknown')) if x else fam(oid2model.get(oid, 'unknown'))
for m in sorted({r.get('model') for r in rows if r['actor'] == 'AI'}):
    sel = [r for r in rows if r['actor'] == 'AI' and r.get('model') == m]
    days = len({dt.datetime.fromtimestamp(r['t'] / 1000).strftime('%m-%d') for r in sel})
    first = dt.datetime.fromtimestamp(min(r['t'] for r in sel) / 1000).strftime('%d %b'); last = dt.datetime.fromtimestamp(max(r['t'] for r in sel) / 1000).strftime('%d %b')
    print(f" model family {m} ({first} .. {last}, {days} active days; BUY usd/day = {sum(r['usd'] for r in sel if r['side']=='BUY')/days:,.0f})")
    line(sel, m)
