"""Who traded what on 3-4 Dec (crypto), and how did each actor's fills do afterwards?"""
import sys, json, collections, datetime as dt
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
import gprof_replay as G
from lib2 import Sym, VENUE
S = {s: Sym(s) for s in VENUE}
owner = {}
for f in ('statedb/orders/order_events_2026-12-02.jsonl', 'statedb/orders/order_events_2026-12-03.jsonl', 'statedb/orders/order_events_2026-12-04.jsonl'):
    for l in open('/home/predut/mptrade/' + f):
        try: e = json.loads(l)
        except Exception: continue
        if e.get('vid') and e.get('owner'): owner[str(e['vid'])] = e['owner']
        if e.get('cid') and e.get('owner'): owner['cid:' + str(e['cid'])] = e['owner']
rows = []
for (sym, side), orders in G.flat.items():
    if sym not in S: continue
    for o in orders:
        if o['time'] < G.T0 * 1000: continue
        ow = owner.get(o['orderId']) or owner.get('cid:' + o.get('cid', '')) or ('ai_executor' if o.get('cid', '').startswith('AI_') else 'unknown')
        s = S[sym]; px = o['price']; usd = px * o['executedQty']
        f6 = s.fwd(o['time'], 6); now = (s.k_c[-1] / px - 1) * 100
        rows.append({'t': o['time'] / 1000, 'sym': sym, 'side': side, 'owner': ow, 'px': px, 'usd': usd, 'ret6h': (f6[0] / px - 1) * 100 if f6 else now, 'now': now})
agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
for r in rows:
    a = agg[(r['owner'], r['side'])]; a[0] += 1; a[1] += r['usd']; a[2] += r['usd'] * r['ret6h'] / 100; a[3] += r['usd'] * r['now'] / 100
print('3-4 Dec, crypto fills by actor (price move AFTER the fill; for a BUY positive = good, for a SELL negative = good):')
print(f"  {'actor':14} side   n     usd   after6h(usd-weighted)  now(usd-weighted)  P&L-effect now")
for k, a in sorted(agg.items()):
    sign = 1 if k[1] == 'BUY' else -1
    print(f"  {k[0]:14} {k[1]:4} {a[0]:3d} {a[1]:8,.0f}   {a[2]/a[1]*100:+6.2f}%              {a[3]/a[1]*100:+6.2f}%          {sign*a[3]:+7.0f}")
json.dump(rows, open(G.SP + 'an/actor_rows.json', 'w'))
# churn: bot SELL followed by AI BUY on the same symbol within 2h at a higher price
print('\nAI re-buys after a bot/manual SELL of the same symbol (within 2h):')
sells = sorted([r for r in rows if r['side'] == 'SELL' and r['owner'] != 'ai_executor'], key=lambda r: r['t'])
buys = sorted([r for r in rows if r['side'] == 'BUY' and r['owner'] == 'ai_executor'], key=lambda r: r['t'])
n = up = 0; usd = 0.0
for b in buys:
    prev = [s for s in sells if s['sym'] == b['sym'] and 0 < b['t'] - s['t'] <= 7200]
    if prev:
        ref = sum(s['px'] * s['usd'] for s in prev) / sum(s['usd'] for s in prev)
        n += 1; usd += b['usd']; up += b['px'] > ref
print(f"  {n} of {len(buys)} AI buys (${usd:,.0f}) came within 2h after bot/manual sells of that symbol; {up} of them at a HIGHER price than those sells")
