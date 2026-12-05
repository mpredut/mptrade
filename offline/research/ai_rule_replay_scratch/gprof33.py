"""33 days: would the bots' profit gate (dynamic/strict window) have selected better AI BUY entries?"""
import sys, json, glob, bisect, collections
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
import gprof_replay as G
KL = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/kl/'
K = {s: json.load(open(KL + f'{s}_1h.json')) for s in ('BTCUSDC', 'TAOUSDC', 'ARBUSDC', 'HYPEUSDC')}
KT = {s: [r[0] for r in v] for s, v in K.items()}
def close_after(sym, t_ms, h):
    tgt = t_ms + h * 3600000
    if tgt > KT[sym][-1] + 3600000: return None
    i = bisect.bisect_right(KT[sym], tgt - 3600000) - 1
    return K[sym][i][3] if 0 <= i < len(K[sym]) else None
owner = {}
for f in sorted(glob.glob('/home/predut/mptrade/statedb/orders/order_events_2026-1[12]-*.jsonl')):
    for l in open(f):
        try: e = json.loads(l)
        except Exception: continue
        if e.get('owner') and e.get('vid'): owner[str(e['vid'])] = e['owner']
T_START = (G.T0 - 31 * 86400) * 1000
rows = []
for (sym, side), orders in G.flat.items():
    if sym not in K or side != 'BUY': continue
    for o in orders:
        if o['time'] < T_START: continue
        ow = owner.get(o['orderId']) or ('ai_executor' if o.get('cid', '').startswith('AI_') else 'bot_or_unknown')
        if ow != 'ai_executor': continue
        c = close_after(sym, o['time'], 24)
        if c is None: continue
        r = {'sym': sym, 'usd': o['price'] * o['executedQty'], 'r24': (c / o['price'] - 1) * 100}
        for wh in (24, 72):
            r[f'gp{wh}'] = G.gprof(sym, 'BUY', o['price'], o['time'], wh, mode='strict')[0]
        rows.append(r)
def show(sel, label):
    u = sum(r['usd'] for r in sel)
    if not sel: print(f"  {label:44} none"); return
    print(f"  {label:44} n={len(sel):3d} usd={u:8,.0f}  after 24h {sum(r['usd']*r['r24'] for r in sel)/u:+5.2f}%  right {sum(1 for r in sel if r['r24']>0)/len(sel)*100:3.0f}%  effect {sum(r['usd']*r['r24']/100 for r in sel):+6.0f}$")
print('AI BUY fills with a completed 24h horizon, 2 Nov - 3 Dec:')
show(rows, 'all AI buys')
for wh in (72, 24):
    show([r for r in rows if r[f'gp{wh}']], f'would PASS the profit gate ({wh}h window)')
    show([r for r in rows if not r[f'gp{wh}']], f'would be BLOCKED by the profit gate ({wh}h)')
for s in K:
    show([r for r in rows if r['sym'] == s and r['gp72']], f'{s}: pass (72h)'); show([r for r in rows if r['sym'] == s and not r['gp72']], f'{s}: blocked (72h)')

# weekly robustness + the 3-4 Dec fills (mark-to-now for those without a 24h horizon)
import datetime as dt
print('\nby week (72h window):')
rows2 = []
for (sym, side), orders in G.flat.items():
    if sym not in K or side != 'BUY': continue
    for o in orders:
        if o['time'] < T_START: continue
        ow = owner.get(o['orderId']) or ('ai_executor' if o.get('cid', '').startswith('AI_') else 'x')
        if ow != 'ai_executor': continue
        c = close_after(sym, o['time'], 24)
        r24 = (c / o['price'] - 1) * 100 if c else (K[sym][-1][3] / o['price'] - 1) * 100
        rows2.append({'w': dt.datetime.fromtimestamp(o['time'] / 1000).strftime('%G-W%V'), 'usd': o['price'] * o['executedQty'], 'r24': r24,
                      'gp': G.gprof(sym, 'BUY', o['price'], o['time'], 72, mode='strict')[0]})
for w in sorted({r['w'] for r in rows2}):
    for flag, lab in ((True, 'pass   '), (False, 'blocked')):
        sel = [r for r in rows2 if r['w'] == w and r['gp'] == flag]
        if sel:
            u = sum(r['usd'] for r in sel)
            print(f"  {w} {lab} n={len(sel):3d} usd={u:8,.0f} after 24h (or now) {sum(r['usd']*r['r24'] for r in sel)/u:+5.2f}%  right {sum(1 for r in sel if r['r24']>0)/len(sel)*100:3.0f}%  effect {sum(r['usd']*r['r24']/100 for r in sel):+6.0f}$")
tot_p = [r for r in rows2 if r['gp']]; tot_b = [r for r in rows2 if not r['gp']]
for lab, sel in (('ALL pass', tot_p), ('ALL blocked', tot_b)):
    u = sum(r['usd'] for r in sel); print(f"  {lab:12} n={len(sel):3d} usd={u:8,.0f} {sum(r['usd']*r['r24'] for r in sel)/u:+5.2f}%  right {sum(1 for r in sel if r['r24']>0)/len(sel)*100:3.0f}%  effect {sum(r['usd']*r['r24']/100 for r in sel):+6.0f}$")
