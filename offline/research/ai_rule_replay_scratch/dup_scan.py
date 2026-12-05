"""Read-only: look for duplicated fills created by order replacement (two or more replacement orders of one bot
filled on the same symbol and side within two minutes)."""
import json, glob, collections, datetime as dt
fills = collections.defaultdict(dict)
for f in sorted(glob.glob('/home/predut/mptrade/statedb/orders/order_events_*.jsonl')):
    for l in open(f):
        try: e = json.loads(l)
        except Exception: continue
        if e.get('ev') not in ('RECONCILED_FILLED', 'FILLED') and not (e.get('ev') == 'STATUS' and e.get('vst') == 'FILLED'):
            continue
        cid = str(e.get('cid') or ''); vid = str(e.get('vid') or '')
        if not vid: continue
        t = e.get('ts') or e.get('t') or 0
        t = t / 1000 if t > 1e12 else t
        key = (e.get('v'), e.get('sym'), e.get('side'))
        fills[key].setdefault(vid, {'t': t, 'cid': cid, 'owner': e.get('owner'), 'qty': float(e.get('fq') or e.get('qty') or 0), 'px': float(e.get('avg_px') or e.get('px') or 0)})
n = 0
for key, d in fills.items():
    rows = sorted(d.values(), key=lambda r: r['t'])
    i = 0
    while i < len(rows):
        grp = [rows[i]]
        j = i + 1
        while j < len(rows) and rows[j]['t'] - grp[-1]['t'] <= 120 and rows[j]['owner'] == grp[0]['owner']:
            grp.append(rows[j]); j += 1
        mo = [r for r in grp if r['cid'].startswith('MO_')]
        if len(grp) >= 2 and len(mo) >= 1 and key[2] in ('BUY', 'SELL') and grp[0]['owner'] not in (None, 'ai_executor'):
            n += 1
            usd = sum(r['qty'] * r['px'] for r in grp)
            print(f"{dt.datetime.fromtimestamp(grp[0]['t']):%d %b %H:%M:%S} {key[0]} {key[1]} {key[2]} owner={grp[0]['owner']} orders={len(grp)} total=${usd:,.0f} | " + ' ; '.join(f"{r['cid'][:9]} q={r['qty']:g} @ {r['px']:g}" for r in grp))
        i = j
print('clusters:', n)
