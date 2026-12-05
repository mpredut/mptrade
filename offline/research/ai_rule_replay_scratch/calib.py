"""Read-only: does the AI's declared confidence predict the outcome of its own trade plan? Uses the stored plan outcome."""
import json, collections, datetime as dt
P = '/home/predut/mptrade/statedb/orders/auto_order_intents_state.json'
d = json.load(open(P))
items = d.get('intents') if isinstance(d, dict) else d
if isinstance(items, dict):
    items = list(items.values())
ex = [it for it in items if isinstance(it, dict) and it.get('status') == 'EXECUTED' and it.get('decision') in ('BUY', 'SELL')
      and not str(it.get('symbol', '')).endswith('_EQ')]
st = collections.Counter(str(it.get('resolved_plan_status')) for it in ex)
print('executed crypto intents:', len(ex), 'plan outcomes:', dict(st))
def bucket(c):
    return '0.85-0.89' if c < 0.895 else ('0.90-0.91' if c < 0.915 else '0.92+')
for side in ('BUY', 'SELL', 'ALL'):
    print(side)
    tab = collections.defaultdict(collections.Counter)
    for it in ex:
        if side != 'ALL' and it.get('decision') != side:
            continue
        s = str(it.get('resolved_plan_status') or '')
        if s not in ('TARGET_HIT', 'INVALIDATED'):
            continue
        tab[bucket(float(it.get('confidence') or 0))][s] += 1
    for b in ('0.85-0.89', '0.90-0.91', '0.92+'):
        h, i = tab[b]['TARGET_HIT'], tab[b]['INVALIDATED']
        n = h + i
        print(f"  declared {b:9}: resolved n={n:3d}  target hit {h:3d}  invalidated {i:3d}  hit rate {100.0*h/n if n else float('nan'):5.1f}%")
def ts_of(it):
    v = it.get('timestamp')
    return (v / 1000.0 if v > 1e12 else float(v)) if isinstance(v, (int, float)) and v > 0 else 0.0
res = [it for it in ex if str(it.get('resolved_plan_status')) in ('TARGET_HIT', 'INVALIDATED')]
tt = sorted(ts_of(it) for it in res if ts_of(it) > 0)
print('resolved plans span', dt.datetime.fromtimestamp(tt[0]).strftime('%d %b'), 'to', dt.datetime.fromtimestamp(tt[-1]).strftime('%d %b'), 'n', len(tt))
byday = collections.defaultdict(collections.Counter)
for it in res:
    byday[dt.datetime.fromtimestamp(ts_of(it)).strftime('%m-%d')][(it.get('decision'), it.get('resolved_plan_status'))] += 1
for day in sorted(byday):
    c = byday[day]
    print(' ', day, 'BUY hit/inv', c[('BUY', 'TARGET_HIT')], '/', c[('BUY', 'INVALIDATED')], '  SELL hit/inv', c[('SELL', 'TARGET_HIT')], '/', c[('SELL', 'INVALIDATED')])
allts = sorted(ts_of(it) for it in ex if ts_of(it) > 0)
none_recent = sum(1 for it in ex if it.get('resolved_plan_status') is None and ts_of(it) >= tt[0])
print('executed intents since first resolved plan:', sum(1 for t in allts if t >= tt[0]), 'of which without outcome:', none_recent)
