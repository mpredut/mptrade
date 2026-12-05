"""Read-only: recent Binance fills (all actors), open orders, balances and prices. Writes nothing."""
import json, collections, datetime as dt, time
R = '/home/predut/mptrade/'
def lt(ms): return dt.datetime.fromtimestamp(ms / 1000).strftime('%d %b %H:%M')
orders = collections.OrderedDict()
for line in open(R + 'cachedb/account/cache_trade_binance.jsonl'):
    try: t = json.loads(line)['i']
    except Exception: continue
    k = (t['symbol'], str(t['orderId']))
    o = orders.setdefault(k, {'sym': t['symbol'], 'side': 'BUY' if t.get('isBuyer') else 'SELL', 'q': 0.0, 'usd': 0.0, 'time': 0, 'cid': str(t.get('clientOrderId') or ''), 'maker': t.get('isMaker')})
    q = float(t['qty']); o['q'] += q; o['usd'] += q * float(t['price']); o['time'] = max(o['time'], int(t['time']))
rows = sorted(orders.values(), key=lambda z: z['time'])
cut = (time.time() - 60 * 3600) * 1000
print('== Binance fills, last 60h (aggregated per order) ==')
for o in rows:
    if o['time'] >= cut:
        own = 'AI' if o['cid'].upper().startswith('AI_') else (o['cid'][:14] or '?')
        print(f"  {lt(o['time'])} {o['sym']:9} {o['side']:4} px {o['usd'] / o['q']:>10.6g} qty {o['q']:<12.6g} usd {o['usd']:8.2f}  by {own}")
print('\n== open orders (cache) ==')
oo = json.load(open(R + 'cachedb/account/cache_order_open_binance.json'))
print(json.dumps(oo, indent=1)[:1800])
print('\n== balances (cache) ==')
bal = json.load(open(R + 'cachedb/account/cache_balance_binance.json'))
print(json.dumps(bal, indent=1)[:2400])
