"""Read-only: confidence histogram of AI crypto orders, annual-low guard blocks, and the two override fills."""
import json, collections, datetime as dt
P = '/home/predut/mptrade/statedb/orders/auto_order_intents_state.json'
d = json.load(open(P))
items = d.get('intents') if isinstance(d, dict) else d
if isinstance(items, dict):
    items = list(items.values())
def ts_of(it):
    v = it.get('timestamp')
    if isinstance(v, (int, float)) and v > 0:
        return v / 1000.0 if v > 1e12 else float(v)
    return 0.0
crypto = [it for it in items if isinstance(it, dict) and (it.get('decision') in ('BUY', 'SELL')) and not str(it.get('symbol', '')).endswith('_EQ')]
ts = [ts_of(it) for it in crypto if ts_of(it) > 0]
print('crypto BUY/SELL intents:', len(crypto), 'from', dt.datetime.fromtimestamp(min(ts)).strftime('%d %b %H:%M'), 'to', dt.datetime.fromtimestamp(max(ts)).strftime('%d %b %H:%M'))
for side in ('BUY', 'SELL'):
    c = collections.Counter(round(float(it.get('confidence') or 0), 2) for it in crypto if it.get('decision') == side)
    tot = sum(c.values())
    print(side, 'n=%d' % tot, ' '.join(f"{k:.2f}:{v}" for k, v in sorted(c.items())))
# market orders (min conf 0.90) and annual-low blocks
mk = collections.Counter(round(float(it.get('confidence') or 0), 2) for it in crypto if str(it.get('order_type')).upper() == 'MARKET')
print('MARKET orders conf:', ' '.join(f"{k:.2f}:{v}" for k, v in sorted(mk.items())))
blk = collections.Counter()
for it in items:
    if not isinstance(it, dict):
        continue
    txt = json.dumps(it.get('history') or [])[:20000] + str(it.get('blocked_reason') or '') + str(it.get('reason') or '')
    for key in ('ai_annual_low_panic_sell_guard', 'ai_guard_lane(', 'ai_risk_budget', 'ai_buy_kinematic_gate', 'ai_ping_pong', 'ai_daily_buy', 'ai_target_ev', 'ai_hourly_replace'):
        if key in txt:
            blk[key] += 1
print('intents whose history mentions a guard reason:', dict(blk))
for it in items:
    if isinstance(it, dict) and it.get('guard_lane') == 'override':
        ep = it.get('execution_payload') or {}
        print('override:', dt.datetime.fromtimestamp(ts_of(it)).strftime('%H:%M'), it.get('symbol'), it.get('decision'), 'conf', it.get('confidence'),
              'fill_px', ep.get('avg_price') or ep.get('price') or ep.get('avgPrice') or it.get('fill_price') or it.get('requested_price'),
              'qty', ep.get('executedQty') or ep.get('executed_qty') or ep.get('qty'), 'ref', it.get('reference_price'))
