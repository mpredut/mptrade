"""Read-only: AI intents since the two-lane deploy (2026-12-04 15:50 EET) and annual-low guard blocks."""
import json, time, collections, datetime as dt
P = '/home/predut/mptrade/statedb/orders/auto_order_intents_state.json'
d = json.load(open(P))
items = d.get('intents') if isinstance(d, dict) else d
if isinstance(items, dict):
    items = list(items.values())
def ts_of(it):
    for k in ('ts', 'created_ts', 'created_at', 'timestamp', 'submitted_ts'):
        v = it.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return v / 1000.0 if v > 1e12 else float(v)
    return 0.0
cut = dt.datetime(2026, 12, 4, 15, 50).timestamp()
print('total intents', len(items), '| keys sample', sorted(items[-1].keys())[:60])
recent = [it for it in items if isinstance(it, dict) and ts_of(it) >= cut]
print('since 15:50:', len(recent))
rows = collections.Counter()
for it in recent:
    side = it.get('decision') or it.get('side')
    lane = it.get('guard_lane') or '-'
    gate = it.get('guard_gate_reason') or '-'
    st = it.get('status')
    rows[(side, lane, gate, st)] += 1
for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
    print(f'  {v:3d}  side={k[0]} lane={k[1]} gate={k[2]} status={k[3]}')
print('--- detail (BUY/SELL only)')
for it in sorted(recent, key=ts_of):
    side = it.get('decision') or it.get('side')
    if side not in ('BUY', 'SELL'):
        continue
    t = dt.datetime.fromtimestamp(ts_of(it)).strftime('%H:%M')
    reason = ''
    hist = it.get('history') or []
    for h in hist[::-1]:
        if isinstance(h, dict) and h.get('reason'):
            reason = str(h.get('reason'))[:110]; break
    print(f"  {t} {it.get('symbol'):9} {side:4} {str(it.get('order_type') or ''):6} conf={it.get('confidence')} urg={it.get('urgency')} "
          f"lane={it.get('guard_lane') or '-'} gate={it.get('guard_gate_reason') or '-'} usd={it.get('effective_usd') or it.get('notional_usd')} "
          f"status={it.get('status')} {('| ' + reason) if reason and it.get('status') != 'EXECUTED' else ''}")
print('--- confidence values since deploy:', collections.Counter(str(it.get('confidence')) for it in recent if (it.get('decision') or it.get('side')) in ('BUY', 'SELL')).most_common())
