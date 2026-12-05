"""Replay the REAL deterministic profit guard (G_PROF, dynamic/strict window logic from order_guard.py)
against the account's historical fills, for every AI BUY/SELL intent of 3-4 Dec."""
import sys, json, collections, datetime as dt
sys.path.insert(0, '/home/predut/mptrade')
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
import order_guard as og
from botcore import profit_diff_pct
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
SNAP = SP + 'snap/'
T0 = 1796248800
# ---- historical filled orders (all actors: bots, AI, manual) ----
orders = collections.defaultdict(dict)   # (sym, side) -> orderId -> agg
for line in open(SNAP + 'acct/cache_trade_binance.jsonl'):
    try: t = json.loads(line)['i']
    except Exception: continue
    side = 'BUY' if t.get('isBuyer') else 'SELL'
    o = orders[(t['symbol'], side)].setdefault(str(t['orderId']), {'orderId': str(t['orderId']), 'q': 0.0, 'usd': 0.0, 'time': 0, 'side': side, 'cid': str(t.get('clientOrderId') or '')})
    q = float(t['qty']); o['q'] += q; o['usd'] += q * float(t['price']); o['time'] = max(o['time'], int(t['time']))
for sym, rows in json.load(open(SNAP + 'acct/cache_trade_hyperliquid.json'))['items'].items():
    for t in rows:
        side = 'BUY' if t.get('side') == 'B' else 'SELL'
        o = orders[(sym, side)].setdefault(str(t['oid']), {'orderId': str(t['oid']), 'q': 0.0, 'usd': 0.0, 'time': 0, 'side': side, 'cid': ''})
        q = float(t['sz']); o['q'] += q; o['usd'] += q * float(t['px']); o['time'] = max(o['time'], int(t['time']))
flat = {k: sorted(({'orderId': o['orderId'], 'price': o['usd'] / o['q'], 'executedQty': o['q'], 'time': o['time'], 'side': o['side'], 'status': 'FILLED', 'cid': o['cid']} for o in v.values() if o['q'] > 0), key=lambda z: z['time']) for k, v in orders.items()}

class HistProvider:
    name = 'binance'
    def __init__(self, t_ms): self.t = t_ms
    def get_orders(self, symbol, side, window_s):
        lo = self.t - window_s * 1000.0
        return [o for o in flat.get((symbol, side), []) if lo <= o['time'] < self.t]

def gprof(symbol, side, px, t_ms, window_h, mode='strict', margin=1.15):
    """Mirror of check_math_profit_reference dynamic branch with an explicit window (hours)."""
    p = HistProvider(t_ms); opp = 'SELL' if side == 'BUY' else 'BUY'
    recent = p.get_orders(symbol, opp, window_h * 3600.0)
    ref = og._resolve_window_ref_from_orders(p, symbol, side, window_h * 3600.0, recent, eff_mode=mode) if recent else None
    if ref is None:
        return True, None, None
    diff = profit_diff_pct(side, px, ref)
    return diff >= margin, ref, diff

if __name__ == '__main__':
    its = [x for x in json.load(open(SNAP + 'auto_order_intents_state.json')) if x.get('timestamp', 0) >= T0 and x.get('venue') in ('binance', 'hyperliquid') and x.get('decision') in ('BUY', 'SELL')]
    its.sort(key=lambda x: x['timestamp'])
    out = []
    for x in its:
        t_ms = int(x['timestamp'] * 1000); side = x['decision']; px = x.get('limit_price') or x.get('requested_price') or x.get('reference_price')
        r = {'iid': x['intent_id'], 't': x['timestamp'], 'sym': x['symbol'], 'side': side, 'px': px, 'conf': x.get('confidence'), 'status': x['status'], 'urg': x.get('urgency'),
             'gi_veto': sorted({g.split(':')[0] for g in (x.get('advisory_guards_overridden') or []) if ':VETO' in g}),
             'gi_any': [g[:60] for g in (x.get('advisory_guards_overridden') or [])]}
        for wh in (8, 24, 72):
            ok, ref, diff = gprof(x['symbol'], side, px, t_ms, wh, mode=('strict' if side == 'BUY' else 'hybrid'))
            r[f'gp{wh}'] = bool(ok); r[f'ref{wh}'] = ref; r[f'diff{wh}'] = diff
        out.append(r)
    json.dump(out, open(SP + 'an/gprof_rows.json', 'w'), default=float)
    lt = lambda t: dt.datetime.fromtimestamp(t).strftime('%d %H:%M')
    print(f"{'time':8} {'sym':8} side conf  {'px':>9} | G_PROF 8h / 24h / 72h (ref72, margin72) | GI vetoes")
    for r in out:
        f = lambda wh: ('ok ' if r[f'gp{wh}'] else 'VETO')
        ref = r['ref72']; d = r['diff72']
        print(f"{lt(r['t'])} {r['sym']:8} {r['side']:4} {r['conf']:.2f} {r['px']:>9.5g} | {f(8)} / {f(24)} / {f(72)} ({'no ref' if ref is None else f'{ref:.5g}, {d:+.2f}%'}) | {','.join(r['gi_veto'])}")
