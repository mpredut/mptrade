import sys, json, collections, datetime as dt
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
from lib2 import *
T0 = 1796248800  # 2026-12-03 00:00 EET
S = {s: Sym(s) for s in VENUE}
intents = [x for x in json.load(open(SNAP + 'auto_order_intents_state.json'))
           if x.get('symbol') in VENUE and x.get('timestamp', 0) >= T0 and x.get('decision') == 'BUY']
intents.sort(key=lambda x: x['timestamp'])
# fills
bn = collections.defaultdict(list)
for line in open(SNAP + 'acct/cache_trade_binance.jsonl'):
    try: t = json.loads(line)['i']
    except Exception: continue
    if t.get('isBuyer'): bn[str(t.get('clientOrderId'))].append((int(t['time']), float(t['qty']), float(t['price'])))
hl = collections.defaultdict(list)
for sym, rows in json.load(open(SNAP + 'acct/cache_trade_hyperliquid.json'))['items'].items():
    for t in rows:
        if t.get('side') == 'B': hl[str(t.get('oid'))].append((int(t['time']), float(t['sz']), float(t['px'])))
def fills_of(x):
    if x['venue'] == 'binance':
        return bn.get('AI_' + x['intent_id'], [])
    oid = str((x.get('execution_payload') or {}).get('orderId') or '')
    return hl.get(oid, [])
now_ms = int(max(s.k_t[-1] for s in S.values())) + 60000
rows = []
for x in intents:
    s = S[x['symbol']]; t_ms = int(x['timestamp'] * 1000)
    spot = x.get('reference_price') or s.px_at(t_ms); lim = x.get('limit_price') or x.get('requested_price') or spot
    a = s.accel(t_ms); f = s.flow(t_ms)
    rec = {L: bool(s.bottom(t_ms - L * 1000)[0] == 'LIQUIDITY_SWEEP_RECLAIM') for L in (30, 60, 150)}
    acc = a[1] if a else None; cvd = f[0] if f else None
    g1 = gate(lim, spot, acc, None, False, variant='v1'); g2 = gate(lim, spot, acc, cvd, rec[60], variant='current')
    fl = fills_of(x); q = sum(z[1] for z in fl); usd = sum(z[1] * z[2] for z in fl); fpx = usd / q if q else None
    r = {'t': x['timestamp'], 'sym': x['symbol'], 'status': x['status'], 'otype': x.get('order_type'), 'lim': lim, 'spot': spot,
         'off': (spot - lim) / spot * 100, 'acc': acc, 'acc_src': a[2] if a else None, 'cvd': cvd, 'imb': (f[0] / f[1] * 100) if f and f[1] else None,
         'rec': rec, 'v1': g1, 'cur': g2, 'fill_usd': usd, 'fill_px': fpx, 'conf': x.get('confidence'), 'req_usd': x.get('suggested_notional_usd'),
         'cb_reason': x.get('circuit_breaker_reason'), 'kin_adv': x.get('buy_kinematic_advisory'), 'iid': x['intent_id']}
    if q:
        tf = fl[0][0]
        for h in (1, 6):
            o = s.fwd(tf, h)
            if o: r[f'ret{h}h'] = (o[0] / fpx - 1) * 100; r[f'mae{h}h'] = (o[1] / fpx - 1) * 100; r[f'mfe{h}h'] = (o[2] / fpx - 1) * 100; r[f'full{h}h'] = bool(o[3])
        r['mtm'] = float((s.k_c[-1] / fpx - 1) * 100); r['pnl_now'] = float(q * (s.k_c[-1] - fpx))
    rows.append(r)
json.dump(rows, open(SP + 'an/replay_rows.json', 'w'), default=float)
def lt(t): return dt.datetime.fromtimestamp(t).strftime('%d %H:%M')
print(f"{'time':8} {'sym':8} {'st':4} {'lim':>9} {'off%':>6} {'acc5m':>8} {'cvd15m':>10} {'imb%':>6} rec {'fill$':>6} {'ret1h':>6} {'ret6h':>6} {'mae6h':>6} {'mtm%':>6}  v1     current")
for r in rows:
    st = {'EXECUTED': 'EXE', 'REJECTED_AI_CIRCUIT_BREAKER': 'REJ', 'FAILED': 'FAIL'}.get(r['status'], r['status'][:4])
    cv = f"{r['cvd']/1e3:+9.0f}K" if r['cvd'] is not None else '       n/a'
    print(f"{lt(r['t'])} {r['sym']:8} {st:4} {r['lim']:>9.4g} {r['off']:+6.2f} {r['acc'] if r['acc'] is None else round(r['acc'],4):>8} {cv} {r['imb'] if r['imb'] is None else round(r['imb'],1):>6} "
          f"{'Y' if r['rec'][60] else '.'}{'' if r['rec'][30]==r['rec'][60]==r['rec'][150] else '*'}  {r['fill_usd']:>6.0f} "
          f"{r.get('ret1h', float('nan')):+6.1f} {r.get('ret6h', float('nan')):+6.1f} {r.get('mae6h', float('nan')):+6.1f} {r.get('mtm', float('nan')):+6.1f}  "
          f"{'ok' if r['v1'][0] else 'BLOCK':6} {r['cur'][1] if r['cur'][0] else 'BLOCK'}")
