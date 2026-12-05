import sys, json, datetime as dt
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
from lib2 import *
S = {s: Sym(s) for s in VENUE}
rows = json.load(open(SP + 'an/replay_rows.json'))
lt = lambda t: dt.datetime.fromtimestamp(t).strftime('%d %H:%M:%S')

print('--- (1) kline-1s vs 1s-cache accel on the overlap window (Binance symbols) ---')
for sym in ('BTCUSDC', 'TAOUSDC', 'ARBUSDC'):
    s = S[sym]; k = json.load(open(KL + f'{sym}_1s.json'))
    kt = np.asarray([int(r[0]) + 999 for r in k]); kp = np.asarray([float(r[1]) for r in k])
    a_c, a_k = [], []
    for t in range(s.cache_start + 400000, int(kt[-1]) - 1000, 30000):
        ac = s.accel(t)
        i1 = bisect.bisect_right(kt, t); i0 = bisect.bisect_left(kt, t - 300000)
        tt = (kt[i0:i1] - kt[i0]) / 60000.0; p = kp[i0:i1]
        ak = 2 * np.polyfit(tt, (p - p[0]) * (100.0 / p[0]), 2)[0]
        a_c.append(ac[1]); a_k.append(ak)
    a_c, a_k = np.array(a_c), np.array(a_k)
    print(f"  {sym}: n={len(a_c)} corr={np.corrcoef(a_c, a_k)[0,1]:.3f} MAE={np.mean(np.abs(a_c-a_k)):.4f} gate-side agree={np.mean((a_c>=0.04)==(a_k>=0.04)):.0%}")

print('\n--- (2) timing sensitivity of the replayed gate decision for FILLED buys (acc at t-3s .. t+8s) ---')
flips = 0
for r in rows:
    if r['fill_usd'] <= 0: continue
    s = S[r['sym']]; t = int(r['t'] * 1000)
    accs = [s.accel(t + d * 1000) for d in (-3, 0, 2, 4, 6, 8)]
    accs = [a[1] for a in accs if a]
    side = {a >= 0.04 for a in accs}
    if len(side) > 1 and r['v1'][1] != 'deep':
        flips += 1
        print(f"  borderline: {lt(r['t'])} {r['sym']} fill=${r['fill_usd']:.0f} acc range [{min(accs):+.4f}, {max(accs):+.4f}] v1={'ok' if r['v1'][0] else 'BLOCK'} cur={r['cur'][1] if r['cur'][0] else 'BLOCK'}")
print('  borderline fills:', flips, 'of', sum(1 for r in rows if r['fill_usd'] > 0))

print('\n--- (3) live gateway-recorded gate metrics (post-deploy intents) vs replay ---')
its = {x['intent_id']: x for x in json.load(open('/home/predut/mptrade/statedb/orders/auto_order_intents_state.json'))}
for iid, x in its.items():
    m = x.get('buy_kinematic_metrics') or ((x.get('circuit_breaker_metrics') or {}) if 'ai_buy_kinematic_gate' in str(x.get('circuit_breaker_reason')) else None)
    if not m or x.get('symbol') not in S: continue
    s = S[x['symbol']]; t = int(x['timestamp'] * 1000)
    best = min(((abs(s.accel(t + d * 1000)[1] - m['accel_5m']), d) for d in range(-5, 15) if s.accel(t + d * 1000)), default=(None, None))
    f = s.flow(t)
    print(f"  {lt(x['timestamp'])} {x['symbol']} {x['status'][:8]} live: acc={m.get('accel_5m')} cvd={m.get('spot_cvd_15m')} reclaim={m.get('reclaim_confirmed')} off={m.get('limit_offset_pct')}"
          f" | replay@ts: acc={s.accel(t)[1]:+.4f} cvd={f[0]:+.0f} | best acc match at ts{best[1]:+d}s (err {best[0]:.4f})")
