"""Replay 3-4 Dec BTC AI BUY intents through the CURRENT (origin/main) anti-knife guard.

Inputs reconstructed per intent ts:
- accel_5m: compute_series_kinematics over the 1s price cache (fallback 1m closes)
- spot_cvd_15m: Binance BTCUSDC 1m klines, sum(2*taker_buy_quote - quote_vol) over trailing 15m
- reclaim_confirmed: LIQUIDITY_SWEEP_RECLAIM rule (recent 1h low < prior 6h low and px > prior low,
  meaningful dd, pos_6h <= 0.70) over 1m lows/closes
"""
import json, sys, bisect, glob, datetime as dt
sys.path.insert(0, '.')
from intelligence.sentiment.evaluators.price_series_evaluator import compute_series_kinematics
from providers.ai_survival_guard import evaluate_ai_buy_kinematic_guard

R = '/home/predut/mptrade/'
K = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/klines/'
kl = []
for f in sorted(glob.glob(K + 'k*.json')):
    kl += json.load(open(f))
kl.sort(key=lambda r: r[0])
kts = [r[0] for r in kl]
px1s = []
for l in open(R + 'cachedb/prices/cache_24_price_BTCUSDC.jsonl'):
    try: px1s.append(json.loads(l)['i'])
    except Exception: pass
ts1s = [p[0] for p in px1s]
fills = {}
for l in open(R + 'cachedb/account/cache_trade_binance.jsonl'):
    try: t = json.loads(l)['i']
    except Exception: continue
    if t.get('symbol') == 'BTCUSDC' and t.get('isBuyer'):
        c = str(t.get('clientOrderId')); fills[c] = fills.get(c, 0.0) + float(t['qty']) * float(t['price'])

def bars_closed_before(t_ms, start_ms):
    """1m bars fully closed in [start_ms, t_ms)."""
    i0 = bisect.bisect_left(kts, start_ms); i1 = bisect.bisect_left(kts, t_ms - 60000 + 1)
    return kl[i0:i1]

def spot_cvd_15m(t_ms):
    b = bars_closed_before(t_ms, t_ms - 15 * 60000)
    return sum(2 * float(r[10]) - float(r[7]) for r in b) if b else None

def accel(t_ms):
    i = bisect.bisect_right(ts1s, t_ms)
    if i > 400 and ts1s[0] <= t_ms - 400000:
        return compute_series_kinematics(px1s[i - 400:i]).get('accel_5m_pct_min2'), '1s'
    b = bars_closed_before(t_ms, t_ms - 20 * 60000)
    return compute_series_kinematics([[r[0] + 60000, float(r[4])] for r in b]).get('accel_5m_pct_min2'), '1m'

def reclaim(t_ms, cur):
    b24 = bars_closed_before(t_ms, t_ms - 24 * 3600000)
    prior = bars_closed_before(t_ms - 3600000, t_ms - 6 * 3600000)
    recent = bars_closed_before(t_ms, t_ms - 3600000)
    if not prior or not recent or not b24: return False, None
    h24 = max(float(r[2]) for r in b24); l24 = min(float(r[3]) for r in b24)
    dd24 = (cur / h24 - 1) * 100; pos24 = (cur - l24) / (h24 - l24) * 100 if h24 > l24 else 100
    pl = min(float(r[3]) for r in prior); rl = min(float(r[3]) for r in recent)
    hi6 = max(max(float(r[2]) for r in prior), max(float(r[2]) for r in recent))
    lo6 = min(pl, rl); dd6 = (lo6 / hi6 - 1) * 100; pos6 = (cur - lo6) / (hi6 - lo6) if hi6 > lo6 else 1
    meaningful = dd6 <= -1.45 or (dd6 <= -0.85 and dd24 <= -1.45 and pos24 <= 35)
    ok = meaningful and pos6 <= 0.70 and rl < pl and cur > pl
    return ok, (cur / pl - 1) * 100 if ok else None

d = json.load(open(R + 'statedb/orders/auto_order_intents_state.json'))
rows = []
for x in sorted(d, key=lambda x: x.get('timestamp', 0)):
    if x.get('symbol') != 'BTCUSDC' or x.get('decision') != 'BUY' or x.get('timestamp', 0) < 1796256000: continue
    t = x['timestamp']; t_ms = t * 1000
    spot = x.get('reference_price'); lim = x.get('limit_price') or spot
    acc, src = accel(t_ms); cvd = spot_cvd_15m(t_ms); rc, rc_pct = reclaim(t_ms, spot)
    ok_new, rsn, m = evaluate_ai_buy_kinematic_guard(decision='BUY', symbol='BTCUSDC', venue='binance', price=lim,
        spot_price=spot, accel_5m=acc, spot_cvd_15m=cvd, reclaim_confirmed=rc, min_accel_5m=0.04, deep_bid_pct=1.0)
    ok_old, _, _ = evaluate_ai_buy_kinematic_guard(decision='BUY', symbol='BTCUSDC', venue='binance', price=lim,
        spot_price=spot, accel_5m=acc, min_accel_5m=0.04, deep_bid_pct=1.0)
    why = ('deep' if m.get('deep_bid_exempt') else 'reclaim' if m.get('reclaim_bypass') else
           'cvd>0' if m.get('spot_absorption_exempt') else 'acc_ok' if ok_new else 'BLOCK')
    filled = fills.get('AI_' + x['intent_id'], 0.0)
    # forward outcome: min low over next 6h vs limit
    fw = bars_closed_before(t_ms + 6 * 3600000, t_ms)
    fmin = min(float(r[3]) for r in fw) if fw else None
    lt = dt.datetime.utcfromtimestamp(t + 7200).strftime('%d %H:%M')
    print(f"{lt} lim={lim:>8.0f} off={m['limit_offset_pct']:+5.2f}% acc5m={acc if acc is None else round(acc,4):>8}({src}) "
          f"cvd15m={cvd/1e3 if cvd is not None else float('nan'):>+8.0f}K reclaim={'Y%+.2f%%' % rc_pct if rc else 'N':>8} "
          f"filled=${filled:>5.0f} next6h_min={(fmin/lim-1)*100 if fmin else 0:+5.1f}% | mine={'ok' if ok_old else 'BLOCK':5} current={why}")

print('\n--- near-spot BUYs: spot flow detail (imbalance = cvd15m / spot vol15m) ---')
def flow(t_ms, mins):
    b = bars_closed_before(t_ms, t_ms - mins * 60000)
    return sum(2 * float(r[10]) - float(r[7]) for r in b), sum(float(r[7]) for r in b)
allimb = []
for t in range(kts[0] + 3600000, kts[-1], 60000):
    c, v = flow(t, 15)
    if v: allimb.append(c / v * 100)
s = sorted(allimb); n = len(s)
print(f"30h baseline imbalance15m: p50={s[n//2]:+.1f}% p75={s[3*n//4]:+.1f}% p90={s[9*n//10]:+.1f}% share>0={sum(1 for v in s if v>0)/n:.0%}")
for x in sorted(d, key=lambda x: x.get('timestamp', 0)):
    if x.get('symbol') != 'BTCUSDC' or x.get('decision') != 'BUY' or x.get('timestamp', 0) < 1796256000: continue
    t_ms = x['timestamp'] * 1000; spot = x.get('reference_price'); lim = x.get('limit_price') or spot
    if (spot - lim) / spot * 100 >= 1.0: continue
    c15, v15 = flow(t_ms, 15); c1h, v1h = flow(t_ms, 60)
    fw = bars_closed_before(t_ms + 6 * 3600000, t_ms); fmin = min(float(r[3]) for r in fw)
    lt = dt.datetime.utcfromtimestamp(x['timestamp'] + 7200).strftime('%d %H:%M')
    print(f"{lt} filled=${fills.get('AI_'+x['intent_id'],0):>5.0f} cvd15m={c15/1e3:+7.0f}K imb15m={c15/v15*100:+5.1f}% | cvd1h={c1h/1e6:+6.2f}M imb1h={c1h/v1h*100:+5.1f}% | next6h_min={(fmin/lim-1)*100:+5.1f}%")
