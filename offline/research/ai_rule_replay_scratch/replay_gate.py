# Replay today's BTC AI BUY intents through the new kinematic gate + RR 1.0 floor.
import json,sys,bisect,datetime as dt
sys.path.insert(0,'.')
from intelligence.sentiment.evaluators.price_series_evaluator import compute_series_kinematics
from providers.ai_survival_guard import evaluate_ai_buy_kinematic_guard, evaluate_ai_target_ev_guard
R='/home/predut/mptrade/'
d=json.load(open(R+'statedb/orders/auto_order_intents_state.json'))
px=[]
for l in open(R+'cachedb/prices/cache_24_price_BTCUSDC.jsonl'):
    try: px.append(json.loads(l)['i'])
    except Exception: pass
ts=[p[0] for p in px]
fills={}
for l in open(R+'cachedb/account/cache_trade_binance.jsonl'):
    try: t=json.loads(l)['i']
    except Exception: continue
    if t.get('symbol')=='BTCUSDC' and t.get('isBuyer'): c=str(t.get('clientOrderId')); fills.setdefault(c,0.0); fills[c]+=float(t['qty'])*float(t['price'])
for x in sorted(d,key=lambda x:x.get('timestamp',0)):
    if x.get('symbol')!='BTCUSDC' or x.get('decision')!='BUY' or x.get('timestamp',0)<1796256000: continue
    t=x['timestamp']; i=bisect.bisect_right(ts,t*1000)
    if i==0: acc=None; note='(no 1s data)'
    else: acc=compute_series_kinematics(px[max(0,i-400):i]).get('accel_5m_pct_min2'); note=''
    lim=x.get('limit_price') or x.get('reference_price'); spot=x.get('reference_price')
    k_ok,k_r,_=evaluate_ai_buy_kinematic_guard(decision='BUY',symbol='BTCUSDC',venue='binance',price=lim,spot_price=spot,accel_5m=acc,min_accel_5m=0.04,deep_bid_pct=1.0)
    e_ok,e_r,em=evaluate_ai_target_ev_guard(x,decision='BUY',symbol='BTCUSDC',venue='binance',price=lim,target_ev_fee_mult=2.0,min_target_rr=1.0,round_trip_fee_bps=20.0)
    filled=fills.get('AI_'+x['intent_id'],0)
    lt=dt.datetime.utcfromtimestamp(t+7200).strftime('%d %H:%M')
    print(f"{lt} lim={lim:.0f} spot={spot:.0f} acc5m={acc if acc is None else round(acc,4)} filled=${filled:.0f} -> KIN={'ok' if k_ok else 'BLOCK'} RR={em.get('reward_risk_ratio')} {'ok' if e_ok else 'BLOCK'} {note}")
