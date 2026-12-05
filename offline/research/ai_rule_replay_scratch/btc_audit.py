import json, datetime as dt, collections, re, sys
R='/home/predut/mptrade/'
d=json.load(open(R+'statedb/orders/auto_order_intents_state.json'))
it=[x for x in d if x.get('symbol')=='BTCUSDC' and x.get('timestamp',0)>1796256000]
it.sort(key=lambda x:x['timestamp'])
fills=collections.defaultdict(lambda:[0.0,0.0,0])
for line in open(R+'cachedb/account/cache_trade_binance.jsonl'):
    try: t=json.loads(line)['i']
    except Exception: continue
    if t.get('symbol')!='BTCUSDC': continue
    f=fills[str(t.get('clientOrderId'))]; q=float(t['qty']); f[0]+=q; f[1]+=q*float(t['price']); f[2]=max(f[2],t['time'])
bars=json.load(open(R+'cachedb/prices/cache_ohlc_bars_1h_BTCUSDC.json'))['bars']
px1s=[]
for line in open(R+'cachedb/prices/cache_24_price_BTCUSDC.jsonl'):
    try: px1s.append(json.loads(line)['i'])
    except Exception: pass
def path(t0,h):
    t0m=t0*1000; t1=t0m+h*3600e3
    s=[p for ts,p in px1s if t0m<=ts<=t1]
    if s and px1s[0][0]<=t0m: return min(s),max(s),'1s'
    b=[x for x in bars if x[0]+3600e3>t0m and x[0]<=t1]
    return (min(x[3] for x in b),max(x[2] for x in b),'1h') if b else (None,None,'')
def ctx(t0):
    b=[x for x in bars if x[0]<=t0*1000 and x[0]>t0*1000-24*3600e3]
    hi24=max(x[2] for x in b); lo24=min(x[3] for x in b)
    b6=[x for x in b if x[0]>t0*1000-6*3600e3]; 
    return hi24,lo24,min(x[3] for x in b6)
last=px1s[-1][1]
tq=tn=0
for x in it:
    t=x['timestamp']; lt=dt.datetime.utcfromtimestamp(t+7200).strftime('%d %H:%M')
    cid='AI_'+x['intent_id']; f=fills.get(cid)
    fq,fv=(f[0],f[1]) if f else (0,0)
    fp=fv/fq if fq else 0
    ref=x.get('reference_price'); lim=x.get('limit_price')
    hi24,lo24,lo6=ctx(t)
    mn,mx,src=path(t,6)
    inv=x.get('invalidation_px'); tg=x.get('target_px')
    rr=(tg-lim)/(lim-inv) if (inv and tg and lim and lim>inv) else None
    th=x.get('thesis','')
    sig=';'.join(sorted(set(m.group(0) for m in re.finditer(r'(acc_(?:90s|5m|15m)\s*[=<>]*\s*[+-]?[\d.]+|acc_5m\s*[<>]=?\s*0|mk15m\s*[+-]?[\d.]+bp|bottom_6h\w*|higher[- ]low|reclaim\w*|spot[_ ]CVD[^,;.]{0,20}|taker[^,;.]{0,12}|Pos52w\s*[\d.]+%)',th,re.I))))
    if x['decision']=='BUY' and fq: tq+=fq; tn+=fv
    print(f"{lt} {x['decision']:4} {x['status'][:8]:8} conf={x.get('confidence')} ref={ref} lim={lim} not={x.get('suggested_notional_usd')} fill={fq:.4f}@{fp:.0f} | 24hHi={hi24:.0f} off_hi={(ref/hi24-1)*100 if ref else 0:+.1f}% lo6h={lo6:.0f} | next6h min={mn} ({(mn/(fp or lim)-1)*100 if mn else 0:+.1f}%) max={mx} [{src}] | RR={rr and round(rr,2)} inv={inv} tgt={tg} adv={x.get('advisory_guards_overridden') or x.get('scorecard_cooldown_advisory') or ''} model={x.get('model_used')}")
    print('    SIG:',sig[:300])
print('BUY filled qty',round(tq,5),'avg',round(tn/tq) if tq else 0,'cost',round(tn),'last px',last,'uPnL',round(tq*last-tn))
