import json, numpy as np
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
D = json.load(open(SP + 'an/scan.json'))
def stat(rows, cond, h):
    k = f'ret{h}h'
    a = np.array([r[k] for r in rows if k in r and cond(r)]); n_all = sum(1 for r in rows if k in r)
    if len(a) == 0: return f"{'-':>32}"
    return f"{len(a)/n_all*100:4.0f}% open | mean {a.mean():+5.2f}% win {np.mean(a>0.2)*100:3.0f}%"
rules = {
    'any time (baseline)':            lambda r: True,
    'acc>=0.04 (v1 gate open)':       lambda r: r['acc'] >= 0.04,
    'acc<0.04  (v1 gate blocked)':    lambda r: r['acc'] < 0.04,
    'spot_cvd_15m>0':                 lambda r: r['cvd'] is not None and r['cvd'] > 0,
    'spot_cvd_15m<=0':                lambda r: r['cvd'] is not None and r['cvd'] <= 0,
    'reclaim (LIQ_SWEEP_RECLAIM)':    lambda r: r['bt'] == 'LIQUIDITY_SWEEP_RECLAIM',
    'CURRENT gate open':              lambda r: r['acc'] >= 0.04 or (r['cvd'] is not None and r['cvd'] > 0) or r['bt'] == 'LIQUIDITY_SWEEP_RECLAIM',
    'CURRENT gate blocked':           lambda r: not (r['acc'] >= 0.04 or (r['cvd'] is not None and r['cvd'] > 0) or r['bt'] == 'LIQUIDITY_SWEEP_RECLAIM'),
}
for sym in list(D) + ['ALL']:
    rows = [r for s in D for r in D[s]] if sym == 'ALL' else D[sym]
    print(f"\n== {sym} (near-spot BUY at each minute, 3 Dec 00:00 -> now; fwd return, 'win' = > +0.2% fees) ==")
    print(f"  {'rule':30} | {'next 1h':^38} | {'next 6h':^38}")
    for name, c in rules.items():
        print(f"  {name:30} | {stat(rows, c, 1):38} | {stat(rows, c, 6):38}")
