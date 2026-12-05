import json, numpy as np
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
D = json.load(open(SP + 'an/scan.json'))
def stat(rows, cond, h):
    k = f'ret{h}h'
    a = np.array([r[k] for r in rows if k in r and cond(r)]); n_all = sum(1 for r in rows if k in r)
    if len(a) < 20: return f"{'(n<20)':>34}"
    return f"{len(a)/n_all*100:4.0f}% time | mean {a.mean():+5.2f}% win {np.mean(a>0.2)*100:3.0f}%"
cvdp = lambda r: r['cvd'] is not None and r['cvd'] > 0
rules = {
    'baseline (any minute)':                 lambda r: True,
    'cvd>0 AND acc>=0.04':                   lambda r: cvdp(r) and r['acc'] >= 0.04,
    'cvd>0 AND acc>=0':                      lambda r: cvdp(r) and r['acc'] >= 0,
    'cvd imbalance15m >= +10%':              lambda r: r['imb'] is not None and r['imb'] >= 10,
    'cvd imbalance15m >= +20%':              lambda r: r['imb'] is not None and r['imb'] >= 20,
    'spot imbalance 1h >= +5%':              lambda r: r['imb60'] is not None and r['imb60'] >= 5,
    'reclaim AND acc>=0':                    lambda r: r['bt'] == 'LIQUIDITY_SWEEP_RECLAIM' and r['acc'] >= 0,
    'HIGHER_LOW_DOUBLE_BOTTOM':              lambda r: r['bt'] == 'HIGHER_LOW_DOUBLE_BOTTOM',
    'FRESH_6H_LOW_TEST (new low, below)':    lambda r: r['bt'] == 'FRESH_6H_LOW_TEST',
    'no bottom structure flagged':           lambda r: r['bt'] is None,
    'pos_6h >= 50% (upper half of 6h rng)':  lambda r: r['pos6'] is not None and r['pos6'] >= 0.5,
    'pos_6h < 20% (near 6h low)':            lambda r: r['pos6'] is not None and r['pos6'] < 0.2,
}
for sym in ('BTCUSDC', 'ALL'):
    rows = [r for s in D for r in D[s]] if sym == 'ALL' else D[sym]
    print(f"\n== {sym} ==")
    print(f"  {'condition':38} | {'next 1h':^36} | {'next 6h':^36}")
    for name, c in rules.items():
        print(f"  {name:38} | {stat(rows, c, 1):36} | {stat(rows, c, 6):36}")
# by day-part for BTC: baseline 6h forward by 4h block (shows the regime, not the signal, drives outcome)
import datetime as dt
print('\nBTC baseline by 4h block (mean fwd 6h return of a near-spot buy; current-gate open share):')
rows = D['BTCUSDC']
cur_open = lambda r: r['acc'] >= 0.04 or cvdp(r) or r['bt'] == 'LIQUIDITY_SWEEP_RECLAIM'
blk = {}
for r in rows:
    if 'ret6h' not in r: continue
    k = dt.datetime.fromtimestamp(r['t'] / 1000); key = k.strftime('%d ') + f"{(k.hour // 4) * 4:02d}-{(k.hour // 4) * 4 + 4:02d}h"
    blk.setdefault(key, []).append(r)
for key, rr in blk.items():
    a = np.array([r['ret6h'] for r in rr]); o = np.array([cur_open(r) for r in rr]); v1 = np.array([r['acc'] >= 0.04 for r in rr])
    print(f"  {key}: px {rr[0]['px']:.0f}->{rr[-1]['px']:.0f} | all: {a.mean():+5.2f}% | current open {o.mean()*100:3.0f}% of time: {a[o].mean():+5.2f}% | v1 open {v1.mean()*100:3.0f}%: {a[v1].mean():+5.2f}%")
