import sys, json, re
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
from lib2 import *
rows = json.load(open(SP + 'an/trace_rows.json'))
S = {s: Sym(s) for s in VENUE}
import collections
res = collections.defaultdict(list)
for r in rows:
    if r['sym'] not in S: continue
    s = S[r['sym']]; t0 = int(r['t_prompt'] * 1000)
    # align: latest time in [t-150s, t+2s] where the 1s price is closest to the prompt price
    i0 = bisect.bisect_left(s.ts, t0 - 150000); i1 = bisect.bisect_right(s.ts, t0 + 2000)
    seg = s.px[i0:i1]; d = np.abs(seg - r['px']) / r['px']
    k = len(d) - 1 - int(np.argmin(d[::-1])); t_al = int(s.ts[i0 + k]); r['lag_s'] = (t0 - t_al) / 1000.0; r['px_err_bp'] = float(d[k] * 1e4)
    a = s.accel(t_al); f = s.flow(t_al); bt, bi = s.bottom(t_al, cur=r['px'])
    r['my_acc'] = a[1] if a else None; r['my_cvd'] = f[0] if f else None; r['my_bottom'] = bt
    pb = r.get('bottom_6h', '')
    r['p_bottom'] = 'LIQUIDITY_SWEEP_RECLAIM' if 'reclaim=' in pb else 'HIGHER_LOW_DOUBLE_BOTTOM' if 'higher_low' in pb else ('FRESH_6H_LOW_TEST' if pb else None)
    m = re.search(r'prior_low=([\d.]+), 1h_low=([\d.]+)', pb)
    if m and bi.get('prior_low'):
        r['pl_err_bp'] = (bi['prior_low'] / float(m.group(1)) - 1) * 1e4; r['rl_err_bp'] = (bi['recent_low'] / float(m.group(2)) - 1) * 1e4
    res[r['sym']].append(r)
for sym, rr in res.items():
    pa = np.array([x['acc_5m'] for x in rr]); ma = np.array([x['my_acc'] for x in rr])
    pc = np.array([x['spot_cvd_15m'] for x in rr]); mc = np.array([x['my_cvd'] for x in rr])
    print(f"\n{sym}: n={len(rr)} align lag median={np.median([x['lag_s'] for x in rr]):.0f}s px_err median={np.median([x['px_err_bp'] for x in rr]):.2f}bp")
    print(f"  acc_5m: corr={np.corrcoef(pa, ma)[0,1]:.3f} MAE={np.mean(np.abs(pa-ma)):.4f} | gate-side agreement (>=0.04): {np.mean((pa>=0.04)==(ma>=0.04)):.0%} | sign agree {np.mean(np.sign(pa)==np.sign(ma)):.0%}")
    print(f"  spot_cvd_15m: corr={np.corrcoef(pc, mc)[0,1]:.3f} sign agree={np.mean((pc>0)==(mc>0)):.0%} median|prompt|=${np.median(np.abs(pc)):,.0f} MAE=${np.mean(np.abs(pc-mc)):,.0f}")
    print(f"  bottom_6h type agree={np.mean([x['p_bottom']==x['my_bottom'] for x in rr]):.0%}  reclaim-flag agree={np.mean([(x['p_bottom']=='LIQUIDITY_SWEEP_RECLAIM')==(x['my_bottom']=='LIQUIDITY_SWEEP_RECLAIM') for x in rr]):.0%}"
          f"  prompt types={dict(collections.Counter(x['p_bottom'] for x in rr))} mine={dict(collections.Counter(x['my_bottom'] for x in rr))}")
    pe = [abs(x['pl_err_bp']) for x in rr if 'pl_err_bp' in x]; re_ = [abs(x['rl_err_bp']) for x in rr if 'rl_err_bp' in x]
    if pe: print(f"  prior_low |err| median={np.median(pe):.1f}bp  1h_low |err| median={np.median(re_):.1f}bp")
json.dump([x for rr in res.values() for x in rr], open(SP + 'an/trace_val.json', 'w'))
