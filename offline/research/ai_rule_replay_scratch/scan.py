"""Minute-by-minute spectrum 3-4 Dec: what would each gate rule say for a hypothetical near-spot BUY,
and what did the price do over the next 1h / 6h?"""
import sys, json
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
from lib2 import *
T0 = 1796248800 * 1000
S = {s: Sym(s) for s in VENUE}
out = {}
for sym, s in S.items():
    end = int(s.k_t[-1])
    rows = []
    for t in range(T0, end, 60000):
        a = s.accel(t)
        if not a or a[2] != '1s':
            continue
        f = s.flow(t); f60 = s.flow(t, 60.0); bt, bi = s.bottom(t); px = s.px_at(t)
        r = {'t': t, 'px': px, 'acc': a[1], 'vel': a[0], 'cvd': f[0] if f else None, 'imb': f[0] / f[1] * 100 if f and f[1] else None,
             'imb60': f60[0] / f60[1] * 100 if f60 and f60[1] else None, 'bt': bt, 'pos6': bi.get('pos6'), 'dd24': bi.get('dd24')}
        for h in (1, 6):
            o = s.fwd(t, h)
            if o and o[3]:
                r[f'ret{h}h'] = (o[0] / px - 1) * 100; r[f'mae{h}h'] = (o[1] / px - 1) * 100
        rows.append(r)
    out[sym] = rows
    print(sym, len(rows), 'minutes; with ret6h:', sum(1 for r in rows if 'ret6h' in r))
json.dump(out, open(SP + 'an/scan.json', 'w'), default=float)
