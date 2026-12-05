import sys, json
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
from lib2 import *
rows = json.load(open(SP + 'an/trace_rows.json'))
S = {s: Sym(s) for s in VENUE}
for sym in VENUE:
    rr = [r for r in rows if r['sym'] == sym]; s = S[sym]
    best = None
    out = []
    for lag in range(-10, 200, 5):
        pa, ma = [], []
        for r in rr:
            a = s.accel(int(r['t_prompt'] * 1000) - lag * 1000)
            if a and a[2] == '1s': pa.append(r['acc_5m']); ma.append(a[1])
        pa, ma = np.array(pa), np.array(ma)
        out.append((lag, np.mean(np.abs(pa - ma)), np.corrcoef(pa, ma)[0, 1], np.mean((pa >= 0.04) == (ma >= 0.04))))
    b = min(out, key=lambda x: x[1])
    print(sym, 'best fixed lag=%ds MAE=%.4f corr=%.3f gate-agree=%.0f%%' % (b[0], b[1], b[2], b[3] * 100), '| lag0: MAE=%.4f corr=%.3f' % (out[2][1], out[2][2]))
    # per-row best lag
    bl = []
    for r in rr:
        c = [(abs(s.accel(int(r['t_prompt'] * 1000) - lag * 1000)[1] - r['acc_5m']), lag) for lag in range(0, 180, 2) if s.accel(int(r['t_prompt'] * 1000) - lag * 1000)]
        e, lg = min(c); bl.append((lg, e))
    print('   per-row best lag: median=%ds p90=%ds; residual |err| median=%.4f p90=%.4f' % (np.median([x[0] for x in bl]), np.percentile([x[0] for x in bl], 90), np.median([x[1] for x in bl]), np.percentile([x[1] for x in bl], 90)))
