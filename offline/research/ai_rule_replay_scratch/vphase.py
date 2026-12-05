"""Owner's V-dynamics idea for stop-losses: is a stop worth it early in a fall (strong downward acceleration, little speed yet)
and harmful late (high speed, acceleration already braking)? 180 days of 1-minute data, system kinematics formula (5-minute window),
clean baseline (whole-sample mean of the same trailing-24h regime). Read-only research."""
import json, sys, numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
SYMS = ('BTCUSDC', 'TAOUSDC', 'ARBUSDC'); DELAY = int(sys.argv[1]) if len(sys.argv) > 1 else 1
def quad_kin(W):
    n = W.shape[1]; nf = float(n); u = np.arange(n) - 0.5 * (nf - 1.0); v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1; d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    dp = W - W[:, :1]; sc = 100.0 / W[:, 0]
    c1 = sc * (dp @ u) / d1; c2 = sc * (dp @ (u * u - v1)) / d2
    return c1 + c2 * (nf - 1.0), 2.0 * c2
D = {}; HS = (5, 15, 60, 360)
for s in SYMS:
    rows = json.load(open(SP + f'kl180/{s}_1m.json'))
    t = np.array([r[0] for r in rows], dtype=np.int64); c = np.array([r[1] for r in rows], dtype=float)
    keep = np.concatenate(([True], np.diff(t) > 0)); t, c = t[keep], c[keep]; N = len(c); day = t // 86400000
    v = np.full(N, np.nan); a = np.full(N, np.nan); v[5:], a[5:] = quad_kin(swv(c, 6))
    ev = np.full(N, np.nan); ea = np.full(N, np.nan); prev = None
    for dd in np.unique(day):
        m = day == dd
        if prev is not None: ev[m], ea[m] = prev
        if np.isfinite(v[m]).sum() > 600: prev = (np.nanmedian(np.abs(v[m])), np.nanmedian(np.abs(a[m])))
    tr = np.full(N, np.nan); tr[1445:] = (c[5:N - 1440] / c[:N - 1445] - 1.0) * 100.0
    q1, q2 = np.nanpercentile(tr, [33.33, 66.67]); reg = np.where(np.isnan(tr), -1, np.where(tr < q1, 0, np.where(tr < q2, 1, 2)))
    f = {}; e = {}
    for h in HS:
        fh = np.full(N, np.nan); fh[:N - h - DELAY] = (c[h + DELAY:] / c[DELAY:N - h] - 1.0) * 100.0
        eh = np.full(N, np.nan)
        for rg in (0, 1, 2):
            m = (reg == rg) & np.isfinite(fh); eh[m] = fh[m] - fh[m].mean()
        f[h] = fh; e[h] = eh
    mn = np.full(N, np.nan); mn[:N - 16] = (swv(c, 15).min(axis=1)[2:N - 14] / c[1:N - 15] - 1.0) * 100.0   # worst close in the next 15 min
    D[s] = dict(v=v, a=a, ev=ev, ea=ea, day=day, f=f, e=e, mn=mn, reg=reg)
def stat(fn, h, syms=SYMS):
    xs = []; keys = []; raws = []; mns = []
    for i, s in enumerate(syms):
        d = D[s]; m = fn(d) & np.isfinite(d['e'][h]) & np.isfinite(d['ev']) & np.isfinite(d['mn'])
        xs.append(d['e'][h][m]); raws.append(d['f'][h][m]); keys.append(i * 100000 + d['day'][m]); mns.append(d['mn'][m])
    x = np.concatenate(xs); key = np.concatenate(keys); raw = np.concatenate(raws); mnv = np.concatenate(mns)
    if len(x) < 30: return None
    uk, inv = np.unique(key, return_inverse=True); cnt = np.bincount(inv); per = np.bincount(inv, weights=x) / cnt
    w = cnt / cnt.sum(); se = np.sqrt(np.sum((w * (per - x.mean())) ** 2) * len(per) / max(len(per) - 1, 1))
    return len(x), x.mean(), x.mean() / se if se > 0 else np.nan, 100 * np.mean(raw < 0), 100 * np.mean(mnv <= -1.0)
S = [
    ('all minutes', lambda d: np.isfinite(d['v'])),
    ('A start: little speed, strong downward accel (a<=-2x)', lambda d: (np.abs(d['v']) <= d['ev']) & (d['a'] <= -2 * d['ea'])),
    ('A start, extreme (a<=-4x)', lambda d: (np.abs(d['v']) <= d['ev']) & (d['a'] <= -4 * d['ea'])),
    ('B middle: fast fall (v<=-2x), still accelerating', lambda d: (d['v'] <= -2 * d['ev']) & (d['a'] <= -d['ea'])),
    ('B middle, extreme (v<=-4x, a<=-2x)', lambda d: (d['v'] <= -4 * d['ev']) & (d['a'] <= -2 * d['ea'])),
    ('B middle, very extreme (v<=-8x, a<=-4x)', lambda d: (d['v'] <= -8 * d['ev']) & (d['a'] <= -4 * d['ea'])),
    ('C end: fast fall (v<=-2x), braking (a>=+1x)', lambda d: (d['v'] <= -2 * d['ev']) & (d['a'] >= d['ea'])),
    ('C end, extreme (v<=-4x, a>=+2x)', lambda d: (d['v'] <= -4 * d['ev']) & (d['a'] >= 2 * d['ea'])),
    ('T turn: speed back near zero after braking (a>=+4x)', lambda d: (np.abs(d['v']) <= d['ev']) & (d['a'] >= 4 * d['ea'])),
]
tot = stat(S[0][1], 60)[0]
print(f"entry {DELAY} min after the state; excess over the regime baseline (t) at 5m | 15m | 1h | 6h ; share of time ; lower 15m later ; another -1% within 15m")
for lab, fn in S:
    parts = []
    for h in HS:
        st = stat(fn, h); parts.append(f"{st[1]:+.3f}% ({st[2]:+.1f})" if st else 'n/a')
    st = stat(fn, 15)
    print(f"  {lab:54} " + ' | '.join(parts) + (f" ; {100*st[0]/tot:5.2f}% ; {st[3]:3.0f}% ; {st[4]:4.1f}%" if st else ''))
print("\nby symbol, 15m and 1h excess:")
for lab, fn in S[1:]:
    row = []
    for s in SYMS:
        a15 = stat(fn, 15, syms=(s,)); a60 = stat(fn, 60, syms=(s,))
        row.append(f"{s[:3]} {a15[1]:+.3f}/{a60[1]:+.3f} (n={a15[0]})" if a15 and a60 else f"{s[:3]} n/a")
    print(f"  {lab:54} " + ' | '.join(row))

print("\n\n== physics form: time for the fall to stop at the current braking, t_stop = |speed| / acceleration (minutes)")
def tstop(d): return np.where((d['v'] < 0) & (d['a'] > 0), -d['v'] / np.where(d['a'] > 0, d['a'], np.nan), np.nan)
P = [
    ('falling, still accelerating down (a<=0)', lambda d: (d['v'] < 0) & (d['a'] <= 0)),
    ('falling, braking, stop within 5 min', lambda d: tstop(d) <= 5.0),
    ('falling, braking, stop in 5-15 min', lambda d: (tstop(d) > 5.0) & (tstop(d) <= 15.0)),
    ('falling, braking, stop later than 15 min', lambda d: tstop(d) > 15.0),
    ('FAST fall (v<=-2x), still accelerating down', lambda d: (d['v'] <= -2 * d['ev']) & (d['a'] <= 0)),
    ('FAST fall (v<=-2x), braking, stop within 5 min', lambda d: (d['v'] <= -2 * d['ev']) & (tstop(d) <= 5.0)),
    ('FAST fall (v<=-2x), braking, stop in 5-15 min', lambda d: (d['v'] <= -2 * d['ev']) & (tstop(d) > 5.0) & (tstop(d) <= 15.0)),
    ('FAST fall (v<=-2x), braking, stop later than 15 min', lambda d: (d['v'] <= -2 * d['ev']) & (tstop(d) > 15.0)),
    ('VERY FAST fall (v<=-4x), still accelerating down', lambda d: (d['v'] <= -4 * d['ev']) & (d['a'] <= 0)),
    ('VERY FAST fall (v<=-4x), braking, stop within 5 min', lambda d: (d['v'] <= -4 * d['ev']) & (tstop(d) <= 5.0)),
    ('VERY FAST fall (v<=-4x), braking, stop in 5-15 min', lambda d: (d['v'] <= -4 * d['ev']) & (tstop(d) > 5.0) & (tstop(d) <= 15.0)),
]
for lab, fn in P:
    parts = []
    for h in HS:
        st = stat(fn, h); parts.append(f"{st[1]:+.3f}% ({st[2]:+.1f})" if st else 'n/a')
    st = stat(fn, 15)
    print(f"  {lab:52} " + ' | '.join(parts) + (f" ; {100*st[0]/tot:5.2f}% ; lower 15m later {st[3]:3.0f}% ; another -1% in 15m {st[4]:4.1f}%" if st else ''))
