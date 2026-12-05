"""33 days, 1-minute data: do speed/acceleration states (owner's GT_SPEED / GT_ACC idea) predict what the price does next?
Read-only research on public klines. Speed/acceleration use the system's own quadratic-fit formula (5-minute window)."""
import json, sys, numpy as np, collections, datetime as dt
from numpy.lib.stride_tricks import sliding_window_view as swv
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
SYMS = ('BTCUSDC', 'TAOUSDC', 'ARBUSDC')
POW = {'BTCUSDC': 3.0, 'TAOUSDC': 2.0, 'ARBUSDC': 2.0}

def quad_kin(W, dt_min):
    """System formula (pricewindow.calculate_acceleration): velocity %/min at window end, acceleration %/min^2."""
    n = W.shape[1]; nf = float(n)
    u = np.arange(n) - 0.5 * (nf - 1.0)
    v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1
    d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    dp = W - W[:, :1]
    scale = 100.0 / W[:, 0]
    c1 = scale * (dp @ u) / d1
    c2 = scale * (dp @ (u * u - v1)) / d2
    return (c1 + c2 * (nf - 1.0)) / dt_min, (2.0 * c2) / (dt_min * dt_min)

def wols_sign(W, p):
    """Step-WOLS slope sign (GT_S estimator): sum(k^p * dy_k)."""
    dy = np.diff(W, axis=1)
    k = np.arange(1, dy.shape[1] + 1, dtype=float) ** p
    return dy @ k

D = {}
for s in SYMS:
    rows = json.load(open(SP + f'kl33/{s}_1m.json'))
    t = np.array([r[0] for r in rows], dtype=np.int64); c = np.array([r[1] for r in rows], dtype=float)
    N = len(c)
    v = np.full(N, np.nan); a = np.full(N, np.nan); g = np.full(N, np.nan)
    v[5:], a[5:] = quad_kin(swv(c, 6), 1.0)
    g[4:] = wols_sign(swv(c, 5), POW[s])
    D[s] = dict(t=t, c=c, v=v, a=a, g=g)

if 'validate' in sys.argv:
    print('== 1-minute approximation vs 1-second data (3 Dec, 13.7h): sign agreement')
    for s in SYMS:
        r1 = json.load(open(SP + f'kl/{s}_1s.json'))
        t1 = np.array([r[0] for r in r1], dtype=np.int64); c1 = np.array([float(r[1]) for r in r1])
        idx = np.arange(300, len(c1), 60)
        W5 = np.stack([c1[i - 299:i + 1] for i in idx]); v1s, a1s = quad_kin(W5, 1.0 / 60.0)
        Wg = np.stack([c1[i - 222:i + 1] for i in idx]); g1s = wols_sign(Wg, POW[s])
        pos = np.searchsorted(D[s]['t'], t1[idx] - (t1[idx] % 60000) - 60000)   # last fully closed minute before the 1s timestamp
        ok = (pos > 5) & (pos < len(D[s]['c']))
        vm, am, gm = D[s]['v'][pos[ok]], D[s]['a'][pos[ok]], D[s]['g'][pos[ok]]
        def agree(x, y):
            m = (x != 0) & (y != 0) & np.isfinite(x) & np.isfinite(y)
            return 100.0 * np.mean(np.sign(x[m]) == np.sign(y[m])), np.corrcoef(x[m], y[m])[0, 1], int(m.sum())
        print(f"  {s}: speed {agree(v1s[ok], vm)[0]:.0f}% (corr {agree(v1s[ok], vm)[1]:+.2f}) | acceleration {agree(a1s[ok], am)[0]:.0f}% (corr {agree(a1s[ok], am)[1]:+.2f}) | GT_S {agree(g1s[ok], gm)[0]:.0f}%  n={agree(g1s[ok], gm)[2]}")

H = {'15m': 15, '1h': 60, '6h': 360, '24h': 1440}
def fwd(c, h):
    out = np.full(len(c), np.nan); out[:-h] = (c[h:] / c[:-h] - 1.0) * 100.0
    return out
ROWS = []
for s in SYMS:
    d = D[s]
    day = (d['t'] // 86400000)
    blk = (d['t'] // (4 * 3600000))
    rec = dict(sym=np.full(len(d['c']), SYMS.index(s)), day=day, v=d['v'], a=d['a'], g=d['g'])
    for hn, h in H.items():
        f = fwd(d['c'], h)
        bm = np.full(len(f), np.nan)
        for b in np.unique(blk):
            m = blk == b
            if np.isfinite(f[m]).any():
                bm[m] = np.nanmean(f[m])
        rec['f' + hn] = f; rec['d' + hn] = f - bm
    ROWS.append(rec)
R = {k: np.concatenate([r[k] for r in ROWS]) for k in ROWS[0]}
valid = np.isfinite(R['v']) & np.isfinite(R['a']) & np.isfinite(R['g'])

def stat(mask, hn):
    """mean raw, mean block-demeaned, t-stat of demeaned mean clustered by symbol-day, share of minutes."""
    m = mask & valid & np.isfinite(R['f' + hn]) & np.isfinite(R['d' + hn])
    if m.sum() < 50:
        return None
    key = R['sym'][m] * 100000 + R['day'][m]
    dm = R['d' + hn][m]
    uk, inv = np.unique(key, return_inverse=True)
    per = np.bincount(inv, weights=dm) / np.bincount(inv)
    se = per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 2 else np.nan
    return R['f' + hn][m].mean(), dm.mean(), dm.mean() / se if se and se > 0 else np.nan, 100.0 * m.sum() / (valid & np.isfinite(R['f' + hn])).sum(), 100.0 * np.mean(R['f' + hn][m] > 0)

def show(label, mask):
    parts = []
    for hn in H:
        st = stat(mask, hn)
        parts.append('      n/a      ' if st is None else f"{st[0]:+6.3f}% ({st[1]:+6.3f}, t={st[2]:+4.1f})")
    st1 = stat(mask, '1h')
    print(f"  {label:44} {st1[3] if st1 else 0:5.1f}%  " + ' | '.join(parts))

v, a, g = R['v'], R['a'], R['g']
ev = np.nanpercentile(np.abs(v[valid]), 50); ea = np.nanpercentile(np.abs(a[valid]), 50)
print(f"\nmedian |speed| = {ev:.4f} %/min, median |acceleration| = {ea:.4f} %/min^2  (thresholds for small vs large)")
print("\n== forward return after each state: raw mean (mean vs same 4h block, t-stat) at 15m | 1h | 6h | 24h ; first column = share of time")
show('ALL minutes (baseline)', valid)
print(' GT_SPEED x GT_ACC quadrants:')
show('falling, fall accelerating      (v<0,a<0)', (v < 0) & (a < 0))
show('falling, fall braking           (v<0,a>0)', (v < 0) & (a > 0))
show('rising, rise accelerating       (v>0,a>0)', (v > 0) & (a > 0))
show('rising, rise braking            (v>0,a<0)', (v > 0) & (a < 0))
print(' with magnitude (large = above median):')
show('fast fall, accelerating', (v < -ev) & (a < -ea))
show('fast fall, braking hard', (v < -ev) & (a > ea))
show('slow fall, braking hard (turning up?)', (v < 0) & (v >= -ev) & (a > ea))
show('slow rise, accelerating hard (start of rise)', (v > 0) & (v <= ev) & (a > ea))
show('fast rise, accelerating hard', (v > ev) & (a > ea))
show('fast rise, braking hard (rise stalling)', (v > ev) & (a < -ea))
print(' as BUY gates:')
show('GT_S analog open (slope>0)', g > 0)
show('GT_S analog closed (slope<0)', g < 0)
show('old acceleration gate open (a>=0.04)', a >= 0.04)
show('old acceleration gate closed (a<0.04)', a < 0.04)
show('GT_S open AND a>0', (g > 0) & (a > 0))
show('GT_S open AND a<0', (g > 0) & (a < 0))

print("\n== persistence: how long a state lasts (minutes), pooled")
def runs(x):
    x = x.astype(int); ch = np.flatnonzero(np.diff(x) != 0); ln = np.diff(np.concatenate(([0], ch + 1, [len(x)])))
    return ln
for lab, arr in (('speed sign', v), ('acceleration sign', a), ('GT_S analog sign', g)):
    allr = np.concatenate([runs(np.sign(D[s][{'speed sign': 'v', 'acceleration sign': 'a', 'GT_S analog sign': 'g'}[lab]][6:]) > 0) for s in SYMS])
    print(f"  {lab:20} median run {np.median(allr):.0f} min, mean {allr.mean():.1f} min, share of runs <=2 min {100*np.mean(allr<=2):.0f}%, <=5 min {100*np.mean(allr<=5):.0f}%")
for lag in (1, 2, 3, 5, 10):
    cs = []
    for s in SYMS:
        x = D[s]['a'][6:]; cs.append(np.corrcoef(x[:-lag], x[lag:])[0, 1])
    cv = []
    for s in SYMS:
        x = D[s]['v'][6:]; cv.append(np.corrcoef(x[:-lag], x[lag:])[0, 1])
    print(f"  autocorrelation at +{lag:2d} min: acceleration {np.mean(cs):+.2f}, speed {np.mean(cv):+.2f}")
