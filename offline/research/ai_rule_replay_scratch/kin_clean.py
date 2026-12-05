"""Clean event test of speed/acceleration states (no same-block baseline).
Baseline = whole-sample mean forward return of minutes in the same ex-ante regime (tercile of the trailing 24h return,
measured up to 5 minutes before the state), per symbol. Under a random walk this excess has mean zero for any past-based state.
A random-walk placebo (shuffled 1-minute returns within each day) is run with the same code to confirm there is no mechanical bias."""
import json, sys, numpy as np, datetime as dt
from numpy.lib.stride_tricks import sliding_window_view as swv
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
KD = sys.argv[1] if len(sys.argv) > 1 else 'kl180'
DELAY = int(sys.argv[2]) if len(sys.argv) > 2 else 1
PLACEBO = len(sys.argv) > 3 and sys.argv[3] == 'placebo'
SYMS = ('BTCUSDC', 'TAOUSDC', 'ARBUSDC'); POW = {'BTCUSDC': 3.0, 'TAOUSDC': 2.0, 'ARBUSDC': 2.0}
HS = (15, 60, 360, 1440)
def quad_kin(W):
    n = W.shape[1]; nf = float(n); u = np.arange(n) - 0.5 * (nf - 1.0); v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1; d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    dp = W - W[:, :1]; sc = 100.0 / W[:, 0]
    c1 = sc * (dp @ u) / d1; c2 = sc * (dp @ (u * u - v1)) / d2
    return c1 + c2 * (nf - 1.0), 2.0 * c2
rng = np.random.default_rng(7)
D = {}
for s in SYMS:
    rows = json.load(open(SP + f'{KD}/{s}_1m.json'))
    t = np.array([r[0] for r in rows], dtype=np.int64); c = np.array([r[1] for r in rows], dtype=float)
    keep = np.concatenate(([True], np.diff(t) > 0)); t, c = t[keep], c[keep]; N = len(c)
    day = t // 86400000
    if PLACEBO:                                    # same returns, order shuffled within each day: no predictability by construction
        r = np.diff(np.log(c)); dd = day[1:]
        for dday in np.unique(dd):
            m = np.flatnonzero(dd == dday); r[m] = rng.permutation(r[m])
        c = np.concatenate(([c[0]], c[0] * np.exp(np.cumsum(r))))
    v = np.full(N, np.nan); a = np.full(N, np.nan); g = np.full(N, np.nan)
    v[5:], a[5:] = quad_kin(swv(c, 6))
    dy = np.diff(swv(c, 5), axis=1); g[4:] = dy @ (np.arange(1, 5, dtype=float) ** POW[s])
    ev = np.full(N, np.nan); ea = np.full(N, np.nan); prev = None
    for dday in np.unique(day):
        m = day == dday
        if prev is not None: ev[m], ea[m] = prev
        if np.isfinite(v[m]).sum() > 600: prev = (np.nanmedian(np.abs(v[m])), np.nanmedian(np.abs(a[m])))
    tr = np.full(N, np.nan); tr[1445:] = (c[5:N - 1440] / c[:N - 1445] - 1.0) * 100.0      # trailing 24h return ending 5 min before t
    q1, q2 = np.nanpercentile(tr, [33.33, 66.67]); reg = np.where(np.isnan(tr), -1, np.where(tr < q1, 0, np.where(tr < q2, 1, 2)))
    f = {}; e = {}
    for h in HS:
        fh = np.full(N, np.nan); fh[:N - h - DELAY] = (c[h + DELAY:] / c[DELAY:N - h] - 1.0) * 100.0
        eh = np.full(N, np.nan)
        for rg in (0, 1, 2):
            m = (reg == rg) & np.isfinite(fh); eh[m] = fh[m] - fh[m].mean()
        f[h] = fh; e[h] = eh
    D[s] = dict(t=t, c=c, v=v, a=a, g=g, ev=ev, ea=ea, day=day, reg=reg, f=f, e=e,
                mon=np.array([dt.datetime.fromtimestamp(x / 1000, dt.timezone.utc).strftime('%y-%m') for x in t]))
def stat(fn, h, syms=SYMS, extra=None):
    xs = []; keys = []; raws = []
    for i, s in enumerate(syms):
        d = D[s]; m = fn(d) & np.isfinite(d['e'][h]) & np.isfinite(d['v']) & np.isfinite(d['ev'])
        if extra is not None: m &= extra(d)
        xs.append(d['e'][h][m]); raws.append(d['f'][h][m]); keys.append(i * 100000 + d['day'][m])
    x = np.concatenate(xs); key = np.concatenate(keys); raw = np.concatenate(raws)
    if len(x) < 30: return None
    uk, inv = np.unique(key, return_inverse=True); cnt = np.bincount(inv); per = np.bincount(inv, weights=x) / cnt
    w = cnt / cnt.sum(); mean = x.mean()
    se = np.sqrt(np.sum((w * (per - mean)) ** 2) * len(per) / max(len(per) - 1, 1))      # cluster-robust SE of the pooled mean
    return len(x), mean, mean / se if se > 0 else np.nan, 100.0 * np.mean(raw > 0)
STATES = [
    ('all minutes', lambda d: np.isfinite(d['v'])),
    ('fall, accelerating (v<0,a<0)', lambda d: (d['v'] < 0) & (d['a'] < 0)),
    ('fall, braking (v<0,a>0)', lambda d: (d['v'] < 0) & (d['a'] > 0)),
    ('rise, accelerating (v>0,a>0)', lambda d: (d['v'] > 0) & (d['a'] > 0)),
    ('rise, braking (v>0,a<0)', lambda d: (d['v'] > 0) & (d['a'] < 0)),
    ('FAST fall, braking HARD', lambda d: (d['v'] < -d['ev']) & (d['a'] > d['ea'])),
    ('FAST rise, braking HARD', lambda d: (d['v'] > d['ev']) & (d['a'] < -d['ea'])),
    ('FAST fall, still accelerating', lambda d: (d['v'] < -d['ev']) & (d['a'] < -d['ea'])),
    ('FAST rise, still accelerating', lambda d: (d['v'] > d['ev']) & (d['a'] > d['ea'])),
    ('GT_S open (slope>0)', lambda d: d['g'] > 0),
    ('GT_S closed (slope<0)', lambda d: d['g'] < 0),
    ('old accel gate open (a>=0.04)', lambda d: d['a'] >= 0.04),
]
tot = stat(STATES[0][1], 60)[0]
print(f"data {KD}, entry {DELAY} min after the state{' , PLACEBO (shuffled returns)' if PLACEBO else ''}")
print("excess over the regime baseline (t-stat, clustered by symbol-day) at 15m | 1h | 6h | 24h ; share of time")
for lab, fn in STATES:
    parts = []
    for h in HS:
        st = stat(fn, h); parts.append(f"{st[1]:+6.3f}% (t={st[2]:+5.1f})" if st else '   n/a   ')
    st = stat(fn, 60)
    print(f"  {lab:32} " + ' | '.join(parts) + f" ; {100.0*st[0]/tot:5.1f}%")
if not PLACEBO:
    print("\n6h excess by ex-ante regime (trailing 24h return tercile) and by symbol")
    for lab, fn in STATES[5:11]:
        row = []
        for nm, rg in (('after down 24h', 0), ('after flat 24h', 1), ('after up 24h', 2)):
            st = stat(fn, 360, extra=lambda d, rg=rg: d['reg'] == rg); row.append(f"{nm} {st[1]:+.3f} (t={st[2]:+.1f})" if st else f"{nm} n/a")
        for s in SYMS:
            st = stat(fn, 360, syms=(s,)); row.append(f"{s[:3]} {st[1]:+.3f} (t={st[2]:+.1f})" if st else f"{s[:3]} n/a")
        print(f"  {lab:30} " + ' | '.join(row))
    months = sorted(set(D['BTCUSDC']['mon']))
    print("\n6h excess by calendar month")
    print('  ' + ' ' * 30 + ' '.join(f"{m:>13}" for m in months))
    for lab, fn in STATES[5:11]:
        row = []
        for mth in months:
            st = stat(fn, 360, extra=lambda d, mth=mth: d['mon'] == mth); row.append(f"{st[1]:+.3f}({st[2]:+.1f})" if st else 'n/a')
        print(f"  {lab:30} " + ' '.join(f"{x:>13}" for x in row))
if not PLACEBO:
    print("\n1h excess by symbol and by regime, for the fall states and GT_S")
    for lab, fn in (STATES[5], STATES[2], STATES[9], STATES[10]):
        row = []
        for s in SYMS:
            st = stat(fn, 60, syms=(s,)); row.append(f"{s[:3]} {st[1]:+.3f} (t={st[2]:+.1f}, n={st[0]})")
        for nm, rg in (('down', 0), ('flat', 1), ('up', 2)):
            st = stat(fn, 60, extra=lambda d, rg=rg: d['reg'] == rg); row.append(f"{nm} {st[1]:+.3f} (t={st[2]:+.1f})")
        print(f"  {lab:30} " + ' | '.join(row))
    ep = 0
    for s in SYMS:
        m = STATES[5][1](D[s]) & np.isfinite(D[s]['ev']); ep += int(np.sum(m[1:] & ~m[:-1]))
    print(f"  episodes of 'FAST fall, braking HARD': {ep} = {ep/len(np.unique(D['BTCUSDC']['day']))/3:.1f} per day per symbol")
