"""Speed/acceleration states on N days of 1-minute data: per month, by market direction, plus the queue simulation.
Thresholds for 'fast' and 'hard' adapt to the previous day's median |speed| and |acceleration| (no look-ahead)."""
import json, sys, numpy as np, datetime as dt
from numpy.lib.stride_tricks import sliding_window_view as swv
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
KD = sys.argv[1] if len(sys.argv) > 1 else 'kl33'
SYMS = ('BTCUSDC', 'TAOUSDC', 'ARBUSDC'); POW = {'BTCUSDC': 3.0, 'TAOUSDC': 2.0, 'ARBUSDC': 2.0}
def quad_kin(W):
    n = W.shape[1]; nf = float(n); u = np.arange(n) - 0.5 * (nf - 1.0); v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1; d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    dp = W - W[:, :1]; sc = 100.0 / W[:, 0]
    c1 = sc * (dp @ u) / d1; c2 = sc * (dp @ (u * u - v1)) / d2
    return c1 + c2 * (nf - 1.0), 2.0 * c2
D = {}
for s in SYMS:
    rows = json.load(open(SP + f'{KD}/{s}_1m.json'))
    t = np.array([r[0] for r in rows], dtype=np.int64); c = np.array([r[1] for r in rows], dtype=float); N = len(c)
    keep = np.concatenate(([True], np.diff(t) > 0)); t, c = t[keep], c[keep]; N = len(c)
    v = np.full(N, np.nan); a = np.full(N, np.nan); g = np.full(N, np.nan)
    v[5:], a[5:] = quad_kin(swv(c, 6))
    dy = np.diff(swv(c, 5), axis=1); g[4:] = dy @ (np.arange(1, 5, dtype=float) ** POW[s])
    gap = np.zeros(N, dtype=bool); bad = np.flatnonzero(np.diff(t) != 60000) + 1
    for b in bad: gap[b:b + 6] = True                       # windows that span a data gap are not valid
    v[gap] = np.nan; a[gap] = np.nan; g[gap] = np.nan
    day = t // 86400000
    ev = np.full(N, np.nan); ea = np.full(N, np.nan); prev = None
    for dday in np.unique(day):
        m = day == dday
        if prev is not None: ev[m], ea[m] = prev
        if np.isfinite(v[m]).sum() > 600: prev = (np.nanmedian(np.abs(v[m])), np.nanmedian(np.abs(a[m])))
    upday = np.zeros(N, dtype=bool)
    for dday in np.unique(day):
        m = np.flatnonzero(day == dday); upday[m] = c[m[-1]] > c[m[0]]
    D[s] = dict(t=t, c=c, v=v, a=a, g=g, ev=ev, ea=ea, day=day, upday=upday, mon=np.array([dt.datetime.utcfromtimestamp(x / 1000).strftime('%y-%m') for x in t[::1440]]).repeat(1440)[:N])
    print(f"{s}: {N} minutes, {dt.datetime.utcfromtimestamp(t[0]/1000):%d %b %Y} -> {dt.datetime.utcfromtimestamp(t[-1]/1000):%d %b %Y}, price {c[0]:.6g} -> {c[-1]:.6g} ({(c[-1]/c[0]-1)*100:+.0f}%), gaps {len(bad)}")

DELAY = int(sys.argv[2]) if len(sys.argv) > 2 else 1
def table(hs=(60, 360, 1440)):
    out = {}
    for s in SYMS:
        d = D[s]; c = d['c']; N = len(c); blk = d['t'] // (4 * 3600000)
        ub, inv = np.unique(blk, return_inverse=True)
        for h in hs:
            f = np.full(N, np.nan); f[:N - h - DELAY] = (c[h + DELAY:] / c[DELAY:N - h] - 1.0) * 100.0
            ok = np.isfinite(f); sums = np.bincount(inv[ok], weights=f[ok], minlength=len(ub)); cnt = np.bincount(inv[ok], minlength=len(ub))
            bm = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)[inv]
            out[(s, h)] = (f, f - bm)
    return out
T = table()
def stat(fn, h, syms=SYMS, extra=None):
    dm_all = []; raw_all = []; keys = []
    for i, s in enumerate(syms):
        d = D[s]; f, dm = T[(s, h)]
        m = fn(d) & np.isfinite(dm) & np.isfinite(d['v']) & np.isfinite(d['g']) & np.isfinite(d['ev'])
        if extra is not None: m &= extra(d)
        dm_all.append(dm[m]); raw_all.append(f[m]); keys.append(i * 100000 + d['day'][m])
    dm = np.concatenate(dm_all); raw = np.concatenate(raw_all); key = np.concatenate(keys)
    if len(dm) < 30: return None
    uk, inv = np.unique(key, return_inverse=True); per = np.bincount(inv, weights=dm) / np.bincount(inv)
    se = per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 2 else np.nan
    return len(dm), raw.mean(), dm.mean(), dm.mean() / se, 100.0 * np.mean(raw > 0)
STATES = [
    ('all minutes', lambda d: np.isfinite(d['v'])),
    ('fall, accelerating (v<0,a<0)', lambda d: (d['v'] < 0) & (d['a'] < 0)),
    ('fall, braking (v<0,a>0)', lambda d: (d['v'] < 0) & (d['a'] > 0)),
    ('rise, accelerating (v>0,a>0)', lambda d: (d['v'] > 0) & (d['a'] > 0)),
    ('rise, braking (v>0,a<0)', lambda d: (d['v'] > 0) & (d['a'] < 0)),
    ('FAST fall, braking HARD', lambda d: (d['v'] < -d['ev']) & (d['a'] > d['ea'])),
    ('FAST rise, braking HARD', lambda d: (d['v'] > d['ev']) & (d['a'] < -d['ea'])),
    ('GT_S open (slope>0)', lambda d: d['g'] > 0),
    ('GT_S closed (slope<0)', lambda d: d['g'] < 0),
    ('old accel gate open (a>=0.04)', lambda d: d['a'] >= 0.04),
]
tot = stat(STATES[0][1], 60)[0]
print(f"\n== entry {DELAY} min after the state: mean vs the same 4h block (t-stat) at 1h | 6h | 24h ; share of time ; raw share with higher price after 24h")
for lab, fn in STATES:
    parts = []
    for h in (60, 360, 1440):
        st = stat(fn, h); parts.append(f"{st[2]:+6.3f}% (t={st[3]:+5.1f})")
    st = stat(fn, 60); st24 = stat(fn, 1440)
    print(f"  {lab:32} " + ' | '.join(parts) + f" ; {100.0*st[0]/tot:5.1f}% ; up24h {st24[4]:.0f}%")
print("\n== 6h horizon, by market direction of the day (symbol closed the UTC day higher / lower) and by symbol")
for lab, fn in STATES[5:]:
    row = []
    for nm, ex in (('up days', lambda d: d['upday']), ('down days', lambda d: ~d['upday'])):
        st = stat(fn, 360, extra=ex); row.append(f"{nm} {st[2]:+.3f} (t={st[3]:+.1f})" if st else f"{nm} n/a")
    for s in SYMS:
        st = stat(fn, 360, syms=(s,)); row.append(f"{s[:3]} {st[2]:+.3f} (t={st[3]:+.1f})" if st else f"{s[:3]} n/a")
    print(f"  {lab:32} " + ' | '.join(row))
print("\n== 6h horizon by calendar month (mean vs block; t)")
months = sorted(set(D['BTCUSDC']['mon']))
print('  ' + ' ' * 32 + ' '.join(f"{m:>14}" for m in months))
for lab, fn in STATES[5:]:
    row = []
    for mth in months:
        st = stat(fn, 360, extra=lambda d, mth=mth: d['mon'] == mth); row.append(f"{st[2]:+.3f}({st[3]:+.1f})" if st else 'n/a')
    print(f"  {lab:32} " + ' '.join(f"{x:>14}" for x in row))
ep = 0
for s in SYMS:
    m = STATES[5][1](D[s]) & np.isfinite(D[s]['ev']); ep += int(np.sum(m[1:] & ~m[:-1]))
ndays = len(np.unique(D['BTCUSDC']['day']))
print(f"\n  'FAST fall, braking HARD': {ep} episodes over {ndays} days and 3 symbols = {ep/ndays/3:.1f} per day per symbol")

print("\n== queue simulation (BUY wanted while GT_S says wait; retry every 5 min; place when slope>0 and price<=p0*1.002); mark 24h after TTL end")
for ttl in (5, 15, 60, 360):
    A = dict(n=0, fill=0, wait=[], impr=[], q=[], i=[], ip=[], im=[])
    for s in SYMS:
        d = D[s]; c = d['c']; g = d['g']; N = len(c)
        idx = np.flatnonzero((g < 0) & np.isfinite(d['v'])); idx = idx[idx + ttl + 1441 < N][::3]; mark = idx + ttl + 1440
        filled = np.zeros(len(idx), dtype=bool); fpx = np.ones(len(idx)); wt = np.zeros(len(idx))
        for k in range(5, ttl + 1, 5):
            j = idx + k; ok = (~filled) & (g[j] > 0) & (c[j] <= c[idx] * 1.002)
            fpx[ok] = c[j][ok]; wt[ok] = k; filled |= ok
        pi = (c[mark] / c[idx + 1] - 1.0) * 100.0; pq = np.where(filled, (c[mark] / fpx - 1.0) * 100.0, 0.0)
        A['n'] += len(idx); A['fill'] += int(filled.sum()); A['wait'].append(wt[filled]); A['impr'].append((1.0 - fpx[filled] / c[idx][filled]) * 100.0)
        A['q'].append(pq); A['i'].append(pi); A['ip'].append(pi[filled]); A['im'].append(pi[~filled])
    cat = lambda k: np.concatenate(A[k])
    print(f"  wait up to {ttl:4d} min: placed {100.0*A['fill']/A['n']:5.1f}% | median wait {np.median(cat('wait')):3.0f} min | price {cat('impr').mean():+.3f}% better | per decision: queue {cat('q').mean():+.3f}% vs immediate {cat('i').mean():+.3f}% | "
          f"immediate result of those placed {cat('ip').mean():+.3f}% vs of those never placed {cat('im').mean():+.3f}%")
