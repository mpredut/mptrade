"""Robustness of the 33-day kinematic-state test (entry delayed 1-2 minutes, per symbol, per half) and a queue simulation."""
import json, numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
SYMS = ('BTCUSDC', 'TAOUSDC', 'ARBUSDC'); POW = {'BTCUSDC': 3.0, 'TAOUSDC': 2.0, 'ARBUSDC': 2.0}
def quad_kin(W):
    n = W.shape[1]; nf = float(n); u = np.arange(n) - 0.5 * (nf - 1.0); v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1; d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    dp = W - W[:, :1]; sc = 100.0 / W[:, 0]
    c1 = sc * (dp @ u) / d1; c2 = sc * (dp @ (u * u - v1)) / d2
    return c1 + c2 * (nf - 1.0), 2.0 * c2
D = {}
for s in SYMS:
    rows = json.load(open(SP + f'kl33/{s}_1m.json'))
    t = np.array([r[0] for r in rows], dtype=np.int64); c = np.array([r[1] for r in rows], dtype=float); N = len(c)
    v = np.full(N, np.nan); a = np.full(N, np.nan); g = np.full(N, np.nan)
    v[5:], a[5:] = quad_kin(swv(c, 6))
    dy = np.diff(swv(c, 5), axis=1); g[4:] = dy @ (np.arange(1, 5, dtype=float) ** POW[s])
    D[s] = dict(t=t, c=c, v=v, a=a, g=g)
EV, EA = 0.0499, 0.0177

def table(delay, hs=(60, 360, 1440)):
    out = {}
    for s in SYMS:
        d = D[s]; c = d['c']; N = len(c)
        blk = d['t'] // (4 * 3600000); day = d['t'] // 86400000
        for h in hs:
            f = np.full(N, np.nan); f[:N - h - delay] = (c[h + delay:] / c[delay:N - h] - 1.0) * 100.0
            bm = np.full(N, np.nan)
            for b in np.unique(blk):
                m = blk == b
                if np.isfinite(f[m]).any(): bm[m] = np.nanmean(f[m])
            out[(s, h)] = (f, f - bm, day)
    return out

def stat(T, mask_fn, h, syms=SYMS, half=None):
    dm_all = []; raw_all = []; keys = []
    for i, s in enumerate(syms):
        d = D[s]; f, dm, day = T[(s, h)]
        m = mask_fn(d) & np.isfinite(dm) & np.isfinite(d['v']) & np.isfinite(d['g'])
        if half is not None:
            mid = d['t'][len(d['t']) // 2]
            m &= (d['t'] < mid) if half == 0 else (d['t'] >= mid)
        dm_all.append(dm[m]); raw_all.append(f[m]); keys.append(i * 100000 + day[m])
    dm = np.concatenate(dm_all); raw = np.concatenate(raw_all); key = np.concatenate(keys)
    if len(dm) < 30: return None
    uk, inv = np.unique(key, return_inverse=True); per = np.bincount(inv, weights=dm) / np.bincount(inv)
    se = per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 2 else np.nan
    return len(dm), raw.mean(), dm.mean(), dm.mean() / se, 100.0 * np.mean(raw > 0)

STATES = [
    ('GT_S open (slope>0)', lambda d: d['g'] > 0),
    ('GT_S closed (slope<0)', lambda d: d['g'] < 0),
    ('fast fall, braking hard', lambda d: (d['v'] < -EV) & (d['a'] > EA)),
    ('fast rise, braking hard', lambda d: (d['v'] > EV) & (d['a'] < -EA)),
    ('old accel gate open (a>=0.04)', lambda d: d['a'] >= 0.04),
    ('all minutes', lambda d: np.isfinite(d['v'])),
]
for delay in (0, 1, 2, 5):
    T = table(delay)
    print(f"\n== entry {delay} min after the state is observed: mean vs same 4h block (t) at 1h | 6h | 24h ; n ; raw share of positive 24h")
    for lab, fn in STATES:
        parts = []
        for h in (60, 360, 1440):
            st = stat(T, fn, h); parts.append(f"{st[2]:+6.3f}% (t={st[3]:+5.1f})")
        st = stat(T, fn, 1440)
        print(f"  {lab:32} " + ' | '.join(parts) + f" ; n={st[0]:6d} ; up24h {st[4]:.0f}%")
T = table(1)
print("\n== robustness (entry +1 min), 6h horizon: by symbol and by half of the period")
for lab, fn in STATES[:5]:
    row = []
    for s in SYMS:
        st = stat(T, fn, 360, syms=(s,)); row.append(f"{s[:3]} {st[2]:+.3f}(t={st[3]:+.1f},n={st[0]})" if st else f"{s[:3]} n/a")
    for hf in (0, 1):
        st = stat(T, fn, 360, half=hf); row.append(f"half{hf+1} {st[2]:+.3f}(t={st[3]:+.1f})" if st else 'n/a')
    print(f"  {lab:32} " + ' | '.join(row))
# distinct events for the rare states
for lab, fn in STATES[2:4]:
    ev = 0
    for s in SYMS:
        m = fn(D[s]); ev += int(np.sum(m[1:] & ~m[:-1]))
    print(f"  distinct episodes of '{lab}': {ev} in 33 days over 3 symbols")

print("\n== queue simulation: the AI wants a BUY at p0 while GT_S says wait (slope<0). Retry every 5 min; place when slope>0 and price<=p0*1.002.")
print("   result marked 24h after the fill-or-expiry deadline base (t0+TTL+24h); unfilled = 0. 'immediate' buys at p0 one minute later.")
for ttl in (5, 15, 60, 360, 1440):
    agg = dict(n=0, fill=0, wait=[], impr=[], pnl_q=[], pnl_i=[], pnl_fill_only=[], pnl_missed_i=[])
    for s in SYMS:
        d = D[s]; c = d['c']; g = d['g']; N = len(c)
        idx = np.flatnonzero((g < 0) & np.isfinite(d['v']))
        idx = idx[idx + ttl + 1441 < N][::3]                      # every 3rd deferred minute to limit overlap
        mark = idx + ttl + 1440
        filled = np.zeros(len(idx), dtype=bool); fpx = np.zeros(len(idx)); wt = np.zeros(len(idx))
        for k in range(5, ttl + 1, 5):
            j = idx + k
            ok = (~filled) & (g[j] > 0) & (c[j] <= c[idx] * 1.002)
            fpx[ok] = c[j][ok]; wt[ok] = k; filled |= ok
        p0 = c[idx + 1]
        pnl_i = (c[mark] / p0 - 1.0) * 100.0
        pnl_q = np.where(filled, (c[mark] / np.where(filled, fpx, 1.0) - 1.0) * 100.0, 0.0)
        agg['n'] += len(idx); agg['fill'] += int(filled.sum()); agg['wait'].append(wt[filled]); agg['impr'].append((1.0 - fpx[filled] / c[idx][filled]) * 100.0)
        agg['pnl_q'].append(pnl_q); agg['pnl_i'].append(pnl_i); agg['pnl_fill_only'].append(pnl_i[filled]); agg['pnl_missed_i'].append(pnl_i[~filled])
    cat = lambda k: np.concatenate(agg[k])
    print(f"  TTL {ttl:5d} min: placed {100.0*agg['fill']/agg['n']:5.1f}% | median wait {np.median(cat('wait')):4.0f} min | price vs p0 {cat('impr').mean():+.3f}% better | "
          f"per decision: queue {cat('pnl_q').mean():+.3f}% vs immediate {cat('pnl_i').mean():+.3f}% | immediate result of the ones placed {cat('pnl_fill_only').mean():+.3f}% vs of the ones never placed {cat('pnl_missed_i').mean() if len(cat('pnl_missed_i')) else float('nan'):+.3f}%")
