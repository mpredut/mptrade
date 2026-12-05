"""Does the pattern seen before the 00:43 cascade (weak but aligned selling while sitting on support) predict drops?
180 days of 5-minute perp data (BTC, TAO, ARB); open interest for the last 30 days. Clean baseline: whole-sample
mean of the same trailing-24h regime tercile. Read-only research."""
import json, numpy as np, datetime as dt
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/fut/'
SYMS = ('BTCUSDT', 'TAOUSDT', 'ARBUSDT')
def roll_sum(x, n):
    c = np.cumsum(np.insert(x, 0, 0.0)); out = np.full(len(x), np.nan); out[n - 1:] = c[n:] - c[:-n]; return out
def roll_min_prev(x, n):
    out = np.full(len(x), np.nan)
    from numpy.lib.stride_tricks import sliding_window_view as swv
    out[n:] = swv(x, n).min(axis=1)[:-1]
    return out
D = {}
for s in SYMS:
    k = np.array(json.load(open(SP + f'{s}_5m.json')), dtype=float)
    t, hi, lo, c, qv, tb = k[:, 0].astype(np.int64), k[:, 1], k[:, 2], k[:, 3], k[:, 4], k[:, 5]
    N = len(c)
    sell = qv - tb
    tr5 = tb / np.where(sell > 0, sell, np.nan)
    tr15 = roll_sum(tb, 3) / roll_sum(sell, 3)
    cvd1h = roll_sum(2 * tb - qv, 12); cvdfrac = cvd1h / roll_sum(qv, 12)
    low6 = roll_min_prev(lo, 72); dist = (c / low6 - 1) * 100
    tr24 = np.full(N, np.nan); tr24[288:] = (c[288:] / c[:-288] - 1) * 100
    q1, q2 = np.nanpercentile(tr24, [33.33, 66.67]); reg = np.where(np.isnan(tr24), -1, np.where(tr24 < q1, 0, np.where(tr24 < q2, 1, 2)))
    oi = dict(json.load(open(SP + f'{s}_oi.json'))); oiv = np.array([oi.get(int(x), np.nan) for x in t])
    oi1h = np.full(N, np.nan); oi1h[12:] = (oiv[12:] / oiv[:-12] - 1) * 100
    def fwd(h):
        o = np.full(N, np.nan); o[:-h] = (c[h:] / c[:-h] - 1) * 100; return o
    from numpy.lib.stride_tricks import sliding_window_view as swv
    dd60 = np.full(N, np.nan); dd60[:N - 12] = (swv(lo, 12).min(axis=1)[1:N - 11] / c[:N - 12] - 1) * 100
    D[s] = dict(t=t, c=c, tr5=tr5, tr15=tr15, cvd1h=cvd1h, cvdfrac=cvdfrac, dist=dist, low6=low6, reg=reg, oi1h=oi1h, day=t // 86400000,
                f30=fwd(6), f60=fwd(12), f6h=fwd(72), f24=fwd(288), dd60=dd60)
    for kf in ('f30', 'f60', 'f6h', 'f24', 'dd60'):
        e = np.full(N, np.nan)
        for rg in (0, 1, 2):
            m = (reg == rg) & np.isfinite(D[s][kf]); e[m] = D[s][kf][m] - D[s][kf][m].mean()
        D[s]['e_' + kf] = e
def stat(s, mask, kf):
    d = D[s]; m = mask & np.isfinite(d['e_' + kf])
    if m.sum() < 20: return None
    x = d['e_' + kf][m]; key = d['day'][m]
    uk, inv = np.unique(key, return_inverse=True); cnt = np.bincount(inv); per = np.bincount(inv, weights=x) / cnt
    w = cnt / cnt.sum(); se = np.sqrt(np.sum((w * (per - x.mean())) ** 2) * len(per) / max(len(per) - 1, 1))
    return x.mean(), x.mean() / se if se > 0 else np.nan, d[kf][m].mean()
def episodes(mask):
    return int(np.sum(mask[1:] & ~mask[:-1]))
def show(s, label, mask):
    d = D[s]; valid = np.isfinite(d['tr15']) & np.isfinite(d['dist']) & (d['reg'] >= 0) & np.isfinite(d['dd60'])
    m = mask & valid
    if m.sum() < 20: print(f"  {label:50} too few"); return
    base_crash = 100 * np.mean(d['dd60'][valid] <= -2.0); crash = 100 * np.mean(d['dd60'][m] <= -2.0)
    parts = []
    for kf in ('f30', 'f60', 'f6h'):
        st = stat(s, m, kf); parts.append(f"{st[0]:+.3f}% (t={st[1]:+.1f})")
    days = len(np.unique(d['day'][valid]))
    print(f"  {label:50} {100*m.sum()/valid.sum():5.1f}% of time, {episodes(m)/days:4.1f} ep/day | excess 30m {parts[0]} 1h {parts[1]} 6h {parts[2]} | drop>=2% within 1h: {crash:4.1f}% (base {base_crash:.1f}%)")
for s in SYMS:
    d = D[s]
    print(f"\n== {s} ({len(d['c'])} bars, {dt.datetime.utcfromtimestamp(d['t'][0]/1000):%d %b} -> {dt.datetime.utcfromtimestamp(d['t'][-1]/1000):%d %b})")
    tr15, tr5, cv, cf, dist, reg, oi1h = d['tr15'], d['tr5'], d['cvd1h'], d['cvdfrac'], d['dist'], d['reg'], d['oi1h']
    show(s, 'all bars', np.ones(len(tr15), dtype=bool))
    show(s, 'down regime (24h return in lowest third)', reg == 0)
    show(s, 'A fragile: taker<1, 1h flow<0, <=1.5% above 6h low', (tr15 < 1.0) & (cv < 0) & (dist >= 0) & (dist <= 1.5))
    show(s, 'A + down regime', (tr15 < 1.0) & (cv < 0) & (dist >= 0) & (dist <= 1.5) & (reg == 0))
    show(s, 'A + open interest falling 1h (last 30 days)', (tr15 < 1.0) & (cv < 0) & (dist >= 0) & (dist <= 1.5) & (oi1h < 0))
    show(s, 'B strong: taker<0.9, 1h flow<-5% of vol, <=1%', (tr15 < 0.9) & (cf < -0.05) & (dist >= 0) & (dist <= 1.0))
    show(s, 'C whale selling: 15m taker ratio < 0.75', tr15 < 0.75)
    show(s, 'C + <=1.5% above 6h low', (tr15 < 0.75) & (dist >= 0) & (dist <= 1.5))
    show(s, 'D break: close below prior 6h low', dist < 0)
    show(s, 'E trigger: break + 5m taker ratio < 0.75', (dist < 0) & (tr5 < 0.75))
    show(s, 'F trigger: break + 15m taker ratio < 0.75', (dist < 0) & (tr15 < 0.75))
# cross-asset: what alts do after the BTC trigger
print("\n== after the BTC trigger (break of the 6h low with 15m taker ratio < 0.75): excess forward return of each symbol")
b = D['BTCUSDT']; trig = (b['dist'] < 0) & (b['tr15'] < 0.75)
first = trig & ~np.concatenate(([False], trig[:-1]))
print(f"  BTC trigger bars {int(trig.sum())}, distinct episodes {int(first.sum())} in {len(np.unique(b['day']))} days")
for s in SYMS:
    d = D[s]; idx = np.searchsorted(d['t'], b['t'][first]); idx = idx[(idx < len(d['t'])) & (d['t'][np.minimum(idx, len(d['t']) - 1)] == b['t'][first][:len(idx)])]
    for kf in ('f30', 'f60', 'f6h', 'f24'):
        x = d['e_' + kf][idx]; x = x[np.isfinite(x)]
        raw = d[kf][idx]; raw = raw[np.isfinite(raw)]
        print(f"    {s} {kf}: excess {x.mean():+.3f}% (se {x.std(ddof=1)/np.sqrt(len(x)):.3f}), raw {raw.mean():+.3f}%, lower afterwards in {100*np.mean(raw<0):.0f}% of episodes, n={len(x)}")

# ---------- second pass: extreme triggers (relative thresholds), and the open-interest variant inside its own 30-day window
print("\n\n===== EXTREME TRIGGERS (thresholds relative to the previous 7 days) =====")
def roll_quantile_prev(x, n, q):
    """Quantile of the previous n values (excluding the current one), computed on a coarse grid for speed."""
    out = np.full(len(x), np.nan)
    step = 12
    for i in range(n, len(x), step):
        w = x[i - n:i]; w = w[np.isfinite(w)]
        if len(w) > n // 2: out[i:i + step] = np.quantile(w, q)
    return out
def report(s, label, m, base_mask=None):
    d = D[s]; valid = np.isfinite(d['dd60']) & np.isfinite(d['f6h']) & (d['reg'] >= 0)
    if base_mask is not None: valid &= base_mask
    m = m & valid
    n = int(m.sum()); ep = episodes(m)
    if n < 8: print(f"  {label:58} n={n} too few"); return
    f30, f60, f6h, dd = d['f30'][m], d['f60'][m], d['f6h'][m], d['dd60'][m]
    b = valid
    print(f"  {label:58} bars={n:5d} episodes={ep:4d} | next 30m {f30.mean():+.2f}% 1h {f60.mean():+.2f}% 6h {f6h.mean():+.2f}% (all: {d['f60'][b].mean():+.3f}% / {d['f6h'][b].mean():+.3f}%) | lower after 1h {100*np.mean(f60<0):3.0f}% | drop>=2% within 1h {100*np.mean(dd<=-2):4.1f}% (all {100*np.mean(d['dd60'][b]<=-2):.1f}%)")
for s in SYMS:
    d = D[s]; c = d['c']
    k = np.array(json.load(open(SP + f'{s}_5m.json')), dtype=float); qv, tb = k[:, 4], k[:, 5]
    cvd15 = roll_sum(2 * tb - qv, 3)
    r15 = np.full(len(c), np.nan); r15[3:] = (c[3:] / c[:-3] - 1) * 100
    q_cvd = roll_quantile_prev(cvd15, 2016, 0.01)        # 1st percentile of the last 7 days
    q_r15 = roll_quantile_prev(r15, 2016, 0.01)
    brk = d['dist'] < 0
    print(f"\n== {s}")
    report(s, 'X1 15m net taker flow below its 7-day 1st percentile', cvd15 < q_cvd)
    report(s, 'X2 X1 + break of the 6h low', (cvd15 < q_cvd) & brk)
    report(s, 'X3 15m price drop below its 7-day 1st percentile', r15 < q_r15)
    report(s, 'X4 X3 + break of the 6h low', (r15 < q_r15) & brk)
    report(s, 'X5 X1 + X3 + break (the 00:43 picture)', (cvd15 < q_cvd) & (r15 < q_r15) & brk)
    has_oi = np.isfinite(d['oi1h'])
    report(s, 'last 30 days: all bars', has_oi, base_mask=has_oi)
    A = (d['tr15'] < 1.0) & (d['cvd1h'] < 0) & (d['dist'] >= 0) & (d['dist'] <= 1.5)
    report(s, 'last 30 days: fragile pattern A', A & has_oi, base_mask=has_oi)
    report(s, 'last 30 days: A + open interest falling 1h', A & (d['oi1h'] < 0), base_mask=has_oi)
    report(s, 'last 30 days: A + open interest down > 1% in 1h', A & (d['oi1h'] < -1.0), base_mask=has_oi)
    report(s, 'last 30 days: open interest down > 2% in 1h', (d['oi1h'] < -2.0), base_mask=has_oi)
