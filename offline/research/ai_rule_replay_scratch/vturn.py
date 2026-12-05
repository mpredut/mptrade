"""V-turn test on 1-second data (BTCUSDT, 7 days): during a fast fall on the 5-minute kinematics, what follows when the
90-second kinematics already point up (turn) versus still point down? System formula (quadratic fit). Read-only research."""
import json, numpy as np, datetime as dt
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/s1/'
k = np.array(json.load(open(SP + 'BTCUSDT_1s_7d.json')), dtype=float)
t, c = k[:, 0], k[:, 1]
t0, t1 = int(t[0]), int(t[-1]); n = (t1 - t0) // 1000 + 1
C = np.full(n, np.nan); C[((t - t0) // 1000).astype(int)] = c
for i in range(1, n):
    if np.isnan(C[i]): C[i] = C[i - 1]
def kin(win):
    """velocity (%/min at window end) and acceleration (%/min^2) from a quadratic fit over `win` one-second samples."""
    nf = float(win); u = np.arange(win) - 0.5 * (nf - 1.0); v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1; d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    s1 = np.convolve(C, u[::-1], mode='valid'); s2 = np.convolve(C, (u * u - v1)[::-1], mode='valid')
    w0 = C[:len(s1)]; sc = 100.0 / w0
    c1 = sc * s1 / d1; c2 = sc * s2 / d2
    v = np.full(n, np.nan); a = np.full(n, np.nan); dtm = 1.0 / 60.0
    v[win - 1:] = (c1 + c2 * (nf - 1.0)) / dtm; a[win - 1:] = 2.0 * c2 / (dtm * dtm)
    return v, a
v5, a5 = kin(300); v90, a90 = kin(90)
lc = np.log(C)
def fwd(h, lag=5):
    o = np.full(n, np.nan); o[:n - h - lag] = (lc[h + lag:] - lc[lag:n - h]) * 100.0; return o
F = {h: fwd(h) for h in (60, 300, 900, 3600)}
day = np.arange(n) // 86400
mv = np.full(n, np.nan)
for d in np.unique(day):
    m = day == d
    if d > 0: mv[m] = np.nanmedian(np.abs(v5[day == d - 1]))
ok = np.isfinite(mv) & np.isfinite(v5) & np.isfinite(v90) & np.isfinite(F[3600])
base = {h: np.nanmean(F[h][ok]) for h in F}
def show(lab, m):
    m = m & ok; idx = np.flatnonzero(m)[::5]
    if len(idx) < 30: print(f"  {lab:62} too few ({len(idx)})"); return
    ep = int(np.sum(m[1:] & ~m[:-1]))
    parts = [f"{h//60}m {F[h][idx].mean() - base[h]:+.3f}% (up {100*np.mean(F[h][idx] > 0):2.0f}%)" for h in (60, 300, 900, 3600)]
    print(f"  {lab:62} {100*m.sum()/ok.sum():5.2f}% of time, {ep:5d} episodes | " + ' | '.join(parts))
print(f"BTCUSDT 1s, {n} seconds; median |5m speed| per day ~ {np.nanmedian(mv):.4f} %/min; acting 5 seconds later; excess over the 7-day mean")
show('all', np.ones(n, dtype=bool))
for mult in (2, 4, 8):
    fast = v5 <= -mult * mv
    print(f" fast fall on 5m (speed <= -{mult}x typical):")
    show(f'  all such moments', fast)
    show(f'  90s still falling and accelerating down', fast & (v90 < 0) & (a90 < 0))
    show(f'  90s falling but braking', fast & (v90 < 0) & (a90 > 0))
    show(f'  90s already rising (turn started)', fast & (v90 > 0))
    show(f'  90s rising and accelerating up (clear V turn)', fast & (v90 > 0) & (a90 > 0))
    show(f'  5m itself braking (a5 > 0)', fast & (a5 > 0))
