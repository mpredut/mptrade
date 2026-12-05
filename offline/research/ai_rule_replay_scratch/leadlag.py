"""Do taker-flow and price signals lead the price by seconds or minutes? BTCUSDT spot, 1-second data. Read-only research."""
import json, sys, numpy as np, datetime as dt
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/s1/'
fn = sys.argv[1] if len(sys.argv) > 1 else 'BTCUSDT_1s.json'
k = np.array(json.load(open(SP + fn)), dtype=float)
if k.shape[1] == 6: t, c, qv, tb = k[:, 0], k[:, 3], k[:, 4], k[:, 5]
else: t, c, qv, tb = k[:, 0], k[:, 1], k[:, 2], k[:, 3]
# fill gaps (seconds with no trades are absent from klines): reindex on a full 1-second grid
t0, t1 = int(t[0]), int(t[-1]); n = (t1 - t0) // 1000 + 1
idx = ((t - t0) // 1000).astype(int)
C = np.full(n, np.nan); C[idx] = c
for i in range(1, n):
    if np.isnan(C[i]): C[i] = C[i - 1]
Q = np.zeros(n); Q[idx] = qv; B = np.zeros(n); B[idx] = tb
net = 2 * B - Q                                    # taker buy minus taker sell, USD per second
lc = np.log(C)
def rsum(x, w):
    cs = np.concatenate(([0.0], np.cumsum(x))); out = np.full(len(x), np.nan); out[w - 1:] = cs[w:] - cs[:-w]; return out
def past_ret(w):
    o = np.full(n, np.nan); o[w:] = (lc[w:] - lc[:-w]) * 1e4; return o        # bps
def fwd_ret(h, lag=1):
    o = np.full(n, np.nan); o[:n - h - lag] = (lc[h + lag:] - lc[lag:n - h]) * 1e4; return o   # enter `lag` seconds later
print(f"{fn}: {n} seconds, {dt.datetime.fromtimestamp(t0/1000):%d %b %H:%M} -> {dt.datetime.fromtimestamp(t1/1000):%d %b %H:%M}")
W = (5, 15, 60, 300); H = (5, 15, 60, 300, 900)
def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y); return np.corrcoef(x[m], y[m])[0, 1]
print("\n1) same-window link (flow and price move in the SAME window):")
print("   " + "  ".join(f"{w:>4}s: {corr(rsum(net, w), past_ret(w)):+.2f}" for w in W))
for lag, lab in ((1, '1 second'), (5, '5 seconds'), (60, '60 seconds')):
    print(f"\n2) predictive link, acting {lab} after the signal: corr(net taker flow over the past w, price move over the next h)")
    print("      w\\h  " + "  ".join(f"{h:>5}s" for h in H))
    for w in W:
        f = rsum(net, w)
        print(f"     {w:>4}s  " + "  ".join(f"{corr(f, fwd_ret(h, lag)):+.3f}" for h in H))
print("\n3) price momentum for comparison: corr(price move over the past w, price move over the next h), acting 1 second later")
print("      w\\h  " + "  ".join(f"{h:>5}s" for h in H))
for w in W:
    print(f"     {w:>4}s  " + "  ".join(f"{corr(past_ret(w), fwd_ret(h, 1)):+.3f}" for h in H))
print("\n4) how big is it? average price move (bps = hundredths of a percent) after the most extreme flow, acting 5 seconds later")
for w in (15, 60, 300):
    f = rsum(net, w); ok = np.isfinite(f)
    lo, hi = np.nanpercentile(f, [1, 99])
    for lab, m in ((f'heaviest 1% selling over {w}s', ok & (f <= lo)), (f'heaviest 1% buying over {w}s', ok & (f >= hi))):
        parts = []
        for h in (15, 60, 300, 900):
            r = fwd_ret(h, 5)[m]; r = r[np.isfinite(r)]
            parts.append(f"{h}s {r.mean():+5.1f} (up {100*np.mean(r>0):2.0f}%)")
        print(f"   {lab:32} -> " + " | ".join(parts))
print("\n5) absorption: heavy net selling (lowest 2% over 60s) while the price did NOT fall over those 60s, acting 5 seconds later")
f60 = rsum(net, 60); r60 = past_ret(60); thr = np.nanpercentile(f60, 2)
for lab, m in (('heavy selling and price fell', (f60 <= thr) & (r60 < 0)), ('heavy selling but price held or rose', (f60 <= thr) & (r60 >= 0))):
    ep = int(np.sum(m[1:] & ~m[:-1])); parts = []
    for h in (60, 300, 900):
        r = fwd_ret(h, 5)[m]; r = r[np.isfinite(r)]
        parts.append(f"{h}s {r.mean():+5.1f} bps (up {100*np.mean(r>0):2.0f}%)")
    print(f"   {lab:38} seconds={int(m.sum()):6d} episodes={ep:4d} -> " + " | ".join(parts))
print("\n6) volume climax: 60s volume above the 99.5th percentile, by direction of the last 60s, acting 5 seconds later")
v60 = rsum(Q, 60); vthr = np.nanpercentile(v60, 99.5)
for lab, m in (('climax while falling', (v60 >= vthr) & (r60 < 0)), ('climax while rising', (v60 >= vthr) & (r60 > 0))):
    ep = int(np.sum(m[1:] & ~m[:-1])); parts = []
    for h in (60, 300, 900):
        r = fwd_ret(h, 5)[m]; r = r[np.isfinite(r)]
        parts.append(f"{h}s {r.mean():+5.1f} bps (up {100*np.mean(r>0):2.0f}%)")
    print(f"   {lab:38} seconds={int(m.sum()):6d} episodes={ep:4d} -> " + " | ".join(parts))
