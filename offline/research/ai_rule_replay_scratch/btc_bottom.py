"""The BTC flush and rebound second by second: where the low was and what the taker flow did around it."""
import json, numpy as np, datetime as dt
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/s1/'
def lt(ms): return dt.datetime.fromtimestamp(ms / 1000).strftime('%H:%M:%S')
m = np.array(json.load(open(SP + 'BTCUSDC_1m.json')), dtype=float)
i = int(np.argmin(m[:, 2]))
print(f"BTCUSDC (your pair): low {m[i,2]:.2f} in the minute starting {lt(m[i,0])}; last close {m[-1,3]:.2f} at {lt(m[-1,0])}")
k = np.array(json.load(open(SP + 'BTCUSDT_1s.json')), dtype=float)
t, hi, lo, c, qv, tb = k[:, 0], k[:, 1], k[:, 2], k[:, 3], k[:, 4], k[:, 5]
w0 = np.searchsorted(t, dt.datetime(2026, 12, 5, 0, 30).timestamp() * 1000)
j = w0 + int(np.argmin(lo[w0:]))
print(f"BTCUSDT (deepest market): low {lo[j]:.2f} at {lt(t[j])}; now {c[-1]:.2f} at {lt(t[-1])}")
print("\nminute by minute (BTCUSDT): close | move | volume $M | net taker flow $M (buy minus sell) | taker ratio")
start = np.searchsorted(t, dt.datetime(2026, 12, 5, 0, 36).timestamp() * 1000)
for a in range(start, len(t) - 59, 60):
    b = a + 60
    v = qv[a:b].sum(); buy = tb[a:b].sum(); sell = v - buy
    mark = '  <-- low' if a <= j < b else ''
    print(f"  {lt(t[a])[:5]} {c[b-1]:9.1f} | {100*(c[b-1]/c[a-1]-1):+5.2f}% | {v/1e6:7.1f} | {(buy-sell)/1e6:+7.1f} | {buy/sell if sell>0 else float('nan'):4.2f}{mark}")
