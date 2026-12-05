"""Download public Binance spot 1-second klines into a compact .npz file (no credentials, no account data).

Usage: python fetch_1s.py SYMBOL DAYS
Columns kept: seconds since the first row, high, low, close, quote volume, taker-buy quote volume (float32).
Memory-light (preallocated numpy arrays) and paced gently: the host shares RAM and its IP with live trading bots.
"""
import json
import sys
import time
import urllib.request

import numpy as np

SLEEP_SEC = 0.22
OUT_DIR = "data"


def get(url):
    err = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=20) as resp:
                return json.loads(resp.read())
        except Exception as exc:  # noqa: BLE001 - public endpoint, retry with backoff
            err = exc
            time.sleep(2.0 * (attempt + 1))
    raise err


def main():
    symbol, days = sys.argv[1], float(sys.argv[2])
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(days * 86400000)
    cap = int(days * 86400) + 5000
    sec = np.zeros(cap, dtype=np.int32)
    data = np.zeros((5, cap), dtype=np.float32)      # high, low, close, quote volume, taker-buy quote volume
    n = 0
    n_req = 0
    t = start_ms
    t0 = None
    while t < now_ms and n < cap:
        rows = get(f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1s&startTime={t}&limit=1000")
        n_req += 1
        if not rows:
            break
        if t0 is None:
            t0 = rows[0][0]
        m = min(len(rows), cap - n)
        sec[n:n + m] = [(r[0] - t0) // 1000 for r in rows[:m]]
        data[0, n:n + m] = [r[2] for r in rows[:m]]
        data[1, n:n + m] = [r[3] for r in rows[:m]]
        data[2, n:n + m] = [r[4] for r in rows[:m]]
        data[3, n:n + m] = [r[7] for r in rows[:m]]
        data[4, n:n + m] = [r[10] for r in rows[:m]]
        n += m
        t = rows[-1][0] + 1000
        if n_req % 250 == 0:
            print(symbol, "requests", n_req, "rows", n, flush=True)
        time.sleep(SLEEP_SEC)
    np.savez_compressed(
        f"{OUT_DIR}/{symbol}_1s.npz", t0=np.int64(t0), sec=sec[:n],
        high=data[0, :n], low=data[1, :n], close=data[2, :n], qv=data[3, :n], tb=data[4, :n],
    )
    print("DONE", symbol, "requests", n_req, "rows", n, flush=True)


if __name__ == "__main__":
    main()
