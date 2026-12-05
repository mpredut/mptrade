"""Download public Binance spot 1-minute klines into data/<SYMBOL>_1m.npz (no credentials).

Usage: python fetch_1m.py BTCUSDT:2021-01-01 TAOUSDT:2024-04-11 ...
Each symbol is split into 30-day segments fetched by a small thread pool (6 workers, about 6 requests a second in total),
and saved when all its segments are in. Columns: open time (ms), open, high, low, close, quote volume, taker-buy quote volume.
"""
import json, os, sys, time, urllib.request, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)
SEG_MS = 30 * 86400000
WORKERS = 6


def get(url):
    err = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=25) as r:
                return json.loads(r.read())
        except Exception as e:  # network hiccup or rate limit: back off and retry
            err = e
            time.sleep(3.0 * (attempt + 1))
    raise err


def fetch_segment(symbol, start_ms, end_ms):
    out = []
    t = start_ms
    while t < end_ms:
        got = get(f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1m&startTime={t}&endTime={end_ms - 1}&limit=1000")
        if not got:
            break
        out += [[r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7]), float(r[10])] for r in got]
        t = got[-1][0] + 60000
        time.sleep(0.2)
    return np.array(out, dtype=np.float64).reshape(-1, 7)


if __name__ == "__main__":
    now = int(time.time() * 1000) - 120000
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = []
        for arg in sys.argv[1:]:
            sym, _, day = arg.partition(":")
            start = int(dt.datetime.strptime(day or "2021-01-01", "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
            segs = [(s, min(s + SEG_MS, now)) for s in range(start, now, SEG_MS)]
            jobs.append((sym, [pool.submit(fetch_segment, sym, a, b) for a, b in segs]))
        for sym, futs in jobs:
            parts = [f.result() for f in futs]
            k = np.concatenate([p for p in parts if len(p)])
            k = k[np.argsort(k[:, 0])]
            k = k[np.concatenate(([True], np.diff(k[:, 0]) > 0))]
            np.savez_compressed(os.path.join(DATA, f"{sym}_1m.npz"), k=k)
            print(sym, "saved", len(k), "rows", dt.datetime.fromtimestamp(k[0, 0] / 1000, dt.timezone.utc).strftime("%Y-%m-%d"), "->",
                  dt.datetime.fromtimestamp(k[-1, 0] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M"), flush=True)
    print("DONE", flush=True)
