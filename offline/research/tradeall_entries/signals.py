"""Stage 1: replay tradeall's real signal model on public Binance 1-second klines (research only).

Feeds the 1s closes of <SYMBOL> through the real pricewindow.PriceWindow / WindowAnalyzer, the real
tradeall.TrendState, logic_small() and logic(), and the real cachetrend.KalmanStateTracker, in the order the
live TrendCoordinator.evaluate() uses them. tradeall.track_and_place_order is replaced by a recorder that
always refuses, so every attempt the per-trend retry interval lets through is written down (the limit of
accepted orders per trend is applied later, by the portfolio stage, which knows what was accepted).

Usage: python signals.py SYMBOL FIRST_MONTH LAST_MONTH TAG [--primary] [--days YYYY-MM-DD,YYYY-MM-DD]
Output: ~/exp/tradeall_entries/out/<SYMBOL>_<TAG>_events.csv and <SYMBOL>_<TAG>_1m.npy (minute, close, high, low).
"""
import bisect
import io
import os
import sys
import time
import urllib.request
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.expanduser("~/exp/tradeall_entries/out")   # Replayed attempts and 1-minute bars (DEV, not in git).
os.chdir(REPO)
sys.path.insert(0, REPO)

import cachetrend  # noqa: E402
import tradeall as ta  # noqa: E402
from pricewindow import KALMAN_SAMPLE_SEC  # noqa: E402
from providers.replay_provider import SimClock, backtest_isolation_context  # noqa: E402

BASE = "https://data.binance.vision/data/spot"


class SortedWindow(ta.PriceWindow):
    """PriceWindow whose sorted view is kept incrementally (the stock one re-sorts the window on every tick).

    Same values in the same order as sorted(self.prices), so min / max and every result are identical."""

    def process_price(self, price, ts_ms: int = 0):
        if not hasattr(self, "_sl"):
            self._sl = sorted(self.prices)
        if len(self.prices) >= self.window_size:
            del self._sl[bisect.bisect_left(self._sl, self.prices[0])]
        super().process_price(price, ts_ms)
        bisect.insort(self._sl, price)

    @property
    def sorted_prices(self):
        return self._sl

    def get_min(self):   # The stock versions slice the sorted list (a 9000-element copy) on every call.
        sp = self._sl
        return self._average_extreme_cluster(sp[0], (sp[i] for i in range(1, len(sp)))) if sp else None

    def get_max(self):
        sp = self._sl
        return self._average_extreme_cluster(sp[-1], (sp[i] for i in range(len(sp) - 2, -1, -1))) if sp else None
SMALL_REASONS = ("small_window_surge_up", "small_window_plunge_down", "accel_surge_up", "accel_plunge_down")


def fetch(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            time.sleep(5 * (attempt + 1))
        except Exception:  # noqa: BLE001
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def load(url):
    raw = fetch(url)
    if raw is None:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            df = pd.read_csv(fh, header=None, usecols=[0, 2, 3, 4], dtype=np.float64)
    ts = df[0].to_numpy()
    ts = np.where(ts > 1e14, ts / 1e6, ts / 1e3)   # Microseconds since 2025, milliseconds before.
    return ts + 1.0, df[4].to_numpy(), df[2].to_numpy(), df[3].to_numpy()


def month_urls(symbol, first, last):
    y, m = map(int, first.split("-"))
    y1, m1 = map(int, last.split("-"))
    while (y, m) <= (y1, m1):
        yield f"{y}-{m:02d}", f"{BASE}/monthly/klines/{symbol}/1s/{symbol}-1s-{y}-{m:02d}.zip"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def day_urls(symbol, first, last):
    d, d1 = date.fromisoformat(first), date.fromisoformat(last)
    while d <= d1:
        yield d.isoformat(), f"{BASE}/daily/klines/{symbol}/1s/{symbol}-1s-{d.isoformat()}.zip"
        d += timedelta(days=1)


def main():
    symbol, first, last, tag = sys.argv[1:5]
    primary = "--primary" in sys.argv
    sources = list(month_urls(symbol, first, last)) if first != "-" else []
    if "--days" in sys.argv:
        d0, d1 = sys.argv[sys.argv.index("--days") + 1].split(",")
        sources += list(day_urls(symbol, d0, d1))
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    out_dir = DATA
    os.makedirs(out_dir, exist_ok=True)
    ev_path = os.path.join(out_dir, f"{symbol}_{tag}_events.csv")
    clock = SimClock()
    events, minutes = [], []
    cur = {"ktrend": 0, "small": None, "big": None, "attempted": False}

    def recorder(action, _symbol, count, _proposed, current_price, order_ids=None, reason="trend_signal", **_kw):
        state = cur["small"] if reason in SMALL_REASONS else cur["big"]
        start = state.start_time if not reason.startswith("kalman_primary") else clock.ts
        events.append((int(clock.ts), action, reason, current_price, cur["ktrend"], int(start or 0), count))
        cur["attempted"] = True
        return None

    with backtest_isolation_context(quiet=True):
        ta.print = lambda *a, **k: None
        ta.track_and_place_order = recorder
        ta.log_decision = lambda *a, **k: None
        ta._trace_fire_gate = lambda *a, **k: None
        ta.ACCEL_LOSS_SELL_ENABLED = False
        ta.TRADEALL_FIRE_SYMBOLS = set(ta.TRADEALL_FIRE_SYMBOLS) | {symbol}
        win = ta.PriceWindow(symbol, int(ta.WINDOW_SECONDS_SMALL), sample_rate_sec=1.0, window_seconds=ta.WINDOW_SECONDS_SMALL)
        win_big = SortedWindow(symbol, int(ta.WINDOW_SECONDS_BIG), sample_rate_sec=1.0, window_seconds=ta.WINDOW_SECONDS_BIG)
        an, an_big = ta.WindowAnalyzer(win), ta.WindowAnalyzer(win_big)
        ts_small = ta.TrendState(2.7 * 60, 3.7 * 60, now_fn=clock, min_confirm_interval_sec=ta.TIME_SLEEP_GET_PRICE)
        ts_big = ta.TrendState(2.7 * 60, 3.7 * 60, now_fn=clock, min_confirm_interval_sec=ta.TIME_SLEEP_GET_PRICE)
        cur["small"], cur["big"] = ts_small, ts_big
        shadow = cachetrend.KalmanStateTracker(
            journal=cachetrend.KalmanJournal(fixed_path="/dev/null"), now_fn=clock, compute_vol=False)
        thr, thr_big = ta.PRICE_CHANGE_THRESHOLD_EUR, ta.PRICE_CHANGE_THRESHOLD_BIG_EUR
        prev_k = None
        n = n_fast = 0
        tail = np.empty(0)
        slow = "--slow" in sys.argv
        sys.__stdout__.write(f"window sizes {win.window_size} {win_big.window_size}\n")
        t_start = time.time()
        header = not os.path.exists(ev_path)
        for label, url in sources:
            data = load(url)
            if data is None:
                print(f"{symbol} {label}: no file", flush=True)
                continue
            ts_a, px_a, hi_a, lo_a = data
            if limit:
                ts_a, px_a, hi_a, lo_a = ts_a[:limit], px_a[:limit], hi_a[:limit], lo_a[:limit]
            mi = (ts_a // 60).astype(np.int64)
            g = pd.DataFrame({"m": mi, "c": px_a, "h": hi_a, "l": lo_a}).groupby("m").agg(c=("c", "last"), h=("h", "max"), l=("l", "min"))
            minutes.append(np.column_stack([g.index.to_numpy(), g["c"], g["h"], g["l"]]))
            # A fire needs a move of at least the threshold between the newest price and the window's
            # extreme, or a trend already started. Where neither window can hold such a move and both trend
            # states are idle, the evaluation is skipped (identical events, checked with --slow).
            ser = pd.Series(np.concatenate([tail, px_a]))
            quiet = np.ones(len(ser), dtype=bool)
            for size, limit_pct in ((win.window_size, thr), (win_big.window_size, thr_big)):
                roll = ser.rolling(int(size), min_periods=1)
                quiet &= ((roll.max() / roll.min() - 1.0) * 100.0 < limit_pct * 0.9).to_numpy()
            quiet = quiet[len(tail):]
            tail = px_a[-int(win_big.window_size):]
            if slow:
                quiet[:] = False
            for i in range(len(ts_a)):
                ts, price = float(ts_a[i]), float(px_a[i])
                clock.ts = ts
                win.process_price(price)
                win_big.process_price(price)
                need_eps = (ts - shadow._last_fed.get(symbol, -1e18) >= KALMAN_SAMPLE_SEC
                            and len(shadow._fed_prices.get(symbol, ())) < 4)
                fields = shadow.update(symbol, ts, price, epsilon=win.get_noise_epsilon() if need_eps else 0.0,
                                       big_prices=win_big.prices, big_sample_rate=win_big.sample_rate_sec) or {}
                new_k = fields.get("kalman_trend", cur["ktrend"])
                cur["ktrend"] = new_k
                cur["attempted"] = False
                if quiet[i] and ts_small.state == "HOLD" and ts_big.state == "HOLD":
                    if primary and prev_k is not None and new_k != prev_k and new_k in (1, -1):
                        recorder("BUY" if new_k == 1 else "SELL", symbol, 1, price, price,
                                 reason="kalman_primary_up" if new_k == 1 else "kalman_primary_down")
                    prev_k = new_k
                    n += 1
                    n_fast += 1
                    continue
                slope, _ = an.check_price_change(thr)
                gradient = win.get_short_trend()[0]
                small_placed = ta.logic_small("SMALL", True, symbol, gradient, slope, ts_small, price, price_window=win)
                slope_big, _ = an_big.check_price_change(thr_big)
                ta.logic("BIG", not bool(small_placed), symbol, gradient, slope_big, ts_big, price)
                if primary and prev_k is not None and new_k != prev_k and not cur["attempted"] and new_k in (1, -1):
                    recorder("BUY" if new_k == 1 else "SELL", symbol, 1, price, price,
                             reason="kalman_primary_up" if new_k == 1 else "kalman_primary_down")
                prev_k = new_k
                n += 1
            pd.DataFrame(events, columns=["ts", "side", "reason", "px", "ktrend", "trend_start", "confirms"]).to_csv(
                ev_path, mode="a", header=header, index=False)
            header = False
            n_ev = len(events)
            events.clear()
            np.save(os.path.join(out_dir, f"{symbol}_{tag}_1m.npy"), np.vstack(minutes))
            el = time.time() - t_start
            sys.__stdout__.write(f"{symbol} {label}: {len(ts_a)} ticks, {n_ev} attempts, total {n} ticks in {el:.0f}s "
                                 f"({n / max(el, 1):.0f}/s, skipped {100.0 * n_fast / max(n, 1):.0f}%)\n")
            sys.__stdout__.flush()


if __name__ == "__main__":
    main()
