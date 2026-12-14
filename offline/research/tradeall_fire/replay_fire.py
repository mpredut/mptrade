"""Signal-level replay of tradeall's BUY fire predicates on recent PROD ticks (research only).

Feeds the tick stream into real pricewindow.PriceWindow/WindowAnalyzer instances at a 1s evaluation
cadence (the live path evaluates per price-loop tick) and reports when the SMALL-window surge and
the ACCEL surge predicates would fire, at the shipped thresholds and at lowered variants. This is
the SIGNAL level: order-level gates (trend state, cooldowns, guards) can still block a fire, so a
fire here is an upper bound on what a threshold change would add.

Windows: small = 222s (pricewindow.WINDOW_SECONDS_SMALL, the live momentum window), big = 9000s;
accel windows 90s/180s as in tradeall. An earlier revision used 90s for the small window and
therefore over-fired on V-bounces: the live 222s gradient still points down at the bounce.
Usage: python replay_fire.py <ticks.csv> <label> [...]   (ticks: ts_ms,px)
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import pricewindow as pw
import tradeall as ta

THR = ta.PRICE_CHANGE_THRESHOLD_EUR
SMALL = ta.SMALL_SLOPE_THRESHOLD
V, A, M = ta.ACCEL_MIN_VEL_SHORT, ta.ACCEL_MIN_ACC_SHORT, ta.ACCEL_MIN_VEL_MED
VARIANTS = (
    ("shipped", 1.0, 1.0),
    ("accel_x0.5", 0.5, 1.0),
    ("accel_x0.25", 0.25, 1.0),
    ("small_x0.5", 1.0, 0.5),
    ("both_quarter", 0.25, 0.5),
    ("burst90", 1.0, 1.0),
)
FIRE_COOLDOWN_SEC = 1800


def rebound_windows(ts, px):
    """[bottom, bottom+2h] windows after a >=1.5% fall in 60m that then rebounds >=1.0%."""
    out = []
    n = len(px)
    minute = ts // 60000
    closes = pd.Series(px).groupby(minute).last()
    mt = closes.index.to_numpy() * 60
    mc = closes.to_numpy()
    prev = -(10**9)
    for i in range(60, len(mc)):
        fall = (mc[i] / mc[i - 60] - 1.0) * 100.0
        if fall > -1.5 or mt[i] - prev < 86400:
            continue
        seg = mc[i : i + 241]
        b = int(np.argmin(seg)) + i
        after = mc[b : b + 121]
        if len(after) and (after.max() / mc[b] - 1.0) * 100.0 >= 1.0:
            out.append((mt[b], mt[b] + 7200, (mc[b] / mc[i - 60] - 1.0) * 100.0))
            prev = mt[b]
    return out


def main():
    rows = []
    for path, label in zip(sys.argv[1::2], sys.argv[2::2]):
        f = pd.read_csv(path)
        ts = f["ts_ms"].to_numpy(np.int64)
        px = f["px"].to_numpy(float)
        order = np.argsort(ts, kind="stable")
        ts, px = ts[order], px[order]
        small_win = pw.PriceWindow(label, 222, sample_rate_sec=1.0, window_seconds=222.0)
        big_win = pw.PriceWindow(label, 9000, sample_rate_sec=1.0, window_seconds=9000.0)
        burst_win = pw.PriceWindow(label, 90, sample_rate_sec=1.0, window_seconds=90.0)
        analyzer = pw.WindowAnalyzer(small_win)
        burst_analyzer = pw.WindowAnalyzer(burst_win)
        windows = rebound_windows(ts, px)
        last = {name: -(10**9) for name, _, _ in VARIANTS}
        events = []
        ti = 0
        t0 = int(ts[0] // 1000) + 300
        t1 = int(ts[-1] // 1000)
        for t in range(t0, t1 + 1):
            while ti < len(ts) and ts[ti] <= t * 1000:
                small_win.process_price(float(px[ti]), int(ts[ti]))
                big_win.process_price(float(px[ti]), int(ts[ti]))
                burst_win.process_price(float(px[ti]), int(ts[ti]))
                ti += 1
            if len(small_win.prices) < 30:
                continue
            slope, _ = analyzer.check_price_change(THR)
            gradient = small_win.get_short_trend()[0]
            vel90, acc90 = small_win.calculate_acceleration(90.0)
            vel180, _ = small_win.calculate_acceleration(180.0)
            burst_hit = False
            if len(burst_win.prices) >= 30:
                g90 = burst_win.get_short_trend()[0]
                s90, _ = burst_analyzer.check_price_change(THR)
                v90b, a90b = burst_win.calculate_acceleration(90.0)
                burst_hit = g90 > 0 and s90 >= THR and v90b >= V and a90b >= A and vel180 >= M
            if gradient <= 0 and not burst_hit:
                continue
            for name, am, sm in VARIANTS:
                if name == "burst90":
                    hit_small, hit_accel = False, burst_hit
                else:
                    hit_small = gradient > 0 and slope > SMALL * sm
                    hit_accel = (
                        gradient > 0 and slope >= THR
                        and vel90 >= V * am and acc90 >= A * am and vel180 >= M * am
                    )
                reason = "small_window_surge_up" if hit_small else ("accel_surge_up" if hit_accel else None)
                if reason is None or t - last[name] < FIRE_COOLDOWN_SEC:
                    continue
                last[name] = t
                events.append((t, name, reason, float(px[ti - 1]), vel90, acc90, vel180, slope))
        print(f"== {label}: {len(events)} fires, {len(windows)} rebound windows", flush=True)
        for w0, w1, fall in windows:
            line = [f"window {pd.Timestamp(w0, unit='s', tz='Europe/Bucharest'):%m-%d %H:%M} fall {fall:.1f}%"]
            for name, _, _ in VARIANTS:
                hits = [e for e in events if e[1] == name and w0 <= e[0] <= w1]
                if hits:
                    e = hits[0]
                    line.append(
                        f"{name}: {pd.Timestamp(e[0], unit='s', tz='Europe/Bucharest'):%H:%M} @{e[3]:.4g} "
                        f"({e[2].split('_')[0]}, vel {e[4]:.2f})"
                    )
                else:
                    line.append(f"{name}: -")
            print("   " + " | ".join(line), flush=True)
            rows.append({"symbol": label, "window_start": w0, "fall_pct": fall,
                         **{name: next((e[0] for e in events if e[1] == name and w0 <= e[0] <= w1), None)
                            for name, _, _ in VARIANTS}})
        for e in events:
            rows.append({"symbol": label, "fire_ts": e[0], "variant": e[1], "reason": e[2], "px": e[3],
                         "vel90": e[4], "acc90": e[5], "vel180": e[6], "slope": e[7]})
    out = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "tradeall_fire_replay.csv"), index=False)


if __name__ == "__main__":
    main()
