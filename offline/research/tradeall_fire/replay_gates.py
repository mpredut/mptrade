"""Pin the silent suppressor of tradeall V-bounce fires: per-trend throttle vs Kalman gate.

Replays Dec 10-14 PROD ticks at 1s cadence through the real PriceWindow/WindowAnalyzer, the real
TrendState machine (expiration 162s, fresh 222s, min confirm 1s, FIRE_MAX_PER_TREND and
FIRE_MIN_RETRY_INTERVAL from config) and the real KalmanTrend filter, mirroring logic_small's
branch order and _advance_and_fire_small_window/_fire_trend_order gate order. For every BUY
predicate fire it reports which gate would stop the order: the per-trend throttle (silent),
the Kalman permissive BUY lag (kalman_trend=-1), or none (order would reach the guards).
Assumption: an attempt that passes the throttle is counted as accepted (conservative for the
fire limit); guard-level refusals downstream are not modelled.

Result (14 Dec 2026, pin closed): the detector and the throttle are reproduced. Over the replayed
span 63 of 68 would_place fires have a live small-window BUY attempt within 30 s in
logger/order_outcomes_<date>.log (BTC 22 of 22, TAO 41 of 46). The Kalman gate is not: this
KalmanTrend predicted no block where the live KalmanStateTracker refused 4 of those attempts. On
the TAO V of 11 Dec the 9 would_place fires of 16:47-19:08 match the live accel_surge_up attempts
within 1-11 s. Live, all 9 (and 6 big-window attempts this
replay does not model) were refused downstream with qty_zero_after_policy: the 24h quantity
budget (apply_weight_limit) was already spent by the morning buys (tradeall 113.79 USDC +
assetguardian 906.33 USDC). From 10 Dec to 14 Dec 15:35 tradeall made 456 BUY attempts: 352
profit_guard, 68 qty_zero_after_policy, 20 Kalman, 10 accepted. A would_place verdict is an upper
bound; read logger/order_outcomes_<date>.log before calling it a missed order (the Order Ledger
does not record these refusals).

Lifting those refusals has no support in the same span: the price 1 h / 4 h / 24 h after a would_place
fire moved TAO +0.17 / +0.01 / -1.16 % (46 fires) and BTC -0.38 / -0.74 / -0.94 % (22 fires), against
+0.01 / +0.02 / -0.06 % and -0.06 / -0.23 / -0.42 % after a random second of the same days.

Usage: python replay_gates.py <ticks.csv> <label> [...]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import pricewindow as pw
import tradeall as ta
from replay_fire import rebound_windows

THR = ta.PRICE_CHANGE_THRESHOLD_EUR
SMALL = ta.SMALL_SLOPE_THRESHOLD
V, A, M = ta.ACCEL_MIN_VEL_SHORT, ta.ACCEL_MIN_ACC_SHORT, ta.ACCEL_MIN_VEL_MED


def main():
    rows = []
    for path, label in zip(sys.argv[1::2], sys.argv[2::2]):
        f = pd.read_csv(path)
        ts = f["ts_ms"].to_numpy(np.int64)
        px = f["px"].to_numpy(float)
        o = np.argsort(ts, kind="stable")
        ts, px = ts[o], px[o]
        win = pw.PriceWindow(label, 222, sample_rate_sec=1.0, window_seconds=222.0)
        analyzer = pw.WindowAnalyzer(win)
        kf = pw.KalmanTrend()
        sim_t = [0.0]
        state = ta.TrendState(162.0, 222.0, now_fn=lambda: sim_t[0], min_confirm_interval_sec=1.0)
        windows = rebound_windows(ts, px)
        events = []
        ti = 0
        for t in range(int(ts[0] // 1000) + 300, int(ts[-1] // 1000) + 1):
            sim_t[0] = float(t)
            while ti < len(ts) and ts[ti] <= t * 1000:
                win.process_price(float(px[ti]), int(ts[ti]))
                ti += 1
            if len(win.prices) < 30:
                continue
            kf.update(float(t), float(px[ti - 1]), win.get_noise_epsilon())
            state.check_trend_expiration()
            slope, _ = analyzer.check_price_change(THR)
            gradient = win.get_short_trend()[0]
            reason = None
            if gradient > 0 and slope > SMALL:
                reason = "small_window_surge_up"
            elif gradient < 0 and slope < -SMALL:
                reason = "small_window_plunge_down"
            elif gradient > 0 and slope >= THR:
                v90, a90 = win.calculate_acceleration(90.0)
                v180, _ = win.calculate_acceleration(180.0)
                if v90 >= V and a90 >= A and v180 >= M:
                    reason = "accel_surge_up"
            elif gradient < 0 and slope <= -THR:
                v90, a90 = win.calculate_acceleration(90.0)
                v180, _ = win.calculate_acceleration(180.0)
                if -v90 >= V and -a90 >= A and -v180 >= M:
                    reason = "accel_plunge_down"
            if reason is None:
                continue
            is_up = reason.endswith("_up")
            direction = "UP" if is_up else "DOWN"
            if (state.is_trend_up() if is_up else state.is_trend_down()):
                state.confirm_trend()
            else:
                state.start_trend(direction)
            if state.fire_limit_reached(direction):
                verdict = "throttle_limit"
            elif not state.can_retry_fire(direction):
                verdict = "throttle_retry"
            else:
                state.mark_fire_attempt(direction)
                state.mark_confirmed(direction)
                if is_up and kf.trend == -1:
                    verdict = "kalman_lag"
                else:
                    verdict = "would_place"
            events.append((t, reason, float(px[ti - 1]), kf.trend, verdict, state.state))
        print(f"== {label}: {len(events)} predicate fires", flush=True)
        for w0, w1, fall in windows:
            ups = [e for e in events if e[0] >= w0 and e[0] <= w1 and e[1].endswith("_up")]
            if not ups:
                print(f"   window {pd.Timestamp(w0, unit='s', tz='Europe/Bucharest'):%m-%d %H:%M}: no UP fire", flush=True)
                continue
            e = ups[0]
            print(
                f"   window {pd.Timestamp(w0, unit='s', tz='Europe/Bucharest'):%m-%d %H:%M} fall {fall:.1f}%: "
                f"first UP fire {pd.Timestamp(e[0], unit='s', tz='Europe/Bucharest'):%H:%M} @{e[2]:.4g} "
                f"{e[1]} kalman={e[3]} trend_state={e[5]} -> {e[4]}",
                flush=True,
            )
        for e in events:
            if e[1].endswith("_up"):
                rows.append({"symbol": label, "ts": e[0], "reason": e[1], "px": e[2],
                             "kalman_trend": e[3], "verdict": e[4], "trend_state": e[5]})
    out = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "gates_replay.csv"), index=False)


if __name__ == "__main__":
    main()
