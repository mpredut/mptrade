"""Reconstruction of the anti-knife gate inputs for the 3-4 Dec 2026 audit (read-only)."""
import json, bisect
import numpy as np

SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
SNAP, KL = SP + 'snap/', SP + 'kl/'
VENUE = {'BTCUSDC': 'binance', 'TAOUSDC': 'binance', 'ARBUSDC': 'binance', 'HYPEUSDC': 'hyperliquid'}


def clv_split(o, h, l, c, vol, prev_close=0.0):
    """providers/ohlc_utils.split_bar_clv_turnover_usd (verbatim logic)."""
    if vol <= 0.0 or c <= 0.0:
        return 0.0, 0.0
    if h > l:
        clv = 0.15 + 0.70 * min(1.0, max(0.0, (c - l) / (h - l)))
    else:
        ref = prev_close if prev_close > 0.0 else o
        clv = 0.65 if c > ref else (0.35 if c < ref else 0.5)
    turn = vol * c
    return turn * clv, turn * (1.0 - clv)


class Sym:
    def __init__(self, sym):
        self.sym, self.venue = sym, VENUE[sym]
        ts, px = [], []
        with open(SNAP + f'prices/cache_24_price_{sym}.jsonl') as fh:
            for line in fh:
                try:
                    t, p = json.loads(line)['i'][:2]
                except Exception:
                    continue
                ts.append(int(t)); px.append(float(p))
        self.cache_start = ts[0]
        if self.venue == 'binance':
            k1s = json.load(open(KL + f'{sym}_1s.json'))
            e_ts = [int(r[0]) + 999 for r in k1s if int(r[0]) + 999 < self.cache_start]   # bar close time
            e_px = [float(r[1]) for r in k1s if int(r[0]) + 999 < self.cache_start]
            ts, px = e_ts + ts, e_px + px
            k = json.load(open(KL + f'{sym}_1m.json'))
            self.k_t = np.asarray([int(r[0]) for r in k], dtype=np.int64)
            self.k_o = np.asarray([float(r[1]) for r in k]); self.k_h = np.asarray([float(r[2]) for r in k])
            self.k_l = np.asarray([float(r[3]) for r in k]); self.k_c = np.asarray([float(r[4]) for r in k])
            self.k_qv = np.asarray([float(r[7]) for r in k]); self.k_tbq = np.asarray([float(r[10]) for r in k])
            self.k_net = 2.0 * self.k_tbq - self.k_qv
        else:
            k = json.load(open(KL + f'{sym}_1m.json'))
            self.k_t = np.asarray([int(r['t']) for r in k], dtype=np.int64)
            self.k_o = np.asarray([float(r['o']) for r in k]); self.k_h = np.asarray([float(r['h']) for r in k])
            self.k_l = np.asarray([float(r['l']) for r in k]); self.k_c = np.asarray([float(r['c']) for r in k])
            vol = np.asarray([float(r['v']) for r in k])
            net, qv, prev = [], [], 0.0
            for o, h, l, c, v in zip(self.k_o, self.k_h, self.k_l, self.k_c, vol):
                b, s = clv_split(o, h, l, c, v, prev); net.append(b - s); qv.append(b + s); prev = c
            self.k_net, self.k_qv = np.asarray(net), np.asarray(qv)
        self.ts = np.asarray(ts, dtype=np.int64); self.px = np.asarray(px, dtype=np.float64)
        self.first_1s = int(self.ts[0])

    # ---- price helpers -------------------------------------------------------
    def px_at(self, t_ms):
        """Last known price at or before t (1s series, else 1m close)."""
        if t_ms >= self.first_1s:
            i = bisect.bisect_right(self.ts, t_ms) - 1
            if i >= 0 and t_ms - self.ts[i] <= 120000:
                return float(self.px[i])
        j = bisect.bisect_right(self.k_t, t_ms - 60000) - 1
        return float(self.k_c[j]) if j >= 0 else None

    def accel(self, t_ms, window_sec=300.0):
        """Producer-equivalent accel_5m (%/min^2): quadratic LSQ over the trailing 300s. -> (vel, acc, src) or None."""
        if t_ms - window_sec * 1000.0 >= self.first_1s:
            i1 = bisect.bisect_right(self.ts, t_ms); i0 = bisect.bisect_left(self.ts, t_ms - window_sec * 1000.0)
            if i1 - i0 >= 30 and (self.ts[i1 - 1] - self.ts[i0]) >= 120000 and t_ms - self.ts[i1 - 1] <= 20000:
                t = (self.ts[i0:i1] - self.ts[i0]) / 60000.0; p = self.px[i0:i1]
                a, b, _ = np.polyfit(t, (p - p[0]) * (100.0 / p[0]), 2)
                return float(2 * a * t[-1] + b), float(2 * a), '1s'
        # coarse fallback: 1m closes over the trailing 6 closed bars
        j1 = bisect.bisect_right(self.k_t, t_ms - 60000); j0 = j1 - 6
        if j0 < 0:
            return None
        t = (self.k_t[j0:j1] - self.k_t[j0]) / 60000.0; p = self.k_c[j0:j1]
        a, b, _ = np.polyfit(t, (p - p[0]) * (100.0 / p[0]), 2)
        return float(2 * a * t[-1] + b), float(2 * a), '1m'

    # ---- spot flow -----------------------------------------------------------
    def flow(self, t_ms, minutes=15.0):
        """Net taker flow / turnover (USD) over the trailing window: closed 1m bars + prorated oldest bar."""
        s_ms = t_ms - minutes * 60000.0
        j0 = bisect.bisect_right(self.k_t, s_ms) - 1          # bar containing window start
        j1 = bisect.bisect_right(self.k_t, t_ms - 60000)       # first bar not fully closed at t
        if j0 < 0 or j1 <= j0:
            return None
        w0 = max(0.0, min(1.0, (self.k_t[j0] + 60000 - s_ms) / 60000.0))
        net = w0 * self.k_net[j0] + self.k_net[j0 + 1:j1].sum()
        qv = w0 * self.k_qv[j0] + self.k_qv[j0 + 1:j1].sum()
        return float(net), float(qv)

    # ---- bottom structure (price_series_evaluator.compute_24h_price_metrics, 6h block) ----
    def _window_minmax(self, a_ms, b_ms):
        """(low, high) of prices in [a, b): 1s series where available, 1m low/high before."""
        lo, hi = np.inf, -np.inf
        if b_ms > self.first_1s:
            i0 = bisect.bisect_left(self.ts, max(a_ms, self.first_1s)); i1 = bisect.bisect_left(self.ts, b_ms)
            if i1 > i0:
                seg = self.px[i0:i1]; lo, hi = min(lo, seg.min()), max(hi, seg.max())
        if a_ms < self.first_1s:
            j0 = bisect.bisect_left(self.k_t, a_ms); j1 = bisect.bisect_left(self.k_t, min(b_ms, self.first_1s))
            if j1 > j0:
                lo, hi = min(lo, self.k_l[j0:j1].min()), max(hi, self.k_h[j0:j1].max())
        return (None, None) if not np.isfinite(lo) else (float(lo), float(hi))

    def bottom(self, t_ms, cur=None):
        cur = cur if cur is not None else self.px_at(t_ms)
        if cur is None:
            return None, {}
        pl, ph = self._window_minmax(t_ms - 360 * 60000, t_ms - 60 * 60000)
        rl, rh = self._window_minmax(t_ms - 60 * 60000, t_ms + 1)
        l24, h24 = self._window_minmax(t_ms - 1440 * 60000, t_ms + 1)
        if pl is None or rl is None or l24 is None:
            return None, {}
        rl, rh = min(rl, cur), max(rh, cur); l24, h24 = min(l24, cur), max(h24, cur)
        hi6, lo6 = max(ph, rh), min(pl, rl)
        dd6 = (lo6 / hi6 - 1.0) * 100.0
        pos6 = (cur - lo6) / (hi6 - lo6) if hi6 > lo6 else 1.0
        dd24 = (cur / h24 - 1.0) * 100.0
        pos24 = (cur - l24) / (h24 - l24) * 100.0 if h24 > l24 else 100.0
        info = {'prior_low': pl, 'recent_low': rl, 'dd6': dd6, 'pos6': pos6, 'dd24': dd24, 'pos24': pos24}
        meaningful = dd6 <= -1.45 or (dd6 <= -0.85 and dd24 <= -1.45 and pos24 <= 35.0)
        if not (meaningful and pos6 <= 0.70):
            return None, info
        if rl < pl and cur > pl:
            info['reclaim_pct'] = (cur / pl - 1.0) * 100.0
            return 'LIQUIDITY_SWEEP_RECLAIM', info
        if (rl >= pl and (rl / pl - 1.0) * 100.0 <= 4.5 and (
                cur > rl * 1.002 or (rl > pl * 1.002 and cur >= rl) or (rl > pl and cur > rl * 1.0005 and cur > pl * 1.001))):
            info['higher_low_pct'] = (rl / pl - 1.0) * 100.0
            return 'HIGHER_LOW_DOUBLE_BOTTOM', info
        if ((rl <= pl and cur <= pl and (cur / rl - 1.0) * 100.0 <= 2.5) or
                (rl >= pl and (rl / pl - 1.0) * 100.0 <= 0.20 and (cur / pl - 1.0) * 100.0 <= 0.25)):
            return 'FRESH_6H_LOW_TEST', info
        return None, info

    # ---- forward outcome -----------------------------------------------------
    def fwd(self, t_ms, hours):
        """(close at t+h, min low, max high) over (t, t+h] from 1m bars; None if horizon not elapsed."""
        j0 = bisect.bisect_right(self.k_t, t_ms); j1 = bisect.bisect_right(self.k_t, t_ms + hours * 3600000 - 60000)
        if j1 <= j0:
            return None
        complete = (self.k_t[-1] + 60000) >= t_ms + hours * 3600000
        return float(self.k_c[j1 - 1]), float(self.k_l[j0:j1].min()), float(self.k_h[j0:j1].max()), complete


def gate(price, spot, acc, cvd, reclaim, min_acc=0.04, deep_pct=1.0, variant='current'):
    """Mirror of providers/ai_survival_guard.evaluate_ai_buy_kinematic_guard.

    variant='v1'      -> 0d6293d7 (acc only, fail-closed on missing acc)
    variant='current' -> ea642ae1 (fail-open, reclaim bypass, spot_cvd>0 bypass)
    returns (allowed, why)"""
    off = (spot - price) / spot * 100.0
    if deep_pct > 0 and off >= deep_pct:
        return True, 'deep'
    if variant == 'v1':
        return (True, 'acc') if (acc is not None and acc >= min_acc) else (False, 'BLOCK')
    if acc is None:
        return True, 'no_acc'
    if reclaim:
        return True, 'reclaim'
    if cvd is not None and cvd > 0.0:
        return True, 'cvd'
    return (True, 'acc') if acc >= min_acc else (False, 'BLOCK')
