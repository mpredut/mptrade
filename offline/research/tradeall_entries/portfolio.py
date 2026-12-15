"""Stage 2b: tradeall on one shared wallet, with the per-symbol cap, the cash reserve and VExecutor's deep bid.

One account (START_USD, cash only at the start) trades every symbol given. tradeall's replayed attempts
(signals.py) are taken in time order and pass, as live: the Kalman gate, the per-trend limit of accepted
orders, the BUY profit gate (no BUY above the lowest sale of the last 48h not yet bought back, less the
margin), and the quantity rule of apply_weight_limit: order value = w x (net bought in 24h + free cash) - net
bought in 24h. The live weight w comes from the long trend of priceAnalysis, which is not replayed here; its
levels are kept (0.9 aligned, 0.15 against, 0.05 without trend) on a 7-day trend proxy, and other sizings are
run beside it. Nothing is sold at a loss: a lot leaves at its cost plus the margin, either on a resting limit
(`limit`, close to what the whole fleet does) or only when tradeall itself fires a SELL (`signal`).

VExecutor's deep bid (vexecutor.evaluate_fall on 1-minute closes: BTC and TAO, their live sizes) draws on the
same cash, so a wallet tradeall has emptied leaves its bids unfunded: `vx` is what the bids earned and `vx
full` what they would have earned with the cash always there.

Usage: python portfolio.py SYMBOL:tags[:fall_pct:fall_usd] ...
"""
import heapq
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone

import numpy as np

from telib import FIRE_MAX_PER_TREND, MARGIN, Bars, kalman_gate_ok, load_events

START_USD = 17000.0
FEE = 0.001
MIN_NOTIONAL = 10.0
GATE_WINDOW_SEC = 48 * 3600.0
W_ALIGNED, W_AGAINST, W_NONE = 0.9, 0.15, 0.05
VX_DEPTH, VX_VALIDITY_WINDOWS, VX_COOLDOWN_MIN, VX_CASH_RATIO, VX_EXIT_MIN = 0.75, 4, 1440, 0.65, 72 * 60
SIZINGS = {
    "trend": {"UP": W_ALIGNED, "DOWN": W_AGAINST, "FLAT": W_NONE},     # the live levels
    "flat": {"UP": W_AGAINST, "DOWN": W_AGAINST, "FLAT": W_AGAINST},   # the same weight in every state
    "fall": {"UP": W_NONE, "DOWN": W_ALIGNED, "FLAT": W_AGAINST},      # large after a fall, small in a rise
}


def first_reach(arr, start, end, level, above):
    """First index in [start, end) where arr reaches the level, else None (searched in growing blocks)."""
    end = min(end, len(arr))
    step = 4096
    while start < end:
        seg = arr[start:min(start + step, end)]
        hit = np.flatnonzero(seg >= level if above else seg <= level)
        if hit.size:
            return start + int(hit[0])
        start += step
        step *= 2
    return None


def vx_episodes(bars, fall_pct, fall_usd):
    """vexecutor.evaluate_fall on 1-minute closes: trigger, bid, fill and exit of every episode, as fractions."""
    c = bars.c
    out = []
    i, n = 240, bars.n
    r60 = np.full(n, 0.0)
    r240 = np.full(n, 0.0)
    r60[60:] = (1.0 - c[60:] / c[:-60]) * 100.0
    r240[240:] = (1.0 - c[240:] / c[:-240]) * 100.0
    trig = np.flatnonzero((r240 >= fall_pct * 2.0) | (r60 >= fall_pct))
    last = -10**9
    for i in trig:
        if i - last <= VX_COOLDOWN_MIN:
            continue
        last = i
        window, move = (240, r240[i]) if r240[i] >= fall_pct * 2.0 else (60, r60[i])
        bid = c[i] * (1.0 - VX_DEPTH * move / 100.0)
        exit_px = c[i] / (1.0 - move / 100.0)
        expiry = i + VX_VALIDITY_WINDOWS * window
        fill = first_reach(bars.l, i + 1, expiry + 1, bid, above=False)
        ep = {"i": int(i), "usd": fall_usd, "end": int(min(expiry, n - 1)), "ret": None}
        if fill is not None:
            hit = first_reach(bars.h, fill + 1, fill + 1 + VX_EXIT_MIN, exit_px, above=True)
            end = hit if hit is not None else min(fill + VX_EXIT_MIN, n - 1)
            px_out = exit_px if hit is not None else c[end]
            ep.update(end=int(end), ret=px_out / bid * (1.0 - FEE) ** 2 - 1.0)
        out.append(ep)
    return out


class Sim:
    def __init__(self, bars, events, vx, t0, t1, *, exit_mode="limit", sizing="trend", states=None, drop=(),
                 cap=None, reserve=0.0, use_vx=True):
        self.bars, self.exit_mode, self.sizing, self.states, self.drop = bars, exit_mode, SIZINGS[sizing], states, set(drop)
        self.cap, self.reserve, self.use_vx = cap, reserve, use_vx
        self.cash = START_USD
        self.lots = {s: [] for s in bars}
        self.sales = {s: deque() for s in bars}
        self.flows = {s: deque() for s in bars}
        self.per_trend = defaultdict(int)
        self.heap, self.seq = [], 0
        self.vx_open = 0.0
        self.stat = defaultdict(float)
        self.cash_share, self.low_cash, self.samples, self.max_share = 0.0, 0, 0, 0.0
        self.year_nav = {}
        for sym, eps in vx.items():
            for ep in eps:
                ts = (bars[sym].m0 + ep["i"]) * 60
                if t0 <= ts <= t1:
                    self.push(ts, "vx", (sym, ep))
        self.run(events, t0, t1)

    def push(self, ts, kind, payload):
        self.seq += 1
        heapq.heappush(self.heap, (ts, self.seq, kind, payload))

    def price(self, sym, ts):
        b = self.bars[sym]
        return b.c[min(max(b.i(ts), 0), b.n - 1)]

    def nav(self, ts):
        return self.cash + self.vx_open + sum(q * self.price(s, ts) for s, lots in self.lots.items() for q, _c, _id in lots)

    def state(self, sym, ts, minutes, thr):
        b = self.bars[sym]
        i = b.i(ts)
        r = b.c[i] / b.c[i - minutes] - 1.0
        return "DOWN" if r <= -thr else "UP" if r >= thr else "FLAT"

    def drain(self, ts):
        while self.heap and self.heap[0][0] <= ts:
            when, _seq, kind, payload = heapq.heappop(self.heap)
            if kind == "tp":
                sym, lot_id, px = payload
                self.sell_lots(sym, when, px, only=lot_id)
            elif kind == "vx":
                sym, ep = payload
                self.stat["vx_full"] += ep["usd"] * (ep["ret"] or 0.0)
                self.stat["vx_n"] += 1
                if not self.use_vx:
                    continue
                usd = min(ep["usd"], self.cash * VX_CASH_RATIO)
                if usd < MIN_NOTIONAL:
                    self.stat["vx_unfunded"] += 1
                    continue
                self.stat["vx_short"] += usd < ep["usd"] * 0.999
                self.cash -= usd
                self.vx_open += usd
                self.push((self.bars[sym].m0 + ep["end"]) * 60, "vx_end", (usd, ep["ret"] or 0.0))
            elif kind == "vx_end":
                usd, ret = payload
                self.vx_open -= usd
                self.cash += usd * (1.0 + ret)
                self.stat["vx"] += usd * ret

    def sell_lots(self, sym, ts, px, only=None):
        keep = []
        for lot in self.lots[sym]:
            q, cost, lot_id = lot
            if (only is None and px >= cost * (1.0 + MARGIN)) or (only is not None and lot_id == only):
                self.cash += q * px * (1.0 - FEE)
                self.stat["sold_usd"] += q * px
                self.stat["realized"] += q * (px * (1.0 - FEE) - cost)
                self.sales[sym].append([ts, px, q])
                self.flows[sym].append((ts, -q * px))
            else:
                keep.append(lot)
        self.lots[sym] = keep

    def gate_ref(self, sym, ts):
        sales = self.sales[sym]
        while sales and sales[0][0] < ts - GATE_WINDOW_SEC:
            sales.popleft()
        if not sales:
            return None
        open_px = [px for _t, px, q in sales if q > 1e-12]
        return min(open_px) if open_px else min(px for _t, px, _q in sales)

    def buy(self, ts, sym, reason, px, family, tstart):
        self.stat["attempts"] += 1
        key = (sym, family, tstart)
        if family != "primary" and self.per_trend[key] >= FIRE_MAX_PER_TREND:
            return
        if reason in self.drop:
            return
        st72 = self.state(sym, ts, 72 * 60, 0.03)
        if self.states is not None and st72 not in self.states:
            return
        ref = self.gate_ref(sym, ts)
        if ref is not None and px > ref * (1.0 - MARGIN):
            self.stat["gate_refused"] += 1
            return
        flows = self.flows[sym]
        while flows and flows[0][0] < ts - 86400.0:
            flows.popleft()
        net = max(0.0, sum(v for _t, v in flows))
        w = self.sizing[self.state(sym, ts, 7 * 1440, 0.05)]
        value = min(w * (net + self.cash) - net, self.cash)
        if self.cap is not None or self.reserve > 0.0:
            nav = self.nav(ts)
            if self.cap is not None:
                held = sum(q * c for q, c, _id in self.lots[sym])
                value = min(value, self.cap * nav - held)
            if self.reserve > 0.0:
                value = min(value, self.cash - self.reserve * nav)
        if value < MIN_NOTIONAL:
            self.stat["qty_zero"] += 1
            return
        qty = value / px
        self.cash -= value * (1.0 + FEE)
        self.seq += 1
        lot_id = self.seq
        self.lots[sym].append((qty, px * (1.0 + FEE), lot_id))
        self.flows[sym].append((ts, value))
        self.per_trend[key] += 1
        self.stat["buys"] += 1
        self.stat["bought_usd"] += value
        self.stat[f"buys_{st72}"] += value
        left = qty
        for sale in reversed(self.sales[sym]):       # A BUY consumes the latest sales first (active cycle).
            take = min(left, sale[2])
            sale[2] -= take
            left -= take
            if left <= 1e-12:
                break
        if self.exit_mode == "limit":
            b = self.bars[sym]
            target = px * (1.0 + FEE) * (1.0 + MARGIN)
            hit = first_reach(b.h, b.i(ts) + 1, b.n, target, above=True)
            if hit is not None:
                self.push((b.m0 + hit) * 60, "tp", (sym, lot_id, target))

    def run(self, events, t0, t1):
        next_sample = t0
        for ts, sym, side, reason, px, ktrend, tstart, family in events:
            if ts < t0:
                continue
            if ts > t1:
                break
            while next_sample <= ts:
                self.drain(next_sample)
                nav = self.nav(next_sample)
                self.cash_share += self.cash / nav
                self.low_cash += self.cash < 0.1 * nav
                self.samples += 1
                for s, lots in self.lots.items():
                    self.max_share = max(self.max_share, sum(q * c for q, c, _id in lots) / nav)
                year = datetime.fromtimestamp(next_sample, tz=timezone.utc).year
                self.year_nav.setdefault(year, nav)
                next_sample += 6 * 3600
            self.drain(ts)
            if not kalman_gate_ok(side, reason, ktrend):
                continue
            if side == "BUY":
                self.buy(ts, sym, reason, px, family, tstart)
            elif self.exit_mode == "signal":
                self.sell_lots(sym, ts, px)
        self.drain(t1)
        self.end_nav = self.nav(t1)
        self.stuck_cost = sum(q * c for lots in self.lots.values() for q, c, _id in lots)
        self.stuck_mark = sum(q * self.price(s, t1) for s, lots in self.lots.items() for q, _c, _id in lots)


def main():
    bars, vx, rows = {}, {}, []
    for spec in sys.argv[1:]:
        parts = spec.split(":")
        sym, tags = parts[0], parts[1].split(",")
        bars[sym] = Bars(sym, tags)
        ev = load_events(sym, tags)
        rows += [(int(r.ts), sym, r.side, r.reason, float(r.px), int(r.ktrend), int(r.trend_start), r.family)
                 for r in ev.itertuples(index=False)]
        if len(parts) > 2:
            vx[sym] = vx_episodes(bars[sym], float(parts[2]), float(parts[3]))
    rows.sort(key=lambda r: r[0])
    t0 = max((b.m0 + 8 * 1440) * 60 for b in bars.values())
    t1 = min((b.m0 + b.n - 2) * 60 for b in bars.values())
    d = lambda t: datetime.fromtimestamp(t, tz=timezone.utc).date()
    hold = np.mean([b.c[b.i(t1)] / b.c[b.i(t0)] - 1.0 for b in bars.values()]) * 100.0
    print(f"=== {' + '.join(bars)}  {d(t0)} .. {d(t1)}  start {START_USD:.0f} USD; equal-weight hold {hold:+.1f}%")
    for sym, eps in vx.items():
        got = [e for e in eps if e["ret"] is not None and t0 <= (bars[sym].m0 + e["i"]) * 60 <= t1]
        print(f"    VExecutor {sym}: {len(eps)} falls, {len(got)} filled in the period, mean {100 * np.mean([e['ret'] for e in got]) if got else 0:+.2f}% a fill")
    scenarios = [
        ("limit exit, live sizing", dict()),
        ("  only after a fall (72h DOWN)", dict(states=("DOWN",))),
        ("  not in a rise (72h DOWN or FLAT)", dict(states=("DOWN", "FLAT"))),
        ("  without accel_surge_up", dict(drop=("accel_surge_up",))),
        ("  without trend_confirmed_up", dict(drop=("trend_confirmed_up",))),
        ("  without consistent_or_old_up", dict(drop=("consistent_or_old_up",))),
        ("  without kalman_primary_up", dict(drop=("kalman_primary_up",))),
        ("  cap 20% of NAV a symbol", dict(cap=0.20)),
        ("  cap 25% of NAV a symbol", dict(cap=0.25)),
        ("  cap 35% of NAV a symbol", dict(cap=0.35)),
        ("  reserve 20% of NAV in cash", dict(reserve=0.20)),
        ("  reserve 30% of NAV in cash", dict(reserve=0.30)),
        ("  cap 25% + reserve 20%", dict(cap=0.25, reserve=0.20)),
        ("  sizing flat", dict(sizing="flat")),
        ("  sizing large after falls", dict(sizing="fall")),
        ("  after a fall + reserve 20%", dict(states=("DOWN",), reserve=0.20)),
        ("  tradeall off (VExecutor alone)", dict(states=())),
        ("signal exit, live sizing", dict(exit_mode="signal")),
        ("  only after a fall (72h DOWN)", dict(exit_mode="signal", states=("DOWN",))),
        ("  cap 25% of NAV a symbol", dict(exit_mode="signal", cap=0.25)),
        ("  reserve 20% of NAV in cash", dict(exit_mode="signal", reserve=0.20)),
        ("  sizing large after falls", dict(exit_mode="signal", sizing="fall")),
    ]
    print(f"  {'scenario':36s} {'end NAV':>8s} {'ret%':>7s} {'buys':>6s} {'bought':>8s} {'stuck cost':>10s} {'stuck now':>9s} "
          f"{'cash%':>6s} {'<10%':>5s} {'max sym%':>8s} {'vx':>7s} {'vx full':>8s} {'unf':>4s}  by year %")
    for name, kw in scenarios:
        s = Sim(bars, rows, vx, t0, t1, **kw)
        years = sorted(s.year_nav)
        navs = [s.year_nav[y] for y in years] + [s.end_nav]
        by_year = " ".join(f"{y}:{100 * (navs[k + 1] / navs[k] - 1):+.1f}" for k, y in enumerate(years))
        print(f"  {name:36s} {s.end_nav:8.0f} {100 * (s.end_nav / START_USD - 1):+7.1f} {int(s.stat['buys']):6d} {s.stat['bought_usd']:8.0f} "
              f"{s.stuck_cost:10.0f} {s.stuck_mark:9.0f} {100 * s.cash_share / max(s.samples, 1):6.1f} "
              f"{100 * s.low_cash / max(s.samples, 1):5.0f} {100 * s.max_share:8.0f} {s.stat['vx']:+7.0f} {s.stat['vx_full']:+8.0f} "
              f"{int(s.stat['vx_unfunded']):4d}  {by_year}")


if __name__ == "__main__":
    main()
