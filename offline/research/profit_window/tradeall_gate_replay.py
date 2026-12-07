"""TradeAll's Kalman replay with the profit gate in front of its orders, for several BUY reference windows.

``fills_replay.py`` shows what the late re-entries cost on the real fills; it cannot tell what the bot would
have bought instead. This replays the trend bot itself (``offline/backtests/tradeall.py``, Kalman-driven: BUY
when the Kalman trend turns up and the bot is flat, SELL everything when it turns down) on the dense price
archive, with the gate in front of the simulated broker:

- BUY: the real reference function of the gate (``order_guard._resolve_window_ref_from_orders``, strict
  active-cycle) over the bot's own fills inside the window under test. A refused BUY is not lost: as in the live
  retry queue it is tried again every ``RETRY_SEC`` until it passes (the price falls under the reference, or the
  sale leaves the window) or the Kalman trend turns down.
- SELL, optional (``--exits profit``): the live SELL reference of tradeall (hybrid over ``default_window_h``);
  a refused SELL waits the same way and is dropped when the Kalman trend turns up again.

Window 0 means no BUY gate. Sizes are the engine's fixed notional per trade and its fee, so results compare
windows with each other; they are not a forecast of the account.

Usage (from the repository root, on DEV):
  python -m offline.research.profit_window.tradeall_gate_replay --symbol BTCUSDC --start 2026-07-15 \
      --ticks cachedb/prices/cache_365_price_BTCUSDC.jsonl --windows 0,24,48,72 --exits trend,profit
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import numpy as np

import offline.backtests.tradeall as bt
import order_guard
from botcore import normalize_side, profit_diff_pct
from pricewindow import filter_isolated_price_points

RETRY_SEC = 300.0  # The live retry queue waits five minutes between attempts (RETRY_INTERVAL_SEC).
CHUNK = 400_000


class GatedBroker(bt.BacktestBroker):
    """The backtest broker with the profit gate in front of it, as ``Instrument.place()`` has it live."""

    window_h = 0.0
    profit_only = False
    venue = "binance"
    last: "GatedBroker | None" = None

    def __init__(self, *args, **kwargs):
        self.fills: list[dict] = []
        self.wait_buy: dict | None = None
        self.wait_sell: dict | None = None
        self.stats = dict(buy_refused=0, buy_after_wait=0, buy_wait_cancelled=0, buy_wait_h=0.0,
                          sell_refused=0, sell_after_wait=0, sell_wait_cancelled=0)
        self._tick_price = None
        self._pending: list = []
        self._own_write = False
        self._next_retry = 0.0
        super().__init__(*args, **kwargs)
        self.name = self.venue
        self.margin = order_guard.get_margin_cfg(self.venue)
        self.sell_window_s = order_guard._venue_cfg(self.venue, "_window_h") * 3600.0
        GatedBroker.last = self

    # -- the provider face of the gate --------------------------------------------------------------
    def get_orders(self, symbol, side, window_s):
        now_ms = self.clock() * 1000.0
        return [f for f in self.fills if f["side"] == side and now_ms - window_s * 1000.0 <= f["timestamp"] <= now_ms]

    def _passes(self, side: str, symbol: str, price: float) -> bool:
        if side == "BUY":
            if self.window_h <= 0.0:
                return True
            window_s, mode = self.window_h * 3600.0, "strict"
        else:
            if not self.profit_only:
                return True
            window_s, mode = self.sell_window_s, "hybrid"
        recent = self.get_orders(symbol, "SELL" if side == "BUY" else "BUY", window_s)
        if not recent:
            return True
        ref = order_guard._resolve_window_ref_from_orders(self, symbol, side, window_s, recent, eff_mode=mode)
        return ref is None or profit_diff_pct(side, price, ref) >= self.margin

    # -- execution ----------------------------------------------------------------------------------
    def _fill(self, side, symbol, price, qty, motivation):
        before = self.pos_qty
        result = super()._execute(side, symbol, price, qty, motivation)
        moved = abs(self.pos_qty - before)
        if result is not None and moved > 0.0:
            self.fills.append({"symbol": symbol, "side": side, "price": self.last_price, "quantity": moved,
                               "timestamp": self.clock() * 1000.0, "status": "FILLED"})
            if side == "BUY":
                self.wait_buy = None
            else:
                self.wait_sell = None
        return result

    def _execute(self, order_type, symbol, price, qty=None, motivation=None):
        side = normalize_side(order_type)
        px = self._tick_price or price
        if side in ("BUY", "SELL") and not self._passes(side, symbol, px):
            waiting = {"symbol": symbol, "motivation": motivation, "since": self.clock()}
            if side == "BUY":
                self.wait_buy = waiting
                self.stats["buy_refused"] += 1
            else:
                self.wait_sell = waiting
                self.stats["sell_refused"] += 1
            self._next_retry = self.clock() + RETRY_SEC
            self.write_outcome_row([self.clock(), symbol, side, px, qty, "refused", "profit_guard", "backtest", motivation])
            return {"orderId": 0, "backtest": True, "pending": True}
        return self._fill(side, symbol, price, qty, motivation)

    def sell_all(self, symbol, price, motivation):
        if self.wait_buy is not None:  # A Kalman DOWN cancels the BUY that was waiting on the gate.
            self.wait_buy = None
            self.stats["buy_wait_cancelled"] += 1
        self._own_write = True
        try:
            return super().sell_all(symbol, price, motivation)
        finally:
            self._own_write = False

    # -- hooks on what the engine already does every tick and on every Kalman UP -------------------------
    @property
    def current_tick_price(self):
        return self._tick_price

    @current_tick_price.setter
    def current_tick_price(self, value):
        self._tick_price = value
        if value is None or (self.wait_buy is None and self.wait_sell is None) or self.clock() < self._next_retry:
            return
        self._next_retry = self.clock() + RETRY_SEC
        if self.wait_buy is not None and self.pos_qty <= 1e-12 and self._passes("BUY", self.wait_buy["symbol"], value):
            order, self.wait_buy = self.wait_buy, None
            self.stats["buy_after_wait"] += 1
            self.stats["buy_wait_h"] += (self.clock() - order["since"]) / 3600.0
            self._fill("BUY", order["symbol"], value, None, f"{order['motivation']}_after_gate")
        if self.wait_sell is not None and self.pos_qty > 1e-12 and self._passes("SELL", self.wait_sell["symbol"], value):
            order, self.wait_sell = self.wait_sell, None
            self.stats["sell_after_wait"] += 1
            self._fill("SELL", order["symbol"], value, self.pos_qty, f"{order['motivation']}_after_gate")

    @property
    def pending(self):
        return self._pending

    @pending.setter
    def pending(self, value):
        # The engine rewrites ``pending`` from outside the broker only when the Kalman trend turns up, to drop
        # the SELLs that were waiting: the SELL waiting on the gate goes with them.
        self._pending = value
        if not self._own_write and self.wait_sell is not None:
            self.wait_sell = None
            self.stats["sell_wait_cancelled"] += 1

    def cancel_order(self, *args, **kwargs):
        self._own_write = True
        try:
            return super().cancel_order(*args, **kwargs)
        finally:
            self._own_write = False

    def process_pending(self, *args, **kwargs):
        self._own_write = True
        try:
            return super().process_pending(*args, **kwargs)
        finally:
            self._own_write = False


def load_ticks(path: str, start_ts: float, end_ts: float | None):
    """The dense archive as two compact arrays, with the engine's isolated-spike filter applied in chunks."""
    ts_parts, px_parts, chunk = [], [], []

    def flush():
        if chunk:
            kept = filter_isolated_price_points(chunk)
            ts_parts.append(np.array([k[0] for k in kept]))
            px_parts.append(np.array([k[1] for k in kept]))
            chunk.clear()

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            lo, hi = line.rfind("["), line.rfind("]")
            if lo < 0 or hi < lo:
                continue
            try:
                raw_ts, raw_px = line[lo + 1:hi].split(",")[:2]
                ts, px = float(raw_ts) / 1000.0, float(raw_px)
            except ValueError:
                continue
            if px <= 0.0 or ts < start_ts or (end_ts is not None and ts > end_ts):
                continue
            chunk.append((ts, px))
            if len(chunk) >= CHUNK:
                flush()
    flush()
    return np.concatenate(ts_parts), np.concatenate(px_parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--ticks", required=True, help="dense archive, e.g. cachedb/prices/cache_365_price_BTCUSDC.jsonl")
    ap.add_argument("--start", required=True, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD (UTC), default: the end of the archive")
    ap.add_argument("--windows", default="0,24,48,72", help="BUY reference windows in hours; 0 = no BUY gate")
    ap.add_argument("--exits", default="trend,profit", help="trend = SELL on every Kalman DOWN; profit = SELL gate on")
    ap.add_argument("--venue", default="binance")
    ap.add_argument("--out", default=None, help="append the result rows to this JSON-lines file")
    args = ap.parse_args()

    symbol = args.symbol.strip().upper()
    start_ts = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    end_ts = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() + 86399.0 if args.end else None
    t0 = time.time()
    ts_arr, px_arr = load_ticks(args.ticks, start_ts, end_ts)
    days = (ts_arr[-1] - ts_arr[0]) / 86400.0
    hold_pct = (px_arr[-1] / px_arr[0] - 1.0) * 100.0
    print(f"== {symbol}: {len(ts_arr)} ticks, {days:.0f} days from {datetime.fromtimestamp(ts_arr[0], timezone.utc):%d %b %Y}, "
          f"buy and hold {hold_pct:+.1f}% (loaded in {time.time() - t0:.0f}s)", flush=True)

    bt.BacktestBroker = GatedBroker
    def ticks(_symbol, _start, _end, filename=None):
        for i in range(0, len(ts_arr), CHUNK):
            yield from zip(ts_arr[i:i + CHUNK].tolist(), px_arr[i:i + CHUNK].tolist())

    bt.load_ticks_cache24 = ticks
    plain_append = bt.append_text_line
    bt.append_text_line = lambda path, text, *a, **kw: None if str(path).endswith("tradeall_price_samples.log") else plain_append(path, text, *a, **kw)
    GatedBroker.venue = args.venue

    for exits in [e.strip() for e in args.exits.split(",") if e.strip()]:
        for window_h in [float(w) for w in args.windows.split(",")]:
            GatedBroker.window_h, GatedBroker.profit_only = window_h, exits == "profit"
            run_id = f"pw_{symbol}_{exits}_{window_h:g}h"
            t1 = time.time()
            saved_stderr, sys.stderr = sys.stderr, open(os.devnull, "w")
            try:
                bt.run_backtest(symbol, start_ts, end_ts, "fast", run_id, "cache24", args.ticks, quiet=True, kalman_primary=True)
            finally:
                sys.stderr.close()
                sys.stderr = saved_stderr
            broker = GatedBroker.last
            pnl = broker.pnl_summary()
            notional = bt.BACKTEST_NOTIONAL_USD
            row = dict(symbol=symbol, exits=exits, window_h=window_h, days=round(days, 1), buys=pnl["buys"], sells=pnl["sells"],
                       net_usd=pnl["net_total"], net_pct=round(pnl["net_total"] / notional * 100.0, 2), realized=pnl["realized"],
                       open_mark=pnl["mark_to_market"], fees=pnl["fees"], hold_pct=round(hold_pct, 2),
                       **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in broker.stats.items()})
            wait = row["buy_wait_h"] / row["buy_after_wait"] if row["buy_after_wait"] else 0.0
            print(f"  exits {exits:6s} window {window_h:4g}h: net {row['net_usd']:+8.1f} USD ({row['net_pct']:+6.2f}% of one trade's notional)  "
                  f"buys {row['buys']:4d} sells {row['sells']:4d} | BUY refused {row['buy_refused']:4d}, entered after waiting "
                  f"{row['buy_after_wait']:4d} (mean {wait:5.1f}h), cancelled by a DOWN {row['buy_wait_cancelled']:4d} | "
                  f"SELL refused {row['sell_refused']:4d}, sold after waiting {row['sell_after_wait']:4d}  ({time.time() - t1:.0f}s)", flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
            shutil.rmtree(os.path.join(bt.ROOT, "logger", "backtest", run_id), ignore_errors=True)


if __name__ == "__main__":
    main()
