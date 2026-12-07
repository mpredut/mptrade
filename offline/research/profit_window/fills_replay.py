"""The BUY profit gate replayed on the account's real fills, for several reference windows.

Question: what do the buys cost that the gate lets through only because a sale has just left its window?

Every real BUY fill is put in front of the real reference function of the gate
(``order_guard._resolve_window_ref_from_orders``, strict active-cycle, as the dynamic mode calls it) with
windows of 24, 48 and 72 hours, against the fills that preceded it. A BUY passes a window when it sits at
least the venue margin under that reference, or when the window holds no open sale.

Classes:
- clear: passes all three windows;
- late 24-48h: passes 24h, fails 48h (a sale 24-48 hours old stands under or near the price);
- late 48-72h: passes 24h and 48h, fails 72h;
- above: fails the 24h window, so it came through a lane the gate does not bind.

Result of a lot at horizon H: what the sells that closed it inside H realized (each SELL closes the most recent
open lots first, the fleet's take-profit pattern) plus the unsold remainder marked at the price at H.
Fees are not included. Forward marks alone understate a fleet that takes profit within hours.

Counterfactual for a window W: the fills are walked in order; a BUY the 24h window passes and W refuses is
dropped, the sells that closed it disappear, and later buys are judged against the sells that remain. It cannot
tell what the fleet would have bought instead; ``tradeall_gate_replay.py`` covers that for the trend bot.

Data: ``cachedb/account/cache_order_filled_<venue>.json`` and ``cachedb/prices/cache_sparse_price_<SYMBOL>.jsonl``
of the workspace given by --root (the DEV copy of PROD by default when run there).

Usage (from the repository root): python -m offline.research.profit_window.fills_replay [--root DIR] [--days N]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import order_guard
from botcore import profit_diff_pct

SYMBOLS = (("binance", "BTCUSDC"), ("binance", "TAOUSDC"), ("binance", "ARBUSDC"), ("hyperliquid", "HYPEUSDC"))
WINDOWS_H = (24.0, 48.0, 72.0)
HORIZONS_H = (24, 72, 168)
MIN_USD = 20.0
CLASSES = ("clear", "late 24-48h", "late 48-72h", "above")


class FillHistory:
    """The provider face the gate needs: the fills of one symbol before a moment."""

    def __init__(self, venue: str):
        self.name = venue
        self.rows: list[dict] = []
        self.now_ms = 0.0

    def get_orders(self, symbol, side, window_s):
        lo = self.now_ms - window_s * 1000.0
        return [r for r in self.rows if r["side"] == side and lo <= r["timestamp"] < self.now_ms]


def load_fills(root: str, venue: str, symbol: str) -> list[dict]:
    with open(os.path.join(root, "cachedb", "account", f"cache_order_filled_{venue}.json"), encoding="utf-8") as fh:
        rows = json.load(fh)["items"].get(symbol, [])
    out = []
    for r in rows:
        qty = r.get("quantity") or r.get("qty") or r.get("executedQty")
        if r.get("price") and r.get("timestamp") and qty:
            out.append({**r, "side": str(r.get("side")).upper(), "price": float(r["price"]), "quantity": float(qty)})
    return sorted(out, key=lambda r: r["timestamp"])


def load_prices(root: str, symbol: str):
    t, p = [], []
    with open(os.path.join(root, "cachedb", "prices", f"cache_sparse_price_{symbol}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            try:
                ts_ms, px = json.loads(line)["i"][:2]
            except (ValueError, KeyError, TypeError):
                continue
            if px and px > 0:
                t.append(ts_ms / 1000.0)
                p.append(px)
    t, p = np.array(t), np.array(p)
    order = np.argsort(t, kind="stable")
    return t[order], p[order]


def price_at(t, p, when):
    i = np.searchsorted(t, when)
    if i >= len(t) or t[i] - when > 1800.0:
        return None
    return p[i]


def passes(hist: FillHistory, symbol: str, price: float, window_h: float, margin: float) -> bool:
    window_s = window_h * 3600.0
    recent = hist.get_orders(symbol, "SELL", window_s)
    if not recent:
        return True
    ref = order_guard._resolve_window_ref_from_orders(hist, symbol, "BUY", window_s, recent, eff_mode="strict")
    return ref is None or profit_diff_pct("BUY", price, ref) >= margin


def classify(verdict: dict) -> str:
    if not verdict[24.0]:
        return "above"
    if not verdict[48.0]:
        return "late 24-48h"
    if not verdict[72.0]:
        return "late 48-72h"
    return "clear"


def replay_symbol(root: str, venue: str, symbol: str, drop_window_h: float | None):
    """Walk the fills of one symbol; return its BUY lots (``dropped`` marks those ``drop_window_h`` refuses)."""
    t, p = load_prices(root, symbol)
    margin = order_guard.get_margin_cfg(venue)
    hist = FillHistory(venue)
    stack, lots = [], []
    for r in load_fills(root, venue, symbol):
        ts = r["timestamp"] / 1000.0
        hist.now_ms = r["timestamp"]
        if r["side"] == "BUY":
            verdict = {w: passes(hist, symbol, r["price"], w, margin) for w in WINDOWS_H}
            lot = {
                "symbol": symbol, "ts": ts, "px": r["price"], "qty": r["quantity"], "left": r["quantity"],
                "cost": r["price"] * r["quantity"], "cls": classify(verdict), "sells": [],
                "dropped": drop_window_h is not None and verdict[24.0] and not verdict[drop_window_h],
                "tracked": ts >= t[0] + 3600.0 and r["price"] * r["quantity"] >= MIN_USD,
            }
            stack.append(lot)
            lots.append(lot)
            if not lot["dropped"]:
                hist.rows.append(r)
            continue
        kept_qty, rem = 0.0, r["quantity"]
        while rem > 1e-12 and stack:
            lot = stack[-1]
            matched = min(rem, lot["left"])
            lot["sells"].append((ts, matched, r["price"]))
            lot["left"] -= matched
            rem -= matched
            if not lot["dropped"]:
                kept_qty += matched
            if lot["left"] <= 1e-12:
                stack.pop()
        kept_qty += rem  # Inventory older than the fill history.
        if kept_qty > 1e-12:
            hist.rows.append({**r, "quantity": kept_qty})
    last_ts, last_px = t[-1], p[-1]
    for lot in lots:
        for h in HORIZONS_H + ("now",):
            end = last_ts if h == "now" else lot["ts"] + h * 3600.0
            mark = last_px if h == "now" else price_at(t, p, end)
            if mark is None:
                lot[f"pnl_{h}"] = None
                continue
            sold = [(q, px) for (sts, q, px) in lot["sells"] if sts <= end]
            lot[f"pnl_{h}"] = sum(q * (px - lot["px"]) for q, px in sold) + (lot["qty"] - sum(q for q, _ in sold)) * (mark - lot["px"])
    return [lot for lot in lots if lot["tracked"]]


def line(label: str, lots: list[dict]) -> str:
    out = f"  {label:13s} n {len(lots):4d}  cost {sum(l['cost'] for l in lots):8.0f} USD"
    for h in HORIZONS_H + ("now",):
        sel = [l for l in lots if l[f"pnl_{h}"] is not None]
        if sel:
            pnl, cost = sum(l[f"pnl_{h}"] for l in sel), sum(l["cost"] for l in sel)
            wins = np.mean([l[f"pnl_{h}"] > 0 for l in sel])
            name = "to date" if h == "now" else f"{h}h"
            out += f" | {name}: {pnl:+8.0f} USD ({pnl / cost * 100.0:+5.2f}%) win {wins:4.0%}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.getcwd(), help="workspace with cachedb/ (default: the current directory)")
    ap.add_argument("--days", type=float, default=60.0, help="length of the recent period reported separately")
    args = ap.parse_args()
    recent_from = time.time() - args.days * 86400.0

    base = [lot for venue, sym in SYMBOLS for lot in replay_symbol(args.root, venue, sym, None)]
    print(f"== Real BUY fills by class: {len(base)} lots, cost {sum(l['cost'] for l in base):.0f} USD, "
          f"from {time.strftime('%d %b %Y', time.gmtime(min(l['ts'] for l in base)))} "
          f"to {time.strftime('%d %b %Y', time.gmtime(max(l['ts'] for l in base)))}")
    for title, lots in (("all history", base), (f"last {args.days:g} days", [l for l in base if l["ts"] >= recent_from])):
        print(f"-- {title}")
        for cls in CLASSES:
            print(line(cls, [l for l in lots if l["cls"] == cls]))
    print("-- late 24-48h by symbol, all history")
    for _venue, sym in SYMBOLS:
        print(line(sym[:-4], [l for l in base if l["symbol"] == sym and l["cls"] == "late 24-48h"]))

    for window_h in (48.0, 72.0):
        lots = [lot for venue, sym in SYMBOLS for lot in replay_symbol(args.root, venue, sym, window_h)]
        dropped = [l for l in lots if l["dropped"]]
        print(f"== Counterfactual: flat window {window_h:g}h instead of 24h (walked in order, sells of dropped lots removed)")
        print(line("dropped", dropped))
        print(line("  recent", [l for l in dropped if l["ts"] >= recent_from]))
        for _venue, sym in SYMBOLS:
            print(line("  " + sym[:-4], [l for l in dropped if l["symbol"] == sym]))
        saved = -sum(l["pnl_now"] for l in dropped if l["pnl_now"] is not None)
        print(f"  the account would be {saved:+.0f} USD to date without them ({-sum(l['pnl_72'] or 0.0 for l in dropped):+.0f} USD at 72h marks)")
        if window_h == 48.0:
            print("  dropped in the last 30 days:")
            for l in sorted((l for l in dropped if l["ts"] >= time.time() - 30 * 86400.0), key=lambda x: x["ts"]):
                r72 = "   n/a" if l["pnl_72"] is None else f"{l['pnl_72'] / l['cost'] * 100.0:+6.2f}%"
                print(f"    {time.strftime('%d %b %H:%M', time.gmtime(l['ts']))} UTC {l['symbol']:9s} {l['px']:<10.6g} "
                      f"{l['cost']:6.0f} USD  72h {r72}  to date {l['pnl_now'] / l['cost'] * 100.0:+6.2f}%")


if __name__ == "__main__":
    main()
