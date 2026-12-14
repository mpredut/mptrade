"""#3 window optimization sweep: protection vs flexibility across many SELL lot-reference windows.

For every real SELL fill, the lots-mode verdict (order_guard.open_lots + lot_reference, strict profit-only)
under a 14d baseline and under each candidate window. Reports, per window, the trade-off:
- no_ref: SELLs with no lot in window (pass at any price - the gap);
- loss_prevented: SELLs that pass full under 14d but are fully loss-blocked under W (realized loss avoided),
  USD = qty * (reference - price) on the blocked loss sale (conservative, fees excluded);
- profit_clamped: SELLs that pass full under 14d but are clamped under W (a large profit sale limited to the
  in-profit qty because it reaches into old loss lots), USD = gated qty * price (deferred profit, not a loss).
The optimal window is the knee where loss_prevented saturates while profit_clamped stays small. Directional,
not a P&L forecast. Backtest only - no live config change.

Usage (repo root): python -m offline.research.profit_window.sell_window_sweep [--root DIR] [--days 14,30,...]
"""
from __future__ import annotations

import argparse
import os

import order_guard
from offline.research.profit_window.fills_replay import load_fills
from offline.research.profit_window.sell_window_replay import SYMBOLS, verdict_at

BASE_H = 336.0  # 14d, the current Binance/HL window
DEFAULT_DAYS = (14, 30, 60, 90, 120, 150, 180, 240, 365, 540, 730)


def sweep_symbol(root, venue, symbol, windows_h):
    fills = load_fills(root, venue, symbol)
    margin = order_guard.get_margin_cfg(venue)
    sell_idx = [i for i, r in enumerate(fills) if r["side"] == "SELL"]
    agg = {w: {"no_ref": 0, "loss_n": 0, "loss_usd": 0.0, "clamp_n": 0, "clamp_usd": 0.0} for w in windows_h}
    for i in sell_idx:
        r = fills[i]
        P, Q = r["price"], r["quantity"]
        b_verdict, b_sellable, _ = verdict_at(fills, i, margin, BASE_H)
        passes_full = b_sellable >= Q - 1e-9
        for w in windows_h:
            verdict, sellable, ref = verdict_at(fills, i, margin, w)
            a = agg[w]
            if verdict == "no_lots":
                a["no_ref"] += 1
            if passes_full and sellable < Q - 1e-9:
                gated = Q - sellable
                if verdict == "loss_blocked":
                    a["loss_n"] += 1
                    if ref is not None and ref > P:
                        a["loss_usd"] += gated * (ref - P)
                elif verdict == "clamped":
                    a["clamp_n"] += 1
                    a["clamp_usd"] += gated * P
    return len(sell_idx), agg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--days", default=",".join(str(d) for d in DEFAULT_DAYS))
    args = ap.parse_args()
    days = [float(d) for d in args.days.split(",") if d.strip()]
    windows_h = [d * 24.0 for d in days]
    print("== #3 SELL lot-window optimization sweep (strict profit-only; baseline 14d; real fills)")
    print("   loss_prevented = realized loss avoided (conservative); profit_clamped = in-profit sale deferred (not a loss)")
    totals = {w: {"no_ref": 0, "loss_n": 0, "loss_usd": 0.0, "clamp_n": 0, "clamp_usd": 0.0} for w in windows_h}
    nsell = 0
    for venue, symbol in SYMBOLS:
        n, agg = sweep_symbol(args.root, venue, symbol, windows_h)
        nsell += n
        print(f"\n-- {symbol} ({venue}): {n} SELL fills")
        print(f"   {'window':>7s} {'no_ref':>7s} {'loss_prev_n':>11s} {'loss_USD':>9s} {'clamp_n':>8s} {'clamp_USD':>10s}")
        for w, d in zip(windows_h, days):
            a = agg[w]
            print(f"   {d:6.0f}d {a['no_ref']:7d} {a['loss_n']:11d} {a['loss_usd']:9.0f} {a['clamp_n']:8d} {a['clamp_usd']:10.0f}")
            for k in totals[w]:
                totals[w][k] += a[k]
    print(f"\n== TOTAL ({nsell} SELL fills across {len(SYMBOLS)} symbols)")
    print(f"   {'window':>7s} {'no_ref':>7s} {'loss_prev_n':>11s} {'loss_USD':>9s} {'clamp_n':>8s} {'clamp_USD':>10s}")
    for w, d in zip(windows_h, days):
        a = totals[w]
        print(f"   {d:6.0f}d {a['no_ref']:7d} {a['loss_n']:11d} {a['loss_usd']:9.0f} {a['clamp_n']:8d} {a['clamp_usd']:10.0f}")


if __name__ == "__main__":
    main()
