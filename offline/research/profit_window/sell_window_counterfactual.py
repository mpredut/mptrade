"""#3 confirmation: counterfactual net P&L of the SELL lot-reference window (14d vs 180d).

Replays the real fills chronologically with the lots-mode SELL gate (order_guard.open_lots + lot_reference,
strict profit-only) in front of each SELL under window W. A SELL executes only the qty the gate allows
(in-profit cap); a blocked/clamped loss portion is HELD as inventory, not realized. The counterfactual fill
history (executed SELLs only) feeds the next gate, so the lot book reflects the window's own trajectory.

Net P&L = executed sell proceeds + held inventory * last price - total buy cost. Realized = proceeds - (buy
cost - open cost basis); open mark = held * last - open cost basis. Same BUY sequence for both windows (a
fill replay cannot model capital re-allocation); fees excluded; directional, not a forecast. The window
effect is the 180d - 14d delta. Backtest only - no live config change.

Usage (repo root): python -m offline.research.profit_window.sell_window_counterfactual [--root DIR]
"""
from __future__ import annotations

import argparse
import os

import order_guard
from botcore import profit_diff_pct
from offline.research.profit_window.fills_replay import load_fills, load_prices
from offline.research.profit_window.sell_window_replay import SYMBOLS

WINDOWS_H = (336.0, 4320.0)  # 14d (current Binance/HL), 180d (proposed)
LABEL = {336.0: "14d", 4320.0: "180d"}


def allowed_qty(cf, T, P, Q, margin, window_h):
    lo = T - window_h * 3600.0 * 1000.0
    opp = [f for f in cf if f["side"] == "BUY" and lo <= f["timestamp"] < T]
    same = [f for f in cf if f["side"] == "SELL" and lo <= f["timestamp"] < T]
    lots = order_guard.open_lots(opp, same, "SELL", margin, loss_owners=frozenset())
    if not lots:
        return Q
    ref, cap = order_guard.lot_reference(lots, "SELL", P, margin, Q)
    if cap is not None:
        return cap
    return Q if profit_diff_pct("SELL", P, ref) >= margin else 0.0


def counterfactual(root, venue, symbol, window_h):
    fills = load_fills(root, venue, symbol)
    _t, p = load_prices(root, symbol)
    last = float(p[-1])
    margin = order_guard.get_margin_cfg(venue)
    buy_cost = sum(r["price"] * r["quantity"] for r in fills if r["side"] == "BUY")
    buy_qty = sum(r["quantity"] for r in fills if r["side"] == "BUY")
    cf, proceeds, sold_qty = [], 0.0, 0.0
    for r in fills:
        if r["side"] == "BUY":
            cf.append(r)
            continue
        P, Q, T = r["price"], r["quantity"], r["timestamp"]
        a = allowed_qty(cf, T, P, Q, margin, window_h)
        if a > 1e-12:
            cf.append({**r, "quantity": a})
            proceeds += a * P
            sold_qty += a
    open_qty = buy_qty - sold_qty
    final_lots = order_guard.open_lots(
        [f for f in cf if f["side"] == "BUY"], [f for f in cf if f["side"] == "SELL"],
        "SELL", margin, loss_owners=frozenset(),
    )
    open_cost = sum(lot[0] * lot[1] for lot in final_lots)
    realized = proceeds - (buy_cost - open_cost)
    open_mark = open_qty * last - open_cost
    net = proceeds + open_qty * last - buy_cost
    return {"sold_qty": sold_qty, "proceeds": proceeds, "open_qty": open_qty,
            "realized": realized, "open_mark": open_mark, "net": net, "buy_cost": buy_cost}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.getcwd())
    args = ap.parse_args()
    print("== #3 counterfactual net P&L: SELL lot-window 14d vs 180d (strict profit-only, real fills, fees excl)")
    tot = {w: {"realized": 0.0, "open_mark": 0.0, "net": 0.0, "sold_qty": 0.0, "open_qty": 0.0} for w in WINDOWS_H}
    for venue, symbol in SYMBOLS:
        res = {w: counterfactual(args.root, venue, symbol, w) for w in WINDOWS_H}
        print(f"\n-- {symbol} ({venue})  last_px={load_prices(args.root, symbol)[1][-1]:.6g}")
        for w in WINDOWS_H:
            r = res[w]
            print(f"   {LABEL[w]:4s}: sold {r['sold_qty']:10.4f}  held {r['open_qty']:10.4f}  "
                  f"realized {r['realized']:+9.0f}  open_mark {r['open_mark']:+9.0f}  NET {r['net']:+9.0f} USD")
        d = res[4320.0]
        b = res[336.0]
        print(f"   180d-14d: realized {d['realized']-b['realized']:+.0f}  open_mark {d['open_mark']-b['open_mark']:+.0f}  "
              f"NET {d['net']-b['net']:+.0f} USD  (held {d['open_qty']-b['open_qty']:+.4f})")
        for w in WINDOWS_H:
            for k in tot[w]:
                tot[w][k] += res[w][k]
    print("\n== TOTAL")
    for w in WINDOWS_H:
        t = tot[w]
        print(f"   {LABEL[w]:4s}: realized {t['realized']:+.0f}  open_mark {t['open_mark']:+.0f}  NET {t['net']:+.0f} USD")
    print(f"   180d-14d: realized {tot[4320.0]['realized']-tot[336.0]['realized']:+.0f}  "
          f"open_mark {tot[4320.0]['open_mark']-tot[336.0]['open_mark']:+.0f}  "
          f"NET {tot[4320.0]['net']-tot[336.0]['net']:+.0f} USD")


if __name__ == "__main__":
    main()
