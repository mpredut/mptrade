"""#3 backtest: the SELL lot-reference window (14d Binance/HL vs 180d Kraken vs 730d retention).

Question: how many real SELL fills does the short 14d window let through unjudged (no lot in window, or
in profit against recent lots only) that a longer window would gate because an OLD loss lot is still open?
``order_guard.open_lots`` builds the lot book from the fills inside the window; ``lot_reference`` answers
"what is older than the window has no reference". This replays every real SELL in front of the real lots-mode
reference under several windows and counts the verdict changes. Strict profit-only (loss_owners empty): the
deterministic bot/operator rule, nobody sells at a loss. Directional comparison of windows, not a forecast.

Data: cachedb/account/cache_order_filled_<venue>.json of --root (the DEV copy of PROD).
Usage (repo root): python -m offline.research.profit_window.sell_window_replay [--root DIR]
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import order_guard
from botcore import profit_diff_pct
from offline.research.profit_window.fills_replay import load_fills

SYMBOLS = (("binance", "BTCUSDC"), ("binance", "TAOUSDC"), ("binance", "ARBUSDC"), ("hyperliquid", "HYPEUSDC"))
WINDOWS_H = (336.0, 4320.0, 17520.0)  # 14d (current Binance/HL), 180d (Kraken), 730d (fill retention)
LABEL = {336.0: "14d", 4320.0: "180d", 17520.0: "730d"}


def verdict_at(fills, i, margin, window_h):
    """The lots-mode SELL verdict for fills[i] (a SELL) against the fills before it inside window_h."""
    r = fills[i]
    T, P, Q = r["timestamp"], r["price"], r["quantity"]
    lo = T - window_h * 3600.0 * 1000.0
    opp = [f for f in fills[:i] if f["side"] == "BUY" and lo <= f["timestamp"] < T]
    same = [f for f in fills[:i] if f["side"] == "SELL" and lo <= f["timestamp"] < T]
    lots = order_guard.open_lots(opp, same, "SELL", margin, loss_owners=frozenset())
    if not lots:
        return "no_lots", Q, None
    ref, cap = order_guard.lot_reference(lots, "SELL", P, margin, Q)
    in_profit = profit_diff_pct("SELL", P, ref) >= margin
    if cap is not None:
        return "clamped", cap, ref
    if in_profit:
        return "profit", Q, ref
    return "loss_blocked", 0.0, ref


def replay_symbol(root, venue, symbol):
    fills = load_fills(root, venue, symbol)
    margin = order_guard.get_margin_cfg(venue)
    sell_idx = [i for i, r in enumerate(fills) if r["side"] == "SELL"]
    counts = {w: Counter() for w in WINDOWS_H}
    # transitions: passes full under 14d but gated under a longer window
    trans = {w: {"n": 0, "gated_qty": 0.0, "gated_usd": 0.0, "loss_prevented": 0.0} for w in WINDOWS_H[1:]}
    no_lots_14d = 0
    for i in sell_idx:
        r = fills[i]
        P, Q = r["price"], r["quantity"]
        v = {}
        for w in WINDOWS_H:
            verdict, sellable, ref = verdict_at(fills, i, margin, w)
            counts[w][verdict] += 1
            v[w] = (verdict, sellable, ref)
        if v[336.0][0] == "no_lots":
            no_lots_14d += 1
        base_verdict, base_sellable, _ = v[336.0]
        passes_full_14d = base_sellable >= Q - 1e-9
        for w in WINDOWS_H[1:]:
            verdict, sellable, ref = v[w]
            if passes_full_14d and sellable < Q - 1e-9:
                gated = Q - sellable
                trans[w]["n"] += 1
                trans[w]["gated_qty"] += gated
                trans[w]["gated_usd"] += gated * P
                if ref is not None and ref > P:
                    trans[w]["loss_prevented"] += gated * (ref - P)
    return len(sell_idx), counts, trans, no_lots_14d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.getcwd())
    args = ap.parse_args()
    print("== #3 SELL lot-window backtest (strict profit-only, loss_owners empty); real fills, lots-mode reference")
    print("   windows: 14d=336h (current Binance/HL), 180d=4320h (Kraken), 730d=17520h (fill retention)")
    tot = {w: {"n": 0, "gated_usd": 0.0, "loss_prevented": 0.0} for w in WINDOWS_H[1:]}
    for venue, symbol in SYMBOLS:
        n, counts, trans, no_lots = replay_symbol(args.root, venue, symbol)
        print(f"\n-- {symbol} ({venue}): {n} SELL fills; 14d window has NO lot in {no_lots} of them (pass at any price)")
        for w in WINDOWS_H:
            c = counts[w]
            print(f"   {LABEL[w]:5s}: no_lots {c['no_lots']:4d} | profit {c['profit']:4d} | clamped {c['clamped']:4d} | loss_blocked {c['loss_blocked']:4d}")
        for w in WINDOWS_H[1:]:
            t = trans[w]
            print(f"   14d->{LABEL[w]:4s}: {t['n']:4d} SELLs pass full under 14d but gated under {LABEL[w]} "
                  f"(gated {t['gated_usd']:8.0f} USD, ~loss prevented {t['loss_prevented']:7.0f} USD)")
            tot[w]["n"] += t["n"]; tot[w]["gated_usd"] += t["gated_usd"]; tot[w]["loss_prevented"] += t["loss_prevented"]
    print("\n== TOTAL across symbols")
    for w in WINDOWS_H[1:]:
        print(f"   14d->{LABEL[w]:4s}: {tot[w]['n']} SELLs newly gated, {tot[w]['gated_usd']:.0f} USD gated, ~{tot[w]['loss_prevented']:.0f} USD loss prevented")


if __name__ == "__main__":
    main()
