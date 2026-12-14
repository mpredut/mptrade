"""The BUY profit gate on the lot book, replayed on the account's real fills and on its refused BUY attempts.

Question (owner, 14 Dec 2026): the SELL gate judges lot by lot on one book (``order_guard.open_lots`` and
``lot_reference``). The BUY gate of the dynamic mode walked the fills its own way. What changes if the BUY gate
reads the same book, and can the old walk be deleted?

walker : the gate until this change (``_walker_window_ref`` below, the old ``active_cycle_window_ref``). In
         each window later buys close the most recent sales first, whatever their price; when every sale is
         bought back all of them count again; an order answers to the last open sale it reaches, dearest first,
         and to the lowest one when it is larger than what is open or has no quantity yet (tradeall sizes after
         the gate). The strictest of the regime's window and of the shorter ones wins.
built  : the gate as built (``order_guard._nested_dynamic_window_ref`` of this checkout). The same rules; only
         the open sales come from the lot book: a buy closes the sales it bought back under, dearest first,
         then its owner's own, then the rest.
SELL-style : the book judged as the SELL gate judges it (``lot_reference``): the order may buy back the quantity
         sold at least the margin dearer and is cut to it; with every sale bought back there is no reference.
         ``sales kept`` and ``whole orders`` switch the two BUY rules back on one at a time.

Each real BUY fill of 20 USD or more is judged against the fills before it, once per regime (bull: the
favourable window; flat: that and the flat one; bear: all three). Result of a buy: sold at the margin over its
price when a price sample reaches it inside 72 hours, else marked at 72 hours (``tp``), and held 72 hours
(``h72``). Fees are not included; the samples are minutes apart, so ``reached`` is a little understated.

The fills are buys that passed the gate of their day or came through a lane it does not bind, so they show
what a rule would refuse, not what it would add. For that the BUY attempts the gate refused are replayed too
(``--outcomes``: a folder of PROD ``logger/order_outcomes_<date>.log``, kept since 10 Dec 2026), and the same
logs give rtrade's quotes, whose own references (``rtrade_buy_reference`` / ``rtrade_sell_reference``) read
the same open fills.

Data: ``cachedb/account/cache_order_filled_<venue>.json`` and ``cachedb/prices/cache_sparse_price_<SYMBOL>.jsonl``
of --root (the DEV copy of PROD).

Usage (repository root, on DEV):
    python -m offline.research.profit_window.buy_engine_replay --root ~/mptrade [--outcomes DIR] [--days N]
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import os
import statistics
import time

import numpy as np

import order_guard
from botcore import normalize_side, profit_diff_pct
from offline.research.profit_window.fills_replay import MIN_USD, SYMBOLS, FillHistory, load_fills, load_prices
from providers import order_id_context

REGIMES = ("bull", "flat", "bear")
HORIZON_S = 72 * 3600.0
ATTEMPT_GAP_S = 3600.0  # refused attempts of one signal repeat every few seconds: one per symbol and hour
QUOTE_GAP_S = 600.0  # rtrade re-quotes every half minute: one quote per symbol, side and ten minutes
LONG_WINDOW_LIVE_TS = 1797253800.0  # 14 Dec 2026 13:10 UTC: binance_window_h went from 14 to 180 days (a963e9300)
SELL_STYLE = (
    ("SELL-style", {}),
    ("SELL-style, sales kept", {"keep_sales": True}),
    ("SELL-style, whole orders", {"whole": True}),
    ("SELL-style, sales kept, whole orders", {"keep_sales": True, "whole": True}),
)
CLASSES = (
    ("both pass", lambda w, a, q: w and a >= q - 1e-12),
    ("walker passes, the other cuts", lambda w, a, q: w and 1e-12 < a < q - 1e-12),
    ("walker passes, the other refuses", lambda w, a, q: w and a <= 1e-12),
    ("walker refuses, the other passes", lambda w, a, q: not w and a >= q - 1e-12),
    ("walker refuses, the other passes a part", lambda w, a, q: not w and 1e-12 < a < q - 1e-12),
    ("both refuse", lambda w, a, q: not w and a <= 1e-12),
)


def _walker_window_ref(opp_orders, same_orders=None, order_type="SELL", *, margin_pct=None, reference_mode=None,
                       order_qty=None):
    """``order_guard.active_cycle_window_ref`` as it was until the lot book replaced its own walk: each
    same-side fill closes the most recent opposite fills first (``margin_pct`` is not read)."""
    side = normalize_side(order_type)
    mode = order_guard.validate_profit_guard_mode_cfg(reference_mode or "strict")
    valid_opp = [row for row in map(order_guard._order_ts_qty_price, opp_orders or ()) if row[2] > 0]
    if side not in ("BUY", "SELL") or mode == "off" or not valid_opp:
        return None
    every = order_guard._aggregate_reference_prices([(q, px) for _, q, px in valid_opp], valid_opp, side, mode, order_qty)
    valid_same = [row for row in map(order_guard._order_ts_qty_price, same_orders or ()) if row[0] > 0 and row[1] > 0]
    if len(valid_opp) <= 1 or not valid_same or not all(ts > 0 and q > 0 for ts, q, _ in valid_opp):
        return every
    lots = []  # [remaining quantity, initial quantity, price, time]
    for ts, is_same, qty, px in sorted(
        [(ts, 0, q, px) for ts, q, px in valid_opp] + [(ts, 1, q, px) for ts, q, px in valid_same], key=lambda e: e[:2]
    ):
        if not is_same:
            lots.append([qty, qty, px, ts])
            continue
        while lots and qty > 1e-12:
            if lots[-1][0] <= qty + 1e-12:
                qty -= lots.pop()[0]
            else:
                lots[-1][0] -= qty
                qty = 0.0
                if lots[-1][0] <= lots[-1][1] * 0.02 + 1e-12:
                    lots.pop()
    lots = [lot for lot in lots if lot[0] > lot[1] * 0.02 + 1e-12]
    if not lots:
        return every
    return order_guard._aggregate_reference_prices(
        [(lot[0], lot[2]) for lot in lots], [(lot[3], lot[0], lot[2]) for lot in lots], side, mode, order_qty
    )


@contextlib.contextmanager
def walker():
    """Inside the block the gate walks the fills the old way."""
    built = order_guard.active_cycle_window_ref
    order_guard.active_cycle_window_ref = _walker_window_ref
    try:
        yield
    finally:
        order_guard.active_cycle_window_ref = built


def regime_windows(margins) -> dict:
    """Per regime, the nested windows the gate reads (seconds, shortest first)."""
    tiers = {trend: order_guard._dynamic_window_sec_for_trend("BUY", trend, margins) for trend in REGIMES}
    return {trend: sorted({tiers[trend]} | {s for s in tiers.values() if s < tiers[trend]}) for trend in REGIMES}


def gate_passes(hist, symbol, price, qty, window_s, margin) -> bool:
    ref = order_guard._nested_dynamic_window_ref(hist, symbol, "BUY", window_s, None, qty)
    return ref is None or profit_diff_pct("BUY", price, ref) >= margin


def sell_style_qty(hist, symbol, price, qty, windows_s, margin, *, keep_sales=False, whole=False) -> float:
    """Quantity of a BUY of ``qty`` at ``price`` the book lets through when judged lot by lot (0 = refused).

    ``keep_sales``: a window whose sales are all bought back counts every one of them again.
    ``whole``: an order larger than the sales it clears is refused, not cut.
    """
    allowed = qty
    for win_s in windows_s:
        sells = hist.get_orders(symbol, "SELL", win_s)
        lots = order_guard.open_lots(
            sells, hist.get_orders(symbol, "BUY", win_s), "BUY", margin, None, order_id_context.ISOLATED_FILL_OWNERS
        )
        if not lots and keep_sales:
            lots = order_guard.open_lots(sells, (), "BUY", margin, None, order_id_context.ISOLATED_FILL_OWNERS)
        ref, cap = order_guard.lot_reference(lots, "BUY", price, margin, qty)
        if ref is None:
            continue
        if profit_diff_pct("BUY", price, ref) < margin or (cap is not None and whole):
            return 0.0
        if cap is not None:
            allowed = min(allowed, cap)
    return allowed


def outcome(t, p, ts, px, margin):
    """``(tp, h72, reached)`` of a buy at ``px``; None before 72 hours of prices exist after it."""
    a, b = np.searchsorted(t, ts), np.searchsorted(t, ts + HORIZON_S)
    if b >= len(t) or a >= len(t) or t[a] - ts > 1800.0:
        return None
    h72 = p[b] / px - 1.0
    reached = bool(p[a:b].max() >= px * (1.0 + margin / 100.0))
    return (margin / 100.0 if reached else h72), h72, reached


def judge(hist, symbol, ts_ms, price, qty, windows, margin) -> dict:
    """Per regime, what each engine lets through of a BUY of ``qty``: the two gates with the quantity and
    without it (True / False), and the SELL-style variants (a quantity)."""
    hist.now_ms = ts_ms
    out = {}
    for trend, wins in windows.items():
        with walker():
            old = [gate_passes(hist, symbol, price, q, wins[-1], margin) for q in (qty, None)]
        out[trend] = {
            "walker": old[0], "walker_unsized": old[1],
            "built": gate_passes(hist, symbol, price, qty, wins[-1], margin),
            "built_unsized": gate_passes(hist, symbol, price, None, wins[-1], margin),
            **{name: sell_style_qty(hist, symbol, price, qty, wins, margin, **kw) for name, kw in SELL_STYLE},
        }
    return out


def history(root: str, venue: str, symbol: str):
    hist = FillHistory(venue)
    hist.rows = load_fills(root, venue, symbol)
    return hist


def replay_fills(root: str, venue: str, symbol: str, windows) -> list:
    t, p = load_prices(root, symbol)
    margin = order_guard.get_margin_cfg(venue)
    hist = history(root, venue, symbol)
    out = []
    for r in hist.rows:
        usd = r["price"] * r["quantity"]
        if r["side"] != "BUY" or usd < MIN_USD or order_id_context.is_isolated_owner_row(r):
            continue
        res = outcome(t, p, r["timestamp"] / 1000.0, r["price"], margin)
        if res is None:
            continue
        out.append({
            "symbol": symbol, "ts": r["timestamp"] / 1000.0, "px": r["price"], "qty": r["quantity"], "usd": usd,
            "owner": order_id_context.fill_owner(r), "out": res,
            "v": judge(hist, symbol, r["timestamp"], r["price"], r["quantity"], windows, margin),
        })
    return out


def line(label: str, rows: list) -> str:
    """``rows`` = (usd, (tp, h72, reached)) of the buys or parts of buys in a class."""
    if not rows:
        return f"    {label:40s} none"
    w = np.array([usd for usd, _ in rows])
    tp, h72, reached = (np.array([out[k] for _, out in rows], dtype=float) for k in range(3))
    return (
        f"    {label:40s} n {len(rows):4d}  {w.sum():8.0f} USD | tp {100 * (tp * w).sum() / w.sum():+6.2f}% = "
        f"{(tp * w).sum():+7.0f} USD, reached {100 * (reached * w).sum() / w.sum():3.0f}% | "
        f"h72 {100 * (h72 * w).sum() / w.sum():+6.2f}% = {(h72 * w).sum():+7.0f} USD"
    )


def report(title: str, buys: list, walker_key: str, other: str, classes: bool = True) -> None:
    """Cross-tab of the walker against another engine (a pass flag or an allowed quantity per buy)."""
    print(f"== {title} | {walker_key} vs {other}: {len(buys)} buys, {sum(b['usd'] for b in buys):.0f} USD")
    for trend in REGIMES:
        print(f"  -- regime {trend}")
        removed, added = [], []
        for label, pick in CLASSES:
            rows = []
            for b in buys:
                v = b["v"][trend]
                allowed = v[other] if not isinstance(v[other], bool) else (b["qty"] if v[other] else 0.0)
                if pick(v[walker_key], allowed, b["qty"]):
                    rows.append((b["usd"], b["out"]))
                    if v[walker_key] and allowed < b["qty"] - 1e-12:
                        removed.append(((b["qty"] - allowed) * b["px"], b["out"]))
                    if not v[walker_key] and allowed > 1e-12:
                        added.append((allowed * b["px"], b["out"]))
            if classes:
                print(line(label, rows))
        print(line("=> the other would not have bought", removed))
        print(line("=> the other would have bought", added))


def read_outcomes(folder: str):
    """Rows ``(ts, symbol, side, price, quantity or None, outcome, reason, kind)`` of the order outcome logs,
    whose lines are ``ts|symbol|side|price|qty|outcome|reason|file|kind|...``."""
    for path in sorted(glob.glob(os.path.join(folder, "order_outcomes_*.log"))):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                f = raw.rstrip("\n").split("|")
                if len(f) < 9 or f[2] not in ("BUY", "SELL") or f[7] != "market_api.py":
                    continue
                try:
                    yield float(f[0]), f[1], f[2], float(f[3]), (float(f[4]) if f[4] else None), f[5], f[6], f[8]
                except ValueError:
                    continue


def report_attempts(root: str, folder: str, windows) -> None:
    """The fleet's BUY attempts the profit gate refused (rtrade's quotes aside), one per symbol and hour, judged
    at the median size of its accepted buys."""
    attempts, sizes, last = [], {}, {}
    for ts, sym, side, px, qty, result, reason, kind in read_outcomes(folder):
        if side != "BUY" or kind.startswith("rtrade"):
            continue
        if result == "accepted" and qty:
            sizes.setdefault(sym, []).append(qty * px)
        elif result == "refused" and reason == "profit_guard" and ts - last.get(sym, 0.0) >= ATTEMPT_GAP_S:
            last[sym] = ts
            attempts.append((ts, sym, px, kind))
    sizes = {sym: statistics.median(v) for sym, v in sizes.items()}
    venue_of = {sym: venue for venue, sym in SYMBOLS}
    attempts = [a for a in attempts if a[1] in venue_of and a[1] in sizes]
    print(f"== BUY attempts the profit gate refused: {len(attempts)}, one per symbol and hour; judged at the median "
          f"accepted size ({', '.join(f'{s} {u:.0f} USD' for s, u in sorted(sizes.items()))})")
    data = {sym: (history(root, venue_of[sym], sym), load_prices(root, sym), order_guard.get_margin_cfg(venue_of[sym]))
            for sym in {a[1] for a in attempts}}
    verdicts = []
    for ts, sym, px, kind in attempts:
        hist, _prices, margin = data[sym]
        verdicts.append(judge(hist, sym, ts * 1000.0, px, sizes[sym] / px, windows, margin))
    for trend in REGIMES:
        rows = [
            (at, v[trend]["SELL-style"] * at[2])
            for at, v in zip(attempts, verdicts) if v[trend]["SELL-style"] > 1e-12
        ]
        usd = sum(part for _, part in rows)
        now = sum(part * (data[at[1]][1][1][-1] / at[2] - 1.0) for at, part in rows)
        print(f"  -- regime {trend}: without a quantity the walker refuses {sum(not v[trend]['walker_unsized'] for v in verdicts)} "
              f"and the gate as built {sum(not v[trend]['built_unsized'] for v in verdicts)} (different verdicts: "
              f"{sum(v[trend]['walker_unsized'] != v[trend]['built_unsized'] for v in verdicts)}); SELL-style would have "
              f"bought on {len(rows)}, {usd:.0f} USD" + (f", now {100 * now / usd:+.2f}% = {now:+.0f} USD" if usd else ""))


def report_rtrade(root: str, folder: str) -> None:
    """rtrade's quotes: its BUY and SELL references read the same open fills, so they move with the book."""
    venue_of = {sym: venue for venue, sym in SYMBOLS}
    quotes, last = [], {}
    for ts, sym, side, px, _qty, result, reason, kind in read_outcomes(folder):
        if kind.startswith("rtrade") and sym in venue_of and ts - last.get((sym, side), 0.0) >= QUOTE_GAP_S:
            last[(sym, side)] = ts
            quotes.append((ts, sym, side, px, result, reason))
    hists = {sym: history(root, venue_of[sym], sym) for sym in {q[1] for q in quotes}}
    stats = {}
    for ts, sym, side, px, result, reason in quotes:
        hist, venue = hists[sym], venue_of[sym]
        hist.now_ms = ts * 1000.0
        mode = order_guard.get_profit_guard_mode_cfg(venue, side, module="rtrade")
        window_s = order_guard.get_window_cfg(venue, sym, side, module="rtrade")
        margin = order_guard.get_margin_cfg(venue)
        new = order_guard.window_reference(hist, sym, side, window_s, reference_mode=mode, module="rtrade")
        with walker():
            old = order_guard.window_reference(hist, sym, side, window_s, reference_mode=mode, module="rtrade")
        passes = [ref is None or profit_diff_pct(side, px, ref) >= margin for ref in (old, new)]
        s = stats.setdefault(
            (sym, side, mode, window_s / 3600.0),
            {"n": 0, "ref": 0, "to_no": 0, "to_pass": 0, "gap": 0.0, "judged": 0, "old_live": 0, "new_live": 0},
        )
        if ts < LONG_WINDOW_LIVE_TS and (result == "accepted" or reason == "profit_guard"):
            s["judged"] += 1  # the live gate, then on the 14-day window, let it through or refused it
            s["old_live"] += passes[0] == (result == "accepted")
            s["new_live"] += passes[1] == (result == "accepted")
        s["n"] += 1
        s["ref"] += old != new
        s["to_no"] += passes[0] and not passes[1]
        s["to_pass"] += passes[1] and not passes[0]
        if old and new:
            s["gap"] = max(s["gap"], abs(new / old - 1.0))
    print(f"== rtrade quotes ({len(quotes)}, one per symbol, side and ten minutes): its reference by the walker and as built")
    for (sym, side, mode, hours), s in sorted(stats.items()):
        print(f"    {sym} {side:4s} mode {mode:7s} window {hours:6.0f}h: {s['n']:4d} quotes, reference differs on {s['ref']} "
              f"(largest gap {100 * s['gap']:.2f}%), pass -> refused on {s['to_no']}, refused -> pass on {s['to_pass']}; "
              f"of {s['judged']} quotes the live gate judged on its 14-day window the walker returns its verdict on "
              f"{s['old_live']}, the gate as built on {s['new_live']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.getcwd(), help="workspace with cachedb/ (default: the current directory)")
    ap.add_argument("--days", type=float, default=60.0, help="length of the recent period reported separately")
    ap.add_argument("--outcomes", default=None, help="folder with PROD logger/order_outcomes_<date>.log files")
    args = ap.parse_args()
    windows = regime_windows(order_guard._load_margins())
    print("nested windows per regime (hours):", {k: [s / 3600.0 for s in v] for k, v in windows.items()})
    buys = [b for venue, sym in SYMBOLS for b in replay_fills(args.root, venue, sym, windows)]
    recent = [b for b in buys if b["ts"] >= time.time() - args.days * 86400.0]
    report("all history, an order with its quantity", buys, "walker", "built")
    report("all history, an order sized after the gate (tradeall)", buys, "walker_unsized", "built_unsized")
    report(f"last {args.days:g} days, an order with its quantity", recent, "walker", "built", classes=False)
    print("== buys the walker and the gate as built judge differently in some regime")
    for b in sorted(buys, key=lambda x: x["ts"]):
        diff = [
            f"{trend}{'' if key == 'walker' else ' unsized'}: {'pass' if b['v'][trend][key] else 'no'} -> "
            f"{'pass' if b['v'][trend][new] else 'no'}"
            for trend in REGIMES for key, new in (("walker", "built"), ("walker_unsized", "built_unsized"))
            if b["v"][trend][key] != b["v"][trend][new]
        ]
        if diff:
            print(f"    {time.strftime('%d %b %Y %H:%M', time.gmtime(b['ts']))} UTC {b['symbol']:9s} {b['px']:<10.6g} "
                  f"{b['usd']:6.0f} USD {b['owner']:13s} tp {100 * b['out'][0]:+.2f}% h72 {100 * b['out'][1]:+.2f}% | {'; '.join(diff)}")
    for name, _kw in SELL_STYLE:
        report("all history, an order with its quantity", buys, "walker", name, classes=False)
    report("all history, an order sized after the gate (tradeall)", buys, "walker_unsized", "SELL-style", classes=False)
    report(f"last {args.days:g} days, an order with its quantity", recent, "walker", "SELL-style", classes=False)
    if args.outcomes:
        report_attempts(args.root, args.outcomes, windows)
        report_rtrade(args.root, args.outcomes)


if __name__ == "__main__":
    main()
