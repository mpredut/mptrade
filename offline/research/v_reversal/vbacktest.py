"""Backtester for the V-reversal detectors on 1-second data.

Usage:
  python vbacktest.py DATA_FILE [--placebo] [--split 0.6] [--out results.json]

Execution model (explicit, conservative):
  - A signal is known at the close of second i. The order fills at second i + L.
    "ideal" latency: L = 1 second. "real" latency: L uniform in 2..9 seconds (measured order path), drawn per order.
  - Market BUY fills at the HIGH of the fill second; market SELL fills at the LOW of the fill second.
  - Fee 7.5 bps per side (taker and maker alike on this account tier).
  - Take-profit is a resting limit SELL (fills at its price when a later second trades strictly above it);
    stop-loss is a market SELL triggered by a 1-second close at or below the stop, then filled with latency.
    If both trigger in the same second the stop is assumed (worst case).
  - Resting-bid (maker) entries fill at the bid price when a second's low trades strictly below it.
Scoring: raw net results per trade, never against a same-day or same-block mean. Errors are clustered by UTC day.
The series is processed in 3-day segments with a 25-hour warm-up so memory stays low on a shared host.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import vdetect
import vsensors

FEE = 7.5e-4
HORIZONS = (30, 120, 300, 900, 3600)
TPSL = ((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (2.0, 1.0))
MAX_HOLD = 3600
KIN_MAX_HOLD = 900
KIN_SAFETY_PCT = 1.5
EXIT_NAMES = [f"hold_{h}s" for h in HORIZONS] + [f"tp{tp:g}_sl{sl:g}" for tp, sl in TPSL] + ["kinematic"]
SEG = 3 * 86400
WARM = 90000
TAIL = MAX_HOLD + 30
BID_GRID = (4.0, 6.0, 8.0, 12.0)
ARM_GRID = (0, 1, 2)


FILL_MODE = "worst"      # "worst": market fills at the worst print of the fill second; "close": at its close (optimistic)


def simulate(entry_idx, entry_px, exit_lat, w, S, fee=FEE):
    """Net return (bps) of each exit for long trades entered at ``entry_idx`` (segment indices) at ``entry_px``."""
    close, high = w["close"], w["high"]
    low = w["low"] if FILL_MODE == "worst" else w["close"]
    v30, a30 = S["v30"], S["a30"]
    n = len(close)
    out = np.full((len(entry_idx), len(EXIT_NAMES)), np.nan)
    net = lambda px_out, px_in: ((px_out * (1.0 - fee)) / (px_in * (1.0 + fee)) - 1.0) * 1e4
    for row, (f, pe, lx) in enumerate(zip(entry_idx, entry_px, exit_lat)):
        if f + MAX_HOLD + 12 >= n:
            continue
        col = 0
        for h in HORIZONS:
            out[row, col] = net(low[f + h + lx], pe); col += 1
        hi = high[f + 1:f + 1 + MAX_HOLD]; cl = close[f + 1:f + 1 + MAX_HOLD]
        for tp, sl in TPSL:
            tp_px = pe * (1.0 + tp / 100.0); sl_px = pe * (1.0 - sl / 100.0)
            jt = np.argmax(hi > tp_px) if (hi > tp_px).any() else MAX_HOLD + 1
            js = np.argmax(cl <= sl_px) if (cl <= sl_px).any() else MAX_HOLD + 1
            if js <= jt and js <= MAX_HOLD:
                out[row, col] = net(low[f + 1 + js + lx], pe)
            elif jt <= MAX_HOLD:
                out[row, col] = net(tp_px, pe)
            else:
                out[row, col] = net(low[f + MAX_HOLD + lx], pe)
            col += 1
        a0, a1 = f + 10, f + KIN_MAX_HOLD
        cond = ((v30[a0:a1] > 0) & (a30[a0:a1] < 0)) | (close[a0:a1] <= pe * (1.0 - KIN_SAFETY_PCT / 100.0))
        j = a0 + int(np.argmax(cond)) if cond.any() else a1
        out[row, col] = net(low[j + lx], pe)
    return out


def run(series: dict, mirror: bool = False, with_random: bool = True) -> dict:
    """Run every detector/threshold/latency model over the series; return per-variant trade arrays (global indices)."""
    n = series["n"]
    rng = np.random.default_rng(5)
    lat_real_in = rng.integers(2, 10, size=n).astype(np.int8)
    lat_real_out = rng.integers(2, 10, size=n).astype(np.int8)
    res: dict = {}

    def add(key, gidx, nets):
        r = res.setdefault(key, {"idx": [], "net": []})
        r["idx"].append(gidx); r["net"].append(nets)

    for a in range(WARM, n - TAIL, SEG):
        b = min(a + SEG, n - TAIL)
        lo, hi = a - WARM, min(n, b + TAIL)
        w = vsensors.cut(series, lo, hi)
        if mirror:
            w = vsensors.mirror(w)
        S = vsensors.build_sensors(w)
        fee = 0.0 if mirror else FEE
        for name, (_desc, grid) in vdetect.GRID.items():
            for k in grid:
                ev = vdetect.events(vdetect.detect(name, k, w, S))
                ev = ev[(ev + lo >= a) & (ev + lo < b)]
                for lat_name in ("ideal", "real"):
                    l_in = np.ones(len(ev), dtype=int) if lat_name == "ideal" else lat_real_in[ev + lo].astype(int)
                    l_out = np.ones(len(ev), dtype=int) if lat_name == "ideal" else lat_real_out[ev + lo].astype(int)
                    f = ev + l_in
                    add((name, k, lat_name), ev + lo, simulate(f, w["high" if FILL_MODE == "worst" else "close"][f], l_out, w, S, fee))
        if not mirror:
            for m in BID_GRID:
                idx, px = vdetect.resting_bid_fills(w, S, m)
                keep = (idx + lo >= a) & (idx + lo < b)
                idx, px = idx[keep], px[keep]
                for lat_name in ("ideal", "real"):
                    l_out = np.ones(len(idx), dtype=int) if lat_name == "ideal" else lat_real_out[idx + lo].astype(int)
                    add(("resting_bid", m, lat_name), idx + lo, simulate(idx, px, l_out, w, S, fee))
            for k in ARM_GRID:
                idx, px = vdetect.armed_round_bid_fills(w, S, k)
                keep = (idx + lo >= a) & (idx + lo < b)
                idx, px = idx[keep], px[keep]
                for lat_name in ("ideal", "real"):
                    l_out = np.ones(len(idx), dtype=int) if lat_name == "ideal" else lat_real_out[idx + lo].astype(int)
                    add(("armed_round_bid", k, lat_name), idx + lo, simulate(idx, px, l_out, w, S, fee))
        if with_random:
            ev = np.sort(rng.choice(np.arange(a - lo, b - lo), size=min(400, (b - a) // 600), replace=False))
            for lat_name in ("ideal", "real"):
                l_in = np.ones(len(ev), dtype=int) if lat_name == "ideal" else lat_real_in[ev + lo].astype(int)
                l_out = np.ones(len(ev), dtype=int) if lat_name == "ideal" else lat_real_out[ev + lo].astype(int)
                f = ev + l_in
                add(("random_entry", 0.0, lat_name), ev + lo, simulate(f, w["high" if FILL_MODE == "worst" else "close"][f], l_out, w, S, fee))
        del S, w
    return {k: {"idx": np.concatenate(v["idx"]), "net": np.concatenate(v["net"], axis=0)} for k, v in res.items()}


def summarize(idx, net, t0, lo_idx, hi_idx):
    """Stats per exit over trades with lo_idx <= idx < hi_idx: n, mean, clustered SE, win rate, worst, total (bps)."""
    m = (idx >= lo_idx) & (idx < hi_idx) & np.isfinite(net).all(axis=1)
    idx, net = idx[m], net[m]
    out = {"n": int(len(idx))}
    if len(idx) == 0:
        return out
    day = (t0 // 1000 + idx) // 86400
    uk, inv = np.unique(day, return_inverse=True)
    out["days"] = int(len(uk))
    for j, name in enumerate(EXIT_NAMES):
        x = net[:, j]
        cnt = np.bincount(inv); per = np.bincount(inv, weights=x) / cnt
        wgt = cnt / cnt.sum()
        se = float(np.sqrt(np.sum((wgt * (per - x.mean())) ** 2) * len(per) / max(len(per) - 1, 1))) if len(per) > 1 else float("nan")
        out[name] = {"mean": float(x.mean()), "se": se, "win": float(100.0 * np.mean(x > 0)), "worst": float(x.min()),
                     "median": float(np.median(x)), "total": float(x.sum())}
    return out


def fmt_param(name, k):
    if name in vdetect.GRID or name == "armed_round_bid":
        return vsensors.LEVEL_LABELS[int(k)]
    return f"{k:g}x usual 5m move" if name == "resting_bid" else "-"


def fmt_row(label, st, exits):
    if st.get("n", 0) == 0:
        return f"  {label:44} n=   0"
    parts = [f"{st[e]['mean']:+7.1f} ({st[e]['win']:3.0f}%)" for e in exits]
    return f"  {label:44} n={st['n']:4d} d={st.get('days', 0):2d} | " + " | ".join(parts)


def report(series, res, split, title, mirror=False):
    n = series["n"]; t0 = series["t0"]
    cut_i = int(n * split)
    lines = [f"\n=== {title} ===",
             f"in-sample: first {split:.0%} of the data; out-of-sample: the rest. Values: mean net bps per trade (win rate)."]
    exits = EXIT_NAMES if not mirror else EXIT_NAMES[: len(HORIZONS)]
    lines.append("  " + " " * 44 + "              | " + " | ".join(f"{e:>14}" for e in exits))
    summary = {}
    names = list(vdetect.GRID) + ([] if mirror else ["resting_bid", "armed_round_bid"]) + (["random_entry"] if ("random_entry", 0.0, "real") in res else [])
    for lat in ("ideal", "real"):
        lines.append(f" latency model: {lat} ({'1 s' if lat == 'ideal' else '2-9 s'})")
        for name in names:
            grid = vdetect.GRID[name][1] if name in vdetect.GRID else {"resting_bid": BID_GRID, "armed_round_bid": ARM_GRID}.get(name, (0.0,))
            best_k, best_val = None, -1e18
            for k in grid:                                     # threshold chosen on the in-sample part only
                r = res.get((name, k, "real"))
                if r is None:
                    continue
                st = summarize(r["idx"], r["net"], t0, 0, cut_i)
                key_exit = "hold_300s"
                if st.get("n", 0) >= 8 and st[key_exit]["mean"] > best_val:
                    best_k, best_val = k, st[key_exit]["mean"]
            if best_k is None:
                best_k = grid[0]
            r = res.get((name, best_k, lat))
            if r is None:
                continue
            st_is = summarize(r["idx"], r["net"], t0, 0, cut_i)
            st_oos = summarize(r["idx"], r["net"], t0, cut_i, n)
            lines.append(fmt_row(f"{name} [{fmt_param(name, best_k)}] IN", st_is, exits))
            lines.append(fmt_row(f"{name} [{fmt_param(name, best_k)}] OUT", st_oos, exits))
            summary[f"{name}|{lat}"] = {"k": best_k, "is": st_is, "oos": st_oos}
    return "\n".join(lines), summary


def full_grid(series, res, split):
    n = series["n"]; t0 = series["t0"]; cut_i = int(n * split)
    rows = []
    for (name, k, lat), r in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        for part, lo_i, hi_i in (("is", 0, cut_i), ("oos", cut_i, n), ("all", 0, n)):
            rows.append({"detector": name, "k": k, "latency": lat, "part": part, **summarize(r["idx"], r["net"], t0, lo_i, hi_i)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--split", type=float, default=0.6)
    ap.add_argument("--placebo", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--fill", choices=("worst", "close"), default="worst")
    args = ap.parse_args()
    global FILL_MODE
    FILL_MODE = args.fill
    series = vsensors.load_series(args.data)
    label = args.data.split("/")[-1]
    if args.placebo:
        series = vsensors.sign_flip_placebo(series)
        label += " [PLACEBO: random sign on every 1-second return]"
    import datetime as dt
    span = f"{dt.datetime.utcfromtimestamp(series['t0'] / 1000):%d %b %Y %H:%M} UTC + {series['n'] / 86400:.1f} days"
    print(f"{label}: {series['n']} seconds ({span}); price {series['close'][0]:.6g} -> {series['close'][-1]:.6g}; fill model: {FILL_MODE}")
    res_buy = run(series)
    txt, summ_buy = report(series, res_buy, args.split, "BUY side (V with the point down), net of fees and slippage")
    print(txt)
    res_sell = run(series, mirror=True, with_random=True)
    txt, summ_sell = report(series, res_sell, args.split,
                            "SELL side (inverted V): price move in the seller's favor after the signal, bps, no fees", mirror=True)
    print(txt)
    if args.out:
        json.dump({"label": label, "buy": summ_buy, "sell": summ_sell,
                   "grid_buy": full_grid(series, res_buy, args.split), "grid_sell": full_grid(series, res_sell, args.split)},
                  open(args.out, "w"), indent=0)
        np.savez_compressed(args.out.replace(".json", "_trades.npz"),
                            **{f"{k[0]}|{k[1]:g}|{k[2]}|idx": v["idx"] for k, v in res_buy.items()},
                            **{f"{k[0]}|{k[1]:g}|{k[2]}|net": v["net"] for k, v in res_buy.items()})


if __name__ == "__main__":
    sys.exit(main())
