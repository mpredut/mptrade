"""Campaign-anchor policy replay for AssetGuardian BUY ladders (research only, no fleet import).

Compares anchor/reset policies on 1-minute bars of the traded pairs (PROD 365d archive resampled)
and reports what each policy would have bought, caught and left stuck:
  P0   today: trigger drawdown vs the rolling 24h max, reset within RECOVERY_RESET_PCT of it.
  P1   hybrid: trigger drawdown vs the campaign high-water peak (updates up only), reset unchanged.
  P1b  P1 + one-sided tolerance band (pp) on tier triggers, floored at RECOVERY_RESET_PCT + 0.5.
  P2_T P1 + anchor expiry: after T hours without a reset, re-anchor to the rolling max WITHOUT
       refilling budget or clearing completed tiers (the knife brake).
  P3_Z P1 + reference decay: re-anchor (no refill) once the rolling max sits Z% below the peak.

Assumptions, identical across policies so only the entry policy differs: fill at the trigger
minute close (near-market crossing limit), one fill per tier per campaign, exit at the first
canonical SELL tier growth above entry (profit-only), 0.20% round-trip cost, neutral p3b buy
multiplier, volatility multiplier reused from the fleet function, normalized 10000 quote cash
at campaign creation. Open lots at the end of the series are reported as stuck with their
unrealized PnL; worst MAE is the deepest adverse excursion of any lot while held.

Read the realized column with the open one: every campaign here gets a fresh 10000, so a policy that
buys more shows more of both. replay_regimes.py repeats the comparison on one finite account per
calendar year (2021-2026); there the campaign anchor costs about 1 pp of the account in a falling
year (TAO 2025 -4.7, 2026 -3.4) and adds 2-3 pp in a rising BTC year, and the episode refill adds
nothing on the traded pairs.

Usage: python replay_campaigns.py <bars.csv> <label> [...]   (bars: m,c,h,l with m = epoch sec)
"""
import math
import sys
import os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import assetguardian as ag

COST = 0.20
DAY = 1440
WINDOW = int(ag.ASSET_REFERENCE_MINUTES_BACK_DEFAULT)
CASH = 10000.0
EXIT_PCT = ag.SELL_TIERS[0][0]
RESET = ag.RECOVERY_RESET_PERCENT
FLOOR = RESET + 0.5
EET = 2 * 3600
KNOWN_WINDOWS = (
    ("2026-12-05 00:30", "2026-12-05 02:00"),
    ("2026-12-11 09:30", "2026-12-11 10:30"),
    ("2026-12-11 16:30", "2026-12-11 17:30"),
)


def load(path):
    f = pd.read_csv(path)
    m = f["m"].to_numpy(np.int64) // 60
    grp = f.groupby(m)
    bars = pd.DataFrame({"c": grp["c"].last(), "h": grp["h"].max(), "l": grp["l"].min()})
    idx = pd.RangeIndex(bars.index[0], bars.index[-1] + 1)
    bars = bars.reindex(idx)
    c = bars["c"].ffill().to_numpy(float)
    h = bars["h"].where(bars["h"].notna(), bars["c"]).ffill().to_numpy(float)
    lo = bars["l"].where(bars["l"].notna(), bars["c"]).ffill().to_numpy(float)
    return idx.to_numpy(np.int64) * 60, c, h, lo


def vol_mult_vectorized(t, c):
    """Vectorized mirror of ag._compute_symbol_volatility_multiplier_arrays on 1-minute bars.

    Bucket-last prices (bucket = AG_ORDER_MAX_AGE_SEC), mean abs bucket return over the reference
    window, sqrt ratio to the configured reference step, clamped to the fleet bounds. Uses the last
    COMPLETED bucket per minute (no lookahead); partial-bucket edges differ from the live function
    by at most one bucket, which is immaterial for policy comparison.
    """
    n = len(c)
    bucket = int(max(60.0, ag.ORDER_MAX_AGE_SECONDS) // 60)
    ref_step = (ag.RECOVERY_RESET_PERCENT + 0.5 * ag.NEAR_TRIGGER_DISTANCE_PCT) / math.sqrt(WINDOW * 60.0 / (bucket * 60.0))
    lo, hi = ag._volatility_mult_bounds()
    m0 = int(t[0] // 60)
    offset = (bucket - 1 - m0 % bucket) % bucket
    bp = c[offset::bucket]
    if len(bp) < 9:
        return np.ones(n)
    absret = np.abs(np.diff(bp) / bp[:-1]) * 100.0
    mean = pd.Series(absret).rolling(WINDOW // bucket, min_periods=8).mean().to_numpy()
    b0 = (m0 + offset) // bucket
    j = (m0 + np.arange(n)) // bucket - b0 - 2
    vol = np.ones(n)
    ok_idx = np.flatnonzero((j >= 0) & (j < len(mean)))
    vals = mean[j[ok_idx]]
    sel = ok_idx[np.isfinite(vals) & (vals > 0)]
    vol[sel] = np.round(np.clip(np.sqrt(mean[j[sel]] / ref_step), lo, hi), 4)
    return vol


def dips(c, n, min_fall=1.5):
    """Episode falls of >=min_fall% in 60m whose bottom retraces >=50% within 4h: (bottom_i, fall_pct).

    1.5%: the recent ordinary V-bottoms (11-14 Dec) are only ~-1.5..-2% point-to-point in 60m
    (peak-to-trough -2.8/-3.3% in under an hour), so 2-3% detectors miss them entirely.
    """
    out = []
    prev = -(10**9)
    mv = np.zeros(n)
    mv[60:] = (c[60:] / c[:-60] - 1.0) * 100.0
    for i in np.flatnonzero(mv <= -min_fall):
        if i - prev <= DAY:
            prev = i
            continue
        prev = i
        seg = c[i : i + 241]
        b = int(np.argmin(seg)) + i
        fall = (c[b] / c[i - 60] - 1.0) * 100.0
        after = c[b : b + 241]
        if len(after) and (after.max() - c[b]) >= 0.5 * (c[i - 60] - c[b]):
            out.append((b, fall))
    return out


def simulate(t, c, vol, rmax, policy, dip_list, lo=WINDOW, hi=None, finite=False, bull=None, bear=None, size=None):
    """Replay one policy over minutes [lo, hi); lots still open at hi are marked at c[hi - 1].

    policy = (mode, expiry_min, decay_pct, band, refill_share, recycle). recycle: a tier whose lot
    was sold at profit inside the same campaign is re-armed with the returned cash, and may buy
    again only at or below its last fill (no extra cash deployed, unlike the episode refill).
    finite: one account of CASH as live sizes it (a campaign's tiers are shares of the free cash at
    its creation, a buy is capped by the free cash, a sale returns its proceeds); the default gives
    every campaign a fresh CASH however much is already stuck in open lots.
    bull / bear: a per-minute boolean regime known at that minute and (mode, refill_share, buy_scale)
    used while it is False; `policy` applies while it is True. size: a per-minute buy scale instead.
    """
    bull_mode, bull_share = policy[0], (tuple(policy) + (0.0,))[4]
    mode, t_min, z_pct, band, share, recycle = (tuple(policy) + (0.0, False))[:6]
    n = len(c) if hi is None else hi
    camp = None
    camp_seq = 0
    live = []
    free = CASH
    refills = 0
    lots = []
    buys = []
    realized = 0.0
    worst_mae = 0.0
    max_deployed = 0.0
    for i in range(max(lo, WINDOW), n):
        px = c[i]
        scale = 1.0
        if bull is not None:
            mode, share, scale = (bull_mode, bull_share, 1.0) if bull[i] else bear
        roll_dd = (px / rmax[i] - 1.0) * 100.0
        if camp is not None and abs(roll_dd) < RESET:
            camp = None
        if camp is None:
            if abs(roll_dd) >= max(FLOOR, ag._trigger_threshold_for_buy_tier(ag.BUY_TIERS[0][0], 1.0, vol[i]) - band):
                camp_seq += 1
                camp = {"peak": rmax[i], "born": i, "anch": i, "done": set(), "spent": {}, "cap": {},
                        "id": camp_seq, "init": free if finite else CASH}
        else:
            if rmax[i] > camp["peak"]:
                camp["peak"] = rmax[i]
            if mode in ("expiry", "both") and i - camp["anch"] > t_min:
                camp["peak"] = rmax[i]
                camp["anch"] = i
            if mode in ("decay", "both") and rmax[i] < camp["peak"] * (1.0 - z_pct / 100.0):
                camp["peak"] = rmax[i]
                camp["anch"] = i
            camp["trough"] = min(camp.get("trough", px), px)
            if share > 0 and camp["peak"] > camp["trough"] and px > camp["trough"] * 1.005:
                retraced = (px - camp["trough"]) / (camp["peak"] - camp["trough"])
                if retraced >= share:
                    # episode refill: re-arm tiers AND budget after the fall retraces `share`
                    camp_seq += 1
                    camp = {"peak": rmax[i], "born": i, "anch": i, "done": set(), "spent": {}, "cap": {},
                            "id": camp_seq, "trough": px, "init": free if finite else CASH}
                    refills += 1
        if camp is None:
            continue
        dd = abs((px / camp["peak"] - 1.0) * 100.0) if mode != "roll" else abs(roll_dd)
        for thr, alloc in sorted(ag.BUY_TIERS, key=lambda x: -x[0]):
            eff = max(FLOOR, ag._trigger_threshold_for_buy_tier(thr, 1.0, vol[i]) - band)
            if thr in camp["done"] or dd < eff or px > camp["cap"].get(thr, px):
                continue
            cash = camp["init"] * ag.BUY_USE_CASH_RATIO * alloc - camp["spent"].get(thr, 0.0)
            cash *= scale if size is None else size[i]
            if finite:
                cash = min(cash, free * ag.BUY_USE_CASH_RATIO)
            if cash <= CASH * 0.001:
                continue
            free -= cash
            camp["done"].add(thr)
            camp["spent"][thr] = camp["spent"].get(thr, 0.0) + cash
            lot = [i, px, cash, px, thr, camp["id"]]
            lots.append(lot)
            live.append(lot)
            buys.append((i, thr, px, cash))
            break
        deployed = 0.0
        sold = False
        for lot in live:
            lot[3] = min(lot[3], px)
            if px >= lot[1] * (1.0 + EXIT_PCT / 100.0):
                realized += lot[2] * (EXIT_PCT / 100.0) - lot[2] * COST / 100.0
                free += lot[2] * (1.0 + (EXIT_PCT - COST) / 100.0)
                if recycle and camp is not None and camp["id"] == lot[5]:
                    camp["done"].discard(lot[4])
                    camp["spent"][lot[4]] = camp["spent"].get(lot[4], 0.0) - lot[2]
                    camp["cap"][lot[4]] = lot[1]
                lot[2] = 0.0
                sold = True
            else:
                deployed += lot[2]
        if sold:
            live = [lot for lot in live if lot[2] > 0]
        max_deployed = max(max_deployed, deployed)
    stuck = [(lot[0], lot[2], (c[n - 1] / lot[1] - 1.0) * 100.0) for lot in live]
    for lot in lots:
        worst_mae = min(worst_mae, (lot[3] / lot[1] - 1.0) * 100.0)
    caught = sum(1 for b, _ in dip_list if any(b - 15 <= i <= b + 45 for i, _, _, _ in buys))
    known = []
    for a, b in KNOWN_WINDOWS:
        t0 = pd.Timestamp(a, tz="Europe/Bucharest").timestamp()
        t1 = pd.Timestamp(b, tz="Europe/Bucharest").timestamp()
        known.append(sum(1 for i, _, _, _ in buys if t0 <= t[i] <= t1))
    spent = sum(cash for _, _, _, cash in buys)
    return {
        "buys": len(buys), "spent": spent, "realized": realized, "stuck_n": len(stuck),
        "stuck_unreal": sum(c * u / 100.0 for _, c, u in stuck), "worst_mae": worst_mae,
        "max_deployed": max_deployed, "dips_caught": caught, "dips": len(dip_list), "known": known,
        "refills": refills, "buys_list": buys,
    }


def main():
    policies = [("P0", ("roll", 0, 0, 0.0)), ("P1", ("hw", 0, 0, 0.0)), ("P1b", ("hw", 0, 0, 1.0))]
    for hours in (24, 48, 72, 168):
        policies.append((f"P2_{hours}h", ("expiry", hours * 60, 0, 0.0)))
    for z in (5, 10, 15, 20):
        policies.append((f"P3_{z}pct", ("decay", 0, z, 0.0)))
    policies.append(("P2_72h_b", ("expiry", 72 * 60, 0, 1.0)))
    policies.append(("shipped", ("both", 48 * 60, 10, 0.0)))
    policies.append(("shipped_ep50", ("both", 48 * 60, 10, 0.0, 0.50)))
    policies.append(("shipped_ep66", ("both", 48 * 60, 10, 0.0, 0.66)))
    policies.append(("P0_ep50", ("roll", 0, 0, 0.0, 0.50)))
    policies.append(("P1_ep50", ("hw", 0, 0, 0.0, 0.50)))
    rows = []
    for path, label in zip(sys.argv[1::2], sys.argv[2::2]):
        t, c, h, lo = load(path)
        n = len(c)
        rmax = pd.Series(c).rolling(WINDOW, min_periods=WINDOW).max().to_numpy()
        vol = vol_mult_vectorized(t, c)
        dl = dips(c, n)
        print(f"== {label}: {n} minutes, {len(dl)} dip episodes", flush=True)
        results = {}
        for name, pol in policies:
            r = simulate(t, c, vol, rmax, pol, dl)
            results[name] = r
            rows.append({"symbol": label, "policy": name, **{k: v for k, v in r.items() if k != "buys_list"}})
            print(
                f"{name:9s} buys {r['buys']:3d} spent {r['spent']:8.0f} real {r['realized']:7.1f} "
                f"stuck {r['stuck_n']:2d}/{r['stuck_unreal']:7.1f} mae {r['worst_mae']:6.1f} "
                f"maxdep {r['max_deployed']:7.0f} dips {r['dips_caught']:2d}/{r['dips']:2d} "
                f"refill {r['refills']:3d} known {r['known']}",
                flush=True,
            )
        cut = pd.Timestamp("2026-12-10 00:00", tz="Europe/Bucharest").timestamp()
        for b, fall in dl:
            if t[b] < cut:
                continue
            parts = [f"dip {pd.Timestamp(t[b], unit='s', tz='Europe/Bucharest'):%m-%d %H:%M} fall {fall:.1f}%"]
            for name in ("P0", "P1", "shipped"):
                hits = [e for e in results[name]["buys_list"] if b - 15 <= e[0] <= b + 45]
                if hits:
                    e = hits[0]
                    parts.append(
                        f"{name}: BUY tier {e[1]:g} @{e[2]:.4g} "
                        f"{pd.Timestamp(t[e[0]], unit='s', tz='Europe/Bucharest'):%m-%d %H:%M}"
                    )
                else:
                    parts.append(f"{name}: -")
            print("   " + " | ".join(parts), flush=True)
    out = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "campaign_anchor_replay.csv"), index=False)


if __name__ == "__main__":
    main()
