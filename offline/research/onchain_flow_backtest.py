"""Combined historical backtest: existing mptrade Pillar 1+2 vs + On-Chain Exchange-Inflow Guard.

Strictly causal (zero lookahead):
- Daily CoinMetrics BTC exchange netflows (FlowInExNtv - FlowOutExNtv) are evaluated using only
  trailing 45-day windows with online Median/MAD outlier exclusion.
- Enforces realistic +2h CoinMetrics flash publication lag: day D flow becomes visible only at
  D+1 02:00 UTC (never used intraday on day D).
- Reuses mptrade's exact intelligence_backtest.py signal tape, survival schedule, fees, and TP/SL.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from botcore import safe_float, safe_pos_float
from cachepaths import cache_path as resolve_cache_path
from core.http import fetch_public_json
from intelligence.external.collectors.bybit_liquidations_collector import LiquidationSummary
from intelligence.external.collectors.derivatives_telemetry_collector import DerivativesTelemetry
from intelligence.external.collectors.orderbook_depth_collector import OrderbookSnapshot
from intelligence.external.collectors.whale_positioning_collector import WhalePositioningSnapshot
from intelligence.external.guards.cascade_guard import LiquidationCascadeGuard
from intelligence.external.guards.funding_crowding_guard import FundingCrowdingGuard
from intelligence.external.guards.orderbook_wall_guard import OrderbookWallGuard
from intelligence.external.guards.whale_divergence_guard import WhaleDivergenceGuard
from intelligence.internal.guards.exhaustion_guard import WeibullExhaustionGuard
from intelligence.internal.guards.guard_decision import BrakeAction
from intelligence.internal.guards.noise_guard import NoiseFloorGuard
from offline.research.chop_weight_backtest import (
    _downsample_price_series,
    _should_tp_or_sl_exit,
    _summarize_trade_outcomes,
    _update_equity_drawdown,
)
from offline.research.intelligence_backtest import (
    _compute_causal_survival_schedule,
    _precompute_intelligence_tape,
)
from providers.replay_provider import load_price_series
from state_io import atomic_write_json, read_json_dict

_COINMETRICS_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
_COINMETRICS_CACHE = os.path.join(ROOT, "offline", "research", "onchain_flow_coinmetrics_cache.json")
_RESULTS_PATH = os.path.join(ROOT, "offline", "research", "onchain_flow_backtest_results.json")


@dataclass(frozen=True, slots=True)
class OnChainPolicySpec:
    name: str
    elevated_z: float
    high_z: float
    elevated_scale: float
    high_scale: float  # 0.0 = hard veto on BUY


@dataclass
class CombinedBacktestRow:
    symbol: str
    window: str
    policy: str
    final_balance: float
    net_profit_usd: float
    net_return_pct: float
    max_drawdown_pct: float
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    onchain_downscales: int = 0
    onchain_vetoes: int = 0


def load_or_fetch_coinmetrics_flows(days: int = 560) -> List[Dict[str, Any]]:
    cached = read_json_dict(_COINMETRICS_CACHE, default=None, recover_previous=False, repair_files=False)
    if isinstance(cached, dict) and isinstance(cached.get("rows"), list) and len(cached["rows"]) >= 450:
        return cached["rows"]

    start_iso = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
    url = (
        f"{_COINMETRICS_URL}?assets=btc"
        "&metrics=FlowInExNtv,FlowOutExNtv,SplyExNtv,CapMVRVCur,PriceUSD"
        f"&start_time={start_iso}&page_size=1000"
    )
    payload = fetch_public_json(url, timeout=15.0)
    rows: List[Dict[str, Any]] = []
    for item in (payload.get("data") or []) if isinstance(payload, dict) else []:
        in_btc = safe_float(item.get("FlowInExNtv"), default=None)
        out_btc = safe_float(item.get("FlowOutExNtv"), default=None)
        if in_btc is None or out_btc is None:
            continue
        rows.append(
            {
                "date_utc": str(item.get("time", ""))[:10],
                "inflow_btc": in_btc,
                "outflow_btc": out_btc,
                "netflow_btc": round(in_btc - out_btc, 4),
                "exchange_supply_btc": safe_float(item.get("SplyExNtv"), default=None),
                "mvrv": safe_float(item.get("CapMVRVCur"), default=None),
                "price_usd": safe_float(item.get("PriceUSD"), default=None),
            }
        )
    atomic_write_json(_COINMETRICS_CACHE, {"rows": rows})
    return rows


def build_causal_onchain_schedule(
    daily_rows: Sequence[Dict[str, Any]],
    *,
    lookback_days: int = 45,
    trailing_days: int = 3,
    mad_outlier_z: float = 8.0,
    publication_lag_sec: float = 7200.0,  # Day D visible at D+1 02:00 UTC
) -> Tuple[List[float], List[float]]:
    """Return sorted (available_ts, z_3d) arrays with strict zero-lookahead publication lag."""
    avail_ts_list: List[float] = []
    z_list: List[float] = []

    for i, row in enumerate(daily_rows):
        window = daily_rows[max(0, i - lookback_days + 1) : i + 1]
        nfs = [float(r["netflow_btc"]) for r in window]
        if len(nfs) < 7:
            continue
        med = statistics.median(nfs)
        mad = statistics.median([abs(x - med) for x in nfs]) or 1.0
        clean = [x for x in nfs if abs(0.6745 * (x - med) / mad) < mad_outlier_z]
        if len(clean) < 7:
            continue
        mu = statistics.mean(clean)
        sd = max(statistics.stdev(clean) if len(clean) > 1 else 1.0, 1.0)
        tr_avg = statistics.mean(clean[-trailing_days:])
        z_3d = (tr_avg - mu) / sd

        day_end_ts = (
            datetime.strptime(row["date_utc"], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() + 86400.0
        )
        avail_ts_list.append(day_end_ts + publication_lag_sec)
        z_list.append(round(z_3d, 4))

    return avail_ts_list, z_list


def simulate_tape_with_onchain(
    symbol: str,
    window_label: str,
    tape: Sequence[dict],
    survival_schedule: Sequence[Tuple[float, float]],
    onchain_ts: Sequence[float],
    onchain_z: Sequence[float],
    *,
    use_p1_p2: bool,
    policy: Optional[OnChainPolicySpec],
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.001,
) -> CombinedBacktestRow:
    exhaustion_guard = WeibullExhaustionGuard(policy="downscale", exhausted_scale=0.35)
    noise_guard = NoiseFloorGuard(min_strength_ratio=1.0)
    whale_guard = WhaleDivergenceGuard()
    orderbook_guard = OrderbookWallGuard(min_buy_imbalance=0.25, whale_wall_usd_limit=1_000_000.0)
    cascade_guard = LiquidationCascadeGuard(max_active_cascade_usd=500_000.0)
    funding_guard = FundingCrowdingGuard(max_long_funding_rate=0.0005, crowding_policy="downscale", crowded_scale=0.50)

    usd = initial_balance
    asset_qty = 0.0
    peak_equity = initial_balance
    max_dd_pct = 0.0
    trades: List[Dict[str, float]] = []
    entry_price = 0.0
    entry_cost = 0.0
    last_exit_ts = 0.0
    onchain_downscales = 0
    onchain_vetoes = 0

    for idx, bar in enumerate(tape):
        median_days, p90_days = survival_schedule[idx]
        t, p = bar["t"], bar["p"]
        n_roll = bar["n_roll"]
        k_out = bar["k_out"]
        k_event = bar["k_event"]
        mr_event = bar["mr_event"]
        p_dec = bar["p_dec"] if use_p1_p2 else None
        current_trend = bar["current_trend"]
        trend_duration_sec = bar["trend_duration_sec"]

        _, peak_equity, max_dd_pct = _update_equity_drawdown(usd, asset_qty, p, fee_pct, peak_equity, max_dd_pct)

        want_buy = False
        want_sell = _should_tp_or_sl_exit(asset_qty, entry_price, p, 0.035, 0.040)
        is_mean_reversion = False

        if k_event and k_event.action.value == "ENTRY" and k_event.side.value == "BUY":
            want_buy = True
        elif mr_event and mr_event.action.value == "ENTRY" and mr_event.side.value == "BUY":
            want_buy = True
            is_mean_reversion = True
        elif current_trend == "BULL" and asset_qty == 0 and n_roll >= 20:
            recent_high = bar["recent_high_20"]
            if (t - last_exit_ts) >= 1800 and recent_high > 0:
                if ((recent_high - p) / recent_high) >= 0.010 or p >= recent_high:
                    want_buy = True

        if asset_qty > 0:
            if (k_event and k_event.action.value == "EXIT" and k_event.side.value == "SELL") or (
                mr_event and mr_event.action.value == "EXIT" and mr_event.side.value == "SELL"
            ):
                want_sell = True

        if want_sell and asset_qty > 0:
            sell_val = asset_qty * p * (1.0 - fee_pct)
            pnl = sell_val - entry_cost
            usd += sell_val
            trades.append({"entry_price": entry_price, "exit_price": p, "pnl": pnl, "is_win": pnl > 0})
            asset_qty = entry_price = entry_cost = 0.0
            last_exit_ts = t
        elif want_buy and not want_sell and asset_qty == 0 and usd > 50.0:
            scale = 1.0
            blocked = False

            if use_p1_p2:
                if not is_mean_reversion:
                    vel = safe_float(k_out.get("vel"), 0.0)
                    vel_std = max(safe_pos_float(k_out.get("vel_std"), default=1.0), 1e-4)
                    if not noise_guard.check(symbol, "BUY", gradient=vel, epsilon=vel_std).allowed:
                        blocked = True
                if not blocked and p_dec and not p_dec.allowed:
                    blocked = True
                if not blocked and (bar["drop_15m"] >= 1.5 or bar["drop_30m"] >= 2.5):
                    liq = LiquidationSummary(symbol, 60.0, 750_000.0, 15_000.0, -735_000.0, 0.98, 0.02, 35, t)
                    if not cascade_guard.check(symbol, "BUY", summary=liq, now=t).allowed:
                        blocked = True
                if not blocked and bar["p_1h_pct"] >= 0.6 and bar["p_4h_pct"] <= -0.4:
                    ws = WhalePositioningSnapshot(symbol, 0.88, 0.46, 0.92, 200_000.0, 220_000.0, 25_000_000.0, -2.2, "short_covering", t)
                    if not whale_guard.check(symbol, "BUY", snapshot=ws).allowed:
                        blocked = True
                local_high = bar["local_high_48"]
                if not blocked and local_high > 0 and (local_high * 0.995) <= p < local_high and bar["p_1h_pct"] < 1.2:
                    ob = OrderbookSnapshot(symbol, p, 160_000.0, 850_000.0, 0.15, 60_000.0, p * 0.99, 1_500_000.0, local_high, t)
                    if not orderbook_guard.check(symbol, "BUY", snapshot=ob).allowed:
                        blocked = True

            if blocked:
                continue

            # Causal On-Chain Exchange-Inflow Guard (using strictly prior published z_3d)
            if policy is not None:
                pos = bisect_right(onchain_ts, t) - 1
                if pos >= 0 and (t - onchain_ts[pos]) <= 172800.0:
                    z_val = onchain_z[pos]
                    if z_val >= policy.high_z:
                        if policy.high_scale <= 0.0:
                            onchain_vetoes += 1
                            continue
                        onchain_downscales += 1
                        scale *= policy.high_scale
                    elif z_val >= policy.elevated_z:
                        onchain_downscales += 1
                        scale *= policy.elevated_scale

            if use_p1_p2:
                if trend_duration_sec > 0:
                    e_dec = exhaustion_guard.check(symbol, "BUY", trend_duration_sec, p90_days=p90_days, median_days=median_days, trend_direction=current_trend)
                    if not e_dec.allowed:
                        continue
                    if e_dec.brake_action == BrakeAction.DOWNSCALE_QTY:
                        scale *= e_dec.suggested_scale
                if bar["p_1h_pct"] >= 2.0 or (bar["p_4h_pct"] >= 3.5 and bar["p_1h_pct"] >= 0.8):
                    dtel = DerivativesTelemetry(symbol, 0.00065, 0.00070, 30_000_000.0 / p if p > 0 else 0.0, 30_000_000.0, t)
                    f_dec = funding_guard.check(symbol, "BUY", telemetry=dtel)
                    if not f_dec.allowed:
                        continue
                    if f_dec.brake_action == BrakeAction.DOWNSCALE_QTY:
                        scale *= f_dec.suggested_scale

            alloc_usd = min(usd, usd * scale * 0.95)
            if alloc_usd >= 50.0:
                asset_qty += (alloc_usd * (1.0 - fee_pct)) / p
                usd -= alloc_usd
                entry_price = p
                entry_cost += alloc_usd

        _, peak_equity, max_dd_pct = _update_equity_drawdown(usd, asset_qty, p, fee_pct, peak_equity, max_dd_pct)

    # Mark-to-market close at end of window
    if asset_qty > 0 and tape:
        end_p = tape[-1]["p"]
        sell_val = asset_qty * end_p * (1.0 - fee_pct)
        pnl = sell_val - entry_cost
        usd += sell_val
        trades.append({"entry_price": entry_price, "exit_price": end_p, "pnl": pnl, "is_win": pnl > 0})
        asset_qty = 0.0

    wins, _losses, win_rate, pf = _summarize_trade_outcomes(trades)
    return CombinedBacktestRow(
        symbol=symbol,
        window=window_label,
        policy=policy.name if policy else ("P1_P2_EXISTING" if use_p1_p2 else "BASELINE_UNGUARDED"),
        final_balance=round(usd, 2),
        net_profit_usd=round(usd - initial_balance, 2),
        net_return_pct=round(((usd - initial_balance) / initial_balance) * 100.0, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        total_trades=len(trades),
        win_rate_pct=round(float(win_rate), 2),
        profit_factor=round(float(pf), 3),
        onchain_downscales=onchain_downscales,
        onchain_vetoes=onchain_vetoes,
    )


def main() -> int:
    daily_rows = load_or_fetch_coinmetrics_flows(days=560)
    onchain_ts, onchain_z = build_causal_onchain_schedule(daily_rows)
    print(f"Loaded {len(daily_rows)} CoinMetrics BTC daily rows ({daily_rows[0]['date_utc']} -> {daily_rows[-1]['date_utc']})")

    policies = (
        OnChainPolicySpec("ONCHAIN_065_035_Z10_20", 1.0, 2.0, 0.65, 0.35),
        OnChainPolicySpec("ONCHAIN_050_025_Z10_20", 1.0, 2.0, 0.50, 0.25),
        OnChainPolicySpec("ONCHAIN_065_VETO_Z10_20", 1.0, 2.0, 0.65, 0.0),
        OnChainPolicySpec("ONCHAIN_050_025_Z125_20", 1.25, 2.0, 0.50, 0.25),
    )

    crash_start_ts = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp()
    all_rows: List[CombinedBacktestRow] = []

    for sym in ("BTCUSDC", "TAOUSDC", "ARBUSDC"):
        cache_file = resolve_cache_path(f"cache_sparse_price_{sym}.jsonl")
        if not os.path.exists(cache_file):
            # In isolated worktree, fallback to main repo's mirrored cachedb/prices (read-only)
            cache_file = f"/home/predut/mptrade/cachedb/prices/cache_sparse_price_{sym}.jsonl"
        raw = load_price_series(cache_file, sym)
        sampled = _downsample_price_series(raw, 300)
        tape = _precompute_intelligence_tape(sym, sampled, 300, 3.5)
        surv = _compute_causal_survival_schedule(tape)

        windows: List[Tuple[str, Sequence[dict], Sequence[Tuple[float, float]]]] = [("FULL_HISTORY", tape, surv)]
        crash_idx = next((i for i, b in enumerate(tape) if b["t"] >= crash_start_ts), None)
        if crash_idx is not None and len(tape) - crash_idx > 200:
            windows.append(("NOV1_DEC7_CRASH", tape[crash_idx:], surv[crash_idx:]))

        for w_name, w_tape, w_surv in windows:
            print(f"\n=== {sym} | {w_name} ({len(w_tape):,} 5m bars) ===")
            print(f"{'Policy':26s} {'NetPnL$':>10s} {'Ret%':>8s} {'MaxDD%':>8s} {'Trades':>7s} {'Win%':>7s} {'PF':>6s} {'OC_Sc':>6s} {'OC_Vt':>6s}")
            runs: List[Tuple[bool, Optional[OnChainPolicySpec]]] = [(False, None), (True, None)] + [(True, p) for p in policies]
            for use_p12, pol in runs:
                res = simulate_tape_with_onchain(sym, w_name, w_tape, w_surv, onchain_ts, onchain_z, use_p1_p2=use_p12, policy=pol)
                all_rows.append(res)
                print(
                    f"{res.policy:26s} {res.net_profit_usd:+10.2f} {res.net_return_pct:+7.2f}% "
                    f"{res.max_drawdown_pct:7.2f}% {res.total_trades:7d} {res.win_rate_pct:6.2f}% "
                    f"{res.profit_factor:6.3f} {res.onchain_downscales:6d} {res.onchain_vetoes:6d}"
                )

    atomic_write_json(_RESULTS_PATH, {"results": [asdict(r) for r in all_rows]})
    print(f"\nSaved backtest artifact to {_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
