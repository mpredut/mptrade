#!/usr/bin/env python3
"""kraken/shadow_live.py -- LIVE SHADOW TEST (read-only, ZERO real orders, bot-isolated).

Run configurations through the faithful engine: replay.run_replay makes the same
decisions as live Strategy.step over the SAME live OHLC downloaded from Kraken, and log
comparative paper P&L. This forward-tests the PRODUCTION configuration against shadow
candidates preregistered from research before risking real money:

  - current: exact LIVE configuration loaded from .env and then kraken_bot.conf; reference
  - pre0923: the live configuration before the 23 Sep 2026 promotion (TP 5%, no DCA
    spacing growth, fixed 3% trail, no regime gate, no profit floor, 12.5% stop); the
    control that tells whether that promotion helps going forward
  - rev_*: live with exactly ONE of the six 23 Sep changes reverted (tp5, spacing0,
    trail_fixed, gate_off, floor0, sl125); isolates each change's forward contribution
  - dca15: only DCA_DROP changes 1.25 -> 1.5 (secondary candidate)
  - reentry4: after closing a cycle, wait for a 4% pullback before re-entry
  - dca_vol_m1: volatility-scaled DCA amount; reduces tail risk, stays observational
  - overlay650t8_regime_v2: 650 top-up with an 8% trail on the common classifier; the
    only candidate that keeps buying while price trends away from the last sale
  - B_dcabrake_regime_v2: skip DCA in confirmed downtrends; observational
  - overlay_safe_combo: 350 top-up with a 6% trail (its TP 4% / spacing 0.25 are now live)

The live configuration is regime-aware and uses the 4h volatility trail, so replay only
accepts 240m bars: a --interval other than 240 exits without a snapshot.

Given the same OHLC, results are deterministic and reproducible. Closed forward bars are
stored locally so the anchored window continues growing beyond Kraken's 720-bar limit.
Run once for cron or with --loop. Never read or write live bot state.

  ./myenv/bin/python kraken/shadow_live.py                 # 240m snapshot, append JSONL
  ./myenv/bin/python kraken/shadow_live.py --loop 240      # rerun every 240 minutes
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import difflib
from functools import partial
import io
import os
import re
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from state_io import append_jsonl_record, atomic_write_json, atomic_write_text, read_json_file, read_text_file  # noqa: E402
from botcore import (  # noqa: E402
    exact_pos_int,
    load_shadow_environment,
    optional_env,
    parse_cli_float,
    parse_cli_int,
    prepare_shadow_runtime,
    required_env,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_pos_float,
)
from providers.market_api import api as mkt  # noqa: E402
from providers.ohlc_utils import validate_ohlc_candle_bar  # noqa: E402
from strategies import spot_engine as strat, spot_replay as rp
from strategies.replay_metrics import ohlc_records_to_timed_tuples  # noqa: E402
prepare_shadow_runtime(ROOT, HERE)
from kraken.common import load_isolated_kraken_cfg  # noqa: E402


def fetch_ohlc_candles(
    pair: str,
    interval: int,
    *,
    drop_incomplete: bool = True,
    **kwargs,
) -> list[dict]:
    """Fetch completed Kraken OHLC records via archive-first ``MarketApi``."""
    return mkt.fetch_ohlc_candles(
        pair,
        interval,
        drop_incomplete=drop_incomplete,
        provider_name="kraken",
        **kwargs,
    )

DEFAULT_ENV = os.path.join(HERE, ".env")
LOG_DIR = os.path.join(ROOT, "offline", "shadow_runs", "kraken")


def _resolve_runtime_paths(
    env_path: str | None = None,
    config_path: str | None = None,
) -> tuple[str, str]:
    resolved_env = env_path or optional_env("ENV_FILE") or DEFAULT_ENV
    resolved_cfg = config_path or os.path.join(os.path.dirname(resolved_env) or ".", "kraken_bot.conf")
    return resolved_env, resolved_cfg


def _load_runtime_config(env_path: str | None = None,
                         config_path: str | None = None) -> None:
    """Reproduce kraken_bot load order: .env takes priority, config fills gaps."""
    resolved_env, resolved_cfg = _resolve_runtime_paths(env_path, config_path)
    load_shadow_environment(resolved_env, resolved_cfg)


def _variants(interval: int):
    replace = dataclasses.replace
    env_path, config_path = _resolve_runtime_paths()
    _load_runtime_config(env_path, config_path)
    base = strat.StratParams.from_env(
        load_isolated_kraken_cfg(HERE, config_path=config_path, env_path=env_path)
    )
    variants = {
        "current": base,
        "pre0923": replace(
            base, takeprofit_pct=5.0, dca_spacing_growth_pct=0.0,
            tp_trail_adaptive=False, tp_regime_gate=False,
            tp_trail_profit_floor_pct=0.0, stop_loss_pct=12.5,
        ),
        "rev_tp5": replace(base, takeprofit_pct=5.0),
        "rev_spacing0": replace(base, dca_spacing_growth_pct=0.0),
        "rev_trail_fixed": replace(base, tp_trail_adaptive=False),
        "rev_gate_off": replace(base, tp_regime_gate=False),
        "rev_floor0": replace(base, tp_trail_profit_floor_pct=0.0),
        "rev_sl125": replace(base, stop_loss_pct=12.5),
        "dca15": replace(base, dca_drop_pct=1.5),
        "reentry4": replace(base, reentry_drop_pct=4.0),
        # DCA sizing reduces historical tail risk but fails the return/pairwise gate.
        "dca_vol_m1": replace(base, dca_vol_scale_k=-1.0, dca_vol_ref=2.0),
        # Versioned IDs prevent evidence from the former private classifier being mixed in.
        "overlay650t8_regime_v2": replace(
            base, trend_overlay=True, trend_topup=650.0, trend_trail_pct=8.0,
            trend_exit_break=False,
        ),
        # The DCA brake reduces historical tail risk but sacrifices returns.
        "B_dcabrake_regime_v2": replace(
            base, dca_trend_brake=True, dca_brake_min_pct=1.5,
        ),
        "overlay_safe_combo": replace(
            base, trend_overlay=True, trend_topup=350.0, trend_trail_pct=6.0,
            trend_exit_break=False,
        ),
        # Sensitivity candidate: 20% surge trigger, 3.0% pullback
        "fixed_surge20_pb3": replace(
            base, surge_guard=True, surge_dynamic=False,
            surge_gain_pct=20.0, surge_exit_pullback_pct=3.0,
            surge_move_pct=20.0,
        ),
    }
    return variants


def _replay_interval_error(interval: int) -> str | None:
    """Return why the live configuration cannot be replayed at this bar size, if it can't."""
    required: set[int] = set()
    for params in _variants(interval).values():
        required |= set(rp.required_replay_intervals(params))
    if required and required != {interval}:
        return (f"the live configuration needs {sorted(required)}-minute bars "
                f"(regime gate / volatility trail); --interval {interval} is not replayable")
    return None


def _fetch_with_ts(pair: str, interval: int):
    """Fetch candles like backtest.fetch_candles while retaining timestamps for anchoring.
    Return [(ts_sec, open, high, low, close), ...], excluding the forming final bar."""
    try:
        records = fetch_ohlc_candles(pair, interval, drop_incomplete=True)
    except Exception as exc:
        if "timed out" not in str(exc).lower():
            raise
        records = fetch_ohlc_candles(pair, interval, drop_incomplete=True)
    return ohlc_records_to_timed_tuples(records)


_SAFE_PAIR_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_pair(pair: str) -> str:
    cleaned = _SAFE_PAIR_RE.sub("_", str(pair or "").strip()).strip("._")
    return cleaned or "UNKNOWN"


def _pair_state_path(pair: str, interval: int, suffix: str) -> str:
    return os.path.join(LOG_DIR, f"{_safe_pair(pair)}_{interval}m.{suffix}")


_history_path = partial(_pair_state_path, suffix="ohlc.json")
_warmup_path = partial(_pair_state_path, suffix="warmup.json")


def _get_anchor(pair: str, interval: int, default_ts: int) -> int:
    """On first run, anchor at the latest closed bar to begin forward testing now.
    Subsequent runs reuse it, so the window grows instead of sliding."""
    path = _pair_state_path(pair, interval, "anchor")
    vi = exact_pos_int(read_text_file(path, default="").strip(), default=None)
    if vi is not None:
        return vi
    anchor_val = safe_int(safe_pos_float(default_ts, default=0.0), default=0)
    if anchor_val > 0:
        atomic_write_text(path, f"{anchor_val}\n")
    return anchor_val


def _parse_stored_bars(rows: object) -> list[tuple[int, float, float, float, float]]:
    if not isinstance(rows, list):
        return []
    out: list[tuple[int, float, float, float, float]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 5:
            continue
        bar = validate_ohlc_candle_bar(
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            drop_incomplete=False,
            ts_in_ms=False,
        )
        if bar is None:
            continue
        out.append((bar["timestamp"], bar["open"], bar["high"], bar["low"], bar["close"]))
    return out


def _load_history(pair: str, interval: int) -> list[tuple[int, float, float, float, float]]:
    rows = read_json_file(_history_path(pair, interval), default=[], recover_previous=True)
    return _parse_stored_bars(rows)


def _merge_forward_history(pair: str, interval: int, anchor: int, fetched):
    """Merge retained bars with the current fetch and detect missing history."""
    cached = [bar for bar in _load_history(pair, interval) if bar[0] >= anchor]
    fetched = [bar for bar in fetched if bar[0] >= anchor]

    if cached and fetched:
        expected_step = interval * 60
        if cached[-1][0] < fetched[0][0] - expected_step:
            raise RuntimeError(
                "the forward history has a gap larger than one interval; "
                "a complete anchored window cannot be reported"
            )

    merged_by_ts = {bar[0]: bar for bar in cached}
    merged_by_ts.update({bar[0]: bar for bar in fetched})
    merged = [merged_by_ts[ts] for ts in sorted(merged_by_ts)]
    if not merged or merged[0][0] != anchor:
        raise RuntimeError(
            f"the forward anchor {anchor} is no longer available in the local/Kraken history"
        )
    atomic_write_json(_history_path(pair, interval), merged, separators=(",", ":"))
    return merged


def _run_one(ohlc, params, interval, fee_pct, *, include_decision_trace=False, warmup_ohlc=(),
             timestamps=None, warmup_timestamps=None):
    with contextlib.redirect_stdout(io.StringIO()):
        m = rp.run_replay(
            ohlc, params, fee_pct=fee_pct, bar_minutes=interval,
            warmup_ohlc=warmup_ohlc,
            include_decision_trace=include_decision_trace,
            timestamps=timestamps,
            warmup_timestamps=warmup_timestamps,
        )
    return m


def _decision_distance(reference: list[dict], candidate: list[dict]) -> int:
    """Count order events inserted, deleted, or replaced relative to current."""
    def fingerprint(event):
        return tuple(sorted(event.items()))

    matcher = difflib.SequenceMatcher(
        a=[fingerprint(event) for event in reference],
        b=[fingerprint(event) for event in candidate],
        autojunk=False,
    )
    return sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )


def _eval_block(ohlc4, interval, fee_pct, *, include_decision_trace=False, warmup_ohlc=(),
                timestamps=None, warmup_timestamps=None):
    """Run every variant over OHLC, returning None when fewer than two bars exist.

    ``timestamps``/``warmup_timestamps`` keep the bars' real observation times: Kraken skips empty minutes,
    so a uniform bar step would age TTLs and timeouts differently from the chronological replay.
    """
    if len(ohlc4) < 2:
        return None
    variants = _variants(interval)
    cur_params = variants.get("current")
    warmup_list = list(warmup_ohlc or ())
    if hasattr(rp, "prewarm_trend_series") and hasattr(cur_params, "surge_guard"):
        rp.prewarm_trend_series(
            warmup_list + list(ohlc4), warmup=len(warmup_list), params=cur_params, bar_minutes=interval
        )
    rows = {}
    for name, params in variants.items():
        budget = safe_float(params.allocated_budget(), 0.0)
        run_kw = {"include_decision_trace": include_decision_trace}
        if warmup_list:
            run_kw["warmup_ohlc"] = warmup_list
        if timestamps is not None:
            run_kw["timestamps"] = timestamps
            run_kw["warmup_timestamps"] = warmup_timestamps
        m = _run_one(ohlc4, params, interval, fee_pct, **run_kw)
        net_val = safe_float(m.get("net"), 0.0)
        tot_val = safe_float(m.get("total"), 0.0)
        rows[name] = {
            "net_pct": round(net_val / budget * 100.0, 4) if budget > 0 else 0.0,
            "total_pct": round(tot_val / budget * 100.0, 4) if budget > 0 else 0.0,  # includes open unrealized PnL
            "maxdd_pct": round(safe_float(m.get("max_drawdown_pct"), 0.0), 4),
            "cycles": max(0, safe_int(m.get("cycles"), 0) or 0),
            "open_qty": max(0.0, safe_float(m.get("open_qty"), 0.0)),
        }
        if include_decision_trace:
            rows[name]["decision_trace"] = m.get("decision_trace", [])
    if include_decision_trace:
        reference = rows.get("current", {}).get("decision_trace", [])
        for name, row in rows.items():
            row["decision_divergences"] = (
                0 if name == "current" else
                _decision_distance(reference, row["decision_trace"])
            )
    return rows


def snapshot(pair: str, interval: int, fee_pct: float, quiet: bool = False) -> dict:
    bars = _fetch_with_ts(pair, interval)
    if not bars:
        raise RuntimeError(f"fetch({pair},{interval}) returned empty")
    anchor = _get_anchor(pair, interval, bars[-1][0])
    full4 = [(o, h, l, c) for (_t, o, h, l, c) in bars]
    fwd_bars = _merge_forward_history(pair, interval, anchor, bars)
    fwd4 = [(o, h, l, c) for (_t, o, h, l, c) in fwd_bars]
    fwd_first_ts = fwd_bars[0][0] if fwd_bars else anchor
    w_path = _warmup_path(pair, interval)
    cached_w = [
        bar
        for bar in _parse_stored_bars(read_json_file(w_path, default=[], recover_previous=True))
        if bar[0] < fwd_first_ts
    ]
    by_ts = {bar[0]: bar for bar in cached_w}
    by_ts.update({bar[0]: bar for bar in bars if bar[0] < fwd_first_ts})
    merged_w = [by_ts[ts] for ts in sorted(by_ts)][-40:]
    if merged_w and merged_w != cached_w:
        atomic_write_json(w_path, merged_w, separators=(",", ":"))
    fwd_warmup = [(o, h, l, c) for (_t, o, h, l, c) in merged_w]

    def _bh(seg):
        return round((seg[-1][3] / seg[0][3] - 1.0) * 100.0, 4) if len(seg) >= 2 and seg[0][3] > 0 else None

    snap = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pair": pair,
        "interval_min": interval,
        "anchor_ts": anchor,
        "last_close": bars[-1][4],
        "window": {"bars": len(full4), "buyhold_pct": _bh(full4),
                   "configs": _eval_block(full4, interval, fee_pct, timestamps=[b[0] for b in bars])},
        "forward": {"bars": len(fwd4), "buyhold_pct": _bh(fwd4),
                    "configs": _eval_block(
                        fwd4, interval, fee_pct, include_decision_trace=True,
                        warmup_ohlc=fwd_warmup,
                        timestamps=[b[0] for b in fwd_bars],
                        warmup_timestamps=[b[0] for b in merged_w],
                    )},
    }
    if not quiet:
        _print(snap)
    append_jsonl_record(os.path.join(LOG_DIR, f"{_safe_pair(pair)}_{interval}m.jsonl"), snap)
    return snap


def _print_block(title: str, blk: dict) -> None:
    r = blk.get("configs")
    bh = blk.get("buyhold_pct")
    bh_s = f"{bh:+.2f}%" if bh is not None else "n/a"
    print(f"  [{title}] {blk['bars']} bars  buy&hold {bh_s}")
    print(
        f"    {'config':<20} {'net%':>8} {'total%':>8} {'maxDD%':>8} "
        f"{'cycles':>8} {'d_dec':>6}  vs current total"
        if r
        else "    (not enough bars -- they are accumulating)"
    )
    cur = r.get("current", {}).get("total_pct", 0.0) if r else 0.0
    for name, x in (r or {}).items():
        diff = "" if name == "current" else f"{x['total_pct'] - cur:+.2f}pp"
        divergences = x.get("decision_divergences")
        divergence_text = "-" if divergences is None else str(divergences)
        print(f"    {name:<20} {x['net_pct']:>8.2f} {x['total_pct']:>8.2f} "
              f"{x['maxdd_pct']:>8.2f} {x['cycles']:>8} "
              f"{divergence_text:>6}  {diff}")


def _print(snap: dict) -> None:
    print(f"[{snap['ts']}] {snap['pair']} {snap['interval_min']}m  last={snap['last_close']}")
    _print_block("FORWARD (from the anchor)", snap["forward"])
    _print_block("window (context, the complete window)", snap["window"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Live shadow test: current vs pre-registered candidates (read-only)."
    )
    ap.add_argument("--interval", type=parse_cli_int, default=240, help="minutes per bar; the live configuration needs 240")
    ap.add_argument("--fee", type=parse_cli_float, default=0.26, help="fee per leg %%")
    ap.add_argument("--pair", default=None, help="KRAKEN_PAIR from .env/kraken_bot.conf by default")
    ap.add_argument("--loop", type=parse_cli_float, default=0.0, help="minutes between runs (0=single shot)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if exact_pos_int(args.interval, default=None) is None:
        ap.error("--interval must be a positive integer")
    fee_val = safe_nonneg_float(args.fee, default=None)
    if fee_val is None or fee_val >= 100.0:
        ap.error("--fee cannot be negative" if fee_val is None else "--fee must be < 100")
    loop_nonneg = safe_nonneg_float(args.loop, default=None)
    if loop_nonneg is None:
        ap.error("--loop cannot be negative")

    _load_runtime_config()
    pair = args.pair or required_env("KRAKEN_PAIR")
    reason = _replay_interval_error(args.interval)
    if reason:
        print(f"[shadow_live] skipped: {reason}")
        return 0

    loop_min = safe_pos_float(loop_nonneg, default=0.0) or 0.0
    while True:
        try:
            snapshot(pair, args.interval, args.fee, quiet=args.quiet)
        except Exception as e:  # in loop mode, one failed fetch does not stop monitoring
            print(f"[shadow_live] error: {e}", file=sys.stderr)
            if loop_min <= 0:
                return 1
        if loop_min <= 0:
            return 0
        time.sleep(loop_min * 60.0)


if __name__ == "__main__":
    raise SystemExit(main())
