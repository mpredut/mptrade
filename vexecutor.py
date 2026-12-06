"""VExecutor: executes the patterns ``vsignal.py`` identifies; today one deep resting BUY after a sharp fall.

Evidence (offline/research/v_patterns, five years of 1-minute data): after a sharp fall, a
resting bid placed under the trigger price and held one day paid on BTC, and the deeper the bid
the better the outcome. The other patterns (a sharp rise, a V, an inverted V) are identified and
logged but carry no order: on the same data buying a confirmed V and selling a spike did not pay,
and buying a sharp rise paid only on small caps. It never sells; existing bots exit the position
in profit. Every order passes the guards
of ``Instrument.place()`` except those in ``BYPASS_GUARDS``: they refuse or shrink a BUY exactly
in the heavy-selling context this bid is built for, and the module carries its own hard cap.
"""
from __future__ import annotations

import hashlib
import math
import signal
import threading
import time

import numpy as np

import vsignal
from botcore import (
    load_root_config,
    require_pos_float,
    required_env,
    required_float_env,
    required_int_env,
    safe_pos_float,
    split_csv,
    touch_module_heartbeat,
    validate_required_env_keys,
)
from cacheInterface import CacheManagerInterface
from cacheprice import (
    PRICE_24_SYNC_INTERVAL_SEC,
    get_24_price_manager,
    request_stop_price_ws_streams,
    stop_price_ws_streams,
)
from instrument_registry import casefold_get, select_instruments
from order_executor import (
    OrderIntent,
    build_intent_place_kwargs,
    resolve_execution_policy,
)
from order_lifecycle import propagate_submission_refusal
from providers.execution_audit import ExecutionAudit
from providers.market_api import api as mkt   # Single guarded proxy (Instrument.place).
from providers.quantity import resolve_assets
from state_stores.vexecutor_state import VexecutorStateStore

load_root_config()

MODULE = "vexecutor"
# G_QLIMIT1: the trend-weighted 24h budget sits at its floor during a fall. GI_WHALE and GLLM1 scale down
# or veto a BUY under net taker selling, yet on five years of data the heavier the selling before the
# trigger, the better the bid paid (BTC: 80-88% positive under a 0.85 buy/sell ratio, 68% above it).
# GI_OBOOK reads the book within 1.5% of the price; the bid rests under that band and fills only after
# a further drop, when the book is a different one (owner decision, no order-book history to test it).
# The short-trend gate (GT_S) is not bypassed here: Instrument.place() exempts every resting bid from it.
BYPASS_GUARDS = frozenset({"G_QLIMIT1", "GI_WHALE", "GLLM1", "GI_OBOOK"})
BUDGET_KEY = "vexecutor.budget_usd"
FALL_PCT_KEY = "vexecutor.fall_pct"
REQUIRED_CONFIG_KEYS = (
    "VX_CHECK_INTERVAL_SEC", "VX_ANCHOR_WINDOW_MIN", "VX_WINDOWS_MIN",
    "VX_BID_DEPTH_RATIO", "VX_BID_VALIDITY_WINDOWS", "VX_EPISODE_COOLDOWN_MIN", "VX_ORDER_MISSING_CONFIRMATIONS",
    "VX_MAX_FREE_CASH_RATIO", "VX_REVERSAL_SHARE",
)
validate_required_env_keys(REQUIRED_CONFIG_KEYS, label="VExecutor")
CHECK_INTERVAL_SECONDS = required_float_env("VX_CHECK_INTERVAL_SEC")
ANCHOR_WINDOW_MIN = required_float_env("VX_ANCHOR_WINDOW_MIN")
WINDOWS_MIN = tuple(
    require_pos_float(raw, "VX_WINDOWS_MIN") for raw in split_csv(required_env("VX_WINDOWS_MIN"))
)
BID_DEPTH_RATIO = required_float_env("VX_BID_DEPTH_RATIO")
BID_VALIDITY_WINDOWS = required_float_env("VX_BID_VALIDITY_WINDOWS")
EPISODE_COOLDOWN_SECONDS = required_float_env("VX_EPISODE_COOLDOWN_MIN") * 60.0
ORDER_MISSING_CONFIRMATIONS = required_int_env("VX_ORDER_MISSING_CONFIRMATIONS")
MAX_FREE_CASH_RATIO = required_float_env("VX_MAX_FREE_CASH_RATIO")
REVERSAL_SHARE = required_float_env("VX_REVERSAL_SHARE")
if (
    not WINDOWS_MIN or not 0.0 < BID_DEPTH_RATIO < 1.0 or not 0.0 < MAX_FREE_CASH_RATIO <= 1.0
    or REVERSAL_SHARE <= 0.0
):
    raise ValueError(
        "VExecutor: VX_WINDOWS_MIN must be set, VX_BID_DEPTH_RATIO in (0, 1), VX_MAX_FREE_CASH_RATIO in (0, 1] "
        "and VX_REVERSAL_SHARE > 0"
    )
SIGNAL_CONFIG = vsignal.VSignalConfig(
    anchor_window_min=ANCHOR_WINDOW_MIN,
    windows_min=WINDOWS_MIN,
    max_gap_sec=PRICE_24_SYNC_INTERVAL_SEC + CHECK_INTERVAL_SECONDS,
    reversal_share=REVERSAL_SHARE,
)

_STOP_EVENT = threading.Event()
_LAST_SUBMIT_OUTCOME: dict = {}
_LIFECYCLES: dict[tuple[str, float], object] = {}
_OBSERVED_AT: dict[tuple[str, str], float] = {}


def evaluate_fall(ts_sec, px, now_ts: float, anchor_pct: float) -> dict | None:
    """Pure: the bid plan of a FALL leg as ``{window_min, fall_pct, bid_price, validity_sec}``."""
    leg = vsignal.detect_leg(ts_sec, px, now_ts, anchor_pct, SIGNAL_CONFIG, vsignal.FALL)
    if leg is None:
        return None
    return {
        "window_min": leg["window_min"],
        "fall_pct": leg["move_pct"],
        "bid_price": leg["price"] * (1.0 - BID_DEPTH_RATIO * leg["move_pct"] / 100.0),
        "validity_sec": BID_VALIDITY_WINDOWS * leg["window_min"] * 60.0,
    }


def _log_observed(symbol: str, observed: dict | None, now_ts: float) -> None:
    """Log a pattern that carries no order, at most once per anchor window."""
    if observed is None or now_ts - _OBSERVED_AT.get((symbol, observed["kind"]), 0.0) < ANCHOR_WINDOW_MIN * 60.0:
        return
    _OBSERVED_AT[(symbol, observed["kind"])] = now_ts
    retraced = (
        f", {observed['retraced']:.0%} retraced from {observed['extreme_price']:.8g}" if "retraced" in observed else ""
    )
    print(
        f"[{symbol}] VSIGNAL {observed['kind']} {observed['move_pct']:.2f}% in {observed['window_min']:g}m "
        f"at {observed['price']:.8g}{retraced}: observed, no order"
    )


def _instruments() -> dict[str, tuple[float, float]]:
    """Opted-in instruments: symbol -> (cash cap of one bid, anchor fall percent)."""
    return {
        spec.symbol: (spec.number(BUDGET_KEY), spec.number(FALL_PCT_KEY))
        for spec in select_instruments().values()
        if BUDGET_KEY in spec.params
    }


def _lifecycle(symbol: str, validity_sec: float):
    pname = mkt.provider_name_for(symbol)
    key = (pname, validity_sec)
    if key not in _LIFECYCLES:
        _LIFECYCLES[key] = mkt.tracked_order_lifecycle(
            provider_name=pname, venue=pname.capitalize(), missing_confirmations=ORDER_MISSING_CONFIRMATIONS,
            retry_on_lookup_error=False, max_age_seconds=validity_sec, audit=ExecutionAudit(),
        )
    return _LIFECYCLES[key]


def _read_series(symbol: str, symbols: list[str], now_ts: float):
    manager = casefold_get(get_24_price_manager(symbols=symbols), symbol)
    since_ms = math.trunc((now_ts - max(WINDOWS_MIN) * 120.0) * 1000.0)
    ts_ms, px = manager.get_series_arrays(symbol, since_ms=since_ms, resync=True)
    return ts_ms.astype(np.float64) * 1e-3, px


def _persistor(root: dict, path: str, symbol: str):
    def persist(pending):
        entry = dict(root.get(symbol) or {})
        entry.pop("pending", None) if pending is None else entry.update(pending=dict(pending))
        root[symbol] = entry
        VexecutorStateStore.save_state(root, path)
    return persist


def _submit_bid(symbol: str, budget_usd: float, fall: dict, episode_ts: float, root: dict, path: str) -> bool:
    """Submit the bid of one episode; return True once the venue may hold it (accepted or ambiguous)."""
    _, quote_asset = resolve_assets(symbol)
    pname = mkt.provider_name_for(symbol)
    free_cash = safe_pos_float(mkt.provider_by_name(pname).free_balance(quote_asset), default=None)
    if free_cash is None:
        print(f"[{symbol}] fall {fall['fall_pct']:.2f}% in {fall['window_min']:g}m but no free {quote_asset}; skip.")
        return False
    bid_price = fall["bid_price"]
    qty = min(budget_usd, free_cash * MAX_FREE_CASH_RATIO) / bid_price
    # One client order ID per episode: a refused attempt is retried under the same ID.
    cid = "VX_" + hashlib.sha256(f"{MODULE}:{symbol}:{math.trunc(episode_ts)}".encode("utf-8")).hexdigest()[:28]
    lifecycle = _lifecycle(symbol, fall["validity_sec"])
    intent = lifecycle.new_intent(
        intent_id=cid, client_order_id=cid, symbol=symbol, side="BUY", requested_qty=qty,
        requested_price=bid_price, kind="VEXECUTOR_DEEP_BID", metadata={"fall": fall},
    )
    _LAST_SUBMIT_OUTCOME.clear()
    policy = resolve_execution_policy(MODULE, ttl_sec=fall["validity_sec"])
    exec_intent = OrderIntent(
        intent_id=cid,
        owner=MODULE,
        venue=pname or "default",
        symbol=symbol,
        side="BUY",
        order_type="LIMIT",
        policy=policy,
        qty=qty,
        limit_price=bid_price,
        client_order_id=cid,
        kind="VEXECUTOR_DEEP_BID",
        motivation="vexecutor_deep_bid",
        ttl_sec=fall["validity_sec"],
        created_ts=episode_ts,
        bypass_guards=frozenset(BYPASS_GUARDS),
    )
    place_kwargs = build_intent_place_kwargs(
        exec_intent,
        crossing_allowed=False,
        wait_for_trend=True,
        force=False,
    )

    def _submit():
        resp = mkt.place(
            symbol, "BUY", bid_price, qty,
            _outcome_context=_LAST_SUBMIT_OUTCOME,
            **place_kwargs,
        )
        return propagate_submission_refusal(resp, _LAST_SUBMIT_OUTCOME)

    persist = _persistor(root, path, symbol)
    result = lifecycle.submit(intent, persist=persist, submit=_submit)
    if result.outcome == "refused":
        persist(None)
    print(
        f"[{symbol}] fall {fall['fall_pct']:.2f}% in {fall['window_min']:g}m -> BUY {qty:.8f} @ {bid_price:.8g} "
        f"valid {fall['validity_sec'] / 3600.0:g}h: {result.outcome} {result.intent.get('refusal_reason') or ''}"
    )
    return result.outcome != "refused"


def _mark_trigger(entry: dict, now_ts: float) -> dict:
    """Pure: refresh the episode clock. A new episode starts after a full cooldown without any trigger."""
    in_episode = now_ts - (safe_pos_float(entry.get("last_trigger_ts"), default=None) or 0.0) <= EPISODE_COOLDOWN_SECONDS
    return {**entry, "last_trigger_ts": now_ts, "episode_ts": (entry.get("episode_ts") if in_episode else None) or now_ts}


def evaluate_symbol(
    symbol: str, budget_usd: float, anchor_pct: float, symbols: list[str], root: dict, path: str, now_ts: float,
) -> None:
    ts_sec, px = _read_series(symbol, symbols, now_ts)
    fall = evaluate_fall(ts_sec, px, now_ts, anchor_pct)
    for observed in (
        vsignal.detect_leg(ts_sec, px, now_ts, anchor_pct, SIGNAL_CONFIG, vsignal.RISE),
        vsignal.detect_reversal(ts_sec, px, now_ts, anchor_pct, SIGNAL_CONFIG, vsignal.FALL),
        vsignal.detect_reversal(ts_sec, px, now_ts, anchor_pct, SIGNAL_CONFIG, vsignal.RISE),
    ):
        _log_observed(symbol, observed, now_ts)
    if fall is not None:
        root[symbol] = _mark_trigger(root.get(symbol) or {}, now_ts)
        VexecutorStateStore.save_state(root, path)
    entry = root.get(symbol) or {}
    pending = entry.get("pending")
    if isinstance(pending, dict) and pending:
        persist = _persistor(root, path, symbol)
        result = _lifecycle(symbol, pending["fall"]["validity_sec"]).reconcile(pending, persist=persist)
        if result.outcome != "active":
            persist(None)
            if result.outcome != "terminal":  # The venue never held it: the episode still has no bid.
                root[symbol].pop("bid_episode_ts", None)
                VexecutorStateStore.save_state(root, path)
            print(f"[{symbol}] bid {pending.get('client_order_id')} closed: {result.outcome}")
        return
    # One bid per episode; a refused attempt leaves the episode open and is retried while the fall persists.
    if fall is None or entry.get("bid_episode_ts") == entry["episode_ts"]:
        return
    if _submit_bid(symbol, budget_usd, fall, entry["episode_ts"], root, path):
        root[symbol] = {**root[symbol], "bid_episode_ts": entry["episode_ts"]}
        VexecutorStateStore.save_state(root, path)


def run_cycle() -> dict:
    """Run one evaluation pass and return the heartbeat status."""
    instruments = _instruments()
    path = VexecutorStateStore.default_path()
    root = VexecutorStateStore.load_state(path)
    errors = []
    for symbol, (budget_usd, anchor_pct) in instruments.items():
        try:
            evaluate_symbol(symbol, budget_usd, anchor_pct, list(instruments), root, path, time.time())
        except Exception as exc:  # noqa: BLE001 -- one symbol must not stop the others.
            errors.append(f"{symbol}: {exc}"[:200])
            print(f"[{symbol}] Runtime ERROR: {exc}")
    return {"status": "error", "error": "; ".join(errors)[:200]} if errors else {"status": "ok"}


def run_forever():
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _signum, _frame: _STOP_EVENT.set())
    print(
        f" Started. symbols(budget, fall_pct)={_instruments()}, windows={WINDOWS_MIN}, "
        f"depth_ratio={BID_DEPTH_RATIO}, validity_windows={BID_VALIDITY_WINDOWS}, cooldown={EPISODE_COOLDOWN_SECONDS}s"
    )
    touch_module_heartbeat(MODULE, force=True, status={"status": "ok"}, symbols=list(_instruments()),
                           intervals={"check_interval": CHECK_INTERVAL_SECONDS})
    try:
        while not _STOP_EVENT.is_set():
            touch_module_heartbeat(MODULE, status=run_cycle(), intervals={"check_interval": CHECK_INTERVAL_SECONDS})
            print("", end="", flush=True)
            _STOP_EVENT.wait(CHECK_INTERVAL_SECONDS)
    finally:
        request_stop_price_ws_streams()
        CacheManagerInterface.shutdown_all_instances(timeout=0.8)
        stop_price_ws_streams(time.monotonic() + 1.0)


if __name__ == "__main__":
    run_forever()
