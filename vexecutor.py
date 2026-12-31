"""VExecutor: executes the patterns ``vsignal.py`` identifies and follows the exit of its deep bid.

Two entries, each armed per instrument in instruments.conf and limited to one per episode:
- FALL (``vexecutor.fall_*``): one deep resting BUY under the price of a sharp fall, held up to a
  few windows. Evidence (offline/research/v_patterns, five years of 1-minute data): it paid on BTC,
  and the deeper the bid the better the outcome.
- RISE (``vexecutor.rise_*``): one BUY near the market after a sharp rise, cancelled within minutes
  when it does not fill. It paid on ARB from 6% per hour; a resting bid on the pullback caught only
  half of those episodes and missed the best ones.
A V and an inverted V, and a leg that is not armed for the instrument, are logged and carry no
order: buying a confirmed V and selling a spike did not pay on the same data.

The deep bid sells its own fill: a SELL rests at the price the fall started from and, once
``VX_EXIT_VALIDITY_HOURS`` have passed, what is left is sold at the market. On the same fills
(offline/research/v_patterns/vx_exit_study.py) that exit paid two to three times an early sale, the
time limit changed little, and a random buyer with the same exit lost. The rise entry is left to
the existing bots, which exit in profit.

Every entry passes the guards of ``Instrument.place()`` except those in ``BYPASS_GUARDS``: they
refuse or shrink a BUY exactly in the context these orders are built for, and the module carries
its own hard cap. The rise entry runs under its own owner (``vexecutor_rise``) so that its
profit-gate mode, validity and execution policy are set apart from the passive deep bid in
order_guard.conf, config.env and ``order_executor.policy``.
"""
from __future__ import annotations

import hashlib
import math
import signal
import threading
import time

import numpy as np

import order_guard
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
from order_executor import build_producer_place_kwargs, is_terminal_filter_refusal
from order_lifecycle import (
    propagate_submission_refusal,
    resolve_dynamic_reprice_bounds,
    resolve_near_market_execution_price,
)
from providers.execution_audit import ExecutionAudit
from providers.market_api import api as mkt   # Single guarded proxy (Instrument.place).
from providers.quantity import resolve_assets
from providers.venue_fee_maintenance import allows_near_market_crossing, compute_near_market_limit_price
from state_stores.vexecutor_state import VexecutorStateStore

load_root_config()

MODULE = "vexecutor"
RISE_OWNER = "vexecutor_rise"
BID_CID_PREFIX = "VX_"  # The deep bid and its exit.
# G_QLIMIT1: the trend-weighted 24h budget sits at its floor during a fall. GI_WHALE and GLLM1 scale down
# or veto a BUY under net taker selling, yet on five years of data the heavier the selling before the
# trigger, the better the bid paid (BTC: 80-88% positive under a 0.85 buy/sell ratio, 68% above it).
# GI_OBOOK reads the book within 1.5% of the price; the bid rests under that band and fills only after
# a further drop, when the book is a different one (owner decision, no order-book history to test it).
# The short-trend gate (GT_S) is not bypassed here: Instrument.place() exempts every resting bid from it.
# The rise entry skips the same four: its backtest took every sharp rise, with no flow or book filter,
# and an ask wall stands in front of almost every upward break. Its profit gate is off in order_guard.conf
# (``vexecutor_rise_buy_reference``): a sharp rise is above the recent sells by construction.
# GLLM3 (geopolitical risk) is not bypassed (owner decision, 7 Dec 2026): at ELEVATED risk it halves both
# orders. It is the fleet's macro dial, and a real shock is the tail a bid under a sharp fall is exposed to.
BYPASS_GUARDS = frozenset({"G_QLIMIT1", "GI_WHALE", "GLLM1", "GI_OBOOK"})
EXIT = "EXIT"
# The exit sells this module's own fill at a price fixed when the bid was planned: the second leg of an
# order the guards passed at entry, not a fresh decision. The profit reference of other lots, the 24h
# quantity budget and the trend, flow and LLM guards would refuse or shrink it and leave part of the lot
# without its exit. Venue filters, the account-cache permit and the balance check still apply.
EXIT_BYPASS_GUARDS = frozenset({"all"})
# Refusals that mean the wallet does not hold the lot (a balance read that fails gives the same reason).
NOTHING_TO_SELL_REASONS = frozenset({"insufficient_funds", "balance_unavailable"})
BUDGET_KEY = "vexecutor.fall_usd"
FALL_PCT_KEY = "vexecutor.fall_pct"
RISE_BUDGET_KEY = "vexecutor.rise_usd"
RISE_PCT_KEY = "vexecutor.rise_pct"
ARMING_KEYS = {vsignal.FALL: (BUDGET_KEY, FALL_PCT_KEY), vsignal.RISE: (RISE_BUDGET_KEY, RISE_PCT_KEY)}
REQUIRED_CONFIG_KEYS = (
    "VX_CHECK_INTERVAL_SEC", "VX_ANCHOR_WINDOW_MIN", "VX_WINDOWS_MIN",
    "VX_BID_DEPTH_RATIO", "VX_BID_VALIDITY_WINDOWS", "VX_EPISODE_COOLDOWN_MIN", "VX_ORDER_MISSING_CONFIRMATIONS",
    "VX_MAX_FREE_CASH_RATIO", "VX_REVERSAL_SHARE", "VX_RISE_VALIDITY_MIN", "VX_EXIT_VALIDITY_HOURS",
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
RISE_VALIDITY_SECONDS = required_float_env("VX_RISE_VALIDITY_MIN") * 60.0
EXIT_VALIDITY_SECONDS = required_float_env("VX_EXIT_VALIDITY_HOURS") * 3600.0
if (
    not WINDOWS_MIN or not 0.0 < BID_DEPTH_RATIO < 1.0 or not 0.0 < MAX_FREE_CASH_RATIO <= 1.0
    or REVERSAL_SHARE <= 0.0 or RISE_VALIDITY_SECONDS <= 0.0
    or not 0.0 < EXIT_VALIDITY_SECONDS <= required_float_env("MAX_GLOBAL_ORDER_TTL_SEC")
):
    raise ValueError(
        "VExecutor: VX_WINDOWS_MIN must be set, VX_BID_DEPTH_RATIO in (0, 1), VX_MAX_FREE_CASH_RATIO in (0, 1], "
        "VX_REVERSAL_SHARE > 0, VX_RISE_VALIDITY_MIN > 0 and VX_EXIT_VALIDITY_HOURS in (0, MAX_GLOBAL_ORDER_TTL_SEC]"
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
_OBSERVED_AT: dict[tuple, float] = {}


def evaluate_fall(ts_sec, px, now_ts: float, anchor_pct: float) -> dict | None:
    """Pure: the bid plan of a FALL leg as ``{window_min, fall_pct, bid_price, exit_price, validity_sec}``.

    ``exit_price`` is the price the fall started from (the reference of the triggered window): the fill of
    the bid is sold there.
    """
    leg = vsignal.detect_leg(ts_sec, px, now_ts, anchor_pct, SIGNAL_CONFIG, vsignal.FALL)
    if leg is None:
        return None
    return {
        "window_min": leg["window_min"],
        "fall_pct": leg["move_pct"],
        "bid_price": leg["price"] * (1.0 - BID_DEPTH_RATIO * leg["move_pct"] / 100.0),
        "exit_price": leg["price"] / (1.0 - leg["move_pct"] / 100.0),
        "validity_sec": BID_VALIDITY_WINDOWS * leg["window_min"] * 60.0,
    }


def evaluate_rise(ts_sec, px, now_ts: float, anchor_pct: float) -> dict | None:
    """Pure: the entry plan of a RISE leg as ``{window_min, rise_pct, price, validity_sec}``."""
    leg = vsignal.detect_leg(ts_sec, px, now_ts, anchor_pct, SIGNAL_CONFIG, vsignal.RISE)
    if leg is None:
        return None
    return {
        "window_min": leg["window_min"],
        "rise_pct": leg["move_pct"],
        "price": leg["price"],
        "validity_sec": RISE_VALIDITY_SECONDS,
    }


def _log_observed(symbol: str, observed: dict | None, now_ts: float) -> None:
    """Log a pattern that carries no order: a leg at most once per anchor window, a reversal once per extreme."""
    if observed is None:
        return
    key = (symbol, observed["kind"], observed.get("extreme_price"))
    seen_at = _OBSERVED_AT.get(key)
    if seen_at is not None and ("extreme_price" in observed or now_ts - seen_at < ANCHOR_WINDOW_MIN * 60.0):
        return
    _OBSERVED_AT[key] = now_ts
    retraced = (
        f", {observed['retraced']:.0%} retraced from {observed['extreme_price']:.8g}" if "retraced" in observed else ""
    )
    print(
        f"[{symbol}] VSIGNAL {observed['kind']} {observed['move_pct']:.2f}% in {observed['window_min']:g}m "
        f"at {observed['price']:.8g}{retraced}: observed, no order"
    )


def _log_no_order(symbol: str, kind: str, episode_ts: float, why: str, now_ts: float) -> None:
    """Log, at most once per anchor window, a trigger of an armed leg that is owed no order."""
    key = (symbol, kind, "no_order")
    if now_ts - _OBSERVED_AT.get(key, 0.0) < ANCHOR_WINDOW_MIN * 60.0:
        return
    _OBSERVED_AT[key] = now_ts
    opened = time.strftime("%d %b %H:%M", time.localtime(episode_ts))
    print(f"[{symbol}] {kind} trigger in the episode opened {opened}: no order, {why}")


def _instruments() -> dict[str, dict[str, tuple[float, float]]]:
    """Opted-in instruments: symbol -> {leg kind: (cash cap of one order, anchor percent of that leg)}."""
    armed = {
        spec.symbol: {
            kind: (spec.number(budget_key), spec.number(pct_key))
            for kind, (budget_key, pct_key) in ARMING_KEYS.items()
            if budget_key in spec.params
        }
        for spec in select_instruments().values()
    }
    return {symbol: kinds for symbol, kinds in armed.items() if kinds}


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


def _series_at_current_price(symbol: str, symbols: list[str], now_ts: float):
    """The cached series ended on the current price; empty without one (nothing to decide on).

    The series file trails the feed by up to its sync interval, and in a sharp move that is far enough for a
    leg to be missed, or its near-market order to rest under the market: every pattern is measured, and
    every order priced, at the price of this moment.
    """
    ts_sec, px = _read_series(symbol, symbols, now_ts)
    spot = safe_pos_float(mkt.get_current_price(symbol), default=None)
    if spot is None:
        return ts_sec[:0], px[:0]
    older = ts_sec < now_ts
    return np.append(ts_sec[older], now_ts), np.append(px[older], spot)


def _state_key(symbol: str, kind: str) -> str:
    """The deep bid keeps the symbol as its state key; every other order adds its leg kind."""
    return symbol if kind == vsignal.FALL else f"{symbol}:{kind}"


def _exit_key(symbol: str, episode_ts: float) -> str:
    """Each filled bid has its own exit record: a later episode never mixes into an exit still running."""
    return f"{_state_key(symbol, EXIT)}:{math.trunc(episode_ts)}"


def _exit_symbols(root: dict) -> set[str]:
    """The symbols that have an exit record."""
    marker = f":{EXIT}:"
    return {key.partition(marker)[0] for key in root if marker in key}


def _persistor(root: dict, path: str, key: str, *, episode_ts: float | None = None):
    def persist(pending):
        entry = dict(root.get(key) or {})
        if pending is None:
            entry.pop("pending", None)
        else:
            entry["pending"] = dict(pending)
            if episode_ts is not None:
                entry["bid_episode_ts"] = episode_ts
        root[key] = entry
        VexecutorStateStore.save_state(root, path)
    return persist


def _free_cash(symbol: str) -> tuple[str, float | None]:
    _, quote_asset = resolve_assets(symbol)
    pname = mkt.provider_name_for(symbol)
    return quote_asset, safe_pos_float(mkt.provider_by_name(pname).free_balance(quote_asset), default=None)


def _client_order_id(owner: str, prefix: str, symbol: str, episode_ts: float, salt: str = "") -> str:
    """One client order ID per order: a refused attempt is retried under the same ID."""
    return prefix + hashlib.sha256(f"{owner}:{symbol}:{math.trunc(episode_ts)}{salt}".encode("utf-8")).hexdigest()[:28]


def _unsold_bid_qty(symbol: str, episode_ts: float) -> float | None:
    """What is left of the lot the bid of an episode bought (``order_guard.unsold_lot_qty``): others may sell it in
    profit. None while the history does not show its fill."""
    provider = mkt.provider_by_name(mkt.provider_name_for(symbol))
    return order_guard.unsold_lot_qty(provider, symbol, _client_order_id(MODULE, BID_CID_PREFIX, symbol, episode_ts))


def _submit_order(
    symbol: str, kind: str, plan: dict, episode_ts: float, root: dict, path: str, *,
    owner: str, cid_prefix: str, order_kind: str, price: float, qty: float, crossing: bool, reference_price=None,
    side: str = "BUY", market: bool = False, exit_seq: int | None = None,
):
    """Track and place one order of an episode through the owner's execution policy; return the lifecycle result.

    The entries are BUYs, one per episode. With ``exit_seq`` the order is the SELL of a filled bid: its
    state lives in the exit record of the episode and each order the venue has held takes the next number.
    """
    cid = _client_order_id(owner, cid_prefix, symbol, episode_ts, "" if exit_seq is None else f":exit:{exit_seq}")
    pname = mkt.provider_name_for(symbol)
    # The time an exit has left differs every cycle: its attempts share the lifecycle of the full exit
    # validity, which audits a refusal that repeats once. The accepted order is reconciled on its own.
    lifecycle = _lifecycle(symbol, plan["validity_sec"] if exit_seq is None else EXIT_VALIDITY_SECONDS)
    intent = lifecycle.new_intent(
        intent_id=cid, client_order_id=cid, symbol=symbol, side=side, requested_qty=qty,
        requested_price=price, kind=order_kind, metadata={kind.lower(): plan},
    )
    _LAST_SUBMIT_OUTCOME.clear()
    place_kwargs = build_producer_place_kwargs(
        owner=owner,
        venue=pname,
        symbol=symbol,
        side=side,
        qty=qty,
        limit_price=price,
        reference_price=reference_price,
        is_market=market,
        crossing_allowed=crossing,
        wait_for_trend=exit_seq is None,
        force=market,
        kind=order_kind,
        motivation=order_kind.lower(),
        intent_id=cid,
        client_order_id=cid,
        ttl_sec=plan["validity_sec"],
        created_ts=episode_ts,
        bypass_guards=BYPASS_GUARDS if exit_seq is None else EXIT_BYPASS_GUARDS,
    )

    def _submit():
        resp = mkt.place(
            symbol, side, price, qty,
            _outcome_context=_LAST_SUBMIT_OUTCOME,
            **place_kwargs,
        )
        return propagate_submission_refusal(resp, _LAST_SUBMIT_OUTCOME)

    state_k = _state_key(symbol, kind) if exit_seq is None else _exit_key(symbol, episode_ts)
    persist = _persistor(root, path, state_k, episode_ts=episode_ts if exit_seq is None else None)
    result = lifecycle.submit(intent, persist=persist, submit=_submit)
    if result.outcome == "refused":
        entry = dict(root.get(state_k) or {})
        entry.pop("pending", None)
        entry.pop("bid_episode_ts", None)
        root[state_k] = entry
        VexecutorStateStore.save_state(root, path)
    return result


def _submit_bid(symbol: str, budget_usd: float, fall: dict, episode_ts: float, root: dict, path: str) -> bool:
    """Submit the deep bid of one fall episode; return True once the venue may hold it (accepted or ambiguous)."""
    quote_asset, free_cash = _free_cash(symbol)
    if free_cash is None:
        print(f"[{symbol}] fall {fall['fall_pct']:.2f}% in {fall['window_min']:g}m but no free {quote_asset}; skip.")
        return False
    bid_price = fall["bid_price"]
    qty = min(budget_usd, free_cash * MAX_FREE_CASH_RATIO) / bid_price
    result = _submit_order(
        symbol, vsignal.FALL, fall, episode_ts, root, path,
        owner=MODULE, cid_prefix=BID_CID_PREFIX, order_kind="VEXECUTOR_DEEP_BID", price=bid_price, qty=qty, crossing=False,
    )
    print(
        f"[{symbol}] fall {fall['fall_pct']:.2f}% in {fall['window_min']:g}m -> BUY {qty:.8f} @ {bid_price:.8g} "
        f"valid {fall['validity_sec'] / 3600.0:g}h: {result.outcome} {result.intent.get('refusal_reason') or ''}"
    )
    return result.outcome != "refused"


def _submit_rise(symbol: str, budget_usd: float, rise: dict, episode_ts: float, root: dict, path: str) -> bool:
    """Submit the near-market entry of one rise episode; return True once the venue may hold it."""
    quote_asset, free_cash = _free_cash(symbol)
    if free_cash is None:
        print(f"[{symbol}] rise {rise['rise_pct']:.2f}% in {rise['window_min']:g}m but no free {quote_asset}; skip.")
        return False
    pname = mkt.provider_name_for(symbol)
    skip_tick = not callable(getattr(mkt.provider_by_name(pname), "price_tick_size", None))
    crossing, price = resolve_near_market_execution_price(
        pname, symbol, "BUY", rise["price"], market_api=mkt, skip_live_tick_lookup=skip_tick,
        crossing_fn=allows_near_market_crossing, bounds_fn=resolve_dynamic_reprice_bounds,
        price_fn=compute_near_market_limit_price,
    )
    qty = min(budget_usd, free_cash * MAX_FREE_CASH_RATIO) / price
    result = _submit_order(
        symbol, vsignal.RISE, rise, episode_ts, root, path,
        owner=RISE_OWNER, cid_prefix="VR_", order_kind="VEXECUTOR_RISE_ENTRY", price=price, qty=qty,
        crossing=crossing, reference_price=rise["price"],
    )
    print(
        f"[{symbol}] rise {rise['rise_pct']:.2f}% in {rise['window_min']:g}m -> BUY {qty:.8f} @ {price:.8g} "
        f"valid {rise['validity_sec'] / 60.0:g}m: {result.outcome} {result.intent.get('refusal_reason') or ''}"
    )
    return result.outcome != "refused"


_SUBMITTERS = {vsignal.FALL: _submit_bid, vsignal.RISE: _submit_rise}


def _mark_trigger(entry: dict, now_ts: float) -> dict:
    """Pure: refresh the episode clock. A new episode starts after a full cooldown without any trigger."""
    in_episode = now_ts - (safe_pos_float(entry.get("last_trigger_ts"), default=None) or 0.0) <= EPISODE_COOLDOWN_SECONDS
    return {**entry, "last_trigger_ts": now_ts, "episode_ts": (entry.get("episode_ts") if in_episode else None) or now_ts}


def _evaluate_order(
    symbol: str, kind: str, budget_usd: float, plan: dict | None, root: dict, path: str, now_ts: float,
    *, entry_window_sec: float | None = None,
) -> None:
    """Run the episode of one armed leg: track its trigger, reconcile its resting order, submit once.

    With ``entry_window_sec`` the order is owed only that long after the first trigger of the episode.
    """
    key = _state_key(symbol, kind)
    if plan is not None:
        root[key] = _mark_trigger(root.get(key) or {}, now_ts)
        VexecutorStateStore.save_state(root, path)
    entry = root.get(key) or {}
    pending = entry.get("pending")
    if isinstance(pending, dict) and pending:
        persist = _persistor(root, path, key)
        result = _lifecycle(symbol, pending[kind.lower()]["validity_sec"]).reconcile(pending, persist=persist)
        if result.outcome != "active":
            if kind == vsignal.FALL and result.outcome == "terminal":
                _owe_exit(symbol, pending, result.status.filled_qty, entry["bid_episode_ts"], root, now_ts)
            persist(None)  # One write: the closed bid and the exit it is owed.
            if result.outcome != "terminal":  # The venue never held it: the episode still has no order.
                root[key].pop("bid_episode_ts", None)
                VexecutorStateStore.save_state(root, path)
            print(f"[{symbol}] {kind} order {pending.get('client_order_id')} closed: {result.outcome}")
        return
    # One order per episode; a refused attempt leaves the episode open and is retried while the leg persists.
    if plan is None:
        return
    if entry.get("bid_episode_ts") == entry["episode_ts"]:
        return _log_no_order(symbol, kind, entry["episode_ts"], "its order was already placed", now_ts)
    if entry_window_sec is not None and now_ts - entry["episode_ts"] > entry_window_sec:
        why = f"it is owed only within {entry_window_sec / 60.0:g}m of the first trigger"
        return _log_no_order(symbol, kind, entry["episode_ts"], why, now_ts)
    if _SUBMITTERS[kind](symbol, budget_usd, plan, entry["episode_ts"], root, path):
        if (root.get(key) or {}).get("bid_episode_ts") != entry["episode_ts"]:
            root[key] = {**root[key], "bid_episode_ts": entry["episode_ts"]}
            VexecutorStateStore.save_state(root, path)


def _owe_exit(symbol: str, bid: dict, filled_qty: float, episode_ts: float, root: dict, now_ts: float) -> None:
    """Record the exit a closed bid is owed: what it filled, at the price the fall started from."""
    qty = safe_pos_float(filled_qty, default=None)
    price = safe_pos_float(bid[vsignal.FALL.lower()].get("exit_price"), default=None)
    if qty is not None and price is not None:
        root[_exit_key(symbol, episode_ts)] = {
            "episode_ts": episode_ts, "qty": qty, "price": price,
            "deadline_ts": now_ts + EXIT_VALIDITY_SECONDS, "seq": 0, "missing": 0,
        }


def _evaluate_exits(symbol: str, root: dict, path: str, now_ts: float) -> None:
    """Follow the exit of every filled bid of ``symbol`` until its lot is sold.

    The SELL rests at the exit price and is put back when something cancels or refuses it. Once the
    validity of the exit is over, what is left is sold at the market, at a loss if that is where the price
    is. The exit sells no more than is left of the lot in the lot book: what another bot sold of it in profit
    comes off the exit, which would otherwise sell the lots of others (30 Dec 2026: 7.75 TAO). A record ends when
    nothing is left of its lot, when what is left can never pass the venue filters, or when the wallet has not
    held the lot for ``VX_ORDER_MISSING_CONFIRMATIONS`` attempts in a row.
    """
    for key in [k for k in root if k.startswith(_state_key(symbol, EXIT) + ":")]:
        entry = root[key]
        unsold = _unsold_bid_qty(symbol, entry["episode_ts"])
        pending = entry.get("pending")
        if isinstance(pending, dict) and pending:
            persist = _persistor(root, path, key)
            result = _lifecycle(symbol, pending[EXIT.lower()]["validity_sec"]).reconcile(pending, persist=persist)
            if (
                result.outcome == "active" and result.status is not None and unsold is not None
                and unsold < (entry["qty"] - result.status.filled_qty) * (1.0 - order_guard.LOT_DUST_RATIO)
            ):  # Its order would sell the lots of others: it is cancelled now, not at the end of its validity.
                result = _lifecycle(symbol, CHECK_INTERVAL_SECONDS).reconcile(result.intent, persist=persist)
            if result.outcome == "active":
                continue
            print(f"[{symbol}] exit order {pending.get('client_order_id')} closed: {result.outcome}")
            entry = {k: v for k, v in root[key].items() if k != "pending"}
            if result.outcome == "terminal":  # The venue held it: its fill is sold and its client order ID is spent.
                entry.update(qty=0.0 if result.status.fully_filled else entry["qty"] - result.status.filled_qty, seq=entry["seq"] + 1)
            root[key] = entry
            VexecutorStateStore.save_state(root, path)
        overdue = now_ts >= entry["deadline_ts"]
        qty = safe_pos_float(entry["qty"] if unsold is None else min(entry["qty"], unsold), default=None)
        reason = "its lot is sold"
        if qty is not None:
            plan = {"validity_sec": EXIT_VALIDITY_SECONDS if overdue else entry["deadline_ts"] - now_ts}
            result = _submit_order(
                symbol, EXIT, plan, entry["episode_ts"], root, path,
                owner=MODULE, cid_prefix=BID_CID_PREFIX, order_kind="VEXECUTOR_EXIT_CLOSE" if overdue else "VEXECUTOR_EXIT",
                price=entry["price"], qty=qty, crossing=False, side="SELL", market=overdue, exit_seq=entry["seq"],
            )
            reason = result.intent.get("refusal_reason") or ""
            how = "at market, its validity is over" if overdue else f"@ {entry['price']:.8g}"
            _log_exit(symbol, f"exit SELL {qty:.8f} {how}: {result.outcome} {reason}", result.outcome, now_ts)
            lot_missing = result.outcome == "refused" and reason in NOTHING_TO_SELL_REASONS
            missing = entry["missing"] + 1 if lot_missing else 0
            root[key] = {**root[key], "missing": missing}
            VexecutorStateStore.save_state(root, path)
            if result.outcome != "refused" or not (
                is_terminal_filter_refusal(reason) or missing >= ORDER_MISSING_CONFIRMATIONS
            ):
                continue
        root.pop(key, None)
        VexecutorStateStore.save_state(root, path)
        print(f"[{symbol}] exit of the bid of {time.strftime('%d %b %H:%M', time.localtime(entry['episode_ts']))} ended: {reason}")


def _log_exit(symbol: str, line: str, outcome: str, now_ts: float) -> None:
    """Log an exit attempt; a refusal that repeats every cycle is logged once per anchor window."""
    key = (symbol, EXIT, outcome)
    if outcome == "refused" and now_ts - _OBSERVED_AT.get(key, 0.0) < ANCHOR_WINDOW_MIN * 60.0:
        return
    _OBSERVED_AT[key] = now_ts
    print(f"[{symbol}] {line}")


def evaluate_symbol(
    symbol: str, armed: dict[str, tuple[float, float]], symbols: list[str], root: dict, path: str, now_ts: float,
) -> None:
    """Evaluate one instrument: execute its armed legs, log the patterns that carry no order."""
    ts_sec, px = _series_at_current_price(symbol, symbols, now_ts)
    # A leg that is not armed is still watched, at the anchor of the armed one.
    anchors = {kind: armed.get(kind, next(iter(armed.values())))[1] for kind in ARMING_KEYS}
    if vsignal.FALL in armed:
        plan = evaluate_fall(ts_sec, px, now_ts, anchors[vsignal.FALL])
        _evaluate_order(symbol, vsignal.FALL, armed[vsignal.FALL][0], plan, root, path, now_ts)
    if vsignal.RISE in armed:
        plan = evaluate_rise(ts_sec, px, now_ts, anchors[vsignal.RISE])
        # Only the first trigger of a rise episode was tested: a later one, hours on and higher, is not owed an entry.
        _evaluate_order(
            symbol, vsignal.RISE, armed[vsignal.RISE][0], plan, root, path, now_ts,
            entry_window_sec=RISE_VALIDITY_SECONDS,
        )
    _evaluate_exits(symbol, root, path, now_ts)
    for kind in ARMING_KEYS:
        if kind not in armed:
            _log_observed(symbol, vsignal.detect_leg(ts_sec, px, now_ts, anchors[kind], SIGNAL_CONFIG, kind), now_ts)
        _log_observed(symbol, vsignal.detect_reversal(ts_sec, px, now_ts, anchors[kind], SIGNAL_CONFIG, kind), now_ts)


def run_cycle() -> dict:
    """Run one evaluation pass and return the heartbeat status."""
    instruments = _instruments()
    path = VexecutorStateStore.default_path()
    root = VexecutorStateStore.load_state(path)
    errors = []
    # A lot bought before its instrument was disarmed keeps its exit: only its buyer may close it at a loss.
    for symbol in [*instruments, *sorted(_exit_symbols(root) - instruments.keys())]:
        try:
            if symbol in instruments:
                evaluate_symbol(symbol, instruments[symbol], list(instruments), root, path, time.time())
            else:
                _evaluate_exits(symbol, root, path, time.time())
        except Exception as exc:  # noqa: BLE001 -- one symbol must not stop the others.
            errors.append(f"{symbol}: {exc}"[:200])
            print(f"[{symbol}] Runtime ERROR: {exc}")
    return {"status": "error", "error": "; ".join(errors)[:200]} if errors else {"status": "ok"}


def run_forever():
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _signum, _frame: _STOP_EVENT.set())
    print(
        f" Started. armed(budget, pct)={_instruments()}, windows={WINDOWS_MIN}, "
        f"depth_ratio={BID_DEPTH_RATIO}, validity_windows={BID_VALIDITY_WINDOWS}, "
        f"rise_validity={RISE_VALIDITY_SECONDS}s, exit_validity={EXIT_VALIDITY_SECONDS / 3600.0:g}h, "
        f"cooldown={EPISODE_COOLDOWN_SECONDS}s"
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
