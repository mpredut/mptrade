"""Pure deterministic AI survival guards: anti-ping-pong flip protection and recent decision scorecard.

Single Source of Truth (SSOT) for AI-specific failure modes (whipsaw ping-pong reversals and
recent-decision loss streaks). Operates strictly on durable intent history, live spot prices,
and order_guard.conf thresholds in 0 ms with zero network calls or extra disk state.
"""
from __future__ import annotations

from bisect import bisect_left
import math
from statistics import median
from typing import Any, Callable, Mapping, Optional, Sequence

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clean_scale,
    clean_upper_scalar,
    extract_current_price_item,
    extract_order_id,
    extract_order_price,
    extract_timestamp_s,
    first_pos_float,
    fmt_signed,
    normalize_epoch_sec,
    normalize_side,
    opposite_side,
    profit_diff_pct,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
)
from cachepaths import (
    cache_symbol_variants,
    scoped_cache_symbol_variants,
    matches_asset_scope,
    normalize_venue_name,
)
from instrument_registry import canonical_display_symbol, casefold_get, resolve_symbol_identity
from .ai_circuit_breaker import (
    DEFAULT_ADVISORY_MODE,
    DEFAULT_FLIP_COOLDOWN_MIN,
    DEFAULT_FLIP_MIN_EDGE_PCT,
    DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE,
    DEFAULT_MAX_FLIPS_6H,
    DEFAULT_MIN_TARGET_RR,
    DEFAULT_SCORECARD_COOLDOWN_HOURS,
    DEFAULT_SCORECARD_MAX_LOSS_STREAK,
    DEFAULT_SCORECARD_WINDOW_TRADES,
    DEFAULT_STOP_LOSS_US_OPEN_GRACE_MIN,
    DEFAULT_TARGET_EV_FEE_MULT,
    DEFAULT_XSTOCK_SELL_COOLDOWN_HOURS,
    DEFAULT_XSTOCK_SELL_CRASH_MIN_CONFIDENCE,
    DEFAULT_XSTOCK_SELL_CRASH_MIN_TARGET_DROP_PCT,
    DEFAULT_XSTOCK_SELL_MIN_CONFIDENCE,
    DEFAULT_XSTOCK_SELL_MIN_PROFIT_PCT,
    DEFAULT_XSTOCK_SELL_MIN_TARGET_DROP_PCT,
)
from .intent_state import (
    _extract_intent_id,
    _intent_executed_notional_usd,
    _intent_venue_symbol_side_key,
    collect_canceled_order_ids,
    extract_intent_horizon_hours,
    extract_intent_order_type,
    extract_intent_primary_order_id,
    extract_intent_side,
    extract_intent_timestamp_s,
    extract_intent_trade_plan_levels,
    parse_pos_epoch_s,
    resolve_intent_trade_plan_levels,
    symbols_match_intent_scope_and_quote,
)
from .intent_telemetry import (
    TERMINAL_TRADE_PLAN_STATUSES,
    _compute_signed_exec_bps,
    evaluate_trade_plan_path_status,
    evaluate_trade_plan_status,
    extract_frozen_trade_plan_status,
    resolve_symbol_price_bars,
)
from .order_id_context import AI_OWNER, ScopedOrderIdSet, extract_client_order_id
from .order_ohlc_utils import extract_executed_qty
from .order_status_ssot import (
    ACCEPTED_WORKING_VENUE_STATUSES,
    is_cancel_or_expire_status,
    is_non_fill_order_status,
)
from .venue_metadata import ProviderVenueMetadataMixin

_FILLED_VENUE_STATUSES: frozenset[str] = frozenset({"FILLED", "CLOSED", "PARTIALLY_FILLED"})
_WIN_EDGE_PCT = 0.20
_LOSS_EDGE_PCT = -0.35
_OPEN_MTM_LOSS_EDGE_PCT = -1.50
_EMERGENCY_SELL_EDGE_MULT = 4.0
_MIN_EMERGENCY_SELL_DROP_PCT = 2.0
_MAX_BOT_FLIP_COOLDOWN_SEC = 1800.0
_WHIPSAW_WINDOW_SEC = 21600.0
_REFERENCE_RT_FEE_BPS = 20.0
_MIN_FLIP_EDGE_FLOOR_PCT = 0.15
_MIN_TARGET_EV_FLOOR_PCT = 0.10
_RESTING_UNFILLED_GRACE_SEC = 3600.0
_LIFO_REMAINDER_DUST_USD = 2.0
DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT: float = 20.0
DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE: float = 0.92
_LIFO_REMAINDER_DUST_MAX_FRAC = 0.05
DEFAULT_LIFO_MAX_PAIR_HOLD_SEC = 7.0 * 86400.0
DEFAULT_LIFO_MAX_SELL_RELOAD_HOLD_SEC = 24.0 * 3600.0


def _is_terminal_or_stale_unfilled_intent(
    it: Mapping[str, Any],
    canceled_oids: ScopedOrderIdSet,
    *,
    now_ts: float,
    ref_ts: float,
    resting_grace_sec: float = _RESTING_UNFILLED_GRACE_SEC,
) -> bool:
    """Return True when an unfilled EXECUTED intent is canceled/expired or aged past active resting grace."""
    prim_oid = extract_intent_primary_order_id(it, default="", include_top_level=True)
    if prim_oid and canceled_oids.matches(prim_oid, venue=it.get("venue"), symbol=it.get("symbol")):
        return True
    ep = it.get("execution_payload") if isinstance(it.get("execution_payload"), Mapping) else {}
    ep_st = (clean_upper_scalar(ep.get("status")) if ep else "") or ""
    ep_msg = (clean_scalar_str(ep.get("msg")) or "").lower() if ep else ""
    if is_cancel_or_expire_status(ep_st, include_composite=True):
        return True
    if ep_st in ACCEPTED_WORKING_VENUE_STATUSES or ep_msg == "resting" or not ep_st:
        grace = max(0.0, safe_nonneg_float(resting_grace_sec, default=_RESTING_UNFILLED_GRACE_SEC))
        return (now_ts - ref_ts) >= grace
    return True


def _collect_canceled_order_ids(items: list[dict[str, Any]], exclude_iid: str = "") -> ScopedOrderIdSet:
    return collect_canceled_order_ids(items, exclude_iid=exclude_iid)


def _has_explicit_fill_marker(it: dict[str, Any], ep: dict[str, Any], ep_st: str, ep_msg: str) -> bool:
    if ep_st in _FILLED_VENUE_STATUSES or ep_msg.startswith("filled"):
        return True
    for key in ("filled_at", "filled_ts"):
        if parse_pos_epoch_s(ep.get(key)) is not None:
            return True
    for key in ("avg_fill_price", "avgPrice", "fill_price"):
        if safe_pos_float(ep.get(key), default=None) is not None:
            return True
    return (
        parse_pos_epoch_s(it.get("filled_ts")) is not None
        or parse_pos_epoch_s(it.get("filled_at")) is not None
        or safe_pos_float(it.get("fill_px"), default=None) is not None
    )


def _is_filled_ai_intent(it: dict[str, Any], canceled_oids: ScopedOrderIdSet) -> bool:
    """Return True when an executed AI intent actually filled (excludes canceled/expired/unfilled resting orders)."""
    if (clean_upper_scalar(it.get("status")) or "") != "EXECUTED":
        return False
    ep = it.get("execution_payload") if isinstance(it.get("execution_payload"), dict) else {}
    filled_q = extract_executed_qty(ep, default=0.0) if ep else 0.0
    if filled_q <= 0.0:
        filled_q = safe_nonneg_float(it.get("filled_qty"), default=0.0)
    if filled_q > 0.0:
        return True
    ep_st = (clean_upper_scalar(ep.get("status")) if ep else "") or ""
    ep_msg = (clean_scalar_str(ep.get("msg")) or "").lower() if ep else ""
    if is_non_fill_order_status(ep_st) or ep_msg == "resting":
        return False
    prim_oid = extract_intent_primary_order_id(it, default="", include_top_level=True)
    if prim_oid and canceled_oids.matches(prim_oid, venue=it.get("venue"), symbol=it.get("symbol")):
        return False
    if extract_intent_order_type(it) == "LIMIT":
        return _has_explicit_fill_marker(it, ep, ep_st, ep_msg)
    if _parse_bool_flag(ep.get("reconciled_from_audit"), False) and ep_st not in _FILLED_VENUE_STATUSES:
        return False
    return True


def _extract_intent_exec_price(it: dict[str, Any]) -> float:
    ep = it.get("execution_payload") if isinstance(it.get("execution_payload"), dict) else {}
    hist = it.get("history") if isinstance(it.get("history"), list) else []
    last_h = hist[-1] if hist and isinstance(hist[-1], dict) else {}
    ep_px = extract_order_price(ep, default=None) if ep else None
    px = first_pos_float(
        ep_px,
        ep.get("avg_fill_price"),
        ep.get("avgPrice"),
        ep.get("fill_price"),
        it.get("fill_price"),
        it.get("avg_fill_price"),
        it.get("fill_px"),
        last_h.get("price"),
        it.get("price"),
        it.get("limit_price"),
        it.get("requested_price"),
        it.get("reference_price"),
    )
    return px if px is not None else 0.0


def _extract_intent_exec_ts(it: dict[str, Any], *, max_ts: Optional[float] = None) -> float:
    _, raw_base_ts = extract_intent_timestamp_s(it)
    base_ts = raw_base_ts if (max_ts is None or raw_base_ts <= max_ts) else 0.0
    fill_ts = base_ts
    for key in ("filled_ts", "filled_at"):
        if (
            (ts_v := parse_pos_epoch_s(it.get(key))) is not None
            and ts_v >= base_ts
            and (max_ts is None or ts_v <= max_ts)
        ):
            fill_ts = max(fill_ts, ts_v)
            break
    ep = it.get("execution_payload")
    if isinstance(ep, dict):
        for key in ("filled_at", "filled_ts", "terminal_ts", "updated_ts", "updateTime", "workingTime", "transactTime"):
            if (
                (ts_v := parse_pos_epoch_s(ep.get(key))) is not None
                and ts_v >= base_ts
                and (max_ts is None or ts_v <= max_ts)
            ):
                fill_ts = max(fill_ts, ts_v)
                break
    if fill_ts <= base_ts:
        hist = it.get("history") if isinstance(it.get("history"), list) else []
        last_h = hist[-1] if hist and isinstance(hist[-1], dict) else {}
        if str(last_h.get("action") or "") in ("RECONCILED_EXECUTED", "RECONCILED_PARTIAL"):
            if (
                (lh_ts := parse_pos_epoch_s(last_h.get("ts"))) is not None
                and lh_ts > fill_ts
                and (max_ts is None or lh_ts <= max_ts)
            ):
                fill_ts = lh_ts
    if fill_ts <= base_ts:
        for key in ("executed_at", "executed_ts"):
            if (
                (ts_v := parse_pos_epoch_s(it.get(key))) is not None
                and ts_v > fill_ts
                and (max_ts is None or ts_v <= max_ts)
            ):
                fill_ts = ts_v
                break
    return fill_ts


def _extract_intent_notional_usd(it: dict[str, Any]) -> float:
    return _intent_executed_notional_usd(it)


def compute_signed_price_edge_pct(side: str, entry_px: float, exit_px: float) -> float:
    """Return directional gross percentage price move from ``entry_px`` to ``exit_px`` (+ favorable)."""
    s_norm = normalize_side(side)
    ep = safe_pos_float(entry_px, default=None)
    xp = safe_pos_float(exit_px, default=None)
    if ep is None or xp is None or s_norm not in ("BUY", "SELL"):
        return 0.0
    return (
        ((xp - ep) / ep) * 100.0
        if s_norm == "BUY"
        else ((ep - xp) / ep) * 100.0
    )


def resolve_matched_notional_usd(entry_usd: float, exit_usd: float) -> float:
    """Return matched round-trip USD notional (``min`` when both positive, else ``max``)."""
    e_u = safe_nonneg_float(entry_usd, default=0.0)
    x_u = safe_nonneg_float(exit_usd, default=0.0)
    return min(e_u, x_u) if (e_u > 0.0 and x_u > 0.0) else max(e_u, x_u)


def _extract_lifo_row_qty(row: dict[str, Any]) -> tuple[float, bool]:
    """Return ``(positive_qty, has_explicit_qty)`` for a filled LIFO lot row."""
    if (q_exp := safe_pos_float(row.get("qty"), default=None)) is not None:
        return q_exp, True
    if (q_fill := safe_pos_float(row.get("filled_qty"), default=None)) is not None:
        return q_fill, True
    px = safe_pos_float(row.get("px") if row.get("px") is not None else row.get("price"), default=None)
    usd = safe_pos_float(row.get("usd") if row.get("usd") is not None else row.get("cost_usd"), default=None)
    if px is not None and usd is not None:
        return usd / px, False
    return 0.0, False


def _slice_lifo_row(row: dict[str, Any], matched_qty: float, total_qty: float) -> dict[str, Any]:
    """Return a proportional slice of ``row`` carrying ``matched_qty`` and scaled ``usd``/``cost_usd``."""
    sliced = dict(row)
    if total_qty <= 0.0 or matched_qty >= total_qty - 1e-12:
        if total_qty > 0.0:
            sliced["qty"] = total_qty
        return sliced
    ratio = matched_qty / total_qty
    sliced["qty"] = matched_qty
    if (usd_v := safe_pos_float(row.get("usd"), default=None)) is not None:
        sliced["usd"] = usd_v * ratio
    if (cost_v := safe_pos_float(row.get("cost_usd"), default=None)) is not None:
        sliced["cost_usd"] = cost_v * ratio
    return sliced


def match_filled_intent_rows_lifo(
    filled_rows: Sequence[dict[str, Any]],
    *,
    max_sell_reload_hold_sec: Optional[float] = None,
    allow_sell_reloads: bool = True,
) -> tuple[list[tuple[str, dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Chronologically match filled rows LIFO per ``inst_key``, consuming executed qty and retaining lot remainders."""
    sorted_rows = sorted(filled_rows, key=lambda r: r["ts"])
    eff_sell_reload_ttl = (
        safe_pos_float(max_sell_reload_hold_sec, default=None)
        if max_sell_reload_hold_sec is not None
        else None
    )
    # Each stack item is [row_dict, remaining_qty, original_qty, has_explicit_qty].
    pending_buys: dict[Any, list[list[Any]]] = {}
    reloaded_buys: dict[Any, list[list[Any]]] = {}
    pending_sells: dict[Any, list[list[Any]]] = {}
    expired_sells: list[dict[str, Any]] = []
    closed_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    pair_idx_by_src: dict[tuple[str, int, int], tuple[int, float, float, float, float]] = {}

    def _record_closed_pair(
        pair_kind: str,
        lot_row: dict[str, Any],
        lot_matched_q: float,
        lot_orig: float,
        incoming: dict[str, Any],
        in_matched_q: float,
        in_orig: float,
    ) -> None:
        # Coalesce split slices of the exact same entry/exit fills (e.g. a reload BUY split across
        # pending_buys + reloaded_buys and later closed by a single SELL) into one closed trade.
        src_key = (pair_kind, id(lot_row), id(incoming))
        if (prev := pair_idx_by_src.get(src_key)) is not None:
            idx, prev_lot_q, prev_lot_orig, prev_in_q, prev_in_orig = prev
            new_lot_q = min(prev_lot_orig, prev_lot_q + lot_matched_q)
            new_in_q = min(prev_in_orig, prev_in_q + in_matched_q)
            closed_pairs[idx] = (
                pair_kind,
                _slice_lifo_row(lot_row, new_lot_q, prev_lot_orig),
                _slice_lifo_row(incoming, new_in_q, prev_in_orig),
            )
            pair_idx_by_src[src_key] = (idx, new_lot_q, prev_lot_orig, new_in_q, prev_in_orig)
            return
        pair_idx_by_src[src_key] = (len(closed_pairs), lot_matched_q, lot_orig, in_matched_q, in_orig)
        closed_pairs.append(
            (pair_kind, _slice_lifo_row(lot_row, lot_matched_q, lot_orig), _slice_lifo_row(incoming, in_matched_q, in_orig))
        )

    def _dust_eps(orig_a: float, orig_b: float, explicit_a: bool, explicit_b: bool) -> float:
        if explicit_a and explicit_b:
            return 1e-9
        return max(1e-9, 0.01 * max(orig_a, orig_b, 1e-9))

    def _is_dust_remainder(rem_q: float, orig_q: float, row_obj: Mapping[str, Any], eps: float) -> bool:
        if rem_q <= eps:
            return True
        if orig_q > 0.0 and (rem_q / orig_q) <= _LIFO_REMAINDER_DUST_MAX_FRAC:
            px_v = safe_pos_float(
                row_obj.get("px") if row_obj.get("px") is not None else row_obj.get("price"),
                default=0.0,
            ) or 0.0
            if px_v > 0.0:
                rem_usd = rem_q * px_v
            else:
                orig_usd = safe_pos_float(
                    row_obj.get("usd") if row_obj.get("usd") is not None else row_obj.get("cost_usd"),
                    default=0.0,
                ) or 0.0
                rem_usd = orig_usd * (rem_q / orig_q) if orig_usd > 0.0 else 0.0
            if 0.0 < rem_usd < _LIFO_REMAINDER_DUST_USD:
                return True
        return False

    def _consume_stack(
        stack: list[list[Any]],
        incoming: dict[str, Any],
        rem_qty: float,
        orig_in_qty: float,
        in_explicit: bool,
        pair_kind: str,
    ) -> float:
        while stack and rem_qty > 1e-12:
            top = stack[-1]
            lot_row, lot_rem, lot_orig, lot_exp = top[0], top[1], top[2], top[3]
            if lot_orig <= 0.0 or orig_in_qty <= 0.0:
                stack.pop()
                closed_pairs.append((pair_kind, dict(lot_row), dict(incoming)))
                return 0.0
            if (not lot_exp) and (not in_explicit):
                lot_px = safe_pos_float(
                    lot_row.get("px") if lot_row.get("px") is not None else lot_row.get("price"),
                    default=0.0,
                ) or 0.0
                in_px = safe_pos_float(
                    incoming.get("px") if incoming.get("px") is not None else incoming.get("price"),
                    default=0.0,
                ) or 0.0
                lot_rem_usd = lot_rem * lot_px
                in_rem_usd = rem_qty * in_px
                max_u = max(lot_rem_usd, in_rem_usd)
                if max_u > 0.0 and abs(lot_rem_usd - in_rem_usd) / max_u <= 0.05:
                    stack.pop()
                    _record_closed_pair(pair_kind, lot_row, lot_rem, lot_orig, incoming, rem_qty, orig_in_qty)
                    return 0.0
            eps = _dust_eps(lot_orig, orig_in_qty, lot_exp, in_explicit)
            matched_q = min(lot_rem, rem_qty)
            _record_closed_pair(pair_kind, lot_row, matched_q, lot_orig, incoming, matched_q, orig_in_qty)
            lot_rem -= matched_q
            rem_qty -= matched_q
            if _is_dust_remainder(lot_rem, lot_orig, lot_row, eps):
                stack.pop()
            else:
                top[1] = lot_rem
            if _is_dust_remainder(rem_qty, orig_in_qty, incoming, eps):
                rem_qty = 0.0
                break
        return rem_qty

    for row in sorted_rows:
        side = normalize_side(row.get("side"))
        if side not in ("BUY", "SELL"):
            continue
        ikey = row["inst_key"]
        row_qty, row_exp = _extract_lifo_row_qty(row)
        if side == "BUY":
            s_queue = pending_sells.get(ikey) if allow_sell_reloads else None
            if s_queue and eff_sell_reload_ttl is not None:
                buy_ts = safe_float(row.get("ts"), default=0.0) or 0.0
                if buy_ts > 0.0:
                    fresh_sells: list[list[Any]] = []
                    for item in s_queue:
                        sell_ts = safe_float(item[0].get("ts"), default=0.0) or 0.0
                        if sell_ts > 0.0 and (buy_ts - sell_ts) > eff_sell_reload_ttl:
                            expired_sells.append(_slice_lifo_row(item[0], item[1], item[2]))
                        else:
                            fresh_sells.append(item)
                    s_queue[:] = fresh_sells
            if s_queue:
                def _stack_rem_usd(queue: list[list[Any]]) -> float:
                    return sum(
                        (safe_pos_float(it[0].get("usd"), default=0.0) or 0.0) * (it[1] / it[2])
                        for it in queue
                        if it[2] > 0.0
                    )

                rem_sell_usd_before = _stack_rem_usd(s_queue)
                in_usd = safe_pos_float(row.get("usd"), default=0.0) or 0.0
                rem_after = _consume_stack(s_queue, row, row_qty, row_qty, row_exp, "SELL->BUY")
                consumed_sell_usd = max(0.0, rem_sell_usd_before - _stack_rem_usd(s_queue))
                if rem_after > 0.0 and _is_dust_remainder(rem_after, row_qty, row, 1e-12):
                    rem_after = 0.0
                # A spot reload BUY closes the SELL->BUY leg and opens live long inventory in
                # reloaded_buys without duplicating open BUY_MTM while still held.
                is_notional_reload = consumed_sell_usd > 0.0 and in_usd <= consumed_sell_usd * 1.05
                if rem_after <= 1e-12 or is_notional_reload:
                    reloaded_buys.setdefault(ikey, []).append([row, row_qty, row_qty, row_exp])
                else:
                    reloaded_buys.setdefault(ikey, []).append([row, row_qty - rem_after, row_qty, row_exp])
                    pending_buys.setdefault(ikey, []).append([row, rem_after, row_qty, row_exp])
            else:
                pending_buys.setdefault(ikey, []).append([row, row_qty, row_qty, row_exp])
        else:
            rem_sell = row_qty
            b_queue = pending_buys.get(ikey)
            if b_queue:
                rem_sell = _consume_stack(b_queue, row, rem_sell, row_qty, row_exp, "BUY->SELL")
            if rem_sell > 1e-12 and (rb_queue := reloaded_buys.get(ikey)):
                rem_sell = _consume_stack(rb_queue, row, rem_sell, row_qty, row_exp, "BUY->SELL")
            if rem_sell > 0.0 and _is_dust_remainder(rem_sell, row_qty, row, 1e-12):
                rem_sell = 0.0
            if rem_sell > 1e-12 or (row_qty <= 0.0 and not b_queue and not reloaded_buys.get(ikey)):
                pending_sells.setdefault(ikey, []).append([row, rem_sell, row_qty, row_exp])

    open_buys = [_slice_lifo_row(it[0], it[1], it[2]) for q in pending_buys.values() for it in q]
    open_sells = expired_sells + [_slice_lifo_row(it[0], it[1], it[2]) for q in pending_sells.values() for it in q]
    return closed_pairs, open_buys, open_sells


def match_filled_intent_rows_lifo_in_window(
    filled_rows: Sequence[dict[str, Any]],
    *,
    cutoff_ts: float = 0.0,
    max_pair_hold_sec: Optional[float] = DEFAULT_LIFO_MAX_PAIR_HOLD_SEC,
    max_sell_reload_hold_sec: Optional[float] = DEFAULT_LIFO_MAX_SELL_RELOAD_HOLD_SEC,
    allow_sell_reloads: bool = True,
) -> tuple[list[tuple[str, dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Match a bounded-hydration chronological fill stream LIFO first, then filter outcomes to ``>= cutoff_ts``.

    - Hydrating from ``cutoff_ts - max_pair_hold_sec`` preserves genuine cross-boundary entries (preventing
      in-window stop-loss SELLs from inverting into phantom ``SELL->BUY`` wins) while preventing weeks-old
      ghost AI BUYs (already closed on a shared wallet by BOT/MANUAL actors) from poisoning recent PnL.
    - Bounding unmatched spot ``SELL->BUY`` reload anchors to ``max_sell_reload_hold_sec`` (default 24h)
      prevents multi-day spot inventory liquidations from hijacking fresh breakout BUYs as phantom short losses.
    """
    eff_max_hold = (
        safe_pos_float(max_pair_hold_sec, default=None)
        if max_pair_hold_sec is not None
        else None
    )
    eff_sell_reload = (
        safe_pos_float(max_sell_reload_hold_sec, default=None)
        if max_sell_reload_hold_sec is not None
        else None
    )
    if cutoff_ts > 0.0 and eff_max_hold is not None:
        hydrate_cutoff = cutoff_ts - eff_max_hold
        lifo_stream = [
            row for row in filled_rows
            if (safe_float(row.get("ts"), default=0.0) or 0.0) >= hydrate_cutoff
        ]
    else:
        lifo_stream = list(filled_rows)
    closed_pairs, open_buys, open_sells = match_filled_intent_rows_lifo(
        lifo_stream,
        max_sell_reload_hold_sec=eff_sell_reload,
        allow_sell_reloads=allow_sell_reloads,
    )
    if cutoff_ts <= 0.0:
        return closed_pairs, open_buys, open_sells
    win_closed = [
        pair for pair in closed_pairs
        if (ex_ts := (safe_float(pair[2].get("ts"), default=0.0) or 0.0)) >= cutoff_ts
        and (
            eff_max_hold is None
            or (ex_ts - (safe_float(pair[1].get("ts"), default=0.0) or 0.0)) <= eff_max_hold
        )
        and (
            pair[0] != "SELL->BUY"
            or eff_sell_reload is None
            or (ex_ts - (safe_float(pair[1].get("ts"), default=0.0) or 0.0)) <= eff_sell_reload
        )
    ]
    win_open_buys = [
        row for row in open_buys
        if (safe_float(row.get("ts"), default=0.0) or 0.0) >= cutoff_ts
    ]
    win_open_sells = [
        row for row in open_sells
        if (safe_float(row.get("ts"), default=0.0) or 0.0) >= cutoff_ts
    ]
    return win_closed, win_open_buys, win_open_sells


def build_normalized_filled_ai_intent_row(
    it: Mapping[str, Any],
    *,
    venue: str,
    symbol: str,
    side: str,
    ts_s: float,
    px: float,
    fee_resolver: Optional[Callable[[str, str, str], Optional[float]]] = None,
    include_slippage: bool = False,
    include_attribution: bool = False,
    model_used: str = "",
    override_codes: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the canonical normalized filled-intent row shared by scorecard, calibration, and attribution."""
    ot = extract_intent_order_type(it)
    inv_px, tgt_px = extract_intent_trade_plan_levels(it, side=side, ref_price=px)
    live_rt = fee_resolver(venue, symbol, ot) if callable(fee_resolver) else None
    rt_bps = resolve_venue_round_trip_fee_bps(venue, symbol, order_type=ot, round_trip_fee_bps=live_rt)
    v_k, b_k, q_k, _ = _intent_venue_symbol_side_key(venue, symbol, side)
    exec_payload = it.get("execution_payload")
    exec_qty = (
        safe_pos_float(extract_executed_qty(exec_payload, default=0.0), default=None)
        if isinstance(exec_payload, Mapping)
        else None
    )
    row: dict[str, Any] = {
        "intent_id": _extract_intent_id(it),
        "ts": ts_s,
        "venue": venue,
        "symbol": symbol,
        "inst_key": (v_k, b_k, q_k),
        "side": side,
        "order_type": ot,
        "px": px,
        "qty": exec_qty,
        "usd": _extract_intent_notional_usd(it),
        "leg_fee_bps": rt_bps / 2.0,
        "rt_fee_bps": rt_bps,
        "invalidation_px": inv_px,
        "target_px": tgt_px,
        "horizon_h": extract_intent_horizon_hours(it),
        "confidence": clean_scale(it.get("confidence"), default=None, allow_percent=True) if it.get("confidence") is not None else None,
        "has_plan": _is_actionable_filled_trade_plan(venue, symbol, side, inv_px, tgt_px),
        "resolved_plan_status": extract_frozen_trade_plan_status(it),
    }
    if include_slippage:
        lim_slip, arr_sf, mkt_slip = extract_fill_execution_slippage(it, side=side, exec_px=px, order_type=ot)
        row["limit_slip_bps"] = lim_slip
        row["arrival_sf_bps"] = arr_sf
        row["market_slip_bps"] = mkt_slip
        row["limit_passive_offset_bps"] = extract_limit_passive_offset_bps(it, side=side, order_type=ot)
    if include_attribution:
        row["intent_id"] = _extract_intent_id(it)
        row["order_id"] = extract_intent_primary_order_id(it, default="", include_top_level=True)
        row["model_used"] = model_used or (clean_scalar_str(it.get("model_used")) or "unknown")
        row["override_codes"] = list(override_codes)
    return row


def format_signed_usd(val: Any, *, decimals: int = 2) -> str:
    """Format a signed USD value as ``+$X.XX`` / ``-$X.XX`` (or integer dollars when ``decimals=0``)."""
    v = safe_float(val, default=0.0) or 0.0
    prec = max(0, safe_nonneg_int(decimals, default=2))
    return f"+${abs(v):.{prec}f}" if v >= 0.0 else f"-${abs(v):.{prec}f}"


def extract_live_prices_from_cache_payload(raw_data: Any) -> dict[str, float]:
    """Parse ``cache_current_price.json`` payload items into a clean ``symbol -> positive_price`` map."""
    items = raw_data.get("items") if isinstance(raw_data, Mapping) else None
    prices: dict[str, float] = {}
    if isinstance(items, Mapping):
        for k, v in items.items():
            px = safe_pos_float(extract_current_price_item(v), default=None)
            if px is None and isinstance(v, Mapping):
                px = safe_pos_float(v.get("price"), default=None)
            if px is not None:
                prices[str(k)] = px
    return prices


def build_intent_live_price_map(
    prices_and_trends: Any,
    tradable_positions: Any = None,
) -> dict[str, Any]:
    """Build a unified symbol / ``venue:symbol`` live price lookup map for MTM scoring and calibration."""
    sc_prices: dict[str, Any] = dict(prices_and_trends) if isinstance(prices_and_trends, Mapping) else {}
    for tp in (tradable_positions if isinstance(tradable_positions, Sequence) and not isinstance(tradable_positions, (str, bytes)) else ()):
        if (
            isinstance(tp, Mapping)
            and tp.get("symbol")
            and (tp_px := safe_pos_float(tp.get("price"), default=None)) is not None
        ):
            tp_sym = str(tp["symbol"])
            sc_prices.setdefault(tp_sym, tp_px)
            if tp.get("venue"):
                sc_prices[f"{tp['venue']}:{tp_sym}"] = tp_px
    return sc_prices


def _resolve_live_price_for_symbol(
    live_prices: Mapping[str, Any],
    venue: str,
    symbol: str,
) -> Optional[float]:
    if not isinstance(live_prices, Mapping) or not live_prices:
        return None
    ven = normalize_venue_name(clean_scalar_str(venue) or "")
    sym = clean_scalar_str(symbol) or ""
    if not sym:
        return None
    cands: list[str] = []
    if ven:
        cands.append(f"{ven}:{sym}")
    cands.append(sym)
    for var in scoped_cache_symbol_variants(
        sym, venue=ven, quote_isolated=True, include_original=False, include_base=True
    ):
        if ven:
            cands.append(f"{ven}:{var}")
        cands.append(var)
    for key in cands:
        raw = casefold_get(live_prices, key)
        if isinstance(raw, Mapping):
            px = safe_pos_float(raw.get("price"), default=None)
        else:
            px = safe_pos_float(raw, default=None)
        if px is not None:
            return px
    return None


def resolve_venue_round_trip_fee_bps(
    venue: Any,
    symbol: Any = "",
    *,
    order_type: Any = "LIMIT",
    round_trip_fee_bps: Optional[float] = None,
) -> float:
    """Resolve declarative round-trip (2x leg) fee in basis points via venue metadata SSOT (0 ms, no I/O)."""
    if round_trip_fee_bps is not None:
        return round(safe_nonneg_float(round_trip_fee_bps, default=0.0), 4)
    ven = normalize_venue_name(clean_scalar_str(venue) or "")
    sym = clean_scalar_str(symbol) or ""
    if ProviderVenueMetadataMixin.supports_tokenized_assets(ven) and sym and resolve_symbol_identity(sym).is_tokenized_equity:
        return 0.0
    _, maker_bps, taker_bps, _ = ProviderVenueMetadataMixin.resolve_venue_default_fee_spec(ven)
    ot = clean_upper_scalar(order_type) or "LIMIT"
    leg_bps = safe_nonneg_float(taker_bps if ot == "MARKET" else maker_bps, default=10.0)
    return round(2.0 * leg_bps, 4)


def build_persisted_round_trip_fee_resolver(
    cache_dir: Optional[str],
    *,
    now_ts: Optional[float] = None,
) -> Optional[Callable[[str, str, str], Optional[float]]]:
    """Build a memoized ``(venue, symbol, order_type) -> round_trip_fee_bps`` resolver from persisted fee state."""
    cdir = clean_scalar_str(cache_dir)
    if not cdir:
        return None
    from .venue_fee_maintenance import read_persisted_venue_fee_spec

    eff_now = resolve_now_ts(now_ts)
    memo: dict[tuple[str, str, str], Optional[float]] = {}

    def _resolve(venue: str, symbol: str, order_type: str = "LIMIT") -> Optional[float]:
        ven = normalize_venue_name(clean_scalar_str(venue) or "")
        sym = canonical_display_symbol(symbol, venue=ven or None) or clean_scalar_str(symbol) or ""
        ot = clean_upper_scalar(order_type) or "LIMIT"
        key = (ven, sym, ot)
        if key in memo:
            return memo[key]
        res: Optional[float] = None
        try:
            spec = read_persisted_venue_fee_spec(ven, sym, cache_dir=cdir, now_ts=eff_now)
            if isinstance(spec, Mapping) and spec:
                leg_keys = ("taker_fee_bps", "taker_bps") if ot == "MARKET" else ("maker_fee_bps", "maker_bps")
                leg_bps = next(
                    (v for lk in leg_keys if (v := safe_nonneg_float(spec.get(lk), default=None)) is not None),
                    None,
                )
                if leg_bps is not None:
                    res = round(2.0 * leg_bps, 4)
        except Exception:
            res = None
        memo[key] = res
        return res

    return _resolve


def resolve_venue_flip_min_edge_pct(
    venue: Any,
    symbol: Any = "",
    *,
    order_type: Any = "LIMIT",
    base_min_edge_pct: float = DEFAULT_FLIP_MIN_EDGE_PCT,
    round_trip_fee_bps: Optional[float] = None,
) -> tuple[float, float]:
    """Scale flip minimum edge by venue round-trip fee anchored at Binance 20 bps RT.

    Returns ``(effective_min_edge_pct, venue_rt_fee_bps)``.
    With default ``base_min_edge_pct=0.60``:
    - Kraken xStocks (0 bps RT) -> 0.20%
    - Hyperliquid LIMIT (8 bps RT) -> 0.36% (MARKET 14 bps -> 0.48%)
    - Binance LIMIT/MARKET (20 bps RT) -> 0.60%
    - Trading212 (30 bps FX RT) -> 0.80%
    - Kraken Crypto LIMIT (32 bps RT) -> 0.84% (MARKET 52 bps -> 1.24%)
    """
    rt_bps = resolve_venue_round_trip_fee_bps(
        venue, symbol, order_type=order_type, round_trip_fee_bps=round_trip_fee_bps
    )
    base_edge = safe_nonneg_float(base_min_edge_pct, default=DEFAULT_FLIP_MIN_EDGE_PCT)
    if base_edge <= 0.0:
        return 0.0, rt_bps
    rt_pct = rt_bps / 100.0
    ref_pct = _REFERENCE_RT_FEE_BPS / 100.0
    adjusted = base_edge + 2.0 * (rt_pct - ref_pct)
    floor = max(_MIN_FLIP_EDGE_FLOOR_PCT, 1.5 * rt_pct) if base_edge >= 0.20 else base_edge
    return round(max(floor, adjusted), 4), rt_bps


def evaluate_ai_target_ev_guard(
    intent: dict[str, Any],
    *,
    decision: str,
    symbol: str,
    venue: str,
    price: float,
    target_ev_fee_mult: float = DEFAULT_TARGET_EV_FEE_MULT,
    min_target_rr: float = DEFAULT_MIN_TARGET_RR,
    round_trip_fee_bps: Optional[float] = None,
    require_buy_plan: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Pure 4B-1 guard blocking BUY entries and ``urgency='NORMAL'`` SELL intents whose trade plan is missing, invalid, negative-EV, or poor R:R.

    Returns ``(allowed, reason, metrics)``.
    - Rejects any explicitly supplied malformed (``0``, negative, non-numeric) or geometrically invalid
      ``target_px`` / ``invalidation_px`` on a BUY. On a SELL such a level is ignored: the model often writes its
      sale price as ``target_px``, and a mislabelled plan must not block an exit.
    - When ``require_buy_plan=True``, requires both valid numeric ``target_px`` and ``invalidation_px``
      on BUY entries so EV and R:R cannot be bypassed by omitting either field.
    - Bypasses only defensive ``SELL`` exits with ``urgency == 'HIGH'``; all ``BUY`` entries
      (including momentum/breakout entries) must satisfy both positive-EV and ``min_target_rr`` floors.
    - Blocks when gross distance from entry ``price`` to ``target_px`` is strictly below
      ``max(0.10%, target_ev_fee_mult * venue_round_trip_fee_pct)``, OR when both ``target_px``
      and ``invalidation_px`` are set and gross ``reward / risk < min_target_rr`` (e.g. after chasing a REPLACE).
    """
    mult = safe_nonneg_float(target_ev_fee_mult, default=DEFAULT_TARGET_EV_FEE_MULT)
    min_rr = safe_nonneg_float(min_target_rr, default=DEFAULT_MIN_TARGET_RR)
    if mult <= 0.0 and min_rr <= 0.0 and not _parse_bool_flag(require_buy_plan, False):
        return True, "", {}
    side = normalize_side(decision) or extract_intent_side(intent)
    if side not in ("BUY", "SELL"):
        return True, "", {}
    urgency = clean_upper_scalar(intent.get("urgency")) or "NORMAL"
    if side == "SELL" and urgency == "HIGH":
        return True, "", {"bypassed_urgency": "HIGH"}
    eff_px = safe_pos_float(price, default=0.0) or 0.0
    if eff_px <= 0.0:
        return True, "", {}
    inv_px, tgt_px, raw_inv_px, raw_tgt_px = resolve_intent_trade_plan_levels(intent, side=side, ref_price=eff_px)

    def _fmt_raw(val: Any) -> str:
        return f"{val:g}" if isinstance(val, (int, float)) and not isinstance(val, bool) else str(val)

    # A SELL is an exit: a plan level on the wrong side of its price is dropped, never a reason to keep the position.
    if side == "BUY" and raw_tgt_px is not None and tgt_px is None:
        return (
            False,
            f"ai_invalid_trade_plan({symbol}@{venue}:target={_fmt_raw(raw_tgt_px)} invalid for {side}@{eff_px:g})",
            {"target_px": raw_tgt_px, "entry_price": eff_px},
        )
    if side == "BUY" and raw_inv_px is not None and inv_px is None:
        return (
            False,
            f"ai_invalid_trade_plan({symbol}@{venue}:invalidation={_fmt_raw(raw_inv_px)} invalid for {side}@{eff_px:g})",
            {"invalidation_px": raw_inv_px, "entry_price": eff_px},
        )
    if _parse_bool_flag(require_buy_plan, False) and side == "BUY":
        missing_fields = [
            fld for fld, val in (("target_px", tgt_px), ("invalidation_px", inv_px)) if val is None
        ]
        if missing_fields:
            return (
                False,
                f"ai_missing_trade_plan({symbol}@{venue}:missing={','.join(missing_fields)} for BUY@{eff_px:g})",
                {"missing_fields": missing_fields, "entry_price": eff_px},
            )
    if tgt_px is None:
        return True, "", {}
    order_type = extract_intent_order_type(intent)
    rt_bps = resolve_venue_round_trip_fee_bps(
        venue, symbol, order_type=order_type, round_trip_fee_bps=round_trip_fee_bps
    )
    gross_pct = (
        ((tgt_px - eff_px) / eff_px) * 100.0
        if side == "BUY"
        else ((eff_px - tgt_px) / eff_px) * 100.0
    )
    min_target_pct = max(_MIN_TARGET_EV_FLOOR_PCT, mult * (rt_bps / 100.0)) if mult > 0.0 else 0.0
    metrics: dict[str, Any] = {
        "target_px": tgt_px,
        "target_gross_pct": round(gross_pct, 4),
        "min_target_ev_pct": round(min_target_pct, 4),
        "venue_rt_fee_bps": rt_bps,
    }
    if mult > 0.0 and gross_pct < min_target_pct:
        return (
            False,
            (
                f"ai_negative_ev_target({symbol}@{venue}:target={tgt_px:g}, "
                f"gross={gross_pct:.2f}%<min={min_target_pct:.2f}%, rt_fee={rt_bps:.0f}bps)"
            ),
            metrics,
        )
    if min_rr > 0.0 and inv_px is not None:
        risk_pct = (
            ((eff_px - inv_px) / eff_px) * 100.0
            if side == "BUY"
            else ((inv_px - eff_px) / eff_px) * 100.0
        )
        if risk_pct > 0.0:
            rr_ratio = gross_pct / risk_pct
            metrics["invalidation_px"] = inv_px
            metrics["risk_pct"] = round(risk_pct, 4)
            metrics["reward_risk_ratio"] = round(rr_ratio, 3)
            metrics["min_target_rr"] = round(min_rr, 3)
            if rr_ratio < min_rr:
                return (
                    False,
                    (
                        f"ai_poor_rr_plan({symbol}@{venue}:rr={rr_ratio:.2f}<min={min_rr:.2f}, "
                        f"reward={gross_pct:.2f}%, risk={risk_pct:.2f}%)"
                    ),
                    metrics,
                )
    return True, "", metrics


# The producer's "5m" kinematics (vel_5m_pct_min, accel_5m_pct_min2) are fitted over this window.
KINEMATIC_WINDOW_MIN: float = 5.0


def evaluate_ai_stop_loss_deferral(
    *,
    symbol: str,
    venue: str,
    vel_5m: Optional[float] = None,
    margin_pct: Optional[float] = None,
    us_open_age_min: Optional[float] = None,
    us_open_grace_min: float = DEFAULT_STOP_LOSS_US_OPEN_GRACE_MIN,
) -> tuple[bool, str, dict[str, Any]]:
    """Pure deferral verdict for a by=AI stop-loss (a SELL below the profit gate). Returns ``(allowed, reason, metrics)``.

    - US cash open: no stop-loss in the first ``us_open_grace_min`` minutes after 09:30 New York
      (``us_open_age_min`` is the time since that open, None outside the regular session). The opening flush
      often reverses: on 2021-2026 one-minute data a fall of 2% or more that ended inside the first 15 minutes
      was followed by +0.1% to +0.3% one hour later on BTC, ETH, SOL, ARB and TAO (owner's rule, 7 Dec 2026).
    - Sharp fall: while the price is falling by at least one profit margin per kinematic window, selling loses
      on average against holding. On 2021-2026 one-minute data (BTC, ETH, SOL, TAO, ARB) selling into such a
      fall and buying back 20 minutes later lost in every symbol; acceleration and braking added nothing.
    Missing or stale inputs never defer: an exit is not blocked by a failed read. Which lots a stop-loss may
    close at all is ``evaluate_ai_stop_loss_scope``.
    """
    metrics: dict[str, Any] = {}
    open_age = safe_nonneg_float(us_open_age_min, default=None)
    open_grace = safe_nonneg_float(us_open_grace_min, default=DEFAULT_STOP_LOSS_US_OPEN_GRACE_MIN)
    if open_age is not None and open_age < open_grace:
        metrics.update(us_open_age_min=round(open_age, 1), us_open_grace_min=open_grace)
        return (
            False,
            f"ai_stop_loss_us_open_grace({symbol}@{venue}: US cash open {open_age:.1f}m ago < {open_grace:g}m)",
            metrics,
        )
    vel = safe_float(vel_5m, default=None)
    margin = safe_pos_float(margin_pct, default=None)
    if vel is not None and margin is not None and vel <= -(margin / KINEMATIC_WINDOW_MIN):
        metrics.update(vel_5m=vel, fall_per_window_pct=round(-vel * KINEMATIC_WINDOW_MIN, 2))
        return (
            False,
            (
                f"ai_stop_loss_sharp_fall({symbol}@{venue}: vel_5m={fmt_signed(vel, 3)}%/m, "
                f"{-vel * KINEMATIC_WINDOW_MIN:.2f}% per {KINEMATIC_WINDOW_MIN:g}m >= margin {margin:g}%)"
            ),
            metrics,
        )
    return True, "", metrics


def evaluate_ai_stop_loss_scope(
    *,
    price: float,
    margin_pct: float,
    lots: Sequence[Sequence[Any]],
    intents_by_order_id: Mapping[str, Mapping[str, Any]],
    spot_price: Optional[float] = None,
    price_bars: Optional[Sequence[Any]] = None,
    invalidation_close_min: Any = 0.0,
    now_ts: Optional[float] = None,
    symbol: str = "",
    venue: str = "",
) -> tuple[float, dict[str, Any]]:
    """Pure: the quantity a by=AI stop-loss at ``price`` may close. Returns ``(qty, metrics)``.

    A loss exit closes only open lots (``order_guard.open_lots``) the AI bought that are not in profit at
    ``price`` and whose stop, named before the fall, is confirmed: the ``invalidation_px`` of the lot's BUY plan,
    judged from the fill by ``evaluate_trade_plan_path_status`` (a closed bar of ``invalidation_close_min`` beyond
    the level; a plan frozen INVALIDATED counts). Every other lot leaves only in profit, through the profit gate:
    the AI cannot undo at a loss what a bot or the operator bought (owner's rule, 10 Dec 2026).
    """
    eff_now = resolve_now_ts(now_ts)
    scope_qty = confirmed_qty = 0.0
    for lot_qty, lot_px, owner, fill in lots:
        if owner != AI_OWNER or profit_diff_pct("SELL", price, lot_px) >= margin_pct:
            continue
        scope_qty += lot_qty
        intent = next(
            (
                hit
                for raw_id in (extract_order_id(fill, default=""), extract_client_order_id(fill, default=""))
                if raw_id
                and isinstance(hit := intents_by_order_id.get(str(raw_id).lower()), dict)
            ),
            None,
        )
        if intent is None:
            continue
        inv_px, _ = extract_intent_trade_plan_levels(intent, side="BUY", ref_price=lot_px)
        if inv_px is None:
            continue
        if extract_frozen_trade_plan_status(intent) == "INVALIDATED" or evaluate_trade_plan_path_status(
            "BUY",
            spot_price,
            inv_px,
            None,
            start_ts=extract_timestamp_s(fill, default=0.0) or 0.0,
            end_ts=eff_now + 60.0,
            price_bars=price_bars,
            invalidation_close_min=invalidation_close_min,
            symbol=symbol,
            venue=venue,
        ) == "INVALIDATED":
            confirmed_qty += lot_qty
    return confirmed_qty, {"stop_loss_scope_qty": round(scope_qty, 8), "stop_loss_confirmed_qty": round(confirmed_qty, 8)}


def evaluate_ai_sell_lot_scope(
    *,
    symbol: str,
    venue: str,
    price: float,
    effective_usd: float,
    min_notional_usd: float,
    in_profit_qty: float,
    stop_loss_qty: float,
    gate_pass_px: Optional[float] = None,
    resting_qty: float = 0.0,
) -> tuple[bool, float, str, dict[str, Any]]:
    """Pure: cut a by=AI SELL to the lots it may close. Returns ``(allowed, effective_usd, reason, metrics)``.

    ``in_profit_qty`` is what the profit gate lets the order close (the lots it is in profit against, less what the
    AI's own SELLs resting before it close: ``resting_qty``) and ``stop_loss_qty`` what
    ``evaluate_ai_stop_loss_scope`` adds. Less than ``min_notional_usd`` in total refuses the order and names what
    stands in its way: the resting SELLs, or the price at which a profit sale passes (``gate_pass_px``); a larger
    order is clamped.
    """
    usd = safe_nonneg_float(effective_usd, default=0.0) or 0.0
    scope_usd = (max(0.0, in_profit_qty) + max(0.0, stop_loss_qty)) * price
    metrics = {"in_profit_qty": round(in_profit_qty, 8), "stop_loss_qty": round(stop_loss_qty, 8)}
    if scope_usd < max(safe_nonneg_float(min_notional_usd, default=0.0) or 0.0, 1e-9):
        pass_px = safe_pos_float(gate_pass_px, default=None)
        hint = f"; a profit sale passes at {_passing_line(pass_px, 'SELL')}" if pass_px is not None else ""
        if resting_qty > 0.0:
            hint = f"; your resting SELLs at or under this price ({resting_qty:.6g}) already close the lots in profit"
        return (
            False,
            usd,
            (
                f"ai_sell_lot_scope({symbol}@{venue}: ${scope_usd:.0f} sellable, no lot in profit at this price and "
                f"no lot of yours with a confirmed stop; bot and operator lots sell only in profit{hint})"
            ),
            metrics,
        )
    if usd > scope_usd:
        return True, scope_usd, f"ai_sell_lot_scope_clamped({symbol}@{venue}: ${usd:.0f} -> ${scope_usd:.0f})", metrics
    return True, usd, "", metrics


def _passing_line(pass_px: float, side: str) -> str:
    """``pass_px`` at six significant digits as the line a refusal names, rounded to the side that still
    passes: a BUY down (``<=``), a SELL up (``>=``)."""
    step = 10.0 ** (math.floor(math.log10(pass_px)) - 5)
    return f"<={math.floor(pass_px / step) * step:.6g}" if side == "BUY" else f">={math.ceil(pass_px / step) * step:.6g}"


def is_hold_bias_explosive_fall(price: Any, adr_pct: Any, recent_high_px: Any, fall_adr_mult: float) -> bool:
    """True while ``price`` is more than ``fall_adr_mult`` x ``adr_pct`` under ``recent_high_px``: the fall that
    lifts the hold-bias floors, the by=AI one below and the sellers' margin (``order_guard.sell_margin_cfg``).
    False when any of the three is unknown."""
    px, adr, high = (safe_pos_float(v, default=None) for v in (price, adr_pct, recent_high_px))
    if px is None or adr is None or high is None:
        return False
    return px <= high * (1.0 - fall_adr_mult * adr / 100.0)


def evaluate_ai_hold_bias_sell_guard(
    *,
    symbol: str,
    venue: str,
    price: float,
    cost_px: Optional[float],
    adr_pct: Optional[float],
    recent_high_px: Optional[float],
    profit_adr_mult: float,
    fall_adr_mult: float,
    firm: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Pure hold bias for a by=AI SELL of a symbol the owner wants held. Returns ``(allowed, reason, metrics)``.

    A sale in profit must clear a floor that follows the symbol's own movement: ``profit_adr_mult`` x its mean
    daily range (``adr_pct``) over the cost. A sale under the cost is a loss exit and is not this rule's. The
    floor is lifted in an explosive fall, the price more than ``fall_adr_mult`` x ``adr_pct`` under
    ``recent_high_px``. An unknown cost or range allows the sale: an exit is never trapped on missing data.
    ``firm`` takes all three exceptions away: the AI sells such a symbol over the floor or not at all, and any
    other exit is the owner's. ``metrics["hold_bias_pass_px"]`` is the price that clears the floor; it is absent
    when the cost or the range is unknown.
    """
    px = safe_pos_float(price, default=None)
    cost = safe_pos_float(cost_px, default=None)
    adr = safe_pos_float(adr_pct, default=None)
    if px is None or cost is None or adr is None:
        return not firm, f"ai_hold_bias_sell({symbol}@{venue}: the cost or the daily range is unknown)" if firm else "", {}
    profit_pct = (px - cost) / cost * 100.0
    floor_pct = profit_adr_mult * adr
    pass_px = cost * (1.0 + floor_pct / 100.0)
    metrics: dict[str, Any] = {
        "hold_bias_cost_px": round(cost, 6),
        "hold_bias_profit_pct": round(profit_pct, 3),
        "hold_bias_floor_pct": round(floor_pct, 3),
        "hold_bias_pass_px": pass_px,
    }
    if profit_pct >= floor_pct or (profit_pct < 0.0 and not firm):
        return True, "", metrics
    if not firm and is_hold_bias_explosive_fall(px, adr, recent_high_px, fall_adr_mult):
        metrics["hold_bias_explosive_fall"] = True
        return True, "", metrics
    return (
        False,
        f"ai_hold_bias_sell({symbol}@{venue}: {fmt_signed(profit_pct, 2)}% over the cost {cost:g} is under "
        f"{profit_adr_mult:g} x ADR7 {adr:.2f}% = {floor_pct:.2f}%; passes at {_passing_line(pass_px, 'SELL')})",
        metrics,
    )


# Gate refusals the override confidence never lifts: the short-trend gate and malformed orders hold on both
# lanes, and a SELL at or over its profit reference but under the margin is a thin profit, not a stop-loss.
NON_OVERRIDABLE_GATE_REASONS: frozenset[str] = frozenset({"trend_deferred", "invalid_order", "profit_below_margin"})
# Probe read failures (the gate read raised): fail closed on BUY (cannot bypass GT_S), while a SELL proceeds
# under lane ``gate_read_failure`` instead of ``override`` so an exit is not trapped or mislabelled as a stop-loss.
GATE_READ_FAILURE_REASONS: frozenset[str] = frozenset({"gate_unavailable"})
# Gate refusals with a known passing price: a resting bid that misses by a hair is lowered onto that line.
REPRICEABLE_GATE_REASONS: frozenset[str] = frozenset({"trend_deferred", "profit_guard"})


def resolve_ai_gate_reprice(
    *,
    decision: str,
    price: float,
    gate_reason: Optional[str],
    gate_pass_px: Optional[float],
    confidence: float,
    margin_pct: Optional[float],
    invalidation_px: Optional[float] = None,
    override_min_confidence: float = DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE,
) -> Optional[float]:
    """Pure: the lower limit price at which a near-miss resting AI BUY passes the gate that refused it, or None.

    The bid moves only down and by less than the venue profit margin, so no gate is loosened, the plan's
    R:R improves and the support the AI chose still holds; a refused intent otherwise costs a whole cycle.
    A profit refusal at override confidence keeps its price (that lane is the AI's own call), a bid is never
    moved to or under its ``invalidation_px``, and a larger miss stays refused with the passing price named.
    """
    px = safe_pos_float(price, default=None)
    pass_px = safe_pos_float(gate_pass_px, default=None)
    margin = safe_pos_float(margin_pct, default=None)
    refusal = clean_scalar_str(gate_reason)
    thr = safe_nonneg_float(override_min_confidence, default=DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE)
    if normalize_side(decision) != "BUY" or px is None or pass_px is None or margin is None or thr <= 0.0:
        return None
    if refusal not in REPRICEABLE_GATE_REASONS:
        return None
    if refusal not in NON_OVERRIDABLE_GATE_REASONS and (safe_nonneg_float(confidence, default=0.0) or 0.0) >= thr:
        return None
    if not 0.0 < (px - pass_px) / px * 100.0 < margin:
        return None
    inv_px = safe_pos_float(invalidation_px, default=None)
    return pass_px if inv_px is None or pass_px > inv_px else None


def evaluate_ai_guard_lane(
    *,
    decision: str,
    symbol: str,
    venue: str,
    confidence: float,
    gate_reason: Optional[str],
    effective_usd: float,
    min_notional_usd: float,
    override_min_confidence: float = DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE,
    risk_budget: Optional[Mapping[str, Any]] = None,
    risk_budget_required: bool = False,
    gate_pass_px: Optional[float] = None,
) -> tuple[bool, float, str, dict[str, Any]]:
    """Pure two-lane verdict for a by=AI order. Returns ``(allowed, effective_usd, reason, metrics)``.

    - Guarded lane (default): the order passed the deterministic profit/trend gates the bots obey
      (``gate_reason`` is None).
    - Non-overridable refusals (``trend_deferred``, ``invalid_order``, ``profit_below_margin``): block at any
      confidence on both sides.
    - Gate read failures (``gate_unavailable``): fail closed on BUY at any confidence (prevents bypassing GT_S);
      on SELL proceed with lane ``gate_read_failure``, not ``override``, so exits are not trapped or mislabelled.
    - Override lane: the profit gate refused it. A BUY needs ``confidence >= override_min_confidence`` and is
      blocked below it. A SELL is the stop-loss lane (an exit under its profit reference) and is never blocked
      on confidence: the declared number does not separate good stop-losses from bad ones. A SELL over the
      reference but under the margin arrives as ``profit_below_margin`` and is refused: it locks in less than
      the margin and is no loss exit.
    - BUY adds are capped by the per-symbol risk budget when the position is underwater or the order
      rides the override lane; an exhausted budget blocks, a partial one clamps ``effective_usd``.
    - ``override_min_confidence <= 0`` disables the lanes (legacy bypass-all); ``risk_budget_required``
      with no usable budget fails closed on BUY.
    - ``gate_pass_px``: the price at which the order the gate refused would pass it. The refusal names it,
      rounded to the passing side (a BUY down, a SELL up), so the next cycle can re-issue the order on the
      right side of the line instead of guessing it.
    """
    usd = safe_nonneg_float(effective_usd, default=0.0) or 0.0
    thr = safe_nonneg_float(override_min_confidence, default=DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE)
    side = normalize_side(decision)
    if side not in ("BUY", "SELL"):
        return True, usd, "", {}
    refusal = clean_scalar_str(gate_reason)
    metrics: dict[str, Any] = {}
    lane = "guarded"
    names_line = refusal is not None and (side == "BUY" or refusal in NON_OVERRIDABLE_GATE_REASONS)
    pass_px = safe_pos_float(gate_pass_px, default=None) if names_line else None
    pass_hint = ""
    if pass_px is not None:
        metrics["gate_pass_px"] = pass_px
        who = "a resting bid passes" if refusal == "trend_deferred" else "passes"
        pass_hint = f"; {who} at {_passing_line(pass_px, side)}"
    if thr > 0.0:
        conf = safe_nonneg_float(confidence, default=0.0) or 0.0
        if refusal is not None:
            metrics["gate_reason"] = refusal
            if refusal in NON_OVERRIDABLE_GATE_REASONS:
                return (
                    False,
                    usd,
                    f"ai_guard_lane({symbol}@{venue}:{side} refused by {refusal}, not overridable{pass_hint})",
                    metrics,
                )
            if refusal in GATE_READ_FAILURE_REASONS:
                if side == "BUY":
                    return False, usd, f"ai_guard_lane({symbol}@{venue}:{side} refused by {refusal}, fail-closed)", metrics
                lane = "gate_read_failure"
            else:
                if side == "BUY" and conf < thr:
                    return (
                        False,
                        usd,
                        f"ai_guard_lane({symbol}@{venue}:{side} refused by {refusal}, conf={conf:.2f}<override={thr:g}{pass_hint})",
                        metrics,
                    )
                lane = "override"
        metrics["guard_lane"] = lane
    if side != "BUY" or not (risk_budget_required or risk_budget is not None):
        return True, usd, "", metrics
    if not isinstance(risk_budget, Mapping):
        return False, usd, f"ai_risk_budget_unavailable({symbol}@{venue})", metrics
    metrics["risk_budget"] = dict(risk_budget)
    if not (lane == "override" or risk_budget.get("underwater")):
        return True, usd, "", metrics
    left = safe_nonneg_float(risk_budget.get("left_usd"), default=0.0) or 0.0
    budget = safe_nonneg_float(risk_budget.get("budget_usd"), default=0.0) or 0.0
    used = safe_nonneg_float(risk_budget.get("used_usd"), default=0.0) or 0.0
    why = "override" if lane == "override" else "underwater"
    if left < (safe_nonneg_float(min_notional_usd, default=0.0) or 0.0) or left <= 0.0:
        return (
            False,
            usd,
            f"ai_risk_budget_exhausted({symbol}@{venue}:{why}, used=${used:.0f}/${budget:.0f})",
            metrics,
        )
    if usd > left:
        return (
            True,
            left,
            f"ai_risk_budget_clamped({symbol}@{venue}:{why}, ${used:.0f}+${left:.0f}/${budget:.0f})",
            metrics,
        )
    return True, usd, "", metrics


def evaluate_ai_tokenized_equity_sell_guard(
    intent: dict[str, Any],
    existing_intents: list[dict[str, Any]],
    *,
    decision: str,
    symbol: str,
    venue: str,
    price: float,
    confidence: float,
    now_ts: float,
    cost_basis_px: Optional[float] = None,
    min_profit_pct: float = DEFAULT_XSTOCK_SELL_MIN_PROFIT_PCT,
    min_target_drop_pct: float = DEFAULT_XSTOCK_SELL_MIN_TARGET_DROP_PCT,
    min_confidence: float = DEFAULT_XSTOCK_SELL_MIN_CONFIDENCE,
    cooldown_hours: float = DEFAULT_XSTOCK_SELL_COOLDOWN_HOURS,
    crash_min_target_drop_pct: float = DEFAULT_XSTOCK_SELL_CRASH_MIN_TARGET_DROP_PCT,
    crash_min_confidence: float = DEFAULT_XSTOCK_SELL_CRASH_MIN_CONFIDENCE,
) -> tuple[bool, str, dict[str, Any]]:
    """Enforce long-term holding discipline on SELL-only tokenized equities (e.g. Kraken EU xStocks).

    Because EU Spot API cannot BUY tokenized equities and the owner must manually log in to rebuy
    with heavy re-entry fees/spread, exits must be rare and satisfy EITHER:
      (A) Profit-taking: unrealized profit >= ``min_profit_pct`` above active cost basis AND a
          high-conviction multi-day (1-2+ day) downside ``target_px`` >= ``min_target_drop_pct`` lower; OR
      (B) Imminent-crash capital preservation: ``urgency == "HIGH"`` AND ``confidence >= crash_min_confidence``
          AND an explicit crash ``target_px`` >= ``crash_min_target_drop_pct`` below sell price (bypassing the
          profit floor to stop severe losses while still enforcing the 24h sell cooldown).
    """
    side = normalize_side(decision) or extract_intent_side(intent)
    if side != "SELL":
        return True, "", {}
    ven = normalize_venue_name(clean_scalar_str(venue) or "")
    sym = clean_scalar_str(symbol) or ""
    if not (ven and sym and ProviderVenueMetadataMixin.supports_tokenized_assets(ven) and resolve_symbol_identity(sym).is_tokenized_equity):
        return True, "", {}

    req_profit_pct = safe_nonneg_float(min_profit_pct, default=DEFAULT_XSTOCK_SELL_MIN_PROFIT_PCT)
    req_drop_pct = safe_nonneg_float(min_target_drop_pct, default=DEFAULT_XSTOCK_SELL_MIN_TARGET_DROP_PCT)
    req_conf = safe_nonneg_float(min_confidence, default=DEFAULT_XSTOCK_SELL_MIN_CONFIDENCE)
    req_cd_h = safe_nonneg_float(cooldown_hours, default=DEFAULT_XSTOCK_SELL_COOLDOWN_HOURS)
    req_crash_drop_pct = safe_nonneg_float(
        crash_min_target_drop_pct, default=DEFAULT_XSTOCK_SELL_CRASH_MIN_TARGET_DROP_PCT
    )
    req_crash_conf = max(
        req_conf,
        safe_nonneg_float(crash_min_confidence, default=DEFAULT_XSTOCK_SELL_CRASH_MIN_CONFIDENCE),
    )
    if req_profit_pct <= 0.0 and req_drop_pct <= 0.0 and req_conf <= 0.0 and req_cd_h <= 0.0:
        return True, "", {}

    eff_px = safe_pos_float(price, default=0.0) or 0.0
    eff_conf = safe_nonneg_float(confidence, default=0.0)
    eff_now = resolve_now_ts(now_ts)
    eff_cost = safe_pos_float(cost_basis_px, default=None)
    urgency_u = clean_upper_scalar(intent.get("urgency")) if isinstance(intent, dict) else None
    _, tgt_px = extract_intent_trade_plan_levels(intent, side="SELL", ref_price=eff_px) if eff_px > 0.0 else (None, None)
    drop_pct = (((eff_px - tgt_px) / eff_px) * 100.0) if (tgt_px is not None and eff_px > 0.0) else None
    metrics: dict[str, Any] = {
        "xstock_sell_min_profit_pct": req_profit_pct,
        "xstock_sell_min_target_drop_pct": req_drop_pct,
        "xstock_sell_min_confidence": req_conf,
        "xstock_sell_cooldown_hours": req_cd_h,
        "xstock_sell_crash_min_target_drop_pct": req_crash_drop_pct,
        "xstock_sell_crash_min_confidence": req_crash_conf,
    }
    if eff_cost is not None:
        metrics["xstock_cost_basis_px"] = round(eff_cost, 6)
        if eff_px > 0.0:
            metrics["xstock_profit_pct"] = round(((eff_px - eff_cost) / eff_cost) * 100.0, 3)
    if tgt_px is not None and drop_pct is not None:
        metrics["target_px"] = tgt_px
        metrics["xstock_target_drop_pct"] = round(drop_pct, 3)

    is_imminent_crash_exit = bool(
        req_crash_drop_pct > 0.0
        and urgency_u == "HIGH"
        and eff_conf >= req_crash_conf - 1e-9
        and drop_pct is not None
        and drop_pct >= req_crash_drop_pct - 1e-9
    )
    if is_imminent_crash_exit:
        metrics["xstock_crash_protection_exit"] = True

    if req_conf > 0.0 and eff_conf < req_conf - 1e-9:
        return (
            False,
            f"ai_xstock_longterm_low_confidence({sym}@{ven}:conf={eff_conf:.2f}<{req_conf:.2f})",
            metrics,
        )

    if not is_imminent_crash_exit:
        if req_profit_pct > 0.0:
            if eff_cost is None or eff_px <= 0.0:
                return (
                    False,
                    f"ai_xstock_longterm_missing_cost_basis({sym}@{ven}:cannot verify >={req_profit_pct:g}% profit)",
                    metrics,
                )
            profit_pct = ((eff_px - eff_cost) / eff_cost) * 100.0
            metrics["xstock_profit_pct"] = round(profit_pct, 3)
            if profit_pct < req_profit_pct - 1e-9:
                return (
                    False,
                    (
                        f"ai_xstock_longterm_min_profit({sym}@{ven}:px={eff_px:g} vs cost={eff_cost:g}, "
                        f"profit={fmt_signed(profit_pct, 2)}%<+{req_profit_pct:g}%)"
                    ),
                    metrics,
                )

        if req_drop_pct > 0.0 and eff_px > 0.0:
            if tgt_px is None or drop_pct is None:
                return (
                    False,
                    (
                        f"ai_xstock_longterm_missing_target_px({sym}@{ven}:requires explicit multi-day "
                        f"target_px >= {req_drop_pct:g}% below sell price)"
                    ),
                    metrics,
                )
            if drop_pct < req_drop_pct - 1e-9:
                return (
                    False,
                    (
                        f"ai_xstock_longterm_min_target_drop({sym}@{ven}:target={tgt_px:g}, "
                        f"drop={drop_pct:.2f}%<{req_drop_pct:g}% multi-day floor)"
                    ),
                    metrics,
                )

    if req_cd_h > 0.0:
        cur_iid = _extract_intent_id(intent)
        cd_sec = req_cd_h * 3600.0
        latest_sell_ts = 0.0
        for it in _iter_symbol_filled_ai_intents(
            existing_intents, sym, ven, exclude_iid=cur_iid, side="SELL"
        ):
            ts_s = _extract_intent_exec_ts(it, max_ts=eff_now + 60.0)
            if 0.0 < ts_s <= eff_now + 60.0 and ts_s > latest_sell_ts:
                latest_sell_ts = ts_s
        if latest_sell_ts > 0.0 and (eff_now - latest_sell_ts) < cd_sec:
            elapsed_h = max(0.0, (eff_now - latest_sell_ts) / 3600.0)
            metrics["xstock_sell_elapsed_hours"] = round(elapsed_h, 2)
            return (
                False,
                f"ai_xstock_longterm_sell_cooldown({sym}@{ven}:dt={elapsed_h:.1f}h<{req_cd_h:g}h)",
                metrics,
            )

    return True, "", metrics


def manual_buy_reference(position: Any) -> Optional[tuple[str, str, float, str, float, int]]:
    """``(venue, symbol, price, side, fill price, fill ts_ms)`` of a SELL-only position and its last fill."""
    if not isinstance(position, Mapping):
        return None
    ven = normalize_venue_name(clean_scalar_str(position.get("venue")) or "")
    sym = clean_scalar_str(position.get("symbol")) or ""
    if not (
        ven
        and sym
        and ProviderVenueMetadataMixin.supports_tokenized_assets(ven)
        and resolve_symbol_identity(sym, venue=ven).is_tokenized_equity
    ):
        return None
    side = normalize_side(position.get("last_action_side"))
    if side not in ("BUY", "SELL"):
        return None
    px = safe_pos_float(position.get("price"), default=None)
    ref_px = safe_pos_float(position.get(f"last_{side.lower()}_px"), default=None)
    if px is None or ref_px is None:
        return None
    return ven, sym, px, side, ref_px, safe_nonneg_int(position.get(f"last_{side.lower()}_ts_ms"), default=0)


def _manual_buy_step_alert(
    ref: tuple[str, str, float, str, float, int],
    ref_side: str,
    ref_px: float,
    ref_ts_ms: int,
    alerted_px: Optional[float],
    margin_pct: float,
) -> Optional[dict[str, Any]]:
    """The alert ``margin_pct`` under the reference, or under the price already alerted for it; None over that line."""
    ven, sym, px = ref[:3]
    step = 1.0 - margin_pct / 100.0
    if px > (ref_px if alerted_px is None else alerted_px) * step:
        return None
    return {
        "venue": ven,
        "symbol": sym,
        "price": px,
        "ref_side": ref_side,
        "ref_px": ref_px,
        "ref_ts_ms": ref_ts_ms,
        "drop_pct": round((ref_px - px) / ref_px * 100.0, 2),
        "next_alert_px": px * step,
    }


def evaluate_manual_buy_alert(
    position: Mapping[str, Any],
    *,
    margin_pct: float,
    prior_alert: Optional[Mapping[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """The BUY alert a SELL-only position owes its owner now, or None.

    The venue API cannot BUY a tokenized equity (Kraken EU xStocks answer ``EGeneral:Permission denied``), so
    every purchase is the owner's to do by hand. The alert is due while the price is at least ``margin_pct``
    under the last fill of the position: a SELL to buy back, or a BUY to add to. It is due once per fill, then
    again each time the price is a further ``margin_pct`` under the last alerted price (``prior_alert``); a
    newer fill replaces the reference. The caller sets ``margin_pct`` for the side of that fill.
    """
    ref = manual_buy_reference(position)
    margin = safe_pos_float(margin_pct, default=None)
    if ref is None or margin is None:
        return None
    side, ref_px, ref_ts_ms = ref[3:]
    prior = prior_alert if isinstance(prior_alert, Mapping) else {}
    same_fill = (
        safe_nonneg_int(prior.get(f"{side.lower()}_ts_ms"), default=0) == ref_ts_ms
        and safe_pos_float(prior.get(f"{side.lower()}_px"), default=None) == ref_px
    )
    alerted_px = safe_pos_float(prior.get("alert_px"), default=None) if same_fill else None
    return _manual_buy_step_alert(ref, side, ref_px, ref_ts_ms, alerted_px, margin)


def evaluate_manual_buy_peak_alert(
    position: Mapping[str, Any],
    *,
    peak: Optional[tuple[float, int]],
    margin_pct: float,
    prior_alert: Optional[Mapping[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """The BUY alert of a SELL-only position that rose over its last fill and pulled back, or None.

    ``peak`` is the ``(price, ts_ms)`` of the high since that fill. While the price is over the fill, where
    ``evaluate_manual_buy_alert`` has nothing to say, the alert is due ``margin_pct`` under the peak, then again
    each time the price is a further ``margin_pct`` under the last alerted price (``prior_alert``). A higher peak
    or a newer fill starts the steps over.
    """
    ref = manual_buy_reference(position)
    margin = safe_pos_float(margin_pct, default=None)
    if ref is None or margin is None or peak is None or ref[2] <= ref[4]:
        return None
    peak_px, peak_ts_ms = peak
    prior = prior_alert if isinstance(prior_alert, Mapping) else {}
    same_peak = (
        safe_nonneg_int(prior.get("peak_ts_ms"), default=0) >= ref[5]
        and (safe_pos_float(prior.get("peak_px"), default=0.0) or 0.0) >= peak_px
    )
    alerted_px = safe_pos_float(prior.get("alert_px"), default=None) if same_peak else None
    return _manual_buy_step_alert(ref, "PEAK", peak_px, peak_ts_ms, alerted_px, margin)


def is_manual_buy_alert_rearmed(position: Any, prior_alert: Any) -> bool:
    """True once the price is back over the fill a kept alert was sent for: the next fall starts at the first line again."""
    ref = manual_buy_reference(position)
    prior = prior_alert if isinstance(prior_alert, Mapping) else {}
    alerted_fill_px = first_pos_float(prior.get("sell_px"), prior.get("buy_px"))
    return ref is not None and alerted_fill_px is not None and ref[2] > alerted_fill_px


def _iter_symbol_filled_ai_intents(
    existing_intents: Any,
    symbol: str,
    venue: Optional[str],
    *,
    exclude_iid: str = "",
    side: Optional[str] = None,
):
    """Yield filled AI intents matching ``(symbol, venue)`` (optionally filtered by ``side``)."""
    items = existing_intents if isinstance(existing_intents, list) else []
    canceled_oids = _collect_canceled_order_ids(items, exclude_iid=exclude_iid)
    for it in items:
        if not isinstance(it, dict) or (exclude_iid and _extract_intent_id(it) == exclude_iid):
            continue
        if not _is_filled_ai_intent(it, canceled_oids):
            continue
        if side is not None and extract_intent_side(it) != side:
            continue
        if not symbols_match_intent_scope_and_quote(
            it.get("symbol"), symbol, venue_a=it.get("venue"), venue_b=venue
        ):
            continue
        yield it


def _signed_flip_edge_pct(side: str, ref_opp_px: float, cur_px: float) -> Optional[float]:
    """Return signed favorable percentage move from ``ref_opp_px`` to ``cur_px`` for ``side``."""
    if ref_opp_px <= 0.0 or cur_px <= 0.0:
        return None
    return (
        ((cur_px - ref_opp_px) / ref_opp_px) * 100.0
        if side == "SELL"
        else ((ref_opp_px - cur_px) / ref_opp_px) * 100.0
    )


def evaluate_ai_annual_low_sell_guard(
    intent: dict[str, Any],
    existing_intents: list[dict[str, Any]],
    *,
    decision: str,
    symbol: str,
    venue: str,
    price: float,
    confidence: float,
    low_52w: Optional[float],
    high_52w: Optional[float],
    cost_basis_px: Optional[float] = None,
    spot_price: Optional[float] = None,
    max_pos52w_pct: float = DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT,
    min_confidence: float = DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE,
) -> tuple[bool, str, dict[str, Any]]:
    """Deterministic anti-panic guard for loss-realizing SELLs near the 52-week low.

    Allows all BUY orders, all profitable SELLs, all SELLs when ``Pos52w > max_pos52w_pct``,
    all SELLs when live spot breaks strictly below ``low_52w`` (confirmed annual floor break),
    and high-conviction urgent defensive exits (``confidence >= min_confidence`` and
    ``urgency == "HIGH"``). Blocks tentative loss-realizing SELLs sitting at annual support.
    """
    side = normalize_side(decision) or extract_intent_side(intent)
    if side != "SELL":
        return True, "", {}

    lo_52 = safe_pos_float(low_52w, default=None)
    hi_52 = safe_pos_float(high_52w, default=None)
    thr_pos = safe_nonneg_float(max_pos52w_pct, default=DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT)
    if lo_52 is None or hi_52 is None or hi_52 <= lo_52 or thr_pos <= 0.0:
        return True, "", {}

    eff_px = safe_pos_float(price, default=0.0) or 0.0
    eff_spot = safe_pos_float(spot_price, default=eff_px) or eff_px
    if eff_px <= 0.0 or eff_spot <= 0.0:
        return True, "", {}

    # Confirmed breakdown strictly below the 52-week floor is NEVER blocked.
    if eff_spot < lo_52:
        return True, "", {"pos_52w_pct": 0.0, "low_52w": round(lo_52, 6), "below_52w_low": True}

    pos_52w_pct = ((eff_spot - lo_52) / (hi_52 - lo_52)) * 100.0
    if pos_52w_pct > thr_pos:
        return True, "", {"pos_52w_pct": round(pos_52w_pct, 2), "low_52w": round(lo_52, 6)}

    ref_cost = safe_pos_float(cost_basis_px, default=None)
    if ref_cost is None:
        cur_iid = _extract_intent_id(intent)
        latest_buy_ts = 0.0
        for it in _iter_symbol_filled_ai_intents(
            existing_intents, symbol, venue, exclude_iid=cur_iid, side="BUY"
        ):
            it_ts = _extract_intent_exec_ts(it)
            it_px = safe_pos_float(_extract_intent_exec_price(it), default=None)
            if it_px is not None and it_ts >= latest_buy_ts:
                latest_buy_ts = it_ts
                ref_cost = it_px

    if ref_cost is None or ref_cost <= 0.0:
        return True, "", {"pos_52w_pct": round(pos_52w_pct, 2), "low_52w": round(lo_52, 6)}

    pnl_pct = ((eff_px - ref_cost) / ref_cost) * 100.0
    if pnl_pct >= 0.0:
        return True, "", {
            "pos_52w_pct": round(pos_52w_pct, 2),
            "ref_cost_px": round(ref_cost, 6),
            "pnl_vs_cost_pct": round(pnl_pct, 2),
        }

    conf_f = safe_nonneg_float(confidence, default=0.0) or 0.0
    req_conf = safe_pos_float(min_confidence, default=DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE) or DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE
    urgency = clean_upper_scalar(intent.get("urgency")) or "NORMAL"
    metrics: dict[str, Any] = {
        "pos_52w_pct": round(pos_52w_pct, 2),
        "low_52w": round(lo_52, 6),
        "high_52w": round(hi_52, 6),
        "ref_cost_px": round(ref_cost, 6),
        "pnl_vs_cost_pct": round(pnl_pct, 2),
        "confidence": round(conf_f, 4),
        "min_confidence": req_conf,
        "urgency": urgency,
    }
    if conf_f >= req_conf and urgency == "HIGH":
        return True, "", metrics

    sym_lbl = canonical_display_symbol(symbol) or str(symbol or "").strip().upper()
    ven_lbl = normalize_venue_name(venue) or str(venue or "").strip().lower()
    metrics["annual_low_guard_triggered"] = True
    return (
        False,
        f"ai_annual_low_panic_sell_guard({sym_lbl}@{ven_lbl}: Pos52w={pos_52w_pct:.1f}%<={thr_pos:g}%, "
        f"pnl={pnl_pct:.2f}%<0, requires conf>={req_conf:g} & urgency=HIGH or break<{lo_52:g})",
        metrics,
    )


def evaluate_ai_ping_pong_guard(
    intent: dict[str, Any],
    existing_intents: list[dict[str, Any]],
    *,
    decision: str,
    symbol: str,
    venue: str,
    price: float,
    now_ts: float,
    flip_cooldown_min: float = DEFAULT_FLIP_COOLDOWN_MIN,
    flip_min_edge_pct: float = DEFAULT_FLIP_MIN_EDGE_PCT,
    max_flips_6h: int = DEFAULT_MAX_FLIPS_6H,
    spot_price: Optional[float] = None,
    recent_bot_fill: Optional[Mapping[str, Any]] = None,
    round_trip_fee_bps: Optional[float] = None,
    reclaim_confirmed: bool = False,
    flip_cooldown_mode: str = DEFAULT_ADVISORY_MODE,
    invalidation_close_min: Any = 0.0,
) -> tuple[bool, str, dict[str, Any]]:
    """Deterministic fee-aware anti-ping-pong guard protecting against rapid unprofitable opposite-side flips.

    Returns ``(allowed, reason, metrics)``.
    - Allows opposite-side flips immediately on ``TARGET_HIT``, or on ``INVALIDATED`` only when
      favorable edge >= effective edge or adverse move reaches ``-emergency_drop_pct`` (blocking
      tight micro-stop whipsaws below ``max(2.0%, 4.0 * effective_edge)``).
    - Scales ``flip_min_edge_pct`` by venue round-trip fee (anchored at Binance 20 bps RT), and
      allows flips when favorable edge >= effective edge or on emergency defensive ``SELL`` drops
      <= ``-max(2.0%, 4.0 * effective_edge)``.
    - Blocks narrow-band/adverse rapid flips within ``flip_cooldown_min`` (including fresh ``by=BOT`` fills
      within 30m), unless ``reclaim_confirmed`` (objective V-reclaim) or ``flip_cooldown_mode='advisory'``
      lets the AI engine override. Caps 6h opposite-side reversals at ``max_flips_6h``, but edge-aware:
      a profitable reversal (favorable edge >= effective min_edge) or a confirmed reclaim passes the cap;
      only edge-less churn is capped (emergency crash SELL always passes).
    """
    side = normalize_side(decision) or extract_intent_side(intent)
    if side not in ("BUY", "SELL"):
        return True, "", {}

    opp_side = opposite_side(side)
    cur_iid = _extract_intent_id(intent)
    eff_now = resolve_now_ts(now_ts)
    eff_px = safe_pos_float(price, default=0.0) or 0.0
    eff_spot = safe_pos_float(spot_price, default=eff_px) or eff_px
    cd_min = safe_nonneg_float(flip_cooldown_min, default=DEFAULT_FLIP_COOLDOWN_MIN)
    base_min_edge = safe_nonneg_float(flip_min_edge_pct, default=DEFAULT_FLIP_MIN_EDGE_PCT)
    order_type = extract_intent_order_type(intent)
    min_edge, rt_fee_bps = resolve_venue_flip_min_edge_pct(
        venue,
        symbol,
        order_type=order_type,
        base_min_edge_pct=base_min_edge,
        round_trip_fee_bps=round_trip_fee_bps,
    )
    cap_flips = safe_nonneg_int(max_flips_6h, default=DEFAULT_MAX_FLIPS_6H)
    emergency_drop_pct = max(_MIN_EMERGENCY_SELL_DROP_PCT, min_edge * _EMERGENCY_SELL_EDGE_MULT) if min_edge > 0.0 else 0.0

    if cd_min <= 0.0 and cap_flips <= 0:
        return True, "", {}

    whipsaw_cutoff = eff_now - _WHIPSAW_WINDOW_SEC

    sym_fills: list[tuple[float, str, float, dict[str, Any]]] = []
    latest_opp_ai: Optional[tuple[float, float, dict[str, Any]]] = None
    latest_same_ai_ts = 0.0
    for it in _iter_symbol_filled_ai_intents(existing_intents, symbol, venue, exclude_iid=cur_iid):
        it_side = extract_intent_side(it)
        if it_side not in ("BUY", "SELL"):
            continue
        ts_s = _extract_intent_exec_ts(it, max_ts=eff_now + 60.0)
        if ts_s <= 0.0 or ts_s > eff_now + 60.0:
            continue
        fill_px = _extract_intent_exec_price(it)
        if ts_s >= whipsaw_cutoff:
            sym_fills.append((ts_s, it_side, fill_px, it))
        if it_side == opp_side and (latest_opp_ai is None or ts_s >= latest_opp_ai[0]):
            latest_opp_ai = (ts_s, fill_px, it)
        elif it_side == side and ts_s > latest_same_ai_ts:
            latest_same_ai_ts = ts_s

    # Resolve any fresh by=BOT opposite-side fill within bot cooldown (<= 30m)
    cd_sec = cd_min * 60.0
    bot_cd_sec = min(cd_sec, _MAX_BOT_FLIP_COOLDOWN_SEC) if cd_sec > 0.0 else 0.0
    bot_opp_ts = 0.0
    bot_opp_px = 0.0
    if bot_cd_sec > 0.0 and isinstance(recent_bot_fill, Mapping):
        b_side = normalize_side(recent_bot_fill.get("side"))
        b_ts = parse_pos_epoch_s(recent_bot_fill.get("ts")) or 0.0
        b_px = safe_pos_float(recent_bot_fill.get("price"), default=0.0) or 0.0
        if (
            (not b_side or b_side == opp_side)
            and b_ts > 0.0
            and b_ts <= eff_now + 60.0
            and (eff_now - b_ts) <= bot_cd_sec
        ):
            bot_opp_ts, bot_opp_px = b_ts, b_px

    # 1. Pre-committed AI trade plan check (only for an active, unclosed opposite AI fill not superseded by a newer same-side or BOT fill)
    opp_ai_is_latest_side = bool(latest_opp_ai is not None and latest_opp_ai[0] > latest_same_ai_ts)
    plan_invalidation_suppressed = False
    if opp_ai_is_latest_side and latest_opp_ai[0] >= bot_opp_ts:
        _, opp_px_ai, opp_intent_ai = latest_opp_ai
        plan_status = extract_frozen_trade_plan_status(opp_intent_ai)
        if plan_status not in ("INVALIDATED", "TARGET_HIT") and eff_spot > 0.0:
            inv_px, tgt_px = extract_intent_trade_plan_levels(
                opp_intent_ai, side=opp_side, ref_price=opp_px_ai if opp_px_ai > 0.0 else None
            )
            if inv_px is not None or tgt_px is not None:
                plan_status = evaluate_trade_plan_status(
                    opp_side, eff_spot, inv_px, tgt_px, invalidation_close_min=invalidation_close_min
                )
        if plan_status == "TARGET_HIT":
            return True, "", {"plan_triggered": plan_status, "flip_bypassed_by_plan": True}
        if plan_status == "INVALIDATED":
            plan_fav_pct = _signed_flip_edge_pct(side, opp_px_ai, eff_px)
            if (
                plan_fav_pct is None
                or plan_fav_pct >= min_edge
                or plan_fav_pct <= -emergency_drop_pct
            ):
                return True, "", {"plan_triggered": plan_status, "flip_bypassed_by_plan": True}
            plan_invalidation_suppressed = True

    # Count 6h opposite-side reversals on this symbol (strictly by=AI fills)
    sym_fills.sort(key=lambda r: r[0])
    flips_6h = 0
    prev_side_6h = ""
    for _, f_side, _, _ in sym_fills:
        if prev_side_6h and f_side != prev_side_6h:
            flips_6h += 1
        prev_side_6h = f_side

    metrics: dict[str, Any] = {
        "flips_6h": flips_6h,
        "last_6h_side": prev_side_6h or None,
        "venue_rt_fee_bps": rt_fee_bps,
        "effective_flip_min_edge_pct": min_edge,
        "emergency_drop_pct": round(emergency_drop_pct, 3),
    }
    if plan_invalidation_suppressed:
        metrics["plan_invalidation_below_emergency"] = True

    # Resolve the most recent unclosed opposite-side fill within cooldown (AI fill or fresh BOT fill <= 30m)
    ref_opp_ts = 0.0
    ref_opp_px = 0.0
    ref_opp_actor = ""
    if cd_sec > 0.0 and opp_ai_is_latest_side and (eff_now - latest_opp_ai[0]) <= cd_sec:
        ref_opp_ts, ref_opp_px, ref_opp_actor = latest_opp_ai[0], latest_opp_ai[1], "AI"
    if bot_opp_ts > ref_opp_ts and bot_opp_ts > latest_same_ai_ts:
        ref_opp_ts, ref_opp_px, ref_opp_actor = bot_opp_ts, bot_opp_px, "BOT"

    fav_pct = _signed_flip_edge_pct(side, ref_opp_px, eff_px)
    if fav_pct is not None:
        metrics["flip_fav_pct"] = round(fav_pct, 3)

    is_emergency_sell = bool(
        side == "SELL"
        and fav_pct is not None
        and fav_pct <= -emergency_drop_pct
    )

    # 2. Opposite-side flip cooldown check
    if ref_opp_ts > 0.0:
        elapsed_min = max(0.0, (eff_now - ref_opp_ts) / 60.0)
        eff_cd_min = (bot_cd_sec / 60.0) if ref_opp_actor == "BOT" else cd_min
        metrics["flip_elapsed_min"] = round(elapsed_min, 1)
        metrics["flip_ref_actor"] = ref_opp_actor
        metrics["flip_cooldown_min"] = round(eff_cd_min, 1)
        has_valid_edge = fav_pct is not None and fav_pct >= min_edge
        if not has_valid_edge and not is_emergency_sell:
            if reclaim_confirmed:
                metrics["flip_cooldown_bypassed_by_reclaim"] = True
            elif flip_cooldown_mode == "advisory":
                metrics["flip_cooldown_advisory"] = True
            else:
                fav_lbl = f"{fmt_signed(fav_pct, 2)}%" if fav_pct is not None else "n/a"
                return (
                    False,
                    (
                        f"ai_ping_pong_flip_cooldown({symbol}@{venue}:{opp_side}->{side} "
                        f"by={ref_opp_actor}, dt={elapsed_min:.1f}m<{eff_cd_min:g}m, "
                        f"fav={fav_lbl}<+{min_edge:.2f}%)"
                    ),
                    metrics,
                )

    # 3. 6-hour whipsaw reversal cap per symbol. Edge-aware: a profitable reversal (favorable edge
    #    >= effective min_edge vs the latest opposite fill), a confirmed V-reclaim, or an emergency
    #    crash SELL passes beyond the cap; only edge-less churn is capped.
    if cap_flips > 0 and prev_side_6h and side != prev_side_6h and flips_6h >= cap_flips:
        cap_edge = fav_pct
        if cap_edge is None and latest_opp_ai is not None:
            cap_edge = _signed_flip_edge_pct(side, latest_opp_ai[1], eff_px)
        cap_has_edge = cap_edge is not None and cap_edge >= min_edge
        cap_emergency_sell = side == "SELL" and cap_edge is not None and cap_edge <= -emergency_drop_pct
        if not cap_has_edge and not cap_emergency_sell and not reclaim_confirmed:
            return (
                False,
                f"ai_ping_pong_whipsaw_cap({symbol}@{venue}:{flips_6h}/{cap_flips} flips in 6h)",
                metrics,
            )

    return True, "", metrics


def evaluate_ai_decision_scorecard(
    intents: list[dict[str, Any]],
    *,
    now_ts: float,
    live_prices: Optional[Mapping[str, Any]] = None,
    window_trades: int = DEFAULT_SCORECARD_WINDOW_TRADES,
    max_loss_streak: int = DEFAULT_SCORECARD_MAX_LOSS_STREAK,
    cooldown_hours: float = DEFAULT_SCORECARD_COOLDOWN_HOURS,
    lookback_hours: float = 48.0,
    min_mature_minutes: float = 60.0,
    scope: str = "all",
    fee_resolver: Optional[Callable[[str, str, str], Optional[float]]] = None,
    tradable_positions: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_sell_reloads: bool = False,
    price_bars_by_symbol: Optional[Mapping[str, Sequence[Any]]] = None,
    invalidation_close_min: Any = 0.0,
) -> dict[str, Any]:
    """Deterministically score recent filled ``by=AI`` decisions and compute BUY shadow cooldown state.

    - Closed ``BUY -> SELL`` round-trips score realized price edge (``LOSS`` < -0.35%).
    - Closed unmatched ``SELL -> BUY`` reloads score reload timing edge (``LOSS`` < -0.35%).
    - Open ``BUY`` entries score ``LOSS`` immediately when ``invalidation_px`` is breached, or
      once matured (>= ``min_mature_minutes``, default 60m) if mark-to-market < -1.50% (so
      normal intraday DCA dip noise above invalidation never triggers false BUY cooldowns).
    - Standalone unmatched ``SELL`` exits (e.g. taking profit on older inventory) are never penalized.
    """
    eff_now = resolve_now_ts(now_ts)
    win_n = safe_nonneg_int(window_trades, default=DEFAULT_SCORECARD_WINDOW_TRADES)
    streak_cap = safe_nonneg_int(max_loss_streak, default=DEFAULT_SCORECARD_MAX_LOSS_STREAK)
    cd_hours = safe_nonneg_float(cooldown_hours, default=DEFAULT_SCORECARD_COOLDOWN_HOURS)
    lb_sec = max(3600.0, (safe_pos_float(lookback_hours, default=48.0) or 48.0) * 3600.0)
    mature_sec = max(0.0, safe_nonneg_float(min_mature_minutes, default=60.0)) * 60.0
    prices_map = live_prices if isinstance(live_prices, Mapping) else {}
    items = intents if isinstance(intents, list) else []

    empty_res: dict[str, Any] = {
        "count": 0,
        "total_outcomes": 0,
        "window_trades": win_n,
        "wins": 0,
        "scratches": 0,
        "losses": 0,
        "net_usd": 0.0,
        "avg_edge_pct": 0.0,
        "loss_streak": 0,
        "weak_window": False,
        "latest_loss_ts": 0.0,
        "buy_shadow_active": False,
        "cooldown_remaining_h": 0.0,
        "unmatched_sells": 0,
        "status": "HEALTHY",
        "reason": "",
    }
    if win_n <= 0 or not items:
        return empty_res

    canceled_oids = _collect_canceled_order_ids(items)
    cutoff = eff_now - lb_sec

    filled_rows: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict) or not _is_filled_ai_intent(it, canceled_oids):
            continue
        sym = clean_scalar_str(it.get("symbol")) or ""
        ven = normalize_venue_name(clean_scalar_str(it.get("venue")) or "")
        if scope and scope.strip().lower() != "all" and not matches_asset_scope(sym, ven, scope):
            continue
        side = extract_intent_side(it)
        if side not in ("BUY", "SELL"):
            continue
        ts_s = _extract_intent_exec_ts(it, max_ts=eff_now + 60.0)
        px = _extract_intent_exec_price(it)
        if ts_s <= 0.0 or ts_s > eff_now + 60.0 or px <= 0.0:
            continue
        filled_rows.append(
            build_normalized_filled_ai_intent_row(
                it,
                venue=ven,
                symbol=sym,
                side=side,
                ts_s=ts_s,
                px=px,
                fee_resolver=fee_resolver,
            )
        )

    if not filled_rows:
        return empty_res

    def _classify(
        edge_pct: float,
        *,
        invalidated: bool = False,
        loss_threshold: float = _LOSS_EDGE_PCT,
    ) -> str:
        if invalidated or edge_pct < loss_threshold:
            return "LOSS"
        if edge_pct > _WIN_EDGE_PCT:
            return "WIN"
        return "SCRATCH"

    closed_pairs, open_buys, open_sells = match_filled_intent_rows_lifo_in_window(
        filled_rows, cutoff_ts=cutoff, allow_sell_reloads=allow_sell_reloads
    )
    unmatched_sells = len(open_sells)
    outcomes: list[dict[str, Any]] = []

    # Consolidate connected LIFO slices sharing EITHER the same entry fill (e.g. 1 BUY exited in 2 partial SELLs)
    # OR the same exit fill (e.g. 2 BUYs closed by 1 SELL) into one notional-weighted trade outcome.
    uf_parent: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def _uf_find(node: tuple[Any, ...]) -> tuple[Any, ...]:
        root = node
        while uf_parent.get(root, root) != root:
            root = uf_parent[root]
        cur = node
        while uf_parent.get(cur, cur) != root:
            nxt = uf_parent[cur]
            uf_parent[cur] = root
            cur = nxt
        return root

    def _uf_union(a: tuple[Any, ...], b: tuple[Any, ...]) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            uf_parent[rb] = ra

    pair_records: list[tuple[tuple[Any, ...], str, dict[str, Any], dict[str, Any], float, float]] = []
    for kind, entry_row, exit_row in closed_pairs:
        gross_edge_pct = compute_signed_price_edge_pct(entry_row["side"], entry_row["px"], exit_row["px"])
        pair_rt_bps = 0.5 * (
            safe_nonneg_float(entry_row.get("rt_fee_bps"), default=0.0)
            + safe_nonneg_float(exit_row.get("rt_fee_bps"), default=0.0)
        )
        edge_pct = gross_edge_pct - (pair_rt_bps / 100.0)
        entry_usd = safe_pos_float(entry_row.get("usd"), default=0.0) or 0.0
        exit_usd = safe_pos_float(exit_row.get("usd"), default=0.0) or 0.0
        matched_usd = entry_usd if entry_usd > 0.0 else resolve_matched_notional_usd(entry_usd, exit_usd)
        entry_iid = clean_scalar_str(entry_row.get("intent_id")) or ""
        exit_iid = clean_scalar_str(exit_row.get("intent_id")) or ""
        e_node: tuple[Any, ...] = (
            (kind, "E", entry_iid)
            if entry_iid
            else (kind, "E", entry_row.get("venue"), entry_row.get("symbol"), entry_row["ts"], entry_row.get("px"))
        )
        x_node: tuple[Any, ...] = (
            (kind, "X", exit_iid)
            if exit_iid
            else (kind, "X", exit_row.get("venue"), exit_row.get("symbol"), exit_row["ts"], exit_row.get("px"))
        )
        uf_parent.setdefault(e_node, e_node)
        uf_parent.setdefault(x_node, x_node)
        _uf_union(e_node, x_node)
        pair_records.append((x_node, kind, entry_row, exit_row, matched_usd, edge_pct))

    grouped_closed: dict[tuple[Any, ...], dict[str, Any]] = {}
    for x_node, kind, _entry_row, exit_row, matched_usd, edge_pct in pair_records:
        g_key = _uf_find(x_node)
        agg = grouped_closed.get(g_key)
        if agg is None:
            grouped_closed[g_key] = {
                "ts": exit_row["ts"],
                "kind": kind,
                "symbol": exit_row["symbol"],
                "matched_usd": matched_usd,
                "usd_impact": matched_usd * (edge_pct / 100.0),
                "edge_sum": edge_pct,
                "slices": 1,
            }
        else:
            agg["ts"] = max(agg["ts"], exit_row["ts"])
            agg["matched_usd"] += matched_usd
            agg["usd_impact"] += matched_usd * (edge_pct / 100.0)
            agg["edge_sum"] += edge_pct
            agg["slices"] += 1

    for agg in grouped_closed.values():
        eff_edge = (
            (agg["usd_impact"] / agg["matched_usd"]) * 100.0
            if agg["matched_usd"] > 0.0
            else (agg["edge_sum"] / max(agg["slices"], 1))
        )
        outcomes.append({
            "ts": agg["ts"],
            "kind": agg["kind"],
            "symbol": agg["symbol"],
            "edge_pct": eff_edge,
            "usd_impact": agg["usd_impact"],
            "grade": _classify(eff_edge),
        })

    pos_rows = (
        [p for p in tradable_positions if isinstance(p, Mapping)]
        if isinstance(tradable_positions, Sequence) and not isinstance(tradable_positions, (str, bytes))
        else []
    )
    for buy_row in open_buys:
        if pos_rows:
            pos_hit = next(
                (
                    p for p in pos_rows
                    if symbols_match_intent_scope_and_quote(
                        p.get("symbol"), buy_row["symbol"], venue_a=p.get("venue"), venue_b=buy_row["venue"]
                    )
                ),
                None,
            )
            if pos_hit is not None:
                held_usd_live = (safe_nonneg_float(pos_hit.get("value_usd"), default=0.0) or 0.0) + (
                    safe_nonneg_float(pos_hit.get("locked_base_usd"), default=0.0) or 0.0
                )
                if held_usd_live < 5.0:
                    continue
        spot_px = _resolve_live_price_for_symbol(prices_map, buy_row["venue"], buy_row["symbol"])
        if spot_px is None or spot_px <= 0.0:
            continue
        if buy_row.get("resolved_plan_status") == "INVALIDATED":
            is_invalidated = True
        else:
            sym_bars = resolve_symbol_price_bars(price_bars_by_symbol, buy_row["venue"], buy_row["symbol"])
            plan_st = evaluate_trade_plan_path_status(
                "BUY",
                spot_px,
                buy_row["invalidation_px"],
                buy_row["target_px"],
                start_ts=buy_row["ts"],
                end_ts=eff_now + 60.0,
                price_bars=sym_bars,
                invalidation_close_min=invalidation_close_min,
                symbol=buy_row["symbol"],
                venue=buy_row["venue"],
            )
            is_invalidated = plan_st == "INVALIDATED"
        if not is_invalidated and (eff_now - buy_row["ts"]) < mature_sec:
            continue
        gross_edge_pct = compute_signed_price_edge_pct("BUY", buy_row["px"], spot_px)
        edge_pct = gross_edge_pct - (safe_nonneg_float(buy_row.get("rt_fee_bps"), default=0.0) / 100.0)
        outcomes.append({
            "ts": buy_row["ts"],
            "kind": "BUY_MTM",
            "symbol": buy_row["symbol"],
            "edge_pct": edge_pct,
            "usd_impact": buy_row["usd"] * (edge_pct / 100.0),
            "grade": _classify(
                edge_pct,
                invalidated=is_invalidated,
                loss_threshold=_OPEN_MTM_LOSS_EDGE_PCT,
            ),
        })

    if not outcomes:
        return empty_res

    outcomes.sort(key=lambda o: o["ts"])
    recent = outcomes[-win_n:]
    wins = sum(1 for o in recent if o["grade"] == "WIN")
    scratches = sum(1 for o in recent if o["grade"] == "SCRATCH")
    losses = sum(1 for o in recent if o["grade"] == "LOSS")
    net_usd = sum(o["usd_impact"] for o in recent)
    avg_edge = sum(o["edge_pct"] for o in recent) / len(recent)

    loss_streak = 0
    for o in reversed(recent):
        if o["grade"] == "LOSS":
            loss_streak += 1
        else:
            break

    weak_threshold = max(win_n - 1, streak_cap) if streak_cap > 0 else max(win_n - 1, 1)
    weak_window = bool(len(recent) >= win_n and losses >= weak_threshold and net_usd < 0.0)
    tripped_streak = bool(streak_cap > 0 and loss_streak >= streak_cap)
    latest_loss_ts = max((o["ts"] for o in recent if o["grade"] == "LOSS"), default=0.0)

    buy_shadow_active = False
    cooldown_remaining_h = 0.0
    reason = ""
    if (tripped_streak or weak_window) and cd_hours > 0.0 and latest_loss_ts > 0.0:
        cd_until = latest_loss_ts + cd_hours * 3600.0
        if cd_until > eff_now:
            buy_shadow_active = True
            cooldown_remaining_h = round((cd_until - eff_now) / 3600.0, 2)
            trig = f"streak={loss_streak}L" if tripped_streak else f"weak_window={losses}/{len(recent)}L"
            net_lbl = format_signed_usd(net_usd, decimals=0)
            reason = (
                f"ai_scorecard_buy_shadow_cooldown({trig}, net={net_lbl}, "
                f"remaining={cooldown_remaining_h:.1f}h)"
            )

    if buy_shadow_active:
        status = "BUY_SHADOW_COOLDOWN"
    elif streak_cap > 1 and loss_streak >= streak_cap - 1:
        status = "CAUTION"
    else:
        status = "HEALTHY"

    return {
        "count": len(recent),
        "total_outcomes": len(outcomes),
        "window_trades": win_n,
        "wins": wins,
        "scratches": scratches,
        "losses": losses,
        "net_usd": round(net_usd, 2),
        "avg_edge_pct": round(avg_edge, 2),
        "loss_streak": loss_streak,
        "weak_window": weak_window,
        "latest_loss_ts": round(latest_loss_ts, 3),
        "buy_shadow_active": buy_shadow_active,
        "cooldown_remaining_h": cooldown_remaining_h,
        "unmatched_sells": unmatched_sells,
        "status": status,
        "reason": reason,
    }


def format_ai_decision_scorecard_line(scorecard: Any) -> str:
    """Format a compact single-line summary of the AI Decision Scorecard for Section 3C."""
    if not isinstance(scorecard, Mapping):
        return ""
    cnt = safe_nonneg_int(scorecard.get("count"), default=0)
    if cnt <= 0:
        return ""
    tot = safe_nonneg_int(scorecard.get("total_outcomes"), default=0)
    w = safe_nonneg_int(scorecard.get("wins"), default=0)
    s = safe_nonneg_int(scorecard.get("scratches"), default=0)
    lo = safe_nonneg_int(scorecard.get("losses"), default=0)
    net_u = safe_float(scorecard.get("net_usd"), default=0.0) or 0.0
    avg_e = safe_float(scorecard.get("avg_edge_pct"), default=0.0) or 0.0
    streak = safe_nonneg_int(scorecard.get("loss_streak"), default=0)
    unm_sells = safe_nonneg_int(scorecard.get("unmatched_sells"), default=0)
    status = str(scorecard.get("status") or "HEALTHY").strip().upper()
    rem_h = safe_nonneg_float(scorecard.get("cooldown_remaining_h"), default=0.0)
    streak_sfx = f", streak={streak}L" if streak >= 2 else ""
    unm_sfx = f", excl_unmatched_sells={unm_sells}" if unm_sells > 0 else ""
    if status == "BUY_SHADOW_COOLDOWN" and rem_h > 0.0:
        tag_sfx = f" [BUY_SHADOW_COOLDOWN: {rem_h:.1f}h left]"
    else:
        tag_sfx = ""
    net_lbl = format_signed_usd(net_u, decimals=0)
    win_lbl = f"last {cnt}/{tot}" if tot > cnt else f"n={cnt}"
    return (
        f"AI Decision Scorecard (48h, {win_lbl}): "
        f"{w}W/{s}BE/{lo}L, avg={fmt_signed(avg_e, 2)}%, net={net_lbl}{streak_sfx}{unm_sfx}{tag_sfx}"
    )


_LIMIT_PASSIVE_OFFSET_BUCKETS: tuple[tuple[str, str, Optional[float], Optional[float]], ...] = (
    ("le_40bps", "<=40bp", None, 40.0),
    ("40_100bps", "40-100bp", 40.0, 100.0),
    ("gt_100bps", ">100bp", 100.0, None),
)


def extract_limit_passive_offset_bps(
    intent: Mapping[str, Any],
    *,
    side: str = "",
    order_type: str = "",
) -> Optional[float]:
    """Return signed passive LIMIT distance from arrival ``reference_price`` in bps (>0 passive, <0 aggressive)."""
    if not isinstance(intent, Mapping):
        return None
    ot = clean_upper_scalar(order_type) or extract_intent_order_type(intent)
    if ot != "LIMIT":
        return None
    side_u = normalize_side(side) or extract_intent_side(intent)
    if side_u not in ("BUY", "SELL"):
        return None
    lim_px = first_pos_float(intent.get("limit_price"), intent.get("requested_price"))
    ref_px = first_pos_float(intent.get("reference_price"))
    if lim_px is None or ref_px is None:
        return None
    raw_bps = ((ref_px - lim_px) / ref_px) * 10000.0 if side_u == "BUY" else ((lim_px - ref_px) / ref_px) * 10000.0
    return round(raw_bps, 2)


def summarize_limit_passive_offset_fill_rates(
    filled_offsets_bps: Sequence[float],
    unfilled_offsets_bps: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """Partition filled vs. unfilled LIMIT passive offsets (bps from arrival spot) into empirical fill-rate bands."""
    f_vals = [v for raw in filled_offsets_bps if (v := safe_float(raw, default=None)) is not None]
    u_vals = [v for raw in unfilled_offsets_bps if (v := safe_float(raw, default=None)) is not None]
    out: dict[str, dict[str, Any]] = {}
    for key, label, lo_excl, hi_incl in _LIMIT_PASSIVE_OFFSET_BUCKETS:
        f_n = sum(
            1 for v in f_vals
            if (lo_excl is None or v > lo_excl) and (hi_incl is None or v <= hi_incl)
        )
        u_n = sum(
            1 for v in u_vals
            if (lo_excl is None or v > lo_excl) and (hi_incl is None or v <= hi_incl)
        )
        tot = f_n + u_n
        out[key] = {
            "label": label,
            "filled": f_n,
            "unfilled": u_n,
            "total": tot,
            "fill_rate_pct": round((f_n / tot) * 100.0, 1) if tot > 0 else None,
        }
    return out


def extract_fill_execution_slippage(
    intent: Mapping[str, Any],
    *,
    side: str,
    exec_px: float,
    order_type: str,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute ``(limit_slip_bps, arrival_sf_bps, market_slip_bps)`` for one filled intent."""
    side_u = normalize_side(side)
    ep = safe_pos_float(exec_px, default=None)
    if side_u not in ("BUY", "SELL") or ep is None or not isinstance(intent, Mapping):
        return None, None, None
    ot = clean_upper_scalar(order_type) or "LIMIT"
    lim_px = first_pos_float(intent.get("limit_price"), intent.get("requested_price") if ot == "LIMIT" else None)
    ref_px = first_pos_float(intent.get("reference_price"))
    limit_slip_bps: Optional[float] = None
    arrival_sf_bps: Optional[float] = None
    market_slip_bps: Optional[float] = None
    if ot == "LIMIT" and lim_px is not None:
        limit_slip_bps = _compute_signed_exec_bps(side_u, ep, lim_px)
        if ref_px is not None:
            arrival_sf_bps = _compute_signed_exec_bps(side_u, ep, ref_px)
    elif ot != "LIMIT" and ref_px is not None:
        market_slip_bps = _compute_signed_exec_bps(side_u, ep, ref_px)
    return limit_slip_bps, arrival_sf_bps, market_slip_bps


def _lookup_price_at_ts(
    price_bars: Optional[Sequence[Any]],
    target_ts: float,
    *,
    max_gap_sec: float = 1800.0,
) -> Optional[float]:
    """Find the closest bar price near ``target_ts`` (preferring first bar >= target_ts within ``max_gap_sec``)."""
    if not price_bars or target_ts <= 0.0:
        return None
    pts: list[tuple[float, float]] = []
    for bar in price_bars:
        if isinstance(bar, (list, tuple)) and len(bar) >= 2:
            ts_s = normalize_epoch_sec(bar[0], default=None)
            px_v = safe_pos_float(bar[1], default=None)
        elif isinstance(bar, Mapping):
            ts_s = normalize_epoch_sec(bar.get("ts") if bar.get("ts") is not None else bar.get("time"), default=None)
            px_v = first_pos_float(bar.get("close"), bar.get("price"), bar.get("c"))
        else:
            continue
        if ts_s is not None and ts_s > 0.0 and px_v is not None:
            pts.append((ts_s, px_v))
    if not pts:
        return None
    pts.sort(key=lambda x: x[0])
    ts_list = [p[0] for p in pts]
    idx = bisect_left(ts_list, target_ts)
    if idx < len(pts) and (pts[idx][0] - target_ts) <= max_gap_sec:
        return pts[idx][1]
    if idx > 0 and (target_ts - pts[idx - 1][0]) <= max_gap_sec:
        return pts[idx - 1][1]
    return None


def summarize_execution_quality_bucket(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate LIMIT/MARKET fill counts, slippage/arrival shortfall, and post-fill markout bps for a bucket."""
    valid_rows = [r for r in rows if isinstance(r, Mapping)]
    lim_slips = [
        v for r in valid_rows
        if (v := safe_float(r.get("limit_slip_bps"), default=None)) is not None
    ]
    arr_sfs = [
        v for r in valid_rows
        if (v := safe_float(r.get("arrival_sf_bps"), default=None)) is not None
    ]
    mkt_slips = [
        v for r in valid_rows
        if (v := safe_float(r.get("market_slip_bps"), default=None)) is not None
    ]
    mk_15m = [
        v for r in valid_rows
        if (v := safe_float(r.get("markout_15m_bps"), default=None)) is not None
    ]
    mk_1h = [
        v for r in valid_rows
        if (v := safe_float(r.get("markout_1h_bps"), default=None)) is not None
    ]
    lim_filled = sum(1 for r in valid_rows if (clean_upper_scalar(r.get("order_type")) or "") == "LIMIT")
    return {
        "limit_filled": lim_filled,
        "market_filled": len(valid_rows) - lim_filled,
        "avg_limit_slippage_bps": round(sum(lim_slips) / len(lim_slips), 2) if lim_slips else None,
        "avg_arrival_shortfall_bps": round(sum(arr_sfs) / len(arr_sfs), 2) if arr_sfs else None,
        "avg_market_slippage_bps": round(sum(mkt_slips) / len(mkt_slips), 2) if mkt_slips else None,
        "avg_markout_15m_bps": round(sum(mk_15m) / len(mk_15m), 2) if mk_15m else None,
        "avg_markout_1h_bps": round(sum(mk_1h) / len(mk_1h), 2) if mk_1h else None,
    }


def summarize_execution_quality_by_venue_and_order_type(
    filled_rows: Sequence[Mapping[str, Any]],
    *,
    unfilled_counts: Optional[Mapping[tuple[str, str], int]] = None,
    unfilled_limit_offsets_by_venue: Optional[Mapping[str, Sequence[float]]] = None,
    unfilled_missed_1h_by_venue: Optional[Mapping[str, Sequence[float]]] = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Group filled and unfilled execution TCA metrics by ``venue`` and by ``venue:order_type``."""
    valid_rows = [r for r in filled_rows if isinstance(r, Mapping)]
    unf_map: dict[tuple[str, str], int] = {}
    if isinstance(unfilled_counts, Mapping):
        for k, v in unfilled_counts.items():
            if isinstance(k, tuple) and len(k) == 2:
                ven_u = normalize_venue_name(clean_scalar_str(k[0]) or "") or "unknown"
                ot_u = clean_upper_scalar(k[1]) or "LIMIT"
                cnt_u = safe_nonneg_int(v, default=0)
                if cnt_u > 0:
                    unf_map[(ven_u, ot_u)] = unf_map.get((ven_u, ot_u), 0) + cnt_u
    unf_off_map: dict[str, list[float]] = {}
    if isinstance(unfilled_limit_offsets_by_venue, Mapping):
        for raw_ven, raw_offs in unfilled_limit_offsets_by_venue.items():
            ven_u = normalize_venue_name(clean_scalar_str(raw_ven) or "") or "unknown"
            if isinstance(raw_offs, Sequence) and not isinstance(raw_offs, (str, bytes)):
                vals = [v for x in raw_offs if (v := safe_float(x, default=None)) is not None]
                if vals:
                    unf_off_map.setdefault(ven_u, []).extend(vals)
    unf_miss_map: dict[str, list[float]] = {}
    if isinstance(unfilled_missed_1h_by_venue, Mapping):
        for raw_ven, raw_ms in unfilled_missed_1h_by_venue.items():
            ven_u = normalize_venue_name(clean_scalar_str(raw_ven) or "") or "unknown"
            if isinstance(raw_ms, Sequence) and not isinstance(raw_ms, (str, bytes)):
                vals = [v for x in raw_ms if (v := safe_float(x, default=None)) is not None]
                if vals:
                    unf_miss_map.setdefault(ven_u, []).extend(vals)

    by_venue_rows: dict[str, list[Mapping[str, Any]]] = {}
    by_vot_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in valid_rows:
        ven = normalize_venue_name(clean_scalar_str(row.get("venue")) or "") or "unknown"
        ot = "LIMIT" if (clean_upper_scalar(row.get("order_type")) or "LIMIT") == "LIMIT" else "MARKET"
        by_venue_rows.setdefault(ven, []).append(row)
        by_vot_rows.setdefault((ven, ot), []).append(row)

    all_venues = sorted(set(by_venue_rows.keys()) | {v for v, _ in unf_map})
    by_venue: dict[str, dict[str, Any]] = {}
    for ven in all_venues:
        v_rows = by_venue_rows.get(ven, [])
        bucket = summarize_execution_quality_bucket(v_rows)
        lim_unf = unf_map.get((ven, "LIMIT"), 0)
        lim_tot = bucket["limit_filled"] + lim_unf
        notional_usd = sum(safe_nonneg_float(r.get("usd"), default=0.0) for r in v_rows)
        leg_fees = [
            f_v for r in v_rows
            if (f_v := safe_nonneg_float(r.get("leg_fee_bps"), default=None)) is not None
        ]
        f_offs = [
            off_v for r in v_rows
            if (clean_upper_scalar(r.get("order_type")) or "") == "LIMIT"
            and (off_v := safe_float(r.get("limit_passive_offset_bps"), default=None)) is not None
        ]
        u_offs = unf_off_map.get(ven, [])
        u_miss = unf_miss_map.get(ven, [])
        by_venue[ven] = {
            **bucket,
            "limit_unfilled": lim_unf,
            "limit_fill_rate_pct": round((bucket["limit_filled"] / lim_tot) * 100.0, 1) if lim_tot > 0 else None,
            "notional_usd": round(notional_usd, 2),
            "avg_leg_fee_bps": round(sum(leg_fees) / len(leg_fees), 2) if leg_fees else None,
            "med_filled_offset_bps": round(median(f_offs), 1) if f_offs else None,
            "med_unfilled_offset_bps": round(median(u_offs), 1) if u_offs else None,
            "avg_unfilled_missed_1h_bps": round(sum(u_miss) / len(u_miss), 2) if u_miss else None,
        }

    all_vot = sorted(set(by_vot_rows.keys()) | set(unf_map.keys()))
    by_vot: dict[str, dict[str, Any]] = {}
    for ven, ot in all_vot:
        rows_k = by_vot_rows.get((ven, ot), [])
        bucket = summarize_execution_quality_bucket(rows_k)
        n_filled = len(rows_k)
        n_unf = unf_map.get((ven, ot), 0)
        n_sub = n_filled + n_unf
        notional_usd = sum(safe_nonneg_float(r.get("usd"), default=0.0) for r in rows_k)
        leg_fees = [
            f_v for r in rows_k
            if (f_v := safe_nonneg_float(r.get("leg_fee_bps"), default=None)) is not None
        ]
        avg_slip = bucket["avg_limit_slippage_bps"] if ot == "LIMIT" else bucket["avg_market_slippage_bps"]
        avg_arr = bucket["avg_arrival_shortfall_bps"] if ot == "LIMIT" else None
        ven_bkt = by_venue.get(ven, {})
        by_vot[f"{ven}:{ot}"] = {
            "venue": ven,
            "order_type": ot,
            "filled": n_filled,
            "unfilled": n_unf,
            "fill_rate_pct": round((n_filled / n_sub) * 100.0, 1) if n_sub > 0 else None,
            "notional_usd": round(notional_usd, 2),
            "avg_slippage_bps": avg_slip,
            "avg_arrival_shortfall_bps": avg_arr,
            "avg_markout_15m_bps": bucket["avg_markout_15m_bps"],
            "avg_markout_1h_bps": bucket["avg_markout_1h_bps"],
            "avg_unfilled_missed_1h_bps": ven_bkt.get("avg_unfilled_missed_1h_bps") if ot == "LIMIT" else None,
            "avg_leg_fee_bps": round(sum(leg_fees) / len(leg_fees), 2) if leg_fees else None,
            "med_filled_offset_bps": ven_bkt.get("med_filled_offset_bps") if ot == "LIMIT" else None,
            "med_unfilled_offset_bps": ven_bkt.get("med_unfilled_offset_bps") if ot == "LIMIT" else None,
        }
    return by_venue, by_vot


def _is_actionable_filled_trade_plan(
    venue: str,
    symbol: str,
    side: str,
    inv_px: Optional[float],
    tgt_px: Optional[float],
) -> bool:
    """Return True when a filled intent carries a directional plan (spot-only SELL exits into cash are excluded)."""
    if inv_px is None and tgt_px is None:
        return False
    if side == "SELL":
        return False
    return True


def evaluate_filled_trade_plans(
    filled_rows: Sequence[Mapping[str, Any]],
    live_prices: Optional[Mapping[str, Any]] = None,
    *,
    price_bars_by_symbol: Optional[Mapping[str, Sequence[Any]]] = None,
    newly_resolved_out: Optional[dict[str, str]] = None,
    row_outcomes_out: Optional[list[dict[str, Any]]] = None,
    now_ts: Optional[float] = None,
    invalidation_close_min: Any = 0.0,
) -> tuple[dict[str, int], dict[str, dict[str, int]], int]:
    """Evaluate every filled intent with a trade plan against frozen status, chronological bars, subsequent fills, and live spot.

    ``invalidation_close_min`` is the bar whose close invalidates a plan on the price path (0 = a touch does).
    """
    prices_map = live_prices if isinstance(live_prices, Mapping) else {}
    eff_now = resolve_now_ts(now_ts)
    empty_side = lambda: {"TARGET_HIT": 0, "INVALIDATED": 0, "CLOSED_EARLY": 0, "ACTIVE": 0}
    status_counts = empty_side()
    by_side = {"BUY": empty_side(), "SELL": empty_side()}
    ordered = sorted(filled_rows, key=lambda r: safe_float(r.get("ts"), default=0.0) or 0.0)
    by_inst: dict[Any, list[Mapping[str, Any]]] = {}
    for row in ordered:
        by_inst.setdefault(row.get("inst_key"), []).append(row)
    planned_n = 0
    for inst_rows in by_inst.values():
        for idx, row in enumerate(inst_rows):
            if not row.get("has_plan"):
                continue
            side_k = normalize_side(row.get("side"))
            if side_k not in ("BUY", "SELL"):
                continue
            planned_n += 1
            entry_ts = safe_float(row.get("ts"), default=0.0) or 0.0
            hor_h = safe_pos_float(row.get("horizon_h"), default=None)
            sym_bars = resolve_symbol_price_bars(
                price_bars_by_symbol, row.get("venue"), row.get("symbol")
            )
            spot_px_cached: Optional[float] = None
            resolved_ts: Optional[float] = None
            if frozen_st := extract_frozen_trade_plan_status(row):
                final_st = frozen_st
            else:
                prev_ts = entry_ts
                final_st = None
                had_bars_in_closed_span = False
                row_sym = str(row.get("symbol") or "")
                row_ven = str(row.get("venue") or "")
                for nxt in inst_rows[idx + 1:]:
                    nxt_ts = safe_float(nxt.get("ts"), default=0.0) or 0.0
                    is_opp = normalize_side(nxt.get("side")) != side_k
                    span_has_bars = False
                    if sym_bars and is_opp and nxt_ts > prev_ts:
                        for _b in sym_bars:
                            _bt = (
                                normalize_epoch_sec(_b[0], default=0.0, allow_iso=True)
                                if isinstance(_b, (list, tuple)) and _b
                                else (
                                    normalize_epoch_sec(
                                        _b.get("ts") or _b.get("timestamp") or _b.get("t"),
                                        default=0.0,
                                        allow_iso=True,
                                    )
                                    if isinstance(_b, Mapping)
                                    else 0.0
                                )
                            ) or 0.0
                            if prev_ts < _bt <= nxt_ts:
                                span_has_bars = True
                                break
                        if span_has_bars:
                            had_bars_in_closed_span = True
                        path_st = evaluate_trade_plan_path_status(
                            side_k,
                            None,
                            row.get("invalidation_px"),
                            row.get("target_px"),
                            start_ts=prev_ts,
                            end_ts=nxt_ts,
                            price_bars=sym_bars,
                            check_spot=False,
                            invalidation_close_min=invalidation_close_min,
                            symbol=row_sym,
                            venue=row_ven,
                        )
                        if path_st in ("TARGET_HIT", "INVALIDATED"):
                            final_st = path_st
                            resolved_ts = nxt_ts
                            break
                    # When an opposite-side exit closed the trade outside the available OHLC bar history (e.g. >24h old),
                    # evaluate the exit price directly (invalidation_close_min=0.0) so stop-outs aren't mislabeled CLOSED_EARLY.
                    nxt_close_min = 0.0 if (is_opp and not span_has_bars) else invalidation_close_min
                    st_nxt = evaluate_trade_plan_status(
                        side_k,
                        nxt.get("px"),
                        row.get("invalidation_px"),
                        row.get("target_px"),
                        invalidation_close_min=nxt_close_min,
                    )
                    if st_nxt in ("TARGET_HIT", "INVALIDATED"):
                        final_st = st_nxt
                        resolved_ts = nxt_ts if nxt_ts > 0.0 else prev_ts
                        break
                    if is_opp:
                        final_st = "CLOSED_EARLY"
                        resolved_ts = nxt_ts if nxt_ts > 0.0 else prev_ts
                        break
                if final_st is None:
                    spot_px_cached = _resolve_live_price_for_symbol(
                        prices_map, row_ven, row_sym
                    )
                    st = evaluate_trade_plan_path_status(
                        side_k,
                        spot_px_cached,
                        row.get("invalidation_px"),
                        row.get("target_px"),
                        start_ts=prev_ts,
                        end_ts=eff_now + 60.0,
                        price_bars=sym_bars,
                        check_spot=(spot_px_cached is not None and spot_px_cached > 0.0),
                        invalidation_close_min=invalidation_close_min,
                        symbol=row_sym,
                        venue=row_ven,
                    )
                    final_st = st if st in ("TARGET_HIT", "INVALIDATED", "ACTIVE") else "ACTIVE"
                    if final_st in ("TARGET_HIT", "INVALIDATED"):
                        resolved_ts = eff_now
                if (
                    newly_resolved_out is not None
                    and final_st in TERMINAL_TRADE_PLAN_STATUSES
                    and (final_st != "CLOSED_EARLY" or had_bars_in_closed_span)
                    and (row_iid := clean_scalar_str(row.get("intent_id")))
                ):
                    newly_resolved_out[row_iid] = final_st
            status_counts[final_st] = status_counts.get(final_st, 0) + 1
            by_side[side_k][final_st] = by_side[side_k].get(final_st, 0) + 1
            if row_outcomes_out is not None:
                within_hor_st: Optional[str] = None
                if hor_h is not None and entry_ts > 0.0:
                    hor_end_ts = entry_ts + hor_h * 3600.0
                    if sym_bars:
                        in_win = eff_now <= hor_end_ts
                        sp = spot_px_cached if spot_px_cached is not None else (
                            _resolve_live_price_for_symbol(
                                prices_map, str(row.get("venue") or ""), str(row.get("symbol") or "")
                            ) if in_win else None
                        )
                        h_st = evaluate_trade_plan_path_status(
                            side_k,
                            sp if in_win else None,
                            row.get("invalidation_px"),
                            row.get("target_px"),
                            start_ts=entry_ts,
                            end_ts=hor_end_ts,
                            price_bars=sym_bars,
                            check_spot=(in_win and sp is not None and sp > 0.0),
                            invalidation_close_min=invalidation_close_min,
                            symbol=str(row.get("symbol") or ""),
                            venue=str(row.get("venue") or ""),
                        )
                        within_hor_st = h_st if h_st in ("TARGET_HIT", "INVALIDATED") else ("EXPIRED" if eff_now > hor_end_ts else "ACTIVE")
                    elif final_st in ("TARGET_HIT", "INVALIDATED") and (resolved_ts is None or resolved_ts <= hor_end_ts):
                        within_hor_st = final_st
                    else:
                        within_hor_st = "EXPIRED" if eff_now > hor_end_ts else final_st
                row_outcomes_out.append({
                    "confidence": row.get("confidence"),
                    "horizon_h": hor_h,
                    "status": final_st,
                    "within_horizon_status": within_hor_st,
                })
    return status_counts, by_side, planned_n


def evaluate_ai_calibration_feedback(
    intents: list[dict[str, Any]],
    *,
    now_ts: float,
    live_prices: Optional[Mapping[str, Any]] = None,
    price_bars_by_symbol: Optional[Mapping[str, Sequence[Any]]] = None,
    lookback_days: float = 7.0,
    scope: str = "all",
    newly_resolved_out: Optional[dict[str, str]] = None,
    fee_resolver: Optional[Callable[[str, str, str], Optional[float]]] = None,
    invalidation_close_min: Any = 0.0,
) -> dict[str, Any]:
    """Compute 0ms closed-loop BUY/SELL trade-plan calibration and per-venue execution TCA for Section 3C."""
    eff_now = resolve_now_ts(now_ts)
    lb_days = safe_pos_float(lookback_days, default=7.0) or 7.0
    cutoff = eff_now - (lb_days * 86400.0)
    eff_scope = (clean_scalar_str(scope) or "all").lower()
    prices_map = live_prices if isinstance(live_prices, Mapping) else {}
    items = intents if isinstance(intents, list) else []

    empty_side = lambda: {"TARGET_HIT": 0, "INVALIDATED": 0, "CLOSED_EARLY": 0, "ACTIVE": 0}
    status_counts = empty_side()
    by_side = {"BUY": empty_side(), "SELL": empty_side()}
    if not items:
        return {
            "lookback_days": lb_days,
            "filled_total": 0,
            "planned_filled": 0,
            "status_counts": status_counts,
            "by_side": by_side,
            "resolved_hit_rate_pct": None,
            "venue_tca": {},
            "venue_order_type_tca": {},
            "limit_offset_fill_rates": {},
        }

    canceled_oids = _collect_canceled_order_ids(items)
    filled_rows: list[dict[str, Any]] = []
    unfilled_counts: dict[tuple[str, str], int] = {}
    unfilled_limit_offsets_by_venue: dict[str, list[float]] = {}
    unfilled_missed_1h_by_venue: dict[str, list[float]] = {}
    all_unfilled_lim_offs: list[float] = []

    for it in items:
        if not isinstance(it, dict):
            continue
        if (clean_upper_scalar(it.get("status")) or "") != "EXECUTED":
            continue
        sym = clean_scalar_str(it.get("symbol")) or ""
        ven = normalize_venue_name(clean_scalar_str(it.get("venue")) or "")
        if not sym:
            continue
        if eff_scope != "all" and not matches_asset_scope(sym, ven, eff_scope):
            continue
        _, base_ts = extract_intent_timestamp_s(it)
        exec_ts = _extract_intent_exec_ts(it, max_ts=eff_now + 60.0)
        ref_ts = exec_ts if exec_ts > 0.0 else base_ts
        if ref_ts <= 0.0 or ref_ts < cutoff or ref_ts > eff_now + 60.0:
            continue
        ot = extract_intent_order_type(it)
        if not _is_filled_ai_intent(it, canceled_oids):
            if _is_terminal_or_stale_unfilled_intent(it, canceled_oids, now_ts=eff_now, ref_ts=ref_ts):
                unf_ven = ven or "unknown"
                unf_ot = "LIMIT" if ot == "LIMIT" else "MARKET"
                k_unf = (unf_ven, unf_ot)
                unfilled_counts[k_unf] = unfilled_counts.get(k_unf, 0) + 1
                if unf_ot == "LIMIT":
                    unf_off = extract_limit_passive_offset_bps(it, order_type="LIMIT")
                    if unf_off is not None:
                        unfilled_limit_offsets_by_venue.setdefault(unf_ven, []).append(unf_off)
                        all_unfilled_lim_offs.append(unf_off)
                    unf_side = extract_intent_side(it)
                    unf_ref_px = first_pos_float(it.get("reference_price"), it.get("limit_price"))
                    if unf_side in ("BUY", "SELL") and unf_ref_px is not None and eff_now >= ref_ts + 3600.0:
                        unf_bars = resolve_symbol_price_bars(price_bars_by_symbol, ven, sym)
                        if (px_1h_u := _lookup_price_at_ts(unf_bars, ref_ts + 3600.0, max_gap_sec=1800.0)) is not None:
                            missed_1h_bps = round(compute_signed_price_edge_pct(unf_side, unf_ref_px, px_1h_u) * 100.0, 2)
                            unfilled_missed_1h_by_venue.setdefault(unf_ven, []).append(missed_1h_bps)
            continue
        side = extract_intent_side(it)
        if side not in ("BUY", "SELL"):
            continue
        px = _extract_intent_exec_price(it)
        if px <= 0.0:
            continue
        f_row = build_normalized_filled_ai_intent_row(
            it,
            venue=ven,
            symbol=sym,
            side=side,
            ts_s=ref_ts,
            px=px,
            fee_resolver=fee_resolver,
            include_slippage=True,
        )
        if price_bars_by_symbol:
            f_bars = resolve_symbol_price_bars(price_bars_by_symbol, ven, sym)
            if f_bars:
                if eff_now >= ref_ts + 900.0 and (px_15m := _lookup_price_at_ts(f_bars, ref_ts + 900.0, max_gap_sec=600.0)) is not None:
                    f_row["markout_15m_bps"] = round(compute_signed_price_edge_pct(side, px, px_15m) * 100.0, 2)
                if eff_now >= ref_ts + 3600.0 and (px_1h := _lookup_price_at_ts(f_bars, ref_ts + 3600.0, max_gap_sec=1800.0)) is not None:
                    f_row["markout_1h_bps"] = round(compute_signed_price_edge_pct(side, px, px_1h) * 100.0, 2)
        filled_rows.append(f_row)

    status_counts, by_side, planned_filled = evaluate_filled_trade_plans(
        filled_rows,
        prices_map,
        price_bars_by_symbol=price_bars_by_symbol,
        newly_resolved_out=newly_resolved_out,
        now_ts=eff_now,
        invalidation_close_min=invalidation_close_min,
    )
    resolved_n = status_counts["TARGET_HIT"] + status_counts["INVALIDATED"]
    hit_rate = round((status_counts["TARGET_HIT"] / resolved_n) * 100.0, 1) if resolved_n > 0 else None
    by_venue, by_vot = summarize_execution_quality_by_venue_and_order_type(
        filled_rows,
        unfilled_counts=unfilled_counts,
        unfilled_limit_offsets_by_venue=unfilled_limit_offsets_by_venue,
        unfilled_missed_1h_by_venue=unfilled_missed_1h_by_venue,
    )
    all_filled_lim_offs = [
        off_v for r in filled_rows
        if (clean_upper_scalar(r.get("order_type")) or "") == "LIMIT"
        and (off_v := safe_float(r.get("limit_passive_offset_bps"), default=None)) is not None
    ]
    lim_offset_fill_rates = summarize_limit_passive_offset_fill_rates(all_filled_lim_offs, all_unfilled_lim_offs)
    return {
        "lookback_days": lb_days,
        "filled_total": len(filled_rows),
        "planned_filled": planned_filled,
        "status_counts": status_counts,
        "by_side": by_side,
        "resolved_hit_rate_pct": hit_rate,
        "venue_tca": by_venue,
        "venue_order_type_tca": by_vot,
        "limit_offset_fill_rates": lim_offset_fill_rates,
    }


def format_ai_calibration_feedback_line(calibration: Any) -> str:
    """Format a compact single-line objective summary of trade-plan calibration and venue TCA for Section 3C."""
    if not isinstance(calibration, Mapping):
        return ""
    lb_days = safe_pos_float(calibration.get("lookback_days"), default=7.0) or 7.0
    planned_n = safe_nonneg_int(calibration.get("planned_filled"), default=0)
    by_side = calibration.get("by_side") if isinstance(calibration.get("by_side"), Mapping) else {}
    venue_tca = calibration.get("venue_tca") if isinstance(calibration.get("venue_tca"), Mapping) else {}
    segments: list[str] = []

    if planned_n > 0:
        side_parts: list[str] = []
        res_by_side: dict[str, int] = {}
        for sk in ("BUY", "SELL"):
            sc = by_side.get(sk)
            if not isinstance(sc, Mapping):
                continue
            t_n = safe_nonneg_int(sc.get("TARGET_HIT"), default=0)
            i_n = safe_nonneg_int(sc.get("INVALIDATED"), default=0)
            e_n = safe_nonneg_int(sc.get("CLOSED_EARLY"), default=0)
            a_n = safe_nonneg_int(sc.get("ACTIVE"), default=0)
            res_by_side[sk] = t_n + i_n
            if (t_n + i_n + e_n + a_n) > 0:
                side_parts.append(f"{sk}:{t_n}hit/{i_n}inv/{e_n}early/{a_n}open")
        hit_r = safe_float(calibration.get("resolved_hit_rate_pct"), default=None)
        if hit_r is not None:
            b_res, s_res = res_by_side.get("BUY", 0), res_by_side.get("SELL", 0)
            only_sfx = (
                "[SELL_only]"
                if (s_res > 0 and b_res == 0 and len(side_parts) > 1)
                else ("[BUY_only]" if (b_res > 0 and s_res == 0 and len(side_parts) > 1) else "")
            )
            side_parts.append(f"hit={hit_r:.0f}%{only_sfx}")
        inner = f" ({', '.join(side_parts)})" if side_parts else ""
        segments.append(f"plans={planned_n}{inner}")

    venue_parts: list[str] = []
    for ven, vt in sorted(venue_tca.items()):
        if not isinstance(vt, Mapping):
            continue
        lim_f = safe_nonneg_int(vt.get("limit_filled"), default=0)
        lim_u = safe_nonneg_int(vt.get("limit_unfilled"), default=0)
        mkt_f = safe_nonneg_int(vt.get("market_filled"), default=0)
        if (lim_f + lim_u + mkt_f) <= 0:
            continue
        v_bits: list[str] = []
        if (lim_f + lim_u) > 0:
            fr = safe_float(vt.get("limit_fill_rate_pct"), default=None)
            lim_hdr = f"LIM {lim_f}/{lim_f + lim_u}[{fr:.0f}%]" if (lim_u > 0 and fr is not None) else f"LIM {lim_f}"
            lim_s = safe_float(vt.get("avg_limit_slippage_bps"), default=None)
            arr_s = safe_float(vt.get("avg_arrival_shortfall_bps"), default=None)
            if lim_s is not None:
                lim_hdr += f" slip_bps={fmt_signed(lim_s, 1)}"
            if arr_s is not None:
                lim_hdr += f" arr_bps={fmt_signed(arr_s, 1)}"
            mk15 = safe_float(vt.get("avg_markout_15m_bps"), default=None)
            mk1h = safe_float(vt.get("avg_markout_1h_bps"), default=None)
            if mk15 is not None:
                lim_hdr += f" mk15m={fmt_signed(mk15, 1)}bp"
            if mk1h is not None:
                lim_hdr += f" mk1h={fmt_signed(mk1h, 1)}bp"
            unf_miss = safe_float(vt.get("avg_unfilled_missed_1h_bps"), default=None)
            if lim_u >= 1 and unf_miss is not None:
                lim_hdr += f" unf_miss1h={fmt_signed(unf_miss, 1)}bp"
            unf_off = safe_float(vt.get("med_unfilled_offset_bps"), default=None)
            if lim_u >= 3 and unf_off is not None:
                lim_hdr += f" unfilled_off_bps={fmt_signed(unf_off, 0)}"
            v_bits.append(lim_hdr)
        if mkt_f > 0:
            mkt_s = safe_float(vt.get("avg_market_slippage_bps"), default=None)
            mkt_hdr = f"MKT {mkt_f}" + (f" slip_bps={fmt_signed(mkt_s, 1)}" if mkt_s is not None else "")
            v_bits.append(mkt_hdr)
        if v_bits:
            venue_parts.append(f"{ven}: {' | '.join(v_bits)}")
    if venue_parts:
        segments.append(f"venue_tca({', '.join(venue_parts)})")

    lim_off_map = calibration.get("limit_offset_fill_rates")
    if isinstance(lim_off_map, Mapping):
        off_tot = 0
        off_unf = 0
        off_parts: list[str] = []
        for b_key, default_lbl, _, _ in _LIMIT_PASSIVE_OFFSET_BUCKETS:
            bkt = lim_off_map.get(b_key)
            if not isinstance(bkt, Mapping):
                continue
            b_f = safe_nonneg_int(bkt.get("filled"), default=0)
            b_u = safe_nonneg_int(bkt.get("unfilled"), default=0)
            b_t = b_f + b_u
            if b_t <= 0:
                continue
            off_tot += b_t
            off_unf += b_u
            b_fr = safe_float(bkt.get("fill_rate_pct"), default=None)
            if b_fr is None:
                b_fr = (b_f / b_t) * 100.0
            lbl = clean_scalar_str(bkt.get("label")) or default_lbl
            off_parts.append(f"{lbl}:{b_fr:.0f}%[{b_f}/{b_t}]")
        if off_parts and off_tot >= 5 and off_unf >= 1:
            segments.append(f"fill_by_offset({', '.join(off_parts)})")

    if not segments:
        return ""
    return f"AI Execution & Plan Calibration ({lb_days:g}d): {'; '.join(segments)}"


__all__ = [
    "DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE",
    "DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT",
    "DEFAULT_LIFO_MAX_PAIR_HOLD_SEC",
    "DEFAULT_LIFO_MAX_SELL_RELOAD_HOLD_SEC",
    "build_intent_live_price_map",
    "build_normalized_filled_ai_intent_row",
    "build_persisted_round_trip_fee_resolver",
    "compute_signed_price_edge_pct",
    "evaluate_ai_annual_low_sell_guard",
    "evaluate_ai_calibration_feedback",
    "evaluate_ai_decision_scorecard",
    "evaluate_ai_ping_pong_guard",
    "evaluate_ai_target_ev_guard",
    "evaluate_ai_tokenized_equity_sell_guard",
    "evaluate_filled_trade_plans",
    "evaluate_manual_buy_alert",
    "evaluate_manual_buy_peak_alert",
    "extract_fill_execution_slippage",
    "extract_limit_passive_offset_bps",
    "extract_live_prices_from_cache_payload",
    "format_ai_calibration_feedback_line",
    "format_ai_decision_scorecard_line",
    "format_signed_usd",
    "is_manual_buy_alert_rearmed",
    "manual_buy_reference",
    "match_filled_intent_rows_lifo",
    "match_filled_intent_rows_lifo_in_window",
    "resolve_matched_notional_usd",
    "resolve_venue_flip_min_edge_pct",
    "resolve_venue_round_trip_fee_bps",
    "summarize_execution_quality_bucket",
    "summarize_execution_quality_by_venue_and_order_type",
    "summarize_limit_passive_offset_fill_rates",
]
