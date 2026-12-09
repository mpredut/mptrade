"""Pure deterministic AI trade intent cycle telemetry, fill resolution, and slippage evaluation."""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence

from botcore import (
    _parse_bool_flag,
    _ts_ms_to_s,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_id,
    extract_order_price,
    extract_order_side,
    first_pos_float,
    normalize_epoch_sec,
    resolve_now_ts,
    safe_float,
    safe_nonneg_int,
    safe_pos_float,
)
from cachepaths import (
    cache_symbol_variants,
    scoped_cache_symbol_variants,
    compatible_quote_suffixes,
    filter_candidates_by_asset_class,
    is_equity_venue_or_suffix,
    matches_asset_scope,
    normalize_venue_name,
)
from instrument_registry import casefold_get, resolve_symbol_identity
from .ai_circuit_breaker import DEFAULT_MIN_TARGET_RR
from .base import MarketDataProvider
from .intent_state import (
    _clean_intent_symbol,
    _intent_venue_symbol_side_key,
    extract_intent_order_type,
    extract_intent_primary_order_id,
    extract_intent_side,
    extract_intent_timestamp_s,
    extract_intent_trade_plan_levels,
    intent_venue_client_order_ids,
    order_matches_intent_client_id,
    parse_pos_epoch_s,
    symbols_match_intent_scope_and_quote,
)
from .order_id_context import (
    OrderKey,
    make_order_key,
)
from .order_ohlc_utils import (
    extract_executed_qty,
    extract_orig_qty,
)
from .order_status_ssot import (
    FILL_COMPLETE_QTY_RATIO,
    RECONCILABLE_AI_INTENT_STATUSES,
    UNFILLED_ORDER_STATUSES,
    format_prompt_intent_status,
    is_cancel_or_expire_status,
)


def _parse_pos_epoch_s(raw: Any) -> Optional[float]:
    """Parse an epoch-seconds, epoch-ms, or ISO-8601 timestamp into positive UTC seconds."""
    return parse_pos_epoch_s(raw)


def _filter_intents_by_scope(intents_data: Any, scope: str) -> list[dict[str, Any]]:
    """Filter intent records to those matching the requested asset scope ('crypto', 'equities', or 'all')."""
    if isinstance(intents_data, dict):
        intents_data = intents_data.get("intents")
    if not isinstance(intents_data, list):
        return []
    return [
        i
        for i in intents_data
        if isinstance(i, dict) and matches_asset_scope(i.get("symbol"), i.get("venue"), scope)
    ]


def _match_intent_open_order(
    intent: dict[str, Any],
    *,
    raw_intent_st: str,
    venue: Optional[str],
    symbol: str,
    side: str,
    order_type: str,
    order_id: Optional[str],
    open_orders: Optional[list[dict[str, Any]]],
) -> Optional[dict[str, Any]]:
    """Find a matching venue open order for an intent by order ID or venue-native client ID."""
    if not isinstance(open_orders, list) or (
        raw_intent_st != "EXECUTED" and raw_intent_st not in RECONCILABLE_AI_INTENT_STATUSES
    ):
        return None
    expected_cids: Optional[set[str]] = None
    for oo in open_orders:
        if not isinstance(oo, dict):
            continue
        oo_venue = normalize_venue_name(clean_scalar_str(oo.get("venue")) or "")
        oo_sym = _clean_intent_symbol(oo.get("symbol"))
        if not symbols_match_intent_scope_and_quote(
            oo_sym, symbol, venue_a=oo_venue, venue_b=venue, allow_missing_symbol=True
        ):
            continue
        oo_oid = extract_order_id(oo, default=None)
        if order_id is not None and oo_oid is not None and str(oo_oid) == str(order_id):
            return oo
        if (
            order_id is None
            and order_type == "LIMIT"
            and oo_venue == venue
            and oo_sym
            and (extract_order_side(oo) or str(oo.get("side") or "").strip().upper()) == side
        ):
            if expected_cids is None:
                expected_cids = intent_venue_client_order_ids(intent)
            if order_matches_intent_client_id(
                oo, intent, expected_cids=expected_cids, allow_untagged_ai_actor=True
            ):
                return oo
    return None


def _match_intent_recent_fill(
    *,
    venue: Optional[str],
    symbol: str,
    side: str,
    order_type: str,
    order_id: Optional[str],
    ts_val: float,
    is_eq_intent: bool,
    venue_st: str,
    fill_px: Optional[float],
    filled_qty: float,
    recent_orders: dict[str, Any],
    now_ts: Optional[float] = None,
) -> tuple[Optional[float], float, int]:
    """Match an executed intent against symbol ``recent_orders`` fill history."""
    raw_cands = cache_symbol_variants(symbol, quotes=compatible_quote_suffixes(symbol))
    sym_cands = filter_candidates_by_asset_class(raw_cands, is_equity=is_eq_intent)
    ro_entry = next(
        (
            val
            for key_cand in (*(f"{venue}:{cand}" for cand in sym_cands), *sym_cands)
            if isinstance((val := casefold_get(recent_orders, key_cand)), dict)
            and (
                ":" in key_cand
                or not venue
                or not val.get("venue")
                or normalize_venue_name(val.get("venue")) == venue
            )
        ),
        None,
    )
    if not isinstance(ro_entry, dict):
        return fill_px, filled_qty, 0
    side_key = "buy" if side == "BUY" else ("sell" if side == "SELL" else "")
    fill_cands: list[dict[str, Any]] = []
    if side_key:
        last_c = ro_entry.get(f"last_{side_key}")
        recent_c = ro_entry.get(f"recent_{side_key}s")
        for cand_f in ([last_c] if isinstance(last_c, dict) else []) + (
            list(reversed(recent_c)) if isinstance(recent_c, list) else []
        ):
            if isinstance(cand_f, dict) and cand_f not in fill_cands:
                fill_cands.append(cand_f)
    min_fill_ts_ms = ts_val * 1000.0 if order_type == "LIMIT" else (ts_val - 120.0) * 1000.0
    max_fill_ts_ms = (resolve_now_ts(now_ts) + 60.0) * 1000.0 if now_ts is not None else None

    def _cand_fill_ts_ms(cand: Mapping[str, Any]) -> int:
        ts_s = _parse_pos_epoch_s(cand.get("ts_ms")) or _parse_pos_epoch_s(cand.get("ts"))
        return math.trunc(ts_s * 1000.0) if ts_s is not None else 0

    last_fill = None
    for cand_f in fill_cands:
        f_oid = clean_order_id(cand_f.get("order_id"))
        if order_id is not None and f_oid:
            if f_oid == str(order_id):
                last_fill = cand_f
                break
            continue
        f_ts_ms = _cand_fill_ts_ms(cand_f)
        if max_fill_ts_ms is not None and f_ts_ms > max_fill_ts_ms:
            continue
        f_actor = str(cand_f.get("actor") or "").strip().upper()
        if f_actor != "BOT" and (ts_val <= 0 or f_ts_ms <= 0 or f_ts_ms >= min_fill_ts_ms):
            last_fill = cand_f
            break
    if not isinstance(last_fill, dict):
        return fill_px, filled_qty, 0
    exact_oid_match = bool(order_id is not None and clean_order_id(last_fill.get("order_id")) == str(order_id))
    cand_qty = safe_pos_float(last_fill.get("qty"), default=0.0) or 0.0
    if filled_qty <= 0:
        if fill_px is None or venue_st in UNFILLED_ORDER_STATUSES:
            fill_px = safe_pos_float(last_fill.get("price"), default=fill_px)
        filled_qty = cand_qty
        matched_fill_ts_ms = _cand_fill_ts_ms(last_fill)
        return fill_px, filled_qty, matched_fill_ts_ms
    if exact_oid_match and cand_qty > filled_qty + 1e-12:
        fill_px = safe_pos_float(last_fill.get("price"), default=fill_px)
        filled_qty = cand_qty
        matched_fill_ts_ms = _cand_fill_ts_ms(last_fill)
        return fill_px, filled_qty, matched_fill_ts_ms
    return fill_px, filled_qty, 0


def _compute_signed_exec_bps(side: str, fill_px: float, anchor_px: float) -> float:
    raw = (
        ((fill_px - anchor_px) / anchor_px) * 10_000.0
        if side == "BUY"
        else ((anchor_px - fill_px) / anchor_px) * 10_000.0
    )
    return round(raw, 2) + 0.0


def _classify_intent_exec_status_and_slippage(
    intent: dict[str, Any],
    *,
    last_hist: dict[str, Any],
    raw_intent_st: str,
    side: str,
    order_type: str = "",
    venue_st: str,
    matched_open: Optional[dict[str, Any]],
    is_unfilled_resting_limit: bool,
    is_unfilled_accepted_market: bool,
    fill_px: Optional[float],
    filled_qty: float,
) -> tuple[str, str, Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Compute canonical ``(exec_status, venue_st, fill_px, ref_px, slippage_bps, arrival_shortfall_bps)``."""
    if (
        fill_px is None
        and raw_intent_st in ("EXECUTED", "OBSERVED_SHADOW")
        and not is_unfilled_resting_limit
        and not is_unfilled_accepted_market
    ):
        fill_px = first_pos_float(
            last_hist.get("price"),
            intent.get("requested_price"),
            intent.get("limit_price"),
            intent.get("reference_price"),
        )

    exec_status = format_prompt_intent_status(
        raw_intent_st,
        venue_st,
        in_open_book=matched_open is not None,
        filled_qty=filled_qty,
        is_unfilled_resting_limit=is_unfilled_resting_limit,
        is_unfilled_accepted_market=is_unfilled_accepted_market,
        section="last_cycle_execution_status",
    )
    if matched_open is not None:
        if exec_status == "PARTIALLY_FILLED" and venue_st in UNFILLED_ORDER_STATUSES:
            venue_st = "PARTIALLY_FILLED"
    elif exec_status == "FILLED" and raw_intent_st == "EXECUTED" and venue_st in UNFILLED_ORDER_STATUSES:
        venue_st = "FILLED"

    eff_ot = clean_upper_scalar(order_type) or extract_intent_order_type(intent)
    lim_px = first_pos_float(
        matched_open.get("price") if isinstance(matched_open, dict) else None,
        intent.get("limit_price"),
        intent.get("requested_price") if eff_ot == "LIMIT" else None,
    )
    arrival_ref_px = first_pos_float(
        intent.get("reference_price"),
        intent.get("limit_price"),
        intent.get("requested_price"),
        last_hist.get("price"),
        fill_px,
    )
    ref_px = arrival_ref_px
    if (
        exec_status in ("OPEN_RESTING", "ACCEPTED")
        or is_cancel_or_expire_status(exec_status, include_composite=True)
    ) and filled_qty <= 0:
        fill_px = None
    slippage_bps: Optional[float] = None
    arrival_shortfall_bps: Optional[float] = None
    if (
        exec_status in ("FILLED", "PARTIALLY_FILLED", "SHADOW_SIMULATED")
        and fill_px is not None
        and fill_px > 0
    ):
        if eff_ot == "LIMIT" and lim_px is not None and lim_px > 0:
            slippage_bps = _compute_signed_exec_bps(side, fill_px, lim_px)
            if (
                arrival_ref_px is not None
                and arrival_ref_px > 0
                and abs(arrival_ref_px - lim_px) / lim_px > 1e-6
            ):
                arrival_shortfall_bps = _compute_signed_exec_bps(side, fill_px, arrival_ref_px)
        elif ref_px is not None and ref_px > 0:
            slippage_bps = _compute_signed_exec_bps(side, fill_px, ref_px)
        elif exec_status in ("FILLED", "SHADOW_SIMULATED"):
            slippage_bps = 0.0
    return exec_status, venue_st, fill_px, ref_px, slippage_bps, arrival_shortfall_bps


def _resolve_intent_fill_ts_and_reason(
    intent: dict[str, Any],
    *,
    exec_pay: dict[str, Any],
    last_hist: dict[str, Any],
    exec_status: str,
    eff_qty: Optional[float],
    ts_val: float,
    matched_fill_ts_ms: int,
    now_ts: Optional[float] = None,
) -> tuple[float, Optional[str]]:
    """Resolve effective fill timestamp and sanitized failure reason for an intent."""
    max_valid_ts = (resolve_now_ts(now_ts) + 60.0) if now_ts is not None else None
    fill_ts_val = ts_val
    is_fill_exec = exec_status in ("FILLED", "PARTIALLY_FILLED", "SHADOW_SIMULATED") or (
        eff_qty is not None and eff_qty > 0
    )
    if is_fill_exec and isinstance(exec_pay, dict):
        for _ftk in ("filled_at", "filled_ts", "terminal_ts", "updated_ts", "updateTime", "workingTime", "transactTime"):
            if (
                (_f_s := _parse_pos_epoch_s(exec_pay.get(_ftk))) is not None
                and _f_s >= ts_val
                and (max_valid_ts is None or _f_s <= max_valid_ts)
            ):
                fill_ts_val = max(fill_ts_val, _f_s)
                break
    if is_fill_exec and matched_fill_ts_ms > 0:
        _mf_s = _ts_ms_to_s(safe_pos_float(matched_fill_ts_ms, default=0.0) or 0.0)
        if _mf_s > fill_ts_val and (max_valid_ts is None or _mf_s <= max_valid_ts):
            fill_ts_val = _mf_s
    if is_fill_exec and fill_ts_val <= ts_val and str(last_hist.get("action") or "") in (
        "RECONCILED_EXECUTED",
        "RECONCILED_PARTIAL",
    ):
        if (
            (_lh_s := _parse_pos_epoch_s(last_hist.get("ts"))) is not None
            and _lh_s > fill_ts_val
            and (max_valid_ts is None or _lh_s <= max_valid_ts)
        ):
            fill_ts_val = _lh_s
    fail_reason: Optional[str] = None
    if exec_status not in ("FILLED", "PARTIALLY_FILLED", "OPEN_RESTING", "ACCEPTED", "SHADOW_SIMULATED"):
        raw_fail_reason = next(
            (
                s
                for cand in (
                    last_hist.get("reason"),
                    last_hist.get("guard_reason"),
                    last_hist.get("error"),
                    intent.get("guard_reason"),
                    intent.get("circuit_breaker_reason"),
                    intent.get("error"),
                    exec_pay.get("reason") if isinstance(exec_pay, dict) else None,
                    exec_pay.get("error") if isinstance(exec_pay, dict) else None,
                )
                if (s := clean_scalar_str(cand)) is not None
            ),
            None,
        )
        if raw_fail_reason:
            fail_reason = " ".join(raw_fail_reason.split("{", 1)[0].split()).rstrip(": ")[:200] or None
    return fill_ts_val, fail_reason


def _resolve_intent_execution_details(
    i: dict[str, Any],
    now_ts: float,
    extract_notional_fn: Callable[..., Any],
    recent_orders: Optional[dict[str, Any]] = None,
    open_orders: Optional[list[dict[str, Any]]] = None,
    verified_open_venues: Optional[set[str]] = None,
    verified_open_symbols: Optional[Any] = None,
) -> dict[str, Any]:
    """Resolve fill price, filled quantity, execution status, and slippage (bps) for an intent."""
    raw_i_venue = clean_scalar_str(i.get("venue"))
    venue = (normalize_venue_name(raw_i_venue) or raw_i_venue) if raw_i_venue else None
    symbol = _clean_intent_symbol(i.get("symbol"))
    side = extract_intent_side(i) or clean_upper_scalar(i.get("decision")) or ""
    order_type = extract_intent_order_type(i)
    exec_pay = i.get("execution_payload") if isinstance(i.get("execution_payload"), dict) else {}
    hist = i.get("history") if isinstance(i.get("history"), list) else []
    last_hist = hist[-1] if hist and isinstance(hist[-1], dict) else {}
    exec_quote_notional = first_pos_float(
        exec_pay.get("cummulativeQuoteQty"),
        exec_pay.get("cost"),
        exec_pay.get("filledValue"),
    )
    intent_order_notional = first_pos_float(
        i.get("clamped_notional_usd"),
        last_hist.get("notional_usd"),
        extract_notional_fn(i, default=None),
    )
    eff_notional = exec_quote_notional or intent_order_notional
    ts_raw, ts_val = extract_intent_timestamp_s(i)
    order_id = extract_intent_primary_order_id(i, default=None)
    raw_intent_st = clean_upper_scalar(i.get("status")) or ""
    is_eq_intent = is_equity_venue_or_suffix(symbol, venue)

    matched_open = _match_intent_open_order(
        i,
        raw_intent_st=raw_intent_st,
        venue=venue,
        symbol=symbol,
        side=side,
        order_type=order_type,
        order_id=order_id,
        open_orders=open_orders,
    )
    fill_px = extract_order_price(exec_pay, default=None)
    filled_qty = extract_executed_qty(exec_pay, default=0.0)
    orig_qty = extract_orig_qty(exec_pay, default=None) or safe_pos_float(last_hist.get("qty"), default=None)
    if matched_open is not None:
        open_filled = extract_executed_qty(matched_open, default=0.0)
        if open_filled > filled_qty:
            filled_qty = open_filled
        if fill_px is None:
            fill_px = safe_pos_float(matched_open.get("price"), default=None)

    venue_st = (
        clean_upper_scalar(exec_pay.get("status"))
        or ("RESTING" if (clean_scalar_str(exec_pay.get("msg")) or "").lower() == "resting" else "")
        or (
            "OPEN"
            if (
                order_type == "LIMIT"
                and filled_qty <= 0
                and isinstance(exec_pay, dict)
                and any(k in exec_pay for k in ("txid", "ordertxid", "descr", "orderId", "order_id", "oid"))
            )
            else ""
        )
    )
    if matched_open is not None and not venue_st:
        venue_st = clean_upper_scalar(matched_open.get("status")) or "OPEN"

    matched_fill_ts_ms = 0
    if (
        matched_open is None
        and raw_intent_st == "EXECUTED"
        and not is_cancel_or_expire_status(venue_st, include_composite=True)
        and isinstance(recent_orders, dict)
        and symbol
    ):
        fill_px, filled_qty, matched_fill_ts_ms = _match_intent_recent_fill(
            venue=venue,
            symbol=symbol,
            side=side,
            order_type=order_type,
            order_id=order_id,
            ts_val=ts_val,
            is_eq_intent=is_eq_intent,
            venue_st=venue_st,
            fill_px=fill_px,
            filled_qty=filled_qty,
            recent_orders=recent_orders,
            now_ts=now_ts,
        )

    is_unfilled_resting_limit = (
        raw_intent_st == "EXECUTED"
        and order_type == "LIMIT"
        and (venue_st in UNFILLED_ORDER_STATUSES or not venue_st)
        and filled_qty <= 0
    )
    is_unfilled_accepted_market = (
        order_type != "LIMIT"
        and _parse_bool_flag(exec_pay.get("reconciled_from_audit"), False)
        and (venue_st in UNFILLED_ORDER_STATUSES or not venue_st)
        and filled_qty <= 0
    )
    if verified_open_symbols is not None:
        venue_norm = normalize_venue_name(venue) if venue else ""
        venue_open_verified = bool(
            venue_norm
            and symbol
            and isinstance(verified_open_symbols, (set, frozenset, list, tuple))
            and any(
                isinstance(entry, (tuple, list))
                and len(entry) == 2
                and normalize_venue_name(clean_scalar_str(entry[0]) or "") == venue_norm
                and symbols_match_intent_scope_and_quote(
                    entry[1], symbol, venue_a=entry[0], venue_b=venue_norm
                )
                for entry in verified_open_symbols
            )
        )
    else:
        venue_open_verified = (
            verified_open_venues is None
            or (
                bool(venue)
                and isinstance(verified_open_venues, (set, frozenset, list, tuple))
                and normalize_venue_name(venue) in verified_open_venues
            )
        )
    if (
        is_unfilled_resting_limit
        and matched_open is None
        and isinstance(open_orders, list)
        and venue_open_verified
        and ts_val > 0
        and (resolve_now_ts(now_ts) - ts_val) > MarketDataProvider.resolve_unfilled_order_cancel_grace_sec()
    ):
        venue_st = "CANCELED_OR_EXPIRED"
    elif (
        matched_open is None
        and venue_st == "PARTIALLY_FILLED"
        and orig_qty is not None
        and orig_qty > 0.0
        and filled_qty >= orig_qty * FILL_COMPLETE_QTY_RATIO
    ):
        venue_st = "FILLED"
    elif (
        filled_qty > 0.0
        and orig_qty is not None
        and orig_qty > 0.0
        and filled_qty < orig_qty * FILL_COMPLETE_QTY_RATIO
        and venue_st not in ("FILLED", "CLOSED")
        and not is_cancel_or_expire_status(venue_st, include_composite=True)
    ):
        venue_st = "PARTIALLY_FILLED"

    exec_status, venue_st, fill_px, ref_px, slippage_bps, arrival_shortfall_bps = _classify_intent_exec_status_and_slippage(
        i,
        last_hist=last_hist,
        raw_intent_st=raw_intent_st,
        side=side,
        order_type=order_type,
        venue_st=venue_st,
        matched_open=matched_open,
        is_unfilled_resting_limit=is_unfilled_resting_limit,
        is_unfilled_accepted_market=is_unfilled_accepted_market,
        fill_px=fill_px,
        filled_qty=filled_qty,
    )
    eff_qty = (
        filled_qty
        if filled_qty > 0
        else (orig_qty if (orig_qty is not None and exec_status in ("FILLED", "SHADOW_SIMULATED")) else None)
    )
    limit_px = (
        first_pos_float(
            matched_open.get("price") if isinstance(matched_open, dict) else None,
            i.get("limit_price") if exec_status == "FILLED" else None,
            exec_pay.get("price") if isinstance(exec_pay, dict) else None,
            i.get("limit_price"),
        )
        if order_type == "LIMIT"
        else None
    )
    if (
        order_type == "LIMIT"
        and exec_status == "FILLED"
        and fill_px is not None
        and limit_px is not None
        and abs(fill_px - limit_px) <= limit_px * 5e-8
    ):
        fill_px = limit_px
        if slippage_bps is not None:
            slippage_bps = 0.0
    fill_ts_val, fail_reason = _resolve_intent_fill_ts_and_reason(
        i,
        exec_pay=exec_pay,
        last_hist=last_hist,
        exec_status=exec_status,
        eff_qty=eff_qty,
        ts_val=ts_val,
        matched_fill_ts_ms=matched_fill_ts_ms,
        now_ts=now_ts,
    )
    filled_notional_usd: Optional[float] = None
    if exec_status == "PARTIALLY_FILLED":
        raw_filled_notional = exec_quote_notional or (
            (eff_qty * fill_px)
            if (eff_qty is not None and eff_qty > 0 and fill_px is not None and fill_px > 0)
            else None
        )
        if raw_filled_notional is not None and raw_filled_notional > 0:
            filled_notional_usd = round(raw_filled_notional, 2)
        orig_order_px = limit_px or fill_px or ref_px
        eff_notional = (
            intent_order_notional
            or ((orig_qty * orig_order_px) if (orig_qty is not None and orig_order_px is not None) else None)
            or exec_quote_notional
        )
    return {
        "venue": venue,
        "symbol": symbol,
        "side": side,
        "order_type": order_type,
        "raw_status": i.get("status"),
        "venue_status": venue_st or None,
        "exec_status": exec_status,
        "is_open_in_venue": matched_open is not None,
        "order_id": str(order_id) if order_id is not None else None,
        "fill_px": round(fill_px, 6) if fill_px is not None else None,
        "limit_px": round(limit_px, 6) if limit_px is not None else None,
        "ref_px": round(ref_px, 6) if ref_px is not None else None,
        "filled_qty": round(eff_qty, 8) if eff_qty is not None and eff_qty > 0 else None,
        "filled_notional_usd": filled_notional_usd,
        "notional_usd": round(eff_notional, 2) if eff_notional is not None else i.get("suggested_notional_usd"),
        "slippage_bps": slippage_bps,
        "arrival_shortfall_bps": arrival_shortfall_bps,
        "reason": fail_reason,
        "ts": ts_raw,
        "ts_val": ts_val,
        "fill_ts_val": fill_ts_val,
    }


def _is_open_resting_detail(det: dict[str, Any]) -> bool:
    return bool(
        _parse_bool_flag(det.get("is_open_in_venue"), False)
        and det.get("exec_status") in ("OPEN_RESTING", "PARTIALLY_FILLED")
    )


def _attach_intent_age_fields(
    target: dict[str, Any],
    det: dict[str, Any],
    now_ts: float,
    *,
    unit_sec: float,
    ndigits: int,
    suffix: str,
) -> None:
    now_f = safe_pos_float(now_ts, default=None)
    unit_f = safe_pos_float(unit_sec, default=None)
    if now_f is None or unit_f is None:
        return
    ts_val = safe_pos_float(det.get("ts_val"), default=0.0) or 0.0
    eff_ts = safe_pos_float(det.get("fill_ts_val"), default=None) or ts_val
    if eff_ts > 0 and now_f >= eff_ts:
        target[f"age_{suffix}"] = round((now_f - eff_ts) / unit_f, ndigits)
    if ts_val > 0 and eff_ts > ts_val + 60.0 and now_f >= ts_val:
        target[f"placed_age_{suffix}"] = round((now_f - ts_val) / unit_f, ndigits)


def _resolve_executed_open_resting_detail(
    intent_obj: dict[str, Any],
    now_ts: float,
    extract_notional_fn: Callable[..., Any],
    *,
    recent_orders: Optional[dict[str, Any]] = None,
    open_orders: Optional[list[dict[str, Any]]] = None,
    verified_open_venues: Optional[set[str]] = None,
    verified_open_symbols: Optional[Any] = None,
) -> Optional[dict[str, Any]]:
    if str(intent_obj.get("status") or "").strip().upper() != "EXECUTED":
        return None
    det = _resolve_intent_execution_details(
        intent_obj,
        now_ts,
        extract_notional_fn,
        recent_orders=recent_orders,
        open_orders=open_orders,
        verified_open_venues=verified_open_venues,
        verified_open_symbols=verified_open_symbols,
    )
    return det if _is_open_resting_detail(det) else None


def summarize_recent_ai_intents(
    intents_data: list[dict[str, Any]],
    scope: str,
    now_ts: float,
    extract_notional_fn: Callable[..., Any],
    *,
    recent_orders: Optional[dict[str, Any]] = None,
    open_orders: Optional[list[dict[str, Any]]] = None,
    verified_open_venues: Optional[set[str]] = None,
    verified_open_symbols: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Summarize the most recent AI trade intents filtered by asset scope."""
    scoped_intents = _filter_intents_by_scope(intents_data, scope)

    def _to_summary(i: dict[str, Any], det: dict[str, Any]) -> dict[str, Any]:
        intent_summary: dict[str, Any] = {
            "decision": i.get("decision") or det["side"],
            "symbol": i.get("symbol"),
            "venue": det["venue"],
            "order_type": det["order_type"],
            "status": det["raw_status"],
            "notional_usd": det["notional_usd"],
            "ts": det["ts"],
        }
        if i.get("limit_price") is not None:
            intent_summary["limit_price"] = i.get("limit_price")
        if i.get("invalidation_px") is not None:
            intent_summary["invalidation_px"] = i.get("invalidation_px")
        if i.get("target_px") is not None:
            intent_summary["target_px"] = i.get("target_px")
        if det["venue_status"]:
            intent_summary["venue_status"] = det["venue_status"]
        for k in ("order_id", "fill_px", "filled_qty", "filled_notional_usd", "slippage_bps", "arrival_shortfall_bps"):
            if det.get(k) is not None:
                intent_summary[k] = det[k]
        if det.get("reason"):
            intent_summary["reason"] = det["reason"]
        _attach_intent_age_fields(intent_summary, det, now_ts, unit_sec=3600.0, ndigits=2, suffix="h")
        return intent_summary

    recent_rev: list[dict[str, Any]] = []
    non_resting_count = 0
    seen_order_keys: set[OrderKey] = set()
    seen_sym_side: set[tuple[str, str, tuple[str, ...], str]] = set()
    recent_indices: set[int] = set()
    for idx in range(len(scoped_intents) - 1, -1, -1):
        if non_resting_count >= 8 or len(recent_rev) >= 16:
            break
        i = scoped_intents[idx]
        det = _resolve_intent_execution_details(
            i,
            now_ts,
            extract_notional_fn,
            recent_orders=recent_orders,
            open_orders=open_orders,
            verified_open_venues=verified_open_venues,
            verified_open_symbols=verified_open_symbols,
        )
        sym_side_key = _intent_venue_symbol_side_key(det.get("venue"), det.get("symbol"), det.get("side"))
        if (
            det.get("exec_status")
            in ("CANCELED", "CANCELLED", "EXPIRED", "CANCELED_OR_EXPIRED", "SKIPPED_DUPLICATE_OPEN_ORDER")
            and (safe_pos_float(det.get("filled_qty"), default=0.0) or 0.0) <= 0.0
            and sym_side_key in seen_sym_side
        ):
            continue
        seen_sym_side.add(sym_side_key)
        recent_indices.add(idx)
        if (okey := make_order_key(det.get("venue"), det.get("symbol"), det.get("order_id"))) is not None:
            seen_order_keys.add(okey)
        sum_item = _to_summary(i, det)
        recent_rev.append(sum_item)
        if not (
            isinstance(open_orders, list)
            and open_orders
            and _is_open_resting_detail(det)
            and (sum_item.get("age_h") or 0.0) > 0.5
        ):
            non_resting_count += 1
    recent_intents_out: list[dict[str, Any]] = list(reversed(recent_rev))

    if isinstance(open_orders, list) and open_orders and len(scoped_intents) > len(recent_intents_out):
        older_resting: list[dict[str, Any]] = []
        for idx, i in enumerate(scoped_intents):
            if idx in recent_indices:
                continue
            det = _resolve_executed_open_resting_detail(
                i,
                now_ts,
                extract_notional_fn,
                recent_orders=recent_orders,
                open_orders=open_orders,
                verified_open_venues=verified_open_venues,
                verified_open_symbols=verified_open_symbols,
            )
            if det is None:
                continue
            okey = make_order_key(det.get("venue"), det.get("symbol"), det.get("order_id"))
            if okey is None or okey not in seen_order_keys:
                if okey is not None:
                    seen_order_keys.add(okey)
                older_resting.append(_to_summary(i, det))
        if older_resting:
            recent_intents_out = older_resting + recent_intents_out
    return recent_intents_out


def build_last_cycle_execution_status(
    intents_data: list[dict[str, Any]],
    scope: str,
    now_ts: float,
    extract_notional_fn: Callable[..., Any],
    *,
    recent_orders: Optional[dict[str, Any]] = None,
    open_orders: Optional[list[dict[str, Any]]] = None,
    verified_open_venues: Optional[set[str]] = None,
    verified_open_symbols: Optional[Any] = None,
) -> Optional[Any]:
    """Build closed-loop mathematical fill confirmation (fill_px, slippage_bps, status) for the last cycle's intent(s)."""
    scoped_intents = _filter_intents_by_scope(intents_data, scope)
    if not scoped_intents:
        return None

    max_valid_ts = resolve_now_ts(now_ts) + 60.0

    def _eff_intent_ts(intent_obj: dict[str, Any]) -> float:
        raw_base = _parse_pos_epoch_s(intent_obj.get("timestamp")) or 0.0
        base_t = raw_base if raw_base <= max_valid_ts else 0.0
        ep = intent_obj.get("execution_payload")
        if isinstance(ep, dict):
            ep_st = str(ep.get("status") or "").strip().upper()
            has_fill = (
                ep_st in ("FILLED", "PARTIALLY_FILLED", "CLOSED")
                or extract_executed_qty(ep, default=0.0) > 0.0
                or _parse_pos_epoch_s(ep.get("filled_at")) is not None
                or _parse_pos_epoch_s(ep.get("filled_ts")) is not None
            )
            if has_fill and not is_cancel_or_expire_status(ep_st, include_composite=True):
                for k in ("filled_at", "filled_ts", "terminal_ts", "updated_ts", "updateTime", "workingTime", "transactTime"):
                    if (ft := _parse_pos_epoch_s(ep.get(k))) is not None and ft <= max_valid_ts:
                        base_t = max(base_t, ft)
                hist = intent_obj.get("history")
                if isinstance(hist, list) and hist:
                    for h_ev in reversed(hist):
                        if not isinstance(h_ev, Mapping):
                            continue
                        h_act = str(h_ev.get("action") or "").strip().upper()
                        if h_act in ("RECONCILED_EXECUTED", "RECONCILED_PARTIAL", "FILLED", "PARTIALLY_FILLED"):
                            if (ht := _parse_pos_epoch_s(h_ev.get("ts"))) is not None and ht <= max_valid_ts:
                                base_t = max(base_t, ht)
                            break
        return base_t

    last_ts = max((_eff_intent_ts(i) for i in scoped_intents), default=0.0)
    if last_ts > 0:
        cycle_intents = [
            i for i in scoped_intents if abs(_eff_intent_ts(i) - last_ts) <= 90.0
        ]
    else:
        cycle_intents = [scoped_intents[-1]]

    def _build_status_rec(det: dict[str, Any]) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "venue": det["venue"],
            "symbol": det["symbol"],
            "side": det["side"],
            "order_type": det["order_type"],
            "status": det["exec_status"],
            "fill_px": det["fill_px"],
            "ref_px": det["ref_px"],
            "filled_qty": det["filled_qty"],
            "notional_usd": det["notional_usd"],
            "slippage_bps": det["slippage_bps"],
        }
        for k in ("filled_notional_usd", "limit_px", "order_id", "arrival_shortfall_bps"):
            if det.get(k) is not None:
                rec[k] = det[k]
        if det.get("reason"):
            rec["reason"] = det["reason"]
        eff_ev_ts = safe_pos_float(det.get("fill_ts_val"), default=None) or safe_pos_float(det.get("ts_val"), default=None)
        if eff_ev_ts is not None:
            rec["updated_ts"] = round(eff_ev_ts, 3)
        _attach_intent_age_fields(rec, det, now_ts, unit_sec=60.0, ndigits=1, suffix="min")
        return rec

    out: list[dict[str, Any]] = []
    seen_order_keys: set[OrderKey] = set()
    seen_sym_keys: set[tuple[str, str, tuple[str, ...], str]] = set()
    cycle_ids = {id(i) for i in cycle_intents}
    now_f = safe_pos_float(now_ts, default=None)
    for i in cycle_intents:
        det = _resolve_intent_execution_details(
            i,
            now_ts,
            extract_notional_fn,
            recent_orders=recent_orders,
            open_orders=open_orders,
            verified_open_venues=verified_open_venues,
            verified_open_symbols=verified_open_symbols,
        )
        eff_ts_det = safe_pos_float(det.get("fill_ts_val"), default=None) or det["ts_val"]
        if (
            not _is_open_resting_detail(det)
            and det.get("exec_status") not in ("OPEN_RESTING", "PARTIALLY_FILLED")
            and eff_ts_det > 0
            and now_f is not None
            and now_f > eff_ts_det
            and (now_f - eff_ts_det) > 3600.0
        ):
            continue
        if (okey := make_order_key(det["venue"], det["symbol"], det["order_id"])) is not None:
            seen_order_keys.add(okey)
        if _is_open_resting_detail(det):
            seen_sym_keys.add(_intent_venue_symbol_side_key(i.get("venue"), i.get("symbol"), extract_intent_side(i)))
        out.append(_build_status_rec(det))

    if isinstance(open_orders, list) and open_orders:
        carried_resting: list[dict[str, Any]] = []
        for i in reversed(scoped_intents):
            if id(i) in cycle_ids:
                continue
            det = _resolve_executed_open_resting_detail(
                i,
                now_ts,
                extract_notional_fn,
                recent_orders=recent_orders,
                open_orders=open_orders,
                verified_open_venues=verified_open_venues,
                verified_open_symbols=verified_open_symbols,
            )
            if det is None:
                continue
            okey = make_order_key(det["venue"], det["symbol"], det["order_id"])
            s_key = _intent_venue_symbol_side_key(i.get("venue"), i.get("symbol"), extract_intent_side(i))
            if okey is not None:
                if okey in seen_order_keys:
                    continue
                seen_order_keys.add(okey)
            elif s_key in seen_sym_keys:
                continue
            seen_sym_keys.add(s_key)
            carried_resting.append(_build_status_rec(det))
        if carried_resting:
            out = list(reversed(carried_resting)) + out

    if not out:
        return None
    return out[0] if len(out) == 1 else out


CONFIRMED_FILL_EXEC_STATUSES: frozenset[str] = frozenset({"FILLED", "PARTIALLY_FILLED"})
WAKEUP_EXEC_EVENT_STATUSES: frozenset[str] = frozenset({"FILLED", "PARTIALLY_FILLED", "REJECTED", "FAILED"})
EXEC_EVENT_TS_KEYS: tuple[str, ...] = ("filled_ts", "executed_ts", "updated_ts", "ts_ms", "ts")


def normalize_recent_order_entry_key(
    raw_key: Any,
    info: Optional[Mapping[str, Any]] = None,
) -> tuple[str, str]:
    """Normalize a legacy (``BTCUSDC``) or venue-scoped (``binance:BTCUSDC``) ``recent_orders`` key to ``(venue, symbol)``."""
    raw_s = clean_scalar_str(raw_key) or ""
    pfx, sep, rest = raw_s.partition(":")
    bare_sym = (rest if sep else pfx).strip()
    if isinstance(info, Mapping):
        info_sym = clean_scalar_str(info.get("symbol")) or ""
        if info_sym:
            bare_sym = info_sym
        raw_ven = info.get("venue") or (pfx if sep else "")
    else:
        raw_ven = pfx if sep else ""
    return normalize_venue_name(raw_ven, default=""), bare_sym


def extract_latest_execution_event_ts(
    portfolio_summary: Any,
    *,
    include_rejections: bool = False,
    max_ts: Optional[float] = None,
) -> float:
    """Single SSOT execution-event timestamp parser across ``recent_orders`` and ``last_cycle_execution_status``.

    - ``include_rejections=False`` (default, e.g. NAV audit): confirmed fills only (``FILLED``, ``PARTIALLY_FILLED``).
    - ``include_rejections=True`` (e.g. delta-gate wakeup): also includes ``REJECTED`` / ``FAILED`` execution events.
    """
    if not isinstance(portfolio_summary, Mapping):
        return 0.0

    def _bounded(raw_v: Any) -> float:
        ts_v = normalize_epoch_sec(raw_v, default=0.0, allow_iso=True) or 0.0
        if ts_v <= 0.0 or (max_ts is not None and ts_v > max_ts + 60.0):
            return 0.0
        return ts_v

    latest = 0.0
    recent_orders = portfolio_summary.get("recent_orders")
    if isinstance(recent_orders, Mapping):
        for oinfo in recent_orders.values():
            if not isinstance(oinfo, Mapping):
                continue
            for cand in (
                oinfo.get("ts_ms"),
                oinfo.get("ts"),
                (oinfo.get("last_buy") or {}).get("ts_ms") if isinstance(oinfo.get("last_buy"), Mapping) else None,
                (oinfo.get("last_buy") or {}).get("ts") if isinstance(oinfo.get("last_buy"), Mapping) else None,
                (oinfo.get("last_sell") or {}).get("ts_ms") if isinstance(oinfo.get("last_sell"), Mapping) else None,
                (oinfo.get("last_sell") or {}).get("ts") if isinstance(oinfo.get("last_sell"), Mapping) else None,
            ):
                ts_v = _bounded(cand)
                if ts_v > latest:
                    latest = ts_v

    allowed_statuses = WAKEUP_EXEC_EVENT_STATUSES if include_rejections else CONFIRMED_FILL_EXEC_STATUSES
    raw_lces = portfolio_summary.get("last_cycle_execution_status")
    lces_items = (
        raw_lces
        if isinstance(raw_lces, Sequence) and not isinstance(raw_lces, (str, bytes))
        else ([raw_lces] if isinstance(raw_lces, Mapping) else ())
    )
    for item in lces_items:
        if not isinstance(item, Mapping):
            continue
        st_u = str(item.get("status") or item.get("venue_status") or "").strip().upper()
        if st_u not in allowed_statuses:
            continue
        for tk in EXEC_EVENT_TS_KEYS:
            if item.get(tk) is not None:
                ts_v = _bounded(item.get(tk))
                if ts_v > 0.0:
                    if ts_v > latest:
                        latest = ts_v
                    break
    return latest


def evaluate_trade_plan_status(
    side: str,
    spot_px: Optional[float],
    invalidation_px: Optional[float],
    target_px: Optional[float],
    *,
    is_resting: bool = False,
    invalidation_close_min: Any = 0.0,
) -> str:
    """Evaluate live status ('ACTIVE' | 'TARGET_HIT' | 'INVALIDATED') of a structured AI trade plan from the spot price.

    With ``invalidation_close_min`` set, the spot does not invalidate a filled plan: that takes a closed bar of
    that length beyond ``invalidation_px`` (see ``evaluate_trade_plan_path_status``). A resting plan is still
    invalidated by a touch.
    """
    s_norm = (clean_upper_scalar(side) or "").strip()
    px = safe_pos_float(spot_px, default=None)
    inv = safe_pos_float(invalidation_px, default=None)
    tgt = safe_pos_float(target_px, default=None)
    if px is None or s_norm not in ("BUY", "SELL"):
        return "ACTIVE"
    if not is_resting and safe_pos_float(invalidation_close_min, default=None) is not None:
        inv = None
    if s_norm == "BUY":
        if inv is not None and px <= inv:
            return "INVALIDATED"
        if not is_resting and tgt is not None and px >= tgt:
            return "TARGET_HIT"
        return "ACTIVE"
    if inv is not None and px >= inv:
        return "INVALIDATED"
    if not is_resting and tgt is not None and px <= tgt:
        return "TARGET_HIT"
    return "ACTIVE"


def _extract_price_bar_ts_hi_lo(raw_row: Any) -> Optional[tuple[float, float, float, float, bool]]:
    """Parse canonical OHLC ``[ts, close, vol, high, low, ...]`` or ``[ts, px]`` into ``(ts_s, close, hi, lo, has_hl)``."""
    if not isinstance(raw_row, (list, tuple)) or len(raw_row) < 2:
        return None
    ts_s = _parse_pos_epoch_s(raw_row[0])
    c_v = safe_pos_float(raw_row[1], default=None)
    if ts_s is None or c_v is None:
        return None
    hi_v = safe_pos_float(raw_row[3], default=None) if len(raw_row) >= 5 else None
    lo_v = safe_pos_float(raw_row[4], default=None) if len(raw_row) >= 5 else None
    if hi_v is not None and lo_v is not None and hi_v >= lo_v > 0.0:
        return ts_s, c_v, max(hi_v, c_v), min(lo_v, c_v), True
    return ts_s, c_v, c_v, c_v, False


def resolve_symbol_price_bars(
    price_bars_by_symbol: Optional[Mapping[str, Sequence[Any]]],
    venue: Any,
    symbol: Any,
) -> Optional[Sequence[Any]]:
    """Resolve chronological price/OHLC bars for ``(venue, symbol)`` respecting asset class and quote compatibility."""
    if not isinstance(price_bars_by_symbol, Mapping) or not price_bars_by_symbol:
        return None
    sym = _clean_intent_symbol(symbol)
    if not sym:
        return None
    ven = normalize_venue_name(clean_scalar_str(venue) or "")
    is_eq = is_equity_venue_or_suffix(sym, ven)
    raw_cands = cache_symbol_variants(sym, quotes=compatible_quote_suffixes(sym))
    sym_cands = [sym, *(c for c in filter_candidates_by_asset_class(raw_cands, is_equity=is_eq) if c != sym)]
    keys: list[str] = []
    if ven:
        keys.extend(f"{ven}:{c}" for c in sym_cands)
    keys.extend(sym_cands)
    for key in keys:
        bars = casefold_get(price_bars_by_symbol, key)
        if isinstance(bars, Sequence) and not isinstance(bars, (str, bytes)) and bars:
            return bars
    return None


TERMINAL_TRADE_PLAN_STATUSES: frozenset[str] = frozenset({"TARGET_HIT", "INVALIDATED", "CLOSED_EARLY"})


def _is_beyond_invalidation(side: str, px: float, invalidation_px: Optional[float], *, touch: bool = False) -> bool:
    """True when ``px`` is beyond the plan's invalidation (under it for a BUY, over it for a SELL); ``touch`` counts the level itself."""
    if invalidation_px is None:
        return False
    if side == "BUY":
        return px <= invalidation_px if touch else px < invalidation_px
    return px >= invalidation_px if touch else px > invalidation_px


def extract_frozen_trade_plan_status(item: Any) -> str:
    """Return persisted terminal trade-plan status (TARGET_HIT / INVALIDATED / CLOSED_EARLY) or empty string."""
    if not isinstance(item, Mapping):
        return ""
    raw = clean_upper_scalar(item.get("resolved_plan_status")) or ""
    return raw if raw in TERMINAL_TRADE_PLAN_STATUSES else ""


def evaluate_trade_plan_path_status(
    side: str,
    spot_px: Optional[float],
    invalidation_px: Optional[float],
    target_px: Optional[float],
    *,
    start_ts: float = 0.0,
    end_ts: Optional[float] = None,
    price_bars: Optional[Sequence[Any]] = None,
    is_resting: bool = False,
    check_spot: bool = True,
    invalidation_close_min: Any = 0.0,
    symbol: str = "",
    venue: str = "",
    bar_ts_is_open: Optional[bool] = None,
) -> str:
    """Evaluate chronological trade-plan status over ``(start_ts, end_ts]`` bars before checking live ``spot_px``.

    Prevents already-resolved plans from resurrecting as ``ACTIVE`` after price rebounds back into the
    ``[target_px, invalidation_px]`` band, while avoiding pre-fill wick contamination on bars straddling ``start_ts``.

    With ``invalidation_close_min`` set, a filled plan is invalidated only by a closed bar of that length beyond
    ``invalidation_px`` (the playbook's "stop out on a close"), not by a wick or a tick: the rows are grouped into
    clock-aligned buckets and the last price of a bucket is its close once a later row, or the bar that ends the
    bucket, has arrived. The target stays a touch. Without any price rows the spot decides, as before.
    """
    s_norm = (clean_upper_scalar(side) or "").strip()
    inv = safe_pos_float(invalidation_px, default=None)
    tgt = safe_pos_float(target_px, default=None)
    if s_norm not in ("BUY", "SELL") or (inv is None and tgt is None):
        return "ACTIVE"
    close_sec = (safe_pos_float(invalidation_close_min, default=None) or 0.0) * 60.0
    eff_bar_ts_is_open = (
        bool(symbol or venue) and is_equity_venue_or_suffix(symbol, venue)
        if bar_ts_is_open is None
        else bool(bar_ts_is_open)
    )
    spot_close_min = 0.0
    if price_bars and not is_resting:
        parsed: list[tuple[float, float, float, float, bool]] = []
        for row in price_bars:
            if (bar := _extract_price_bar_ts_hi_lo(row)) is not None:
                parsed.append(bar)
        parsed.sort(key=lambda b: b[0])
        default_open_span = 300.0
        if eff_bar_ts_is_open:
            hl_ts = [b[0] for b in parsed if b[4]]
            hl_diffs = [
                round(hl_ts[k + 1] - hl_ts[k])
                for k in range(len(hl_ts) - 1)
                if 60.0 <= (hl_ts[k + 1] - hl_ts[k]) <= 14400.0
            ]
            if hl_diffs:
                # Use the dominant (most frequent) OHLC bar spacing so a single live partial
                # tail bar (e.g. 67s-90s on Yahoo Finance) or 60s spot tick never corrupts the 5m span.
                counts: dict[int, int] = {}
                for d_s in hl_diffs:
                    counts[d_s] = counts.get(d_s, 0) + 1
                dominant_step = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                default_open_span = dominant_step * 1.0
        last_close_ts = (
            parsed[-1][0] + (default_open_span if (eff_bar_ts_is_open and parsed[-1][4]) else 0.0)
            if parsed
            else 0.0
        )
        stale_ref_ts = end_ts if (end_ts is not None and end_ts > 0.0) else start_ts
        has_fresh_bars = bool(
            parsed
            and not (stale_ref_ts > 0.0 and (stale_ref_ts - last_close_ts) > max(3600.0, close_sec * 4.0))
            and not (
                start_ts > 0.0
                and last_close_ts <= start_ts
                and (end_ts is None or end_ts <= 0.0 or (end_ts - last_close_ts) > max(close_sec, 900.0))
            )
        )
        if has_fresh_bars:
            spot_close_min = close_sec / 60.0
        prev_ts: Optional[float] = None
        bucket: Optional[tuple[int, float, bool]] = None  # (clock bucket, its last price, that row ends the bucket)
        for bt, c_v, hi_v, lo_v, has_hl in parsed:
            if eff_bar_ts_is_open and has_hl:
                # Yahoo Finance US equity 5m bars stamp bar OPEN time (e.g. 14:30 = [14:30, 14:35)),
                # so shift to bar CLOSE time before applying close-boundary bucket math.
                bar_open_ts = bt
                bar_close_ts = bt + default_open_span
            else:
                bar_span = 0.0
                if has_hl:
                    dt_prev = (bt - prev_ts) if (prev_ts is not None and bt > prev_ts) else 300.0
                    bar_span = min(14400.0, max(60.0, dt_prev))
                bar_close_ts = bt
                bar_open_ts = bt - bar_span
            prev_ts = bt
            if start_ts > 0.0 and bar_close_ts <= start_ts:
                continue
            if end_ts is not None and end_ts > 0.0 and bar_close_ts > end_ts:
                break
            use_hl = has_hl and (start_ts <= 0.0 or bar_open_ts >= start_ts)
            eff_hi = hi_v if use_hl else c_v
            eff_lo = lo_v if use_hl else c_v
            if close_sec > 0.0:
                # OHLC bars closing on an exact boundary (e.g. Kraken :15:00.000, shifted Yahoo :45:00) close the
                # bucket that ended at bar_close_ts, matching Binance/Hyperliquid ...999ms timestamps.
                b_key = math.floor((bar_close_ts - 0.001) / close_sec) if has_hl else math.floor(bar_close_ts / close_sec)
                if bucket is not None and b_key > bucket[0] and _is_beyond_invalidation(s_norm, bucket[1], inv):
                    return "INVALIDATED"
                bucket = (b_key, c_v, has_hl and bar_close_ts + 1.0 >= (b_key + 1) * close_sec)
            elif _is_beyond_invalidation(s_norm, eff_lo if s_norm == "BUY" else eff_hi, inv, touch=True):
                return "INVALIDATED"
            if tgt is not None and (eff_hi >= tgt if s_norm == "BUY" else eff_lo <= tgt):
                return "TARGET_HIT"
        if bucket is not None and bucket[2] and _is_beyond_invalidation(s_norm, bucket[1], inv):
            return "INVALIDATED"
    if check_spot:
        return evaluate_trade_plan_status(
            s_norm, spot_px, inv, tgt, is_resting=is_resting, invalidation_close_min=spot_close_min
        )
    return "ACTIVE"


def _is_exitable_position(pos: Mapping[str, Any]) -> bool:
    """True while a position row holds inventory an order could still sell (not flat, not dust under the venue minimum)."""
    if "effective_max_sell_usd" in pos:
        ms_u = safe_pos_float(pos.get("effective_max_sell_usd"), default=0.0) or 0.0
        rms_u = safe_pos_float(pos.get("replace_max_sell_usd"), default=0.0) or 0.0
        if ms_u <= 0.0 and rms_u <= 0.0:
            return False
    held_usd = (safe_float(pos.get("value_usd"), 0.0) or 0.0) + (safe_float(pos.get("locked_base_usd"), 0.0) or 0.0)
    return held_usd >= 5.0


def evaluate_position_stop(
    position: Any,
    *,
    prior_stop: Any = None,
    named_px: Any = None,
    margin_pct: Any = None,
    now_ts: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """The stop a held position carries now (``invalidation_px``, ``set_ts``, ``buy_ts_ms``, ``held_qty``), or None.

    A position the AI did not open has no trade plan, so its stop used to be chosen again every cycle and
    could follow the price down to the bid (ARBUSDC, 8 Dec 2026: 0.1035, 0.0995, 0.1028, 0.1026, then sold at
    the 24h low). The first ``invalidation_px`` a HOLD names for the position (``named_px``) is kept instead,
    and later names are ignored, until the position is flat or rebuilt: a BUY that adds more than the position
    held, so the new lots outweigh the old ones. A smaller add keeps the stop and the record only follows the
    position (``buy_ts_ms``, ``held_qty``): on 9 Dec 2026 a 73 USD tradeall add to a 985 USD ARB position had
    let the stop be named again 90 minutes after the first. A row without a last BUY time or a quantity (a
    failed read) is no evidence of a BUY. A name counts only when it is at least ``margin_pct`` (the venue
    profit margin) under the price: closer is noise, above the price it is a typo.
    """
    if not isinstance(position, Mapping) or not _is_exitable_position(position):
        return None
    buy_ts_ms = safe_nonneg_int(position.get("last_buy_ts_ms"), default=0)
    held_qty = round(
        (safe_pos_float(position.get("free_base"), default=0.0) or 0.0)
        + (safe_pos_float(position.get("locked_base_qty"), default=0.0) or 0.0),
        8,
    )
    if isinstance(prior_stop, Mapping) and safe_pos_float(prior_stop.get("invalidation_px"), default=None) is not None:
        prior_buy_ts_ms = safe_nonneg_int(prior_stop.get("buy_ts_ms"), default=0)
        prior_qty = safe_pos_float(prior_stop.get("held_qty"), default=None)
        bought = buy_ts_ms not in (0, prior_buy_ts_ms)
        # Rebuilt: the lots bought since outweigh what the stop last saw (a record without a quantity predates the rule).
        if not (bought and (prior_qty is None or held_qty - prior_qty > prior_qty)):
            return {**prior_stop, "buy_ts_ms": buy_ts_ms or prior_buy_ts_ms, "held_qty": held_qty or prior_qty}
    px = safe_pos_float(position.get("price"), default=None)
    named = safe_pos_float(named_px, default=None)
    margin = safe_pos_float(margin_pct, default=None)
    if px is None or named is None or margin is None or named > px * (1.0 - margin / 100.0):
        return None
    return {
        "invalidation_px": named,
        "set_ts": round(resolve_now_ts(now_ts), 3),
        "buy_ts_ms": buy_ts_ms,
        "held_qty": held_qty,
    }


def summarize_position_stop_plans(
    position_stops: Any,
    scope: str,
    now_ts: float,
    *,
    tradable_positions: Optional[Sequence[Any]] = None,
    active_plans: Optional[Sequence[Any]] = None,
    price_bars_by_symbol: Optional[Mapping[str, Sequence[Any]]] = None,
    invalidation_close_min: Any = 0.0,
) -> list[dict[str, Any]]:
    """Plan records (``order_state`` HELD) for the stops kept on held positions that have no filled AI BUY plan.

    ``position_stops`` is the ``{"<venue>:<symbol>": stop}`` map of ``evaluate_position_stop``. A stop is judged
    like a filled plan's invalidation, from the moment it was named: with ``invalidation_close_min`` set only a
    closed bar of that length beyond it flags the record INVALIDATED. A stop whose position is flat or was
    rebuilt by a larger BUY is skipped. The records join ``active_ai_trade_plans``, so the prompt line, the delta-gate wake
    on a first INVALIDATED and the long-horizon chart read them as they read a plan.
    """
    if not isinstance(position_stops, Mapping) or not position_stops:
        return []
    eff_now = resolve_now_ts(now_ts)
    close_min = safe_pos_float(invalidation_close_min, default=None)
    records: list[dict[str, Any]] = []
    for pos in tradable_positions or ():
        if not isinstance(pos, Mapping):
            continue
        venue = normalize_venue_name(clean_scalar_str(pos.get("venue")) or "")
        sym = clean_scalar_str(pos.get("symbol")) or ""
        stop = evaluate_position_stop(pos, prior_stop=position_stops.get(f"{venue}:{sym}"))
        if stop is None or not matches_asset_scope(sym, venue, scope):
            continue
        if any(
            isinstance(pl, Mapping)
            and pl.get("side") == "BUY"
            and pl.get("order_state") == "FILLED"
            and symbols_match_intent_scope_and_quote(pl.get("symbol"), sym, venue_a=pl.get("venue"), venue_b=venue)
            for pl in active_plans or ()
        ):
            continue
        inv_px = stop["invalidation_px"]
        set_ts = safe_pos_float(stop.get("set_ts"), default=0.0) or 0.0
        spot_px = safe_pos_float(pos.get("price"), default=None)
        ident = resolve_symbol_identity(sym)
        rec: dict[str, Any] = {
            "venue": venue,
            "symbol": ident.display_symbol if (ident.is_tokenized_equity and ident.display_symbol) else sym,
            "side": "BUY",
            "order_state": "HELD",
            "status": evaluate_trade_plan_path_status(
                "BUY",
                spot_px,
                inv_px,
                None,
                start_ts=set_ts,
                end_ts=eff_now + 60.0,
                price_bars=resolve_symbol_price_bars(price_bars_by_symbol, venue, sym),
                invalidation_close_min=invalidation_close_min,
                symbol=sym,
                venue=venue,
            ),
            "dist_anchor": "spot",
            "invalidation_px": round(inv_px, 6),
        }
        if close_min is not None:
            rec["invalidation_close_min"] = close_min
        if (entry_px := safe_pos_float(pos.get("last_buy_px"), default=None)) is not None:
            rec["entry_px"] = round(entry_px, 6)
        if spot_px is not None:
            rec["spot_px"] = round(spot_px, 6)
            rec["invalidation_dist_pct"] = round(((inv_px - spot_px) / spot_px) * 100.0, 2)
        if 0.0 < set_ts <= eff_now:
            rec["age_h"] = round((eff_now - set_ts) / 3600.0, 1)
        records.append(rec)
    return records


def summarize_active_ai_trade_plans(
    intents_data: list[dict[str, Any]],
    scope: str,
    now_ts: float,
    extract_notional_fn: Callable[..., Any],
    *,
    tradable_positions: Optional[list[dict[str, Any]]] = None,
    prices_and_trends: Optional[dict[str, Any]] = None,
    recent_orders: Optional[dict[str, Any]] = None,
    open_orders: Optional[list[dict[str, Any]]] = None,
    verified_open_venues: Optional[set[str]] = None,
    verified_open_symbols: Optional[Any] = None,
    price_bars_by_symbol: Optional[Mapping[str, Sequence[Any]]] = None,
    max_age_days: float = 14.0,
    invalidation_close_min: Any = 0.0,
) -> list[dict[str, Any]]:
    """Build compact persistent exit/invalidation memory for active executed/resting AI trade plans.

    Retains at most one latest active plan per ``(venue, symbol)``, clearing superseded plans on
    newer AI actions or exited spot positions so structured exit memory survives ``/compact``.
    ``invalidation_close_min`` is the bar whose close invalidates a filled plan (0 = a touch does); each filled
    plan record carries it so the readers of the snapshot judge the spot by the same rule.
    """
    scoped_intents = _filter_intents_by_scope(intents_data, scope)
    if not scoped_intents:
        return []

    eff_now = resolve_now_ts(now_ts)
    max_age_sec = max(0.0, safe_pos_float(max_age_days, default=14.0) or 14.0) * 86400.0
    pos_list = tradable_positions if isinstance(tradable_positions, list) else []
    pt_map = prices_and_trends if isinstance(prices_and_trends, dict) else {}

    def _find_matching_position(ven: str, sym: str) -> Optional[dict[str, Any]]:
        for p in pos_list:
            if not isinstance(p, dict):
                continue
            if symbols_match_intent_scope_and_quote(p.get("symbol"), sym, venue_a=p.get("venue"), venue_b=ven):
                return p
        return None

    def _resolve_spot_px(ven: str, sym: str, pos_hit: Optional[dict[str, Any]]) -> Optional[float]:
        if isinstance(pos_hit, dict):
            if (p_px := safe_pos_float(pos_hit.get("price"), default=None)) is not None:
                return p_px
        if pt_map:
            for cand in scoped_cache_symbol_variants(
                sym, venue=ven, quote_isolated=True, include_original=True, include_base=True
            ):
                pinfo = casefold_get(pt_map, cand)
                if isinstance(pinfo, dict):
                    if (c_px := safe_pos_float(pinfo.get("price"), default=None)) is not None:
                        return c_px
        return None

    plans_rev: list[dict[str, Any]] = []
    seen_inst_keys: set[tuple[str, str, tuple[str, ...]]] = set()
    seen_resting_keys: set[tuple[str, str, tuple[str, ...], str, str]] = set()
    seen_resting_buy_inst_keys: set[tuple[str, str, tuple[str, ...]]] = set()
    ro_map = recent_orders if isinstance(recent_orders, dict) else {}

    def _has_newer_buy_fill(ven: str, sym_s: str, after_ts: float) -> bool:
        if not ro_map or after_ts <= 0.0:
            return False
        v_norm = normalize_venue_name(ven)
        is_eq = is_equity_venue_or_suffix(sym_s, v_norm)
        raw_cands = (sym_s, *cache_symbol_variants(sym_s, include_base=True))
        sym_cands = filter_candidates_by_asset_class(raw_cands, is_equity=is_eq)
        key_cands = (*(f"{v_norm}:{cand}" for cand in sym_cands), *sym_cands) if v_norm else tuple(sym_cands)
        for key_cand in key_cands:
            ro_entry = casefold_get(ro_map, key_cand)
            if not isinstance(ro_entry, dict):
                continue
            if (
                ":" not in key_cand
                and v_norm
                and ro_entry.get("venue")
                and normalize_venue_name(ro_entry.get("venue")) != v_norm
            ):
                continue
            lb_entry = ro_entry.get("last_buy")
            if not isinstance(lb_entry, dict):
                continue
            lb_ts_s = _parse_pos_epoch_s(lb_entry.get("ts_ms")) or _parse_pos_epoch_s(lb_entry.get("ts"))
            if lb_ts_s is not None and after_ts + 1.0 < lb_ts_s <= eff_now + 60.0:
                return True
        return False
    _non_active_exec_statuses = (
        "CANCELED",
        "CANCELLED",
        "EXPIRED",
        "CANCELED_OR_EXPIRED",
        "FAILED",
        "REJECTED",
        "BLOCKED_BY_GUARD",
        "SUBMIT_UNKNOWN",
        "SKIPPED_DUPLICATE_OPEN_ORDER",
    )

    for i in reversed(scoped_intents):
        if not isinstance(i, dict):
            continue
        if (clean_upper_scalar(i.get("status")) or "") != "EXECUTED":
            continue
        det = _resolve_intent_execution_details(
            i,
            eff_now,
            extract_notional_fn,
            recent_orders=recent_orders,
            open_orders=open_orders,
            verified_open_venues=verified_open_venues,
            verified_open_symbols=verified_open_symbols,
        )
        side = det.get("side") or ""
        if side not in ("BUY", "SELL"):
            continue
        filled_q = safe_pos_float(det.get("filled_qty"), default=0.0) or 0.0
        if det.get("exec_status") in _non_active_exec_statuses and filled_q <= 0.0:
            continue
        venue = det.get("venue") or ""
        sym = det.get("symbol") or ""
        v_k, b_k, q_k, _ = _intent_venue_symbol_side_key(venue, sym, side)
        inst_key = (v_k, b_k, q_k)
        is_resting = _is_open_resting_detail(det)
        if not is_resting:
            if inst_key in seen_inst_keys:
                continue
            seen_inst_keys.add(inst_key)

        eff_ts = safe_pos_float(det.get("fill_ts_val"), default=None) or safe_pos_float(det.get("ts_val"), default=0.0) or 0.0
        if max_age_sec > 0.0 and eff_ts > 0.0 and (eff_now - eff_ts) > max_age_sec:
            continue

        entry_px = (
            safe_pos_float(det.get("fill_px"), default=None)
            or safe_pos_float(det.get("limit_px"), default=None)
            or safe_pos_float(det.get("ref_px"), default=None)
        )
        if is_resting:
            rest_oid = str(det.get("order_id") or "") or (f"{round(entry_px, 6)}" if entry_px is not None else "")
            rest_key = (v_k, b_k, q_k, side, rest_oid)
            if rest_key in seen_resting_keys:
                continue
            seen_resting_keys.add(rest_key)
        inv_px, tgt_px = extract_intent_trade_plan_levels(i, side=side, ref_price=entry_px)
        if inv_px is None and tgt_px is None:
            continue

        pos_hit = _find_matching_position(venue, sym)
        if side == "BUY" and not is_resting and isinstance(pos_hit, dict) and not _is_exitable_position(pos_hit):
            continue
        if side == "SELL" and not is_resting:
            # On spot-only venues, a FILLED SELL exits long inventory into cash and holds zero directional risk.
            continue
        if side == "BUY" and is_resting:
            seen_resting_buy_inst_keys.add(inst_key)

        spot_px = _resolve_spot_px(venue, sym, pos_hit)
        frozen_st = "" if is_resting else extract_frozen_trade_plan_status(i)
        if frozen_st == "CLOSED_EARLY":
            continue
        if frozen_st in ("TARGET_HIT", "INVALIDATED"):
            status = frozen_st
        else:
            sym_bars = resolve_symbol_price_bars(price_bars_by_symbol, venue, sym)
            status = evaluate_trade_plan_path_status(
                side,
                spot_px,
                inv_px,
                tgt_px,
                start_ts=eff_ts,
                end_ts=eff_now + 60.0,
                price_bars=sym_bars,
                is_resting=is_resting,
                invalidation_close_min=invalidation_close_min,
                symbol=sym,
                venue=venue,
            )
        if (
            side == "SELL"
            and not is_resting
            and status in ("TARGET_HIT", "INVALIDATED")
            and eff_ts > 0.0
            and (eff_now - eff_ts) > 86400.0
        ):
            continue
        ident = resolve_symbol_identity(sym)
        disp_sym = ident.display_symbol if (ident.is_tokenized_equity and ident.display_symbol) else sym
        is_limit_anchor = bool(is_resting and entry_px is not None and entry_px > 0.0)
        dist_anchor = (
            entry_px
            if is_limit_anchor
            else (spot_px if (spot_px is not None and spot_px > 0.0) else entry_px)
        )

        plan_rec: dict[str, Any] = {
            "venue": venue,
            "symbol": disp_sym,
            "side": side,
            "order_state": "RESTING" if is_resting else "FILLED",
            "status": status,
            "dist_anchor": "limit" if is_limit_anchor else "spot",
        }
        if is_resting and det.get("order_id"):
            plan_rec["order_id"] = str(det["order_id"])
        if not is_resting and (close_min := safe_pos_float(invalidation_close_min, default=None)) is not None:
            plan_rec["invalidation_close_min"] = close_min
        if entry_px is not None:
            plan_rec["entry_px"] = round(entry_px, 6)
        if spot_px is not None:
            plan_rec["spot_px"] = round(spot_px, 6)
        if tgt_px is not None:
            plan_rec["target_px"] = round(tgt_px, 6)
            if dist_anchor is not None and dist_anchor > 0.0:
                plan_rec["target_dist_pct"] = round(((tgt_px - dist_anchor) / dist_anchor) * 100.0, 2)
        if inv_px is not None:
            plan_rec["invalidation_px"] = round(inv_px, 6)
            if dist_anchor is not None and dist_anchor > 0.0:
                plan_rec["invalidation_dist_pct"] = round(((inv_px - dist_anchor) / dist_anchor) * 100.0, 2)
        if eff_ts > 0.0 and eff_now >= eff_ts:
            plan_rec["age_h"] = round((eff_now - eff_ts) / 3600.0, 1)
        plans_rev.append(plan_rec)

    return list(reversed(plans_rev))


def compute_order_plan_rr(
    entry_px: Any,
    side: Any,
    target_px: Any,
    invalidation_px: Any,
) -> Optional[float]:
    """Compute gross reward-to-risk ratio from entry_px to target_px vs invalidation_px symmetrically."""
    e_px = safe_pos_float(entry_px, default=None)
    t_px = safe_pos_float(target_px, default=None)
    i_px = safe_pos_float(invalidation_px, default=None)
    if e_px is None or t_px is None or i_px is None:
        return None
    side_u = str(side or "").strip().upper()
    if side_u == "BUY":
        reward = t_px - e_px
        risk = e_px - i_px
    elif side_u == "SELL":
        reward = e_px - t_px
        risk = i_px - e_px
    else:
        return None
    if risk <= 0.0:
        return None
    if reward <= 0.0:
        return 0.0
    return reward / risk


def match_open_order_resting_plan(
    order: Mapping[str, Any],
    active_plans: Optional[Sequence[Mapping[str, Any]]],
    *,
    used_plan_indices: Optional[set[int]] = None,
    max_rel_diff: float = 0.05,
) -> tuple[Optional[int], Optional[Mapping[str, Any]]]:
    """Match a resting exchange open order to its active RESTING AI trade plan by order_id or venue/symbol/side/price."""
    if not isinstance(order, Mapping) or not active_plans:
        return None, None
    if str(order.get("actor") or "").strip().upper() == "BOT":
        return None, None
    o_ven = str(order.get("venue") or "").strip().lower()
    o_sym = str(order.get("symbol") or "").strip().upper()
    o_side = str(order.get("side") or "").strip().upper()
    o_oid = clean_order_id(order.get("order_id") or order.get("orderId"))
    o_px = safe_pos_float(order.get("price"), default=None)
    best_idx: Optional[int] = None
    best_diff = math.inf
    for p_idx, pl in enumerate(active_plans):
        if (used_plan_indices is not None and p_idx in used_plan_indices) or not isinstance(pl, Mapping):
            continue
        if str(pl.get("order_state") or "").strip().upper() != "RESTING":
            continue
        if (
            str(pl.get("venue") or "").strip().lower() != o_ven
            or str(pl.get("symbol") or "").strip().upper() != o_sym
            or str(pl.get("side") or "").strip().upper() != o_side
        ):
            continue
        p_oid = clean_order_id(pl.get("order_id"))
        if o_oid and p_oid:
            if o_oid == p_oid:
                return p_idx, pl
            continue
        p_epx = safe_pos_float(pl.get("entry_px"), default=None)
        diff = abs(p_epx - o_px) / max(o_px, 1e-12) if (p_epx is not None and o_px is not None) else 0.0
        if diff < best_diff:
            best_diff = diff
            best_idx = p_idx
    if best_idx is not None and best_diff <= max_rel_diff:
        return best_idx, active_plans[best_idx]
    return None, None


def evaluate_open_order_front_run_rr(
    order: Mapping[str, Any],
    active_plans: Optional[Sequence[Mapping[str, Any]]],
    *,
    used_plan_indices: Optional[set[int]] = None,
    min_target_rr: float = DEFAULT_MIN_TARGET_RR,
) -> tuple[bool, Optional[float]]:
    """Evaluate whether an open order's recommended front-run price satisfies its linked plan's min R:R."""
    fr_px = safe_pos_float(order.get("recommended_front_run_px"), default=None) if isinstance(order, Mapping) else None
    if fr_px is None:
        return False, None
    p_idx, linked_pl = match_open_order_resting_plan(
        order, active_plans, used_plan_indices=used_plan_indices
    )
    if p_idx is not None and used_plan_indices is not None:
        used_plan_indices.add(p_idx)
    if linked_pl is None:
        return True, None
    t_px = safe_pos_float(linked_pl.get("target_px"), default=None)
    i_px = safe_pos_float(linked_pl.get("invalidation_px"), default=None)
    if t_px is None or i_px is None:
        return True, None
    rr_fr = compute_order_plan_rr(fr_px, order.get("side"), t_px, i_px)
    eff_min_rr = max(0.0, safe_float(min_target_rr, default=DEFAULT_MIN_TARGET_RR) or 0.0)
    if rr_fr is None:
        return False, None
    return (eff_min_rr <= 0.0 or rr_fr >= eff_min_rr), rr_fr


__all__ = [
    "CONFIRMED_FILL_EXEC_STATUSES",
    "EXEC_EVENT_TS_KEYS",
    "TERMINAL_TRADE_PLAN_STATUSES",
    "WAKEUP_EXEC_EVENT_STATUSES",
    "_attach_intent_age_fields",
    "_filter_intents_by_scope",
    "_is_open_resting_detail",
    "_resolve_executed_open_resting_detail",
    "_resolve_intent_execution_details",
    "build_last_cycle_execution_status",
    "compute_order_plan_rr",
    "evaluate_open_order_front_run_rr",
    "evaluate_position_stop",
    "evaluate_trade_plan_path_status",
    "evaluate_trade_plan_status",
    "extract_frozen_trade_plan_status",
    "extract_latest_execution_event_ts",
    "match_open_order_resting_plan",
    "normalize_recent_order_entry_key",
    "resolve_symbol_price_bars",
    "summarize_active_ai_trade_plans",
    "summarize_position_stop_plans",
    "summarize_recent_ai_intents",
]
