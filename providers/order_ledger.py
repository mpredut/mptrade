"""Cross-venue, file-based Order Ledger SSoT core (event journal, state machine, passive tail-overlay reader).

Strict Separation of Concerns (SoC):
- Internal operational memory of local order decisions, intents, submits, cancels, and reconciled transitions.
- Zero exchange network I/O and zero dependency on ``cacheManager``/``cacheaccount``.
- Multi-producer callers append compact JSONL lines via ``OrderLedgerWriter`` (``O_APPEND`` + ``flock``).
- Single-writer reconciliation against ``CacheOrderOpenManager`` and ``CacheOrderFilledManager`` lives in
  ``order_ledger_reconciler_worker.py`` (``OrderLedgerReconciler``), which publishes ``orders_active.json``
  and archives terminal rows into ``orders_closed_YYYY-MM.jsonl``.
- Passive readers use ``OrderLedgerReader`` (``orders_active.json`` + in-RAM tail replay after ``journal_cursor``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import os
import threading
from typing import Any, Optional, Sequence

from botcore import (
    StringEnum,
    _parse_bool_flag,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_id,
    normalize_side,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    sanitize_identifier,
)
from cachepaths import (
    ORDER_LEDGER_CLOSED_PREFIX,
    ORDER_LEDGER_EVENTS_PREFIX,
    clean_symbol_key,
    get_cachedb_dir,
    normalize_venue_name,
    order_ledger_active_path,
    order_ledger_closed_path,
    order_ledger_events_path,
    resolve_cachedb_filepath,
)
from instrument_registry import canonical_balance_asset_key, canonical_display_symbol
from providers.order_id_context import (
    all_correlatable_client_order_ids,
    derive_venue_128bit_client_order_id,
    extract_client_order_id,
    resolve_order_origin,
    resolve_order_owner,
)
from providers.order_status_ssot import (
    FILL_COMPLETE_QTY_RATIO,
    TERMINAL_AUDIT_VENUE_STATUSES,
    classify_order_evidence_state,
    classify_terminal_non_fill_bucket,
    is_open_working_status,
    is_terminal_non_fill_venue_status,
)
from state_io import (
    append_jsonl_record,
    read_jsonl_dicts,
    read_jsonl_dicts_from_offset,
)
from state_stores.orders_active import OrdersActiveStore

ORDER_LEDGER_SCHEMA_VERSION = 1
_EVENT_WRITE_LOCK = threading.Lock()
_GENERIC_WRAPPER_OWNERS = frozenset({
    "unspecified",
    "unknown",
    "market_api",
    "market_api_py",
    "instrument",
    "instrument_py",
    "strategy_executor",
    "strategy_executor_py",
    "order_retry_worker",
    "order_retry_worker_py",
})


class OrderLedgerState(StringEnum):
    """Canonical state-machine states for an order tracked in the global cross-venue ledger."""

    INTENT = "INTENT"
    SUBMITTED = "SUBMITTED"
    SUBMIT_UNKNOWN = "SUBMIT_UNKNOWN"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    CANCELING = "CANCELING"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    EXPIRED = "EXPIRED"
    REJECTED = "REJECTED"
    REPLACED = "REPLACED"
    FAILED = "FAILED"


ACTIVE_LEDGER_STATES: frozenset[str] = frozenset({
    OrderLedgerState.INTENT.value,
    OrderLedgerState.SUBMITTED.value,
    OrderLedgerState.SUBMIT_UNKNOWN.value,
    OrderLedgerState.OPEN.value,
    OrderLedgerState.PARTIAL.value,
    OrderLedgerState.CANCELING.value,
})
TERMINAL_LEDGER_STATES: frozenset[str] = frozenset({
    OrderLedgerState.FILLED.value,
    OrderLedgerState.CANCELED.value,
    OrderLedgerState.EXPIRED.value,
    OrderLedgerState.REJECTED.value,
    OrderLedgerState.REPLACED.value,
    OrderLedgerState.FAILED.value,
})


class OrderEventType(StringEnum):
    """Immutable transition events appended to ``order_events_YYYY-MM-DD.jsonl``."""

    INTENT = "INTENT"
    GUARD_BLOCKED = "GUARD_BLOCKED"
    SCALED = "SCALED"
    SUBMITTED = "SUBMITTED"
    ACKED = "ACKED"
    SUBMIT_REFUSED = "SUBMIT_REFUSED"
    SUBMIT_UNKNOWN = "SUBMIT_UNKNOWN"
    CANCEL_REQ = "CANCEL_REQ"
    CANCEL_ACK = "CANCEL_ACK"
    CANCEL_FAILED = "CANCEL_FAILED"
    STATUS = "STATUS"
    RECOVERED = "RECOVERED"
    RECONCILED_OPEN = "RECONCILED_OPEN"
    RECONCILED_PARTIAL = "RECONCILED_PARTIAL"
    RECONCILED_FILLED = "RECONCILED_FILLED"
    RECONCILED_CANCELED = "RECONCILED_CANCELED"
    RECONCILED_EXPIRED = "RECONCILED_EXPIRED"
    RECONCILED_FAILED = "RECONCILED_FAILED"
    ORPHAN_ADOPTED = "ORPHAN_ADOPTED"


_AUDIT_EVENT_TO_LEDGER_EVENT: dict[str, str] = {
    "submit_requested": OrderEventType.SUBMITTED.value,
    "submit_accepted": OrderEventType.ACKED.value,
    "submit_refused": OrderEventType.SUBMIT_REFUSED.value,
    "submit_rejected": OrderEventType.SUBMIT_REFUSED.value,
    "submit_unknown": OrderEventType.SUBMIT_UNKNOWN.value,
    "submit_ambiguous": OrderEventType.SUBMIT_UNKNOWN.value,
    "submit_scaled": OrderEventType.SCALED.value,
    "cancel_requested": OrderEventType.CANCEL_REQ.value,
    "cancel_accepted": OrderEventType.CANCEL_ACK.value,
    "cancel_rejected": OrderEventType.CANCEL_FAILED.value,
    "order_status": OrderEventType.STATUS.value,
    "order_terminal": OrderEventType.STATUS.value,
    "order_terminal_retry": OrderEventType.STATUS.value,
    "order_recovered": OrderEventType.RECOVERED.value,
    "order_reconciled": OrderEventType.RECOVERED.value,
    "retry_giveup": OrderEventType.RECONCILED_EXPIRED.value,
}
_DIRECT_TERMINAL_EVENTS: dict[str, str] = {
    OrderEventType.SUBMIT_REFUSED.value: OrderLedgerState.REJECTED.value,
    OrderEventType.CANCEL_REQ.value: OrderLedgerState.CANCELING.value,
    OrderEventType.CANCEL_ACK.value: OrderLedgerState.CANCELED.value,
    OrderEventType.RECONCILED_FILLED.value: OrderLedgerState.FILLED.value,
    OrderEventType.RECONCILED_CANCELED.value: OrderLedgerState.CANCELED.value,
    OrderEventType.RECONCILED_EXPIRED.value: OrderLedgerState.EXPIRED.value,
    OrderEventType.RECONCILED_FAILED.value: OrderLedgerState.FAILED.value,
}
_SUBMISSION_PROOF_EVENTS: frozenset[str] = frozenset({
    OrderEventType.SUBMITTED.value,
    OrderEventType.ACKED.value,
    OrderEventType.SUBMIT_REFUSED.value,
    OrderEventType.SUBMIT_UNKNOWN.value,
    OrderEventType.CANCEL_REQ.value,
    OrderEventType.CANCEL_ACK.value,
    OrderEventType.STATUS.value,
    OrderEventType.RECOVERED.value,
    OrderEventType.RECONCILED_OPEN.value,
    OrderEventType.RECONCILED_PARTIAL.value,
    OrderEventType.RECONCILED_FILLED.value,
    OrderEventType.ORPHAN_ADOPTED.value,
})
_TRAILING_NON_NEW_EVENTS: frozenset[str] = frozenset({
    OrderEventType.ACKED.value,
    OrderEventType.SUBMIT_UNKNOWN.value,
    OrderEventType.STATUS.value,
    OrderEventType.CANCEL_REQ.value,
    OrderEventType.CANCEL_ACK.value,
    OrderEventType.CANCEL_FAILED.value,
    OrderEventType.RECOVERED.value,
})


_LOCAL_PRESUBMIT_EXACT_REASONS: frozenset[str] = frozenset({
    "market_closed",
    "invalid_side",
    "invalid_price",
    "invalid_qty",
    "invalid_price_or_qty",
    "zero_qty",
})
_LOCAL_PRESUBMIT_REFUSAL_TOKENS: tuple[str, ...] = (
    "defer_wait",
    "trend_deferred",
    "daily_limit",
    "profit_guard",
    "hard_veto",
    "kalman_gate_",
    "downscaled_to_zero",
    "downscaled_below_min_",
    "insufficient_funds",
    "balance_unavailable",
    "policy_unavailable",
    "market_price_unavailable",
    "history_unavailable",
    "retry_price_unfavorable",
    "qty_zero",
    "aborted_by_caller",
    "pre_submit_",
    "producer_claim_lost",
    "durable_qty_sync_failed",
    "replace_not_attempted",
    "replace_cancel_only",
    "cooldown",
    "wait_for_trend",
    "circuit_breaker",
    "trading_disabled",
    "execution_disabled",
    "execution_gate_unavailable",
    "guard",
    "shadow",
    "deferred",
    "account_cache_",
    "weight_policy_",
    "below_min_notional",
    "recent_transaction",
    "filter_lot_size",
    "filter_refused",
    "filter_unavailable",
    "symbol_rules_unavailable",
    "invalid_order_parameters",
    "trade_stats",
    "opposing_cancel",
    "opposing_order_discovery",
    "real execution is disabled",
    "sell-only via spot api",
    "invalid side",
    "invalid_retry_price_constraint",
    "cache_permit",
    "insufficient-free-for-stocks-buy",
    "no_free_balance",
    "no_free_cash",
)


def _is_local_presubmit_refusal(reason: object) -> bool:
    txt = (clean_scalar_str(reason) or "").lower()
    return bool(txt) and (
        txt in _LOCAL_PRESUBMIT_EXACT_REASONS
        or any(tok in txt for tok in _LOCAL_PRESUBMIT_REFUSAL_TOKENS)
    )


def closed_order_tokens(
    venue: object,
    *,
    symbol: object = None,
    vid: object = None,
    iid: object = None,
    cid: object = None,
) -> list[str]:
    """Return normalized deduplication tokens for a closed order across ``(venue, sym, vid)``, ``iid``, and ``cid``."""
    v_norm = _norm_venue(venue)
    s_lc = _norm_symbol(symbol, venue=v_norm).lower() if symbol else ""
    tokens: list[str] = []
    if vid_c := clean_order_id(vid):
        tokens.append(f"{v_norm}:{s_lc}:vid:{vid_c.lower()}" if s_lc else f"{v_norm}:vid:{vid_c.lower()}")
    if iid_c := clean_order_id(iid):
        tokens.append(f"{v_norm}:iid:{iid_c.lower()}")
    if cid_c := clean_order_id(cid):
        for tok in _correlatable_id_set(cid_c):
            tokens.append(f"{v_norm}:cid:{tok}")
    return tokens


def utc_day_for_ts(ts: float) -> str:
    """Return UTC calendar day ``YYYY-MM-DD`` for epoch timestamp ``ts``."""
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def utc_month_for_ts(ts: float) -> str:
    """Return UTC calendar month ``YYYY-MM`` for epoch timestamp ``ts``."""
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m")


def _norm_venue(raw_venue: object) -> str:
    if norm := normalize_venue_name(raw_venue):
        return norm
    clean = clean_scalar_str(raw_venue)
    return clean.lower() if clean else "unknown"


def _norm_symbol(raw_symbol: object, *, venue: object = None) -> str:
    if raw_symbol is None or isinstance(raw_symbol, bool):
        return ""
    return canonical_display_symbol(raw_symbol, venue=venue) or clean_symbol_key(raw_symbol)


def _norm_owner(owner: object = None, *, cid: Optional[str] = None) -> Optional[str]:
    cid_owner: Optional[str] = None
    if cid:
        inferred = resolve_order_owner(cid)
        if inferred and inferred not in ("unspecified", "unknown") and not inferred.startswith("alt:"):
            cid_owner = inferred
    clean = clean_scalar_str(owner)
    if clean:
        norm = sanitize_identifier(clean, default="", sep="_", allow_dots_hyphens=False, strip_chars="_").lower()
        if norm and not norm.startswith("alt_"):
            if norm not in _GENERIC_WRAPPER_OWNERS:
                return norm
            if cid_owner:
                return cid_owner
            return None if norm in ("unspecified", "unknown") else norm
    return cid_owner


def _norm_order_type(order_type: object = None, *, market: Any = None) -> Optional[str]:
    if _parse_bool_flag(market, False):
        return "MARKET"
    clean = clean_upper_scalar(order_type)
    if clean and clean not in {"BUY", "SELL", "B", "S"}:
        return clean
    return "LIMIT" if market is False else None


def _clean_reason(raw: object) -> Optional[str]:
    clean = clean_scalar_str(raw)
    return clean[:240] if clean else None


def build_order_event(
    ev: str | OrderEventType,
    *,
    venue: object,
    symbol: object,
    ts: Optional[float] = None,
    owner: object = None,
    side: object = None,
    order_type: object = None,
    market: Any = None,
    qty: Any = None,
    px: Any = None,
    fq: Any = None,
    avg_px: Any = None,
    fee: Any = None,
    fee_asset: object = None,
    scale: Any = None,
    iid: object = None,
    cid: object = None,
    vid: object = None,
    kind: object = None,
    vst: object = None,
    reason: object = None,
    deferred: Optional[bool] = None,
    retry: Optional[bool] = None,
    src: object = None,
    key: object = None,
) -> dict[str, Any]:
    """Construct a compact, canonical order-ledger event dict omitting empty/None fields."""
    v_str = _norm_venue(venue)
    cid_clean = clean_order_id(cid)
    payload: dict[str, Any] = {
        "ts": round(resolve_now_ts(ts), 3),
        "ev": str(ev.value if isinstance(ev, OrderEventType) else ev).strip().upper(),
        "v": v_str,
        "sym": _norm_symbol(symbol, venue=v_str),
    }
    optional_str = (
        ("owner", _norm_owner(owner, cid=cid_clean)),
        ("side", normalize_side(side)),
        ("type", _norm_order_type(order_type, market=market)),
        ("fee_asset", canonical_balance_asset_key(fee_asset, venue=v_str) or None),
        ("iid", clean_order_id(iid)),
        ("cid", cid_clean),
        ("vid", clean_order_id(vid)),
        ("kind", clean_scalar_str(kind)),
        ("vst", clean_upper_scalar(vst)),
        ("reason", _clean_reason(reason)),
        ("src", clean_scalar_str(src)),
        ("key", clean_scalar_str(key)),
    )
    for k, val in optional_str:
        if val:
            payload[k] = val
    for k, raw, digits in (("qty", qty, 8), ("px", px, 8), ("avg_px", avg_px, 8), ("scale", scale, 6)):
        if (val_f := safe_pos_float(raw, default=None)) is not None:
            payload[k] = round(val_f, digits)
    for k, raw in (("fq", fq), ("fee", fee)):
        if (val_f := safe_nonneg_float(raw, default=None)) is not None and val_f > 0.0:
            payload[k] = round(val_f, 8)
    if deferred is not None:
        payload["deferred"] = _parse_bool_flag(deferred, False)
    if retry is not None and _parse_bool_flag(retry, False):
        payload["retry"] = True
    return payload


def _canonical_order_key(
    venue: str,
    *,
    symbol: Optional[str] = None,
    iid: Optional[str] = None,
    cid: Optional[str] = None,
    vid: Optional[str] = None,
    ts: float = 0.0,
) -> str:
    if iid:
        return f"{venue}:iid:{iid}"
    if cid:
        return f"{venue}:cid:{cid}"
    if vid:
        sym_part = _norm_symbol(symbol, venue=venue) if symbol else ""
        return f"{venue}:{sym_part}:vid:{vid}" if sym_part else f"{venue}:vid:{vid}"
    return f"{venue}:anon:{safe_nonneg_int(ts * 1000.0, default=0) or 0}"


def _correlatable_id_set(*cands: Any) -> set[str]:
    out: set[str] = set()
    for raw in cands:
        if clean := clean_order_id(raw):
            out.add(clean.lower())
            out.update(all_correlatable_client_order_ids(clean))
    return out


def match_active_order_key(
    orders: dict[str, dict[str, Any]],
    venue: str,
    *,
    symbol: Optional[str] = None,
    iid: Optional[str] = None,
    cid: Optional[str] = None,
    vid: Optional[str] = None,
) -> Optional[str]:
    """Find the existing active-order key on ``venue`` matching ``(symbol, vid)``, correlatable ``cid``, or ``iid``."""
    v_norm = _norm_venue(venue)
    s_norm = _norm_symbol(symbol, venue=v_norm).lower() if symbol else ""
    q_vid = vid_c.lower() if (vid_c := clean_order_id(vid)) else ""
    q_iid = iid_c.lower() if (iid_c := clean_order_id(iid)) else ""
    q_cids = _correlatable_id_set(cid, iid)
    if not (q_vid or q_iid or q_cids):
        return None

    cid_match: Optional[str] = None
    iid_match: Optional[str] = None
    for key, rec in orders.items():
        if not isinstance(rec, dict) or _norm_venue(rec.get("v")) != v_norm:
            continue
        r_sym = _norm_symbol(rec.get("sym"), venue=v_norm).lower()
        sym_ok = not s_norm or not r_sym or s_norm == r_sym
        r_vid = clean_order_id(rec.get("vid"))
        if q_vid and r_vid and q_vid == r_vid.lower() and sym_ok:
            return key
        if cid_match is None and q_cids and sym_ok and (q_cids & _correlatable_id_set(rec.get("cid"), rec.get("iid"))):
            cid_match = key
        r_iid = clean_order_id(rec.get("iid"))
        if iid_match is None and q_iid and r_iid and q_iid == r_iid.lower():
            iid_match = key
    return cid_match or iid_match


def _merge_records(primary: dict[str, Any], secondary: dict[str, Any]) -> dict[str, Any]:
    merged = dict(primary)
    for field in ("iid", "cid", "vid", "owner", "side", "type", "kind", "sym", "fee_asset", "reason", "vst", "qty", "px", "avg_px", "fee"):
        if not merged.get(field) and secondary.get(field):
            merged[field] = secondary[field]
    p_c, s_c = safe_pos_float(merged.get("created_ts"), default=None), safe_pos_float(secondary.get("created_ts"), default=None)
    if s_c is not None and (p_c is None or s_c < p_c):
        merged["created_ts"] = s_c
    merged["updated_ts"] = max(
        safe_pos_float(merged.get("updated_ts"), default=0.0) or 0.0,
        safe_pos_float(secondary.get("updated_ts"), default=0.0) or 0.0,
    )
    max_fq = max(safe_nonneg_float(merged.get("fq"), default=0.0) or 0.0, safe_nonneg_float(secondary.get("fq"), default=0.0) or 0.0)
    if max_fq > 0.0:
        merged["fq"] = round(max_fq, 8)
    merged["events"] = (safe_nonneg_int(merged.get("events"), default=0) or 0) + (safe_nonneg_int(secondary.get("events"), default=0) or 0)
    return merged


def _classify_venue_status_transition(
    vst: Optional[str], *, fq: float, req_qty: Optional[float], current_state: str
) -> Optional[str]:
    classified = classify_order_evidence_state(
        vst,
        filled_qty=fq,
        req_qty=req_qty,
        require_qty_match_for_filled=False,
        collapse_cancel_variants=False,
        default_unqualified_state=None,
    )
    if classified in {OrderLedgerState.OPEN.value, OrderLedgerState.PARTIAL.value} and current_state == OrderLedgerState.CANCELING.value:
        return OrderLedgerState.CANCELING.value
    return classified


def classify_fill_evidence_state(
    fill_row: dict[str, Any],
    *,
    req_qty: Optional[float],
    resting_now: bool,
    order_created_ts: float = 0.0,
    snapshot_verified_ts: float = 0.0,
) -> str:
    """Single-place classification of venue fill evidence using executed qty, requested qty, and status.

    Returns one of ``OrderLedgerState`` values: ``FILLED``, ``CANCELED``, ``EXPIRED``, ``PARTIAL``, or ``OPEN``.
    A strictly partial fill (``fill_qty < req_qty``) is never archived as full ``FILLED`` even if a
    legacy cache row carried ``status="FILLED"`` and no open-order snapshot is present.
    """
    _ = (resting_now, order_created_ts, snapshot_verified_ts)
    fill_qty = safe_pos_float(fill_row.get("quantity") or fill_row.get("qty"), default=0.0) or 0.0
    classified = classify_order_evidence_state(
        fill_row.get("status"),
        filled_qty=fill_qty,
        req_qty=req_qty,
        require_qty_match_for_filled=True,
        collapse_cancel_variants=True,
        default_unqualified_state=OrderLedgerState.PARTIAL.value,
    )
    return classified or OrderLedgerState.PARTIAL.value


def resolve_late_closed_event_state(
    event: dict[str, Any],
    ev: str,
    *,
    ev_toks: Sequence[str],
    recently_closed: dict[str, float],
) -> Optional[str]:
    """Decide whether trailing evidence for an already-closed order should supersede its closed archive.

    Returns a guaranteed-terminal ``OrderLedgerState`` value to archive without resurrecting the order
    into active ``orders``, or ``None`` when the trailing event must be suppressed.
    """
    if any(f"filled:{tok}" in recently_closed for tok in ev_toks):
        return None
    ev_fq = safe_nonneg_float(event.get("fq"), default=0.0) or 0.0
    ev_qty = safe_pos_float(event.get("qty"), default=None)
    qty_strictly_partial = ev_fq > 0.0 and ev_qty is not None and ev_fq < ev_qty * FILL_COMPLETE_QTY_RATIO
    if ev == OrderEventType.RECONCILED_PARTIAL.value:
        cand_state: Optional[str] = OrderLedgerState.PARTIAL.value
    else:
        cand_state = _DIRECT_TERMINAL_EVENTS.get(ev) or _classify_venue_status_transition(
            event.get("vst"),
            fq=ev_fq,
            req_qty=ev_qty,
            current_state=OrderLedgerState.OPEN.value,
        )
        if cand_state == OrderLedgerState.FILLED.value and qty_strictly_partial:
            cand_state = OrderLedgerState.PARTIAL.value
    is_full_fill = (
        cand_state == OrderLedgerState.FILLED.value
        or (ev_fq > 0.0 and ev_qty is not None and ev_fq >= ev_qty * FILL_COMPLETE_QTY_RATIO)
    )
    if is_full_fill:
        return OrderLedgerState.FILLED.value
    if ev_fq > 0.0 and not any(f"partial:{tok}" in recently_closed for tok in ev_toks):
        if cand_state in {OrderLedgerState.CANCELED.value, OrderLedgerState.EXPIRED.value}:
            return cand_state
        if cand_state == OrderLedgerState.PARTIAL.value:
            # Record late partial execution on a 0-fill closed order as a terminal CANCELED archive,
            # never resurrecting the closed order back into the active ledger map.
            return OrderLedgerState.CANCELED.value
    return None


def _normalize_terminal_venue_status(terminal_state: str, raw_vst: Optional[str]) -> Optional[str]:
    """Ensure a terminal closed ledger record never preserves a contradictory non-terminal venue status."""
    st = clean_upper_scalar(terminal_state) or ""
    vst = clean_upper_scalar(raw_vst)
    if st == OrderLedgerState.FILLED.value:
        return vst if vst in {"FILLED", "CLOSED"} else OrderLedgerState.FILLED.value
    if st in {
        OrderLedgerState.CANCELED.value,
        OrderLedgerState.EXPIRED.value,
        OrderLedgerState.REPLACED.value,
        OrderLedgerState.REJECTED.value,
    }:
        if vst and (vst == "REPLACED" or is_terminal_non_fill_venue_status(vst)):
            return vst
        return st
    if st == OrderLedgerState.FAILED.value:
        if vst and (vst == "UNKNOWN" or is_terminal_non_fill_venue_status(vst)):
            return vst
        return None
    return vst


def make_closed_summary(key: str, rec: dict[str, Any], *, closed_ts: float) -> dict[str, Any]:
    """Build one compact terminal summary row for ``orders_closed_YYYY-MM.jsonl``."""
    summary: dict[str, Any] = {
        "key": key,
        "v": _norm_venue(rec.get("v")),
        "sym": _norm_symbol(rec.get("sym"), venue=rec.get("v")),
        "state": str(rec.get("state") or OrderLedgerState.FAILED.value),
        "created_ts": safe_pos_float(rec.get("created_ts"), default=None) or round(closed_ts, 3),
        "closed_ts": round(closed_ts, 3),
    }
    for k in ("owner", "side", "type", "kind", "iid", "cid", "vid", "qty", "px", "fq", "avg_px", "fee", "fee_asset", "vst", "reason", "events"):
        val = rec.get(k)
        if val is not None and val != "" and val != 0:
            summary[k] = val
    if _parse_bool_flag(rec.get("retry"), False):
        summary["retry"] = True
    return summary


def apply_order_event(
    orders: dict[str, dict[str, Any]],
    event: dict[str, Any],
    *,
    closed_out: Optional[list[dict[str, Any]]] = None,
    recently_closed: Optional[dict[str, float]] = None,
) -> Optional[str]:
    """Apply one ledger event to ``orders`` in place; return affected key (or archived key)."""
    if not isinstance(event, dict) or not (ev := clean_upper_scalar(event.get("ev"))):
        return None
    venue = _norm_venue(event.get("v"))
    sym = _norm_symbol(event.get("sym"), venue=venue)
    ts = safe_pos_float(event.get("ts"), default=None) or resolve_now_ts()
    iid, cid, vid = clean_order_id(event.get("iid")), clean_order_id(event.get("cid")), clean_order_id(event.get("vid"))

    key_vid = match_active_order_key(orders, venue, symbol=sym, vid=vid) if vid else None
    key_id = match_active_order_key(orders, venue, symbol=sym, iid=iid, cid=cid) if (iid or cid) else None
    if key_vid and key_id and key_vid != key_id:
        orders[key_id] = _merge_records(orders[key_id], orders.pop(key_vid))
        key = key_id
    else:
        key = key_id or key_vid
    if key is None:
        raw_ev_key = clean_scalar_str(event.get("key"))
        if raw_ev_key and raw_ev_key in orders:
            key = raw_ev_key

    forced_terminal_state: Optional[str] = None
    if key is None:
        # Ignore late trailing updates after an order already closed, EXCEPT allow centralized
        # terminal upgrades (e.g. authoritative FILLED or 0-fill -> partial-fill closed correction)
        # without ever resurrecting a closed order into the active ledger map.
        if ev in _TRAILING_NON_NEW_EVENTS and isinstance(recently_closed, dict) and recently_closed:
            ev_toks = closed_order_tokens(venue, symbol=sym, vid=vid, iid=iid, cid=cid)
            if vid and ev in {OrderEventType.ACKED.value, OrderEventType.RECOVERED.value}:
                # A live venue order carrying a fresh vid must not be suppressed by an older failed/canceled
                # attempt that shared iid/cid; suppress only if this vid itself (or a prior FILLED) closed.
                vid_toks = closed_order_tokens(venue, symbol=sym, vid=vid)
                closed_match = any(tok in recently_closed for tok in vid_toks) or any(
                    f"filled:{tok}" in recently_closed for tok in ev_toks
                )
            else:
                closed_match = any(tok in recently_closed for tok in ev_toks)
            if closed_match:
                forced_terminal_state = resolve_late_closed_event_state(
                    event, ev, ev_toks=ev_toks, recently_closed=recently_closed
                )
                if forced_terminal_state is None:
                    return None
        key = _canonical_order_key(venue, symbol=sym, iid=iid, cid=cid, vid=vid, ts=ts)
        rec = {"v": venue, "sym": sym, "state": OrderLedgerState.INTENT.value, "created_ts": round(ts, 3), "updated_ts": round(ts, 3), "events": 0}
        orders[key] = rec
    else:
        rec = orders[key]

    rec["updated_ts"] = round(max(safe_pos_float(rec.get("updated_ts"), default=0.0) or 0.0, ts), 3)
    rec["events"] = (safe_nonneg_int(rec.get("events"), default=0) or 0) + 1
    rec["last_ev"] = ev
    if _parse_bool_flag(event.get("retry"), False):
        rec["retry"] = True
    elif ev in {OrderEventType.ACKED.value, OrderEventType.RECOVERED.value}:
        rec.pop("retry", None)
    if vid or ev in _SUBMISSION_PROOF_EVENTS:
        rec["submitted"] = True

    for f_k, f_v in (("sym", sym), ("iid", iid), ("cid", cid), ("side", normalize_side(event.get("side"))), ("type", clean_upper_scalar(event.get("type"))), ("kind", clean_scalar_str(event.get("kind")))):
        if f_v and not rec.get(f_k):
            rec[f_k] = f_v
    if vid:
        rec["vid"] = vid
    if (owner := _norm_owner(event.get("owner"), cid=cid or clean_order_id(rec.get("cid")))) and (
        not rec.get("owner") or rec.get("owner") in _GENERIC_WRAPPER_OWNERS or rec.get("owner") == "external"
    ):
        rec["owner"] = owner
    cur_state = str(rec.get("state") or OrderLedgerState.INTENT.value)
    _venue_qty_auth = ev in {
        OrderEventType.SCALED.value,
        OrderEventType.ACKED.value,
        OrderEventType.RECOVERED.value,
        OrderEventType.RECONCILED_OPEN.value,
        OrderEventType.RECONCILED_PARTIAL.value,
        OrderEventType.ORPHAN_ADOPTED.value,
    } or (ev == OrderEventType.SUBMITTED.value and cur_state == OrderLedgerState.INTENT.value)
    _venue_px_auth = ev in {
        OrderEventType.ACKED.value,
        OrderEventType.RECOVERED.value,
        OrderEventType.RECONCILED_OPEN.value,
        OrderEventType.ORPHAN_ADOPTED.value,
    } or (ev == OrderEventType.SUBMITTED.value and cur_state == OrderLedgerState.INTENT.value)
    if (qty_f := safe_pos_float(event.get("qty"), default=None)) is not None and (_venue_qty_auth or not rec.get("qty")):
        rec["qty"] = round(qty_f, 8)
    if (px_f := safe_pos_float(event.get("px"), default=None)) is not None and (_venue_px_auth or not rec.get("px")):
        rec["px"] = round(px_f, 8)
    if (avg_f := safe_pos_float(event.get("avg_px"), default=None)) is not None:
        rec["avg_px"] = round(avg_f, 8)
    for mono_k in ("fq", "fee"):
        if (val_f := safe_nonneg_float(event.get(mono_k), default=None)) is not None and val_f > 0.0:
            rec[mono_k] = round(max(safe_nonneg_float(rec.get(mono_k), default=0.0) or 0.0, val_f), 8)
    for ov_k, ov_v in (
        ("fee_asset", canonical_balance_asset_key(event.get("fee_asset"), venue=rec.get("v")) or None),
        ("vst", clean_upper_scalar(event.get("vst"))),
        ("reason", _clean_reason(event.get("reason"))),
    ):
        if ov_v:
            rec[ov_k] = ov_v
    if "deferred" in event:
        rec["deferred"] = _parse_bool_flag(event.get("deferred"), False)

    cur_fq = safe_nonneg_float(rec.get("fq"), default=0.0) or 0.0
    req_qty = safe_pos_float(rec.get("qty"), default=None)
    live_states = {OrderLedgerState.OPEN.value, OrderLedgerState.PARTIAL.value, OrderLedgerState.CANCELING.value}

    if ev in _DIRECT_TERMINAL_EVENTS:
        new_state = _DIRECT_TERMINAL_EVENTS[ev]
    elif ev == OrderEventType.INTENT.value:
        new_state = cur_state if cur_state in live_states else OrderLedgerState.INTENT.value
    elif ev == OrderEventType.GUARD_BLOCKED.value:
        new_state = OrderLedgerState.INTENT.value if _parse_bool_flag(event.get("deferred"), False) else OrderLedgerState.REJECTED.value
    elif ev == OrderEventType.SUBMITTED.value:
        new_state = cur_state if cur_state in live_states else OrderLedgerState.SUBMITTED.value
    elif ev == OrderEventType.SUBMIT_UNKNOWN.value:
        new_state = cur_state if cur_state in {OrderLedgerState.OPEN.value, OrderLedgerState.PARTIAL.value} else OrderLedgerState.SUBMIT_UNKNOWN.value
    elif ev in {OrderEventType.ACKED.value, OrderEventType.RECOVERED.value}:
        vst_st = _classify_venue_status_transition(event.get("vst"), fq=cur_fq, req_qty=req_qty, current_state=cur_state)
        new_state = vst_st or (OrderLedgerState.PARTIAL.value if cur_fq > 0.0 else OrderLedgerState.OPEN.value)
    elif ev == OrderEventType.CANCEL_FAILED.value:
        if cur_state == OrderLedgerState.CANCELING.value:
            new_state = OrderLedgerState.PARTIAL.value if cur_fq > 0.0 else (OrderLedgerState.OPEN.value if rec.get("vid") else cur_state)
        else:
            new_state = cur_state
    elif ev == OrderEventType.STATUS.value:
        new_state = _classify_venue_status_transition(event.get("vst"), fq=cur_fq, req_qty=req_qty, current_state=cur_state) or cur_state
    elif ev in {OrderEventType.RECONCILED_OPEN.value, OrderEventType.ORPHAN_ADOPTED.value}:
        new_state = cur_state if cur_state == OrderLedgerState.CANCELING.value else (OrderLedgerState.PARTIAL.value if cur_fq > 0.0 else OrderLedgerState.OPEN.value)
    elif ev == OrderEventType.RECONCILED_PARTIAL.value:
        new_state = cur_state if cur_state == OrderLedgerState.CANCELING.value else OrderLedgerState.PARTIAL.value
    else:
        new_state = cur_state

    if forced_terminal_state is not None:
        new_state = forced_terminal_state
    rec["state"] = new_state
    if new_state in TERMINAL_LEDGER_STATES:
        archived = orders.pop(key, rec)
        norm_term_vst = _normalize_terminal_venue_status(new_state, archived.get("vst"))
        if norm_term_vst:
            archived["vst"] = norm_term_vst
        else:
            archived.pop("vst", None)
        # Only archive real orders that crossed the venue boundary; pre-submit guard blocks,
        # local outbox guard deferrals (defer_wait/trend_deferred/daily_limit/profit_guard),
        # and unsubmitted intents stay traceable in order_events_YYYY-MM-DD.jsonl only.
        crossed_submit = bool(archived.get("submitted") or archived.get("vid"))
        is_local_refusal = (
            not archived.get("vid")
            and (
                ev == OrderEventType.GUARD_BLOCKED.value
                or (
                    ev == OrderEventType.SUBMIT_REFUSED.value
                    and _is_local_presubmit_refusal(archived.get("reason"))
                )
            )
        )
        if closed_out is not None and crossed_submit and not is_local_refusal:
            closed_out.append(make_closed_summary(key, archived, closed_ts=ts))
    return key


def update_recently_closed(
    recently_closed: dict[str, float],
    summaries: Sequence[dict[str, Any]],
    eff_now: Optional[float] = None,
    *,
    ttl_sec: float = 21600.0,
    max_entries: int = 512,
    prune: bool = True,
) -> dict[str, float]:
    """Update deduplication tokens for recently closed orders (shared by reader and reconciler)."""
    max_valid_ts = (eff_now + 60.0) if (eff_now is not None and eff_now > 0.0) else None
    if prune and eff_now is not None and eff_now > 0.0:
        cutoff = eff_now - ttl_sec
        pruned = {k: ts_v for k, ts_v in recently_closed.items() if cutoff <= ts_v <= max_valid_ts}
    else:
        pruned = dict(recently_closed)
    for row in summaries:
        if not isinstance(row, dict):
            continue
        row_ts = safe_pos_float(row.get("closed_ts"), default=None) or eff_now or resolve_now_ts()
        if max_valid_ts is not None and row_ts > max_valid_ts:
            row_ts = eff_now
        row_state = clean_upper_scalar(row.get("state"))
        is_filled_row = row_state == OrderLedgerState.FILLED.value
        has_partial_fill = (not is_filled_row) and (safe_nonneg_float(row.get("fq"), default=0.0) or 0.0) > 0.0
        # Never poison iid/cid for retryable attempts or un-acked REJECTED/FAILED rows (without a vid),
        # so subsequent retries or late venue recoveries on the same intent/client ID are never dropped.
        vid_only_scope = _parse_bool_flag(row.get("retry"), False) or (
            row_state in {OrderLedgerState.REJECTED.value, OrderLedgerState.FAILED.value}
            and not clean_order_id(row.get("vid"))
        )
        for tok in closed_order_tokens(
            row.get("v"),
            symbol=row.get("sym"),
            vid=row.get("vid"),
            iid=None if vid_only_scope else row.get("iid"),
            cid=None if vid_only_scope else row.get("cid"),
        ):
            pruned[tok] = round(max(pruned.get(tok, 0.0), row_ts), 3)
            if is_filled_row:
                f_tok = f"filled:{tok}"
                pruned[f_tok] = round(max(pruned.get(f_tok, 0.0), row_ts), 3)
            elif has_partial_fill:
                p_tok = f"partial:{tok}"
                pruned[p_tok] = round(max(pruned.get(p_tok, 0.0), row_ts), 3)
    if len(pruned) > max_entries:
        keep = sorted(pruned.items(), key=lambda kv: kv[1], reverse=True)[:max_entries]
        pruned = dict(keep)
    return pruned


def replay_producer_events(
    orders: dict[str, dict[str, Any]],
    events: Sequence[dict[str, Any]],
    *,
    recently_closed: dict[str, float],
    closed_out: Optional[list[dict[str, Any]]] = None,
    eff_now: Optional[float] = None,
    prune_recently_closed: bool = True,
) -> tuple[int, dict[str, float]]:
    """Apply producer events in order while keeping ``recently_closed`` strictly synchronized.

    Single Source of Truth used by both ``OrderLedgerReader.load_active_state`` and
    ``OrderLedgerReconciler.reconcile_once`` so identical event streams always yield identical active state.
    """
    rc = update_recently_closed(recently_closed, (), eff_now, prune=prune_recently_closed)
    applied = 0
    sink = closed_out if closed_out is not None else []
    for ev in events:
        if not isinstance(ev, dict) or clean_upper_scalar(ev.get("src")) in {"RECONCILER", "AUDIT_BACKFILL"}:
            continue
        before_n = len(sink)
        if apply_order_event(orders, ev, closed_out=sink, recently_closed=rc) is not None:
            applied += 1
        if len(sink) > before_n:
            rc = update_recently_closed(rc, sink[before_n:], eff_now, prune=prune_recently_closed)
    return applied, rc


class OrderLedgerBackendInterface(ABC):
    """Level 1 pure abstract contract for cross-venue order-ledger persistence."""

    @abstractmethod
    def append_event(self, event: dict[str, Any]) -> bool: ...

    @abstractmethod
    def read_active_snapshot(self, *, repair_files: bool = False) -> dict[str, Any]: ...

    @abstractmethod
    def write_active_snapshot(self, snapshot: dict[str, Any]) -> bool: ...

    @abstractmethod
    def append_closed_record(self, summary: dict[str, Any]) -> bool: ...

    @abstractmethod
    def read_events_after_cursor(
        self, cursor: Optional[dict[str, Any]], *, max_days: int = 2
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]: ...


class FileOrderLedgerBase(OrderLedgerBackendInterface, ABC):
    """Level 2 file-based ledger base over ``cachedb/orders/`` using ``state_io`` primitives."""

    def __init__(self, cachedb_dir: Optional[str] = None):
        self._explicit_cachedb_dir = clean_scalar_str(os.fspath(cachedb_dir)) if isinstance(cachedb_dir, (str, os.PathLike)) else None

    @property
    def cachedb_dir(self) -> str:
        return self._explicit_cachedb_dir or get_cachedb_dir()

    @property
    def orders_dir(self) -> str:
        return os.path.dirname(self.active_path())

    def active_path(self) -> str:
        return order_ledger_active_path(cachedb_dir=self._explicit_cachedb_dir)

    def events_path(self, day_utc: str) -> str:
        return order_ledger_events_path(day_utc, cachedb_dir=self._explicit_cachedb_dir)

    def closed_path(self, month_utc: str) -> str:
        return order_ledger_closed_path(month_utc, cachedb_dir=self._explicit_cachedb_dir)

    def _list_prefixed_jsonl_files(self, prefix: str) -> list[str]:
        candidates: dict[str, str] = {}
        for scan_dir in dict.fromkeys((self.orders_dir, os.path.join(self.cachedb_dir, "orders"), self.cachedb_dir)):
            if not scan_dir or not os.path.isdir(scan_dir):
                continue
            try:
                for fname in os.listdir(scan_dir):
                    if fname.startswith(prefix) and fname.endswith(".jsonl"):
                        candidates.setdefault(fname, os.path.join(scan_dir, fname))
            except OSError:
                continue
        return [candidates[name] for name in sorted(candidates.keys())]

    def list_event_files(self) -> list[str]:
        return self._list_prefixed_jsonl_files(ORDER_LEDGER_EVENTS_PREFIX)

    def list_closed_files(self) -> list[str]:
        return self._list_prefixed_jsonl_files(ORDER_LEDGER_CLOSED_PREFIX)

    @staticmethod
    def _empty_snapshot() -> dict[str, Any]:
        return {
            "schema_version": ORDER_LEDGER_SCHEMA_VERSION,
            "updated_ts": 0.0,
            "journal_cursor": {"file": "", "offset": 0, "offsets": {}},
            "venue_verified_ts": {},
            "symbol_verified_ts": {},
            "recently_closed": {},
            "orders": {},
        }

    @staticmethod
    def _append_jsonl(path: str, record: dict[str, Any], label: str) -> bool:
        try:
            with _EVENT_WRITE_LOCK:
                append_jsonl_record(
                    path, record, sort_keys=False, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str, flock=True
                )
            return True
        except Exception as exc:  # noqa: BLE001 -- ledger append must never block or crash trading
            print(f"[order_ledger] {label} append failed: {exc}")
            return False

    def append_event(self, event: dict[str, Any]) -> bool:
        ts = safe_pos_float(event.get("ts"), default=None) or resolve_now_ts()
        return self._append_jsonl(self.events_path(utc_day_for_ts(ts)), event, "event")

    def append_closed_record(self, summary: dict[str, Any]) -> bool:
        ts = safe_pos_float(summary.get("closed_ts"), default=None) or resolve_now_ts()
        return self._append_jsonl(self.closed_path(utc_month_for_ts(ts)), summary, "closed record")

    def read_active_snapshot(self, *, repair_files: bool = False) -> dict[str, Any]:
        raw = OrdersActiveStore.read_raw_snapshot(self.active_path(), repair_files=_parse_bool_flag(repair_files, False))
        if not isinstance(raw, dict):
            return self._empty_snapshot()
        raw_orders = raw.get("orders") if isinstance(raw.get("orders"), dict) else {}
        cur = raw.get("journal_cursor") if isinstance(raw.get("journal_cursor"), dict) else {}
        raw_ver = raw.get("venue_verified_ts") if isinstance(raw.get("venue_verified_ts"), dict) else {}
        raw_sym_ver = raw.get("symbol_verified_ts") if isinstance(raw.get("symbol_verified_ts"), dict) else {}
        raw_rc = raw.get("recently_closed") if isinstance(raw.get("recently_closed"), dict) else {}
        cur_file = clean_scalar_str(cur.get("file")) or ""
        cur_off = safe_nonneg_int(cur.get("offset"), default=0) or 0
        norm_cursor: dict[str, Any] = {"file": cur_file, "offset": cur_off}
        if isinstance(cur.get("offsets"), dict):
            norm_offsets = {
                str(k): safe_nonneg_int(v, default=0) or 0
                for k, v in cur["offsets"].items()
                if clean_scalar_str(k) is not None
            }
            if cur_file and cur_file not in norm_offsets:
                norm_offsets[cur_file] = cur_off
            norm_cursor["offsets"] = norm_offsets
        return {
            "schema_version": safe_nonneg_int(raw.get("schema_version"), default=ORDER_LEDGER_SCHEMA_VERSION) or ORDER_LEDGER_SCHEMA_VERSION,
            "updated_ts": safe_nonneg_float(raw.get("updated_ts"), default=0.0) or 0.0,
            "journal_cursor": norm_cursor,
            "venue_verified_ts": {
                str(k): v_f
                for k, v in raw_ver.items()
                if clean_scalar_str(k) is not None and (v_f := safe_pos_float(v, default=None)) is not None
            },
            "symbol_verified_ts": {
                str(k): v_f
                for k, v in raw_sym_ver.items()
                if clean_scalar_str(k) is not None and (v_f := safe_pos_float(v, default=None)) is not None
            },
            "recently_closed": {
                str(k): v_f
                for k, v in raw_rc.items()
                if clean_scalar_str(k) is not None and (v_f := safe_pos_float(v, default=None)) is not None
            },
            "orders": {str(k): dict(v) for k, v in raw_orders.items() if clean_scalar_str(k) is not None and isinstance(v, dict)},
        }

    def write_active_snapshot(self, snapshot: dict[str, Any]) -> bool:
        try:
            return OrdersActiveStore.write_snapshot(self.active_path(), snapshot, indent=1)
        except Exception as exc:  # noqa: BLE001
            print(f"[order_ledger] active snapshot write failed: {exc}")
            return False

    def read_events_after_cursor(
        self, cursor: Optional[dict[str, Any]], *, max_days: int = 2
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Read unread journal records across all eligible UTC-day files using per-file byte offsets."""
        files = self.list_event_files()
        cur_file = clean_scalar_str(cursor.get("file")) if isinstance(cursor, dict) else None
        cur_offset = safe_nonneg_int(cursor.get("offset"), default=0) if isinstance(cursor, dict) else 0
        raw_offsets = cursor.get("offsets") if isinstance(cursor, dict) else None
        has_offsets_map = isinstance(raw_offsets, dict)
        offsets: dict[str, int] = (
            {
                str(k): safe_nonneg_int(v, default=0) or 0
                for k, v in raw_offsets.items()
                if clean_scalar_str(k) is not None
            }
            if has_offsets_map
            else ({cur_file: cur_offset} if cur_file else {})
        )
        if not files:
            return [], {"file": cur_file or "", "offset": cur_offset or 0, "offsets": offsets}

        window = max(1, safe_nonneg_int(max_days, default=2) or 2)
        recent_files = files[-window:]
        recent_names = {os.path.basename(p) for p in recent_files}
        eligible_files = [
            p
            for p in files
            if (
                (fn := os.path.basename(p)) in recent_names
                or fn in offsets
                or (cur_file and fn >= cur_file)
            )
        ]

        events: list[dict[str, Any]] = []
        updated_offsets: dict[str, int] = dict(offsets)
        last_file, last_offset = cur_file or "", cur_offset or 0
        for fpath in eligible_files:
            fname = os.path.basename(fpath)
            if fname in offsets:
                start_off = offsets[fname]
            elif (not has_offsets_map) and cur_file and fname < cur_file:
                # Upgrading from legacy single-file cursor: baseline older day file at current EOF
                # so already-processed history is not replayed, while future late writes ARE captured.
                try:
                    updated_offsets[fname] = os.path.getsize(fpath)
                except OSError:
                    updated_offsets[fname] = 0
                continue
            else:
                start_off = 0
            chunk, new_off = read_jsonl_dicts_from_offset(fpath, start_off)
            events.extend(chunk)
            updated_offsets[fname] = new_off
            if not last_file or fname >= last_file:
                last_file, last_offset = fname, new_off

        # Retain offsets for the active rollover window (recent_names) so cursor stays bounded.
        pruned_offsets = {
            fname: off
            for fname, off in sorted(updated_offsets.items())
            if fname in recent_names or (last_file and fname >= last_file)
        }
        return events, {"file": last_file, "offset": last_offset, "offsets": pruned_offsets}


class OrderLedgerWriter(FileOrderLedgerBase):
    """Level 3 multi-producer best-effort event writer for bots, gateways, and adapters."""

    def record_event(self, ev: str | OrderEventType, *, venue: object, symbol: object, **kwargs: Any) -> bool:
        """Build and append one canonical order-lifecycle event."""
        return self.append_event(build_order_event(ev, venue=venue, symbol=symbol, **kwargs))

    def record_audit_event(
        self,
        audit_event: str,
        *,
        intent_id: object,
        venue: object,
        symbol: object,
        ts: Optional[float] = None,
        fields: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Mirror a legacy ``ExecutionAudit`` event into the canonical Order Ledger journal."""
        audit_ev_l = str(audit_event or "").strip().lower()
        mapped = _AUDIT_EVENT_TO_LEDGER_EVENT.get(audit_ev_l)
        if mapped is None:
            return False
        kw = fields if isinstance(fields, dict) else {}
        fq_val = safe_nonneg_float(kw.get("filled_qty"), default=None)
        cost_val = safe_nonneg_float(kw.get("cost"), default=None)
        avg_px = (cost_val / fq_val) if (cost_val and fq_val and fq_val > 0.0) else safe_pos_float(kw.get("avg_price"), default=None)
        return self.record_event(
            mapped,
            venue=venue,
            symbol=symbol,
            ts=ts,
            owner=kw.get("owner"),
            side=kw.get("side"),
            order_type=kw.get("type") or kw.get("order_type"),
            market=kw.get("market"),
            qty=kw.get("qty"),
            px=kw.get("price"),
            fq=fq_val,
            avg_px=avg_px,
            fee=kw.get("fee"),
            fee_asset=kw.get("fee_asset") or kw.get("feeAsset"),
            scale=kw.get("scale"),
            iid=intent_id,
            cid=kw.get("client_order_id") or extract_client_order_id(kw, default=None),
            vid=kw.get("order_id") or extract_order_id(kw, default=None),
            kind=kw.get("kind"),
            vst=kw.get("venue_status") or kw.get("status"),
            reason=(
                kw.get("reason")
                or kw.get("failure_reason")
                or kw.get("expiry_reason")
                or kw.get("last_failure_reason")
                or kw.get("error")
            ),
            retry=(True if audit_ev_l == "order_terminal_retry" else None),
            src="audit_bridge",
        )


_USD_FEE_ASSETS: frozenset[str] = frozenset({"", "USD", "USDC", "USDT", "ZUSD"})


def ledger_row_to_audit_record(
    row: dict[str, Any], *, is_closed: bool = False
) -> Optional[dict[str, Any]]:
    """Adapt one ``order_events`` or ``orders_closed`` ledger row into the canonical audit-record schema."""
    if not isinstance(row, dict):
        return None
    ts_val = safe_pos_float(row.get("closed_ts") if is_closed else row.get("ts"), default=None)
    if ts_val is None:
        ts_val = safe_pos_float(row.get("updated_ts"), default=None)
    if ts_val is None:
        ts_val = safe_pos_float(row.get("created_ts"), default=None)
    if ts_val is None:
        return None

    venue = _norm_venue(row.get("v"))
    sym = _norm_symbol(row.get("sym"), venue=venue)
    if not sym:
        return None

    ev_out: Optional[str] = None
    status_out: Optional[str] = None
    vst_out = clean_upper_scalar(row.get("vst"))
    is_retry_ev = _parse_bool_flag(row.get("retry"), False)
    if is_closed:
        st = clean_upper_scalar(row.get("state")) or ""
        norm_vst = _normalize_terminal_venue_status(st, vst_out)
        if st == OrderLedgerState.FILLED.value:
            ev_out, status_out, vst_out = "order_terminal", "closed", norm_vst or "FILLED"
        elif st == OrderLedgerState.CANCELED.value:
            ev_out = "order_terminal_retry" if is_retry_ev else "order_terminal"
            status_out, vst_out = "canceled", norm_vst or "CANCELED"
        elif st == OrderLedgerState.EXPIRED.value:
            ev_out = "order_terminal_retry" if is_retry_ev else "order_terminal"
            status_out, vst_out = "expired", norm_vst or "EXPIRED"
        elif st == OrderLedgerState.REPLACED.value:
            ev_out, status_out, vst_out = "order_terminal", "canceled", norm_vst or "REPLACED"
        elif st == OrderLedgerState.REJECTED.value:
            if is_retry_ev or clean_order_id(row.get("vid")):
                ev_out = "order_terminal_retry" if is_retry_ev else "order_terminal"
                status_out, vst_out = "rejected", norm_vst or "REJECTED"
            else:
                ev_out, status_out, vst_out = "submit_refused", "refused", norm_vst or "REJECTED"
        elif st == OrderLedgerState.FAILED.value:
            ev_out, status_out, vst_out = "submit_unknown", "unknown", norm_vst
        else:
            return None
    else:
        ev = clean_upper_scalar(row.get("ev")) or ""
        if ev in {OrderEventType.INTENT.value, OrderEventType.GUARD_BLOCKED.value}:
            return None
        if ev == OrderEventType.SUBMITTED.value:
            ev_out = "submit_requested"
        elif ev == OrderEventType.ACKED.value:
            ev_out = "submit_accepted"
        elif ev == OrderEventType.SUBMIT_REFUSED.value:
            ev_out, status_out = "submit_refused", "refused"
        elif ev == OrderEventType.SUBMIT_UNKNOWN.value:
            ev_out, status_out = "submit_unknown", "unknown"
        elif ev == OrderEventType.SCALED.value:
            ev_out = "submit_scaled"
        elif ev == OrderEventType.CANCEL_REQ.value:
            ev_out = "cancel_requested"
        elif ev == OrderEventType.CANCEL_ACK.value:
            ev_out, status_out, vst_out = "cancel_accepted", "canceled", vst_out or "CANCELED"
        elif ev == OrderEventType.CANCEL_FAILED.value:
            ev_out = "cancel_rejected"
        elif ev == OrderEventType.RECOVERED.value:
            ev_out = "order_recovered"
        elif ev == OrderEventType.STATUS.value:
            term_bucket = classify_terminal_non_fill_bucket(vst_out) if vst_out else None
            is_term_vst = bool(vst_out and (vst_out in TERMINAL_AUDIT_VENUE_STATUSES or term_bucket is not None))
            ev_out = (
                "order_terminal_retry"
                if (is_retry_ev and is_term_vst)
                else ("order_terminal" if is_term_vst else "order_status")
            )
            if vst_out in {"FILLED", "CLOSED"}:
                status_out = "closed"
            elif vst_out == "REPLACED":
                status_out = "canceled"
            elif term_bucket is not None:
                status_out = term_bucket.lower()
            else:
                status_out = "open"
        elif ev == OrderEventType.RECONCILED_FILLED.value:
            ev_out, status_out, vst_out = "order_terminal", "closed", vst_out or "FILLED"
        elif ev == OrderEventType.RECONCILED_CANCELED.value:
            ev_out, status_out, vst_out = "order_terminal", "canceled", vst_out or "CANCELED"
        elif ev == OrderEventType.RECONCILED_EXPIRED.value:
            ev_out, status_out, vst_out = "order_terminal", "expired", vst_out or "EXPIRED"
        elif ev == OrderEventType.RECONCILED_FAILED.value:
            ev_out, status_out = "submit_unknown", "unknown"
        elif ev == OrderEventType.RECONCILED_PARTIAL.value:
            ev_out, status_out, vst_out = "order_status", "open", vst_out or "PARTIALLY_FILLED"
        elif ev in {OrderEventType.RECONCILED_OPEN.value, OrderEventType.ORPHAN_ADOPTED.value}:
            ev_out, status_out, vst_out = "order_status", "open", vst_out or "OPEN"
        else:
            return None

    out: dict[str, Any] = {
        "ts": ts_val,
        "event": ev_out,
        "venue": venue,
        "symbol": sym,
    }
    if iid := clean_order_id(row.get("iid")):
        out["intent_id"] = iid
    if vid := clean_order_id(row.get("vid")):
        out["order_id"] = vid
    if cid := clean_order_id(row.get("cid")):
        out["client_order_id"] = cid
    if side := normalize_side(row.get("side")):
        out["side"] = side.lower()
    otype = clean_upper_scalar(row.get("type"))
    if otype == "MARKET":
        out["market"] = True
    elif otype == "LIMIT":
        out["market"] = False
    if owner := clean_scalar_str(row.get("owner")):
        out["owner"] = owner
    if kind := clean_scalar_str(row.get("kind")):
        out["kind"] = kind
    if (qty_f := safe_pos_float(row.get("qty"), default=None)) is not None:
        out["qty"] = qty_f
    px_f = safe_pos_float(row.get("avg_px"), default=None) or safe_pos_float(row.get("px"), default=None)
    if px_f is not None:
        out["price"] = px_f
    fq_f = safe_nonneg_float(row.get("fq"), default=None)
    if fq_f is not None and fq_f > 0.0:
        out["filled_qty"] = fq_f
        if px_f is not None:
            out["cost"] = round(fq_f * px_f, 8)
    fee_f = safe_nonneg_float(row.get("fee"), default=None)
    fee_asset = canonical_balance_asset_key(row.get("fee_asset"), venue=row.get("v")) or ""
    if fee_f is not None and fee_f > 0.0:
        if fee_asset in _USD_FEE_ASSETS:
            out["fee"] = fee_f
        else:
            out["fee_native"] = fee_f
    if fee_asset:
        out["fee_asset"] = fee_asset
    if status_out:
        out["status"] = status_out
    if vst_out:
        out["venue_status"] = vst_out
    if reason := clean_scalar_str(row.get("reason")):
        out["reason"] = reason
    return out


class OrderLedgerReader(FileOrderLedgerBase):
    """Level 3 passive read-only query/tracer with 0ms tail-overlay consistency."""

    def load_active_state(self, *, apply_tail: bool = True) -> dict[str, Any]:
        """Load ``orders_active.json`` passively and optionally replay unmaterialized tail events in RAM."""
        snap = self.read_active_snapshot(repair_files=False)
        orders, cursor, recently_closed, tail_count = snap["orders"], snap["journal_cursor"], dict(snap["recently_closed"]), 0
        if _parse_bool_flag(apply_tail, True):
            tail_events, cursor = self.read_events_after_cursor(cursor)
            tail_count, recently_closed = replay_producer_events(
                orders,
                tail_events,
                recently_closed=recently_closed,
                closed_out=None,
                eff_now=snap.get("updated_ts") or None,
                prune_recently_closed=False,
            )
        return {
            **snap,
            "journal_cursor": cursor,
            "recently_closed": recently_closed,
            "tail_events_applied": tail_count,
            "orders": orders,
        }

    def list_active_orders(
        self,
        *,
        venue: Optional[str] = None,
        symbol: Optional[str] = None,
        owner: Optional[str] = None,
        apply_tail: bool = True,
    ) -> list[dict[str, Any]]:
        """Return active orders filtered by optional venue, symbol, or owner."""
        state = self.load_active_state(apply_tail=apply_tail)
        v_f = _norm_venue(venue) if venue else None
        s_f = _norm_symbol(symbol).upper() if symbol else None
        o_f = _norm_owner(owner) if owner else None
        rows = [
            {"key": key, **rec}
            for key, rec in state["orders"].items()
            if (not v_f or _norm_venue(rec.get("v")) == v_f)
            and (not s_f or _norm_symbol(rec.get("sym")).upper() == s_f)
            and (not o_f or _norm_owner(rec.get("owner")) == o_f)
        ]
        rows.sort(key=lambda r: (safe_pos_float(r.get("created_ts"), default=0.0) or 0.0, str(r.get("key") or "")))
        return rows

    def trace_order(
        self, query_id: str, *, max_event_days: int = 14, max_closed_months: int = 3
    ) -> dict[str, Any]:
        """Trace an ``intent_id``, ``client_order_id``, or venue ``order_id`` across active, closed, and events."""
        clean_q = clean_order_id(query_id)
        if not clean_q:
            return {"query_id": "", "found": False, "active_order": None, "closed_orders": [], "events": [], "correlated_ids": []}
        correlated = _correlatable_id_set(clean_q)

        def _row_matches(row: dict[str, Any]) -> bool:
            cands = (row.get("iid"), row.get("cid"), row.get("vid"))
            if _correlatable_id_set(*cands) & correlated:
                correlated.update(_correlatable_id_set(*cands))
                return True
            return False

        active_match = next(
            ({"key": k, **r} for k, r in self.load_active_state(apply_tail=True)["orders"].items() if _row_matches(r)),
            None,
        )
        c_lim = max(1, safe_nonneg_int(max_closed_months, default=3) or 3)
        e_lim = max(1, safe_nonneg_int(max_event_days, default=14) or 14)
        closed_matches = [r for p in self.list_closed_files()[-c_lim:] for r in read_jsonl_dicts(p) if _row_matches(r)]
        event_matches = sorted(
            (r for p in self.list_event_files()[-e_lim:] for r in read_jsonl_dicts(p) if _row_matches(r)),
            key=lambda r: safe_float(r.get("ts"), default=0.0) or 0.0,
        )
        return {
            "query_id": clean_q,
            "found": bool(active_match or closed_matches or event_matches),
            "active_order": active_match,
            "closed_orders": closed_matches,
            "events": event_matches,
            "correlated_ids": sorted(correlated),
        }

    @staticmethod
    def _event_file_day(path: str) -> str:
        fname = os.path.basename(path)
        if fname.startswith(ORDER_LEDGER_EVENTS_PREFIX) and fname.endswith(".jsonl"):
            return fname[len(ORDER_LEDGER_EVENTS_PREFIX) : -len(".jsonl")]
        return ""

    def earliest_event_day(self) -> str:
        """Return earliest UTC day ``YYYY-MM-DD`` present in ``order_events_*.jsonl``, or ``''``."""
        for fpath in self.list_event_files():
            if day := self._event_file_day(fpath):
                return day
        return ""

    def earliest_event_ts(self) -> float:
        """Return earliest positive epoch timestamp present in the first ``order_events_*.jsonl`` file, or ``0.0``."""
        for fpath in self.list_event_files():
            for row in read_jsonl_dicts(fpath):
                if (ts_v := safe_pos_float(row.get("ts"), default=None)) is not None:
                    return ts_v
        return 0.0

    def iter_audit_compat_records(
        self,
        *,
        min_day: str = "",
        max_day: str = "",
        max_days: Optional[int] = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Read permanent ``orders_closed_*.jsonl`` plus ``order_events_*.jsonl`` within ``[min_day, max_day]``."""
        all_event_files = self.list_event_files()
        all_closed_files = self.list_closed_files()
        if not all_event_files and not all_closed_files:
            return [], False

        tagged: list[tuple[float, int, dict[str, Any]]] = []
        min_month = min_day[:7] if len(min_day) >= 7 else ""
        max_month = max_day[:7] if len(max_day) >= 7 else ""
        closed_files = all_closed_files[-2:] if (max_days is not None and not min_day and not max_day) else all_closed_files
        for cpath in closed_files:
            base = os.path.basename(cpath)
            cmonth = (
                base[len(ORDER_LEDGER_CLOSED_PREFIX) : -len(".jsonl")]
                if base.startswith(ORDER_LEDGER_CLOSED_PREFIX) and base.endswith(".jsonl")
                else ""
            )
            if cmonth:
                if min_month and cmonth < min_month:
                    continue
                if max_month and cmonth > max_month:
                    continue
            for row in read_jsonl_dicts(cpath):
                row_ts = safe_pos_float(row.get("closed_ts") or row.get("created_ts"), default=None)
                if row_ts is not None and (min_day or max_day):
                    row_day = utc_day_for_ts(row_ts)
                    if (min_day and row_day < min_day) or (max_day and row_day > max_day):
                        continue
                if adapted := ledger_row_to_audit_record(row, is_closed=True):
                    tagged.append((safe_float(adapted.get("ts"), default=0.0) or 0.0, 1, adapted))

        selected: list[str] = []
        for fpath in all_event_files:
            fday = self._event_file_day(fpath)
            if fday:
                if min_day and fday < min_day:
                    continue
                if max_day and fday > max_day:
                    continue
            selected.append(fpath)
        if max_days is not None and not min_day and not max_day:
            selected = selected[-max(1, safe_nonneg_int(max_days, default=1) or 1) :]
        for fpath in selected:
            for row in read_jsonl_dicts(fpath):
                if adapted := ledger_row_to_audit_record(row, is_closed=False):
                    tagged.append((safe_float(adapted.get("ts"), default=0.0) or 0.0, 0, adapted))
        # Preserve chronological audit order (events before closed summaries at equal timestamps)
        # so downstream reconcilers/attribution never let earlier events clobber terminal fills.
        tagged.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in tagged], True

    def load_recent_order_origins(
        self, *, max_days: int = 3
    ) -> dict[str, tuple[Optional[str], Optional[str]]]:
        """Load recent ``order_id``/``client_order_id`` -> ``(module, rule)`` mappings from the Order Ledger."""
        out: dict[str, tuple[Optional[str], Optional[str]]] = {}

        def _ingest(rec: dict[str, Any]) -> None:
            if not isinstance(rec, dict):
                return
            probe = {
                "orderId": rec.get("vid"),
                "clientOrderId": rec.get("cid"),
                "module": rec.get("owner"),
                "kind": rec.get("kind"),
            }
            _, mod, rule = resolve_order_origin(probe)
            if not mod and (owner_s := clean_scalar_str(rec.get("owner"))):
                if owner_s.lower() not in {"external", "unspecified", "unknown", "ai_executor"}:
                    mod = owner_s.lower()
            if not rule and (kind_s := clean_scalar_str(rec.get("kind"))):
                rule = kind_s
            if not (mod or rule):
                return
            v_norm = normalize_venue_name(rec.get("v"))
            for key_name in ("vid", "cid"):
                if kv := clean_order_id(rec.get(key_name)):
                    prev_m, prev_r = out.get(kv, (None, None))
                    out[kv] = (prev_m or mod, prev_r or rule)
                    if key_name == "cid" and v_norm:
                        try:
                            if nat_kv := derive_venue_128bit_client_order_id(v_norm, kv):
                                pm, pr = out.get(nat_kv, (None, None))
                                out[nat_kv] = (pm or mod, pr or rule)
                        except Exception:
                            pass

        for rec in self.load_active_state(apply_tail=False)["orders"].values():
            _ingest(rec)
        for cpath in reversed(self.list_closed_files()[-2:]):
            for rec in reversed(read_jsonl_dicts(cpath)):
                _ingest(rec)
        ev_limit = max(1, safe_nonneg_int(max_days, default=3) or 3)
        for epath in reversed(self.list_event_files()[-ev_limit:]):
            for rec in reversed(read_jsonl_dicts(epath)):
                _ingest(rec)
        return out

    def load_terminal_filled_orders(
        self, venue: str, *, max_months: int = 2
    ) -> dict[str, list[dict[str, Any]]]:
        """Load deduplicated per-symbol filled terminal orders for ``venue`` from ``orders_closed_*.jsonl``."""
        by_sym: dict[str, list[dict[str, Any]]] = {}
        v_target = _norm_venue(venue)
        if not v_target or v_target == "unknown":
            return by_sym
        m_limit = max(1, safe_nonneg_int(max_months, default=2) or 2)
        idx_by_oid: dict[tuple[str, str], int] = {}
        for cpath in self.list_closed_files()[-m_limit:]:
            for row in read_jsonl_dicts(cpath):
                if not isinstance(row, dict) or _norm_venue(row.get("v")) != v_target:
                    continue
                fq = safe_pos_float(row.get("fq"), default=0.0) or 0.0
                if fq <= 0.0:
                    continue
                sym_t = _norm_symbol(row.get("sym"), venue=v_target)
                px_f = safe_pos_float(row.get("avg_px"), default=None) or safe_pos_float(row.get("px"), default=None)
                ts_s = safe_pos_float(row.get("closed_ts") or row.get("created_ts"), default=0.0) or 0.0
                side_t = normalize_side(row.get("side"))
                if not (sym_t and px_f is not None and px_f > 0.0 and ts_s > 0.0 and side_t in ("BUY", "SELL")):
                    continue
                oid_s = clean_order_id(row.get("vid")) or ""
                cid_val = clean_order_id(row.get("cid"))
                row_d = {
                    "symbol": sym_t,
                    "orderId": oid_s or None,
                    "clientOrderId": cid_val,
                    "side": side_t,
                    "price": px_f,
                    "qty": fq,
                    "executedQty": fq,
                    "timestamp": round(ts_s * 1000.0),
                    "status": "FILLED",
                }
                dedup_k = oid_s or (cid_val or "")
                sym_list = by_sym.setdefault(sym_t, [])
                if dedup_k and (sym_t, dedup_k) in idx_by_oid:
                    existing = sym_list[idx_by_oid[(sym_t, dedup_k)]]
                    prev_q = safe_pos_float(existing.get("qty"), default=0.0) or 0.0
                    if fq >= prev_q - 1e-12:
                        existing["qty"] = existing["executedQty"] = max(prev_q, fq)
                        existing["price"] = px_f
                    if cid_val and not existing.get("clientOrderId"):
                        existing["clientOrderId"] = cid_val
                else:
                    if dedup_k:
                        idx_by_oid[(sym_t, dedup_k)] = len(sym_list)
                    sym_list.append(row_d)
        return by_sym


_DEFAULT_LEDGER_WRITER = OrderLedgerWriter()


def get_default_ledger_writer() -> OrderLedgerWriter:
    """Return the shared default multi-producer ``OrderLedgerWriter``."""
    return _DEFAULT_LEDGER_WRITER


def ledger_events_tail_for_testing(
    cachedb_dir: Optional[str] = None, *, days: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """Read raw event rows from ``order_events_*.jsonl`` (utility for diagnostics and tests)."""
    reader = OrderLedgerReader(cachedb_dir=cachedb_dir)
    paths = [reader.events_path(d) for d in days] if days else reader.list_event_files()
    return [row for path in paths for row in read_jsonl_dicts(path)]
