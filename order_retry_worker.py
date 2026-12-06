from __future__ import annotations
#!/usr/bin/env python3
"""order_retry_worker.py -- the SINGLE READER of the order_retry.py replacement outbox.

Model B uses multiple writers (Instrument.place -> durable pre-submit outbox) and
ONE reader: this process. It scans the queue and advances each DUE order by at most
one bounded lifecycle step per pass.
"""
import argparse
from datetime import datetime
import os
import sys
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from notify_engine import ntfyapi as alert
from botcore import (
    FileLock,
    _parse_bool_flag,
    add_store_true_cli_args,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    exact_nonneg_int,
    format_notify_qty,
    normalize_epoch_sec,
    normalize_side,
    required_float_env,
    resolve_now_ts,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    single_instance,
    split_csv,
    touch_module_heartbeat,
)
from cachepaths import ORDER_RETRY_QUARANTINE_ALERTS_FILENAME, resolve_cachedb_filepath, split_symbol_assets
from instrument_registry import resolve_symbol_identity
from order_executor.models import RefusalDisposition
from order_executor.policy import (
    REPLACE_BYPASS_GUARDS,
    classify_refusal_disposition,
    resolve_execution_policy,
)
import order_retry as oq
from providers.execution_audit import ExecutionAudit
from providers.market_api import api as mkt, resolve_symbol_provider_name
from providers.order_id_context import record_client_order_id
from providers.order_ohlc_utils import is_post_only_cross_refusal
from providers.order_status_ssot import is_confirmed_cancel_order_status
from providers.quantity import resolve_assets
from providers.venue_fee_maintenance import compute_near_market_limit_price
from state_io import (
    discard_generation_file,
    encode_json_payload,
    load_json_state,
    previous_generation_path,
    save_json_state,
)
from state_stores.order_retry_quarantine_alerts import OrderRetryQuarantineAlertsStore

WORKER_POLL_SEC = required_float_env("RETRY_WORKER_POLL_SEC")
if WORKER_POLL_SEC <= 0:
    raise ValueError("RETRY_WORKER_POLL_SEC must be finite and > 0")
GIVEUP_SUMMARY_SEC = required_float_env("RETRY_GIVEUP_SUMMARY_SEC")
if GIVEUP_SUMMARY_SEC <= 0:
    raise ValueError("RETRY_GIVEUP_SUMMARY_SEC must be finite and > 0")

_AUDIT = ExecutionAudit()
_RECONCILE_FOUND = "found"
_RECONCILE_NOT_FOUND = "not_found"
_RECONCILE_UNAVAILABLE = "unavailable"


class _PersistentQuarantineSet(set):
    """In-memory set backed by a JSON state file next to oq.QUEUE_FILE so quarantine
    alerts are deduplicated across worker process restarts."""

    def __init__(self, key: str):
        super().__init__()
        self._key = key
        self._loaded_path: str | None = None

    def _path(self) -> str:
        return oq.resolve_queue_sidecar_path(ORDER_RETRY_QUARANTINE_ALERTS_FILENAME)

    def sync_from_disk(self) -> None:
        path = self._path()
        if self._loaded_path == path:
            return
        self._loaded_path = path
        for item in OrderRetryQuarantineAlertsStore.load_key(path, self._key):
            super().add(item)

    def __contains__(self, element) -> bool:
        self.sync_from_disk()
        return super().__contains__(element)

    def add(self, element) -> None:
        self.sync_from_disk()
        super().add(element)
        path = self._loaded_path = self._path()
        try:
            OrderRetryQuarantineAlertsStore.save_key_locked(path, self._key, self)
        except Exception:
            pass

    def clear(self) -> None:
        super().clear()
        path = self._loaded_path = self._path()
        try:
            OrderRetryQuarantineAlertsStore.clear_key_locked(path, self._key)
        except Exception:
            pass


_ALERTED_QUEUE_CORRUPTIONS = set()
_ALERTED_PRODUCER_QUARANTINES = _PersistentQuarantineSet("producer")
_ALERTED_RECONCILIATION_QUARANTINES = _PersistentQuarantineSet("reconciliation")
_ALERTED_TERMINALS = _PersistentQuarantineSet("terminal")


def _normalize_bypass_set(raw_bg) -> set[str]:
    items = split_csv(raw_bg) if isinstance(raw_bg, str) else (raw_bg if isinstance(raw_bg, (list, tuple, set, frozenset)) else ())
    return {tok for s in items if (tok := clean_scalar_str(s)) is not None}


def _hydrate_missing_order_orig_qty(mkt, symbol, order, *, provider_name=None):
    """Populate orig_qty from venue order_status when absent on the reconciled payload."""
    if oq.extract_orig_qty(order) is None and hasattr(mkt, "order_status"):
        try:
            oid = oq.extract_order_id(order)
            if oid:
                st = mkt.order_status(symbol, oid, provider_name=provider_name)
                if st and getattr(st, "orig_qty", None):
                    order = dict(order)
                    order["orig_qty"] = st.orig_qty
        except Exception:
            pass
    return order


def _reconcile_client_order(mkt, symbol, client_order_id, *, provider_name=None):
    """Return a tri-state client-ID lookup result and any accepted order."""
    lookup = getattr(mkt, "order_by_client_id", None)
    cid_clean = clean_order_id(client_order_id)
    if not callable(lookup) or not cid_clean:
        return _RECONCILE_UNAVAILABLE, None
    try:
        order = lookup(symbol, cid_clean, provider_name=provider_name)
    except Exception as exc:
        print(f"[order_retry] reconciliation unavailable {symbol}/{cid_clean}: {exc}")
        return _RECONCILE_UNAVAILABLE, None
    if order is None:
        return _RECONCILE_NOT_FOUND, None
    if not isinstance(order, dict):
        print(f"[order_retry] malformed reconciliation response {symbol}/{cid_clean}: {type(order).__name__}")
        return _RECONCILE_UNAVAILABLE, None
    if oq.extract_order_id(order) is None:
        print(f"[order_retry] reconciliation response has no order ID {symbol}/{cid_clean}")
        return _RECONCILE_UNAVAILABLE, None
    return _RECONCILE_FOUND, order


def _provider_name(mkt, record):
    if not isinstance(record, dict):
        return None
    return resolve_symbol_provider_name(
        record.get("symbol"),
        market_api=False if mkt is None else mkt,
        explicit_venue=record.get("provider_name"),
        fallback=None,
    )


def _reconciliation_capabilities(mkt, symbol, provider_name):
    """Return an explicit capability declaration, or None fail closed."""
    capabilities = getattr(mkt, "reconciliation_capabilities", None)
    if not callable(capabilities):
        return None
    try:
        result = capabilities(symbol, provider_name=provider_name)
    except Exception:
        return None
    return result if type(getattr(result, "lookup_by_client_order_id", None)) is bool else None


def _audit_event(record, event, **fields):
    oq.record_outbox_audit(_AUDIT, record, event, **fields)


def _complete_reconciled_order(
    mkt, r: dict, existing_order, now: float, *, provider_name=None, live_producer: bool = False
) -> bool:
    symbol = r.get("symbol")
    existing_order = _hydrate_missing_order_orig_qty(mkt, symbol, existing_order, provider_name=provider_name)
    if not oq.complete_claim(r, "accepted", now, order=existing_order, provider_name=provider_name):
        return False
    oid = oq.extract_order_id(existing_order)
    audit_kw = {"order_id": oid, "live_producer": True} if live_producer else {"order_id": oid}
    _audit_event(r, "order_recovered", **audit_kw)
    label = "RECONCILED live producer" if live_producer else "RECONCILED"
    print(f"[order_retry] {label} {r.get('side')} {symbol} orderId={oid}")
    return True


def _audit_status_event(record, event: str, status, **fields) -> None:
    _audit_event(
        record, event,
        status=status.status, venue_status=status.venue_status,
        filled_qty=status.filled_qty, cost=status.cost, fee=status.fee,
        **fields,
    )


def _prepare_retry_placement_kwargs(r: dict, kwargs: dict, provider_name, now: float) -> tuple[str, float, float, str]:
    kwargs["caller_owns_retry"] = True
    fixed_limit = oq.is_fixed_limit_record(r)
    if not fixed_limit:
        req_px = r.get("requested_price") if r.get("requested_price") is not None else r.get("ref_price")
        kwargs["_retry_requested_price"] = req_px
        kwargs["_retry_price_tolerance"] = oq.RETRY_PRICE_TOL
    if provider_name is not None:
        kwargs["provider_name"] = provider_name

    ttl_started = (
        safe_pos_float(r.get("ttl_started_ts"), default=None)
        or safe_pos_float(r.get("created_ts"), default=None)
        or now
    )
    age_sec = 0.0 if oq.is_non_failure_deferral(r.get("last_failure_reason")) else max(0.0, now - ttl_started)
    effective_ttl = (
        oq.resolve_record_ttl(r)
        if hasattr(oq, "resolve_record_ttl")
        else safe_pos_float(oq.RETRY_TTL_SEC, default=302400.0)
    )
    total_ttl = safe_pos_float(effective_ttl, default=302400.0)
    age_progress = min(1.0, max(0.0, age_sec / total_ttl))
    side_u = normalize_side(r.get("side")) or (clean_upper_scalar(r.get("side")) or "")

    retry_stage = "standard"
    eff_kind = clean_scalar_str(r.get("kind")) or clean_scalar_str(kwargs.get("kind")) or ""
    is_replace = "monitor_order_replace" in eff_kind
    owner = oq.infer_concrete_record_owner(r)
    policy = resolve_execution_policy(
        owner,
        kind=eff_kind,
        is_forced=_parse_bool_flag(kwargs.get("force"), False),
    )
    if is_replace or fixed_limit:
        kwargs["wait_for_trend"] = _parse_bool_flag(kwargs.get("wait_for_trend"), not fixed_limit)
    else:
        kwargs["wait_for_trend"] = _parse_bool_flag(kwargs.get("wait_for_trend"), True)
        cur_pm_f = safe_float(kwargs.get("profit_margin"), default=None)
        if age_progress >= 0.50:
            retry_stage = "salvage" if age_progress >= 0.75 else "breakeven"
            if cur_pm_f is None or cur_pm_f > 0.15:
                kwargs["profit_margin"] = 0.15
    if is_replace:
        kwargs["bypass_guards"] = sorted(
            _normalize_bypass_set(kwargs.get("bypass_guards")) | REPLACE_BYPASS_GUARDS
        )
        if side_u == "SELL":
            kwargs["allow_math_reference_sell"] = True
    elif retry_stage == "salvage" and side_u == "SELL" and policy.allow_salvage_loss_bypass:
        kwargs["bypass_guards"] = sorted(_normalize_bypass_set(kwargs.get("bypass_guards")) | {"G_PROF", "math_reference"})
        kwargs["allow_math_reference_sell"] = True
    return side_u, age_sec, age_progress, retry_stage


def _classify_outbox_records(mkt, snapshot, now):
    """Partition outbox records into retry, observe, cancel-reconcile, live-producer, and expired buckets."""
    to_retry, to_observe, to_reconcile_cancel, live_producer_reconciliation, expired = [], [], [], [], []
    quarantined = 0
    for r in snapshot:
        if oq.is_expired(r, now):
            expired.append(r)
            continue
        lifecycle, symbol = oq.record_lifecycle(r), r.get("symbol")
        if (
            lifecycle != "awaiting_cancel"
            and (clean_scalar_str(r.get("submission_state")) or "").lower() == "producer_claimed"
        ):
            if safe_float(r.get("claim_until"), default=0.0) > now:
                continue
            owner_state = oq.producer_claim_owner_state(r)
            if owner_state == "alive":
                live_producer_reconciliation.append(r)
                continue
            q_reason = (
                "producer_identity_unverifiable"
                if owner_state not in {"dead", "mismatched"}
                else (
                    "lookup_unavailable"
                    if not (
                        (caps := _reconciliation_capabilities(mkt, symbol, _provider_name(mkt, r))) is not None
                        and caps.lookup_by_client_order_id
                    )
                    else None
                )
            )
            if q_reason is not None:
                quarantined += 1
                _alert_producer_quarantine(r, reason=q_reason)
                continue
        if not oq.is_due(r, now, poll_interval_sec=WORKER_POLL_SEC):
            continue
        if lifecycle == "accepted":
            to_observe.append(r)
        elif lifecycle == "awaiting_cancel":
            to_reconcile_cancel.append(r)
        else:
            to_retry.append(r)
    return to_retry, to_observe, to_reconcile_cancel, live_producer_reconciliation, expired, quarantined


def _reconcile_live_producer_records(mkt, records, now, stats):
    """Reconcile client order IDs for claims still owned by a live producer process."""
    for r in records:
        symbol = r.get("symbol")
        provider_name = _provider_name(mkt, r)
        reconciliation_state, existing_order = _reconcile_client_order(
            mkt, symbol, record_client_order_id(r), provider_name=provider_name
        )
        if reconciliation_state == _RECONCILE_FOUND:
            if _complete_reconciled_order(
                mkt, r, existing_order, now, provider_name=provider_name, live_producer=True
            ):
                stats["succeeded"] += 1
                stats["reconciled"] += 1
            continue
        quarantine_reason = (
            "live_owner_not_found"
            if reconciliation_state == _RECONCILE_NOT_FOUND
            else "live_owner_lookup_unavailable"
        )
        stats["quarantined"] += 1
        if _alert_producer_quarantine(r, reason=quarantine_reason):
            _audit_event(
                r, "producer_reconciliation_deferred",
                reconciliation_state=reconciliation_state, quarantine_reason=quarantine_reason,
            )


def _fetch_claimed_order_status(
    mkt, r: dict, target_oid: str, provider_name, now, *, log_prefix: str, audit_event_name: str, **audit_extra
):
    symbol = r.get("symbol")
    try:
        return mkt.order_status(symbol, target_oid, provider_name=provider_name)
    except Exception as exc:
        err_str = str(exc)
        prev_err = str(r.get("status_error") or "")
        print(f"[order_retry] {log_prefix} {symbol}/{target_oid}: {exc}")
        oq.complete_claim(r, "status_error", now, failure_reason=err_str)
        if prev_err != err_str:
            _audit_event(
                r, audit_event_name, error_type=exc.__class__.__name__, error=err_str, **audit_extra
            )
        return None


def _process_awaiting_cancel_claim(mkt, r, symbol, provider_name, now, stats):
    """Advance an ``awaiting_cancel`` replacement claim once the replaced order cancels or terminates."""
    confirmed_child_absent = False
    clear_producer_claim_if_open = False
    sub_state = (clean_scalar_str(r.get("submission_state")) or "").lower()
    if sub_state in {"producer_claimed", "unknown"}:
        caps = _reconciliation_capabilities(mkt, symbol, provider_name)
        if caps is None:
            oq.complete_claim(
                r, "status_error", now, failure_reason="reconciliation_capabilities_unavailable"
            )
            return
        if not caps.lookup_by_client_order_id:
            if sub_state == "unknown":
                quarantine_reason = "lookup_unavailable"
                stats["quarantined"] += 1
                newly_quarantined = _alert_reconciliation_quarantine(r, reason=quarantine_reason)
                oq.complete_claim(r, "release", now)
                if newly_quarantined:
                    _audit_event(
                        r, "reconciliation_deferred",
                        failure_reason=r.get("last_failure_reason"),
                        reconciliation_state=_RECONCILE_UNAVAILABLE,
                        quarantine_reason=quarantine_reason,
                    )
                return
            clear_producer_claim_if_open = True
        else:
            reconciliation_state, existing_order = _reconcile_client_order(
                mkt, symbol, record_client_order_id(r), provider_name=provider_name
            )
            if reconciliation_state == _RECONCILE_FOUND:
                if _complete_reconciled_order(mkt, r, existing_order, now, provider_name=provider_name):
                    stats["succeeded"] += 1
                    stats["reconciled"] += 1
                return
            if reconciliation_state != _RECONCILE_NOT_FOUND:
                oq.complete_claim(
                    r, "status_error", now, failure_reason="replacement_client_lookup_unavailable"
                )
                return
            absence_reliable, not_found_reason = _is_not_found_absence_reliable(
                mkt, r, symbol, provider_name, now
            )
            if not absence_reliable:
                quarantine_reason = not_found_reason or "lookup_unavailable"
                stats["quarantined"] += 1
                newly_quarantined = _alert_reconciliation_quarantine(r, reason=quarantine_reason)
                oq.complete_claim(r, "release", now)
                if newly_quarantined:
                    _audit_event(
                        r, "reconciliation_deferred",
                        failure_reason=r.get("last_failure_reason"),
                        reconciliation_state=reconciliation_state,
                        quarantine_reason=quarantine_reason,
                    )
                return
            confirmed_child_absent = True
            mark_absent_fn = getattr(oq, "mark_claimed_submission_absent", None)
            if callable(mark_absent_fn):
                cleared = mark_absent_fn(r)
                if isinstance(cleared, dict):
                    r = cleared
    replaced_order_id = clean_order_id(r.get("replaces_order_id")) or ""
    status = _fetch_claimed_order_status(
        mkt,
        r,
        replaced_order_id,
        provider_name,
        now,
        log_prefix="replaced-order status unavailable",
        audit_event_name="replacement_cancel_status_error",
        replaced_order_id=replaced_order_id,
    )
    if status is None:
        return
    venue_status = str(status.venue_status or "").upper()
    if is_confirmed_cancel_order_status(status):
        replacement_qty = oq.compute_replacement_qty(r.get("replaces_original_qty"), status)
        activation = oq.activate_claimed_replacement(r, replacement_qty, now)
        if activation == "activated":
            oq.complete_claim(r, "release", now, clear_status_error=True)
            _audit_event(
                r, "replacement_cancel_confirmed",
                replaced_order_id=replaced_order_id, replacement_qty=replacement_qty,
            )
        elif activation == "resolved":
            _audit_event(
                r, "replacement_not_required",
                replaced_order_id=replaced_order_id,
                status=status.status, venue_status=venue_status, filled_qty=status.filled_qty,
            )
        else:
            oq.complete_claim(r, "status_error", now, failure_reason="cancel_activation_failed")
    elif status.terminal:
        oq.complete_claim(r, "success", now)
        _audit_event(
            r, "replacement_not_required",
            replaced_order_id=replaced_order_id,
            status=status.status, venue_status=venue_status, filled_qty=status.filled_qty,
        )
    else:
        release_kw = {"submission_state": "refused"} if (confirmed_child_absent or clear_producer_claim_if_open) else {}
        oq.complete_claim(r, "release", now, clear_status_error=True, **release_kw)


def _process_accepted_claim(mkt, r, symbol, provider_name, now, stats):
    """Observe venue order status for an accepted claim and transition fills or terminal cancellations."""
    stats["observed"] += 1
    status = _fetch_claimed_order_status(
        mkt,
        r,
        clean_order_id(r.get("order_id")) or "",
        provider_name,
        now,
        log_prefix="status unavailable",
        audit_event_name="status_error",
    )
    if status is None:
        return
    transition = oq.advance_claimed_status(r, status, now)
    if transition.action == "observed":
        if transition.status_changed:
            _audit_status_event(r, "order_status", status)
    elif transition.action == "filled":
        _audit_status_event(r, "order_terminal", status)
        print(f"[order_retry] FILLED {r.get('side')} {symbol} orderId={r.get('order_id')} qty={status.filled_qty}")
        stats["filled"] += 1
    elif transition.action == "retry_terminal":
        _audit_status_event(r, "order_terminal_retry", status, remaining_qty=transition.remaining_qty)
        print(
            f"[order_retry] {status.venue_status or status.status} {symbol} "
            f"orderId={r.get('order_id')} filled={status.filled_qty} remainder={transition.remaining_qty}"
        )
        stats["terminal_retried"] += 1
    elif transition.status_changed:
        _audit_status_event(r, "order_terminal", status, retry=False)
        terminal_key = (
            str(r.get("id") or ""), safe_int(r.get("revision"), 0),
            str(r.get("order_id") or ""), str(status.venue_status or status.status or ""),
        )
        _send_quarantine_alert(
            _ALERTED_TERMINALS, terminal_key, r,
            "\U0001f6d1 order terminal",
            (
                f"Order {r.get('order_id')} became "
                f"{status.venue_status or status.status}; filled={status.filled_qty}, "
                "the rest is NOT resent automatically after a cancel."
            ),
            label="the terminal",
        )
        stats["terminal_failed"] += 1


def _is_not_found_absence_reliable(mkt, r, symbol, provider_name, now):
    """Verify whether a client-order-id NOT_FOUND response falls inside the reliable absence horizon."""
    capabilities = _reconciliation_capabilities(mkt, symbol, provider_name)
    if capabilities is None or not capabilities.lookup_by_client_order_id:
        return False, "lookup_unavailable"
    venue_horizon = safe_pos_float(getattr(capabilities, "not_found_reliable_for_seconds", None), default=None)
    configured_horizon = safe_pos_float(oq.RETRY_NOT_FOUND_MAX_AGE_SEC, default=None)
    observed_at = safe_pos_float(now, default=None)
    created_at = oq.opt_nonneg_ts(r, "created_ts")
    last_attempt_at = oq.opt_nonneg_ts(r, "last_attempt_ts")
    if venue_horizon is None or configured_horizon is None:
        return False, "missing_reconciliation_horizon"
    if observed_at is None or created_at is None or last_attempt_at is None or max(created_at, last_attempt_at) <= 0:
        return False, "invalid_reference_timestamp"
    age = observed_at - max(created_at, last_attempt_at)
    if age < 0:
        return False, "future_reference_timestamp"
    if age > min(venue_horizon, configured_horizon):
        return False, "not_found_outside_reliable_horizon"
    return True, None


def _process_retry_claim(mkt, r, symbol, provider_name, now, stats):
    """Reconcile prior unknown submissions if needed, validate price gate, and submit one retry attempt."""
    raw_pk = r.get("place_kwargs")
    kwargs = dict(raw_pk) if isinstance(raw_pk, dict) else {}
    client_order_id = record_client_order_id(r)
    prev_failure_reason = clean_scalar_str(r.get("last_failure_reason")) or ""
    prev_submission_state = (clean_scalar_str(r.get("submission_state")) or "").lower()
    if oq.submission_requires_reconciliation(r):
        reconciliation_state, existing_order = _reconcile_client_order(
            mkt, symbol, client_order_id, provider_name=provider_name
        )
        if reconciliation_state == _RECONCILE_FOUND:
            if _complete_reconciled_order(mkt, r, existing_order, now, provider_name=provider_name):
                stats["succeeded"] += 1
                stats["reconciled"] += 1
            return
        if reconciliation_state == _RECONCILE_NOT_FOUND:
            absence_reliable, not_found_reason = _is_not_found_absence_reliable(mkt, r, symbol, provider_name, now)
        else:
            absence_reliable, not_found_reason = False, "lookup_unavailable"
        if not absence_reliable:
            quarantine_reason = not_found_reason or "lookup_unavailable"
            stats["quarantined"] += 1
            newly_quarantined = _alert_reconciliation_quarantine(r, reason=quarantine_reason)
            oq.complete_claim(r, "release", now)
            if newly_quarantined:
                _audit_event(
                    r, "reconciliation_deferred",
                    failure_reason=r.get("last_failure_reason"),
                    reconciliation_state=reconciliation_state,
                    quarantine_reason=quarantine_reason,
                )
            return
        mark_absent_fn = getattr(oq, "mark_claimed_submission_absent", None)
        if callable(mark_absent_fn):
            cleared = mark_absent_fn(r)
            if isinstance(cleared, dict):
                r = cleared
        # Re-check expiry immediately after clearing submission_state="unknown" so an already
        # expired or attempt-exhausted intent is never dispatched live to the exchange.
        if oq.is_expired({**r, "claim_until": 0.0}, now):
            oq.complete_claim(r, "release", now)
            return

    price = None
    try:
        if provider_name is not None and hasattr(mkt, "get_current_price"):
            price = mkt.get_current_price(symbol, provider_name=provider_name)
        else:
            price = mkt.get_current_price(symbol)
    except Exception as exc:
        print(f"[order_retry] price unavailable {symbol} ({exc}); skipping, it stays queued")
    if (price_f := safe_pos_float(price, default=None)) is None:
        oq.complete_claim(r, "release", now)
        return
    if not oq.price_gate_ok(r, price_f):
        oq.complete_claim(r, "release", now)
        stats["skipped_price"] += 1
        return

    side_u, age_sec, age_progress, retry_stage = _prepare_retry_placement_kwargs(r, kwargs, provider_name, now)
    outcome_context = {}
    kwargs["_outcome_context"] = outcome_context
    dispatch_claim = oq.begin_claimed_submit(r, now=now)
    if dispatch_claim is None:
        stats["quarantined"] += 1
        _audit_event(r, "submit_claim_lost", failure_reason="exact_dispatch_claim_unavailable")
        return
    r = dispatch_claim
    kwargs["_retry_claim"] = dispatch_claim
    stats["attempted"] += 1
    next_attempt_num = safe_int(r.get("attempts"), 0) + 1
    req_qty_before_place = r.get("qty")
    is_post_only_passive_retry = (
        not oq.is_fixed_limit_record(r)
        and not _parse_bool_flag(kwargs.get("market"), False)
        and not _parse_bool_flag(kwargs.get("force"), False)
        and kwargs.get("post_only") is True
        and kwargs.get("smart") is False
    )
    if oq.is_fixed_limit_record(r):
        submit_px = safe_pos_float(r.get("requested_price"), default=price_f)
    elif is_post_only_passive_retry and price_f is not None:
        submit_px = compute_near_market_limit_price(side_u, price_f, 0.0008, crossing=False)
    else:
        submit_px = price
    try:
        if retry_stage != "standard":
            print(
                f"[order_retry] {side_u} {symbol} retrying under Stage {retry_stage.upper()} "
                f"(age={age_sec / 3600:.1f}h, progress={age_progress * 100:.1f}%)"
            )
        order = mkt.place(symbol, r.get("side"), submit_px, r.get("qty"), **kwargs)
    except Exception as e:
        print(f"[order_retry] retry {r.get('side')} {symbol} raised ({e}) \u2014 treating it as a failure")
        order = None
    sq = safe_pos_float(outcome_context.get("submitted_qty"), default=None)
    if sq is not None:
        oq._set_record_qty(r, sq)
    accepted = oq.extract_order_id(order) is not None
    if not accepted and outcome_context.get("state") != "refused":
        reconciliation_state, recovered = _reconcile_client_order(
            mkt, symbol, client_order_id, provider_name=provider_name
        )
        if reconciliation_state == _RECONCILE_FOUND:
            order = _hydrate_missing_order_orig_qty(mkt, symbol, recovered, provider_name=provider_name)
            accepted = True
            stats["reconciled"] += 1
    req_audit_kw = {
        "qty": req_qty_before_place, "price": submit_px, "attempt": next_attempt_num,
        "retry_stage": retry_stage, "age_progress": round(age_progress, 3),
    }
    if accepted:
        stats["succeeded"] += 1
        oq.complete_claim(r, "accepted", now, order=order, provider_name=provider_name)
        _audit_event(r, "submit_requested", **req_audit_kw)
        _audit_event(
            r, "submit_accepted",
            order_id=oq.extract_order_id(order), qty=r.get("qty"), price=submit_px,
        )
        print(f"[order_retry] ACCEPTED {r.get('side')} {symbol} @ {submit_px} orderId={oq.extract_order_id(order)}")
        return

    submission_state = outcome_context.get("state") or "unknown"
    refusal_reason = outcome_context.get("reason") or (
        "pre_submit_refused" if submission_state == "refused" else "submit_ambiguous"
    )
    disposition = classify_refusal_disposition(
        refusal_reason, submit_attempted=(submission_state != "refused")
    )
    rec_kind_lc = (clean_scalar_str(r.get("kind")) or "").lower()
    reason_lc = str(refusal_reason or "").lower()
    is_venue_status_fail = reason_lc.startswith("venue_status:")
    eff_post_only = _parse_bool_flag(outcome_context.get("post_only"), kwargs.get("post_only") is True)
    is_post_only_venue_cross = (
        eff_post_only
        and reason_lc in {
            "venue_status:expired",
            "venue_status:canceled",
            "venue_status:cancelled",
            "venue_status:post_only_rejected",
            "venue_status:badalopxrejected",
        }
    )
    retryable_post_only_cross = (
        (is_post_only_cross_refusal(refusal_reason) or is_post_only_venue_cross)
        and (
            rec_kind_lc in {"monitor_order_replace", "monitor_order_replace_market"}
            or not oq.is_fixed_limit_record(r)
        )
    )
    if (
        submission_state == "refused"
        and not retryable_post_only_cross
        and (
            disposition == RefusalDisposition.REJECTED_PERMANENT
            or oq.is_terminal_filter_refusal(refusal_reason)
            or is_venue_status_fail
        )
    ):
        oq.complete_claim(r, "success", now)
        stats["terminal_failed"] += 1
    elif disposition == RefusalDisposition.DEFERRED or oq.is_non_failure_deferral(refusal_reason):
        oq.complete_claim(
            r, "deferred", now, failure_reason=refusal_reason, submission_state=submission_state
        )
    else:
        oq.complete_claim(
            r, "failure", now, failure_reason=refusal_reason, submission_state=submission_state,
            rotate_client_order_id=is_venue_status_fail,
        )
    repeat_pre_submit_refusal = (
        submission_state == "refused"
        and not is_venue_status_fail
        and outcome_context.get("order_id") is None
        and prev_submission_state == "refused"
        and str(refusal_reason) == prev_failure_reason
    )
    if not repeat_pre_submit_refusal:
        _audit_event(r, "submit_requested", **req_audit_kw)
        refusal_audit_extra: dict[str, object] = {}
        if outcome_context.get("order_id") is not None:
            refusal_audit_extra["order_id"] = outcome_context["order_id"]
        if outcome_context.get("venue_status"):
            refusal_audit_extra["venue_status"] = outcome_context["venue_status"]
        _audit_event(
            r, "submit_refused" if submission_state == "refused" else "submit_unknown",
            qty=r.get("qty"), price=submit_px,
            submission_state=submission_state, failure_reason=refusal_reason,
            **refusal_audit_extra,
        )


def process_once(mkt, now=None):
    """Advance each due outbox record by at most one non-blocking lifecycle step."""
    now = resolve_now_ts(now)
    snapshot = oq.load_validated()
    (
        to_retry,
        to_observe,
        to_reconcile_cancel,
        live_producer_reconciliation,
        expired,
        quarantined_init,
    ) = _classify_outbox_records(mkt, snapshot, now)

    expired = oq.discard_expired(expired, now)
    claimed = oq.claim(
        [r["id"] for r in to_retry] + [r["id"] for r in to_observe] + [r["id"] for r in to_reconcile_cancel],
        now,
    )
    _alert_giveups(expired, now)

    stats = {
        "attempted": 0,
        "succeeded": 0,
        "reconciled": 0,
        "observed": 0,
        "filled": 0,
        "terminal_failed": 0,
        "terminal_retried": 0,
        "skipped_price": 0,
        "quarantined": quarantined_init,
    }
    _reconcile_live_producer_records(mkt, live_producer_reconciliation, now, stats)

    def _claim_priority_key(rec: dict) -> tuple[int, float]:
        owner = oq.infer_concrete_record_owner(rec)
        raw_pk = rec.get("place_kwargs")
        pk = raw_pk if isinstance(raw_pk, dict) else {}
        eff_kind = clean_scalar_str(rec.get("kind")) or clean_scalar_str(pk.get("kind")) or ""
        is_forced = _parse_bool_flag(pk.get("force"), False) or _parse_bool_flag(pk.get("market"), False)
        pol = resolve_execution_policy(owner, kind=eff_kind, is_forced=is_forced)
        created = safe_nonneg_float(rec.get("created_ts"), default=0.0) or 0.0
        return (pol.lane_rank, created)

    for r in sorted(claimed, key=_claim_priority_key):
        lifecycle, symbol = oq.record_lifecycle(r), r.get("symbol")
        provider_name = _provider_name(mkt, r)
        if lifecycle == "awaiting_cancel":
            _process_awaiting_cancel_claim(mkt, r, symbol, provider_name, now, stats)
        elif lifecycle == "accepted":
            _process_accepted_claim(mkt, r, symbol, provider_name, now, stats)
        else:
            _process_retry_claim(mkt, r, symbol, provider_name, now, stats)

    return {
        **stats,
        "expired": len(expired),
        "remaining": (
            len(snapshot)
            if not (expired or claimed or live_producer_reconciliation)
            else len(oq.load_all())
        ),
    }


def _resolve_display_assets(symbol):
    """Return (base_asset, quote_asset) for human-readable alert formatting."""
    raw = clean_scalar_str(symbol)
    if raw is None:
        return "?", "USD"
    ident = resolve_symbol_identity(raw)
    sym = ident.display_symbol if (ident.is_tokenized_equity and ident.display_symbol) else raw.upper()
    split = split_symbol_assets(sym)
    base, quote = split if split is not None else resolve_assets(sym)
    return (base or sym), (quote or "USD")


def _format_ts(ts):
    """Format a POSIX timestamp in local YYYY-MM-DD HH:MM:SS, or N/A."""
    val = normalize_epoch_sec(ts, default=None, allow_iso=True)
    if val is None or val <= 0:
        return "N/A"
    try:
        return datetime.fromtimestamp(val).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return "N/A"


def _concrete_record_owner(rec) -> str:
    fn = getattr(oq, "infer_concrete_record_owner", None) or getattr(oq, "infer_record_owner", None)
    _, owner_body = alert.format_owner_tags(fn(rec) if callable(fn) and isinstance(rec, dict) else None)
    return owner_body.strip(" ()")


def _format_record_context(rec, *, include_lease=False):
    """Build a structured summary of order time, base asset qty/price, and quote value."""
    raw_side = rec.get("side")
    side = normalize_side(raw_side) or clean_upper_scalar(raw_side) or "?"
    symbol = clean_scalar_str(rec.get("symbol")) or "?"
    provider = clean_upper_scalar(rec.get("provider_name")) or "ROUTED"
    base_asset, quote_asset = _resolve_display_assets(symbol)
    qty_val = safe_pos_float(rec.get("qty"), default=0.0)
    req_px = safe_pos_float(rec.get("requested_price"), default=None)
    ref_px = safe_pos_float(rec.get("ref_price"), default=None)

    effective_px = req_px if req_px is not None else ref_px
    if req_px is not None and ref_px is not None and abs(req_px - ref_px) > 1e-9:
        price_str = f"@ ${format_notify_qty(req_px)} (ref ${format_notify_qty(ref_px)})"
    elif effective_px is not None:
        price_str = f"@ ${format_notify_qty(effective_px)}"
    else:
        price_str = "@ market"

    value_str = f"~${qty_val * effective_px:.2f} {quote_asset}" if (effective_px is not None and qty_val > 0) else "N/A"
    created_str = _format_ts(rec.get("created_ts"))
    last_attempt_str = _format_ts(rec.get("last_attempt_ts"))
    attempts = safe_int(rec.get("attempts"), 0)
    last_reason = clean_scalar_str(rec.get("last_failure_reason")) or "none"
    time_parts = [f"Created: {created_str}"]
    if last_attempt_str != "N/A":
        time_parts.append(f"Last attempt: {last_attempt_str}")
    if include_lease:
        lease_str = _format_ts(rec.get("claim_until"))
        if lease_str != "N/A":
            time_parts.append(f"Lease expired: {lease_str}")
    time_line = " | ".join(time_parts) + f" ({attempts} attempts, reason={last_reason})"
    client_order_id = (
        record_client_order_id(rec)
        or clean_order_id(rec.get("order_id"))
        or clean_order_id(rec.get("id"))
        or "N/A"
    )
    owner = _concrete_record_owner(rec)
    owner_part = f" \u00b7 {owner}" if owner else ""
    return (
        f"Order: {side} {format_notify_qty(qty_val)} {base_asset} ({symbol} \u00b7 {provider}{owner_part}) {price_str} | Value: {value_str}\n"
        f"Time: {time_line}\n"
        f"ID: {client_order_id}"
    )


def _alert_queue_corruption(exc):
    """Alert at most once per distinct queue corruption in this process."""
    fingerprint = str(getattr(exc, "fingerprint", "") or f"{type(exc).__name__}:{exc}")
    if fingerprint in _ALERTED_QUEUE_CORRUPTIONS:
        return False
    _ALERTED_QUEUE_CORRUPTIONS.add(fingerprint)
    try:
        alert.notify(title="\U0001f6d1 order-retry queue corruption", body=str(exc), source="order_retry")
    except Exception as alert_exc:
        print(f"[order_retry] queue-corruption alert failed (ignored): {alert_exc}")
    return True


def _send_quarantine_alert(alert_set, fingerprint, rec, title_prefix, detail_msg, *, label: str, include_lease: bool = False):
    if hasattr(alert_set, "sync_from_disk"):
        alert_set.sync_from_disk()
    if fingerprint in alert_set:
        return False
    alert_set.add(fingerprint)
    try:
        context = _format_record_context(rec, include_lease=include_lease)
        owner_sfx, _ = alert.format_owner_tags(_concrete_record_owner(rec))
        alert.notify(
            title=f"{title_prefix} {rec.get('side')} {rec.get('symbol')}{owner_sfx}",
            body=f"{context}\n{detail_msg}",
            source="order_retry",
            symbol=str(rec.get("symbol")),
        )
    except Exception as exc:
        print(f"[order_retry] {label} alert failed (ignored): {exc}")
    return True


_PRODUCER_QUARANTINE_MESSAGES = {
    "producer_identity_unverifiable": (
        "The producer lease expired, but its PID/start identity cannot be verified as either dead or replaced. "
        "Automatic recovery is blocked; inspect the producer and outbox record manually."
    ),
    "live_owner_not_found": (
        "The producer lease expired while its exact process identity is still alive. The venue lookup found no "
        "matching client order, so the record remains claimed for manual review; the worker will never resubmit it."
    ),
}
_DEFAULT_LIVE_OWNER_MSG = (
    "The producer lease expired while its exact process identity is still alive, but deterministic venue lookup "
    "is unavailable. The record remains claimed for manual review; the worker will never resubmit it."
)
_DEFAULT_PRODUCER_QUARANTINE_MSG = (
    "The producer is no longer alive and this provider cannot reconcile the deterministic client order ID. "
    "Automatic submission is blocked; inspect the venue and outbox manually."
)


def _alert_producer_quarantine(rec, *, reason="lookup_unavailable"):
    """Alert once when an expired producer claim cannot be reconciled safely."""
    fingerprint = (
        str(rec.get("id")), safe_int(rec.get("revision"), 0),
        str(rec.get("provider_name") or "routed"), str(reason),
    )
    detail_msg = _PRODUCER_QUARANTINE_MESSAGES.get(reason) or (
        _DEFAULT_LIVE_OWNER_MSG if reason.startswith("live_owner_") else _DEFAULT_PRODUCER_QUARANTINE_MSG
    )
    return _send_quarantine_alert(
        _ALERTED_PRODUCER_QUARANTINES, fingerprint, rec,
        "\U0001f6d1 order producer claim quarantined", detail_msg,
        label="producer-quarantine", include_lease=True,
    )


_INVALID_REF_TS_MSG = (
    "The venue reports no matching client order, but intent timestamps are invalid or in the future. "
    "Automatic submission and expiry are blocked; inspect the venue and outbox manually."
)
_RECONCILIATION_QUARANTINE_MESSAGES = {
    "not_found_outside_reliable_horizon": (
        "The venue reports no matching client order, but this intent is older than the bounded interval in which "
        "absence is reliable. Automatic submission and expiry are blocked; inspect the venue and outbox manually."
    ),
    "missing_reconciliation_horizon": (
        "The venue reports no matching client order, but the provider does not declare a reliable reconciliation "
        "interval. Automatic submission and expiry are blocked; inspect the venue and outbox manually."
    ),
    "invalid_reference_timestamp": _INVALID_REF_TS_MSG,
    "future_reference_timestamp": _INVALID_REF_TS_MSG,
}
_DEFAULT_RECONCILIATION_QUARANTINE_MSG = (
    "This intent may already exist at the venue, but deterministic client-ID reconciliation is unavailable. "
    "Automatic submission and expiry are blocked; inspect the venue and outbox manually."
)


def _alert_reconciliation_quarantine(rec, *, reason="lookup_unavailable"):
    """Alert once when a possibly submitted intent cannot be reconciled."""
    fingerprint = (
        str(rec.get("id")), safe_int(rec.get("revision"), 0),
        str(rec.get("provider_name") or "routed"),
        str(rec.get("last_failure_reason") or "unknown"), str(reason),
    )
    detail_msg = _RECONCILIATION_QUARANTINE_MESSAGES.get(reason, _DEFAULT_RECONCILIATION_QUARANTINE_MSG)
    return _send_quarantine_alert(
        _ALERTED_RECONCILIATION_QUARANTINES, fingerprint, rec,
        "\U0001f6d1 order submission quarantined", detail_msg,
        label="reconciliation-quarantine",
    )


class IncidentDigest:
    """Persistent incident aggregation, independent of venue and delivery transport."""

    def __init__(self, path, interval_seconds):
        self.path = os.fspath(path)
        interval = safe_pos_float(interval_seconds, default=None)
        if interval is None:
            raise ValueError("digest interval must be finite and positive")
        self.interval = interval

    def collect(self, events, *, now):
        """Return due summaries of events with labels, quantity and sample ID."""
        now_f = safe_pos_float(now, default=None)
        if now_f is None:
            raise ValueError("digest time must be finite and positive")
        now = now_f
        passive_path = str(resolve_cachedb_filepath(self.path))
        if not events and not os.path.exists(passive_path) and not os.path.exists(previous_generation_path(passive_path)):
            return []
        target_path = str(resolve_cachedb_filepath(self.path, migrate=True))
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        with FileLock(target_path + ".lock"):
            state = load_json_state(
                target_path, default_factory=lambda: {"version": 1, "groups": {}},
                fail_closed=True, label="notification digest",
            )
            if state.get("version") != 1 or not isinstance(state.get("groups"), dict):
                raise ValueError("invalid notification digest schema")
            groups = state["groups"]
            changed = False
            max_next_at = now + self.interval + 60.0
            for key, group in list(groups.items()):
                if not isinstance(group, dict):
                    raise ValueError("invalid notification digest group")
                count = group.get("count")
                next_at = safe_pos_float(group.get("next_at"), default=None)
                qty = safe_nonneg_float(group.get("quantity"), default=None)
                attempts = group.get("attempts", 0)
                if (
                    not isinstance(count, int) or isinstance(count, bool) or count < 0
                    or next_at is None or qty is None
                    or not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 0
                ):
                    raise ValueError("invalid notification digest group")
                if next_at > max_next_at:
                    next_at = now
                    group["next_at"] = now
                    changed = True
                if count == 0 and next_at <= now:
                    del groups[key]
                    changed = True
            for event in events:
                sample_id = clean_scalar_str(event.get("sample_id")) if isinstance(event, dict) else None
                if (
                    not isinstance(event, dict)
                    or "labels" not in event
                    or "quantity" not in event
                    or isinstance(event.get("quantity"), bool)
                    or sample_id is None
                ):
                    raise ValueError("invalid notification digest event")
                labels = event["labels"]
                quantity = safe_nonneg_float(event.get("quantity"), default=None)
                raw_attempts = event.get("attempts", 0)
                ev_attempts = exact_nonneg_int(0 if raw_attempts is None else raw_attempts, default=None)
                if (
                    quantity is None or ev_attempts is None
                    or not isinstance(labels, dict) or not labels
                    or not all(isinstance(k, str) and isinstance(v, str) for k, v in labels.items())
                ):
                    raise ValueError("invalid notification digest event")
                key = encode_json_payload(labels, sort_keys=True, separators=(",", ":"))
                group = groups.setdefault(key, {
                    "labels": labels, "next_at": now, "reported": False,
                    "count": 0, "quantity": 0.0, "attempts": 0,
                })
                if group["count"] == 0:
                    group["first_ts"] = now
                    group["sample_id"] = sample_id
                group["last_ts"] = now
                group["count"] += 1
                group["quantity"] += quantity
                group["attempts"] = max(group.get("attempts", 0), ev_attempts)
                px_val = safe_pos_float(event.get("price"), default=None)
                if px_val is not None:
                    group["last_price"] = px_val
                    group["notional"] = safe_nonneg_float(group.get("notional"), default=0.0) + quantity * px_val
                c_val = safe_pos_float(event.get("created_ts"), default=None)
                if c_val is not None:
                    prev_c = safe_pos_float(group.get("created_ts"), default=None)
                    group["created_ts"] = min(prev_c, c_val) if prev_c is not None else c_val
                la_val = safe_pos_float(event.get("last_attempt_ts"), default=None)
                if la_val is not None:
                    group["last_attempt_ts"] = max(safe_pos_float(group.get("last_attempt_ts"), default=0.0), la_val)
                ttl_val = safe_pos_float(event.get("ttl_sec"), default=None)
                if ttl_val is not None:
                    group["ttl_sec"] = ttl_val
                changed = True
            due = []
            for group in groups.values():
                if group["count"] and group["next_at"] <= now:
                    due.append(dict(group))
                    group.update(
                        next_at=now + self.interval, reported=True,
                        count=0, quantity=0.0, attempts=0,
                        notional=0.0, last_price=None,
                        created_ts=None, last_attempt_ts=None, ttl_sec=None,
                    )
                    changed = True
            if not groups:
                discard_generation_file(target_path, include_previous=True)
            elif changed:
                save_json_state(target_path, state, separators=(",", ":"), skip_if_unchanged=True)
            return due


def _alert_giveups(records, now):
    """Audit each expiry, but notify once per incident and summary interval."""
    try:
        events = []
        for rec in records:
            attempts_val = safe_nonneg_int(rec.get("attempts"), default=0)
            reason = (
                "attempt_limit"
                if oq.RETRY_MAX_ATTEMPTS > 0 and attempts_val >= oq.RETRY_MAX_ATTEMPTS
                else "active_ttl"
            )
            _audit_event(
                rec, "retry_giveup", expiry_reason=reason, expired_ts=now,
                qty=rec.get("qty"), attempts=rec.get("attempts"),
                requested_price=rec.get("requested_price"),
                last_attempt_ts=rec.get("last_attempt_ts"),
                created_ts=rec.get("created_ts"),
                ttl_started_ts=rec.get("ttl_started_ts"),
                last_failure_reason=rec.get("last_failure_reason"),
            )
            place_kw = rec.get("place_kwargs") if isinstance(rec.get("place_kwargs"), dict) else {}
            owner_lbl = _concrete_record_owner(rec) or "unknown"
            events.append({
                "labels": {
                    "provider": clean_scalar_str(rec.get("provider_name")) or "routed",
                    "symbol": clean_scalar_str(rec.get("symbol")) or "unknown",
                    "side": clean_scalar_str(rec.get("side")) or "unknown",
                    "kind": clean_scalar_str(rec.get("kind")) or clean_scalar_str(place_kw.get("kind")) or "unspecified",
                    "owner": owner_lbl,
                    "reason": clean_scalar_str(rec.get("last_failure_reason")) or "unspecified",
                    "expiry": reason,
                },
                "quantity": rec.get("qty", 0.0),
                "sample_id": clean_order_id(rec.get("intent_id")) or clean_order_id(rec.get("id")) or "unknown",
                "attempts": attempts_val,
                "price": rec.get("requested_price") if rec.get("requested_price") is not None else rec.get("ref_price"),
                "created_ts": rec.get("created_ts"),
                "last_attempt_ts": rec.get("last_attempt_ts"),
                "ttl_sec": oq.resolve_record_ttl(rec),
            })
        digest = IncidentDigest(
            oq.resolve_queue_sidecar_path("order_retry_giveup_alerts.json"),
            GIVEUP_SUMMARY_SEC,
        )
        for report in digest.collect(events, now=now):
            labels = report["labels"]
            suffix = " summary" if report["reported"] else ""
            cnt = safe_nonneg_int(report.get("count"), default=0)
            tot_qty = safe_nonneg_float(report.get("quantity"), default=0.0) or 0.0
            unit_qty = (tot_qty / cnt) if cnt > 0 else tot_qty
            attempts = safe_nonneg_int(report.get("attempts"), default=0)
            attempts_str = f", {attempts} attempts" if attempts > 0 else ""
            prov = str(labels.get("provider") or "routed").upper()
            side = str(labels.get("side") or "").upper()
            sym = str(labels.get("symbol") or "")
            base_asset, quote_asset = _resolve_display_assets(sym)
            reason = str(labels.get("reason") or "unspecified")
            expiry = str(labels.get("expiry") or "active_ttl")
            kind = labels.get("kind")
            kind_str = f" [{kind}]" if kind and kind != "unspecified" else ""
            owner = str(labels.get("owner") or "")
            owner_sfx, _ = alert.format_owner_tags(owner)
            owner_body_sfx = f" \u00b7 {owner}" if owner_sfx else ""

            px_f = safe_pos_float(report.get("last_price"), default=None)
            tot_notional = safe_nonneg_float(report.get("notional"), default=0.0) or 0.0
            unit_notional = (
                (tot_notional / cnt)
                if (cnt > 0 and tot_notional > 0)
                else ((unit_qty * px_f) if px_f is not None else None)
            )
            price_part = f" @ ${format_notify_qty(px_f)}" if px_f is not None else ""
            value_part = f", Value: ~${unit_notional:.2f} {quote_asset}" if unit_notional is not None else ""
            time_parts = [
                f"{lbl}: {val}"
                for lbl, val in (
                    ("Created", _format_ts(report.get("created_ts"))),
                    ("Last attempt", _format_ts(report.get("last_attempt_ts"))),
                    ("Expired", _format_ts(report.get("last_ts") or now)),
                )
                if val != "N/A"
            ]
            time_info = ("Time: " + " | ".join(time_parts) + ". ") if time_parts else ""

            eff_ttl = safe_pos_float(report.get("ttl_sec"), default=oq.RETRY_TTL_SEC) or oq.RETRY_TTL_SEC
            ttl_h = eff_ttl / 3600.0
            if eff_ttl >= 86400 and (eff_ttl % 43200 == 0):
                ttl_str = f"{eff_ttl / 86400:g}d ({ttl_h:g}h)"
            elif eff_ttl >= 3600:
                ttl_str = f"{ttl_h:g}h"
            else:
                ttl_str = f"{eff_ttl / 60.0:g}m"
            expiry_detail = f"{expiry} (TTL: {ttl_str})" if expiry == "active_ttl" else expiry
            try:
                alert.notify(
                    title=f"\U0001f6d1 order-retry GIVE UP{suffix} {side} {sym}{owner_sfx}",
                    body=(
                        f"{side} {sym} ({prov}{owner_body_sfx}){kind_str}: {cnt} intent(s) expired "
                        f"(size ~{format_notify_qty(unit_qty)} {base_asset}{price_part}{value_part}{attempts_str}). "
                        f"{time_info}Blocked by {reason} (expiry={expiry_detail}). "
                        f"No order submitted to exchange."
                    ),
                    source="order_retry",
                    symbol=sym,
                )
            except Exception as exc:
                print(f"[order_retry] the giveup delivery failed (ignored): {exc}")
    except Exception as exc:
        print(f"[order_retry] the giveup digest failed (ignored): {exc}")


def _touch_worker_hb(status, *, poll: float = WORKER_POLL_SEC, force: bool = False) -> None:
    touch_module_heartbeat("order_retry", force=force, status=status, intervals={"poll": poll})


def main():
    import log  # noqa: F401 -- ensure stdout timestamps and daily logger file from startup

    args = add_store_true_cli_args(
        argparse.ArgumentParser(description=__doc__), ("--once", "a single step, then exit")
    ).parse_args()

    def _log_queue_corruption(exc, prefix: str = "queue corruption; pass aborted") -> None:
        _alert_queue_corruption(exc)
        print(f"[order_retry] {prefix}: {exc}")

    if args.once:
        if not oq.RETRY_ENABLED:
            print("[order_retry] RETRY_ENABLED=false \u2014 nothing to do (--once).")
            return 0
        try:
            print(f"[order_retry] single pass: {process_once(mkt)}")
            return 0
        except oq.RetryQueueCorruptionError as exc:
            _log_queue_corruption(exc)
            return 2

    single_instance("order_retry_worker")

    if not oq.RETRY_ENABLED:
        print("[order_retry] RETRY_ENABLED=false \u2014 worker ALIVE but inactive (idle).")
        _touch_worker_hb({"retry_enabled": False}, poll=60.0, force=True)
        while True:
            _touch_worker_hb({"retry_enabled": False}, poll=60.0)
            time.sleep(60)

    try:
        consolidated = oq.consolidate_deferred_streams()
        if consolidated:
            print(
                f"[order_retry] startup consolidation removed {len(consolidated)} "
                "superseded trend-deferred record(s)"
            )
    except oq.RetryQueueCorruptionError as exc:
        _log_queue_corruption(exc, "startup consolidation aborted")

    print(f"[order_retry] start (poll={WORKER_POLL_SEC:.0f}s, interval={oq.RETRY_INTERVAL_SEC:.0f}s, TTL={oq.RETRY_TTL_SEC:.0f}s)")
    _touch_worker_hb({"retry_enabled": True}, force=True)
    while True:
        try:
            hb_status = process_once(mkt)
            if hb_status["attempted"] or hb_status["expired"] or hb_status["observed"]:
                print(f"[order_retry] {hb_status}")
        except oq.RetryQueueCorruptionError as exc:
            hb_status = {"retry_enabled": True, "status": "corrupted", "error": f"{exc.__class__.__name__}: {exc}"}
            _log_queue_corruption(exc)
        except Exception as exc:
            hb_status = {"retry_enabled": True, "status": "error", "error": f"{exc.__class__.__name__}: {exc}"}
            print(f"[order_retry] pass error (continuing): {exc}")
        _touch_worker_hb(hb_status)
        time.sleep(WORKER_POLL_SEC)
    return 0


if __name__ == "__main__":
    sys.exit(main())
