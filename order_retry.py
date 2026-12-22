# order_retry.py
"""Provider-agnostic order lifecycle and persistent submission outbox.

``Instrument.place`` persists a valid intent before its provider submit and also
enqueues attempts rejected by an earlier guard; ``order_retry_worker.py`` is the
single consumer. Records are stored as JSONL under ``cachedb`` and queue mutations
are serialized with a cross-process file lock.
"""
import hashlib
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from botcore import (
    FileLock,
    _parse_bool_flag,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    exact_int,
    exact_nonneg_int,
    exact_pos_int,
    extract_order_id,
    load_dotenv,
    normalize_side,
    optional_env,
    required_bool_env,
    required_float_env,
    required_int_env,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    safe_pos_int,
)
from cachepaths import (
    canonical_symbol_key,
    normalize_venue_name,
)
from order_executor.models import RefusalDisposition
from order_executor.policy import (
    AMBIGUOUS_SUBMIT_REASONS,
    MARKET_ESCALATION_RETRY_TTL_SEC,
    classify_refusal_disposition,
    is_defer_wait_reason,
    is_protective_exit_kind,
    resolve_execution_policy,
)
from providers import order_id_context as rc
from providers.base import MarketDataProvider
from providers.execution_audit import ExecutionAudit, find_order_audit_record
from providers.order_ohlc_utils import extract_orig_qty
from providers.order_status_ssot import (
    STALE_ACCOUNT_CACHE_REASONS,
    classify_terminal_non_fill_bucket,
)
record_client_order_id = rc.record_client_order_id
from providers.strategy_executor import OrderStatus
from state_io import (
    parse_json_payload,
    parse_proc_stat_fields,
    read_text_file,
)
from state_stores.order_retry_queue import OrderRetryQueueStore

load_dotenv()

RETRY_ENABLED = required_bool_env("RETRY_ENABLED")
RETRY_INTERVAL_SEC = required_float_env("RETRY_INTERVAL_SEC")
RETRY_TTL_SEC = required_float_env("RETRY_TTL_SEC")
RETRY_MAX_ATTEMPTS = required_int_env("RETRY_MAX_ATTEMPTS")
RETRY_PRICE_TOL = required_float_env("RETRY_PRICE_TOL")
RETRY_DEDUP = required_bool_env("RETRY_DEDUP")
RETRY_MAX_QUEUE = required_int_env("RETRY_MAX_QUEUE")
RETRY_CLAIM_LEASE_SEC = required_float_env("RETRY_CLAIM_LEASE_SEC")
RETRY_NOT_FOUND_MAX_AGE_SEC = required_float_env("RETRY_NOT_FOUND_MAX_AGE_SEC")
MAX_GLOBAL_ORDER_TTL_SEC = required_float_env("MAX_GLOBAL_ORDER_TTL_SEC")
_INVALID_RETRY_CONFIG = [
    msg for cond, msg in (
        (RETRY_INTERVAL_SEC <= 0, "RETRY_INTERVAL_SEC must be finite and > 0"),
        (RETRY_TTL_SEC <= 0, "RETRY_TTL_SEC must be finite and > 0"),
        (RETRY_CLAIM_LEASE_SEC <= 0, "RETRY_CLAIM_LEASE_SEC must be finite and > 0"),
        (RETRY_NOT_FOUND_MAX_AGE_SEC <= 0, "RETRY_NOT_FOUND_MAX_AGE_SEC must be finite and > 0"),
        (not 0 <= RETRY_PRICE_TOL < 1, "RETRY_PRICE_TOL must be finite, >= 0, and < 1"),
        (RETRY_MAX_ATTEMPTS < 0, "RETRY_MAX_ATTEMPTS must be >= 0"),
        (RETRY_MAX_QUEUE < 0, "RETRY_MAX_QUEUE must be >= 0"),
    ) if cond
]
if _INVALID_RETRY_CONFIG:
    raise ValueError("Invalid order-retry configuration: " + "; ".join(_INVALID_RETRY_CONFIG))

POSSIBLY_SUBMITTED_REASONS = frozenset({""}) | AMBIGUOUS_SUBMIT_REASONS
INFLIGHT_SUBMISSION_STATES: frozenset[str] = frozenset({"producer_claimed", "unknown"})


def record_lifecycle(rec: object, default: str = "submit_pending") -> str:
    if not isinstance(rec, dict):
        return ""
    raw = rec.get("lifecycle")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    return s.lower() if (s := clean_scalar_str(raw)) is not None else ""


def submission_requires_reconciliation(rec) -> bool:
    """Return whether a persisted intent might already have reached its venue."""
    if not isinstance(rec, dict):
        return False
    submission_state = (clean_scalar_str(rec.get("submission_state")) or "").lower()
    if submission_state == "refused":
        return False
    if submission_state in INFLIGHT_SUBMISSION_STATES:
        return True
    return (clean_scalar_str(rec.get("last_failure_reason")) or "").lower() in POSSIBLY_SUBMITTED_REASONS


def is_possibly_submitted(rec):
    """Return whether an intent may already exist at its configured venue."""
    if record_lifecycle(rec) != "submit_pending":
        return False
    return submission_requires_reconciliation(rec)


def is_non_failure_deferral(reason):
    """Return whether a pre-submit refusal pauses attempts and retry TTL."""
    return classify_refusal_disposition(reason) == RefusalDisposition.DEFERRED


_DEFAULT_QUEUE_FILE = OrderRetryQueueStore.default_queue_file()
QUEUE_FILE = _DEFAULT_QUEUE_FILE
LOCK_FILE = OrderRetryQueueStore.default_lock_file()


def resolve_queue_filepath(path=None) -> str:
    """Return canonical resolved path for ``QUEUE_FILE`` (or ``path``)."""
    return OrderRetryQueueStore.resolve_queue_path(QUEUE_FILE if path is None else path)


def resolve_queue_sidecar_path(filename: str) -> str:
    """Return absolute path for a sidecar state file next to the resolved ``QUEUE_FILE``."""
    return OrderRetryQueueStore.resolve_sidecar_path(filename, queue_path=QUEUE_FILE)


def _process_start_identity(pid):
    """Return a Linux boot/process-start identity that survives PID reuse."""
    pid_i = exact_pos_int(pid, default=None)
    if pid_i is None:
        raise ValueError("process PID must be a positive integer")
    raw_stat = read_text_file(f"/proc/{pid_i}/stat", encoding="ascii").strip()
    _, fields = parse_proc_stat_fields(raw_stat, min_fields=20)
    if fields[0] in {"Z", "X", "x"}:
        raise ProcessLookupError(f"process {pid_i} is not running")
    start_ticks = exact_pos_int(fields[19], default=None)
    if start_ticks is None:
        raise ValueError("process start time must be positive")
    boot_id = read_text_file("/proc/sys/kernel/random/boot_id", encoding="ascii").strip()
    if not boot_id:
        raise ValueError("kernel boot ID is unavailable")
    return f"linux:{boot_id}:{start_ticks}"


def producer_claim_owner_state(record):
    """Return alive, dead, mismatched, or unknown for a producer claim."""
    if not isinstance(record, dict):
        return "unknown"
    pid_i = safe_pos_int(record.get("producer_pid"), default=None)
    start_identity = clean_scalar_str(record.get("producer_process_start_id"))
    if pid_i is None or not start_identity:
        return "unknown"
    try:
        current_identity = _process_start_identity(pid_i)
    except (FileNotFoundError, ProcessLookupError):
        return "dead"
    except (OSError, TypeError, ValueError, OverflowError):
        return "unknown"
    return "alive" if current_identity == start_identity else "mismatched"


class RetryQueueCorruptionError(RuntimeError):
    """Raised when the durable retry queue cannot be parsed completely."""

    def __init__(self, path, line_number, raw_line, detail):
        digest = hashlib.sha256(raw_line.encode("utf-8", errors="replace")).hexdigest()[:20]
        self.path = os.path.abspath(path)
        self.line_number = exact_nonneg_int(line_number, default=0)
        self.fingerprint = f"{self.path}:{self.line_number}:{digest}"
        super().__init__(
            f"Malformed order-retry queue JSONL at {self.path}:{self.line_number}: {detail}. "
            "The queue was left untouched."
        )


@contextmanager
def _locked_queue(*, validate: bool = False):
    os.makedirs(os.path.dirname(resolve_queue_filepath()), exist_ok=True)
    with FileLock(LOCK_FILE):
        yield _read_nolock(validate=validate)


def _remove_matching_locked(predicate, *, validate: bool = False) -> list[dict]:
    with _locked_queue(validate=validate) as existing:
        removed, retained = [], []
        for rec in existing:
            if predicate(rec):
                removed.append(rec)
            else:
                retained.append(rec)
        if removed:
            _write_nolock(retained)
        return removed


def _read_nolock(*, validate=False):
    """Read the complete queue or fail closed while the caller holds the lock."""
    raw_lines = OrderRetryQueueStore.read_lines_nolock(QUEUE_FILE)
    if not raw_lines:
        return []
    items = []
    for line_number, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = parse_json_payload(line)
        except (TypeError, ValueError) as exc:
            raise RetryQueueCorruptionError(QUEUE_FILE, line_number, raw_line, str(exc)) from exc
        if not isinstance(item, dict):
            raise RetryQueueCorruptionError(
                QUEUE_FILE, line_number, raw_line, f"expected a JSON object, got {type(item).__name__}"
            )
        if validate and not valid_record(item):
            raise RetryQueueCorruptionError(
                QUEUE_FILE, line_number, raw_line, "record failed semantic validation"
            )
        items.append(item)
    return items


def _client_order_id(record_id, revision, prefix="OR"):
    """Return a Binance-compatible stable ID for one queued intent revision."""
    rec_id_s = clean_order_id(record_id) or "00000000"
    rev_str = str(exact_nonneg_int(revision, default=0))
    max_pfx_len = max(1, 36 - 1 - 8 - 1 - len(rev_str))
    raw_pfx = clean_scalar_str(prefix) or "OR"
    pfx = raw_pfx.rstrip("_")[:max_pfx_len].rstrip("_") or "OR"
    overhead = len(pfx) + 1 + len(rev_str) + 1
    hash_len = max(8, min(24, 36 - overhead))
    return f"{pfx}_{rec_id_s[:hash_len]}_{rev_str}"[:36]


def valid_record(rec):
    """Return whether a persisted record is safe to evaluate or submit."""
    if not isinstance(rec, dict):
        return False
    qty = safe_pos_float(rec.get("qty"), default=None)
    created = safe_pos_float(rec.get("created_ts"), default=None)
    revision = exact_int(rec.get("revision", 0), default=-1)
    if qty is None or created is None or revision < 0:
        return False
    lifecycle = record_lifecycle(rec)
    lifecycle_ok = lifecycle in {"awaiting_cancel", "submit_pending", "accepted"}
    if lifecycle == "accepted" and extract_order_id(rec.get("order_id")) is None:
        lifecycle_ok = False
    if lifecycle == "awaiting_cancel":
        if (
            extract_order_id(rec.get("replaces_order_id")) is None
            or safe_pos_float(rec.get("replaces_original_qty"), default=None) is None
        ):
            lifecycle_ok = False
    side_u = normalize_side(rec.get("side"), require_str=True)
    return bool(
        clean_order_id(rec.get("id"))
        and _canonical_queue_symbol(rec.get("symbol"))
        and side_u in {"BUY", "SELL"}
        and lifecycle_ok
    )


_TIMING_DEFERRAL_REASONS = frozenset({
    "trend_deferred", "medium_trend_deferred", "defer_wait",
})

_CONSOLIDATED_DEFERRAL_REASONS = frozenset({
    "balance_unavailable", "daily_limit", "defer_wait", "insufficient_funds", "trend_deferred",
    "medium_trend_deferred", "medium_trend_qty_zero", "profit_guard",
    "intelligence_guard", "qty_zero_after_policy", "qty_zero_after_weight", "symbol_cap",
})


def _set_retry_unlock(rec: dict, unlock) -> None:
    """Keep on ``rec`` what its last refusal waits for (``Instrument`` records it for a symbol-cap refusal)."""
    if isinstance(unlock, dict):
        rec["retry_unlock"] = dict(unlock)
    else:
        rec.pop("retry_unlock", None)


def pending_cap_unlock(rec) -> Optional[dict]:
    """The state a pending record refused by the per-symbol exposure cap waits for, or None for any other record."""
    if (
        not isinstance(rec, dict)
        or record_lifecycle(rec) != "submit_pending"
        or submission_requires_reconciliation(rec)
    ):
        return None
    unlock = rec.get("retry_unlock")
    return unlock if rec.get("last_failure_reason") == "symbol_cap" and isinstance(unlock, dict) else None


def cap_still_binds(unlock: dict, held_qty, nav_usd) -> bool:
    """Pure: whether the per-symbol exposure cap still refuses a BUY that ``unlock`` recorded: either the cap is
    zero, or no fill has changed the held base quantity (within float tolerance) and the NAV has not risen past
    the level that leaves tradable room under the cap. An unknown input lets the retry go, so ``Instrument.place``
    decides."""
    if not isinstance(unlock, dict):
        return False
    if unlock.get("cap_zero") is True:
        return True
    held_then = safe_nonneg_float(unlock.get("held_qty"), default=None)
    nav_needed = safe_pos_float(unlock.get("nav_needed"), default=None)
    held_now = safe_nonneg_float(held_qty, default=None)
    nav_now = safe_pos_float(nav_usd, default=None)
    if None in (held_then, nav_needed, held_now, nav_now):
        return False
    held_tol = max(1e-12, abs(held_then) * 1e-9)
    return abs(held_now - held_then) <= held_tol and nav_now <= nav_needed


def _is_timing_deferral_reason(reason: object) -> bool:
    return reason in _TIMING_DEFERRAL_REASONS or is_defer_wait_reason(reason)


def _is_consolidated_deferral_reason(reason: object) -> bool:
    return reason in _CONSOLIDATED_DEFERRAL_REASONS or is_defer_wait_reason(reason)


def _canonical_queue_symbol(sym) -> str:
    raw = clean_upper_scalar(sym)
    return canonical_symbol_key(raw) if raw else ""


def _record_kind(rec: dict) -> Optional[str]:
    pk = rec.get("place_kwargs") if isinstance(rec.get("place_kwargs"), dict) else {}
    return clean_scalar_str(rec.get("kind")) or clean_scalar_str(pk.get("kind"))


def _is_signal_stream_kind(kind) -> bool:
    """Whether ``kind`` is a tradeall impulse signal (``_FAST_IMPULSE_KIND_PREFIXES``): all of them, for one symbol
    and side, are one order stream, so the queue keeps one entry for it whichever signal refused last."""
    return (clean_scalar_str(kind) or "").startswith(_FAST_IMPULSE_KIND_PREFIXES)


def _same_order_stream(left: dict, right: dict) -> bool:
    """Whether two records carry one order intent: one venue, symbol, side and kind (``_is_signal_stream_kind``)."""
    left_provider = normalize_venue_name(left.get("provider_name"))
    right_provider = normalize_venue_name(right.get("provider_name"))
    left_sym = _canonical_queue_symbol(left.get("symbol"))
    left_kind, right_kind = _record_kind(left), _record_kind(right)
    left_side = normalize_side(left.get("side"))
    return bool(
        (not left_provider or not right_provider or left_provider == right_provider)
        and left_sym
        and left_sym == _canonical_queue_symbol(right.get("symbol"))
        and left_side in {"BUY", "SELL"}
        and left_side == normalize_side(right.get("side"))
        and (left_kind == right_kind or (_is_signal_stream_kind(left_kind) and _is_signal_stream_kind(right_kind)))
    )


def _same_deferred_stream(left, right):
    """Return whether two pending pre-submit deferrals represent one current intent."""
    if any(
        not isinstance(item, dict)
        or record_lifecycle(item) != "submit_pending"
        or not _is_consolidated_deferral_reason(item.get("last_failure_reason"))
        for item in (left, right)
    ):
        return False
    return _same_order_stream(left, right)


def _continue_signal_entry(rec: dict, stream: list, now: float) -> None:
    """Make the new refusal ``rec`` of a signal stream the continuation of its live entries ``stream``: the TTL clock
    stays the first signal's, so a new signal never restarts it, and the counts of the entries it supersedes add up.
    An entry the worker holds stays beside ``rec`` with its own counts; the claim does not prolong its clock."""
    if not _is_signal_stream_kind(_record_kind(rec)):
        return
    for item in (i for i in stream if not is_expired({**i, "claim_until": 0.0, "submission_state": "refused"}, now)):
        started = safe_pos_float(item.get("ttl_started_ts"), default=None) or safe_pos_float(item.get("created_ts"), default=None)
        if started is not None and started < rec["ttl_started_ts"]:
            rec["ttl_started_ts"] = started
        old = item.get("signals") if _safe_to_evict_for_capacity(item) else None
        for name, seen in (old.items() if isinstance(old, dict) else ()):
            if isinstance(seen, dict):
                cur = rec["signals"].setdefault(name, {"n": 0, "last": 0.0})
                cur["n"] += safe_nonneg_int(seen.get("n"), default=0)
                cur["last"] = max(cur["last"], safe_nonneg_float(seen.get("last"), default=0.0) or 0.0)
    if rec.get("ttl_sec") is not None:
        rec["expires_at_ts"] = rec["ttl_started_ts"] + rec["ttl_sec"]


def _without_fulfilled_signal_entries(items: list, accepted: dict) -> list:
    """``items`` without the pending entries of the signal stream that the ``accepted`` order of it fulfilled, also
    one the worker has claimed and not sent yet: its ``begin_claimed_submit`` then finds nothing to send."""
    closed = {
        id(item) for item in items
        if item is not accepted and _never_dispatched(item) and _same_order_stream(item, accepted)
    }
    if closed:
        print(f"[order_retry] accepted {accepted.get('side')} {accepted.get('symbol')} order fulfils its signal "
              f"stream: closed {len(closed)} pending entry(ies)")
    return [item for item in items if id(item) not in closed]


_PRIOR_VENUE_EVIDENCE_KEYS = (
    "order_id", "accepted_ts", "submit_status", "venue_status",
    "status_error", "order_history", "replaces_order_id", "replaces_original_qty",
)


def _has_prior_venue_evidence(rec):
    """Return whether a record may represent an order or terminal remainder."""
    if record_lifecycle(rec) != "submit_pending":
        return True
    if any(rec.get(key) not in (None, "", [], {}) for key in _PRIOR_VENUE_EVIDENCE_KEYS):
        return True
    if (clean_scalar_str(rec.get("last_failure_reason")) or "").lower().startswith("terminal_"):
        return True
    for key in ("delivered_qty", "filled_qty", "filled_cost", "filled_fee"):
        value = rec.get(key)
        if value not in (None, ""):
            num = safe_float(value, default=None)
            if num is None or num != 0:
                return True
    requested = safe_float(rec.get("requested_qty_total"), default=None)
    remaining = safe_float(rec.get("qty"), default=None)
    if requested is None or remaining is None:
        return rec.get("requested_qty_total") not in (None, "")
    return abs(requested - remaining) > max(1e-12, abs(requested) * 1e-9)


_TRADEALL_KIND_PREFIXES = (
    "kalman_primary_", "small_window_", "accel_surge_", "accel_plunge_",
    "trend_confirmed_", "consistent_or_old_", "slope<=", "slope>=",
)


def _set_safe_to_discard(rec, eligible):
    """Persist explicit pre-submit discard eligibility, or fail closed."""
    if eligible and not _has_prior_venue_evidence(rec):
        rec["safe_to_discard"] = True
    else:
        rec.pop("safe_to_discard", None)


def _never_dispatched(rec):
    """Return whether no attempt of this pending record can have reached its venue, whoever holds its claim."""
    return bool(
        rec.get("safe_to_discard") is True
        and not is_possibly_submitted(rec)
        and not _has_prior_venue_evidence(rec)  # Covers every lifecycle other than submit_pending.
    )


def _safe_to_evict_for_capacity(rec):
    """Return whether capacity pressure may safely discard this record: never dispatched, and in nobody's hands."""
    return _never_dispatched(rec) and not any(key in rec for key in ("claim_token", "claim_revision", "claim_until"))


def _shift_ttl_after_deferral(rec: dict, previous_reason, next_reason, prev_attempts: int, prev_last_ts, now: float) -> None:
    def_since = safe_pos_float(rec.pop("deferred_since_ts", None), default=None)
    if _is_signal_stream_kind(_record_kind(rec)):
        return  # A signal keeps its first signal's clock, which also runs while it is deferred (``is_expired``).
    if is_non_failure_deferral(previous_reason) and not is_non_failure_deferral(next_reason):
        if prev_attempts == 0:
            rec["ttl_started_ts"] = now
        else:
            ttl_ts = safe_pos_float(rec.get("ttl_started_ts"), default=None)
            anchor_ts = def_since if def_since is not None else prev_last_ts
            if anchor_ts is not None and ttl_ts is not None and now > anchor_ts >= ttl_ts:
                rec["ttl_started_ts"] = ttl_ts + (now - anchor_ts)


def _sanitize_place_kwargs(place_kwargs) -> dict:
    return {
        k: (sorted(str(x) for x in v) if isinstance(v, (set, frozenset)) else v)
        for k, v in dict(place_kwargs or {}).items()
    }


def enqueue(
    symbol, side, qty, place_kwargs=None, requested_price=None, ref_price=None,
    now=None, created_ts=None, attempts=0, last_attempt_ts=0.0,
    failure_reason=None, *, provider_name=None, intent_id=None, kind=None,
    lifecycle="submit_pending", replaces_order_id=None,
    replaces_original_qty=None, _producer_lease_sec=None, ttl_sec=None,
    submission_state=None, unlock=None,
):
    """Persist a submission or a pre-cancel replacement under the queue lock. ``unlock`` is what the refusal of
    the submission waits for (``pending_cap_unlock``)."""
    if not RETRY_ENABLED:
        return None
    lifecycle = (clean_scalar_str(lifecycle) or "").lower()
    if lifecycle not in {"submit_pending", "awaiting_cancel"}:
        return None
    clean_rep_oid = extract_order_id(replaces_order_id) if lifecycle == "awaiting_cancel" else None
    if lifecycle == "awaiting_cancel":
        replaces_original_qty = safe_pos_float(replaces_original_qty, default=None)
        if clean_rep_oid is None or replaces_original_qty is None:
            return None
    if _producer_lease_sec is not None:
        _producer_lease_sec = safe_pos_float(_producer_lease_sec, default=None)
        if _producer_lease_sec is None or lifecycle != "submit_pending":
            return None
        producer_pid = os.getpid()
        try:
            producer_process_start_id = _process_start_identity(producer_pid)
        except (OSError, ProcessLookupError, TypeError, ValueError, OverflowError):
            return None
    else:
        producer_pid = None
        producer_process_start_id = None
    if any(
        isinstance(x, bool)
        for x in (
            symbol, side, qty, now, created_ts, attempts,
            last_attempt_ts, intent_id, provider_name, kind, failure_reason,
            submission_state,
        )
    ):
        return None
    symbol = clean_scalar_str(symbol)
    sym_key = _canonical_queue_symbol(symbol)
    now_f = safe_pos_float(time.time() if now is None else now, default=None)
    side_u = normalize_side(side)
    qty_f = safe_pos_float(qty, default=None)
    if not symbol or not sym_key or side_u not in {"BUY", "SELL"} or qty_f is None or now_f is None:
        return None
    qty, now = qty_f, now_f
    cts = safe_pos_float(now if created_ts is None else created_ts, default=None)
    attempts_i = exact_int(attempts, default=-1)
    last_attempt_f = safe_float(last_attempt_ts, default=None)
    if cts is None or attempts_i < 0 or last_attempt_f is None:
        return None
    attempts, last_attempt_ts = attempts_i, last_attempt_f
    record_id = uuid.uuid4().hex
    prov_clean = clean_scalar_str(provider_name)
    kind_clean = clean_scalar_str(kind)
    iid_clean = clean_order_id(intent_id)
    fail_clean = clean_scalar_str(failure_reason)
    sub_state_clean = (clean_scalar_str(submission_state) or "").lower() or None
    base_placement = _sanitize_place_kwargs(place_kwargs)
    placement = dict(base_placement)
    owner_clean = clean_scalar_str(placement.get("owner"))
    owner_pfx = rc.resolve_owner_cid_prefix(owner_clean) if owner_clean else None
    prefix = clean_scalar_str(placement.get("prefix")) or (
        f"{owner_pfx or owner_clean}_OR" if owner_clean else None
    )
    eff_kind = kind_clean or clean_scalar_str(placement.get("kind"))
    if not prefix and eff_kind:
        parent_owner = (clean_scalar_str(placement.get("parent_owner")) or "").lower()
        if "monitor_order_replace" in eff_kind:
            prefix = rc.resolve_monitororder_replace_prefix(parent_owner)
        elif eff_kind in {"STOP", "TP"}:
            prefix = "MT_OR"
        elif eff_kind == "trend_signal" or eff_kind.startswith(_TRADEALL_KIND_PREFIXES):
            prefix = "TA_OR"
        elif eff_kind.lower().startswith("assetguardian"):
            prefix = "AG_OR"
    if not prefix and (mod_pfx := rc.resolve_owner_cid_prefix(clean_scalar_str(placement.get("module")))):
        prefix = f"{mod_pfx}_OR"
    prefix = prefix or "OR"
    placement.setdefault("client_order_id", _client_order_id(record_id, 0, prefix=prefix))
    raw_ttl = ttl_sec if ttl_sec is not None else (placement.get("ttl_sec") if placement else None)
    custom_ttl = safe_pos_float(raw_ttl, default=None)
    if custom_ttl is not None:
        custom_ttl = min(custom_ttl, MAX_GLOBAL_ORDER_TTL_SEC)
    requested_price = safe_pos_float(requested_price, default=None)
    ref_price = safe_pos_float(ref_price, default=None)
    rec = {
        "id": record_id, "prefix": prefix,
        "intent_id": iid_clean or f"outbox-{record_id}",
        "provider_name": prov_clean,
        "symbol": symbol, "side": side_u, "kind": kind_clean,
        "qty": qty, "requested_qty_total": qty, "delivered_qty": 0.0,
        "place_kwargs": placement, "requested_price": requested_price, "ref_price": ref_price,
        "created_ts": cts, "attempts": attempts, "last_attempt_ts": last_attempt_ts,
        "last_failure_reason": fail_clean,
        "ttl_started_ts": cts, "revision": 0, "lifecycle": lifecycle,
    }
    if custom_ttl is not None:
        rec["ttl_sec"] = custom_ttl
        rec["expires_at_ts"] = cts + custom_ttl
    _set_retry_unlock(rec, unlock)
    if _is_signal_stream_kind(eff_kind):
        # Which signals wanted this entry, for analysis: ``_continue_signal_entry`` adds the earlier ones.
        rec["signals"] = {clean_scalar_str(placement.get("motivation")) or eff_kind: {"n": 1, "last": now}}
    if lifecycle == "awaiting_cancel":
        rec["replaces_order_id"] = clean_rep_oid
        rec["replaces_original_qty"] = replaces_original_qty
    _set_safe_to_discard(
        rec,
        lifecycle == "submit_pending"
        and (
            is_non_failure_deferral(rec.get("last_failure_reason"))
            or (_producer_lease_sec is None and _is_consolidated_deferral_reason(rec.get("last_failure_reason")))
        ),
    )
    if _producer_lease_sec is not None:
        rec["claim_token"] = uuid.uuid4().hex
        rec["claim_until"] = now + _producer_lease_sec
        rec["claim_revision"] = safe_nonneg_int(rec.get("revision"), default=0)
        rec["submission_state"] = "producer_claimed"
        rec["producer_pid"] = producer_pid
        rec["producer_process_start_id"] = producer_process_start_id
    elif sub_state_clean:
        rec["submission_state"] = sub_state_clean
    provider_key = normalize_venue_name(prov_clean)
    with _locked_queue() as existing:
        if lifecycle == "awaiting_cancel":
            for item in existing:
                if (
                    record_lifecycle(item, default="") == "awaiting_cancel"
                    and normalize_venue_name(item.get("provider_name")) == provider_key
                    and _canonical_queue_symbol(item.get("symbol")) == sym_key
                    and normalize_side(item.get("side")) == side_u
                    and extract_order_id(item.get("replaces_order_id")) == clean_rep_oid
                ):
                    claim_until = safe_float(item.get("claim_until"), default=0.0) or 0.0
                    item_sub_state = (clean_scalar_str(item.get("submission_state")) or "").lower()
                    if claim_until <= now and item_sub_state not in INFLIGHT_SUBMISSION_STATES and not item.get("status_error"):
                        existing_cid = record_client_order_id(item)
                        updated_place = dict(base_placement)
                        if existing_cid:
                            updated_place["client_order_id"] = existing_cid
                        else:
                            updated_place.setdefault(
                                "client_order_id",
                                _client_order_id(
                                    item.get("id", record_id),
                                    safe_nonneg_int(item.get("revision"), default=0),
                                    prefix=item.get("prefix") or prefix,
                                ),
                            )
                        item["place_kwargs"] = updated_place
                        if requested_price is not None:
                            item["requested_price"] = requested_price
                        if ref_price is not None:
                            item["ref_price"] = ref_price
                        _set_record_qty(item, qty)
                        item["replaces_original_qty"] = replaces_original_qty
                        if kind_clean:
                            item["kind"] = kind_clean
                        if fail_clean is not None:
                            item["last_failure_reason"] = fail_clean
                        if custom_ttl is not None:
                            item["ttl_sec"] = custom_ttl
                            item["expires_at_ts"] = cts + custom_ttl
                        _write_nolock(existing)
                    return item.get("id")
        if (
            lifecycle == "submit_pending"
            and (
                _is_timing_deferral_reason(fail_clean)
                or (not RETRY_DEDUP and _is_consolidated_deferral_reason(fail_clean))
            )
        ):
            stream = [item for item in existing if _same_deferred_stream(item, rec)]
            _continue_signal_entry(rec, stream, now)
            superseded_ids = {id(item) for item in stream if _safe_to_evict_for_capacity(item)}
            if superseded_ids:
                existing = [item for item in existing if id(item) not in superseded_ids]
                seen = rec.get("signals") or {}
                print(
                    f"[order_retry] consolidated {len(superseded_ids)} older "
                    f"deferred ({fail_clean}) {side_u} {symbol} record(s) into the latest intent"
                    + (" (signals: " + ", ".join(f"{k}={v['n']}" for k, v in seen.items()) + ")" if seen else "")
                )
        if RETRY_DEDUP and lifecycle == "submit_pending" and _producer_lease_sec is None:
            for e in existing:
                if not _safe_to_evict_for_capacity(e):
                    continue
                e_provider = normalize_venue_name(e.get("provider_name"))
                if (
                    _canonical_queue_symbol(e.get("symbol")) == sym_key
                    and normalize_side(e.get("side")) == side_u
                    and record_lifecycle(e) == "submit_pending"
                    and (not provider_key or not e_provider or provider_key == e_provider)
                ):
                    e["requested_price"] = requested_price
                    e["ref_price"] = ref_price
                    _set_record_qty(e, qty)
                    revision = safe_nonneg_int(e.get("revision"), default=0) + 1
                    refreshed_kwargs = dict(base_placement)
                    pfx = (
                        clean_scalar_str(e.get("prefix"))
                        or clean_scalar_str(refreshed_kwargs.get("prefix"))
                        or prefix
                        or "OR"
                    )
                    refreshed_kwargs.setdefault(
                        "client_order_id", _client_order_id(e.get("id", record_id), revision, prefix=pfx)
                    )
                    e["prefix"] = pfx
                    e["place_kwargs"] = refreshed_kwargs
                    e["created_ts"] = min(safe_pos_float(e.get("created_ts"), default=cts) or cts, cts)
                    prev_attempts = max(0, exact_int(e.get("attempts"), 0))
                    prev_last_ts = safe_pos_float(e.get("last_attempt_ts"), default=None)
                    e["attempts"] = max(prev_attempts, safe_nonneg_int(attempts, default=0))
                    e["last_attempt_ts"] = max(
                        safe_nonneg_float(e.get("last_attempt_ts"), default=0.0) or 0.0,
                        safe_nonneg_float(last_attempt_ts, default=0.0) or 0.0,
                    )
                    previous_reason = e.get("last_failure_reason")
                    next_reason = fail_clean
                    _shift_ttl_after_deferral(
                        e, previous_reason, next_reason, prev_attempts, prev_last_ts, now,
                    )
                    e["last_failure_reason"] = next_reason
                    _set_retry_unlock(e, unlock)
                    e["provider_name"] = prov_clean
                    e["intent_id"] = iid_clean or clean_order_id(e.get("intent_id")) or f"outbox-{e.get('id', record_id)}"
                    e["kind"] = kind_clean
                    e["lifecycle"] = "submit_pending"
                    if custom_ttl is not None:
                        e["ttl_sec"] = custom_ttl
                        e["expires_at_ts"] = cts + custom_ttl
                    else:
                        e.pop("ttl_sec", None)
                        e.pop("expires_at_ts", None)
                    e.pop("order_id", None)
                    if sub_state_clean:
                        e["submission_state"] = sub_state_clean
                    _set_safe_to_discard(
                        e,
                        is_non_failure_deferral(e.get("last_failure_reason"))
                        or _is_consolidated_deferral_reason(e.get("last_failure_reason")),
                    )
                    e["revision"] = revision
                    _write_nolock(existing)
                    return e.get("id")
        if RETRY_MAX_QUEUE > 0 and len(existing) >= RETRY_MAX_QUEUE:
            pending = [
                (index, item) for index, item in enumerate(existing)
                if record_lifecycle(item) == "submit_pending"
                and _safe_to_evict_for_capacity(item)
            ]
            deferred = [
                pair for pair in pending
                if _is_timing_deferral_reason(pair[1].get("last_failure_reason"))
            ]
            candidates = deferred or pending
            remove_count = len(existing) - RETRY_MAX_QUEUE + 1
            if len(candidates) < remove_count:
                reason_msg = (
                    f"queue full ({len(existing)}/{RETRY_MAX_QUEUE}); "
                    f"cannot enqueue {side_u} {symbol} because every record is protected"
                    if not candidates
                    else f"queue over capacity ({len(existing)}/{RETRY_MAX_QUEUE}); "
                    f"cannot enqueue {side_u} {symbol} without evicting protected records"
                )
                print(f"[order_retry] {reason_msg}")
                return None
            victims = sorted(
                candidates, key=lambda pair: safe_nonneg_float(pair[1].get("created_ts"), default=0.0)
            )[:remove_count]
            victim_ids = {id(item) for _, item in victims}
            existing = [item for item in existing if id(item) not in victim_ids]
            evicted = victims[0][1]
            print(
                f"[order_retry] queue full ({len(existing) + len(victims)}/{RETRY_MAX_QUEUE}); "
                f"replaced {len(victims)} oldest pending record(s), starting with "
                f"{evicted.get('side')} {evicted.get('symbol')} id={evicted.get('id')}, with {side_u} {symbol}"
            )
        _write_nolock(existing + [rec])
    return dict(rec) if _producer_lease_sec is not None else rec["id"]


def enqueue_claimed(
    symbol, side, qty, place_kwargs=None, requested_price=None,
    ref_price=None, now=None, created_ts=None, attempts=0,
    last_attempt_ts=0.0, failure_reason=None, *, provider_name=None,
    intent_id=None, kind=None, lease_sec=None, ttl_sec=None,
):
    """Atomically persist and lease one unique producer-owned submission."""
    default_lease = RETRY_INTERVAL_SEC + RETRY_CLAIM_LEASE_SEC
    lease = safe_pos_float(default_lease if lease_sec is None else lease_sec, default=None)
    if lease is None or lease <= RETRY_INTERVAL_SEC:
        return None
    return enqueue(
        symbol, side, qty, place_kwargs, requested_price, ref_price,
        now=now, created_ts=created_ts, attempts=attempts,
        last_attempt_ts=last_attempt_ts, failure_reason=failure_reason,
        provider_name=provider_name, intent_id=intent_id, kind=kind,
        lifecycle="submit_pending", _producer_lease_sec=lease,
        ttl_sec=ttl_sec,
    )


def _matches_exact_claim(
    record: dict,
    claim_snapshot: dict,
    snapshot_client_id: Optional[str] = None,
    *,
    require_client_id: bool = True,
    require_record_claim_revision: bool = True,
) -> bool:
    if (
        record.get("id") != claim_snapshot.get("id")
        or record.get("claim_token") != claim_snapshot.get("claim_token")
        or exact_int(record.get("revision"), 0) != exact_int(claim_snapshot.get("claim_revision"), -1)
    ):
        return False
    if require_record_claim_revision and (
        exact_int(record.get("claim_revision"), -1) != exact_int(claim_snapshot.get("claim_revision"), -2)
    ):
        return False
    if require_client_id:
        return snapshot_client_id is not None and record_client_order_id(record) == snapshot_client_id
    return True


def _rotate_record_client_order_id(rec: dict, *, sync_claim: Optional[dict] = None) -> tuple[int, str]:
    """Increment ``rec['revision']`` and mint a fresh revision-scoped ``client_order_id``."""
    revision = max(0, exact_int(rec.get("revision"), 0)) + 1
    rec["revision"] = revision
    placement = dict(rec.get("place_kwargs") or {})
    new_cid = _client_order_id(
        rec.get("id", ""), revision, prefix=rec.get("prefix") or placement.get("prefix") or "OR"
    )
    rec["place_kwargs"] = {**placement, "client_order_id": new_cid}
    if isinstance(sync_claim, dict):
        rec["claim_revision"] = revision
        sync_claim["revision"] = revision
        sync_claim["claim_revision"] = revision
        sync_claim["place_kwargs"] = dict(rec["place_kwargs"])
    return revision, new_cid


def _set_record_qty(rec: dict, qty: float) -> None:
    rec["qty"] = qty
    rec["requested_qty_total"] = safe_nonneg_float(rec.get("delivered_qty"), default=0.0) + qty


def _apply_claim_qty_and_scale(record: dict, existing: list, qty=None, applied_scale=None) -> dict:
    q_val = safe_pos_float(qty, default=None)
    if q_val is not None:
        _set_record_qty(record, q_val)
    if applied_scale is not None:
        s_val = safe_pos_float(applied_scale, default=None)
        if s_val is not None and s_val < 1.0:
            pk = dict(record.get("place_kwargs") or {})
            pk["applied_scale"] = s_val
            record["place_kwargs"] = pk
    refreshed = dict(record)
    _write_nolock(existing)
    return refreshed


def update_claimed_qty(claim_snapshot, qty, *, now=None, applied_scale=None):
    """Durably update the requested quantity of an exact claimed intent before submit."""
    if not isinstance(claim_snapshot, dict):
        return None
    q_val = safe_pos_float(qty, default=None)
    snapshot_client_id = record_client_order_id(claim_snapshot)
    if q_val is None or not snapshot_client_id:
        return None
    with _locked_queue() as existing:
        for record in existing:
            if _matches_exact_claim(record, claim_snapshot, snapshot_client_id):
                return _apply_claim_qty_and_scale(record, existing, q_val, applied_scale)
    return None


def _claim_lease_active(claim_until, now_f: float, *, lease_sec=None) -> bool:
    """Return whether ``claim_until`` represents a plausible active lease (ignoring corrupt far-future leases)."""
    cu = safe_nonneg_float(claim_until, default=0.0) or 0.0
    if cu <= now_f:
        return False
    max_lease = max(
        safe_pos_float(lease_sec, default=0.0) or 0.0,
        safe_pos_float(RETRY_CLAIM_LEASE_SEC, default=0.0) or 0.0,
        3600.0,
    )
    return (cu - now_f) <= max_lease + 60.0


def begin_claimed_submit(claim_snapshot, *, now=None, lease_sec=None, qty=None, applied_scale=None):
    """Durably mark one exact claimed revision possibly submitted."""
    if not isinstance(claim_snapshot, dict):
        return None
    now_f = safe_pos_float(time.time() if now is None else now, default=None)
    lease_f = safe_pos_float(RETRY_CLAIM_LEASE_SEC if lease_sec is None else lease_sec, default=None)
    snapshot_client_id = record_client_order_id(claim_snapshot)
    if now_f is None or lease_f is None or not snapshot_client_id:
        return None
    current_pid = os.getpid()
    try:
        current_start_identity = _process_start_identity(current_pid)
    except (OSError, ProcessLookupError, TypeError, ValueError, OverflowError):
        return None
    with _locked_queue() as existing:
        for record in existing:
            if _matches_exact_claim(record, claim_snapshot, snapshot_client_id):
                _set_safe_to_discard(record, False)
                record["producer_pid"] = current_pid
                record["producer_process_start_id"] = current_start_identity
                record["submission_state"] = "producer_claimed"
                prev_cu = safe_nonneg_float(record.get("claim_until"), default=0.0) or 0.0
                base_cu = prev_cu if _claim_lease_active(prev_cu, now_f, lease_sec=lease_f) else 0.0
                record["claim_until"] = max(base_cu, now_f + lease_f)
                return _apply_claim_qty_and_scale(record, existing, qty, applied_scale)
    return None


def load_all():
    """Return all queued entries under lock, failing closed on any corruption."""
    with _locked_queue() as existing:
        return existing


def _safe_load_all() -> list:
    try:
        return load_all()
    except Exception:
        return []


def _active_order_keys(r: dict) -> tuple[str, ...]:
    if not isinstance(r, dict):
        return ()
    lc = record_lifecycle(r, default="")
    if lc != "accepted" and not (lc == "submit_pending" and r.get("order_id") is None):
        return ()
    raw_cid = record_client_order_id(r)
    native_cid = None
    if raw_cid and (prov_l := (clean_scalar_str(r.get("provider_name")) or "").lower()):
        try:
            native_cid = rc.derive_venue_128bit_client_order_id(prov_l, raw_cid)
        except Exception:
            native_cid = None
    return tuple(
        dict.fromkeys(
            k
            for raw_k in (r.get("order_id"), raw_cid, native_cid)
            if (k := clean_order_id(raw_k))
        )
    )


def get_accepted_order_ttl_map(*, provider_name=None) -> dict:
    """Return a mapping of order_id and client_order_id to custom ttl_sec for active accepted orders."""
    return get_accepted_order_maps(provider_name=provider_name)[0]


def _is_concrete_owner(owner: object) -> bool:
    s = clean_scalar_str(owner)
    return bool(
        s
        and s.lower() not in {"unknown", "unspecified", "order_retry"}
        and not s.lower().startswith("alt:")
    )


def infer_record_owner(rec: dict) -> str:
    """Infer the logical bot owner of a durable outbox or execution-audit record."""
    if not isinstance(rec, dict):
        return "unspecified"
    raw_place_kw = rec.get("place_kwargs")
    placement = dict(raw_place_kw) if isinstance(raw_place_kw, dict) else {}
    parent_owner = (
        clean_scalar_str(rec.get("parent_owner"))
        or clean_scalar_str(placement.get("parent_owner"))
        or ""
    ).lower()
    if _is_concrete_owner(parent_owner) and parent_owner != "monitororder":
        return parent_owner
    if parent_cid := clean_order_id(rec.get("parent_client_order_id")) or clean_order_id(
        placement.get("parent_client_order_id")
    ):
        try:
            p_cid_owner = rc.resolve_order_owner(parent_cid)
            if _is_concrete_owner(p_cid_owner) and p_cid_owner != "monitororder":
                return p_cid_owner
        except Exception:
            pass
    owner = "unspecified"
    cid = (
        clean_order_id(rec.get("client_order_id"))
        or clean_order_id(placement.get("client_order_id"))
        or clean_scalar_str(rec.get("prefix"))
    )
    if cid:
        try:
            owner = rc.resolve_order_owner(cid)
        except Exception:
            owner = "unspecified"
    if _is_concrete_owner(owner) and owner != "monitororder":
        return owner
    for raw_mod in (
        rec.get("owner"),
        placement.get("owner"),
        rec.get("module"),
        placement.get("module"),
    ):
        mod_s = (clean_scalar_str(raw_mod) or "").lower()
        if _is_concrete_owner(mod_s) and mod_s != "monitororder":
            return mod_s
    if _is_concrete_owner(parent_owner):
        return parent_owner
    if _is_concrete_owner(owner):
        return owner
    iid = clean_order_id(rec.get("intent_id"))
    if iid:
        try:
            iid_owner = rc.resolve_order_owner(iid)
            if _is_concrete_owner(iid_owner):
                return iid_owner
        except Exception:
            pass
        if iid.startswith(("intent_", "AI_")):
            return "ai_executor"
        if iid.startswith("spot-dca:"):
            return "spot_dca"
        if iid.startswith("trailing:"):
            return "trailing_stop"
    kind = clean_scalar_str(rec.get("kind")) or clean_scalar_str(placement.get("kind")) or ""
    if "monitor_order_replace" in kind:
        return "monitororder"
    if kind in {"STOP", "TP", "SL", "REENTRY"}:
        return "monitortrades"
    if kind.startswith(_TRADEALL_KIND_PREFIXES) or kind in {"trend_signal", "INITIAL", "TREND", "ADD", "DCA", "CYCLE_SELL", "CYCLE_BUY"}:
        return "tradeall"
    if kind.lower().startswith("assetguardian") or "asset_guardian" in kind.lower():
        return "assetguardian"
    if kind.upper().startswith("TRAIL"):
        return "trailing_stop"
    return owner


def infer_concrete_record_owner(rec: dict) -> str:
    """Return the inferred owner of a record only when it is a concrete bot/module owner."""
    owner = infer_record_owner(rec)
    return owner if _is_concrete_owner(owner) else ""


def get_accepted_order_maps(*, provider_name=None) -> tuple[dict, dict, dict]:
    """Return ``(ttl_map, owner_map, cid_map)`` for active accepted orders from a single queue pass.

    When ``provider_name`` is given, filters strictly to matching venue records. When omitted, also populates
    ``"<venue>:<key>"`` entries alongside bare keys so single-pass multi-venue callers can look up without
    cross-venue order-ID collisions.
    """
    if isinstance(provider_name, bool):
        return {}, {}, {}
    want_prov = (
        normalize_venue_name(clean_scalar_str(provider_name), default="")
        if provider_name is not None
        else ""
    )
    ttl_map: dict = {}
    owner_map: dict = {}
    cid_map: dict = {}
    for r in _safe_load_all():
        if not isinstance(r, dict) or not _provider_matches_filter(r, want_prov):
            continue
        keys = _active_order_keys(r)
        if not keys:
            continue
        ttl_val = safe_pos_float(r.get("ttl_sec"), default=None)
        inferred = infer_concrete_record_owner(r)
        rec_cid = record_client_order_id(r)
        rec_prov = (
            ""
            if want_prov
            else normalize_venue_name(clean_scalar_str(r.get("provider_name")), default="")
        )
        for k in keys:
            scoped_keys = (k, f"{rec_prov}:{k}") if rec_prov else (k,)
            for mk in scoped_keys:
                if ttl_val is not None:
                    ttl_map[mk] = ttl_val
                if inferred:
                    owner_map[mk] = inferred
                if rec_cid:
                    cid_map[mk] = rec_cid
    return ttl_map, owner_map, cid_map


def get_accepted_order_ttl_and_owner_maps(*, provider_name=None) -> tuple[dict, dict]:
    """Return ``(ttl_map, owner_map)`` for active accepted orders from a single queue pass."""
    ttl_map, owner_map, _ = get_accepted_order_maps(provider_name=provider_name)
    return ttl_map, owner_map


def get_accepted_order_owner_map(*, provider_name=None) -> dict:
    """Return a mapping of order_id and client_order_id to logical bot owner for active accepted orders."""
    return get_accepted_order_maps(provider_name=provider_name)[1]


def resolve_tracked_order_owner(
    order_id=None,
    client_order_id=None,
    *,
    symbol=None,
    provider_name=None,
    event_ts_s: Optional[float] = None,
    accepted_owner_map: Optional[dict] = None,
    audit_dir: Optional[str] = None,
) -> str:
    """Resolve the logical bot owner for an order across clientOrderId, outbox, and execution audit."""
    oid_str = clean_order_id(order_id) or extract_order_id(order_id, default="")
    cid_str = clean_order_id(client_order_id) or ""
    want_prov = (
        ""
        if provider_name is None or isinstance(provider_name, bool)
        else normalize_venue_name(clean_scalar_str(provider_name), default="")
    )
    owner = "unspecified"
    if cid_str:
        try:
            owner = rc.resolve_order_owner(cid_str)
        except Exception:
            owner = "unspecified"
        if _is_concrete_owner(owner) and owner.lower() != "monitororder":
            return owner
    owner_map = (
        accepted_owner_map
        if isinstance(accepted_owner_map, dict)
        else get_accepted_order_owner_map(provider_name=want_prov or None)
    )
    lookup_keys: list[str] = []
    if want_prov:
        for key in (oid_str, cid_str):
            if key:
                lookup_keys.append(f"{want_prov}:{key}")
    for key in (oid_str, cid_str):
        if key:
            lookup_keys.append(key)
    for key in lookup_keys:
        if key in owner_map:
            mapped = clean_scalar_str(owner_map.get(key)) or ""
            if _is_concrete_owner(mapped):
                return mapped
    if oid_str or cid_str:
        try:
            audit_rec = find_order_audit_record(
                oid_str,
                cid_str,
                symbol=symbol,
                venue=want_prov or None,
                event_ts_s=event_ts_s,
                audit_dir=audit_dir,
            )
            if isinstance(audit_rec, dict):
                audit_owner = infer_record_owner(audit_rec)
                if _is_concrete_owner(audit_owner):
                    return audit_owner
        except Exception:
            pass
    return owner


def get_accepted_order_ids_for_owner(symbol: str, owner: str, *, provider_name=None) -> list:
    """Return active accepted order_ids for ``symbol`` belonging to logical ``owner`` (venue-scoped when given)."""
    if isinstance(provider_name, bool):
        return []
    target_sym = _canonical_queue_symbol(symbol)
    target_owner = (clean_scalar_str(owner) or "").lower()
    if not target_sym or not target_owner:
        return []
    want_prov = (
        normalize_venue_name(clean_scalar_str(provider_name), default="")
        if provider_name is not None
        else ""
    )
    out = []
    for r in _safe_load_all():
        if (
            isinstance(r, dict)
            and record_lifecycle(r, default="") == "accepted"
            and _canonical_queue_symbol(r.get("symbol")) == target_sym
            and _provider_matches_filter(r, want_prov)
        ):
            oid_str = extract_order_id(r.get("order_id"))
            if oid_str and infer_record_owner(r) == target_owner and oid_str not in out:
                out.append(oid_str)
    return out


def load_validated():
    """Return the queue only when every durable record is semantically valid."""
    with _locked_queue(validate=True) as existing:
        return existing


def consolidate_deferred_streams():
    """Atomically keep only the newest pending record per deferred signal stream."""
    with _locked_queue() as existing:
        kept_deferred = []
        keep_ids = set()
        removed = []
        for index, item in sorted(
            enumerate(existing),
            key=lambda pair: safe_nonneg_float(pair[1].get("created_ts"), default=0.0),
            reverse=True,
        ):
            is_deferred = (
                _safe_to_evict_for_capacity(item)
                and _is_consolidated_deferral_reason(item.get("last_failure_reason"))
            )
            if is_deferred and any(_same_deferred_stream(item, newer) for newer in kept_deferred):
                removed.append(item)
                continue
            keep_ids.add(index)
            if is_deferred:
                kept_deferred.append(item)
        if removed:
            _write_nolock([item for index, item in enumerate(existing) if index in keep_ids])
        return removed


def get(record_id):
    """Return one current queue record by ID under lock, or ``None``."""
    target_id = clean_order_id(record_id)
    if not target_id:
        return None
    with _locked_queue() as existing:
        for rec in existing:
            if clean_order_id(rec.get("id")) == target_id:
                return dict(rec)
    return None


def _append_order_history(rec, *, observed_at, status=None):
    """Retain a bounded audit trail when one logical intent has several orders."""
    order_id = rec.get("order_id")
    if not order_id:
        return
    row = {
        "order_id": str(order_id),
        "client_order_id": record_client_order_id(rec),
        "revision": safe_nonneg_int(rec.get("revision"), default=0),
        "observed_at": resolve_now_ts(observed_at),
    }
    if status is not None:
        row.update({
            "status": str(getattr(status, "status", "") or ""),
            "venue_status": str(getattr(status, "venue_status", "") or ""),
            "filled_qty": safe_nonneg_float(getattr(status, "filled_qty", None), default=0.0),
            "cost": safe_nonneg_float(getattr(status, "cost", None), default=0.0),
            "fee": safe_nonneg_float(getattr(status, "fee", None), default=0.0),
        })
    history = list(rec.get("order_history") or [])
    if not history or history[-1].get("order_id") != row["order_id"]:
        history.append(row)
    else:
        history[-1].update(row)
    rec["order_history"] = history[-20:]


def claim(ids, now=None, lease_sec=None):
    """Lease entries without removing them, making crash recovery deterministic."""
    if ids is None or isinstance(ids, (str, bytes, bool, dict)) or not (ids := _clean_id_set(ids)):
        return []
    now = resolve_now_ts(now)
    lease_f = safe_pos_float(RETRY_CLAIM_LEASE_SEC if lease_sec is None else lease_sec, default=None)
    if lease_f is None:
        raise ValueError("claim lease must be finite and positive")
    claimed = []
    token = uuid.uuid4().hex
    with _locked_queue() as existing:
        for rec in existing:
            if clean_order_id(rec.get("id")) not in ids or _claim_lease_active(rec.get("claim_until"), now, lease_sec=lease_f):
                continue
            revision = max(0, exact_int(rec.get("revision"), 0))
            placement = dict(rec.get("place_kwargs") or {})
            pfx = clean_scalar_str(rec.get("prefix")) or clean_scalar_str(placement.get("prefix")) or "OR"
            placement.setdefault("client_order_id", _client_order_id(rec.get("id", ""), revision, prefix=pfx))
            rec["place_kwargs"] = placement
            rec["revision"] = revision
            rec["claim_token"] = token
            rec["claim_until"] = now + lease_f
            rec["claim_revision"] = revision
            claimed.append(dict(rec))
        if claimed:
            _write_nolock(existing)
    return claimed


_TERMINAL_RESET_KEYS = (
    "order_id", "accepted_ts", "last_status_ts", "last_status",
    "venue_status", "submit_status", "filled_qty", "filled_cost", "filled_fee", "retry_unlock",
)


def _provider_matches_filter(rec: dict, want_prov: str) -> bool:
    """Return True when ``rec`` belongs to ``want_prov`` (or either side is unspecified for legacy records)."""
    if not want_prov:
        return True
    rec_prov = normalize_venue_name(clean_scalar_str(rec.get("provider_name")), default="")
    return not rec_prov or rec_prov == want_prov


def _without_superseded_accepted(
    items: list,
    replaced_symbol: str | None,
    replaced_order_id: str | None,
    *,
    keep_id=None,
    provider_name=None,
) -> list:
    if not (replaced_symbol and replaced_order_id):
        return items
    want_prov = (
        normalize_venue_name(clean_scalar_str(provider_name), default="")
        if provider_name is not None and not isinstance(provider_name, bool)
        else ""
    )
    return [
        item for item in items
        if item.get("id") == keep_id
        or not (
            record_lifecycle(item, default="") == "accepted"
            and _canonical_queue_symbol(item.get("symbol")) == replaced_symbol
            and extract_order_id(item.get("order_id"), default="") == replaced_order_id
            and _provider_matches_filter(item, want_prov)
        )
    ]


def complete_claim(
    claimed, outcome, now=None, *, failure_reason=None,
    order=None, status=None, provider_name=None, submission_state=None,
    clear_status_error: bool = False,
    rotate_client_order_id: bool = False,
    mark_cancel_unconfirmed: bool = False,
    clear_cancel_unconfirmed: bool = False,
    unlock=None,
):
    """Finalize one exact leased revision without losing accepted-order tracking. A failure or deferral keeps
    ``unlock``, what its refusal waits for (``pending_cap_unlock``)."""
    if not isinstance(claimed, dict):
        return False
    allowed = {
        "success", "failure", "deferred", "release", "accepted",
        "observed", "status_error", "retry_terminal",
    }
    if outcome not in allowed:
        raise ValueError(f"invalid claim outcome: {outcome}")
    if outcome == "deferred" and not is_non_failure_deferral(failure_reason):
        raise ValueError(f"invalid non-failure deferral reason: {failure_reason!r}")
    if submission_state not in {None, "refused", "unknown"}:
        raise ValueError(f"invalid submission state: {submission_state!r}")
    now = resolve_now_ts(now)
    changed = False
    superseded_target: tuple[str, str, object] | None = None
    fulfilled_stream: Optional[dict] = None
    claimed_client_id = record_client_order_id(claimed)
    with _locked_queue() as existing:
        remaining = []
        for rec in existing:
            if not _matches_exact_claim(
                rec, claimed, claimed_client_id, require_record_claim_revision=False
            ):
                remaining.append(rec)
                continue
            changed = True
            if outcome == "success":
                continue
            if outcome == "accepted":
                _set_safe_to_discard(rec, False)
                venue_qty = extract_orig_qty(order) or safe_pos_float(claimed.get("qty"), default=None)
                if venue_qty is not None:
                    _set_record_qty(rec, venue_qty)
                order_id = extract_order_id(order)
                if order_id is not None:
                    rec["order_id"] = order_id
                    rec["lifecycle"] = "accepted"
                    rec["accepted_ts"] = resolve_now_ts(now)
                    rec["last_status_ts"] = 0.0
                    rec["last_failure_reason"] = None
                    rec["submission_state"] = "accepted"
                    rec.pop("status_error", None)
                    rec.pop("cancel_unconfirmed_since_ts", None)
                    if provider_name is not None:
                        rec["provider_name"] = str(provider_name)
                    if isinstance(order, dict) and order.get("status") is not None:
                        rec["submit_status"] = str(order.get("status"))
                    _append_order_history(rec, observed_at=now)
                    if _is_signal_stream_kind(_record_kind(rec)):
                        fulfilled_stream = rec
                    if rep_oid := extract_order_id(rec.get("replaces_order_id")):
                        superseded_target = (
                            _canonical_queue_symbol(rec.get("symbol")),
                            rep_oid,
                            rec.get("id"),
                            rec.get("provider_name"),
                        )
                else:
                    rec["last_failure_reason"] = "response_without_order_id"
                    rec["attempts"] = max(
                        max(0, exact_int(rec.get("attempts"), 0)),
                        max(0, exact_int(claimed.get("attempts"), 0)),
                    ) + 1
                    rec["last_attempt_ts"] = now
            elif outcome == "observed":
                rec["last_status_ts"] = now
                rec["last_status"] = str(getattr(status, "status", "") or "")
                rec["venue_status"] = str(getattr(status, "venue_status", "") or "")
                status_orig = safe_pos_float(getattr(status, "orig_qty", None), default=None)
                if status_orig is not None:
                    _set_record_qty(rec, status_orig)
                for rec_key, attr_name in (
                    ("filled_qty", "filled_qty"),
                    ("filled_cost", "cost"),
                    ("filled_fee", "fee"),
                ):
                    rec[rec_key] = safe_nonneg_float(getattr(status, attr_name, None), default=0.0)
                rec.pop("status_error", None)
            elif outcome == "status_error":
                rec["last_status_ts"] = now
                rec["status_error"] = str(failure_reason) if failure_reason is not None else "unknown"
            elif outcome == "retry_terminal":
                filled_qty = safe_nonneg_float(getattr(status, "filled_qty", None), default=0.0)
                current_qty = safe_nonneg_float(rec.get("qty"), default=0.0)
                status_orig = safe_pos_float(getattr(status, "orig_qty", None), default=None)
                if status_orig is not None:
                    current_qty = status_orig
                    _set_record_qty(rec, current_qty)
                remaining_qty = max(0.0, current_qty - filled_qty)
                _append_order_history(rec, observed_at=now, status=status)
                rec["delivered_qty"] = safe_nonneg_float(rec.get("delivered_qty"), default=0.0) + min(current_qty, filled_qty)
                if remaining_qty <= max(1e-12, current_qty * 1e-9):
                    continue
                _rotate_record_client_order_id(rec)
                rec["qty"] = remaining_qty
                rec["attempts"] = 0
                rec["last_attempt_ts"] = now
                rec["ttl_started_ts"] = now
                if rec.get("ttl_sec") is not None:
                    rec["expires_at_ts"] = now + resolve_record_ttl(rec)
                rec.pop("status_error", None)
                _set_safe_to_discard(rec, False)
                rec["last_failure_reason"] = (
                    "terminal_" + str(getattr(status, "venue_status", "") or getattr(status, "status", "unknown")).lower()
                )
                rec["lifecycle"] = "submit_pending"
                rec["submission_state"] = "refused"
                for key in _TERMINAL_RESET_KEYS:
                    rec.pop(key, None)
            elif outcome == "release":
                if record_lifecycle(rec) in {"accepted", "awaiting_cancel"}:
                    rec["last_status_ts"] = now
                if clear_status_error:
                    rec.pop("status_error", None)
                if clear_cancel_unconfirmed:
                    rec.pop("cancel_unconfirmed_since_ts", None)
                elif mark_cancel_unconfirmed and safe_pos_float(rec.get("cancel_unconfirmed_since_ts"), default=None) is None:
                    rec["cancel_unconfirmed_since_ts"] = now
            elif outcome == "failure":
                prev_attempts = max(
                    max(0, exact_int(rec.get("attempts"), 0)),
                    max(0, exact_int(claimed.get("attempts"), 0)),
                )
                prev_last_ts = safe_pos_float(rec.get("last_attempt_ts"), default=None)
                rec["attempts"] = prev_attempts + 1
                rec["last_attempt_ts"] = now
                next_reason = str(failure_reason) if failure_reason is not None else None
                _shift_ttl_after_deferral(
                    rec, rec.get("last_failure_reason"), next_reason, prev_attempts, prev_last_ts, now
                )
                rec["last_failure_reason"] = next_reason
                _set_retry_unlock(rec, unlock)
                if rotate_client_order_id:
                    _rotate_record_client_order_id(rec)
            elif outcome == "deferred":
                prev_last_ts = safe_pos_float(rec.get("last_attempt_ts"), default=None)
                if safe_pos_float(rec.get("deferred_since_ts"), default=None) is None:
                    rec["deferred_since_ts"] = prev_last_ts if prev_last_ts is not None else now
                rec["last_attempt_ts"] = now
                rec["last_failure_reason"] = str(failure_reason)
                _set_retry_unlock(rec, unlock)
            if outcome != "deferred":
                rec.pop("deferred_since_ts", None)
            if submission_state is not None:
                rec["submission_state"] = submission_state
                _set_safe_to_discard(rec, submission_state == "refused")
            elif outcome == "retry_terminal":
                _set_safe_to_discard(rec, False)
            for key in ("claim_token", "claim_until", "claim_revision"):
                rec.pop(key, None)
            remaining.append(rec)
        if changed:
            if superseded_target is not None:
                remaining = _without_superseded_accepted(
                    remaining,
                    superseded_target[0],
                    superseded_target[1],
                    keep_id=superseded_target[2],
                    provider_name=superseded_target[3],
                )
            if fulfilled_stream is not None:
                remaining = _without_fulfilled_signal_entries(remaining, fulfilled_stream)
            _write_nolock(remaining)
    return changed


def mark_claimed_submission_absent(claimed):
    """Persistently clear ``submission_state='unknown'`` after reliable venue ``NOT_FOUND``."""
    if not isinstance(claimed, dict):
        return None
    updated = None
    with _locked_queue() as existing:
        for rec in existing:
            if not _matches_exact_claim(
                rec, claimed, require_client_id=False, require_record_claim_revision=False
            ):
                continue
            lifecycle = record_lifecycle(rec, default="")
            if lifecycle not in {"submit_pending", "awaiting_cancel"}:
                break
            rec["submission_state"] = "refused"
            cur_reason = (clean_scalar_str(rec.get("last_failure_reason")) or "").lower()
            if not cur_reason or cur_reason in POSSIBLY_SUBMITTED_REASONS:
                rec["last_failure_reason"] = "reconciled_absent"
            _set_safe_to_discard(rec, lifecycle == "submit_pending")
            updated = dict(rec)
            _write_nolock(existing)
            break
    return updated


def compute_replacement_qty(original_qty, status) -> float | None:
    """Return remaining replacement quantity after a confirmed cancel, or ``None`` if invalid."""
    orig_f = safe_pos_float(original_qty, default=None)
    raw_filled = getattr(status, "filled_qty", None)
    filled_f = 0.0 if raw_filled is None else safe_nonneg_float(raw_filled, default=None)
    if orig_f is None or filled_f is None:
        return None
    return max(0.0, orig_f - filled_f)


def activate_claimed_replacement(claimed, qty, now=None, *, rotate_client_order_id: bool = False):
    """Atomically make a confirmed-cancel replacement eligible for submission."""
    if not isinstance(claimed, dict):
        return None
    now = safe_pos_float(time.time() if now is None else now, default=None)
    qty = safe_nonneg_float(qty, default=None)
    if now is None or qty is None:
        return None
    result = None
    replaced_order_id = None
    replaced_symbol = None
    replaced_provider = None
    with _locked_queue() as existing:
        for index, rec in enumerate(existing):
            if not _matches_exact_claim(
                rec, claimed, require_client_id=False, require_record_claim_revision=False
            ):
                continue
            if record_lifecycle(rec, default="") != "awaiting_cancel":
                break
            current_qty = safe_nonneg_float(rec.get("qty"), default=0.0)
            orig_qty = safe_pos_float(rec.get("replaces_original_qty"), default=None)
            tol = max(1e-12, current_qty * 1e-9)
            if qty > current_qty + tol:
                orig_tol = max(1e-12, orig_qty * 1e-9) if orig_qty is not None else tol
                if current_qty > 0.0 and orig_qty is not None and qty <= orig_qty + orig_tol:
                    qty = current_qty
                else:
                    break
            replaced_order_id = extract_order_id(rec.get("replaces_order_id"), default="")
            replaced_symbol = _canonical_queue_symbol(rec.get("symbol"))
            replaced_provider = rec.get("provider_name")
            if qty <= tol:
                existing.pop(index)
                result = "resolved"
            else:
                _set_record_qty(rec, qty)
                rec.update(
                    lifecycle="submit_pending",
                    last_failure_reason="submit_pending",
                    submission_state="refused",
                    ttl_started_ts=now,
                    last_attempt_ts=0.0,
                )
                if rotate_client_order_id:
                    _rotate_record_client_order_id(rec, sync_claim=claimed)
                if rec.get("ttl_sec") is not None:
                    rec["expires_at_ts"] = now + resolve_record_ttl(rec)
                rec.pop("status_error", None)
                _set_safe_to_discard(rec, False)
                result = "activated"
            break
        if result is not None:
            existing = _without_superseded_accepted(
                existing, replaced_symbol, replaced_order_id, provider_name=replaced_provider
            )
            _write_nolock(existing)
    return result


def record_outbox_audit(audit, record: dict, event: str, *, default_symbol: str = "unknown", **fields) -> None:
    """Emit a canonical outbox lifecycle event to ``ExecutionAudit``."""
    place_kwargs = record.get("place_kwargs") if isinstance(record.get("place_kwargs"), dict) else {}
    payload = {
        "side": str(record.get("side") or "").lower() or None,
        "kind": record.get("kind") or place_kwargs.get("kind"),
        "client_order_id": record_client_order_id(record),
        "order_id": record.get("order_id"),
        "revision": record.get("revision"),
        **fields,
    }
    audit.record(
        event,
        intent_id=str(record.get("intent_id") or f"outbox-{record.get('id')}"),
        venue=str(record.get("provider_name") or "routed"),
        symbol=str(record.get("symbol") or default_symbol),
        **payload,
    )


def resolve_accepted_order(symbol, order_id, *, provider_name=None) -> bool:
    """Remove an ``accepted`` tracker after intentional external cancellation (venue-scoped when ``provider_name`` is given)."""
    if isinstance(symbol, bool) or isinstance(order_id, bool) or isinstance(provider_name, bool):
        return False
    target_sym = _canonical_queue_symbol(symbol)
    target_oid = extract_order_id(order_id)
    if not target_sym or not target_oid:
        return False
    want_prov = (
        normalize_venue_name(clean_scalar_str(provider_name), default="")
        if provider_name is not None
        else ""
    )
    removed_records = _remove_matching_locked(
        lambda rec: (
            _canonical_queue_symbol(rec.get("symbol")) == target_sym
            and _provider_matches_filter(rec, want_prov)
            and (
                (
                    record_lifecycle(rec, default="") == "accepted"
                    and extract_order_id(rec.get("order_id")) == target_oid
                )
                or (
                    record_lifecycle(rec, default="") == "awaiting_cancel"
                    and extract_order_id(rec.get("replaces_order_id")) == target_oid
                    and (clean_scalar_str(rec.get("submission_state")) or "").lower()
                    not in INFLIGHT_SUBMISSION_STATES
                )
            )
        )
    )
    accepted_removed = [rec for rec in removed_records if record_lifecycle(rec, default="") == "accepted"]
    if accepted_removed:
        try:
            audit = ExecutionAudit()
            for rec in accepted_removed:
                record_outbox_audit(
                    audit,
                    rec,
                    "order_terminal",
                    default_symbol=target_sym,
                    order_id=rec.get("order_id") or target_oid,
                    status="canceled",
                    venue_status="CANCELED",
                    filled_qty=safe_nonneg_float(rec.get("filled_qty"), default=0.0) or 0.0,
                    cost=safe_nonneg_float(rec.get("filled_cost"), default=0.0) or 0.0,
                    fee=safe_nonneg_float(rec.get("filled_fee"), default=0.0) or 0.0,
                    retry=False,
                )
        except Exception:
            pass
    return bool(removed_records)


@dataclass(frozen=True)
class OutboxStatusTransition:
    """Result of one accepted outbox record advancing from one venue snapshot."""

    action: str  # observed, filled, retry_terminal, terminal
    status_changed: bool = False
    remaining_qty: float = 0.0

    def __post_init__(self):
        if self.action not in {"observed", "filled", "retry_terminal", "terminal"}:
            raise ValueError(f"invalid outbox status action: {self.action!r}")


def advance_claimed_status(claimed: dict, status: OrderStatus, now=None) -> OutboxStatusTransition:
    """Persist one accepted order-status transition without venue I/O."""
    if not isinstance(status, OrderStatus):
        raise TypeError("status must be OrderStatus")
    if record_lifecycle(claimed, default="") != "accepted":
        raise ValueError("status transition requires an accepted claimed record")

    if not status.terminal:
        fingerprint = (
            str(status.status),
            safe_nonneg_float(status.filled_qty, default=0.0),
            str(status.venue_status),
        )
        previous = (
            str(claimed.get("last_status") or ""),
            safe_nonneg_float(claimed.get("filled_qty"), default=0.0),
            str(claimed.get("venue_status") or ""),
        )
        complete_claim(claimed, "observed", now, status=status)
        return OutboxStatusTransition("observed", status_changed=fingerprint != previous)

    if status.status == "closed":
        complete_claim(claimed, "success", now, status=status)
        return OutboxStatusTransition("filled", status_changed=True)

    current_qty = safe_pos_float(getattr(status, "orig_qty", None), default=None) or safe_nonneg_float(claimed.get("qty"), default=0.0)
    remaining_qty = max(0.0, current_qty - status.filled_qty)
    # DAY-validity venues (T212) expire unfilled orders at the session close, and caller-owned
    # short-horizon / passive policies (ai_executor, vexecutor, venue_fee_maintenance) disable
    # terminal resubmission so expired/rejected orders are never resurrected up to RETRY_TTL_SEC.
    rec_owner = infer_concrete_record_owner(claimed)
    rec_pk = claimed.get("place_kwargs") if isinstance(claimed.get("place_kwargs"), dict) else {}
    rec_kind = claimed.get("kind") or rec_pk.get("kind")
    rec_cid_low = (clean_scalar_str(record_client_order_id(claimed)) or "").lower()
    unowned_non_resubmittable_cid = (not rec_owner) and rec_cid_low.startswith(("0x", "fb_", "fee_"))
    rec_policy = resolve_execution_policy(rec_owner, kind=rec_kind)
    if (
        (
            classify_terminal_non_fill_bucket(status.venue_status) in {"REJECTED", "EXPIRED"}
            or status.status == "expired"
        )
        and rec_policy.allow_terminal_resubmit
        and not unowned_non_resubmittable_cid
        and not MarketDataProvider.uses_day_order_validity(claimed.get("provider_name"))
    ):
        complete_claim(claimed, "retry_terminal", now, status=status)
        return OutboxStatusTransition("retry_terminal", status_changed=True, remaining_qty=remaining_qty)

    changed = complete_claim(claimed, "success", now, status=status)
    return OutboxStatusTransition("terminal", status_changed=bool(changed), remaining_qty=remaining_qty)


def discard_expired(snapshots, now=None):
    """Remove only records that remain the exact expired durable revision."""
    if not snapshots:
        return []
    now = safe_float(time.time() if now is None else now, default=None)
    if now is None:
        return []
    exact = set()
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            continue
        rev = exact_int(snapshot.get("revision"), -1)
        if rev >= 0:
            key = (snapshot.get("id"), rev, record_client_order_id(snapshot))
            if key[0] and key[2]:
                exact.add(key)
    if not exact:
        return []
    return _remove_matching_locked(
        lambda record: (
            (record.get("id"), exact_int(record.get("revision"), 0), record_client_order_id(record)) in exact
            and is_expired(record, now)
        ),
        validate=True,
    )


_PROTECTED_FAILURE_REASONS: frozenset[str] = frozenset({"submit_ambiguous", "response_without_order_id"})


def is_safe_to_supersede_record(rec: object) -> bool:
    """Return True iff ``rec`` may be safely discarded as superseded without dropping an accepted or in-flight order."""
    if not isinstance(rec, dict):
        return False
    lc = record_lifecycle(rec)
    if lc not in ("submit_pending", "awaiting_cancel"):
        return False
    sub_st = (clean_scalar_str(rec.get("submission_state")) or "").lower()
    fail_r = (clean_scalar_str(rec.get("last_failure_reason")) or "").lower()
    if sub_st in INFLIGHT_SUBMISSION_STATES or fail_r in _PROTECTED_FAILURE_REASONS:
        return False
    return True


def read_tail_queue_records(cachedb_dir: Optional[str], *, limit: int = 50) -> list[dict]:
    """Read-only SSOT owner accessor returning the tail of ``order_retry_queue.jsonl`` via 1:1 store."""
    return OrderRetryQueueStore.read_tail_records(cachedb_dir, limit=limit)


_OUTBOX_MUTATION_SEQ = 0


def outbox_mutation_seq() -> tuple[int, int, int, int]:
    """Return a cross-process signature combining in-process writes with on-disk queue stat metadata."""
    try:
        st = os.stat(resolve_queue_filepath())
        return (_OUTBOX_MUTATION_SEQ, st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return (_OUTBOX_MUTATION_SEQ, 0, 0, 0)


def _write_nolock(items):
    """Replace the queue file atomically while the caller holds the lock."""
    global _OUTBOX_MUTATION_SEQ
    OrderRetryQueueStore.write_records_nolock(QUEUE_FILE, items)
    _OUTBOX_MUTATION_SEQ += 1


def rewrite(items):
    """Replace the queue with ``items`` atomically while holding the lock."""
    os.makedirs(os.path.dirname(resolve_queue_filepath()), exist_ok=True)
    with FileLock(LOCK_FILE):
        _write_nolock(items)


_FAST_IMPULSE_KIND_PREFIXES = (*_TRADEALL_KIND_PREFIXES, "trend_signal")


def _explicit_record_ttl(rec: dict) -> Optional[float]:
    raw_kw = rec.get("place_kwargs")
    raw_ttl = (
        rec.get("ttl_sec")
        if rec.get("ttl_sec") is not None
        else (raw_kw.get("ttl_sec") if isinstance(raw_kw, dict) else None)
    )
    return safe_pos_float(raw_ttl, default=None)


def resolve_record_ttl(rec):
    """Return the effective active retry TTL for ``rec``, honoring custom ``ttl_sec``."""
    base_ttl = safe_pos_float(RETRY_TTL_SEC, default=1800.0)
    if isinstance(rec, dict):
        custom_ttl = _explicit_record_ttl(rec)
        kind_s = clean_scalar_str(rec.get("kind")) or ""
        if kind_s == "monitor_order_replace_market":
            market_cap = min(MARKET_ESCALATION_RETRY_TTL_SEC, base_ttl, MAX_GLOBAL_ORDER_TTL_SEC)
            return min(custom_ttl, market_cap) if custom_ttl is not None else market_cap
        if custom_ttl is not None:
            return min(custom_ttl, MAX_GLOBAL_ORDER_TTL_SEC)
        if kind_s.startswith(_FAST_IMPULSE_KIND_PREFIXES):
            raw_kw = rec.get("place_kwargs")
            kw_hours = safe_pos_float(raw_kw.get("hours") if isinstance(raw_kw, dict) else None, default=None)
            fast_ttl = kw_hours * 3600.0 if kw_hours is not None else 1800.0
            return min(fast_ttl, base_ttl, MAX_GLOBAL_ORDER_TTL_SEC)
    return base_ttl


def is_expired(rec, now=None):
    """Return true after active retry TTL or hard attempt limit."""
    if not isinstance(rec, dict):
        return True
    if (
        record_lifecycle(rec) in {"accepted", "awaiting_cancel"}
        or is_possibly_submitted(rec)
    ):
        return False
    now_f = safe_pos_float(time.time() if now is None else now, default=None)
    claim_until = safe_nonneg_float(rec.get("claim_until"), default=0.0) or 0.0
    created = safe_pos_float(rec.get("created_ts"), default=None)
    ttl_started = safe_pos_float(rec.get("ttl_started_ts"), default=created)
    raw_attempts = rec.get("attempts")
    attempts = 0 if raw_attempts is None else exact_nonneg_int(raw_attempts, default=None)
    if attempts is None or now_f is None or created is None or ttl_started is None:
        return True
    if _claim_lease_active(claim_until, now_f):
        return False
    raw_expires_at = rec.get("expires_at_ts")
    if raw_expires_at is not None:
        expires_at = safe_pos_float(raw_expires_at, default=None)
        if expires_at is None or now_f > expires_at:
            return True
    effective_ttl = resolve_record_ttl(rec)
    kind_s = clean_scalar_str(rec.get("kind")) or ""
    if kind_s == "monitor_order_replace_market" and (now_f - ttl_started) > effective_ttl:
        return True
    has_custom_or_impulse_ttl = (
        _explicit_record_ttl(rec) is not None
        or kind_s.startswith(_FAST_IMPULSE_KIND_PREFIXES)
    )
    if raw_expires_at is None and has_custom_or_impulse_ttl and (now_f - ttl_started) > effective_ttl:
        return True
    if is_non_failure_deferral(rec.get("last_failure_reason")):
        return False
    return (now_f - ttl_started) > effective_ttl or (RETRY_MAX_ATTEMPTS > 0 and attempts >= RETRY_MAX_ATTEMPTS)


def opt_nonneg_ts(rec: dict, key: str) -> Optional[float]:
    val = rec.get(key) if isinstance(rec, dict) else None
    return 0.0 if val is None else safe_nonneg_float(val, default=None)


def _clean_id_set(items) -> set[str]:
    if items is None or isinstance(items, (bool, dict)):
        return set()
    seq = items if isinstance(items, Iterable) and not isinstance(items, (str, bytes)) else (items,)
    return {cid for x in seq if (cid := clean_order_id(x))}


def is_fixed_limit_record(rec) -> bool:
    """Return whether ``rec`` is a fixed-price non-smart LIMIT order (`market=False, smart=False`, or modern passive LIMIT)."""
    if not isinstance(rec, dict) or safe_pos_float(rec.get("requested_price"), default=None) is None:
        return False
    pk = rec.get("place_kwargs")
    if not isinstance(pk, dict) or "smart" not in pk:
        return False
    if _parse_bool_flag(pk.get("smart"), True) is not False:
        return False
    if "market" in pk:
        return _parse_bool_flag(pk.get("market"), True) is False
    if _parse_bool_flag(pk.get("force"), False):
        return False
    if _parse_bool_flag(pk.get("post_only"), False) is not True:
        return False
    mod_lc = (clean_scalar_str(pk.get("module")) or "").lower()
    kind_lc = (clean_scalar_str(rec.get("kind")) or clean_scalar_str(pk.get("kind")) or "").lower()
    return mod_lc not in {"tradeall", "monitortrades"} and "monitor_order_replace" not in kind_lc


def is_due(rec, now=None, *, poll_interval_sec=None):
    """Return true once the retry interval has elapsed since creation or last attempt."""
    if not isinstance(rec, dict):
        return False
    now_f = safe_nonneg_float(time.time() if now is None else now, default=None)
    claim_until = opt_nonneg_ts(rec, "claim_until")
    created = opt_nonneg_ts(rec, "created_ts")
    if now_f is None or claim_until is None or created is None:
        return False
    lifecycle = record_lifecycle(rec)
    if lifecycle in {"accepted", "awaiting_cancel"}:
        last_st = opt_nonneg_ts(rec, "last_status_ts")
        acc_ts = opt_nonneg_ts(rec, "accepted_ts")
        if last_st is None or acc_ts is None:
            return False
        base = max(last_st, acc_ts, created)
    else:
        last_att = opt_nonneg_ts(rec, "last_attempt_ts")
        if last_att is None:
            return False
        base = max(last_att, created)
    eff_interval = RETRY_INTERVAL_SEC
    rec_kind = (clean_scalar_str(rec.get("kind")) or "").lower()
    rec_reason = (clean_scalar_str(rec.get("last_failure_reason")) or "").lower()
    rec_sub_state = (clean_scalar_str(rec.get("submission_state")) or "").lower()
    needs_fast_poll = (
        (
            lifecycle == "submit_pending"
            and (
                rec_reason in (STALE_ACCOUNT_CACHE_REASONS | {"trend_deferred"})
                or is_defer_wait_reason(rec_reason)
                or rec_kind in {"monitor_order_replace", "monitor_order_replace_market"}
                or resolve_record_ttl(rec) <= RETRY_INTERVAL_SEC
            )
        )
        or (
            lifecycle == "awaiting_cancel"
            and (
                rec_sub_state in INFLIGHT_SUBMISSION_STATES
                or rec_kind in {"monitor_order_replace", "monitor_order_replace_market"}
                or bool(rec.get("status_error"))
                or resolve_record_ttl(rec) <= RETRY_INTERVAL_SEC
            )
        )
    )
    if needs_fast_poll:
        eff_poll = (
            safe_pos_float(poll_interval_sec, default=None)
            or safe_pos_float(optional_env("RETRY_WORKER_POLL_SEC"), default=RETRY_INTERVAL_SEC)
            or RETRY_INTERVAL_SEC
        )
        eff_interval = min(RETRY_INTERVAL_SEC, eff_poll)
    return (not _claim_lease_active(claim_until, now_f)) and (
        base > now_f + 60.0 or (now_f - base) >= eff_interval
    )


def is_retry_price_favorable(side, current_price, requested_price, tol=None) -> bool:
    """Return whether ``current_price`` is within ``tol`` of ``requested_price`` for ``side``."""
    current_price = safe_pos_float(current_price, default=None)
    req = safe_pos_float(requested_price, default=None)
    tol = safe_nonneg_float(RETRY_PRICE_TOL if tol is None else tol, default=None)
    if current_price is None or req is None or tol is None:
        return False
    side_u = normalize_side(side)
    if side_u == "SELL":
        return current_price >= req * (1.0 - tol)
    if side_u == "BUY":
        return current_price <= req * (1.0 + tol)
    return False


def is_retry_price_exempt(rec) -> bool:
    """Return whether ``rec`` skips the retry price gate (worker and dispatch): fixed LIMIT or protective SELL exit."""
    if not isinstance(rec, dict):
        return False
    pk = rec.get("place_kwargs") if isinstance(rec.get("place_kwargs"), dict) else {}
    return is_fixed_limit_record(rec) or (
        normalize_side(rec.get("side")) == "SELL"
        and is_protective_exit_kind(clean_scalar_str(rec.get("kind")) or pk.get("kind"))
    )


def price_gate_ok(rec, current_price, tol=None):
    """Return whether the current price is favorable relative to the stored request."""
    if not isinstance(rec, dict):
        return False
    if is_retry_price_exempt(rec):
        return safe_pos_float(current_price, default=None) is not None
    req_px = rec.get("requested_price") if rec.get("requested_price") is not None else rec.get("ref_price")
    return is_retry_price_favorable(rec.get("side"), current_price, req_px, tol=tol)


def discard_refused_intent_records(intent_id: str) -> list[str]:
    """Atomically discard queued ``submit_pending`` records matching ``intent_id`` that were refused pre-submit."""
    iid_str = clean_order_id(intent_id)
    if not iid_str:
        return []
    removed = _remove_matching_locked(
        lambda rec: (
            isinstance(rec, dict)
            and clean_order_id(rec.get("id")) is not None
            and clean_order_id(rec.get("intent_id")) == iid_str
            and record_lifecycle(rec) == "submit_pending"
            and (
                (clean_scalar_str(rec.get("submission_state")) or "").lower() == "refused"
                or (
                    not clean_scalar_str(rec.get("submission_state"))
                    and not submission_requires_reconciliation(rec)
                )
            )
        )
    )
    return [rid for rec in removed if (rid := clean_order_id(rec.get("id")))]


def discard_superseded_symbol_records(
    symbol: str,
    want_side: Optional[str],
    *,
    canceled_ids: Iterable[str] = (),
    ai_order_ids: Optional[set[str]] = None,
    include_bot_orders: bool = False,
    only_bot_orders: bool = False,
    any_side: bool = False,
    cancel_fn_is_mock: bool = False,
    provider_name: Optional[str] = None,
    target_order_ids: Optional[Iterable[str]] = None,
    non_ai_cancel_filter: Optional[Callable[[Optional[dict[str, Any]], str], bool]] = None,
) -> list[str]:
    """Atomically discard superseded ``submit_pending`` / ``awaiting_cancel`` retry records for ``symbol``."""
    sym_str = _canonical_queue_symbol(symbol)
    if not sym_str:
        return []
    if isinstance(provider_name, bool):
        return []
    want_prov = (
        normalize_venue_name(clean_scalar_str(provider_name), default="")
        if provider_name is not None
        else ""
    )
    any_side_b = _parse_bool_flag(any_side, False)
    want_side_u = normalize_side(want_side)
    if not any_side_b and want_side_u not in {"BUY", "SELL"}:
        return []
    include_bots_b = _parse_bool_flag(include_bot_orders, False)
    only_bots_b = _parse_bool_flag(only_bot_orders, False)
    is_mock_b = _parse_bool_flag(cancel_fn_is_mock, False)
    default_q = os.path.abspath(resolve_queue_filepath(_DEFAULT_QUEUE_FILE))
    active_q = os.path.abspath(resolve_queue_filepath())
    if active_q == default_q and is_mock_b:
        return []
    canceled_set = _clean_id_set(canceled_ids)
    ai_oids = _clean_id_set(ai_order_ids)
    targeted_lc = rc.normalize_cancel_target_ids(target_order_ids)

    def _matches_superseded(rec: object) -> bool:
        if not isinstance(rec, dict) or _canonical_queue_symbol(rec.get("symbol")) != sym_str:
            return False
        rec_id = clean_order_id(rec.get("id"))
        if not rec_id:
            return False
        if not _provider_matches_filter(rec, want_prov):
            return False
        rec_oid = clean_order_id(rec.get("order_id")) or ""
        if rec_oid and rec_oid in canceled_set:
            return True
        if not is_safe_to_supersede_record(rec):
            return False
        rec_side = normalize_side(rec.get("side"))
        if not any_side_b and rec_side != want_side_u:
            return False
        rec_cid = record_client_order_id(rec) or ""
        rec_probe = {
            "orderId": rec_oid,
            "clientOrderId": rec_cid or clean_order_id(rec.get("prefix")) or "",
            "intent_id": clean_order_id(rec.get("intent_id")) or "",
        }
        is_ai_rec = rc.resolve_order_actor(rec_probe, ai_oids, venue=want_prov or None, symbol=sym_str) == "AI"
        allowed, _, _ = rc.evaluate_order_cancel_policy(
            rec,
            order_side=rec_side,
            candidate_refs=(rec_id, rec_oid, rec_cid, extract_order_id(rec.get("replaces_order_id"), default="")),
            is_ai_order=is_ai_rec,
            targeted_lc=targeted_lc,
            allow_ai=not only_bots_b,
            include_bot_orders=include_bots_b,
            non_ai_cancel_filter=non_ai_cancel_filter,
        )
        return allowed

    removed = _remove_matching_locked(_matches_superseded)
    return [rid for rec in removed if (rid := clean_order_id(rec.get("id")))]


MarketDataProvider.bind_order_retry_hooks(
    discard_refused_intent_fn=discard_refused_intent_records,
    discard_superseded_symbol_fn=discard_superseded_symbol_records,
    accepted_owner_map_fn=get_accepted_order_owner_map,
    resolve_accepted_order_fn=resolve_accepted_order,
)
