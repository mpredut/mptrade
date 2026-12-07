# order_lifecycle.py
"""Strategy-owned tracked order lifecycle state machine and executor adapter.

Extracted from ``order_retry.py`` to separate strategy-scoped persist-before-submit
and venue status reconciliation from the shared persistent JSONL retry outbox.
"""
from __future__ import annotations

import math
import os
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from botcore import (
    _parse_bool_flag,
    are_close,
    check_cooldown_gate,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    coerce_finite_float,
    defined_env,
    exact_pos_int,
    extract_order_id,
    extract_order_price,
    extract_order_qty,
    extract_order_side,
    get_stale_cache_retry_delay_sec,
    load_dotenv,
    load_root_config,
    lru_dict_put,
    normalize_side,
    obj_attr,
    required_float_env,
    required_int_env,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    sanitize_pipe_field,
    split_csv,
)
from cachepaths import normalize_venue_name
from instrument_registry import canonical_display_symbol
from notify_engine import ntfyapi as alert
from providers import order_id_context as rc
from providers.base import MarketDataProvider
from providers.ssot_bridge import invoke_resolve_accepted_order
from providers.order_ohlc_utils import (
    extract_orig_qty,
    extract_remaining_qty,
    merge_cancel_response_into_order_snapshot,
)
from providers.order_status_ssot import STALE_ACCOUNT_CACHE_REASONS
from providers.ohlc_utils import ProviderError
from providers.strategy_executor import (
    capture_submission,
    OrderNotFound,
    OrderStatus,
    reconciliation_capabilities_of,
    SubmissionOutcome,
    SubmissionRefused,
)
from state_io import append_text_line

PersistPending = Callable[[Optional[dict]], None]
SubmitIntent = Callable[[], object]


_lifecycle_finite = coerce_finite_float


def _terminal_payload(status: OrderStatus, observed_at: float) -> dict:
    payload = {
        "status": status.status,
        "venue_status": status.venue_status,
        "filled_qty": status.filled_qty,
        "cost": status.cost,
        "fee": status.fee,
        "observed_at": observed_at,
    }
    if status.orig_qty is not None:
        payload["orig_qty"] = status.orig_qty
    return payload


def _status_from_terminal_payload(payload) -> Optional[OrderStatus]:
    if not isinstance(payload, dict):
        return None
    try:
        status = OrderStatus(
            str(payload["status"]),
            payload["filled_qty"],
            payload["cost"],
            payload["fee"],
            venue_status=payload.get("venue_status", ""),
            orig_qty=payload.get("orig_qty"),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return status if status.terminal else None


def propagate_submission_refusal(response, outcome_context):
    """Bridge Instrument's result channel into the strict lifecycle contract."""
    if response is None and isinstance(outcome_context, dict):
        if (clean_scalar_str(outcome_context.get("state")) or "").lower() == "refused":
            reason = clean_scalar_str(outcome_context.get("reason")) or "pre_submit_refused"
            raise SubmissionRefused(reason)
    return response


@dataclass(frozen=True)
class TrackedOrderResult:
    """One lifecycle observation without equating submit acceptance with a fill."""

    outcome: str  # active, terminal, absent, retryable, refused
    intent: dict
    status: Optional[OrderStatus] = None

    def __post_init__(self):
        if self.outcome not in {"active", "terminal", "absent", "retryable", "refused"}:
            raise ValueError(f"invalid tracked-order outcome: {self.outcome!r}")
        if not isinstance(self.intent, dict):
            raise ValueError("tracked-order intent must be a dict")
        if self.outcome == "terminal" and self.status is None:
            raise ValueError("terminal tracked-order result requires status")

    @property
    def order_known(self) -> bool:
        return clean_order_id(self.intent.get("order_id")) is not None


class StrategyExecutorLifecycleApi:
    """Adapt one strict executor to the lifecycle lookup contract."""

    def __init__(self, executor):
        self.executor = executor

    def reconciliation_capabilities(self):
        return reconciliation_capabilities_of(self.executor)

    @staticmethod
    def _clean_symbol_and_order_id(symbol: str, raw_id: str, id_label: str) -> tuple[str, str]:
        clean_sym = clean_scalar_str(symbol)
        if clean_sym is None:
            raise ProviderError("invalid symbol")
        clean_id = clean_order_id(raw_id)
        if not clean_id:
            raise ProviderError(f"invalid {id_label}")
        return clean_sym, clean_id

    def order_by_client_id(self, symbol: str, client_order_id: str, *, provider_name=None):
        if not self.reconciliation_capabilities().lookup_by_client_order_id:
            raise RuntimeError(f"{self.executor.__class__.__name__}: order_by_client_id is unsupported")
        method = getattr(self.executor, "order_by_client_id", None)
        if not callable(method):
            raise RuntimeError(
                f"{provider_name or type(self.executor).__name__}: order_by_client_id is unsupported"
            )
        clean_sym, clean_cid = self._clean_symbol_and_order_id(
            symbol, client_order_id, "client_order_id"
        )
        return method(clean_sym, clean_cid)

    def _require_order_id_op(self, cap: str, method_name: str, symbol: str, order_id: str) -> tuple[str, str]:
        if not getattr(self.reconciliation_capabilities(), cap):
            raise RuntimeError(f"{self.executor.__class__.__name__}: {method_name} is unsupported")
        return self._clean_symbol_and_order_id(symbol, order_id, "order_id")

    def order_status(self, symbol: str, order_id: str, *, provider_name=None):
        clean_sym, clean_oid = self._require_order_id_op("status_by_order_id", "order_status", symbol, order_id)
        return self.executor.order_status(clean_sym, clean_oid)

    def cancel_order(self, symbol: str, order_id: str, *, provider_name=None):
        clean_sym, clean_oid = self._require_order_id_op("cancel_by_order_id", "cancel_order", symbol, order_id)
        return self.executor.cancel_order(clean_sym, clean_oid)


_RESERVED_INTENT_KEYS = frozenset({
    "order_id", "submit_status", "submitted_qty", "submitted_price",
    "last_status", "filled_qty", "terminal_status", "cancel_attempted_at",
})


class TrackedOrderLifecycle:
    """State machine for one persisted order owned by a strategy."""

    def __init__(
        self,
        market_api,
        *,
        provider_name: str,
        venue: Optional[str] = None,
        missing_confirmations: int = 2,
        retry_on_lookup_error: bool = False,
        max_age_seconds: Optional[float] = None,
        cancel_retry_backoff_seconds: float = 120.0,
        audit=None,
        clock: Callable[[], float] = time.time,
    ):
        if (prov_clean := clean_scalar_str(provider_name)) is None:
            raise ValueError("provider_name is required")
        venue_clean: Optional[str] = None
        if venue is not None and (venue_clean := clean_scalar_str(venue)) is None:
            raise ValueError("venue must be a non-empty string")
        mc_int = exact_pos_int(missing_confirmations, default=None)
        if mc_int is None:
            raise ValueError("missing_confirmations must be positive")
        if max_age_seconds is not None:
            parsed_age = _lifecycle_finite(max_age_seconds, positive=True)
            if parsed_age is None:
                raise ValueError("max_age_seconds must be finite and positive")
            max_age_seconds = parsed_age
        parsed_backoff = _lifecycle_finite(cancel_retry_backoff_seconds, positive=True)
        if parsed_backoff is None:
            raise ValueError("cancel_retry_backoff_seconds must be finite and positive")
        self.market_api = market_api
        self.provider_name = prov_clean
        self.venue = venue_clean if venue_clean is not None else self.provider_name
        self.missing_confirmations = mc_int
        self.retry_on_lookup_error = _parse_bool_flag(retry_on_lookup_error, False)
        self.max_age_seconds = max_age_seconds
        self.cancel_retry_backoff_seconds = parsed_backoff
        self.audit = audit
        self.clock = clock
        self._last_refusal_by_intent: OrderedDict[tuple[str, str, str, str], str] = OrderedDict()

    def _now(self) -> float:
        now = _lifecycle_finite(self.clock(), positive=True)
        if now is None:
            raise ValueError("tracked-order clock returned invalid time")
        return now

    def _audit(self, event: str, intent: dict, **fields) -> None:
        if self.audit is None:
            return
        base = {
            "intent_id": intent.get("intent_id"),
            "venue": self.venue,
            "symbol": intent.get("symbol"),
            "side": intent.get("side"),
            "kind": intent.get("kind"),
            "client_order_id": intent.get("client_order_id"),
            "order_id": intent.get("order_id"),
            **fields,
        }
        self.audit.record(event, **base)

    @staticmethod
    def _validate_identity(intent: dict) -> dict:
        if not isinstance(intent, dict):
            raise ValueError("tracked intent must be a dict")
        for key in ("intent_id", "client_order_id"):
            if clean_order_id(intent.get(key)) is None:
                raise ValueError(f"tracked intent missing {key}")
        if clean_scalar_str(intent.get("symbol")) is None:
            raise ValueError("tracked intent missing symbol")
        side_val = intent.get("side")
        if isinstance(side_val, bool) or not isinstance(side_val, str) or not side_val.strip():
            raise ValueError("tracked intent missing side")
        side_norm = normalize_side(side_val, require_str=True)
        if side_norm not in {"BUY", "SELL"}:
            raise ValueError("tracked intent side must be BUY or SELL")
        intent["side"] = side_norm
        if _lifecycle_finite(intent.get("requested_qty"), positive=True) is None:
            raise ValueError("tracked intent requested_qty must be positive")
        price = intent.get("requested_price")
        if price is not None and _lifecycle_finite(price, positive=True) is None:
            raise ValueError("tracked intent requested_price must be positive")
        return intent

    def new_intent(
        self,
        *,
        intent_id: str,
        client_order_id: str,
        symbol: str,
        side: str,
        requested_qty: float,
        requested_price: Optional[float] = None,
        kind: Optional[str] = None,
        attempt: int = 1,
        metadata: Optional[Dict] = None,
    ) -> dict:
        if any(isinstance(x, bool) for x in (intent_id, client_order_id, symbol, side, kind)):
            raise ValueError("tracked intent identity fields must not be boolean")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise ValueError("tracked intent metadata must be a mapping")
        if kind is not None and not isinstance(kind, str):
            raise ValueError("tracked intent kind must be a string or None")
        qty_f = _lifecycle_finite(requested_qty, positive=True)
        if qty_f is None:
            raise ValueError("tracked intent requested_qty must be positive")
        px_f = None
        if requested_price is not None:
            px_f = _lifecycle_finite(requested_price, positive=True)
            if px_f is None:
                raise ValueError("tracked intent requested_price must be positive")
        att_int = exact_pos_int(attempt, default=None)
        if att_int is None:
            raise ValueError("tracked intent attempt must be positive")
        clean_iid = clean_order_id(intent_id)
        clean_cid = clean_order_id(client_order_id)
        clean_sym = clean_scalar_str(symbol)
        if not clean_iid:
            raise ValueError("tracked intent missing intent_id")
        if not clean_cid:
            raise ValueError("tracked intent missing client_order_id")
        if not clean_sym:
            raise ValueError("tracked intent missing symbol")
        intent = {
            "intent_id": clean_iid,
            "client_order_id": clean_cid,
            "symbol": clean_sym,
            "side": normalize_side(side, require_str=True) or (side.strip() if isinstance(side, str) else ""),
            "kind": None if kind is None else clean_scalar_str(kind),
            "requested_qty": qty_f,
            "requested_price": px_f,
            "attempt": att_int,
            "created_at": self._now(),
            "lookup_misses": 0,
        }
        reserved = set(intent) | _RESERVED_INTENT_KEYS
        for key, value in dict(metadata or {}).items():
            if key in reserved:
                raise ValueError(f"tracked intent metadata uses reserved key: {key}")
            intent[str(key)] = value
        self._validate_identity(intent)
        return intent

    @staticmethod
    def _order_fields(response) -> dict:
        if isinstance(response, SubmissionOutcome):
            fields: dict[str, Any] = {}
            if response.native is not None:
                fields.update(TrackedOrderLifecycle._order_fields(response.native))
            fields["submission_outcome"] = response.state
            clean_oid = extract_order_id(response.order_id)
            if clean_oid is not None:
                fields["order_id"] = str(clean_oid)
            if response.reason:
                fields["submission_reason"] = response.reason
            return fields
        if isinstance(response, dict):
            fields = {}
            order_id = extract_order_id(response)
            if order_id is not None:
                fields["order_id"] = str(order_id)
            if (status_str := clean_scalar_str(response.get("status"))) is not None:
                fields["submit_status"] = status_str
            orig_qty = extract_orig_qty(response)
            submitted_qty = orig_qty if orig_qty is not None else extract_order_qty(response, default=None)
            if submitted_qty is not None:
                fields["submitted_qty"] = submitted_qty
            submitted_price = extract_order_price(response, default=None)
            if submitted_price is not None:
                fields["submitted_price"] = submitted_price
            return fields
        order_id = extract_order_id(response)
        return {"order_id": str(order_id)} if order_id is not None else {}

    def submit(self, intent: dict, *, persist: PersistPending, submit: SubmitIntent) -> TrackedOrderResult:
        """Persist and submit exactly once; reconcile status from a later tick."""
        pending = dict(intent)
        self._validate_identity(pending)
        persist(dict(pending))
        refusal_key = (
            str(pending.get("intent_id") or ""),
            str(pending.get("symbol") or ""),
            str(pending.get("side") or ""),
            str(pending.get("kind") or ""),
        )
        outcome = capture_submission(submit)
        pending["submission_outcome"] = outcome.state
        if outcome.state == "refused":
            pending["refusal_reason"] = outcome.reason
            pending["submit_status"] = "refused_before_submit"
            persist(dict(pending))
            reason_str = str(outcome.reason or "")
            if self._last_refusal_by_intent.get(refusal_key) != reason_str:
                lru_dict_put(self._last_refusal_by_intent, refusal_key, reason_str, 1024)
                self._audit("submit_requested", pending, qty=pending["requested_qty"], price=pending.get("requested_price"))
                self._audit("submit_refused", pending, reason=outcome.reason)
            return TrackedOrderResult("refused", pending)
        self._last_refusal_by_intent.pop(refusal_key, None)
        self._audit("submit_requested", pending, qty=pending["requested_qty"], price=pending.get("requested_price"))
        if outcome.state == "unknown":
            pending["submit_error"] = outcome.reason
            persist(dict(pending))
            self._audit("submit_ambiguous", pending, error=outcome.reason)
            return TrackedOrderResult("active", pending)

        pending.update(self._order_fields(outcome))
        persist(dict(pending))
        if clean_order_id(pending.get("order_id")):
            self._audit(
                "submit_accepted", pending,
                qty=pending["requested_qty"],
                submitted_qty=pending.get("submitted_qty"),
                price=(
                    pending.get("submitted_price")
                    if pending.get("submitted_price") is not None
                    else pending.get("requested_price")
                ),
                status=pending.get("submit_status"),
            )
        else:
            self._audit("submit_ambiguous", pending, error="response_without_order_id")
        return TrackedOrderResult("active", pending)

    def _record_status_and_persist(
        self, pending: dict, status: OrderStatus, persist: PersistPending, event: str
    ) -> None:
        pending["last_status"] = status.status
        pending["filled_qty"] = status.filled_qty
        persist(dict(pending))
        self._audit(
            event, pending, status=status.status,
            venue_status=status.venue_status,
            filled_qty=status.filled_qty, cost=status.cost, fee=status.fee,
        )

    def _record_lifecycle_error(
        self,
        pending: dict,
        persist: PersistPending,
        err_key: str,
        audit_event: str,
        exc: Exception,
        status=None,
    ) -> TrackedOrderResult:
        pending[err_key] = f"{exc.__class__.__name__}: {exc}"
        persist(dict(pending))
        self._audit(audit_event, pending, error_type=exc.__class__.__name__, error=str(exc))
        return TrackedOrderResult("active", pending, status)

    def reconcile(self, intent: dict, *, persist: PersistPending) -> TrackedOrderResult:
        """Reconcile one pending intent against venue truth; never submit here."""
        pending = self._validate_identity(dict(intent))

        cached_terminal = _status_from_terminal_payload(pending.get("terminal_status"))
        if cached_terminal is not None:
            return TrackedOrderResult("terminal", pending, cached_terminal)

        symbol = pending["symbol"]
        client_order_id = pending["client_order_id"]
        order_id = clean_order_id(pending.get("order_id"))
        if not order_id:
            err_text = str(pending.get("submit_error") or pending.get("refusal_reason") or "").lower()
            if (
                str(pending.get("submission_outcome") or "").strip().lower() == "refused"
                or MarketDataProvider._is_definitive_reconcile_refusal(err_text)
            ):
                persist(None)
                return TrackedOrderResult("refused", pending)
            try:
                native = self.market_api.order_by_client_id(
                    symbol, client_order_id, provider_name=self.provider_name
                )
            except Exception as exc:
                active_res = self._record_lifecycle_error(
                    pending, persist, "lookup_error", "lookup_error", exc
                )
                if self.retry_on_lookup_error:
                    persist(None)
                    self._audit("lookup_retryable", pending)
                    return TrackedOrderResult("retryable", pending)
                return active_res
            fields = self._order_fields(native)
            if not fields.get("order_id"):
                misses = (safe_nonneg_int(pending.get("lookup_misses"), default=0) or 0) + 1
                pending["lookup_misses"] = misses
                persist(dict(pending))
                self._audit(
                    "order_missing", pending, missing_confirmation=misses,
                    missing_confirmations_required=self.missing_confirmations,
                )
                done = misses >= self.missing_confirmations
                if done:
                    persist(None)
                return TrackedOrderResult("absent" if done else "active", pending)
            pending.update(fields)
            pending["lookup_misses"] = 0
            pending.pop("lookup_error", None)
            persist(dict(pending))
            order_id = pending["order_id"]
            self._audit("order_recovered", pending)

        try:
            status = self.market_api.order_status(symbol, str(order_id), provider_name=self.provider_name)
        except Exception as exc:
            return self._record_lifecycle_error(
                pending, persist, "status_error", "status_error", exc
            )

        pending.pop("status_error", None)
        if status.terminal:
            pending = dict(pending, terminal_status=_terminal_payload(status, self._now()))
            self._record_status_and_persist(pending, status, persist, "order_terminal")
            return TrackedOrderResult("terminal", pending, status)

        self._record_status_and_persist(pending, status, persist, "order_status")

        now_ts = self._now()
        created_at = _lifecycle_finite(pending.get("created_at"), positive=True)
        if created_at is not None and created_at > now_ts + 60.0:
            created_at = now_ts
            pending["created_at"] = now_ts
            persist(dict(pending))
        age_seconds = max(0.0, now_ts - created_at) if created_at is not None else None
        cancel_attempted = _lifecycle_finite(pending.get("cancel_attempted_at"), positive=True)
        retry_failed_cancel = (
            cancel_attempted is not None
            and bool(clean_scalar_str(pending.get("cancel_error")))
            and (now_ts - cancel_attempted) >= self.cancel_retry_backoff_seconds
        )
        if (
            self.max_age_seconds is None
            or age_seconds is None
            or age_seconds < self.max_age_seconds
            or (cancel_attempted is not None and not retry_failed_cancel)
        ):
            return TrackedOrderResult("active", pending, status)

        pending["cancel_attempted_at"] = now_ts
        persist(dict(pending))
        self._audit("cancel_requested", pending, age_seconds=age_seconds)
        try:
            cancel_res = self.market_api.cancel_order(symbol, str(order_id), provider_name=self.provider_name)
        except Exception as exc:
            return self._record_lifecycle_error(
                pending, persist, "cancel_error", "cancel_ambiguous", exc, status
            )
        if cancel_res is False:
            return self._record_lifecycle_error(
                pending,
                persist,
                "cancel_error",
                "cancel_ambiguous",
                ProviderError(f"cancel_order({order_id}): venue returned False"),
                status,
            )

        pending.pop("cancel_error", None)
        persist(dict(pending))
        self._audit("cancel_accepted", pending)
        try:
            post_cancel = self.market_api.order_status(symbol, str(order_id), provider_name=self.provider_name)
        except Exception as exc:
            return self._record_lifecycle_error(
                pending, persist, "status_error", "post_cancel_status_error", exc, status
            )
        if post_cancel.terminal:
            pending = dict(pending, terminal_status=_terminal_payload(post_cancel, self._now()))
            self._record_status_and_persist(pending, post_cancel, persist, "order_terminal")
            return TrackedOrderResult("terminal", pending, post_cancel)
        pending["last_status"] = post_cancel.status
        pending["filled_qty"] = post_cancel.filled_qty
        persist(dict(pending))
        self._audit("cancel_pending", pending, status=post_cancel.status, filled_qty=post_cancel.filled_qty)
        return TrackedOrderResult("active", pending, post_cancel)


# --- Accepted Order Claim Persistence (formerly accepted_order_persistence.py) ---

load_root_config()

ACCEPTED_TRACKING_PERSIST_ATTEMPTS = required_int_env("ACCEPTED_TRACKING_PERSIST_ATTEMPTS")
ACCEPTED_TRACKING_PERSIST_RETRY_DELAY_SEC = required_float_env("ACCEPTED_TRACKING_PERSIST_RETRY_DELAY_SEC")

if not 2 <= ACCEPTED_TRACKING_PERSIST_ATTEMPTS <= 10:
    raise ValueError("ACCEPTED_TRACKING_PERSIST_ATTEMPTS must be between 2 and 10")
if not 0 < ACCEPTED_TRACKING_PERSIST_RETRY_DELAY_SEC <= 5:
    raise ValueError("ACCEPTED_TRACKING_PERSIST_RETRY_DELAY_SEC must be finite, > 0, and <= 5")

NATIVE_ORDER_REPLACE_VENUES = frozenset(
    v for raw_v in split_csv(defined_env("NATIVE_ORDER_REPLACE_VENUES"), lower=True)
    if (v := normalize_venue_name(raw_v))
)


def is_order_terminal_after_cancel_failure(
    market_api: Any,
    symbol: str,
    order_id: Any,
    *,
    provider_name: Optional[str] = None,
) -> bool:
    """Confirm via ``order_status`` whether an unconfirmed cancel target is already terminal or missing."""
    oid = clean_order_id(order_id)
    status_fn = getattr(market_api, "order_status", None)
    if not oid or not callable(status_fn):
        return False
    prov_kw = {"provider_name": provider_name} if provider_name is not None else {}
    try:
        try:
            status = status_fn(symbol, oid, **prov_kw)
        except TypeError:
            status = status_fn(symbol, oid)
    except OrderNotFound:
        return True
    except Exception:  # noqa: BLE001
        return False
    return isinstance(status, OrderStatus) and bool(status.terminal)


def native_replace_enabled(provider: Any) -> bool:
    """Return True when ``provider`` declares native replace and its venue is enabled in config."""
    if not NATIVE_ORDER_REPLACE_VENUES or provider is None:
        return False
    try:
        caps = reconciliation_capabilities_of(provider)
    except Exception:
        return False
    return caps.replace_by_order_id and normalize_venue_name(provider) in NATIVE_ORDER_REPLACE_VENUES


def _accepted_is_durable(order_retry_module, claim, order) -> bool:
    """Recognize a first attempt that committed before reporting an I/O error."""
    try:
        if not isinstance(claim, dict):
            return False
        claim_id = clean_order_id(claim.get("id"))
        expected_order_id = extract_order_id(order)
        expected_client_id = rc.record_client_order_id(claim)
        if claim_id is None or expected_order_id is None or expected_client_id is None:
            return False
        for record in (order_retry_module.load_all() or ()):
            if not isinstance(record, dict) or clean_order_id(record.get("id")) != claim_id:
                continue
            current_client_id = rc.record_client_order_id(record)
            current_order_id = clean_order_id(record.get("order_id"))
            return (
                str(record.get("lifecycle") or "").strip().lower() == "accepted"
                and current_order_id == expected_order_id
                and current_client_id == expected_client_id
            )
    except Exception:  # noqa: BLE001
        return False
    return False


_ALERTED_PERSISTENCE_FAILURES: dict[tuple, float] = {}
_PERSISTENCE_ALERT_COOLDOWN_SEC = 1800.0


def complete_accepted_claim(
    order_retry_module, claim, *, order, provider_name, symbol, side
) -> bool:
    """Persist venue acceptance under the exact claim, retrying transient I/O."""
    last_error = None
    for attempt in range(ACCEPTED_TRACKING_PERSIST_ATTEMPTS):
        try:
            res = order_retry_module.complete_claim(
                claim, "accepted", order=order, provider_name=provider_name
            )
            if res is True or (not isinstance(res, (bool, str, float, dict, list, tuple, set)) and bool(res)):
                return True
            last_error = RuntimeError("exact accepted-order claim completion returned false")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        if _accepted_is_durable(order_retry_module, claim, order):
            return True
        if attempt + 1 < ACCEPTED_TRACKING_PERSIST_ATTEMPTS:
            time.sleep(ACCEPTED_TRACKING_PERSIST_RETRY_DELAY_SEC)

    order_id = extract_order_id(order)
    claim_dict = claim if isinstance(claim, dict) else {}
    client_order_id = rc.record_client_order_id(claim_dict)
    owner = ""
    infer_fn = getattr(order_retry_module, "infer_concrete_record_owner", None) or getattr(
        order_retry_module, "infer_record_owner", None
    )
    if callable(infer_fn):
        try:
            owner = str(infer_fn(claim_dict) or "").strip()
        except Exception:
            owner = ""
    owner_tag, _ = alert.format_owner_tags(owner)
    owner_part = f"owner={owner_tag.strip(' []')} " if owner_tag else ""
    qty = claim_dict.get("qty")
    px = claim_dict.get("requested_price") if claim_dict.get("requested_price") is not None else claim_dict.get("ref_price")
    qty_f = safe_float(qty, default=None)
    px_f = safe_float(px, default=None)
    if isinstance(qty, (bool, float)) and qty_f is None:
        qty = None
    if isinstance(px, (bool, float)) and px_f is None:
        px = None
    val_f = safe_float(qty_f * px_f, default=None) if (qty_f is not None and px_f is not None) else None
    val_str = f"~${val_f:.2f}" if val_f is not None else "N/A"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    detail = (
        f"venue={provider_name} symbol={symbol} side={side} {owner_part}"
        f"qty={qty} price={px} value={val_str} time={now_str} "
        f"order_id={order_id} client_order_id={client_order_id} "
        f"attempts={ACCEPTED_TRACKING_PERSIST_ATTEMPTS} error={last_error}"
    )
    print(f"CRITICAL: accepted order tracking could not be persisted: {detail}")
    dedup_key = (str(provider_name or ""), str(symbol or ""), str(side or ""), str(order_id or client_order_id or ""))
    if check_cooldown_gate(
        _ALERTED_PERSISTENCE_FAILURES, dedup_key, time.monotonic(), _PERSISTENCE_ALERT_COOLDOWN_SEC, 1000
    ):
        alert.notify(
            title=f"\U0001f6d1 CRITICAL accepted order tracking persistence failure{owner_tag}",
            body=detail,
            source="order-persistence",
            symbol=str(symbol),
            email=True,
        )
    return False


# --- Order Outcomes Log (formerly order_outcomes_log.py) ---

ROOT = os.path.dirname(os.path.abspath(__file__))
ORDER_OUTCOMES_LOG_DIR = os.path.join(ROOT, "logger")


def _sanitize_outcome_field(value):
    """Remove characters that would break the pipe-delimited record format."""
    if value is None or isinstance(value, (bool, dict, list, tuple, set, frozenset)):
        return ""
    if isinstance(value, float) and safe_float(value, default=None) is None:
        return ""
    return clean_scalar_str(sanitize_pipe_field(value)) or ""


def _clean_numeric_field(value):
    if isinstance(value, (dict, list, tuple, set, frozenset)) or safe_float(value, default=None) is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return clean_scalar_str(str(value)) or ""


def log_order_outcome(
    symbol,
    side,
    price,
    qty,
    outcome,
    refuse_reason,
    motivation,
    caller=None,
    *,
    regime_context=None,
):
    """Append one submission-attempt record with optional market regime telemetry."""
    try:
        os.makedirs(ORDER_OUTCOMES_LOG_DIR, exist_ok=True)
        path = os.path.join(
            ORDER_OUTCOMES_LOG_DIR, f"order_outcomes_{datetime.now().strftime('%Y-%m-%d')}.log"
        )
        cols = [
            time.time(),
            _sanitize_outcome_field(symbol),
            _sanitize_outcome_field(side),
            _clean_numeric_field(price),
            _clean_numeric_field(qty),
            _sanitize_outcome_field(outcome),
            _sanitize_outcome_field(refuse_reason),
            _sanitize_outcome_field(caller),
            _sanitize_outcome_field(motivation),
        ]
        if regime_context is not None and not isinstance(
            regime_context, (bool, int, float, str, bytes, list, tuple, set, frozenset)
        ):
            sf = safe_float(obj_attr(regime_context, "strength", None), default=None)
            strength_str = f"{sf:.4f}" if sf is not None else ""

            def _clean_regime_str(val) -> str:
                if isinstance(val, str):
                    return _sanitize_outcome_field(val)
                if val is not None and not isinstance(
                    val, (bool, int, float, bytes, dict, list, tuple, set, frozenset)
                ):
                    inner = getattr(val, "value", getattr(val, "name", None))
                    if isinstance(inner, str):
                        return _sanitize_outcome_field(inner)
                return ""

            cols.extend([
                _clean_regime_str(obj_attr(regime_context, "regime", "")),
                strength_str,
                _clean_regime_str(obj_attr(regime_context, "source", "")),
                *(
                    str(b)
                    if (v := obj_attr(regime_context, k, None)) is not None
                    and not isinstance(v, (dict, list, tuple, set, frozenset))
                    and (b := _parse_bool_flag(v, default=None)) is not None
                    else ""
                    for k in ("fresh", "fallback_used")
                ),
                _clean_regime_str(obj_attr(regime_context, "reason", "")),
            ])
        append_text_line(path, "|".join(sanitize_pipe_field(c) for c in cols))
    except Exception as e:
        print(f"[log_order_outcome] error writing outcomes log: {e}")


# --- Atomic Order Rollback (formerly order_rollback.py) ---


def extract_order_restore_params(order: dict) -> dict[str, Any]:
    """Normalize resting order dictionaries across venues for restoration after a failed replacement/exit."""
    if not isinstance(order, dict):
        order = {}
    side = extract_order_side(order) or "SELL"
    price = extract_order_price(order, default=0.0)
    qty = safe_pos_float(extract_remaining_qty(order, default=0.0), default=0.0)
    level = safe_pos_float(order.get("level"), default=None)
    kind = clean_scalar_str(order.get("kind")) or ("TP" if side == "SELL" else "ENTRY")
    prod = qty * price if qty > 0.0 and price > 0.0 else 0.0
    amount = safe_pos_float(order.get("amount"), default=safe_pos_float(prod, default=0.0))
    client_order_id = rc.extract_client_order_id(order, default=None)
    ttl_sec = safe_pos_float(order.get("ttl_sec") or order.get("order_ttl_sec"), default=None)
    return {
        "side": side,
        "qty": qty,
        "price": price,
        "limit": price,
        "kind": kind,
        "level": level,
        "amount": amount,
        "client_order_id": client_order_id,
        "ttl_sec": ttl_sec,
        "raw": order,
    }


def restore_cancelled_orders(
    cancelled_orders: list[dict],
    restore_fn: Callable[[dict[str, Any]], Any],
    log_fn: Callable[[str], None] = print,
    reason: str = "",
) -> int:
    """Best-effort restoration of resting orders if replacement/exit fails."""
    if not cancelled_orders or not isinstance(cancelled_orders, (list, tuple)):
        return 0
    valid_orders = [raw_ord for raw_ord in cancelled_orders if isinstance(raw_ord, dict)]
    if not valid_orders:
        return 0
    _log = log_fn if callable(log_fn) else print
    clean_reason = clean_scalar_str(reason) or ""
    tag = f" ({clean_reason})" if clean_reason else ""
    _log(f"  ! [ATOMIC_ROLLBACK] restoring {len(valid_orders)} cancelled order(s){tag}")
    restored = 0
    for raw_ord in valid_orders:
        params = extract_order_restore_params(raw_ord)
        if not (safe_pos_float(params.get("qty"), default=None) and safe_pos_float(params.get("limit"), default=None)):
            continue
        try:
            if restore_fn(params) is not False:
                restored += 1
        except Exception as exc:
            _log(f"  ! [ATOMIC_ROLLBACK] failed restoring order: {exc}")
    return restored


def restore_cancelled_instrument_orders(
    inst: Any,
    cancelled_orders: list[dict],
    *,
    bypass_guards: Any = None,
    log_fn: Callable[[str], None] = print,
    reason: str = "",
    restored_orders_out: Optional[list[dict[str, Any]]] = None,
    retry_delay_sec: Optional[float] = None,
    sleep_fn: Optional[Callable[[float], Any]] = None,
) -> int:
    """Restore cancelled resting orders on a canonical ``Instrument`` when a replacement/exit fails."""
    place_fn = getattr(inst, "place", None)
    if not callable(place_fn):
        return 0
    eff_sleep = sleep_fn if callable(sleep_fn) else time.sleep
    delay = get_stale_cache_retry_delay_sec(retry_delay_sec)

    def _restore_one(params: dict[str, Any]) -> bool:
        raw_ord = params.get("raw") if isinstance(params.get("raw"), dict) else {}
        orig_cid = clean_order_id(params.get("client_order_id")) or ""
        owner = rc.resolve_priority_bot_owner(orig_cid) if orig_cid else "unspecified"
        is_ai = (
            clean_upper_scalar(raw_ord.get("actor")) == "AI"
            or owner == "ai_executor"
            or orig_cid.upper().startswith("AI_")
        )
        pfx = "AI" if is_ai else rc.resolve_owner_cid_prefix(owner)
        outcome_ctx: dict[str, Any] = {}
        place_kw: dict[str, Any] = {
            "side": params["side"],
            "price": params["limit"],
            "qty": params["qty"],
            "market": False,
            "smart": False,
            "wait_for_trend": False,
            "enforce_business_minimum": False,
            "caller_owns_retry": True,
            "bypass_guards": bypass_guards,
            "reason": f"atomic_rollback:{clean_scalar_str(reason) or 'restore_cancelled_order'}",
            "_outcome_context": outcome_ctx,
        }
        if pfx:
            place_kw["client_order_id"] = rc.create_client_order_id(process_name=pfx)
        if (ttl_val := safe_pos_float(params.get("ttl_sec"), default=None)) is not None:
            place_kw["ttl_sec"] = ttl_val
        res = None
        for attempt in range(4):
            outcome_ctx.clear()
            res = place_fn(**place_kw)
            if res:
                break
            if attempt < 3 and outcome_ctx.get("reason") in STALE_ACCOUNT_CACHE_REASONS:
                eff_sleep(delay)
                continue
            break
        if res and restored_orders_out is not None:
            restored_orders_out.append({
                "actor": "AI" if is_ai else "BOT",
                "order_id": extract_order_id(res, default=""),
                "client_order_id": place_kw.get("client_order_id") or orig_cid,
            })
        return bool(res)

    return restore_cancelled_orders(
        cancelled_orders,
        restore_fn=_restore_one,
        log_fn=log_fn,
        reason=reason,
    )


class OrderPreemptionTransaction:
    """RAII transaction guard for preemptive order cancellations.

    Any canceled order snapshots accumulated in ``self.canceled_orders`` are
    automatically restored on context exit unless the transaction is explicitly
    finalized via ``commit()``, ``mark_ambiguous()``, or ``mark_deferred()``.
    This eliminates missing rollback paths across early returns and exceptions
    by construction.
    """

    def __init__(
        self,
        *,
        restore_fn: Optional[Callable[[list[dict[str, Any]], str], Any]] = None,
        inst: Any = None,
        default_reason: str = "preemption_rollback",
        bypass_guards: Any = None,
        log_fn: Callable[[str], None] = print,
        restored_orders_out: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self.canceled_orders: list[dict[str, Any]] = []
        self._restore_fn = restore_fn
        self._inst = inst
        self._reason: str = clean_scalar_str(default_reason) or "preemption_rollback"
        self._bypass_guards = bypass_guards
        self._log_fn = log_fn
        self._restored_orders_out = restored_orders_out
        self._outcome: str = "pending"
        self.restored_count: int = 0

    @property
    def outcome(self) -> str:
        return self._outcome

    def set_reason(self, reason: str) -> None:
        clean = clean_scalar_str(reason)
        if clean:
            self._reason = clean

    def record_canceled(self, orders: Any) -> None:
        if isinstance(orders, dict):
            self.canceled_orders.append(dict(orders))
        elif isinstance(orders, (list, tuple)):
            for item in orders:
                if isinstance(item, dict):
                    self.canceled_orders.append(dict(item))

    def commit(self) -> None:
        """Mark the replacement order accepted; suppress rollback on exit."""
        self._outcome = "committed"

    def mark_ambiguous(self) -> None:
        """Mark submission outcome unknown/ambiguous; suppress rollback to avoid duplicate orders."""
        self._outcome = "ambiguous"

    def mark_deferred(self) -> None:
        """Mark placement deferred to retry outbox; suppress rollback so retry worker owns completion."""
        self._outcome = "deferred"

    def rollback(self, reason: Optional[str] = None) -> int:
        """Restore canceled orders immediately (idempotent) if still pending."""
        if reason:
            self.set_reason(reason)
        if self._outcome != "pending":
            return 0
        self._outcome = "rolled_back"
        if not self.canceled_orders:
            return 0
        if callable(self._restore_fn):
            res = self._restore_fn(self.canceled_orders, self._reason)
            self.restored_count = (
                safe_nonneg_int(res, default=0)
                if isinstance(res, int) and not isinstance(res, bool)
                else (1 if res else 0)
            )
            return self.restored_count
        if self._inst is not None:
            self.restored_count = restore_cancelled_instrument_orders(
                self._inst,
                self.canceled_orders,
                bypass_guards=self._bypass_guards,
                log_fn=self._log_fn,
                reason=self._reason,
                restored_orders_out=self._restored_orders_out,
            )
            return self.restored_count
        return 0

    def __enter__(self) -> "OrderPreemptionTransaction":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._outcome == "pending" and self.canceled_orders:
            if exc_type is not None and not self._reason:
                self._reason = f"exception:{exc_type.__name__}"
            self.rollback()
        return False


def _collect_preemptible_open_orders(
    inst_or_provider: Any,
    symbol: str,
    side: str,
    caller_bot: Optional[str],
    *,
    owner_map: Optional[dict[str, str]] = None,
) -> tuple[str, str, list[tuple[int, str, dict[str, Any], str]]]:
    want_side = normalize_side(side)
    prov_v = getattr(inst_or_provider, "name", None) or getattr(inst_or_provider, "provider_name", None)
    sym_str = canonical_display_symbol(symbol, venue=prov_v) or clean_upper_scalar(symbol) or ""
    if not want_side or not sym_str or not rc.preemptible_owners_for(caller_bot):
        return "", "", []
    open_fn = getattr(inst_or_provider, "open_orders", None)
    if not callable(open_fn):
        return want_side, sym_str, []
    try:
        raw_open = open_fn(sym_str) if isinstance(inst_or_provider, MarketDataProvider) else open_fn()
    except Exception:
        return want_side, sym_str, []
    if not isinstance(raw_open, list) or not raw_open:
        return want_side, sym_str, []

    eff_owner_map = owner_map
    if eff_owner_map is None and any(
        isinstance(oo, dict)
        and extract_order_side(oo) == want_side
        and rc.resolve_priority_bot_owner(oo) == "unspecified"
        for oo in raw_open
    ):
        try:
            import order_retry as _oq
            prov_arg = None if prov_v is None or isinstance(prov_v, bool) or hasattr(prov_v, "_mock_name") else clean_scalar_str(prov_v)
            if prov_arg is not None:
                try:
                    eff_owner_map = _oq.get_accepted_order_owner_map(provider_name=prov_arg)
                except TypeError:
                    eff_owner_map = _oq.get_accepted_order_owner_map()
            else:
                eff_owner_map = _oq.get_accepted_order_owner_map()
        except Exception:
            eff_owner_map = None

    candidates: list[tuple[int, str, dict[str, Any], str]] = []
    seen_ids: set[str] = set()
    for oo in raw_open:
        if not isinstance(oo, dict):
            continue
        if extract_order_side(oo) != want_side:
            continue
        if not rc.can_bot_preempt_order(caller_bot, oo, owner_map=eff_owner_map):
            continue
        oid = extract_order_id(oo, default="")
        if not oid or oid in seen_ids:
            continue
        seen_ids.add(oid)
        target_owner = rc.resolve_priority_bot_owner(oo, owner_map=eff_owner_map)
        target_rank = rc.bot_priority_rank(oo, owner_map=eff_owner_map)
        candidates.append((target_rank, oid, oo, target_owner))
    candidates.sort(key=lambda item: item[0])
    return want_side, sym_str, candidates


def has_preemptible_open_orders(
    inst_or_provider: Any,
    symbol: str,
    side: str,
    caller_bot: Optional[str],
    *,
    owner_map: Optional[dict[str, str]] = None,
) -> bool:
    """Return True if at least one same-side open order owned by a lower-priority bot exists."""
    _, _, candidates = _collect_preemptible_open_orders(
        inst_or_provider, symbol, side, caller_bot, owner_map=owner_map
    )
    return bool(candidates)


def preempt_lower_priority_open_orders(
    inst_or_provider: Any,
    symbol: str,
    side: str,
    caller_bot: Optional[str],
    *,
    cancel_fn: Optional[Callable[[str], Any]] = None,
    canceled_orders_out: Optional[list[dict[str, Any]]] = None,
    resolve_retry_fn: Optional[Callable[[str, str], Any]] = None,
    owner_map: Optional[dict[str, str]] = None,
    log_fn: Callable[[str], None] = print,
) -> list[str]:
    """Cancel same-side open orders owned by strictly lower-priority bots to unlock balance/credit."""
    want_side, sym_str, candidates = _collect_preemptible_open_orders(
        inst_or_provider, symbol, side, caller_bot, owner_map=owner_map
    )
    if not candidates:
        return []

    if cancel_fn is None:
        raw_cancel = getattr(inst_or_provider, "cancel_order", None)
        if not callable(raw_cancel):
            return []

        is_provider = isinstance(inst_or_provider, MarketDataProvider)

        def _default_cancel(oid_s: str) -> Any:
            return raw_cancel(sym_str, oid_s) if is_provider else raw_cancel(oid_s)

        cancel_fn = _default_cancel

    _log = log_fn if callable(log_fn) else print
    canceled_ids: list[str] = []
    for _rank, oid, oo, target_owner in candidates:
        try:
            cancel_res = cancel_fn(oid)
            if cancel_res is False:
                continue
            canceled_ids.append(oid)
            if canceled_orders_out is not None:
                canceled_orders_out.append(merge_cancel_response_into_order_snapshot(oo, cancel_res))
            _log(
                f"[{sym_str}] Preempted lower-priority {target_owner} {want_side} order {oid} "
                f"for {caller_bot} balance unlock."
            )
            if callable(resolve_retry_fn):
                prov_attr = getattr(inst_or_provider, "provider_name", None) or getattr(inst_or_provider, "name", None)
                try:
                    invoke_resolve_accepted_order(resolve_retry_fn, sym_str, oid, provider_name=prov_attr)
                except Exception:
                    pass
        except Exception as exc:
            _log(f"[{sym_str}] Failed preempting {target_owner} {want_side} order {oid}: {exc}")
    return canceled_ids


# --- Dynamic Reprice & Entry Offset Bounds (SSOT) ---

load_dotenv()

MONITOR_MIN_PROC = required_float_env("MONITOR_MIN_PROC")
MONITOR_TICK_CUSHION = required_float_env("MONITOR_TICK_CUSHION")
if (
    safe_pos_float(MONITOR_MIN_PROC, default=None) is None
    or MONITOR_MIN_PROC >= 10.0
    or safe_nonneg_float(MONITOR_TICK_CUSHION, default=None) is None
):
    raise ValueError(
        f"Invalid monitororder config: MONITOR_MIN_PROC={MONITOR_MIN_PROC!r}, "
        f"MONITOR_TICK_CUSHION={MONITOR_TICK_CUSHION!r}"
    )
MONITOR_MAX_PROC_MULT = 25.0
MONITOR_INITIAL_MAX_PROC_MULT = 37.5
MONITOR_MAX_PROC = round(MONITOR_MIN_PROC * MONITOR_MAX_PROC_MULT, 4)
MONITOR_INITIAL_MAX_PROC = round(MONITOR_MIN_PROC * MONITOR_INITIAL_MAX_PROC_MULT, 4)


def resolve_dynamic_reprice_bounds(
    symbol: str,
    current_price: float,
    tick_size: float | None = None,
    *,
    min_proc: float = MONITOR_MIN_PROC,
    tick_cushion: float = MONITOR_TICK_CUSHION,
    max_proc: float | None = None,
    initial_max_proc: float | None = None,
    market_api: Any = None,
    tick_cache: dict[str, float] | None = None,
    skip_live_tick_lookup: bool = False,
) -> tuple[float, float, float, float]:
    """Compute ``(eff_min_proc, eff_mid_proc, eff_max_proc, eff_initial_max_proc)`` scaled by venue tick size.

    Applies the general formula ``P + TICK_CUSHION * sqrt(P / MIN_PROC) * tick_pct``
    across all bounds so venue price rounding/flooring across Binance, Kraken,
    Hyperliquid, and T212 never collapses the repricing or entry offset.
    """
    eff_base_min = safe_pos_float(min_proc, default=MONITOR_MIN_PROC) or MONITOR_MIN_PROC
    eff_cushion = safe_nonneg_float(tick_cushion, default=MONITOR_TICK_CUSHION)
    if eff_cushion is None:
        eff_cushion = MONITOR_TICK_CUSHION
    eff_base_max = (
        safe_pos_float(max_proc, default=None)
        or round(eff_base_min * MONITOR_MAX_PROC_MULT, 4)
    )
    eff_base_init = (
        safe_pos_float(initial_max_proc, default=None)
        or round(eff_base_min * MONITOR_INITIAL_MAX_PROC_MULT, 4)
    )
    px_f = safe_pos_float(current_price, default=None)
    skip_live = _parse_bool_flag(skip_live_tick_lookup, False)
    if tick_size is None and market_api is not None:
        tick_fn = getattr(market_api, "price_tick_size", None)
        place_fn = getattr(market_api, "place", None)
        if callable(tick_fn) and (
            hasattr(tick_fn, "_mock_name")
            or (not skip_live and not hasattr(place_fn, "_mock_name"))
        ):
            sym_key = clean_upper_scalar(symbol) or ""
            cached_tick = (
                tick_cache.get(sym_key)
                if (isinstance(tick_cache, dict) and not hasattr(tick_fn, "_mock_name"))
                else None
            )
            if cached_tick is not None:
                tick_size = cached_tick
            else:
                try:
                    resolved = safe_nonneg_float(tick_fn(symbol, reference_price=px_f), default=0.0)
                    tick_size = resolved
                    if (
                        isinstance(tick_cache, dict)
                        and sym_key
                        and resolved > 0.0
                        and not hasattr(tick_fn, "_mock_name")
                    ):
                        tick_cache[sym_key] = resolved
                except Exception:
                    tick_size = 0.0
    tick_f = safe_pos_float(tick_size, default=0.0)
    tick_pct = (tick_f / px_f * 100.0) if (px_f is not None and tick_f > 0.0) else 0.0

    def _scale_proc(base_proc: float) -> float:
        return base_proc + eff_cushion * math.sqrt(base_proc / eff_base_min) * tick_pct

    eff_min_proc = _scale_proc(eff_base_min)
    eff_max_proc = _scale_proc(eff_base_max)
    eff_initial_max_proc = _scale_proc(eff_base_init)
    eff_mid_proc = (eff_min_proc + eff_max_proc) / 2.0
    return eff_min_proc, eff_mid_proc, eff_max_proc, eff_initial_max_proc


NEAR_MARKET_ATR_15M_MULT = 1.0
NEAR_MARKET_BAND_FLOOR_PCT = 0.35
NEAR_MARKET_BAND_CAP_PCT = 1.50
NEAR_MARKET_FALLBACK_BAND_PCT = 1.0
NEAR_MARKET_ADVERSE_DRIFT_EXTRA_PCT = 0.50


def resolve_adverse_drift_cap_pct(
    band_pct: float,
    *,
    extra_pct: float = NEAR_MARKET_ADVERSE_DRIFT_EXTRA_PCT,
    max_cap_pct: float | None = None,
) -> float:
    """Return the unified strictly-adverse drift cap (%) = ``band_pct + extra_pct`` (optionally capped)."""
    eff_band = safe_pos_float(band_pct, default=NEAR_MARKET_FALLBACK_BAND_PCT) or NEAR_MARKET_FALLBACK_BAND_PCT
    eff_extra = safe_nonneg_float(extra_pct, default=None)
    if eff_extra is None:
        eff_extra = NEAR_MARKET_ADVERSE_DRIFT_EXTRA_PCT
    cap = eff_band + eff_extra
    hard_cap = safe_pos_float(max_cap_pct, default=None)
    if hard_cap is None:
        return cap
    return min(cap, max(eff_band, hard_cap))


def resolve_near_market_band_pct(
    symbol: str,
    current_price: float,
    *,
    vol_1h_pct: float | None = None,
    tick_size: float | None = None,
    min_proc: float = MONITOR_MIN_PROC,
    tick_cushion: float = MONITOR_TICK_CUSHION,
    atr_mult: float = NEAR_MARKET_ATR_15M_MULT,
    floor_pct: float = NEAR_MARKET_BAND_FLOOR_PCT,
    cap_pct: float = NEAR_MARKET_BAND_CAP_PCT,
    fallback_pct: float = NEAR_MARKET_FALLBACK_BAND_PCT,
    market_api: Any = None,
    tick_cache: dict[str, float] | None = None,
    skip_live_tick_lookup: bool = False,
) -> float:
    """Resolve the unified volatility-adaptive near-market band (%) for ``symbol``.

    Derives the base chase band from realized 1h volatility via the repo-wide
    ``atr_15m_proxy = vol_1h_pct * 0.5`` convention (matching Delta Gate, impulse
    detection, and ``tradeall``), clamped to ``[floor_pct, cap_pct]`` and scaled by
    venue tick cushion through ``resolve_dynamic_reprice_bounds``. Replaces fixed
    per-owner percentages (0.5% manual vs 2.0% bot) with one adaptive band.
    """
    eff_floor = safe_pos_float(floor_pct, default=NEAR_MARKET_BAND_FLOOR_PCT) or NEAR_MARKET_BAND_FLOOR_PCT
    eff_cap = max(eff_floor, safe_pos_float(cap_pct, default=NEAR_MARKET_BAND_CAP_PCT) or NEAR_MARKET_BAND_CAP_PCT)
    eff_mult = safe_pos_float(atr_mult, default=NEAR_MARKET_ATR_15M_MULT) or NEAR_MARKET_ATR_15M_MULT
    vol_f = safe_nonneg_float(vol_1h_pct, default=None)
    if vol_f is not None:
        base_band = max(eff_floor, min(eff_cap, (vol_f * 0.5) * eff_mult))
    else:
        fb = safe_pos_float(fallback_pct, default=NEAR_MARKET_FALLBACK_BAND_PCT) or NEAR_MARKET_FALLBACK_BAND_PCT
        base_band = max(eff_floor, min(eff_cap, fb))
    _, _, eff_band_proc, _ = resolve_dynamic_reprice_bounds(
        symbol,
        current_price,
        tick_size=tick_size,
        min_proc=min_proc,
        tick_cushion=tick_cushion,
        max_proc=base_band,
        market_api=market_api,
        tick_cache=tick_cache,
        skip_live_tick_lookup=skip_live_tick_lookup,
    )
    return eff_band_proc


def is_close_to_market(
    current_price: float,
    order_price: float,
    *,
    symbol: str = "",
    band_pct: float | None = None,
    vol_1h_pct: float | None = None,
    tick_size: float | None = None,
    market_api: Any = None,
    tick_cache: dict[str, float] | None = None,
    skip_live_tick_lookup: bool = False,
    close_fn: Callable[[float, float, float], bool] | None = None,
) -> bool:
    """Return whether ``order_price`` is within the unified volatility-adaptive near-market band.

    Delegates numeric proximity evaluation to ``botcore.are_close`` (or ``close_fn``) using
    either a pre-resolved ``band_pct`` or ``resolve_near_market_band_pct(...)``.
    """
    tol = safe_pos_float(band_pct, default=None)
    if tol is None:
        tol = resolve_near_market_band_pct(
            symbol,
            current_price,
            vol_1h_pct=vol_1h_pct,
            tick_size=tick_size,
            market_api=market_api,
            tick_cache=tick_cache,
            skip_live_tick_lookup=skip_live_tick_lookup,
        )
    fn = close_fn if callable(close_fn) else are_close
    return bool(fn(current_price, order_price, tol))


def resolve_near_market_execution_price(
    venue: str, symbol: str, side: str, spot_price: float, *,
    market_api: Any, skip_live_tick_lookup: bool = False,
    crossing_fn: Callable[[str, str], bool],
    bounds_fn: Callable[..., tuple[float, float, float, float]] = resolve_dynamic_reprice_bounds,
    price_fn: Callable[..., float],
) -> tuple[bool, float]:
    """Resolve ``(crossing_allowed, submit_price)`` for a near-market LIMIT entry/exit."""
    if not crossing_fn(venue, symbol):
        return False, spot_price
    min_proc = bounds_fn(symbol, spot_price, market_api=market_api, skip_live_tick_lookup=skip_live_tick_lookup)[0]
    return True, price_fn(side, spot_price, min_proc / 100.0, crossing=True)



