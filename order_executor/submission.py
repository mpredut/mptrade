"""Pure Layer-4 submission adapter translating canonical ``OrderIntent`` into placement kwargs.

Keeps producer bots (``tradeall``, ``vexecutor``, and subsequent adopters) decoupled from
ad-hoc placement flag combinations while preserving a strictly acyclic package DAG:
this module depends only on ``botcore`` and sibling ``order_executor`` domain modules.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Optional

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_id,
)

from .models import (
    CrossingMode,
    ExecutionState,
    OrderIntent,
    RefusalDisposition,
    RetryMode,
)
from .policy import classify_refusal_disposition

_FILLED_VENUE_STATUSES: frozenset[str] = frozenset({
    "FILLED",
    "CLOSED",
})

_PARTIAL_VENUE_STATUSES: frozenset[str] = frozenset({
    "PARTIALLY_FILLED",
    "PARTIAL",
})

_TERMINAL_NON_FILL_VENUE_STATES: dict[str, ExecutionState] = {
    "REJECTED": ExecutionState.REJECTED_PERMANENT,
    "CANCELED": ExecutionState.CANCELED,
    "CANCELLED": ExecutionState.CANCELED,
    "EXPIRED": ExecutionState.EXPIRED,
    "FAILED": ExecutionState.FAILED,
}

_DISPOSITION_TO_EXECUTION_STATE: dict[RefusalDisposition, ExecutionState] = {
    RefusalDisposition.DEFERRED: ExecutionState.DEFERRED,
    RefusalDisposition.AMBIGUOUS: ExecutionState.SUBMIT_AMBIGUOUS,
    RefusalDisposition.REJECTED_PERMANENT: ExecutionState.REJECTED_PERMANENT,
    RefusalDisposition.RETRY_TRANSIENT: ExecutionState.FAILED,
}


def build_intent_place_kwargs(
    intent: OrderIntent,
    *,
    crossing_allowed: bool,
    wait_for_trend: Optional[bool] = None,
    force: Optional[bool] = None,
    include_intent_id: bool = False,
) -> dict[str, Any]:
    """Translate a canonical ``OrderIntent`` + ``ExecutionPolicy`` into ``Instrument.place`` kwargs.

    Rules enforced centrally:
    - ``smart=False`` on LIMIT orders (prevents legacy smart-order pushback loops).
    - ``post_only`` derived deterministically from ``policy.crossing_mode`` and
      ``crossing_allowed`` (``PASSIVE_ONLY`` -> ``True``, ``MARKET`` -> ``False``,
      ``FEE_AWARE`` -> ``not crossing_allowed``).
    - ``caller_owns_retry=True`` emitted only when ``policy.retry_mode != RetryMode.QUEUE``
      so queued-retry callers keep ``Instrument.place``'s default queue path.
    - ``intent_id`` is opt-in (``include_intent_id=True``) so caller-owned bots that rely
      on ``Instrument.place`` to write the Order Ledger do not skip ledger logging.
    """
    if not isinstance(intent, OrderIntent):
        raise TypeError(f"intent must be an OrderIntent, got {type(intent).__name__}")

    policy = intent.policy
    is_market = intent.order_type == "MARKET" or policy.crossing_mode == CrossingMode.MARKET
    if force is not None:
        force_flag = _parse_bool_flag(force, is_market)
        if is_market and not force_flag:
            raise ValueError("Cannot override MARKET OrderIntent with force=False")
        if not is_market and force_flag and policy.crossing_mode == CrossingMode.PASSIVE_ONLY:
            raise ValueError("Cannot override PASSIVE_ONLY LIMIT OrderIntent with force=True")

    kwargs: dict[str, Any] = {"smart": False}

    if is_market:
        kwargs["force"] = True
        kwargs["post_only"] = False
    else:
        if force is not None:
            kwargs["force"] = _parse_bool_flag(force, False)
        if policy.crossing_mode == CrossingMode.PASSIVE_ONLY:
            kwargs["post_only"] = True
        else:
            kwargs["post_only"] = not _parse_bool_flag(crossing_allowed, False)

    if policy.retry_mode != RetryMode.QUEUE:
        kwargs["caller_owns_retry"] = True

    if wait_for_trend is not None:
        kwargs["wait_for_trend"] = _parse_bool_flag(wait_for_trend, False)

    if intent.owner:
        kwargs["module"] = intent.owner
    if intent.bypass_guards:
        kwargs["bypass_guards"] = set(intent.bypass_guards)
    if intent.client_order_id:
        kwargs["client_order_id"] = intent.client_order_id
    if _parse_bool_flag(include_intent_id, False) and intent.intent_id:
        kwargs["intent_id"] = intent.intent_id
    if intent.kind:
        kwargs["kind"] = intent.kind
    if intent.motivation:
        kwargs["motivation"] = intent.motivation
    if intent.effective_ttl_sec is not None:
        kwargs["ttl_sec"] = intent.effective_ttl_sec

    return kwargs


def classify_submission_outcome(
    order_res: Any,
    outcome_context: Optional[Mapping[str, Any]] = None,
) -> tuple[ExecutionState, Optional[str]]:
    """Classify the raw return payload and ``_outcome_context`` of a submission attempt."""
    if extract_order_id(order_res, default=None) is not None:
        venue_status = ""
        if isinstance(order_res, Mapping):
            venue_status = clean_upper_scalar(order_res.get("status")) or ""
        if venue_status in _FILLED_VENUE_STATUSES:
            return ExecutionState.FILLED, None
        if venue_status in _PARTIAL_VENUE_STATUSES:
            return ExecutionState.PARTIAL, None
        if venue_status in _TERMINAL_NON_FILL_VENUE_STATES:
            return _TERMINAL_NON_FILL_VENUE_STATES[venue_status], venue_status.lower()
        return ExecutionState.OPEN, None

    ctx = outcome_context if isinstance(outcome_context, Mapping) else {}
    state_s = (clean_scalar_str(ctx.get("state")) or "").lower()
    category_s = (clean_scalar_str(ctx.get("category")) or "").lower()
    reason_s = clean_scalar_str(ctx.get("reason"))
    pre_submit_refused = state_s == "refused" or category_s == "refused_pre_submit"
    submit_attempted = not pre_submit_refused
    disposition = classify_refusal_disposition(reason_s, submit_attempted=submit_attempted)
    return _DISPOSITION_TO_EXECUTION_STATE[disposition], reason_s


def submit_order_intent(
    place_fn: Callable[..., Any],
    intent: OrderIntent,
    *,
    crossing_allowed: bool,
    wait_for_trend: Optional[bool] = None,
    force: Optional[bool] = None,
    include_intent_id: bool = False,
    extra_kwargs: Optional[Mapping[str, Any]] = None,
    outcome_context: Optional[dict[str, Any]] = None,
) -> tuple[Any, ExecutionState, Optional[str]]:
    """Invoke a placement callable with canonical intent kwargs and classify its outcome."""
    if not callable(place_fn):
        raise TypeError("place_fn must be callable")

    ctx = outcome_context if isinstance(outcome_context, dict) else {}
    ctx.clear()
    place_kwargs = build_intent_place_kwargs(
        intent,
        crossing_allowed=crossing_allowed,
        wait_for_trend=wait_for_trend,
        force=force,
        include_intent_id=include_intent_id,
    )
    if isinstance(extra_kwargs, Mapping):
        place_kwargs.update(extra_kwargs)
    place_kwargs["_outcome_context"] = ctx

    price_arg = intent.limit_price if intent.limit_price is not None else intent.reference_price
    order_res = place_fn(intent.symbol, intent.side, price_arg, intent.qty, **place_kwargs)
    state, reason = classify_submission_outcome(order_res, ctx)
    return order_res, state, reason


__all__ = [
    "build_intent_place_kwargs",
    "classify_submission_outcome",
    "submit_order_intent",
]
