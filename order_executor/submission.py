"""Pure Layer-4 submission adapter translating canonical ``OrderIntent`` into placement kwargs.

Keeps producer bots (``tradeall``, ``vexecutor``, and subsequent adopters) decoupled from
ad-hoc placement flag combinations while preserving a strictly acyclic package DAG:
this module depends only on ``botcore`` and sibling ``order_executor`` domain modules.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Optional

from botcore import (
    _parse_bool_flag,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_id,
    normalize_side,
    safe_pos_float,
)

from .models import (
    CrossingMode,
    ExecutionState,
    OrderIntent,
    RefusalDisposition,
    RetryMode,
)
from .policy import classify_refusal_disposition, resolve_execution_policy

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
    "REFUSED": ExecutionState.REJECTED_PERMANENT,
    "CANCELED": ExecutionState.CANCELED,
    "CANCELLED": ExecutionState.CANCELED,
    "EXPIRED": ExecutionState.EXPIRED,
    "FAILED": ExecutionState.FAILED,
    "ERROR": ExecutionState.FAILED,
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
        if not is_market and force_flag:
            raise ValueError("Cannot override LIMIT OrderIntent with force=True")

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


def _classify_venue_status_token(venue_status: str) -> Optional[ExecutionState]:
    if venue_status in _TERMINAL_NON_FILL_VENUE_STATES:
        return _TERMINAL_NON_FILL_VENUE_STATES[venue_status]
    if venue_status and "PENDING" not in venue_status:
        if venue_status == "EXPIRED_IN_MATCH" or venue_status.endswith("EXPIRED"):
            return ExecutionState.EXPIRED
        if venue_status.endswith("REJECTED"):
            return ExecutionState.REJECTED_PERMANENT
        if venue_status.endswith(("CANCELED", "CANCELLED", "CANCEL")):
            return ExecutionState.CANCELED
    return None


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
        if (term_state := _classify_venue_status_token(venue_status)) is not None:
            return term_state, venue_status.lower()
        return ExecutionState.OPEN, None

    ctx = outcome_context if isinstance(outcome_context, Mapping) else {}
    state_s = (clean_scalar_str(ctx.get("state")) or "").lower()
    category_s = (clean_scalar_str(ctx.get("category")) or "").lower()
    reason_s = clean_scalar_str(ctx.get("reason"))
    pre_submit_refused = state_s == "refused" or category_s == "refused_pre_submit"
    if pre_submit_refused and reason_s and reason_s.lower().startswith("venue_status:"):
        v_tok = clean_upper_scalar(reason_s.split(":", 1)[1]) or ""
        if (term_state := _classify_venue_status_token(v_tok)) is not None:
            return term_state, reason_s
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


def _normalize_bypass_guards(bypass_guards: Any) -> frozenset[str]:
    """Normalize bool, guard object, string, or iterable bypass tokens into a canonical ``frozenset``."""
    if bypass_guards is None or bypass_guards is False:
        return frozenset()
    if bypass_guards is True:
        return frozenset({"all"})
    if isinstance(bypass_guards, str):
        tok = clean_scalar_str(bypass_guards)
        return frozenset({tok}) if tok else frozenset()
    if isinstance(bypass_guards, Iterable) and not isinstance(bypass_guards, (bytes, bytearray, Mapping)):
        out: set[str] = set()
        for item in bypass_guards:
            if item is True:
                out.add("all")
            elif item is not None and item is not False:
                code = clean_scalar_str(getattr(item, "code", None))
                tok = code if code else clean_scalar_str(str(item))
                if tok:
                    out.add(tok)
        return frozenset(out)
    code = clean_scalar_str(getattr(bypass_guards, "code", None))
    tok = code if code else clean_scalar_str(str(bypass_guards))
    return frozenset({tok}) if tok else frozenset()


def build_producer_intent_and_kwargs(
    *,
    owner: str,
    venue: Any,
    symbol: str,
    side: str,
    qty: Any = None,
    limit_price: Any = None,
    reference_price: Any = None,
    is_market: bool = False,
    is_forced: Optional[bool] = None,
    is_deep_passive: bool = False,
    crossing_allowed: bool = False,
    wait_for_trend: Optional[bool] = None,
    force: Optional[bool] = None,
    kind: Optional[str] = None,
    motivation: Optional[str] = None,
    intent_id: Any = None,
    client_order_id: Any = None,
    ttl_sec: Any = None,
    created_ts: Optional[float] = None,
    bypass_guards: Any = None,
    include_intent_id: bool = False,
    outcome_context: Optional[dict[str, Any]] = None,
    extra_kwargs: Optional[Mapping[str, Any]] = None,
) -> tuple[OrderIntent, dict[str, Any]]:
    """Canonical SSOT factory building ``(OrderIntent, Instrument.place kwargs)`` for any producer."""
    side_u = normalize_side(side) or clean_upper_scalar(side) or ""
    market_flag = _parse_bool_flag(is_market, False)
    forced_flag = market_flag if is_forced is None else _parse_bool_flag(is_forced, market_flag)
    eff_ttl: Optional[float] = None
    if ttl_sec is not None:
        eff_ttl = safe_pos_float(ttl_sec, default=None)
        if eff_ttl is None:
            raise ValueError(f"OrderIntent ttl_sec must be > 0, got {ttl_sec!r}")
    qty_f: Optional[float] = None
    if qty is not None:
        qty_f = safe_pos_float(qty, default=None)
        if qty_f is None:
            raise ValueError(f"OrderIntent qty must be > 0, got {qty!r}")
    kind_s = clean_scalar_str(kind) or ""
    motiv_s = clean_scalar_str(motivation) or ""
    policy = resolve_execution_policy(
        owner,
        kind=kind_s or motiv_s or None,
        is_deep_passive=is_deep_passive,
        is_forced=forced_flag,
        ttl_sec=eff_ttl,
    )
    lim_px = None if market_flag else safe_pos_float(limit_price, default=None)
    ref_px = safe_pos_float(reference_price, default=None)
    clean_iid = (
        clean_order_id(intent_id)
        or clean_order_id(client_order_id)
        or f"{owner}:{kind_s or motiv_s or 'order'}:{side_u}:{symbol}"
    )
    intent_kw: dict[str, Any] = {
        "intent_id": clean_iid,
        "owner": owner,
        "venue": clean_scalar_str(venue) or "default",
        "symbol": symbol,
        "side": side_u,
        "order_type": "MARKET" if market_flag else "LIMIT",
        "policy": policy,
        "qty": qty_f,
        "limit_price": lim_px,
        "reference_price": ref_px,
        "client_order_id": clean_order_id(client_order_id),
        "kind": kind_s,
        "motivation": motiv_s,
        "ttl_sec": eff_ttl,
        "bypass_guards": _normalize_bypass_guards(bypass_guards),
    }
    if created_ts is not None:
        intent_kw["created_ts"] = created_ts
    order_intent = OrderIntent(**intent_kw)
    place_kw = build_intent_place_kwargs(
        order_intent,
        crossing_allowed=crossing_allowed,
        wait_for_trend=wait_for_trend,
        force=force,
        include_intent_id=include_intent_id,
    )
    if outcome_context is not None:
        place_kw["_outcome_context"] = outcome_context
    if isinstance(extra_kwargs, Mapping):
        place_kw.update(extra_kwargs)
    return order_intent, place_kw


def build_producer_place_kwargs(**kwargs: Any) -> dict[str, Any]:
    """Return canonical placement kwargs built via ``build_producer_intent_and_kwargs``."""
    _, place_kw = build_producer_intent_and_kwargs(**kwargs)
    return place_kw


def build_ai_enforce_place_kwargs(
    *,
    inst: Any,
    intent: Mapping[str, Any],
    intent_id: str,
    client_order_id: str,
    decision: str,
    target_qty: float,
    price: float,
    is_limit: bool,
    bypass_guards: Any,
    outcome_ctx: dict[str, Any],
    max_slippage_ratio: float = 0.005,
) -> dict[str, Any]:
    """Build canonical AI enforce ``Instrument.place`` kwargs from ``OrderIntent`` + ``ExecutionPolicy``.

    Preserves ``Instrument.place`` pre-queue tracking (custom ``ttl_sec`` + OrderLedger recording)
    by omitting ``caller_owns_retry``, emits ``module='ai_executor'`` and ``smart=False`` on both
    LIMIT and MARKET orders, and keeps explicit ``market=not is_limit`` parity.
    """
    limit_flag = _parse_bool_flag(is_limit, False)
    if limit_flag and safe_pos_float(price, default=None) is None:
        raise ValueError(f"AI enforce LIMIT intent requires a positive price, got {price!r}")

    ttl_s = safe_pos_float(intent.get("order_ttl_sec"), default=None) if (limit_flag and isinstance(intent, Mapping)) else None
    prov_obj = getattr(inst, "_provider", None)
    venue_supports_po = bool(
        prov_obj is not None
        and callable(getattr(prov_obj, "supports_post_only", None))
        and _parse_bool_flag(prov_obj.supports_post_only(), False)
    )
    explicit_po = intent.get("post_only") if isinstance(intent, Mapping) else None
    crossing_allowed = bool(limit_flag and explicit_po is False)
    emit_post_only = bool(limit_flag and (isinstance(explicit_po, bool) or venue_supports_po))
    is_deep_passive = bool(limit_flag and explicit_po is not False and (explicit_po is True or venue_supports_po))
    preserved_bypass = set(bypass_guards) if isinstance(bypass_guards, Iterator) else bypass_guards

    built = build_producer_place_kwargs(
        owner="ai_executor",
        venue=getattr(inst, "provider_name", None),
        symbol=clean_scalar_str(getattr(inst, "symbol", None)) or "UNKNOWN",
        side=decision,
        qty=target_qty,
        limit_price=price,
        reference_price=price,
        is_market=not limit_flag,
        is_deep_passive=is_deep_passive,
        crossing_allowed=crossing_allowed,
        wait_for_trend=False,
        intent_id=intent_id,
        client_order_id=client_order_id,
        ttl_sec=ttl_s,
        bypass_guards=preserved_bypass,
        include_intent_id=True,
    )
    built.pop("caller_owns_retry", None)
    built.pop("force", None)
    if not emit_post_only:
        built.pop("post_only", None)

    place_kwargs: dict[str, Any] = {
        "side": decision,
        "qty": target_qty,
        "price": price,
        "market": not limit_flag,
        "enforce_business_minimum": False,
        "wait_for_trend": False,
        "regime_context": None,
        "_outcome_context": outcome_ctx,
        **built,
        "intent_id": intent_id,
        "client_order_id": client_order_id,
        "bypass_guards": preserved_bypass,
    }
    if not limit_flag:
        place_kwargs["slippage"] = max_slippage_ratio
    return place_kwargs


def build_fee_reserve_order_intent_and_kwargs(
    *,
    intent_id: str,
    venue: str,
    symbol: str,
    qty: float,
    price: float,
    client_order_id: str,
    ttl_sec: float,
) -> tuple[OrderIntent, dict[str, Any]]:
    """Build canonical ``PASSIVE_ONLY`` ``OrderIntent`` and placement kwargs for fee reserve top-ups."""
    return build_producer_intent_and_kwargs(
        owner="venue_fee_maintenance",
        venue=venue,
        symbol=symbol,
        side="BUY",
        qty=qty,
        limit_price=price,
        reference_price=price,
        crossing_allowed=False,
        kind="fee_reserve",
        intent_id=intent_id,
        client_order_id=client_order_id,
        ttl_sec=ttl_sec,
        include_intent_id=True,
    )


__all__ = [
    "build_ai_enforce_place_kwargs",
    "build_fee_reserve_order_intent_and_kwargs",
    "build_intent_place_kwargs",
    "build_producer_intent_and_kwargs",
    "build_producer_place_kwargs",
    "classify_submission_outcome",
    "submit_order_intent",
]
