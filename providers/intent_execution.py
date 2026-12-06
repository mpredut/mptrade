"""Autonomous AI intent preflight, shadow observation, and live order execution."""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Collection, Mapping, Optional

from botcore import (
    TOPIC_SPECS,
    _parse_bool_flag,
    canonical_topic_key,
    clean_order_id,
    clean_scalar_str,
    clean_scale,
    clean_upper_scalar,
    env_values_map,
    extract_order_id,
    extract_order_price,
    extract_order_side,
    format_notify_price,
    format_notify_qty,
    get_stale_cache_retry_delay_sec,
    normalize_side,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
)
from instrument_registry import canonical_display_symbol
import notify_engine.ntfyapi as _ntfyapi
from .ai_circuit_breaker import DEFAULT_MARKET_MIN_CONFIDENCE
from .base import MarketDataProvider
from .intent_state import (
    _extract_intent_id,
    _intent_order_ids,
    _record_intent_state,
    _resolve_clamped_intent_notional,
    ai_intent_client_order_id,
    append_intent_history,
    collect_known_ai_order_ids,
    extract_intent_horizon_hours,
    extract_intent_limit_price,
    extract_intent_order_type,
    extract_intent_trade_plan_levels,
    extract_intent_ttl_sec,
    has_explicit_market_order_type,
    intent_venue_client_order_ids,
    is_non_fiat_btc_quote_instrument,
    normalize_intent_fields,
    order_matches_intent_client_id,
)
from .order_id_context import (
    extract_client_order_id,
    resolve_order_actor,
)
from .order_ohlc_utils import (
    extract_executed_qty,
    extract_orig_qty,
)
from .order_status_ssot import is_active_or_filled_status, is_terminal_non_fill_venue_status
from .quantity import _floor_qty_decimals, round_provider_qty
from .strategy_executor import OrderNotFound
from .venue_fee_maintenance import allows_near_market_crossing

# Protective IOC slippage ceiling (50 bps) for high-conviction AI MARKET orders on venues with IOC-based market orders.
AI_MARKET_MAX_SLIPPAGE_RATIO: float = 0.005
# Distance ratio from live spot separating near-spot AI LIMIT orders (base TTL) from deep passive orders (derived multiplier).
_AI_LIMIT_NEAR_SPOT_DIST_RATIO: float = 0.005
_AI_LIMIT_DEEP_PASSIVE_TTL_MULT: float = 15.0
_AI_LIMIT_TTL_MAX_SEC: float = 86400.0


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_ai_default_order_ttl_sec() -> float:
    """Return the primary ``AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC`` anchor from env/``config.env`` without mutating ``os.environ``."""
    raw = env_values_map(_REPO_ROOT, ("AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC",)).get("AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC")
    val = safe_pos_float(raw, default=None)
    if val is None:
        raise ValueError(f"Missing or invalid required float env var: AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC={raw!r}")
    return val


def resolve_ai_deep_passive_ttl_cap_sec() -> float:
    """Return the ``AI_DEEP_PASSIVE_TTL_CAP_SEC`` ceiling for horizon-derived deep passive AI LIMIT TTL."""
    raw = env_values_map(_REPO_ROOT, ("AI_DEEP_PASSIVE_TTL_CAP_SEC",)).get("AI_DEEP_PASSIVE_TTL_CAP_SEC")
    val = safe_pos_float(raw, default=None)
    if val is None:
        raise ValueError(f"Missing or invalid required float env var: AI_DEEP_PASSIVE_TTL_CAP_SEC={raw!r}")
    return val


def resolve_ai_limit_order_ttl_sec(
    intent: Any,
    *,
    limit_price: float,
    live_price: float,
    base_ttl_sec: Optional[float] = None,
    deep_cap_sec: Optional[float] = None,
) -> float:
    """Resolve effective ``monitororder`` TTL (seconds) for an AI ``LIMIT`` order.

    Explicit AI ``ttl_min``/``ttl_sec`` takes precedence (clamped to [60s, 86400s]).
    Otherwise near-spot limits (<= 0.50% from live) inherit ``AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC``.
    Deep passive limits (> 0.50% from live) persist for the thesis ``horizon_h`` (formulaic
    correlation), clamped to [15x base floor, ``AI_DEEP_PASSIVE_TTL_CAP_SEC``]; without a declared
    horizon they derive the 15x base floor. Structural invalidation / defensive cancels retire the
    order earlier than the TTL.
    """
    if (explicit_ttl := extract_intent_ttl_sec(intent)) is not None:
        return explicit_ttl
    eff_base = safe_pos_float(base_ttl_sec, default=None)
    if eff_base is None:
        eff_base = resolve_ai_default_order_ttl_sec()
    lim_px = safe_pos_float(limit_price, default=None)
    live_px = safe_pos_float(live_price, default=None)
    if lim_px is not None and live_px is not None:
        dist_ratio = abs(lim_px - live_px) / live_px
        if dist_ratio > _AI_LIMIT_NEAR_SPOT_DIST_RATIO:
            floor_sec = min(eff_base * _AI_LIMIT_DEEP_PASSIVE_TTL_MULT, _AI_LIMIT_TTL_MAX_SEC)
            horizon_h = extract_intent_horizon_hours(intent)
            if horizon_h is None:
                return round(floor_sec, 1)
            cap_sec = safe_pos_float(deep_cap_sec, default=None)
            if cap_sec is None:
                cap_sec = resolve_ai_deep_passive_ttl_cap_sec()
            cap_sec = max(min(cap_sec, _AI_LIMIT_TTL_MAX_SEC), floor_sec)
            return round(min(max(horizon_h * 3600.0, floor_sec), cap_sec), 1)
    return round(min(eff_base, _AI_LIMIT_TTL_MAX_SEC), 1)


def resolve_intent_topic_tag(intent: dict[str, Any], venue: str) -> str:
    """Resolve canonical topic bracket tag ('[auto_cryptotrade_executor]' or '[auto_sharetrade_executor]') for an intent."""
    raw_src = intent.get("created_by") if isinstance(intent, dict) else None
    src_topic = canonical_topic_key(clean_scalar_str(raw_src) or "")
    if src_topic in TOPIC_SPECS:
        return TOPIC_SPECS[src_topic].bracket_tag
    return MarketDataProvider.resolve_venue_intent_executor_tag(venue)


def _emit_intent_alert(
    dispatch_notify_fn: Optional[Callable[..., Any]],
    status: str,
    decision: str,
    inst: Any,
    px_log_s: str,
    target_qty: float,
    effective_usd: float,
    *,
    trade_tag: str,
    detail: tuple[str, ...],
    thesis: str,
) -> None:
    _ntfyapi.emit_trade_notification(
        dispatch_notify_fn, status, decision, inst.symbol, px_log_s, target_qty, effective_usd,
        venue=inst.provider_name, owner=trade_tag, detail=detail, thesis=thesis,
        notify_kwargs={"symbol": inst.symbol},
    )


def record_shadow_intent_observation(
    inst: Any,
    intent: dict[str, Any],
    *,
    decision: str,
    target_qty: float,
    price: float,
    effective_usd: float,
    confidence: float,
    guard_allowed: bool,
    guard_reason: str,
    thesis: str,
    trade_tag: str,
    now_ts: float,
    is_limit: bool = False,
    dispatch_notify_fn: Optional[Callable[..., Any]] = None,
    log: Optional[Any] = None,
    retry_delay_sec: Optional[float] = None,
    sleep_fn: Optional[Callable[[float], Any]] = None,
) -> dict[str, Any]:
    """Record a shadow-mode intent observation and dispatch notification."""
    guard_allowed = _parse_bool_flag(guard_allowed, False)
    is_limit = _parse_bool_flag(is_limit, False)
    ord_lbl = f"{decision} LIMIT" if is_limit else decision
    qty_s = format_notify_qty(target_qty)
    px_log_s = format_notify_price(price, comma=False)
    if log:
        log.info(
            "[LLM TRADER \u00b7 SHADOW] Would execute %s %s (qty=%s, price=$%s, notional=$%.2f) on %s. Thesis: %s",
            ord_lbl, inst.symbol, qty_s, px_log_s, effective_usd, inst.provider_name, thesis,
        )
    ord_kind = "LIMIT" if is_limit else "MARKET"
    preflight_str = "PASSED" if guard_allowed else guard_reason
    _emit_intent_alert(
        dispatch_notify_fn, "SHADOW", decision, inst, px_log_s, target_qty, effective_usd,
        trade_tag=trade_tag, thesis=thesis,
        detail=(f"({ord_kind})", f"conf {confidence:.2f}", f"Preflight: {preflight_str}"),
    )

    extra_limit = {"order_type": "LIMIT", "limit_price": price} if is_limit else {"order_type": "MARKET"}
    _record_intent_state(
        intent,
        "OBSERVED_SHADOW",
        now_ts,
        guard_allowed=guard_allowed,
        guard_reason=guard_reason,
        price=price,
        qty=target_qty,
        notional_usd=effective_usd,
        **extra_limit,
    )
    return intent


def ensure_submit_account_cache_ready(
    inst: Any,
    *,
    side: Optional[str] = None,
    max_retries: int = 3,
    retry_delay_sec: Optional[float] = None,
    sleep_fn: Optional[Callable[[float], Any]] = None,
) -> tuple[bool, str]:
    """Verify provider account-cache readiness before canceling prior live open orders on BUY.

    SELL exits fail open on stale account cache across all venues so protective exits are never trapped.
    """
    if normalize_side(side) == "SELL":
        return True, ""
    prov = getattr(inst, "_provider", None)
    req_fn = getattr(inst, "_provider_bool_cap", None)
    if (
        prov is None
        or hasattr(prov, "_mock_name")
        or not callable(req_fn)
        or hasattr(req_fn, "_mock_name")
    ):
        return True, ""
    needs_permit = req_fn("requires_cache_permit") is True
    needs_venue_health = (not needs_permit) and (req_fn("enforces_venue_account_cache_health") is True)
    if not needs_permit and not needs_venue_health:
        return True, ""
    if needs_permit:
        check_fn = getattr(prov, "prepare_order_state", None)
        if not callable(check_fn) or hasattr(check_fn, "_mock_name"):
            return False, "account_cache_not_fresh"
    else:
        gate_fn = getattr(prov, "require_account_cache_fresh_for_submit", None)
        if not callable(gate_fn) or hasattr(gate_fn, "_mock_name"):
            return True, ""
        sym = str(getattr(inst, "symbol", "") or "")
        check_fn = lambda: (gate_fn(sym, "BUY"), True)[1]
    eff_sleep = sleep_fn if callable(sleep_fn) else time.sleep
    delay = get_stale_cache_retry_delay_sec(retry_delay_sec)
    attempts = max(1, (safe_nonneg_int(max_retries, default=3) or 0) + 1)
    for idx in range(attempts):
        try:
            if check_fn() is not None:
                return True, ""
        except Exception:
            pass
        if idx + 1 < attempts:
            eff_sleep(delay)
    return False, "account_cache_not_fresh"


def _is_zero_fill_terminal_non_fill_payload(order_res: Any) -> tuple[bool, str]:
    """Return ``(True, venue_status)`` when a raw placement payload is terminally rejected/canceled/expired with 0 fill."""
    if not isinstance(order_res, Mapping):
        return False, ""
    st_u = clean_upper_scalar(order_res.get("status")) or ""
    if not st_u:
        return False, ""
    if is_terminal_non_fill_venue_status(st_u) or st_u in {"FAILED", "ERROR", "REFUSED"}:
        filled_q = safe_nonneg_float(extract_executed_qty(order_res), default=0.0) or 0.0
        if filled_q <= 0.0:
            return True, st_u
    return False, ""


def _build_ai_enforce_place_kwargs(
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
    max_slippage_ratio: float = AI_MARKET_MAX_SLIPPAGE_RATIO,
) -> dict[str, Any]:
    """Self-contained Layer-3 parity builder for AI enforce ``Instrument.place`` kwargs.

    Layer-6 callers (``orchestratorTrade.autonomous_intent_gateway``) inject the canonical
    ``order_executor.build_ai_enforce_place_kwargs`` builder so ``providers`` stays strictly
    acyclic with ``order_executor`` while direct Layer-3 callers preserve identical kwargs.
    """
    limit_flag = _parse_bool_flag(is_limit, False)
    px_f = safe_pos_float(price, default=None)
    if limit_flag and px_f is None:
        raise ValueError(f"AI enforce LIMIT intent requires a positive price, got {price!r}")

    ttl_s = safe_pos_float(intent.get("order_ttl_sec"), default=None) if (limit_flag and isinstance(intent, Mapping)) else None
    prov_obj = getattr(inst, "_provider", None)
    venue_supports_po = bool(
        prov_obj is not None
        and callable(getattr(prov_obj, "supports_post_only", None))
        and _parse_bool_flag(prov_obj.supports_post_only(), False)
    )
    explicit_po = intent.get("post_only") if isinstance(intent, Mapping) else None

    place_kwargs: dict[str, Any] = {
        "side": decision,
        "qty": target_qty,
        "price": price,
        "market": not limit_flag,
        "smart": False,
        "module": "ai_executor",
        "enforce_business_minimum": False,
        "wait_for_trend": False,
        "intent_id": intent_id,
        "client_order_id": client_order_id,
        "regime_context": None,
        "bypass_guards": bypass_guards,
        "_outcome_context": outcome_ctx,
    }
    if limit_flag:
        if explicit_po is False:
            place_kwargs["post_only"] = False
        elif explicit_po is True or venue_supports_po:
            place_kwargs["post_only"] = True
        if ttl_s is not None:
            place_kwargs["ttl_sec"] = ttl_s
    else:
        place_kwargs["slippage"] = max_slippage_ratio
    return place_kwargs


def execute_enforce_intent_order(
    inst: Any,
    intent: dict[str, Any],
    *,
    intent_id: str,
    decision: str,
    target_qty: float,
    price: float,
    effective_usd: float,
    guard_allowed: bool,
    guard_reason: str,
    thesis: str,
    trade_tag: str,
    now_ts: float,
    bypass_guards: Any,
    is_limit: bool = False,
    dispatch_notify_fn: Optional[Callable[..., Any]] = None,
    log: Optional[Any] = None,
    retry_delay_sec: Optional[float] = None,
    sleep_fn: Optional[Callable[[float], Any]] = None,
    place_kwargs_builder: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Execute an enforce-mode trade intent via Instrument.place with retry on stale account cache."""
    guard_allowed = _parse_bool_flag(guard_allowed, False)
    is_limit = _parse_bool_flag(is_limit, False)
    ord_lbl = f"{decision} LIMIT" if is_limit else decision
    ord_kind = "LIMIT" if is_limit else "MARKET"
    px_log_s = format_notify_price(price, comma=False)
    if not guard_allowed:
        if log:
            log.warning(
                "[LLM TRADER \u00b7 ENFORCE] Operational guard blocked %s %s: %s",
                ord_lbl, inst.symbol, guard_reason,
            )
        _emit_intent_alert(
            dispatch_notify_fn, "BLOCKED", decision, inst, px_log_s, target_qty, effective_usd,
            trade_tag=trade_tag, thesis=thesis, detail=(ord_kind, f"Reason: {guard_reason}"),
        )

        _record_intent_state(
            intent,
            "BLOCKED_BY_GUARD",
            now_ts,
            guard_reason=guard_reason,
            price=price,
            qty=target_qty,
            notional_usd=effective_usd,
        )
        return intent

    if log:
        log.warning(
            "[LLM TRADER \u00b7 ENFORCE] Executing %s %s (qty=%s, price=$%s, notional=$%.2f) on %s...",
            ord_lbl, inst.symbol, format_notify_qty(target_qty), px_log_s, effective_usd, inst.provider_name,
        )

    try:
        intent_cid = ai_intent_client_order_id(intent_id)
        outcome_ctx: dict[str, Any] = {}
        order_res = None

        def _cleanup_refused_retry_records() -> None:
            if not intent_id:
                return
            try:
                MarketDataProvider.discard_refused_intent_retry_records(intent_id)
            except Exception:
                pass

        kwargs_builder = place_kwargs_builder if callable(place_kwargs_builder) else _build_ai_enforce_place_kwargs
        stale_cache_retries = 0
        retried_insufficient_free = False
        for _attempt in range(5):
            outcome_ctx.clear()
            place_kwargs = kwargs_builder(
                inst=inst,
                intent=intent,
                intent_id=intent_id,
                client_order_id=intent_cid,
                decision=decision,
                target_qty=target_qty,
                price=price,
                is_limit=is_limit,
                bypass_guards=bypass_guards,
                outcome_ctx=outcome_ctx,
                max_slippage_ratio=AI_MARKET_MAX_SLIPPAGE_RATIO,
            )
            order_res = inst.place(**place_kwargs)
            if order_res:
                break
            refused_state = outcome_ctx.get("state") == "refused" or outcome_ctx.get("category") == "refused_pre_submit"
            reason_str = clean_scalar_str(outcome_ctx.get("reason")) or ""
            if (
                stale_cache_retries < 3
                and refused_state
                and reason_str in ("account_cache_not_fresh", "account_cache_snapshot_changed")
            ):
                stale_cache_retries += 1
                _cleanup_refused_retry_records()
                (sleep_fn if callable(sleep_fn) else time.sleep)(
                    get_stale_cache_retry_delay_sec(retry_delay_sec)
                )
                continue
            if (
                not retried_insufficient_free
                and refused_state
                and decision == "BUY"
                and "insufficient-free-for-stocks-buy" in reason_str.lower()
            ):
                retried_insufficient_free = True
                scaled_qty = _floor_qty_decimals(
                    round_provider_qty(getattr(inst, "_provider", None), str(getattr(inst, "symbol", "") or ""), target_qty * 0.94),
                    2,
                )
                if 0.0 < scaled_qty < target_qty and (price <= 0.0 or scaled_qty * price >= 1.0):
                    target_qty = scaled_qty
                    if price > 0.0:
                        effective_usd = round(target_qty * price, 2)
                    _cleanup_refused_retry_records()
                    continue
            break
        is_term_non_fill, term_venue_st = _is_zero_fill_terminal_non_fill_payload(order_res)
        if order_res and not is_term_non_fill:
            _cleanup_refused_retry_records()
            if log:
                log.info(
                    "[LLM TRADER \u00b7 ENFORCE] Successfully placed %s %s: %s",
                    ord_lbl, inst.symbol, order_res,
                )
            order_id_str = extract_order_id(order_res, default="N/A")
            intent["execution_payload"] = order_res
            extra_limit: dict[str, Any] = {"order_type": "LIMIT", "limit_price": price} if is_limit else {"order_type": "MARKET"}
            if order_id_str and order_id_str != "N/A":
                extra_limit["order_id"] = order_id_str
            _record_intent_state(
                intent,
                "EXECUTED",
                now_ts,
                price=price,
                qty=round(target_qty, 8),
                notional_usd=effective_usd,
                payload=order_res,
                **extra_limit,
            )

            if callable(dispatch_notify_fn):
                try:
                    venue_st = (
                        str(order_res.get("status") or "").strip().upper()
                        if isinstance(order_res, dict)
                        else ""
                    )
                    is_resting = (venue_st != "FILLED") and (
                        is_limit or venue_st in ("NEW", "OPEN", "RESTING", "ACCEPTED", "PENDING", "WORKING")
                    )
                    _ntfyapi.dispatch_order_event_notification(
                        inst.symbol,
                        decision,
                        order_id_str,
                        price,
                        target_qty,
                        default_verb="PLACED" if is_resting else "FILLED",
                        default_icon="\U0001f4dd" if is_resting else "\U0001f389",
                        order_type=ord_kind,
                        venue=inst.provider_name,
                        owner="ai_executor",
                        source=None,
                        trade_tag=trade_tag,
                        notional_usd=effective_usd,
                        thesis=thesis,
                        notify_fn=dispatch_notify_fn,
                        include_price=False,
                    )
                except Exception as notify_exc:
                    if log:
                        log.debug("Notification failed after order execution: %s", notify_exc)
        else:
            refusal_reason = (
                f"venue_status:{term_venue_st}"
                if is_term_non_fill
                else (clean_scalar_str(outcome_ctx.get("reason")) or "Instrument.place returned None")
            )
            refusal_cat = clean_scalar_str(outcome_ctx.get("category")) or ""
            if log:
                log.warning(
                    "[LLM TRADER \u00b7 ENFORCE] Order placement refused or failed for %s %s: %s",
                    decision, inst.symbol, refusal_reason,
                )
            _emit_intent_alert(
                dispatch_notify_fn, "REFUSED", decision, inst, px_log_s, target_qty, effective_usd,
                trade_tag=trade_tag, thesis=thesis, detail=(ord_kind, f"Reason: {refusal_reason}"),
            )

            sub_state = clean_scalar_str(outcome_ctx.get("state")) or ""
            extra_cat: dict[str, Any] = {"category": refusal_cat} if refusal_cat else {}
            if sub_state:
                extra_cat["submission_state"] = sub_state
            if is_term_non_fill and isinstance(order_res, Mapping):
                extra_cat["payload"] = dict(order_res)
            _record_intent_state(intent, "FAILED", now_ts, reason=refusal_reason, **extra_cat)
            if is_term_non_fill or outcome_ctx.get("state") == "refused" or outcome_ctx.get("category") == "refused_pre_submit":
                _cleanup_refused_retry_records()
    except Exception as e:
        if log:
            log.error("[LLM TRADER \u00b7 ENFORCE] Exception executing %s %s: %s", decision, inst.symbol, e)
        title = f"\U0001f6a8 {trade_tag} ERROR {decision} {inst.symbol}"
        body = f"Execution exception: {e}\nThesis: {thesis}"
        if callable(dispatch_notify_fn):
            dispatch_notify_fn(title=title, body=body, symbol=inst.symbol)

        _record_intent_state(intent, "FAILED", now_ts, action="ERROR", error=str(e))

    return intent


def _iter_matching_open_orders(
    raw_open: Any, want_side: str, *, any_side: bool = False
) -> list[tuple[dict[str, Any], str, str]]:
    out: list[tuple[dict[str, Any], str, str]] = []
    if not isinstance(raw_open, list):
        return out
    for oo in raw_open:
        if not isinstance(oo, dict):
            continue
        oo_side = extract_order_side(oo) or normalize_side(oo.get("side") or oo.get("type"))
        if not any_side and oo_side != want_side:
            continue
        out.append((oo, oo_side, extract_order_id(oo, default="")))
    return out


def _is_unconfigured_mock_callable(fn: Any) -> bool:
    return bool(
        hasattr(fn, "_mock_name")
        and getattr(fn, "side_effect", None) is None
        and hasattr(getattr(fn, "return_value", None), "_mock_name")
    )


def _call_inst_or_provider_order_lookup(
    inst: Any, method_name: str, order_ref: str, *, raise_on_error: bool = False
) -> Any:
    sym = clean_scalar_str(getattr(inst, "symbol", None)) or ""
    inst_fn = getattr(inst, method_name, None)
    prov = getattr(inst, "_provider", None)
    prov_fn = getattr(prov, method_name, None) if prov is not None else None
    try:
        if callable(inst_fn) and not _is_unconfigured_mock_callable(inst_fn):
            return inst_fn(str(order_ref))
        if sym and callable(prov_fn) and not _is_unconfigured_mock_callable(prov_fn):
            return prov_fn(sym, str(order_ref))
    except Exception:
        if raise_on_error:
            raise
        return None
    return None


def _missing_target_order_blocks_replacement(
    inst: Any,
    order_id: str,
    *,
    want_side: Optional[str] = None,
    fail_closed_on_error: bool = False,
) -> bool:
    """Return True when a targeted same-side order absent from ``open_orders()`` already executed, remains active, or cannot be verified."""
    try:
        st = _call_inst_or_provider_order_lookup(
            inst, "order_status", order_id, raise_on_error=fail_closed_on_error
        )
    except OrderNotFound:
        return False
    except Exception:
        return bool(fail_closed_on_error)
    if st is None:
        return False
    if want_side in ("BUY", "SELL"):
        st_side = (
            extract_order_side(st)
            if isinstance(st, dict)
            else normalize_side(getattr(st, "side", None) if not hasattr(getattr(st, "side", None), "_mock_name") else None)
        )
        if st_side in ("BUY", "SELL") and st_side != want_side:
            return False
    st_lc = (clean_scalar_str(st.get("status") if isinstance(st, dict) else getattr(st, "status", None)) or "").lower()
    if not st_lc:
        return bool(fail_closed_on_error)
    raw_fq = (
        (extract_executed_qty(st) or safe_pos_float(st.get("filled_qty"), default=0.0) or 0.0)
        if isinstance(st, dict)
        else getattr(st, "filled_qty", 0.0)
    )
    return is_active_or_filled_status(st_lc, raw_fq)


def cancel_existing_ai_open_orders(
    inst: Any,
    side: str,
    log: Optional[Any] = None,
    *,
    known_ai_order_ids: Optional[set[str]] = None,
    intents: Optional[list[dict[str, Any]]] = None,
    include_bot_orders: bool = False,
    only_bot_orders: bool = False,
    any_side: bool = False,
    exclude_order_ids: Optional[set[str]] = None,
    target_order_ids: Optional[Collection[str]] = None,
    verify_not_filled: bool = False,
    failed_order_ids: Optional[list[str]] = None,
    scan_errors: Optional[list[str]] = None,
    canceled_orders_out: Optional[list[dict[str, Any]]] = None,
    non_ai_cancel_filter: Optional[Callable[[Optional[dict[str, Any]], str], bool]] = None,
    denied_order_ids: Optional[list[str]] = None,
) -> list[str]:
    """Cancel prior unfilled AI-placed (or bot-placed when ``include_bot_orders=True``) open orders on the symbol.

    ``non_ai_cancel_filter(order, side)`` decides per bot/operator order whether the AI may preempt it
    (``order`` is None for queued retry records); a denied order stays live, is reported in
    ``denied_order_ids`` and is never treated as a failed cancel.
    """
    canceled_ids: list[str] = []
    open_fn = getattr(inst, "open_orders", None)
    cancel_fn = getattr(inst, "cancel_order", None)
    include_bots = bool(_parse_bool_flag(include_bot_orders, False))
    only_bots = bool(_parse_bool_flag(only_bot_orders, False))
    match_any_side = bool(_parse_bool_flag(any_side, False))
    want_side = normalize_side(side)
    targeted: Optional[set[str]] = None
    targeted_lc: set[str] = set()
    if target_order_ids is not None:
        targeted = {
            str(oid_s)
            for x in target_order_ids
            if x is not None and not isinstance(x, bool) and (oid_s := extract_order_id(x, default=""))
        }
        targeted_lc = {t.lower() for t in targeted}
    eff_any_side = match_any_side or bool(targeted)
    if not callable(open_fn) or not callable(cancel_fn) or (not eff_any_side and not want_side):
        if scan_errors is not None and (not callable(open_fn) or not callable(cancel_fn)):
            scan_errors.append("cancel_capability_unavailable")
        return canceled_ids
    if isinstance(exclude_order_ids, str):
        excluded = {cid} if (cid := clean_order_id(exclude_order_ids)) else set()
    elif (
        exclude_order_ids is not None
        and not isinstance(exclude_order_ids, (bool, bytes, dict))
        and hasattr(exclude_order_ids, "__iter__")
    ):
        excluded = {
            cid
            for x in exclude_order_ids
            if (cid := clean_order_id(x)) is not None
        }
    else:
        excluded = set()
    inst_venue = getattr(inst, "provider_name", None)
    inst_sym = getattr(inst, "symbol", None)
    ai_oids = collect_known_ai_order_ids(
        intents, known_ai_order_ids, venue=inst_venue, symbol=inst_sym
    )
    try:
        raw_open = open_fn()
    except Exception as e:
        if scan_errors is not None:
            scan_errors.append(str(e) or type(e).__name__)
        if log:
            log.debug("Open order scan failed before replacement: %s", e)
        raw_open = None

    def _explicit_parent_refs_lc(raw_order: dict[str, Any]) -> set[str]:
        refs: set[str] = set()
        for pk in ("replaces_order_id", "replaced_order_id", "parent_order_id", "parent_client_order_id", "origClientOrderId"):
            if p_val := clean_order_id(raw_order.get(pk)):
                refs.add(p_val.lower())
        return refs

    matched_targets_lc: set[str] = set()
    seen_cancel_refs: set[str] = set()
    pending_cancels: list[tuple[str, bool, str, dict[str, Any]]] = []
    linked_replacement_cancels: list[tuple[str, bool, str, dict[str, Any], set[str]]] = []
    for oo, oo_side, oid in _iter_matching_open_orders(raw_open, want_side, any_side=eff_any_side):
        coid = extract_client_order_id(oo)
        if (oid and str(oid) in excluded) or (coid and str(coid) in excluded):
            continue
        is_ai_order = resolve_order_actor(oo, ai_oids, venue=inst_venue, symbol=inst_sym) == "AI"
        cancel_ref = str(oid or coid or "")
        preempt_denied = bool(
            not is_ai_order
            and non_ai_cancel_filter is not None
            and not non_ai_cancel_filter(oo, oo_side or side)
        )
        if targeted is not None:
            oid_hit = bool(oid and (str(oid) in targeted or str(oid).lower() in targeted_lc))
            coid_hit = bool(coid and (str(coid) in targeted or str(coid).lower() in targeted_lc))
            if not (oid_hit or coid_hit):
                parent_refs = _explicit_parent_refs_lc(oo)
                if (
                    include_bots
                    and not is_ai_order
                    and not preempt_denied
                    and parent_refs
                    and (parent_refs & targeted_lc)
                    and cancel_ref
                ):
                    linked_replacement_cancels.append((cancel_ref, False, oo_side or side, oo, parent_refs))
                continue
            if oid_hit:
                matched_targets_lc.add(str(oid).lower())
            if coid_hit:
                matched_targets_lc.add(str(coid).lower())
        if preempt_denied:
            if include_bots and denied_order_ids is not None and cancel_ref and cancel_ref not in denied_order_ids:
                denied_order_ids.append(cancel_ref)
            if include_bots:
                continue
        if is_ai_order and only_bots:
            if targeted is not None and failed_order_ids is not None:
                failed_order_ids.append(cancel_ref or "<missing_order_id>")
            continue
        if not is_ai_order and not include_bots:
            if targeted is not None and failed_order_ids is not None:
                failed_order_ids.append(cancel_ref or "<missing_order_id>")
            continue
        if not cancel_ref:
            if failed_order_ids is not None:
                failed_order_ids.append("<missing_order_id>")
            continue
        if cancel_ref in seen_cancel_refs:
            continue
        seen_cancel_refs.add(cancel_ref)
        pending_cancels.append((cancel_ref, is_ai_order, oo_side or side, oo))

    if (
        targeted
        and _parse_bool_flag(verify_not_filled, default=False)
        and failed_order_ids is not None
        and not scan_errors
    ):
        for t_oid in sorted(targeted):
            if t_oid.lower() in matched_targets_lc or t_oid in excluded:
                continue
            if _missing_target_order_blocks_replacement(
                inst, t_oid, want_side=want_side, fail_closed_on_error=True
            ):
                failed_order_ids.append(t_oid)
                if log:
                    log.warning(
                        "[INTENT GATEWAY] Targeted prior order %s on %s already filled or remains open; aborting replacement.",
                        t_oid, getattr(inst, "symbol", ""),
                    )
        if failed_order_ids:
            return canceled_ids

    if targeted and include_bots and linked_replacement_cancels:
        missing_targets_lc = {
            t.lower()
            for t in targeted
            if t.lower() not in matched_targets_lc
            and t not in excluded
            and not t.upper().startswith("AI_")
        }
        if missing_targets_lc:
            for cancel_ref, is_ai_f, eff_side, raw_oo, p_refs in linked_replacement_cancels:
                if (p_refs & missing_targets_lc) and cancel_ref not in seen_cancel_refs:
                    seen_cancel_refs.add(cancel_ref)
                    pending_cancels.append((cancel_ref, is_ai_f, eff_side, raw_oo))

    for cancel_ref, is_ai_order, eff_oo_side, raw_oo in pending_cancels:
        try:
            if cancel_fn(cancel_ref) is False:
                if failed_order_ids is not None:
                    failed_order_ids.append(cancel_ref)
                if log:
                    log.warning(
                        "[INTENT GATEWAY] Venue refused cancel of prior open order %s on %s; it stays active.",
                        cancel_ref, getattr(inst, "symbol", ""),
                    )
                continue
            canceled_ids.append(cancel_ref)
            if canceled_orders_out is not None and isinstance(raw_oo, dict):
                snap_oo = dict(raw_oo)
                if is_ai_order and "actor" not in snap_oo:
                    snap_oo["actor"] = "AI"
                canceled_orders_out.append(snap_oo)
            if log:
                log.info(
                    "[INTENT GATEWAY] Canceled prior %s open %s order %s on %s before replacement.",
                    "AI" if is_ai_order else "BOT",
                    eff_oo_side,
                    cancel_ref,
                    getattr(inst, "symbol", ""),
                )
        except Exception as ce:
            if failed_order_ids is not None:
                failed_order_ids.append(cancel_ref)
            if log:
                log.warning("Could not cancel open order %s: %s", cancel_ref, ce)

    raw_inst_sym = getattr(inst, "symbol", None)
    sym_str = (
        canonical_display_symbol(raw_inst_sym, venue=getattr(inst, "provider_name", None))
        or clean_upper_scalar(raw_inst_sym)
        or ""
    )
    if sym_str and not hasattr(raw_inst_sym, "_mock_name"):
        try:
            if targeted is not None:
                for cid_done in canceled_ids:
                    MarketDataProvider.resolve_accepted_retry_order(sym_str, cid_done)
            raw_prov = getattr(inst, "provider_name", None)
            prov_arg = None if hasattr(raw_prov, "_mock_name") else clean_scalar_str(raw_prov)
            if targeted is None or (include_bots and any(t.lower() not in matched_targets_lc for t in targeted)):
                to_discard = MarketDataProvider.discard_superseded_symbol_retry_records(
                    sym_str,
                    want_side,
                    canceled_ids=canceled_ids,
                    ai_order_ids=ai_oids,
                    include_bot_orders=bool(
                        include_bots
                        and (non_ai_cancel_filter is None or non_ai_cancel_filter(None, want_side or side))
                    ),
                    any_side=eff_any_side,
                    cancel_fn_is_mock=hasattr(cancel_fn, "_mock_name"),
                    provider_name=prov_arg,
                )
                if to_discard and log:
                    log.info(
                        "[INTENT GATEWAY] Discarded %d superseded order_retry record(s) on %s: %s",
                        len(to_discard), sym_str, to_discard,
                    )
        except Exception as re_err:
            if log:
                log.debug("Order retry queue cleanup skipped on %s: %s", sym_str, re_err)
    return canceled_ids


def find_duplicate_ai_open_limit_order(
    inst: Any,
    side: str,
    limit_price: float,
    notional_usd: float,
    *,
    known_ai_order_ids: Optional[set[str]] = None,
    intents: Optional[list[dict[str, Any]]] = None,
    require_notional_match: bool = True,
) -> Optional[str]:
    """Return the venue order ID of an unfilled AI open limit order at the same side, price (<= 1 bps), and (when required) notional (<= 5%)."""
    open_fn = getattr(inst, "open_orders", None)
    want_side = normalize_side(side)
    lim_px = safe_pos_float(limit_price, default=None)
    notional_f = safe_pos_float(notional_usd, default=None)
    req_notional = bool(_parse_bool_flag(require_notional_match, True))
    if not callable(open_fn) or not want_side or lim_px is None or notional_f is None:
        return None
    try:
        raw_open = open_fn()
        if not isinstance(raw_open, list):
            return None
        inst_venue = getattr(inst, "provider_name", None)
        inst_sym = getattr(inst, "symbol", None)
        ai_oids = collect_known_ai_order_ids(
            intents, known_ai_order_ids, venue=inst_venue, symbol=inst_sym
        )
        if isinstance(intents, dict):
            intents = intents.get("intents")
        intent_notional_by_id: dict[str, tuple[float, float]] = {}
        if req_notional and isinstance(intents, list):
            for item in intents:
                if not isinstance(item, dict):
                    continue
                p_sug = safe_pos_float(item.get("suggested_notional_usd"), default=None)
                p_clamp = safe_pos_float(item.get("clamped_notional_usd"), default=None)
                if p_clamp is None and isinstance(item.get("history"), list):
                    for h_entry in reversed(item["history"]):
                        if isinstance(h_entry, dict) and str(h_entry.get("action") or "").upper() in ("EXECUTED", "PLACED"):
                            p_clamp = safe_pos_float(h_entry.get("notional_usd"), default=None)
                            if p_clamp is not None:
                                break
                if p_sug is None or p_clamp is None:
                    continue
                for k in _intent_order_ids(item):
                    if k:
                        intent_notional_by_id[k] = (p_sug, p_clamp)
                        intent_notional_by_id[k.lower()] = (p_sug, p_clamp)
        for oo, _oo_side, oid in _iter_matching_open_orders(raw_open, want_side):
            if resolve_order_actor(oo, ai_oids, venue=inst_venue, symbol=inst_sym) != "AI":
                continue
            if extract_executed_qty(oo) > 0:
                continue
            oo_px = extract_order_price(oo)
            if oo_px <= 0 or abs(oo_px - lim_px) / lim_px > 1e-4:
                continue
            oo_qty = extract_orig_qty(oo)
            oo_notional = oo_px * oo_qty if oo_qty is not None else 0.0
            if oo_notional <= 0:
                continue
            if req_notional:
                notional_ok = abs(oo_notional - notional_f) <= max(1.0, 0.05 * max(notional_f, oo_notional))
                if not notional_ok and intent_notional_by_id:
                    cid = extract_client_order_id(oo, default="")
                    prior_pair = (
                        intent_notional_by_id.get(str(oid))
                        or intent_notional_by_id.get(str(oid).lower())
                    ) if oid else None
                    if prior_pair is None and cid:
                        prior_pair = (
                            intent_notional_by_id.get(str(cid))
                            or intent_notional_by_id.get(str(cid).lower())
                        )
                    if prior_pair is not None:
                        p_sug, p_clamp = prior_pair
                        if (
                            abs(p_sug - notional_f) <= max(1.0, 0.05 * max(notional_f, p_sug))
                            and abs(oo_notional - p_clamp) <= max(1.0, 0.05 * max(p_clamp, oo_notional))
                        ):
                            notional_ok = True
                if not notional_ok:
                    continue
            if oid:
                return str(oid)
    except Exception:
        return None
    return None


def resolve_intent_execution_price(
    intent: dict[str, Any],
    *,
    intent_id: str,
    decision: str,
    symbol: str,
    live_price: float,
    now_ts: float,
    venue: str = "",
    confidence: Optional[float] = None,
    market_min_confidence: float = DEFAULT_MARKET_MIN_CONFIDENCE,
    base_limit_ttl_sec: Optional[float] = None,
    fee_spec: Optional[Mapping[str, Any]] = None,
    log: Optional[Any] = None,
) -> tuple[bool, float, bool]:
    """Validate and resolve spot execution type/price: high-conviction ``MARKET`` on permitted venues or fee-aware ``LIMIT`` with auto-TTL."""
    live_px = safe_pos_float(live_price, default=None)
    dec_norm = normalize_side(decision)
    if not isinstance(intent, dict) or live_px is None or dec_norm not in ("BUY", "SELL"):
        return False, 0.0, False
    eff_venue = clean_scalar_str(venue) or clean_scalar_str(intent.get("venue")) or ""
    explicit_market = has_explicit_market_order_type(intent)
    if explicit_market:
        eff_conf = clean_scale(
            confidence if confidence is not None else intent.get("confidence"),
            default=0.0,
            allow_percent=True,
        )
        mkt_min = safe_nonneg_float(market_min_confidence, default=DEFAULT_MARKET_MIN_CONFIDENCE)
        venue_allows_mkt = bool(eff_venue) and MarketDataProvider.allows_ai_market_execution(eff_venue)
        if mkt_min > 0.0 and eff_conf >= mkt_min and venue_allows_mkt:
            intent["order_type"] = "MARKET"
            intent.pop("limit_price", None)
            intent.pop("post_only", None)
            intent.pop("order_ttl_sec", None)
            return True, live_px, False
        downgrade_reason = (
            "market_execution_disabled"
            if mkt_min <= 0.0
            else ("venue_disallows_market" if not venue_allows_mkt else "confidence_below_market_threshold")
        )
        if log:
            log.info(
                "[INTENT GATEWAY] Downgrading %s MARKET %s on %s to LIMIT (%s; conf=%.2f, min=%.2f)",
                dec_norm, symbol, eff_venue or "unknown", downgrade_reason, eff_conf, mkt_min,
            )
        append_intent_history(intent, {
            "ts": now_ts,
            "action": "DOWNGRADED_MARKET_TO_LIMIT",
            "reason": downgrade_reason,
            "venue": eff_venue,
            "confidence": eff_conf,
            "market_min_confidence": mkt_min,
        })
    order_type = extract_intent_order_type(intent)
    limit_px = extract_intent_limit_price(intent, default=None)
    is_urgent_reversal = (
        (clean_upper_scalar(intent.get("urgency")) or "") == "HIGH"
        or _parse_bool_flag(intent.get("cancel_bot_open_orders"), False)
    )
    can_cross = allows_near_market_crossing(
        eff_venue,
        symbol,
        fee_spec=fee_spec,
        now_ts=now_ts,
    )
    allow_crossing = False
    price = live_px
    if order_type == "LIMIT":
        if limit_px is None or limit_px <= 0 or limit_px < live_px * 0.50 or limit_px > live_px * 2.00:
            if not is_urgent_reversal:
                fallback_mult = 0.995 if dec_norm == "BUY" else 1.005
                price = round(live_px * fallback_mult, 8)
                if log:
                    log.warning(
                        "[INTENT GATEWAY] Intent %s limit_price %r missing or out of [0.5x, 2.0x] bounds vs live $%.6g; "
                        "using passive fallback $%.6g for %s",
                        intent_id, limit_px, live_px, price, symbol,
                    )
                append_intent_history(intent, {
                    "ts": now_ts,
                    "action": "FALLBACK_PASSIVE_LIMIT_PRICE",
                    "requested_limit_price": limit_px,
                    "fallback_limit_price": price,
                    "live_price": live_px,
                })
            elif can_cross:
                # Fee-eligible venue: urgent limit_price=null uses bounded crossing LIMIT.
                cross_mult = 1.0008 if dec_norm == "BUY" else 0.9992
                price = round(live_px * cross_mult, 8)
                allow_crossing = True
        else:
            is_crossing_req = (dec_norm == "BUY" and limit_px > live_px) or (dec_norm == "SELL" and limit_px < live_px)
            if not is_crossing_req:
                price = limit_px
                # Near-spot AI limits (<= 0.15% from live) intend prompt execution rather than deep passive resting:
                # disable post_only on fee-eligible venues so slight BBO tick drift does not trigger step-back loops.
                if can_cross and (abs(limit_px - live_px) / live_px) <= 0.0015 + 1e-12:
                    allow_crossing = True
            elif can_cross:
                # Honor explicit crossing LIMIT within a tight 0.25% slippage cap when taker premium <= policy ceiling.
                cap_px = round(live_px * (1.0025 if dec_norm == "BUY" else 0.9975), 8)
                price = min(limit_px, cap_px) if dec_norm == "BUY" else max(limit_px, cap_px)
                allow_crossing = True
    elif can_cross:
        cross_mult = 1.0008 if dec_norm == "BUY" else 0.9992
        price = round(live_px * cross_mult, 8)
        allow_crossing = True
    intent["order_type"] = "LIMIT"
    intent["limit_price"] = price
    if eff_venue and MarketDataProvider.uses_day_order_validity(eff_venue):
        intent.pop("order_ttl_sec", None)
    else:
        intent["order_ttl_sec"] = resolve_ai_limit_order_ttl_sec(
            intent,
            limit_price=price,
            live_price=live_px,
            base_ttl_sec=base_limit_ttl_sec,
        )
    if allow_crossing:
        intent["post_only"] = False
    else:
        intent.pop("post_only", None)
    return True, price, True


def preflight_intent_and_resolve_price(
    intent: dict[str, Any],
    *,
    min_confidence: float,
    min_notional_usd: float,
    max_notional_usd: float,
    resolve_instrument_fn: Callable[..., Any],
    get_live_price_fn: Callable[[Any], Any],
    instruments_map: Optional[dict[str, Any]],
    now_ts: float,
    market_min_confidence: float = DEFAULT_MARKET_MIN_CONFIDENCE,
    fee_spec_resolver: Optional[Callable[[str, str], Optional[Mapping[str, Any]]]] = None,
    log: Optional[Any] = None,
) -> tuple[bool, str, str, str, str, float, Any, float, float, bool]:
    """Validate intent fields, confidence, instrument, and live/limit price before order execution."""
    if not isinstance(intent, dict):
        return False, "", "", "", "", 0.0, None, 0.0, 0.0, False
    intent_id, decision, symbol, venue = normalize_intent_fields(intent, now_ts)
    if decision not in ("BUY", "SELL"):
        _record_intent_state(intent, "REJECTED_INVALID_DECISION", now_ts, decision=decision)
        return False, intent_id, decision, symbol, venue, 0.0, None, 0.0, 0.0, False

    min_conf = clean_scale(min_confidence, 1.0, allow_percent=True)
    confidence = clean_scale(intent.get("confidence"), 0.0, allow_percent=True)
    intent["confidence"] = confidence
    if confidence < min_conf:
        if log:
            log.info(
                "[INTENT GATEWAY] Intent %s rejected: confidence %.2f < %.2f",
                intent_id, confidence, min_conf,
            )
        _record_intent_state(
            intent,
            "REJECTED_LOW_CONFIDENCE",
            now_ts,
            confidence=confidence,
            min_confidence=min_conf,
        )
        return False, intent_id, decision, symbol, venue, confidence, None, 0.0, 0.0, False

    inst = resolve_instrument_fn(symbol, venue=venue, instruments_map=instruments_map)
    if not inst or is_non_fiat_btc_quote_instrument(inst):
        if log:
            log.warning(
                "[INTENT GATEWAY] Intent %s rejected: unknown or non-fiat instrument %s on %s",
                intent_id, symbol, venue,
            )
        _record_intent_state(intent, "REJECTED_UNKNOWN_INSTRUMENT", now_ts, symbol=symbol, venue=venue)
        return False, intent_id, decision, symbol, venue, confidence, None, 0.0, 0.0, False

    effective_usd = _resolve_clamped_intent_notional(intent, min_notional_usd, max_notional_usd)
    if effective_usd is None:
        if log:
            log.warning("[INTENT GATEWAY] Intent %s rejected: missing or non-positive notional USD", intent_id)
        _record_intent_state(intent, "REJECTED_INVALID_NOTIONAL", now_ts)
        return False, intent_id, decision, symbol, venue, confidence, inst, 0.0, 0.0, False

    live_price = safe_pos_float(get_live_price_fn(inst), default=None)
    if live_price is None:
        if log:
            log.warning("[INTENT GATEWAY] Intent %s rejected: invalid price for %s", intent_id, symbol)
        _record_intent_state(intent, "REJECTED_PRICE_UNAVAILABLE", now_ts, symbol=symbol)
        return False, intent_id, decision, symbol, venue, confidence, inst, effective_usd, 0.0, False

    intent["reference_price"] = round(live_price, 8)
    fee_spec = fee_spec_resolver(venue, symbol) if callable(fee_spec_resolver) else None
    px_ok, price, is_limit = resolve_intent_execution_price(
        intent,
        intent_id=intent_id,
        decision=decision,
        symbol=symbol,
        live_price=live_price,
        now_ts=now_ts,
        venue=venue,
        confidence=confidence,
        market_min_confidence=market_min_confidence,
        fee_spec=fee_spec,
        log=log,
    )
    if not px_ok:
        return False, intent_id, decision, symbol, venue, confidence, inst, effective_usd, price, is_limit

    intent["requested_price"] = round(price, 8)
    if any(k in intent for k in ("invalidation_px", "invalidation_price", "stop_loss_px", "target_px", "take_profit_px", "tp_px")):
        inv_px, tgt_px = extract_intent_trade_plan_levels(intent, side=decision, ref_price=price)
        if inv_px is not None:
            intent["invalidation_px"] = inv_px
        else:
            intent.pop("invalidation_px", None)
        if tgt_px is not None:
            intent["target_px"] = tgt_px
        else:
            intent.pop("target_px", None)
    return True, intent_id, decision, symbol, venue, confidence, inst, effective_usd, price, is_limit


def reconcile_open_intent_by_client_id(
    inst: Any,
    intent: dict[str, Any],
    now_ts: float,
    *,
    log: Optional[Any] = None,
) -> bool:
    """Adopt an existing venue open or already-filled order matching this intent's client_order_id before resubmitting on recovery."""
    expected_cids = intent_venue_client_order_ids(intent)
    if not expected_cids:
        return False

    def _adopt(payload: dict[str, Any], matched_cid: str) -> bool:
        oid_str = extract_order_id(payload, default="")
        intent["execution_payload"] = payload
        extra = {"order_id": oid_str} if oid_str else {}
        _record_intent_state(
            intent,
            "EXECUTED",
            now_ts,
            action="RECONCILED_CLIENT_ORDER_ID",
            payload=payload,
            **extra,
        )
        if log:
            log.info(
                "[INTENT GATEWAY] Reconciled resumed intent on %s via client_order_id %s (order_id=%s).",
                getattr(inst, "symbol", ""), matched_cid, oid_str or "N/A",
            )
        return True

    open_lookup_failed = False
    open_fn = getattr(inst, "open_orders", None)
    if callable(open_fn) and not _is_unconfigured_mock_callable(open_fn):
        try:
            raw_open = open_fn()
        except Exception as exc:
            raw_open = None
            open_lookup_failed = True
            if log:
                log.warning(
                    "[INTENT GATEWAY] open_orders() failed while reconciling resumed intent on %s: %s",
                    getattr(inst, "symbol", ""), exc,
                )
        if isinstance(raw_open, list):
            for oo in raw_open:
                if order_matches_intent_client_id(oo, intent, expected_cids=expected_cids):
                    cid = (extract_client_order_id(oo, default="") or "").strip().lower()
                    return _adopt(oo, cid)

    base_cid = ai_intent_client_order_id(_extract_intent_id(intent))
    if not base_cid:
        if open_lookup_failed:
            append_intent_history(intent, {
                "ts": now_ts,
                "action": "RECONCILE_DEFERRED_LOOKUP_ERROR",
                "reason": "open_orders_lookup_failed",
            })
            return True
        return False

    has_cid_lookup = any(
        callable(fn) and not _is_unconfigured_mock_callable(fn)
        for fn in (
            getattr(inst, "order_by_client_id", None),
            getattr(getattr(inst, "_provider", None), "order_by_client_id", None),
        )
    )
    try:
        found = _call_inst_or_provider_order_lookup(
            inst, "order_by_client_id", base_cid, raise_on_error=True
        )
    except Exception as exc:
        if log:
            log.warning(
                "[INTENT GATEWAY] Deferring resumed intent on %s; order_by_client_id(%s) failed: %s",
                getattr(inst, "symbol", ""), base_cid, exc,
            )
        append_intent_history(intent, {
            "ts": now_ts,
            "action": "RECONCILE_DEFERRED_LOOKUP_ERROR",
            "reason": f"order_by_client_id_failed:{exc}",
        })
        return True
    if not isinstance(found, dict):
        if open_lookup_failed and not has_cid_lookup:
            append_intent_history(intent, {
                "ts": now_ts,
                "action": "RECONCILE_DEFERRED_LOOKUP_ERROR",
                "reason": "open_orders_lookup_failed",
            })
            return True
        return False
    oid_str = extract_order_id(found, default="")
    if not oid_str:
        return False
    st_lc = (clean_scalar_str(found.get("status")) or "").lower()
    filled_q = extract_executed_qty(found) or (safe_pos_float(found.get("filled_qty"), default=0.0) or 0.0)
    if is_active_or_filled_status(st_lc, filled_q):
        matched_cid = (clean_scalar_str(extract_client_order_id(found, default="")) or base_cid).lower()
        return _adopt(found, matched_cid)
    if st_lc in {"canceled", "cancelled", "expired"}:
        try:
            st_check = _call_inst_or_provider_order_lookup(
                inst, "order_status", oid_str, raise_on_error=True
            )
        except OrderNotFound:
            st_check = None
        except Exception as exc:
            if log:
                log.warning(
                    "[INTENT GATEWAY] Deferring resumed intent on %s; order_status(%s) failed for canceled order: %s",
                    getattr(inst, "symbol", ""), oid_str, exc,
                )
            append_intent_history(intent, {
                "ts": now_ts,
                "action": "RECONCILE_DEFERRED_LOOKUP_ERROR",
                "reason": f"order_status_failed:{exc}",
            })
            return True
        if st_check is not None:
            chk_st = (
                clean_scalar_str(
                    st_check.get("status") if isinstance(st_check, dict) else getattr(st_check, "status", None)
                )
                or ""
            ).lower()
            if not chk_st:
                append_intent_history(intent, {
                    "ts": now_ts,
                    "action": "RECONCILE_DEFERRED_LOOKUP_ERROR",
                    "reason": "order_status_empty",
                })
                return True
            chk_fq = (
                (extract_executed_qty(st_check) or safe_pos_float(st_check.get("filled_qty"), default=0.0) or 0.0)
                if isinstance(st_check, dict)
                else getattr(st_check, "filled_qty", 0.0)
            )
            if is_active_or_filled_status(chk_st, chk_fq):
                matched_cid = (clean_scalar_str(extract_client_order_id(found, default="")) or base_cid).lower()
                return _adopt(found, matched_cid)
    return False


__all__ = [
    "AI_MARKET_MAX_SLIPPAGE_RATIO",
    "cancel_existing_ai_open_orders",
    "execute_enforce_intent_order",
    "find_duplicate_ai_open_limit_order",
    "preflight_intent_and_resolve_price",
    "reconcile_open_intent_by_client_id",
    "record_shadow_intent_observation",
    "resolve_ai_deep_passive_ttl_cap_sec",
    "resolve_ai_default_order_ttl_sec",
    "resolve_ai_limit_order_ttl_sec",
    "resolve_intent_execution_price",
    "resolve_intent_topic_tag",
]
