# instrument.py
"""Explicit instrument descriptor: provider, symbol, assets, and parameters.

Consumers operate on ``Instrument`` instances instead of inferring a venue from a
symbol. The provider name is resolved through ``MarketApi.provider_by_name`` so the
same asset can be represented independently on multiple venues.

``free()`` queries the instrument provider with the base asset (or the full symbol
when no base is configured). ``place()`` either delegates to an internally guarded
provider or runs the shared policy pipeline before provider mechanics.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
import inspect
import os
import sys
import threading
import time
from typing import Optional, List, Callable, Any

from cachepaths import normalize_venue_name
from cacheprice import resolve_cached_symbol_price
import cachetrend as ct
from guard_hierarchy import (
    GUARD_REGISTRY,
    revoke_guard_bypass,
)
from instrument_registry import (
    InstrumentSpec,
    discover_tradable_specs,
    load_registry,
    resolve_instrument_spec,
    select_instruments,
)
import pricewindow as pw
from providers.base import MarketDataProvider
from providers import order_id_context
from providers.order_ohlc_utils import extract_executed_qty, resolve_market_flag
from botcore import (
    _parse_bool_flag,
    check_cooldown_gate,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_id,
    is_us_rth_open,
    normalize_side,
    obj_attr,
    obj_attr_first,
    opposite_side,
    resolve_patched_attr,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from providers.market_api import api as _default_api
from providers.execution_audit import ExecutionAudit
from providers.nav_history_store import load_live_nav_point
from providers.order_ledger import OrderEventType, get_default_ledger_writer
from providers.order_status_ssot import (
    STALE_ACCOUNT_CACHE_REASONS,
    is_non_fill_order_status,
    parse_venue_status_reason,
    zero_fill_terminal_non_fill_status,
)
from providers.quantity import (
    check_order_filter_refusal,
    extract_regime_buy_scale,
    parse_scale_factor,
    resolve_assets,
    round_provider_qty,
)
from providers.strategy_executor import SubmissionRefused
from order_executor.policy import (
    NON_RETRYABLE_PRE_SUBMIT_REASONS,
    is_retryable_post_only_venue_refusal,
    is_terminal_filter_refusal,
    resolve_execution_policy,
    resolve_outbox_failure_action,
)
import order_guard
import order_lifecycle
import order_retry


_EXECUTION_AUDIT = ExecutionAudit()


def _zero_fill_terminal_non_fill_status(payload) -> str:
    """Return uppercase terminal non-fill venue status when payload proves 0-fill rejection/cancel/expiry."""
    if not isinstance(payload, dict):
        return ""
    return zero_fill_terminal_non_fill_status(payload, executed_qty=extract_executed_qty(payload))


def _accepted_order_payload(payload):
    """Return whether a provider payload proves venue acceptance, never fill."""
    if not isinstance(payload, dict):
        return False
    if _zero_fill_terminal_non_fill_status(payload):
        return False
    return extract_order_id(payload) is not None


def _eval_callable_bool_gate(fn: Any, *, missing_default: bool) -> bool:
    if not callable(fn):
        return missing_default
    raw_val = fn()
    parsed = _parse_bool_flag(raw_val, None)
    if parsed is not None:
        return bool(parsed)
    if raw_val is None or isinstance(
        raw_val, (str, bytes, int, float, dict, list, tuple, set, frozenset)
    ):
        return False
    return bool(raw_val)


def _is_aborted(cb: Any) -> bool:
    return _eval_callable_bool_gate(cb, missing_default=False)


@dataclass(slots=True)
class _PlaceContext:
    """Mutable pipeline state carrier for a single ``Instrument.place()`` execution."""

    side_u: str
    price: Any
    qty: Any
    orig_price: Any
    orig_qty: Any
    kwargs: dict
    caller_owns_retry: bool = False
    outcome_context: Optional[dict] = None
    cache_permit: Any = None
    caller_supplied_cache_permit: bool = False
    retry_requested_price_raw: Any = None
    retry_price_tolerance_raw: Any = None
    retry_constraint_supplied: bool = False
    profit_reference_mode: Any = None
    caller_module: Any = None
    allow_math_reference_sell: bool = False
    order_kind: Any = None
    wait_for_trend: bool = True
    abort_if: Any = None
    early_abort_if: Any = None
    v_norm: str = ""
    medium_trend_action_cfg: Any = None
    medium_trend_scale_cfg: Any = None
    bypassed_guards: set = field(default_factory=set)
    bypass_all: bool = False
    bypass_profit_guard: bool = False
    bypass_math_ref: bool = False
    bypass_quantity_policy: bool = False
    requires_permit: bool = False
    defers_smart_cancel: bool = False
    supports_biz_min: bool = False
    supports_post_only: bool = False
    execution_enabled: Any = None
    safeback_override: Any = None
    smart: bool = True
    regime_context: Any = None
    caller_applied_scale: float = 1.0
    applied_scale: float = 1.0
    is_monitor_replace: bool = False
    profit_margin: Any = None
    retry_kwargs: dict = field(default_factory=dict)
    is_market: bool = False
    enforce_business_minimum: bool = True
    guarded_order_state: Any = None
    preflight_order: Any = None
    retry_requested_price: Any = None
    retry_price_tolerance: Any = None
    quantity_price: Any = None
    base_asset: Optional[str] = None
    quote_asset: Optional[str] = None
    known_balance: Optional[float] = None
    profit_window_ref: Any = None
    prequeued_claim: Any = None
    prequeued_record_id: Any = None
    prequeued_client_order_id: Any = None
    prequeued_intent_id: Any = None
    enqueued_intent_id: Optional[str] = None
    permit_requested_price: Any = None
    native_replace_oid: Optional[str] = None
    native_replace_locked_balance: float = 0.0
    submit_attempted: bool = False
    retry_enqueued: bool = False
    # What a refusal waits for: the price the profit reference passes at, and the state the symbol cap reads.
    profit_pass_px: Optional[float] = None
    retry_unlock: Optional[dict] = None
    order: Any = None
    reason: Optional[str] = None
    venue_rejected_order_id: Any = None
    venue_rejected_status: Optional[str] = None


def _is_instrument_spec(item: Any) -> bool:
    return isinstance(item, InstrumentSpec) or type(item).__name__ == "InstrumentSpec"


class Instrument:
    """Provider-bound symbol with namespaced consumer parameters.

    ``params`` is a flat mapping such as ``{"mt.gain": "9.2"}``; use ``param``
    for optional casting and defaults.
    """

    _ledger_guard_block_dedup_lock = threading.Lock()
    _ledger_guard_block_dedup: dict = {}

    def __init__(self, name: str, symbol: str, provider: str,
                 base: Optional[str] = None, quote: Optional[str] = None,
                 enabled: bool = True, isolation: str = "own_ledger",
                 market_hours: str = "24x7",
                 params: Optional[dict] = None, api=None,
                 spec: Optional[InstrumentSpec] = None):
        self.name = name
        self.symbol = symbol
        self.provider_name = provider
        self.base = base
        self.quote = quote
        self.enabled = _parse_bool_flag(enabled, True)
        self.isolation = isolation          # 'dedicated' | 'own_ledger' (see design)
        self.market_hours = market_hours    # '24x7' | 'rth' | ...
        self.params = dict(params) if isinstance(params, Mapping) else {}
        self.spec = (
            spec
            if _is_instrument_spec(spec)
            else InstrumentSpec(
                name=self.name,
                provider=normalize_venue_name(provider) or str(provider or "").casefold(),
                symbol=self.symbol,
                base=self.base or "",
                quote=self.quote or "",
                enabled=self.enabled,
                isolation=self.isolation,
                market_hours=self.market_hours,
                params=dict(self.params),
            )
        )
        self._api = api or _default_api
        self._provider = self._api.provider_by_name(provider)
        if self._provider is None:
            raise ValueError(
                f"Instrument {name!r} ({symbol}): unknown provider {provider!r}. "
                "Is it registered in market_api?")
        self._provider.validate_symbol(self.symbol)

    @classmethod
    def from_spec(cls, spec: InstrumentSpec, *, api=None) -> "Instrument":
        """Bind an immutable ``InstrumentSpec`` to a provider adapter via ``MarketApi``."""
        return cls(
            name=spec.name,
            symbol=spec.symbol,
            provider=spec.provider,
            base=spec.base,
            quote=spec.quote,
            enabled=spec.enabled,
            isolation=spec.isolation,
            market_hours=spec.market_hours,
            params=spec.params,
            api=api,
            spec=spec,
        )

    def _call_profit_guard_window_ref(
        self, symbol: str, side: str, safeback_sec, regime_context=None,
        reference_mode=None, module=None
    ):
        method = getattr(self._provider, "profit_guard_window_ref", None)
        if not callable(method):
            return None
        call_kw = {}
        try:
            params = inspect.signature(method).parameters.values()
            var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
            accepted = {
                p.name for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            for k, v in (("regime_context", regime_context), ("reference_mode", reference_mode), ("module", module)):
                if (var_kw or k in accepted) and (k == "regime_context" or v is not None):
                    call_kw[k] = v
        except (TypeError, ValueError):
            pass
        return method(symbol, side, safeback_sec, **call_kw)

    @staticmethod
    def _apply_outbox_lineage_prefix(target_kwargs: dict, call_kwargs: dict) -> None:
        """Attach composite bot lineage prefix (<BOT>_OR) for outbox retries unless overridden."""
        if "client_order_id" in call_kwargs:
            target_kwargs["client_order_id"] = call_kwargs["client_order_id"]
        elif "prefix" not in target_kwargs:
            try:
                is_mo_rep = "monitor_order_replace" in str(target_kwargs.get("kind") or "")
                mod_pfx = (
                    None
                    if is_mo_rep
                    else order_id_context.resolve_owner_cid_prefix(
                        target_kwargs.get("module") or target_kwargs.get("owner")
                    )
                )
                pname = mod_pfx or order_id_context.get_process_name()
                if pname and pname in order_id_context.KNOWN_BOT_PROCESS_CODES:
                    target_kwargs["prefix"] = f"{pname}_OR"
            except Exception:
                pass

    def _resolve_regime_context(self):
        try:
            resolve_context = getattr(self._api, "market_regime_context", None)
            if callable(resolve_context):
                return resolve_context(self.symbol, provider_name=self.provider_name)
            return order_guard.symbol_regime_context(self.symbol, provider=self._provider)
        except Exception:
            return None

    @staticmethod
    def _build_profit_guard_kwargs(
        profit_window_ref, regime_context, qty, bypassed_guards,
        profit_reference_mode, caller_module, *, include_qty: bool = True
    ) -> dict:
        pg_kwargs = {"window_ref": profit_window_ref, "regime_context": regime_context}
        if include_qty:
            pg_kwargs["qty"] = qty
        if bypassed_guards:
            pg_kwargs["bypass_guards"] = bypassed_guards
        if profit_reference_mode is not None:
            pg_kwargs["reference_mode"] = profit_reference_mode
        if caller_module is not None:
            pg_kwargs["module"] = caller_module
        return pg_kwargs

    @staticmethod
    def _sync_claimed_qty(prequeued_claim, qty, applied_scale):
        try:
            if order_retry.RETRY_ENABLED:
                synced_claim = order_retry.update_claimed_qty(
                    prequeued_claim, qty, applied_scale=applied_scale)
                if synced_claim is None:
                    raise SubmissionRefused("durable_qty_sync_failed")
                return synced_claim
            return prequeued_claim
        except SubmissionRefused:
            raise
        except Exception as exc:
            raise SubmissionRefused("durable_qty_sync_failed") from exc

    def _apply_late_intelligence_scale(
        self, qty: float, price: float, is_market: bool,
        enforce_business_minimum: bool, regime_context,
        applied_scale: float, side_u: str = "BUY",
        *,
        explicit_scale: Optional[float] = None,
        zero_reason: str = "qty_zero_after_policy",
        log_label: str = "late-scaled by intelligence guard",
    ) -> tuple[float, float, Optional[str]]:
        """Scale down quantity if intelligence or trend guards recommended risk reduction."""
        if isinstance(qty, bool) or side_u not in ("BUY", "SELL"):
            return qty, applied_scale, None
        qty_f = safe_pos_float(qty, default=None)
        ctx_scale = extract_regime_buy_scale(regime_context, side=side_u) if regime_context is not None else None
        exp_scale = safe_pos_float(explicit_scale, default=None)
        valid_scales = [s for s in (ctx_scale, exp_scale) if s is not None and 0.0 < s < 1.0]
        scale_f = min(valid_scales) if valid_scales else None
        app_f = 1.0 if isinstance(applied_scale, bool) else safe_pos_float(applied_scale, default=None)
        if qty_f is None or scale_f is None or app_f is None or not (0.0 < scale_f < app_f):
            return qty, applied_scale, None
        scaled_qty = round_provider_qty(self._provider, self.symbol, max(0.0, qty_f * (scale_f / app_f)))
        if scaled_qty <= 0.0:
            return 0.0, applied_scale, zero_reason
        refusal = check_order_filter_refusal(
            self._provider, self.symbol, side_u, price, scaled_qty,
            market=is_market, enforce_business_minimum=enforce_business_minimum,
        )
        if refusal:
            print(f"[{self.symbol}] {side_u} {log_label} qty {scaled_qty} refused by filter: {refusal}")
            return 0.0, applied_scale, refusal
        print(f"[{self.symbol}] {side_u} {log_label}: {qty} -> {scaled_qty} (scale={scale_f:.2f})")
        return scaled_qty, scale_f, None

    def _run_sell_fail_open_cache_gate(
        self, ctx: _PlaceContext, fn: Callable[[], Any], *, fail_open_attr: str
    ) -> None:
        """Execute a cache-permit gate while failing OPEN on stale-cache refusals for SELL exits."""
        try:
            fn()
        except SubmissionRefused as exc:
            if ctx.side_u == "SELL" and exc.reason in STALE_ACCOUNT_CACHE_REASONS:
                print(f"[{self.symbol}] SELL failing OPEN on {exc.reason} so exit is not trapped")
                setattr(ctx, fail_open_attr, None)
            else:
                raise

    @staticmethod
    def _scale_fields(ctx: _PlaceContext) -> dict[str, Any]:
        """Ledger fields of a guard-scaled order: the applied scale and the guard reason that set it."""
        if not 0.0 < ctx.applied_scale < 1.0:
            return {}
        reason = obj_attr_first(ctx.regime_context, "intelligence_scale_reason", "intelligence_reason")
        return {"scale": ctx.applied_scale, "scale_reason": reason}

    def _record_prequeued_audit(
        self, ctx: _PlaceContext, event: str, *, include_order_meta: bool = True, **extra: Any
    ) -> None:
        """Emit one execution-audit record for a pre-queued outbox intent."""
        fields: dict[str, Any] = {
            "intent_id": ctx.prequeued_intent_id,
            "venue": self.provider_name,
            "symbol": self.symbol,
            "side": ctx.side_u.lower(),
            "qty": ctx.qty,
        }
        if include_order_meta:
            fields.update(
                price=ctx.price,
                market=ctx.is_market,
                kind=ctx.order_kind,
                client_order_id=ctx.prequeued_client_order_id,
            )
        fields.update(extra)
        _EXECUTION_AUDIT.record(event, **fields)

    def _init_and_gate_pre_pipeline(
        self,
        side: str,
        price: Any,
        qty: Any,
        kwargs: dict,
    ) -> tuple[Optional[_PlaceContext], Any]:
        caller_owns_retry = _parse_bool_flag(kwargs.pop("caller_owns_retry", False), False)
        outcome_context = kwargs.pop("_outcome_context", None)
        if outcome_context is not None and not isinstance(outcome_context, dict):
            raise TypeError("_outcome_context must be a dict")
        cache_permit = kwargs.pop("cache_permit", None)
        retry_requested_price_raw = kwargs.pop("_retry_requested_price", None)
        retry_price_tolerance_raw = kwargs.pop("_retry_price_tolerance", None)
        bypass_guards_raw = kwargs.pop("bypass_guards", None)
        caller_profit_margin = kwargs.pop("profit_margin", None)
        profit_reference_mode = kwargs.pop("reference_mode", None)
        caller_module = kwargs.pop("module", None)
        allow_math_reference_sell = _parse_bool_flag(
            kwargs.pop("allow_math_reference_sell", False), False
        )
        replaces_oid_raw = clean_order_id(kwargs.pop("replaces_order_id", None))
        replaces_locked_raw = safe_pos_float(kwargs.pop("replaces_locked_balance", None), default=0.0) or 0.0
        native_replace_oid = (
            replaces_oid_raw
            if (replaces_oid_raw and order_lifecycle.native_replace_enabled(self._provider))
            else None
        )
        order_kind = clean_scalar_str(kwargs.get("kind")) or clean_scalar_str(kwargs.get("motivation"))
        if order_kind is not None:
            kwargs["kind"] = order_kind

        def _refuse_early(r: str, msg: Optional[str] = None):
            if msg:
                print(msg)
            if outcome_context is not None:
                outcome_context.update(accepted=False, reason=r, state="refused")
            return None

        side_u = normalize_side(side)
        if not side_u:
            return None, _refuse_early("invalid_side", f"[{self.symbol}] {side!r} BLOCKED (pre-submit): invalid_side")

        ctx = _PlaceContext(
            side_u=side_u,
            price=price,
            qty=qty,
            orig_price=price,
            orig_qty=qty,
            kwargs=kwargs,
            caller_owns_retry=caller_owns_retry,
            outcome_context=outcome_context,
            cache_permit=cache_permit,
            caller_supplied_cache_permit=cache_permit is not None,
            retry_requested_price_raw=retry_requested_price_raw,
            retry_price_tolerance_raw=retry_price_tolerance_raw,
            retry_constraint_supplied=(
                retry_requested_price_raw is not None or retry_price_tolerance_raw is not None
            ),
            profit_reference_mode=profit_reference_mode,
            caller_module=caller_module,
            allow_math_reference_sell=allow_math_reference_sell,
            order_kind=order_kind,
            native_replace_oid=native_replace_oid,
            native_replace_locked_balance=replaces_locked_raw if native_replace_oid else 0.0,
        )
        ctx.medium_trend_action_cfg = ctx.kwargs.get("medium_trend_action")
        ctx.medium_trend_scale_cfg = ctx.kwargs.get("medium_trend_scale")
        inst_bypass_raw = None
        if hasattr(self, "params") and isinstance(self.params, dict):
            inst_bypass_raw = self.params.get("bypass_guards")
            if ctx.profit_reference_mode is None:
                ctx.profit_reference_mode = self.params.get(
                    f"{ctx.side_u.lower()}_reference_mode",
                    self.params.get("reference_mode"),
                )
            if ctx.caller_module is None:
                ctx.caller_module = self.params.get("module")
            if ctx.medium_trend_action_cfg is None:
                ctx.medium_trend_action_cfg = self.params.get("medium_trend_action")
            if ctx.medium_trend_scale_cfg is None:
                ctx.medium_trend_scale_cfg = self.params.get("medium_trend_scale")
        ctx.caller_module = (
            order_guard.resolve_caller_module(
                None,
                prefix=ctx.kwargs.get("prefix"),
                client_order_id=ctx.kwargs.get("client_order_id"),
            )
            if ctx.caller_module is None
            else order_guard.resolve_caller_module(ctx.caller_module)
        )
        ctx.v_norm = normalize_venue_name(
            getattr(self._provider, "name", "") or self.provider_name
        )
        ctx.bypassed_guards = order_guard.resolve_effective_bypass_guards(
            ctx.v_norm, bypass_guards=bypass_guards_raw, inst_bypass=inst_bypass_raw
        )
        ctx.is_monitor_replace = "monitor_order_replace" in (clean_scalar_str(order_kind) or "")
        ctx.bypass_all = "all" in ctx.bypassed_guards
        ctx.bypass_profit_guard = "profit_guard" in ctx.bypassed_guards or ctx.bypass_all
        ctx.bypass_math_ref = (
            GUARD_REGISTRY["G_PROF"].is_bypassed(ctx.bypassed_guards)
            or ctx.bypass_profit_guard
        )
        ctx.bypass_quantity_policy = (
            GUARD_REGISTRY["G_QLIMIT1"].is_bypassed(ctx.bypassed_guards)
            or ctx.bypass_profit_guard
        )

        if (
            ctx.bypass_math_ref
            and not ctx.bypass_profit_guard
            and ctx.side_u != "BUY"
            and not ctx.allow_math_reference_sell
        ):
            print(f"[GUARD] {ctx.side_u} {self.symbol}: bypass math_profit/math_reference ignored; is allowed only for BUY")
            revoke_guard_bypass(ctx.bypassed_guards, "G_PROF")
            ctx.bypass_math_ref = False
        if (
            ctx.bypass_quantity_policy
            and not ctx.bypass_profit_guard
            and ctx.side_u != "SELL"
            and ctx.caller_module not in order_id_context.QUANTITY_POLICY_EXEMPT_BUY_BOTS
            and not ctx.is_monitor_replace
        ):
            ctx.bypass_quantity_policy = False
            revoke_guard_bypass(ctx.bypassed_guards, "G_QLIMIT1")
            print(f"[GUARD] {ctx.side_u} {self.symbol}: bypass_quantity_policy ignored; is allowed only for SELL")

        ctx.wait_for_trend = _parse_bool_flag(kwargs.pop("wait_for_trend", True), True)
        ctx.abort_if = kwargs.pop("abort_if", None)
        ctx.early_abort_if = getattr(ctx.abort_if, "is_aborted", None)
        ctx.requires_permit = self._provider_bool_cap("requires_cache_permit")
        ctx.defers_smart_cancel = self._provider_bool_cap("defers_smart_cancellation")
        ctx.supports_biz_min = self._provider_bool_cap("supports_business_minimum")
        ctx.supports_post_only = self._provider_bool_cap("supports_post_only")
        if ctx.cache_permit is not None and not ctx.requires_permit:
            return None, _refuse_early(
                "invalid_cache_permit_provider",
                f"[{self.symbol}] {side_u} BLOCKED (pre-submit): invalid_cache_permit_provider",
            )
        ctx.execution_enabled = getattr(self._provider, "execution_enabled", None)
        inst_live = self.param("execution", "live_enabled", None, bool)
        try:
            provider_execution_enabled = (
                bool(_parse_bool_flag(inst_live, False))
                if inst_live is not None
                else self._is_execution_gate_enabled(ctx.execution_enabled)
            )
        except Exception as exc:  # noqa: BLE001 - An unreadable gate must fail closed.
            return None, _refuse_early(
                "execution_gate_unavailable",
                f"[{self.symbol}] {side_u} BLOCKED (pre-submit): execution_gate_unavailable ({exc})",
            )
        if not provider_execution_enabled:
            return None, _refuse_early(
                "execution_disabled",
                f"[{self.symbol}] {side_u} DRY: real provider execution is disabled",
            )
        if inst_live is not None and "live_enabled" not in kwargs:
            kwargs["live_enabled"] = provider_execution_enabled
        supports_validity = self._provider_bool_cap("supports_order_validity", fallback_base=True)
        if supports_validity and "order_validity" not in kwargs:
            if (inst_validity := clean_upper_scalar(self.param("execution", "order_validity"))) is not None:
                kwargs["order_validity"] = inst_validity
        if self._provider_bool_cap("guards_internally"):
            if ctx.retry_constraint_supplied:
                return None, _refuse_early("retry_price_constraint_unsupported")
            return None, self._provider.place_order(self.symbol, side_u, price, qty, **kwargs)

        ctx.safeback_override = kwargs.get("safeback_seconds")
        ctx.smart = _parse_bool_flag(kwargs.pop("smart", True), True)
        ctx.regime_context = kwargs.pop("regime_context", None)
        cas_f = safe_pos_float(kwargs.pop("applied_scale", None), default=None)
        ctx.caller_applied_scale = cas_f if (cas_f is not None and cas_f < 1.0) else 1.0
        ctx.applied_scale = ctx.caller_applied_scale
        if ctx.is_monitor_replace:
            ctx.bypassed_guards.add("gllm1")
        ctx.profit_margin = safe_float(caller_profit_margin, default=None)
        ctx.retry_kwargs = {
            **ctx.kwargs,
            "bypass_guards": sorted(ctx.bypassed_guards),
            "wait_for_trend": ctx.wait_for_trend,
            "smart": ctx.smart,
        }
        if ctx.caller_applied_scale < 1.0:
            ctx.retry_kwargs["applied_scale"] = ctx.caller_applied_scale
        for rk, rv in (
            ("profit_margin", ctx.profit_margin),
            ("reference_mode", ctx.profit_reference_mode),
            ("module", ctx.caller_module),
            ("medium_trend_action", ctx.medium_trend_action_cfg),
            ("medium_trend_scale", ctx.medium_trend_scale_cfg),
        ):
            if rv is not None:
                ctx.retry_kwargs[rk] = rv
        if ctx.allow_math_reference_sell:
            ctx.retry_kwargs["allow_math_reference_sell"] = ctx.allow_math_reference_sell

        ctx.is_market = resolve_market_flag(**ctx.kwargs)
        caller_enforce_biz_min = ctx.kwargs.pop("enforce_business_minimum", None)
        if caller_enforce_biz_min is not None:
            ctx.enforce_business_minimum = _parse_bool_flag(caller_enforce_biz_min, True)
            ctx.retry_kwargs["enforce_business_minimum"] = ctx.enforce_business_minimum
        else:
            ctx.enforce_business_minimum = not (
                (ctx.bypass_profit_guard and ctx.side_u == "SELL" and ctx.is_market)
                or (ctx.caller_module == "assetguardian" and ctx.side_u == "SELL")
            )
        return ctx, None

    def _finalize_place_outcome(
        self, ctx: _PlaceContext, *, caller: Optional[str]
    ) -> None:
        submission_state = (
            "accepted"
            if ctx.order is not None
            else "unknown"
            if ctx.submit_attempted
            else "refused"
        )
        effective_post_only = (
            _parse_bool_flag(ctx.kwargs.get("post_only"), False)
            if "post_only" in ctx.kwargs
            else (ctx.supports_post_only and not ctx.is_market)
        )
        if ctx.outcome_context is not None:
            ctx.outcome_context.update(
                accepted=ctx.order is not None,
                reason=None if ctx.order is not None else ctx.reason,
                state=submission_state,
            )
            if ctx.order is not None or ctx.submit_attempted:
                ctx.outcome_context["submitted_qty"] = ctx.qty
                ctx.outcome_context["submitted_price"] = ctx.price
            if ctx.venue_rejected_order_id is not None:
                ctx.outcome_context["order_id"] = ctx.venue_rejected_order_id
            if ctx.venue_rejected_status:
                ctx.outcome_context["venue_status"] = ctx.venue_rejected_status
                ctx.outcome_context["post_only"] = effective_post_only
            cid = clean_order_id(ctx.prequeued_client_order_id) or clean_order_id(ctx.kwargs.get("client_order_id"))
            if cid:
                ctx.outcome_context["client_order_id"] = cid
            iid = clean_order_id(ctx.prequeued_intent_id) or clean_order_id(ctx.kwargs.get("intent_id"))
            if iid:
                ctx.outcome_context["intent_id"] = iid
            if ctx.order is None and ctx.profit_pass_px is not None:
                ctx.outcome_context["pass_price"] = ctx.profit_pass_px
            if ctx.order is None and ctx.retry_unlock is not None:
                ctx.outcome_context["retry_unlock"] = ctx.retry_unlock
        terminal_filter_refusal = bool(
            ctx.reason
            and not ctx.submit_attempted
            and is_terminal_filter_refusal(ctx.reason)
        )
        order_lifecycle.log_order_outcome(
            self.symbol,
            ctx.side_u,
            ctx.price,
            ctx.qty,
            submission_state,
            None if ctx.order else ctx.reason,
            ctx.order_kind,
            caller=caller,
            regime_context=ctx.regime_context,
        )
        allow_terminal_resubmit = resolve_execution_policy(
            ctx.caller_module or "default", kind=ctx.order_kind
        ).allow_terminal_resubmit
        is_venue_status_refusal = parse_venue_status_reason(ctx.reason) is not None
        venue_retryable_post_only = is_retryable_post_only_venue_refusal(
            ctx.reason,
            post_only=effective_post_only,
            is_market=ctx.is_market,
            allow_resubmit=allow_terminal_resubmit,
        )
        terminal_venue_status_refusal = is_venue_status_refusal and not venue_retryable_post_only
        if ctx.order is not None and not ctx.caller_owns_retry:
            try:
                if ctx.prequeued_claim is not None:
                    tracked = order_lifecycle.complete_accepted_claim(
                        order_retry,
                        ctx.prequeued_claim,
                        order=ctx.order,
                        provider_name=self.provider_name,
                        symbol=self.symbol,
                        side=ctx.side_u,
                    )
                    if not tracked:
                        print(
                            f"[{self.symbol}] {ctx.side_u} accepted, but the tracking "
                            "could not be updated; the intent stays pending"
                        )
                    elif ctx.prequeued_intent_id:
                        self._record_prequeued_audit(
                            ctx, "submit_accepted", order_id=extract_order_id(ctx.order)
                        )
            except Exception as _e:  # noqa: BLE001
                print(f"[{self.symbol}] {ctx.side_u} tracking accepted failed: {_e}")
        elif (
            ctx.order is None
            and not ctx.caller_owns_retry
            and (
                ctx.prequeued_record_id is not None
                or (
                    ctx.reason not in (NON_RETRYABLE_PRE_SUBMIT_REASONS | {"account_cache_not_fresh"})
                    and not terminal_filter_refusal
                    and not terminal_venue_status_refusal
                )
            )
        ):
            try:
                if ctx.prequeued_intent_id:
                    audit_extra: dict[str, Any] = {}
                    if ctx.venue_rejected_order_id is not None:
                        audit_extra["order_id"] = ctx.venue_rejected_order_id
                    if ctx.venue_rejected_status:
                        audit_extra["venue_status"] = ctx.venue_rejected_status
                    self._record_prequeued_audit(
                        ctx,
                        "submit_unknown" if ctx.submit_attempted else "submit_refused",
                        failure_reason=ctx.reason,
                        **audit_extra,
                    )
                if order_retry.RETRY_ENABLED:
                    if ctx.prequeued_claim is not None:
                        claim_sub_state = "unknown" if ctx.submit_attempted else "refused"
                        claim_outcome, rotate_cid = resolve_outbox_failure_action(
                            ctx.reason,
                            submission_state=claim_sub_state,
                            is_market=ctx.is_market,
                            post_only=effective_post_only,
                            allow_post_only_retry=allow_terminal_resubmit,
                            drop_permanent_disposition=False,
                            extra_terminal_reasons=NON_RETRYABLE_PRE_SUBMIT_REASONS,
                        )
                        order_retry.complete_claim(
                            ctx.prequeued_claim,
                            claim_outcome,
                            failure_reason=ctx.reason,
                            submission_state=claim_sub_state,
                            rotate_client_order_id=rotate_cid,
                        )
                        if claim_outcome != "success":
                            ctx.retry_enqueued = True
                    else:
                        q_orig = safe_pos_float(ctx.orig_qty, default=None)
                        if q_orig is None:
                            queue_qty = ctx.qty
                            app_sc = safe_pos_float(ctx.applied_scale, default=1.0) or 1.0
                            if 0.0 < app_sc < 1.0:
                                ctx.retry_kwargs["applied_scale"] = app_sc
                        else:
                            queue_qty = q_orig
                        if safe_pos_float(queue_qty, default=None) is not None:
                            try:
                                ref_price = self._provider.get_current_price(self.symbol)
                            except Exception:  # noqa: BLE001
                                ref_price = None
                            self._apply_outbox_lineage_prefix(ctx.retry_kwargs, ctx.kwargs)
                            eff_req_price = (
                                ctx.orig_price
                                if ctx.orig_price is not None
                                else (ctx.quantity_price if ctx.quantity_price is not None else ref_price)
                            )
                            enqueued_res = order_retry.enqueue(
                                self.symbol,
                                ctx.side_u,
                                queue_qty,
                                ctx.retry_kwargs,
                                requested_price=eff_req_price,
                                ref_price=ref_price,
                                failure_reason=ctx.reason,
                                provider_name=self.provider_name,
                                intent_id=ctx.kwargs.get("intent_id"),
                                kind=ctx.order_kind,
                                ttl_sec=ctx.kwargs.get("ttl_sec"),
                                submission_state="unknown" if ctx.submit_attempted else "refused",
                                unlock=ctx.retry_unlock,
                            )
                            if enqueued_res:
                                ctx.retry_enqueued = True
                                if isinstance(enqueued_res, dict):
                                    ctx.enqueued_intent_id = clean_order_id(
                                        enqueued_res.get("intent_id")
                                    ) or (
                                        f"outbox-{rec_id}"
                                        if (rec_id := clean_order_id(enqueued_res.get("id")))
                                        else None
                                    )
                                elif not isinstance(enqueued_res, bool) and (
                                    rec_id := clean_order_id(enqueued_res)
                                ):
                                    ctx.enqueued_intent_id = f"outbox-{rec_id}"
            except Exception as _e:  # noqa: BLE001
                print(f"[{self.symbol}] {ctx.side_u} enqueue retry failed (ignored): {_e}")

        # Record tracked pre-submit guard blocks (deduped) and non-outbox acceptances into the Order Ledger SSoT.
        ledger_iid = clean_order_id(ctx.kwargs.get("intent_id")) or clean_order_id(
            getattr(ctx, "enqueued_intent_id", None)
        )
        ledger_cid = clean_order_id(ctx.prequeued_client_order_id) or clean_order_id(ctx.kwargs.get("client_order_id"))

        def _record_ledger(ev_type: OrderEventType, *, src: str, fallback_orig: bool = False, **extra: Any) -> None:
            get_default_ledger_writer().record_event(
                ev_type,
                venue=self.provider_name,
                symbol=self.symbol,
                owner=ctx.caller_module or caller,
                side=ctx.side_u,
                market=ctx.is_market,
                qty=(ctx.qty if safe_pos_float(ctx.qty, default=None) is not None else ctx.orig_qty) if fallback_orig else ctx.qty,
                px=(ctx.price if safe_pos_float(ctx.price, default=None) is not None else ctx.orig_price) if fallback_orig else ctx.price,
                iid=ledger_iid,
                cid=ledger_cid,
                kind=ctx.order_kind,
                src=src,
                **extra,
            )

        if ctx.order is None and not ctx.submit_attempted and not ctx.prequeued_intent_id:
            if is_venue_status_refusal and (ledger_iid or ledger_cid or ctx.venue_rejected_order_id):
                _record_ledger(
                    OrderEventType.SUBMIT_REFUSED,
                    src="instrument_place",
                    fallback_orig=True,
                    vid=ctx.venue_rejected_order_id,
                    vst=ctx.venue_rejected_status,
                    reason=ctx.reason,
                )
            elif ctx.retry_enqueued or ledger_iid or ledger_cid:
                dedup_key = (str(self.provider_name), str(self.symbol), ledger_iid or ledger_cid or "", str(ctx.reason or ""))
                with Instrument._ledger_guard_block_dedup_lock:
                    if Instrument._ledger_guard_block_dedup is None:
                        Instrument._ledger_guard_block_dedup = {}
                    should_record = check_cooldown_gate(
                        Instrument._ledger_guard_block_dedup, dedup_key, time.monotonic(), 300.0, 512
                    )
                if should_record:
                    _record_ledger(
                        OrderEventType.GUARD_BLOCKED,
                        src="instrument_guard",
                        fallback_orig=True,
                        reason=ctx.reason,
                        deferred=ctx.retry_enqueued,
                    )
        elif ctx.order is not None and not ctx.prequeued_intent_id and not (ctx.caller_owns_retry and ledger_iid):
            ord_fq = safe_pos_float(extract_executed_qty(ctx.order), default=None) if isinstance(ctx.order, dict) else None
            ord_avg_px = None
            if ord_fq is not None and isinstance(ctx.order, dict):
                cumm_q = safe_pos_float(ctx.order.get("cummulativeQuoteQty") or ctx.order.get("cost"), default=None)
                ord_avg_px = (cumm_q / ord_fq) if cumm_q is not None else safe_pos_float(
                    ctx.order.get("avgPrice") or ctx.order.get("price"), default=None
                )
            _record_ledger(
                OrderEventType.ACKED,
                src="instrument_place",
                vid=extract_order_id(ctx.order),
                vst=ctx.order.get("status") if isinstance(ctx.order, dict) else None,
                **({"fq": ord_fq} if ord_fq is not None else {}),
                **({"avg_px": ord_avg_px} if ord_avg_px is not None else {}),
                **self._scale_fields(ctx),
            )

    # -- Provider identity and access. -----------------------------------------
    @property
    def provider(self):
        return self._provider

    @property
    def provider_label(self) -> str:
        return self._provider.name

    # -- Market data delegated to the provider for this instrument symbol. -----
    def price(self) -> Optional[float]:
        return self._provider.get_current_price(self.symbol)

    def history(self, lookback_h: float) -> Optional[List]:
        return self._provider.get_price_history(self.symbol, lookback_h)

    # -- Account: free asset balance; orders and trades by symbol. -------------
    def free(self) -> Optional[float]:
        return self._provider.free_balance(self.base or self.symbol)

    def orders(self, side: Optional[str], since_s: float) -> List[dict]:
        return self._provider.get_orders(self.symbol, side, since_s)

    def trades(self, since_s: float) -> List[dict]:
        return self._provider.get_trades(self.symbol, since_s)

    def open_orders(self) -> List[dict]:
        return self._provider.open_orders(self.symbol)

    def cancel_order(self, order_id: str) -> Any:
        if not callable(getattr(self._provider, "cancel_order", None)):
            return False
        clean_oid = clean_order_id(order_id)
        if not clean_oid:
            return None
        # Route through the market API SSOT so every cancel is ledgered (CANCEL_REQ -> ACK / FAILED).
        return self._api.cancel_order(self.symbol, clean_oid, provider_name=self.provider_name)

    # -- Order placement: dry or real after provider gates. --------------------
    def _acquire_fresh_cache_permit(self, ctx: Any) -> Any:
        if not callable(ctx.preflight_order):
            raise SubmissionRefused("account_cache_not_fresh")
        permit = ctx.preflight_order(
            self.symbol,
            ctx.side_u,
            ctx.qty,
            ctx.price,
            market=ctx.is_market,
            kind=ctx.order_kind,
        )
        if permit is None:
            raise SubmissionRefused("account_cache_not_fresh")
        return permit

    def _provider_bool_cap(self, attr: str, *, fallback_base: bool = False) -> bool:
        default_fn = (lambda: getattr(MarketDataProvider, attr)(self._provider)) if fallback_base else None
        return _eval_callable_bool_gate(getattr(self._provider, attr, default_fn), missing_default=False)

    @staticmethod
    def _is_execution_gate_enabled(exec_fn: Any) -> bool:
        return _eval_callable_bool_gate(exec_fn, missing_default=True)

    @classmethod
    def _check_abort_and_execution_gate(cls, ctx: Any) -> bool:
        if _is_aborted(ctx.abort_if):
            ctx.reason = "aborted_by_caller"
            return False
        if not cls._is_execution_gate_enabled(ctx.execution_enabled):
            raise SubmissionRefused("execution_disabled")
        return True

    def _prepare_permit_and_smart_price(self, ctx: _PlaceContext) -> None:
        if ctx.retry_constraint_supplied:
            ctx.retry_requested_price = safe_pos_float(ctx.retry_requested_price_raw, default=None)
            ctx.retry_price_tolerance = safe_nonneg_float(
                ctx.retry_price_tolerance_raw, default=None
            )
            if (
                ctx.retry_requested_price is None
                or ctx.retry_price_tolerance is None
                or ctx.retry_price_tolerance >= 1.0
            ):
                raise SubmissionRefused("invalid_retry_price_constraint")
        ctx.preflight_order = getattr(self._provider, "preflight_order", None)
        if ctx.requires_permit and ctx.smart and not ctx.is_market and ctx.caller_supplied_cache_permit:
            raise SubmissionRefused("external_cache_permit_not_allowed_for_smart_cancel")
        if ctx.requires_permit and ctx.cache_permit is None:
            prepare_order_state = getattr(self._provider, "prepare_order_state", None)
            if not callable(prepare_order_state):
                if ctx.side_u != "SELL":
                    raise SubmissionRefused("account_cache_not_fresh")
            else:
                def _prepare_state() -> None:
                    ctx.guarded_order_state = prepare_order_state()
                    if ctx.guarded_order_state is None and ctx.side_u != "SELL":
                        raise SubmissionRefused("account_cache_not_fresh")

                self._run_sell_fail_open_cache_gate(ctx, _prepare_state, fail_open_attr="guarded_order_state")
        if not ctx.requires_permit:
            venue_cache_gate = getattr(self._provider, "require_account_cache_fresh_for_submit", None)
            if callable(venue_cache_gate):
                venue_cache_gate(self.symbol, ctx.side_u)
        if not ctx.requires_permit and callable(ctx.preflight_order):
            defers_qty = self._provider_bool_cap("defers_preflight_quantity", fallback_base=True)
            preflight_qty = None if defers_qty else ctx.qty
            ctx.preflight_order(
                self.symbol,
                ctx.side_u,
                preflight_qty,
                ctx.price,
                market=ctx.is_market,
                kind=ctx.order_kind,
            )

        # 0. Compute smart venue pricing before the guards (LIMIT orders only; never mutate/cancel on MARKET).
        if ctx.smart and not ctx.is_market and not isinstance(ctx.price, bool):
            ctx.price = self._provider.adjust_order_price(
                self.symbol,
                ctx.side_u,
                ctx.price,
                cancel_opposite=not ctx.defers_smart_cancel,
            )
        if not ctx.is_market and ctx.price is not None and not isinstance(ctx.price, bool):
            round_px = getattr(self._provider, "round_price", None)
            if callable(round_px):
                px_f = safe_pos_float(round_px(self.symbol, ctx.price), default=None)
                if px_f is not None and not (
                    ctx.caller_supplied_cache_permit and ctx.side_u == "BUY" and px_f > ctx.price
                ):
                    ctx.price = px_f

    def _short_trend_defers(self, side_u: str) -> bool:
        """Raw GT_S read: True while the short trend says an order of ``side_u`` should wait."""
        if side_u == "SELL" and not order_guard.gt_s_enforce_sell_enabled():
            return False
        return pw.should_wait_short_trend(
            ct.get_short_trend_manager(),
            side_u,
            self.symbol,
            short_trend_cls=ct.CacheShortTrendManager,
        )

    def _is_resting_limit(self, ctx: _PlaceContext) -> bool:
        """A limit BUY resting at least the profit margin under the live price (``order_guard.is_resting_bid``).

        GT_S judges an order that can execute now, so such a bid is exempt. The live price is read only when
        the trend would defer a limit BUY, and an unread price never lifts the gate.
        """
        if ctx.is_market or ctx.side_u != "BUY":
            return False
        try:
            return order_guard.is_resting_bid(self._provider.name, ctx.side_u, ctx.price, self.price())
        except Exception:  # noqa: BLE001 -- Fail closed: the order stays deferred.
            return False

    def _resolve_adverse_medium_trend(
        self, ctx: _PlaceContext, *, allowed_actions: set[str], populate_context: bool = False
    ) -> tuple[Optional[str], bool]:
        """Return ``(medium_trend_action, is_adverse_medium_trend)`` for ``GT_M`` evaluation."""
        if GUARD_REGISTRY["GT_M"].is_bypassed(ctx.bypassed_guards):
            return None, False
        action = (clean_scalar_str(ctx.medium_trend_action_cfg) or "").lower() or None
        if action not in allowed_actions:
            return action, False
        gt2_ctx = ctx.regime_context
        if gt2_ctx is None:
            gt2_ctx = self._resolve_regime_context()
            if populate_context and gt2_ctx is not None:
                ctx.regime_context = gt2_ctx
        if gt2_ctx is None:
            return action, False
        raw_reg = clean_scalar_str(obj_attr(gt2_ctx, "regime")) or clean_scalar_str(
            obj_attr(gt2_ctx, "resolved_trend")
        )
        return action, bool(order_guard.is_adverse_trend(ctx.side_u, raw_reg.lower() if raw_reg else None))

    def _precheck_trend_deferral(self, ctx: _PlaceContext) -> Optional[str]:
        if ctx.wait_for_trend and not GUARD_REGISTRY["GT_S"].is_bypassed(ctx.bypassed_guards):
            try:
                if self._short_trend_defers(ctx.side_u) and not self._is_resting_limit(ctx):
                    return "trend_deferred"
            except Exception:
                pass
        _, adverse_mt = self._resolve_adverse_medium_trend(ctx, allowed_actions={"defer"})
        return "medium_trend_deferred" if adverse_mt else None

    def _preempt_and_refresh_balance(
        self,
        ctx: _PlaceContext,
        target_asset: str,
        preempted_orders: list[dict[str, Any]],
    ) -> bool:
        if not order_lifecycle.preempt_lower_priority_open_orders(
            self,
            self.symbol,
            ctx.side_u,
            ctx.caller_module,
            canceled_orders_out=preempted_orders,
            resolve_retry_fn=order_retry.resolve_accepted_order,
        ):
            return False
        try:
            kb_f = safe_float(self._provider.free_balance(target_asset), default=None)
            if kb_f is not None and kb_f > 0:
                ctx.known_balance = kb_f
        except Exception:
            pass
        return True

    def _check_daily_cap_and_reference_guards(
        self,
        ctx: _PlaceContext,
        preempted_orders: list[dict[str, Any]],
    ) -> Optional[tuple[str, bool]]:
        # 1. Provider-agnostic daily trade cap (30 orders / 24h per symbol and side).
        if not GUARD_REGISTRY["GO1"].is_bypassed(ctx.bypassed_guards):
            ok, limit_reason = order_guard.unpack_daily_limit_result(
                order_guard.daily_limit_guard(self._provider, self.symbol, ctx.side_u)
            )
            if not ok:
                ctx.reason = limit_reason
                return None

        # Stage 0 & Stage 1: Authoritative Balance/Price & Mathematical Reference Check (G_PROF).
        ctx.quantity_price = ctx.price
        if isinstance(ctx.price, bool) or (
            ctx.price is not None and (ctx.side_u == "BUY" or not ctx.is_market)
        ):
            price_f = safe_pos_float(ctx.price, default=None)
            if price_f is None:
                print(f"[{self.symbol}] {ctx.side_u} preflight refused: price invalid {ctx.price!r}")
                ctx.reason = "invalid_price"
            else:
                ctx.price = ctx.quantity_price = price_f

        ctx.base_asset, ctx.quote_asset = resolve_assets(self.symbol, self.base, self.quote)
        target_asset = ctx.quote_asset if ctx.side_u == "BUY" else ctx.base_asset
        allow_priority_preempt = (
            _parse_bool_flag(ctx.kwargs.get("cancelorders", False), False)
            or ctx.caller_module == "assetguardian"
        ) and bool(order_id_context.preemptible_owners_for(ctx.caller_module))

        ctx.known_balance = None
        deferred_zero_balance = False
        if (
            not ctx.reason
            and hasattr(self._provider, "free_balance")
            and callable(self._provider.free_balance)
            and target_asset
        ):
            try:
                kb_f = safe_float(self._provider.free_balance(target_asset), default=None)
                if kb_f is not None:
                    if ctx.native_replace_oid and ctx.native_replace_locked_balance > 0:
                        kb_f = max(0.0, kb_f) + ctx.native_replace_locked_balance
                    if kb_f <= 0:
                        if allow_priority_preempt:
                            deferred_zero_balance = True
                        else:
                            print(f"[{self.symbol}] {ctx.side_u} preflight refused: balance_unavailable asset={target_asset}")
                            ctx.reason = "balance_unavailable"
                    else:
                        ctx.known_balance = kb_f
            except Exception:
                ctx.known_balance = None
        if (
            not ctx.reason
            and ctx.native_replace_oid
            and ctx.native_replace_locked_balance > 0
            and ctx.known_balance is None
        ):
            ctx.known_balance = ctx.native_replace_locked_balance

        if not ctx.reason and ctx.is_market:
            ctx.quantity_price = safe_pos_float(self._provider.get_current_price(self.symbol), default=None)
            if ctx.quantity_price is None:
                print(f"[{self.symbol}] {ctx.side_u} MARKET BLOCKED: current price unavailable")
                ctx.reason = "market_price_unavailable"

        ctx.profit_window_ref = None
        if not ctx.reason and not ctx.bypass_profit_guard:
            try:
                eff_ref_mode = order_guard.get_profit_guard_mode_cfg(
                    self._provider.name,
                    ctx.side_u,
                    module=ctx.caller_module,
                    reference_mode=ctx.profit_reference_mode,
                )
            except Exception:
                eff_ref_mode = None
            if ctx.regime_context is None:
                ctx.regime_context = self._resolve_regime_context()
            if ctx.profit_margin is None:
                ctx.profit_margin = self._profit_margin_pct(ctx.side_u, ctx.price)
            if not ctx.bypass_math_ref and eff_ref_mode != "off":
                ctx.profit_window_ref = self._call_profit_guard_window_ref(
                    self.symbol,
                    ctx.side_u,
                    ctx.safeback_override,
                    regime_context=ctx.regime_context,
                    reference_mode=ctx.profit_reference_mode,
                    module=ctx.caller_module,
                )

            if ctx.bypass_math_ref:
                if ctx.bypass_quantity_policy:
                    print(
                        f"[GUARD] {ctx.side_u} {self.symbol}: the historical price reference "
                        "and quantity/weight guard were explicitly bypassed"
                    )
                else:
                    print(
                        f"[GUARD] {ctx.side_u} {self.symbol}: the historical price reference "
                        "was explicitly bypassed; the quantity/weight guard remains active"
                    )
            elif not ctx.bypass_all:
                guard_px_stage1 = ctx.quantity_price if ctx.is_market else ctx.price
                # The requested quantity: sizing only lowers it, and the post-sizing stage judges the final one.
                cm_kwargs = self._build_profit_guard_kwargs(
                    ctx.profit_window_ref,
                    ctx.regime_context,
                    ctx.qty,
                    None,
                    ctx.profit_reference_mode,
                    ctx.caller_module,
                    include_qty=ctx.qty is not None,
                )
                verdict = order_guard.resolve_math_profit_reference_verdict(
                    self._provider,
                    self.symbol,
                    ctx.side_u,
                    guard_px_stage1,
                    ctx.profit_margin,
                    **cm_kwargs,
                )
                if not verdict.allowed:
                    ctx.reason = "profit_guard"
                    ctx.profit_pass_px = order_guard.profit_gate_pass_price(ctx.side_u, guard_px_stage1, verdict)

        if not ctx.reason and _is_aborted(ctx.early_abort_if):
            ctx.reason = "aborted_by_caller"
        if ctx.reason:
            return None

        if deferred_zero_balance:
            if order_lifecycle.has_preemptible_open_orders(
                self, self.symbol, ctx.side_u, ctx.caller_module
            ):
                pre_defer = self._precheck_trend_deferral(ctx)
                if pre_defer:
                    ctx.reason = pre_defer
                    return None
                self._preempt_and_refresh_balance(ctx, target_asset, preempted_orders)
            if ctx.known_balance is None or ctx.known_balance <= 0:
                print(f"[{self.symbol}] {ctx.side_u} preflight refused: balance_unavailable asset={target_asset}")
                ctx.reason = "balance_unavailable"
                return None
        return target_asset, allow_priority_preempt

    def _symbol_cap_min_notional_usd(self, ctx: _PlaceContext) -> float:
        """Non-blocking minimum tradable BUY notional in quote USD so ``nav_needed`` clears dust refusals."""
        min_notional = 0.0
        min_not_fn = getattr(self._provider, "min_order_notional", None)
        if callable(min_not_fn):
            try:
                min_notional = safe_nonneg_float(
                    min_not_fn(
                        self.symbol,
                        market=ctx.is_market,
                        enforce_business_minimum=ctx.enforce_business_minimum,
                    ),
                    default=0.0,
                ) or 0.0
            except Exception:  # noqa: BLE001
                min_notional = 0.0
        else:
            venue_key = normalize_venue_name(getattr(self._provider, "name", None), default="")
            if venue_key:
                prov_cls = MarketDataProvider.resolve_venue_provider_class(venue_key)
                if prov_cls is not None:
                    min_notional = safe_nonneg_float(prov_cls._DEFAULT_FEE_SPEC[3], default=0.0) or 0.0
        min_qty = self.min_qty()
        px_f = safe_pos_float(ctx.quantity_price, default=None)
        if min_qty > 0.0 and px_f is not None:
            min_notional = max(min_notional, min_qty * px_f)
        return min_notional

    def _apply_symbol_cap(self, ctx: _PlaceContext) -> bool:
        """Cut a bot BUY to what the per-symbol exposure cap leaves (``order_guard.symbol_cap_qty``); False when
        nothing tradable is left. A lot book or NAV that cannot be read raises, and ``place()`` fails closed."""
        cap_pct = order_guard.symbol_cap_cfg(ctx.caller_module)
        if cap_pct is None:
            return True
        nav_usd = (load_live_nav_point(os.path.dirname(os.path.abspath(__file__))) or {}).get("nav_usd")
        lots = self.open_lots("SELL")
        capped = round_provider_qty(self._provider, self.symbol, order_guard.symbol_cap_qty(
            lots, ctx.quantity_price, ctx.qty, nav_usd, cap_pct))
        if capped >= ctx.qty:
            return True
        print(f"[{self.symbol}] BUY symbol cap {cap_pct:g}% of NAV {nav_usd} ({ctx.caller_module}): "
              f"qty {ctx.qty} -> {capped}")
        if capped <= 0 or check_order_filter_refusal(
            self._provider, self.symbol, "BUY", ctx.quantity_price, capped,
            market=ctx.is_market, enforce_business_minimum=ctx.enforce_business_minimum,
        ):
            # The cap binds until a fill changes the holding or the NAV leaves tradable room: the queue waits for either.
            ctx.reason = "symbol_cap"
            if cap_pct == 0.0:
                ctx.retry_unlock = {"cap_zero": True}
            else:
                held = self.held_base_qty()
                if held is not None and cap_pct > 0.0:
                    min_notional = self._symbol_cap_min_notional_usd(ctx)
                    nav_needed = order_guard.symbol_cap_nav_needed(lots, cap_pct, min_notional)
                    nav_f = safe_pos_float(nav_usd, default=None)
                    if capped > 0 and nav_f is not None:
                        # The live NAV already left only dust (rejected by filters), so at least this NAV still binds.
                        nav_needed = max(nav_needed, nav_f)
                    ctx.retry_unlock = {
                        "held_qty": held[0] + held[1], "nav_needed": nav_needed,
                    }
            return False
        ctx.qty = capped
        return True

    def _resolve_weighted_quantity_and_trend_gates(
        self,
        ctx: _PlaceContext,
        target_asset: str,
        allow_priority_preempt: bool,
        preempted_orders: list[dict[str, Any]],
    ) -> bool:
        # Stage 2: Quantity Sizing, Gaussian/Chop Weights & Balance Capping.
        hours_f = safe_pos_float(ctx.kwargs.get("hours", 5), default=5.0)
        regime_ctx_for_qty = (
            None
            if (
                ctx.caller_applied_scale < 1.0
                or ctx.bypass_profit_guard
                or ctx.is_monitor_replace
            )
            else ctx.regime_context
        )
        cancelorders_flag = _parse_bool_flag(ctx.kwargs.get("cancelorders", False), False)

        def _eval_qty_decision():
            return self._provider.quantity_decision(
                self.symbol,
                ctx.side_u,
                ctx.quantity_price,
                ctx.qty,
                base=ctx.base_asset,
                quote=ctx.quote_asset,
                cancelorders=cancelorders_flag,
                hours=hours_f,
                apply_policy=not ctx.bypass_quantity_policy,
                market=ctx.is_market,
                enforce_business_minimum=ctx.enforce_business_minimum,
                regime_context=regime_ctx_for_qty,
                known_balance=ctx.known_balance,
            )

        decision = _eval_qty_decision()
        if (
            allow_priority_preempt
            and not preempted_orders
            and target_asset
            and callable(getattr(self._provider, "free_balance", None))
            and getattr(decision, "wallet_constrained", False)
            and order_lifecycle.has_preemptible_open_orders(
                self, self.symbol, ctx.side_u, ctx.caller_module
            )
        ):
            pre_defer_qty = self._precheck_trend_deferral(ctx)
            if pre_defer_qty:
                if decision.final_qty <= 0:
                    ctx.reason = pre_defer_qty
                    return False
            elif self._preempt_and_refresh_balance(ctx, target_asset, preempted_orders):
                decision = _eval_qty_decision()
        ctx.qty = decision.final_qty
        raw_dec_scale = (
            getattr(decision, "applied_scale", 1.0)
            if getattr(decision, "scale_applied", False)
            else 1.0
        )
        dec_scale = safe_pos_float(raw_dec_scale, default=1.0)
        caller_scale = safe_pos_float(ctx.caller_applied_scale, default=1.0) or 1.0
        ctx.applied_scale = min(caller_scale, dec_scale)
        if ctx.qty <= 0:
            print(
                f"[{self.symbol}] {ctx.side_u} qty refused: "
                f"{decision.refuse_reason} asset={decision.balance_asset}"
            )
            ctx.reason = decision.refuse_reason or "qty_zero_after_weight"
            return False
        if ctx.side_u == "BUY" and not self._apply_symbol_cap(ctx):
            return False

        if (
            not ctx.bypass_profit_guard
            and not ctx.is_monitor_replace
            and ctx.regime_context is not None
            and ctx.side_u == "BUY"
            and ctx.qty > 0
            and not getattr(decision, "scale_applied", False)
        ):
            ctx.qty, ctx.applied_scale, ctx.reason = self._apply_late_intelligence_scale(
                ctx.qty,
                ctx.quantity_price,
                ctx.is_market,
                ctx.enforce_business_minimum,
                ctx.regime_context,
                ctx.applied_scale,
                side_u=ctx.side_u,
            )

        if not ctx.reason and _is_aborted(ctx.early_abort_if):
            ctx.reason = "aborted_by_caller"

        # 2 & 2b: Short Trend Gate (GT_S) & Medium-Term Trend Gate (GT_M).
        if not ctx.reason and ctx.wait_for_trend and not GUARD_REGISTRY["GT_S"].is_bypassed(ctx.bypassed_guards):
            try:
                if self._short_trend_defers(ctx.side_u) and not self._is_resting_limit(ctx):
                    retry_note = (
                        "caller owns retry"
                        if ctx.caller_owns_retry
                        else "the intent stays queued for retry"
                    )
                    print(
                        f"[{self.symbol}] {ctx.side_u} deferred by trend; "
                        f"placement does not wait, {retry_note}"
                    )
                    ctx.reason = "trend_deferred"
            except Exception as e:  # noqa: BLE001 -- Opportunistic gate.
                print(f"[{self.symbol}] {ctx.side_u} trend gate unavailable: {e}")

        if not ctx.reason:
            medium_trend_action, adverse_medium_trend = self._resolve_adverse_medium_trend(
                ctx, allowed_actions={"defer", "scale"}, populate_context=True
            )
            if medium_trend_action == "defer" and adverse_medium_trend:
                regime_label = (
                    "BEAR regime" if ctx.side_u == "BUY" else "BULL regime, riding trend"
                )
                print(
                    f"[{self.symbol}] {ctx.side_u} deferred by medium-term trend "
                    f"(4h-24h {regime_label})"
                )
                ctx.reason = "medium_trend_deferred"
            elif (
                medium_trend_action == "scale"
                and adverse_medium_trend
                and not ctx.is_monitor_replace
            ):
                scale_factor = parse_scale_factor(ctx.medium_trend_scale_cfg, default=0.5)
                if scale_factor <= 0.0:
                    ctx.reason = "medium_trend_qty_zero"
                else:
                    ctx.qty, ctx.applied_scale, ctx.reason = self._apply_late_intelligence_scale(
                        ctx.qty,
                        ctx.quantity_price if ctx.is_market else ctx.price,
                        ctx.is_market,
                        ctx.enforce_business_minimum,
                        None,
                        ctx.applied_scale,
                        side_u=ctx.side_u,
                        explicit_scale=scale_factor,
                        zero_reason="medium_trend_qty_zero",
                        log_label="medium-trend scaled",
                    )

        if not ctx.reason and _is_aborted(ctx.early_abort_if):
            ctx.reason = "aborted_by_caller"
        return not bool(ctx.reason)

    def _evaluate_stage_profit_guard(
        self,
        ctx: _PlaceContext,
        guard_price: float,
        pg_kwargs: dict[str, Any],
    ) -> tuple[bool, Optional[str], Optional[float]]:
        """Evaluate Stage-1+2 profit guard returning ``(allowed, refusal_reason, explicit_scale)``.

        The verdict of ``order_guard.evaluate_profit_guard`` carries ``suggested_scale`` explicitly, also when
        ``regime_context`` is None.
        """
        verdict = order_guard.evaluate_profit_guard(
            self._provider,
            self.symbol,
            ctx.side_u,
            guard_price,
            ctx.profit_margin,
            **pg_kwargs,
        )
        if not verdict.allowed and verdict.pass_price is not None:
            ctx.profit_pass_px = verdict.pass_price
        scale = verdict.suggested_scale
        if ctx.outcome_context is not None and verdict.allowed and scale < 1.0:
            # The guards cut this order (not the lot cap below): the producer may sell the rest at a full pass.
            ctx.outcome_context["guard_scale"] = scale
        if verdict.allowed and verdict.qty_cap is not None and ctx.qty > verdict.qty_cap:
            # The order may close only the lots it is in profit against: it is cut to their quantity through
            # the late scale. A monitor replacement keeps its quantity, so it is refused instead.
            if ctx.is_monitor_replace:
                return False, "profit_guard", None
            scale = min(scale, (safe_pos_float(ctx.applied_scale, default=None) or 1.0) * verdict.qty_cap / ctx.qty)
        return verdict.allowed, (None if verdict.allowed else (verdict.reason or "profit_guard")), scale

    def _run_post_sizing_guards(self, ctx: _PlaceContext) -> bool:
        # Stage 3: Post-sizing Profit & Intelligence Guards.
        if not ctx.reason and not ctx.bypass_profit_guard and ctx.qty > 0:
            guard_price = ctx.quantity_price if ctx.is_market else ctx.price
            pg_kwargs = self._build_profit_guard_kwargs(
                ctx.profit_window_ref,
                ctx.regime_context,
                ctx.qty,
                ctx.bypassed_guards,
                ctx.profit_reference_mode,
                ctx.caller_module,
            )
            pg_ok, pg_reason, pg_scale = self._evaluate_stage_profit_guard(ctx, guard_price, pg_kwargs)
            if not pg_ok:
                ctx.reason = pg_reason
            elif not ctx.is_monitor_replace:
                ctx.qty, ctx.applied_scale, ctx.reason = self._apply_late_intelligence_scale(
                    ctx.qty,
                    guard_price,
                    ctx.is_market,
                    ctx.enforce_business_minimum,
                    ctx.regime_context,
                    ctx.applied_scale,
                    side_u=ctx.side_u,
                    explicit_scale=pg_scale,
                )
        return not bool(ctx.reason) and self._check_abort_and_execution_gate(ctx)

    def _reserve_outbox_claim_and_permit(self, ctx: _PlaceContext) -> bool:
        # Stage 4: Persistent Outbox Claim Reservation & Cache Permit Acquisition.
        if not ctx.caller_owns_retry:
            try:
                if order_retry.RETRY_ENABLED:
                    prequeue_kwargs = {**ctx.retry_kwargs, "smart": ctx.smart}
                    eff_scale = safe_pos_float(ctx.applied_scale, default=1.0) or 1.0
                    if 0.0 < eff_scale < 1.0:
                        prequeue_kwargs["applied_scale"] = eff_scale
                    self._apply_outbox_lineage_prefix(prequeue_kwargs, ctx.kwargs)
                    eff_req_price = ctx.orig_price if ctx.orig_price is not None else ctx.quantity_price
                    eff_ref_price = ctx.price if ctx.price is not None else ctx.quantity_price
                    ctx.prequeued_claim = order_retry.enqueue_claimed(
                        self.symbol,
                        ctx.side_u,
                        ctx.qty,
                        prequeue_kwargs,
                        requested_price=eff_req_price,
                        ref_price=eff_ref_price,
                        failure_reason="submit_pending",
                        provider_name=self.provider_name,
                        intent_id=ctx.kwargs.get("intent_id"),
                        kind=ctx.order_kind,
                        ttl_sec=ctx.kwargs.get("ttl_sec"),
                    )
                    if not isinstance(ctx.prequeued_claim, dict):
                        raise RuntimeError("the intent cannot be read back after persisting")
                    ctx.prequeued_client_order_id = order_id_context.record_client_order_id(ctx.prequeued_claim)
                    if not ctx.prequeued_client_order_id:
                        raise RuntimeError("the persisted intent has no client_order_id")
                    ctx.kwargs["client_order_id"] = ctx.prequeued_client_order_id
            except Exception as exc:
                print(
                    f"[{self.symbol}] {ctx.side_u} BLOCKED: the intent cannot be "
                    f"persisted before the submit ({exc})"
                )
                ctx.reason = "pre_submit_persist_failed"
                return False
        else:
            raw_claim = ctx.kwargs.get("_retry_claim")
            ctx.prequeued_claim = raw_claim if isinstance(raw_claim, dict) else None

        if isinstance(ctx.prequeued_claim, dict):
            ctx.prequeued_record_id = ctx.prequeued_claim.get("id")
            ctx.prequeued_client_order_id = order_id_context.record_client_order_id(ctx.prequeued_claim)
            ctx.prequeued_intent_id = clean_order_id(ctx.prequeued_claim.get("intent_id"))

        if ctx.prequeued_intent_id and not ctx.caller_owns_retry:
            self._record_prequeued_audit(ctx, "submit_requested")

        ctx.permit_requested_price = None if ctx.is_market else ctx.orig_price
        if ctx.requires_permit and ctx.cache_permit is None:
            def _acquire_and_validate() -> None:
                ctx.cache_permit = self._acquire_fresh_cache_permit(ctx)
                ctx.permit_requested_price = None if ctx.is_market else ctx.price
                validate_order_state = getattr(self._provider, "validate_order_state", None)
                if not callable(validate_order_state):
                    raise SubmissionRefused("account_cache_not_fresh")
                if ctx.guarded_order_state is not None:
                    validate_order_state(ctx.guarded_order_state)

            self._run_sell_fail_open_cache_gate(ctx, _acquire_and_validate, fail_open_attr="cache_permit")
        return True

    def _revalidate_and_submit_to_venue(self, ctx: _PlaceContext):
        # Stage 5: Pre-dispatch Market Revalidation & Venue Submission.
        final_profit_check = not ctx.bypass_profit_guard and ctx.is_market
        if ctx.is_market and (final_profit_check or ctx.retry_constraint_supplied):
            final_market_price = safe_pos_float(self._provider.get_current_price(self.symbol), default=None)
            if final_market_price is None:
                print(f"[{self.symbol}] {ctx.side_u}", "MARKET BLOCKED at dispatch: current price unavailable")
                ctx.reason = "market_price_unavailable"
            elif ctx.retry_constraint_supplied and not order_retry.is_retry_price_favorable(
                ctx.side_u,
                final_market_price,
                ctx.retry_requested_price,
                ctx.retry_price_tolerance,
            ):
                ctx.reason = "retry_price_unfavorable"
            elif final_profit_check:
                pg_kwargs = self._build_profit_guard_kwargs(
                    ctx.profit_window_ref,
                    ctx.regime_context,
                    ctx.qty,
                    ctx.bypassed_guards,
                    ctx.profit_reference_mode,
                    ctx.caller_module,
                )
                pg_ok, pg_reason, pg_scale = self._evaluate_stage_profit_guard(ctx, final_market_price, pg_kwargs)
                if not pg_ok:
                    ctx.reason = pg_reason
                else:
                    pre_final_qty = ctx.qty
                    ctx.qty, ctx.applied_scale, ctx.reason = self._apply_late_intelligence_scale(
                        ctx.qty,
                        final_market_price,
                        ctx.is_market,
                        ctx.enforce_business_minimum,
                        ctx.regime_context,
                        ctx.applied_scale,
                        side_u=ctx.side_u,
                        explicit_scale=pg_scale,
                    )
                    if not ctx.reason:
                        if (
                            ctx.qty != pre_final_qty
                            and ctx.requires_permit
                            and not ctx.caller_supplied_cache_permit
                            and callable(ctx.preflight_order)
                        ):
                            self._run_sell_fail_open_cache_gate(
                                ctx,
                                lambda: setattr(ctx, "cache_permit", self._acquire_fresh_cache_permit(ctx)),
                                fail_open_attr="cache_permit",
                            )
                        if ctx.prequeued_claim is not None:
                            ctx.prequeued_claim = self._sync_claimed_qty(
                                ctx.prequeued_claim, ctx.qty, ctx.applied_scale
                            )

        if ctx.reason or not self._check_abort_and_execution_gate(ctx):
            return None

        # Every guard-scaled order leaves one SCALED ledger event: the scale and the guard reason that set it.
        if ctx.prequeued_intent_id and (scale_fields := self._scale_fields(ctx)):
            self._record_prequeued_audit(ctx, "submit_scaled", include_order_meta=False, **scale_fields)

        if ctx.prequeued_claim is not None:
            if not ctx.caller_owns_retry:
                refreshed_claim = order_retry.begin_claimed_submit(
                    ctx.prequeued_claim, qty=ctx.qty, applied_scale=ctx.applied_scale
                )
                if refreshed_claim is None:
                    raise SubmissionRefused("producer_claim_lost")
                ctx.prequeued_claim = refreshed_claim
            else:
                ctx.prequeued_claim = self._sync_claimed_qty(
                    ctx.prequeued_claim, ctx.qty, ctx.applied_scale
                )
        ctx.reason = "submit_ambiguous"
        ctx.submit_attempted = True
        provider_kwargs = {
            **ctx.kwargs,
            "market": ctx.is_market,
            "force": ctx.is_market,
            "_balance_verified": True,
        }
        if ctx.known_balance is not None:
            provider_kwargs["known_balance"] = ctx.known_balance
        if ctx.supports_biz_min:
            provider_kwargs["enforce_business_minimum"] = ctx.enforce_business_minimum
        if ctx.supports_post_only and "post_only" not in provider_kwargs:
            provider_kwargs["post_only"] = not ctx.is_market
        if ctx.cache_permit is not None:
            provider_kwargs["permit_requested_price"] = ctx.permit_requested_price
            provider_kwargs["cache_permit"] = ctx.cache_permit
        if ctx.smart and not ctx.is_market and ctx.defers_smart_cancel:
            provider_kwargs["_cancel_opposite_requested_price"] = ctx.orig_price
        if ctx.native_replace_oid and safe_pos_float(ctx.orig_qty, default=None) is not None:
            provider_kwargs.setdefault("replaces_qty", ctx.orig_qty)
        dispatch = (
            partial(self._provider.replace_order, self.symbol, ctx.native_replace_oid)
            if ctx.native_replace_oid
            else partial(self._provider.place_order, self.symbol)
        )
        response = dispatch(ctx.side_u, ctx.price, ctx.qty, **provider_kwargs)
        if _accepted_order_payload(response):
            ctx.order, ctx.reason = response, None
        elif bad_venue_st := _zero_fill_terminal_non_fill_status(response):
            ctx.order = None
            ctx.submit_attempted = False
            ctx.reason = f"venue_status:{bad_venue_st}"
            ctx.venue_rejected_order_id = extract_order_id(response)
            ctx.venue_rejected_status = bad_venue_st
        else:
            ctx.order, ctx.reason = None, "response_without_order_id"
        return ctx.order

    def place(self, side: str, price: float, qty: Optional[float] = None, **kwargs):
        ctx, early_return = self._init_and_gate_pre_pipeline(side, price, qty, kwargs)
        if ctx is None:
            return early_return
        with order_lifecycle.OrderPreemptionTransaction(
            inst=self,
            bypass_guards={"all"},
            default_reason=f"{ctx.caller_module or 'bot'} placement refused",
        ) as preempt_tx:
            try:
                self._prepare_permit_and_smart_price(ctx)
                stage1 = self._check_daily_cap_and_reference_guards(ctx, preempt_tx.canceled_orders)
                if stage1 is None:
                    return None
                target_asset, allow_priority_preempt = stage1
                if not self._resolve_weighted_quantity_and_trend_gates(
                    ctx, target_asset, allow_priority_preempt, preempt_tx.canceled_orders
                ):
                    return None
                if not self._run_post_sizing_guards(ctx):
                    return None
                if not self._reserve_outbox_claim_and_permit(ctx):
                    return None
                return self._revalidate_and_submit_to_venue(ctx)
            except SubmissionRefused as exc:
                ctx.reason = exc.reason
                ctx.submit_attempted = False
                print(f"[{self.symbol}] {ctx.side_u} BLOCKED (pre-submit): {ctx.reason}")
                return None
            except Exception as e:  # noqa: BLE001 -- Fail closed when guards cannot be verified.
                print(f"[{self.symbol}] {ctx.side_u} BLOCKED (fail-closed): {e}")
                ctx.reason = ctx.reason or "guard_check_failed"
                return None
            finally:
                will_rollback_preempted = bool(
                    ctx.order is None
                    and preempt_tx.canceled_orders
                    and not ctx.submit_attempted
                )
                if will_rollback_preempted and ctx.prequeued_record_id is None and not order_retry.is_non_failure_deferral(ctx.reason):
                    ctx.caller_owns_retry = True
                try:
                    caller = os.path.basename(sys._getframe(1).f_code.co_filename)
                except Exception:
                    caller = None
                self._finalize_place_outcome(ctx, caller=caller)
                if ctx.order is not None:
                    preempt_tx.commit()
                elif ctx.submit_attempted:
                    preempt_tx.mark_ambiguous()
                elif getattr(ctx, "retry_enqueued", False):
                    preempt_tx.mark_deferred()
                else:
                    preempt_tx.set_reason(f"{ctx.caller_module or 'bot'} placement refused ({ctx.reason})")

    def probe_entry_gates(
        self, side: str, price: float, *, spot_price: Optional[float] = None, qty: Optional[float] = None,
    ) -> Optional[str]:
        """Read-only verdict of the deterministic short-trend (GT_S) and profit (G_PROF) gates for a candidate order.

        Returns ``trend_deferred`` or ``profit_guard`` (the trend verdict first, since callers treat it as final)
        or None when the order would pass. The trend gate judges a BUY that can execute now: a resting bid at
        least the venue profit margin below ``spot_price`` fills only on a further drop and is exempt, the
        same rule ``place()`` applies. A SELL the profit gate refuses although it would execute at or over
        its reference (the better of its limit and ``spot_price``) is ``profit_below_margin``: a profit
        thinner than the margin, not a loss exit. ``qty`` is the order quantity when the caller knows it (the
        dynamic profit reference pairs it with the open lots it would close). No sizing, no venue call and no
        side effects; guard read errors propagate so callers can fail closed.
        """
        side_u = normalize_side(side)
        px = safe_pos_float(price, default=None)
        if not side_u or px is None:
            return "invalid_order"
        margin_pct = self._profit_margin_pct(side_u, px)
        resting = order_guard.is_resting_bid(self._provider.name, side_u, px, spot_price)
        if side_u == "BUY" and not resting and self._short_trend_defers(side_u):
            return "trend_deferred"
        if order_guard.get_profit_guard_mode_cfg(self._provider.name, side_u) != "off":
            verdict = self._entry_profit_verdict(side_u, px, margin_pct, qty)
            if not verdict.allowed:
                if verdict.reason == "history_unavailable":
                    return "gate_unavailable"
                if verdict.reason == "invalid_order":
                    return "invalid_order"
                if side_u == "SELL":
                    pass_px = order_guard.profit_gate_pass_price("SELL", px, verdict)
                    exec_px = max(px, safe_pos_float(spot_price, default=None) or px)
                    if pass_px is not None and exec_px >= pass_px / (1.0 + margin_pct / 100.0):
                        return "profit_below_margin"
                return "profit_guard"
        return None

    def _entry_profit_verdict(self, side_u: str, px: float, margin_pct: float, qty: Optional[float] = None):
        """The profit-reference verdict of a candidate order as ``probe_entry_gates`` judges it (read-only)."""
        regime_ctx = self._resolve_regime_context()
        window_ref = self._call_profit_guard_window_ref(self.symbol, side_u, None, regime_context=regime_ctx)
        return order_guard.resolve_math_profit_reference_verdict(
            self._provider,
            self.symbol,
            side_u,
            px,
            margin_pct,
            **self._build_profit_guard_kwargs(window_ref, regime_ctx, qty, None, None, None, include_qty=qty is not None),
        )

    def _profit_margin_pct(self, side_u: str, price: float) -> float:
        """The profit an order of ``side_u`` at ``price`` must clear: the venue margin, for a SELL the symbol's
        own (``order_guard.sell_margin_cfg``: higher on a hold-bias symbol)."""
        if side_u == "SELL":
            return order_guard.sell_margin_cfg(self._provider.name, self.symbol, price)
        return order_guard.get_margin_cfg(self._provider.name)

    def held_base_qty(self) -> Optional[tuple]:
        """``(free, locked)`` of the base asset in the venue wallet (``order_guard.held_base_qty``, read-only)."""
        return order_guard.held_base_qty(self._provider, self.symbol)

    def open_lots(self, side: str, ai_order_ids=frozenset(), closings: Optional[list] = None) -> list:
        """The opposite-side lots still open for an order of ``side`` (``order_guard.open_lots``), built from the
        venue's fills of the profit window with their order ids, so a lot can be traced to the order that bought
        it (read-only). A fill ``ai_order_ids`` names is the AI executor's also where the venue hides the client
        id; the isolated owners keep their own book, as in the profit reference, and a SELL book is clipped to
        what the wallet holds beyond their inventory. ``closings`` receives what each fill of ``side`` closed
        (``order_guard.open_lots``). A read error propagates.
        """
        side_u = normalize_side(side)
        window_s = order_guard.get_window_cfg(self._provider.name, self.symbol, side_u)
        fills = []
        for fill_side in (opposite_side(side_u), side_u):
            fills.append(
                [
                    {**row, "owner": order_id_context.AI_OWNER}
                    if order_id_context.resolve_order_actor(
                        row, ai_order_ids, venue=self.provider_name, symbol=self.symbol
                    ) == "AI"
                    else row
                    for row in self._provider.get_trade_orders(fill_side, self.symbol, window_s)
                    if not is_non_fill_order_status(clean_upper_scalar(row.get("status")) or "")
                ]
            )
        return order_guard.open_lots(
            fills[0],
            fills[1],
            side_u,
            order_guard.get_margin_cfg(self._provider.name),
            self.held_base_qty() if side_u == "SELL" else None,
            order_id_context.ISOLATED_FILL_OWNERS,
            closings,
        )

    def profit_qty_cap(self, side: str, price: float, qty: float) -> Optional[float]:
        """The quantity the profit gate lets an order of ``qty`` at ``price`` close when that is less than ``qty``
        (the lots it is in profit against, ``order_guard.lot_reference``); None when the gate passes all of it,
        refuses it or is off (read-only)."""
        side_u, px = normalize_side(side), safe_pos_float(price, default=None)
        if side_u not in ("BUY", "SELL") or px is None:
            return None
        if order_guard.get_profit_guard_mode_cfg(self._provider.name, side_u) == "off":
            return None
        verdict = self._entry_profit_verdict(side_u, px, self._profit_margin_pct(side_u, px), qty)
        return verdict.qty_cap if verdict.allowed else None

    def profit_reference_px(self, side: str, price: float, qty: Optional[float] = None) -> Optional[float]:
        """The reference the profit gate judges an order of ``side`` at ``price`` against (read-only), for ``qty``
        when given: the dearest lot such an order would close. None when the gate is off for that side or holds
        no reference."""
        side_u, px = normalize_side(side), safe_pos_float(price, default=None)
        if side_u not in ("BUY", "SELL") or px is None:
            return None
        margin_pct = self._profit_margin_pct(side_u, px)
        return order_guard.profit_reference_price(side_u, px, self._entry_profit_verdict(side_u, px, margin_pct, qty))

    def entry_gate_pass_price(
        self, side: str, price: float, gate_reason: Optional[str], *, spot_price: Optional[float] = None,
        qty: Optional[float] = None,
    ) -> Optional[float]:
        """The price at which an order that ``probe_entry_gates`` refused for ``gate_reason`` passes that gate.

        ``trend_deferred``: the highest resting bid the short-trend gate exempts, the venue profit margin under
        ``spot_price``, lowered to the line of the profit gate when that bid would still face it.
        ``profit_guard``: that margin under the reference the profit gate judged the BUY against, or over the
        one it judged the SELL against.
        ``profit_below_margin``: that margin over the reference the profit gate judged the SELL against.
        None for another side and reason, or when the reference is not known. Read-only.
        """
        px = safe_pos_float(price, default=None)
        side_u = normalize_side(side)
        if px is None or side_u not in ("BUY", "SELL"):
            return None
        margin_pct = self._profit_margin_pct(side_u, px)
        if side_u == "SELL":
            if gate_reason not in ("profit_below_margin", "profit_guard"):
                return None
            return order_guard.profit_gate_pass_price("SELL", px, self._entry_profit_verdict("SELL", px, margin_pct, qty))
        if gate_reason == "trend_deferred":
            spot = safe_pos_float(spot_price, default=None)
            if spot is None:
                return None
            rest_px = spot * (1.0 - margin_pct / 100.0)
            profit_px = order_guard.profit_gate_pass_price(
                "BUY", rest_px, self._entry_profit_verdict("BUY", rest_px, margin_pct, qty)
            )
            return rest_px if profit_px is None else min(rest_px, profit_px)
        if gate_reason != "profit_guard":
            return None
        return order_guard.profit_gate_pass_price("BUY", px, self._entry_profit_verdict("BUY", px, margin_pct, qty))

    def floor_price_to_tick(self, price: float) -> Optional[float]:
        """The highest venue-valid price at or under ``price``; None when the venue grid yields none.

        Venue rounding is to nearest, which can lift a price over the line it was computed to stay under.
        A venue that exposes no rounding keeps ``price``.
        """
        px = safe_pos_float(price, default=None)
        round_px = getattr(self._provider, "round_price", None)
        if px is None or not callable(round_px):
            return px
        rounded = safe_pos_float(round_px(self.symbol, px), default=None)
        if rounded is not None and rounded > px:
            tick_fn = getattr(self._provider, "price_tick_size", None)
            tick = safe_pos_float(tick_fn(self.symbol, reference_price=px), default=None) if callable(tick_fn) else None
            rounded = safe_pos_float(round_px(self.symbol, rounded - tick), default=None) if tick is not None else None
        return rounded if rounded is not None and rounded <= px else None

    def min_qty(self) -> float:
        """Return the venue minimum order quantity; ``0`` means no known minimum."""
        try:
            return safe_pos_float(self._provider.min_order_qty(self.symbol), default=0.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def cached_fee_and_limits(self, *, price: Optional[float] = None) -> dict:
        """Return non-blocking cached fee tier and exchange limit overrides from the bound provider."""
        return MarketDataProvider.resolve_provider_cached_fee_and_limits(
            self.provider_name,
            self.symbol,
            self._provider,
            price=price,
        )

    @classmethod
    def resolve_cached_fee_and_limits(
        cls,
        inst: Any,
        venue: str,
        symbol: str,
        *,
        price: Optional[float] = None,
    ) -> dict:
        """Resolve cached fee and limit metadata from an ``Instrument`` or compatible stub."""
        return MarketDataProvider.resolve_instrument_cached_fee_and_limits(
            inst, venue, symbol, price=price
        )

    # -- params namespaced (mt.* / tradeall.* / rtrade.* / execution.*) ----------
    def param(self, consumer: str, key: str, default: Any = None,
              cast: Optional[Callable] = None) -> Any:
        """Return ``consumer.key`` or ``default`` when missing or conversion fails."""
        return InstrumentSpec.parse_param(self.params, consumer, key, default=default, cast=cast)

    def __repr__(self) -> str:
        return f"<Instrument {self.name} {self.symbol}@{self.provider_name} {'on' if self.enabled else 'off'}>"


def bind_instruments(specs: dict, api=None) -> dict:
    """Bind a mapping of ``InstrumentSpec`` records to executable ``Instrument`` instances."""
    cls = resolve_patched_attr("Instrument", Instrument, modules=(__name__,), require_callable=True)
    out = {}
    for name, item in (specs or {}).items():
        if _is_instrument_spec(item):
            out[name] = (
                cls.from_spec(item, api=api)
                if callable(getattr(cls, "from_spec", None))
                else cls(
                    name=item.name,
                    symbol=item.symbol,
                    provider=item.provider,
                    base=item.base,
                    quote=item.quote,
                    enabled=item.enabled,
                    isolation=item.isolation,
                    market_hours=item.market_hours,
                    params=item.params,
                    api=api,
                )
            )
        else:
            out[name] = item
    return out


def load_instruments(path=None, api=None) -> dict:
    """Load and validate ``instruments.conf``, then bind all records to ``MarketApi``."""
    return bind_instruments(load_registry(path), api=api)


def load_for(consumer, path=None, api=None, only_enabled=True) -> dict:
    """Bind instruments explicitly enabled for the requested consumer role."""
    return bind_instruments(
        select_instruments(role=consumer, path=path, only_enabled=only_enabled),
        api=api,
    )


def load_tradable_instruments(
    workspace_dir: str | None = None,
    *,
    only_workspace_conf: bool = False,
    include_closed_rth: bool = False,
    now_ts: float | None = None,
    asset_scope: str = "all",
    is_rth_open_fn=None,
    api=None,
) -> dict:
    """Discover enabled specs across configured venues and bind them to providers."""
    ws_dir = workspace_dir or os.path.dirname(os.path.abspath(__file__))
    MarketDataProvider.load_venue_env_defaults(ws_dir, asset_scope=asset_scope or "all")
    ws_inst_conf = os.path.join(ws_dir, "instruments.conf")
    base_specs: dict | None = None
    if os.path.exists(ws_inst_conf) or not only_workspace_conf:
        try:
            base_specs = (
                load_instruments(ws_inst_conf, api=api)
                if os.path.exists(ws_inst_conf)
                else load_instruments(api=api)
            )
        except Exception:
            base_specs = None

    specs_or_insts = discover_tradable_specs(
        ws_dir,
        only_workspace_conf=only_workspace_conf,
        include_closed_rth=include_closed_rth,
        now_ts=now_ts,
        asset_scope=asset_scope,
        is_rth_open_fn=is_rth_open_fn or is_us_rth_open,
        base_specs=base_specs,
    )
    active_map: dict = {}
    for name, item in specs_or_insts.items():
        if _is_instrument_spec(item):
            try:
                active_map[name] = bind_instruments({name: item}, api=api)[name]
            except Exception:
                continue
        else:
            active_map[name] = item
    return active_map


def resolve_tradable_instrument(
    symbol: str,
    venue: str | None = None,
    instruments_map: dict | None = None,
    *,
    workspace_dir: str | None = None,
    api=None,
):
    """Resolve an enabled ``Instrument`` instance for the given symbol and venue."""
    if instruments_map is None:
        instruments_map = load_tradable_instruments(workspace_dir, api=api)
    return resolve_instrument_spec(
        symbol,
        venue=venue,
        instruments_map=instruments_map,
        workspace_dir=workspace_dir,
    )


def resolve_instrument_live_price(inst, cache_dir: str = "cachedb") -> float:
    """Fetch live market price for ``inst`` from its bound provider or ``cacheprice`` SSOT fallbacks."""
    sym_s = clean_scalar_str(getattr(inst, "symbol", None))
    if not sym_s:
        return 0.0
    try:
        prov = getattr(inst, "_provider", None)
        if prov is not None and hasattr(prov, "get_current_price"):
            px_f = safe_pos_float(prov.get_current_price(sym_s), default=None)
            if px_f is not None:
                return px_f
    except Exception:
        pass

    venue = clean_scalar_str(getattr(inst, "provider_name", None)) or clean_scalar_str(
        getattr(inst, "provider", None)
    )
    return resolve_cached_symbol_price(
        sym_s,
        venue=venue,
        base=clean_scalar_str(getattr(inst, "base", None)),
        quote=clean_scalar_str(getattr(inst, "quote", None)),
        cache_dir=cache_dir,
    )


MarketDataProvider.bind_instrument_class(
    Instrument, load_tradable_instruments_fn=load_tradable_instruments
)

