import math
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from decimal import Decimal, ROUND_DOWN

# Financial policy and operational invariants are documented in docs/RTRADE.md.
# Effective configuration remains in config.env.

import cachetrend as cm
from cacheprice import get_current_price_manager
import external_order_guard as eog
from botcore import (
    _parse_bool_flag,
    are_close,
    bind_attr_call,
    exact_int,
    exact_nonneg_int,
    extract_order_id,
    extract_order_price,
    extract_timestamp_s,
    first_epoch_sec,
    first_pos_float,
    format_price_log,
    load_dotenv,
    normalize_epoch_sec,
    normalize_side,
    required_bool_env,
    required_env,
    required_float_env,
    required_int_env,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    safe_pos_int,
    split_csv,
    touch_heartbeat_file,
)
from cachepaths import cache_path, resolve_cachedb_filepath
from instrument_registry import single_symbol_for
from market_regime import MarketRegimeDecision
from order_executor import build_producer_intent_and_kwargs, build_producer_place_kwargs
from order_executor.policy import is_defer_wait_reason, is_terminal_filter_refusal
from order_guard import ISOLATED_LOT_HOLD_SEC, LOT_DUST_RATIO, lot_book
from order_lifecycle import (
    StrategyExecutorLifecycleApi,
    TrackedOrderLifecycle,
    propagate_submission_refusal,
)
from order_retry import resolve_accepted_order
from providers.order_id_context import extract_client_order_id
from providers.execution_audit import AuditedStrategyExecutor
from providers.market_api import api as mkt, resolve_symbol_provider_name
from providers.ssot_bridge import invoke_resolve_accepted_order
api = mkt
from providers.quantity import balance_cap_quantity, decide_quantity
from providers.ohlc_utils import ProviderError
from providers.order_status_ssot import STALE_ACCOUNT_CACHE_REASONS
from providers.strategy_executor import SubmissionRefused
from rtrade_pair_store import RTradePairStore, rtrade_client_order_id
from state_stores.rtrade_pairs_state import RtradePairsStateStore
from strategies.rtrade_pair import (
    OrderSnapshot as PairOrderSnapshot,
    OrderTicket as PairOrderTicket,
    PairCoordinator,
    PairPolicy,
)

_RTRADE_HEARTBEAT_PATH = cache_path("rtrade.heartbeat")
_RTRADE_HEARTBEAT_INTERVAL_SEC = 30.0
_RTRADE_STARTUP_RECOVERY_TIMEOUT_SEC = 120.0
_rtrade_heartbeat_lock = threading.Lock()
_rtrade_heartbeat_last = -math.inf


def _rtrade_monotonic_time() -> float:
    return time.monotonic()


def _touch_rtrade_heartbeat(*, force=False, now=None):
    """Publish actual coordinator progress independently from buffered stdout."""
    global _rtrade_heartbeat_last
    now_val = safe_float(now, default=None)
    now_m = _rtrade_monotonic_time() if now_val is None else now_val
    with _rtrade_heartbeat_lock:
        _rtrade_heartbeat_last = touch_heartbeat_file(
            resolve_cachedb_filepath(_RTRADE_HEARTBEAT_PATH),
            last_ts=_rtrade_heartbeat_last,
            interval_sec=_RTRADE_HEARTBEAT_INTERVAL_SEC,
            force=force,
            now=now_m,
        )


load_dotenv()

WAIT_FOR_ORDER = required_float_env("RTRADE_WAIT_FOR_ORDER_SEC")
RTRADE_NOTIONAL_USDC = required_float_env("RTRADE_NOTIONAL_USDC")
RTRADE_INITIAL_SPREAD_PCT = required_float_env("RTRADE_INITIAL_SPREAD_PCT")
RTRADE_BUY_NORMAL_HOURS = required_float_env("RTRADE_BUY_NORMAL_HOURS")
RTRADE_SELL_NORMAL_HOURS = required_float_env("RTRADE_SELL_NORMAL_HOURS")
RTRADE_FOLLOWUP_OFFSET_PCT = required_float_env("RTRADE_FOLLOWUP_OFFSET_PCT")
RTRADE_FOLLOWUP_HOURS = required_float_env("RTRADE_FOLLOWUP_HOURS")
RTRADE_FOLLOWUP_MARKET_FLIP_ENABLED = required_bool_env("RTRADE_FOLLOWUP_MARKET_FLIP_ENABLED")
RTRADE_BAD_DAY_TOLERANCE_PCT = required_float_env("RTRADE_BAD_DAY_TOLERANCE_PCT")
RTRADE_REQUOTE_TOLERANCE_PCT = required_float_env("RTRADE_REQUOTE_TOLERANCE_PCT")
RTRADE_BAD_DAY_MULTIPLIER = required_float_env("RTRADE_BAD_DAY_MULTIPLIER")
RTRADE_ZERO_EPSILON = required_float_env("RTRADE_ZERO_EPSILON")
RTRADE_MAX_FAILURES = required_int_env("RTRADE_MAX_FAILURES")

RTRADE_TREND_FILTER_ENABLED = required_bool_env("RTRADE_TREND_FILTER_ENABLED")
RTRADE_TREND_FILTER_K = required_float_env("RTRADE_TREND_FILTER_K")
RTRADE_TREND_WINDOW_SEC = required_float_env("RTRADE_TREND_WINDOW_SEC")
RTRADE_TREND_OHLC_FALLBACK_ENABLED = required_bool_env("RTRADE_TREND_OHLC_FALLBACK_ENABLED")
RTRADE_DYNAMIC_MARKET_EXIT_MODE = required_env("RTRADE_DYNAMIC_MARKET_EXIT_MODE").lower()
RTRADE_EMERGENCY_HARD_STOP_PCT = required_float_env("RTRADE_EMERGENCY_HARD_STOP_PCT")

RTRADE_PAIR_COORDINATOR_ENABLED = required_bool_env("RTRADE_PAIR_COORDINATOR_ENABLED")
RTRADE_PAIR_POLL_SEC = required_float_env("RTRADE_PAIR_POLL_SEC")
RTRADE_PAIR_MAX_ACTIVE_ROUNDS = required_int_env("RTRADE_PAIR_MAX_ACTIVE_ROUNDS")
RTRADE_PAIR_START_INTERVAL_SEC = required_float_env("RTRADE_PAIR_START_INTERVAL_SEC")
RTRADE_PAIR_DIRECTIONS = split_csv(required_env("RTRADE_PAIR_DIRECTIONS"), upper=True)
if not RTRADE_PAIR_DIRECTIONS or any(s not in {"BUY", "SELL"} for s in RTRADE_PAIR_DIRECTIONS):
    raise ValueError("RTRADE_PAIR_DIRECTIONS accepts only BUY,SELL")
RTRADE_INSUFFICIENT_FUNDS_BACKOFF_SEC = required_float_env("RTRADE_INSUFFICIENT_FUNDS_BACKOFF_SEC")
RTRADE_PLACE_FAILURE_BACKOFF_SEC = required_float_env("RTRADE_PLACE_FAILURE_BACKOFF_SEC")
RTRADE_INTENT_MISSING_CONFIRMATIONS = required_int_env("RTRADE_INTENT_MISSING_CONFIRMATIONS")
RTRADE_INTENT_RECOVERY_HORIZON_SEC = required_float_env("RTRADE_INTENT_RECOVERY_HORIZON_SEC")
RTRADE_FAST_FILL_RATIO = required_float_env("RTRADE_FAST_FILL_RATIO")
RTRADE_MIN_EDGE_PCT = required_float_env("RTRADE_MIN_EDGE_PCT")
RTRADE_SHOCK_HARD_STOP_PCT = required_float_env("RTRADE_SHOCK_HARD_STOP_PCT")
RTRADE_HARD_STOP_PCT = required_float_env("RTRADE_HARD_STOP_PCT")
RTRADE_BYPASS_PROFIT_GUARD = required_bool_env("RTRADE_BYPASS_PROFIT_GUARD")


def _validate_intent_recovery_config(
    missing_confirmations=RTRADE_INTENT_MISSING_CONFIRMATIONS,
    poll_sec=RTRADE_PAIR_POLL_SEC,
    horizon_sec=RTRADE_INTENT_RECOVERY_HORIZON_SEC,
):
    if type(missing_confirmations) is not int or missing_confirmations < 2:
        raise ValueError("RTRADE_INTENT_MISSING_CONFIRMATIONS must be an integer >= 2")
    poll = safe_pos_float(poll_sec, default=None)
    horizon = safe_pos_float(horizon_sec, default=None)
    if poll is None:
        raise ValueError("RTRADE_PAIR_POLL_SEC must be finite and positive")
    if horizon is None or horizon < poll * missing_confirmations:
        raise ValueError("RTRADE_INTENT_RECOVERY_HORIZON_SEC is too short")


_validate_intent_recovery_config()


def _build_rtrade_place_kwargs(
    *,
    venue: str,
    symbol: str,
    side: str,
    price,
    qty,
    is_forced: bool = False,
    crossing_allowed: bool = False,
    bypass_guards=None,
    intent_id=None,
    client_order_id=None,
    kind: str = "",
    motivation: str = "",
    hours=None,
    safeback_seconds=None,
    cancelorders: bool = False,
    allow_math_reference_sell=None,
    cache_permit=None,
    include_cache_permit: bool = False,
    outcome_context=None,
    extra=None,
) -> dict:
    """Build canonical rtrade placement kwargs from OrderIntent + ExecutionPolicy."""
    forced_flag = _parse_bool_flag(is_forced, False)
    extras: dict = {"cancelorders": _parse_bool_flag(cancelorders, False)}
    if hours is not None:
        extras["hours"] = hours
    if safeback_seconds is not None:
        extras["safeback_seconds"] = safeback_seconds
    if allow_math_reference_sell is not None:
        extras["allow_math_reference_sell"] = _parse_bool_flag(allow_math_reference_sell, False)
    if include_cache_permit or cache_permit is not None:
        extras["cache_permit"] = cache_permit
    if extra:
        extras.update(extra)
    return build_producer_place_kwargs(
        owner="rtrade",
        venue=venue,
        symbol=symbol,
        side=side,
        qty=qty,
        limit_price=price,
        reference_price=price,
        is_market=forced_flag,
        crossing_allowed=crossing_allowed,
        wait_for_trend=False,
        force=forced_flag,
        kind=kind,
        motivation=motivation,
        intent_id=intent_id,
        client_order_id=client_order_id,
        bypass_guards=bypass_guards,
        outcome_context=outcome_context,
        extra_kwargs=extras,
    )


class _IntentRecoveryPending(RuntimeError):
    """A persisted venue intent is not yet safe to submit or discard."""


def _preflight_with_sell_fail_open(symbol: str, side: str, fn):
    """Run ``fn()`` preflight, failing OPEN on stale account cache for SELL exits."""
    try:
        return fn()
    except SubmissionRefused as exc:
        if normalize_side(side) == "SELL" and exc.reason in STALE_ACCOUNT_CACHE_REASONS:
            print(f"[{symbol}] SELL preflight failing OPEN on {exc.reason} so exit is not trapped")
            return None
        raise


class _LivePairVenue:
    """Thin adapter between the pure coordinator and the current Binance venue."""

    def __init__(self, symbol, pair_store=None, *, recovery_clock=time.time):
        self.symbol = symbol
        self._last_place_failures = {}
        self._recovery_blocked_pairs = set()
        self.recovery_blocked = False
        self._recovery_clock = recovery_clock
        provider_name = mkt.provider_name_for(symbol)
        self.provider_name = provider_name
        self.executor = mkt.provider_by_name(provider_name)
        if self.executor is None:
            raise RuntimeError(f"provider executor unavailable for {symbol}")
        self.audited_executor = AuditedStrategyExecutor(self.executor, venue=provider_name)
        self.pair_store = pair_store
        _validate_intent_recovery_config()
        self.order_lifecycle = TrackedOrderLifecycle(
            StrategyExecutorLifecycleApi(self.executor),
            provider_name=provider_name,
            venue=provider_name,
            missing_confirmations=RTRADE_INTENT_MISSING_CONFIRMATIONS,
            retry_on_lookup_error=False,
            audit=self.audited_executor.audit if self.pair_store is not None else None,
        )

    def _set_pair_recovery_blocked(self, pair_id, blocked=True):
        pair_id = str(pair_id or "")
        blocked_flag = _parse_bool_flag(blocked, default=True)
        was_blocked = self.recovery_blocked
        prev_count = len(self._recovery_blocked_pairs)
        if pair_id:
            if blocked_flag:
                self._recovery_blocked_pairs.add(pair_id)
            else:
                self._recovery_blocked_pairs.discard(pair_id)
        self.recovery_blocked = bool(self._recovery_blocked_pairs)
        if self.recovery_blocked != was_blocked or len(self._recovery_blocked_pairs) != prev_count:
            sym = getattr(self, "symbol", "UNKNOWN")
            print(
                f"[{sym}] pair recovery state changed: pair={pair_id} blocked={blocked_flag} "
                f"-> total_blocked={len(self._recovery_blocked_pairs)} {list(self._recovery_blocked_pairs)}"
            )

    def _mark_recovery_pending(self, pair_id, side: str) -> None:
        if pair_id:
            self._set_pair_recovery_blocked(pair_id)
        self._last_place_failures[side] = f"{side.lower()}_recovery_pending"

    def _pair_record(self, pair_id):
        if self.pair_store is None:
            return None
        return next(
            (record for record in self.pair_store.active(self.symbol) if record.get("pair_id") == pair_id),
            None,
        )

    def pair_recovery_blocked(self, pair_id):
        return str(pair_id or "") in self._recovery_blocked_pairs

    @staticmethod
    def _pre_submit_refusal(intent):
        return (
            str(intent.get("submission_outcome") or "").lower() == "refused"
            or str(intent.get("submit_status") or "").lower() == "refused_before_submit"
        )

    def current_price(self):
        return mkt.get_current_price(self.symbol)

    def preflight_order(self, side, qty, price=None, *, market=False, kind=None):
        return _preflight_with_sell_fail_open(
            self.symbol,
            side,
            lambda: self.audited_executor.preflight_order(
                self.symbol, side, qty, price, market=_parse_bool_flag(market, default=False), kind=kind
            ),
        )

    @staticmethod
    def _intent_id(pair_id, side, kind):
        return f"rtrade:{pair_id}:{kind}:{str(side).lower()}"

    @staticmethod
    def _parse_bounded_revision(value, *, int_err: str, range_err: str | None = None) -> int:
        rev = exact_int(value, default=None)
        if rev is None:
            raise ValueError(int_err)
        if not 0 <= rev <= 1_000_000:
            raise ValueError(range_err or int_err)
        return rev

    @classmethod
    def _kind_for_revision(cls, prefix: str, revision, *, label: str) -> str:
        rev = cls._parse_bounded_revision(
            revision,
            int_err=f"{label} revision must be an integer",
            range_err=f"{label} revision must be between 0 and 1000000",
        )
        return prefix if rev == 0 else f"{prefix}_{rev}"

    def _persist_callback(self, pair_id, side, kind, requested_qty):
        if self.pair_store is None:
            return lambda _pending: None
        return lambda pending: self.pair_store.persist_intent(
            pair_id, side, kind, pending, symbol=self.symbol, start_side=side, qty=requested_qty
        )

    def _ticket_from_pending(self, pending, pair_id, *, status=None):
        order_id = extract_order_id(pending.get("order_id"), default=None)
        if not order_id:
            return None
        implied_px = 0.0
        if status is not None:
            fq = safe_pos_float(getattr(status, "filled_qty", None), default=None)
            fc = safe_pos_float(getattr(status, "cost", None), default=None)
            if fq is not None and fc is not None:
                implied_px = safe_pos_float(fc / fq, 0.0)
        ticket_price = (
            first_pos_float(
                pending.get("submitted_price"),
                pending.get("requested_price"),
                pending.get("price"),
                implied_px,
            )
            or safe_pos_float(self.current_price(), 0.0)
        )
        if ticket_price <= 0:
            raise _IntentRecoveryPending(
                f"intent {pending.get('kind')}:{pending.get('side')} has an order_id but no available reference price"
            )
        ticket_qty = first_pos_float(pending.get("submitted_qty"), pending.get("requested_qty"))
        if ticket_qty is None:
            raise _IntentRecoveryPending(
                f"intent {pending.get('kind')}:{pending.get('side')} has an order_id but no valid quantity"
            )
        kind = pending.get("kind")
        rev = PairCoordinator._intent_revision(kind, "limit")
        if rev is None:
            rev = PairCoordinator._intent_revision(kind, "hard_stop") or 0
        return PairOrderTicket(
            order_id=str(order_id),
            side=str(pending["side"]).upper(),
            price=ticket_price,
            qty=ticket_qty,
            pair_id=pair_id,
            revision=rev,
        )

    def _submit_limit_intent(self, side, price, qty, pair_id, *, attempt=1, cache_permit=None, revision=0):
        side = side.upper()
        hours = RTRADE_BUY_NORMAL_HOURS if side == "BUY" else RTRADE_SELL_NORMAL_HOURS
        store_kind = self._kind_for_revision("limit", revision, label="limit")
        client_id = rtrade_client_order_id(pair_id, side, store_kind)
        intent = self.order_lifecycle.new_intent(
            intent_id=self._intent_id(pair_id, side, store_kind),
            client_order_id=client_id, symbol=self.symbol, side=side,
            requested_qty=qty, requested_price=price, kind=store_kind,
            attempt=attempt, metadata={"pair_id": pair_id, "limit_revision": safe_nonneg_int(revision, default=0)},
        )
        persist = self._persist_callback(pair_id, side, store_kind, requested_qty=qty)
        outcome_context = {}
        venue_name = resolve_symbol_provider_name(
            self.symbol, market_api=mkt, explicit_venue=getattr(self, "provider_name", None), lowercase=True
        ) or ""

        def submit_once():
            if safe_pos_float(price, default=None) is None:
                outcome_context.update(accepted=False, state="refused", reason="invalid_price")
                raise SubmissionRefused("invalid_price")
            place_kw = _build_rtrade_place_kwargs(
                venue=venue_name,
                symbol=self.symbol,
                side=side,
                price=price,
                qty=qty,
                is_forced=False,
                bypass_guards={"G_PROF", "GLLM1"} if RTRADE_BYPASS_PROFIT_GUARD else {"GLLM1"},
                intent_id=intent.get("intent_id") if isinstance(intent, dict) else None,
                client_order_id=client_id,
                motivation="rtrade_pair_quote",
                hours=hours,
                cancelorders=False,
                allow_math_reference_sell=bool(RTRADE_BYPASS_PROFIT_GUARD and side == "SELL"),
                cache_permit=cache_permit,
                include_cache_permit=True,
                outcome_context=outcome_context,
            )
            response = mkt.place(self.symbol, side, price, qty, **place_kw)
            return propagate_submission_refusal(response, outcome_context)

        result = self.order_lifecycle.submit(intent, persist=persist, submit=submit_once)
        return self._ticket_from_pending(result.intent, pair_id), result.intent

    def _canonical_intent(self, record, stored):
        """Upgrade an old rtrade intent in memory without losing observations."""
        pending = dict(stored)
        side = str(pending.get("side") or record["start_side"]).upper()
        kind = str(pending.get("kind") or "limit")
        requested_qty = pending.get("requested_qty", pending.get("qty", record.get("qty")))
        requested_price = pending.get("requested_price", pending.get("price"))
        req_qty_f = safe_pos_float(requested_qty, default=None)
        if req_qty_f is None:
            raise ValueError(f"invalid requested_qty in rtrade intent {kind}:{side}")
        req_px_f = None if requested_price is None else safe_pos_float(requested_price, default=None)
        if requested_price is not None and req_px_f is None:
            raise ValueError(f"invalid requested_price in rtrade intent {kind}:{side}")
        created_f = first_epoch_sec(pending.get("created_at"), record.get("created_ts"), default=None)
        pending.update({
            "intent_id": pending.get("intent_id") or self._intent_id(record["pair_id"], side, kind),
            "client_order_id": pending["client_order_id"],
            "symbol": pending.get("symbol") or record["symbol"],
            "side": side,
            "kind": kind,
            "requested_qty": req_qty_f,
            "requested_price": req_px_f,
            "attempt": safe_pos_int(pending.get("attempt"), default=1),
            "created_at": created_f if created_f is not None else time.time(),
            "lookup_misses": safe_nonneg_int(pending.get("lookup_misses"), default=0),
            "pair_id": pending.get("pair_id") or record["pair_id"],
        })
        return pending

    def recover_intent(self, record, stored):
        """Recover one fsynced pair intent without guessing venue state."""
        pending = self._canonical_intent(record, stored)
        side, kind, pair_id = pending["side"], pending["kind"], record["pair_id"]
        persist_raw = self._persist_callback(pair_id, side, kind, requested_qty=pending["requested_qty"])
        now = safe_pos_float(self._recovery_clock(), default=None)
        if now is None:
            raise ValueError("rtrade recovery clock returned invalid time")
        if not pending.get("order_id"):
            def _pending_ts(field: str, err_label: str) -> float | None:
                raw_v = pending.get(field)
                if raw_v is None:
                    return None
                val_f = safe_float(raw_v, default=None)
                if val_f is None:
                    raise ValueError(f"{kind}:{side} has invalid {err_label}")
                return val_f

            r_started = _pending_ts("recovery_started_at", "recovery timing")
            if r_started is not None and r_started > now + 60.0:
                r_started = now
                pending["recovery_started_at"] = now
            rec_state = pending.get("recovery_state")
            terminal_state = rec_state in {"absence_confirmed_no_reuse", "horizon_exhausted"}
            newly_exhausted = (
                not terminal_state
                and r_started is not None
                and max(0.0, now - r_started) >= RTRADE_INTENT_RECOVERY_HORIZON_SEC
            )
            if terminal_state or newly_exhausted:
                if newly_exhausted:
                    rec_state = "horizon_exhausted"
                    pending.update(recovery_state=rec_state, recovery_horizon_exhausted_at=now)
                persist_raw(pending)
                raise _IntentRecoveryPending(
                    f"{kind}:{side} {'recovery horizon is exhausted' if newly_exhausted else 'requires manual reconciliation'}"
                )
            n_rec = _pending_ts("next_recovery_at", "next recovery time")
            if n_rec is not None:
                max_next_delay = max(RTRADE_PAIR_POLL_SEC, 1.0) + 60.0
                if n_rec > now + max_next_delay:
                    pending["next_recovery_at"] = now
                elif now < n_rec:
                    raise _IntentRecoveryPending(f"{kind}:{side} reconciliation is not due yet")

        retained = dict(pending)

        def persist(value):
            nonlocal retained
            if value is None:
                retained.update({
                    "recovery_state": "absence_confirmed_no_reuse",
                    "absence_confirmed_at": now,
                    "last_recovery_lookup_at": now,
                    "next_recovery_at": now + RTRADE_PAIR_POLL_SEC,
                })
                persist_raw(dict(retained))
                return
            retained = dict(value)
            if retained.get("order_id"):
                for field in (
                    "lookup_error", "recovery_state", "recovery_started_at",
                    "last_recovery_lookup_at", "next_recovery_at",
                    "absence_confirmed_at", "recovery_horizon_exhausted_at",
                ):
                    retained.pop(field, None)
            elif "lookup_error" in retained or safe_nonneg_int(retained.get("lookup_misses"), default=0) > 0:
                retained.setdefault("recovery_started_at", now)
                retained["last_recovery_lookup_at"] = now
                retained["next_recovery_at"] = now + RTRADE_PAIR_POLL_SEC
            persist_raw(dict(retained))

        persist_raw(pending)
        result = self.order_lifecycle.reconcile(pending, persist=persist)
        if result.outcome == "absent":
            raise _IntentRecoveryPending(f"{kind}:{side} absence is confirmed; client-ID reuse is blocked")
        if not result.intent.get("order_id"):
            raise _IntentRecoveryPending(f"{kind}:{side} intent is ambiguous; lookup/status is unavailable")
        if result.status is None:
            raise _IntentRecoveryPending(f"intent {kind}:{side} has an order_id but no available status")

        ticket = self._ticket_from_pending(result.intent, pair_id, status=result.status)
        snapshot = PairOrderSnapshot(
            status=result.status.status,
            filled_qty=result.status.filled_qty,
            cost=result.status.cost,
            fee=result.status.fee,
        )
        return ticket, snapshot

    def _discard_if_pre_submit_refusal(self, pair_id, pending: dict) -> bool:
        if self._pre_submit_refusal(pending):
            self.pair_store.persist_intent(
                pair_id, pending["side"], pending["kind"], None, symbol=self.symbol
            )
            return True
        return False

    def recover_pair_intents(self, pair_id):
        """Reconcile every persisted intent for one active coordinator tick."""
        record = self._pair_record(pair_id)
        if record is None:
            self._set_pair_recovery_blocked(pair_id)
            raise _IntentRecoveryPending(f"pair={pair_id}: persisted recovery record is unavailable")
        recovered = []
        pending_recovery = False
        for stored in list(dict(record.get("intents") or {}).values()):
            pending = self._canonical_intent(record, stored)
            if self._discard_if_pre_submit_refusal(pair_id, pending):
                continue
            try:
                item = self.recover_intent(record, pending)
            except _IntentRecoveryPending:
                pending_recovery = True
                continue
            if item is not None:
                ticket, snapshot = item
                recovered.append((ticket, snapshot, pending["kind"]))
        self._set_pair_recovery_blocked(pair_id, pending_recovery)
        return recovered

    def merge_checkpoint_intents(self, record, state):
        """Merge fsynced intents that raced ahead of a coordinator checkpoint."""
        merged = dict(state or {})
        tickets = [dict(ticket) for ticket in merged.get("tickets", [])]
        snapshots = {str(oid): dict(snap) for oid, snap in dict(merged.get("snapshots") or {}).items()}
        represented = {str(t.get("order_id")) for t in tickets if t.get("order_id") is not None}
        limit_revisions = {"BUY": 0, "SELL": 0}
        for side, value in dict(merged.get("limit_revisions") or {}).items():
            side_u = str(side).upper()
            if side_u in limit_revisions:
                limit_revisions[side_u] = self._parse_bounded_revision(
                    0 if value is None else value, int_err=f"invalid {side_u} limit revision: {value!r}"
                )
        raw_hs_rev = merged.get("hard_stop_revision", 0)
        hard_stop_revision = self._parse_bounded_revision(
            0 if raw_hs_rev is None else raw_hs_rev, int_err=f"invalid hard-stop revision: {raw_hs_rev!r}"
        )
        best_stop_revision = hard_stop_revision if merged.get("stop_order_id") is not None else -1
        recovery_pending = False
        pending_hard_stop = False

        for stored in dict(record.get("intents") or {}).values():
            pending = self._canonical_intent(record, stored)
            side, kind = pending["side"], pending["kind"]
            limit_revision = PairCoordinator._intent_revision(kind, "limit")
            stop_revision = PairCoordinator._intent_revision(kind, "hard_stop")
            if limit_revision is not None:
                limit_revisions[side] = max(limit_revisions[side], limit_revision)
            if stop_revision is not None:
                hard_stop_revision = max(hard_stop_revision, stop_revision)
            if self._discard_if_pre_submit_refusal(record["pair_id"], pending):
                continue

            order_id = pending.get("order_id")
            if order_id is not None and str(order_id) in represented:
                represented_revision = limit_revision if limit_revision is not None else stop_revision
                if represented_revision is not None:
                    for ticket in tickets:
                        if str(ticket.get("order_id")) == str(order_id):
                            ticket["revision"] = represented_revision
                            break
                if stop_revision is not None and stop_revision >= best_stop_revision:
                    best_stop_revision = stop_revision
                    merged["stop_order_id"] = str(order_id)
                    merged["phase"] = "stopping"
                continue

            try:
                recovered = self.recover_intent(record, pending)
            except _IntentRecoveryPending as exc:
                recovery_pending = True
                pending_hard_stop = pending_hard_stop or stop_revision is not None
                merged["reason"] = f"intent_recovery_pending:{exc}"
                continue
            if recovered is None:
                continue
            ticket, snapshot = recovered
            order_id = str(ticket.order_id)
            if order_id not in represented:
                ticket.active = snapshot.status not in {"closed", "canceled", "expired"}
                tickets.append(vars(ticket).copy())
                represented.add(order_id)
            snapshots[order_id] = vars(snapshot).copy()
            if stop_revision is not None and stop_revision >= best_stop_revision:
                best_stop_revision = stop_revision
                merged["stop_order_id"] = order_id
                merged["phase"] = "stopping"
                merged["hard_stop_reason"] = merged.get("hard_stop_reason") or "inventory_hard_stop"

        merged.update({
            "tickets": tickets,
            "snapshots": snapshots,
            "limit_revisions": limit_revisions,
            "hard_stop_revision": hard_stop_revision,
        })
        if recovery_pending:
            merged["phase"] = "hard_stop_recovery" if pending_hard_stop else "startup_recovery"
            merged["recovery_pending"] = True
            self._set_pair_recovery_blocked(record["pair_id"])
        else:
            merged.pop("recovery_pending", None)
            self._set_pair_recovery_blocked(record["pair_id"], False)
        return merged

    def _check_reconciled_existing_intent(self, pair_id, side: str, store_kind: str, *, require_pair_id: bool = False):
        self._last_place_failures.pop(side, None)
        if require_pair_id and not pair_id:
            return False, None
        record = self._pair_record(pair_id) if self.pair_store is not None else None
        stored = record.get("intents", {}).get(f"{store_kind}:{side}") if record else None
        if stored is None:
            return False, None
        if self._pre_submit_refusal(stored):
            self.pair_store.persist_intent(pair_id, side, store_kind, None, symbol=self.symbol)
            return False, None
        try:
            ticket, _snapshot = self.recover_intent(record, stored)
        except _IntentRecoveryPending:
            self._set_pair_recovery_blocked(pair_id)
            self._last_place_failures[side] = f"{side.lower()}_recovery_pending"
            return True, None
        self._set_pair_recovery_blocked(pair_id, False)
        return True, ticket

    def place_limit(self, side, price, qty, pair_id, *, cache_permit=None, revision=0):
        side = side.upper()
        store_kind = self._kind_for_revision("limit", revision, label="limit")
        handled, existing_ticket = self._check_reconciled_existing_intent(pair_id, side, store_kind)
        if handled:
            return existing_ticket
        available_qty, required_asset = balance_cap_quantity(self.executor.free_balance, self.symbol, side, price)
        if required_asset and available_qty is not None and safe_nonneg_float(available_qty, 0.0) <= 1e-12:
            self._last_place_failures[side] = f"{side.lower()}_insufficient_funds:{required_asset}"
            print(f"[{self.symbol}] {side} insufficient funds: available=0.00000000 {required_asset}")
            return None
        ticket, _pending = self._submit_limit_intent(
            side, price, qty, pair_id, cache_permit=cache_permit, revision=revision
        )
        refusal = _pending.get("refusal_reason")
        if ticket is None and refusal:
            if refusal in {"insufficient_funds", "balance_unavailable"} or (
                (refusal == "below_min_notional" or is_terminal_filter_refusal(refusal))
                and available_qty is not None
                and safe_nonneg_float(available_qty, 0.0) < safe_nonneg_float(qty, 0.0)
            ):
                self._last_place_failures[side] = f"{side.lower()}_insufficient_funds:{required_asset or 'UNKNOWN'}"
            return None
        if ticket is None and self.pair_store is not None:
            self._mark_recovery_pending(pair_id, side)
        elif ticket is not None:
            self._set_pair_recovery_blocked(pair_id, False)
        return ticket

    def last_place_failure_reason(self, side):
        return self._last_place_failures.get(side.upper())

    def market_exit_allowed(self, exposure_side, loss_fraction, reason):
        """Decide whether a normal hard stop has trend confirmation for MARKET."""
        emergency = loss_fraction >= RTRADE_EMERGENCY_HARD_STOP_PCT
        decision = _market_regime_decision(self.symbol)
        justified = decision.adverse_to(exposure_side) or emergency
        print(
            f"[{self.symbol}] dynamic-market-exit mode={RTRADE_DYNAMIC_MARKET_EXIT_MODE} "
            f"exposure={exposure_side} regime={decision.regime} "
            f"strength={decision.strength} signal_reason={decision.reason} "
            f"loss={loss_fraction:.4%} emergency={emergency} "
            f"would_market={justified} reason={reason}"
        )
        if RTRADE_DYNAMIC_MARKET_EXIT_MODE == "emergency_only":
            return emergency
        if RTRADE_DYNAMIC_MARKET_EXIT_MODE in {"off", "shadow"}:
            return True
        return justified

    def _update_stored_intent(self, pair_id, side: str, store_kind: str, **updates) -> None:
        record = self._pair_record(pair_id)
        stored = None if record is None else record.get("intents", {}).get(f"{store_kind}:{side}")
        if stored is not None:
            pending = self._canonical_intent(record, stored)
            pending.update(updates)
            self.pair_store.persist_intent(pair_id, side, store_kind, pending, symbol=self.symbol)

    def place_market_exit(self, side, qty, reason, pair_id=None, *, cache_permit=None, revision=0):
        """Place a spot market exit reserved for reducing hard-stop exposure."""
        side, store_kind = side.upper(), self._kind_for_revision("hard_stop", revision, label="hard-stop")
        revision = exact_nonneg_int(store_kind.removeprefix("hard_stop_"), default=0) if store_kind != "hard_stop" else 0
        handled, existing_ticket = self._check_reconciled_existing_intent(
            pair_id, side, store_kind, require_pair_id=True
        )
        if handled:
            return existing_ticket

        def _hard_stop_abort(msg: str):
            print(f"[{self.symbol}] {side} hard-stop {msg}")
            return None

        price = safe_pos_float(self.current_price(), 0.0)
        if price <= 0:
            return _hard_stop_abort("BLOCKED: price unavailable")
        decision = decide_quantity(
            self.executor, self.symbol, side, price, qty,
            apply_policy=False, market=True, enforce_business_minimum=False,
        )
        final_qty = safe_pos_float(decision.final_qty, default=0.0) or 0.0
        if final_qty <= 0:
            return _hard_stop_abort(f"BLOCKED: {decision.refuse_reason} asset={decision.balance_asset}")
        precision = self.audited_executor.pair_precision(self.symbol)
        if precision is not None:
            vol_dec = safe_nonneg_int(getattr(precision, "volume_decimals", None), default=None)
            if vol_dec is not None:
                quantum = Decimal(1).scaleb(-vol_dec)
                final_qty = safe_nonneg_float(Decimal(str(final_qty)).quantize(quantum, rounding=ROUND_DOWN), 0.0)
            min_qty = safe_nonneg_float(getattr(precision, "order_min", None), default=0.0) or 0.0
            if final_qty <= 0 or final_qty < min_qty:
                return _hard_stop_abort(f"BLOCKED: qty {final_qty} below the minimum {precision.order_min}")
        kind = f"rtrade:{reason}:{pair_id or 'unknown-pair'}:revision:{revision}"
        intent_id = f"rtrade-{pair_id or 'unknown'}-{reason}-{side.lower()}-r{revision}"
        client_id = rtrade_client_order_id(pair_id or "unknown", side, store_kind)
        venue_name = resolve_symbol_provider_name(
            self.symbol,
            market_api=mkt,
            explicit_venue=getattr(self.executor, "name", None),
            fallback="default",
            lowercase=True,
        ) or "default"
        exit_intent, exit_kw = build_producer_intent_and_kwargs(
            owner="rtrade",
            venue=venue_name,
            symbol=self.symbol,
            side=side,
            qty=final_qty,
            reference_price=price,
            is_market=True,
            crossing_allowed=True,
            force=True,
            intent_id=intent_id,
            client_order_id=client_id,
            kind=kind,
        )
        replacement_after_cancel = cache_permit is not None
        if cache_permit is None:
            cache_permit = self.preflight_order(side, final_qty, price=None, market=True, kind=kind)
        if self.pair_store is not None and pair_id:
            self.pair_store.intent(pair_id, side, price, final_qty, client_id, kind=store_kind, symbol=self.symbol)
        supports_po_fn = getattr(self.executor, "supports_post_only", None)
        pass_post_only = (
            exit_kw["post_only"]
            if callable(supports_po_fn) and _parse_bool_flag(supports_po_fn(), False)
            else None
        )
        try:
            order_id = self.audited_executor.submit_order_with_intent(
                exit_intent.intent_id, self.symbol, exit_intent.side, final_qty, price=None,
                market=True, kind=exit_kw["kind"], reference_price=price,
                client_order_id=exit_kw["client_order_id"], cache_permit=cache_permit,
                post_only=pass_post_only,
            )
        except SubmissionRefused as exc:
            if self.pair_store is not None and pair_id:
                if not replacement_after_cancel:
                    self.pair_store.persist_intent(pair_id, side, store_kind, None, symbol=self.symbol)
                else:
                    self._update_stored_intent(
                        pair_id, side, store_kind,
                        submission_outcome="refused",
                        submit_status="refused_before_submit",
                        refusal_reason=exc.reason,
                    )
            raise
        except ProviderError as exc:
            if self.pair_store is not None and pair_id:
                self._update_stored_intent(
                    pair_id, side, store_kind,
                    submission_outcome="unknown",
                    submit_error=f"{exc.__class__.__name__}: {exc}",
                )
                self._mark_recovery_pending(pair_id, side)
            return _hard_stop_abort("response is ambiguous; the persisted client ID must be reconciled")
        clean_oid = extract_order_id(order_id, default=None)
        if not clean_oid:
            if self.pair_store is not None and pair_id:
                self._mark_recovery_pending(pair_id, side)
            return None
        ticket = PairOrderTicket(
            order_id=clean_oid, side=side, price=price, qty=final_qty, pair_id=pair_id, revision=revision
        )
        if self.pair_store is not None and pair_id:
            self.pair_store.accepted(pair_id, side, ticket.order_id, kind=store_kind)
            self._set_pair_recovery_blocked(pair_id, False)
        return ticket

    def order_status(self, order_id):
        status = self.executor.order_status(self.symbol, str(order_id))
        return PairOrderSnapshot(
            status=status.status, filled_qty=status.filled_qty, cost=status.cost, fee=status.fee
        )

    def cancel(self, order_id):
        try:
            self.executor.cancel_order(self.symbol, str(order_id))
            return True
        except Exception as exc:  # noqa: BLE001 -- the coordinator decides how to fail closed.
            print(f"[{self.symbol}] pair cancel {order_id} failed: {exc}")
            return False


def _trend_too_strong(symbol):
    """Return whether the regime should keep the spread bot idle (fail-closed on unknown/directional)."""
    if not RTRADE_TREND_FILTER_ENABLED:
        return False
    decision = _market_regime_decision(symbol)
    stand_aside = decision.directional or decision.regime == "unknown"
    if stand_aside:
        print(
            f"[{symbol}] rtrade STANDING ASIDE: regime {decision.regime} "
            f"strength={decision.strength} reason={decision.reason} window={RTRADE_TREND_WINDOW_SEC:.0f}s"
        )
    return stand_aside


def _effective_trend_filter_k(snapshot) -> float:
    """Scale RTRADE_TREND_FILTER_K by sqrt(10 / m) for dense multi-step dynamic windows."""
    base_k = safe_pos_float(RTRADE_TREND_FILTER_K, 0.0) or 0.0
    if not isinstance(snapshot, dict):
        return base_k
    n_f = safe_float(snapshot.get("n_samples"), default=None)
    return base_k * math.sqrt(10.0 / (n_f - 1.0)) if (n_f is not None and n_f - 1.0 > 10.0) else base_k


def _market_regime_decision(symbol) -> MarketRegimeDecision:
    """Adapt the existing cache source to the provider-neutral regime evaluator."""
    dyn, allow_fb = None, False
    if RTRADE_TREND_FILTER_ENABLED:
        allow_fb = RTRADE_TREND_OHLC_FALLBACK_ENABLED
        try:
            dyn = cm.get_short_trend_manager().get_short_trend_for_window(symbol, RTRADE_TREND_WINDOW_SEC)
        except Exception:
            dyn = None
    return mkt.market_regime(
        symbol,
        horizon="short",
        snapshot=dyn or {},
        snapshot_source="cache24_dynamic",
        strength_threshold=_effective_trend_filter_k(dyn),
        allow_fallback=allow_fb,
    )


def _is_gi_whale_enforced(bypass_guards=None, *, symbol: str | None = None, venue: str | None = None) -> bool:
    """Return True if GI_WHALE is actively enforced and not bypassed in order_guard.conf."""
    eff_venue = resolve_symbol_provider_name(
        symbol, market_api=mkt, explicit_venue=venue, fallback="binance", lowercase=True
    )
    return sys.modules.get("external_order_guard", eog).is_gi_whale_enforced(bypass_guards, venue=eff_venue)


_ORIG_IS_GI_WHALE_ENFORCED = _is_gi_whale_enforced


def _resolve_whale_guard_venue_and_enforced(
    symbol: str, bypass_guards=None, venue: str | None = None
) -> tuple[str, bool]:
    eff_venue = resolve_symbol_provider_name(
        symbol, market_api=mkt, explicit_venue=venue, fallback="binance", lowercase=True
    )
    enforced = (
        _is_gi_whale_enforced(bypass_guards, venue=eff_venue)
        if _is_gi_whale_enforced is _ORIG_IS_GI_WHALE_ENFORCED
        else _is_gi_whale_enforced(bypass_guards)
    )
    return eff_venue, enforced


def _whale_flow_blocks_side(symbol: str, side: str, *, bypass_guards=None, venue: str | None = None) -> tuple[bool, str]:
    """Check if whale taker flow or OI divergence conflicts with initiating an rtrade round."""
    eff_venue, enforced = _resolve_whale_guard_venue_and_enforced(symbol, bypass_guards, venue)
    return sys.modules.get("external_order_guard", eog).evaluate_whale_spread_flow(
        symbol, side, bypass_guards=bypass_guards, enforced=enforced, venue=eff_venue
    )


def _effective_adjustment_fraction(symbol: str, base_adjustment: float, *, bypass_guards=None, venue: str | None = None) -> float:
    """Widen grid quote adjustment when moderate taker flow pressure exists."""
    eff_venue, enforced = _resolve_whale_guard_venue_and_enforced(symbol, bypass_guards, venue)
    return sys.modules.get("external_order_guard", eog).resolve_whale_spread_adjustment(
        symbol, base_adjustment, bypass_guards=bypass_guards, enforced=enforced, venue=eff_venue
    )


def _order_status(symbol, order_id):
    """Provider-neutral order status for the legacy loop; None when it cannot be read."""
    if not order_id:
        return None
    try:
        return mkt.order_status(symbol, str(order_id))
    except Exception as exc:
        print(f"[{symbol}] order status {order_id} unavailable: {exc}")
        return None


def _order_fully_filled(symbol, order_id):
    status = _order_status(symbol, order_id)
    return bool(status is not None and status.fully_filled)


def _order_still_resting(symbol, order_id):
    status = _order_status(symbol, order_id)
    return bool(status is not None and not status.terminal)


def _preflight_routed_order(symbol, side, qty, price=None, *, market=False, kind=None):
    provider_name = mkt.provider_name_for(symbol)
    executor = mkt.provider_by_name(provider_name)
    if executor is None:
        raise RuntimeError(f"provider executor unavailable for {symbol}")
    preflight = getattr(executor, "preflight_order", None)
    if not callable(preflight):
        raise RuntimeError(f"{provider_name} preflight unavailable for {symbol}")
    return _preflight_with_sell_fail_open(
        symbol, side, lambda: preflight(symbol, side, qty, price, market=market, kind=kind)
    )


def _cancel_order_confirmed(symbol, order_id):
    cancel_error = None
    try:
        mkt.cancel_order(symbol, str(order_id))
    except Exception as exc:
        cancel_error = exc
        print(f"[{symbol}] order cancel {order_id} unconfirmed: {exc}")
    try:
        status = mkt.order_status(symbol, str(order_id))
    except Exception as exc:
        print(f"[{symbol}] final order status {order_id} unavailable: {exc}")
        return None
    if not status.terminal:
        detail = f" after cancel error {cancel_error}" if cancel_error else ""
        print(f"[{symbol}] order {order_id} remains active{detail}; replacement deferred")
        return None
    try:
        invoke_resolve_accepted_order(
            resolve_accepted_order, symbol, order_id, provider_name=mkt.provider_name_for(symbol)
        )
    except Exception:
        pass
    return status


def _place_failure_backoff(reason):
    """Return ``(side, seconds)`` for a terminal placement failure."""
    reason = str(reason or "").strip().lower()
    marker = "_insufficient_funds:"
    if marker in reason:
        side = reason.split(marker, 1)[0].upper()
        if side in {"BUY", "SELL"}:
            return side, RTRADE_INSUFFICIENT_FUNDS_BACKOFF_SEC
    suffix = "_place_failed"
    if reason.endswith(suffix):
        side = reason[:-len(suffix)].upper()
        if side in {"BUY", "SELL"}:
            return side, RTRADE_PLACE_FAILURE_BACKOFF_SEC
    return None, 0.0


def _followup_exit_price(symbol, side, fill_ref_price):
    """Exit price of a filled entry: RTRADE_FOLLOWUP_OFFSET_PCT in profit from the fill, never through the market."""
    current_price = safe_pos_float(api.get_current_price(symbol), 0.0)
    fill_ref_price = safe_pos_float(fill_ref_price, 0.0) or current_price
    if current_price <= 0:
        current_price = fill_ref_price
    side_u = str(side).upper()
    if side_u == "SELL":
        return round(max(current_price, fill_ref_price * (1 + RTRADE_FOLLOWUP_OFFSET_PCT)), 4)
    if side_u == "BUY":
        return round(min(current_price, fill_ref_price * (1 - RTRADE_FOLLOWUP_OFFSET_PCT)), 4)
    raise ValueError(f"Invalid side: {side}")


def _log_followup_patient_limit(symbol, su: str, detail: str) -> bool:
    print(f"[{symbol}] follow-up {su}: {detail}")
    return False


def _followup_force(symbol, side):
    """Choose MARKET force for a post-fill flip only when trend is not adverse."""
    su = (side or "").upper()
    if not RTRADE_FOLLOWUP_MARKET_FLIP_ENABLED:
        return _log_followup_patient_limit(
            symbol, su, "market flip disabled -> use a patient limit, NOT a market order"
        )
    if not RTRADE_TREND_FILTER_ENABLED:
        return True
    decision = _market_regime_decision(symbol)
    if decision.regime == "unknown":
        return _log_followup_patient_limit(
            symbol, su, "trend data unavailable -> patient limit, NOT a market order"
        )
    if not decision.directional:
        return True
    if decision.adverse_to("LONG" if su == "SELL" else "SOLD"):
        return _log_followup_patient_limit(
            symbol, su, f"adverse {decision.regime} regime -> use a patient limit, NOT a market order"
        )
    return True


_TERMINAL_QTY_OR_LIMIT_REFUSALS = frozenset({
    "qty_zero_after_weight", "qty_zero_after_policy", "symbol_cap", "below_min_notional",
    "insufficient_funds", "balance_unavailable", "medium_trend_qty_zero", "daily_limit",
})

_TERMINAL_UNFILLED_REFUSALS = _TERMINAL_QTY_OR_LIMIT_REFUSALS | frozenset({
    "profit_guard", "intelligence_guard", "defer_wait", "trend_deferred", "medium_trend_deferred", "aborted_by_caller",
})


class TradingBot:
    _exit = None  # The resting exit of a filled entry: order_id, qty, price, entry_ts (see _place_exit).

    def __init__(self, symbol, qty, DEFAULT_ADJUSTMENT_PERCENT):
        self.symbol = symbol
        self.qty = qty
        current_price = safe_pos_float(api.get_current_price(symbol), 0.0)
        try:
            last_buy = safe_pos_float(mkt.latest_fill_price(symbol, "BUY", RTRADE_BUY_NORMAL_HOURS * 3600.0), 0.0)
            last_sell = safe_pos_float(mkt.latest_fill_price(symbol, "SELL", RTRADE_SELL_NORMAL_HOURS * 3600.0), 0.0)
        except Exception:
            last_buy = last_sell = 0.0
        self.filled_buy_price = round(
            last_buy if last_buy > 0 else current_price * (1 - RTRADE_INITIAL_SPREAD_PCT), 4
        )
        self.filled_sell_price = round(
            last_sell if last_sell > 0 else current_price * (1 + RTRADE_INITIAL_SPREAD_PCT), 4
        )
        self.buy_filled = False
        self.sell_filled = False
        self.DEFAULT_ADJUSTMENT_PERCENT = DEFAULT_ADJUSTMENT_PERCENT
        self.lock = threading.RLock()
        self._needs_startup_reconcile = True

    @property
    def is_buy_filled(self):
        with self.lock:
            return self.buy_filled

    @property
    def is_sell_filled(self):
        with self.lock:
            return self.sell_filled

    def mark_buy_filled(self, filled_buy_price=None):
        with self.lock:
            self.buy_filled, self.sell_filled = True, False
            if filled_buy_price:
                self.filled_buy_price = filled_buy_price
            return self.filled_buy_price

    def mark_sell_filled(self, filled_sell_price=None):
        with self.lock:
            self.buy_filled, self.sell_filled = False, True
            if filled_sell_price:
                self.filled_sell_price = filled_sell_price
            return self.filled_sell_price

    def _get_pair_cond(self):
        cond = getattr(self, "_pair_precheck_cond", None)
        if cond is None:
            cond = threading.Condition(threading.RLock())
            self._pair_precheck_cond = cond
        return cond

    def _finish_side_precheck(self, side, *, aborted=False):
        cond = self._get_pair_cond()
        with cond:
            if aborted:
                self._round_aborted = True
            pending = getattr(self, "_pair_precheck_pending", None)
            if isinstance(pending, set):
                pending.discard(side)
                if aborted:
                    pending.clear()
            cond.notify_all()

    # The exit of a filled entry skips the profit reference and, like the entry, the 24h quantity budget.
    _EXIT_BYPASS_GUARDS = ("G_PROF", "GLLM1", "G_QLIMIT1")

    def _place_exit(self, side: str, price, qty: float, *, market: bool = False, entry_ts=None,
                    bypass_guards=_EXIT_BYPASS_GUARDS):
        """Place the exit of a filled entry and remember it for the leg that follows it (``_follow_exit``)."""
        venue_name = resolve_symbol_provider_name(self.symbol, market_api=mkt, lowercase=True) or ""
        place_kw = _build_rtrade_place_kwargs(
            venue=venue_name,
            symbol=self.symbol,
            side=side,
            price=price,
            qty=qty,
            is_forced=market,
            bypass_guards=set(bypass_guards),
            kind="rtrade_followup",
            hours=RTRADE_FOLLOWUP_HOURS,
            cancelorders=True,
            extra={"allow_math_reference_sell": True} if side == "SELL" else {},
        )
        order = mkt.place(self.symbol, side, price, qty, **place_kw)
        with self.lock:
            self._exit = {
                "order_id": extract_order_id(order, default=None), "qty": qty, "price": price,
                "entry_ts": entry_ts or time.time(),
            }
        return order

    def _follow_exit(self, side: str, mark_filled):
        """Follow the exit of a filled entry until the lot is closed; return the exit price, None if it could not be.

        The exit rests at its profit target and is put back when something cancels it, a guard refuses it or a
        guard placed only part of it. A bot that preempts the exit restores it under a new order ID, so an open
        exit of this bot is followed before a new one is placed: two of them would sell the lot twice.
        Once RTRADE_FOLLOWUP_HOURS have passed since the entry fill, what is left is closed at market past
        every guard, at a loss if that is where the price is. Until then the lot stays this bot's only one.
        That close has its moment (``ISOLATED_LOT_HOLD_SEC``): a lot that missed it is not sold at a loss any
        more. It joins the lots of the fleet, which sells it only in profit.
        """
        with self.lock:
            pending = dict(self._exit or {})
        order_id, price = pending.get("order_id"), pending.get("price")
        qty = safe_pos_float(pending.get("qty"), default=0.0) or 0.0
        dust = qty * LOT_DUST_RATIO
        entry_ts = safe_pos_float(pending.get("entry_ts"), default=None) or time.time()
        retry_at = 0.0
        while True:
            _touch_rtrade_heartbeat()
            now = time.time()
            overdue = now - entry_ts >= RTRADE_FOLLOWUP_HOURS * 3600.0
            missed = now - entry_ts >= ISOLATED_LOT_HOLD_SEC["rtrade"]
            if not order_id:
                # strict: a failed read raises, and the next round asks again. It is not "no exit is resting".
                resting = api.get_open_orders(side, self.symbol, strict=True, allowed_owners={"rtrade"})
                for order_id, order in resting.items():
                    price = extract_order_price(order, default=price)
                    print(f"[{self.symbol}] following the resting {side} exit {order_id} at {format_price_log(price)}")
                    break
            if order_id:
                status = _cancel_order_confirmed(self.symbol, order_id) if overdue else _order_status(self.symbol, order_id)
                if status is None or not status.terminal:
                    time.sleep(WAIT_FOR_ORDER)
                    continue
                qty = max(0.0, qty - status.filled_qty)
                if qty <= dust:
                    print(f"[{self.symbol}] {side} exit filled at {format_price_log(price)}")
                    result = mark_filled(price)
                    break
                order_id = None
                if not overdue:
                    retry_at = now + WAIT_FOR_ORDER  # Whoever cancelled it may be about to put it back.
            if missed:
                print(f"[{self.symbol}] {side} market close missed its time; leaving {qty} to the fleet, sold only in profit.")
                result = None
                break
            if now < retry_at and not overdue:
                time.sleep(WAIT_FOR_ORDER)
                continue
            if overdue:
                price = safe_pos_float(api.get_current_price(self.symbol), default=None) or price
                print(f"[{self.symbol}] {side} exit not filled in {RTRADE_FOLLOWUP_HOURS}h: closing {qty} at market")
            order = self._place_exit(
                side, price, qty, market=overdue, entry_ts=entry_ts,
                bypass_guards=("all",) if overdue else self._EXIT_BYPASS_GUARDS,
            )
            order_id = extract_order_id(order, default=None)
            if overdue and order is not None:
                result = mark_filled(price)
                break
            if order is None:  # Waited out in short steps: one long sleep read as a hang and the lot lost its exit.
                retry_at = now + RTRADE_PLACE_FAILURE_BACKOFF_SEC
            time.sleep(WAIT_FOR_ORDER)
        with self.lock:
            self._exit = None
        return result

    def _place_legacy_side_order(
        self, side: str, is_buy: bool, is_opp_filled, target_price: float, target_qty: float,
        normal_hours: float, submit_cache_permit, outcome_context: dict,
    ):
        if safe_pos_float(target_price, default=None) is None:
            outcome_context.update(accepted=False, state="refused", reason="invalid_price")
            return None
        venue_name = resolve_symbol_provider_name(self.symbol, market_api=mkt, lowercase=True) or ""
        extra_place_kwargs = {}
        if isinstance(getattr(self, "_pair_precheck_pending", None), set):
            def abort_fn():
                cond = self._get_pair_cond()
                with cond:
                    if is_opp_filled():
                        return False
                    if getattr(self, "_round_aborted", False):
                        return True
                    pending = getattr(self, "_pair_precheck_pending", None)
                    if isinstance(pending, set):
                        pending.discard(side)
                        cond.notify_all()
                        deadline = time.monotonic() + 10.0
                        while pending and not getattr(self, "_round_aborted", False) and not is_opp_filled():
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            cond.wait(timeout=remaining)
                    return bool(getattr(self, "_round_aborted", False) and not is_opp_filled())

            abort_fn.is_aborted = lambda: bool(getattr(self, "_round_aborted", False) and not is_opp_filled())
            extra_place_kwargs["abort_if"] = abort_fn
        if not is_buy:
            extra_place_kwargs["allow_math_reference_sell"] = bool(RTRADE_BYPASS_PROFIT_GUARD)
        place_kw = _build_rtrade_place_kwargs(
            venue=venue_name,
            symbol=self.symbol,
            side=side,
            price=target_price,
            qty=target_qty,
            is_forced=False,
            # One lot of RTRADE_NOTIONAL_USDC at a time is rtrade's own cash cap: the 24h quantity budget
            # (G_QLIMIT1) sizes neither the entry nor its exit (QUANTITY_POLICY_EXEMPT_BUY_BOTS).
            bypass_guards={"GLLM1", "G_QLIMIT1"} | ({"G_PROF"} if RTRADE_BYPASS_PROFIT_GUARD else set()),
            kind="rtrade_legacy_quote",
            hours=normal_hours,
            cancelorders=True,
            cache_permit=submit_cache_permit,
            include_cache_permit=True,
            outcome_context=outcome_context,
            extra=extra_place_kwargs,
        )
        return mkt.place(self.symbol, side, target_price, target_qty, **place_kw)

    def _repetitive_side_loop(self, side: str, current_price, filled_opp_price):
        is_buy = side == "BUY"
        opp_side = "SELL" if is_buy else "BUY"
        filled_attr = "filled_buy_price" if is_buy else "filled_sell_price"
        is_side_filled = (lambda: self.is_buy_filled) if is_buy else (lambda: self.is_sell_filled)
        is_opp_filled = (lambda: self.is_sell_filled) if is_buy else (lambda: self.is_buy_filled)
        mark_filled = self.mark_buy_filled if is_buy else self.mark_sell_filled
        normal_hours = RTRADE_BUY_NORMAL_HOURS if is_buy else RTRADE_SELL_NORMAL_HOURS
        sign = -1.0 if is_buy else 1.0

        adjustment_percent = self.DEFAULT_ADJUSTMENT_PERCENT
        failure_count = 1
        max_failures = RTRADE_MAX_FAILURES
        pending_cache_permit = pending_replacement_price = pending_replacement_qty = None
        cumulative_filled_qty = cumulative_cost = 0.0
        completed = False

        def _complete_followup(chunk_qty=0.0, chunk_price=0.0, msg=None):
            nonlocal completed
            if msg:
                print(f"[{self.symbol}] {msg}")
            add_qty = safe_nonneg_float(chunk_qty, default=0.0) or 0.0
            total_qty = round(cumulative_filled_qty + add_qty, 8)
            if total_qty <= 1e-12:
                return None
            px_chunk = safe_pos_float(chunk_price, default=0.0) or 0.0
            total_cost = cumulative_cost + add_qty * px_chunk
            fallback_px = px_chunk if px_chunk > 0 else (safe_pos_float(getattr(self, filled_attr, None), default=0.0) or 0.0)
            avg_px = round(total_cost / total_qty, 4) if total_cost > 0 else fallback_px
            setattr(self, filled_attr, avg_px)
            opp_price = _followup_exit_price(self.symbol, opp_side, avg_px)
            followup_forced = _parse_bool_flag(_followup_force(self.symbol, opp_side), False)
            if followup_forced or safe_pos_float(opp_price, default=None) is not None:
                self._place_exit(opp_side, opp_price, total_qty, market=followup_forced)
            completed = True
            return mark_filled(avg_px)

        def _filled_qty(order_id, requested):
            """What the venue filled of an entry; the pipeline may have placed less than rtrade asked for."""
            status = _order_status(self.symbol, order_id)
            return status.filled_qty if status is not None and status.filled_qty > 0 else requested

        try:
            while True:
                _touch_rtrade_heartbeat()
                if getattr(self, "_round_aborted", False) and not is_opp_filled():
                    return _complete_followup(msg=f"Aborting {side} loop because {opp_side} worker exited without fill.")
                if is_opp_filled():
                    completed = True
                    return self._follow_exit(side, mark_filled)
                if side not in RTRADE_PAIR_DIRECTIONS:  # An exit-only leg quotes nothing until the entry leg fills.
                    time.sleep(RTRADE_PAIR_POLL_SEC)
                    continue
                current_price = safe_pos_float(api.get_current_price(self.symbol), 0.0) or current_price
                current_price = safe_pos_float(current_price, 0.0) or safe_pos_float(filled_opp_price, 0.0)
                if current_price <= 0:
                    time.sleep(WAIT_FOR_ORDER)
                    if (failure_count := failure_count + 1) > max_failures:
                        return _complete_followup()
                    continue

                calculated_price = round(current_price * (1.0 + sign * adjustment_percent), 4)
                target_price = calculated_price if pending_replacement_price is None else pending_replacement_price
                target_qty = self.qty if pending_replacement_qty is None else pending_replacement_qty
                submit_cache_permit = pending_cache_permit
                pending_cache_permit = pending_replacement_price = pending_replacement_qty = None
                print(f"[{self.symbol}] {side} order initiated at {format_price_log(target_price)}; adjustment {adjustment_percent}%")

                if is_side_filled():
                    cur_filled_px = getattr(self, filled_attr)
                    print(f"[{self.symbol}] Ignore {side} order. It was previously filled at {format_price_log(cur_filled_px)}")
                    self._finish_side_precheck(side, aborted=False)
                    completed = True
                    return mark_filled(cur_filled_px)

                if getattr(self, "_round_aborted", False) and not is_opp_filled():
                    return _complete_followup(msg=f"Aborting {side} order placement because {opp_side} worker exited without fill.")

                outcome_context = {}
                try:
                    placed_order = self._place_legacy_side_order(
                        side, is_buy, is_opp_filled, target_price, target_qty,
                        normal_hours, submit_cache_permit, outcome_context,
                    )
                except Exception:
                    self._finish_side_precheck(side, aborted=not is_opp_filled())
                    raise

                if placed_order is None:
                    refusal_reason = outcome_context.get("reason")
                    is_defer_wait = is_defer_wait_reason(refusal_reason)
                    is_term_refusal = bool(refusal_reason) and (
                        refusal_reason in _TERMINAL_UNFILLED_REFUSALS
                        or is_defer_wait
                        or is_terminal_filter_refusal(refusal_reason)
                    )
                    self._finish_side_precheck(
                        side, aborted=bool(is_term_refusal and not is_opp_filled())
                    )
                    if refusal_reason in _TERMINAL_QTY_OR_LIMIT_REFUSALS or is_terminal_filter_refusal(refusal_reason):
                        return _complete_followup(msg=f"24h limit reached ({side}: {refusal_reason}) \u2014 exiting without retry")
                    if refusal_reason in {"profit_guard", "intelligence_guard"} and (is_buy or not is_opp_filled()):
                        return _complete_followup(msg=f"Blocked by guard ({side}: {refusal_reason}) \u2014 exiting without retry")
                    if (refusal_reason in {"trend_deferred", "medium_trend_deferred"} or is_defer_wait) and not is_opp_filled():
                        return _complete_followup(msg=f"Deferred by trend ({side}: {refusal_reason}) \u2014 exiting without retry")
                    if (refusal_reason == "aborted_by_caller" or getattr(self, "_round_aborted", False)) and not is_opp_filled():
                        return _complete_followup(msg=f"Aborting {side} loop because {opp_side} worker exited without fill.")
                    print(f"[{self.symbol}] Order {side} failed, retried {failure_count} times. Retrying again ...")
                    _touch_rtrade_heartbeat()
                    time.sleep(WAIT_FOR_ORDER)
                    failure_count += 1
                    if failure_count > max_failures:
                        return _complete_followup(msg=f"Order {side} failed {failure_count} times. Exiting.")
                    continue

                self._finish_side_precheck(side, aborted=False)
                failure_count = 1
                with self.lock:
                    self._round_placed_order = True

                order_id = (
                    placed_order["orderId"]
                    if isinstance(placed_order, dict) and "orderId" in placed_order
                    else extract_order_id(placed_order)
                )
                while True:
                    time.sleep(WAIT_FOR_ORDER)
                    extracted_px = extract_order_price(placed_order, default=0.0)
                    filled_px = round(safe_pos_float(extracted_px if extracted_px > 0 else target_price, 0.0) or 0.0, 4)
                    setattr(self, filled_attr, filled_px)

                    if _order_fully_filled(self.symbol, order_id):
                        print(f"[{self.symbol}] {side} order filled at {format_price_log(filled_px)}")
                        print(f"[{self.symbol}] Starting {opp_side} follow-up (1)")
                        return _complete_followup(_filled_qty(order_id, target_qty), filled_px)

                    current_price = safe_pos_float(api.get_current_price(self.symbol), 0.0) or current_price
                    bad_day = (
                        (current_price > filled_opp_price if is_buy else current_price < filled_opp_price)
                        and not are_close(current_price, filled_opp_price, RTRADE_BAD_DAY_TOLERANCE_PCT)
                    )
                    if bad_day:
                        print(f"[{self.symbol}] Bad day :-(. Trying {side} at current price {'-' if is_buy else '+'} x2 {format_price_log(current_price)}")
                        adjustment_percent = RTRADE_BAD_DAY_MULTIPLIER * self.DEFAULT_ADJUSTMENT_PERCENT
                    aborting_unfilled = getattr(self, "_round_aborted", False) and not is_opp_filled()
                    replacement_price = round(current_price * (1.0 + sign * adjustment_percent), 4)
                    if (
                        aborting_unfilled
                        or is_opp_filled()
                        or not are_close(target_price, replacement_price, RTRADE_REQUOTE_TOLERANCE_PCT)
                        or not _order_still_resting(self.symbol, order_id)
                    ):
                        break
                    # About the same quote: a cancel and a new order would only give up its place in the queue.
                    print(f"[{self.symbol}] {side} order {order_id} at {format_price_log(target_price)} stays, the new quote {format_price_log(replacement_price)} is within {RTRADE_REQUOTE_TOLERANCE_PCT}%")
                    _touch_rtrade_heartbeat()
                if not aborting_unfilled:
                    replacement_cache_permit = _preflight_routed_order(
                        self.symbol, side, target_qty, replacement_price, market=False, kind="rtrade_legacy_quote"
                    )
                else:
                    replacement_price = replacement_cache_permit = None

                final_status = _cancel_order_confirmed(self.symbol, order_id)
                if not final_status:
                    if _order_fully_filled(self.symbol, order_id):
                        print(f"[{self.symbol}] Cancel {side} order failed. Maybe it was filled :-)? Moving to {opp_side} ...")
                        print(f"[{self.symbol}] Starting {opp_side} follow-up (3)")
                        return _complete_followup(_filled_qty(order_id, target_qty), getattr(self, filled_attr))
                    print(f"[{self.symbol}] Cancel {side} order remains ambiguous; replacement is deferred.")
                    return None

                sub_f = safe_pos_float(target_qty, default=None)
                fill_f = safe_nonneg_float(getattr(final_status, "filled_qty", None), default=None)
                remaining_qty = (
                    None
                    if sub_f is None or fill_f is None or fill_f > sub_f + max(1e-12, sub_f * 1e-9)
                    else (0.0 if final_status.fully_filled else max(0.0, sub_f - fill_f))
                )
                if remaining_qty is None:
                    print(f"[{self.symbol}]", f"Invalid final {side} quantity; replacement deferred.")
                    return None
                if remaining_qty <= max(1e-12, target_qty * 1e-9):
                    print(f"[{self.symbol}] {side} filled during cancellation; moving to {opp_side}.")
                    return _complete_followup(fill_f or target_qty, getattr(self, filled_attr))
                step_filled = max(0.0, target_qty - remaining_qty)
                if step_filled > 1e-12:
                    cumulative_filled_qty += step_filled
                    cumulative_cost += step_filled * getattr(self, filled_attr)
                if aborting_unfilled or (getattr(self, "_round_aborted", False) and not is_opp_filled()):
                    return _complete_followup(msg=f"Aborting {side} loop after cancel because {opp_side} worker exited without fill.")
                pending_cache_permit = replacement_cache_permit
                pending_replacement_price = replacement_price
                pending_replacement_qty = remaining_qty
        finally:
            if not completed:
                cond = self._get_pair_cond()
                with cond:
                    self._round_aborted = True
                    pending = getattr(self, "_pair_precheck_pending", None)
                    if isinstance(pending, set):
                        pending.clear()
                    cond.notify_all()

    repetitive_buy = bind_attr_call("_repetitive_side_loop", "BUY")
    repetitive_sell = bind_attr_call("_repetitive_side_loop", "SELL")

    def _run_pair(self, executor, current_price):
        """Run both sides concurrently on the bot's persistent workers."""
        cond = self._get_pair_cond()
        with cond:
            self._round_placed_order = False
            self._round_aborted = False
            self._pair_precheck_pending = set(RTRADE_PAIR_DIRECTIONS)
        buy_future = executor.submit(self.repetitive_buy, current_price, self.filled_sell_price)
        sell_future = executor.submit(self.repetitive_sell, current_price, self.filled_buy_price)
        wait((buy_future, sell_future))
        return buy_future.result(), sell_future.result()

    @staticmethod
    def _clear_venue_blocked_pair(venue, pid):
        unblock = getattr(venue, "_set_pair_recovery_blocked", None)
        if callable(unblock):
            unblock(pid, False)

    def _adopt_pair_record(self, venue, pair_store, policy: PairPolicy, record, *, retry_label: str = ""):
        state = record.get("state")
        if not state:
            created_ts = normalize_epoch_sec(record.get("created_ts"), default=None)
            now_s = time.time()
            state = {
                "pair_id": record["pair_id"], "qty": record["qty"], "start_side": record["start_side"],
                "phase": "quoting", "reason": "recovered_by_client_order_id", "shock": False,
                "elapsed_sec": max(0.0, now_s - (created_ts if created_ts is not None else now_s)),
                "first_fill_elapsed_sec": None, "first_fill_side": None, "stop_order_id": None,
                "limit_revisions": {"BUY": 0, "SELL": 0}, "hard_stop_revision": 0,
                "hard_stop_reason": None, "tickets": [], "snapshots": {},
            }
        state = venue.merge_checkpoint_intents(record, state)
        intents = record.get("intents", {})
        all_exhausted = bool(intents) and all(
            isinstance(i, dict) and i.get("recovery_state") in {"absence_confirmed_no_reuse", "horizon_exhausted"}
            for i in intents.values()
        )
        if not state.get("tickets") and (
            all_exhausted or state.get("phase") not in {"startup_recovery", "hard_stop_recovery"}
        ):
            state["phase"] = "failed"
            state["reason"] = "recovery_horizon_exhausted" if all_exhausted else "recovery_intent_not_submitted"
            pair_store.checkpoint(record["pair_id"], state, terminal=True)
            self._clear_venue_blocked_pair(venue, record["pair_id"])
            print(
                f"[{self.symbol}] pair={record['pair_id']} recovery{retry_label}: "
                "exhausted intent or no tickets placed; closed as terminal"
            )
            return None
        pair_store.checkpoint(record["pair_id"], state, terminal=False)
        return PairCoordinator.from_state(venue, policy, state)

    def _cleanup_orphan_rt_orders(self, venue, pair_store) -> bool:
        known_client_ids = {
            intent.get("client_order_id")
            for rec in pair_store.active(self.symbol)
            for intent in (rec.get("intents") or {}).values()
            if isinstance(intent, dict) and intent.get("client_order_id")
        }
        orphan_orders = [
            order for order in venue.executor.open_orders(self.symbol)
            if isinstance(order, dict)
            and (coid := extract_client_order_id(order))
            and coid.startswith("RT_")
            and coid not in known_client_ids
        ]
        for order in orphan_orders:
            order_id = extract_order_id(order) or ""
            client_id = extract_client_order_id(order)
            try:
                venue.executor.cancel_order(self.symbol, order_id)
                print(f"[{self.symbol}] recovery: orphaned RT_ order cancelled order_id={order_id} client_id={client_id}")
            except Exception as exc:
                print(f"[{self.symbol}] recovery: cancel orphaned RT_ order {order_id} raised {exc}")
        if orphan_orders:
            remaining = {extract_order_id(order) for order in venue.executor.open_orders(self.symbol)}
            not_canceled = []
            for order in orphan_orders:
                oid = extract_order_id(order)
                if oid in remaining:
                    not_canceled.append(oid)
                elif oid:
                    try:
                        invoke_resolve_accepted_order(
                            resolve_accepted_order,
                            self.symbol,
                            oid,
                            provider_name=getattr(venue.executor, "name", None),
                        )
                    except Exception:
                        pass
            if not_canceled:
                print(f"[{self.symbol}] RECOVERY BLOCKED: unconfirmed cancellation for the RT_ orders {not_canceled}")
                return True
        return False

    def _build_pair_policy(self, adjustment_fraction: float) -> PairPolicy:
        return PairPolicy(
            adjustment_fraction=adjustment_fraction,
            quote_ttl_sec=WAIT_FOR_ORDER, poll_sec=RTRADE_PAIR_POLL_SEC,
            fast_fill_ratio=RTRADE_FAST_FILL_RATIO, min_edge_fraction=RTRADE_MIN_EDGE_PCT,
            shock_hard_stop_fraction=RTRADE_SHOCK_HARD_STOP_PCT, hard_stop_fraction=RTRADE_HARD_STOP_PCT,
        )

    def _run_coordinator_forever(self):
        pair_store = getattr(self, "pair_store", None) or RTradePairStore(
            path=RtradePairsStateStore.resolve_path()
        )
        venue = _LivePairVenue(self.symbol, pair_store=pair_store)
        policy = self._build_pair_policy(self.DEFAULT_ADJUSTMENT_PERCENT)
        if RTRADE_PAIR_MAX_ACTIVE_ROUNDS < 1:
            raise ValueError("RTRADE_PAIR_MAX_ACTIVE_ROUNDS must be >= 1")
        if RTRADE_PAIR_START_INTERVAL_SEC <= 0:
            raise ValueError("RTRADE_PAIR_START_INTERVAL_SEC must be > 0")
        if RTRADE_INSUFFICIENT_FUNDS_BACKOFF_SEC <= 0:
            raise ValueError("RTRADE_INSUFFICIENT_FUNDS_BACKOFF_SEC must be > 0")
        if RTRADE_PLACE_FAILURE_BACKOFF_SEC <= 0:
            raise ValueError("RTRADE_PLACE_FAILURE_BACKOFF_SEC must be > 0")
        if RTRADE_DYNAMIC_MARKET_EXIT_MODE not in {"off", "shadow", "live", "emergency_only"}:
            raise ValueError("RTRADE_DYNAMIC_MARKET_EXIT_MODE: off|shadow|live|emergency_only")
        if not RTRADE_HARD_STOP_PCT <= RTRADE_EMERGENCY_HARD_STOP_PCT < 1:
            raise ValueError("RTRADE_EMERGENCY_HARD_STOP_PCT must be >= hard-stop and < 1")

        active = []
        recovery_blocked = False
        for record in pair_store.active(self.symbol):
            try:
                coordinator = self._adopt_pair_record(venue, pair_store, policy, record)
                if coordinator is not None:
                    active.append(coordinator)
                    print(f"[{self.symbol}] pair={coordinator.pair_id} adopted phase={coordinator.phase} tickets={len(coordinator.tickets)}")
            except Exception as exc:
                print(f"[{self.symbol}] RECOVERY BLOCKED: pair={record.get('pair_id')} {exc}")
                recovery_blocked = True

        try:
            if self._cleanup_orphan_rt_orders(venue, pair_store):
                recovery_blocked = True
        except Exception as exc:
            print(f"[{self.symbol}] RECOVERY BLOCKED: exchange inventory unavailable ({exc})")
            recovery_blocked = True

        last_start_at = last_recovery_retry = last_recovery_diag_log = last_active_summary_log = last_whale_log = -math.inf
        recovery_blocked_since = (
            _rtrade_monotonic_time()
            if (recovery_blocked or _parse_bool_flag(getattr(venue, "recovery_blocked", False), False))
            else None
        )
        next_direction = 0
        side_backoff_until = {"BUY": 0.0, "SELL": 0.0}

        while True:
            try:
                now = _rtrade_monotonic_time()
                venue_blocked = bool(_parse_bool_flag(getattr(venue, "recovery_blocked", False), False))
                is_recovery_blocked = recovery_blocked or venue_blocked

                if is_recovery_blocked:
                    if recovery_blocked_since is None:
                        recovery_blocked_since = now
                    elapsed_blocked = now - recovery_blocked_since
                    if elapsed_blocked >= _RTRADE_STARTUP_RECOVERY_TIMEOUT_SEC:
                        print(
                            f"[{self.symbol}] FATAL: startup recovery remained blocked for {elapsed_blocked:.0f}s "
                            f"(>{_RTRADE_STARTUP_RECOVERY_TIMEOUT_SEC:.0f}s). Exiting for orchestrator restart."
                        )
                        sys.exit(1)

                    if now - last_recovery_diag_log >= 15.0:
                        last_recovery_diag_log = now
                        rem = max(0.0, _RTRADE_STARTUP_RECOVERY_TIMEOUT_SEC - elapsed_blocked)
                        blocked_list = list(getattr(venue, "_recovery_blocked_pairs", []))
                        print(
                            f"[{self.symbol}] RECOVERY IN PROGRESS / BLOCKED: elapsed={elapsed_blocked:.1f}s / max={_RTRADE_STARTUP_RECOVERY_TIMEOUT_SEC:.1f}s "
                            f"(orchestrator timeout in {rem:.1f}s) | venue_blocked={venue_blocked} "
                            f"init_blocked={recovery_blocked} blocked_pairs={blocked_list}"
                        )

                    if recovery_blocked and now - last_recovery_retry >= 60.0:
                        last_recovery_retry = now
                        try:
                            adopted_ids = {c.pair_id for c in active}
                            retry_failed = False
                            for record in pair_store.active(self.symbol):
                                if record.get("pair_id") in adopted_ids:
                                    continue
                                try:
                                    coordinator = self._adopt_pair_record(
                                        venue, pair_store, policy, record, retry_label=" retry"
                                    )
                                    if coordinator is not None:
                                        active.append(coordinator)
                                        adopted_ids.add(coordinator.pair_id)
                                except Exception as adopt_exc:
                                    print(f"[{self.symbol}] startup recovery pair adoption still blocked: {adopt_exc}")
                                    retry_failed = True
                            if self._cleanup_orphan_rt_orders(venue, pair_store):
                                retry_failed = True
                            if not retry_failed:
                                recovery_blocked = False
                                print(f"[{self.symbol}] startup recovery unblocked: exchange inventory verified")
                        except Exception as exc:
                            print(f"[{self.symbol}] startup recovery retry blocked: {exc}")
                elif recovery_blocked_since is not None:
                    print(f"[{self.symbol}] RECOVERY UNBLOCKED: all pairs clear, resuming trading.")
                    recovery_blocked_since = None

                survivors, checkpoints = [], []
                active_before = len(active)
                stepped_ok = 0
                for coordinator in active:
                    try:
                        outcome = coordinator.step(now=now)
                    except Exception as step_exc:  # noqa: BLE001 -- isolate per-round failure so sibling rounds still step
                        print(f"[{self.symbol}] pair={coordinator.pair_id} step error: {step_exc}")
                        survivors.append(coordinator)
                        continue
                    stepped_ok += 1
                    export_state = getattr(coordinator, "export_state", None)
                    if callable(export_state):
                        checkpoints.append((coordinator.pair_id, export_state(), outcome.terminal))
                    if outcome.terminal:
                        self._clear_venue_blocked_pair(venue, coordinator.pair_id)
                        print(
                            f"[{self.symbol}] pair={outcome.pair_id} "
                            f"phase={outcome.phase} shock={outcome.shock} "
                            f"latency={outcome.fill_latency_sec} "
                            f"buy={outcome.buy_qty:.6f} sell={outcome.sell_qty:.6f} "
                            f"net={outcome.net_qty:.6f} "
                            f"cashflow={outcome.gross_pnl:.2f} "
                            f"fees={outcome.fees:.2f} reason={outcome.reason}"
                        )
                    else:
                        survivors.append(coordinator)
                pair_store.checkpoint_many(checkpoints)
                active = survivors

                if not is_recovery_blocked and (active_before == 0 or stepped_ok > 0):
                    _touch_rtrade_heartbeat(now=now)
                    if now - last_active_summary_log >= 120.0:
                        last_active_summary_log = now
                        print(f"[{self.symbol}] health: active rounds={len(active)} heartbeat touched.")

                can_start = (
                    not recovery_blocked
                    and not getattr(venue, "recovery_blocked", False)
                    and len(active) < RTRADE_PAIR_MAX_ACTIVE_ROUNDS
                    and now - last_start_at >= RTRADE_PAIR_START_INTERVAL_SEC
                )
                if can_start and not _trend_too_strong(self.symbol):
                    current_price = safe_pos_float(venue.current_price(), 0.0)
                    if current_price > 0:
                        start_side = None
                        for _ in range(len(RTRADE_PAIR_DIRECTIONS)):
                            candidate = RTRADE_PAIR_DIRECTIONS[next_direction]
                            next_direction = (next_direction + 1) % len(RTRADE_PAIR_DIRECTIONS)
                            if now >= side_backoff_until[candidate]:
                                blocked, b_reason = _whale_flow_blocks_side(self.symbol, candidate)
                                if blocked:
                                    if now - last_whale_log >= 30.0:
                                        last_whale_log = now
                                        print(f"[{self.symbol}] rtrade DEFER {candidate}: {b_reason}")
                                    continue
                                start_side = candidate
                                break
                        if start_side is None:
                            time.sleep(RTRADE_PAIR_POLL_SEC)
                            continue
                        round_qty = RTRADE_NOTIONAL_USDC / (safe_pos_float(current_price, 0.0) or 1.0)
                        reserved_pair_id = uuid.uuid4().hex
                        eff_adjustment = _effective_adjustment_fraction(self.symbol, self.DEFAULT_ADJUSTMENT_PERCENT)
                        round_policy = (
                            policy
                            if eff_adjustment == self.DEFAULT_ADJUSTMENT_PERCENT
                            else self._build_pair_policy(eff_adjustment)
                        )
                        coordinator = PairCoordinator(venue, round_qty, round_policy, start_side=start_side)
                        outcome = coordinator.start(current_price, pair_id=reserved_pair_id)
                        export_state = getattr(coordinator, "export_state", None)
                        last_start_at = now
                        has_pair_fn = getattr(pair_store, "has_pair", None)
                        persisted = True if not callable(has_pair_fn) else bool(has_pair_fn(coordinator.pair_id))
                        if not outcome.terminal and persisted:
                            active.append(coordinator)
                        if persisted:
                            try:
                                if callable(export_state):
                                    pair_store.checkpoint(
                                        coordinator.pair_id, export_state(), terminal=outcome.terminal
                                    )
                            except Exception:
                                recovery_blocked = True
                                raise
                        elif not outcome.terminal:
                            print(
                                f"[{self.symbol}] pair={outcome.pair_id} startup failed before intent persistence "
                                f"(phase={outcome.phase}, reason={outcome.reason}); skipping unpersisted tracking"
                            )
                        if outcome.terminal:
                            self._clear_venue_blocked_pair(venue, coordinator.pair_id)
                            failed_side, backoff_sec = _place_failure_backoff(outcome.reason)
                            if failed_side in side_backoff_until:
                                side_backoff_until[failed_side] = now + backoff_sec
                                print(
                                    f"[{self.symbol}] {failed_side} backoff "
                                    f"{backoff_sec:.0f}s after a placement failure ({outcome.reason})"
                                )
                            print(
                                f"[{self.symbol}] pair={outcome.pair_id} "
                                f"direction={start_side}-first phase={outcome.phase} reason={outcome.reason}"
                            )
                        else:
                            print(
                                f"[{self.symbol}] pair={outcome.pair_id} started "
                                f"direction={start_side}-first active={len(active)}/{RTRADE_PAIR_MAX_ACTIVE_ROUNDS}"
                            )
                time.sleep(RTRADE_PAIR_POLL_SEC)
            except Exception as exc:  # noqa: BLE001 -- retain rounds for reconciliation.
                print(f"[{self.symbol}] pair coordinator error: {exc}")
                time.sleep(RTRADE_PAIR_POLL_SEC)

    def _cancel_all_rtrade_open_orders(self):
        api.cancel_open_orders("SELL", self.symbol, allowed_owners={"rtrade"})
        api.cancel_open_orders("BUY", self.symbol, allowed_owners={"rtrade"})

    def _own_unsold_lot(self):
        """``(quantity, price, fill time)`` of the latest lot this bot bought and still has to sell, from the fills
        (``order_guard.lot_book``); None without one. A lot past ``ISOLATED_LOT_HOLD_SEC`` is the fleet's."""
        provider = mkt.provider_by_name(resolve_symbol_provider_name(self.symbol, market_api=mkt, lowercase=True))
        since = time.time() - ISOLATED_LOT_HOLD_SEC["rtrade"]
        own = [
            (extract_timestamp_s(fill, default=0.0), qty, px)
            for qty, px, owner, fill in lot_book(provider, self.symbol, "SELL", seller="rtrade") if owner == "rtrade"
        ]
        fill_ts, qty, px = max(own, default=(0.0, 0.0, 0.0))
        return (qty, px, fill_ts) if fill_ts > since else None

    def _reconcile_startup_from_cache(self):
        """Reconcile open RT_ orders and the unsold lot from the cached API on reboot.

        A single open order on the exit side of an enabled entry direction is the resting exit of a lot
        entered before the restart: it is adopted and followed again, its placement time staying the start
        of the allotted time when the fills do not show the lot. Anything else is a leftover quote and is
        cancelled. A lot the fills show without a resting exit gets a new one.
        """
        try:
            open_by_side = {
                side: api.get_open_orders(side, self.symbol, allowed_owners={"rtrade"}) for side in ("BUY", "SELL")
            }
        except Exception as exc:
            print(f"[{self.symbol}] startup cache check warning: {exc}")
            return
        open_by_side = {side: orders for side, orders in open_by_side.items() if isinstance(orders, dict) and orders}
        try:
            lot = self._own_unsold_lot() if "BUY" in RTRADE_PAIR_DIRECTIONS else None
        except Exception as exc:
            print(f"[{self.symbol}] startup lot check warning: {exc}")
            lot = None
        if not open_by_side and lot is None:
            return
        try:
            if len(open_by_side) == 1:
                (exit_side, orders), = open_by_side.items()
                is_buy_entry = exit_side == "SELL"
                (order_id, order), = list(orders.items())[:1]
                px = safe_pos_float(order.get("price"), default=None) if isinstance(order, dict) else None
                qty = safe_pos_float(order.get("origQty"), default=None) if isinstance(order, dict) else None
                if len(orders) == 1 and ("BUY" if is_buy_entry else "SELL") in RTRADE_PAIR_DIRECTIONS and px and qty:
                    entry_ts = lot[2] if is_buy_entry and lot else order.get("timestamp")
                    if is_buy_entry and lot:
                        qty = max(qty, lot[0])  # A guard may have placed only part of the lot: the rest is owed an exit.
                    with self.lock:
                        self._exit = {"order_id": order_id, "qty": qty, "price": px, "entry_ts": entry_ts}
                    offset = RTRADE_FOLLOWUP_OFFSET_PCT if is_buy_entry else -RTRADE_FOLLOWUP_OFFSET_PCT
                    (self.mark_buy_filled if is_buy_entry else self.mark_sell_filled)(round(px / (1.0 + offset), 4))
                    print(
                        f"[{self.symbol}] startup recovery: following the resting {exit_side} exit {order_id} "
                        f"at {format_price_log(px)} again."
                    )
                    return
            if open_by_side:
                print(
                    f"[{self.symbol}] startup recovery: cancelling "
                    f"{sum(len(orders) for orders in open_by_side.values())} leftover RT_ order(s)."
                )
                self._cancel_all_rtrade_open_orders()
            if lot is not None:
                qty, entry_px, entry_ts = lot
                exit_px = _followup_exit_price(self.symbol, "SELL", entry_px)
                with self.lock:
                    self._exit = {"order_id": None, "qty": qty, "price": exit_px, "entry_ts": entry_ts}
                self.mark_buy_filled(entry_px)
                print(
                    f"[{self.symbol}] startup recovery: {qty} bought at {format_price_log(entry_px)} has no exit; "
                    f"placing it at {format_price_log(exit_px)}."
                )
        except Exception as exc:
            print(f"[{self.symbol}] startup order cleanup warning: {exc}")

    def run(self):
        _touch_rtrade_heartbeat(force=True)
        if RTRADE_PAIR_COORDINATOR_ENABLED:
            return self._run_coordinator_forever()
        if getattr(self, "_needs_startup_reconcile", False):
            self._needs_startup_reconcile = False
            self._reconcile_startup_from_cache()
        prefix = f"rtrade-{self.symbol}"
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix=prefix) as executor:
            while True:
                _touch_rtrade_heartbeat()
                try:
                    current_price = safe_pos_float(api.get_current_price(self.symbol), 0.0)
                    if current_price <= 0:
                        print(f"[{self.symbol}] Failed to fetch current price. Retrying in {WAIT_FOR_ORDER} seconds...")
                    else:
                        print(f"[{self.symbol}] Current price: {format_price_log(current_price)}")
                        if not self._exit and _trend_too_strong(self.symbol):
                            self._cancel_all_rtrade_open_orders()
                        else:
                            buy_result, sell_result = self._run_pair(executor, current_price)
                            pair_ok = bool(buy_result and sell_result)
                            if pair_ok:
                                filled_buy_price = buy_result + RTRADE_ZERO_EPSILON
                                filled_sell_price = sell_result
                                print(
                                    f"[{self.symbol}] Transaction complete: Bought at {format_price_log(filled_buy_price)}, "
                                    f"Sold at {format_price_log(filled_sell_price)}"
                                )
                                ratio_label = "PROFIT: Profit ratio" if filled_buy_price < filled_sell_price else "LOSS: Loss ratio"
                                print(f"[{self.symbol}] {ratio_label} {filled_sell_price / filled_buy_price:.2f}")
                                time.sleep(1)
                            elif self._exit:
                                continue  # The entry filled after its exit leg had left the round: follow the exit now.
                            with self.lock:
                                self.buy_filled = self.sell_filled = False
                            if pair_ok:
                                continue
                            if getattr(self, "_round_placed_order", True):
                                self._cancel_all_rtrade_open_orders()
                    time.sleep(WAIT_FOR_ORDER)
                except Exception as e:
                    print(f"[{self.symbol}] Unexpected error: {e}")
                    if not self._exit:  # A lot waiting for its exit is kept and followed again.
                        with self.lock:
                            self.buy_filled = self.sell_filled = False
                        self._cancel_all_rtrade_open_orders()
                    time.sleep(1)


DEFAULT_ADJUSTMENT_PERCENT = required_float_env("RTRADE_DEFAULT_ADJUSTMENT_PCT")
print(f"[INFO] DEFAULT_ADJUSTMENT_PERCENT = {DEFAULT_ADJUSTMENT_PERCENT}")


def _init_live_price_tick_stream(symbol: str):
    """Subscribe this process's SSOT current-price reader to the local AF_UNIX tick stream."""
    cpm = get_current_price_manager(data_sync_mode="live_reader")
    sym_u = "" if isinstance(symbol, bool) or not isinstance(symbol, str) else symbol.strip().upper()
    if sym_u:
        cpm.symbols = [sym_u]
    cpm.start_local_tick_stream()
    return cpm


if __name__ == "__main__":
    symbol = single_symbol_for("binance", "rtrade")
    _rtrade_cpm = _init_live_price_tick_stream(symbol)

    initial_price = 0.0
    for attempt in range(1, 13):
        initial_price = safe_pos_float(api.get_current_price(symbol), 0.0)
        if initial_price > 0:
            break
        print(f"[{symbol}] startup: price feed not ready yet (attempt {attempt}/12); waiting 5s...")
        time.sleep(5)
    if initial_price <= 0:
        print(
            f"[{symbol}] startup: price feed still not ready after 12 tries; exiting cleanly "
            "for the supervisor to relaunch (transient feed gap, not a fault)."
        )
        raise SystemExit(0)
    initial_qty = RTRADE_NOTIONAL_USDC / initial_price
    bot = TradingBot(symbol, initial_qty, DEFAULT_ADJUSTMENT_PERCENT=DEFAULT_ADJUSTMENT_PERCENT)
    bot.run()
