"""Canonical domain models and lifecycle states for the centralized order executor.

Pure Layer-4 domain definitions with zero network I/O, zero disk I/O, and zero
dependency on higher-level orchestration modules (``instrument``, ``order_retry``,
``order_lifecycle``, ``monitororder``) so all execution components can share one
acyclic contract.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from botcore import (
    StringEnum,
    _parse_bool_flag,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    normalize_side,
    safe_nonneg_float,
    safe_pos_float,
    split_csv,
)
from cachepaths import normalize_venue_name
from providers.order_ledger import OrderLedgerState


def normalize_bypass_tokens(
    raw: Any,
    *,
    allow_bool_all: bool = False,
    split_csv_str: bool = False,
    coerce_objects: bool = False,
) -> frozenset[str]:
    """Normalize guard-bypass flags, strings, objects, or iterables into a canonical ``frozenset``."""
    if raw is None or raw is False:
        return frozenset()
    if raw is True:
        return frozenset({"all"}) if allow_bool_all else frozenset()

    def _one_token(item: Any) -> Optional[str]:
        if item is None or item is False:
            return None
        if item is True:
            return "all" if allow_bool_all else None
        if coerce_objects:
            code = clean_scalar_str(getattr(item, "code", None))
            return code if code else clean_scalar_str(str(item))
        return clean_scalar_str(item)

    if isinstance(raw, str):
        if split_csv_str:
            return frozenset(tok for s in split_csv(raw) if (tok := _one_token(s)))
        tok = _one_token(raw)
        return frozenset({tok}) if tok else frozenset()
    if isinstance(raw, Iterable) and not isinstance(raw, (bytes, bytearray, Mapping)):
        return frozenset(tok for item in raw if (tok := _one_token(item)))
    tok = _one_token(raw)
    return frozenset({tok}) if tok else frozenset()


class PriorityLane(StringEnum):
    """Execution priority lane ordering protective exits ahead of active and passive intents."""

    P0_PROTECTIVE = "P0_PROTECTIVE"
    P1_ACTIVE = "P1_ACTIVE"
    P2_PASSIVE = "P2_PASSIVE"


PRIORITY_LANE_RANK: dict[PriorityLane, int] = {
    PriorityLane.P0_PROTECTIVE: 0,
    PriorityLane.P1_ACTIVE: 1,
    PriorityLane.P2_PASSIVE: 2,
}


class ExecutionState(StringEnum):
    """Unified lifecycle state machine from order intent to permanent terminal resolution."""

    INTENT = "INTENT"
    DEFERRED = "DEFERRED"
    SUBMITTING = "SUBMITTING"
    SUBMIT_AMBIGUOUS = "SUBMIT_AMBIGUOUS"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    REPLACING = "REPLACING"
    ESCALATING = "ESCALATING"
    CANCELING = "CANCELING"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    EXPIRED = "EXPIRED"
    REPLACED = "REPLACED"
    REJECTED_PERMANENT = "REJECTED_PERMANENT"
    FAILED = "FAILED"


ACTIVE_EXECUTION_STATES: frozenset[ExecutionState] = frozenset({
    ExecutionState.INTENT,
    ExecutionState.DEFERRED,
    ExecutionState.SUBMITTING,
    ExecutionState.SUBMIT_AMBIGUOUS,
    ExecutionState.OPEN,
    ExecutionState.PARTIAL,
    ExecutionState.REPLACING,
    ExecutionState.ESCALATING,
    ExecutionState.CANCELING,
})

TERMINAL_EXECUTION_STATES: frozenset[ExecutionState] = frozenset({
    ExecutionState.FILLED,
    ExecutionState.CANCELED,
    ExecutionState.EXPIRED,
    ExecutionState.REPLACED,
    ExecutionState.REJECTED_PERMANENT,
    ExecutionState.FAILED,
})


class RefusalDisposition(StringEnum):
    """Canonical disposition separating wait/defer, transient retry, ambiguous submit, and permanent refusal."""

    DEFERRED = "DEFERRED"
    RETRY_TRANSIENT = "RETRY_TRANSIENT"
    AMBIGUOUS = "AMBIGUOUS"
    REJECTED_PERMANENT = "REJECTED_PERMANENT"


class CrossingMode(StringEnum):
    """How a LIMIT order is priced and flagged (post-only vs crossing vs market)."""

    FEE_AWARE = "fee_aware"
    PASSIVE_ONLY = "passive_only"
    MARKET = "market"


class RepriceMode(StringEnum):
    """Whether an open working LIMIT order is actively chased toward market."""

    CHASE = "chase"
    NONE = "none"


class RetryMode(StringEnum):
    """Who owns retry scheduling after pre-submit deferrals or transient failures."""

    QUEUE = "queue"
    CALLER_OWNED = "caller_owned"
    NONE = "none"


_EXECUTION_TO_LEDGER_STATE: dict[ExecutionState, OrderLedgerState] = {
    ExecutionState.INTENT: OrderLedgerState.INTENT,
    ExecutionState.DEFERRED: OrderLedgerState.INTENT,
    ExecutionState.SUBMITTING: OrderLedgerState.SUBMITTED,
    ExecutionState.SUBMIT_AMBIGUOUS: OrderLedgerState.SUBMIT_UNKNOWN,
    ExecutionState.OPEN: OrderLedgerState.OPEN,
    ExecutionState.PARTIAL: OrderLedgerState.PARTIAL,
    ExecutionState.REPLACING: OrderLedgerState.CANCELING,
    ExecutionState.ESCALATING: OrderLedgerState.CANCELING,
    ExecutionState.CANCELING: OrderLedgerState.CANCELING,
    ExecutionState.FILLED: OrderLedgerState.FILLED,
    ExecutionState.CANCELED: OrderLedgerState.CANCELED,
    ExecutionState.EXPIRED: OrderLedgerState.EXPIRED,
    ExecutionState.REPLACED: OrderLedgerState.REPLACED,
    ExecutionState.REJECTED_PERMANENT: OrderLedgerState.REJECTED,
    ExecutionState.FAILED: OrderLedgerState.FAILED,
}


def _coerce_execution_state(state: ExecutionState | str) -> ExecutionState:
    if isinstance(state, ExecutionState):
        return state
    raw = clean_upper_scalar(state) or ""
    return ExecutionState(raw)


def is_terminal_execution_state(state: ExecutionState | str) -> bool:
    """Return True when ``state`` is a permanent end-of-life state."""
    return _coerce_execution_state(state) in TERMINAL_EXECUTION_STATES


def is_active_execution_state(state: ExecutionState | str) -> bool:
    """Return True when ``state`` is non-terminal and still managed by the executor."""
    return _coerce_execution_state(state) in ACTIVE_EXECUTION_STATES


def is_deferred_execution_state(state: ExecutionState | str) -> bool:
    """Return True when ``state`` is explicitly deferred (waiting for guard/cooldown re-evaluation)."""
    return _coerce_execution_state(state) == ExecutionState.DEFERRED


def execution_state_to_ledger_state(state: ExecutionState | str) -> OrderLedgerState:
    """Project an ``ExecutionState`` onto its canonical ``OrderLedgerState``."""
    return _EXECUTION_TO_LEDGER_STATE[_coerce_execution_state(state)]


@dataclass(frozen=True)
class ExecutionPolicy:
    """Declarative execution profile governing guards, crossing, repricing, retry, TTL, and escalation."""

    profile_name: str
    priority_lane: PriorityLane
    guard_profile: str
    crossing_mode: CrossingMode
    reprice_mode: RepriceMode
    retry_mode: RetryMode
    quantity_policy_exempt_buy: bool = False
    allow_salvage_loss_bypass: bool = False
    allow_terminal_resubmit: bool = True
    market_escalation_enabled: bool = False
    market_escalation_timeout_sec: Optional[float] = None
    market_escalation_max_drift_pct: Optional[float] = None
    market_escalation_respect_profit_guard: bool = True
    default_ttl_sec: Optional[float] = None

    def __post_init__(self) -> None:
        if not clean_scalar_str(self.profile_name):
            raise ValueError("ExecutionPolicy.profile_name must be a non-empty string")
        if not clean_scalar_str(self.guard_profile):
            raise ValueError("ExecutionPolicy.guard_profile must be a non-empty string")
        if not isinstance(self.priority_lane, PriorityLane):
            raise TypeError(f"Invalid priority_lane: {self.priority_lane!r}")
        if not isinstance(self.crossing_mode, CrossingMode):
            raise TypeError(f"Invalid crossing_mode: {self.crossing_mode!r}")
        if not isinstance(self.reprice_mode, RepriceMode):
            raise TypeError(f"Invalid reprice_mode: {self.reprice_mode!r}")
        if not isinstance(self.retry_mode, RetryMode):
            raise TypeError(f"Invalid retry_mode: {self.retry_mode!r}")
        if self.crossing_mode == CrossingMode.MARKET and self.reprice_mode == RepriceMode.CHASE:
            raise ValueError("MARKET crossing_mode cannot be combined with CHASE reprice_mode")
        if self.default_ttl_sec is not None and safe_pos_float(self.default_ttl_sec, default=None) is None:
            raise ValueError(f"ExecutionPolicy.default_ttl_sec must be positive: {self.default_ttl_sec!r}")
        if self.market_escalation_enabled:
            if self.crossing_mode == CrossingMode.PASSIVE_ONLY:
                raise ValueError("PASSIVE_ONLY policy cannot enable market escalation")
            if safe_pos_float(self.market_escalation_timeout_sec, default=None) is None:
                raise ValueError("market_escalation_timeout_sec must be positive when market_escalation_enabled=True")
            if safe_pos_float(self.market_escalation_max_drift_pct, default=None) is None:
                raise ValueError("market_escalation_max_drift_pct must be positive when market_escalation_enabled=True")
        else:
            if (
                self.market_escalation_timeout_sec is not None
                and safe_pos_float(self.market_escalation_timeout_sec, default=None) is None
            ):
                raise ValueError(
                    f"market_escalation_timeout_sec must be positive: {self.market_escalation_timeout_sec!r}"
                )
            if (
                self.market_escalation_max_drift_pct is not None
                and safe_pos_float(self.market_escalation_max_drift_pct, default=None) is None
            ):
                raise ValueError(
                    f"market_escalation_max_drift_pct must be positive: {self.market_escalation_max_drift_pct!r}"
                )

    @property
    def lane_rank(self) -> int:
        return PRIORITY_LANE_RANK[self.priority_lane]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "priority_lane": self.priority_lane.value,
            "guard_profile": self.guard_profile,
            "crossing_mode": self.crossing_mode.value,
            "reprice_mode": self.reprice_mode.value,
            "retry_mode": self.retry_mode.value,
            "quantity_policy_exempt_buy": self.quantity_policy_exempt_buy,
            "allow_salvage_loss_bypass": self.allow_salvage_loss_bypass,
            "allow_terminal_resubmit": self.allow_terminal_resubmit,
            "market_escalation_enabled": self.market_escalation_enabled,
            "market_escalation_timeout_sec": self.market_escalation_timeout_sec,
            "market_escalation_max_drift_pct": self.market_escalation_max_drift_pct,
            "market_escalation_respect_profit_guard": self.market_escalation_respect_profit_guard,
            "default_ttl_sec": self.default_ttl_sec,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExecutionPolicy":
        if not isinstance(payload, Mapping):
            raise TypeError("ExecutionPolicy payload must be a mapping")
        return cls(
            profile_name=clean_scalar_str(payload.get("profile_name")) or "",
            priority_lane=PriorityLane(clean_upper_scalar(payload.get("priority_lane")) or ""),
            guard_profile=clean_scalar_str(payload.get("guard_profile")) or "",
            crossing_mode=CrossingMode((clean_scalar_str(payload.get("crossing_mode")) or "").lower()),
            reprice_mode=RepriceMode((clean_scalar_str(payload.get("reprice_mode")) or "").lower()),
            retry_mode=RetryMode((clean_scalar_str(payload.get("retry_mode")) or "").lower()),
            quantity_policy_exempt_buy=_parse_bool_flag(payload.get("quantity_policy_exempt_buy"), False),
            allow_salvage_loss_bypass=_parse_bool_flag(payload.get("allow_salvage_loss_bypass"), False),
            allow_terminal_resubmit=_parse_bool_flag(payload.get("allow_terminal_resubmit"), True),
            market_escalation_enabled=_parse_bool_flag(payload.get("market_escalation_enabled"), False),
            market_escalation_timeout_sec=safe_pos_float(payload.get("market_escalation_timeout_sec"), default=None),
            market_escalation_max_drift_pct=safe_pos_float(payload.get("market_escalation_max_drift_pct"), default=None),
            market_escalation_respect_profit_guard=_parse_bool_flag(
                payload.get("market_escalation_respect_profit_guard"), True
            ),
            default_ttl_sec=safe_pos_float(payload.get("default_ttl_sec"), default=None),
        )


@dataclass(frozen=True)
class OrderIntent:
    """Canonical declarative order intent submitted by a strategy, AI gateway, or operator."""

    intent_id: str
    owner: str
    venue: str
    symbol: str
    side: str
    order_type: str
    policy: ExecutionPolicy
    qty: Optional[float] = None
    limit_price: Optional[float] = None
    reference_price: Optional[float] = None
    client_order_id: Optional[str] = None
    kind: str = ""
    motivation: str = ""
    ttl_sec: Optional[float] = None
    created_ts: float = 0.0
    bypass_guards: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        clean_iid = clean_order_id(self.intent_id)
        if not clean_iid:
            raise ValueError(f"OrderIntent.intent_id must be non-empty: {self.intent_id!r}")
        object.__setattr__(self, "intent_id", clean_iid)

        clean_owner = (clean_scalar_str(self.owner) or "").lower()
        if not clean_owner:
            raise ValueError(f"OrderIntent.owner must be non-empty: {self.owner!r}")
        object.__setattr__(self, "owner", clean_owner)

        norm_venue = normalize_venue_name(self.venue, default="")
        if not norm_venue:
            raise ValueError(f"OrderIntent.venue must be non-empty: {self.venue!r}")
        object.__setattr__(self, "venue", norm_venue)

        clean_sym = clean_scalar_str(self.symbol)
        if not clean_sym:
            raise ValueError(f"OrderIntent.symbol must be non-empty: {self.symbol!r}")
        object.__setattr__(self, "symbol", clean_sym)

        norm_side = normalize_side(self.side)
        if norm_side not in ("BUY", "SELL"):
            raise ValueError(f"OrderIntent.side must be BUY or SELL: {self.side!r}")
        object.__setattr__(self, "side", norm_side)

        norm_type = clean_upper_scalar(self.order_type) or ""
        if norm_type not in ("LIMIT", "MARKET"):
            raise ValueError(f"OrderIntent.order_type must be LIMIT or MARKET: {self.order_type!r}")
        object.__setattr__(self, "order_type", norm_type)

        if not isinstance(self.policy, ExecutionPolicy):
            raise TypeError(f"OrderIntent.policy must be an ExecutionPolicy: {self.policy!r}")

        if self.qty is not None:
            qty_f = safe_pos_float(self.qty, default=None)
            if qty_f is None:
                raise ValueError(f"OrderIntent.qty must be positive when provided: {self.qty!r}")
            object.__setattr__(self, "qty", qty_f)

        if self.limit_price is not None:
            lim_f = safe_pos_float(self.limit_price, default=None)
            if lim_f is None:
                raise ValueError(f"OrderIntent.limit_price must be positive when provided: {self.limit_price!r}")
            object.__setattr__(self, "limit_price", lim_f)
        elif norm_type == "LIMIT":
            raise ValueError("OrderIntent.limit_price is required for LIMIT orders")

        if self.reference_price is not None:
            ref_f = safe_pos_float(self.reference_price, default=None)
            if ref_f is None:
                raise ValueError(
                    f"OrderIntent.reference_price must be positive when provided: {self.reference_price!r}"
                )
            object.__setattr__(self, "reference_price", ref_f)

        if self.client_order_id is not None:
            clean_cid = clean_order_id(self.client_order_id)
            object.__setattr__(self, "client_order_id", clean_cid)

        object.__setattr__(self, "kind", clean_scalar_str(self.kind) or "")
        object.__setattr__(self, "motivation", clean_scalar_str(self.motivation) or "")

        if self.ttl_sec is not None:
            ttl_f = safe_pos_float(self.ttl_sec, default=None)
            if ttl_f is None:
                raise ValueError(f"OrderIntent.ttl_sec must be positive when provided: {self.ttl_sec!r}")
            object.__setattr__(self, "ttl_sec", ttl_f)

        ts_f = safe_nonneg_float(self.created_ts, default=None)
        if ts_f is None:
            raise ValueError(f"OrderIntent.created_ts must be finite non-negative: {self.created_ts!r}")
        object.__setattr__(self, "created_ts", ts_f)

        object.__setattr__(self, "bypass_guards", normalize_bypass_tokens(self.bypass_guards))

    @property
    def effective_ttl_sec(self) -> Optional[float]:
        return self.ttl_sec if self.ttl_sec is not None else self.policy.default_ttl_sec

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent_id": self.intent_id,
            "owner": self.owner,
            "venue": self.venue,
            "symbol": self.symbol,
            "side": self.side,
            "order_type": self.order_type,
            "qty": self.qty,
            "limit_price": self.limit_price,
            "reference_price": self.reference_price,
            "client_order_id": self.client_order_id,
            "kind": self.kind,
            "motivation": self.motivation,
            "ttl_sec": self.ttl_sec,
            "created_ts": self.created_ts,
            "bypass_guards": sorted(self.bypass_guards),
            "policy": self.policy.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OrderIntent":
        if not isinstance(payload, Mapping):
            raise TypeError("OrderIntent payload must be a mapping")
        raw_policy = payload.get("policy")
        if not isinstance(raw_policy, Mapping):
            raise ValueError("OrderIntent payload missing 'policy' mapping")
        raw_bypasses = payload.get("bypass_guards") or ()
        if isinstance(raw_bypasses, str):
            raw_bypasses = (raw_bypasses,)
        return cls(
            intent_id=payload.get("intent_id"),  # type: ignore[arg-type]
            owner=payload.get("owner"),  # type: ignore[arg-type]
            venue=payload.get("venue"),  # type: ignore[arg-type]
            symbol=payload.get("symbol"),  # type: ignore[arg-type]
            side=payload.get("side"),  # type: ignore[arg-type]
            order_type=payload.get("order_type"),  # type: ignore[arg-type]
            policy=ExecutionPolicy.from_dict(raw_policy),
            qty=payload.get("qty"),
            limit_price=payload.get("limit_price"),
            reference_price=payload.get("reference_price"),
            client_order_id=payload.get("client_order_id"),
            kind=payload.get("kind") or "",
            motivation=payload.get("motivation") or "",
            ttl_sec=payload.get("ttl_sec"),
            created_ts=payload.get("created_ts", 0.0),
            bypass_guards=frozenset(raw_bypasses),
        )


__all__ = [
    "ACTIVE_EXECUTION_STATES",
    "CrossingMode",
    "ExecutionPolicy",
    "ExecutionState",
    "OrderIntent",
    "PRIORITY_LANE_RANK",
    "PriorityLane",
    "RefusalDisposition",
    "RepriceMode",
    "RetryMode",
    "TERMINAL_EXECUTION_STATES",
    "execution_state_to_ledger_state",
    "is_active_execution_state",
    "is_deferred_execution_state",
    "is_terminal_execution_state",
    "normalize_bypass_tokens",
]
