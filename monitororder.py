from collections import OrderedDict
import time

# Project imports.
from notify_engine import ntfyapi as alert
from intelligence import resolve_cached_volatility_1h_pct
import instrument_registry as sym
from providers import order_id_context as rc
from providers.order_ohlc_utils import extract_orig_qty, extract_remaining_qty
from cachepaths import normalize_venue_name, split_symbol_assets
from providers.market_api import (  # Single guarded proxy (Instrument.place).
    api as mkt,
    resolve_symbol_provider_name,
)
api = mkt
from providers.order_status_ssot import (
    is_confirmed_cancel_order_status,
    parse_venue_status_reason,
)
from providers.strategy_executor import SubmissionRefused
from providers.venue_fee_maintenance import (
    allows_near_market_crossing,
    compute_near_market_limit_price,
)
import order_guard
from order_executor.policy import (
    MARKET_ESCALATION_RETRY_TTL_SEC,
    REPLACE_BYPASS_GUARDS,
    compute_adverse_drift_pct,
    resolve_execution_policy,
    resolve_outbox_failure_action,
    should_escalate_to_market,
)
from order_executor.submission import build_producer_place_kwargs
import order_retry
import order_lifecycle
from state_stores.monitororder_state import MonitororderStateStore
from botcore import (
    OrderedIdSet,
    _parse_bool_flag,
    are_close,
    clean_order_id_str,
    clean_scalar_str,
    clean_upper_scalar,
    diff_percent,
    exact_nonneg_int,
    extract_order_id,
    extract_order_price,
    extract_order_qty,
    extract_timestamp_s,
    format_price_log,
    load_dotenv,
    lru_dict_put,
    normalize_side,
    require_pos_float,
    required_bool_env,
    required_env,
    required_float_env,
    required_int_env,
    safe_pos_float,
    split_csv,
)

load_dotenv()

MIN_PROC = order_lifecycle.MONITOR_MIN_PROC
TICK_CUSHION = order_lifecycle.MONITOR_TICK_CUSHION
MAX_PROC = order_lifecycle.MONITOR_MAX_PROC
INITIAL_MAX_PROC = order_lifecycle.MONITOR_INITIAL_MAX_PROC
REPRICE_OFFSET = MIN_PROC / 100.0
MAX_TRACKED_ORDER_IDS = 10_000
MONITOR_OPEN_ORDER_INTERVAL = required_int_env("MONITOR_OPEN_ORDER_INTERVAL")
TIME_SLEEP_ERROR = max(1, MONITOR_OPEN_ORDER_INTERVAL // 3)
MONITOR_MARKET_ESCALATION_ENABLED = required_bool_env("MONITOR_MARKET_ESCALATION_ENABLED")
MONITOR_MARKET_ESCALATION_SEC = require_pos_float(
    required_float_env("MONITOR_MARKET_ESCALATION_SEC"), "MONITOR_MARKET_ESCALATION_SEC"
)
MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT = require_pos_float(
    required_float_env("MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT"),
    "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT",
)

# Order Market TTL configurations (in seconds)
MAX_GLOBAL_ORDER_TTL_SEC = required_float_env("MAX_GLOBAL_ORDER_TTL_SEC")  # 3 days hard cap
DEFAULT_ORDER_TTL_SEC = required_float_env("DEFAULT_ORDER_TTL_SEC")        # 4 hours
_VX_MAX_WINDOW_MIN = max(
    require_pos_float(tok, "VX_WINDOWS_MIN")
    for tok in split_csv(required_env("VX_WINDOWS_MIN"))
)
VEXECUTOR_DEFAULT_ORDER_TTL_SEC = _VX_MAX_WINDOW_MIN * required_float_env("VX_BID_VALIDITY_WINDOWS") * 60.0
MODULE_ORDER_TTLS = {
    "rtrade": required_float_env("RTRADE_DEFAULT_ORDER_TTL_SEC"),            # 5 minutes
    "tradeall": required_float_env("TRADEALL_DEFAULT_ORDER_TTL_SEC"),       # 2 hours
    "spot_dca": required_float_env("SPOT_DCA_DEFAULT_ORDER_TTL_SEC"),     # 24 hours
    "manual": required_float_env("MANUAL_DEFAULT_ORDER_TTL_SEC"),         # 24 hours
    "ai_executor": required_float_env("AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC"),  # 4 minutes default (per-order custom_ttl_map overrides for deep passive limits)
    "monitororder": required_float_env("TRADEALL_DEFAULT_ORDER_TTL_SEC"),   # 2 hours
    "vexecutor_rise": required_float_env("VX_RISE_VALIDITY_MIN") * 60.0,     # Minutes: the entry fills near the market or is dropped
    "vexecutor": VEXECUTOR_DEFAULT_ORDER_TTL_SEC,                           # Derived from VX_WINDOWS_MIN x VX_BID_VALIDITY_WINDOWS (16h)
}



def resolve_effective_order_ttl(order_id, client_order_id, owner=None, custom_ttl_map=None) -> float:
    """Resolve the effective TTL for an open order.

    1. Check custom TTL from placement (order_id or client_order_id).
    2. Fall back to module default based on resolved owner.
    3. Fall back to global default.
    4. Enforce MAX_GLOBAL_ORDER_TTL_SEC hard cap (3 days) without exception.
    """
    custom_map = custom_ttl_map if isinstance(custom_ttl_map, dict) else {}
    oid_str = clean_order_id_str(order_id)
    cid_str = clean_order_id_str(client_order_id)

    # 1. Custom TTL from placement
    for candidate_key in (oid_str, cid_str):
        if not candidate_key:
            continue
        val = safe_pos_float(custom_map.get(candidate_key), default=None)
        if val is not None:
            return min(val, MAX_GLOBAL_ORDER_TTL_SEC)

    # 2. Module default based on owner
    owner_clean = clean_scalar_str(owner)
    if not owner_clean and cid_str:
        owner_clean = clean_scalar_str(rc.resolve_order_owner(cid_str))

    norm_owner = (owner_clean or "").lower()
    if norm_owner in MODULE_ORDER_TTLS:
        return min(MODULE_ORDER_TTLS[norm_owner], MAX_GLOBAL_ORDER_TTL_SEC)

    # 3. Global fallback default
    return min(DEFAULT_ORDER_TTL_SEC, MAX_GLOBAL_ORDER_TTL_SEC)


def _emit_monitororder_event(
    status: str, label: str, symbol, order_type, order_id, price, quantity,
    *, owner=None, venue=None, detail=None,
) -> None:
    qty = safe_pos_float(quantity, 0.0)
    px = safe_pos_float(price, 0.0)
    px_disp = format_price_log(px)
    quote = (split_symbol_assets(symbol) or ("", ""))[1] or "USD"
    side = normalize_side(order_type) or str(order_type).upper()
    _, owner_body = alert.format_owner_tags(owner, ignore=("unspecified", "unknown"))
    venue_slug = (normalize_venue_name(venue, default="") or _resolve_provider_name(symbol)).lower()
    t_title, t_body = alert.format_trade_notification(
        status, side, symbol, px_disp, qty, px * qty, quote, order_id,
        venue=venue_slug, owner=owner, detail=detail,
    )
    print(f"[MONITORORDER] {label}{owner_body}: {side} {qty:.6f} {symbol} @ {px_disp} (orderId={order_id})")
    alert.notify(title=t_title, body=t_body, source="monitororder", symbol=str(symbol), price=px)


def _notify_order_expired(symbol, order_type, order_id, price, quantity, owner=None, age_str="", ttl_str="", venue=None):
    """Notify when an expired open order is canceled by monitororder."""
    try:
        if ttl_str and age_str:
            ttl_detail = f"TTL {ttl_str} (active {age_str}, canceled)"
        elif ttl_str:
            ttl_detail = f"TTL {ttl_str} (canceled)"
        else:
            ttl_detail = "Canceled on TTL expiry"
        _emit_monitororder_event(
            "EXPIRED", "\u23f0 Order expired & canceled", symbol, order_type, order_id,
            price, quantity, owner=owner, venue=venue, detail=ttl_detail,
        )
    except Exception as exc:
        print(f"[MONITORORDER] Expiry notification failed for order {order_id}: {exc}")


initial_sell_prices = OrderedDict()
initial_buy_prices = OrderedDict()

_notified_placed_order_ids = OrderedIdSet()
_notified_expired_order_ids = OrderedIdSet()
_derived_replacement_order_ids = OrderedIdSet()
_reprice_refusal_cooldowns: OrderedDict[str, tuple[float, str, str]] = OrderedDict()
_near_market_since: OrderedDict[str, float] = OrderedDict()
_seen_outside_band_order_ids = OrderedIdSet()
_SYMBOL_TICK_SIZE_CACHE: dict[str, float] = {}
_warmup_pending_pairs: set[tuple[str, str]] = set()
_monitororder_initialized = False
_monitororder_state_path: str | None = None
_monitororder_state_persistence_enabled = False
_monitororder_state_dirty = False

_STRUCTURAL_REFUSAL_COOLDOWN_SEC = 900.0   # 15 min: quota, balance, exchange filter, or disabled execution
_MARKET_GUARD_REFUSAL_COOLDOWN_SEC = 120.0 # 2 min: trend/profit/intelligence guard deferral
_TRANSIENT_REFUSAL_COOLDOWN_SEC = 30.0     # 30 s: stale cache, snapshot changed, short cooldown
_STRUCTURAL_REFUSAL_TOKENS = (
    "daily_limit",
    "qty_zero",
    "weight_policy_",
    "policy_unavailable",
    "insufficient_funds",
    "balance_unavailable",
    "below_min_notional",
    "filter_lot_size",
    "filter_refused",
    "execution_disabled",
    "trading_disabled",
    "circuit_breaker",
)
_MARKET_GUARD_REFUSAL_TOKENS = (
    "defer_wait",
    "profit_guard",
    "trend_deferred",
    "medium_trend_deferred",
    "wait_for_trend",
    "intelligence",
    "guard",
)


def classify_reprice_refusal_cooldown(reason: object) -> tuple[float, str]:
    """Map a reprice refusal reason to ``(cooldown_sec, tier_label)``."""
    reason_lc = (clean_scalar_str(reason) or "").lower()
    if any(tok in reason_lc for tok in _STRUCTURAL_REFUSAL_TOKENS):
        return _STRUCTURAL_REFUSAL_COOLDOWN_SEC, "quota_or_structural"
    if any(tok in reason_lc for tok in _MARKET_GUARD_REFUSAL_TOKENS):
        return _MARKET_GUARD_REFUSAL_COOLDOWN_SEC, "market_guard"
    return _TRANSIENT_REFUSAL_COOLDOWN_SEC, "transient"


def _mark_state_dirty() -> None:
    global _monitororder_state_dirty
    _monitororder_state_dirty = True


def _record_reprice_refusal_cooldown(
    oid_str: str, reason: object, *, now_ts: float | None = None
) -> tuple[float, str]:
    reason_s = clean_scalar_str(reason) or "refused"
    cooldown_sec, tier = classify_reprice_refusal_cooldown(reason_s)
    if oid_str:
        eff_now = safe_pos_float(now_ts, default=None) or time.time()
        lru_dict_put(
            _reprice_refusal_cooldowns,
            oid_str,
            (eff_now + cooldown_sec, reason_s, tier),
            MAX_TRACKED_ORDER_IDS,
        )
        _mark_state_dirty()
    return cooldown_sec, tier


def _active_reprice_refusal_cooldown(
    oid_str: str, *, now_ts: float | None = None
) -> tuple[float, str, str] | None:
    entry = _reprice_refusal_cooldowns.get(oid_str)
    if entry is None:
        return None
    until_ts, reason_s, tier = entry
    until_f = safe_pos_float(until_ts, default=None)
    if until_f is None:
        _reprice_refusal_cooldowns.pop(oid_str, None)
        _mark_state_dirty()
        return None
    eff_now = safe_pos_float(now_ts, default=None) or time.time()
    if eff_now < until_f:
        tier_cd, _ = classify_reprice_refusal_cooldown(reason_s)
        if (until_f - eff_now) > tier_cd + 60.0:
            until_f = eff_now + tier_cd
            _reprice_refusal_cooldowns[oid_str] = (until_f, reason_s, tier)
            _mark_state_dirty()
        return until_f - eff_now, reason_s, tier
    _reprice_refusal_cooldowns.pop(oid_str, None)
    _mark_state_dirty()
    return None


def load_monitororder_state(path: str | None = None, *, now_ts: float | None = None) -> bool:
    """Hydrate persistent drift, anti-churn cooldown, near-market, and passive-target state."""
    global _monitororder_state_path, _monitororder_state_persistence_enabled, _monitororder_state_dirty
    _monitororder_state_path = path
    _monitororder_state_persistence_enabled = True
    eff_now = safe_pos_float(now_ts, default=None) or time.time()
    try:
        data = MonitororderStateStore.load_state(path)
    except Exception as exc:  # noqa: BLE001
        print(f"[MONITORORDER] Could not load persistent state (continuing fresh): {exc}")
        _monitororder_state_dirty = False
        return False
    if not isinstance(data, dict) or not data:
        _monitororder_state_dirty = False
        return False
    for key_name, target_map in (
        ("initial_sell_prices", initial_sell_prices),
        ("initial_buy_prices", initial_buy_prices),
        ("near_market_since", _near_market_since),
    ):
        raw_map = data.get(key_name)
        if isinstance(raw_map, dict):
            for raw_k, raw_v in raw_map.items():
                k_clean = clean_order_id_str(raw_k) or clean_scalar_str(raw_k)
                v_f = safe_pos_float(raw_v, default=None)
                if k_clean and v_f is not None:
                    lru_dict_put(target_map, k_clean, v_f, MAX_TRACKED_ORDER_IDS)
    raw_cds = data.get("reprice_refusal_cooldowns")
    if isinstance(raw_cds, dict):
        for raw_k, raw_entry in raw_cds.items():
            k_clean = clean_order_id_str(raw_k)
            if not k_clean or not isinstance(raw_entry, (list, tuple)) or len(raw_entry) < 3:
                continue
            until_f = safe_pos_float(raw_entry[0], default=None)
            reason_s = clean_scalar_str(raw_entry[1]) or "refused"
            tier_s = clean_scalar_str(raw_entry[2]) or "transient"
            if until_f is not None and until_f > eff_now:
                lru_dict_put(_reprice_refusal_cooldowns, k_clean, (until_f, reason_s, tier_s), MAX_TRACKED_ORDER_IDS)
    for key_name in ("passive_target_order_ids", "seen_outside_band_order_ids"):
        # Legacy passive_target_order_ids migrate into seen_outside_band_order_ids so
        # resting orders are picked up smoothly with a fresh dwell clock once price enters band.
        raw_ids = data.get(key_name)
        if isinstance(raw_ids, list):
            for raw_id in raw_ids[-MAX_TRACKED_ORDER_IDS:]:
                if (clean_id := clean_order_id_str(raw_id)):
                    _seen_outside_band_order_ids.add(clean_id)
    raw_derived = data.get("derived_replacement_order_ids")
    if isinstance(raw_derived, list):
        for raw_id in raw_derived[-MAX_TRACKED_ORDER_IDS:]:
            if (clean_id := clean_order_id_str(raw_id)):
                _derived_replacement_order_ids.add(clean_id)
    _monitororder_state_dirty = False
    return True


def _api_is_mocked() -> bool:
    return hasattr(api, "_mock_name") or hasattr(getattr(api, "get_open_orders", None), "_mock_name")


def save_monitororder_state(
    path: str | None = None, *, force: bool = False, now_ts: float | None = None
) -> bool:
    """Persist anti-churn, drift, near-market, and passive-target state when enabled and dirty."""
    global _monitororder_state_dirty
    if not force and (not _monitororder_state_persistence_enabled or not _monitororder_state_dirty):
        return False
    target = path if path is not None else _monitororder_state_path
    if target is None and _api_is_mocked():
        return False
    def _pos_float_map(src: dict) -> dict[str, float]:
        return {
            str(k): val
            for k, v in src.items()
            if (val := safe_pos_float(v, default=None)) is not None
        }

    eff_now = safe_pos_float(now_ts, default=None) or time.time()
    payload = {
        "schema_version": 1,
        "initial_sell_prices": _pos_float_map(initial_sell_prices),
        "initial_buy_prices": _pos_float_map(initial_buy_prices),
        "reprice_refusal_cooldowns": {
            str(k): [until_f, str(reason_s), str(tier_s)]
            for k, (until_ts, reason_s, tier_s) in list(_reprice_refusal_cooldowns.items())
            if (until_f := safe_pos_float(until_ts, default=None)) is not None and until_f > eff_now
        },
        "near_market_since": _pos_float_map(_near_market_since),
        "seen_outside_band_order_ids": list(_seen_outside_band_order_ids),
        "derived_replacement_order_ids": list(_derived_replacement_order_ids),
    }
    try:
        MonitororderStateStore.save_state(payload, target)
    except Exception as exc:  # noqa: BLE001
        print(f"[MONITORORDER] Could not persist state (continuing): {exc}")
        return False
    _monitororder_state_dirty = False
    return True


def reset_monitororder_state_for_test():
    """Reset monitororder tracking state (used in testing)."""
    global _monitororder_initialized, _monitororder_state_path
    global _monitororder_state_persistence_enabled, _monitororder_state_dirty
    _notified_placed_order_ids.clear()
    _notified_expired_order_ids.clear()
    _derived_replacement_order_ids.clear()
    _reprice_refusal_cooldowns.clear()
    _near_market_since.clear()
    _seen_outside_band_order_ids.clear()
    _SYMBOL_TICK_SIZE_CACHE.clear()
    _warmup_pending_pairs.clear()
    initial_sell_prices.clear()
    initial_buy_prices.clear()
    _monitororder_initialized = False
    _monitororder_state_path = None
    _monitororder_state_persistence_enabled = False
    _monitororder_state_dirty = False


def _resolve_provider_name(symbol: str) -> str:
    return resolve_symbol_provider_name(symbol, market_api=mkt, fallback="Binance")


def _resolve_provider(symbol: str, provider_name: str):
    prov_by_name = getattr(mkt, "provider_by_name", None)
    provider = prov_by_name(provider_name) if callable(prov_by_name) else None
    if provider is None:
        prov_for = getattr(mkt, "_provider_for", None)
        provider = prov_for(symbol) if callable(prov_for) else None
    return provider


def _native_replace_enabled_for(symbol: str, provider_name: str) -> bool:
    return order_lifecycle.native_replace_enabled(_resolve_provider(symbol, provider_name))


def _reprice_clears_profit_reference(
    symbol: str, order_type: str, new_price: float, provider_name: str, owner: str
) -> bool:
    # The replace path bypasses G_PROF downstream so a post-cancel fallback submit cannot strand
    # the position; re-apply the profit reference here, before any cancel.
    # Manual orders within the tight near-market band intentionally reflect operator execution
    # price symmetrically on both BUY and SELL (bypass G_PROF); deterministic bots remain profit-only.
    if (clean_scalar_str(owner) or "").lower() == "manual":
        return True
    provider = _resolve_provider(symbol, provider_name)
    if provider is None:
        return True
    margin = order_guard.get_margin_cfg(provider.name)
    mod = order_guard.resolve_caller_module(owner)
    try:
        return order_guard.check_math_profit_reference(
            provider, symbol, order_type, new_price, margin, module=mod
        )
    except KeyError:
        return order_guard.check_math_profit_reference(
            provider, symbol, order_type, new_price, margin, module=None
        )


def _record_replacement_success(
    replacement_claim: dict,
    new_order: object,
    *,
    provider_name: str,
    symbol: str,
    order_type: str,
    order_id: object,
    oid_str: str,
    price: object,
    price_f: float,
    new_price: float,
    quantity: float,
    orders: dict,
    initial_prices: dict,
    escalate_to_market: bool = False,
) -> None:
    tracked = order_lifecycle.complete_accepted_claim(
        order_retry,
        replacement_claim,
        order=new_order,
        provider_name=provider_name,
        symbol=symbol,
        side=order_type,
    )
    if not tracked:
        print(
            f"CRITICAL: replacement order {extract_order_id(new_order)} "
            "was accepted but its durable tracker could not be updated."
        )
    raw_new_id = (
        new_order["orderId"]
        if isinstance(new_order, dict) and clean_order_id_str(new_order.get("orderId"))
        else extract_order_id(new_order)
    )
    new_oid = clean_order_id_str(raw_new_id) or str(raw_new_id)
    _derived_replacement_order_ids.add(new_oid)
    _notified_placed_order_ids.add(new_oid)
    _reprice_refusal_cooldowns.pop(oid_str, None)
    _reprice_refusal_cooldowns.pop(new_oid, None)
    if new_oid != oid_str and oid_str in _seen_outside_band_order_ids:
        _seen_outside_band_order_ids.discard(oid_str)
    prev_near_ts = safe_pos_float(_near_market_since.pop(oid_str, None), default=None)
    if escalate_to_market:
        _clear_initial_order_price(initial_prices, order_id, oid_str)
        print(f"Escalated order {order_id} from {price} to MARKET (ref {new_price}). New ID: {raw_new_id}")
        return
    if prev_near_ts is not None:
        lru_dict_put(_near_market_since, new_oid, prev_near_ts, MAX_TRACKED_ORDER_IDS)
    orders[raw_new_id] = {
        "price": new_price,
        "quantity": quantity,
    }
    orig_init_px = (
        _pop_order_id_float(initial_prices, order_id, oid_str, exact_nonneg_int(oid_str, default=None))[0]
        or price_f
    )
    lru_dict_put(initial_prices, raw_new_id, orig_init_px, MAX_TRACKED_ORDER_IDS)
    _mark_state_dirty()
    print(f"Updated order from {price} to {new_price}. New ID: {raw_new_id} (derived replacement)")


_ORIG_GET_TTL_MAP = order_retry.get_accepted_order_ttl_map
_ORIG_GET_OWNER_MAP = order_retry.get_accepted_order_owner_map
_ORIG_GET_TTL_AND_OWNER_MAPS = order_retry.get_accepted_order_ttl_and_owner_maps


def _resolve_accepted_ttl_and_owner_maps(
    custom_ttl_map: dict | None = None,
    accepted_owner_map: dict | None = None,
) -> tuple[dict, dict]:
    if (
        custom_ttl_map is None
        and accepted_owner_map is None
        and order_retry.get_accepted_order_ttl_map is _ORIG_GET_TTL_MAP
        and order_retry.get_accepted_order_owner_map is _ORIG_GET_OWNER_MAP
    ):
        try:
            return order_retry.get_accepted_order_ttl_and_owner_maps()
        except Exception:
            return {}, {}
    if custom_ttl_map is None:
        try:
            custom_ttl_map = order_retry.get_accepted_order_ttl_map()
        except Exception:
            custom_ttl_map = {}
    if accepted_owner_map is None:
        try:
            accepted_owner_map = order_retry.get_accepted_order_owner_map()
        except Exception:
            accepted_owner_map = {}
    return (
        custom_ttl_map if isinstance(custom_ttl_map, dict) else {},
        accepted_owner_map if isinstance(accepted_owner_map, dict) else {},
    )


_ORIG_RESOLVE_TTL_AND_OWNER_MAPS = _resolve_accepted_ttl_and_owner_maps


def _resolve_accepted_order_maps(
    custom_ttl_map: dict | None = None,
    accepted_owner_map: dict | None = None,
) -> tuple[dict, dict, dict]:
    if (
        custom_ttl_map is None
        and accepted_owner_map is None
        and _resolve_accepted_ttl_and_owner_maps is _ORIG_RESOLVE_TTL_AND_OWNER_MAPS
        and order_retry.get_accepted_order_ttl_map is _ORIG_GET_TTL_MAP
        and order_retry.get_accepted_order_owner_map is _ORIG_GET_OWNER_MAP
        and order_retry.get_accepted_order_ttl_and_owner_maps is _ORIG_GET_TTL_AND_OWNER_MAPS
    ):
        try:
            return order_retry.get_accepted_order_maps()
        except Exception:
            return {}, {}, {}
    ttl_map, owner_map = _resolve_accepted_ttl_and_owner_maps(custom_ttl_map, accepted_owner_map)
    return ttl_map, owner_map, {}


def _should_notify_order_launched(owner):
    """Return False for fast scalpers (rtrade) and for ai_executor (the intent gateway already notifies placement)."""
    owner_clean = clean_scalar_str(owner)
    if not owner_clean:
        return True
    return owner_clean.lower() not in ("rtrade", "ai_executor")


def _notify_order_launched(symbol, order_type, order_id, price, quantity, owner=None, venue=None):
    """Notify when a newly placed open order is detected on the venue."""
    if not _should_notify_order_launched(owner):
        return
    try:
        _emit_monitororder_event(
            "PLACED", "\U0001f4dd New order launched", symbol, order_type, order_id,
            price, quantity, owner=owner, venue=venue,
        )
    except Exception as exc:
        print(f"[MONITORORDER] Notification failed for order {order_id}: {exc}")


def _expire_open_order_if_ttl_exceeded(
    *,
    symbol: str,
    order_type: str,
    order_id,
    oid_str: str,
    cid: str,
    owner: str,
    order: dict,
    price: float,
    order_ts: float,
    custom_ttl_map: dict,
    initial_prices: dict,
    venue: str | None = None,
) -> tuple[bool, float, float]:
    """Check order TTL expiration and cancel on venue when expired; return ``(expired_handled, age_sec, effective_ttl)``."""
    age_sec = 0.0
    effective_ttl = resolve_effective_order_ttl(
        oid_str, cid, owner=owner, custom_ttl_map=custom_ttl_map
    )
    if order_ts > 0:
        age_sec = max(0.0, time.time() - order_ts)
        if age_sec >= MAX_GLOBAL_ORDER_TTL_SEC or age_sec >= effective_ttl:
            age_str = f"{age_sec / 3600:.1f}h" if age_sec >= 3600 else f"{age_sec / 60:.1f}m"
            ttl_str = f"{effective_ttl / 3600:.1f}h" if effective_ttl >= 3600 else f"{effective_ttl / 60:.1f}m"
            print(
                f"[MONITORORDER] \u23f0 Order {order_id} ({owner}, cid='{cid}') EXPIRED: "
                f"age {age_str} >= TTL {ttl_str}. Canceling on venue..."
            )
            try:
                if mkt.cancel_order(symbol, oid_str) is False:
                    print(f"[MONITORORDER] Cancel returned False for expired order {order_id};", "will retry next cycle.")
                    return True, age_sec, effective_ttl
                _clear_initial_order_price(initial_prices, order_id, oid_str)
                try:
                    order_retry.resolve_accepted_order(symbol, oid_str)
                except Exception:
                    pass
                print(f"[MONITORORDER] \U0001f6d1 Successfully canceled expired order {order_id}")
                if oid_str not in _notified_expired_order_ids:
                    _notified_expired_order_ids.add(oid_str)
                    _notify_order_expired(
                        symbol,
                        order_type,
                        order_id,
                        price,
                        extract_order_qty(order),
                        owner,
                        age_str,
                        ttl_str,
                        venue=venue,
                    )
            except Exception as exc:
                print(f"[MONITORORDER] Failed to cancel expired order {order_id}: {exc}")
            return True, age_sec, effective_ttl
    return False, age_sec, effective_ttl


def _cid_lookup_keys(*cids: str) -> tuple[str, ...]:
    """Return canonical client-order-ID lookup keys (exact CID plus revision-stripped base CID)."""
    keys: list[str] = []
    for cid in cids:
        if not cid:
            continue
        if cid not in keys:
            keys.append(cid)
        if "_" in cid:
            cid_base = cid.rsplit("_", 1)[0]
            if cid_base and cid_base not in keys:
                keys.append(cid_base)
    return tuple(keys)


def _seed_initial_order_price(
    order_id,
    oid_str: str,
    cid: str,
    price_f: float,
    initial_prices: dict,
    *,
    extra_cid: str = "",
) -> float:
    """Resolve and cache the original emission price for ``order_id`` across derived replacements."""
    init_px_f = safe_pos_float(initial_prices.get(order_id), default=None)
    if init_px_f is None:
        init_px_f, _ = _pop_order_id_float(
            initial_prices, oid_str, exact_nonneg_int(oid_str, default=None), *_cid_lookup_keys(cid, extra_cid)
        )
    if init_px_f is not None:
        initial_prices[order_id] = init_px_f
        return init_px_f
    lru_dict_put(initial_prices, order_id, price_f, MAX_TRACKED_ORDER_IDS)
    _mark_state_dirty()
    return price_f


def _is_manual_order(owner: object, cid: str = "") -> bool:
    """Return True for explicit manual orders and external venue UI orders without a clientOrderId."""
    owner_lc = (clean_scalar_str(owner) or "").lower()
    return owner_lc == "manual" or (not cid and owner_lc in {"", "unspecified", "unknown", "external"})


def _evaluate_near_market_state(
    *,
    oid_str: str,
    cid: str = "",
    extra_cid: str = "",
    is_manual_owner: bool,
    is_close_now: bool,
    order_ts: float,
    age_sec: float,
    now_ts: float,
) -> float:
    """Track continuous near-market dwell age uniformly for manual and bot orders.

    - While outside the adaptive near-market band (``is_close_now=False``), any prior dwell
      clock is cleared and the order is marked in ``_seen_outside_band_order_ids``.
    - As soon as price enters the adaptive near-market band (``is_close_now=True``), the
      order is picked up immediately for monotonic LIMIT chasing. Its market-escalation dwell
      clock starts fresh at ``now_ts`` whenever it previously rested outside the band (or on
      cold start for an already-aged manual order) so resting orders entering the band are
      never dumped immediately at MARKET on tick 0.
    """
    cid_keys = _cid_lookup_keys(cid, extra_cid)
    if not is_close_now:
        if _near_market_since.pop(oid_str, None) is not None:
            _mark_state_dirty()
        for alt_k in cid_keys:
            if _near_market_since.pop(alt_k, None) is not None:
                _mark_state_dirty()
        if oid_str not in _seen_outside_band_order_ids:
            _seen_outside_band_order_ids.add(oid_str)
            _mark_state_dirty()
        return 0.0

    if oid_str not in _near_market_since:
        carried_ts = None
        for alt_k in cid_keys:
            if alt_k in _near_market_since:
                popped_ts = safe_pos_float(_near_market_since.pop(alt_k, None), default=None)
                if carried_ts is None and popped_ts is not None:
                    carried_ts = popped_ts
                    _derived_replacement_order_ids.add(oid_str)
        if carried_ts is not None:
            start_ts = carried_ts
        else:
            cold_start_old_manual = (
                is_manual_owner
                and oid_str not in _derived_replacement_order_ids
                and order_ts > 0
                and age_sec > MONITOR_MARKET_ESCALATION_SEC
            )
            if oid_str in _seen_outside_band_order_ids or cold_start_old_manual or order_ts <= 0:
                start_ts = now_ts
            else:
                start_ts = order_ts
        lru_dict_put(_near_market_since, oid_str, start_ts, MAX_TRACKED_ORDER_IDS)
        _mark_state_dirty()
    return max(0.0, now_ts - _near_market_since[oid_str])


def _pop_order_id_float(mapping: dict, *keys) -> tuple[float | None, bool]:
    """Pop all matching ``keys`` from ``mapping`` and return ``(first_positive_float, any_removed)``."""
    found = None
    removed = False
    for key in keys:
        if key is not None and key in mapping:
            raw = mapping.pop(key, None)
            removed = True
            if found is None:
                found = safe_pos_float(raw, default=None)
    return found, removed


def _improves_fill_monotonically(
    symbol: str, order_type: str, target_price: float, current_order_price: float
) -> tuple[bool, float]:
    """Return ``(improves_toward_fill, rounded_target_price)`` without pushing an order away from spot."""
    round_px = getattr(mkt, "round_price", None)
    eff_px = (
        safe_pos_float(round_px(symbol, target_price), default=target_price)
        if (callable(round_px) and not hasattr(round_px, "_mock_name"))
        else target_price
    )
    improves = (
        (eff_px < current_order_price - 1e-12 and target_price < current_order_price - 1e-12)
        if order_type == "SELL"
        else (eff_px > current_order_price + 1e-12 and target_price > current_order_price + 1e-12)
    )
    return improves, eff_px


def _build_replace_place_kwargs(
    symbol: str, order_type: str, quantity: float, new_price: float, provider_name: str, *,
    replace_kind: str, replace_post_only: bool, replace_bypass_guards: list[str],
    replace_wait_for_trend: bool, escalate_to_market: bool,
    owner: str = "monitororder", bypass_as_set: bool = False, extra: dict | None = None,
) -> dict:
    """Build canonical replacement kwargs via ``OrderIntent`` + ``ExecutionPolicy``."""
    extra_kw: dict = {"allow_math_reference_sell": True, **({"market": True} if escalate_to_market else {}), **(extra or {})}
    kw = build_producer_place_kwargs(
        owner=owner or "monitororder", venue=provider_name, symbol=symbol, side=order_type,
        qty=safe_pos_float(quantity, default=None),
        limit_price=None if escalate_to_market else safe_pos_float(new_price, default=None),
        reference_price=safe_pos_float(new_price, default=None),
        is_market=escalate_to_market, crossing_allowed=not replace_post_only,
        wait_for_trend=replace_wait_for_trend, kind=replace_kind,
        bypass_guards=replace_bypass_guards, extra_kwargs=extra_kw,
    )
    if not (extra and "caller_owns_retry" in extra):
        kw.pop("caller_owns_retry", None)
    kw["bypass_guards"] = set(replace_bypass_guards) if bypass_as_set else list(replace_bypass_guards)
    return kw


def _acquire_replacement_permit(
    *,
    symbol: str,
    order_type: str,
    quantity: float,
    new_price: float,
    provider_name: str,
    replace_kind: str,
    escalate_to_market: bool,
    oid_str: str,
    replacement_claim: dict,
    preflight_qty=None,
    check_filters: bool = True,
    refusal_label: str = "before cancellation",
):
    """Verify exchange filters, venue cache freshness, and cache permit before mutating a live order."""
    provider_obj = _resolve_provider(symbol, provider_name)
    requires_permit = (
        True
        if provider_obj is None or not callable(getattr(provider_obj, "requires_cache_permit", None))
        else bool(provider_obj.requires_cache_permit())
    )
    if preflight_qty is None and check_filters:
        defers_qty = (
            False
            if provider_obj is None or not callable(getattr(provider_obj, "defers_preflight_quantity", None))
            else bool(provider_obj.defers_preflight_quantity())
        )
        preflight_qty = None if defers_qty else quantity
    try:
        if check_filters:
            filter_refusal = mkt.order_filter_refusal(
                symbol,
                order_type,
                new_price,
                quantity,
                market=escalate_to_market,
                enforce_business_minimum=True,
                provider_name=provider_name,
            )
            if filter_refusal:
                raise SubmissionRefused(filter_refusal)
        if not requires_permit and provider_obj is not None:
            venue_cache_gate = getattr(provider_obj, "require_account_cache_fresh_for_submit", None)
            if callable(venue_cache_gate):
                venue_cache_gate(symbol, order_type)
        cache_permit = mkt.preflight_order(
            symbol, order_type, preflight_qty, new_price,
            market=escalate_to_market, kind=replace_kind,
        )
        if requires_permit and cache_permit is None:
            raise SubmissionRefused("account_cache_not_fresh")
    except Exception as exc:  # noqa: BLE001
        order_retry.complete_claim(replacement_claim, "success")
        refusal_reason = getattr(exc, "reason", str(exc))
        cd_sec, cd_tier = _record_reprice_refusal_cooldown(oid_str, refusal_reason)
        print(
            f"The {order_type} replacement was refused {refusal_label}: "
            f"{refusal_reason} (tier={cd_tier}, cooldown={cd_sec:.0f}s). The existing order remains active."
        )
        return None
    return cache_permit, preflight_qty


def _compute_reprice_target_price(
    *,
    symbol: str,
    order_type: str,
    order_id,
    oid_str: str,
    cid: str,
    price,
    price_f: float,
    current_price: float,
    eff_max_proc: float,
    eff_initial_max_proc: float,
    eff_reprice_offset: float,
    use_crossing: bool,
    initial_prices: dict,
) -> float | None:
    """Compute a monotonic chase-toward-fill replacement price or ``None`` to keep resting.

    Never pushes a resting order away from execution (SELL only chases down, BUY only chases up).
    When ``use_crossing=True`` (low/zero taker fee premium), targets a slippage-bounded crossing
    LIMIT through spot so the order fills immediately rather than getting stranded behind a trend.
    """
    _seed_initial_order_price(order_id, oid_str, cid, price_f, initial_prices)

    difference_percent = diff_percent(current_price, price)
    print(f"{order_type.capitalize()} price {price}, current price {current_price} difference: {difference_percent:.2f}% (band: {eff_max_proc:.2f}%), Order ID {order_id}")

    if not order_lifecycle.is_close_to_market(
        current_price, price, band_pct=eff_max_proc, close_fn=are_close
    ):
        return None

    print(f"Current price {current_price} and {order_type} price {price} are close!")
    adverse_drift = compute_adverse_drift_pct(order_type, initial_prices[order_id], current_price)
    if adverse_drift is None or adverse_drift > eff_initial_max_proc + 1e-9:
        drift_txt = f"{adverse_drift:.2f}%" if adverse_drift is not None else "invalid"
        print(
            f"However the adverse drift ({drift_txt} > cap {eff_initial_max_proc:.2f}% "
            f"[band {eff_max_proc:.2f}% + {order_lifecycle.NEAR_MARKET_ADVERSE_DRIFT_EXTRA_PCT:.2f}%]) "
            f"compared with the initial price ({initial_prices[order_id]}) exceeded the ceiling. "
            "The order remains resting on book."
        )
        return None
    print(f"Current price {current_price} and initial {order_type} price {initial_prices[order_id]} are within adverse drift cap!")

    new_price = compute_near_market_limit_price(
        order_type, current_price, eff_reprice_offset, crossing=use_crossing
    )

    moves_toward_fill, effective_new_price = _improves_fill_monotonically(
        symbol, order_type, new_price, price_f
    )
    if not moves_toward_fill:
        print(
            f"Order {order_id} at {price} is already at or closer to market than "
            f"target {format_price_log(effective_new_price)}; keeping live order on book."
        )
        return None
    return new_price


def _lease_replacement_and_preflight(
    *,
    symbol: str,
    order_type: str,
    order_id,
    oid_str: str,
    cid: str,
    owner: str,
    quantity: float,
    original_quantity: float,
    new_price: float,
    current_price: float,
    provider_name: str,
    order_ts: float,
    custom_ttl_map: dict,
    effective_ttl: float,
    age_sec: float,
    replace_bypass_guards: list[str],
    replace_wait_for_trend: bool,
    replace_post_only: bool = True,
    escalate_to_market: bool = False,
):
    """Persist ``awaiting_cancel`` replacement intent, acquire lease, and verify preflight/permit before canceling."""
    replace_pfx = rc.resolve_monitororder_replace_prefix(owner)
    replace_kind = "monitor_order_replace_market" if escalate_to_market else "monitor_order_replace"
    has_explicit_ttl = (
        order_ts > 0
        or oid_str in custom_ttl_map
        or (cid and cid in custom_ttl_map)
    )
    if escalate_to_market:
        rem_ttl = max(60.0, effective_ttl - age_sec) if has_explicit_ttl else MARKET_ESCALATION_RETRY_TTL_SEC
        replacement_ttl = min(rem_ttl, MARKET_ESCALATION_RETRY_TTL_SEC)
    else:
        replacement_ttl = max(60.0, effective_ttl - age_sec) if has_explicit_ttl else None
    outbox_kwargs = _build_replace_place_kwargs(
        symbol, order_type, quantity, new_price, provider_name, owner=owner,
        replace_kind=replace_kind, replace_post_only=replace_post_only,
        replace_bypass_guards=replace_bypass_guards, replace_wait_for_trend=replace_wait_for_trend,
        escalate_to_market=escalate_to_market,
        extra={"prefix": replace_pfx, "parent_client_order_id": cid, "parent_owner": owner},
    )
    replacement_id = order_retry.enqueue(
        symbol, order_type, quantity,
        outbox_kwargs,
        requested_price=new_price, ref_price=current_price,
        failure_reason="submit_pending",
        provider_name=provider_name, kind=replace_kind,
        lifecycle="awaiting_cancel", replaces_order_id=order_id,
        replaces_original_qty=original_quantity,
        ttl_sec=replacement_ttl)
    claimed = (
        order_retry.claim(
            [replacement_id],
            lease_sec=order_retry.RETRY_CLAIM_LEASE_SEC)
        if replacement_id else []
    )
    if not claimed:
        print(
            f"The {order_type} replacement could not be persisted and "
            "leased; the existing order remains active."
        )
        return None
    replacement_claim = claimed[0]
    claim_sub_state = (clean_scalar_str(replacement_claim.get("submission_state")) or "").lower()
    if claim_sub_state in {"unknown", "producer_claimed"} or bool(replacement_claim.get("status_error")):
        # Never re-submit or delete an unreconciled in-flight/ambiguous replacement claim;
        # release it immediately for order_retry_worker reconciliation and apply cooldown.
        order_retry.complete_claim(replacement_claim, "release")
        _record_reprice_refusal_cooldown(oid_str, f"reconciliation_pending:{claim_sub_state or 'status_error'}")
        print(
            f"The {order_type} replacement for order {order_id} has pending reconciliation "
            f"(submission_state={claim_sub_state or 'none'}); deferring to outbox reconciler."
        )
        return None
    client_order_id = rc.record_client_order_id(replacement_claim)
    if not client_order_id:
        order_retry.complete_claim(replacement_claim, "success")
        print(
            f"The {order_type} replacement has no durable client ID;",
            "the existing order remains active.",
        )
        return None

    permit_res = _acquire_replacement_permit(
        symbol=symbol,
        order_type=order_type,
        quantity=quantity,
        new_price=new_price,
        provider_name=provider_name,
        replace_kind=replace_kind,
        escalate_to_market=escalate_to_market,
        oid_str=oid_str,
        replacement_claim=replacement_claim,
        check_filters=True,
        refusal_label="before cancellation",
    )
    if permit_res is None:
        return None
    cache_permit, preflight_qty = permit_res
    return replacement_claim, client_order_id, cache_permit, preflight_qty


def _dispatch_native_or_cancel_replace(
    *,
    symbol: str,
    order_type: str,
    order_id,
    oid_str: str,
    price,
    price_f: float,
    new_price: float,
    quantity: float,
    original_quantity: float,
    provider_name: str,
    replacement_claim: dict,
    client_order_id: str,
    cache_permit,
    preflight_qty,
    replace_bypass_guards: list[str],
    replace_wait_for_trend: bool,
    replace_post_only: bool = True,
    escalate_to_market: bool = False,
    owner: str = "monitororder",
    orders: dict,
    initial_prices: dict,
) -> None:
    """Execute atomic native replace when supported, else cancel + reconcile status + submit replacement."""
    native_cancel_only = False
    native_venue_rejected = False
    native_refused = False
    lookup_confirmed_absent = False
    prechecked_status = None
    replace_kind = "monitor_order_replace_market" if escalate_to_market else "monitor_order_replace"
    if not escalate_to_market and _native_replace_enabled_for(symbol, provider_name):
        refreshed_claim = order_retry.begin_claimed_submit(replacement_claim)
        if refreshed_claim is None:
            print(
                f"The durable replacement claim for order {order_id} changed "
                "before dispatch; no replacement is submitted by this process."
            )
            return
        replacement_claim = refreshed_claim
        locked_balance = quantity if order_type == "SELL" else quantity * price_f
        native_outcome = {}
        native_kw = _build_replace_place_kwargs(
            symbol, order_type, quantity, new_price, provider_name, owner=owner,
            replace_kind="monitor_order_replace", replace_post_only=replace_post_only,
            replace_bypass_guards=replace_bypass_guards, replace_wait_for_trend=replace_wait_for_trend,
            escalate_to_market=False, bypass_as_set=True,
            extra={
                "caller_owns_retry": True, "client_order_id": client_order_id,
                "replaces_order_id": order_id, "replaces_locked_balance": locked_balance,
                "_outcome_context": native_outcome, "cache_permit": cache_permit,
            },
        )
        try:
            native_order = mkt.place(symbol, order_type, new_price, quantity, **native_kw)
        except Exception as exc:  # noqa: BLE001
            native_order = None
            native_outcome.update(state="unknown", reason=f"replacement_exception:{exc}")
        lookup_confirmed_absent = False
        lookup_error: Optional[Exception] = None
        if native_order is None and native_outcome.get("state") != "refused":
            try:
                found = mkt.order_by_client_id(
                    symbol, client_order_id, provider_name=provider_name
                )
                if isinstance(found, dict) and extract_order_id(found) is not None:
                    native_order = found
                elif found is None:
                    lookup_confirmed_absent = True
            except Exception as exc:  # noqa: BLE001
                lookup_error = exc
        if native_order:
            eff_qty = (
                quantity
                if isinstance(native_order, dict) and native_order.get("amended_in_place")
                else (safe_pos_float(native_outcome.get("submitted_qty"), default=quantity) or quantity)
            )
            _record_replacement_success(
                {**replacement_claim, "qty": eff_qty},
                native_order,
                provider_name=provider_name,
                symbol=symbol,
                order_type=order_type,
                order_id=order_id,
                oid_str=oid_str,
                price=price,
                price_f=price_f,
                new_price=new_price,
                quantity=eff_qty,
                orders=orders,
                initial_prices=initial_prices,
            )
            return
        native_reason = clean_scalar_str(native_outcome.get("reason")) or ""
        native_refused = native_outcome.get("state") == "refused"
        if not native_refused and not lookup_confirmed_absent:
            # Ambiguous native replacement without confirmed absence of the child order:
            # preserve anchor price & near-market dwell under child CIDs (including 128-bit venue CID)
            # in case the replacement landed on venue, and defer to outbox reconciliation.
            _carry_over_replacement_tracking(
                order_id=order_id,
                oid_str=oid_str,
                price_f=price_f,
                client_order_id=client_order_id,
                symbol=symbol,
                provider_name=provider_name,
                initial_prices=initial_prices,
            )
            unk_reason = native_reason or (
                f"native_replace_lookup_error:{lookup_error}" if lookup_error else "native_replace_unknown"
            )
            order_retry.complete_claim(
                replacement_claim,
                "failure",
                failure_reason=unk_reason,
                submission_state="unknown",
            )
            _record_reprice_refusal_cooldown(oid_str, unk_reason)
            print(
                f"The native {order_type} replacement for order {order_id} returned an ambiguous "
                f"outcome ({unk_reason}); reconciling child client_order_id={client_order_id} "
                "before any further submission."
            )
            return
        native_venue_rejected = native_refused and parse_venue_status_reason(native_reason) is not None
        if native_refused and not native_venue_rejected and native_reason not in {"replace_not_attempted", "replace_cancel_only"}:
            order_retry.complete_claim(replacement_claim, "success")
            cd_sec, cd_tier = _record_reprice_refusal_cooldown(oid_str, native_reason or "refused")
            print(
                f"The {order_type} replacement was refused before cancellation: "
                f"{native_reason or 'refused'} (tier={cd_tier}, cooldown={cd_sec:.0f}s). The existing order remains active."
            )
            return
        native_cancel_only = (native_reason == "replace_cancel_only") or native_venue_rejected
        if not native_cancel_only and not native_refused and lookup_confirmed_absent:
            # Ambiguous native cancelReplace whose child order is confirmed absent:
            # verify parent order status BEFORE preflight/cancel so an already-canceled
            # parent is treated as cancel-only rather than silently dropped.
            try:
                pre_status = mkt.order_status(symbol, str(order_id))
            except Exception as exc:  # noqa: BLE001
                _carry_over_replacement_tracking(
                    order_id=order_id,
                    oid_str=oid_str,
                    price_f=price_f,
                    client_order_id=client_order_id,
                    symbol=symbol,
                    provider_name=provider_name,
                    initial_prices=initial_prices,
                )
                order_retry.complete_claim(
                    replacement_claim,
                    "status_error",
                    failure_reason=str(exc),
                    submission_state="refused",
                )
                _record_reprice_refusal_cooldown(oid_str, "cancel_status_error")
                print(
                    f"The native replacement for {order_id} confirmed child absent, "
                    f"but parent status reconciliation failed: {exc}. Deferring safely."
                )
                return
            pre_venue_st = str(pre_status.venue_status or "").upper()
            if is_confirmed_cancel_order_status(pre_status):
                native_cancel_only = True
                prechecked_status = pre_status
            elif pre_status.terminal:
                order_retry.complete_claim(replacement_claim, "success", submission_state="refused")
                _clear_initial_order_price(initial_prices, order_id, oid_str)
                print(
                    f"Order {order_id} reconciled as terminal ({pre_venue_st or pre_status.status}) "
                    "after child-absent native replace; no replacement is submitted."
                )
                return
            elif pre_venue_st in {"PENDING_CANCEL", "CANCELING", "CANCELLING"}:
                _carry_over_replacement_tracking(
                    order_id=order_id,
                    oid_str=oid_str,
                    price_f=price_f,
                    client_order_id=client_order_id,
                    symbol=symbol,
                    provider_name=provider_name,
                    initial_prices=initial_prices,
                )
                order_retry.complete_claim(replacement_claim, "release", submission_state="refused")
                print(
                    f"Order {order_id} is {pre_venue_st} after child-absent native replace; "
                    "keeping durable replacement awaiting cancel."
                )
                return
        if native_cancel_only:
            try:
                cache_permit = mkt.preflight_order(
                    symbol, order_type, preflight_qty, new_price,
                    market=False, kind="monitor_order_replace",
                )
            except Exception:
                cache_permit = None
        else:
            fallback_permit = _acquire_replacement_permit(
                symbol=symbol,
                order_type=order_type,
                quantity=quantity,
                new_price=new_price,
                provider_name=provider_name,
                replace_kind="monitor_order_replace",
                escalate_to_market=False,
                oid_str=oid_str,
                replacement_claim=replacement_claim,
                preflight_qty=preflight_qty,
                check_filters=False,
                refusal_label="before fallback cancellation",
            )
            if fallback_permit is None:
                return
            cache_permit, _ = fallback_permit

    fallback_submission_kw = (
        {"submission_state": "refused"} if (native_refused or lookup_confirmed_absent) else {}
    )
    if native_cancel_only:
        cancel_confirmed = True
    else:
        try:
            cancel_confirmed = api.cancel_order(symbol, order_id) is not False
        except Exception as exc:  # noqa: BLE001
            cancel_confirmed = False
            print(
                f"The cancel request for order {order_id} raised {exc}; "
                "reconciling venue status before deciding on replacement."
            )
    if prechecked_status is not None:
        status = prechecked_status
    else:
        try:
            status = mkt.order_status(symbol, str(order_id))
        except Exception as exc:  # noqa: BLE001
            _carry_over_replacement_tracking(
                order_id=order_id,
                oid_str=oid_str,
                price_f=price_f,
                client_order_id=client_order_id,
                symbol=symbol,
                provider_name=provider_name,
                initial_prices=initial_prices,
            )
            order_retry.complete_claim(
                replacement_claim, "status_error",
                failure_reason=str(exc),
                **fallback_submission_kw)
            _record_reprice_refusal_cooldown(oid_str, "cancel_status_error")
            print(
                f"The cancellation of {order_id} is ambiguous and status "
                f"reconciliation failed: {exc}. The durable replacement "
                "remains non-submittable and is deferred."
            )
            return
    venue_status = str(status.venue_status or "").upper()
    if is_confirmed_cancel_order_status(status) and not cancel_confirmed:
        # Someone else canceled it first (normally its owner, which re-submits on its own loop):
        # placing our replacement too would duplicate the intent.
        order_retry.complete_claim(replacement_claim, "success", **fallback_submission_kw)
        _clear_initial_order_price(initial_prices, order_id, oid_str)
        print(f"Order {order_id} was already canceled by its owner; no replacement is submitted.")
        return
    if not is_confirmed_cancel_order_status(status):
        drop_unconfirmed = status.terminal or not cancel_confirmed or native_venue_rejected
        if not drop_unconfirmed:
            _carry_over_replacement_tracking(
                order_id=order_id,
                oid_str=oid_str,
                price_f=price_f,
                client_order_id=client_order_id,
                symbol=symbol,
                provider_name=provider_name,
                initial_prices=initial_prices,
            )
        order_retry.complete_claim(
            replacement_claim,
            "success" if drop_unconfirmed else "release",
            **fallback_submission_kw,
        )
        if status.terminal:
            _clear_initial_order_price(initial_prices, order_id, oid_str)
        elif not cancel_confirmed:
            cd_sec, cd_tier = _record_reprice_refusal_cooldown(oid_str, "cancel_not_confirmed")
            print(
                f"Order {order_id} reconciled as {venue_status or 'UNKNOWN'} after unconfirmed cancel "
                f"(tier={cd_tier}, cooldown={cd_sec:.0f}s); no replacement is submitted."
            )
            return
        print(
            f"Order {order_id} reconciled as {venue_status or 'UNKNOWN'}; "
            "no replacement is submitted."
        )
        return

    quantity_rem = order_retry.compute_replacement_qty(original_quantity, status)
    activation = (
        order_retry.activate_claimed_replacement(
            replacement_claim, quantity_rem, rotate_client_order_id=native_venue_rejected
        )
        if quantity_rem is not None
        else None
    )
    if activation == "resolved":
        _clear_initial_order_price(initial_prices, order_id, oid_str)
        return
    if activation != "activated":
        order_retry.complete_claim(
            replacement_claim, "status_error", failure_reason="cancel_activation_failed"
        )
        refreshed_claim = None
        skip_msg = (
            f"The durable replacement for order {order_id} could not be "
            "activated after cancellation; no replacement is submitted."
        )
    else:
        refreshed_claim = order_retry.begin_claimed_submit(replacement_claim)
        skip_msg = (
            f"The durable replacement claim for order {order_id} changed "
            "before dispatch; no replacement is submitted by this process."
        )
    if refreshed_claim is None:
        print(skip_msg)
        return
    replacement_claim = refreshed_claim
    client_order_id = order_retry.record_client_order_id(replacement_claim) or client_order_id

    outcome = {}
    place_kw = _build_replace_place_kwargs(
        symbol, order_type, quantity_rem, new_price, provider_name, owner=owner,
        replace_kind=replace_kind, replace_post_only=replace_post_only,
        replace_bypass_guards=replace_bypass_guards, replace_wait_for_trend=replace_wait_for_trend,
        escalate_to_market=escalate_to_market, bypass_as_set=True,
        extra={
            "caller_owns_retry": True, "client_order_id": client_order_id,
            "_outcome_context": outcome, "cache_permit": cache_permit,
        },
    )
    try:
        new_order = mkt.place(symbol, order_type, new_price, quantity_rem, **place_kw)
    except Exception as exc:  # noqa: BLE001
        new_order = None
        outcome.update(state="unknown", reason=f"replacement_exception:{exc}")

    if new_order:
        _record_replacement_success(
            replacement_claim,
            new_order,
            provider_name=provider_name,
            symbol=symbol,
            order_type=order_type,
            order_id=order_id,
            oid_str=oid_str,
            price=price,
            price_f=price_f,
            new_price=new_price,
            quantity=quantity_rem,
            orders=orders,
            initial_prices=initial_prices,
            escalate_to_market=escalate_to_market,
        )
    else:
        failure_reason = str(outcome.get("reason") or "replacement_not_accepted")
        submission_state = "refused" if outcome.get("state") == "refused" else "unknown"
        eff_post_only = _parse_bool_flag(outcome.get("post_only"), replace_post_only)
        claim_outcome, rotate_cid = resolve_outbox_failure_action(
            failure_reason,
            submission_state=submission_state,
            is_market=escalate_to_market,
            post_only=eff_post_only,
            allow_post_only_retry=not escalate_to_market,
            drop_permanent_disposition=False,
            extra_terminal_reasons=frozenset({"execution_disabled", "trading_disabled"}),
        )
        terminal_pre_submit_refusal = claim_outcome == "success"
        order_retry.complete_claim(
            replacement_claim, claim_outcome,
            failure_reason=failure_reason,
            submission_state=submission_state,
            rotate_client_order_id=rotate_cid,
        )
        if terminal_pre_submit_refusal:
            _clear_initial_order_price(initial_prices, order_id, oid_str)
            print(
                f"The {order_type} replacement was refused before submit "
                f"after old order {order_id} was canceled; the stale "
                f"replacement intent was removed ({failure_reason}).")
        else:
            persisted_rec = order_retry.get(replacement_claim.get("id")) if rotate_cid else None
            carry_cid = (
                order_retry.record_client_order_id(persisted_rec)
                if isinstance(persisted_rec, dict)
                else None
            ) or client_order_id
            # Preserve anchor price and near-market dwell clock under child client_order_id
            # (base CID for revision bumps + venue 128-bit CID) so outbox-retried replacements inherit them.
            _carry_over_replacement_tracking(
                order_id=order_id,
                oid_str=oid_str,
                price_f=price_f,
                client_order_id=carry_cid,
                symbol=symbol,
                provider_name=provider_name,
                initial_prices=initial_prices,
            )
            print(
                f"The {order_type} replacement was not accepted immediately; "
                "the persisted intent stays in the shared outbox for a retry."
            )


def _carry_over_replacement_tracking(
    *,
    order_id,
    oid_str: str,
    price_f: float,
    client_order_id: str,
    symbol: str,
    provider_name: str,
    initial_prices: dict,
) -> None:
    """Copy anchor price and near-market dwell timestamp onto child replacement CID keys."""
    if not client_order_id:
        return
    orig_init_px = safe_pos_float(initial_prices.get(order_id), default=None)
    if orig_init_px is None:
        orig_init_px = safe_pos_float(initial_prices.get(oid_str), default=None) or price_f
    prev_near_ts = safe_pos_float(_near_market_since.get(oid_str), default=None)
    child_cids = list(_cid_lookup_keys(client_order_id))
    prov_obj = _resolve_provider(symbol, provider_name)
    derive_fn = getattr(prov_obj, "derive_client_order_id", None) if prov_obj is not None else None
    if callable(derive_fn):
        try:
            venue_cid = clean_scalar_str(derive_fn(client_order_id))
            if venue_cid and venue_cid not in child_cids:
                child_cids.append(venue_cid)
        except Exception:
            pass
    for c_key in child_cids:
        lru_dict_put(initial_prices, c_key, orig_init_px, MAX_TRACKED_ORDER_IDS)
        if prev_near_ts is not None:
            lru_dict_put(_near_market_since, c_key, prev_near_ts, MAX_TRACKED_ORDER_IDS)
    _mark_state_dirty()


def monitor_open_orders_by_type(
    symbol,
    order_type,
    failed_orders=None,
    *,
    custom_ttl_map: dict | None = None,
    accepted_owner_map: dict | None = None,
    _cycle_maps: list[tuple[dict, dict]] | None = None,
):
    """Reprice eligible open orders without owning a second retry loop.

    Each replacement is persisted as ``awaiting_cancel`` before the old venue
    order is touched. Only explicit venue confirmation of cancellation makes that
    durable record submittable. ``failed_orders`` remains a compatibility-only
    argument for legacy callers; this function neither writes nor drains it.
    """
    if clean_upper_scalar(symbol) is None:
        return
    order_type_u = normalize_side(order_type)
    if order_type_u not in ("BUY", "SELL"):
        return
    order_type = order_type_u

    provider_name = _resolve_provider_name(symbol)
    orders = api.get_open_orders(order_type, symbol)
    if isinstance(orders, dict):
        pair_key = (clean_upper_scalar(symbol) or str(symbol).upper(), order_type)
        if pair_key in _warmup_pending_pairs:
            _seed_warmup_orders(orders)
            _warmup_pending_pairs.discard(pair_key)
    has_orders = bool(orders and isinstance(orders, dict))
    current_price = safe_pos_float(api.get_current_price(symbol), default=None) if has_orders else None
    if not has_orders or current_price is None:
        print(
            f"For {symbol} there are no open {order_type} orders to begin with."
            if not has_orders
            else "Could not obtain the current price."
        )
        return

    print(f"The current price : {format_price_log(current_price)}")
    eff_min_proc, _eff_mid_proc, _eff_max_proc, _eff_initial_max_proc = order_lifecycle.resolve_dynamic_reprice_bounds(
        symbol,
        current_price,
        min_proc=MIN_PROC,
        tick_cushion=TICK_CUSHION,
        max_proc=MAX_PROC,
        initial_max_proc=INITIAL_MAX_PROC,
        market_api=mkt,
        tick_cache=_SYMBOL_TICK_SIZE_CACHE,
    )
    vol_1h_pct = resolve_cached_volatility_1h_pct(symbol)
    near_market_band_pct = order_lifecycle.resolve_near_market_band_pct(
        symbol,
        current_price,
        vol_1h_pct=vol_1h_pct,
        min_proc=MIN_PROC,
        tick_cushion=TICK_CUSHION,
        market_api=mkt,
        tick_cache=_SYMBOL_TICK_SIZE_CACHE,
    )
    tick_band_overflow = max(0.0, near_market_band_pct - order_lifecycle.NEAR_MARKET_BAND_CAP_PCT)
    eff_max_drift_cap = (
        MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT + tick_band_overflow
        if MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT > 0
        else None
    )
    adverse_drift_cap_pct = order_lifecycle.resolve_adverse_drift_cap_pct(
        near_market_band_pct,
        max_cap_pct=eff_max_drift_cap,
    )
    eff_reprice_offset = eff_min_proc / 100.0
    use_crossing = allows_near_market_crossing(provider_name, symbol)
    replace_post_only = not use_crossing

    initial_prices = initial_sell_prices if order_type == "SELL" else initial_buy_prices
    if isinstance(_cycle_maps, list) and custom_ttl_map is None and accepted_owner_map is None:
        if not _cycle_maps:
            _cycle_maps.append(_resolve_accepted_order_maps())
        cached_maps = _cycle_maps[0]
        if len(cached_maps) == 3:
            custom_ttl_map, accepted_owner_map, accepted_cid_map = cached_maps
        else:
            custom_ttl_map, accepted_owner_map = cached_maps
            accepted_cid_map = {}
    else:
        custom_ttl_map, accepted_owner_map, accepted_cid_map = _resolve_accepted_order_maps(
            custom_ttl_map, accepted_owner_map
        )

    replace_bypass_guards = sorted(REPLACE_BYPASS_GUARDS)
    replace_wait_for_trend = False

    for order_id in list(orders.keys()):
        order = orders[order_id]
        if not isinstance(order, dict):
            continue
        price = extract_order_price(order, default=0.0)
        if not price or price <= 0:
            print(f"Invalid price ({price}) for order {order_id}, skipping.")
            continue

        oid_str = clean_order_id_str(order_id) or clean_order_id_str(order)
        if not oid_str:
            print(f"Invalid order ID ({order_id}) for {symbol}, skipping.")
            continue
        cid = rc.extract_client_order_id(order, default="") or ""
        order_ts = extract_timestamp_s(order, default=0.0) or 0.0
        owner = order_retry.resolve_tracked_order_owner(
            oid_str,
            cid,
            symbol=symbol,
            event_ts_s=order_ts if order_ts > 0 else None,
            accepted_owner_map=accepted_owner_map,
        )
        is_manual_owner = _is_manual_order(owner, cid)
        effective_owner = "manual" if is_manual_owner else owner

        tracked_cid = accepted_cid_map.get(oid_str) or ""
        if rc.order_matches_owner(cid, "monitororder") or rc.order_matches_owner(tracked_cid, "monitororder") or any(
            k in _near_market_since or k in initial_prices for k in _cid_lookup_keys(cid, tracked_cid)
        ):
            _derived_replacement_order_ids.add(oid_str)
        already_notified = oid_str in _notified_placed_order_ids
        _notified_placed_order_ids.add(oid_str)
        if (
            not already_notified
            and oid_str not in _derived_replacement_order_ids
            and _monitororder_initialized
            and _should_notify_order_launched(owner)
        ):
            _notify_order_launched(
                symbol, order_type, order_id, price, extract_order_qty(order), owner=owner, venue=provider_name
            )

        expired_handled, age_sec, effective_ttl = _expire_open_order_if_ttl_exceeded(
            symbol=symbol,
            order_type=order_type,
            order_id=order_id,
            oid_str=oid_str,
            cid=cid,
            owner=effective_owner,
            order=order,
            price=price,
            order_ts=order_ts,
            custom_ttl_map=custom_ttl_map,
            initial_prices=initial_prices,
            venue=provider_name,
        )
        if expired_handled:
            continue

        if not rc.is_order_repriceable_by_monitororder(cid, resolved_owner=effective_owner):
            print(f"Order {order_id} (owner='{effective_owner}', cid='{cid}') is protected from monitororder repricing; skipping.")
            continue

        price_f = safe_pos_float(price, default=0.0) or 0.0
        original_quantity = extract_orig_qty(order, default=None) or extract_order_qty(order, default=None)
        quantity = extract_remaining_qty(order, default=original_quantity)
        init_px_f = _seed_initial_order_price(
            order_id, oid_str, cid, price_f, initial_prices, extra_cid=tracked_cid
        )
        is_close_now = order_lifecycle.is_close_to_market(
            current_price, price, band_pct=near_market_band_pct, close_fn=are_close
        )
        now_eval_ts = time.time()
        near_market_age_sec = _evaluate_near_market_state(
            oid_str=oid_str,
            cid=cid,
            extra_cid=tracked_cid,
            is_manual_owner=is_manual_owner,
            is_close_now=is_close_now,
            order_ts=order_ts,
            age_sec=age_sec,
            now_ts=now_eval_ts,
        )

        if (cooldown_info := _active_reprice_refusal_cooldown(oid_str)) is not None:
            rem_s, prev_reason, prev_tier = cooldown_info
            print(
                f"[MONITORORDER] Order {order_id} reprice cooling down "
                f"({rem_s:.0f}s left, tier={prev_tier}, reason={prev_reason}); skipping."
            )
            continue

        escalate_to_market = False
        new_price = None
        if (
            MONITOR_MARKET_ESCALATION_ENABLED
            and is_close_now
            and near_market_age_sec >= MONITOR_MARKET_ESCALATION_SEC
            and original_quantity
            and quantity
        ):
            exec_policy = resolve_execution_policy(
                effective_owner,
                market_escalation_sec=MONITOR_MARKET_ESCALATION_SEC,
                market_escalation_max_drift_pct=adverse_drift_cap_pct,
            )
            pg_ok = _reprice_clears_profit_reference(
                symbol, order_type, current_price, provider_name, effective_owner
            )
            esc_ok, esc_reason = should_escalate_to_market(
                exec_policy,
                side=order_type,
                age_sec=near_market_age_sec,
                initial_price=init_px_f,
                current_price=current_price,
                remaining_qty=quantity,
                profit_guard_ok=pg_ok,
                crossing_fee_eligible=use_crossing,
            )
            if esc_ok:
                escalate_to_market = True
                new_price = current_price
                print(
                    f"[MONITORORDER] Order {order_id} ({effective_owner}) unfilled near-market for "
                    f"{near_market_age_sec:.0f}s (total age={age_sec:.0f}s >= {MONITOR_MARKET_ESCALATION_SEC:.0f}s); "
                    f"escalating remaining {quantity} {symbol} {order_type} to MARKET "
                    f"(ref={format_price_log(current_price)})."
                )
            elif esc_reason not in {"escalation_disabled", "timeout_not_reached"}:
                print(
                    f"[MONITORORDER] Order {order_id} ({effective_owner}) market escalation skipped "
                    f"({esc_reason}; near_age={near_market_age_sec:.0f}s); continuing LIMIT monitor."
                )

        if not escalate_to_market:
            new_price = _compute_reprice_target_price(
                symbol=symbol,
                order_type=order_type,
                order_id=order_id,
                oid_str=oid_str,
                cid=cid,
                price=price,
                price_f=price_f,
                current_price=current_price,
                eff_max_proc=near_market_band_pct,
                eff_initial_max_proc=adverse_drift_cap_pct,
                eff_reprice_offset=eff_reprice_offset,
                use_crossing=use_crossing,
                initial_prices=initial_prices,
            )
            if new_price is None:
                continue

            if not original_quantity or not quantity:
                print(
                    f"Order {order_id} has an invalid or unfilled remaining quantity; "
                    "it is not canceled or replaced."
                )
                continue

            if not _reprice_clears_profit_reference(symbol, order_type, new_price, provider_name, effective_owner):
                spot_improves_fill, _ = _improves_fill_monotonically(
                    symbol, order_type, current_price, price_f
                )
                if (
                    use_crossing
                    and spot_improves_fill
                    and _reprice_clears_profit_reference(symbol, order_type, current_price, provider_name, effective_owner)
                ):
                    new_price = current_price
                else:
                    print(
                        f"[MONITORORDER] {order_type} {symbol} reprice to {format_price_log(new_price)} "
                        f"does not clear the profit reference; keeping order {order_id} resting until TTL."
                    )
                    continue

        leased = _lease_replacement_and_preflight(
            symbol=symbol,
            order_type=order_type,
            order_id=order_id,
            oid_str=oid_str,
            cid=cid,
            owner=effective_owner,
            quantity=quantity,
            original_quantity=original_quantity,
            new_price=new_price,
            current_price=current_price,
            provider_name=provider_name,
            order_ts=order_ts,
            custom_ttl_map=custom_ttl_map,
            effective_ttl=effective_ttl,
            age_sec=age_sec,
            replace_bypass_guards=replace_bypass_guards,
            replace_wait_for_trend=replace_wait_for_trend,
            replace_post_only=replace_post_only,
            escalate_to_market=escalate_to_market,
        )
        if leased is None:
            continue
        replacement_claim, client_order_id, cache_permit, preflight_qty = leased

        _dispatch_native_or_cancel_replace(
            symbol=symbol,
            order_type=order_type,
            order_id=order_id,
            oid_str=oid_str,
            price=price,
            price_f=price_f,
            new_price=new_price,
            quantity=quantity,
            original_quantity=original_quantity,
            provider_name=provider_name,
            replacement_claim=replacement_claim,
            client_order_id=client_order_id,
            cache_permit=cache_permit,
            preflight_qty=preflight_qty,
            replace_bypass_guards=replace_bypass_guards,
            replace_wait_for_trend=replace_wait_for_trend,
            replace_post_only=replace_post_only,
            escalate_to_market=escalate_to_market,
            owner=effective_owner,
            orders=orders,
            initial_prices=initial_prices,
        )

    for tracked_set in (
        _notified_placed_order_ids,
        _notified_expired_order_ids,
        _derived_replacement_order_ids,
        _seen_outside_band_order_ids,
    ):
        if len(tracked_set) > MAX_TRACKED_ORDER_IDS:
            tracked_set.trim(5000)
    save_monitororder_state()


def _clear_initial_order_price(initial_prices: dict, order_id: object, oid_str: str) -> None:
    _, removed = _pop_order_id_float(
        initial_prices, order_id, oid_str, exact_nonneg_int(oid_str, default=None)
    )
    for tracking_map in (_near_market_since, _reprice_refusal_cooldowns):
        if tracking_map.pop(oid_str, None) is not None:
            removed = True
    for tracking_set in (_seen_outside_band_order_ids, _derived_replacement_order_ids):
        if oid_str in tracking_set:
            tracking_set.discard(oid_str)
            removed = True
    if removed:
        _mark_state_dirty()


def _seed_warmup_orders(orders: dict) -> None:
    for oid in orders.keys():
        clean_oid = clean_order_id_str(oid)
        if clean_oid:
            _notified_placed_order_ids.add(clean_oid)
        _notified_placed_order_ids.add(str(oid))


def warmup_open_orders():
    """Seed existing open orders into tracking sets and reload persisted drift/anti-churn state."""
    global _monitororder_initialized
    if _monitororder_state_path is not None or not _api_is_mocked():
        load_monitororder_state(_monitororder_state_path)
    _warmup_pending_pairs.clear()
    for symbol in sym.monitored_order_symbols():
        sym_key = clean_upper_scalar(symbol) or str(symbol).upper()
        for side in ("SELL", "BUY"):
            pair_key = (sym_key, side)
            try:
                orders = api.get_open_orders(side, symbol)
                if isinstance(orders, dict):
                    _seed_warmup_orders(orders)
                else:
                    _warmup_pending_pairs.add(pair_key)
            except Exception as exc:
                _warmup_pending_pairs.add(pair_key)
                print(f"[MONITORORDER] Warmup error for {symbol} {side}: {exc}")
    _monitororder_initialized = True


if __name__ == "__main__":
    raise SystemExit("monitororder standalone loop is retired; run order_executor_worker.py instead.")
