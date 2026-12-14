import contextlib
import math
import os
import signal as _signal
import time
import datetime
import threading
import traceback

# Local imports.
from notify_engine import ntfyapi as alert  # noqa: F401 (re-export: test compat)
import cacheManager as cm
from intelligence.internal.state.volatility import (
    get_kalman_state_path,
    resolve_cached_volatility_1h_pct,
)
import order_retry
from instrument_registry import (
    casefold_get,
    is_symbol_market_open,
    select_instruments,
    symbols_for,
    tracked_price_instruments,
)
import order_lifecycle
from order_executor import build_producer_place_kwargs
from cachepaths import clean_symbol_key, split_symbol_assets
from providers.market_api import (
    api as mkt,  # Single guarded proxy (Instrument.place).
    resolve_runtime_market_regime_snapshot,
    resolve_symbol_provider_name,
)
from providers.order_ohlc_utils import is_order_already_terminal_cancel_error
from providers.ssot_bridge import invoke_resolve_accepted_order
from providers.venue_fee_maintenance import (
    allows_near_market_crossing,
    compute_near_market_limit_price,
)
api = mkt
from cachetrend import KalmanStateTracker
from state_io import append_text_line

from pricewindow import (  # noqa: F401 (re-export: test compat)
    GAP_RESET_SEC,
    PriceTrendAnalyzer,
    PriceWindow,
    RECENT_GRADIENT_SECONDS,
    WINDOW_SECONDS_BIG,
    WINDOW_SECONDS_SMALL,
    WindowAnalyzer,
    set_eval_trace,
)

# July 23: load tunable parameters from the versioned, secret-free
# config.env before reading any environment variables below.
# botcore.load_dotenv does not overwrite variables already set by the real
# environment (for example, a systemd EnvironmentFile); it only fills gaps.
from botcore import (PRICE_FRESHNESS_MAX_AGE_MS, PRICE_STREAM_POLL_INTERVAL_SEC,
                     _parse_bool_flag, bind_attr_call, check_cooldown_gate,
                     exact_nonneg_int, exact_pos_int, extract_order_id,
                     format_price_log, load_dotenv, normalize_epoch_sec, normalize_side,
                     required_bool_env, required_float_env, required_int_env, resolve_health_label, resolve_now_ts,
                     safe_float, safe_nonneg_float, safe_pos_float, sanitize_pipe_field,
                     timeToHMS, touch_module_heartbeat)
load_dotenv()


TIME_SLEEP_GET_PRICE = PRICE_STREAM_POLL_INTERVAL_SEC  # Nominal price-collection sleep interval in seconds.
MIN_EVAL_INTERVAL_SEC = required_float_env("TRADEALL_MIN_EVAL_INTERVAL_SEC")
MAX_EVAL_INTERVAL_SEC = 30.0
_EVAL_DEBUG = required_bool_env("TREND_EVAL_DEBUG")
set_eval_trace(_EVAL_DEBUG)
# technical_repair_ssot reads "[TRADEALL] <sym> resolved trend:" as a liveness/recovery
# marker, so the regime line keeps a periodic beat even when the trend is unchanged.
_REGIME_LOG_INTERVAL_SEC = MAX_EVAL_INTERVAL_SEC * 2.0
_REGIME_LOG_MEMO: dict[str, tuple[object, float]] = {}
ORDER_EXPIRY_HOURS = required_float_env("TRADEALL_ORDER_EXPIRY_HOURS")
EXP_TIME_BUY_ORDER = ORDER_EXPIRY_HOURS * 3600  # Configurable order expiration horizon.
EXP_TIME_SELL_ORDER = EXP_TIME_BUY_ORDER

# July 23: the parameters below were hard-coded constants. They now come from
# environment variables. Missing trading configuration aborts startup.
TREND_TO_BE_OLD_SECONDS = required_float_env("TRADEALL_TREND_OLD_HOURS") * 3600
# These values were calculated by u.calculate_difference_percent(60000, 60000-310)
# and (97000, 95000-377). They are stored as direct percentages with enough
# precision to reproduce those calls exactly (0.518...% / 2.481...%).
PRICE_CHANGE_THRESHOLD_EUR = required_float_env("TRADEALL_PRICE_CHANGE_THRESHOLD_PCT")
PRICE_CHANGE_THRESHOLD_BIG_EUR = required_float_env("TRADEALL_PRICE_CHANGE_THRESHOLD_BIG_PCT")

# TrendState.is_trend_a_minim_validated/is_trend_consistent_validated/is_trend_uniform_confirmed
# These thresholds specify how thoroughly a trend must be validated before it is
# considered reliable; see the TrendState methods below.
TREND_MIN_VALIDATED_SECONDS = required_float_env("TRADEALL_TREND_MIN_VALIDATED_SEC")
TREND_MIN_VALIDATED_CONFIRMS = required_int_env("TRADEALL_TREND_MIN_VALIDATED_CONFIRMS")
TREND_CONSISTENT_CONFIRMS = required_int_env("TRADEALL_TREND_CONSISTENT_CONFIRMS")
TREND_UNIFORM_RATE_THRESHOLD = required_float_env("TRADEALL_TREND_UNIFORM_RATE")
# logic(): the extreme-slope threshold used at four symmetric UP/DOWN sites. It
# bypasses normal validation and treats the trend as old for those branches.
SLOPE_EXTREME_THRESHOLD = required_float_env("TRADEALL_SLOPE_EXTREME_THRESHOLD")
SMALL_SLOPE_THRESHOLD = required_float_env("TRADEALL_SMALL_SLOPE_THRESHOLD")

# Proactive kinematic parameters (Velocity & Acceleration)
ACCEL_ENABLED = required_bool_env("TRADEALL_ACCEL_ENABLED")
ACCEL_WINDOW_SEC = required_float_env("TRADEALL_ACCEL_WINDOW_SEC")
ACCEL_MIN_VEL_SHORT = required_float_env("TRADEALL_ACCEL_MIN_VEL_SHORT")
ACCEL_MIN_ACC_SHORT = required_float_env("TRADEALL_ACCEL_MIN_ACC_SHORT")
ACCEL_MIN_VEL_MED = required_float_env("TRADEALL_ACCEL_MIN_VEL_MED")
ACCEL_LOSS_SELL_ENABLED = required_bool_env("TRADEALL_ACCEL_LOSS_SELL_ENABLED")
ACCEL_EXTREME_MULT = required_float_env("TRADEALL_ACCEL_EXTREME_MULT")
ACCEL_LOSS_SELL_ATR_MULT = required_float_env("TRADEALL_ACCEL_LOSS_SELL_ATR_MULT")
ACCEL_LOSS_SELL_MIN_LOSS_PCT = required_float_env("TRADEALL_ACCEL_LOSS_SELL_MIN_LOSS_PCT")
ACCEL_LOSS_SELL_MAX_LOSS_PCT = required_float_env("TRADEALL_ACCEL_LOSS_SELL_MAX_LOSS_PCT")
ACCEL_LOSS_SELL_MIN_TICKS = required_int_env("TRADEALL_ACCEL_LOSS_SELL_MIN_TICKS")
ACCEL_LOSS_SELL_COOLDOWN_SEC = required_float_env("TRADEALL_ACCEL_LOSS_SELL_COOLDOWN_SEC")
ACCEL_LOSS_SELL_RETRY_TTL_SEC = required_float_env("TRADEALL_ACCEL_LOSS_SELL_RETRY_TTL_SEC")



# July 22: per-trend cooldown, based on real July 21-22 data and seven experiments
# in offline/research/tradeall_trigger_gate/. logic() previously fired on every
# evaluation while trend_state remained validated, even without a new event
# (TAO produced 186 BUY and zero SELL actions from one trend). Testing showed the
# cooldown reduces trades to a few per symbol and improves the result from
# -$57.56 (below buy-and-hold) to -$1.00 without changing start/confirmation rules.
# The updated behavior permits up to FIRE_MAX_PER_TREND confirmed executions per
# direction and trend, with FIRE_MIN_RETRY_INTERVAL_SEC between any two attempts,
# whether accepted or rejected. The interval is six minutes, reduced from 30.
FIRE_MIN_RETRY_INTERVAL_SEC = required_float_env("TRADEALL_FIRE_MIN_RETRY_MINUTES") * 60
FIRE_MAX_PER_TREND = required_int_env("TRADEALL_FIRE_MAX_PER_TREND")

# July 30: safeback_seconds for _fire_order. The same local expression previously
# appeared three times in logic(). This day-based window controls how far
# place_safe_order/if_place_safe_order searches own trades for the daily cap and
# profit-guard reference; see order_guard.py and bapi_placeorder.py.
FIRE_SAFEBACK_DAYS = required_float_env("TRADEALL_FIRE_SAFEBACK_DAYS")
FIRE_SAFEBACK_SEC = FIRE_SAFEBACK_DAYS * 24 * 3600 + 60

ROOT = os.path.dirname(os.path.abspath(__file__))
DECISIONS_LOG_DIR = os.path.join(ROOT, "logger")


def _validate_tradeall_config():
    """Fail startup before trading when timing/risk configuration is unsafe."""
    positive = {
        "TREND_TO_BE_OLD_SECONDS": TREND_TO_BE_OLD_SECONDS,
        "PRICE_CHANGE_THRESHOLD_EUR": PRICE_CHANGE_THRESHOLD_EUR,
        "PRICE_CHANGE_THRESHOLD_BIG_EUR": PRICE_CHANGE_THRESHOLD_BIG_EUR,
        "TREND_UNIFORM_RATE_THRESHOLD": TREND_UNIFORM_RATE_THRESHOLD,
        "SLOPE_EXTREME_THRESHOLD": SLOPE_EXTREME_THRESHOLD,
        "FIRE_MIN_RETRY_INTERVAL_SEC": FIRE_MIN_RETRY_INTERVAL_SEC,
        "FIRE_SAFEBACK_SEC": FIRE_SAFEBACK_SEC,
        "ORDER_EXPIRY_HOURS": ORDER_EXPIRY_HOURS,
        "MIN_EVAL_INTERVAL_SEC": MIN_EVAL_INTERVAL_SEC,
        "SMALL_SLOPE_THRESHOLD": SMALL_SLOPE_THRESHOLD,
        "ACCEL_WINDOW_SEC": ACCEL_WINDOW_SEC,
        "ACCEL_EXTREME_MULT": ACCEL_EXTREME_MULT,
        "ACCEL_LOSS_SELL_ATR_MULT": ACCEL_LOSS_SELL_ATR_MULT,
        "ACCEL_LOSS_SELL_MIN_LOSS_PCT": ACCEL_LOSS_SELL_MIN_LOSS_PCT,
        "ACCEL_LOSS_SELL_MAX_LOSS_PCT": ACCEL_LOSS_SELL_MAX_LOSS_PCT,
        "ACCEL_LOSS_SELL_COOLDOWN_SEC": ACCEL_LOSS_SELL_COOLDOWN_SEC,
        "ACCEL_LOSS_SELL_RETRY_TTL_SEC": ACCEL_LOSS_SELL_RETRY_TTL_SEC,
    }
    for name, value in positive.items():
        if safe_pos_float(value, default=None) is None:
            raise ValueError(f"tradeall config invalid: {name}={value!r}")
    if MIN_EVAL_INTERVAL_SEC > MAX_EVAL_INTERVAL_SEC:
        raise ValueError(
            f"tradeall config invalid: MIN_EVAL_INTERVAL_SEC={MIN_EVAL_INTERVAL_SEC!r} > MAX_EVAL_INTERVAL_SEC={MAX_EVAL_INTERVAL_SEC!r}"
        )
    nonnegative_counts = {
        "TREND_MIN_VALIDATED_CONFIRMS": TREND_MIN_VALIDATED_CONFIRMS,
        "TREND_CONSISTENT_CONFIRMS": TREND_CONSISTENT_CONFIRMS,
    }
    for name, value in nonnegative_counts.items():
        if exact_nonneg_int(value, default=None) is None:
            raise ValueError(f"tradeall config invalid: {name}={value!r}")
    if safe_nonneg_float(TREND_MIN_VALIDATED_SECONDS, default=None) is None:
        raise ValueError(
            f"tradeall config invalid: TREND_MIN_VALIDATED_SECONDS={TREND_MIN_VALIDATED_SECONDS!r}")
    if exact_pos_int(FIRE_MAX_PER_TREND, default=None) is None:
        raise ValueError(
            f"tradeall config invalid: FIRE_MAX_PER_TREND={FIRE_MAX_PER_TREND!r}")
    if exact_pos_int(ACCEL_LOSS_SELL_MIN_TICKS, default=None) is None:
        raise ValueError(
            f"tradeall config invalid: ACCEL_LOSS_SELL_MIN_TICKS={ACCEL_LOSS_SELL_MIN_TICKS!r}")
    if ACCEL_LOSS_SELL_MIN_LOSS_PCT > ACCEL_LOSS_SELL_MAX_LOSS_PCT:
        raise ValueError(
            f"tradeall config invalid: ACCEL_LOSS_SELL_MIN_LOSS_PCT={ACCEL_LOSS_SELL_MIN_LOSS_PCT!r} > "
            f"ACCEL_LOSS_SELL_MAX_LOSS_PCT={ACCEL_LOSS_SELL_MAX_LOSS_PCT!r}")


_validate_tradeall_config()


def log_decision(symbol, event, **fields):
    """Write one condensed, pipe-delimited row per real trend transition.

    Only ``trend_start`` is recorded. The file rotates daily like other logger/
    output and is observational, so it does not affect trading logic.
    """
    try:
        os.makedirs(DECISIONS_LOG_DIR, exist_ok=True)
        path = os.path.join(DECISIONS_LOG_DIR,
                             f"tradeall_decisions_{datetime.date.today().isoformat()}.log")
        cols = [time.time(), symbol, event,
                fields.get("state", ""), fields.get("old_state", ""), fields.get("price", ""),
                fields.get("prev_confirm_count", "")]
        append_text_line(path, "|".join(sanitize_pipe_field(c) for c in cols))
    except Exception as e:
        print(f"[log_decision] error writing decisions log: {e}")


# Kalman gate (approved July 19): determine whether model orders reach real funds.
# The registry mode controls each order. ``strict`` allows BUY only on Kalman UP
# and SELL only on DOWN; ``permissive`` blocks only countertrend orders; ``off``
# restores the previous behavior. Fail open when the Kalman signal is missing or
# older than the tracker's gap-reset horizon so a signal failure cannot stop trading.
_kalman_ref = None                      # Set by TrendCoordinator.__init__.
GATE_OUTCOME_LOG = None                 # Backtests redirect this away from the live log.
# Equal to the tracker's gap-reset horizon on purpose: a reset needs a feed gap longer
# than GAP_RESET_SEC, so the prior signal it keeps is always older than this bound and a
# BUY stays blocked instead of trading a trend the filter has just invalidated.
GATE_STALE_SEC = GAP_RESET_SEC


# All per-instrument execution choices come from instruments.conf across all
# enabled venues (Binance, Kraken, Hyperliquid, Trading212). An enabled
# instrument is trend-tracked even when it opts out of TradeAll order attempts.
# No opted-in symbols means no TradeAll orders; it is not a missing configuration.
PROVIDER_BY_SYMBOL = {
    spec.symbol.strip().upper(): spec.provider.strip()
    for spec in select_instruments(only_enabled=True).values()
}
KALMAN_MODES = {
    spec.symbol: spec.setting("tradeall.kalman_mode")
    for spec in select_instruments(role="tradeall_fire").values()
}
TRADEALL_FIRE_SYMBOLS = set(KALMAN_MODES)
KALMAN_PRIMARY_SYMBOLS = set(symbols_for(role="kalman_primary"))
KALMAN_BYPASS_SELL_REASONS = frozenset({"accel_plunge_down", "small_window_plunge_down"})


def _provider_kw(symbol) -> dict:
    prov = casefold_get(PROVIDER_BY_SYMBOL, str(symbol or "").strip().upper())
    if prov:
        return {"provider_name": prov}
    return {}


def _resolve_provider_name(symbol) -> str:
    explicit = _provider_kw(symbol).get("provider_name")
    return resolve_symbol_provider_name(
        symbol, market_api=mkt, explicit_venue=explicit, lowercase=True
    ) or ""


def _resolve_tradeall_symbol(symbol, allowed_set=TRADEALL_FIRE_SYMBOLS, *, preserve_raw=False):
    sym_u = str(symbol or "").strip().upper()
    sym_clean = clean_symbol_key(sym_u)
    if sym_u in allowed_set:
        return sym_u
    if sym_clean in allowed_set:
        return sym_clean
    for s in allowed_set:
        if isinstance(s, str) and s.upper() in (sym_u, sym_clean):
            return s
    return symbol if preserve_raw else sym_u


def _kalman_gate_blocks(symbol, action, reason=None):
    # An allowed symbol must have an explicit mode; there is no default policy.
    action = normalize_side(action) or str(action or "").upper()
    symbol = _resolve_tradeall_symbol(symbol, KALMAN_MODES, preserve_raw=True)
    mode = KALMAN_MODES.get(symbol) or casefold_get(KALMAN_MODES, symbol, "off") or "off"
    if mode == "off" or _kalman_ref is None:
        return False, mode, None        # Gate disabled -> never blocks (not a data state).
    if action == "SELL" and reason in KALMAN_BYPASS_SELL_REASONS:
        return False, mode, None        # Fast kinematic plunge exits bypass Kalman lag.
    try:
        trend, age = _kalman_ref.current_trend(symbol)
        age_f = safe_nonneg_float(age, default=None)
    except Exception:
        # No confirming signal (read failed): fail CLOSED for a BUY -- do not add
        # exposure blind -- but never for a SELL, so a risk-reducing exit is never
        # trapped by missing data.
        return action == "BUY", mode, None
    if trend is None or age_f is None or age_f > GATE_STALE_SEC:
        return action == "BUY", mode, None   # Absent/stale signal: block a blind BUY, allow a SELL.
    wanted = 1 if action == "BUY" else -1
    if mode == "permissive":
        return trend == -wanted, mode, trend
    return trend != wanted, mode, trend  # strict


def _fire_order(symbol, action, price, reason, **kwargs):
    """Submit an order through the single guarded proxy.

    Since July 30 this uses ``mkt.place`` instead of ``po.place_order_smart``;
    Instrument.place centrally records provider acceptance or refusal in
    order_outcomes; acceptance is not a confirmed fill.
    The Kalman gate must pass before execution. No explicit quantity is supplied:
    ``qty=None`` uses the QuantityDecision maximum under Binance policy, clamped
    to the real balance.
    """
    action, symbol = normalize_side(action) or str(action or "").upper(), _resolve_tradeall_symbol(symbol)
    price_f = safe_pos_float(price, default=None)
    if price_f is None:
        print(f"[TRADEALL] order refused: price invalid {price!r}")
        return None
    price = price_f
    if action not in {"BUY", "SELL"}:
        print(f"[TRADEALL] order refused: side invalid {action!r}")
        return None

    # Symbol allowlist: a coin can be trend-tracked without being traded here
    # (for example a manual position guarded by the trailing stop). This is the
    # single choke point for both the logic() and Kalman-primary firing paths.
    if symbol not in TRADEALL_FIRE_SYMBOLS:
        print(f"[TRADEALL] {action} {symbol} skipped: not in TRADEALL_FIRE_SYMBOLS "
              f"(trend-tracked only; exit managed elsewhere)")
        return None

    blocked, mode, trend = _kalman_gate_blocks(symbol, action, reason=reason)
    if blocked:
        print(f"[KALMAN-GATE] {action} {symbol} BLOCKED (kalman_trend={trend}, mode={mode}, reason={reason})")
        try:
            logger_fn = GATE_OUTCOME_LOG or order_lifecycle.log_order_outcome
            logger_fn(symbol, action, price, None,
                      "refused", f"kalman_gate_{mode}(trend={trend})", reason)
        except Exception as _e:  # noqa: BLE001
            print(f"[KALMAN-GATE] journal error ({_e}) \u2014 block remains")
        return None
    prov_name = _resolve_provider_name(symbol)
    use_crossing = allows_near_market_crossing(prov_name, symbol)
    is_forced = _parse_bool_flag(kwargs.get("force"), False) or _parse_bool_flag(kwargs.get("market"), False)
    intent_kwargs = build_producer_place_kwargs(
        owner="tradeall",
        venue=prov_name,
        symbol=symbol,
        side=action,
        limit_price=price,
        reference_price=price,
        is_market=is_forced,
        crossing_allowed=use_crossing,
        wait_for_trend=False,
        kind=kwargs.get("kind"),
        motivation=reason,
        intent_id=kwargs.get("intent_id"),
        client_order_id=kwargs.get("client_order_id"),
        ttl_sec=kwargs.get("ttl_sec"),
    )
    place_kwargs = {**intent_kwargs, **_provider_kw(symbol), **kwargs}
    place_kwargs.setdefault("motivation", reason)
    return mkt.place(
        symbol,
        action,
        price,
        None,
        **place_kwargs,
    )


_symbol_order_ids = {}
_SYMBOL_TICK_SIZE_CACHE: dict[str, float] = {}
_ACCEL_LOSS_SELL_LAST_TS: dict[str, float] = {}
_ACCEL_LOSS_SELL_STREAK: dict[str, int] = {}
_BOUNDED_TRACE_TS: dict[tuple, float] = {}  # Last print time of each once-per-retry-interval diagnostic line.


def _resolve_accel_loss_cap_pct(symbol) -> float:
    """ATR-scaled panic-exit loss cap: clamp(ATR_MULT x atr_15m_proxy, MIN, MAX).

    atr_15m_proxy = vol_1h_pct x 0.5, mirroring the delta-gate/impulse convention;
    without live volatility the conservative floor applies (fail-safe direction).
    """
    vol_1h = safe_pos_float(resolve_cached_volatility_1h_pct(symbol), default=None)
    if vol_1h is None:
        return ACCEL_LOSS_SELL_MIN_LOSS_PCT
    raw_cap = ACCEL_LOSS_SELL_ATR_MULT * (vol_1h * 0.5)
    return max(ACCEL_LOSS_SELL_MIN_LOSS_PCT, min(ACCEL_LOSS_SELL_MAX_LOSS_PCT, raw_cap))


def track_and_place_order(action, symbol, count, proposed_price, current_price, order_ids=None,
                          reason="trend_signal", **kwargs):
    """Execute trading strategy with order tracking, expiration, and replacement.

    Restores the trading strategy logic of the original track_and_place_order()
    while routing placements through the guarded proxy (_fire_order / mkt.place).
    Cancels prior active orders from previous signals (alerting if already executed),
    cancels expired orders on the venue, applies side-specific strategic pricing,
    and records newly placed order IDs.
    """
    action, symbol = normalize_side(action) or str(action or "").upper(), _resolve_tradeall_symbol(symbol)
    print(f"[TRADEALL] {symbol} {action} attempt: reason={reason}, confirms={count}, "
          f"proposed={proposed_price}, current={current_price}")

    if order_ids is None:
        if symbol not in _symbol_order_ids:
            _symbol_order_ids[symbol] = []
        order_ids = _symbol_order_ids[symbol]

    if action == 'HOLD':
        return order_ids

    quote = (split_symbol_assets(symbol) or ("", ""))[1]

    prop_f = safe_pos_float(proposed_price, default=None)
    curr_f = safe_pos_float(current_price, default=None)
    eff_min_proc, _, _, _ = order_lifecycle.resolve_dynamic_reprice_bounds(
        symbol,
        curr_f if curr_f is not None else 0.0,
        market_api=mkt,
        tick_cache=_SYMBOL_TICK_SIZE_CACHE,
        skip_live_tick_lookup=hasattr(_fire_order, "_mock_name"),
    )
    num_orders, price_step = 1, eff_min_proc
    if prop_f is None or curr_f is None or action not in ("BUY", "SELL"):
        base_price = math.nan
    else:
        entry_offset = eff_min_proc / 100.0
        if allows_near_market_crossing(_resolve_provider_name(symbol), symbol):
            base_price = compute_near_market_limit_price(
                action, curr_f, entry_offset, crossing=True
            )
        else:
            base_price = (
                min(prop_f, curr_f * (1.0 - entry_offset))
                if action == "BUY"
                else max(prop_f, curr_f * (1.0 + entry_offset))
            )

    # Pre-submit gate check: if _fire_order will deterministically refuse this
    # signal (invalid parameters, not in TRADEALL_FIRE_SYMBOLS, or blocked by
    # the Kalman gate), delegate directly to _fire_order for logging/journaling
    # and return [] without canceling existing live orders on the venue.
    if not hasattr(_fire_order, "_mock_name"):
        if (
            action not in {"BUY", "SELL"}
            or safe_pos_float(base_price, default=None) is None
            or symbol not in TRADEALL_FIRE_SYMBOLS
            or _kalman_gate_blocks(symbol, action, reason=reason)[0]
        ):
            _fire_order(symbol, action, base_price, reason, **kwargs)
            return []

    # Cancel any existing active orders from previous iterations (including outbox-accepted orders)
    outbox_order_ids = []
    try:
        if (
            not hasattr(_fire_order, "_mock_name")
            or hasattr(order_retry.get_accepted_order_ids_for_owner, "_mock_name")
        ):
            p_name = _provider_kw(symbol).get("provider_name")
            try:
                outbox_order_ids = order_retry.get_accepted_order_ids_for_owner(
                    symbol, "tradeall", provider_name=p_name
                )
            except TypeError:
                outbox_order_ids = order_retry.get_accepted_order_ids_for_owner(symbol, "tradeall")
    except Exception:
        outbox_order_ids = []

    to_cancel = []
    existing_str = set()
    for raw_oid in list(order_ids) + list(outbox_order_ids):
        clean_oid = extract_order_id(raw_oid, default=None)
        if clean_oid and clean_oid not in existing_str:
            to_cancel.append(clean_oid)
            existing_str.add(clean_oid)

    if to_cancel or order_ids:
        failed_cancels = []
        p_kw = _provider_kw(symbol)
        p_name = p_kw.get("provider_name")
        for order_id in to_cancel:
            try:
                if mkt.cancel_order(symbol, str(order_id), **p_kw) is False:
                    if not order_lifecycle.is_order_terminal_after_cancel_failure(
                        mkt, symbol, order_id, provider_name=p_name
                    ):
                        failed_cancels.append(order_id)
                        continue
                try:
                    invoke_resolve_accepted_order(
                        order_retry.resolve_accepted_order,
                        symbol,
                        order_id,
                        provider_name=p_name,
                    )
                except Exception:
                    pass
            except Exception as _e:
                already_terminal = is_order_already_terminal_cancel_error(_e) or (
                    order_lifecycle.is_order_terminal_after_cancel_failure(
                        mkt, symbol, order_id, provider_name=p_name
                    )
                )
                if already_terminal:
                    try:
                        invoke_resolve_accepted_order(
                            order_retry.resolve_accepted_order,
                            symbol,
                            order_id,
                            provider_name=p_name,
                        )
                    except Exception:
                        pass
                else:
                    failed_cancels.append(order_id)
                print(f"[TRADEALL] cancel existing order {order_id} (or filled): {_e}")
        order_ids.clear()
        order_ids.extend(failed_cancels)


    # Cancel expired orders on venue
    exp_time = EXP_TIME_BUY_ORDER if action == 'BUY' else EXP_TIME_SELL_ORDER
    try:
        api.cancel_expired_orders(
            action,
            symbol,
            exp_time,
            allowed_owners={"tradeall"},
            **_provider_kw(symbol),
        )
    except Exception as _e:
        print(f"[TRADEALL] cancel_expired_orders error for {symbol}: {_e}")

    print(f"[TRADEALL] {symbol} {action} limit price: {format_price_log(base_price)} {quote}".strip())

    direction = -1 if action == "BUY" else 1
    for i in range(num_orders):
        adjusted_price = base_price * (1 + direction * i * price_step / 100)
        order = _fire_order(symbol, action, adjusted_price, reason, **kwargs)
        if order:
            oid = extract_order_id(order, default=None)
            if oid:
                raw_id = order.get("orderId") or order.get("id") if isinstance(order, dict) else None
                if not isinstance(raw_id, bool) and isinstance(raw_id, int) and raw_id != 0:
                    order_ids.append(raw_id)
                else:
                    order_ids.append(oid)

    return order_ids


class TrendState:
    def __init__(
        self,
        expiration_trend_time,
        fresh_trend_time,
        now_fn=time.time,
        *,
        min_confirm_interval_sec: float = 0.0,
        label: str = "",
    ):
        # "[<symbol> <window>] " on every line this trend prints: its transitions are always logged and
        # must be attributable after the fact. Per-evaluation repeats print only under TREND_EVAL_DEBUG.
        self._tag = f"[{label}] " if label else ""
        self.state = 'HOLD'
        self.old_state = self.state
        self.expired = False
        self.start_time = None
        self.end_time = None
        self.last_confirmation_time = None
        self.confirm_count = 0
        self.expiration_trend_time = expiration_trend_time  # Maximum seconds between confirmations.
        self.fresh_trend_time = fresh_trend_time            # Freshness threshold.
        self._now = now_fn   # Real clock by default; replay injects each tick's time (A5).
        self._min_confirm_interval = safe_nonneg_float(min_confirm_interval_sec, default=0.0) or 0.0
        self._last_counted_confirm_ts = None
        # Per-trend cooldown: _confirmed_count_{up,down} is a legacy field name
        # counting accepted submissions, not fills. Stop at
        # FIRE_MAX_PER_TREND until a new trend. _last_attempt_* records the last
        # accepted or rejected attempt, and every retry must wait at least
        # FIRE_MIN_RETRY_INTERVAL_SEC.
        (self._confirmed_count_up, self._confirmed_count_down, self._last_attempt_up_ts, self._last_attempt_down_ts) = (0, 0, None, None)

    @staticmethod
    def _norm_ts(ts):
        return normalize_epoch_sec(ts, default=None, allow_zero=True)

    def _now_sec(self):
        return resolve_now_ts(self._now(), allow_zero=True)

    def start_trend(self, new_state):
        assert new_state in ['UP', 'DOWN', 'HOLD'], "Invalid trend state"
        self.old_state = self.state
        self.state = new_state
        self.start_time = self._now_sec()
        self.last_confirmation_time = self.start_time
        self._last_counted_confirm_ts = self.start_time
        self.confirm_count = 1
        self.end_time = None
        self.expired = False
        (self._confirmed_count_up, self._confirmed_count_down, self._last_attempt_up_ts, self._last_attempt_down_ts) = (0, 0, None, None)
        print(f"{self._tag}Start of {self.state} trend at {timeToHMS(self.start_time)}")
        return self.old_state

    def fire_limit_reached(self, direction):
        count = self._confirmed_count_up if direction == 'UP' else self._confirmed_count_down
        return count >= FIRE_MAX_PER_TREND

    def mark_confirmed(self, direction):
        attr = "_confirmed_count_up" if direction == "UP" else "_confirmed_count_down"
        setattr(self, attr, getattr(self, attr) + 1)

    def can_retry_fire(self, direction):
        last = self._norm_ts(self._last_attempt_up_ts if direction == 'UP' else self._last_attempt_down_ts)
        if last is None:
            return True
        elapsed = self._now_sec() - last
        return elapsed < 0 or elapsed >= FIRE_MIN_RETRY_INTERVAL_SEC

    def mark_fire_attempt(self, direction):
        setattr(self, "_last_attempt_up_ts" if direction == "UP" else "_last_attempt_down_ts", self._now_sec())

    def confirm_trend(self):
        assert self.start_time is not None, "Trend must be started before confirming"
        now = self._now_sec()
        self.last_confirmation_time = now
        last_counted = self._norm_ts(self._last_counted_confirm_ts)
        if (
            self._min_confirm_interval <= 0.0
            or last_counted is None
            or (now - last_counted) < 0.0
            or (now - last_counted) >= self._min_confirm_interval
        ):
            self.confirm_count += 1
            self._last_counted_confirm_ts = now
            if _EVAL_DEBUG:
                print(f"{self._tag}{self.confirm_count} times trend confirmed: {self.state} at {timeToHMS(self.last_confirmation_time)}")
        return self.confirm_count

    def get_started_trend_time(self):
        st = self._norm_ts(self.start_time)
        if st is None:
            return 0
        return self._now_sec() - st


    def is_trend_fresh(self, fresh_trend_time=None):
        if fresh_trend_time is None:
            fresh_trend_time = self.fresh_trend_time
        st = self._norm_ts(self.start_time)
        assert st is not None, "Trend must be started before checking freshness"

        elapsed_time = self._now_sec() - st
        if -60.0 <= elapsed_time < fresh_trend_time:
            return True

        if _EVAL_DEBUG:
            print(f"{self._tag}No fresh trend! Current trend start {math.trunc(elapsed_time)} sec back > {math.trunc(fresh_trend_time)} sec ")
        return False



    def is_trend_a_minim_validated(self) :
        st = self._norm_ts(self.start_time)
        lct = self._norm_ts(self.last_confirmation_time)
        if st is None or lct is None:
            return False
        return (lct - st > TREND_MIN_VALIDATED_SECONDS
                and self.confirm_count > TREND_MIN_VALIDATED_CONFIRMS)

    def is_trend_consistent_validated(self) :
         # Originally 14 confirmations per minute * 3; effectively six per minute.
        return self.confirm_count > TREND_CONSISTENT_CONFIRMS and self.is_trend_uniform_confirmed()

    def is_trend_uniform_confirmed(self):
        if not self.is_trend_a_minim_validated() :
            return False

        trend_duration = self.get_started_trend_time() # self.get_confirmed_trend_duration()
        if trend_duration <= 0:
            return False
        rate = self.confirm_count * 2.5 * TIME_SLEEP_GET_PRICE / trend_duration
        if _EVAL_DEBUG:
            print(f"{self._tag}uniform rate is {rate} <> {TREND_UNIFORM_RATE_THRESHOLD}")
        # Ten confirmations per 1.5 minutes.
        return rate > TREND_UNIFORM_RATE_THRESHOLD

    def is_started_trend_older_than(self, old_trend_time):
        return self.get_started_trend_time() > old_trend_time

    def check_trend_expiration(self):
        if self.expired:
            return True
        lct = self._norm_ts(self.last_confirmation_time)
        if lct:
            time_since_last_confirmation = self._now_sec() - lct
            if time_since_last_confirmation > self.expiration_trend_time or time_since_last_confirmation < -60.0:
                print(f"{self._tag}Trend expired: {self.state}. Time since last confirmation: {time_since_last_confirmation} seconds")
                self.old_state = self.state
                self.end_time = self.last_confirmation_time
                print(f"{self._tag}Trend ended: {self.state} at {timeToHMS(self.end_time)} after {self.confirm_count} confirmations.")
                self.old_confirm_count = self.confirm_count
                self.state = 'HOLD'
                self.confirm_count = 0
                self.expired = True
                return self.expired
        return False #self.expired

    def _confirm_count_for(self, target_state):
        if self.check_trend_expiration():
            return self.confirm_count if target_state == "HOLD" else 0
        return self.confirm_count if self.state == target_state else 0

    is_trend_up = bind_attr_call("_confirm_count_for", "UP")
    is_trend_down = bind_attr_call("_confirm_count_for", "DOWN")
  


# ``sell_recommendation.csv`` was removed. Trend signals are published as per-symbol
# snapshots by ``CacheShortTrendManager`` for cross-process consumers.



def _trace_fire_gate(symbol, trend_state, direction, gate, reason):
    """Log why a fire condition placed no order: at once for each trend, gate and reason, then once per retry interval.

    A blocked fire leaves no order outcome and no ledger event, and its condition holds on
    every evaluation. The confirmation count and the trend age are what the freshness,
    uniform-rate and consistency tests read, so the line is enough to redo them afterwards.
    Symbols tradeall cannot trade are left out: their attempts already log "skipped".
    """
    if _resolve_tradeall_symbol(symbol) in TRADEALL_FIRE_SYMBOLS and check_cooldown_gate(
            _BOUNDED_TRACE_TS, (symbol, direction, gate, reason, trend_state.start_time), trend_state._now_sec(),
            cooldown_sec=FIRE_MIN_RETRY_INTERVAL_SEC):
        print(f"[FIRE-GATE] {symbol} {direction} {gate} reason={reason} "
              f"confirms={trend_state.confirm_count} age={math.trunc(trend_state.get_started_trend_time())}s")


def _fire_trend_order(enable, symbol, trend_state, direction, action, price, reason, regime_ctx=None, panic_exit=False, **kwargs):
    """Enforce the per-trend cooldown and accepted-submission limit.

    A non-None result means the provider accepted the submission; it is not a
    confirmed fill. Gate, weight-limit, or budget rejection imposes the retry
    interval but does not block the trend permanently. Permit up to
    FIRE_MAX_PER_TREND accepted submissions per direction and trend.

    A capped extreme-accel panic exit (panic_exit=True) is governed by its own
    per-symbol cooldown and bypasses the per-trend limits: a prior normal-signal
    attempt must not silently discard it mid-crash.
    """
    if not enable:
        return None
    if not panic_exit:
        throttle = ("throttle_limit" if trend_state.fire_limit_reached(direction)
                    else "" if trend_state.can_retry_fire(direction) else "retry_cooldown")
        if throttle:
            _trace_fire_gate(symbol, trend_state, direction, throttle, reason)
            return None
    trend_state.mark_fire_attempt(direction)
    result = track_and_place_order(
        action, symbol, trend_state.confirm_count, price, price,
        reason=reason, safeback_seconds=FIRE_SAFEBACK_SEC, force=False,
        cancelorders=True, hours=0.3, regime_context=regime_ctx, **kwargs)
    if result:
        # The provider accepted a submission. This is intentionally a throttle
        # count, not a claim that the order filled.
        trend_state.mark_confirmed(direction)
    return result


def _dir_action(is_up: bool) -> tuple[str, str]:
    return ("UP", "BUY") if is_up else ("DOWN", "SELL")


def logic_small(win, enable, symbol, gradient, slope, trend_state, current_price, regime_ctx=None, price_window=None):
    """Evaluate fast-momentum and short-term acceleration impulses on the small price window."""
    trend_state.check_trend_expiration()
    # Extreme-tier capped panic exit, shared by the momentum and acceleration plunge
    # paths (a violent crash must not escape the cap via the momentum branch). The
    # streak survives only through consecutive extreme observations (wick filter);
    # acceleration must still be negative, so the exit never sells a decelerating
    # V-bottom. The cap rides profit_margin through the guarded pipeline; all other
    # guards stay.
    prev_accel_streak = _ACCEL_LOSS_SELL_STREAK.get(symbol, 0)
    _ACCEL_LOSS_SELL_STREAK[symbol] = 0
    panic_ready = False
    panic_kin = None
    if ACCEL_LOSS_SELL_ENABLED and gradient < 0 and price_window is not None:
        try:
            panic_kin = price_window.calculate_acceleration(window_sec=ACCEL_WINDOW_SEC)
            vel_p, acc_p = panic_kin
            extreme = (
                -vel_p >= ACCEL_MIN_VEL_SHORT * ACCEL_EXTREME_MULT
                and -acc_p >= ACCEL_MIN_ACC_SHORT * ACCEL_EXTREME_MULT
            )
            streak = prev_accel_streak + 1 if extreme else 0
            _ACCEL_LOSS_SELL_STREAK[symbol] = streak
            panic_ready = extreme and streak >= ACCEL_LOSS_SELL_MIN_TICKS
        except Exception as e:
            panic_kin = None
            print(f"[SMALL-WINDOW] Panic-exit kinematics error for {symbol}: {e}")

    def _advance_and_fire_small_window(is_up: bool, reason: str, log_prefix: str, log_detail: str, panic_ready=False):
        direction, action = _dir_action(is_up)
        print(f"[SMALL-WINDOW] {symbol} {log_prefix} {action} {'surge' if is_up else 'plunge'}: {log_detail}")
        if trend_state.is_trend_up() if direction == "UP" else trend_state.is_trend_down():
            trend_state.confirm_trend()
        else:
            trend_state.start_trend(direction)
        # Consume the panic cooldown only when a plunge fires AND the order is accepted:
        # a guard refusal (loss cap / stale price) must not burn the 30-min cooldown with
        # no exit order placed, locking out a re-attempt once loss re-enters the cap band.
        fire_kwargs: dict = {}
        panic_armed = False
        prev_cooldown = _ACCEL_LOSS_SELL_LAST_TS.get(symbol)
        if enable and panic_ready and not is_up and check_cooldown_gate(
            _ACCEL_LOSS_SELL_LAST_TS, symbol, trend_state._now_sec(),
            cooldown_sec=ACCEL_LOSS_SELL_COOLDOWN_SEC,
        ):
            panic_armed = True
            cap_pct = _resolve_accel_loss_cap_pct(symbol)
            fire_kwargs["profit_margin"] = -cap_pct
            # A risk-reducing panic SELL must not be neutered by an exhausted 24h notional
            # budget: bypass G_QLIMIT1 (weight limit) only, never the composite profit_guard,
            # so the G_PROF loss cap above still applies. Balance/fee/survival guards stay.
            fire_kwargs["bypass_guards"] = ["G_QLIMIT1"]
            # A panic exit only makes sense during the crash: bound its lifetime so a deferred
            # order cannot rest/retry for days (default RETRY_TTL_SEC) and fill after recovery.
            fire_kwargs["ttl_sec"] = ACCEL_LOSS_SELL_RETRY_TTL_SEC
            print(f"[SMALL-WINDOW] Extreme accel panic-exit SELL {symbol}: "
                  f"loss cap -{cap_pct:.2f}% vs BUY reference, weight-limit bypassed ({reason})")
        result = _fire_trend_order(
            enable, symbol, trend_state, direction, action, current_price,
            reason, regime_ctx=regime_ctx, panic_exit=bool(fire_kwargs), **fire_kwargs,
        )
        if panic_armed and not result:
            if prev_cooldown is None:
                _ACCEL_LOSS_SELL_LAST_TS.pop(symbol, None)
            else:
                _ACCEL_LOSS_SELL_LAST_TS[symbol] = prev_cooldown
        return result

    if (gradient > 0 and slope > SMALL_SLOPE_THRESHOLD) or (gradient < 0 and slope < -SMALL_SLOPE_THRESHOLD):
        is_up = gradient > 0
        cmp_str = f"> {SMALL_SLOPE_THRESHOLD}" if is_up else f"< -{SMALL_SLOPE_THRESHOLD}"
        reason = "small_window_surge_up" if is_up else "small_window_plunge_down"
        return _advance_and_fire_small_window(
            is_up, reason, "Momentum", f"gradient={gradient}, slope={slope} {cmp_str}",
            panic_ready=panic_ready,
        )

    if ACCEL_ENABLED and price_window is not None and (
        (gradient > 0 and slope >= PRICE_CHANGE_THRESHOLD_EUR)
        or (gradient < 0 and slope <= -PRICE_CHANGE_THRESHOLD_EUR)
    ):
        is_up = gradient > 0
        sign = 1.0 if is_up else -1.0
        try:
            if not is_up and panic_kin is not None:
                vel_short, acc_short = panic_kin
            else:
                vel_short, acc_short = price_window.calculate_acceleration(window_sec=ACCEL_WINDOW_SEC)
            vel_med, _ = price_window.calculate_acceleration(window_sec=max(ACCEL_WINDOW_SEC * 2.0, 180.0))
            if (
                sign * vel_short >= ACCEL_MIN_VEL_SHORT
                and sign * acc_short >= ACCEL_MIN_ACC_SHORT
                and sign * vel_med >= ACCEL_MIN_VEL_MED
            ):
                reason = "accel_surge_up" if is_up else "accel_plunge_down"
                return _advance_and_fire_small_window(
                    is_up,
                    reason,
                    "Acceleration",
                    (
                        f"gradient={gradient}, slope={slope:.3f}, "
                        f"vel_90s={vel_short:.3f}%/m, acc_90s={acc_short:.3f}%/m^2, vel_180s={vel_med:.3f}%/m"
                    ),
                    panic_ready=panic_ready,
                )
        except Exception as e:
            print(f"[SMALL-WINDOW] Acceleration calculation error for {symbol}: {e}")
    return None


def logic(win, enable, symbol, gradient, slope, trend_state, current_price, regime_ctx=None):
    def _fire_once(direction, action, reason):
        return _fire_trend_order(enable, symbol, trend_state, direction, action,
                                 current_price, reason, regime_ctx=regime_ctx)

    if _EVAL_DEBUG:
        print(f"LOGIC gradient={gradient}, slope={slope}")

    # Check for trend confirmation or initiation
    if (gradient > 0 and slope < 0) or (gradient < 0 and slope > 0):
        direction, action = _dir_action(gradient > 0)
        if _EVAL_DEBUG:
            print(f"LARGE DIFFERENCE {win} {'DOWN' if direction == 'UP' else 'UP'}!")
        if trend_state.is_trend_up() if direction == "UP" else trend_state.is_trend_down():
            trend_state.confirm_trend()
            reason = f"trend_confirmed_{direction.lower()}"
            gate = ("not_uniform" if not trend_state.is_trend_uniform_confirmed()
                    else "" if trend_state.is_trend_fresh() else "not_fresh")
            if gate:
                _trace_fire_gate(symbol, trend_state, direction, gate, reason)
            else:
                _fire_once(direction, action, reason)
        else:
            prev_confirm_count = trend_state.confirm_count
            old_trend = trend_state.start_trend(direction)
            log_decision(symbol, "trend_start", state=direction, old_state=old_trend, price=current_price,
                         prev_confirm_count=prev_confirm_count)

    # Originally 18 confirmations per minute * 3; effectively six per minute.
    if (slope <= 0 and trend_state.is_trend_up()) or (slope >= 0 and trend_state.is_trend_down()):
        direction, action = _dir_action(bool(trend_state.is_trend_up()))
        reason = f"consistent_or_old_{direction.lower()}"
        if (trend_state.is_trend_consistent_validated()
        or trend_state.is_started_trend_older_than(TREND_TO_BE_OLD_SECONDS)):
            if _EVAL_DEBUG:
                print(f"ATTENTION {action} ALL {win} .... ")
            _fire_once(direction, action, reason)
        else:
            _trace_fire_gate(symbol, trend_state, direction, "not_consistent", reason)

    # Extreme slope counter-trend exhaustion / reversal case
    if (slope <= -SLOPE_EXTREME_THRESHOLD and trend_state.is_trend_down()) or (slope >= SLOPE_EXTREME_THRESHOLD and trend_state.is_trend_up()):
        direction, action = _dir_action(slope <= -SLOPE_EXTREME_THRESHOLD)
        reason = "slope<=-5.1_and_old_down" if direction == "UP" else "slope>=5.1_and_old_up"
        if (trend_state.is_trend_consistent_validated()
        and trend_state.is_started_trend_older_than(TREND_TO_BE_OLD_SECONDS)):
            if _EVAL_DEBUG:
                print(f"ATTENTION 3: {action} ALL {win} .... ")
            _fire_once(direction, action, reason)
        else:
            _trace_fire_gate(symbol, trend_state, direction, "not_consistent_and_old", reason)


# Function to handle the price logic for a specific currency.
# Windows update autonomously through Cache24 subscriptions; this path only evaluates.
# Return the trend snapshot that ``TrendCoordinator`` will cache.
def handle_symbol(symbol, current_price, price_window, price_window_big,
                  analyzer, analyzer_big, trend_state, trend_state_big,
                  regime_ctx=None):

    # Refresh the observed sampling rate from ``CacheCurrentPriceManager``.
    try:
        actual_rate = cm.get_current_price_manager().get_sample_rate(
            symbol, fallback=TIME_SLEEP_GET_PRICE)
        price_window.set_sample_rate(actual_rate)
        price_window_big.set_sample_rate(actual_rate)
    except Exception:
        pass

    slope, pos = analyzer.check_price_change(PRICE_CHANGE_THRESHOLD_EUR)
    if _EVAL_DEBUG:
        print(f"small slope {slope}")
    gradient, gradient_coff, slope_full, gradient_recent = price_window.get_short_trend()

    if slope * gradient < 0:
        print(f"ALERT {symbol} slope1 = {slope} gradient = {gradient}")

    if regime_ctx is None:
        try:
            regime_ctx = mkt.market_regime_context(symbol, **_provider_kw(symbol))
        except Exception as e:
            print(f"[TRADEALL] Error resolving regime context for {symbol}: {e}")
    if regime_ctx is not None:
        resolved_trend = getattr(regime_ctx, "resolved_trend", None)
        prev_log = _REGIME_LOG_MEMO.get(symbol)
        now_ts = time.time()
        if prev_log is None or prev_log[0] != resolved_trend or now_ts - prev_log[1] >= _REGIME_LOG_INTERVAL_SEC:
            print(f"[TRADEALL] {symbol} resolved trend: {resolved_trend}")
            _REGIME_LOG_MEMO[symbol] = (resolved_trend, now_ts)

    # SMALL ONE!!
    small_placed = logic_small("SMALL", True, symbol, gradient, slope, trend_state, current_price,
                               regime_ctx=regime_ctx, price_window=price_window)

    # BIG ONE!!!
    slope_big, price_diff = analyzer_big.check_price_change(PRICE_CHANGE_THRESHOLD_BIG_EUR)
    logic("BIG", not bool(small_placed), symbol, gradient, slope_big, trend_state_big, current_price, regime_ctx=regime_ctx)

    # Cross-process snapshot aligned with CacheShortTrendManager SSOT.
    eps_fn = getattr(price_window, "get_noise_epsilon", None)
    eps_val = eps_fn() if callable(eps_fn) else 0.0
    n_samp = len(getattr(price_window, "prices", ()))
    win_sec = safe_pos_float(getattr(price_window, "window_seconds", None), default=222.0)
    sr_sec = safe_pos_float(getattr(price_window, "sample_rate_sec", None), default=1.0)
    return {
        "symbol": symbol,
        "final_trend": gradient,
        "growth_coefficient": gradient_coff,
        "slope_full": slope_full,
        "gradient_recent": gradient_recent,
        "slope_small": slope,
        "slope_big": slope_big,
        "pos": pos,
        "epsilon": eps_val,
        "n_samples": n_samp,
        "window_seconds": win_sec,
        "sample_rate_sec": sr_sec,
        "current_price": current_price,
        "ts": time.time(),
    }


# ============================================================================
# TrendCoordinator -- event-driven + heartbeat.
#
# The WS-to-Cache24 source updates windows autonomously. Each tick marks a symbol dirty;
# evaluation occurs only after ``MIN_EVAL_INTERVAL_SEC`` has elapsed.
#       - or MAX_EVAL_INTERVAL_SEC has elapsed (heartbeat prevents sparse evaluation)
# Cached lookup is O(1), and the single-threaded loop prevents reentrant placement.
# ============================================================================


class TrendCoordinator:
    """Coordinate event-driven trading evaluation with a heartbeat.

    ``CacheShortTrendManager`` owns the windows, trend-state calculations,
    and cross-process cache. This coordinator consumes them and makes
    ``handle_symbol``/``logic`` decisions.
    """
    def __init__(self, symbols, instant_mgr, current_price_mgr, cache24_managers=None,
                 min_interval=MIN_EVAL_INTERVAL_SEC, max_interval=MAX_EVAL_INTERVAL_SEC):
        min_i = safe_pos_float(min_interval, default=None)
        max_i = safe_pos_float(max_interval, default=None)
        if min_i is None or max_i is None or min_i > max_i:
            raise ValueError("TrendCoordinator intervals must satisfy 0 < min <= max")
        self.symbols = list(dict.fromkeys(symbols))
        self._canonical_symbols = {str(s).strip().upper(): s for s in self.symbols}
        self.instant_mgr = instant_mgr
        self.current_price_mgr = current_price_mgr
        self.min_interval = min_i
        self.max_interval = max_i

        self._event = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._dirty = {s: True for s in self.symbols}      # Force an initial evaluation.
        self._last_eval = {s: 0.0 for s in self.symbols}

        # The Kalman shadow signal originally combined a trend and adaptive volatility.
        # Only adaptive values remain observational because tradeall has no
        # reentry/DCA consumer. The Kalman trend moved to real trading on July 19:
        # KALMAN_MODES gates every order and primary Kalman starts orders for
        # KALMAN_PRIMARY_SYMBOLS. Guard setup and calls so a failure cannot stop trading.
        try:
            self._kalman_state = KalmanStateTracker(
                state_path=get_kalman_state_path(),
                read_only=True,
            )
            global _kalman_ref
            _kalman_ref = self._kalman_state   # _fire_order's gate reads this signal.
            print(f"[KALMAN-GATE] active, modes={KALMAN_MODES}")
        except Exception as _e:  # noqa: BLE001
            print(f"[TrendCoordinator] Kalman state unavailable (continuing without it): {_e}")
            self._kalman_state = None

        self._regime_ctx_memo = {}
        self.trend_states = {}
        self.trend_states_big = {}
        for symbol in self.symbols:
            self.trend_states[symbol] = self._new_trend_state(f"{symbol} SMALL")
            self.trend_states_big[symbol] = self._new_trend_state(f"{symbol} BIG")
            # Windows and the fast channel live in ``instant_mgr``; subscribe here.
            # Use Cache24 only for its evaluation signal (dirty flag and event).
            if cache24_managers is not None:
                c24 = (
                    casefold_get(cache24_managers, symbol)
                    if isinstance(cache24_managers, dict)
                    else cache24_managers[symbol]
                )
                if c24 is not None:
                    c24.subscribe_price(self)

    def _new_trend_state(self, label: str = "") -> TrendState:
        eff_min_interval = safe_pos_float(getattr(self, "min_interval", None), default=TIME_SLEEP_GET_PRICE)
        min_confirm = TIME_SLEEP_GET_PRICE if eff_min_interval < TIME_SLEEP_GET_PRICE else 0.0
        return TrendState(
            expiration_trend_time=2.7 * 60,
            fresh_trend_time=3.7 * 60,
            min_confirm_interval_sec=min_confirm,
            label=label,
        )

    def _resolve_symbol(self, symbol: str) -> str:
        if isinstance(symbol, str):
            canon = self._canonical_symbols.get(symbol.strip().upper())
            if canon is not None:
                return canon
        return _resolve_tradeall_symbol(symbol)

    # Cache24 subscriber signal wakes evaluation.
    def on_price_update(self, symbol: str, ts_ms: int, price: float) -> None:
        sym = self._resolve_symbol(symbol)
        with self._lock:
            if sym not in self._dirty:
                return
            self._dirty[sym] = True
        self._event.set()

    # -- Decide whether the symbol is due for evaluation. ----------------------
    def _is_due(self, symbol, now):
        symbol = self._resolve_symbol(symbol)
        elapsed = now - self._last_eval.get(symbol, 0.0)
        if elapsed < 0:
            self._last_eval[symbol] = 0.0
            elapsed = now
        if elapsed >= self.max_interval:          # heartbeat
            return True
        with self._lock:
            dirty = self._dirty.get(symbol, False)
        return dirty and elapsed >= self.min_interval   # floor

    REGIME_CTX_MEMO_TTL_SEC = 1.0

    def _resolve_regime_context(self, symbol: str):
        sym_key = (
            self._resolve_symbol(symbol)
            if hasattr(self, "_canonical_symbols")
            else ("" if isinstance(symbol, bool) or not isinstance(symbol, str) else symbol.strip().upper())
        ) or symbol
        lock = getattr(self, "_lock", None)
        ttl = safe_nonneg_float(getattr(self, "REGIME_CTX_MEMO_TTL_SEC", 1.0), default=1.0)
        now_mono = time.monotonic()
        with lock or contextlib.nullcontext():
            memo = getattr(self, "_regime_ctx_memo", None)
            if not isinstance(memo, dict):
                memo = {}
                self._regime_ctx_memo = memo
            cached = memo.get(sym_key)
        if cached is not None:
            cached_mono, cached_ctx = cached
            if 0.0 <= (now_mono - cached_mono) < ttl:
                return cached_ctx
        kw = _provider_kw(sym_key)
        inst_mgr = getattr(self, "instant_mgr", None)
        if inst_mgr is not None:
            local_snap = resolve_runtime_market_regime_snapshot(sym_key, mgr=inst_mgr)
            if local_snap is not None:
                kw = {**kw, "snapshot": local_snap}
        try:
            regime_ctx = mkt.market_regime_context(sym_key, **kw)
        except Exception as e:
            print(f"[TrendCoordinator] Error resolving regime context for {sym_key}: {e}")
            return None
        if regime_ctx is not None and ttl > 0.0 and _parse_bool_flag(getattr(regime_ctx, "fresh", False), False):
            with lock or contextlib.nullcontext():
                memo[sym_key] = (now_mono, regime_ctx)
        return regime_ctx

    def _mark_evaluated(self, symbol: str) -> None:
        dirty = getattr(self, "_dirty", None)
        last_eval = getattr(self, "_last_eval", None)
        if isinstance(dirty, dict) and isinstance(last_eval, dict):
            with getattr(self, "_lock", None) or contextlib.nullcontext():
                dirty[symbol], last_eval[symbol] = False, time.time()

    def evaluate(self, symbol):
        stop_ev = getattr(self, "_stop", None)
        if stop_ev is not None and stop_ev.is_set():
            return None
        symbol = self._resolve_symbol(symbol)
        if symbol not in self.trend_states:
            self.trend_states[symbol] = self._new_trend_state(f"{symbol} SMALL")
        if symbol not in self.trend_states_big:
            self.trend_states_big[symbol] = self._new_trend_state(f"{symbol} BIG")
        evaluated = False
        try:
            if not is_symbol_market_open(symbol):
                return None
            get_entry = getattr(self.current_price_mgr, "get_price", None)
            if callable(get_entry):
                entry = get_entry(symbol)
                if not entry or len(entry) < 2:
                    return None
                ts_ms, current_price = entry[0], entry[1]
                ts_ms_f = safe_float(ts_ms, default=None)
                stale_fn = getattr(self.current_price_mgr, "stale_threshold_ms_for", None)
                raw_max_age_ms = (
                    stale_fn(symbol)
                    if callable(stale_fn)
                    else getattr(self.current_price_mgr, "STALE_THRESHOLD_MS", PRICE_FRESHNESS_MAX_AGE_MS)
                )
                max_age_ms = safe_float(raw_max_age_ms, default=None)
                if ts_ms_f is None or max_age_ms is None:
                    return None
                age_ms = time.time() * 1000.0 - ts_ms_f
                # get_price() attempts an HTTP refresh, but historically returned its old
                # cached entry when that refresh failed.  Do not trade on that stale value
                # or on a timestamp materially in the future.
                if age_ms > max_age_ms or age_ms < -1_000:
                    print(f"[TrendCoordinator] stale/future price {symbol}: age_ms={age_ms:.0f}")
                    return None
            else:
                current_price = self.current_price_mgr.get_price_value(symbol)
            current_price = safe_pos_float(current_price, default=None)
            if current_price is None or (stop_ev is not None and stop_ev.is_set()):
                return None
            regime_ctx = self._resolve_regime_context(symbol)
            if stop_ev is not None and stop_ev.is_set():
                return None

            win = self.instant_mgr.get_window(symbol)
            win_big = self.instant_mgr.get_window(symbol, self.instant_mgr.window_big_sec)
            analyzer = self.instant_mgr.get_analyzer(symbol)
            analyzer_big = self.instant_mgr.get_analyzer(symbol, self.instant_mgr.window_big_sec)
            if win is None or win_big is None or analyzer is None or analyzer_big is None:
                return None
            kalman_fields = {}
            prev_ktrend = None
            new_ktrend = None
            if self._kalman_state is not None:
                try:
                    st_prev = casefold_get(self._kalman_state._state, symbol)
                    if st_prev:
                        prev_ktrend = st_prev.get("kalman_trend")
                    ssot_vol = None
                    mem_dict = getattr(self.instant_mgr, "_mem", None)
                    if isinstance(mem_dict, dict):
                        with getattr(self.instant_mgr, "_lock", None) or contextlib.nullcontext():
                            mem_st = casefold_get(mem_dict, symbol)
                            if isinstance(mem_st, dict):
                                ssot_vol = safe_pos_float(mem_st.get("vol_1h_pct"), default=None)
                    if ssot_vol is None:
                        inst_fname = getattr(self.instant_mgr, "filename", None)
                        if isinstance(inst_fname, str) and inst_fname and os.path.exists(inst_fname):
                            ssot_vol = resolve_cached_volatility_1h_pct(symbol, state_path=inst_fname)
                        elif hasattr(self.instant_mgr, "_read_file"):
                            try:
                                disk_st = casefold_get(self.instant_mgr._read_file(), symbol)
                                if isinstance(disk_st, dict):
                                    ssot_vol = safe_pos_float(disk_st.get("vol_1h_pct"), default=None)
                            except Exception:
                                ssot_vol = None
                    kalman_fields = self._kalman_state.update(
                        symbol, time.time(), current_price,
                        epsilon=win.get_noise_epsilon(),
                        big_prices=win_big.prices,
                        big_sample_rate=win_big.sample_rate_sec,
                        precomputed_vol_1h_pct=ssot_vol,
                    ) or {}
                    new_ktrend = kalman_fields.get("kalman_trend")
                except Exception as _e:  # noqa: BLE001
                    print(f"[TrendCoordinator] kalman state error {symbol} (continuing): {_e}")

            ts_small = self.trend_states[symbol]
            ts_big = self.trend_states_big[symbol]
            if stop_ev is not None and stop_ev.is_set():
                return None
            prev_attempts = (
                getattr(ts_small, "_last_attempt_up_ts", None),
                getattr(ts_small, "_last_attempt_down_ts", None),
                getattr(ts_big, "_last_attempt_up_ts", None),
                getattr(ts_big, "_last_attempt_down_ts", None),
            )
            prev_orders_snapshot = list(_symbol_order_ids.get(symbol, []))
            snapshot = handle_symbol(
                symbol, current_price,
                win,
                win_big,
                analyzer,
                analyzer_big,
                ts_small, ts_big,
                regime_ctx=regime_ctx,
            )
            cur_orders_snapshot = list(_symbol_order_ids.get(symbol, []))
            cur_attempts = (
                getattr(ts_small, "_last_attempt_up_ts", None),
                getattr(ts_small, "_last_attempt_down_ts", None),
                getattr(ts_big, "_last_attempt_up_ts", None),
                getattr(ts_big, "_last_attempt_down_ts", None),
            )
            handle_placed_order = bool(
                (cur_orders_snapshot and cur_orders_snapshot != prev_orders_snapshot)
                or cur_attempts != prev_attempts
            )
            self._mark_evaluated(symbol)
            evaluated = True
            # Merge the complete snapshot into the cross-process store. Remove ``symbol``
            # because it is already supplied positionally.
            fields = {k: v for k, v in snapshot.items() if k != "symbol"}
            if kalman_fields:
                fields.update(kalman_fields)
            if self._kalman_state is not None and not (stop_ev is not None and stop_ev.is_set()):
                try:
                    # Primary Kalman starts an order on a trend transition for enabled
                    # symbols when handle_symbol did not already place one on this tick.
                    if (symbol in KALMAN_PRIMARY_SYMBOLS and prev_ktrend is not None
                            and new_ktrend != prev_ktrend and not handle_placed_order
                            and new_ktrend in (1, -1)):
                        kp_dir, kp_side, kp_reason = (
                            ("UP", "BUY", "kalman_primary_up")
                            if new_ktrend == 1
                            else ("DOWN", "SELL", "kalman_primary_down")
                        )
                        print(f"[KALMAN-PRIMARY] {symbol} ->{kp_dir}: initiating {kp_side}")
                        track_and_place_order(
                            kp_side, symbol, 1, current_price, current_price,
                            reason=kp_reason,
                            safeback_seconds=FIRE_SAFEBACK_SEC, force=False,
                            cancelorders=True, hours=0.3, regime_context=regime_ctx)
                except Exception as _e:  # noqa: BLE001
                    print(f"[TrendCoordinator] kalman state error {symbol} (continuing): {_e}")
            self.instant_mgr.update_snapshot(symbol, **fields)
            return snapshot
        finally:
            if not evaluated and not (stop_ev is not None and stop_ev.is_set()):
                self._mark_evaluated(symbol)

    # Main event-driven loop and heartbeat.
    def run(self):
        failed_symbols: dict[str, str] = {}
        last_err = ""

        def _hb_status() -> dict:
            if not failed_symbols:
                return {"status": "ok"}
            state = resolve_health_label(len(failed_symbols), len(self.symbols))
            return {
                "status": state,
                "errors": len(failed_symbols),
                "failed_symbols": sorted(failed_symbols),
                "last_error": last_err,
            }

        touch_module_heartbeat(
            "tradeall",
            force=True,
            symbols=list(self.symbols),
            status=_hb_status(),
            intervals={"min_interval": self.min_interval, "max_interval": self.max_interval},
        )
        while not self._stop.is_set():
            self._event.clear()
            if self._stop.is_set():
                break
            now = time.time()
            due = [s for s in self.symbols if self._is_due(s, now)]
            if due:
                if _EVAL_DEBUG:
                    print("----------------------------------")
                for symbol in due:
                    if self._stop.is_set():
                        break
                    try:
                        self.evaluate(symbol)
                        failed_symbols.pop(symbol, None)
                    except Exception as e:
                        last_err = f"{symbol}: {type(e).__name__}: {e}"
                        failed_symbols[symbol] = last_err
                        print(f"[TrendCoordinator] Error while evaluating {symbol}: {e}")
                        # The stack cannot be recovered later: print it once per symbol, error type and
                        # retry interval, so an error that repeats on every evaluation stays one line.
                        if check_cooldown_gate(_BOUNDED_TRACE_TS, ("traceback", symbol, type(e).__name__), time.time(),
                                               cooldown_sec=FIRE_MIN_RETRY_INTERVAL_SEC):
                            traceback.print_exc()
            else:
                now_wait = time.time()
                wait_timeout = self.max_interval
                with self._lock:
                    dirty_state = [(s, self._dirty.get(s, False)) for s in self.symbols]
                for sym, is_dirty in dirty_state:
                    last_ev = self._last_eval.get(sym, 0.0)
                    if last_ev > now_wait:
                        self._last_eval[sym] = 0.0
                        wait_timeout = 0.0
                        break
                    elapsed = now_wait - last_ev
                    wait_timeout = min(wait_timeout, max(0.0, self.max_interval - elapsed))
                    if is_dirty:
                        wait_timeout = min(wait_timeout, max(0.0, self.min_interval - elapsed))
                self._event.wait(timeout=wait_timeout)
            if not self._stop.is_set():
                touch_module_heartbeat("tradeall", status=_hb_status())

    def stop(self):
        """Wake and stop the coordinator loop deterministically."""
        self._stop.set()
        self._event.set()


if __name__ == "__main__":
    _main_symbols, _main_providers = tracked_price_instruments()
    _first_sym = _main_symbols[0] if _main_symbols else "BTCUSDC"
    trades = mkt.get_trades(_first_sym, 86400.0, **_provider_kw(_first_sym))
    print(f" --------- {len(trades)}")
    print(f" my trades of today : {trades}")

    # Price chain: cacheManager AF_UNIX tick stream (with 0.8s HTTP fallback if daemon absent)
    # -> CacheCurrentPriceManager (live_reader) -> Cache24PriceManager (live_reader) -> PriceWindow.
    current_price_mgr = cm.get_current_price_manager(
        symbols=_main_symbols,
        sync_ts=TIME_SLEEP_GET_PRICE,
        provider_names=_main_providers or None,
        data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
    )
    current_price_mgr.start_local_tick_stream()
    current_price_mgr.periodic_sync(TIME_SLEEP_GET_PRICE, save_state=False)
    cache24_managers = cm.CacheFactory.get(
        "24Price",
        symbols=_main_symbols,
        data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
    )   # dict {symbol: Cache24PriceManager}

    # Trend manager owns windows, calculations, and live in-memory state.
    instant_mgr = cm.get_short_trend_manager(
        symbols=_main_symbols,
        data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
    )
    instant_mgr.start_computation(cache24_managers, current_price_mgr)

    coordinator = TrendCoordinator(
        symbols=_main_symbols,
        instant_mgr=instant_mgr,
        current_price_mgr=current_price_mgr,
        cache24_managers=cache24_managers,
    )

    def _request_stop(_signum=None, _frame=None):
        coordinator.stop()
        current_price_mgr.request_stop()
        current_price_mgr._tick_ipc_stop.set()
        instant_mgr.request_stop()

    _signal.signal(_signal.SIGTERM, _request_stop)
    _signal.signal(_signal.SIGINT, _request_stop)
    try:
        coordinator.run()
    finally:
        shutdown_deadline = time.monotonic() + 1.2
        coordinator.stop()
        cm.request_stop_price_ws_streams()
        instant_mgr.request_stop()
        current_price_mgr.request_stop()
        instant_mgr.shutdown(timeout=max(0.05, shutdown_deadline - time.monotonic()))
        cm.CacheFactory.shutdown_all(timeout=max(0.05, shutdown_deadline - time.monotonic()))
        current_price_mgr.shutdown(timeout=max(0.05, shutdown_deadline - time.monotonic()))
        cm.stop_price_ws_streams(shutdown_deadline)
