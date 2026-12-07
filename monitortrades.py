import builtins
import math
import os
import time
from typing import Any, Dict, Optional, Tuple

from notify_engine import ntfyapi as alert
from botcore import (
    _parse_bool_flag,
    bool_env,
    clean_order_id,
    clean_scalar_str,
    clean_scale,
    clean_upper_scalar,
    extract_order_id,
    extract_order_price,
    extract_order_qty,
    extract_order_side,
    extract_timestamp_ms,
    extract_timestamp_s,
    format_price_log,
    is_gemini_llm_disabled,
    is_simulated_provider_name,
    load_dotenv,
    lru_dict_put,
    normalize_epoch_sec,
    parse_dotenv,
    parse_ratio_or_pct,
    require_nonneg_float,
    required_bool_env,
    required_float_env,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
    secondsToDays,
    touch_module_heartbeat,
)
import cachetrend as cm
import cachepaths
from guard_hierarchy import GUARD_REGISTRY
from instrument import Instrument, load_for
import intelligence.external.guards.smart_stop_loss_guard as _smart_sl_guard
from intelligence.internal.guards.guard_decision import unpack_guard_decision
from intelligence.internal.state.volatility import resolve_cached_volatility_1h as get_symbol_volatility_1h
import intelligence.sentiment.guards.high_stake_guard as _high_stake_guard
import intelligence.sentiment.guards.post_stop_reentry_guard as _post_stop_guard
import order_guard
from order_executor import build_producer_place_kwargs
from order_lifecycle import MONITOR_MIN_PROC
import order_retry
import pricewindow as pw
from providers.base import MarketDataProvider
from providers.order_id_context import extract_client_order_id
from providers.order_status_ssot import (
    is_filled_venue_status,
    is_terminal_non_fill_venue_status,
    is_working_or_pending_venue_status,
)
from providers.market_api import api as mkt, resolve_symbol_provider_name
apitrades = mkt
from providers.quantity import check_order_filter_refusal, resolve_assets
from providers.venue_fee_maintenance import (
    allows_near_market_crossing,
    compute_near_market_limit_price,
)
from state_io import canonical_json_key, discard_generation_file
from state_stores.mt_state import MtStateStore
from strategies.mt_position_accounting import (
    _FifoTradeIdTracker,
    _build_sl_bounce_state,
    _cancel_resting_tp_orders,
    _coerce_order_list,
    _compute_spot_position,
    _eval_reentry_buy_quantity_decision,
    _extract_trade_uid,
    _has_live_quantity_policy,
    _infer_mt_exit_kind,
    _inst_provider,
    _is_terminal_dust_refusal,
    _is_untradable_dust,
    _resolve_inst_bypass_guards,
    _restore_resting_tp_orders,
    _state_matches_buy_price,
    _summarize_orders,
    _update_mt_reentry_state,
    _validate_scaled_buy_qty,
    get_relevant_trade,
)
from strategies.position_exit_manager import (
    ExitAction,
    ExitDecision,
    PositionExitConfig,
    PositionExitManager,
    PositionSnapshot,
    ReentrySnapshot,
)
import instrument_registry as sym

load_dotenv()

MT_ARE_CLOSE_TOLERANCE_PCT = required_float_env("MT_ARE_CLOSE_TOLERANCE_PCT")
MT_MAIN_LOOP_SLEEP_SEC = required_float_env("MT_MAIN_LOOP_SLEEP_SEC")
MT_BUY_PRICE_OFFSET = required_float_env("MT_BUY_PRICE_OFFSET")
MT_SELL_SAFEBACK_HOURS = required_float_env("MT_SELL_SAFEBACK_HOURS")
MT_BUY_SAFEBACK_HOURS = required_float_env("MT_BUY_SAFEBACK_HOURS")
MT_GUARD_WINDOW_DAYS = required_float_env("MT_GUARD_WINDOW_DAYS")
MT_NOTIFY_ONLY = required_bool_env("MT_NOTIFY_ONLY")


_notified_trade_ids = _FifoTradeIdTracker()
_trades_monitor_initialized = False
_trades_monitor_warmup_failed_symbols: set[str] = set()


def reset_trades_monitor_state_for_test():
    """Reset the executed trades tracking state (used in testing)."""
    global _notified_trade_ids, _trades_monitor_initialized
    _notified_trade_ids = _FifoTradeIdTracker()
    _trades_monitor_initialized = False
    _trades_monitor_warmup_failed_symbols.clear()


def _notified_trade_key(symbol: str, tid: str) -> str:
    """Scope per-symbol exchange trade IDs so identical numeric IDs on different pairs never collide."""
    sym_u = (clean_scalar_str(symbol) or "").upper()
    return f"{sym_u}:{tid}" if sym_u else tid


def check_and_notify_executed_trades(maxage_trade_s=4 * 24 * 3600, symbols_list=None, *, failed_symbols_out=None):
    """Detect and notify newly executed trades on Binance centrally."""
    global _trades_monitor_initialized

    symbols_to_check = symbols_list or sym.symbols
    if not _trades_monitor_initialized:
        for symbol in symbols_to_check:
            try:
                for t in (apitrades.get_trade_orders(None, symbol, maxage_trade_s) or ()):
                    if tid := _extract_trade_uid(t):
                        _notified_trade_ids.add(_notified_trade_key(symbol, tid))
                _trades_monitor_warmup_failed_symbols.discard(symbol)
            except Exception as _e:
                _trades_monitor_warmup_failed_symbols.add(symbol)
                if isinstance(failed_symbols_out, list):
                    failed_symbols_out.append(str(symbol))
                print(f"[MONITORTRADES] Error during trades warmup for {symbol}: {_e}")
        _trades_monitor_initialized = True
        return

    accepted_owner_map: dict | None = None
    for symbol in symbols_to_check:
        try:
            orders = apitrades.get_trade_orders(None, symbol, maxage_trade_s)
            if not isinstance(orders, list):
                orders = list(orders or [])
            if symbol in _trades_monitor_warmup_failed_symbols:
                for t in orders:
                    if tid := _extract_trade_uid(t):
                        _notified_trade_ids.add(_notified_trade_key(symbol, tid))
                _trades_monitor_warmup_failed_symbols.discard(symbol)
                continue
            orders = sorted((t for t in orders if isinstance(t, dict)), key=lambda t: extract_timestamp_ms(t, default=0) or 0)

            new_trades = []
            for trade in orders:
                tid = _extract_trade_uid(trade)
                tkey = _notified_trade_key(symbol, tid) if tid else ""
                if tkey and tkey not in _notified_trade_ids:
                    _notified_trade_ids.add(tkey)
                    new_trades.append(trade)
            if not new_trades:
                continue

            trades_by_order: dict[str, list[dict]] = {}
            for t in new_trades:
                oid = extract_order_id(t, default="") or _extract_trade_uid(t)
                trades_by_order.setdefault(oid, []).append(t)

            all_trades_by_order: dict[str, list[dict]] = {}
            for t in orders:
                oid = extract_order_id(t, default="") or _extract_trade_uid(t)
                all_trades_by_order.setdefault(oid, []).append(t)

            if accepted_owner_map is None:
                try:
                    accepted_owner_map = order_retry.get_accepted_order_owner_map()
                except Exception:
                    accepted_owner_map = {}

            for oid, group in trades_by_order.items():
                first = group[0]
                side = extract_order_side(first) or "SELL"
                raw_sym = first.get("symbol") if isinstance(first, dict) else None
                sym_name = (
                    str(raw_sym).strip()
                    if raw_sym is not None and not isinstance(raw_sym, bool) and str(raw_sym).strip()
                    else str(symbol)
                )
                all_group = all_trades_by_order.get(oid, group)
                cid = next(
                    (c for t in all_group if (c := extract_client_order_id(t, default=""))),
                    "",
                )
                trade_ts_ms = extract_timestamp_ms(first, default=0) or 0
                trade_ts_s = trade_ts_ms / 1000.0 if trade_ts_ms > 0 else None
                trade_venue = (
                    clean_scalar_str(first.get("venue") or first.get("provider_name"))
                    if isinstance(first, dict)
                    else None
                )
                if trade_venue is None:
                    p_fn = getattr(apitrades, "provider_name_for", None)
                    if callable(p_fn):
                        try:
                            raw_p = p_fn(sym_name)
                            if not hasattr(raw_p, "_mock_name"):
                                trade_venue = clean_scalar_str(raw_p)
                        except Exception:
                            trade_venue = None
                try:
                    owner = order_retry.resolve_tracked_order_owner(
                        oid,
                        cid,
                        symbol=sym_name,
                        provider_name=trade_venue,
                        event_ts_s=trade_ts_s,
                        accepted_owner_map=accepted_owner_map,
                    )
                except Exception:
                    owner = "unspecified"
                _, owner_body = alert.format_owner_tags(owner)
                total_qty = sum(extract_order_qty(t) for t in group)
                total_val = sum(extract_order_qty(t) * extract_order_price(t) for t in group)
                avg_price = total_val / total_qty if total_qty > 0 else extract_order_price(first)
                quote = (cachepaths.split_symbol_assets(sym_name) or ("", ""))[1] or "USD"
                fill_suffix = f" ({len(group)} fills)" if len(group) > 1 else ""
                cum_qty = None
                cum_val = None
                if len(all_group) > len(group):
                    cum_qty = sum(extract_order_qty(t) for t in all_group)
                    cum_val = sum(extract_order_qty(t) * extract_order_price(t) for t in all_group)
                    fill_suffix += f" [total: {cum_qty:.4f} {sym_name} (~{cum_val:.2f} {quote}), {len(all_group)} fills]"
                avg_px_str = format_price_log(avg_price)
                venue_slug = resolve_symbol_provider_name(
                    sym_name,
                    market_api=mkt,
                    explicit_venue=(first.get("venue") or first.get("provider")) if isinstance(first, dict) else None,
                    fallback="binance",
                    lowercase=True,
                )
                t_title, t_body = alert.format_trade_notification(
                    "FILLED",
                    side,
                    sym_name,
                    avg_px_str,
                    total_qty,
                    total_val,
                    quote,
                    oid,
                    venue=venue_slug,
                    owner=owner,
                    fills_count=len(group),
                    cum_qty=cum_qty,
                    cum_val=cum_val,
                    cum_fills=len(all_group),
                )
                print(
                    f"[MONITORTRADES] \U0001f389 New executed order{owner_body}: {side} {total_qty:.6f} "
                    f"{sym_name} @ {avg_px_str} (orderId={oid}{fill_suffix})"
                )
                alert.notify(
                    title=t_title,
                    body=t_body,
                    source="monitortrades",
                    symbol=sym_name,
                    price=avg_price,
                )
        except Exception as _e:
            if isinstance(failed_symbols_out, list):
                failed_symbols_out.append(str(symbol))
            print(f"[MONITORTRADES] Error checking executed trades for {symbol}: {_e}")


def is_trend_up(symbol, window_seconds=None, now=None):
    """Evaluate upward trend via CacheShortTrendManager."""
    try:
        mgr = cm.get_short_trend_manager()
        if window_seconds is None:
            fast_w = pw.fast_trend_window_for_symbol(symbol)
            if fast_w is not None and hasattr(mgr, "get_short_trend_for_window"):
                dyn = mgr.get_short_trend_for_window(symbol, fast_w, now=now)
                if isinstance(dyn, dict):
                    return bool(cm.CacheShortTrendManager._eval_upward_formula(dyn))
        if hasattr(mgr, "is_trend_up"):
            return bool(mgr.is_trend_up(symbol, window_seconds=window_seconds, now=now))
        snap = mgr.get_fresh_snapshot(symbol) if now is None else mgr.get_fresh_snapshot(symbol, now=now)
        return cm.CacheShortTrendManager._eval_upward_formula(snap)
    except Exception as e:
        print(f"is_trend_up: snapshot direct failed ({e}) \u2014 treating it as neutral")
    return False


_position_stats_cache = {}
_POSITION_CACHE_HEARTBEAT_SEC = 15.0


def clear_position_stats_cache():
    """Clear position cache and all stateful exit/re-entry tracking for isolation and clean resets."""
    global _LAST_SAVED_MT_STATE_KEY
    for d in (
        _position_stats_cache, _REENTRY_STATE, _LAST_EXIT_KIND, _REENTRY_DONE_SELL_TIME,
        _SL_BOUNCE_STATE, _SL_EPISODE_STATE, _TP_RIDE_STATE, _PENDING_STOP_EXIT,
        _notified_trade_ids,
    ):
        d.clear()
    _LAST_SAVED_MT_STATE_KEY = None
    try:
        _post_stop_guard.clear_post_stop_reentry_cache()
    except Exception:
        pass
    if _MT_PERSISTENCE_ENABLED and "_MT_STATE_FILE" in globals():
        st_path = _effective_mt_state_file() if "_effective_mt_state_file" in globals() else _MT_STATE_FILE
        discard_generation_file(st_path, include_previous=True)


def get_position_stats(symbol, maxage_trade_s, api=None, buy_orders=None, sell_orders=None, force_refresh=False, now_ts=None):
    api = api or mkt
    explicit_orders = buy_orders is not None and sell_orders is not None
    if buy_orders is None:
        buy_orders = api.get_orders(symbol, "BUY", maxage_trade_s)
    if sell_orders is None:
        sell_orders = api.get_orders(symbol, "SELL", maxage_trade_s)
    buy_orders = _coerce_order_list(buy_orders)
    sell_orders = _coerce_order_list(sell_orders)

    now_ts = safe_pos_float(now_ts, default=time.time())
    api_name = getattr(api, "name", None) or getattr(api, "provider_label", None) or type(api).__name__
    cache_key = ((str(api_name), id(api)), cachepaths.canonical_symbol_key(symbol), safe_nonneg_float(maxage_trade_s, 0.0))
    total_buy_qty, total_buy_value, buy_sig = _summarize_orders(buy_orders)
    total_sell_qty, total_sell_value, sell_sig = _summarize_orders(sell_orders)
    entry_sig = (buy_sig, sell_sig)

    if not _parse_bool_flag(force_refresh, default=False):
        cached = _position_stats_cache.get(cache_key)
        if cached is not None and len(cached) >= 4 and cached[3] is api:
            cached_sig, cached_time, cached_val, _ = cached
            if cached_sig == entry_sig and (explicit_orders or 0.0 <= (now_ts - cached_time) < _POSITION_CACHE_HEARTBEAT_SEC):
                return dict(cached_val)

    net_qty, active_avg_buy_price, last_cycle_buy_price = _compute_spot_position(buy_orders, sell_orders)
    res = {
        "buy_qty": total_buy_qty,
        "sell_qty": total_sell_qty,
        "net_qty": net_qty,
        "average_buy_price": (total_buy_value / total_buy_qty) if total_buy_qty > 0 else 0,
        "active_average_buy_price": active_avg_buy_price,
        "last_cycle_buy_price": last_cycle_buy_price,
        "average_sell_price": (total_sell_value / total_sell_qty) if total_sell_qty > 0 else 0,
        "buy_count": len(buy_orders),
        "sell_count": len(sell_orders),
    }
    lru_dict_put(_position_stats_cache, cache_key, (entry_sig, now_ts, res, api), 256)
    return dict(res)


TP_REFERENCE: str = ""

MT_SL_TREND_DEFER_MAX_SEC: float = 0.0
MT_SL_BOUNCE_MIN_RECOVERY_PCT: float = 0.0
MT_SL_BOUNCE_PULLBACK_PCT: float = 0.0
MT_SL_BOUNCE_RATCHET_ENABLED: bool = False
MT_SL_BOUNCE_RATCHET_K: float = 0.0
MT_SL_BOUNCE_MIN_PULLBACK_PCT: float = 0.0
MT_SL_STRUCTURAL_BREAK_ENABLED: bool = False
_SL_BOUNCE_STATE = {}
_SL_EPISODE_STATE: Dict[str, Dict[str, Any]] = {}

MT_SL_DISASTER_BUFFER_RATIO: float = 0.0
MT_SL_DISASTER_VOL_MULTIPLIER: float = 0.0
MT_SL_DISASTER_BUFFER_MIN_PCT: float = 0.0

MT_TP_TREND_RIDE_ENABLED: bool = False
MT_TP_PULLBACK_PCT: float = 0.0
MT_TP_RATCHET_ENABLED: bool = False
MT_TP_RATCHET_K: float = 0.0
MT_TP_RATCHET_MIN_PULLBACK_PCT: float = 0.0
MT_TP_PROFIT_FLOOR_RATIO: float = 0.0
MT_TP_PROFIT_FLOOR_MIN_PCT: float = 0.0
MT_TP_STAGNATION_MAX_SEC: float = 0.0
MT_REENTRY_HYBRID_ENABLED: bool = False
MT_REENTRY_TOLERANCE_PCT: float = 0.0
MT_REENTRY_POST_STOP_COOLDOWN_SEC: float = 0.0
_TP_RIDE_STATE: Dict[str, Dict[str, Any]] = {}
_REENTRY_STATE: Dict[str, Dict[str, Any]] = {}
_LAST_EXIT_KIND: Dict[str, str] = {}
_REENTRY_DONE_SELL_TIME: Dict[str, float] = {}
_PENDING_STOP_EXIT: Dict[str, Dict[str, Any]] = {}

_DEFAULT_MT_STATE_FILE = MtStateStore.default_path()
_MT_STATE_FILE = _DEFAULT_MT_STATE_FILE
_MT_PERSISTENCE_ENABLED = not bool_env("MT_DISABLE_STATE_PERSISTENCE", default=False)
_LAST_SAVED_MT_STATE_KEY: Optional[Tuple[str, str]] = None


def _effective_mt_state_file() -> str:
    if isinstance(_MT_STATE_FILE, str) and _MT_STATE_FILE.strip() and _MT_STATE_FILE != _DEFAULT_MT_STATE_FILE:
        return _MT_STATE_FILE
    return MtStateStore.default_path()


def _save_mt_state(ts: float | None = None):
    """Durably persist in-flight MHDSL bounce, MDHTP ride, and pending stop exits via ``MtStateStore``."""
    global _LAST_SAVED_MT_STATE_KEY
    if not _MT_PERSISTENCE_ENABLED:
        return
    try:
        st_file = _effective_mt_state_file()
        payload = {
            "sl_bounce_state": _SL_BOUNCE_STATE,
            "sl_episode_state": _SL_EPISODE_STATE,
            "tp_ride_state": _TP_RIDE_STATE,
            "reentry_state": _REENTRY_STATE,
            "last_exit_kind": _LAST_EXIT_KIND,
            "reentry_done_sell_time": _REENTRY_DONE_SELL_TIME,
            "pending_stop_exit": _PENDING_STOP_EXIT,
        }
        serialized = canonical_json_key(payload)
        cache_key = (st_file, serialized)
        if _LAST_SAVED_MT_STATE_KEY == cache_key and os.path.exists(st_file):
            return
        MtStateStore.save_state(
            st_file,
            {"version": 1, "ts": safe_pos_float(ts, default=None) or time.time(), **payload},
            indent=2,
        )
        _LAST_SAVED_MT_STATE_KEY = cache_key
    except Exception:
        pass


def _mt_state_symbol_key(s_name: Any) -> str:
    raw = clean_scalar_str(s_name) or ""
    if not raw:
        return ""
    resolved = sym.resolve_registered_symbol_case(raw)
    if resolved != raw:
        return resolved
    return raw if cachepaths.is_kraken_tokenized_asset(raw) else raw.upper()


def _load_mt_state(now_curr: float | None = None):
    """Restore in-flight MHDSL/MDHTP states upon monitor restart via ``MtStateStore``."""
    if not _MT_PERSISTENCE_ENABLED:
        return
    try:
        data = MtStateStore.read_state(_effective_mt_state_file())
        if not isinstance(data, dict):
            return
        now_curr = safe_pos_float(now_curr, default=None) or time.time()
        for key, target in (
            ("sl_bounce_state", _SL_BOUNCE_STATE),
            ("sl_episode_state", _SL_EPISODE_STATE),
            ("tp_ride_state", _TP_RIDE_STATE),
        ):
            raw_map = data.get(key)
            if not isinstance(raw_map, dict):
                continue
            for s_name, state in raw_map.items():
                if not isinstance(state, dict):
                    continue
                started = safe_pos_float(state.get("started_at"), default=None)
                if started is None:
                    continue
                if started > now_curr:
                    state = {**state, "started_at": now_curr}
                    started = now_curr
                if "last_peak_time" in state:
                    lpt = safe_pos_float(state.get("last_peak_time"), default=None)
                    if lpt is None or lpt > now_curr:
                        state = {**state, "last_peak_time": now_curr}
                if 0 <= (now_curr - started) < 86400:
                    if norm_s := _mt_state_symbol_key(s_name):
                        target[norm_s] = state
        raw_reentry = data.get("reentry_state")
        if isinstance(raw_reentry, dict):
            for s_name, state in raw_reentry.items():
                if not isinstance(state, dict) or not (norm_s := _mt_state_symbol_key(s_name)):
                    continue
                st_clean = dict(state)
                if "started_at" in st_clean and st_clean.get("started_at") is not None:
                    started_r = safe_pos_float(st_clean.get("started_at"), default=None)
                    if started_r is None:
                        continue
                    if started_r > now_curr:
                        st_clean["started_at"] = now_curr
                        started_r = now_curr
                    if (now_curr - started_r) >= 7 * 86400:
                        continue
                if "sell_time" in st_clean and st_clean.get("sell_time") is not None:
                    st_sell = safe_pos_float(st_clean.get("sell_time"), default=None)
                    if st_sell is None or st_sell > now_curr + 60.0 or (now_curr - st_sell) >= 7 * 86400:
                        continue
                _REENTRY_STATE[norm_s] = st_clean
        raw_exit_kind = data.get("last_exit_kind")
        if isinstance(raw_exit_kind, dict):
            for s_name, kind in raw_exit_kind.items():
                if isinstance(kind, str) and (norm_s := _mt_state_symbol_key(s_name)):
                    _LAST_EXIT_KIND[norm_s] = kind
        for key, target, max_age in (
            ("reentry_done_sell_time", _REENTRY_DONE_SELL_TIME, 7 * 86400),
        ):
            raw_ts_map = data.get(key)
            if isinstance(raw_ts_map, dict):
                for s_name, ts_raw in raw_ts_map.items():
                    ts_val = safe_pos_float(ts_raw, default=None)
                    if ts_val is not None and 0 <= (now_curr - ts_val) < max_age:
                        if norm_s := _mt_state_symbol_key(s_name):
                            target[norm_s] = ts_val
        raw_pending_stop = data.get("pending_stop_exit")
        if isinstance(raw_pending_stop, dict):
            for s_name, state in raw_pending_stop.items():
                if isinstance(state, dict):
                    p_ts = safe_pos_float(state.get("time"), default=None)
                    if p_ts is None:
                        continue
                    if p_ts > now_curr:
                        state = {**state, "time": now_curr}
                        p_ts = now_curr
                    if 0 <= (now_curr - p_ts) < 300:
                        if norm_s := _mt_state_symbol_key(s_name):
                            _PENDING_STOP_EXIT[norm_s] = state
    except Exception:
        pass


def _is_simulated_env_or_inst(inst: Any = None) -> bool:
    """Return True when running in replay/backtest/simulation or with persistence disabled."""
    if not _MT_PERSISTENCE_ENABLED:
        return True
    if is_simulated_provider_name(_inst_provider(inst)):
        return True
    return is_gemini_llm_disabled()


def _clear_smart_sl_exit(symbol: str, provider: Any = None):
    """Cleanly purge Smart-SL grace records whenever an actual protective exit executes."""
    try:
        _smart_sl_guard.clear_smart_stop_loss(symbol, provider=_inst_provider(provider))
    except Exception:
        pass


def _resolve_exit(
    symbol: str,
    inst: Any = None,
    kind: Optional[str] = None,
    clear_pending: bool = True,
    *,
    dust_resolved: bool = False,
) -> bool:
    """Unified cleanup of tracking and guard state when an exit executes or resolves."""
    if dust_resolved:
        print(f"[{symbol}] Pending Stop-Loss resolved: position is closed or below min_qty/min_notional.")
    if kind:
        _LAST_EXIT_KIND[symbol] = kind
    _REENTRY_STATE.pop(symbol, None)
    _REENTRY_DONE_SELL_TIME.pop(symbol, None)
    if _parse_bool_flag(clear_pending, default=True):
        for st_map in (_PENDING_STOP_EXIT, _SL_BOUNCE_STATE, _SL_EPISODE_STATE, _TP_RIDE_STATE):
            st_map.pop(symbol, None)
    _clear_smart_sl_exit(symbol, inst)
    _save_mt_state()
    return True


def _record_pending_exit(
    symbol: str, inst: Any, kind: str, current_time_s: float, sellable_qty: float, current_price: float,
    outcome_ctx: dict, default_intent_id: Optional[str] = None, client_order_id: Optional[str] = None,
    prev_tp_state: Optional[dict] = None, prev_sl_state: Optional[dict] = None,
):
    """Record an in-flight exit whose outcome is unknown/in-flight and update state."""
    pending_rec = {
        "time": current_time_s, "qty": sellable_qty, "price": current_price,
        "reason": outcome_ctx.get("reason", "unknown"),
        "intent_id": outcome_ctx.get("intent_id") or default_intent_id,
        "client_order_id": outcome_ctx.get("client_order_id") or client_order_id,
        "kind": kind,
    }
    if prev_tp_state:
        pending_rec["prev_tp_state"] = dict(prev_tp_state)
    if prev_sl_state:
        pending_rec["prev_sl_state"] = dict(prev_sl_state)
    _PENDING_STOP_EXIT[symbol] = pending_rec
    _resolve_exit(symbol, inst, kind=kind, clear_pending=False)


_load_mt_state()


_REQUIRED_MT_CONF_KEYS = frozenset({
    "tp_reference",
    "sl_trend_defer_max_s", "sl_bounce_min_recovery_pct", "sl_bounce_pullback_pct",
    "sl_bounce_ratchet_enabled", "sl_bounce_ratchet_k", "sl_bounce_min_pullback_pct",
    "sl_structural_break_enabled", "sl_disaster_buffer_ratio", "sl_disaster_vol_multiplier",
    "sl_disaster_buffer_min_pct", "tp_trend_ride_enabled", "tp_pullback_pct",
    "tp_ratchet_enabled", "tp_ratchet_k", "tp_ratchet_min_pullback_pct",
    "tp_profit_floor_ratio", "tp_profit_floor_min_pct", "tp_stagnation_max_s",
    "reentry_hybrid_enabled", "reentry_tolerance_pct", "reentry_post_stop_cooldown_s",
})


def _parse_mt_bool(key: str, val: str) -> bool:
    parsed = _parse_bool_flag(val, default=None)
    if parsed is not None:
        return parsed
    raise ValueError(f"monitortrades.conf: invalid boolean {key}={val!r}; expected yes/no or true/false")


def _load_mt_conf(path=None):
    """Strictly load mandatory global settings from monitortrades.conf at module init."""
    global TP_REFERENCE
    global MT_SL_TREND_DEFER_MAX_SEC, MT_SL_BOUNCE_MIN_RECOVERY_PCT, MT_SL_BOUNCE_PULLBACK_PCT
    global MT_SL_BOUNCE_RATCHET_ENABLED, MT_SL_BOUNCE_RATCHET_K, MT_SL_BOUNCE_MIN_PULLBACK_PCT, MT_SL_STRUCTURAL_BREAK_ENABLED
    global MT_SL_DISASTER_BUFFER_RATIO, MT_SL_DISASTER_VOL_MULTIPLIER, MT_SL_DISASTER_BUFFER_MIN_PCT
    global MT_TP_TREND_RIDE_ENABLED, MT_TP_PULLBACK_PCT, MT_TP_PROFIT_FLOOR_RATIO, MT_TP_RATCHET_ENABLED, MT_TP_RATCHET_K
    global MT_TP_RATCHET_MIN_PULLBACK_PCT, MT_TP_PROFIT_FLOOR_MIN_PCT, MT_TP_STAGNATION_MAX_SEC, MT_REENTRY_HYBRID_ENABLED, MT_REENTRY_TOLERANCE_PCT, MT_REENTRY_POST_STOP_COOLDOWN_SEC
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitortrades.conf")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing mandatory configuration file: {path}")
    parsed = parse_dotenv(path)
    missing = sorted(_REQUIRED_MT_CONF_KEYS - set(parsed.keys()))
    if missing:
        raise KeyError(f"Missing required keys in {path}: {', '.join(missing)}")

    TP_REFERENCE = parsed["tp_reference"].strip().lower()
    if TP_REFERENCE not in ("last", "average"):
        raise ValueError(f"monitortrades.conf: invalid tp_reference={parsed['tp_reference']!r}")

    MT_SL_TREND_DEFER_MAX_SEC = require_nonneg_float(parsed["sl_trend_defer_max_s"], name="sl_trend_defer_max_s")
    MT_SL_BOUNCE_MIN_RECOVERY_PCT = parse_ratio_or_pct(parsed["sl_bounce_min_recovery_pct"])
    MT_SL_BOUNCE_PULLBACK_PCT = parse_ratio_or_pct(parsed["sl_bounce_pullback_pct"])
    MT_SL_BOUNCE_RATCHET_ENABLED = _parse_mt_bool("sl_bounce_ratchet_enabled", parsed["sl_bounce_ratchet_enabled"])
    MT_SL_BOUNCE_RATCHET_K = require_nonneg_float(parsed["sl_bounce_ratchet_k"], name="sl_bounce_ratchet_k")
    MT_SL_BOUNCE_MIN_PULLBACK_PCT = parse_ratio_or_pct(parsed["sl_bounce_min_pullback_pct"])
    MT_SL_STRUCTURAL_BREAK_ENABLED = _parse_mt_bool("sl_structural_break_enabled", parsed["sl_structural_break_enabled"])
    MT_SL_DISASTER_BUFFER_RATIO = parse_ratio_or_pct(parsed["sl_disaster_buffer_ratio"], pct_cutoff=0.999999999)
    MT_SL_DISASTER_VOL_MULTIPLIER = require_nonneg_float(parsed["sl_disaster_vol_multiplier"], name="sl_disaster_vol_multiplier")
    MT_SL_DISASTER_BUFFER_MIN_PCT = parse_ratio_or_pct(parsed["sl_disaster_buffer_min_pct"])

    MT_TP_TREND_RIDE_ENABLED = _parse_mt_bool("tp_trend_ride_enabled", parsed["tp_trend_ride_enabled"])
    MT_TP_PULLBACK_PCT = parse_ratio_or_pct(parsed["tp_pullback_pct"])
    MT_TP_RATCHET_ENABLED = _parse_mt_bool("tp_ratchet_enabled", parsed["tp_ratchet_enabled"])
    MT_TP_RATCHET_K = require_nonneg_float(parsed["tp_ratchet_k"], name="tp_ratchet_k")
    MT_TP_RATCHET_MIN_PULLBACK_PCT = parse_ratio_or_pct(parsed["tp_ratchet_min_pullback_pct"])
    MT_TP_PROFIT_FLOOR_RATIO = parse_ratio_or_pct(parsed["tp_profit_floor_ratio"], pct_cutoff=0.999999999)
    MT_TP_PROFIT_FLOOR_MIN_PCT = parse_ratio_or_pct(parsed["tp_profit_floor_min_pct"])
    MT_TP_STAGNATION_MAX_SEC = require_nonneg_float(parsed["tp_stagnation_max_s"], name="tp_stagnation_max_s")
    MT_REENTRY_HYBRID_ENABLED = _parse_mt_bool("reentry_hybrid_enabled", parsed["reentry_hybrid_enabled"])
    MT_REENTRY_TOLERANCE_PCT = require_nonneg_float(parsed["reentry_tolerance_pct"], name="reentry_tolerance_pct")
    MT_REENTRY_POST_STOP_COOLDOWN_SEC = require_nonneg_float(parsed["reentry_post_stop_cooldown_s"], name="reentry_post_stop_cooldown_s")

    if not (0.0 < MT_SL_BOUNCE_MIN_PULLBACK_PCT <= MT_SL_BOUNCE_PULLBACK_PCT <= MT_SL_BOUNCE_MIN_RECOVERY_PCT):
        raise ValueError(
            "monitortrades.conf: require 0 < sl_bounce_min_pullback_pct <= sl_bounce_pullback_pct <= sl_bounce_min_recovery_pct"
        )
    if not (0.0 < MT_TP_RATCHET_MIN_PULLBACK_PCT <= MT_TP_PULLBACK_PCT):
        raise ValueError("monitortrades.conf: require 0 < tp_ratchet_min_pullback_pct <= tp_pullback_pct")
    if not (0.0 < MT_SL_DISASTER_BUFFER_RATIO < 1.0) or not (0.0 < MT_TP_PROFIT_FLOOR_RATIO <= 1.0):
        raise ValueError("monitortrades.conf: disaster buffer and profit floor ratios must be in (0, 1]")


_load_mt_conf()

_CACHED_EXIT_MGR_KEY: Optional[tuple] = None
_CACHED_EXIT_MGR: Optional[PositionExitManager] = None


def get_exit_manager() -> PositionExitManager:
    """Return a PositionExitManager instance dynamically configured with module parameters and state."""
    global _CACHED_EXIT_MGR_KEY, _CACHED_EXIT_MGR
    cfg_key = (
        MT_SL_DISASTER_BUFFER_RATIO, MT_SL_DISASTER_VOL_MULTIPLIER, MT_SL_DISASTER_BUFFER_MIN_PCT,
        MT_SL_TREND_DEFER_MAX_SEC, MT_SL_BOUNCE_MIN_RECOVERY_PCT, MT_SL_BOUNCE_PULLBACK_PCT,
        MT_SL_BOUNCE_RATCHET_ENABLED, MT_SL_BOUNCE_RATCHET_K, MT_SL_BOUNCE_MIN_PULLBACK_PCT,
        MT_SL_STRUCTURAL_BREAK_ENABLED, MT_TP_TREND_RIDE_ENABLED, MT_TP_PROFIT_FLOOR_RATIO,
        MT_TP_PROFIT_FLOOR_MIN_PCT, MT_TP_PULLBACK_PCT, MT_TP_RATCHET_ENABLED, MT_TP_RATCHET_K,
        MT_TP_RATCHET_MIN_PULLBACK_PCT, MT_TP_STAGNATION_MAX_SEC, MT_ARE_CLOSE_TOLERANCE_PCT,
        MT_REENTRY_HYBRID_ENABLED, MT_REENTRY_TOLERANCE_PCT, MT_REENTRY_POST_STOP_COOLDOWN_SEC,
    )
    mgr = _CACHED_EXIT_MGR
    if mgr is None or _CACHED_EXIT_MGR_KEY != cfg_key:
        config = PositionExitConfig(
            lost_threshold=0.05,
            sl_disaster_buffer_ratio=MT_SL_DISASTER_BUFFER_RATIO,
            sl_disaster_vol_multiplier=MT_SL_DISASTER_VOL_MULTIPLIER,
            sl_disaster_buffer_min_pct=MT_SL_DISASTER_BUFFER_MIN_PCT,
            sl_trend_defer_max_sec=MT_SL_TREND_DEFER_MAX_SEC,
            sl_bounce_min_recovery_pct=MT_SL_BOUNCE_MIN_RECOVERY_PCT,
            sl_bounce_pullback_pct=MT_SL_BOUNCE_PULLBACK_PCT,
            sl_bounce_ratchet_enabled=MT_SL_BOUNCE_RATCHET_ENABLED,
            sl_bounce_ratchet_k=MT_SL_BOUNCE_RATCHET_K,
            sl_bounce_min_pullback_pct=MT_SL_BOUNCE_MIN_PULLBACK_PCT,
            sl_structural_break_enabled=MT_SL_STRUCTURAL_BREAK_ENABLED,
            smart_sl_enabled=True,
            gain_threshold=0.07,
            tp_trend_ride_enabled=MT_TP_TREND_RIDE_ENABLED,
            tp_profit_floor_ratio=MT_TP_PROFIT_FLOOR_RATIO,
            tp_profit_floor_min_pct=MT_TP_PROFIT_FLOOR_MIN_PCT,
            tp_pullback_pct=MT_TP_PULLBACK_PCT,
            tp_ratchet_enabled=MT_TP_RATCHET_ENABLED,
            tp_ratchet_base_trail=MT_TP_PULLBACK_PCT,
            tp_ratchet_min_trail=MT_TP_RATCHET_MIN_PULLBACK_PCT,
            tp_ratchet_k=MT_TP_RATCHET_K,
            tp_stagnation_max_sec=MT_TP_STAGNATION_MAX_SEC,
            are_close_tolerance_pct=MT_ARE_CLOSE_TOLERANCE_PCT,
            reentry_enabled=True,
            reentry_hybrid_enabled=MT_REENTRY_HYBRID_ENABLED,
            reentry_tolerance_pct=MT_REENTRY_TOLERANCE_PCT,
            reentry_post_stop_cooldown_sec=MT_REENTRY_POST_STOP_COOLDOWN_SEC,
        )
        mgr = PositionExitManager(
            config=config,
            vol_resolver=lambda sym: ((v := get_symbol_volatility_1h(sym)) or 0.0, "1h_cache" if v is not None else "default"),
        )
        _CACHED_EXIT_MGR_KEY = cfg_key
        _CACHED_EXIT_MGR = mgr
    mgr.sl_bounce_state = _SL_BOUNCE_STATE
    mgr.sl_episode_state = _SL_EPISODE_STATE
    mgr.tp_ride_state = _TP_RIDE_STATE
    mgr.reentry_state = _REENTRY_STATE
    return mgr


def compute_disaster_buffer(symbol: str, lost_threshold: float) -> Tuple[float, Dict[str, Any]]:
    """Compute volatility-scaled disaster buffer running Variant A and Variant B in parallel."""
    mgr = get_exit_manager()
    v1h = get_symbol_volatility_1h(symbol)
    return mgr.compute_disaster_buffer(
        symbol=symbol,
        lost_threshold=lost_threshold,
        vol_1h=v1h if v1h is not None else 0.0,
        vol_source="1h_cache" if v1h is not None else "default",
    )


def _build_mt_place_kwargs(
    *,
    inst,
    symbol: str,
    side: str,
    price: float,
    qty: float,
    kind: str,
    is_forced: bool,
    crossing_allowed: bool,
    wait_for_trend: Optional[bool] = None,
    bypass_guards=None,
    intent_id: Optional[str] = None,
    client_order_id: Optional[str] = None,
    safeback_seconds: Optional[float] = None,
    hours: Optional[float] = None,
    cancelorders: bool = True,
    outcome_context: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> dict[str, Any]:
    """Build canonical MonitorTrades placement kwargs from OrderIntent + ExecutionPolicy."""
    prov_name = resolve_symbol_provider_name(
        symbol, market_api=mkt, explicit_venue=getattr(inst, "provider_name", None), lowercase=True
    ) or "default"
    extras: dict[str, Any] = dict(extra) if isinstance(extra, dict) else {}
    if safeback_seconds is not None:
        extras.setdefault("safeback_seconds", safeback_seconds)
    if hours is not None:
        extras.setdefault("hours", hours)
    if cancelorders:
        extras.setdefault("cancelorders", True)
    return build_producer_place_kwargs(
        owner="monitortrades",
        venue=prov_name,
        symbol=symbol,
        side=side,
        qty=qty,
        limit_price=price,
        reference_price=price,
        is_market=is_forced,
        crossing_allowed=crossing_allowed,
        wait_for_trend=wait_for_trend,
        force=True if is_forced else (False if kind == "TP" else None),
        kind=kind,
        intent_id=intent_id,
        client_order_id=client_order_id,
        bypass_guards=bypass_guards,
        include_intent_id=bool(clean_order_id(intent_id)),
        outcome_context=outcome_context,
        extra_kwargs=extras,
    )


def _place_guarded(inst, side, price, qty, min_qty, **kwargs):
    """Place only positive quantities meeting the venue minimum; return whether submitted."""
    qty_f = safe_pos_float(qty, default=None)
    if qty_f is None:
        print(f"[{inst.symbol}] {side} skip: qty={qty}")
        return False
    price_f = safe_pos_float(price, default=None)
    if price_f is None:
        print(f"[{inst.symbol}] {side} skip: price={price}")
        return False
    min_qty_f = safe_nonneg_float(min_qty, default=0.0)
    if min_qty_f > 0.0 and qty_f < min_qty_f:
        print(f"[{inst.symbol}] {side} skip: qty {qty} < venue min qty {min_qty}")
        return False
    return inst.place(side, price_f, qty_f, **kwargs) is not None


def _restore_pending_exit_state(symbol: str, pending_stop: dict, *, clear_pending: bool = False):
    """Restore TP trend-ride or SL bounce state saved before an ambiguous exit submission."""
    prev_tp = pending_stop.get("prev_tp_state")
    if prev_tp and symbol not in _TP_RIDE_STATE:
        _TP_RIDE_STATE[symbol] = dict(prev_tp)
    prev_sl = pending_stop.get("prev_sl_state")
    if prev_sl and symbol not in _SL_BOUNCE_STATE:
        _SL_BOUNCE_STATE[symbol] = dict(prev_sl)
    if clear_pending:
        _PENDING_STOP_EXIT.pop(symbol, None)
        _save_mt_state()


def _is_pending_exit_active(
    symbol: str, inst, sellable_qty: float, min_qty: float, current_time_s: float, current_price: float = 0.0
) -> bool:
    """Reconcile in-flight exit intent, returning True if submission must be deferred."""
    pending_stop = _PENDING_STOP_EXIT.get(symbol)
    if not pending_stop:
        return False
    if _is_untradable_dust(inst, symbol, sellable_qty, current_price, min_qty):
        _resolve_exit(symbol, inst, dust_resolved=True)
        return False

    active_sell_exists = False
    p_cid = extract_client_order_id(pending_stop, default=None)
    prov = getattr(inst, "_provider", None)
    if p_cid and prov and hasattr(prov, "order_by_client_id"):
        try:
            found = prov.order_by_client_id(symbol, p_cid)
            if found and extract_order_id(found, default=None):
                st = str(found.get("status") or "").strip().upper()
                if is_filled_venue_status(st, include_resolved=True):
                    print(f"[{symbol}] Pending Stop-Loss {p_cid} resolved filled on venue.")
                    _resolve_exit(symbol, inst)
                    return True
                if is_working_or_pending_venue_status(st):
                    active_sell_exists = True
                elif is_terminal_non_fill_venue_status(st):
                    print(f"[{symbol}] Pending exit {p_cid} terminal on venue ({st}) \u2014 clearing stale intent for fresh retry.")
                    _restore_pending_exit_state(symbol, pending_stop, clear_pending=True)
                    return False
        except Exception:
            pass

    if not active_sell_exists:
        # Respect active outbox ownership in order_retry_worker (RetryMode.QUEUE) so
        # monitortrades never races the worker by submitting a duplicate exit after 60s.
        p_iid = clean_order_id(pending_stop.get("intent_id")) if isinstance(pending_stop, dict) else None
        p_kind = clean_upper_scalar(pending_stop.get("kind")) if isinstance(pending_stop, dict) else None
        prov_name_lc = (
            resolve_symbol_provider_name(
                symbol, market_api=mkt, explicit_venue=getattr(inst, "provider_name", None), lowercase=True
            )
            or ""
        )
        sym_u = cachepaths.clean_symbol_key(symbol).upper()
        cur_px_f = safe_pos_float(current_price, default=None)
        try:
            for rec in order_retry.load_all() or ():
                if not isinstance(rec, dict):
                    continue
                if order_retry.is_expired(rec, now=current_time_s):
                    continue
                if cachepaths.clean_symbol_key(rec.get("symbol") or "").upper() != sym_u:
                    continue
                if clean_upper_scalar(rec.get("side")) != "SELL":
                    continue
                rec_prov = (clean_scalar_str(rec.get("provider_name")) or "").lower()
                if prov_name_lc and rec_prov and rec_prov != prov_name_lc:
                    continue
                rec_cid = order_retry.record_client_order_id(rec)
                rec_iid = clean_order_id(rec.get("intent_id"))
                rec_pk = rec.get("place_kwargs") if isinstance(rec.get("place_kwargs"), dict) else {}
                rec_mod = (clean_scalar_str(rec_pk.get("module")) or "").lower()
                rec_kind = clean_upper_scalar(rec.get("kind")) or clean_upper_scalar(rec_pk.get("kind"))
                direct_id_match = (
                    (p_cid and rec_cid and rec_cid.lower() == p_cid.lower())
                    or (p_iid and rec_iid and rec_iid.lower() == p_iid.lower())
                )
                same_mt_kind = (
                    rec_mod == "monitortrades"
                    and (p_kind is None or rec_kind is None or rec_kind == p_kind)
                )
                if not (direct_id_match or same_mt_kind):
                    continue
                rec_lc = order_retry.record_lifecycle(rec)
                rec_sub = (clean_scalar_str(rec.get("submission_state")) or "").lower()
                is_inflight = rec_lc == "accepted" or rec_sub in order_retry.INFLIGHT_SUBMISSION_STATES
                if not is_inflight and cur_px_f is not None and not order_retry.price_gate_ok(rec, cur_px_f):
                    continue
                active_sell_exists = True
                break
        except Exception:
            pass

    if not active_sell_exists:
        open_orders_fn = getattr(inst, "open_orders", None)
        if callable(open_orders_fn):
            try:
                active_sell_exists = any(
                    extract_order_side(active_ord) == "SELL" for active_ord in (open_orders_fn() or [])
                )
            except Exception:
                pass

    pending_ts = extract_timestamp_s(pending_stop, default=current_time_s) or current_time_s
    pending_ts_f = safe_pos_float(pending_ts, default=None)
    if pending_ts_f is None or pending_ts_f > current_time_s:
        pending_ts_f = current_time_s * 1.0
        if isinstance(pending_stop, dict):
            pending_stop["time"] = current_time_s
    elapsed = current_time_s - math.trunc(pending_ts_f)
    if active_sell_exists or elapsed < 60:
        print(
            f"[{symbol}] Pending Stop-Loss in flight (elapsed={elapsed}s, active_sell={active_sell_exists}) "
            "\u2014 deferring duplicate submission pending reconciliation."
        )
        return True

    print(f"[{symbol}] Pending Stop-Loss reconciliation timeout ({elapsed}s >= 60s) with no active sell order \u2014 allowing retry with original intent.")
    _restore_pending_exit_state(symbol, pending_stop)
    return False


def _is_trend_gate_deferred(symbol: str, inst: Any = None, side: str = "SELL") -> bool:
    """Check whether the trend gate would defer a placement."""
    prov = _inst_provider(inst)
    if prov and str(prov).strip().lower() in ("replay", "backtest", "sim"):
        return False
    try:
        return pw.should_wait_short_trend(
            cm.get_short_trend_manager(), side, symbol, short_trend_cls=cm.CacheShortTrendManager
        )
    except Exception:
        return False


def _log_tp_hold_state(symbol: str, snapshot: PositionSnapshot, decision: ExitDecision, gain_threshold: float):
    ride_state = _TP_RIDE_STATE.get(symbol, {})
    raw_peak_f = safe_pos_float(ride_state.get("peak_price"), 0.0)
    peak_px = raw_peak_f if raw_peak_f > 0.0 else snapshot.current_price
    pullback_from_peak = snapshot.pullback_ratio(peak_px)
    stagnation_elapsed = snapshot.current_time_s - safe_pos_float(ride_state.get("last_peak_time"), snapshot.current_time_s)
    peak_gain = safe_float(ride_state.get("peak_gain"), 0.0)
    profit_floor = max(gain_threshold * MT_TP_PROFIT_FLOOR_RATIO, MT_TP_PROFIT_FLOOR_MIN_PCT)
    if decision.metadata.get("state") == "initiated":
        print(
            f"[{symbol}] Take-Profit entered trend-ride watch (trend up): gain={snapshot.gain_pct:.2f}%, "
            f"floor={profit_floor*100:.2f}%, starting {MT_TP_STAGNATION_MAX_SEC:.0f}s stagnation timer"
        )
    else:
        print(
            f"[{symbol}] Take-Profit deferred by upward trend (riding peak={peak_px:.4f} "
            f"[+ {peak_gain*100:.2f}%], pullback={pullback_from_peak*100:.2f}%, "
            f"stagnation={stagnation_elapsed:.0f}s/{MT_TP_STAGNATION_MAX_SEC:.0f}s)"
        )


def _execute_take_profit(
    inst, snapshot: PositionSnapshot, tp_decision: ExitDecision, sbs: float, min_qty: float,
    prev_tp_state: dict, gain_threshold: float, pending_tp: Optional[dict] = None,
) -> bool:
    """Execute Take-Profit exit order with state persistence and rollback."""
    symbol, current_price, sellable_qty, current_time_s = (
        snapshot.symbol,
        snapshot.current_price,
        snapshot.sellable_qty,
        snapshot.current_time_s,
    )
    if not _state_matches_buy_price(prev_tp_state, snapshot.avg_buy_price):
        prev_tp_state = {}

    def _restore_tp_state() -> bool:
        if prev_tp_state:
            _TP_RIDE_STATE[symbol] = prev_tp_state
            _save_mt_state()
        return False

    gt_s_active = (not bool(tp_decision.forced)) and order_guard.gt_s_enforce_sell_enabled()
    is_forced_tp = bool(tp_decision.forced)
    cur_px_f = safe_pos_float(current_price, default=None)
    is_below_cost_emergency = is_forced_tp and cur_px_f is not None and cur_px_f < snapshot.avg_buy_price
    print(f"Price increased with {snapshot.gain_pct:.2f}% by more than {gain_threshold * 100:.2f}% versus buy price! (decision={tp_decision.reason})")
    cancelled_tp_orders: list[dict] = []
    if is_below_cost_emergency:
        cancelled_tp_orders = _cancel_resting_tp_orders(inst, symbol)
        avail_f = safe_nonneg_float(inst.free(), default=None)
        if avail_f is not None:
            sellable_qty = min(avail_f, snapshot.net_qty) if inst.isolation == "own_ledger" else avail_f
    if sellable_qty <= 0 or (gt_s_active and _is_trend_gate_deferred(symbol, inst)):
        if sellable_qty <= 0:
            print(f"No can sell (sellable_qty={sellable_qty})")
        else:
            print(f"[{symbol}] Take-Profit placement would be deferred by trend gate (trend up) \u2014 keeping ride state intact!")
        if cancelled_tp_orders:
            _restore_resting_tp_orders(inst, symbol, cancelled_tp_orders, sellable_qty, "no_sellable_qty")
        return _restore_tp_state()

    sell_frac = safe_pos_float(getattr(tp_decision, "sell_fraction", 1.0), 1.0)
    sell_qty = round(sellable_qty * sell_frac, 8) if 0.0 < sell_frac < 1.0 else sellable_qty
    if safe_pos_float(sell_qty, default=None) is None:
        print(f"No can sell (sell_qty={sell_qty})")
        if cancelled_tp_orders:
            _restore_resting_tp_orders(inst, symbol, cancelled_tp_orders, sellable_qty, "invalid_sell_qty")
        return _restore_tp_state()
    bypass_pg = current_price < snapshot.avg_buy_price or is_forced_tp
    tp_intent_id = (pending_tp or {}).get("intent_id") or f"mt_tp_{symbol}_{math.trunc(current_time_s)}"
    tp_cid = (pending_tp or {}).get("client_order_id")
    tp_outcome_ctx = {}
    if not is_forced_tp and cur_px_f is None:
        return _restore_tp_state()
    prov_name = resolve_symbol_provider_name(
        symbol, market_api=mkt, explicit_venue=getattr(inst, "provider_name", None), lowercase=True
    ) or ""
    use_crossing = (not is_forced_tp) and allows_near_market_crossing(prov_name, symbol)
    tp_price = (
        compute_near_market_limit_price("SELL", cur_px_f, MONITOR_MIN_PROC / 100.0, crossing=True)
        if (use_crossing and cur_px_f is not None)
        else current_price
    )
    if (
        cur_px_f is not None
        and (tp_px_f := safe_pos_float(tp_price, default=None)) is not None
        and tp_px_f < snapshot.avg_buy_price
        and cur_px_f >= snapshot.avg_buy_price
        and not bypass_pg
    ):
        tp_price = cur_px_f
    if not is_forced_tp and safe_pos_float(tp_price, default=None) is None:
        return _restore_tp_state()
    tp_bypass_guards = {"all"} if is_below_cost_emergency else ({"profit_guard"} if bypass_pg else None)
    place_kw = _build_mt_place_kwargs(
        inst=inst,
        symbol=symbol,
        side="SELL",
        price=tp_price,
        qty=sell_qty,
        kind="TP",
        is_forced=is_forced_tp,
        crossing_allowed=use_crossing,
        wait_for_trend=gt_s_active,
        bypass_guards=tp_bypass_guards,
        intent_id=tp_intent_id,
        client_order_id=tp_cid,
        safeback_seconds=sbs,
        hours=MT_SELL_SAFEBACK_HOURS,
        cancelorders=True,
        outcome_context=tp_outcome_ctx,
    )
    if not bypass_pg:
        place_kw.setdefault("bypass_guards", None)
    placed = _place_guarded(inst, "SELL", tp_price, sell_qty, min_qty, **place_kw)
    if placed:
        return _resolve_exit(symbol, inst, kind="TP")
    if tp_outcome_ctx.get("state") == "unknown":
        _TP_RIDE_STATE.pop(symbol, None)
        print(f"[{symbol}] Take-Profit submit outcome unknown/in-flight ({tp_outcome_ctx.get('reason')}) \u2014 deferring duplicate submission")
        _record_pending_exit(
            symbol, inst, "TP", current_time_s, sell_qty, tp_price,
            tp_outcome_ctx, default_intent_id=tp_intent_id, client_order_id=tp_cid,
            prev_tp_state=prev_tp_state,
        )
        return True
    _PENDING_STOP_EXIT.pop(symbol, None)
    if prev_tp_state:
        if _is_terminal_dust_refusal(tp_outcome_ctx.get("reason")):
            _TP_RIDE_STATE.pop(symbol, None)
        else:
            _TP_RIDE_STATE[symbol] = prev_tp_state
    _save_mt_state()
    if cancelled_tp_orders:
        _restore_resting_tp_orders(inst, symbol, cancelled_tp_orders, sellable_qty, tp_outcome_ctx.get("state"))
    return False


def _log_sl_hold_state(symbol: str, snapshot: PositionSnapshot, decision: ExitDecision, lost_threshold: float):
    bounce_state = _SL_BOUNCE_STATE.get(symbol, {})
    raw_peak_f = safe_pos_float(bounce_state.get("peak_bounce_price"), 0.0)
    peak_px = raw_peak_f if raw_peak_f > 0.0 else snapshot.current_price
    elapsed = snapshot.current_time_s - safe_pos_float(bounce_state.get("started_at"), snapshot.current_time_s)
    disaster_floor = safe_pos_float(
        decision.metadata.get("disaster_floor"), lost_threshold + MT_SL_DISASTER_BUFFER_MIN_PCT
    )
    if decision.metadata.get("state") == "initiated":
        print(
            f"[{symbol}] Stop-Loss entered bounce watch (trend up): dip={snapshot.loss_pct:.2f}%, "
            f"disaster_floor={disaster_floor*100:.2f}%, starting {MT_SL_TREND_DEFER_MAX_SEC:.0f}s timer"
        )
    elif "smart_stop_loss_deferred" in decision.reason:
        print(f"[{symbol}] Smart Stop-Loss DEFERRED: {decision.reason}")
    else:
        print(
            f"[{symbol}] Stop-Loss deferred by upward trend ({elapsed:.0f}s/{MT_SL_TREND_DEFER_MAX_SEC:.0f}s, "
            f"loss={snapshot.loss_pct:.2f}%, peak_px={peak_px:.4f}, floor={disaster_floor*100:.2f}%)"
        )


def _execute_stop_loss(
    inst, snapshot: PositionSnapshot, sl_decision: ExitDecision, sbs: float, min_qty: float,
    lost_threshold: float, prev_sl_state: dict, pending_stop: Optional[dict] = None,
) -> bool:
    """Execute Stop-Loss exit order, cancelling resting orders and managing rollback."""
    symbol, current_price, current_time_s, sl_reason = (
        snapshot.symbol,
        snapshot.current_price,
        snapshot.current_time_s,
        sl_decision.reason,
    )

    if sl_decision.forced and sl_decision.metadata.get("priority") == 1:
        print(f"\U0001f6d1 [{symbol}] MHDSL DISASTER CIRCUIT BREAKER: {sl_reason} \u2014 bypassing bounce deferral!")
    print(f"Price decreased with {snapshot.loss_pct}% by more than {lost_threshold * 100}% versus buy price! (decision={sl_reason})")

    if not _state_matches_buy_price(prev_sl_state, snapshot.avg_buy_price):
        prev_sl_state = {}
    episode_state = _SL_EPISODE_STATE.get(symbol) or {}
    episode_started_at = (
        episode_state.get("started_at") if _state_matches_buy_price(episode_state, snapshot.avg_buy_price) else None
    )
    bounce_started_at = (prev_sl_state or {}).get("started_at") or episode_started_at
    cand_bs = safe_pos_float(bounce_started_at, default=None)
    bounce_started_f = min(cand_bs, current_time_s * 1.0) if cand_bs is not None else None
    if prev_sl_state and bounce_started_f is not None and prev_sl_state.get("started_at") != bounce_started_f:
        prev_sl_state = {**prev_sl_state, "started_at": bounce_started_f}
    gt_s_active = (not bool(sl_decision.forced)) and order_guard.gt_s_enforce_sell_enabled()
    if gt_s_active and _is_trend_gate_deferred(symbol, inst):
        print(f"[{symbol}] Stop-Loss placement would be deferred by trend gate (trend up) \u2014 keeping resting TP orders intact!")
        _SL_BOUNCE_STATE[symbol] = prev_sl_state or _build_sl_bounce_state(snapshot, bounce_started_f)
        _save_mt_state()
        return False

    cancelled_tp_orders = _cancel_resting_tp_orders(inst, symbol)

    avail_f = safe_nonneg_float(inst.free(), default=None)
    sellable_qty = snapshot.sellable_qty
    if avail_f is not None:
        sellable_qty = min(avail_f, snapshot.net_qty) if inst.isolation == "own_ledger" else avail_f

    placed = False
    outcome_ctx = {}
    stop_intent_id = (pending_stop or {}).get("intent_id") or f"mt_sl_{symbol}_{math.trunc(current_time_s)}"
    stop_cid = (pending_stop or {}).get("client_order_id")
    if sellable_qty > 0:
        place_kw = _build_mt_place_kwargs(
            inst=inst,
            symbol=symbol,
            side="SELL",
            price=current_price,
            qty=sellable_qty,
            kind="STOP",
            is_forced=True,
            crossing_allowed=False,
            wait_for_trend=gt_s_active,
            bypass_guards={"all"},
            intent_id=stop_intent_id,
            client_order_id=stop_cid,
            safeback_seconds=sbs,
            hours=MT_SELL_SAFEBACK_HOURS,
            cancelorders=True,
            outcome_context=outcome_ctx,
        )
        placed = _place_guarded(inst, "SELL", current_price, sellable_qty, min_qty, **place_kw)

    if placed:
        return _resolve_exit(symbol, inst, kind="STOP")

    sl_state = outcome_ctx.get("state")
    if sl_state == "unknown":
        print(f"[{symbol}] Stop-Loss submit outcome unknown/in-flight ({outcome_ctx.get('reason')}) \u2014 TP restoration deferred pending stop reconciliation")
        _SL_BOUNCE_STATE.pop(symbol, None)
        _record_pending_exit(
            symbol, inst, "STOP", current_time_s, sellable_qty, current_price,
            outcome_ctx, default_intent_id=stop_intent_id, client_order_id=stop_cid,
            prev_sl_state=prev_sl_state,
        )
        return True

    _PENDING_STOP_EXIT.pop(symbol, None)
    if prev_sl_state or outcome_ctx.get("reason") == "trend_deferred":
        if prev_sl_state and _is_terminal_dust_refusal(outcome_ctx.get("reason")):
            _SL_BOUNCE_STATE.pop(symbol, None)
        else:
            _SL_BOUNCE_STATE[symbol] = prev_sl_state or _build_sl_bounce_state(snapshot, bounce_started_f)
        _save_mt_state()
    if cancelled_tp_orders:
        _restore_resting_tp_orders(inst, symbol, cancelled_tp_orders, sellable_qty, sl_state)
    print(f"No can sell (sellable_qty={sellable_qty})")
    return False


def _handle_position_recovery(inst, snapshot: PositionSnapshot, lost_threshold: float):
    """Reset tracking structures and notify Smart-SL guard when position recovers into neutral/safe territory."""
    symbol = snapshot.symbol
    if symbol in _SL_BOUNCE_STATE:
        bounce_state = _SL_BOUNCE_STATE.pop(symbol, None) or {}
        if _state_matches_buy_price(bounce_state, snapshot.avg_buy_price):
            print(
                f"[{symbol}] \U0001f389 Stop-Loss bounce successfully recovered! Position saved from dip "
                f"({snapshot.loss_pct:.2f}% <= {lost_threshold*100:.2f}%)."
            )
    _SL_EPISODE_STATE.pop(symbol, None)
    _PENDING_STOP_EXIT.pop(symbol, None)
    _TP_RIDE_STATE.pop(symbol, None)
    _save_mt_state()
    try:
        _smart_sl_guard._DEFAULT_RECOVERY_GUARD.on_recovered(
            symbol, snapshot.loss_ratio, lost_threshold,
            now=snapshot.current_time_s,
            provider=snapshot.provider or _inst_provider(inst),
            current_price=snapshot.current_price,
            buy_price=snapshot.avg_buy_price,
        )
    except Exception:
        pass
    if getattr(builtins.print, "__name__", "") != "_dummy_print":
        print("Nothing interesting")


_REENTRY_BELOW_SELL_BYPASS_GUARDS = frozenset({"all"})


def _defer_post_stop_reentry_before_ai(symbol: str, detail: str) -> bool:
    print(f"[{symbol}] Post-STOP re-entry deferred before AI guard: {detail}")
    return False


def _can_pass_buy_quantity_policy(
    inst, symbol: str, current_price: float, requested_qty: float,
    min_qty: float = 0.0, sell_price: Optional[float] = None,
) -> bool:
    """Verify whether provider balance, 24h weight policy, and intelligence scaling permit a valid BUY quantity."""
    provider = getattr(inst, "provider", None) or getattr(inst, "_provider", None)
    if not _has_live_quantity_policy(provider):
        return True
    try:
        below_sell = 0.0 < safe_float(current_price, 0.0) < safe_float(sell_price, 0.0)
        extra_bg = _REENTRY_BELOW_SELL_BYPASS_GUARDS if below_sell else {"G_PROF", "GLLM1"}
        reentry_bg = _resolve_inst_bypass_guards(inst, provider=provider, extra_bypass=extra_bg)
        decision, quote_asset = _eval_reentry_buy_quantity_decision(
            inst, provider, symbol, current_price, requested_qty, reentry_bg, buy_safeback_hours=MT_BUY_SAFEBACK_HOURS
        )
        if decision is None:
            return True
        final_qty = safe_nonneg_float(getattr(decision, "final_qty", 0.0), 0.0)
        if final_qty <= 0.0:
            refuse_reason = getattr(decision, "refuse_reason", None) or "qty_zero_after_policy"
            balance_asset = getattr(decision, "balance_asset", None) or quote_asset or "quote"
            return _defer_post_stop_reentry_before_ai(symbol, f"{refuse_reason} asset={balance_asset}")
        if min_qty and final_qty < (safe_pos_float(min_qty, 0.0) or 0.0):
            return _defer_post_stop_reentry_before_ai(symbol, f"qty_below_min ({final_qty} < {min_qty})")
        refusal = check_order_filter_refusal(
            provider, symbol, "BUY", current_price, final_qty, market=False, enforce_business_minimum=True
        )
        if refusal:
            return _defer_post_stop_reentry_before_ai(symbol, f"qty {final_qty} refused by filter ({refusal})")
        if not below_sell and callable(getattr(provider, "get_orders", None)):
            dl_ok, dl_reason = order_guard.unpack_daily_limit_result(
                order_guard.daily_limit_guard(provider, symbol, "BUY", bypass_guards=reentry_bg)
            )
            if not dl_ok:
                return _defer_post_stop_reentry_before_ai(symbol, str(dl_reason))
        if not below_sell:
            intel_ok, intel_reason, intel_scale = order_guard.check_intelligence_guards(
                provider, symbol, "BUY", current_price, qty=final_qty, bypass_guards=reentry_bg
            )
            if not intel_ok:
                return _defer_post_stop_reentry_before_ai(symbol, f"intelligence_guard ({intel_reason})")
            intel_scale_f = safe_float(intel_scale, 1.0)
            if intel_scale_f is not None and 0.0 < intel_scale_f < 1.0:
                ok_scaled, _ = _validate_scaled_buy_qty(
                    provider, symbol, current_price, final_qty, intel_scale_f, min_qty,
                    "Post-STOP re-entry deferred before AI guard", qty_label="late-scaled qty",
                )
                if not ok_scaled:
                    return False
        if not _is_simulated_env_or_inst(inst) and _is_trend_gate_deferred(symbol, inst, side="BUY"):
            return _defer_post_stop_reentry_before_ai(symbol, "trend_deferred")
    except Exception:
        return True
    return True


_POST_STOP_AI_APPLIED_SCALE: dict[str, float] = {}
_POST_STOP_AI_NOT_ENFORCED: set[str] = set()


def _restore_reentry_state(symbol: str, prev_reentry_state: dict, *, save: bool = True) -> None:
    if prev_reentry_state:
        _REENTRY_STATE[symbol] = prev_reentry_state
        if save:
            _save_mt_state()


def _resolve_mt_buy_qty(
    current_price: float, buy_budget: Optional[float], buy_qty_cfg: Optional[float], fallback_qty: float = 1.0
) -> float:
    return round((buy_budget / current_price) if buy_budget else (buy_qty_cfg or fallback_qty), 6)


def _apply_post_stop_ai_guard(
    symbol: str, current_price: float, sell_price: float, sell_time: float,
    reentry_snap: ReentrySnapshot, buy_budget: Optional[float], buy_qty_cfg: Optional[float],
    qty: float, inst: Any = None,
) -> tuple[bool, Optional[float], Optional[float], float]:
    """Validate post-STOP re-entry via Pillar 3 AI guard, returning (allowed, budget, cfg, qty)."""
    _POST_STOP_AI_APPLIED_SCALE.pop(symbol, None)
    _POST_STOP_AI_NOT_ENFORCED.discard(symbol)
    if _is_simulated_env_or_inst(inst):
        return True, buy_budget, buy_qty_cfg, qty
    try:
        provider = (getattr(inst, "provider", None) or getattr(inst, "_provider", None)) if inst is not None else None
        caller_bg = _resolve_inst_bypass_guards(inst, provider=provider)
        if GUARD_REGISTRY["GLLM1"].is_bypassed(caller_bg) or _high_stake_guard.is_llm_guard_exempt():
            return True, buy_budget, buy_qty_cfg, qty
        if 0.0 < safe_float(current_price, 0.0) < safe_float(sell_price, 0.0):
            return True, buy_budget, buy_qty_cfg, qty
        _ps_guard = _post_stop_guard.get_post_stop_reentry_guard()
        if getattr(_ps_guard, "mode", None) in ("off", "shadow"):
            _POST_STOP_AI_NOT_ENFORCED.add(symbol)
        raw_trough = safe_pos_float(reentry_snap.post_sell_trough, default=None)
        _trough_px = raw_trough if raw_trough is not None else min(sell_price, current_price)
        _est_qty = _resolve_mt_buy_qty(current_price, buy_budget, buy_qty_cfg, qty)
        if _has_live_quantity_policy(provider):
            try:
                q_dec, _ = _eval_reentry_buy_quantity_decision(
                    inst, provider, symbol, current_price, _est_qty, {"G_PROF", "GLLM1"} | caller_bg,
                    buy_safeback_hours=MT_BUY_SAFEBACK_HOURS,
                )
                if q_dec is not None:
                    policy_qty = safe_nonneg_float(getattr(q_dec, "final_qty", 0.0), 0.0)
                    if 0.0 < policy_qty < _est_qty:
                        _est_qty = round(policy_qty, 6)
            except Exception:
                pass
        _ps_dec = _ps_guard.check(
            symbol=symbol, current_price=current_price, last_sell_price=sell_price,
            trough=_trough_px, bounce_pct=reentry_snap.bounce_ratio(_trough_px),
            qty=_est_qty, notional_eur=_est_qty * current_price,
            last_sell_time_s=sell_time, now=reentry_snap.current_time_s,
        )
        ps_allowed, _ps_brake, ps_scale, ps_reason = unpack_guard_decision(
            _ps_dec, default_reason="post_stop_ai_veto"
        )
        if not ps_allowed or ps_scale <= 0.0:
            print(f"[{symbol}] Post-STOP re-entry VETOED by Pillar 3 AI: {ps_reason}")
            return False, buy_budget, buy_qty_cfg, qty
        if ps_scale < 1.0:
            print(f"[{symbol}] Post-STOP re-entry DOWNSCALED by Pillar 3 AI to {ps_scale * 100:.0f}%: {ps_reason}")
            scale = safe_pos_float(ps_scale, 1.0) or 1.0
            scaled_qty = _est_qty * scale
            if provider is not None and not isinstance(provider, str):
                min_qty_fn = getattr(inst, "min_qty", None)
                min_q = (safe_nonneg_float(min_qty_fn(), default=0.0) or 0.0) if callable(min_qty_fn) else 0.0
                ok_scaled, scaled_qty = _validate_scaled_buy_qty(
                    provider, symbol, current_price, _est_qty, scale, min_q,
                    "Post-STOP re-entry deferred after AI downscale",
                )
                if not ok_scaled:
                    return False, buy_budget, buy_qty_cfg, qty
            if buy_budget:
                buy_budget = min(buy_budget * scale, scaled_qty * current_price)
            elif buy_qty_cfg:
                buy_qty_cfg = min(buy_qty_cfg * scale, scaled_qty)
            else:
                qty = min(qty * scale, scaled_qty)
            _POST_STOP_AI_APPLIED_SCALE[symbol] = scale
    except Exception as e:
        print(f"[{symbol}] Post-STOP AI guard error (fail-open fallback): {e}")
    return True, buy_budget, buy_qty_cfg, qty


def _execute_reentry_buy(
    inst, symbol: str, current_price: float, buy_qty: float, min_qty: float, sbs: float,
    last_exit_kind: str, prev_reentry_state: dict, applied_scale: float = 1.0,
    sell_price: Optional[float] = None,
) -> bool:
    """Submit guarded re-entry BUY order and clear tracking state upon submission."""
    prov_name = resolve_symbol_provider_name(
        symbol, market_api=mkt, explicit_venue=getattr(inst, "provider_name", None), lowercase=True
    ) or ""
    use_crossing = allows_near_market_crossing(prov_name, symbol)
    cp_pos = safe_pos_float(current_price, default=None)
    if cp_pos is None:
        _restore_reentry_state(symbol, prev_reentry_state)
        return False
    _default_offset = (
        min(MT_BUY_PRICE_OFFSET, cp_pos * (MONITOR_MIN_PROC / 100.0))
        if use_crossing
        else 0.0
    )
    order_price = cp_pos + inst.param("mt", "buy_price_offset", _default_offset, float)
    reentry_outcome_ctx = {}
    sell_price_f = safe_float(sell_price, 0.0)
    below_sell = 0.0 < cp_pos < sell_price_f
    if below_sell:
        if order_price >= sell_price_f:
            order_price = cp_pos
        _POST_STOP_AI_NOT_ENFORCED.discard(symbol)
        reentry_bypass = set(_REENTRY_BELOW_SELL_BYPASS_GUARDS)
    elif last_exit_kind == "STOP":
        ai_not_enforced = symbol in _POST_STOP_AI_NOT_ENFORCED and not _is_simulated_env_or_inst(inst)
        _POST_STOP_AI_NOT_ENFORCED.discard(symbol)
        reentry_bypass = {"G_PROF"} if ai_not_enforced else {"G_PROF", "GLLM1"}
    else:
        reentry_bypass = {"G_PROF"} if MT_REENTRY_HYBRID_ENABLED else None
    extra_kwargs = {}
    applied_scale_f = safe_float(applied_scale, 1.0)
    if applied_scale_f is not None and 0.0 < applied_scale_f < 1.0 and not _is_simulated_env_or_inst(inst):
        extra_kwargs["applied_scale"] = applied_scale_f
    if safe_pos_float(order_price, default=None) is None or safe_pos_float(buy_qty, default=None) is None:
        _restore_reentry_state(symbol, prev_reentry_state)
        return False
    reentry_kw = _build_mt_place_kwargs(
        inst=inst,
        symbol=symbol,
        side="BUY",
        price=order_price,
        qty=buy_qty,
        kind="REENTRY",
        is_forced=False,
        crossing_allowed=use_crossing,
        bypass_guards=reentry_bypass,
        safeback_seconds=sbs,
        hours=MT_BUY_SAFEBACK_HOURS,
        cancelorders=True,
        outcome_context=reentry_outcome_ctx,
        extra=extra_kwargs,
    )
    if reentry_bypass is None:
        reentry_kw.setdefault("bypass_guards", None)
    placed = _place_guarded(inst, "BUY", order_price, buy_qty, min_qty, **reentry_kw)
    if placed or reentry_outcome_ctx.get("state") == "unknown":
        sell_t = safe_pos_float(
            prev_reentry_state.get("sell_time") if isinstance(prev_reentry_state, dict) else None, default=None
        )
        if sell_t is not None:
            _REENTRY_DONE_SELL_TIME[symbol] = sell_t
        _REENTRY_STATE.pop(symbol, None)
        _LAST_EXIT_KIND.pop(symbol, None)
        _save_mt_state()
        return True
    _restore_reentry_state(symbol, prev_reentry_state)
    return False


def _resolve_mt_inst_cfg(inst):
    """Resolve and cache parsed ``mt.*`` instrument parameters against current module defaults."""
    is_real_inst = type(inst) is Instrument
    if is_real_inst:
        key = (TP_REFERENCE,)
        cached = getattr(inst, "_mt_cfg_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
    _g = inst.param("mt", "gain", None, float)
    _l = inst.param("mt", "lost", None, float)
    _md = inst.param("mt", "maxage_days", None, float)
    vals = (
        _g / 100.0 if _g is not None else 0.07,
        _l / 100.0 if _l is not None else 0.033,
        math.trunc(_md * 24 * 3600) if _md is not None else 4 * 24 * 3600,
        str(inst.param("mt", "price_reference", TP_REFERENCE) or TP_REFERENCE).strip().lower(),
        inst.param("mt", "buy_budget", None, float),
        inst.param("mt", "buy_qty", None, float),
        inst.param("mt", "max_budget", None, float),
        safe_nonneg_float(inst.min_qty(), 0.0),
        _inst_provider(inst),
    )
    if is_real_inst:
        try:
            inst._mt_cfg_cache = (key, vals)
        except AttributeError:
            pass
    return vals


def monitor_price_and_trade(inst, sbs, maxage_trade_s=None, gain_threshold=None, lost_threshold=None, now_fn=None):
    """Use injectable ``now_fn`` so replay time can follow its market-data provider."""
    now_fn = now_fn or time.time
    if not isinstance(inst, Instrument):
        sym_s = str(inst)
        inst = Instrument(name=sym_s, symbol=sym_s, provider=mkt.provider_name_for(sym_s), base=resolve_assets(sym_s)[0])
    symbol = inst.symbol
    _verbose = builtins.print.__name__ != "_dummy_print"
    (
        _def_gain, _def_lost, _def_maxage_s,
        tp_ref, buy_budget, buy_qty_cfg, max_budget,
        min_qty, _prov_label,
    ) = _resolve_mt_inst_cfg(inst)
    if gain_threshold is None:
        gain_threshold = _def_gain
    if lost_threshold is None:
        lost_threshold = _def_lost
    if maxage_trade_s is None:
        maxage_trade_s = _def_maxage_s

    current_time_s = math.trunc(resolve_now_ts(now_fn()))
    trade_orders_buy = _coerce_order_list(inst.orders("BUY", maxage_trade_s))
    trade_orders_sell = _coerce_order_list(inst.orders("SELL", maxage_trade_s))
    if not (trade_orders_buy or trade_orders_sell):
        if _verbose:
            print(f"No trade orders found for {symbol} in the last {maxage_trade_s} seconds.")
        return
    buy_price, buy_time, _ = get_relevant_trade(trade_orders_buy, "BUY", symbol=symbol)
    sell_price, sell_time, _ = get_relevant_trade(trade_orders_sell, "SELL", symbol=symbol)

    position = get_position_stats(
        symbol, maxage_trade_s, api=inst.provider,
        buy_orders=trade_orders_buy, sell_orders=trade_orders_sell, now_ts=current_time_s,
    )
    active_avg_buy = (
        safe_pos_float(position.get("active_average_buy_price"), default=None)
        or safe_pos_float(position.get("last_cycle_buy_price"), default=None)
        or safe_pos_float(position.get("average_buy_price"), default=0.0)
        or 0.0
    )
    if tp_ref == "average" and active_avg_buy > 0:
        buy_price = active_avg_buy
        if _verbose:
            print(f"POSITION (reference=AVG {maxage_trade_s/86400:.0f}d) for {symbol} : {position}")
    elif _verbose:
        print(f"POSITION (reference=the last buy {buy_price}) for {symbol} : {position}")

    current_price = safe_pos_float(inst.price(), default=None)
    avail_qty = None if current_price is None else safe_nonneg_float(inst.free(), default=None)
    if current_price is None or avail_qty is None:
        if _verbose:
            if current_price is None:
                print(f"No current price for {symbol} (market closed / unavailable) \u2014 skip")
            else:
                print(f"Current price for {symbol}: {current_price}")
                print(f"No available balance snapshot for {symbol} \u2014 skip")
        return
    if _verbose:
        print(f"Current price for {symbol}: {current_price}")
    isolation = inst.isolation
    owned_qty = safe_nonneg_float(position.get("net_qty"), default=0.0) or 0.0
    sellable_qty = min(avail_qty, owned_qty) if isolation == "own_ledger" else avail_qty

    exit_mgr: Optional[PositionExitManager] = None
    vol_1h: Optional[float] = None
    current_trend_up: Optional[bool] = None

    if trade_orders_buy and trade_orders_sell and buy_time > sell_time:
        if symbol in _REENTRY_STATE or symbol in _LAST_EXIT_KIND or symbol in _REENTRY_DONE_SELL_TIME:
            for st_map in (_REENTRY_STATE, _LAST_EXIT_KIND, _REENTRY_DONE_SELL_TIME):
                st_map.pop(symbol, None)
            _save_mt_state()

    if symbol in _PENDING_STOP_EXIT and _is_untradable_dust(inst, symbol, sellable_qty, current_price, min_qty):
        _resolve_exit(symbol, inst, dust_resolved=True)

    position_closed_by_sell = (
        bool(trade_orders_sell)
        and sell_time > buy_time
        and symbol not in _PENDING_STOP_EXIT
        and _is_untradable_dust(inst, symbol, sellable_qty, current_price, min_qty)
    )
    if position_closed_by_sell and (
        symbol in _SL_BOUNCE_STATE or symbol in _SL_EPISODE_STATE or symbol in _TP_RIDE_STATE
    ):
        for st_map in (_SL_BOUNCE_STATE, _SL_EPISODE_STATE, _TP_RIDE_STATE):
            st_map.pop(symbol, None)
        _save_mt_state()

    if trade_orders_buy and not position_closed_by_sell:
        buy_price_f = safe_pos_float(buy_price, 0.0)
        if buy_price_f <= 0.0:
            if _verbose:
                print("No buy_price !!!!!")
            return
        buy_price = buy_price_f
        snapshot = PositionSnapshot(
            symbol=symbol, current_price=current_price, avg_buy_price=buy_price,
            net_qty=owned_qty, sellable_qty=sellable_qty, current_time_s=current_time_s,
            trend_up=False, vol_1h=0.0, vol_source="default", provider=_prov_label,
        )
        if _verbose:
            print(f"(increase: {snapshot.gain_pct}%, decrease: {snapshot.loss_pct}%)")
        if symbol in _PENDING_STOP_EXIT and _is_pending_exit_active(
            symbol, inst, sellable_qty, min_qty, current_time_s, current_price=current_price
        ):
            return

        state_dirty = False
        for st_map in (_TP_RIDE_STATE, _SL_BOUNCE_STATE, _SL_EPISODE_STATE):
            if symbol in st_map and not _state_matches_buy_price(st_map.get(symbol), buy_price):
                st_map.pop(symbol, None)
                state_dirty = True
        if state_dirty:
            _save_mt_state()

        sl_price_territory = snapshot.in_sl_territory(lost_threshold, MT_ARE_CLOSE_TOLERANCE_PCT)
        if not sl_price_territory and symbol in _SL_EPISODE_STATE:
            exit_mgr = get_exit_manager()
            exit_mgr.reset_sl_episode(symbol)
            _save_mt_state()
        if not sl_price_territory and symbol in _SL_BOUNCE_STATE:
            print(f"[{symbol}] Price recovered above stop-loss threshold ({snapshot.loss_pct:.2f}% < {lost_threshold*100:.2f}%) \u2014 clearing bounce watch")
            _SL_BOUNCE_STATE.pop(symbol, None)
            _save_mt_state()

        in_sl_territory = sl_price_territory or symbol in _SL_BOUNCE_STATE
        in_tp_territory = (symbol in _TP_RIDE_STATE) or (
            (not in_sl_territory) and snapshot.in_tp_territory(gain_threshold, MT_ARE_CLOSE_TOLERANCE_PCT)
        )

        if in_tp_territory or in_sl_territory:
            if exit_mgr is None:
                exit_mgr = get_exit_manager()
            vol_1h = get_symbol_volatility_1h(symbol) or 0.0
            current_trend_up = bool(is_trend_up(symbol, now=current_time_s))
            snapshot.trend_up = current_trend_up
            snapshot.vol_1h = vol_1h
            snapshot.vol_source = "1h_cache" if vol_1h > 0 else "default"

        if in_tp_territory:
            raw_pending_tp = _PENDING_STOP_EXIT.get(symbol)
            if isinstance(raw_pending_tp, dict) and clean_upper_scalar(raw_pending_tp.get("kind")) not in (None, "TP"):
                _PENDING_STOP_EXIT.pop(symbol, None)
                _save_mt_state()
                pending_tp = None
            else:
                pending_tp = raw_pending_tp
            prev_tp_state = dict(_TP_RIDE_STATE.get(symbol, {}))
            tp_decision = exit_mgr.evaluate_take_profit(snapshot, custom_threshold=gain_threshold)
            if tp_decision.reason != "not_in_tp_territory":
                if tp_decision.action == ExitAction.HOLD:
                    _PENDING_STOP_EXIT.pop(symbol, None)
                    _log_tp_hold_state(symbol, snapshot, tp_decision, gain_threshold)
                    _save_mt_state()
                    return
                _execute_take_profit(inst, snapshot, tp_decision, sbs, min_qty, prev_tp_state, gain_threshold, pending_tp)
                return
            _handle_position_recovery(inst, snapshot, lost_threshold)
        elif in_sl_territory:
            raw_pending_stop = _PENDING_STOP_EXIT.get(symbol)
            if isinstance(raw_pending_stop, dict) and clean_upper_scalar(raw_pending_stop.get("kind")) not in (None, "STOP"):
                _PENDING_STOP_EXIT.pop(symbol, None)
                _save_mt_state()
                pending_stop = None
            else:
                pending_stop = raw_pending_stop
            _TP_RIDE_STATE.pop(symbol, None)
            prev_sl_state = dict(_SL_BOUNCE_STATE.get(symbol, {}))
            sl_decision = exit_mgr.evaluate_stop_loss(snapshot, custom_threshold=lost_threshold)
            if sl_decision.action == ExitAction.HOLD:
                _PENDING_STOP_EXIT.pop(symbol, None)
                _log_sl_hold_state(symbol, snapshot, sl_decision, lost_threshold)
                _save_mt_state()
                return
            _execute_stop_loss(inst, snapshot, sl_decision, sbs, min_qty, lost_threshold, prev_sl_state, pending_stop)
            return
        else:
            _handle_position_recovery(inst, snapshot, lost_threshold)

    if trade_orders_sell and (not trade_orders_buy or sell_time >= buy_time):
        sell_price_f = safe_pos_float(sell_price, 0.0)
        if sell_price_f <= 0.0:
            _verbose and print("No sell_price !!!!!")
            return
        sell_price = sell_price_f
        sell_time_f = normalize_epoch_sec(sell_time, default=None)
        if sell_time_f is not None:
            sell_time = sell_time_f
        if (
            sell_time
            and symbol not in _LAST_EXIT_KIND
            and symbol not in _REENTRY_STATE
            and _REENTRY_DONE_SELL_TIME.get(symbol) == safe_float(sell_time, 0.0)
        ):
            if _verbose:
                print(f"[{symbol}] Re-entry already submitted for sell at {sell_time} \u2014 skipping duplicate")
            return
        if exit_mgr is None:
            exit_mgr = get_exit_manager()
        if vol_1h is None:
            vol_1h = get_symbol_volatility_1h(symbol) or 0.0
        if current_trend_up is None:
            current_trend_up = bool(is_trend_up(symbol, now=current_time_s))

        prev_reentry_state = _update_mt_reentry_state(
            symbol, sell_price, current_price, current_time_s, sell_time, _REENTRY_STATE, _LAST_EXIT_KIND
        )
        last_exit_kind = _infer_mt_exit_kind(
            symbol, trade_orders_sell, position_closed_by_sell,
            buy_price, sell_price, buy_time, sell_time, position, tp_ref, lost_threshold,
            _LAST_EXIT_KIND,
        )

        reentry_snap = ReentrySnapshot(
            symbol=symbol, current_price=current_price, last_sell_price=sell_price,
            last_exit_kind=last_exit_kind, post_sell_peak=prev_reentry_state["peak"],
            post_sell_trough=prev_reentry_state["trough"], current_time_s=current_time_s,
            last_sell_time_s=sell_time, trend_up=current_trend_up, trend_down=not current_trend_up,
            vol_1h=vol_1h, vol_source="1h_cache" if vol_1h > 0 else "default",
        )
        if _verbose:
            print(f"(price_decrease_versus_sell: {reentry_snap.sale_drop_pct}%)")

        if not current_trend_up:
            if _verbose:
                print("No action taken, because trend is down!")
            return _restore_reentry_state(symbol, prev_reentry_state)

        reentry_dec = exit_mgr.evaluate_reentry(reentry_snap, custom_drop_pct=gain_threshold)
        if not reentry_dec.should_enter:
            _save_mt_state()
            print(f"[{symbol}] Re-entry deferred: {reentry_dec.reason}")
            return

        qty = 1
        _effective_held_qty = max(avail_qty, owned_qty) if isolation == "own_ledger" else avail_qty
        _pos_value = _effective_held_qty * current_price
        _initial_buy_qty = _resolve_mt_buy_qty(current_price, buy_budget, buy_qty_cfg, qty)
        _initial_projected_value = _pos_value + (_initial_buy_qty * current_price)
        if max_budget and _initial_projected_value > max_budget:
            _restore_reentry_state(symbol, prev_reentry_state)
            print(f"[{symbol}] budget cap exceeded post-trade ({_initial_projected_value:.0f} > {max_budget} USD) \u2014 not buying")
            return

        _reentry_applied_scale = 1.0
        if last_exit_kind == "STOP":
            if not _can_pass_buy_quantity_policy(
                inst, symbol, current_price, _initial_buy_qty, min_qty=min_qty, sell_price=sell_price
            ):
                return _restore_reentry_state(symbol, prev_reentry_state)
            print(f"[{symbol}] Post-STOP recovery bounce confirmed: {reentry_dec.reason}")
            allowed, buy_budget, buy_qty_cfg, qty = _apply_post_stop_ai_guard(
                symbol, current_price, sell_price, sell_time, reentry_snap,
                buy_budget, buy_qty_cfg, qty, inst=inst,
            )
            _reentry_applied_scale = clean_scale(_POST_STOP_AI_APPLIED_SCALE.pop(symbol, 1.0), 1.0)
            if not allowed:
                return _restore_reentry_state(symbol, prev_reentry_state)
        else:
            print(f"Price decreased with {reentry_snap.sale_drop_ratio * 100}% by more than {gain_threshold * 100}% versus sell price: Placing buy order")

        _buy_qty = _resolve_mt_buy_qty(current_price, buy_budget, buy_qty_cfg, qty)
        _projected_value = _pos_value + (_buy_qty * current_price)
        if max_budget and _projected_value > max_budget:
            _restore_reentry_state(symbol, prev_reentry_state, save=False)
            print(f"[{symbol}] budget cap exceeded post-trade ({_projected_value:.0f} > {max_budget} USD) \u2014 not buying")
        else:
            _execute_reentry_buy(
                inst, symbol, current_price, _buy_qty, min_qty, sbs,
                last_exit_kind, prev_reentry_state,
                applied_scale=_reentry_applied_scale,
                sell_price=sell_price,
            )

    _save_mt_state()


def _run_monitortrades_cycle(
    maxage_trade_s: float,
    guard_window_days: float,
    *,
    notify_only: Optional[bool] = None,
    symbols_list=None,
) -> Tuple[Dict[str, Any], list[str]]:
    """Run one isolated monitortrades loop cycle and return ``(heartbeat_status, symbols)``."""
    eff_notify_only = MT_NOTIFY_ONLY if notify_only is None else bool(notify_only)
    precheck_errors: list[str] = []
    notify_errors: list[str] = []
    monitor_errors: list[str] = []
    flush_error: Optional[str] = None
    watched_syms = list(symbols_list if symbols_list is not None else sym.symbols)

    days = secondsToDays(maxage_trade_s)
    for header, fetch_fn in (
        ("ORDER COUNT", lambda side, symbol, age: mkt.get_orders(symbol, side, age)),
        ("TRADE COUNT", apitrades.get_trade_orders),
    ):
        print(header)
        for symbol in watched_syms:
            try:
                print(f"For {symbol}")
                for side in ("BUY", "SELL"):
                    found = fetch_fn(side, symbol, maxage_trade_s)
                    print(f"get_trade_orders:           Found {len(found)} close '{side}' orders in the last {days} days.")
                orders = fetch_fn(None, symbol, maxage_trade_s)
                print(f"get_trade_orders:           Total found {len(orders)} orders in the last {days} days.")
            except Exception as _e:
                precheck_errors.append(f"{header}:{symbol}")
                print(f"[MONITORTRADES] Error in loop pre-checks ({header} {symbol}): {_e}")

    try:
        check_and_notify_executed_trades(
            maxage_trade_s,
            symbols_list=watched_syms,
            failed_symbols_out=notify_errors,
        )
    except Exception as _e:
        notify_errors.append(f"all:{_e}")
        print(f"[MONITORTRADES] Error in check_and_notify_executed_trades: {_e}")

    hb_symbols = list(watched_syms)
    instrument_count = 0
    if not eff_notify_only:
        instruments = load_for("mt")
        if not instruments:
            raise RuntimeError("No enabled monitortrades instruments are configured")
        instrument_count = len(instruments)
        hb_symbols = [_inst.symbol for _inst in instruments.values()]
        for _inst in instruments.values():
            print(f"-----{_inst.name} ({_inst.symbol}@{_inst.provider_label})------")
            try:
                monitor_price_and_trade(_inst, sbs=guard_window_days * 24 * 3600 + 60)
            except Exception as _e:
                monitor_errors.append(_inst.symbol)
                print(f"[{_inst.name}] monitoring error: {_e}")
            print("--------------")

        try:
            _smart_sl_guard.flush_smart_stop_loss_alerts()
        except Exception as _e:
            flush_error = str(_e)[:200]
            print(f"flush_smart_stop_loss_alerts error: {_e}")

    all_monitored_failed = instrument_count > 0 and len(monitor_errors) >= instrument_count
    all_notify_failed = eff_notify_only and bool(watched_syms) and len(notify_errors) >= len(watched_syms)
    if all_monitored_failed or all_notify_failed:
        cycle_status = "error"
    elif precheck_errors or notify_errors or monitor_errors or flush_error:
        cycle_status = "degraded"
    else:
        cycle_status = "ok"

    hb_status: Dict[str, Any] = {"status": cycle_status}
    if monitor_errors:
        hb_status["failed_symbols"] = sorted(set(monitor_errors))
    if notify_errors:
        hb_status["notify_errors"] = notify_errors[:10]
    if precheck_errors:
        hb_status["precheck_errors"] = precheck_errors[:10]
    if flush_error:
        hb_status["flush_error"] = flush_error
    return hb_status, hb_symbols


def main():
    instruments = load_for("mt")
    if not instruments:
        raise RuntimeError("No enabled monitortrades instruments are configured")

    maxage_trade_s = 4 * 24 * 3600

    for _inst in instruments.values():
        if MarketDataProvider.uses_shared_registry_symbols(_inst.provider_label):
            _sym = _inst.symbol
            close_sell_orders = _inst.orders("SELL", maxage_trade_s)
            print(f"get_trade_orders ({_sym}): Found {len(close_sell_orders)} close 'SELL' orders in the last {secondsToDays(maxage_trade_s)} days.")
            close_buy_orders = _inst.orders("BUY", maxage_trade_s)
            print(f"get_trade_orders ({_sym}): Found {len(close_buy_orders)} close 'BUY' orders in the last {secondsToDays(maxage_trade_s)} days.")
            print(f"close_buy_orders ({_sym}) {close_buy_orders}")
            print(f"close_sell_orders ({_sym}) {close_sell_orders}")

    check_and_notify_executed_trades(maxage_trade_s)

    d = MT_GUARD_WINDOW_DAYS
    touch_module_heartbeat(
        "monitortrades", force=True,
        status={"status": "ok"},
        symbols=[_inst.symbol for _inst in instruments.values()],
        intervals={"loop_sleep": MT_MAIN_LOOP_SLEEP_SEC},
    )
    while True:
        hb_status, hb_symbols = _run_monitortrades_cycle(maxage_trade_s, d)
        touch_module_heartbeat("monitortrades", status=hb_status, symbols=hb_symbols)
        time.sleep(MT_MAIN_LOOP_SLEEP_SEC)


if __name__ == "__main__":
    main()
