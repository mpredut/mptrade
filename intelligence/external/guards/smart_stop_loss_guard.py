"""Smart Liquidity-Aware Stop Loss Controller (Pillar 2 - Microstructure Flow).

Protects tight stop-loss orders (e.g. monitortrades.py <= 6.0%) from being wicked out
at local bottoms by predatory stop-hunting and whale liquidity sweeps.

Key Mechanics:
1. Wide Stops (> 6.0%, e.g. 20-30% structural trailing stops):
   - 100% EXEMPT. Executes immediately with zero deferral (not short-term wick hunts).
2. Hard Disaster Floor:
   - Absolute circuit breaker: lost_threshold + disaster_buffer_pct (e.g. 2.925% + 0.85% = 3.775%).
   - If breached, terminates any grace and executes IMMEDIATELY. Non-negotiable capital safety.
3. Crash / Cascade Detection:
   - If Taker B/S < 0.70 AND divergence_regime == 'aggressive_shorting', executes IMMEDIATELY.
4. Whale Absorption & Suspected Stop-Hunt Wick Detection:
   - If Whales >= 60% Long AND (Taker B/S >= 0.85 OR Orderbook Bid Imbalance >= 0.70):
     Grants a bounded Grace Period (default 120s).
   - If price recovers within 120s -> Position saved, wick avoided!
   - If 120s expires without recovery -> Executes stop loss without further delay.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from botcore import (
    _parse_bool_flag,
    check_cooldown_gate,
    clean_scale,
    is_replay_or_backtest_env,
    is_simulated_provider_name,
    load_dotenv,
    normalize_epoch_sec,
    obj_attr,
    required_float_env,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import (
    SMART_STOP_LOSS_STATE_FILENAME,
    VENUE_CAPABILITIES,
    cache_path,
    normalize_venue_name,
    resolve_cachedb_filepath,
    venue_capabilities,
)
from guard_hierarchy import _load_margins
import intelligence.external.collectors.base_collector as _base_collector
from intelligence.internal.guards.guard_decision import (
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
    clean_guard_symbol_key,
    fetch_guard_snapshot,
    normalize_guard_mode,
    resolve_hierarchical_guard_mode,
)
import notify_engine.ntfyapi as _ntfyapi
from state_stores.smart_stop_loss_state import SmartStopLossStateStore

load_dotenv()

logger = logging.getLogger("intelligence.external.smart_stop_loss")

_DEFAULT_SMART_SL_STATE_FILE = SmartStopLossStateStore.default_path()
_SMART_SL_STATE_FILE = _DEFAULT_SMART_SL_STATE_FILE


def _effective_smart_sl_state_file() -> str:
    return _SMART_SL_STATE_FILE if _SMART_SL_STATE_FILE != _DEFAULT_SMART_SL_STATE_FILE else SmartStopLossStateStore.default_path()


def _prov_tag(provider: Any, fallback: Any = None) -> Tuple[str, str]:
    p_str = str(provider or fallback or "").strip().upper()
    return p_str, (f" ({p_str})" if p_str else "")


def _grace_tracker_key(sym_key: str, provider: Any = None) -> str:
    """Scope grace state by venue for secondary venues while preserving legacy unscoped keys."""
    prov_norm = normalize_venue_name(provider, default="") or ""
    if (
        not prov_norm
        or prov_norm not in VENUE_CAPABILITIES
        or _is_simulated_provider(prov_norm)
        or venue_capabilities(prov_norm).legacy_unscoped_health_keys
    ):
        return sym_key
    return f"{prov_norm}:{sym_key}"


def _normalize_grace_key(raw_key: Any) -> str:
    """Normalize a tracker/disk key, preserving ``<venue>:<SYMBOL>`` scoping."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        return ""
    if ":" in raw_key:
        prov_part, sym_part = raw_key.split(":", 1)
        sym_norm = clean_guard_symbol_key(sym_part)
        if not sym_norm:
            return ""
        return _grace_tracker_key(sym_norm, prov_part)
    return clean_guard_symbol_key(raw_key)


# In-memory grace tracker: symbol -> {start_ts, initial_loss, lost_threshold, provider, current_price, buy_price}
_GRACE_TRACKER: Dict[str, Dict[str, Any]] = {}
_LAST_RECOVERY_ALERT_TS: Dict[str, float] = {}
_LAST_DEFER_ALERT_TS: Dict[str, float] = {}
_LAST_TIMEOUT_ALERT_TS: Dict[str, float] = {}
_RECOVERY_COOLDOWN_SEC: float = required_float_env("SMART_SL_COOLDOWN_SEC")
_PENDING_RECOVERIES: list[Dict[str, Any]] = []


def _format_price(p: Optional[float]) -> str:
    pf = safe_pos_float(p, default=None)
    if pf is None:
        return ""
    return f"${pf:,.2f}" if pf >= 100.0 else (f"${pf:,.4f}" if pf >= 1.0 else f"${pf:.6g}")


def _format_price_part(current_price: Any, buy_price: Any) -> str:
    c_str, b_str = _format_price(current_price), _format_price(buy_price)
    if c_str and b_str:
        return f" | {c_str} (Last Buy Price: {b_str})"
    return f" @ {c_str}" if c_str else ""


def _is_buy_price_changed(saved_buy_raw: Any, curr_buy_raw: Any) -> bool:
    saved_buy, curr_buy = safe_float(saved_buy_raw, 0.0), safe_float(curr_buy_raw, 0.0)
    return saved_buy > 0.0 and curr_buy > 0.0 and abs(curr_buy - saved_buy) > max(1e-9, abs(saved_buy) * 1e-6)


_GRACE_FILE_MEMO: Dict[str, Tuple[tuple, Dict[str, Any]]] = {}
_LOADED_STATE_FILE_KEY: Optional[Tuple[Any, ...]] = None


def _sanitize_grace_entries(data: Dict[str, Any], now_curr: float) -> Dict[str, Dict[str, Any]]:
    min_valid_ts = 1_000_000_000.0 if now_curr > 1_000_000_000.0 else 0.0
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in data.items():
        if not isinstance(v, dict):
            continue
        sts_sec = normalize_epoch_sec(v.get("start_ts"), default=None)
        if sts_sec is None:
            continue
        if min_valid_ts > 0.0:
            if sts_sec <= min_valid_ts:
                continue
        elif sts_sec < 0.0:
            continue
        if not (-5.0 <= (now_curr - sts_sec) < 3600.0):
            continue
        norm_k = _normalize_grace_key(k)
        if norm_k and ":" not in norm_k and v.get("provider"):
            norm_k = _grace_tracker_key(norm_k, v.get("provider"))
        if norm_k:
            out[norm_k] = dict(v, start_ts=sts_sec)
    return out


def _replace_live_grace_entries(entries: Dict[str, Dict[str, Any]]) -> None:
    sim_entries = {
        k: v
        for k, v in _GRACE_TRACKER.items()
        if isinstance(v, dict) and _is_simulated_provider(v.get("provider"))
    }
    _GRACE_TRACKER.clear()
    _GRACE_TRACKER.update(sim_entries)
    _GRACE_TRACKER.update(entries)


def _load_grace_state(*, is_sim: bool = False, now_ts: Optional[float] = None) -> Dict[str, Dict[str, Any]]:
    global _LOADED_STATE_FILE_KEY
    if is_sim:
        return _GRACE_TRACKER
    state_file = _effective_smart_sl_state_file()
    data = SmartStopLossStateStore.read_cached(state_file, _GRACE_FILE_MEMO)
    if not isinstance(data, dict):
        return _GRACE_TRACKER
    resolved_state_file = SmartStopLossStateStore.resolve_file_path(state_file)
    memo_entry = _GRACE_FILE_MEMO.get(resolved_state_file)
    file_sig = memo_entry[0] if memo_entry else None
    if (
        isinstance(_LOADED_STATE_FILE_KEY, tuple)
        and len(_LOADED_STATE_FILE_KEY) == 4
        and _LOADED_STATE_FILE_KEY[:3] == (state_file, file_sig, id(data))
        and _LOADED_STATE_FILE_KEY[3] is data
    ):
        return _GRACE_TRACKER
    # Sanitize: purge any ancient, unphysical, or expired entries (> 3600s old or start_ts < 1e9)
    now_curr = resolve_now_ts(now_ts, allow_zero=True)
    _replace_live_grace_entries(_sanitize_grace_entries(data, now_curr))
    _LOADED_STATE_FILE_KEY = (state_file, file_sig, id(data), data)
    return _GRACE_TRACKER


def _save_grace_state(
    *,
    upsert: Optional[Dict[str, Dict[str, Any]]] = None,
    remove: Tuple[str, ...] = (),
    now_ts: Optional[float] = None,
) -> None:
    global _LOADED_STATE_FILE_KEY
    state_file = _effective_smart_sl_state_file()
    resolved_state_file = SmartStopLossStateStore.resolve_file_path(state_file)
    try:
        with SmartStopLossStateStore.generation_lock(resolved_state_file):
            if upsert is not None or remove:
                disk_raw = SmartStopLossStateStore.read_for_update(resolved_state_file)
                now_curr = resolve_now_ts(now_ts, allow_zero=True)
                persisted = {
                    k: v
                    for k, v in _sanitize_grace_entries(
                        disk_raw if isinstance(disk_raw, dict) else {}, now_curr
                    ).items()
                    if not _is_simulated_provider(v.get("provider"))
                }
                for rm_key in remove:
                    norm_rm = _normalize_grace_key(rm_key) or rm_key
                    persisted.pop(norm_rm, None)
                for up_key, up_val in (upsert or {}).items():
                    if isinstance(up_val, dict) and not _is_simulated_provider(up_val.get("provider")):
                        norm_up = _normalize_grace_key(up_key) or up_key
                        persisted[norm_up] = dict(up_val)
            else:
                persisted = {
                    k: v
                    for k, v in _GRACE_TRACKER.items()
                    if isinstance(v, dict) and not _is_simulated_provider(v.get("provider"))
                }
            SmartStopLossStateStore.save_state(resolved_state_file, persisted, indent=2)
            if upsert is not None or remove:
                _replace_live_grace_entries(persisted)
            _GRACE_FILE_MEMO.clear()
            cached = SmartStopLossStateStore.read_cached(state_file, _GRACE_FILE_MEMO)
            memo_entry = _GRACE_FILE_MEMO.get(resolved_state_file)
            _LOADED_STATE_FILE_KEY = (
                (state_file, memo_entry[0], id(cached), cached)
                if memo_entry is not None and isinstance(cached, dict)
                else ((state_file, None) if not persisted else None)
            )
    except Exception as e:
        logger.warning("Could not persist smart stop-loss state: %s", e)


def _clear_grace_entry(
    sym_key: str,
    *,
    is_sim: bool,
    now_ts: Optional[float] = None,
    provider: Optional[str] = None,
) -> None:
    tracker = _load_grace_state(is_sim=is_sim, now_ts=now_ts)
    prov_norm = str(provider or "").strip().lower()
    if prov_norm:
        keys_to_clear = [_grace_tracker_key(sym_key, prov_norm)]
    else:
        keys_to_clear = [k for k in list(tracker) if k == sym_key or k.endswith(f":{sym_key}")]
    removed_live: list[str] = []
    for k in keys_to_clear:
        if k in tracker:
            grace_info = tracker.pop(k, None)
            is_sim_eff = is_sim or _is_simulated_provider(grace_info.get("provider") if isinstance(grace_info, dict) else None)
            if not is_sim_eff:
                removed_live.append(k)
    if removed_live:
        _save_grace_state(remove=tuple(removed_live), now_ts=now_ts)


def _is_simulated_provider(provider: Optional[str]) -> bool:
    return is_simulated_provider_name(provider) or is_replay_or_backtest_env()


def _send_ntfy_alert(title: str, body: str, symbol: str) -> None:
    if any(m in f"{title}\n{body}".upper() for m in ("(REPLAY)", "(BACKTEST)", "(SIM)")):
        return
    if is_replay_or_backtest_env():
        return
    try:
        _ntfyapi.notify(title=title, body=body, source="smart_stop_loss", symbol=symbol)
    except Exception:
        pass


def _dispatch_recovery_alerts(events: list[Dict[str, Any]]) -> None:
    if not events:
        return
    if len(events) == 1:
        e = events[0]
        sym = e["symbol"]
        prov = e.get("provider", "")
        prov_tag = f" ({prov})" if prov else ""
        # Remove 'SAVED' from title as requested
        title = f"\U0001f389 [P2 \u00b7 SMART-SL] {sym}{prov_tag}"
        price_part = _format_price_part(e.get("current_price"), e.get("buy_price"))

        body_lines = [
            f"{sym}{prov_tag}{price_part}",
            f"Bounce in {e['elapsed']:.0f}s! Dip: {e['price_decrease_pct']:.2f}% <= {e['lost_threshold_pct']:.2f}% (was {e['init_loss_pct']:.2f}%).",
            "Position saved from wick hunt!",
        ]
        _send_ntfy_alert(title=title, body="\n".join(body_lines), symbol=sym)
    else:
        # Multiple positions recovered in the same cycle -> UNIFIED alert
        providers = {e.get("provider", "") for e in events if e.get("provider")}
        prov_tag = f" ({', '.join(sorted(providers))})" if providers else ""
        symbols = [e["symbol"] for e in events]
        if len(symbols) <= 3:
            syms_str = ", ".join(symbols)
            title = f"\U0001f389 [P2 \u00b7 SMART-SL] {syms_str}{prov_tag}"
        else:
            title = f"\U0001f389 [P2 \u00b7 SMART-SL] {len(events)} positions{prov_tag}"

        body_lines = []
        for e in events:
            sym = e["symbol"]
            p_tag = f" ({e['provider']})" if e.get("provider") else ""
            price_str = _format_price_part(e.get("current_price"), e.get("buy_price"))
            line = (
                f"\u2022 {sym}{p_tag}: bounce in {e['elapsed']:.0f}s | "
                f"dip {e['price_decrease_pct']:.2f}% <= {e['lost_threshold_pct']:.2f}% (was {e['init_loss_pct']:.2f}%){price_str}"
            )
            body_lines.append(line)
        body_lines.append(f"Positions saved from wick hunt ({len(events)})!")
        _send_ntfy_alert(title=title, body="\n".join(body_lines), symbol=",".join(symbols))


def flush_smart_stop_loss_alerts() -> int:
    """Dispatches any pending batched smart stop-loss recovery alerts."""
    if not _PENDING_RECOVERIES:
        return 0
    events = list(_PENDING_RECOVERIES)
    _PENDING_RECOVERIES.clear()
    _dispatch_recovery_alerts(events)
    return len(events)


class SmartStopLossGuard(OrderGuardEvaluatorBase):
    """Evaluates whether a triggered stop-loss is an artificial wick hunt absorbed by whales."""

    cls_name = "SmartStopLossGuard"
    GUARD_ID = "external_smart_stop_loss"

    def __init__(
        self,
        mode: str = "enforce",
        max_threshold_pct: float = 6.0,
        grace_seconds: float = 120.0,
        disaster_buffer_pct: float = 0.85,
        min_whale_long_pct: float = 0.60,
        min_taker_ratio: float = 0.85,
    ) -> None:
        super().__init__()
        self.mode = normalize_guard_mode(mode, default="enforce")
        self.max_threshold_pct = safe_pos_float(max_threshold_pct, 6.0)
        self.grace_seconds = safe_nonneg_float(grace_seconds, 120.0)
        self.disaster_buffer_pct = safe_nonneg_float(disaster_buffer_pct, 0.85)
        self.min_whale_long_pct = clean_scale(min_whale_long_pct, default=0.60, allow_percent=True)
        self.min_taker_ratio = safe_pos_float(min_taker_ratio, 0.85)

    def evaluate(
        self,
        symbol: str,
        price_decrease: float,
        lost_threshold: float,
        *,
        now: Optional[float] = None,
        provider: Optional[str] = None,
        current_price: Optional[float] = None,
        buy_price: Optional[float] = None,
        disaster_buffer_pct: Optional[float] = None,
        whale_snapshot=None,
        orderbook_snapshot=None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Evaluate stop loss against microstructure flow.

        Returns:
            (should_execute: bool, reason: str, metadata: dict)
            - should_execute = True  -> Proceed with stop-loss placement.
            - should_execute = False -> Defer stop-loss for this tick (grace period active).
        """
        now_ts = resolve_now_ts(now, allow_zero=True)
        sym_key = clean_guard_symbol_key(symbol)
        is_sim = _is_simulated_provider(provider)
        price_decrease = safe_float(price_decrease, 0.0)
        lost_threshold = safe_float(lost_threshold, 0.0)
        meta: Dict[str, Any] = {
            "symbol": sym_key,
            "provider": provider,
            "price_decrease_pct": round(price_decrease * 100.0, 3),
            "lost_threshold_pct": round(lost_threshold * 100.0, 3),
            "now": now_ts,
            "is_simulated": is_sim,
        }
        if not sym_key:
            return True, "invalid_symbol", meta

        # 0. Global Mode Switch
        if self.mode in ("off", "0", "0.0", "disabled", "false", "no"):
            return True, "smart_sl_disabled", meta

        # 1. Wide Stops (> max_threshold_pct, e.g. 20-30% trailing stops) bypass immediately
        threshold_pct = lost_threshold * 100.0
        if threshold_pct > self.max_threshold_pct:
            return True, "wide_stop_exempt", meta

        # 2. Hard Disaster Floor: absolute safety circuit breaker
        eff_buf = safe_nonneg_float(disaster_buffer_pct, self.disaster_buffer_pct)
        disaster_floor = lost_threshold + (eff_buf / 100.0)
        meta["disaster_floor_pct"] = round(disaster_floor * 100.0, 3)
        if price_decrease >= disaster_floor:
            # Terminate grace immediately if active (never mutate state in shadow mode)
            if self.mode != "shadow":
                _clear_grace_entry(sym_key, is_sim=is_sim, now_ts=now_ts, provider=provider)
            reason = f"hard_disaster_floor_breached (loss {price_decrease*100:.2f}% >= {disaster_floor*100:.2f}%)"
            print(f"\U0001f6d1 [P2 \u00b7 SMART-SL] EMERGENCY EXIT {sym_key}: {reason}")
            return True, reason, meta

        # 3. Microstructure Telemetry Retrieval (0 ms cache lookup; skipped in replay unless explicitly injected)
        w_snap = (
            whale_snapshot
            if whale_snapshot is not None
            else (None if is_sim else fetch_guard_snapshot(_base_collector.get_whale_collector(), sym_key, now=now_ts, allow_network=False))
        )
        ob_snap = (
            orderbook_snapshot
            if orderbook_snapshot is not None
            else (None if is_sim else fetch_guard_snapshot(_base_collector.get_orderbook_collector(), sym_key, now=now_ts, allow_network=False))
        )

        raw_top_long = obj_attr(w_snap, "top_traders_long_pct", obj_attr(w_snap, "whale_long_pct", 0.50)) if w_snap else 0.50
        top_long_pct = clean_scale(raw_top_long, default=0.50, allow_percent=True)
        taker_ratio = safe_float(obj_attr(w_snap, "taker_buy_sell_ratio", 1.0), 1.0) if w_snap else 1.0
        raw_div_reg = obj_attr(w_snap, "divergence_regime", obj_attr(w_snap, "div_regime", None)) if w_snap else None
        divergence_regime = raw_div_reg.strip().lower() if isinstance(raw_div_reg, str) and raw_div_reg.strip() else "neutral"
        raw_imb = obj_attr(ob_snap, "imbalance_ratio", obj_attr(ob_snap, "ob_imbalance", 0.50)) if ob_snap else 0.50
        imbalance = clean_scale(raw_imb, default=0.50, allow_percent=True)
        raw_bid_wall = obj_attr(ob_snap, "largest_bid_wall_usd", obj_attr(ob_snap, "bid_wall_usd", 0.0)) if ob_snap else 0.0
        bid_wall = safe_float(raw_bid_wall, 0.0)

        meta.update({
            "top_long_pct": round(top_long_pct * 100.0, 1),
            "taker_ratio": round(taker_ratio, 2),
            "divergence_regime": divergence_regime,
            "imbalance": round(imbalance, 2),
            "bid_wall_usd": bid_wall,
        })

        # 4. Crash / Active Cascade Detection: dumping with heavy momentum
        if taker_ratio < 0.70 and divergence_regime == "aggressive_shorting":
            if self.mode != "shadow":
                _clear_grace_entry(sym_key, is_sim=is_sim, now_ts=now_ts, provider=provider)
            reason = f"active_crash_cascade (taker_ratio={taker_ratio:.2f}, regime={divergence_regime})"
            print(f"\U0001f6d1 [P2 \u00b7 SMART-SL] {sym_key}: {reason} -> executing stop-loss without delay")
            return True, reason, meta

        # 5. Whale Absorption & Suspected Stop-Hunt Wick Detection
        is_whale_supported = top_long_pct >= self.min_whale_long_pct or divergence_regime in ("short_squeeze_primed", "short_squeeze")
        has_absorption = taker_ratio >= self.min_taker_ratio or imbalance >= 0.70 or bid_wall >= 500_000.0

        if is_whale_supported and has_absorption:
            if self.mode == "shadow":
                reason = (
                    f"suspected_wick_hunt (whales {top_long_pct*100:.1f}% long, taker_ratio={taker_ratio:.2f}, "
                    f"loss={price_decrease*100:.2f}%) -> grace granted for {self.grace_seconds:.0f}s"
                )
                _, prov_tag = _prov_tag(provider)
                print(f"\U0001f6e1 [SMART_SL_SHADOW] DEFER {sym_key}{prov_tag}: {reason}")
                return True, f"shadow_defer: {reason}", meta

            grace_key = _grace_tracker_key(sym_key, provider)
            tracker = _load_grace_state(is_sim=is_sim, now_ts=now_ts)
            active_grace = tracker.get(grace_key) if isinstance(tracker.get(grace_key), dict) else None
            if active_grace is not None:
                existing_start = normalize_epoch_sec(
                    active_grace.get("start_ts"),
                    default=-1.0,
                    allow_zero=(now_ts < 1e8),
                )
                active_grace["start_ts"] = existing_start
                if (
                    existing_start < 0.0
                    or existing_start > now_ts + 5.0
                    or (now_ts - existing_start) > 3600.0
                    or (buy_price is not None and _is_buy_price_changed(active_grace.get("buy_price"), buy_price))
                ):
                    active_grace = None

            cp_clean, bp_clean = safe_float(current_price, 0.0), safe_float(buy_price, 0.0)
            prefix = "[SMART_SL_ENFORCE]"
            if active_grace is None:
                new_entry = {
                    "start_ts": now_ts,
                    "initial_loss_pct": round(price_decrease * 100.0, 3),
                    "lost_threshold_pct": round(lost_threshold * 100.0, 3),
                    "provider": str(provider or "").strip(),
                    "current_price": cp_clean if cp_clean > 0.0 else None,
                    "buy_price": bp_clean if bp_clean > 0.0 else None,
                }
                tracker[grace_key] = new_entry
                if not is_sim:
                    _save_grace_state(upsert={grace_key: new_entry}, now_ts=now_ts)
                reason = (
                    f"suspected_wick_hunt (whales {top_long_pct*100:.1f}% long, taker_ratio={taker_ratio:.2f}, "
                    f"loss={price_decrease*100:.2f}%) -> grace granted for {self.grace_seconds:.0f}s"
                )
                _, prov_tag = _prov_tag(provider)
                print(f"\U0001f6e1 {prefix} DEFER {sym_key}{prov_tag}: {reason}")

                if not is_sim and check_cooldown_gate(_LAST_DEFER_ALERT_TS, grace_key, now_ts, cooldown_sec=_RECOVERY_COOLDOWN_SEC):
                    body_lines = [
                        f"{sym_key}{prov_tag}{_format_price_part(current_price, buy_price)}",
                        f"Dip: {price_decrease*100:.2f}% (SL threshold: {threshold_pct:.2f}%).",
                        f"Whales: {top_long_pct*100:.1f}% Long, Taker B/S: {taker_ratio:.2f}.",
                        f"Suspected wick hunt: granting {self.grace_seconds:.0f}s grace window.",
                    ]
                    _send_ntfy_alert(title=f"\U0001f6e1 [P2 \u00b7 SMART-SL] DEFER {sym_key}{prov_tag}", body="\n".join(body_lines), symbol=sym_key)
                return False, reason, meta

            if cp_clean > 0.0:
                active_grace["current_price"] = cp_clean
            if bp_clean > 0.0 and active_grace.get("buy_price") is None:
                active_grace["buy_price"] = bp_clean
            raw_start_ts = normalize_epoch_sec(
                active_grace.get("start_ts"),
                default=None,
                allow_zero=(now_ts < 1e8),
            )
            if raw_start_ts is None or raw_start_ts > now_ts + 60.0:
                elapsed = self.grace_seconds
            else:
                elapsed = max(0.0, now_ts - raw_start_ts)
            meta["grace_elapsed_sec"] = round(elapsed, 1)
            _, prov_tag = _prov_tag(provider, active_grace.get("provider"))

            if elapsed < self.grace_seconds:
                reason = f"grace_active ({elapsed:.0f}s / {self.grace_seconds:.0f}s elapsed, loss={price_decrease*100:.2f}%)"
                print(f"\U0001f6e1 {prefix} DEFER {sym_key}{prov_tag}: {reason}")
                return False, reason, meta

            # Grace period expired without bounce -> Execute Stop-Loss
            _, saved_prov_tag = _prov_tag(active_grace.get("provider"), provider)
            c_p = current_price if current_price is not None else active_grace.get("current_price")
            b_p = buy_price if buy_price is not None else active_grace.get("buy_price")
            price_part = _format_price_part(c_p, b_p)

            tracker.pop(grace_key, None)
            if not is_sim:
                _save_grace_state(remove=(grace_key,), now_ts=now_ts)
            reason = f"grace_period_expired ({self.grace_seconds:.0f}s elapsed without bounce)"
            print(f"\U0001f6d1 [P2 \u00b7 SMART-SL] TIMEOUT {sym_key}{saved_prov_tag}: {reason} -> executing stop-loss")

            if not is_sim and check_cooldown_gate(_LAST_TIMEOUT_ALERT_TS, grace_key, now_ts, cooldown_sec=_RECOVERY_COOLDOWN_SEC):
                body_lines = [
                    f"{sym_key}{saved_prov_tag}{price_part}",
                    f"Grace period of {self.grace_seconds:.0f}s expired without price recovery.",
                    f"Dip: {price_decrease*100:.2f}% (SL: {threshold_pct:.2f}%).",
                    "Executing stop-loss now.",
                ]
                _send_ntfy_alert(title=f"\U0001f6d1 [P2 \u00b7 SMART-SL] TIMEOUT {sym_key}{saved_prov_tag}", body="\n".join(body_lines), symbol=sym_key)
            return True, reason, meta

        # Microstructure not supportive of wick bounce
        if self.mode != "shadow":
            _clear_grace_entry(sym_key, is_sim=is_sim, now_ts=now_ts, provider=provider)
        return True, "microstructure_not_supportive", meta

    def on_recovered(
        self,
        symbol: str,
        price_decrease: float,
        lost_threshold: float,
        *,
        now: Optional[float] = None,
        provider: Optional[str] = None,
        current_price: Optional[float] = None,
        buy_price: Optional[float] = None,
        batch: bool = True,
    ) -> bool:
        """Called when price decrease drops back below or equal to threshold."""
        if not _GRACE_TRACKER and _is_simulated_provider(provider):
            return False
        sym_key = clean_guard_symbol_key(symbol)
        if not sym_key:
            return False
        now_ts = resolve_now_ts(now, allow_zero=True)
        is_sim_call = _is_simulated_provider(provider)
        tracker = _load_grace_state(is_sim=is_sim_call, now_ts=now_ts)
        grace_key = _grace_tracker_key(sym_key, provider)
        if grace_key not in tracker and not str(provider or "").strip():
            matched_keys = [k for k in tracker if k.endswith(f":{sym_key}")]
            if len(matched_keys) == 1:
                grace_key = matched_keys[0]
        grace_info = tracker.pop(grace_key, None)
        if not isinstance(grace_info, dict):
            return False
        is_sim = is_sim_call or _is_simulated_provider(grace_info.get("provider"))
        if not is_sim:
            _save_grace_state(remove=(grace_key,), now_ts=now_ts)
        if _is_buy_price_changed(grace_info.get("buy_price"), buy_price):
            return False
        price_decrease, lost_threshold = safe_float(price_decrease, 0.0), safe_float(lost_threshold, 0.0)
        start_ts = normalize_epoch_sec(grace_info.get("start_ts"), default=-1.0, allow_zero=(now_ts < 1e8))
        if start_ts < 0.0 or start_ts > now_ts + 5.0 or (elapsed := max(0.0, now_ts - start_ts)) > 3600.0:
            return False

        init_loss = safe_float(grace_info.get("initial_loss_pct"), lost_threshold * 100.0)
        prov_str, prov_tag = _prov_tag(provider, grace_info.get("provider"))
        c_p = current_price if current_price is not None else grace_info.get("current_price")
        b_p = buy_price if buy_price is not None else grace_info.get("buy_price")

        print(
            f"\U0001f389 [P2 \u00b7 SMART-SL] RECOVERED! {sym_key}{prov_tag} bounced back above threshold in {elapsed:.0f}s! "
            f"Dip dropped to {price_decrease*100:.2f}% <= {lost_threshold*100:.2f}% (was {init_loss:.2f}%). "
            f"Position successfully saved from wick hunt!"
        )
        if is_sim:
            return True
        if not check_cooldown_gate(_LAST_RECOVERY_ALERT_TS, grace_key, now_ts, cooldown_sec=_RECOVERY_COOLDOWN_SEC):
            logger.info("Smart SL recovery alert for %s in %.0fs cooldown; skipping push.", sym_key, _RECOVERY_COOLDOWN_SEC)
            return True

        rec_event = {
            "symbol": sym_key,
            "provider": prov_str,
            "elapsed": elapsed,
            "price_decrease_pct": round(price_decrease * 100.0, 2),
            "lost_threshold_pct": round(lost_threshold * 100.0, 2),
            "init_loss_pct": round(init_loss, 2),
            "current_price": c_p,
            "buy_price": b_p,
            "ts": now_ts,
        }
        if _parse_bool_flag(batch, True):
            _PENDING_RECOVERIES.append(rec_event)
        else:
            _dispatch_recovery_alerts([rec_event])
        return True


def evaluate_smart_stop_loss(
    symbol: str,
    price_decrease: float,
    lost_threshold: float,
    *,
    now: Optional[float] = None,
    provider: Optional[str] = None,
    current_price: Optional[float] = None,
    buy_price: Optional[float] = None,
    disaster_buffer_pct: Optional[float] = None,
    whale_snapshot=None,
    orderbook_snapshot=None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Convenience functional interface for monitortrades.py."""
    m = _load_margins()
    if not isinstance(m, dict):
        m = {}

    mode = resolve_hierarchical_guard_mode(m, "smart_sl_mode", "external_guard_mode", default="enforce")
    max_thresh = safe_pos_float(m.get("smart_sl_max_threshold_pct"), 6.0)
    grace_sec = safe_nonneg_float(m.get("smart_sl_grace_seconds"), 120.0)
    default_disaster_buf = safe_nonneg_float(m.get("smart_sl_disaster_buffer_pct"), 0.85)
    min_whale = m.get("smart_sl_min_whale_long_pct", 0.60)
    min_taker = safe_pos_float(m.get("smart_sl_min_taker_ratio"), 0.85)

    effective_disaster_buf = (
        default_disaster_buf
        if disaster_buffer_pct is None
        else safe_nonneg_float(disaster_buffer_pct, default_disaster_buf)
    )

    guard = SmartStopLossGuard(
        mode=mode,
        max_threshold_pct=max_thresh,
        grace_seconds=grace_sec,
        disaster_buffer_pct=effective_disaster_buf,
        min_whale_long_pct=min_whale,
        min_taker_ratio=min_taker,
    )
    return guard.evaluate(
        symbol=symbol,
        price_decrease=price_decrease,
        lost_threshold=lost_threshold,
        now=now,
        provider=provider,
        current_price=current_price,
        buy_price=buy_price,
        disaster_buffer_pct=effective_disaster_buf,
        whale_snapshot=whale_snapshot,
        orderbook_snapshot=orderbook_snapshot,
    )


_DEFAULT_RECOVERY_GUARD = SmartStopLossGuard()


def clear_smart_stop_loss(symbol: str, *, provider: Optional[str] = None) -> None:
    """Clear any active grace state for symbol across in-memory tracker and persistent state."""
    sym_key = clean_guard_symbol_key(symbol)
    if sym_key:
        _clear_grace_entry(sym_key, is_sim=_is_simulated_provider(provider), provider=provider)


OrderGuardEvaluatorFactory.register(SmartStopLossGuard.GUARD_ID, SmartStopLossGuard)
