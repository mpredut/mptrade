"""Autonomous AI Trading Intent Gateway.

Linear choke point and bridge between decoupled AI intent producers and the
unified MPTrade execution pipeline (Instrument.place & order_guard).

Operational Architecture:
1. Decoupled Ingestion:
   Reads high-conviction trade intents emitted into `cachedb/autonomous_trade_intents.json`.
2. Minimal Operational Mechanics (100% Strategic & Risk Judgment Delegated to Gemini):
   - Confidence threshold verification (`autonomous_trading_min_confidence`, e.g. >= 0.85).
   - Symmetric USD notional bounds (`[autonomous_trading_min_notional_usd, autonomous_trading_max_notional_usd]`, up to $2,000 USD) clamped to available spot wallet balance.
   - Symmetric bypass of ALL deterministic/strategy/daily-cap/LLM guards (`AUTONOMOUS_BYPASS_GUARDS` includes `"all"`, `"daily_limit"`, `"profit_guard"`, `"trend"`, `"qlimit"`, `"intelligence"`, `"llm"`) across both `BUY` and `SELL`.
   - Inside the two-lane scope (crypto pairs) a `BUY` is still sized by the bots' on-chain inflow brake
     (`AI_BUY_SIZE_GUARDS` = `GI_ONCHAIN`), on both lanes.
3. Modes of Operation:
   - "shadow": Simulates order, validates operational preflight, logs simulated action, dispatches phone alerts via ntfy.
   - "enforce": Preflights operational safety, clamps to live spot wallet balance, and submits market order via canonical `Instrument.place()`.
4. Durable Intent Tracking:
   Updates intent lifecycle state: PENDING -> OBSERVED_SHADOW | EXECUTED | BLOCKED_BY_GUARD | REJECTED_*.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import sys
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

logger = logging.getLogger("orchestratorTrade.autonomous_intent_gateway")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from botcore import (
    _parse_bool_flag,
    add_store_true_cli_args,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    disable_auto_start_websockets_default,
    extract_order_id,
    extract_order_price,
    extract_order_qty,
    extract_order_side,
    extract_timestamp_s,
    first_pos_float,
    format_notify_price,
    is_us_rth_open,
    load_key_value_conf,
    normalize_side,
    opposite_side,
    require_pos_float,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    split_csv,
    us_rth_open_age_min,
)
from cachetrend import CacheShortTrendManager
from cachepaths import (
    AUTO_ORDER_INTENTS_STATE_FILENAME,
    CACHE_CURRENT_PRICE_FILENAME,
    CACHE_LONG_HORIZON_FILENAME,
    cache_ohlc_24h_filename,
    cache_symbol_variants,
    clean_symbol_key,
    compatible_quote_suffixes,
    cycle_state_filename,
    filter_candidates_by_asset_class,
    is_equity_venue_or_suffix,
    normalize_venue_name,
    resolve_cachedb_filepath,
    resolve_venue_runtime_dir,
    venue_capabilities,
)
from instrument import (
    load_tradable_instruments,
    resolve_instrument_live_price,
    resolve_tradable_instrument,
)
from instrument_registry import (
    discover_tradable_specs,
    resolve_instrument_spec,
    resolve_kraken_tokenized_pair,
    resolve_symbol_identity,
    with_adopted_symbols,
)
from intelligence.sentiment.collectors.guard_probe_collector import (
    probe_deterministic_guards,
)
import notify_engine.ntfyapi as _ntfyapi
from external_order_guard import check_external_order_guards
from order_guard import (
    compute_symbol_risk_budget,
    get_margin_cfg,
    get_profit_guard_mode_cfg,
    load_long_horizon_record,
    sell_margin_cfg,
)
from order_lifecycle import OrderPreemptionTransaction, restore_cancelled_instrument_orders
from providers.ai_circuit_breaker import (
    DEFAULT_ADVISORY_MODE,
    DEFAULT_FLIP_COOLDOWN_MIN,
    DEFAULT_FLIP_MIN_EDGE_PCT,
    DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE,
    DEFAULT_MAX_DAILY_BUY_NOTIONAL_USD,
    DEFAULT_MAX_DAILY_BUYS_PER_SYMBOL,
    DEFAULT_MAX_FLIPS_6H,
    DEFAULT_MAX_HOURLY_REPLACES_PER_SYMBOL,
    DEFAULT_MIN_TARGET_RR,
    DEFAULT_PLAN_INVALIDATION_CLOSE_MIN,
    DEFAULT_REPLACE_MIN_PRICE_DELTA_PCT,
    DEFAULT_RISK_BUDGET_NAV_PCT,
    DEFAULT_STOP_LOSS_US_OPEN_GRACE_MIN,
    DEFAULT_SCORECARD_COOLDOWN_HOURS,
    DEFAULT_SCORECARD_MAX_LOSS_STREAK,
    DEFAULT_SCORECARD_WINDOW_TRADES,
    DEFAULT_TARGET_EV_FEE_MULT,
    DEFAULT_XSTOCK_SELL_COOLDOWN_HOURS,
    DEFAULT_XSTOCK_SELL_CRASH_MIN_CONFIDENCE,
    DEFAULT_XSTOCK_SELL_CRASH_MIN_TARGET_DROP_PCT,
    DEFAULT_XSTOCK_SELL_MIN_CONFIDENCE,
    DEFAULT_XSTOCK_SELL_MIN_PROFIT_PCT,
    DEFAULT_XSTOCK_SELL_MIN_TARGET_DROP_PCT,
    DEFAULT_MARKET_MIN_CONFIDENCE,
    evaluate_ai_intent_circuit_breaker,
    parse_intent_circuit_breaker_config,
)
from providers.ai_survival_guard import (
    DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE,
    DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT,
    build_persisted_round_trip_fee_resolver,
    evaluate_ai_annual_low_sell_guard,
    evaluate_ai_decision_scorecard,
    evaluate_ai_guard_lane,
    evaluate_ai_hold_bias_sell_guard,
    evaluate_ai_sell_lot_scope,
    evaluate_ai_stop_loss_deferral,
    evaluate_ai_stop_loss_scope,
    evaluate_ai_ping_pong_guard,
    evaluate_ai_target_ev_guard,
    evaluate_ai_tokenized_equity_sell_guard,
    evaluate_manual_buy_alert,
    evaluate_manual_buy_peak_alert,
    extract_live_prices_from_cache_payload,
    is_manual_buy_alert_rearmed,
    manual_buy_reference,
    resolve_ai_gate_reprice,
)
from providers.venue_metadata import ProviderVenueMetadataMixin
from providers.nav_drawdown import (
    DEFAULT_DAILY_NAV_DD_LIMIT_PCT,
    DEFAULT_DAILY_NAV_DD_MODE,
    evaluate_daily_nav_drawdown_guard,
)
from providers.nav_history_store import load_and_evaluate_nav_drawdown
from providers.intent_reconciliation import (
    reconcile_intents_from_execution_audit,
)
from order_executor import build_ai_enforce_place_kwargs
from providers.intent_execution import (
    cancel_existing_ai_open_orders,
    ensure_submit_account_cache_ready,
    execute_enforce_intent_order,
    find_duplicate_ai_open_limit_order,
    preflight_intent_and_resolve_price,
    reconcile_open_intent_by_client_id,
    record_shadow_intent_observation,
    resolve_intent_topic_tag,
)
from providers.intent_state import (
    _extract_intent_id,
    _intent_order_ids,
    append_intent_history,
    collect_known_ai_order_ids,
    extract_intent_cancel_order_ids,
    extract_intent_side,
    index_intents_by_order_id,
    normalize_intent_fields,
    parse_intent_gateway_config,
    parse_pos_epoch_s,
    resolve_hold_cancel_target,
    validate_and_build_intent_dict,
)
from providers.intent_state_store import (
    durable_intents_lock,
    load_durable_intents_state,
    save_durable_intents_state,
    upsert_durable_intent,
)
from providers.intent_telemetry import (
    TERMINAL_TRADE_PLAN_STATUSES,
    extract_frozen_trade_plan_status,
    resolve_symbol_price_bars,
)
from providers.ohlc_bar_archive import load_ohlc_archive_bars
from providers.order_id_context import (
    ScopedOrderIdSet,
    evaluate_order_cancel_policy,
    extract_client_order_id,
    is_isolated_owner_row,
    normalize_cancel_target_ids,
    resolve_order_actor,
)
from providers.order_ohlc_utils import extract_executed_qty, extract_remaining_qty
from providers.order_status_ssot import is_non_fill_order_status
from providers.portfolio_state_store import (
    load_portfolio_positions_state_dict,
    resolve_kraken_trade_cache_position,
)
from providers.quantity import clamp_notional_to_wallet_balance, resolve_assets
from providers.venue_fee_maintenance import build_persisted_venue_fee_resolver, read_persisted_venue_fee_spec
from state_io import cachedb_exists, read_json_dict
from state_stores.manual_buy_alert_state import ManualBuyAlertStateStore

# Symmetric guard bypass set for autonomous AI orders across both BUY and SELL:
# Trade thesis, profit/loss protection, multi-tranche scaling, trend timing, microstructure, and
# macro risk are evaluated directly by the Gemini model on complete cachedb telemetry, so ALL
# order_guard gates (GO1 daily/cooldown, G_PROF profit reference, GT_* trends, G_QLIMIT*, GI_*, GLLM*)
# are bypassed symmetrically. Only confidence, USD bounds, real spot wallet balance clamping,
# and exchange lot/minNotional filters apply. Inside the two-lane scope a by=AI BUY is still sized by the
# guards of AI_BUY_SIZE_GUARDS (the bots' on-chain inflow brake), on both lanes.
AI_BUY_SIZE_GUARDS: frozenset[str] = frozenset({"GI_ONCHAIN"})
AUTONOMOUS_BYPASS_GUARDS: frozenset[str] = frozenset({
    "all",
    "daily_limit",
    "profit_guard",
    "trend",
    "qlimit",
    "intelligence",
    "llm",
})


MODE_RANK = {"off": 0, "shadow": 1, "enforce": 2}


def _notional_qty(notional_usd: Optional[float], price: float) -> Optional[float]:
    """Base quantity of an order of ``notional_usd`` at ``price``; None when either is unknown."""
    usd, px = safe_pos_float(notional_usd, default=None), safe_pos_float(price, default=None)
    return usd / px if usd is not None and px is not None else None


def _normalize_max_mode(max_mode: Any) -> str:
    norm = "off" if isinstance(max_mode, bool) else str(max_mode or "shadow").strip().lower()
    return norm if norm in MODE_RANK else "off"


class AutonomousIntentGateway:
    """Gateway bridge consuming decoupled trade intents and executing through Instrument.place."""

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        cache_dir: str = "cachedb",
        mode: Optional[str] = None,
        max_notional_usd: Optional[float] = None,
        min_confidence: Optional[float] = None,
        notify_enabled: Optional[bool] = None,
    ) -> None:
        self.workspace_dir = workspace_dir or ROOT_DIR
        self.cache_dir = os.path.join(self.workspace_dir, cache_dir)
        self.intents_file = os.path.join(self.cache_dir, AUTO_ORDER_INTENTS_STATE_FILENAME)

        conf = load_key_value_conf(self.workspace_dir, ROOT_DIR)
        (
            self.mode,
            self.min_notional_usd,
            self.max_notional_usd,
            self.min_confidence,
            self.notify_enabled,
        ) = parse_intent_gateway_config(
            conf,
            mode=mode,
            max_notional_usd=max_notional_usd,
            min_confidence=min_confidence,
            notify_enabled=notify_enabled,
        )
        self.buy_line_notional_usd: float = require_pos_float(
            conf.get("autonomous_trading_buy_line_notional_usd"), "autonomous_trading_buy_line_notional_usd"
        )
        self.hold_bias_symbols: frozenset = with_adopted_symbols(split_csv(conf["autonomous_trading_hold_bias_symbols"]))
        self.hold_bias_firm_symbols: frozenset = with_adopted_symbols(
            split_csv(conf["autonomous_trading_hold_bias_firm_symbols"])
        )
        self.hold_bias_profit_adr_mult: float = require_pos_float(
            conf.get("autonomous_trading_hold_bias_profit_adr_mult"), "autonomous_trading_hold_bias_profit_adr_mult"
        )
        self.hold_bias_fall_adr_mult: float = require_pos_float(
            conf.get("autonomous_trading_hold_bias_fall_adr_mult"), "autonomous_trading_hold_bias_fall_adr_mult"
        )
        cb_cfg = parse_intent_circuit_breaker_config(conf)
        self.market_min_confidence: float = cb_cfg["market_min_confidence"]
        self.max_daily_buys_per_symbol: int = cb_cfg["max_daily_buys_per_symbol"]
        self.max_hourly_replaces_per_symbol: int = cb_cfg["max_hourly_replaces_per_symbol"]
        self.replace_min_price_delta_pct: float = cb_cfg["replace_min_price_delta_pct"]
        self.max_daily_buy_notional_usd: float = cb_cfg["max_daily_buy_notional_usd"]
        self.flip_cooldown_min: float = cb_cfg["flip_cooldown_min"]
        self.flip_cooldown_mode: str = cb_cfg["flip_cooldown_mode"]
        self.flip_min_edge_pct: float = cb_cfg["flip_min_edge_pct"]
        self.target_ev_fee_mult: float = cb_cfg["target_ev_fee_mult"]
        self.min_target_rr: float = cb_cfg["min_target_rr"]
        self.max_flips_6h: int = cb_cfg["max_flips_6h"]
        self.guard_override_min_confidence: float = cb_cfg["guard_override_min_confidence"]
        self.risk_budget_nav_pct: float = cb_cfg["risk_budget_nav_pct"]
        self.stop_loss_us_open_grace_min: float = cb_cfg["stop_loss_us_open_grace_min"]
        self.plan_invalidation_close_min: float = cb_cfg["plan_invalidation_close_min"]
        self.scorecard_window_trades: int = cb_cfg["scorecard_window_trades"]
        self.scorecard_max_loss_streak: int = cb_cfg["scorecard_max_loss_streak"]
        self.scorecard_cooldown_hours: float = cb_cfg["scorecard_cooldown_hours"]
        self.scorecard_cooldown_mode: str = cb_cfg["scorecard_cooldown_mode"]
        self.daily_nav_dd_mode: str = cb_cfg["daily_nav_dd_mode"]
        self.daily_nav_dd_limit_pct: float = cb_cfg["daily_nav_dd_limit_pct"]
        self.xstock_sell_min_profit_pct: float = cb_cfg["xstock_sell_min_profit_pct"]
        self.xstock_sell_min_target_drop_pct: float = cb_cfg["xstock_sell_min_target_drop_pct"]
        self.xstock_sell_min_confidence: float = cb_cfg["xstock_sell_min_confidence"]
        self.xstock_sell_cooldown_hours: float = cb_cfg["xstock_sell_cooldown_hours"]
        self.xstock_sell_crash_min_target_drop_pct: float = cb_cfg["xstock_sell_crash_min_target_drop_pct"]
        self.xstock_sell_crash_min_confidence: float = cb_cfg["xstock_sell_crash_min_confidence"]
        self._cycle_quote_caps: Optional[Dict[Tuple[str, str], float]] = None
        self._last_cycle_clamp_balance: Optional[Dict[str, Any]] = None
        self._active_intent_freed_buy_quote: float = 0.0

    @contextlib.contextmanager
    def cycle_shared_cash_scope(self) -> Iterator[None]:
        """Track per-(venue, quote) BUY quote commitments across simultaneous intents within one cycle."""
        prev_caps = getattr(self, "_cycle_quote_caps", None)
        prev_bal = getattr(self, "_last_cycle_clamp_balance", None)
        prev_freed = getattr(self, "_active_intent_freed_buy_quote", 0.0)
        self._cycle_quote_caps = {}
        self._last_cycle_clamp_balance = None
        self._active_intent_freed_buy_quote = 0.0
        try:
            yield
        finally:
            self._cycle_quote_caps = prev_caps
            self._last_cycle_clamp_balance = prev_bal
            self._active_intent_freed_buy_quote = prev_freed

    @staticmethod
    def _resolve_cycle_quote_key(inst: Any) -> Optional[Tuple[str, str]]:
        provider = getattr(inst, "_provider", None)
        raw_venue = getattr(inst, "provider_name", None) or (getattr(provider, "name", None) if provider is not None else "")
        venue_l = normalize_venue_name(str(raw_venue or ""))
        raw_sym = getattr(inst, "symbol", "")
        raw_base, raw_quote = getattr(inst, "base", None), getattr(inst, "quote", None)
        _, quote_asset = resolve_assets(
            str(raw_sym or ""),
            raw_base if isinstance(raw_base, str) else None,
            raw_quote if isinstance(raw_quote, str) else None,
        )
        return (venue_l, quote_asset.upper()) if (venue_l and quote_asset) else None

    @staticmethod
    def _sum_canceled_buy_quote(canceled_order_snapshots: List[Dict[str, Any]]) -> float:
        total = 0.0
        for snap in canceled_order_snapshots:
            if not isinstance(snap, dict) or extract_order_side(snap) != "BUY":
                continue
            px = extract_order_price(snap, default=0.0) or 0.0
            qty = extract_remaining_qty(snap)
            if px > 0.0 and qty is not None and qty > 0.0:
                total += px * qty
        return total

    def _commit_cycle_quote_spend(self, decision: str, committed_usd: float) -> None:
        cycle_caps = getattr(self, "_cycle_quote_caps", None)
        if not isinstance(cycle_caps, dict) or str(decision or "").strip().upper() != "BUY":
            return
        bal_info = getattr(self, "_last_cycle_clamp_balance", None)
        if not isinstance(bal_info, dict) or committed_usd <= 0.0:
            return
        ven = bal_info.get("venue")
        asset = bal_info.get("asset")
        pre_bal = safe_nonneg_float(bal_info.get("balance"), default=None)
        if ven and asset and pre_bal is not None:
            cycle_caps[(str(ven), str(asset).upper())] = max(0.0, pre_bal - committed_usd)

    def load_all_intents(self) -> List[Dict[str, Any]]:
        """Loads all intents from the durable JSON queue with `.previous` crash recovery."""
        return load_durable_intents_state(self.intents_file, reconcile_fn=self.reconcile_intents)

    def reconcile_intents(self, intents: List[Dict[str, Any]]) -> bool:
        """Reconciles FAILED/PENDING/PENDING_EXECUTION/SUBMIT_UNKNOWN and incomplete EXECUTED intents against OrderLedger (with legacy execution_audit fallback)."""
        audit_dir = os.path.join(self.workspace_dir, "logger", "execution_audit")
        cachedb_dir = getattr(self, "cache_dir", None) or os.path.join(self.workspace_dir, "cachedb")
        updated = reconcile_intents_from_execution_audit(intents, audit_dir, cachedb_dir=cachedb_dir)
        if updated:
            self.save_all_intents(intents)
        return updated

    def save_all_intents(self, intents: List[Dict[str, Any]]) -> bool:
        """Transactionally persists all intents to disk using `.previous` staging and atomic replace."""
        return save_durable_intents_state(self.intents_file, intents, log=logger)

    def persist_resolved_trade_plan_statuses(
        self,
        resolved_by_intent_id: Mapping[str, str],
        *,
        now_ts: Optional[float] = None,
    ) -> int:
        """Write-once locked persistence of terminal trade-plan statuses so 7d calibration stays immutable past 24h."""
        clean_updates = {
            iid: st_u
            for raw_id, raw_st in (resolved_by_intent_id.items() if isinstance(resolved_by_intent_id, Mapping) else ())
            if (iid := clean_scalar_str(raw_id))
            and (st_u := clean_upper_scalar(raw_st) or "") in TERMINAL_TRADE_PLAN_STATUSES
        }
        if not clean_updates:
            return 0
        eff_now = round(resolve_now_ts(now_ts), 3)
        updated = 0
        with durable_intents_lock(self.intents_file):
            intents = load_durable_intents_state(self.intents_file, read_only=False)
            for item in intents:
                if not isinstance(item, dict):
                    continue
                iid = _extract_intent_id(item)
                if not iid or iid not in clean_updates or extract_frozen_trade_plan_status(item):
                    continue
                item["resolved_plan_status"] = clean_updates[iid]
                item["resolved_plan_ts"] = eff_now
                updated += 1
            if updated > 0:
                self.save_all_intents(intents)
        return updated

    def _mark_canceled_ai_intents(
        self, canceled_ids: List[str], now_ts: float, *, venue: str, symbol: str
    ) -> int:
        """Mark unfilled EXECUTED AI intents matching order IDs canceled on ``(venue, symbol)`` as terminal CANCELED."""
        # Venue order IDs are only unique per venue (Binance: per symbol), so a bare-ID match could close another
        # symbol's live order; intents missing venue/symbol scope still match by ID.
        canceled = ScopedOrderIdSet()
        for raw in canceled_ids:
            canceled.add_scoped(raw, venue=venue, symbol=symbol)
        if not canceled:
            return 0
        eff_now = round(resolve_now_ts(now_ts), 3)
        updated = 0
        with durable_intents_lock(self.intents_file):
            intents = load_durable_intents_state(self.intents_file, read_only=False)
            for item in intents:
                if not isinstance(item, dict) or (clean_upper_scalar(item.get("status")) or "") != "EXECUTED":
                    continue
                ep = item.get("execution_payload")
                if (
                    not isinstance(ep, dict)
                    or extract_executed_qty(ep, default=0.0) > 0.0
                    or (safe_nonneg_float(item.get("filled_qty"), default=0.0) or 0.0) > 0.0
                ):
                    continue
                if (clean_upper_scalar(ep.get("status")) or "") in ("FILLED", "CLOSED", "CANCELED", "CANCELLED"):
                    continue
                matched = {
                    oid
                    for oid in _intent_order_ids(item)
                    if canceled.matches(oid, venue=item.get("venue"), symbol=item.get("symbol"))
                }
                if not matched:
                    continue
                ep_new = dict(ep)
                ep_new["status"] = "CANCELED"
                ep_new.pop("msg", None)
                ep_new["terminal_ts"] = eff_now
                ep_new["reconciled_terminal"] = True
                item["execution_payload"] = ep_new
                append_intent_history(
                    item,
                    {"ts": eff_now, "action": "CANCELED_STANDALONE", "canceled_order_ids": sorted(matched)},
                )
                updated += 1
            if updated > 0:
                self.save_all_intents(intents)
        return updated

    def load_tradable_instruments(
        self,
        *,
        only_workspace_conf: bool = False,
        include_closed_rth: bool = False,
        now_ts: Optional[float] = None,
        asset_scope: str = "all",
    ) -> Dict[str, Any]:
        """Load enabled instruments filtered by asset_scope ('crypto' | 'equities' | 'all')."""
        return load_tradable_instruments(
            self.workspace_dir,
            only_workspace_conf=only_workspace_conf,
            include_closed_rth=include_closed_rth,
            now_ts=now_ts,
            asset_scope=asset_scope,
            is_rth_open_fn=is_us_rth_open,
        )

    def resolve_instrument(
        self,
        symbol: str,
        venue: Optional[str] = None,
        instruments_map: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        """Resolves an enabled Instrument instance for the given symbol and venue."""
        if instruments_map is None:
            instruments_map = self.load_tradable_instruments()
        return resolve_tradable_instrument(
            symbol,
            venue=venue,
            instruments_map=instruments_map,
            workspace_dir=self.workspace_dir,
        )

    def _get_live_price(self, inst: Any) -> float:
        """Fetches live market price from provider or cache."""
        return resolve_instrument_live_price(inst, cache_dir=self.cache_dir)

    def _resolve_live_kinematics_5m(self, symbol: str, now_ts: float) -> Tuple[Optional[float], Optional[float]]:
        """Read producer-published 5m velocity (%/min) and acceleration (%/min^2) from ``24trend/live_<SYM>.json`` (fresh only)."""
        if not self.cache_dir:
            return None, None
        try:
            rel = CacheShortTrendManager.live_window_relpath_for_symbol(symbol)
            doc = read_json_dict(
                str(resolve_cachedb_filepath(os.path.join(self.cache_dir, rel))), default={}, recover_previous=True
            )
        except Exception:
            return None, None
        wins = doc.get("windows") if isinstance(doc, dict) and isinstance(doc.get("windows"), dict) else doc
        for win in wins.values() if isinstance(wins, dict) else ():
            if not isinstance(win, dict):
                continue
            vel = safe_float(win.get("vel_5m_pct_min"), default=None)
            acc = safe_float(win.get("accel_5m_pct_min2"), default=None)
            ts_s = safe_pos_float(win.get("ts"), default=None)
            if vel is not None and ts_s is not None and abs(now_ts - ts_s) <= CacheShortTrendManager.TREND_STALE_SEC:
                return vel, acc
        return None, None

    def _ai_obeys_gates(self) -> bool:
        """False only in the legacy bypass-all mode (``autonomous_trading_guard_override_min_confidence = 0``)."""
        return getattr(self, "guard_override_min_confidence", DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE) > 0.0

    def _is_guard_lane_scope(self, symbol: str, venue: str) -> bool:
        """Two-lane AI policy scope: crypto pairs only (equities and SELL-only tokenized xStocks keep their own policy)."""
        return bool(self._ai_obeys_gates() and self._is_crypto_pair(symbol, venue))

    def _is_sell_lot_scope(self, symbol: str, venue: str) -> bool:
        """Where a by=AI SELL may close only lots in profit and the AI's own stopped lots: the two-lane scope and
        every venue whose SELL profit reference is lot by lot (``<venue>_sell_reference = lots``), a tokenized
        share the operator bought on Kraken included."""
        return bool(
            self._is_guard_lane_scope(symbol, venue)
            or (self._ai_obeys_gates() and get_profit_guard_mode_cfg(venue, "SELL") == "lots")
        )

    def _is_risk_budget_enabled(self, decision: str, symbol: str, venue: str) -> bool:
        """True when per-symbol 24h BUY risk budget enforcement applies to this order."""
        return bool(
            decision == "BUY"
            and getattr(self, "risk_budget_nav_pct", DEFAULT_RISK_BUDGET_NAV_PCT) > 0.0
            and self._is_crypto_pair(symbol, venue)
        )

    def _recheck_post_cancel_risk_budget(
        self,
        inst: Any,
        intent: Dict[str, Any],
        all_intents: List[Dict[str, Any]],
        *,
        preempt_tx: Any,
        canceled_prior_ids: List[str],
        mode: str,
        intent_id: str,
        decision: str,
        symbol: str,
        venue: str,
        price: float,
        effective_usd: float,
        confidence: float,
        thesis: str,
        trade_tag: str,
        now_ts: float,
        is_limit: bool,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """Re-evaluate BUY risk budget after prior cancels using ONLY confirmed canceled remaining notional."""
        confirmed_canceled_buys = [
            o for o in preempt_tx.canceled_orders
            if isinstance(o, dict) and normalize_side(extract_order_side(o)) == "BUY"
        ]
        confirmed_ids_lc: set[str] = {str(cid).lower() for cid in canceled_prior_ids if cid}
        for snap in preempt_tx.canceled_orders:
            if not isinstance(snap, dict):
                continue
            if s_oid := extract_order_id(snap, default=""):
                confirmed_ids_lc.add(s_oid.lower())
            if s_coid := extract_client_order_id(snap, default=""):
                confirmed_ids_lc.add(s_coid.lower())
        confirmed_budget = self._resolve_symbol_risk_budget(
            inst,
            price,
            now_ts,
            symbol=symbol,
            venue=venue,
            confidence=confidence,
            all_intents=all_intents,
            replaced_buys_override=confirmed_canceled_buys,
            exclude_open_order_ids=confirmed_ids_lc,
        )
        lanes_on = self._is_guard_lane_scope(symbol, venue)
        post_ok, post_usd, post_reason, post_metrics = evaluate_ai_guard_lane(
            decision=decision,
            symbol=symbol,
            venue=venue,
            confidence=confidence,
            gate_reason=intent.get("guard_gate_reason") if lanes_on else None,
            effective_usd=effective_usd,
            min_notional_usd=self.min_notional_usd,
            override_min_confidence=(
                getattr(self, "guard_override_min_confidence", DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE)
                if lanes_on
                else 0.0
            ),
            risk_budget=confirmed_budget,
            risk_budget_required=True,
        )
        if not post_ok:
            preempt_tx.set_reason(f"intent {intent_id} {post_reason}")
            return (
                self._block_by_circuit_breaker(
                    inst,
                    intent,
                    mode=mode,
                    decision=decision,
                    price=price,
                    effective_usd=effective_usd,
                    confidence=confidence,
                    thesis=thesis,
                    trade_tag=trade_tag,
                    now_ts=now_ts,
                    is_limit=is_limit,
                    reason_str=post_reason,
                    metrics_dict=post_metrics,
                ),
                effective_usd,
            )
        if post_reason and post_usd < effective_usd:
            logger.info(
                "[LLM TRADER] Re-clamped %s %s notional post-cancel from $%.2f to $%.2f (%s).",
                decision, inst.symbol, effective_usd, post_usd, post_reason,
            )
            effective_usd = post_usd
            intent["risk_budget_clamped"] = post_reason
        return None, effective_usd

    @staticmethod
    def _is_crypto_pair(symbol: str, venue: str) -> bool:
        return not (
            is_equity_venue_or_suffix(symbol, venue)
            or resolve_symbol_identity(symbol, venue=venue).is_tokenized_equity
        )

    @staticmethod
    def _probe_ai_gate_pass_price(
        inst: Any, decision: str, price: float, spot_price: float, gate_reason: Optional[str],
        notional_usd: Optional[float] = None,
    ) -> Optional[float]:
        """The price at which an order of ``notional_usd`` refused by a deterministic gate would pass it; the
        refusal shows it to the AI."""
        probe = getattr(inst, "entry_gate_pass_price", None)
        if not gate_reason or not callable(probe):
            return None
        try:
            pass_px = probe(decision, price, gate_reason, spot_price=spot_price, qty=_notional_qty(notional_usd, price))
        except Exception:
            return None
        return pass_px if isinstance(pass_px, float) and pass_px > 0.0 else None

    def resolve_buy_pass_prices(self) -> Dict[str, float]:
        """Per crypto symbol, the highest resting BUY the profit and short-trend gates pass now (read-only).

        The same line a refusal names (``Instrument.entry_gate_pass_price``), for an order of
        ``buy_line_notional_usd`` (a smaller one passes at least as high, a larger one may not), floored to the
        venue tick, so the prompt can show it before the AI prices a bid. A symbol whose line cannot be read
        is left out.
        """
        lines: Dict[str, float] = {}
        for inst in self.load_tradable_instruments(asset_scope="crypto").values():
            symbol, venue = str(getattr(inst, "symbol", "") or ""), str(getattr(inst, "provider_name", "") or "")
            if not symbol or not self._is_guard_lane_scope(symbol, venue):
                continue
            try:
                spot_px = safe_pos_float(self._get_live_price(inst), default=None)
                pass_px = (
                    self._probe_ai_gate_pass_price(
                        inst, "BUY", spot_px, spot_px, "trend_deferred", self.buy_line_notional_usd
                    )
                    if spot_px
                    else None
                )
                pass_px = inst.floor_price_to_tick(pass_px) if pass_px else None
            except Exception as line_err:
                logger.debug("[LLM TRADER] BUY gate line unavailable on %s: %s", symbol, line_err)
                continue
            if isinstance(pass_px, float) and pass_px > 0.0:
                lines[symbol] = pass_px
        return lines

    def attach_sell_lots(self, portfolio_summary: Any, asset_scope: str = "all") -> None:
        """Put on each tradable position of ``asset_scope`` the lots a SELL of it is judged against, so the prompt
        shows the AI the book the profit gate uses instead of a lot view of its own (read-only; the snapshot rows
        are annotated).

        ``sell_lots`` = ``{"lots": [[qty, price], ...], "sellable_usd": usd, "next_pass_px": px, "hold_bias":
        bool}``: the open buys, cheapest first (``Instrument.open_lots``), what the lots a by=AI SELL may close at
        the row's price are worth there, the price from which the next lot sells (None when every lot already
        does, or when a firm floor cannot be computed and nothing is sellable) and whether the hold bias, not the
        profit margin, sets that price. On a hold-bias symbol each lot is also judged by
        ``evaluate_ai_hold_bias_sell_guard``, with the cost the gateway judges a sale that reaches it by (the lot
        itself inside the two-lane scope, the position's cost basis elsewhere): the row never calls sellable what
        the gateway then refuses. Only where the lot rule applies
        (``_is_sell_lot_scope``); a position whose book is empty (nothing held, or only buys older than the
        window, which the gate does not judge) or cannot be read keeps its row as it is.
        """
        summary = portfolio_summary if isinstance(portfolio_summary, Mapping) else {}
        rows = [pos for pos in summary.get("tradable_positions") or () if isinstance(pos, dict)]
        insts = self.load_tradable_instruments(asset_scope=asset_scope) if rows else {}
        for pos in rows:
            venue, symbol = clean_scalar_str(pos.get("venue")) or "", clean_scalar_str(pos.get("symbol")) or ""
            px = safe_pos_float(pos.get("price"), default=None)
            if px is None or not self._is_sell_lot_scope(symbol, venue):
                continue
            inst = self.resolve_instrument(symbol, venue, insts)
            try:
                lots = inst.open_lots("SELL") if inst is not None else None
            except Exception as lots_err:
                logger.debug("[LLM TRADER] SELL lots unavailable on %s: %s", symbol, lots_err)
                lots = None
            if not lots:
                continue
            sellable_qty, next_px, by_hold_bias = self._ai_sellable_lots(inst, symbol, venue, lots, px)
            if next_px is not None:  # Six significant digits, rounded up: a SELL priced on the line must pass.
                digits = 5 - math.floor(math.log10(next_px))
                next_px = round(math.ceil(next_px * 10.0**digits) / 10.0**digits, digits)
            pos["sell_lots"] = {
                # Rounded for the line: a venue's average fill price comes as 59.79600000000001.
                "lots": [[round(lot[0], 8), round(lot[1], 8)] for lot in lots],
                "sellable_usd": round(sellable_qty * px, 2),
                "next_pass_px": next_px,
                "hold_bias": by_hold_bias,
            }

    def _ai_sellable_lots(
        self, inst: Any, symbol: str, venue: str, lots: list, px: float
    ) -> Tuple[float, Optional[float], bool]:
        """What a by=AI SELL at ``px`` may close of ``lots`` (``Instrument.open_lots``): ``(that quantity, the
        price from which the next lot sells or None, whether the hold bias sets that price)``.

        The lot rule asks the gate's SELL margin over the lot (``order_guard.sell_margin_cfg``: the venue margin,
        on a hold-bias symbol the sellers' floor). On such a symbol ``evaluate_ai_hold_bias_sell_guard`` judges
        the sale as well, with the cost the gateway judges a sale that reaches the lot by: the lot itself inside
        the two-lane scope, the position's cost basis elsewhere. The position row and the cut of an oversized
        SELL both read this, so the prompt and the gateway cannot disagree.
        """
        venue_margin = get_margin_cfg(venue)
        lane = self._is_guard_lane_scope(symbol, venue)
        hold_rec = basis = None
        if clean_symbol_key(symbol) in self.hold_bias_symbols:
            hold_rec = self._load_long_horizon_record(symbol) or {}
            basis = None if lane else self._resolve_hold_bias_cost_px(inst, venue, symbol, px, resolve_now_ts())
        lot_pass = []  # Per lot: the price, from ``px`` up, at which the SELL closes it; True when the hold bias sets it.
        for lot in lots:
            # The gate's margin at the price the lot would sell at: the sellers' floor of a hold-bias symbol
            # (order_guard.sell_margin_cfg) is lifted in an explosive fall, so it is read there, not at ``px``.
            # The ADR/high record is the symbol's own, loaded once above, not re-read from disk per lot.
            margin = sell_margin_cfg(
                venue, symbol, max(px, lot[1] * (1.0 + venue_margin / 100.0)), long_horizon_rec=hold_rec
            )
            lot_px, floor_set = max(px, lot[1] * (1.0 + margin / 100.0)), margin > venue_margin
            if hold_rec is not None:
                hb_ok, _, hb = self._hold_bias_verdict(symbol, venue, lot_px, lot[1] if lane else basis, hold_rec)
                if not hb_ok:  # Without a passing price (a firm floor, its cost or range unknown) no price sells it.
                    lot_px, floor_set = hb.get("hold_bias_pass_px", math.inf), True
            lot_pass.append((lot_px, floor_set))
        next_px, by_hold_bias = min((lp for lp in lot_pass if px < lp[0] < math.inf), default=(None, False))
        return sum(lot[0] for lot, lp in zip(lots, lot_pass) if lp[0] <= px), next_px, by_hold_bias

    def _hold_bias_keep_usd(self, inst: Any, symbol: str, venue: str, exec_px: float, price: float) -> float:
        """The notional at ``price`` of the lots a by=AI SELL executing at ``exec_px`` may close
        (``_ai_sellable_lots``): what is left of an order the hold bias refused because it reached a lot under
        the floor. 0 outside the lot scope or when the lots cannot be read: such an order stays refused."""
        if not self._is_sell_lot_scope(symbol, venue):
            return 0.0
        try:
            return self._ai_sellable_lots(inst, symbol, venue, inst.open_lots("SELL"), exec_px)[0] * price
        except Exception as lots_err:
            logger.warning("[LLM TRADER] Hold-bias lots unreadable on SELL %s: %s", symbol, lots_err)
            return 0.0

    def _resolve_live_spot_px(self, inst: Any, price: float, is_limit: bool) -> float:
        """The live spot a LIMIT order is judged against; the order price when it is MARKET or the read fails."""
        if is_limit:
            try:
                return safe_pos_float(self._get_live_price(inst), default=None) or price
            except Exception:
                pass
        return price

    def _reprice_near_miss_bid(
        self, inst: Any, intent: Dict[str, Any], decision: str, symbol: str, venue: str, price: float, confidence: float,
        notional_usd: Optional[float] = None,
    ) -> float:
        """Lower a resting AI BUY that misses a deterministic gate by less than the venue margin onto the passing line.

        The line is floored to the venue tick and probed again, so only a price the gates pass replaces the
        AI's; anything else keeps it and the refusal names the passing price for the next cycle.
        """
        if decision != "BUY" or not self._is_guard_lane_scope(symbol, venue):
            return price
        spot_px = self._resolve_live_spot_px(inst, price, True)
        gate_reason = self._probe_ai_entry_gates(inst, decision, price, spot_px, notional_usd)
        try:
            margin_pct = get_margin_cfg(venue)
        except Exception:
            margin_pct = None
        line_px = resolve_ai_gate_reprice(
            decision=decision,
            price=price,
            gate_reason=gate_reason,
            gate_pass_px=self._probe_ai_gate_pass_price(inst, decision, price, spot_px, gate_reason, notional_usd),
            confidence=confidence,
            margin_pct=margin_pct,
            invalidation_px=intent.get("invalidation_px"),
            override_min_confidence=getattr(self, "guard_override_min_confidence", DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE),
        )
        floor_px = getattr(inst, "floor_price_to_tick", None)
        new_px = floor_px(line_px) if line_px is not None and callable(floor_px) else None
        if not isinstance(new_px, float) or not 0.0 < new_px < price:
            return price
        # Re-verify invalidation & margin bounds after tick flooring so rounding down never crosses invalidation_px.
        inv_f = safe_pos_float(intent.get("invalidation_px"), default=None)
        if inv_f is not None and new_px <= inv_f:
            return price
        margin_f = safe_pos_float(margin_pct, default=None)
        if margin_f is not None and ((price - new_px) / price * 100.0) >= margin_f:
            return price
        if self._probe_ai_entry_gates(inst, decision, new_px, spot_px, notional_usd) is not None:
            return price
        logger.info(
            "[LLM TRADER] Repriced BUY %s limit %.8g -> %.8g: the bid missed the %s gate by less than the venue margin.",
            inst.symbol, price, new_px, gate_reason,
        )
        intent["gate_repriced"] = f"{gate_reason}:{price:.8g}->{new_px:.8g}"
        intent["limit_price"] = intent["requested_price"] = new_px
        return new_px

    def _probe_ai_entry_gates(
        self, inst: Any, decision: str, price: float, spot_price: float, notional_usd: Optional[float] = None,
    ) -> Optional[str]:
        """Ask the instrument which deterministic gate (short trend, profit) would refuse this order of
        ``notional_usd``; None = pass."""
        probe = getattr(inst, "probe_entry_gates", None)
        if not callable(probe):
            return None
        try:
            verdict = probe(decision, price, spot_price=spot_price, qty=_notional_qty(notional_usd, price))
        except Exception as gate_err:
            logger.warning("[LLM TRADER] Deterministic gate probe failed on %s %s: %s", decision, inst.symbol, gate_err)
            return "gate_unavailable"
        return verdict if isinstance(verdict, str) and verdict else None

    def _resolve_ai_sell_lot_scope(
        self,
        inst: Any,
        symbol: str,
        venue: str,
        price: float,
        spot_px: float,
        effective_usd: float,
        gate_reason: Optional[str],
        all_intents: List[Dict[str, Any]],
        now_ts: float,
        intent: Dict[str, Any],
    ) -> Tuple[bool, float, str, Dict[str, Any], Optional[str]]:
        """Cut a by=AI SELL to the lots it may close: those it is in profit against (the profit gate's quantity
        cap) and its own resting SELLs leave (``_resting_ai_sell_qty``) plus the lots it bought itself whose stop is
        confirmed (``evaluate_ai_stop_loss_scope``).

        Returns the verdict of ``evaluate_ai_sell_lot_scope`` and the gate reason the lanes then see:
        ``profit_guard`` (the stop-loss lane) when the order reaches into the loss lots, else None. Lots that
        cannot be read count as none: nobody sells at a loss on a failed read. The profit gate passes what has no
        lot; of a tokenized share, which only the operator buys, that is held back too (``_cut_to_known_cost``).
        """
        qty = _notional_qty(effective_usd, price)
        if qty is None:
            return True, effective_usd, "", {}, gate_reason
        in_profit_qty = ahead_qty = 0.0
        if gate_reason is None:
            try:
                ahead_qty = self._resting_ai_sell_qty(inst, symbol, venue, price, intent, all_intents)
                cap = inst.profit_qty_cap("SELL", price, qty + ahead_qty)
            except Exception as orders_err:
                logger.warning("[LLM TRADER] Open orders unreadable on SELL %s: %s", inst.symbol, orders_err)
                cap = 0.0
            if not isinstance(cap, float):  # The gate lets all of it through.
                if resolve_symbol_identity(symbol, venue=venue).is_tokenized_equity:
                    return self._cut_to_known_cost(inst, symbol, venue, price, effective_usd)
                return True, effective_usd, "", {}, None
            in_profit_qty = max(cap - ahead_qty, 0.0)
        try:
            lots = inst.open_lots("SELL")
        except Exception as lots_err:
            logger.warning("[LLM TRADER] Open lots unreadable on SELL %s: %s", inst.symbol, lots_err)
            lots = []
        try:
            stop_qty, scope_metrics = evaluate_ai_stop_loss_scope(
                price=price,
                margin_pct=get_margin_cfg(venue),
                lots=lots,
                intents_by_order_id=index_intents_by_order_id(all_intents, venue=venue, symbol=symbol),
                spot_price=spot_px,
                price_bars=resolve_symbol_price_bars(
                    self._load_price_bars_for_scorecard(all_intents, now_ts=now_ts), venue, symbol
                ),
                invalidation_close_min=self.plan_invalidation_close_min,
                now_ts=now_ts,
                symbol=symbol,
                venue=venue,
            )
        except Exception as stop_err:
            # A failed stop-scope read counts as no stoppable lot: with the profit gate also unreadable
            # (gate_unavailable) this fails closed, so a broken history never sells a loss lot unjudged.
            logger.warning("[LLM TRADER] Stop-loss scope unreadable on SELL %s: %s", inst.symbol, stop_err)
            stop_qty, scope_metrics = 0.0, {}
        ok, usd, reason, metrics = evaluate_ai_sell_lot_scope(
            symbol=symbol,
            venue=venue,
            price=price,
            effective_usd=effective_usd,
            min_notional_usd=self.min_notional_usd,
            in_profit_qty=in_profit_qty,
            stop_loss_qty=stop_qty,
            gate_pass_px=self._probe_ai_gate_pass_price(
                inst, "SELL", price, spot_px, gate_reason or "profit_guard", effective_usd
            ),
            resting_qty=ahead_qty,
        )
        return ok, usd, reason, {**scope_metrics, **metrics}, ("profit_guard" if usd > in_profit_qty * price else None)

    @staticmethod
    def _resting_ai_sell_qty(
        inst: Any, symbol: str, venue: str, price: float, intent: Dict[str, Any], all_intents: List[Dict[str, Any]],
    ) -> float:
        """The quantity of the AI's own SELLs that rest at or under ``price`` and that ``intent`` does not replace. They
        fill first, so the lots they close are not this order's to close too: without this the AI would place again
        in every cycle what ``resting_sells.py`` has just cut."""
        if _parse_bool_flag(intent.get("replace_open_orders"), False):
            return 0.0
        named = normalize_cancel_target_ids(extract_intent_cancel_order_ids(intent))
        ai_ids = collect_known_ai_order_ids(all_intents, venue=venue, symbol=symbol)
        return sum(
            extract_remaining_qty(o) for o in inst.open_orders()
            if normalize_side(extract_order_side(o)) == "SELL"
            and extract_order_price(o) <= price
            and extract_order_id(o, default="").lower() not in named
            and resolve_order_actor(o, known_ai_order_ids=ai_ids, venue=venue, symbol=symbol) == "AI"
        )

    def _cut_to_known_cost(
        self, inst: Any, symbol: str, venue: str, price: float, effective_usd: float
    ) -> Tuple[bool, float, str, Dict[str, Any], Optional[str]]:
        """Cut a by=AI SELL of a tokenized share to the open lots, the shares whose cost is known; the verdict of
        ``_resolve_ai_sell_lot_scope``. Shares paid in EUR, transferred in or bought before the history have no
        lot, so nobody can tell whether they sell in profit: only the operator sells them."""
        try:
            known_qty = sum(lot[0] for lot in inst.open_lots("SELL"))
        except Exception as lots_err:
            logger.warning("[LLM TRADER] Open lots unreadable on SELL %s: %s", inst.symbol, lots_err)
            known_qty = 0.0
        known_usd = known_qty * price
        if known_usd >= effective_usd:
            return True, effective_usd, "", {}, None
        reason = f"ai_sell_unknown_cost({symbol}@{venue}: the cost is known for ${known_usd:.0f} of ${effective_usd:.0f})"
        allowed = known_usd >= self.min_notional_usd
        return allowed, known_usd if allowed else effective_usd, reason, {"known_cost_qty": round(known_qty, 8)}, None

    def _resolve_symbol_risk_budget(
        self,
        inst: Any,
        price: float,
        now_ts: float,
        *,
        intent: Optional[Dict[str, Any]] = None,
        symbol: str = "",
        venue: str = "",
        confidence: float = 0.0,
        all_intents: Optional[List[Dict[str, Any]]] = None,
        replaced_buys_override: Optional[List[Dict[str, Any]]] = None,
        exclude_open_order_ids: Optional[set[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Per-symbol 24h add budget from every buyer's fills, resting bids and the live unified NAV (None = unavailable).

        Resting BUY orders the intent replaces are not counted as used: its explicit ``cancel_order_ids``, its own
        bids under ``replace_open_orders`` and bot bids under ``cancel_bot_open_orders``; a bot/operator order
        only when the replace-only rule lets this intent preempt it. When ``replaced_buys_override`` is provided
        (post-cancel confirmation), only those confirmed canceled BUY snapshots are credited and
        ``exclude_open_order_ids`` are excluded from resting open orders to avoid stale-cache double-counting.
        """
        try:
            raw_open = inst.open_orders()
            if not isinstance(raw_open, (list, tuple)):
                logger.warning(
                    "[LLM TRADER] Risk budget unavailable on %s: open_orders() returned non-sequence (%s)",
                    getattr(inst, "symbol", ""),
                    type(raw_open).__name__,
                )
                return None
            open_buys = [
                o for o in raw_open
                if isinstance(o, dict) and normalize_side(extract_order_side(o)) == "BUY"
            ]
            if replaced_buys_override is not None:
                excl_lc = {x.lower() for x in (exclude_open_order_ids or set()) if x}
                replaced_buys = [
                    o for o in replaced_buys_override
                    if isinstance(o, dict) and normalize_side(extract_order_side(o)) == "BUY"
                ]
                remaining_open_buys = [
                    o for o in open_buys
                    if not (
                        ((oid_s := extract_order_id(o, default="") or "") and oid_s.lower() in excl_lc)
                        or ((coid_s := extract_client_order_id(o, default="") or "") and coid_s.lower() in excl_lc)
                    )
                ]
            else:
                replaced_buys = []
                if isinstance(intent, dict) and open_buys:
                    named_lc = normalize_cancel_target_ids(extract_intent_cancel_order_ids(intent))
                    own = _parse_bool_flag(intent.get("replace_open_orders"), False)
                    bots = _parse_bool_flag(intent.get("cancel_bot_open_orders"), False)
                    may_preempt = self._build_non_ai_cancel_filter(symbol, venue, "BUY", price, confidence, "NORMAL")
                    # Venues that rewrite the client order ID (Hyperliquid, Kraken) identify an AI order by its order ID.
                    known_ai_oids = collect_known_ai_order_ids(all_intents or [], venue=venue, symbol=symbol)
                    for o in open_buys:
                        oid_s = extract_order_id(o, default="") or ""
                        coid_s = extract_client_order_id(o, default="") or ""
                        if not (oid_s or coid_s):
                            continue
                        is_ai = resolve_order_actor(o, known_ai_order_ids=known_ai_oids, venue=venue, symbol=symbol) == "AI"
                        allowed, _, _ = evaluate_order_cancel_policy(
                            o,
                            order_side="BUY",
                            candidate_refs=(oid_s, coid_s),
                            is_ai_order=is_ai,
                            targeted_lc=named_lc or None,
                            allow_ai=bool(named_lc) or own,
                            include_bot_orders=bool(named_lc) or bots,
                            non_ai_cancel_filter=may_preempt,
                        )
                        if allowed:
                            replaced_buys.append(o)
                remaining_open_buys = [o for o in open_buys if not any(o is r for r in replaced_buys)]
            filled_buys = inst.orders("BUY", 86400.0)
            if not isinstance(filled_buys, (list, tuple)):
                logger.warning(
                    "[LLM TRADER] Risk budget unavailable on %s: orders() returned non-sequence (%s)",
                    getattr(inst, "symbol", ""),
                    type(filled_buys).__name__,
                )
                return None
            nav_usd = load_and_evaluate_nav_drawdown(
                self.workspace_dir, now_ts=now_ts, include_live_point=True
            ).get("current_nav_usd")
            return compute_symbol_risk_budget(
                filled_buys,
                remaining_open_buys,
                price,
                nav_usd,
                getattr(self, "risk_budget_nav_pct", DEFAULT_RISK_BUDGET_NAV_PCT),
                replaced_buys=replaced_buys,
            )
        except Exception as budget_err:
            logger.warning("[LLM TRADER] Risk budget unavailable on %s: %s", getattr(inst, "symbol", ""), budget_err)
            return None

    def _build_non_ai_cancel_filter(
        self,
        symbol: str,
        venue: str,
        decision: str,
        price: float,
        confidence: float,
        urgency: str,
    ) -> Optional[Any]:
        """Bot/operator orders are not the AI's to cancel or replace.

        The one exception is a stop-loss: a SELL with ``urgency="HIGH"`` at ``confidence >=
        guard_override_min_confidence`` may cancel bot/operator SELL orders that lock the inventory it needs.
        A BUY, an ordinary SELL and a standalone CANCEL never preempt a non-AI order.
        Returns None outside the two-lane scope (legacy behavior).
        """
        if not self._is_guard_lane_scope(symbol, venue):
            return None
        thr = getattr(self, "guard_override_min_confidence", DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE)
        stop_loss = normalize_side(decision) == "SELL" and urgency == "HIGH" and confidence >= thr

        def _allow(order: Optional[Dict[str, Any]], order_side: str) -> bool:
            return stop_loss and normalize_side(order_side) == "SELL"

        return _allow

    def _load_live_prices_for_scorecard(
        self,
        symbol: str,
        venue: str,
        spot_price: float,
    ) -> Dict[str, float]:
        """Collect local live spot prices for MTM scoring of open AI BUY intents (0 ms, no network)."""
        prices: Dict[str, float] = {}
        try:
            cp_path = resolve_cachedb_filepath(os.path.join(self.cache_dir, CACHE_CURRENT_PRICE_FILENAME))
            if cp_path and cachedb_exists(cp_path, include_previous=True):
                data = read_json_dict(cp_path, default=None, recover_previous=True)
                prices = extract_live_prices_from_cache_payload(data)
        except Exception:
            pass
        if (sp := safe_pos_float(spot_price, default=None)) is not None:
            prices[symbol] = sp
            if venue:
                prices[f"{venue}:{symbol}"] = sp
        return prices

    def _load_price_bars_for_scorecard(
        self,
        intents_data: Sequence[Mapping[str, Any]],
        *,
        now_ts: Optional[float] = None,
    ) -> Optional[Dict[str, List[Any]]]:
        """Load fresh cached 24h 5m OHLC bars for open BUY intents (quote & asset-class isolated)."""
        if not self.cache_dir:
            return None
        syms: set[Tuple[str, str]] = set()
        for it in intents_data:
            if not isinstance(it, Mapping):
                continue
            if extract_intent_side(it) != "BUY":
                continue
            if sym_s := clean_scalar_str(it.get("symbol")):
                ven_s = normalize_venue_name(clean_scalar_str(it.get("venue")) or "")
                syms.add((ven_s, sym_s))
        if not syms:
            return None
        eff_now = resolve_now_ts(now_ts)
        bars_by_sym: Dict[str, List[Any]] = {}
        for ven_s, sym_s in syms:
            if sym_s in bars_by_sym:
                continue
            is_eq = is_equity_venue_or_suffix(sym_s, ven_s)
            raw_cands = cache_symbol_variants(sym_s, quotes=compatible_quote_suffixes(sym_s))
            cands = [sym_s, *(c for c in filter_candidates_by_asset_class(raw_cands, is_equity=is_eq) if c != sym_s)]
            for cand in cands:
                try:
                    p = resolve_cachedb_filepath(os.path.join(self.cache_dir, cache_ohlc_24h_filename(cand)))
                    if not (p and cachedb_exists(p, include_previous=True)):
                        continue
                    doc = read_json_dict(p, default=None, recover_previous=True)
                    pts = doc.get("points") if isinstance(doc, Mapping) else None
                    if not (isinstance(pts, list) and pts):
                        continue
                    # Validate freshness against the actual last bar timestamp (not just file write ts).
                    last_bar_raw = pts[-1][0] if isinstance(pts[-1], (list, tuple)) and pts[-1] else None
                    last_bar_ts = parse_pos_epoch_s(last_bar_raw)
                    if last_bar_ts is None or (eff_now - last_bar_ts) > 3600.0:
                        continue
                    bars_by_sym[sym_s] = pts
                    break
                except Exception:
                    continue
        return bars_by_sym or None

    def _load_tradable_positions_for_scorecard(self) -> Optional[List[Dict[str, Any]]]:
        """Load cached Layer 5 portfolio positions so scorecard skips externally closed BUY lots."""
        try:
            pos_map = load_portfolio_positions_state_dict(getattr(self, "cache_dir", None))
        except Exception:
            return None
        if not isinstance(pos_map, dict) or not pos_map:
            return None
        rows: List[Dict[str, Any]] = []
        for k, v in pos_map.items():
            if not isinstance(k, str) or not k.startswith("pos:") or not isinstance(v, dict):
                continue
            parts = k.split(":", 2)
            p_ven = str(v.get("venue") or (parts[1] if len(parts) >= 2 else "")).strip().lower()
            p_sym = str(v.get("symbol") or (parts[2] if len(parts) >= 3 else "")).strip()
            if not p_sym:
                continue
            row = dict(v)
            row["symbol"] = p_sym
            if p_ven:
                row["venue"] = p_ven
            rows.append(row)
        return rows or None

    @staticmethod
    def _resolve_recent_bot_opposite_fill(
        inst: Any,
        decision: str,
        now_ts: float,
        all_intents: List[Dict[str, Any]],
        window_sec: float = 1800.0,
    ) -> Optional[Dict[str, Any]]:
        """Return the latest opposite-side fill of a bot in the last ``window_sec``.

        Reads the local provider order cache (mock-safe).
        """
        opp = opposite_side(decision)
        if opp not in ("BUY", "SELL"):
            return None
        prov = getattr(inst, "_provider", None)
        raw_orders = None
        # get_trade_orders keeps the order and client ids that tell who traded; get_orders may return compact rows.
        for fetch_name, fetch_args in (
            ("get_trade_orders", (opp, inst.symbol, window_sec)),
            ("get_orders", (inst.symbol, opp, window_sec)),
        ):
            fetch_fn = getattr(prov, fetch_name, None) if prov is not None else None
            if not callable(fetch_fn):
                continue
            try:
                raw_orders = fetch_fn(*fetch_args)
            except Exception:
                raw_orders = None
            if isinstance(raw_orders, list) and raw_orders:
                break
        if not isinstance(raw_orders, list) or not raw_orders:
            return None
        inst_venue = getattr(inst, "provider_name", None)
        known_ai_oids = collect_known_ai_order_ids(all_intents, venue=inst_venue, symbol=inst.symbol)
        latest: Optional[Dict[str, Any]] = None
        for ord_item in raw_orders:
            if not isinstance(ord_item, dict):
                continue
            # Ignore synthetic fallback placeholders (e.g. T212 averagePrice position fallback with no order/client ID)
            if not extract_order_id(ord_item, default="") and not extract_client_order_id(ord_item, default=""):
                continue
            ord_st = clean_upper_scalar(ord_item.get("status")) or ""
            if is_non_fill_order_status(ord_st) or is_isolated_owner_row(ord_item):
                continue
            actor = resolve_order_actor(ord_item, known_ai_order_ids=known_ai_oids, venue=inst_venue, symbol=inst.symbol)
            if actor != "BOT":
                continue
            ts_s = extract_timestamp_s(ord_item, default=0.0) or 0.0
            px_f = extract_order_price(ord_item, default=0.0) or 0.0
            if ts_s <= 0.0 or ts_s > now_ts + 60.0 or px_f <= 0.0:
                continue
            if latest is not None and ts_s <= latest["ts"]:
                continue
            latest = {"ts": ts_s, "price": px_f, "side": opp, "actor": actor}
        return latest

    def _clamp_notional_to_wallet_balance(
        self,
        inst: Any,
        decision: str,
        price: float,
        desired_usd: float,
    ) -> Tuple[bool, float, str]:
        """Clamp desired USD notional to real spot wallet liquidity via unified SSOT in providers.quantity."""
        cycle_caps = getattr(self, "_cycle_quote_caps", None)
        if isinstance(cycle_caps, dict) and str(decision or "").strip().upper() == "BUY":
            max_q: Optional[float] = None
            if (q_key := self._resolve_cycle_quote_key(inst)) is not None and q_key in cycle_caps:
                freed_q = safe_nonneg_float(getattr(self, "_active_intent_freed_buy_quote", 0.0), default=0.0) or 0.0
                max_q = cycle_caps[q_key] + freed_q
            bal_info: Dict[str, Any] = {}
            res = clamp_notional_to_wallet_balance(
                inst,
                decision,
                price,
                desired_usd,
                min_notional_usd=self.min_notional_usd,
                max_quote_balance=max_q,
                effective_balance_out=bal_info,
            )
            self._last_cycle_clamp_balance = bal_info if bal_info else None
            return res
        return clamp_notional_to_wallet_balance(
            inst,
            decision,
            price,
            desired_usd,
            min_notional_usd=self.min_notional_usd,
        )

    def _resolve_tokenized_equity_cost_basis(
        self, venue: str, symbol: str, *, now_ts: Optional[float] = None
    ) -> Optional[float]:
        """Resolve active unit cost basis for a tokenized equity from trade-cache fills, falling back to venue cycle state or config."""
        ven = normalize_venue_name(venue) or ""
        caps = venue_capabilities(ven)
        if not ven or not caps.runtime_state_dir:
            return None
        state_dir = resolve_venue_runtime_dir(ven, workspace_dir=self.workspace_dir, cache_dir=self.cache_dir)
        ident = resolve_symbol_identity(symbol, venue=ven)
        wire_sym = ident.wire_symbol or ident.display_symbol or str(symbol or "").strip()
        cand_syms = tuple(dict.fromkeys((wire_sym, str(symbol or "").strip(), wire_sym.upper())))
        if resolve_kraken_tokenized_pair(wire_sym)[1] and self.cache_dir:
            for cand_sym in cand_syms:
                if not cand_sym:
                    continue
                cache_pos = resolve_kraken_trade_cache_position(cand_sym, self.cache_dir, now_ts=now_ts)
                if (
                    isinstance(cache_pos, dict)
                    and (safe_nonneg_float(cache_pos.get("net_fills_qty"), default=0.0) or 0.0) > 1e-6
                    and (cache_px := safe_pos_float(cache_pos.get("avg_cost_px"), default=None)) is not None
                ):
                    return cache_px
        for cand_sym in cand_syms:
            if not cand_sym:
                continue
            st_path = os.path.join(state_dir, cycle_state_filename(cand_sym, preserve_case=True))
            if cachedb_exists(st_path, include_previous=True):
                st_data = read_json_dict(st_path, default={}, recover_previous=True)
                qty_f = safe_nonneg_float(st_data.get("qty"), default=0.0) or 0.0
                cost_f = first_pos_float(st_data.get("cost_usd"), st_data.get("cost"), default=0.0) or 0.0
                if qty_f > 1e-6:
                    px_v = first_pos_float(
                        (cost_f / qty_f) if cost_f > 0.0 else None,
                        st_data.get("entry_price"),
                        st_data.get("last_buy_price"),
                    )
                    if px_v is not None:
                        return px_v
        cfg_dir = os.path.join(self.workspace_dir, caps.code_dir) if (self.workspace_dir and caps.code_dir) else state_dir
        cfg_map = load_key_value_conf(cfg_dir, root_dir=cfg_dir)
        for raw_spec in split_csv(cfg_map.get("xstock_active_pairs") or ""):
            raw_p, _, raw_c = raw_spec.partition(":")
            norm_p = resolve_kraken_tokenized_pair(raw_p.strip())[0] if raw_p.strip() else ""
            if norm_p and norm_p.upper() == wire_sym.upper():
                if (cfg_px := safe_pos_float(raw_c, default=None)) is not None:
                    return cfg_px
        return None

    def _load_long_horizon_record(self, symbol: str) -> Optional[Dict[str, Any]]:
        """The symbol's record of ``long_horizon_collect.json`` (52-week bounds, daily range); None when absent."""
        if not self.cache_dir:
            return None
        lh_path = resolve_cachedb_filepath(os.path.join(self.cache_dir, CACHE_LONG_HORIZON_FILENAME))
        return load_long_horizon_record(symbol, str(lh_path))

    def _resolve_hold_bias_cost_px(
        self, inst: Any, venue: str, symbol: str, price: float, now_ts: float, notional_usd: Optional[float] = None
    ) -> Optional[float]:
        """The cost a hold-bias SELL is measured against: inside the two-lane scope the reference of the profit
        gate for an order of ``notional_usd`` (the dearest lot it would close), elsewhere the position's cost
        basis. None when it cannot be read."""
        try:
            if self._is_guard_lane_scope(symbol, venue):
                return inst.profit_reference_px("SELL", price, qty=_notional_qty(notional_usd, price))
            return self._resolve_tokenized_equity_cost_basis(venue, symbol, now_ts=now_ts)
        except Exception as cost_err:
            logger.warning("[LLM TRADER] Hold-bias cost unavailable on %s: %s", symbol, cost_err)
            return None

    def _hold_bias_verdict(
        self, symbol: str, venue: str, price: float, cost_px: Optional[float], lh_rec: Mapping[str, Any]
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """``evaluate_ai_hold_bias_sell_guard`` for a by=AI SELL of ``symbol`` at ``price`` against ``cost_px``,
        with the daily range of its long-horizon record ``lh_rec``."""
        return evaluate_ai_hold_bias_sell_guard(
            symbol=symbol,
            venue=venue,
            price=price,
            cost_px=cost_px,
            adr_pct=lh_rec.get("adr_7d_pct"),
            recent_high_px=lh_rec.get("high_2d"),
            profit_adr_mult=self.hold_bias_profit_adr_mult,
            fall_adr_mult=self.hold_bias_fall_adr_mult,
            firm=clean_symbol_key(symbol) in self.hold_bias_firm_symbols,
        )

    def _resolve_symbol_52w_bounds_and_cost(
        self, venue: str, symbol: str
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Read cached 52-week bounds from ``long_horizon_collect.json`` and optional cycle cost basis."""
        rec = self._load_long_horizon_record(symbol)
        if rec is None:
            return None, None, None
        sym_raw = str(symbol or "").strip()
        sym_u = sym_raw.upper()
        lo_52 = safe_pos_float(rec.get("low_52w"), default=None)
        hi_52 = safe_pos_float(rec.get("high_52w"), default=None)
        if lo_52 is None or hi_52 is None or hi_52 <= lo_52:
            return None, None, None

        cost_px: Optional[float] = None
        ven = normalize_venue_name(venue) or ""
        if ven and self.workspace_dir:
            state_dir = resolve_venue_runtime_dir(ven, workspace_dir=self.workspace_dir, cache_dir=self.cache_dir)
            for cand in dict.fromkeys((sym_raw, sym_u)):
                if not cand:
                    continue
                st_path = os.path.join(state_dir, cycle_state_filename(cand, preserve_case=True))
                if cachedb_exists(st_path, include_previous=True):
                    st_data = read_json_dict(st_path, default={}, recover_previous=True)
                    qty_f = safe_nonneg_float(st_data.get("qty"), default=0.0) or 0.0
                    cost_f = first_pos_float(st_data.get("cost_usd"), st_data.get("cost"), default=0.0) or 0.0
                    if qty_f > 1e-6:
                        cost_px = first_pos_float(
                            (cost_f / qty_f) if cost_f > 0.0 else None,
                            st_data.get("avg_cost_px"),
                            st_data.get("avg_cost"),
                            st_data.get("entry_price"),
                        )
                        if cost_px is not None:
                            break
        return lo_52, hi_52, cost_px

    def _dispatch_notify(self, title: str, body: str, symbol: str) -> bool:
        """Dispatches an alert notification via notify_engine."""
        if not self.notify_enabled:
            return False

        try:
            _ntfyapi.notify(
                title=title,
                body=body,
                source="llm_trader",
                symbol=symbol,
            )
            return True
        except Exception as e:
            logger.debug("Failed notifying via notify_engine: %s", e)
            return False

    def _manual_buy_step_pct(self, venue: str, symbol: str, last_side: Any) -> float:
        """How far under the last fill of a SELL-only position its BUY alert is due, in percent.

        Under a SELL the venue profit margin: the line the BUY profit gate draws under a sale for every bot.
        Under a BUY, and under a high since the last fill, a hold-bias symbol waits for the floor of a by=AI
        sale over the cost (``hold_bias_profit_adr_mult`` x its mean daily range) when that is more, so an
        ordinary day is no alert. As for the sellers' margin, an unknown range leaves the venue margin.
        """
        margin = get_margin_cfg(venue)
        if normalize_side(last_side) != "BUY" or clean_symbol_key(symbol) not in self.hold_bias_symbols:
            return margin
        adr = safe_pos_float((self._load_long_horizon_record(symbol) or {}).get("adr_7d_pct"), default=None)
        return margin if adr is None else max(margin, self.hold_bias_profit_adr_mult * adr)

    def _manual_buy_peak(self, symbol: str, fill_ts_ms: int) -> Optional[Tuple[float, int]]:
        """``(price, ts_ms)`` of the highest hourly bar opened since the fill at ``fill_ts_ms``; None when unknown."""
        if not self.cache_dir or fill_ts_ms <= 0:
            return None
        bars = [b for b in load_ohlc_archive_bars(self.cache_dir, symbol, timeframe="1h") if b[0] >= fill_ts_ms]
        top = max(bars, key=lambda bar: bar[2], default=None)
        return None if top is None else (top[2], safe_nonneg_int(top[0], default=0))

    def dispatch_manual_buy_alerts(self, portfolio_summary: Any, *, now_ts: Optional[float] = None) -> List[str]:
        """Email the owner every BUY alert the SELL-only positions of a portfolio snapshot owe; returns the titles.

        Under the last fill of a position ``evaluate_manual_buy_alert`` decides, over it
        ``evaluate_manual_buy_peak_alert`` with the high since that fill, each with its step
        (``_manual_buy_step_pct``) and no venue call. The last alert of each kind is kept per position in
        ``manual_buy_alert_state.json`` (``<venue>:<symbol>`` and ``<venue>:<symbol>:peak``): the next cycles stay
        silent until the price falls a further step or a newer fill or a higher peak replaces the reference. A
        price back over the fill drops the alert kept under it, so the next fall starts over.
        """
        summary = portfolio_summary if isinstance(portfolio_summary, Mapping) else {}
        if not self.notify_enabled:
            return []
        recent_orders = summary.get("recent_orders") if isinstance(summary.get("recent_orders"), Mapping) else {}
        rows: Dict[str, Tuple[Mapping[str, Any], float, Optional[Tuple[float, int]], float]] = {}
        for pos in summary.get("tradable_positions") or ():
            if (ref := manual_buy_reference(pos)) is None:
                continue
            venue, symbol, px, side, fill_px, fill_ts_ms = ref
            steps = {s: self._manual_buy_step_pct(venue, symbol, s) for s in ("BUY", "SELL")}
            peak = self._manual_buy_peak(symbol, fill_ts_ms) if px > fill_px else None
            rows[f"{venue}:{symbol}"] = (pos, steps[side], peak, steps["BUY"])

        def _due_alert(key: str, alerts: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
            pos, fill_step, peak, peak_step = rows[key]
            return evaluate_manual_buy_alert(
                pos, margin_pct=fill_step, prior_alert=alerts.get(key)
            ) or evaluate_manual_buy_peak_alert(
                pos, peak=peak, margin_pct=peak_step, prior_alert=alerts.get(f"{key}:peak")
            )

        # The state is opened only when it can matter: a position under its first line, or alerts kept.
        if not any(_due_alert(key, {}) for key in rows) and not ManualBuyAlertStateStore.has_disk_file(
            ManualBuyAlertStateStore.resolve_path(self.cache_dir)
        ):
            return []
        titles: List[str] = []

        def _time_tag(ts_ms: int) -> Optional[str]:
            return _ntfyapi.AlertNotifier.format_human_readable_time(ts_ms / 1000.0, fmt="%m-%d %H:%M") if ts_ms else None

        def _email_due_alerts(alerts: Dict[str, Any]) -> None:
            for key, (pos, *_) in rows.items():
                if is_manual_buy_alert_rearmed(pos, alerts.get(key)):
                    del alerts[key]
                alert = _due_alert(key, alerts)
                if alert is None:
                    continue
                venue, symbol, px, side, fill_px, fill_ts_ms = manual_buy_reference(pos)
                ref_side, next_px = alert["ref_side"], alert["next_alert_px"]
                if ref_side == "PEAK" and next_px <= fill_px:  # Under the fill its own first line comes before.
                    next_px = fill_px * (1.0 - rows[key][1] / 100.0)
                fills = recent_orders.get(key) or recent_orders.get(symbol)
                last_fill = fills.get(f"last_{side.lower()}") if isinstance(fills, Mapping) else None
                last_fill = last_fill if isinstance(last_fill, Mapping) else {}
                fill_tag = ", ".join(t for t in (clean_scalar_str(last_fill.get("actor")), _time_tag(fill_ts_ms)) if t)
                fill_s = f"the last {side} at {format_notify_price(fill_px, comma=False)}" + (
                    f" ({fill_tag})" if fill_tag else ""
                )
                reference = (
                    [
                        f"{alert['drop_pct']:.2f}% under the high at {format_notify_price(alert['ref_px'], comma=False)}"
                        f" ({_time_tag(alert['ref_ts_ms'])})",
                        f"{(px / fill_px - 1.0) * 100.0:.2f}% over {fill_s}",
                    ]
                    if ref_side == "PEAK"
                    else [f"{alert['drop_pct']:.2f}% under {fill_s}"]
                )
                title, body = _ntfyapi.format_trade_notification(
                    "MANUAL",
                    "BUY",
                    symbol,
                    alert["price"],
                    # Under a sale the quantity to buy back is the one sold; any other size is the owner's call.
                    safe_pos_float(last_fill.get("qty"), default=0.0) if ref_side == "SELL" else 0.0,
                    None,
                    venue=venue,
                    owner="ai_executor",
                    detail=[
                        *reference,
                        f"the {venue} API cannot BUY this pair: buy it by hand in the app",
                        f"free {clean_scalar_str(pos.get('quote')) or 'quote'}: "
                        f"{safe_nonneg_float(pos.get('free_quote'), default=0.0):.2f}",
                        f"next alert at {format_notify_price(round(next_px, 2), comma=False)}",
                    ],
                )
                _ntfyapi.notify(title=title, body=body, source="llm_trader", symbol=symbol, email=True)
                logger.info("[LLM TRADER] Manual BUY alert sent: %s | %s", title, body)
                alerts[f"{key}:peak" if ref_side == "PEAK" else key] = {
                    f"{ref_side.lower()}_ts_ms": alert["ref_ts_ms"],
                    f"{ref_side.lower()}_px": alert["ref_px"],
                    "alert_px": alert["price"],
                    "alert_ts": round(resolve_now_ts(now_ts), 3),
                }
                titles.append(title)

        ManualBuyAlertStateStore.update_locked(self.cache_dir, _email_due_alerts)
        return titles

    @staticmethod
    def _rollback_canceled_orders(
        inst: Any,
        intent: Dict[str, Any],
        canceled_order_snapshots: List[Dict[str, Any]],
        *,
        reason: str,
    ) -> None:
        if not canceled_order_snapshots:
            return
        restored_out: List[Dict[str, Any]] = []
        restored = restore_cancelled_instrument_orders(
            inst,
            canceled_order_snapshots,
            bypass_guards=AUTONOMOUS_BYPASS_GUARDS,
            log_fn=logger.warning,
            reason=reason,
            restored_orders_out=restored_out,
        )
        if restored > 0:
            intent["restored_prior_open_orders"] = restored
            ai_ids: List[str] = list(intent.get("restored_ai_order_ids") or [])
            for item in restored_out:
                if isinstance(item, dict) and item.get("actor") == "AI":
                    for k in ("order_id", "client_order_id"):
                        if (cid := clean_order_id(item.get(k))) and cid not in ai_ids:
                            ai_ids.append(cid)
            if ai_ids:
                intent["restored_ai_order_ids"] = ai_ids

    @staticmethod
    def _abort_on_cancel_failure(
        inst: Any,
        intent: Dict[str, Any],
        *,
        decision: str,
        failed_order_ids: List[str],
        scan_errors: List[str],
        now_ts: float,
    ) -> Dict[str, Any]:
        """Stop order replacement when canceling any targeted prior open order fails or cannot be verified."""
        sym_lbl = str(getattr(inst, "symbol", "") or intent.get("symbol") or "")
        if failed_order_ids:
            intent["failed_cancel_order_ids"] = list(failed_order_ids)
            reason = f"cancel_prior_open_order_failed:{','.join(failed_order_ids)}"
        else:
            reason = f"open_orders_scan_failed:{scan_errors[0] if scan_errors else 'unknown'}"
        logger.warning(
            "[LLM TRADER \u00b7 ENFORCE] Aborting replacement %s %s: %s",
            decision, sym_lbl, reason,
        )
        intent["status"] = "FAILED"
        hist_entry: Dict[str, Any] = {
            "ts": now_ts,
            "action": "CANCEL_PRIOR_ORDER_FAILED",
            "reason": reason,
        }
        if failed_order_ids:
            hist_entry["failed_order_ids"] = list(failed_order_ids)
        if scan_errors:
            hist_entry["scan_errors"] = list(scan_errors)
        append_intent_history(intent, hist_entry)
        return intent

    def _cancel_prior_orders_or_abort(
        self,
        inst: Any,
        intent: Optional[Dict[str, Any]] = None,
        *,
        intent_id: str = "",
        decision: str = "",
        now_ts: float = 0.0,
        canceled_order_snapshots: Optional[List[Dict[str, Any]]] = None,
        rollback_reason: str = "",
        include_bot_orders: bool = False,
        only_bot_orders: bool = False,
        any_side: bool = False,
        exclude_order_ids: Optional[set[str]] = None,
        target_order_ids: Optional[List[str]] = None,
        verify_not_filled: bool = False,
        extra_intent_key: Optional[str] = None,
        intents: Optional[List[Dict[str, Any]]] = None,
        failed_ids_out: Optional[List[str]] = None,
        scan_errors_out: Optional[List[str]] = None,
        non_ai_cancel_filter: Optional[Any] = None,
        denied_ids_out: Optional[List[str]] = None,
    ) -> Tuple[bool, List[str]]:
        if intent is not None:
            cache_ok, cache_reason = ensure_submit_account_cache_ready(inst, side=decision)
            if not cache_ok:
                sym_lbl = str(getattr(inst, "symbol", "") or intent.get("symbol") or "")
                if canceled_order_snapshots:
                    self._rollback_canceled_orders(
                        inst,
                        intent,
                        list(canceled_order_snapshots),
                        reason=f"intent {intent_id} {cache_reason}",
                    )
                    canceled_order_snapshots.clear()
                logger.warning(
                    "[LLM TRADER \u00b7 ENFORCE] Aborting pre-submit cancel for %s %s: %s (keeping prior open orders active)",
                    decision,
                    sym_lbl,
                    cache_reason,
                )
                intent["status"] = "FAILED"
                append_intent_history(intent, {
                    "ts": now_ts,
                    "action": "FAILED",
                    "reason": cache_reason,
                    "category": "refused_pre_submit",
                })
                return False, []
        failed_ids: List[str] = []
        scan_errors: List[str] = []
        denied_ids: List[str] = []
        snap_start = len(canceled_order_snapshots) if canceled_order_snapshots is not None else 0
        canceled_ids = cancel_existing_ai_open_orders(
            inst,
            decision,
            log=logger,
            intents=intents if intents is not None else self.load_all_intents(),
            include_bot_orders=include_bot_orders,
            only_bot_orders=only_bot_orders,
            any_side=any_side,
            exclude_order_ids=exclude_order_ids or None,
            target_order_ids=target_order_ids or None,
            verify_not_filled=verify_not_filled,
            failed_order_ids=failed_ids,
            scan_errors=scan_errors,
            canceled_orders_out=canceled_order_snapshots,
            non_ai_cancel_filter=non_ai_cancel_filter,
            denied_order_ids=denied_ids,
        )
        if failed_ids_out is not None and failed_ids:
            failed_ids_out.extend(failed_ids)
        if scan_errors_out is not None and scan_errors:
            scan_errors_out.extend(scan_errors)
        if denied_ids_out is not None and denied_ids:
            denied_ids_out.extend(denied_ids)
        if denied_ids:
            logger.info(
                "[INTENT GATEWAY] Kept %d bot/operator order(s) on %s: replacing one needs a better same-side AI order.",
                len(denied_ids), getattr(inst, "symbol", ""),
            )
        if intent is None:
            return not (failed_ids or scan_errors), canceled_ids
        if denied_ids:
            intent["bot_cancel_denied"] = sorted(set(list(intent.get("bot_cancel_denied") or []) + denied_ids))
        # Journal every preempted bot/operator order with its price so the veto can be scored later.
        replaced = [
            {
                "order_id": extract_order_id(snap, default=""),
                "side": normalize_side(extract_order_side(snap)) or "",
                "price": extract_order_price(snap, default=0.0) or 0.0,
                "qty": extract_order_qty(snap, default=0.0) or 0.0,
            }
            for snap in (canceled_order_snapshots or [])[snap_start:]
            if isinstance(snap, dict) and snap.get("actor") != "AI"
        ]
        if replaced:
            intent["replaced_orders"] = list(intent.get("replaced_orders") or []) + replaced
        if canceled_ids:
            prior_c = list(intent.get("canceled_prior_open_orders") or [])
            for cid in canceled_ids:
                if cid not in prior_c:
                    prior_c.append(cid)
            intent["canceled_prior_open_orders"] = prior_c
            if extra_intent_key:
                new_snaps = (canceled_order_snapshots or [])[-len(canceled_ids):]
                bot_cids = (
                    [
                        cid
                        for cid, snap in zip(canceled_ids, new_snaps)
                        if isinstance(snap, dict) and snap.get("actor") != "AI"
                    ]
                    if new_snaps
                    else list(canceled_ids)
                )
                if bot_cids:
                    intent[extra_intent_key] = bot_cids
        if failed_ids or scan_errors:
            self._rollback_canceled_orders(
                inst,
                intent,
                canceled_order_snapshots or [],
                reason=f"intent {intent_id} {rollback_reason}",
            )
            self._abort_on_cancel_failure(
                inst,
                intent,
                decision=decision,
                failed_order_ids=failed_ids,
                scan_errors=scan_errors,
                now_ts=now_ts,
            )
            return False, canceled_ids
        return True, canceled_ids

    @staticmethod
    def _record_duplicate_open_order_skip(
        inst: Any,
        intent: Dict[str, Any],
        *,
        decision: str,
        price: float,
        effective_usd: float,
        dup_oid: str,
        now_ts: float,
    ) -> Dict[str, Any]:
        logger.info(
            "[LLM TRADER \u00b7 ENFORCE] Skipping duplicate %s LIMIT %s @ $%.4f ($%.2f); identical AI order %s is already open.",
            decision, inst.symbol, price, effective_usd, dup_oid,
        )
        intent["status"] = "SKIPPED_DUPLICATE_OPEN_ORDER"
        intent["duplicate_of_order_id"] = dup_oid
        append_intent_history(intent, {
            "ts": now_ts,
            "action": "SKIPPED_DUPLICATE_OPEN_ORDER",
            "duplicate_of_order_id": dup_oid,
            "price": price,
            "notional_usd": effective_usd,
        })
        return intent

    def _block_by_circuit_breaker(
        self,
        inst: Any,
        intent: Dict[str, Any],
        *,
        mode: str,
        decision: str,
        price: float,
        effective_usd: float,
        confidence: float,
        thesis: str,
        trade_tag: str,
        now_ts: float,
        is_limit: bool,
        reason_str: str,
        metrics_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        cb_qty = effective_usd / price if (effective_usd > 0.0 and price > 0.0) else 0.0
        if mode == "shadow":
            return record_shadow_intent_observation(
                inst,
                intent,
                decision=decision,
                target_qty=cb_qty,
                price=price,
                effective_usd=effective_usd,
                confidence=confidence,
                guard_allowed=False,
                guard_reason=reason_str,
                thesis=thesis,
                trade_tag=trade_tag,
                now_ts=now_ts,
                is_limit=is_limit,
                dispatch_notify_fn=self._dispatch_notify,
                log=logger,
            )
        logger.warning(
            "[LLM TRADER \u00b7 ENFORCE] AI circuit-breaker blocked %s %s: %s",
            decision, inst.symbol, reason_str,
        )
        _ntfyapi.emit_trade_notification(
            self._dispatch_notify,
            "BLOCKED",
            decision,
            inst.symbol,
            format_notify_price(price, comma=False),
            cb_qty,
            effective_usd,
            venue=inst.provider_name,
            owner=trade_tag,
            detail=("LIMIT" if is_limit else "MARKET", f"Reason: {reason_str}"),
            thesis=thesis,
            notify_kwargs={"symbol": inst.symbol},
        )
        intent["status"] = "REJECTED_AI_CIRCUIT_BREAKER"
        intent["circuit_breaker_reason"] = reason_str
        intent["circuit_breaker_metrics"] = metrics_dict
        append_intent_history(intent, {
            "ts": now_ts,
            "action": "REJECTED_AI_CIRCUIT_BREAKER",
            "reason": reason_str,
            **metrics_dict,
        })
        return intent

    def _resolve_live_round_trip_fee_bps(
        self,
        venue: str,
        symbol: str,
        *,
        is_limit: bool,
        now_ts: float,
    ) -> Optional[float]:
        """Resolve live persisted round-trip (2x leg) fee bps when fresh fee state exists; else None."""
        cache_dir = getattr(self, "cache_dir", "")
        if not cache_dir:
            return None
        spec = read_persisted_venue_fee_spec(venue, symbol, cache_dir=cache_dir, now_ts=now_ts)
        if not isinstance(spec, dict) or not spec:
            return None
        leg_key = "maker_fee_bps" if is_limit else "taker_fee_bps"
        leg_bps = safe_nonneg_float(spec.get(leg_key), default=None)
        return round(2.0 * leg_bps, 4) if leg_bps is not None else None

    def _evaluate_ai_circuit_breakers_and_survival(
        self,
        inst: Any,
        intent: Dict[str, Any],
        all_intents: List[Dict[str, Any]],
        *,
        mode: str,
        decision: str,
        symbol: str,
        venue: str,
        price: float,
        effective_usd: float,
        confidence: float,
        thesis: str,
        trade_tag: str,
        now_ts: float,
        is_limit: bool,
        reclaim_confirmed: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """Run AI circuit-breaker, anti-ping-pong guard, and 48h scorecard; return (short_circuit_intent, updated_usd)."""
        cb_allowed, cb_usd, cb_reason, cb_metrics = evaluate_ai_intent_circuit_breaker(
            intent,
            all_intents,
            decision=decision,
            symbol=symbol,
            venue=venue,
            price=price,
            effective_usd=effective_usd,
            min_notional_usd=self.min_notional_usd,
            now_ts=now_ts,
            max_daily_buys_per_symbol=getattr(self, "max_daily_buys_per_symbol", DEFAULT_MAX_DAILY_BUYS_PER_SYMBOL),
            max_hourly_replaces_per_symbol=getattr(self, "max_hourly_replaces_per_symbol", DEFAULT_MAX_HOURLY_REPLACES_PER_SYMBOL),
            replace_min_price_delta_pct=getattr(self, "replace_min_price_delta_pct", DEFAULT_REPLACE_MIN_PRICE_DELTA_PCT),
            max_daily_buy_notional_usd=getattr(self, "max_daily_buy_notional_usd", DEFAULT_MAX_DAILY_BUY_NOTIONAL_USD),
        )
        def _block(reason_str: str, metrics_dict: Any):
            return (
                self._block_by_circuit_breaker(
                    inst, intent, mode=mode, decision=decision, price=price, effective_usd=effective_usd,
                    confidence=confidence, thesis=thesis, trade_tag=trade_tag, now_ts=now_ts,
                    is_limit=is_limit, reason_str=reason_str, metrics_dict=metrics_dict,
                ),
                effective_usd,
            )

        def _downgrade_shadow(guard_reason: str, intent_flag: str, guard_label: str):
            intent[intent_flag] = guard_reason
            shadow_qty = effective_usd / price if (effective_usd > 0.0 and price > 0.0) else 0.0
            logger.warning(
                "[LLM TRADER] Downgrading BUY %s to shadow via %s: %s",
                inst.symbol, guard_label, guard_reason,
            )
            return (
                record_shadow_intent_observation(
                    inst,
                    intent,
                    decision=decision,
                    target_qty=shadow_qty,
                    price=price,
                    effective_usd=effective_usd,
                    confidence=confidence,
                    guard_allowed=False,
                    guard_reason=guard_reason,
                    thesis=thesis,
                    trade_tag=trade_tag,
                    now_ts=now_ts,
                    is_limit=is_limit,
                    dispatch_notify_fn=self._dispatch_notify,
                    log=logger,
                ),
                effective_usd,
            )

        if cb_allowed and cb_reason and cb_usd < effective_usd:
            logger.info(
                "[LLM TRADER] Clamped %s %s notional from $%.2f to $%.2f (%s).",
                decision, inst.symbol, effective_usd, cb_usd, cb_reason,
            )
            effective_usd = cb_usd
            intent["circuit_breaker_clamped"] = cb_reason
        elif not cb_allowed:
            return _block(cb_reason, cb_metrics)

        live_rt_fee_bps = self._resolve_live_round_trip_fee_bps(
            venue, symbol, is_limit=is_limit, now_ts=now_ts
        )
        ev_allowed, ev_reason, ev_metrics = evaluate_ai_target_ev_guard(
            intent,
            decision=decision,
            symbol=symbol,
            venue=venue,
            price=price,
            target_ev_fee_mult=getattr(self, "target_ev_fee_mult", DEFAULT_TARGET_EV_FEE_MULT),
            min_target_rr=getattr(self, "min_target_rr", DEFAULT_MIN_TARGET_RR),
            round_trip_fee_bps=live_rt_fee_bps,
            require_buy_plan=bool(decision == "BUY" and self._is_guard_lane_scope(symbol, venue)),
        )
        if not ev_allowed:
            return _block(ev_reason, ev_metrics)

        if (
            decision == "SELL"
            and ProviderVenueMetadataMixin.supports_tokenized_assets(venue)
            and resolve_symbol_identity(symbol, venue=venue).is_tokenized_equity
        ):
            tok_cost_px = self._resolve_tokenized_equity_cost_basis(venue, symbol, now_ts=now_ts)
            xs_allowed, xs_reason, xs_metrics = evaluate_ai_tokenized_equity_sell_guard(
                intent,
                all_intents,
                decision=decision,
                symbol=symbol,
                venue=venue,
                price=price,
                confidence=confidence,
                now_ts=now_ts,
                cost_basis_px=tok_cost_px,
                min_profit_pct=getattr(self, "xstock_sell_min_profit_pct", DEFAULT_XSTOCK_SELL_MIN_PROFIT_PCT),
                min_target_drop_pct=getattr(self, "xstock_sell_min_target_drop_pct", DEFAULT_XSTOCK_SELL_MIN_TARGET_DROP_PCT),
                min_confidence=getattr(self, "xstock_sell_min_confidence", DEFAULT_XSTOCK_SELL_MIN_CONFIDENCE),
                cooldown_hours=getattr(self, "xstock_sell_cooldown_hours", DEFAULT_XSTOCK_SELL_COOLDOWN_HOURS),
                crash_min_target_drop_pct=getattr(
                    self,
                    "xstock_sell_crash_min_target_drop_pct",
                    DEFAULT_XSTOCK_SELL_CRASH_MIN_TARGET_DROP_PCT,
                ),
                crash_min_confidence=getattr(
                    self,
                    "xstock_sell_crash_min_confidence",
                    DEFAULT_XSTOCK_SELL_CRASH_MIN_CONFIDENCE,
                ),
            )
            if not xs_allowed:
                return _block(xs_reason, xs_metrics)

        live_spot_px = self._resolve_live_spot_px(inst, price, is_limit)

        if decision == "SELL" and clean_symbol_key(symbol) in self.hold_bias_symbols:
            hb_allowed, hb_reason, hb_metrics = self._hold_bias_verdict(
                symbol,
                venue,
                max(price, live_spot_px),  # What the sale would execute at, as the lanes judge it.
                self._resolve_hold_bias_cost_px(inst, venue, symbol, price, now_ts, effective_usd),
                self._load_long_horizon_record(symbol) or {},
            )
            if not hb_allowed:
                # The order reaches a lot under the floor: it is cut to the lots that clear it, as the lot rule
                # cuts (the `sell_lots` legend of the prompt says so), and refused only when too little is left.
                keep_usd = self._hold_bias_keep_usd(inst, symbol, venue, max(price, live_spot_px), price)
                if keep_usd < self.min_notional_usd:
                    return _block(hb_reason, hb_metrics)
                logger.info(
                    "[LLM TRADER] Clamped SELL %s notional from $%.2f to $%.2f (%s).",
                    inst.symbol, effective_usd, keep_usd, hb_reason,
                )
                effective_usd, intent["hold_bias_clamped"] = min(effective_usd, keep_usd), hb_reason

        lanes_on = self._is_guard_lane_scope(symbol, venue)
        budget_on = self._is_risk_budget_enabled(decision, symbol, venue)
        if decision == "BUY" and lanes_on:
            size_ok, size_reason, size_scale = check_external_order_guards(
                symbol, decision, price, venue=venue, now=now_ts, only_guards=AI_BUY_SIZE_GUARDS
            )
            if not size_ok:
                return _block(size_reason, {})
            if size_scale < 1.0:
                scaled_usd = max(effective_usd * size_scale, min(effective_usd, self.min_notional_usd))
                logger.info(
                    "[LLM TRADER] Scaled %s %s notional from $%.2f to $%.2f (%s).",
                    decision, inst.symbol, effective_usd, scaled_usd, size_reason,
                )
                effective_usd = scaled_usd
                intent["size_guard_scaled"] = size_reason
        lots_on = decision == "SELL" and self._is_sell_lot_scope(symbol, venue)
        if lanes_on or lots_on or budget_on:
            gate_reason = (
                self._probe_ai_entry_gates(inst, decision, price, live_spot_px, effective_usd)
                if lanes_on or lots_on
                else None
            )
            # gate_unavailable (the gate probe raised on a history/read error) is scoped too: with the profit
            # gate unreadable, in_profit_qty stays 0, so only the AI's own confirmed-stop lots may sell and
            # operator/bot/xStock lots are held. A failed read never lets an unjudged loss sale through.
            if lots_on and gate_reason in (None, "profit_guard", "profit_below_margin", "gate_unavailable"):
                scope_ok, scope_usd, scope_reason, scope_metrics, gate_reason = self._resolve_ai_sell_lot_scope(
                    inst, symbol, venue, price, live_spot_px, effective_usd, gate_reason, all_intents, now_ts, intent
                )
                if not scope_ok:
                    return _block(scope_reason, scope_metrics)
                if scope_usd < effective_usd:
                    logger.info(
                        "[LLM TRADER] Clamped %s %s notional from $%.2f to $%.2f (%s).",
                        decision, inst.symbol, effective_usd, scope_usd, scope_reason,
                    )
                    effective_usd = scope_usd
                    intent["lot_scope_clamped"] = scope_reason
            lane_ok, lane_usd, lane_reason, lane_metrics = evaluate_ai_guard_lane(
                decision=decision,
                symbol=symbol,
                venue=venue,
                confidence=confidence,
                gate_reason=gate_reason,
                gate_pass_px=self._probe_ai_gate_pass_price(
                    inst, decision, price, live_spot_px, gate_reason, effective_usd
                ),
                effective_usd=effective_usd,
                min_notional_usd=self.min_notional_usd,
                override_min_confidence=(
                    getattr(self, "guard_override_min_confidence", DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE)
                    if lanes_on
                    else 0.0
                ),
                risk_budget=(
                    self._resolve_symbol_risk_budget(
                        inst, price, now_ts, intent=intent, symbol=symbol, venue=venue, confidence=confidence,
                        all_intents=all_intents,
                    )
                    if budget_on
                    else None
                ),
                risk_budget_required=budget_on,
            )
            for lane_key in ("guard_lane", "gate_reason"):
                if lane_metrics.get(lane_key):
                    intent[lane_key if lane_key == "guard_lane" else "guard_gate_reason"] = lane_metrics[lane_key]
            if not lane_ok:
                return _block(lane_reason, lane_metrics)
            if lane_reason and lane_usd < effective_usd:
                logger.info(
                    "[LLM TRADER] Clamped %s %s notional from $%.2f to $%.2f (%s).",
                    decision, inst.symbol, effective_usd, lane_usd, lane_reason,
                )
                effective_usd = lane_usd
                intent["risk_budget_clamped"] = lane_reason
            # A stop-loss: the override lane, or a lot-scoped SELL that reaches into the AI's own loss lots.
            if decision == "SELL" and (
                lane_metrics.get("guard_lane") == "override" or (lots_on and gate_reason == "profit_guard")
            ):
                try:
                    margin_pct = get_margin_cfg(venue)
                except Exception:
                    margin_pct = None
                us_open_grace_min = getattr(self, "stop_loss_us_open_grace_min", DEFAULT_STOP_LOSS_US_OPEN_GRACE_MIN)
                sl_ok, sl_reason, sl_metrics = evaluate_ai_stop_loss_deferral(
                    symbol=symbol,
                    venue=venue,
                    vel_5m=self._resolve_live_kinematics_5m(symbol, now_ts)[0],
                    margin_pct=margin_pct,
                    us_open_age_min=us_rth_open_age_min(now_ts) if us_open_grace_min > 0.0 else None,
                    us_open_grace_min=us_open_grace_min,
                )
                if not sl_ok:
                    return _block(sl_reason, sl_metrics)

        plan_close_min = getattr(self, "plan_invalidation_close_min", DEFAULT_PLAN_INVALIDATION_CLOSE_MIN)
        recent_bot_fill = self._resolve_recent_bot_opposite_fill(inst, decision, now_ts, all_intents)
        pp_allowed, pp_reason, pp_metrics = evaluate_ai_ping_pong_guard(
            intent,
            all_intents,
            decision=decision,
            symbol=symbol,
            venue=venue,
            price=price,
            now_ts=now_ts,
            flip_cooldown_min=getattr(self, "flip_cooldown_min", DEFAULT_FLIP_COOLDOWN_MIN),
            flip_min_edge_pct=getattr(self, "flip_min_edge_pct", DEFAULT_FLIP_MIN_EDGE_PCT),
            max_flips_6h=getattr(self, "max_flips_6h", DEFAULT_MAX_FLIPS_6H),
            spot_price=live_spot_px,
            recent_bot_fill=recent_bot_fill,
            round_trip_fee_bps=live_rt_fee_bps,
            reclaim_confirmed=reclaim_confirmed,
            flip_cooldown_mode=getattr(self, "flip_cooldown_mode", DEFAULT_ADVISORY_MODE),
            invalidation_close_min=plan_close_min,
        )
        if not pp_allowed:
            return _block(pp_reason, pp_metrics)

        # Inside the two-lane scope a loss exit is the stop-loss lane, which is not confidence-gated.
        if decision == "SELL" and not self._is_guard_lane_scope(symbol, venue):
            lo_52w, hi_52w, ann_cost_px = self._resolve_symbol_52w_bounds_and_cost(venue, symbol)
            if lo_52w is not None and hi_52w is not None:
                ann_allowed, ann_reason, ann_metrics = evaluate_ai_annual_low_sell_guard(
                    intent,
                    all_intents,
                    decision=decision,
                    symbol=symbol,
                    venue=venue,
                    price=price,
                    confidence=confidence,
                    low_52w=lo_52w,
                    high_52w=hi_52w,
                    cost_basis_px=ann_cost_px,
                    spot_price=live_spot_px,
                    max_pos52w_pct=getattr(self, "annual_low_sell_pos52w_pct", DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT),
                    min_confidence=getattr(self, "annual_low_sell_min_confidence", DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE),
                )
                if not ann_allowed:
                    return _block(ann_reason, ann_metrics)

        sc_win = getattr(self, "scorecard_window_trades", DEFAULT_SCORECARD_WINDOW_TRADES)
        sc_streak = getattr(self, "scorecard_max_loss_streak", DEFAULT_SCORECARD_MAX_LOSS_STREAK)
        sc_cd_h = getattr(self, "scorecard_cooldown_hours", DEFAULT_SCORECARD_COOLDOWN_HOURS)
        if decision == "BUY" and sc_win > 0 and sc_streak > 0 and sc_cd_h > 0.0:
            sc_prices = self._load_live_prices_for_scorecard(symbol, venue, live_spot_px)
            sc_scope = "equities" if is_equity_venue_or_suffix(symbol, venue) else "crypto"
            sc_fee_resolver = build_persisted_round_trip_fee_resolver(
                getattr(self, "cache_dir", None), now_ts=now_ts
            )
            sc_positions = self._load_tradable_positions_for_scorecard()
            sc_bars = self._load_price_bars_for_scorecard(all_intents, now_ts=now_ts) if plan_close_min > 0.0 else None
            scorecard = evaluate_ai_decision_scorecard(
                all_intents,
                now_ts=now_ts,
                live_prices=sc_prices,
                window_trades=sc_win,
                max_loss_streak=sc_streak,
                cooldown_hours=sc_cd_h,
                scope=sc_scope,
                fee_resolver=sc_fee_resolver,
                tradable_positions=sc_positions,
                price_bars_by_symbol=sc_bars,
                invalidation_close_min=plan_close_min,
            )
            if scorecard.get("buy_shadow_active"):
                sc_reason = str(scorecard.get("reason") or "ai_scorecard_buy_shadow_cooldown")
                intent["ai_decision_scorecard"] = scorecard
                sc_cd_mode = getattr(self, "scorecard_cooldown_mode", DEFAULT_ADVISORY_MODE)
                if sc_cd_mode == "advisory":
                    # Advisory: surface the loss-streak cooldown as a signal but let the AI engine own the
                    # re-entry decision; remaining survival breakers (NAV dd, balance, circuit breaker) still apply.
                    intent["scorecard_cooldown_advisory"] = sc_reason
                    logger.warning(
                        "[LLM TRADER] Observational scorecard cooldown warning on BUY %s (advisory mode, order allowed): %s",
                        inst.symbol, sc_reason,
                    )
                else:
                    return _downgrade_shadow(sc_reason, "scorecard_downgraded_to_shadow", "AI decision scorecard")

        nav_dd_mode = getattr(self, "daily_nav_dd_mode", DEFAULT_DAILY_NAV_DD_MODE)
        nav_dd_limit = getattr(self, "daily_nav_dd_limit_pct", DEFAULT_DAILY_NAV_DD_LIMIT_PCT)
        if decision == "BUY" and nav_dd_mode in ("shadow", "enforce") and nav_dd_limit > 0.0:
            nav_metrics = load_and_evaluate_nav_drawdown(self.workspace_dir, now_ts=now_ts, include_live_point=True)
            nav_ok, nav_reason, nav_g_metrics = evaluate_daily_nav_drawdown_guard(
                nav_metrics,
                decision=decision,
                mode=nav_dd_mode,
                limit_pct=nav_dd_limit,
            )
            if not nav_ok:
                intent["nav_drawdown_metrics"] = nav_g_metrics
                if nav_dd_mode == "shadow":
                    intent["daily_nav_dd_shadow_warning"] = nav_reason
                    logger.warning(
                        "[LLM TRADER] Observational daily NAV drawdown warning on BUY %s (shadow mode, order allowed): %s",
                        inst.symbol, nav_reason,
                    )
                else:
                    return _downgrade_shadow(nav_reason, "daily_nav_dd_downgraded_to_shadow", "daily NAV drawdown guard")
        return None, effective_usd

    def _unlock_and_clamp_wallet_notional(
        self,
        inst: Any,
        intent: Dict[str, Any],
        all_intents: List[Dict[str, Any]],
        *,
        mode: str,
        intent_id: str,
        decision: str,
        price: float,
        effective_usd: float,
        now_ts: float,
        replace_open: bool,
        cancel_bot_open: bool,
        target_oids: List[str],
        canceled_order_snapshots: List[Dict[str, Any]],
        non_ai_cancel_filter: Optional[Any] = None,
    ) -> Tuple[bool, bool, float, str]:
        """Clamp notional to live wallet balance, canceling bot-owned locking orders on enforce when needed."""
        requested_effective_usd = effective_usd
        self._last_cycle_clamp_balance = None
        prev_freed = getattr(self, "_active_intent_freed_buy_quote", 0.0)
        self._active_intent_freed_buy_quote = (
            self._sum_canceled_buy_quote(canceled_order_snapshots)
            if str(decision or "").strip().upper() == "BUY"
            else 0.0
        )
        try:
            guard_allowed, effective_usd, guard_reason = self._clamp_notional_to_wallet_balance(
                inst, decision, price, requested_effective_usd
            )
            is_balance_constrained = (
                (not guard_allowed and "insufficient free" in str(guard_reason or "").lower())
                or (guard_allowed and effective_usd < requested_effective_usd * 0.95)
            )
            # Only same-side resting orders lock the asset this intent spends (quote for BUY, base for SELL);
            # opposite-side orders (trailing stops, take-profits, SL) free nothing and must stay active.
            if (
                mode == "enforce"
                and replace_open
                and not (cancel_bot_open or target_oids)
                and is_balance_constrained
            ):
                ok_unlock, unlocked_ids = self._cancel_prior_orders_or_abort(
                    inst,
                    intent,
                    intent_id=intent_id,
                    decision=decision,
                    now_ts=now_ts,
                    canceled_order_snapshots=canceled_order_snapshots,
                    rollback_reason="unlock_cancel_failed",
                    include_bot_orders=True,
                    only_bot_orders=True,
                    extra_intent_key="canceled_bot_open_orders",
                    intents=all_intents,
                    non_ai_cancel_filter=non_ai_cancel_filter,
                )
                if not ok_unlock:
                    return False, guard_allowed, effective_usd, guard_reason
                if unlocked_ids:
                    if str(decision or "").strip().upper() == "BUY":
                        self._active_intent_freed_buy_quote = self._sum_canceled_buy_quote(canceled_order_snapshots)
                    guard_allowed, effective_usd, guard_reason = self._clamp_notional_to_wallet_balance(
                        inst, decision, price, requested_effective_usd
                    )
            return True, guard_allowed, effective_usd, guard_reason
        finally:
            self._active_intent_freed_buy_quote = prev_freed

    def _record_advisory_guard_overrides(
        self,
        intent: Dict[str, Any],
        *,
        symbol: str,
        decision: str,
        price: float,
        venue: str,
        now_ts: float,
    ) -> None:
        try:
            use_disk = os.path.abspath(self.workspace_dir) == os.path.abspath(ROOT_DIR)
            probe_res = probe_deterministic_guards(
                symbol,
                decision,
                price,
                venue=venue,
                now_ts=now_ts,
                allow_disk_cache=use_disk,
            )
            if probe_flags := probe_res.get("flags"):
                intent["advisory_guards_overridden"] = [
                    f"{f['guard']}:{f['action']}({f['reason']})" for f in probe_flags
                ]
        except Exception:
            pass

    def process_intent(
        self,
        intent: Dict[str, Any],
        instruments_map: Optional[Dict[str, Any]] = None,
        mode: Optional[str] = None,
        reclaim_confirmed: bool = False,
    ) -> Dict[str, Any]:
        """Validates and processes a single intent according to ``mode`` (default: the gateway mode)."""
        if not isinstance(intent, dict):
            return {}
        resume_reconcile_cid = bool(intent.pop("_resume_reconcile_cid", False))
        raw_cap = intent.get("max_mode")
        if isinstance(mode, str) and mode.strip():
            mode = mode.strip().lower()
        elif mode is None or mode == "":
            mode = self.mode
        else:
            mode = str(mode)
        if raw_cap is not None and mode in MODE_RANK:
            mode = min(mode, _normalize_max_mode(raw_cap), key=lambda m: MODE_RANK.get(m, 0))
        now = time.time()
        if resume_reconcile_cid and mode == "enforce":
            # Recovery of an order already at the venue must work during a price-feed outage too: adopt its
            # state before the live-price validation a fresh submission needs (a rejected resume leaves the
            # filled venue order unadopted and the intent terminal).
            _, _, r_symbol, r_venue = normalize_intent_fields(intent, now)
            r_inst = self.resolve_instrument(r_symbol, venue=r_venue, instruments_map=instruments_map)
            if r_inst is not None and reconcile_open_intent_by_client_id(r_inst, intent, now, log=logger):
                return intent
        fee_spec_resolver = build_persisted_venue_fee_resolver(
            getattr(self, "cache_dir", None), now_ts=now
        )
        (
            ok,
            intent_id,
            decision,
            symbol,
            venue,
            confidence,
            inst,
            effective_usd,
            price,
            is_limit,
        ) = preflight_intent_and_resolve_price(
            intent,
            min_confidence=self.min_confidence,
            min_notional_usd=self.min_notional_usd,
            max_notional_usd=self.max_notional_usd,
            resolve_instrument_fn=self.resolve_instrument,
            get_live_price_fn=self._get_live_price,
            instruments_map=instruments_map,
            now_ts=now,
            market_min_confidence=getattr(self, "market_min_confidence", DEFAULT_MARKET_MIN_CONFIDENCE),
            fee_spec_resolver=fee_spec_resolver,
            log=logger,
        )
        if not ok:
            return intent
        if is_limit and mode in ("enforce", "shadow"):
            price = self._reprice_near_miss_bid(inst, intent, decision, symbol, venue, price, confidence, effective_usd)

        # Bot-order cancels come only from structured fields (cancel_bot_open_orders, cancel_order_ids) and the
        # insufficient-balance unlock rule; free-text thesis wording must never change broker calls.
        replace_open = _parse_bool_flag(intent.get("replace_open_orders"), default=False)
        cancel_bot_open = _parse_bool_flag(intent.get("cancel_bot_open_orders"), default=False)
        target_oids = extract_intent_cancel_order_ids(intent)
        all_intents = self.load_all_intents()
        dup_oid: Optional[str] = None
        if mode == "enforce" and is_limit and not (cancel_bot_open or target_oids):
            dup_oid = find_duplicate_ai_open_limit_order(
                inst,
                decision,
                price,
                effective_usd,
                intents=all_intents,
                require_notional_match=replace_open,
            )
        if dup_oid and not (replace_open or cancel_bot_open or bool(target_oids)):
            return self._record_duplicate_open_order_skip(
                inst, intent, decision=decision, price=price, effective_usd=effective_usd, dup_oid=dup_oid, now_ts=now
            )

        raw_thesis = intent.get("thesis")
        thesis = (
            "Autonomous strategy thesis"
            if raw_thesis is None or isinstance(raw_thesis, bool) or not str(raw_thesis).strip()
            else str(raw_thesis).strip()
        )
        trade_tag = resolve_intent_topic_tag(intent, venue)

        if not dup_oid and mode in ("enforce", "shadow"):
            short_circuit, effective_usd = self._evaluate_ai_circuit_breakers_and_survival(
                inst,
                intent,
                all_intents,
                mode=mode,
                decision=decision,
                symbol=symbol,
                venue=venue,
                price=price,
                effective_usd=effective_usd,
                confidence=confidence,
                thesis=thesis,
                trade_tag=trade_tag,
                now_ts=now,
                is_limit=is_limit,
                reclaim_confirmed=reclaim_confirmed,
            )
            if short_circuit is not None:
                return short_circuit

        bot_cancel_filter = self._build_non_ai_cancel_filter(
            symbol, venue, decision, price, confidence, clean_upper_scalar(intent.get("urgency")) or "NORMAL"
        )
        intent_ref: List[Dict[str, Any]] = [intent]
        with OrderPreemptionTransaction(
            restore_fn=lambda orders, reason: self._rollback_canceled_orders(
                inst, intent_ref[0], orders, reason=reason
            ),
            default_reason=f"intent {intent_id} aborted",
        ) as preempt_tx:
            if mode == "enforce" and (replace_open or cancel_bot_open or bool(target_oids)):
                ok_cancel, canceled_prior_ids = self._cancel_prior_orders_or_abort(
                    inst,
                    intent,
                    intent_id=intent_id,
                    decision=decision,
                    now_ts=now,
                    canceled_order_snapshots=preempt_tx.canceled_orders,
                    rollback_reason="cancel_prior_order_failed",
                    include_bot_orders=cancel_bot_open or bool(target_oids),
                    only_bot_orders=(not replace_open and not target_oids),
                    any_side=bool(target_oids),
                    exclude_order_ids={dup_oid} if dup_oid else None,
                    target_order_ids=target_oids or None,
                    verify_not_filled=replace_open or bool(target_oids),
                    intents=all_intents,
                    non_ai_cancel_filter=bot_cancel_filter,
                )
                if not ok_cancel:
                    # _cancel_prior_orders_or_abort already rolled back canceled_order_snapshots.
                    preempt_tx.commit()
                    return intent
                if not dup_oid and self._is_risk_budget_enabled(decision, symbol, venue):
                    post_block, effective_usd = self._recheck_post_cancel_risk_budget(
                        inst,
                        intent,
                        all_intents,
                        preempt_tx=preempt_tx,
                        canceled_prior_ids=canceled_prior_ids,
                        mode=mode,
                        intent_id=intent_id,
                        decision=decision,
                        symbol=symbol,
                        venue=venue,
                        price=price,
                        effective_usd=effective_usd,
                        confidence=confidence,
                        thesis=thesis,
                        trade_tag=trade_tag,
                        now_ts=now,
                        is_limit=is_limit,
                    )
                    if post_block is not None:
                        return post_block
            if dup_oid:
                preempt_tx.commit()
                return self._record_duplicate_open_order_skip(
                    inst, intent, decision=decision, price=price, effective_usd=effective_usd, dup_oid=dup_oid, now_ts=now
                )

            ok_wallet, guard_allowed, effective_usd, guard_reason = self._unlock_and_clamp_wallet_notional(
                inst,
                intent,
                all_intents,
                mode=mode,
                intent_id=intent_id,
                decision=decision,
                price=price,
                effective_usd=effective_usd,
                now_ts=now,
                replace_open=replace_open,
                cancel_bot_open=cancel_bot_open,
                target_oids=target_oids,
                canceled_order_snapshots=preempt_tx.canceled_orders,
                non_ai_cancel_filter=bot_cancel_filter,
            )
            if not ok_wallet:
                # _unlock_and_clamp_wallet_notional already rolled back on cancel failure.
                preempt_tx.commit()
                return intent
            if guard_allowed and effective_usd > 0:
                intent["clamped_notional_usd"] = round(effective_usd, 2)
            target_qty = effective_usd / price if effective_usd > 0 else 0.0

            if mode == "shadow":
                shadow_res = record_shadow_intent_observation(
                    inst,
                    intent,
                    decision=decision,
                    target_qty=target_qty,
                    price=price,
                    effective_usd=effective_usd,
                    confidence=confidence,
                    guard_allowed=guard_allowed,
                    guard_reason=guard_reason,
                    thesis=thesis,
                    trade_tag=trade_tag,
                    now_ts=now,
                    is_limit=is_limit,
                    dispatch_notify_fn=self._dispatch_notify,
                    log=logger,
                )
                if guard_allowed:
                    self._commit_cycle_quote_spend(decision, effective_usd)
                return shadow_res

            if mode != "enforce":
                logger.info("[LLM TRADER] Gateway mode is %r \u2014 skipping execution for intent %s", mode, intent_id)
                intent["status"] = "REJECTED_GATEWAY_DISABLED"
                append_intent_history(intent, {
                    "ts": now,
                    "action": "REJECTED_GATEWAY_DISABLED",
                    "mode": mode,
                })
                return intent

            if guard_allowed:
                self._record_advisory_guard_overrides(
                    intent, symbol=symbol, decision=decision, price=price, venue=venue, now_ts=now
                )

            res_intent = execute_enforce_intent_order(
                inst,
                intent,
                intent_id=intent_id,
                decision=decision,
                target_qty=target_qty,
                price=price,
                effective_usd=effective_usd,
                guard_allowed=guard_allowed,
                guard_reason=guard_reason,
                thesis=thesis,
                trade_tag=trade_tag,
                now_ts=now,
                bypass_guards=AUTONOMOUS_BYPASS_GUARDS,
                is_limit=is_limit,
                dispatch_notify_fn=self._dispatch_notify,
                log=logger,
                place_kwargs_builder=build_ai_enforce_place_kwargs,
            )
            intent_ref[0] = res_intent
            hist_list = res_intent.get("history")
            last_hist = hist_list[-1] if isinstance(hist_list, list) and hist_list and isinstance(hist_list[-1], dict) else {}
            if res_intent.get("execution_payload"):
                preempt_tx.commit()
                self._commit_cycle_quote_spend(decision, effective_usd)
            elif last_hist.get("category") == "deferred":
                preempt_tx.mark_deferred()
                self._commit_cycle_quote_spend(decision, effective_usd)
            elif last_hist.get("submission_state") == "unknown" or last_hist.get("reason") == "submit_ambiguous":
                preempt_tx.mark_ambiguous()
                self._commit_cycle_quote_spend(decision, effective_usd)
            elif (
                (not guard_allowed and res_intent.get("status") == "BLOCKED_BY_GUARD")
                or (guard_allowed and res_intent.get("status") == "FAILED")
            ):
                preempt_tx.set_reason(f"intent {intent_id} {res_intent.get('status')}")
            else:
                preempt_tx.set_reason(f"intent {intent_id} {res_intent.get('status') or 'uncommitted'}")
            return res_intent

    def submit(
        self,
        decision: Dict[str, Any],
        *,
        source: str,
        max_mode: str,
        instruments_map: Optional[Dict[str, Any]] = None,
        reclaim_confirmed: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Single linear entry point for autonomous LLM trade decisions."""
        now = time.time()
        intents = self.load_all_intents()
        norm_max_mode = _normalize_max_mode(max_mode)

        def _resolve_submit_spec(sym: str, ven: str) -> Any:
            if "resolve_instrument" in self.__dict__:
                return self.resolve_instrument(sym, venue=ven, instruments_map=instruments_map)
            spec_map = (
                instruments_map
                if instruments_map is not None
                else discover_tradable_specs(self.workspace_dir, include_closed_rth=True, now_ts=now)
            )
            return resolve_instrument_spec(sym, venue=ven, instruments_map=spec_map, workspace_dir=self.workspace_dir)

        intent = validate_and_build_intent_dict(
            decision,
            source=source,
            min_confidence=self.min_confidence,
            min_notional_usd=self.min_notional_usd,
            max_notional_usd=self.max_notional_usd,
            existing_intents=intents,
            now_ts=now,
            resolve_instrument_fn=_resolve_submit_spec,
            max_mode=norm_max_mode,
            log=logger,
        )
        if intent is None:
            mode = min(self.mode, norm_max_mode, key=lambda m: MODE_RANK.get(m, 0))
            inst, target_oids, only_bots = resolve_hold_cancel_target(
                decision,
                min_confidence=self.min_confidence,
                resolve_instrument_fn=lambda sym, ven: self.resolve_instrument(
                    sym, venue=ven, instruments_map=instruments_map
                ),
            )
            if inst is None:
                return None
            raw_dec = clean_upper_scalar(decision.get("decision") or decision.get("action") or decision.get("side")) or "HOLD"
            cancel_rec: Dict[str, Any] = {
                "decision": "CANCEL" if raw_dec == "CANCEL" else "HOLD_CANCEL",
                "symbol": str(getattr(inst, "symbol", "") or decision.get("symbol") or ""),
                "venue": normalize_venue_name(getattr(inst, "provider_name", None) or decision.get("venue")) or "",
                "requested_order_ids": list(target_oids),
                "canceled_order_ids": [],
                "failed_order_ids": [],
                "timestamp": now,
                "created_by": clean_scalar_str(source) or "",
                "max_mode": norm_max_mode,
            }
            if mode == "enforce":
                failed_ids: List[str] = []
                scan_errors: List[str] = []
                denied_ids: List[str] = []
                cancel_snaps: List[Dict[str, Any]] = []
                _, canceled_ids = self._cancel_prior_orders_or_abort(
                    inst,
                    canceled_order_snapshots=cancel_snaps,
                    include_bot_orders=True,
                    only_bot_orders=only_bots,
                    any_side=True,
                    target_order_ids=target_oids,
                    verify_not_filled=True,
                    intents=intents,
                    failed_ids_out=failed_ids,
                    scan_errors_out=scan_errors,
                    non_ai_cancel_filter=self._build_non_ai_cancel_filter(
                        cancel_rec["symbol"], cancel_rec["venue"], "CANCEL", 0.0, 0.0, "NORMAL"
                    ),
                    denied_ids_out=denied_ids,
                )
                if denied_ids:
                    cancel_rec["denied_order_ids"] = list(denied_ids)
                    cancel_rec["reason"] = "bot_order_cancel_requires_replacement"
                cycle_caps = getattr(self, "_cycle_quote_caps", None)
                if isinstance(cycle_caps, dict) and cancel_snaps:
                    if (q_key := self._resolve_cycle_quote_key(inst)) is not None and q_key in cycle_caps:
                        freed_c = self._sum_canceled_buy_quote(cancel_snaps)
                        if freed_c > 0.0:
                            cycle_caps[q_key] += freed_c
                cancel_rec["canceled_order_ids"] = list(canceled_ids)
                cancel_rec["failed_order_ids"] = list(failed_ids)
                if canceled_ids:
                    self._mark_canceled_ai_intents(
                        canceled_ids, now, venue=cancel_rec["venue"], symbol=cancel_rec["symbol"]
                    )
                if scan_errors:
                    cancel_rec["scan_errors"] = list(scan_errors)
                if canceled_ids and not failed_ids and not scan_errors and len(canceled_ids) >= len(target_oids):
                    cancel_rec["status"] = "CANCELED"
                elif canceled_ids:
                    cancel_rec["status"] = "CANCEL_PARTIAL"
                elif failed_ids or scan_errors:
                    cancel_rec["status"] = "CANCEL_FAILED"
                else:
                    cancel_rec["status"] = "CANCEL_NOOP"
            elif mode == "shadow":
                cancel_rec["status"] = "OBSERVED_SHADOW"
            else:
                cancel_rec["status"] = "REJECTED_GATEWAY_DISABLED"
            return cancel_rec
        intent["status"] = "PENDING_EXECUTION"
        if not upsert_durable_intent(self.intents_file, intent, reconcile_fn=self.reconcile_intents, log=logger):
            return None
        mode = min(self.mode, norm_max_mode, key=lambda m: MODE_RANK.get(m, 0))
        processed = self.process_intent(intent, instruments_map=instruments_map, mode=mode, **({"reclaim_confirmed": True} if reclaim_confirmed else {}))
        upsert_durable_intent(self.intents_file, processed, reconcile_fn=self.reconcile_intents, log=logger)
        return processed

    def process_all_pending(self) -> List[Dict[str, Any]]:
        """Processes all pending trade intents from the durable queue."""
        intents = self.load_all_intents()
        pending_indices = [
            idx for idx, item in enumerate(intents)
            if str(item.get("status") or "").strip().upper() in ("PENDING", "PENDING_EXECUTION")
        ]
        if not pending_indices:
            logger.info("No intents found in queue." if not intents else "No pending trade intents to process.")
            return []

        logger.info("Processing %d pending autonomous trade intent(s) (mode=%s)...",
                    len(pending_indices), self.mode)

        instruments_map = self.load_tradable_instruments() or None

        processed: List[Dict[str, Any]] = []
        with self.cycle_shared_cash_scope():
            for idx in pending_indices:
                item = intents[idx]
                prev_st = str(item.get("status") or "").strip().upper()
                item["status"] = "PENDING_EXECUTION"
                if not upsert_durable_intent(self.intents_file, item, reconcile_fn=self.reconcile_intents, log=logger):
                    continue
                if prev_st == "PENDING_EXECUTION":
                    item["_resume_reconcile_cid"] = True
                raw_cap = item.get("max_mode")
                item_mode = (
                    min(self.mode, _normalize_max_mode(raw_cap), key=lambda m: MODE_RANK.get(m, 0))
                    if raw_cap is not None
                    else self.mode
                )
                updated = self.process_intent(item, instruments_map=instruments_map, mode=item_mode)
                intents[idx] = updated
                processed.append(updated)
                upsert_durable_intent(self.intents_file, updated, reconcile_fn=self.reconcile_intents, log=logger)

        return processed


def main() -> None:
    disable_auto_start_websockets_default()
    parser = argparse.ArgumentParser(description="MPTrade Autonomous Intent Gateway")
    parser.add_argument("--mode", choices=["shadow", "enforce"], default=None, help="Override operational mode")
    add_store_true_cli_args(
        parser,
        ("--process-pending", "Process all pending trade intents"),
        ("--status", "Display status of queued intents"),
        ("--clear-pending", "Cancel/clear all pending intents"),
    )
    args = parser.parse_args()

    gateway = AutonomousIntentGateway(mode=args.mode)

    if args.status:
        intents = gateway.load_all_intents()
        print(f"Total Intents in Queue: {len(intents)}")
        for i in intents[-10:]:
            notional_val = i.get("suggested_notional_usd")
            print(f"- [{i.get('status')}] {i.get('decision')} {i.get('symbol')} "
                  f"(venue={i.get('venue')}, conf={i.get('confidence')}, notional=${notional_val}): {i.get('intent_id')}")
        return

    if args.clear_pending:
        intents = gateway.load_all_intents()
        cleared_cnt = 0
        for item in intents:
            if str(item.get("status") or "").strip().upper() in ("PENDING", "PENDING_EXECUTION"):
                item["status"] = "CANCELLED"
                cleared_cnt += 1
        gateway.save_all_intents(intents)
        print(f"Cleared {cleared_cnt} pending intent(s).")
        return

    # Default action: process pending
    processed = gateway.process_all_pending()
    print(f"Processed {len(processed)} intent(s).")


if __name__ == "__main__":
    main()
