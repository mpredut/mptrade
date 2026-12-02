#!/usr/bin/env python3
"""Venue-independent spot trading engine with multi-regime DCA, take-profit, trailing exits, and surge guards.

The engine receives all data and executes every order through ``StrategyExecutor``.
Venue launchers inject the provider, state directory, and presentation details while
live and replay share one implementation of the financial rules.
"""

from __future__ import annotations

import inspect
import math
import os
import time  # noqa: F401 -- resolved via BaseSpotMixin._mod_global("time")
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Callable

from notify_engine.ntfyapi import bind_notify, emit_trade_notification
from botcore import (
    _parse_bool_flag, clean_order_id, defined_env, extract_order_id, extract_order_price, extract_order_side, extract_timestamp_s,
    first_pos_float, format_price_log, is_market_order, log, normalize_epoch_sec, normalize_side,
    require_finite_float, require_int,
    required_float_env, required_int_env, required_bool_env,
    safe_float, safe_int, safe_nonneg_float, safe_nonneg_int, safe_pos_float, safe_pos_int,
)
from market_regime import MarketRegimeDecision, MarketRegimeService
from providers.order_ohlc_utils import extract_remaining_qty
from providers.execution_audit import intent_client_order_id
from providers.ohlc_utils import ProviderError
from order_lifecycle import StrategyExecutorLifecycleApi, TrackedOrderLifecycle

from . import spot_rules as sr
from .base_spot_mixin import (
    BaseSpotMixin,
    SpotParamsMixin,
    _parse_tranches,
    load_common_core_strat_env,
    load_common_mhdpa_env,
    sanitize_common_spot_state,
)
from cachepaths import is_kraken_tokenized_asset, normalize_venue_name, resolve_venue_runtime_dir
from .state_store import (
    state_path_for as _shared_state_path_for,
)
from .position_exit_manager import ExitAction

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LEGACY_STATE_DIR = resolve_venue_runtime_dir("kraken", workspace_dir=_ROOT)
_DEFAULT_FEE_NOTE = "fee Kraken ~0.26% taker / ~0.16% maker per leg"


@dataclass(frozen=True, slots=True)
class PlannedTranche:
    """Single canonical take-profit tranche entry shared by order-match checks and placement."""

    slot_idx: int
    price: float
    qty: float
    tranche_idx: int | None
    locked: bool = False
_PLACEMENT_BACKOFF_CAP_SEC = 3600.0
_REGIME_BAR_SETTLE_MAX_SEC = 900.0

notify = bind_notify(("SYMBOL_LABEL", "KRAKEN_PAIR"), "CRYPTO")


def state_path_for(pair: str, state_dir: str | None = None) -> str:
    """Return the state path, retaining the Kraken fallback for live compatibility."""
    return _shared_state_path_for(pair, state_dir, default_dir=_LEGACY_STATE_DIR)


@dataclass
class StratParams(SpotParamsMixin):
    currency: str
    entry_amount: float
    entry_discount_pct: float
    dca_amount: float
    dca_drop_pct: float
    check_minutes: float
    takeprofit_pct: float
    max_budget: float
    max_dca_buys: int
    enable_takeprofit: bool
    order_ttl_min: float
    stop_loss_pct: float = 0.0
    adopt_cost: float = 0.0
    adopt_qty: float = 0.0
    reentry_drop_pct: float = 2.0
    reentry_tolerance_pct: float = 0.05
    reentry_adaptive: bool = False
    shadow_k_reentry: float = 2.0
    reentry_sl_bounce_pct: float = 1.5
    tp_tranches: list = None
    tp_trend_hold: bool = False
    tp_regime_gate: bool = False
    tp_trend_min_pct: float = 0.5
    tp_trail_pct: float = 2.0
    tp_trail_profit_floor_pct: float = 0.0
    trend_overlay: bool = False
    trend_sma_n: int = 30
    trend_interval: int = 240
    regime_min_samples: int = 20
    trend_topup: float = 2000.0
    trend_trail_pct: float = 5.0
    trend_exit_break: bool = False
    tp_trail_adaptive: bool = False
    tp_trail_k: float = 2.0
    tp_trail_min: float = 1.5
    tp_trail_max: float = 8.0
    tp_trail_vol_interval: int = 240
    dca_trend_brake: bool = False
    dca_brake_min_pct: float = 1.5
    dca_spacing_growth_pct: float = 0.0
    dca_vol_scale_k: float = 0.0
    dca_vol_ref: float = 2.0
    dca_vol_interval: int = 240
    total_budget: float = 0.0
    alloc_pct: float = 0.0
    entry_pct: float = 0.0
    dca_pct: float = 0.0
    reentry_hybrid_enabled: bool = False
    reentry_peak_relative: bool = False
    reentry_pullback_pct: float = 1.5
    reentry_pullback_adaptive: bool = False
    reentry_pullback_k: float = 1.0
    reentry_pullback_min: float = 0.8
    reentry_pullback_max: float = 4.0
    reentry_ttl_hours: float = 0.0
    reentry_bear_bounce_pct: float = 0.0
    tp_dynamic_flat: bool = False
    tp_min_pct: float = 3.0
    tp_max_pct: float = 7.0
    trend_trail_dynamic: bool = False
    trend_trail_base_pct: float = 8.0
    trend_trail_min_pct: float = 3.0
    trend_trail_ratchet_k: float = 0.5
    trend_trail_gain_threshold: float = 6.0
    fast_profit_guard: bool = False
    fast_profit_mult: float = 2.0
    fast_profit_window_min: float = 5.0
    fast_profit_drop_pct: float = 1.0
    surge_guard: bool = False
    surge_gain_pct: float = 25.0
    surge_window_hours: float = 72.0
    surge_move_pct: float = 25.0
    surge_exit_pullback_pct: float = 3.2
    surge_dynamic: bool = False
    surge_min_gain_pct: float = 24.0
    surge_max_gain_pct: float = 32.0
    surge_vol_multiplier: float = 10.0
    slow_grind_guard: bool = False
    slow_grind_days: float = 7.0
    slow_grind_min_gain_pct: float = 15.0
    slow_grind_flash_window_min: float = 15.0
    slow_grind_flash_drop_pct: float = 1.5
    slow_grind_hourly_drop_pct: float = 2.5
    sl_mhdsl_enabled: bool = True
    sl_disaster_buffer_ratio: float = 0.30
    sl_disaster_vol_multiplier: float = 0.85
    sl_disaster_buffer_min_pct: float = 0.80
    sl_disaster_buffer_max_pct: float = 15.0
    sl_trend_defer_max_sec: float = 220.0
    sl_bounce_min_recovery_pct: float = 0.40
    sl_bounce_pullback_pct: float = 0.30
    sl_bounce_ratchet_enabled: bool = True
    sl_bounce_ratchet_k: float = 0.50
    sl_bounce_min_pullback_pct: float = 0.15
    sl_structural_break_enabled: bool = True
    tp_mdhtp_enabled: bool = False
    tp_stagnation_max_sec: float = 1080.0
    ipo_tp_tranches: list = None
    ipo_trail_pct: float = 0.0
    ipo_reentry_drop_pct: float = 0.0

    def __post_init__(self):
        def finite(name: str, value) -> float:
            return require_finite_float(value, name)

        def integer(name: str, value) -> int:
            return require_int(require_finite_float(value, name), error_msg=f"{name} must be an integer")

        def _norm_tranche_list(raw_val, label: str) -> list[tuple[float, float]]:
            if isinstance(raw_val, str):
                return _parse_tranches(raw_val, key_name=label)
            if raw_val is None:
                return []
            if isinstance(raw_val, (list, tuple)):
                norm_t: list[tuple[float, float]] = []
                for item in raw_val:
                    if not isinstance(item, (list, tuple)) or len(item) != 2:
                        raise ValueError(f"Invalid {label}: {raw_val!r}")
                    pct_f = safe_nonneg_float(item[0], default=None)
                    share_f = safe_pos_float(item[1], default=None)
                    if pct_f is None or share_f is None:
                        raise ValueError(f"Invalid {label}: {raw_val!r}")
                    norm_t.append((pct_f, share_f))
                if norm_t and abs(sum(s for _, s in norm_t) - 100.0) >= 1e-6:
                    raise ValueError(f"Invalid {label}: {raw_val!r}")
                return norm_t
            raise ValueError(f"Invalid {label}: {raw_val!r}")

        self.entry_amount = finite("STRAT_ENTRY", self.entry_amount)
        self.dca_amount = finite("STRAT_DCA", self.dca_amount)
        self.max_budget = finite("STRAT_MAX_BUDGET", self.max_budget)
        self.check_minutes = finite("STRAT_CHECK_MINUTES", self.check_minutes)
        self.order_ttl_min = finite("STRAT_ORDER_TTL_MIN", self.order_ttl_min)
        self.adopt_cost = finite("STRAT_ADOPT_COST", self.adopt_cost)
        self.max_dca_buys = integer("STRAT_MAX_DCA_BUYS", self.max_dca_buys)
        self.trend_topup = finite("STRAT_TREND_TOPUP", self.trend_topup)
        self.entry_discount_pct = finite("STRAT_ENTRY_DISCOUNT_PCT", self.entry_discount_pct)
        self.dca_drop_pct = finite("STRAT_DCA_DROP_PCT", self.dca_drop_pct)
        self.takeprofit_pct = finite("STRAT_TAKEPROFIT_PCT", self.takeprofit_pct)
        self.stop_loss_pct = finite("STRAT_STOP_LOSS_PCT", self.stop_loss_pct)
        self.ipo_trail_pct = finite("STRAT_IPO_TRAIL_PCT", self.ipo_trail_pct)
        self.ipo_reentry_drop_pct = finite("STRAT_IPO_REENTRY_DROP_PCT", self.ipo_reentry_drop_pct)
        super().__post_init__()
        self.tp_tranches = _norm_tranche_list(self.tp_tranches, "STRAT_TP_TRANCHES")
        self.ipo_tp_tranches = _norm_tranche_list(self.ipo_tp_tranches, "STRAT_IPO_TP_TRANCHES")
        if self.ipo_trail_pct < 0:
            raise ValueError("STRAT_IPO_TRAIL_PCT must be >= 0")
        if not 0 <= self.ipo_reentry_drop_pct < 100:
            raise ValueError("STRAT_IPO_REENTRY_DROP_PCT must be in [0, 100)")

        if self.check_minutes <= 0:
            raise ValueError("STRAT_CHECK_MINUTES must be > 0")
        if self.order_ttl_min <= 0:
            raise ValueError("STRAT_ORDER_TTL_MIN must be > 0")
        if self.max_dca_buys < 0:
            raise ValueError("STRAT_MAX_DCA_BUYS must be >= 0")
        if self.entry_amount < 0:
            raise ValueError("STRAT_ENTRY must be >= 0")
        if self.dca_amount < 0:
            raise ValueError("STRAT_DCA must be >= 0")
        if self.max_budget < 0:
            raise ValueError("STRAT_MAX_BUDGET must be >= 0")
        if self.adopt_cost < 0:
            raise ValueError("STRAT_ADOPT_COST must be >= 0")
        if self.trend_topup <= 0:
            raise ValueError("STRAT_TREND_TOPUP must be > 0")
        if not 0 <= self.entry_discount_pct < 100:
            raise ValueError("STRAT_ENTRY_DISCOUNT_PCT must be in [0, 100)")
        if self.dca_drop_pct <= 0:
            raise ValueError("STRAT_DCA_DROP_PCT must be > 0")
        if self.takeprofit_pct < 0 or (self.enable_takeprofit and self.takeprofit_pct == 0):
            raise ValueError("STRAT_TAKEPROFIT_PCT must be > 0 when take-profit is enabled")
        if self.stop_loss_pct < 0:
            raise ValueError("STRAT_STOP_LOSS_PCT must be >= 0")
        for attr, env_key, strictly_pos in (
            ("sl_disaster_buffer_ratio", "STRAT_SL_DISASTER_BUFFER_RATIO", False),
            ("sl_disaster_vol_multiplier", "STRAT_SL_DISASTER_VOL_MULTIPLIER", False),
            ("sl_disaster_buffer_min_pct", "STRAT_SL_DISASTER_BUFFER_MIN_PCT", False),
            ("sl_disaster_buffer_max_pct", "STRAT_SL_DISASTER_BUFFER_MAX_PCT", True),
            ("sl_trend_defer_max_sec", "STRAT_SL_TREND_DEFER_MAX_SEC", False),
            ("sl_bounce_min_recovery_pct", "STRAT_SL_BOUNCE_MIN_RECOVERY_PCT", False),
            ("sl_bounce_pullback_pct", "STRAT_SL_BOUNCE_PULLBACK_PCT", False),
            ("sl_bounce_ratchet_k", "STRAT_SL_BOUNCE_RATCHET_K", False),
            ("sl_bounce_min_pullback_pct", "STRAT_SL_BOUNCE_MIN_PULLBACK_PCT", False),
        ):
            val = finite(env_key, getattr(self, attr))
            setattr(self, attr, val)
            if (val <= 0) if strictly_pos else (val < 0):
                raise ValueError(f"{env_key} must be {'> 0' if strictly_pos else '>= 0'}")
        self.trend_interval = integer("STRAT_TREND_INTERVAL", self.trend_interval)
        if self.trend_interval <= 0:
            raise ValueError("STRAT_TREND_INTERVAL must be > 0")
        self.regime_min_samples = integer("STRAT_REGIME_MIN_SAMPLES", self.regime_min_samples)
        regime_capacity = MarketRegimeService.horizon_sample_capacity("long", self.trend_interval)
        if not 3 <= self.regime_min_samples <= regime_capacity:
            raise ValueError(f"STRAT_REGIME_MIN_SAMPLES must be in [3, {regime_capacity}]")

        percentage_names = ("STRAT_TOTAL_BUDGET", "STRAT_ALLOC_PCT", "STRAT_ENTRY_PCT", "STRAT_DCA_PCT")
        values = tuple(
            finite(name, value)
            for name, value in zip(percentage_names, (self.total_budget, self.alloc_pct, self.entry_pct, self.dca_pct))
        )
        self.total_budget, self.alloc_pct, self.entry_pct, self.dca_pct = values
        if not any(value != 0 for value in values):
            if self.adopt_cost <= 0:
                if self.entry_amount <= 0:
                    raise ValueError("STRAT_ENTRY must be > 0 when fixed sizing is configured")
                if self.max_budget <= 0:
                    raise ValueError("STRAT_MAX_BUDGET must be > 0 when fixed sizing is configured")
                if self.max_dca_buys > 0 and self.dca_amount <= 0:
                    raise ValueError("STRAT_DCA must be > 0 when STRAT_MAX_DCA_BUYS > 0")
            return
        if self.total_budget <= 0:
            raise ValueError("STRAT_TOTAL_BUDGET must be > 0 when percentage sizing is configured")
        for name, value in zip(percentage_names[1:], values[1:]):
            if not 0 < value <= 100:
                raise ValueError(f"{name} must be in (0, 100] when percentage sizing is configured")

    _DEFAULT_DICT_FIELDS = {
        "currency": "USDC", "entry_amount": 50.0, "entry_discount_pct": 0.2,
        "dca_amount": 30.0, "dca_drop_pct": 2.0, "check_minutes": 60.0,
        "takeprofit_pct": 5.0, "max_budget": 500.0, "max_dca_buys": 10,
        "enable_takeprofit": True, "order_ttl_min": 120.0,
    }

    @classmethod
    def from_env(cls, env: dict | None = None) -> "StratParams":
        """Load an explicit profile; missing financial policy is a startup error."""
        core_cfg = load_common_core_strat_env(env, include_entry_dca=True)
        b, f, i = required_bool_env, required_float_env, required_int_env
        return cls(
            **core_cfg,
            total_budget=f("STRAT_TOTAL_BUDGET", env),
            alloc_pct=f("STRAT_ALLOC_PCT", env),
            entry_pct=f("STRAT_ENTRY_PCT", env),
            dca_pct=f("STRAT_DCA_PCT", env),
            adopt_cost=f("STRAT_ADOPT_COST", env),
            adopt_qty=f("STRAT_ADOPT_QTY", env),
            reentry_drop_pct=f("STRAT_REENTRY_DROP_PCT", env),
            reentry_adaptive=b("STRAT_REENTRY_ADAPTIVE", env),
            shadow_k_reentry=f("SHADOW_K_REENTRY", env),
            reentry_sl_bounce_pct=f("STRAT_REENTRY_SL_BOUNCE_PCT", env),
            tp_tranches=_parse_tranches(defined_env("STRAT_TP_TRANCHES", env)),
            tp_trend_hold=b("STRAT_TP_TREND_HOLD", env),
            tp_regime_gate=False,
            tp_trend_min_pct=f("STRAT_TP_TREND_MIN_PCT", env),
            tp_trail_pct=f("STRAT_TP_TRAIL_PCT", env),
            tp_trail_profit_floor_pct=max(0.0, f("STRAT_TP_TRAIL_PROFIT_FLOOR_PCT", env)),
            trend_overlay=b("STRAT_TREND_OVERLAY", env),
            trend_sma_n=i("STRAT_TREND_SMA_N", env),
            trend_interval=i("STRAT_TREND_INTERVAL", env),
            regime_min_samples=i("STRAT_REGIME_MIN_SAMPLES", env),
            trend_topup=f("STRAT_TREND_TOPUP", env),
            trend_trail_pct=f("STRAT_TREND_TRAIL_PCT", env),
            trend_exit_break=b("STRAT_TREND_EXIT_BREAK", env),
            tp_trail_adaptive=b("STRAT_TP_TRAIL_ADAPTIVE", env),
            tp_trail_k=f("STRAT_TP_TRAIL_K", env),
            tp_trail_min=f("STRAT_TP_TRAIL_MIN", env),
            tp_trail_max=f("STRAT_TP_TRAIL_MAX", env),
            tp_trail_vol_interval=i("STRAT_TP_TRAIL_VOL_INTERVAL", env),
            dca_trend_brake=b("STRAT_DCA_TREND_BRAKE", env),
            dca_brake_min_pct=f("STRAT_DCA_BRAKE_MIN_PCT", env),
            dca_spacing_growth_pct=max(0.0, f("STRAT_DCA_SPACING_GROWTH_PCT", env)),
            dca_vol_scale_k=f("STRAT_DCA_VOL_SCALE_K", env),
            dca_vol_ref=f("STRAT_DCA_VOL_REF", env),
            dca_vol_interval=i("STRAT_DCA_VOL_INTERVAL", env),
            ipo_tp_tranches=_parse_tranches(
                defined_env("STRAT_IPO_TP_TRANCHES", env), key_name="STRAT_IPO_TP_TRANCHES"
            ),
            ipo_trail_pct=f("STRAT_IPO_TRAIL_PCT", env),
            ipo_reentry_drop_pct=f("STRAT_IPO_REENTRY_DROP_PCT", env),
            **load_common_mhdpa_env(env, include_spot_sl=True),
        )


def _new_state() -> dict:
    return {
        "cycle": 1, "qty": 0.0, "cost": 0.0, "spent": 0.0, "dca_buys": 0,
        "entry_price": None, "last_buy_price": None,
        "cycle_fees": 0.0, "realized_gross": 0.0, "realized_net": 0.0, "fees_total": 0.0,
        "last_sell_price": None, "last_exit_kind": None, "sl_low": None,
        "post_sell_peak": None, "post_sell_trough": None, "last_sell_ts": None,
        "trail_peak": None, "trail_stop": None, "tp_sold_levels": [],
        "trend_mode": False, "trend_peak": None, "trend_confirm_count": 0,
        "orders": [], "pending_intent": None, "pending_exit": None,
        "placement_backoffs": {}, "ledger_reconcile_required": False,
        "surge_active": False, "surge_peak": None,
        "slow_grind_active": False, "slow_grind_peak": None, "entry_ts": None,
        "adopted": False, "ipo_matured": False, "ipo_peak": None, "ipo_trough": None,
        "sl_bounce_state": {}, "sl_episode_state": {}, "reentry_state": {}, "tp_ride_state": {},
    }


class Strategy(BaseSpotMixin):
    venue_label = "Kraken"
    _cost_state_key = "cost"
    _spent_state_key = "spent"
    _qty_eps = 1e-12
    _vol_default_source = "default"

    def __init__(self, client: "StrategyExecutor", pair: str, params: StratParams,
                 dry_run: bool = True, desktop: bool = False,
                 initial_state: dict | None = None,
                 replay_mode: bool = False, state_dir: str | None = None,
                 notifier: Callable[..., None] | None = None,
                 notification_source: str = "kraken", venue_label: str = "Kraken",
                 fee_note: str = _DEFAULT_FEE_NOTE,
                 regime_service: MarketRegimeService | None = None,
                 observe_only: bool = False):
        self.client = client
        self.pair = pair
        self._notifier = notifier
        self.notification_source = notification_source
        self.venue_label = venue_label
        self.fee_note = fee_note
        self._regime_service = regime_service or MarketRegimeService()
        self._regime_bar_context = None
        resolved_state_file = (
            state_path_for(pair) if state_dir is None else state_path_for(pair, state_dir)
        )
        self._init_common_spot_runtime_state(
            params,
            state_file=resolved_state_file,
            initial_state=initial_state,
            dry_run=dry_run,
            desktop=desktop,
            replay_mode=replay_mode,
            observe_only=observe_only,
        )
        self._surge_replay_closes = (
            deque(maxlen=max(1, round(self.p.surge_window_hours / (max(1.0, safe_pos_float(self.p.trend_interval, 1.0)) / 60.0))) + 1)
            if self.replay_mode and params.surge_guard and params.surge_window_hours > 0 and params.surge_move_pct > 0
            else None
        )
        self._max_active_surge_vol = 0.0
        self._surge_win_check_ts: list[float] = []
        try:
            precision = client.pair_precision(pair)
        except ProviderError as exc:
            raise RuntimeError(f"Cannot start {pair}: venue precision is unavailable") from exc
        if precision is None:
            raise RuntimeError(f"Cannot start {pair}: venue returned no pair metadata")
        self.price_dec = precision.price_decimals
        self.vol_dec = precision.volume_decimals
        self.ordermin = precision.order_min
        self._simulated_ts: float | None = None
        self._order_lifecycle = TrackedOrderLifecycle(
            StrategyExecutorLifecycleApi(client),
            provider_name=self.venue_label,
            venue=self.venue_label,
            missing_confirmations=2,
            retry_on_lookup_error=False,
        )

    def _emit(self, **event) -> None:
        """Send an event through the venue sink or legacy compatibility wrapper."""
        if not self.replay_mode:
            (self._notifier or notify)(**event)

    # -- Persistence -----------------------------------------------------------
    @staticmethod
    def _sanitize_state_dict(state: dict | None) -> dict:
        state = sanitize_common_spot_state(
            state,
            _new_state,
            nonneg_float_keys=("qty", "cost", "spent", "cycle_fees", "fees_total"),
            signed_float_keys=("realized_gross", "realized_net"),
            nonneg_int_keys=("dca_buys", "trend_confirm_count"),
            pos_float_keys=(
                "entry_price", "last_buy_price", "last_sell_price", "sl_low",
                "post_sell_peak", "post_sell_trough", "last_sell_ts", "trail_peak",
                "trail_stop", "trend_peak", "surge_peak", "slow_grind_peak", "entry_ts",
                "ipo_peak", "ipo_trough",
            ),
            bool_keys=("trend_mode", "ledger_reconcile_required", "surge_active", "slow_grind_active", "adopted", "ipo_matured"),
            dict_keys=("placement_backoffs", "sl_bounce_state", "sl_episode_state", "reentry_state", "tp_ride_state"),
            order_id_key="txid",
            lowercase_order_side=True,
            order_pos_float_keys=("vol", "price"),
            order_nonneg_float_keys=("amount", "ts"),
            order_bool_keys=("market", "cancel_requested"),
        )
        pe = state.get("pending_exit")
        if isinstance(pe, dict) and "soft_floor" in pe:
            pe["soft_floor"] = _parse_bool_flag(pe.get("soft_floor"), False)
        raw_sold = state.get("tp_sold_levels")
        clean_sold: list[int] = []
        if isinstance(raw_sold, (list, tuple)):
            for item in raw_sold:
                idx_i = safe_nonneg_int(item, default=None)
                if idx_i is not None and idx_i not in clean_sold:
                    clean_sold.append(idx_i)
        state["tp_sold_levels"] = clean_sold
        return state

    def _persist_pending_intent(self, pending: dict | None) -> None:
        self._persist_pending_state_slot(
            "pending_intent", pending, require_write=True, error_cls=ProviderError
        )

    def _order_from_pending(self, pending: dict) -> dict:
        req_qty = safe_pos_float(pending.get("requested_qty"), 0.0)
        sub_qty = safe_pos_float(pending.get("submitted_qty"), None)
        eff_vol = sub_qty if sub_qty is not None else req_qty
        meta = pending.get("metadata")
        meta_amount = meta.get("amount") if isinstance(meta, dict) else None
        amount = safe_nonneg_float(pending.get("amount"), None) or safe_nonneg_float(meta_amount, 0.0)
        if 0.0 < eff_vol < req_qty and amount > 0.0:
            amount = amount * (eff_vol / req_qty)
        market_val = pending.get("market")
        if market_val is None and isinstance(meta, dict):
            market_val = meta.get("market")
        tranche_raw = pending.get("tranche_idx")
        if tranche_raw is None and isinstance(meta, dict):
            tranche_raw = meta.get("tranche_idx")
        tranche_idx = safe_nonneg_int(tranche_raw, default=None)
        order_doc = {
            "txid": clean_order_id(pending.get("order_id")) or "",
            "side": str(pending["side"]).lower(),
            "vol": eff_vol,
            "price": safe_pos_float(pending.get("requested_price"), 0.0),
            "amount": amount,
            "kind": pending.get("kind"),
            "market": _parse_bool_flag(market_val, False),
            "intent_id": clean_order_id(pending.get("intent_id")),
            "ts": safe_pos_float(pending.get("created_at"), self._now()),
        }
        if tranche_idx is not None:
            order_doc["tranche_idx"] = tranche_idx
        return order_doc

    # -- Helpers ---------------------------------------------------------------
    def _dust_safe_qty(self, qty: float) -> float:
        """Leave one volume tick to tolerate a venue's rounded balance."""
        qty_f = safe_pos_float(qty, default=None)
        if qty_f is None:
            return 0.0
        dust_decimals = self.vol_dec if self.vol_dec <= 2 else self.vol_dec - 1
        step = 10.0 ** -max(dust_decimals, 1)
        ticks = math.floor((qty_f + step * 1e-9) / step) - 1
        return round(max(ticks, 0) * step, self.vol_dec)

    @staticmethod
    def _insufficient_funds_error(error) -> bool:
        text = str(error or "").lower()
        return any(m in text for m in ("insufficient funds", "insufficient balance", "insufficient spot balance"))

    @staticmethod
    def _placement_backoff_key(side: str, kind: str) -> str:
        return f"{str(side).lower()}:{str(kind or 'UNKNOWN').upper()}"

    def _placement_backoff_remaining(self, side: str, kind: str) -> float:
        records = self.s.get("placement_backoffs")
        key = self._placement_backoff_key(side, kind)
        record = records.get(key) if isinstance(records, dict) else None
        if not isinstance(record, dict):
            return 0.0
        until_f, now_f = safe_float(record.get("until"), default=None), safe_float(self._now(), default=None)
        if now_f is None:
            return 0.0
        if until_f is None:
            records.pop(key, None)
            return 0.0
        max_until = now_f + _PLACEMENT_BACKOFF_CAP_SEC
        if until_f > max_until:
            record["until"] = max_until
            save_fn = getattr(self, "_save", None)
            if callable(save_fn):
                save_fn()
            return _PLACEMENT_BACKOFF_CAP_SEC
        rem = until_f - now_f
        return rem if rem > 0.0 else 0.0

    def _record_placement_backoff(self, side: str, kind: str, error) -> None:
        key = self._placement_backoff_key(side, kind)
        records = self.s.get("placement_backoffs")
        if not isinstance(records, dict):
            records = {}
            self.s["placement_backoffs"] = records
        previous = records.get(key) if isinstance(records.get(key), dict) else {}
        attempts = safe_nonneg_int(previous.get("attempts"), default=0) + 1
        delay = min(_PLACEMENT_BACKOFF_CAP_SEC, max(60.0, safe_pos_float(self.p.check_minutes, 1.0) * 60.0) * (2 ** min(attempts - 1, 10)))
        records[key] = {"attempts": attempts, "until": self._now() + delay, "reason": str(error)}
        self._save()
        log(f"  ! [STRAT] {side} {kind} insufficient funds -- operational cooldown {delay:.0f}s (refusal {attempts})")

    def _clear_placement_backoff(self, side: str, kind: str) -> None:
        records = self.s.get("placement_backoffs")
        if not isinstance(records, dict):
            self.s["placement_backoffs"] = {}
            return
        records.pop(self._placement_backoff_key(side, kind), None)

    # -- Placement & Cancellation ----------------------------------------------
    @staticmethod
    def _accepts_kwarg(fn, name: str) -> bool:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _place(self, side: str, vol: float, price: float, kind: str, amount: float = 0.0,
               market: bool = False, tranche_idx: int | None = None,
               post_only: bool | None = None) -> bool:
        market = _parse_bool_flag(market, False)
        clean_tranche = safe_nonneg_int(tranche_idx, default=None) if tranche_idx is not None else None
        s_norm = normalize_side(side)
        if s_norm in ("BUY", "SELL"):
            side = s_norm.lower()
        vol_f, price_f = safe_pos_float(vol, default=None), safe_pos_float(price, default=None)
        if vol_f is None or price_f is None:
            log(f"  ! [STRAT] invalid order parameters vol={vol!r} price={price!r} -- skipping")
            return False
        vol, price = round(vol_f, self.vol_dec), round(price_f, self.price_dec)
        _avg = self._avg() if (not market and str(side).lower() == "sell" and str(kind).upper() != "STOP") else None
        remaining = self._placement_backoff_remaining(side, kind) if not market else 0.0
        reject_msg = (
            f"price {price} <= 0 -- skipping"
            if price <= 0
            else f"volume {vol} < minimum order {self.ordermin} -- skipping"
            if vol <= 0 or (self.ordermin and vol < self.ordermin)
            else f"[GUARD] {kind} sell rejected: price {price} < avg {_avg:.6f} (profit-floor; STOP/MARKET excepted)"
            if _avg is not None and price < _avg
            else f"{side} {kind} in cooldown after insufficient funds ({remaining:.0f}s remaining)"
            if remaining > 0
            else "an unreconciled pre-submit intent exists -- not duplicating"
            if not self.dry_run and self.s.get("pending_intent")
            else None
        )
        if reject_msg is not None:
            log(f"  ! [STRAT] {reject_msg}")
            return False
        if self.dry_run:
            txid = self._next_paper_order_id()
            log(f"  [STRAT] [PAPER] {side.upper()} {kind}{' MKT' if market else ''} {vol} @ {price} {self.ccy}")
            paper_order = {
                "txid": txid, "side": side, "vol": vol, "price": price,
                "amount": amount, "kind": kind, "market": market, "ts": self._now(),
            }
            if clean_tranche is not None:
                paper_order["tranche_idx"] = clean_tranche
            self.s["orders"].append(paper_order)
            return True
        try:
            preflight = getattr(type(self.client), "preflight_order", None)
            if callable(preflight):
                preflight(self.client, self.pair, side, vol, None if market else price, market=market, kind=kind)
            intent_id = (
                f"spot-dca:{self.venue_label}:{self.pair}:cycle-{self.s.get('cycle', 1)}:"
                f"{kind}:{side}:{vol:.{self.vol_dec}f}:{price:.{self.price_dec}f}"
            )
            client_order_id = intent_client_order_id(self.venue_label, intent_id)
            if not client_order_id:
                raise ProviderError(f"{self.venue_label}: client_order_id unavailable for the lifecycle")
            meta_doc: dict[str, object] = {"amount": amount, "market": market}
            if clean_tranche is not None:
                meta_doc["tranche_idx"] = clean_tranche
            intent = self._order_lifecycle.new_intent(
                intent_id=intent_id, client_order_id=client_order_id, symbol=self.pair,
                side=side, requested_qty=vol, requested_price=price, kind=kind,
                metadata=meta_doc,
            )
            submit_outcome = getattr(type(self.client), "submit_outcome_with_intent", None)
            submit_with_intent = getattr(type(self.client), "submit_order_with_intent", None)

            def submit():
                for fn in (submit_outcome, submit_with_intent):
                    if callable(fn):
                        extra_kw = {"post_only": post_only} if (post_only is not None and self._accepts_kwarg(fn, "post_only")) else {}
                        return fn(
                            self.client, intent_id, self.pair, side, vol,
                            None if market else price, market=market, kind=kind,
                            reference_price=price if market else None, client_order_id=client_order_id,
                            **extra_kw,
                        )
                extra_kw = {"post_only": post_only} if (post_only is not None and self._accepts_kwarg(self.client.submit_order, "post_only")) else {}
                return self.client.submit_order(
                    self.pair, side, vol, None if market else price,
                    market=market, kind=kind, client_order_id=client_order_id,
                    **extra_kw,
                )

            def _log_place_failure(detail: str) -> bool:
                log(f"  ! [STRAT] {side} {kind} {detail}")
                return False

            tracked = self._order_lifecycle.submit(intent, persist=self._persist_pending_intent, submit=submit)
            if not tracked.order_known:
                submit_error = tracked.intent.get("submit_error")
                if tracked.outcome == "refused":
                    refusal = tracked.intent.get("refusal_reason") or "venue refusal"
                    self._persist_pending_intent(None)
                    if self._insufficient_funds_error(refusal):
                        self.s["ledger_reconcile_required"] = True
                        self._record_placement_backoff(side, kind, refusal)
                    return _log_place_failure("rejected definitively; the intent was released for safe reevaluation")
                if self._insufficient_funds_error(submit_error):
                    self.s["ledger_reconcile_required"] = True
                    if not market:
                        self._record_placement_backoff(side, kind, submit_error)
                    self._persist_pending_intent(None)
                    return _log_place_failure("rejected due to insufficient funds; the intent was released for safe reevaluation")
                return _log_place_failure("ambiguous submit; the intent stays persisted for reconciliation")
            txid = str(tracked.intent["order_id"])
            log(f"  [STRAT] {side.upper()} {kind} placed txid={txid} {vol} @ {price}")
            self._clear_placement_backoff(side, kind)
            if (order_id := clean_order_id(tracked.intent.get("order_id"))):
                if not any(clean_order_id(order.get("txid")) == order_id for order in self.s["orders"]):
                    self.s["orders"].append(self._order_from_pending(tracked.intent))
                self._persist_pending_state_slot("pending_intent", None)
            return True
        except (ProviderError, RuntimeError, ValueError) as e:
            if self._insufficient_funds_error(e):
                self.s["ledger_reconcile_required"] = True
                if not market:
                    self._record_placement_backoff(side, kind, e)
            log(f"  ! [STRAT] {side} {kind} failed: {e}")
            return False

    def _cancel_order(self, o: dict) -> bool:
        """Request cancellation without forgetting the order before terminal confirmation."""
        cancel_with_intent = getattr(type(self.client), "cancel_order_with_intent", None)
        return self._cancel_tracked_order(
            o,
            "txid",
            (
                lambda order: cancel_with_intent(
                    self.client, order.get("intent_id") or f"legacy-{self.pair}-{order['txid']}", self.pair, order["txid"]
                )
            )
            if callable(cancel_with_intent)
            else (lambda order: self.client.cancel_order(self.pair, order["txid"])),
            log_prefix="cancelled",
        )

    def _cancel_orders(self, side: str | None = None, *, exclude_market: bool = False) -> bool:
        """Request cancellation of selected orders; return False if any request fails."""
        orders = self.s["orders"]
        if not orders:
            return True
        selected = [
            o for o in list(orders)
            if (side is None or o["side"] == side) and not (exclude_market and is_market_order(o))
        ]
        ok = True
        for o in selected:
            ok = self._cancel_order(o) and ok
        return ok

    def _has_pending_market_exit(self) -> bool:
        return any(o["side"] == "sell" and is_market_order(o) for o in self.s["orders"])

    def _request_market_exit(self, price: float, kind: str, *, soft_floor: bool = False,
                             min_profit_pct: float | None = None) -> bool:
        """Persist exit ownership before cancellation, then sell reconciled holdings."""
        pending = self.s.get("pending_exit")
        soft_floor = _parse_bool_flag(soft_floor, False)
        if not isinstance(pending, dict) or (kind == "STOP" and pending.get("kind") != "STOP"):
            self.s["pending_exit"] = {"kind": kind, "soft_floor": soft_floor}
            if min_profit_pct is not None and kind != "STOP":
                self.s["pending_exit"]["min_profit_pct"] = min_profit_pct
        return self._continue_market_exit(price)

    def _continue_market_exit(self, price: float) -> bool:
        pending = self.s.get("pending_exit")
        if not isinstance(pending, dict):
            self.s["pending_exit"] = None
            return False
        if self.s.get("pending_intent") or self._has_pending_market_exit():
            return False
        self._save()
        if self._state_write_failed:
            return False
        exit_defer_msg = (
            "  [STRAT] exit pending: waiting for terminal cancellation and fill reconciliation"
            if not self._cancel_orders() or self.s["orders"]
            else None
        )
        if exit_defer_msg is None and self.s["qty"] <= 1e-12:
            if "fill_price" in pending:
                self._finalize_cycle_if_flat(pending, pending["fill_price"])
            return False
        kind = str(pending.get("kind") or "TP")
        reference = round(price * (0.995 if kind == "STOP" else 0.999), self.price_dec)
        if exit_defer_msg is None and "min_profit_pct" in pending and kind != "STOP":
            min_profit_pct = safe_nonneg_float(pending["min_profit_pct"], default=None)
            avg = safe_pos_float(self._avg(), default=None)
            if min_profit_pct is None or avg is None:
                exit_defer_msg = "  [STRAT] profit exit pending: invalid stored floor or cost basis"
            else:
                floor = safe_float(sr.tp_price(avg, min_profit_pct), default=None)
                ref_f = safe_pos_float(reference, default=None)
                if floor is None or ref_f is None or ref_f < floor:
                    exit_defer_msg = "  [STRAT] profit exit pending: current reference does not satisfy the stored floor"
        if exit_defer_msg is None and _parse_bool_flag(pending.get("soft_floor"), False) and kind != "STOP":
            floor = self._trail_profit_floor_price(self._avg() or 0.0)
            if floor is not None and reference < floor:
                exit_defer_msg = "  [STRAT] soft exit pending: current reference is below the configured floor"
        if exit_defer_msg is not None:
            log(exit_defer_msg)
            return False
        placed = self._place("sell", self._dust_safe_qty(self.s["qty"]), reference, kind=kind, market=True)
        if placed and kind == "STOP":
            self._emit(
                title=f"SL {self.pair}",
                body="Protective MARKET exit accepted; waiting for confirmed execution.",
                source=self.notification_source, price=price, desktop=self.desktop,
            )
        return placed

    # -- Reconciliation --------------------------------------------------------
    def reconcile(self, price: float) -> None:
        pending = self.s.get("pending_intent")
        if pending and not self.dry_run:
            submit_error = pending.get("submit_error") or pending.get("refusal_reason")
            if not clean_order_id(pending.get("order_id")) and self._insufficient_funds_error(submit_error):
                self.s["ledger_reconcile_required"] = True
                if not _parse_bool_flag(pending.get("market"), False):
                    self._record_placement_backoff(
                        str(pending.get("side") or "buy"), str(pending.get("kind") or "ENTRY"), submit_error
                    )
                self._persist_pending_intent(None)
                log(f"  ! [STRAT] released stale insufficient-funds pending intent ({pending.get('side')} {pending.get('kind')})")
            else:
                try:
                    result = self._order_lifecycle.reconcile(pending, persist=self._persist_pending_intent)
                except (ProviderError, RuntimeError, ValueError) as exc:
                    log(f"  ! [STRAT] unreconciled pending intent ({exc}) -- not resending")
                else:
                    if result.order_known:
                        if (order_id := clean_order_id(result.intent.get("order_id"))):
                            if not any(clean_order_id(order.get("txid")) == order_id for order in self.s["orders"]):
                                self.s["orders"].append(self._order_from_pending(result.intent))
                            self._persist_pending_state_slot("pending_intent", None)
                        log(f"  [STRAT] recovered intent {result.intent['side']} txid={result.intent['order_id']}")
                    elif result.outcome in {"absent", "retryable"}:
                        log("  [STRAT] intent absence confirmed -- the strategy may re-evaluate it")
        if not self.s.get("pending_exit"):
            exit_order = next((o for o in self.s["orders"] if o["side"] == "sell" and is_market_order(o)), None)
            if exit_order:
                self.s["pending_exit"] = {
                    "kind": exit_order.get("kind") or "TP",
                    "soft_floor": (self.s.get("trail_peak") is not None and not self._state_flag("trend_mode")),
                }
                self._save()
        for side in ("buy", "sell"):
            for o in [x for x in self.s["orders"] if x["side"] == side]:
                if o not in self.s["orders"]:
                    continue
                if self.dry_run:
                    if is_market_order(o):
                        fill_price = price
                    elif (side == "buy" and price <= o["price"]) or (side == "sell" and price >= o["price"]):
                        fill_price = o["price"]
                    else:
                        if (
                            o.get("side") == "buy"
                            and not _parse_bool_flag(o.get("cancel_requested"), False)
                            and sr.stale_buy_ttl_expired(
                                self._now(), safe_nonneg_float(o.get("ts")) or 0.0,
                                self.p.order_ttl_min, price, o["price"],
                            )
                        ):
                            self._log_and_cancel_stale_buy(o, "txid", "buy", "--")
                        continue
                    if o in self.s["orders"]:
                        self._remove(o)
                        self._apply_fill(o, o["vol"], fill_price, fee=0.0)
                    continue
                try:
                    status_with_intent = getattr(type(self.client), "order_status_with_intent", None)
                    if callable(status_with_intent):
                        status = status_with_intent(
                            self.client, o.get("intent_id") or f"legacy-{self.pair}-{o['txid']}", self.pair, o["txid"]
                        )
                    else:
                        status = self.client.order_status(self.pair, o["txid"])
                except ProviderError as e:
                    log(f"  ! [STRAT] status {o['txid']} failed: {e} -- keeping the order")
                    continue
                st = status.status
                terminal = st in ("closed", "canceled", "expired")
                total_vol = 0.0 if status.filled_qty is None else safe_nonneg_float(status.filled_qty, default=None)
                total_fee = 0.0 if status.fee is None else safe_float(status.fee, default=None)
                ord_px = safe_pos_float(o.get("price"), default=None)
                raw_cost = safe_nonneg_float(status.cost, default=None)
                total_cost = (
                    None
                    if (total_vol is None or ord_px is None)
                    else (
                        total_vol * ord_px
                        if (status.cost is None or (raw_cost == 0.0 and total_vol > 0))
                        else raw_cost
                    )
                )
                reported_price = (
                    None
                    if (total_cost is None or total_vol is None)
                    else safe_pos_float(total_cost / total_vol if total_vol > 0 else ord_px, default=None)
                )
                if total_vol is None or total_fee is None or ord_px is None or total_cost is None or reported_price is None:
                    log(f"  ! [STRAT] status {o['txid']} has an invalid execution -- keeping the order")
                    continue

                applied_vol = safe_nonneg_float(o.get("applied_vol"), 0.0)
                applied_cost = safe_nonneg_float(o.get("applied_cost"), 0.0)
                applied_fee = safe_float(o.get("applied_fee"), 0.0)
                ord_vol = safe_pos_float(o.get("vol"), default=0.0) or 0.0
                eps = max(1e-12, ord_vol * 1e-12)
                if total_vol + eps < applied_vol or total_cost + eps < applied_cost:
                    log(f"  ! [STRAT] status {o['txid']} regressed cumulatively (vol {total_vol}<{applied_vol}) -- not reapplying")
                    continue

                delta_vol = max(0.0, total_vol - applied_vol)
                delta_cost = max(0.0, total_cost - applied_cost)
                delta_fee = total_fee - applied_fee
                o["applied_vol"] = total_vol
                o["applied_cost"] = total_cost
                o["applied_fee"] = total_fee

                if delta_vol > eps:
                    fill_order = dict(o)
                    if o["side"] == "buy":
                        ord_amt = safe_nonneg_float(o.get("amount"), default=0.0) or 0.0
                        fill_order["amount"] = ord_amt * delta_vol / ord_vol if ord_vol > 0 else delta_cost
                        if applied_vol > eps and fill_order.get("kind") in {"DCA", "TREND_ENTRY"}:
                            fill_order["kind"] = f"{fill_order['kind']}_PARTIAL"
                    fill_price = delta_cost / delta_vol if delta_cost > 0 else reported_price
                    if terminal:
                        self._remove(o)
                    self._apply_fill(fill_order, delta_vol, fill_price, fee=delta_fee, final=False)
                elif abs(delta_fee) > eps:
                    self.s["cycle_fees"] += delta_fee
                    self.s["fees_total"] += delta_fee
                    self.s["realized_net"] -= delta_fee

                if terminal:
                    if o in self.s["orders"]:
                        self._remove(o)
                    if o["side"] == "sell":
                        if st == "closed" and total_vol > eps and (tr_i := safe_nonneg_int(o.get("tranche_idx"), default=None)) is not None:
                            sold_lvls = self.s.setdefault("tp_sold_levels", [])
                            if tr_i not in sold_lvls:
                                sold_lvls.append(tr_i)
                        self._finalize_cycle_if_flat(o, reported_price)
                    log(f"  [STRAT] {o['txid']} {st} (executed {total_vol}/{o['vol']})")
                elif (
                    o.get("side") == "buy"
                    and not _parse_bool_flag(o.get("cancel_requested"), False)
                    and sr.stale_buy_ttl_expired(
                        self._now(), safe_nonneg_float(o.get("ts")) or 0.0,
                        self.p.order_ttl_min, price, o["price"],
                    )
                ):
                    self._log_and_cancel_stale_buy(o, "txid", "buy", "--")

    def _emit_trade(
        self, status: str, side: str, price_str: str, qty: float, price: float,
        order_id=None, *, detail=None, paper_tag: bool = False, source: str | None = None,
    ) -> None:
        v_slug = normalize_venue_name(self.notification_source, default="") or str(self.notification_source).lower()
        emit_trade_notification(
            self._emit, status, side, self.pair, price_str, qty, qty * price, self.ccy, order_id,
            venue=self.notification_source, owner=f"{v_slug}_bot", detail=detail,
            prefix="[PAPER]" if (paper_tag and self.dry_run) else None,
            notify_kwargs={"source": source or self.notification_source, "price": price, "desktop": self.desktop},
        )

    def _apply_fill(self, o: dict, vol: float, price: float, fee: float,
                    *, final: bool = True) -> None:
        tag = "[PAPER] " if self.dry_run else ""
        self.s["cycle_fees"] += fee
        self.s["fees_total"] += fee
        self.s["realized_net"] -= fee
        px_str = format_price_log(price)
        oid = extract_order_id(o, default=None)
        if o["side"] == "buy":
            self._apply_buy_fill_accounting(o, vol, price, fallback_to_notional=True)
            self.s["tp_sold_levels"] = []
            if self.s.get("entry_ts") is None:
                self.s["entry_ts"] = self._shadow_prices[-1][0] if self._shadow_prices else self._now()
            if o.get("kind") == "TREND_ENTRY":
                self.s["trend_mode"] = True
                self.s["trend_peak"] = price
            avg = self._avg()
            avg_str = format_price_log(avg)
            log(f"  [STRAT] {tag}BUY FILLED {vol} @ {price} {self.ccy} ({o.get('kind')})  "
                f"qty={self.s['qty']:.8f} avg={avg:.{self.price_dec}f} fee={fee}")
            self._emit_trade(
                "FILLED", "BUY", px_str, vol, price, oid, paper_tag=True,
                detail=(
                    f"{o.get('kind')}", f"tot_qty {self.s['qty']:.2f}",
                    f"avg {avg_str}", f"dep {self.s['spent']:.0f} {self.ccy}",
                ),
            )
            self._cancel_orders("sell", exclude_market=True)
        else:
            avg = self._avg() or price
            avg_str = format_price_log(avg)
            gross = (price - avg) * vol
            net = gross - fee
            self.s["realized_gross"] += gross
            self.s["realized_net"] += gross
            self._release_sell_cost_basis(vol, avg)
            log(f"  [STRAT] {tag}SELL FILLED {vol} @ {price} {self.ccy}  "
                f"gross={gross:+.4f} cycle_fee={self.s['cycle_fees']:.4f} net={net:+.4f}")
            self._emit_trade(
                "FILLED", "SELL", px_str, vol, price, oid, paper_tag=True,
                detail=f"Net {net:+.2f} {self.ccy} (avg {avg_str}, fee {self.s['cycle_fees']:.2f}, Ntot {self.s['realized_net']:+.2f} {self.ccy})",
            )
            if final:
                if (tr_i := safe_nonneg_int(o.get("tranche_idx"), default=None)) is not None and tr_i not in (
                    sold_lvls := self.s.setdefault("tp_sold_levels", [])
                ):
                    sold_lvls.append(tr_i)
                self._finalize_cycle_if_flat(o, price)

    def _finalize_cycle_if_flat(self, o: dict, price: float) -> None:
        """Close a cycle once, only after terminal exit status."""
        dust_decimals = self.vol_dec if self.vol_dec <= 2 else self.vol_dec - 1
        dust = 2 * 10.0 ** -max(dust_decimals, 1)
        if abs(self.s["qty"]) < dust or (
            self.ordermin > 0
            and 0.0 < self.s["qty"] < self.ordermin
            and price > 0
            and self.s["qty"] * price < 1.0
        ):
            self._zero_position_exposure()
        if self.s["qty"] > 1e-12:
            return
        if self.dry_run:
            self._cancel_orders("buy")
            self._cancel_orders("sell", exclude_market=True)
        if self.s["orders"] or self.s.get("pending_intent"):
            pending = self.s.get("pending_exit") or {"kind": o.get("kind") or "TP"}
            pending["fill_price"] = price
            self.s["pending_exit"] = pending
            self._save()
            return
        if self._in_ipo_lifecycle():
            self.s["ipo_peak"] = max(
                safe_pos_float(self.s.get("ipo_peak"), 0.0) or 0.0,
                safe_pos_float(self.s.get("trail_peak"), 0.0) or 0.0,
                safe_pos_float(self.s.get("surge_peak"), 0.0) or 0.0,
                price,
            )
        self._reset_cycle_state(
            ("realized_gross", "realized_net", "fees_total", "adopted", "ipo_matured", "ipo_peak", "ipo_trough")
        )
        exit_ts = self._shadow_prices[-1][0] if self._shadow_prices else self._now()
        self._seed_post_exit_anchors(price, o.get("kind"), exit_ts)
        log(f"  [STRAT] === cycle closed; restarting (cycle {self.s['cycle']}) ===")

    # -- Decision logic --------------------------------------------------------
    def _is_trend_direction(
        self, regime: MarketRegimeDecision | None, expected_regime: str, client_tokens: tuple[str, ...]
    ) -> bool:
        if regime is not None and self._regime_matches(regime, expected_regime, min_samples=self.p.regime_min_samples):
            return True
        try:
            if hasattr(self.client, "trend"):
                t = self.client.trend(self.pair)
                if t and str(t).lower() in client_tokens:
                    return True
        except Exception:
            pass
        if regime is None:
            try:
                reg, _ = self._regime_context()
                if self._regime_matches(reg, expected_regime, min_samples=self.p.regime_min_samples):
                    return True
            except Exception:
                pass
        return False

    def _is_trend_up(self, regime: MarketRegimeDecision | None = None) -> bool:
        """Return True if an uptrend is identified via regime, trend_mode, or venue client."""
        return self._state_flag("trend_mode") or self._is_trend_direction(regime, "bull", ("up", "bull", "uptrend"))

    def _check_stop_loss(self, price: float) -> bool:
        """Close everything when unrealized loss crosses the anti-runaway threshold."""
        if (self.s.get("pending_exit") or {}).get("kind") == "STOP":
            if not self._has_pending_market_exit():
                self._continue_market_exit(price)
            return True
        if (sl_ctx := self._resolve_stop_loss_avg_and_loss_pct(price)) is None:
            return False
        avg, loss_pct = sl_ctx

        if not self.p.sl_mhdsl_enabled:
            if sr.hit_stop(avg, price, self.p.stop_loss_pct):
                if not self._has_pending_market_exit():
                    log(f"  [SL] [STRAT] STOP-LOSS: loss {loss_pct:.2f}% >= {self.p.stop_loss_pct}% -- SELLING EVERYTHING (cutting the loss)")
                    if not self._request_market_exit(price, "STOP"):
                        log("  [STRAT] STOP triggered; exit remains pending reconciliation or submission")
                return True
            return False
        if not self._in_mhdsl_territory(loss_pct):
            return False

        _, decision = self._evaluate_mhdsl_stop_decision(
            price, avg, include_shadow=not self.replay_mode
        )
        if decision.action == ExitAction.SELL and decision.should_exit:
            if not self._has_pending_market_exit():
                log(f"  [SL] [STRAT] MHDSL STOP-LOSS: loss {loss_pct:.2f}% >= {self.p.stop_loss_pct}% ({decision.reason}) -- SELLING EVERYTHING")
                if not self._request_market_exit(price, "STOP"):
                    log("  [STRAT] STOP triggered; exit remains pending reconciliation or submission")
            return True
        if decision.action == ExitAction.HOLD:
            self._handle_mhdsl_hold_decision(decision)
        return False

    def _trail_profit_floor_price(self, avg: float) -> float | None:
        """Return the minimum soft-exit price, rounded up to venue precision."""
        pct = safe_nonneg_float(self.p.tp_trail_profit_floor_pct, 0.0)
        if pct <= 0 or avg <= 0:
            return None
        scale = 10 ** self.price_dec
        return math.ceil(sr.tp_price(avg, pct) * scale - 1e-12) / scale

    def _maybe_adopt(self) -> None:
        """Adopt an existing account position instead of buying an entry."""
        if self.p.adopt_cost <= 0 or self._state_flag("adopted"):
            return
        not_fresh = self.s["qty"] > 1e-12 or bool(self.s["orders"]) or self.s["cycle"] != 1 or self.s["spent"] > 0
        qty: float | None = 0.0 if not_fresh else (safe_nonneg_float(self.p.adopt_qty) or 0.0)
        if not not_fresh and qty <= 0:
            try:
                precision = self.client.pair_precision(self.pair)
                raw_bal = self.client.free_balance(precision.base_asset if precision else "")
            except ProviderError as e:
                log(f"  ! [STRAT] adopt: cannot read the balance ({e})")
                return
            qty = 0.0 if raw_bal is None else safe_nonneg_float(raw_bal, None)
        if not_fresh or qty is None or qty <= 1e-12:
            log(
                "  [STRAT] adopt: the state is not fresh -- NOT adopting (cycle in progress)"
                if not_fresh
                else "  ! [STRAT] adopt: invalid balance on the base asset"
                if qty is None
                else "  [STRAT] adopt: balance 0 on the base asset -- waiting for the allocation"
            )
            return
        if self.p.adopt_qty <= 0:
            qty = self._dust_safe_qty(qty)
            if qty <= 0:
                return
        self.s["qty"] = qty
        self.s["cost"] = qty * self.p.adopt_cost
        self.s["entry_price"] = self.p.adopt_cost
        self.s["last_buy_price"] = self.p.adopt_cost
        self.s["adopted"] = True
        self._save()
        log(f"  [ADOPT] [STRAT] POSITION ADOPTED: {qty} @ {self.p.adopt_cost} {self.ccy} -- managing TP/DCA/SL")
        self._emit_trade(
            "ADOPTED", "BUY", format_price_log(self.p.adopt_cost), qty, self.p.adopt_cost,
            detail=f"TP+{self.p.takeprofit_pct}% DCA-{self.p.dca_drop_pct}% SL{self.p.stop_loss_pct}%",
            source=f"{self.notification_source}-bot",
        )

    _REPLAY_REGIME_CACHE: OrderedDict = OrderedDict()

    def _effective_surge_gain_pct(self) -> float:
        """Return the dynamic volatility-scaled or fixed parabolic surge trigger."""
        if not self.p.surge_dynamic:
            return self.p.surge_gain_pct
        try:
            vol = self._trail_vol_1h()
        except Exception:
            vol = None
        return sr.dynamic_surge_gain_pct(
            vol,
            min_gain_pct=self.p.surge_min_gain_pct,
            max_gain_pct=self.p.surge_max_gain_pct,
            vol_multiplier=self.p.surge_vol_multiplier,
            fallback_gain_pct=self.p.surge_gain_pct,
        )

    def _surge_window_move_pct(self, price: float, closes: list | None = None) -> float | None:
        """Calculate the configured-window move, or None when unavailable."""
        if not self.p.surge_window_hours or self.p.surge_window_hours <= 0:
            return None
        if closes is None:
            closes = self._surge_replay_closes if self._surge_replay_closes is not None else self._trend_closes()
        if not closes:
            return None
        window_bars = max(1, round(self.p.surge_window_hours / (max(1.0, safe_pos_float(self.p.trend_interval, 1.0)) / 60.0)))
        idx = -window_bars - (1 if self.replay_mode else 0)
        if abs(idx) > len(closes):
            return None
        past_price = safe_pos_float(closes[idx], None)
        if past_price is None:
            return None
        return (price - past_price) / past_price * 100.0

    @staticmethod
    def _sma_from_closes(closes: list | None, n: object) -> float | None:
        n_i = safe_pos_int(n, default=None)
        if not closes or n_i is None or len(closes) < n_i:
            return None
        window = [cf for c in closes[-n_i:] if (cf := safe_pos_float(c, None)) is not None]
        return sum(window) / n_i if len(window) == n_i else None

    # -- Common market regime and trend overlay --------------------------------
    def _trend_closes(self) -> list:
        """Return long-trend closes at the same cadence in live and replay."""
        if self.replay_mode:
            return [p for _, p in self._shadow_prices]
        try:
            return self.client.ohlc_closes(self.pair, self.p.trend_interval)
        except Exception as e:  # noqa: BLE001 - unavailable data yields an unknown regime.
            log(f"  [STRAT] regime OHLC fetch failed ({e}) - regime unavailable")
            return []

    def _regime_context(self) -> tuple[MarketRegimeDecision, list]:
        """Classify and reuse one completed-bar snapshot across regime policies."""
        if not self.replay_mode:
            now = self._now()
            interval_sec = max(60, self.p.trend_interval * 60)
            slot = safe_int(now // interval_sec, 0)
            refresh_epoch = slot * interval_sec + min(_REGIME_BAR_SETTLE_MAX_SEC, interval_sec / 4)
            cached = self._regime_bar_context
            if cached and cached[0] == slot:
                _, stable, decision, closes = cached
                if stable or now < refresh_epoch:
                    return decision, closes
        elif (
            len(self._shadow_prices) >= 2
            and type(self._regime_service) is MarketRegimeService
            and "evaluate_closes_for_horizon" not in self._regime_service.__dict__
            and "_trend_closes" not in self.__dict__
        ):
            sp = self._shadow_prices
            replay_key = (
                tuple(item[1] for item in sp),
                self.p.trend_interval,
                self._regime_service.evaluator.strength_threshold,
            )
            if getattr(self, "_replay_regime_key", None) == replay_key:
                dec, cl_tup = self._replay_regime_val
                return dec, list(cl_tup)
            cached_ctx = self._cache_get(Strategy._REPLAY_REGIME_CACHE, replay_key)
            if cached_ctx is not BaseSpotMixin._CACHE_MISS:
                self._replay_regime_key = replay_key
                self._replay_regime_val = cached_ctx
                dec, cl_tup = cached_ctx
                return dec, list(cl_tup)
            closes = self._trend_closes()
            decision = self._regime_service.evaluate_closes_for_horizon(
                closes, horizon="long", interval_min=self.p.trend_interval
            )
            cached_val = (decision, tuple(closes))
            self._replay_regime_key = replay_key
            self._replay_regime_val = cached_val
            self._cache_store(Strategy._REPLAY_REGIME_CACHE, replay_key, cached_val)
            return decision, closes
        closes = self._trend_closes()
        decision = self._regime_service.evaluate_closes_for_horizon(
            closes, horizon="long", interval_min=self.p.trend_interval
        )
        if not self.replay_mode and decision.fresh:
            self._regime_bar_context = (slot, now >= refresh_epoch, decision, closes)
        return decision, closes

    @staticmethod
    def _regime_matches(decision: MarketRegimeDecision | None, expected: str, *,
                        min_move_pct: float = 0.0, min_samples: int = 3) -> bool:
        """Apply policy thresholds without changing the shared classification."""
        if (
            decision is None or not decision.fresh or decision.regime != expected
            or (decision.n_samples or 0) < min_samples
        ):
            return False
        move = decision.fitted_move_pct
        return min_move_pct <= 0 or (move is not None and abs(move) >= min_move_pct)

    def _check_advanced_profit_guards(
        self, price: float, avg: float, held: float,
        closes: list | None = None, tick_time: float | None = None,
    ) -> bool:
        if not avg or held <= 1e-12:
            return False
        current_gain = (price - avg) / avg * 100.0

        # 1. Micro-gradient 2X Fast Profit Guard (Horizon 3)
        if (
            self.p.fast_profit_guard and self.p.takeprofit_pct > 0 and self.p.fast_profit_mult > 0
            and current_gain >= self.p.takeprofit_pct * self.p.fast_profit_mult
        ):
            triggered, gain, drop = sr.check_fast_profit_reversal(
                current_price=price, avg_cost=avg, base_tp_pct=self.p.takeprofit_pct,
                mult=self.p.fast_profit_mult, shadow_prices=self._shadow_prices,
                window_sec=self.p.fast_profit_window_min * 60.0, drop_pct=self.p.fast_profit_drop_pct,
                current_time=tick_time,
                min_ts=safe_nonneg_float(self.s.get("entry_ts"), default=None),
            )
            if triggered:
                exit_px = round(price * 0.999, self.price_dec)
                if self._request_market_exit(price, "TP"):
                    log(
                        f"  [STRAT] FAST PROFIT GUARD EXIT (+{gain:.2f}% gain, -{drop:.2f}% drop in "
                        f"{self.p.fast_profit_window_min:.0f}m) -> reference {exit_px}"
                    )
                    return True

        # 2. Parabolic Surge Guard (2-3 Day Exhaustion, Horizon 4)
        if self.p.surge_guard:
            surge_peak = max(safe_pos_float(self.s.get("surge_peak"), price), price)
            self.s["surge_peak"] = surge_peak
            peak_gain = (surge_peak - avg) / avg * 100.0
            is_armed = self._state_flag("surge_active")
            min_g = (
                min(self.p.surge_min_gain_pct, self.p.surge_max_gain_pct, self.p.surge_gain_pct)
                if self.p.surge_dynamic else self.p.surge_gain_pct
            )
            in_min_surge_zone = (
                is_armed
                or (min_g > 0 and peak_gain >= min_g)
                or (self.p.surge_move_pct > 0 and current_gain >= min_g * 0.8)
            )
            if self.replay_mode and in_min_surge_zone:
                v = self._trail_vol_1h()
                if v is not None and v > self._max_active_surge_vol:
                    self._max_active_surge_vol = v
            if (
                self.p.surge_dynamic and not in_min_surge_zone and min_g > 0
                and type(self)._effective_surge_gain_pct is Strategy._effective_surge_gain_pct
                and "_effective_surge_gain_pct" not in self.__dict__
                and type(self)._trail_vol_1h is Strategy._trail_vol_1h
                and "_trail_vol_1h" not in self.__dict__
            ):
                eff_surge_gain = min_g
            else:
                eff_surge_gain = self._effective_surge_gain_pct() if self.p.surge_dynamic else self.p.surge_gain_pct
            if (
                is_armed
                or (eff_surge_gain > 0 and peak_gain >= eff_surge_gain)
                or (self.p.surge_move_pct > 0 and current_gain >= eff_surge_gain * 0.8)
            ):
                window_move = self._surge_window_move_pct(price, None if self.replay_mode else closes)
                pos_surged = eff_surge_gain > 0 and (current_gain >= eff_surge_gain or peak_gain >= eff_surge_gain)
                if self.replay_mode and not pos_surged and self.p.surge_move_pct > 0 and current_gain >= eff_surge_gain * 0.8:
                    self._surge_win_check_ts.append(tick_time if tick_time is not None else self._now())
                if not is_armed:
                    win_surged = (
                        window_move is not None and self.p.surge_move_pct > 0
                        and window_move >= self.p.surge_move_pct and current_gain >= eff_surge_gain * 0.8
                    )
                    if pos_surged or win_surged:
                        is_armed = True
                        self.s["surge_active"] = True
                        log(f"  [STRAT] PARABOLIC SURGE ARMED (+{peak_gain:.2f}% peak gain, window move {window_move})")
                elif current_gain < self.p.takeprofit_pct:
                    self.s["surge_active"] = False
                    is_armed = False

                triggered, reason = sr.check_parabolic_surge_exhaustion(
                    current_price=price, avg_cost=avg, surge_peak=surge_peak,
                    surge_gain_pct=eff_surge_gain, exit_pullback_pct=self.p.surge_exit_pullback_pct,
                    window_move_pct=window_move, surge_move_pct=self.p.surge_move_pct, surge_active=is_armed,
                )
                if triggered:
                    exit_px = round(price * 0.999, self.price_dec)
                    floor_pct = sr.parabolic_surge_profit_floor_pct(eff_surge_gain, self.p.surge_exit_pullback_pct)
                    if self._request_market_exit(price, "TP", min_profit_pct=floor_pct):
                        log(f"  [STRAT] SURGE EXHAUSTION EXIT ({reason}) peak {surge_peak:.{self.price_dec}f} -> reference {exit_px}")
                        return True

        # 3. Slow-Grind Guard (1-3 Week Drift, Horizon 5)
        if self.p.slow_grind_guard:
            slow_peak = max(safe_pos_float(self.s.get("slow_grind_peak"), price), price)
            self.s["slow_grind_peak"] = slow_peak
            entry_ts = self.s.get("entry_ts")
            if entry_ts is not None and current_gain >= self.p.slow_grind_min_gain_pct:
                sma = self._sma_from_closes(closes, self.p.trend_sma_n)
                triggered, reason = sr.check_slow_grind_exhaustion(
                    current_price=price, avg_cost=avg, entry_ts=entry_ts,
                    current_ts=tick_time if tick_time is not None else self._now(),
                    min_days=self.p.slow_grind_days, min_gain_pct=self.p.slow_grind_min_gain_pct,
                    recent_peak=slow_peak, shadow_prices=self._shadow_prices,
                    flash_window_sec=self.p.slow_grind_flash_window_min * 60.0,
                    flash_drop_pct=self.p.slow_grind_flash_drop_pct,
                    structural_drop_pct=self.p.slow_grind_hourly_drop_pct, sma_value=sma,
                )
                if triggered:
                    exit_px = round(price * 0.999, self.price_dec)
                    if self._request_market_exit(price, "TP"):
                        log(f"  [STRAT] SLOW GRIND EXIT ({reason}) peak {slow_peak:.{self.price_dec}f} -> reference {exit_px}")
                        return True

        return False

    def _overlay_step(self, price: float, regime: MarketRegimeDecision,
                      closes: list, tick_time: float | None = None) -> bool:
        """Apply the regime overlay and return whether it handled the tick."""
        if self._state_flag("trend_mode"):
            avg = self._avg()
            if self._check_advanced_profit_guards(price, avg, self.s["qty"], closes, tick_time):
                return True
            peak = max(safe_pos_float(self.s.get("trend_peak"), price), price)
            self.s["trend_peak"] = peak
            if self.p.trend_trail_dynamic and avg:
                eff_trail = sr.dynamic_trend_trail_pct(
                    peak_gain_pct=(peak - avg) / avg * 100.0,
                    base_trail_pct=self.p.trend_trail_base_pct,
                    min_trail_pct=self.p.trend_trail_min_pct,
                    ratchet_k=self.p.trend_trail_ratchet_k,
                    gain_threshold_pct=self.p.trend_trail_gain_threshold,
                    surge_guard_active=self.p.surge_guard,
                )
            else:
                eff_trail = self.p.trend_trail_pct
            trail_stop = peak * (1 - eff_trail / 100)
            broke = False
            if self.p.trend_exit_break:
                sma = self._sma_from_closes(closes, self.p.trend_sma_n)
                broke = sma is not None and price < sma
            if (price <= trail_stop or broke) and self.s["qty"] > 1e-12:
                exit_px = round(price * 0.999, self.price_dec)
                if self._request_market_exit(price, "TP"):
                    log(f"  [STRAT] TREND EXIT ({'break' if broke else 'trailing'} "
                        f"{eff_trail:.2f}%) peak {peak:.{self.price_dec}f} -> reference {exit_px}")
            else:
                self._cancel_orders("sell", exclude_market=True)
            return True
        up = self._regime_matches(regime, "bull", min_samples=self.p.regime_min_samples)
        pending_trend_entry = next(
            (o for o in self.s["orders"] if o["side"] == "buy" and o.get("kind") == "TREND_ENTRY"), None
        )
        if pending_trend_entry:
            if not up:
                self._cancel_open("buy")
                log("  [STRAT] TREND ENTER cancelled: the signal vanished before the fill")
            return bool(up)
        if up and self.s["spent"] + self.p.trend_topup <= self.p.allocated_budget():
            if self.s["qty"] <= 1e-12:
                allowed, reason = self._evaluate_reentry_gate(price, regime, tick_time)
                if not allowed:
                    self._reentry_blocked_tick = (tick_time, price, reason)
                    log(f"  [STRAT] trend overlay entry blocked by re-entry: {reason}")
                    return False
            self._cancel_orders("buy")
            self._cancel_orders("sell")
            if self.s["orders"] or not self._place(
                "buy", self._qty_for(self.p.trend_topup, price), price,
                kind="TREND_ENTRY", amount=self.p.trend_topup,
            ):
                if self.s["qty"] <= 1e-12:
                    self._restore_reentry_state()
                return True
            log(f"  [STRAT] TREND ENTER pending: top-up {self.p.trend_topup} {self.ccy} @ {price} "
                f"(common {regime.horizon} regime: {regime.regime})")
            return True
        return False

    def _reconcile_venue_ledger(
        self, price: float, clean_ts: float | None, had_persisted_reconcile: bool
    ) -> bool:
        """Synchronize strategy holdings with the venue balance when flagged; return True to stop step."""
        def _finish_reconcile(result: bool, *, save: bool = True) -> bool:
            self.s["ledger_reconcile_required"] = False
            if save:
                self._save()
            return result

        held = self.s["qty"]
        unavail_reason: str | None = None
        ledger_qty: float | None = None
        try:
            precision = self.client.pair_precision(self.pair)
            base = precision.base_asset if precision else ""
            ledger_val = self.client.free_balance(base)
            if ledger_val is None:
                unavail_reason = "balance query returned None"
            else:
                ledger_qty = safe_nonneg_float(ledger_val, None)
                if ledger_qty is None:
                    unavail_reason = "invalid balance"
        except (ProviderError, TypeError, ValueError, OverflowError) as exc:
            unavail_reason = str(exc)
        if unavail_reason is not None or ledger_qty is None:
            log("  ! [STRAT] ledger reconciliation unavailable (" + str(unavail_reason) + "); decisions blocked")
            return True
        tolerance = max(2 * 10.0 ** -max(self.vol_dec, 1), 1e-12)
        free_ledger_qty = ledger_qty
        open_sell_qty = 0.0
        raw_cli = getattr(self.client, "_executor", getattr(self.client, "_inner", self.client))
        if callable(getattr(raw_cli, "open_orders", None)):
            try:
                open_rows = raw_cli.open_orders(self.pair)
            except Exception as exc:
                if ledger_qty + tolerance < held:
                    log(f"  ! [STRAT] ledger reconciliation deferred (open_orders query failed: {exc})")
                    return True
                open_rows = None
            if isinstance(open_rows, list):
                open_sell_qty = sum(
                    extract_remaining_qty(r, default=0.0)
                    for r in open_rows
                    if isinstance(r, dict) and extract_order_side(r) == "SELL"
                )
                if open_sell_qty > 0.0:
                    ledger_qty += open_sell_qty
            elif ledger_qty + tolerance < held:
                log("  ! [STRAT] ledger reconciliation deferred (open_orders query returned unavailable/non-list)")
                return True
        is_untradable_dust = (
            self.ordermin > 0
            and ledger_qty < self.ordermin
            and price > 0
            and ledger_qty * price < 1.0
        )
        if ledger_qty <= tolerance or is_untradable_dust:
            if held > 1e-12:
                closed_lbl = (
                    f"{base}=0"
                    if ledger_qty <= tolerance
                    else f"{base}={ledger_qty:.{self.vol_dec}f} < min {self.ordermin} dust"
                )
                log(f"  [STRAT] LEDGER RECONCILE: position closed on venue ({closed_lbl}); resetting cycle")
                prev_cost = safe_nonneg_float(self.s.get("cost")) or 0.0
                prev_avg = (prev_cost / held) if (held > 0 and prev_cost > 0) else 0.0
                inferred_exit_kind = "SL" if (prev_avg > 0 and price < prev_avg) else "TP"
                if (
                    is_kraken_tokenized_asset(self.pair)
                    and not self.dry_run
                    and held * price >= 5.0
                ):
                    self._emit_trade(
                        "FILLED",
                        "SELL",
                        format_price_log(price),
                        held,
                        price,
                        detail=f"external/AI close (avg {format_price_log(prev_avg or price)})",
                    )
                if self._in_ipo_lifecycle():
                    self.s["ipo_peak"] = max(
                        safe_pos_float(self.s.get("ipo_peak"), 0.0) or 0.0,
                        safe_pos_float(self.s.get("trail_peak"), 0.0) or 0.0,
                        safe_pos_float(self.s.get("surge_peak"), 0.0) or 0.0,
                        price,
                    )
                defaults = _new_state()
                for k in (
                    "qty", "cost", "spent", "cycle_fees", "dca_buys", "entry_price",
                    "last_buy_price", "entry_ts", "trail_peak", "trail_stop", "tp_sold_levels",
                    "trend_mode", "trend_peak", "trend_confirm_count", "pending_exit", "surge_active",
                    "surge_peak", "slow_grind_active", "slow_grind_peak", "sl_bounce_state",
                    "sl_episode_state", "tp_ride_state", "reentry_state",
                ):
                    self.s[k] = defaults[k]
                self._seed_post_exit_anchors(price, inferred_exit_kind, clean_ts if clean_ts is not None else self._now())
                return _finish_reconcile(True)
            return _finish_reconcile(False, save=had_persisted_reconcile)
        if ledger_qty + tolerance < held:
            log(
                f"  ! [STRAT] LEDGER RECONCILE: state qty={held:.{self.vol_dec}f} -> "
                f"available {base}={ledger_qty:.{self.vol_dec}f}; synchronizing state"
            )
            sold_ext = held - ledger_qty
            if (
                is_kraken_tokenized_asset(self.pair)
                and not self.dry_run
                and sold_ext * price >= 5.0
            ):
                self._emit_trade(
                    "FILLED",
                    "SELL",
                    format_price_log(price),
                    sold_ext,
                    price,
                    detail=f"external/AI partial sell (rem {ledger_qty:.{self.vol_dec}f})",
                )
            ratio = ledger_qty / held if held > 0 else 1.0
            self.s["qty"] = ledger_qty
            self.s["cost"] = (safe_nonneg_float(self.s.get("cost"), default=0.0) or 0.0) * ratio
            self.s["spent"] = (safe_nonneg_float(self.s.get("spent"), default=0.0) or 0.0) * ratio
            return _finish_reconcile(True)
        if (
            open_sell_qty > 0.0
            and held > tolerance
            and abs(free_ledger_qty - held) <= tolerance
        ):
            avg_existing = self._avg()
            if avg_existing is not None and avg_existing > 0.0:
                self.s["qty"] = ledger_qty
                self.s["cost"] = ledger_qty * avg_existing
                self.s["spent"] = ledger_qty * avg_existing
                return _finish_reconcile(True)
        if ledger_qty > held + tolerance and (ledger_qty - held) * price >= 5.0:
            log(
                f"  ! [STRAT] LEDGER RECONCILE: external BUY on venue ({base}: "
                f"{held:.{self.vol_dec}f} -> {ledger_qty:.{self.vol_dec}f}); synchronizing state"
            )
            fill_px = price
            fill_ts = clean_ts if clean_ts is not None else self._now()
            try:
                raw_cli = getattr(self.client, "_executor", getattr(self.client, "_inner", self.client))
                if hasattr(raw_cli, "get_orders"):
                    buy_rows = raw_cli.get_orders(self.pair, "BUY", 3600.0)
                    dict_rows = (
                        [(idx, r) for idx, r in enumerate(buy_rows) if isinstance(r, dict)]
                        if isinstance(buy_rows, list)
                        else []
                    )
                    if dict_rows:
                        _, latest_buy = max(
                            dict_rows,
                            key=lambda item: (extract_timestamp_s(item[1], default=0.0) or 0.0, item[0]),
                        )
                        cand_px = first_pos_float(
                            latest_buy.get("price"),
                            extract_order_price(latest_buy, default=None),
                            default=None,
                        )
                        if cand_px is not None:
                            fill_px = cand_px
                        cand_ts_sec = extract_timestamp_s(latest_buy, default=0.0) or 0.0
                        if cand_ts_sec > 0.0:
                            fill_ts = cand_ts_sec
            except Exception:
                pass
            added_cost = (ledger_qty - held) * fill_px
            self.s["qty"] = ledger_qty
            self.s["cost"] = (safe_nonneg_float(self.s.get("cost"), default=0.0) or 0.0) + added_cost
            self.s["spent"] = (safe_nonneg_float(self.s.get("spent"), default=0.0) or 0.0) + added_cost
            if held <= tolerance or self.s.get("entry_price") is None:
                self.s["entry_price"] = fill_px
                self.s["entry_ts"] = fill_ts
            else:
                self.s["dca_buys"] = safe_nonneg_int(self.s.get("dca_buys"), default=0) + 1
            self.s["last_buy_price"] = fill_px
            return _finish_reconcile(True)
        return _finish_reconcile(False, save=had_persisted_reconcile)

    # -- Step Pipeline Sub-Stages ----------------------------------------------
    def _step_sync_market(
        self, price: float, timestamp: float | None = None, high: float | None = None
    ) -> tuple[float, float, float, float, float | None] | None:
        """Stage 1: Validate market price, sync venue ledger, record shadow ticks, and check adoption."""
        clean_price = safe_pos_float(price, None)
        if clean_price is None or self.s.get("pending_intent"):
            log(
                "  ! [STRAT] invalid price -- deferring step"
                if clean_price is None
                else "  [STRAT] pre-submit intent in reconciliation -- deferring new decisions"
            )
            return None
        price = clean_price
        if high is not None:
            high = safe_pos_float(high, None)
        clean_ts = normalize_epoch_sec(timestamp, default=None, allow_zero=True)
        had_persisted_reconcile = self._state_flag("ledger_reconcile_required")
        held = self.s["qty"]
        if self.p.adopt_cost > 0 and not self._state_flag("adopted") and held <= 1e-12 and self.s.get("cycle", 1) == 1:
            self._maybe_adopt()
            if not self._state_flag("adopted"):
                return None
            held = self.s["qty"]
        if self.observe_only:
            tick_time = clean_ts if clean_ts is not None else self._now()
            self._shadow_prices.append((tick_time, price))
            if not self.dry_run and not self.s.get("orders"):
                self.s["ledger_reconcile_required"] = True
            else:
                return None
        if (
            not self.dry_run and self._state_flag("ledger_reconcile_required")
            and not self.s.get("orders")
        ):
            if self._reconcile_venue_ledger(price, clean_ts, had_persisted_reconcile):
                return None
        if self.observe_only:
            return None
        entry_px = sr.entry_price(price, self.p.entry_discount_pct)
        if clean_ts is not None:
            self.set_simulated_time(clean_ts)
            tick_time = clean_ts
        else:
            tick_time = self._now()
        self._shadow_prices.append((tick_time, price))
        if self._surge_replay_closes is not None:
            self._surge_replay_closes.append(price)
        return price, entry_px, held, tick_time, high

    def _in_ipo_lifecycle(self) -> bool:
        """Return True while the adopted IPO allocation is still in Phase 1 or awaiting Phase 2 maturation."""
        return (
            (safe_pos_float(getattr(self.p, "adopt_cost", 0.0), 0.0) or 0.0) > 0
            and (
                bool(getattr(self.p, "ipo_tp_tranches", None))
                or (safe_pos_float(getattr(self.p, "ipo_reentry_drop_pct", 0.0), 0.0) or 0.0) > 0
            )
            and not self._state_flag("ipo_matured")
        )

    def _evaluate_ipo_maturity_gate(
        self, price: float, regime: MarketRegimeDecision | None, regime_closes: list | tuple
    ) -> bool:
        """Gate Phase-1 -> Phase-2 transition until post-IPO valuation compression, history, and stabilization."""
        peak = max(
            safe_pos_float(self.s.get("ipo_peak"), 0.0) or 0.0,
            safe_pos_float(self.s.get("post_sell_peak"), 0.0) or 0.0,
            safe_pos_float(self.s.get("last_sell_price"), 0.0) or 0.0,
            price,
        )
        self.s["ipo_peak"] = peak
        if self.p.ipo_reentry_drop_pct <= 0:
            self.s["ipo_matured"] = True
            self._save()
            return True
        target_px = peak * (1.0 - self.p.ipo_reentry_drop_pct / 100.0)
        prev_trough = safe_pos_float(self.s.get("ipo_trough"), None)
        if prev_trough is None:
            if price > target_px:
                log(
                    f"  [STRAT] IPO Phase-1->2 gate: price {price:.{self.price_dec}f} > cooldown target "
                    f"{target_px:.{self.price_dec}f} (-{self.p.ipo_reentry_drop_pct}% from peak {peak:.{self.price_dec}f})"
                )
                return False
            trough = price
            self.s["ipo_trough"] = trough
        else:
            trough = min(prev_trough, price)
            self.s["ipo_trough"] = trough
        if len(regime_closes) < self.p.regime_min_samples:
            log(
                f"  [STRAT] IPO Phase-1->2 gate: waiting for history "
                f"({len(regime_closes)}/{self.p.regime_min_samples} {self.p.trend_interval}m bars)"
            )
            return False
        bounce_req = max(0.0, self.p.reentry_bear_bounce_pct)
        bounced = price >= trough * (1.0 + bounce_req / 100.0)
        in_bear = self.p.dca_trend_brake and self._regime_matches(
            regime, "bear", min_move_pct=self.p.dca_brake_min_pct, min_samples=self.p.regime_min_samples
        )
        if not bounced or in_bear:
            log(
                f"  [STRAT] IPO Phase-1->2 gate: waiting for stabilization "
                f"(price={price:.{self.price_dec}f}, trough={trough:.{self.price_dec}f}, bear={in_bear})"
            )
            return False
        self.s["ipo_matured"] = True
        self._clear_state_slots("last_sell_price", "post_sell_peak", "post_sell_trough")
        if self.exit_manager is not None:
            self.exit_manager.reentry_state.pop(self.pair, None)
        self._save()
        log(
            f"  [PHASE-2] [STRAT] {self.pair} IPO matured at {price:.{self.price_dec}f} "
            f"(peak {peak:.{self.price_dec}f}, trough {trough:.{self.price_dec}f}, bars {len(regime_closes)}) "
            "-- switching to cyclic DCA+TP"
        )
        self._emit(
            title=f"[PHASE-2] {self.pair} IPO matured @ {format_price_log(price)}",
            body=(
                f"Post-IPO compression -{self.p.ipo_reentry_drop_pct}% from peak {format_price_log(peak)} "
                f"and {len(regime_closes)} bars confirmed. Switching to normal cyclic DCA+TP."
            ),
            source=f"{self.notification_source}-bot",
            price=price,
            desktop=self.desktop,
        )
        return True

    def _step_evaluate_exits(
        self, price: float, held: float, *, tick_time: float
    ) -> tuple[bool, MarketRegimeDecision | None, list]:
        """Stage 2: Evaluate hard stop-loss, pending market exits, regime context, and trend overlay."""
        ipo_active = self._in_ipo_lifecycle()
        if held > 1e-12 and not ipo_active and self._check_stop_loss(price):
            return True, None, []
        if self._has_pending_market_exit():
            return True, None, []
        if self.s.get("pending_exit"):
            self._continue_market_exit(price)
            return True, None, []

        regime = None
        regime_closes = []
        needs_regime = self.p.trend_overlay or self.p.reentry_hybrid_enabled or ipo_active or (
            held > 1e-12 and (
                self.p.dca_trend_brake or self.p.tp_dynamic_flat
                or self.p.surge_guard or self.p.slow_grind_guard
            )
        )
        if needs_regime and not (
            self.replay_mode
            and "_regime_context" not in self.__dict__
            and "_trend_closes" not in self.__dict__
            and type(self._regime_service) is MarketRegimeService
            and "evaluate_closes_for_horizon" not in self._regime_service.__dict__
            and (
                (
                    self.p.trend_overlay and self._state_flag("trend_mode")
                    and not self.p.trend_exit_break and not self.p.slow_grind_guard
                )
                or (not self.p.trend_overlay and held <= 1e-12 and self._has_open("buy"))
            )
        ):
            regime, regime_closes = self._regime_context()

        self._reentry_blocked_tick = None
        if not ipo_active and self.p.trend_overlay and self._overlay_step(price, regime, regime_closes, tick_time=tick_time):
            return True, regime, regime_closes
        return False, regime, regime_closes

    def _step_evaluate_reentry(
        self,
        price: float,
        entry_px: float,
        regime: MarketRegimeDecision | None,
        tick_time: float,
        regime_closes: list | tuple = (),
    ) -> bool:
        """Stage 3: Evaluate flat-position re-entry gate and place initial ENTRY buy order."""
        if self._has_open("buy") or self.p.effective_entry_amount() <= 0:
            return False
        if self._in_ipo_lifecycle() and not self._evaluate_ipo_maturity_gate(price, regime, regime_closes):
            return False
        return self._execute_flat_reentry(
            price, entry_px, self.p.effective_entry_amount(), self.p.allocated_budget(),
            regime=regime, tick_time=tick_time,
        )

    def _is_soft_trailing_blocked(
        self, exit_px: float, profit_floor: float | None, *, prev_ride_state: dict | None = None
    ) -> bool:
        if profit_floor is None or exit_px >= profit_floor:
            return False
        if prev_ride_state:
            self.exit_manager.tp_ride_state[self.pair] = prev_ride_state
        log(
            f"  [STRAT] soft trailing blocked: reference {exit_px:.{self.price_dec}f} below the "
            f"profitable floor {profit_floor:.{self.price_dec}f}; hard stop stays MARKET"
        )
        return True

    def _evaluate_mdhtp_tp(
        self,
        price: float,
        avg: float,
        held: float,
        eff_tp: float,
        *,
        high: float | None = None,
        regime: MarketRegimeDecision | None = None,
        regime_closes: list | None = None,
        tick_time: float | None = None,
    ) -> bool:
        """Evaluate Multi-Horizon Dynamic Take-Profit (MDHTP); return True if tick TP handling is complete."""
        if self.exit_manager is None:
            self.exit_manager = self._init_exit_manager()
        if (
            not self.replay_mode
            or self.pair in self.exit_manager.tp_ride_state
            or (self.p.tp_trend_hold and self._is_trend_up(regime) and high is not None and high > price)
        ):
            eff_trail = self._effective_trail_pct()
        else:
            eff_trail = self.p.tp_trail_pct
        self._sync_mdhtp_config(eff_trail)

        inc_vol = not self.replay_mode
        inc_shd = bool(self.p.fast_profit_guard) or not self.replay_mode
        snapshot = self._create_position_snapshot(
            price, avg, held, regime=regime, include_vol=inc_vol, include_shadow=inc_shd, tick_time=tick_time
        )
        prev_ride_state = dict(self.exit_manager.tp_ride_state.get(self.pair, {}))
        if high is not None and high > price:
            high_snap = self._create_position_snapshot(
                high, avg, held, regime=regime, include_vol=inc_vol, include_shadow=inc_shd, tick_time=tick_time
            )
            existing_ride = self.exit_manager.tp_ride_state.get(self.pair)
            if isinstance(existing_ride, dict) and existing_ride.get("buy_price") is not None:
                ride_bp = safe_pos_float(existing_ride.get("buy_price"), None)
                if ride_bp is None or not math.isclose(ride_bp, avg, rel_tol=1e-9, abs_tol=1e-12):
                    self.exit_manager.tp_ride_state.pop(self.pair, None)
                    existing_ride = None
            if isinstance(existing_ride, dict):
                cur_peak = safe_pos_float(existing_ride.get("peak_price"), 0.0)
                if high > cur_peak:
                    existing_ride["peak_price"] = high
                    existing_ride["peak_gain"] = high_snap.gain_ratio
                    existing_ride["last_peak_time"] = high_snap.current_time_s
            elif snapshot.trend_up and self.exit_manager.config.tp_trend_ride_enabled:
                self.exit_manager.evaluate_take_profit(high_snap, custom_threshold=eff_tp / 100.0)
            prev_ride_state = dict(self.exit_manager.tp_ride_state.get(self.pair, {}))

        decision = self.exit_manager.evaluate_take_profit(snapshot, custom_threshold=eff_tp / 100.0)
        if decision.action == ExitAction.SELL and decision.should_exit:
            exit_px = round(price * 0.999, self.price_dec)
            use_soft = str(decision.reason or "").startswith("mdhtp_peak_pullback")
            profit_floor = self._trail_profit_floor_price(avg) if use_soft else None
            if use_soft and self._is_soft_trailing_blocked(exit_px, profit_floor, prev_ride_state=prev_ride_state):
                return True
            if self._request_market_exit(price, "TP", soft_floor=use_soft):
                log(f"  [STRAT] MDHTP EXIT ({decision.reason}) -> reference {exit_px}")
            return True
        if decision.reason == "not_in_tp_territory":
            self.s["trail_peak"] = None
            self.s["trail_stop"] = None
            self._cancel_orders("sell", exclude_market=True)
            return True
        if decision.action == ExitAction.HOLD:
            ride_state = self.exit_manager.tp_ride_state.get(self.pair)
            peak_px = (
                safe_pos_float(ride_state.get("peak_price"), None) if isinstance(ride_state, dict) else None
            ) or price
            self.s["trail_peak"] = peak_px
            if self._check_advanced_profit_guards(price, avg, held, regime_closes, tick_time):
                return True
            self._cancel_orders("sell", exclude_market=True)
            log(f"  [STRAT] above the TP, RIDING IT ({decision.reason}) (peak {peak_px:.{self.price_dec}f})")
            return True
        return False

    def _dispatch_take_profit(
        self,
        price: float,
        avg: float | None,
        held: float,
        *,
        high: float | None = None,
        regime: MarketRegimeDecision | None = None,
        regime_closes: list | None = None,
        tick_time: float | None = None,
    ) -> bool:
        """Manage take-profit (MDHTP, trailing stop, or classic/tranche limit sells). Return True to skip DCA."""
        if not (self.p.enable_takeprofit and avg):
            return False
        ipo_phase1 = self._in_ipo_lifecycle()
        tp_ref_price = high if high is not None else price
        if ipo_phase1:
            self.s["ipo_peak"] = max(safe_pos_float(self.s.get("ipo_peak"), 0.0) or 0.0, tp_ref_price)
        eff_tp = self.p.takeprofit_pct
        if not ipo_phase1 and self.p.tp_dynamic_flat and regime and regime.fresh and regime.regime == "sideways":
            thresh = getattr(getattr(self, "_regime_service", None), "evaluator", None)
            eff_tp = sr.dynamic_flat_tp_pct(
                strength=regime.strength,
                strength_threshold=getattr(thresh, "strength_threshold", 2.0),
                tp_min_pct=self.p.tp_min_pct,
                tp_max_pct=self.p.tp_max_pct,
                base_tp_pct=self.p.takeprofit_pct,
            )

        active_tranches = self.p.ipo_tp_tranches if (ipo_phase1 and self.p.ipo_tp_tranches) else self.p.tp_tranches
        has_multi_tranches = bool(active_tranches)
        sold_tranches = set(self.s.get("tp_sold_levels") or ()) if has_multi_tranches else set()
        hybrid_trail_tail = self.p.tp_trend_hold and len(active_tranches) > 1
        fixed_tranches_done = hybrid_trail_tail and all(
            idx in sold_tranches for idx in range(len(active_tranches) - 1)
        )
        if fixed_tranches_done:
            eff_tp = active_tranches[-1][0]
        trail_armed = safe_pos_float(self.s.get("trail_peak"), None) is not None
        trend_hold_active = (self.p.tp_trend_hold and not has_multi_tranches) or fixed_tranches_done
        if hybrid_trail_tail and not fixed_tranches_done and tp_ref_price >= sr.tp_price(avg, active_tranches[-1][0]):
            self.s["trail_peak"] = max(safe_pos_float(self.s.get("trail_peak"), tp_ref_price), tp_ref_price)
        if trend_hold_active and (trail_armed or tp_ref_price >= sr.tp_price(avg, eff_tp)):
            if not ipo_phase1 and self.p.tp_mdhtp_enabled and self._evaluate_mdhtp_tp(
                price, avg, held, eff_tp, high=high, regime=regime,
                regime_closes=regime_closes, tick_time=tick_time,
            ):
                return True
            peak = max(safe_pos_float(self.s.get("trail_peak"), tp_ref_price), tp_ref_price)
            self.s["trail_peak"] = peak
            if not ipo_phase1 and self._check_advanced_profit_guards(price, avg, held, regime_closes, tick_time):
                return True
            eff_trail = self.p.ipo_trail_pct if (ipo_phase1 and self.p.ipo_trail_pct > 0) else self._effective_trail_pct()
            candidate_stop = peak * (1 - eff_trail / 100)
            previous_stop = safe_pos_float(self.s.get("trail_stop"), default=None)
            trail_stop = max(candidate_stop, previous_stop or candidate_stop)
            self.s["trail_stop"] = trail_stop
            exit_px = round(price * 0.999, self.price_dec)
            profit_floor = self._trail_profit_floor_price(avg)
            if price <= trail_stop and self._is_soft_trailing_blocked(exit_px, profit_floor):
                return True
            if price <= trail_stop:
                if self._request_market_exit(price, "TP", soft_floor=True):
                    log(
                        f"  [STRAT] trailing: pullback {eff_trail:.2f}% from peak "
                        f"{peak:.{self.price_dec}f} -> exit reference {exit_px}"
                    )
                return True
            self._cancel_orders("sell", exclude_market=True)
            log(f"  [STRAT] above the TP, RIDING IT (peak {peak:.{self.price_dec}f}, trail-stop {trail_stop:.{self.price_dec}f})")
            return False

        if not (hybrid_trail_tail and not fixed_tranches_done):
            self._clear_state_slots("trail_peak", "trail_stop")
        if trend_hold_active:
            self._cancel_orders("sell", exclude_market=True)
            return False

        raw_tranches: list[tuple[int | None, float, float]] = (
            [(idx, pct, share) for idx, (pct, share) in enumerate(active_tranches)]
            if has_multi_tranches
            else [(None, eff_tp, 100.0)]
        )
        all_unsold = [item for item in raw_tranches if item[0] is None or item[0] not in sold_tranches]
        if not all_unsold:
            all_unsold = [(None, raw_tranches[-1][1], 100.0)]
        holding_trail_tail = hybrid_trail_tail and not fixed_tranches_done
        unsold = (
            [item for item in all_unsold if item[0] != len(active_tranches) - 1]
            if holding_trail_tail
            else all_unsold
        )

        sells = [o for o in self.s["orders"] if o["side"] == "sell"]

        def _order_rem_vol(order: dict) -> float:
            orig_v = safe_nonneg_float(order.get("vol"), 0.0) or 0.0
            applied_v = safe_nonneg_float(order.get("applied_vol"), 0.0) or 0.0
            return max(0.0, orig_v - applied_v)

        locked_by_slot: dict[int, PlannedTranche] = {}
        used_orders: set[int] = set()
        reserved_vol = 0.0
        for slot_i, (tr_idx, pct, _share) in enumerate(unsold):
            target_px = round(sr.tp_price(avg, pct), self.price_dec)
            if target_px <= 0:
                continue
            for o in sells:
                if id(o) in used_orders or _parse_bool_flag(o.get("cancel_requested"), False):
                    continue
                in_progress = bool(_parse_bool_flag(o.get("_replay_had_fill"), False)) or (safe_pos_float(o.get("applied_vol"), None) is not None)
                if not in_progress:
                    continue
                o_tr = safe_nonneg_int(o.get("tranche_idx"), default=None)
                if tr_idx is not None and o_tr is not None and o_tr != tr_idx:
                    continue
                o_rem = _order_rem_vol(o)
                if abs(o["price"] - target_px) / target_px <= 0.001 and 0 < o_rem <= held - reserved_vol + 1e-9:
                    locked_by_slot[slot_i] = PlannedTranche(
                        slot_idx=slot_i,
                        price=o["price"],
                        qty=o_rem,
                        tranche_idx=tr_idx,
                        locked=True,
                    )
                    used_orders.add(id(o))
                    reserved_vol += o_rem
                    break

        unstarted = [(slot_i, tr_idx, pct, share) for slot_i, (tr_idx, pct, share) in enumerate(unsold) if slot_i not in locked_by_slot]
        rem_pool = max(0.0, round(held - reserved_vol, self.vol_dec))
        tail_hold_share = active_tranches[-1][1] if holding_trail_tail else 0.0
        share_sum = sum(share for _, _, _, share in unstarted) + tail_hold_share
        planned_by_slot: dict[int, PlannedTranche] = dict(locked_by_slot)
        if unstarted and rem_pool > 0 and share_sum > 0:
            rem = rem_pool
            for u_pos, (slot_i, tr_idx, pct, share) in enumerate(unstarted):
                q = (
                    self._dust_safe_qty(rem)
                    if (u_pos == len(unstarted) - 1 and not holding_trail_tail)
                    else min(rem, round(rem_pool * share / share_sum, self.vol_dec))
                )
                rem = round(rem - q, self.vol_dec)
                if q > 0:
                    planned_by_slot[slot_i] = PlannedTranche(
                        slot_idx=slot_i,
                        price=round(sr.tp_price(avg, pct), self.price_dec),
                        qty=q,
                        tranche_idx=tr_idx,
                        locked=False,
                    )

        planned: list[PlannedTranche] = [planned_by_slot[slot_i] for slot_i in sorted(planned_by_slot)]
        if self.ordermin and any((not tr.locked) and tr.qty < self.ordermin for tr in planned):
            if not any(tr.locked for tr in planned):
                safe_held = self._dust_safe_qty(held)
                first_tr, first_pct, _ = unsold[0]
                planned = (
                    [
                        PlannedTranche(
                            slot_idx=0,
                            price=round(sr.tp_price(avg, first_pct), self.price_dec),
                            qty=safe_held,
                            tranche_idx=first_tr,
                            locked=False,
                        )
                    ]
                    if safe_held >= self.ordermin
                    else []
                )
            else:
                planned = [tr for tr in planned if tr.locked or tr.qty >= self.ordermin]

        ok = (
            len(sells) == len(planned)
            and all(not _parse_bool_flag(o.get("cancel_requested"), False) for o in sells)
            and all(
                abs(o["price"] - tr.price) / tr.price <= 0.001 and abs(_order_rem_vol(o) - tr.qty) <= 1e-9
                for o, tr in zip(
                    sorted(sells, key=lambda x: (x["price"], _order_rem_vol(x))),
                    sorted(planned, key=lambda tr: (tr.price, tr.qty)),
                )
            )
        )
        if not ok:
            for o in list(sells):
                if id(o) not in used_orders:
                    self._cancel_order(o)
            remaining_sells = [o for o in self.s["orders"] if o["side"] == "sell"]
            if len(remaining_sells) == len(used_orders):
                for tr in planned:
                    if tr.locked:
                        continue
                    self._place(
                        "sell", tr.qty, tr.price, kind="TP", tranche_idx=tr.tranche_idx,
                        post_only=False if (not self.dry_run and price >= tr.price) else None,
                    )
        return False

    def _dispatch_dca_buy(
        self, price: float, entry_px: float, regime: MarketRegimeDecision | None
    ) -> None:
        """Evaluate progressive/volatility-scaled DCA dip conditions and place BUY order."""
        if self._in_ipo_lifecycle():
            return
        effective_dca_drop = sr.progressive_dca_drop_pct(
            self.p.dca_drop_pct, self.p.dca_spacing_growth_pct, self.s["dca_buys"]
        )
        effective_dca_amount = self._effective_dca_amount()
        in_sl_bounce = bool(self.exit_manager is not None and self.pair in self.exit_manager.sl_bounce_state)
        if not (
            self.s["dca_buys"] < self.p.max_dca_buys
            and not in_sl_bounce
            and self.s["last_buy_price"]
            and sr.dca_price_hit(price, self.s["last_buy_price"], effective_dca_drop, self.p.reentry_tolerance_pct)
            and self.s["spent"] < self.p.allocated_budget()
            and not (
                self.p.dca_trend_brake
                and self._regime_matches(
                    regime, "bear", min_move_pct=self.p.dca_brake_min_pct, min_samples=self.p.regime_min_samples
                )
            )
            and not self._has_open("buy")
        ):
            return
        try:
            free_quote = self.client.free_balance(self.ccy)
            clean_quote = safe_nonneg_float(free_quote, None)
            if clean_quote is None:
                raise ValueError("quote balance is not a finite non-negative number")
        except Exception as exc:
            msg = (
                str(exc)
                if isinstance(exc, ValueError) and str(exc) == "quote balance is not a finite non-negative number"
                else f"quote balance unavailable ({exc})"
            )
            log(f"  [STRAT] DCA deferred: {msg}")
            return
        fee_rate_pct = safe_nonneg_float(getattr(self.client, "buy_fee_pct", None), default=0.0)
        affordable_quote = clean_quote / (1.0 + fee_rate_pct / 100.0) if fee_rate_pct > 0.0 else clean_quote
        available = min(affordable_quote, self.p.allocated_budget() - self.s["spent"])
        spend = min(effective_dca_amount, available)
        qty = self._qty_for(spend, entry_px)
        if spend < effective_dca_amount or qty * round(entry_px, self.price_dec) > available:
            entry_px = round(entry_px, self.price_dec)
            qty = math.floor(spend / entry_px * 10 ** self.vol_dec) / 10 ** self.vol_dec if entry_px > 0 else 0.0
        if qty <= 0 or qty < self.ordermin:
            log(f"  [STRAT] dip {price}: DCA skipped -- available {spend:.2f} {self.ccy} too small for a fill")
            return
        partial = " (resized to available funds/budget)" if spend < effective_dca_amount else ""
        log(
            f"  [STRAT] dip {price} <= {self.s['last_buy_price']}"
            f"*(1-{effective_dca_drop}%) (tol {self.p.reentry_tolerance_pct}%) -- DCA {spend:.0f}{partial}"
        )
        self._place("buy", qty, entry_px, kind="DCA", amount=spend)

    def _step_dispatch_orders(
        self,
        price: float,
        entry_px: float,
        held: float,
        *,
        high: float | None = None,
        regime: MarketRegimeDecision | None = None,
        regime_closes: list | None = None,
        tick_time: float | None = None,
    ) -> None:
        """Stage 4: Evaluate take-profit (MDHTP, trailing, or classic/tranche) and DCA order dispatch."""
        avg = self._avg()
        if held > 1e-12 and self.s.get("entry_ts") is None:
            self.s["entry_ts"] = self._shadow_prices[0][0] if self._shadow_prices else tick_time
        if self._dispatch_take_profit(
            price, avg, held, high=high, regime=regime, regime_closes=regime_closes, tick_time=tick_time
        ):
            return
        self._dispatch_dca_buy(price, entry_px, regime)

    def step(
        self,
        price: float,
        timestamp: float | None = None,
        high: float | None = None,
        low: float | None = None,
    ) -> None:
        sync_ctx = self._step_sync_market(price, timestamp=timestamp, high=high)
        if sync_ctx is None:
            return
        price, entry_px, held, tick_time, high = sync_ctx

        exited, regime, regime_closes = self._step_evaluate_exits(price, held, tick_time=tick_time)
        if exited:
            return

        if held <= 1e-12:
            self._step_evaluate_reentry(price, entry_px, regime, tick_time, regime_closes=regime_closes)
            return

        self._step_dispatch_orders(
            price, entry_px, held, high=high, regime=regime,
            regime_closes=regime_closes, tick_time=tick_time,
        )

    # -- Main Loop -------------------------------------------------------------
    def run(self) -> None:
        mode, exec_banner = self._resolve_run_mode_and_banner()
        log(f"  === {self.venue_label.upper()} STRATEGY STARTED ===")
        log(f"      pair       : {self.pair}   {exec_banner}")
        log(f"      mode       : {mode}")
        log(f"      entry      : {self.p.effective_entry_amount():.0f} {self.ccy} @ market-{self.p.entry_discount_pct}%")
        log(f"      DCA        : {self.p.effective_dca_amount_base():.0f} {self.ccy} at -{self.p.dca_drop_pct}% (max {self.p.max_dca_buys})")
        if self.p.pct_sizing_on():
            log(f"      SIZING %   : slice {self.p.alloc_pct}% * total {self.p.total_budget:.0f} "
                f"= {self.p.allocated_budget():.0f} {self.ccy} (entry {self.p.entry_pct}%, DCA {self.p.dca_pct}%)")
        if self.p.dca_spacing_growth_pct > 0:
            log(f"      DCA growth : +{self.p.dca_spacing_growth_pct}pp after each executed DCA")
        if self.p.dca_vol_scale_k:
            log(f"      DCA vol    : k={self.p.dca_vol_scale_k}, reference={self.p.dca_vol_ref}%, OHLC={self.p.dca_vol_interval}m")
        log(f"      take-profit: +{self.p.takeprofit_pct}%" if self.p.enable_takeprofit else "      take-profit: off")
        log(f"      BUDGET CAP : {self.p.allocated_budget():.0f} {self.ccy} / cycle")
        if self.fee_note:
            log(f"      ! {self.fee_note}; TP={self.p.takeprofit_pct}%")
        self._maybe_adopt()

        _live_ticks = 0
        _prev_had_orders = bool(self.s.get("orders"))

        def _log_status(price: float) -> None:
            nonlocal _live_ticks, _prev_had_orders
            _live_ticks += 1
            has_orders = bool(self.s.get("orders"))
            if not self.dry_run and not has_orders and (_live_ticks % 4 == 0 or _prev_had_orders):
                self.s["ledger_reconcile_required"] = True
            _prev_had_orders = has_orders
            avg = self._avg()
            pos = f"qty={self.s['qty']:.8f} avg={avg:.{self.price_dec}f}" if avg else "qty=0 (waiting for an entry)"
            log(
                f"  [STRAT] price={price}  {pos}  "
                f"NET={self.s['realized_net']:+.2f} (gross {self.s['realized_gross']:+.2f}, "
                f"fee {self.s['fees_total']:.2f}) {self.ccy}  ord={len(self.s['orders'])}"
            )

        self._run_strategy_loop(
            price_fn=lambda: self.client.get_current_price(self.pair),
            status_log_fn=_log_status,
            reload_external=True,
        )
