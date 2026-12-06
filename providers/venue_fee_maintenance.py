"""3-tier polymorphic venue fee optimization and reserve maintenance (BNB fee reserve, live fee tiers)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import importlib
import math
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Type

import botcore
from botcore import (
    FileLock,
    _parse_bool_flag,
    exact_pos_int,
    extract_order_id,
    extract_timestamp_s,
    is_cache_fresh,
    is_interval_due,
    load_env_stack,
    load_layered_env_config,
    normalize_side,
    require_pos_float,
    required_bool_env,
    required_float_env,
    required_int_env,
    resolve_now_ts,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import (
    VENUE_CAPABILITIES,
    clean_scalar_str,
    clean_upper_scalar,
    get_cachedb_dir,
    has_equity_suffix,
    normalize_venue_name,
)
from instrument_registry import casefold_get, resolve_kraken_tokenized_pair, symbols_for
from state_stores.cache_fee_schedule import CacheFeeScheduleStore
from state_stores.venue_fee_maintenance_state import VenueFeeMaintenanceStateStore

from .base import MarketDataProvider
from .execution_audit import ExecutionAudit, new_intent_id
from .hyperliquid_provider import HyperliquidProvider, _call_hl_info_read
from .kraken_provider import KrakenProvider
from .order_ohlc_utils import extract_remaining_qty
from .order_status_ssot import zero_fill_terminal_non_fill_status
from .quantity import BinanceOrderRules
from .strategy_executor import SubmissionRefused


VENUE_FEE_MAINTAINER_REGISTRY: Dict[str, Type["VenueFeeMaintainerBase"]] = {}

_REQUIRED_CFG_KEYS: tuple[str, ...] = (
    "FEE_MAINTENANCE_ENABLED",
    "FEE_MAINTENANCE_INTERVAL_SEC",
    "BINANCE_BNB_RESERVE_MIN_USDC",
    "BINANCE_BNB_RESERVE_TARGET_USDC",
    "BINANCE_BNB_MIN_FREE_USDC",
    "BINANCE_BNB_ORDER_STALE_SEC",
    "KRAKEN_IDLE_USDC_ALERT_MIN",
    "KRAKEN_IDLE_USDC_ALERT_COOLDOWN_SEC",
)


def load_fee_maintenance_config(cfg_map: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load and validate mandatory venue fee maintenance policy without static fallbacks."""
    if cfg_map is None:
        load_env_stack()
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        prov_paths = [
            os.path.join(root_dir, caps.code_dir, caps.provider_config_filename)
            for caps in VENUE_CAPABILITIES.values()
            if caps.code_dir and caps.provider_config_filename
        ]
        eff_map: Optional[Dict[str, Any]] = load_layered_env_config(*prov_paths, override_all_env=True)
        enabled = required_bool_env("FEE_MAINTENANCE_ENABLED", eff_map)
    else:
        eff_map = cfg_map
        for key in _REQUIRED_CFG_KEYS:
            if key not in cfg_map:
                raise KeyError(f"Missing mandatory fee maintenance setting: {key}")
        raw_enabled = cfg_map["FEE_MAINTENANCE_ENABLED"]
        s_en = raw_enabled if isinstance(raw_enabled, bool) else (clean_scalar_str(raw_enabled) or "").lower()
        if s_en in {True, "1", "true", "yes", "on"}:
            enabled = True
        elif s_en in {False, "0", "false", "no", "off"}:
            enabled = False
        else:
            raise ValueError(f"Invalid boolean for FEE_MAINTENANCE_ENABLED: {raw_enabled!r}")
    interval_sec = require_pos_float(required_int_env("FEE_MAINTENANCE_INTERVAL_SEC", eff_map), "FEE_MAINTENANCE_INTERVAL_SEC")
    reserve_min = require_pos_float(required_float_env("BINANCE_BNB_RESERVE_MIN_USDC", eff_map), "BINANCE_BNB_RESERVE_MIN_USDC")
    reserve_target = require_pos_float(required_float_env("BINANCE_BNB_RESERVE_TARGET_USDC", eff_map), "BINANCE_BNB_RESERVE_TARGET_USDC")
    min_free_usdc = require_pos_float(required_float_env("BINANCE_BNB_MIN_FREE_USDC", eff_map), "BINANCE_BNB_MIN_FREE_USDC")
    stale_sec = require_pos_float(required_int_env("BINANCE_BNB_ORDER_STALE_SEC", eff_map), "BINANCE_BNB_ORDER_STALE_SEC")
    kr_idle_min = require_pos_float(required_float_env("KRAKEN_IDLE_USDC_ALERT_MIN", eff_map), "KRAKEN_IDLE_USDC_ALERT_MIN")
    kr_cooldown_sec = require_pos_float(required_int_env("KRAKEN_IDLE_USDC_ALERT_COOLDOWN_SEC", eff_map), "KRAKEN_IDLE_USDC_ALERT_COOLDOWN_SEC")

    if reserve_min >= reserve_target:
        raise ValueError(
            f"BINANCE_BNB_RESERVE_MIN_USDC ({reserve_min}) must be strictly below BINANCE_BNB_RESERVE_TARGET_USDC ({reserve_target})"
        )
    if min_free_usdc < reserve_target:
        raise ValueError(
            f"BINANCE_BNB_MIN_FREE_USDC ({min_free_usdc}) must be >= BINANCE_BNB_RESERVE_TARGET_USDC ({reserve_target})"
        )
    return {
        "enabled": enabled,
        "interval_sec": interval_sec,
        "state_max_age_sec": interval_sec * 6.0,
        "binance_bnb_reserve_min_usdc": reserve_min,
        "binance_bnb_reserve_target_usdc": reserve_target,
        "binance_bnb_min_free_usdc": min_free_usdc,
        "binance_bnb_order_stale_sec": stale_sec,
        "kraken_idle_usdc_alert_min": kr_idle_min,
        "kraken_idle_usdc_alert_cooldown_sec": kr_cooldown_sec,
    }


_FEE_SCHEDULE_EXCHANGE_KEYS: frozenset[str] = frozenset({
    "ts",
    "fee_spec",
    "by_symbol",
    "symbol_limits",
    "spot_bnb_burn",
    "bnb_free",
    "bnb_locked",
    "bnb_price_usdc",
    "held_bnb_usdc",
    "effective_bnb_usdc",
    "free_usdc",
    "volume_30d_usd",
    "idle_usdc",
    "active_referral_discount",
    "active_staking_discount",
})
_FEE_MAINTENANCE_WORKFLOW_KEYS: frozenset[str] = frozenset({
    "ts",
    "has_pending_bnb_order",
    "retry_soon",
    "topup_action",
    "placed_order_id",
    "canceled_stale_ids",
    "bnb_burn_error",
    "last_bnb_burn_error_ts",
    "last_idle_usdc_alert_ts",
    "last_error",
    "last_error_ts",
})


def _partition_venue_maintenance_payload(
    entry: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Split one maintainer result into ``(exchange_schedule_cache, local_workflow_state)``."""
    sched: Dict[str, Any] = {}
    workflow: Dict[str, Any] = {}
    for k, v in entry.items():
        if k in _FEE_SCHEDULE_EXCHANGE_KEYS:
            sched[k] = v
        if k in _FEE_MAINTENANCE_WORKFLOW_KEYS or k not in _FEE_SCHEDULE_EXCHANGE_KEYS:
            workflow[k] = v
    return sched, workflow


def resolve_fee_maintenance_state_path(
    cache_dir: Optional[str] = None, *, migrate: bool = False
) -> str:
    """Resolve the canonical ``venue_fee_maintenance_state.json`` path via its 1:1 store."""
    return VenueFeeMaintenanceStateStore.resolve_path(cache_dir, migrate=migrate)


def resolve_fee_schedule_cache_path(
    cache_dir: Optional[str] = None, *, migrate: bool = False
) -> str:
    """Resolve canonical ``cachedb/account/cache_fee_schedule.json`` via ``CacheFeeScheduleStore``."""
    return CacheFeeScheduleStore.resolve_schedule_path(cache_dir, migrate=migrate)


def _clean_cache_dir(cache_dir: Optional[str | os.PathLike[str]]) -> Optional[str]:
    if not cache_dir:
        return None
    return clean_scalar_str(os.fspath(cache_dir) if isinstance(cache_dir, os.PathLike) else cache_dir)


def read_persisted_venue_fee_schedule(
    cache_dir: Optional[str | os.PathLike[str]] = None,
    *,
    read_json_fn: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Read exchange-truth fee schedule & BNB reserve cache via ``CacheFeeScheduleStore`` with legacy fallback."""
    if not (clean_dir := _clean_cache_dir(cache_dir)):
        return {}
    sched = CacheFeeScheduleStore.read_schedule(clean_dir, read_json_fn=read_json_fn)
    if sched:
        return sched
    # Pre-split backward compatibility: fall back to combined venue_fee_maintenance_state.json
    legacy = VenueFeeMaintenanceStateStore.read_state(clean_dir, read_json_fn=read_json_fn)
    return legacy if isinstance(legacy, dict) else {}


class VenueFeeMaintainerInterface(ABC):
    """Level 1 pure abstract contract for per-venue fee hygiene and fee-schedule harvesting."""

    venue: str = ""

    @abstractmethod
    def maintain(
        self,
        now_ts: float,
        prev_venue_state: Dict[str, Any],
        cfg: Dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Execute idempotent fee maintenance for this venue and return its persisted state."""


class VenueFeeMaintainerBase(VenueFeeMaintainerInterface, ABC):
    """Level 2 abstract base registering concrete venue maintainers and shared fee-spec builders."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        v_key = normalize_venue_name(getattr(cls, "venue", ""))
        if v_key and not getattr(cls, "__abstractmethods__", None):
            VENUE_FEE_MAINTAINER_REGISTRY[v_key] = cls

    @classmethod
    def _default_venue_fee_tuple(cls) -> tuple[str, float, float]:
        tier, m_bps, t_bps, *_ = MarketDataProvider.resolve_venue_default_fee_and_precision(cls.venue, 0.0)
        return str(tier), safe_nonneg_float(m_bps, default=0.0) or 0.0, safe_nonneg_float(t_bps, default=0.0) or 0.0

    @classmethod
    def static_symbol_fee_override(cls, symbol: str) -> Optional[Dict[str, Any]]:
        del symbol
        return None

    @staticmethod
    def build_fee_spec(fee_tier: str, maker_fee_bps: float, taker_fee_bps: float) -> Dict[str, Any]:
        m_bps = safe_nonneg_float(maker_fee_bps, default=0.0) or 0.0
        t_bps = safe_nonneg_float(taker_fee_bps, default=0.0) or 0.0
        return {
            "fee_tier": clean_scalar_str(fee_tier) or "DEFAULT",
            "maker_fee_bps": round(m_bps, 2),
            "taker_fee_bps": round(t_bps, 2),
        }

    @staticmethod
    def _extract_symbol_limit_fields(raw: Any, *, include_tick: bool = True) -> Dict[str, float]:
        if not isinstance(raw, dict):
            return {}
        out: Dict[str, float] = {}
        min_not = safe_pos_float(
            raw.get("exchange_min_notional_usd") if raw.get("exchange_min_notional_usd") is not None else raw.get("min_notional"),
            default=None,
        )
        if min_not is not None:
            out["exchange_min_notional_usd"] = round(min_not, 4)
        for k in ("min_qty", "step_size", *(("tick_size",) if include_tick else ())):
            if (val := safe_pos_float(raw.get(k), default=None)) is not None:
                out[k] = val
        return out


class BinanceFeeMaintainer(VenueFeeMaintainerBase):
    """Level 3 maintainer ensuring Binance spotBNBBurn=True, BNB reserve hysteresis (<100 -> 200 USDC), and live fee tier."""

    venue = "binance"
    BNB_SYMBOL = "BNBUSDC"
    CLIENT_ORDER_PREFIX = "FEE_BNB_"
    SPOT_BNB_DISCOUNT_FACTOR = 0.75

    def __init__(
        self,
        *,
        client: Any = None,
        bapi_mod: Any = None,
        placeorder_mod: Any = None,
        audit: Optional[ExecutionAudit] = None,
        intent_kwargs_builder: Optional[Callable[..., tuple[Any, dict[str, Any]]]] = None,
    ) -> None:
        self._client = client
        self._bapi_mod = bapi_mod
        self._placeorder_mod = placeorder_mod
        self._audit = audit
        self._intent_kwargs_builder = intent_kwargs_builder

    def _resolve_deps(self) -> tuple[Any, Any, Any, ExecutionAudit]:
        bapi_mod = self._bapi_mod or importlib.import_module("binance_api.bapi")
        placeorder_mod = self._placeorder_mod or importlib.import_module("binance_api.bapi_placeorder")
        cli = self._client if self._client is not None else bapi_mod.client
        audit = self._audit if self._audit is not None else ExecutionAudit()
        return cli, bapi_mod, placeorder_mod, audit

    @staticmethod
    def _extract_bnb_and_usdc(account_payload: Any) -> tuple[float, float, float]:
        bnb_free = 0.0
        bnb_locked = 0.0
        free_usdc = 0.0
        rows = account_payload.get("balances") if isinstance(account_payload, dict) else None
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            asset = clean_upper_scalar(row.get("asset"))
            if asset == "BNB":
                bnb_free = safe_nonneg_float(row.get("free"), default=0.0) or 0.0
                bnb_locked = safe_nonneg_float(row.get("locked"), default=0.0) or 0.0
            elif asset == "USDC":
                free_usdc = safe_nonneg_float(row.get("free"), default=0.0) or 0.0
        return bnb_free, bnb_locked, free_usdc

    @classmethod
    def _resolve_passive_bnb_bid(cls, cli: Any) -> float:
        bid_px: Optional[float] = None
        ob_fn = getattr(cli, "get_orderbook_ticker", None)
        if callable(ob_fn):
            try:
                ob = ob_fn(symbol=cls.BNB_SYMBOL)
                if isinstance(ob, dict) and (
                    "symbol" not in ob or clean_upper_scalar(ob.get("symbol")) == cls.BNB_SYMBOL
                ):
                    bid_px = safe_pos_float(ob.get("bidPrice"), default=None)
            except Exception:
                bid_px = None
        if bid_px is None:
            tk_fn = getattr(cli, "get_symbol_ticker", None)
            if callable(tk_fn):
                tk = tk_fn(symbol=cls.BNB_SYMBOL)
                if isinstance(tk, dict) and (
                    "symbol" not in tk or clean_upper_scalar(tk.get("symbol")) == cls.BNB_SYMBOL
                ):
                    bid_px = safe_pos_float(tk.get("price"), default=None)
        if bid_px is None:
            raise RuntimeError("BNBUSDC passive bid price unavailable from Binance")
        return bid_px

    @classmethod
    def _extract_symbol_fee_schedule_bps(cls, cli: Any) -> tuple[float, float, Dict[str, tuple[float, float]]]:
        _, default_maker_bps, default_taker_bps = cls._default_venue_fee_tuple()
        tf_fn = getattr(cli, "get_trade_fee", None)
        if not callable(tf_fn):
            return default_maker_bps, default_taker_bps, {}
        target_syms = [
            s
            for raw_s in symbols_for("binance")
            if (s := clean_upper_scalar(raw_s)) is not None and not has_equity_suffix(s)
        ]
        if not target_syms:
            target_syms = ["BTCUSDC"]

        def _parse_fee_rows(raw_tf: Any) -> Dict[str, tuple[float, float]]:
            rows = raw_tf if isinstance(raw_tf, list) else ([raw_tf] if isinstance(raw_tf, dict) else [])
            parsed: Dict[str, tuple[float, float]] = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                m_rate = safe_nonneg_float(row.get("makerCommission"), default=None)
                t_rate = safe_nonneg_float(row.get("takerCommission"), default=None)
                if m_rate is None and t_rate is None:
                    continue
                row_sym = clean_upper_scalar(row.get("symbol")) or ""
                parsed[row_sym] = (
                    m_rate * 10000.0 if m_rate is not None else default_maker_bps,
                    t_rate * 10000.0 if t_rate is not None else default_taker_bps,
                )
            return parsed

        schedule: Dict[str, tuple[float, float]] = {}
        try:
            all_rows = _parse_fee_rows(tf_fn())
            for sym in target_syms:
                if sym in all_rows:
                    schedule[sym] = all_rows[sym]
        except Exception:
            all_rows = {}
        for sym in target_syms:
            if sym in schedule:
                continue
            try:
                sym_rows = _parse_fee_rows(tf_fn(symbol=sym))
                if sym in sym_rows:
                    schedule[sym] = sym_rows[sym]
                elif len(sym_rows) == 1:
                    only_k, only_v = next(iter(sym_rows.items()))
                    if not only_k or only_k == sym:
                        schedule[sym] = only_v
            except Exception:
                continue
        if not schedule and all_rows:
            first_pair = next(iter(all_rows.values()))
            return first_pair[0], first_pair[1], {}
        if schedule:
            anchor = schedule.get("BTCUSDC") or next(iter(schedule.values()))
            return anchor[0], anchor[1], schedule
        return default_maker_bps, default_taker_bps, {}

    @classmethod
    def _extract_base_fee_bps(cls, cli: Any) -> tuple[float, float]:
        maker_bps, taker_bps, _ = cls._extract_symbol_fee_schedule_bps(cli)
        return maker_bps, taker_bps

    @classmethod
    def _extract_symbol_limits(cls, cli: Any, target_syms: List[str]) -> Dict[str, Dict[str, float]]:
        info_by_sym: Dict[str, dict] = {}
        ex_fn = getattr(cli, "get_exchange_info", None)
        if callable(ex_fn) and target_syms:
            try:
                ex_raw = ex_fn(symbols=target_syms)
                if isinstance(ex_raw, dict) and isinstance(ex_raw.get("symbols"), list):
                    for row in ex_raw["symbols"]:
                        if isinstance(row, dict) and (rs := clean_upper_scalar(row.get("symbol"))):
                            info_by_sym[rs] = row
            except Exception:
                pass
        si_fn = getattr(cli, "get_symbol_info", None)
        limits: Dict[str, Dict[str, float]] = {}
        for sym in target_syms:
            info = info_by_sym.get(sym)
            if info is None and callable(si_fn):
                try:
                    cand = si_fn(sym)
                    if isinstance(cand, dict) and (clean_upper_scalar(cand.get("symbol")) or sym) == sym:
                        info = cand
                except Exception:
                    info = None
            if not isinstance(info, dict):
                continue
            try:
                rules = BinanceOrderRules.from_symbol_info(info)
            except Exception:
                continue
            lim = cls._extract_symbol_limit_fields(
                {
                    "min_qty": rules.lot_min if rules.lot_min > 0 else rules.lot_step,
                    "step_size": rules.lot_step,
                    "tick_size": rules.tick_size,
                    "min_notional": rules.min_notional if rules.min_notional > 0 else None,
                }
            )
            if lim:
                limits[sym] = lim
        return limits

    def maintain(
        self,
        now_ts: float,
        prev_venue_state: Dict[str, Any],
        cfg: Dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        cli, bapi_mod, placeorder_mod, audit = self._resolve_deps()
        events: List[Dict[str, Any]] = []
        live_allowed = (not _parse_bool_flag(dry_run, False)) and bool(botcore.is_trade_enabled())

        spot_bnb_burn: Optional[bool] = None
        bnb_burn_error: Optional[str] = None
        bnb_burn_alert_fired = False
        get_burn_fn = getattr(cli, "get_bnb_burn_spot_margin", None)
        if callable(get_burn_fn):
            try:
                burn_resp = get_burn_fn()
                if isinstance(burn_resp, dict):
                    spot_bnb_burn = _parse_bool_flag(burn_resp.get("spotBNBBurn"), False)
                    if not spot_bnb_burn and live_allowed:
                        toggle_fn = getattr(cli, "toggle_bnb_burn_spot_margin", None)
                        if callable(toggle_fn):
                            toggled = toggle_fn(spotBNBBurn=True)
                            spot_bnb_burn = _parse_bool_flag(
                                toggled.get("spotBNBBurn") if isinstance(toggled, dict) else True,
                                True,
                            )
                            events.append(
                                {
                                    "kind": "ops_notice",
                                    "venue": "binance",
                                    "symbol": self.BNB_SYMBOL,
                                    "title": "[BINANCE:FEE_MAINTAINER] Enabled Spot BNB Burn (25% Fee Discount)",
                                    "body": "spotBNBBurn was off on Binance; enabled spotBNBBurn=True automatically via SAPI.",
                                }
                            )
            except Exception as exc:
                bnb_burn_error = " ".join(str(exc).split())
                prev_burn_err_ts = safe_nonneg_float(prev_venue_state.get("last_bnb_burn_error_ts"), default=0.0) or 0.0
                if is_interval_due(now_ts, prev_burn_err_ts, cfg["kraken_idle_usdc_alert_cooldown_sec"]):
                    events.append(
                        {
                            "kind": "ops_notice",
                            "venue": "binance",
                            "symbol": self.BNB_SYMBOL,
                            "title": "[BINANCE:FEE_MAINTAINER] Check Spot BNB Burn Toggle",
                            "body": f"Could not query/toggle spotBNBBurn via API ({bnb_burn_error}). Verify 'Use BNB to pay fees' in Binance UI.",
                        }
                    )
                    bnb_burn_alert_fired = True

        bnb_free, bnb_locked, free_usdc = self._extract_bnb_and_usdc(cli.get_account())
        total_bnb = bnb_free + bnb_locked
        best_bid = self._resolve_passive_bnb_bid(cli)

        stale_sec = cfg["binance_bnb_order_stale_sec"]
        fresh_open_bnb_qty = 0.0
        has_pending_bnb_order = False
        canceled_stale_ids: List[str] = []
        open_orders = cli.get_open_orders(symbol=self.BNB_SYMBOL) or []
        for oo in open_orders:
            if not isinstance(oo, dict):
                continue
            coid = clean_scalar_str(oo.get("clientOrderId")) or ""
            if not coid.startswith(self.CLIENT_ORDER_PREFIX) or normalize_side(oo.get("side")) != "BUY":
                continue
            rem_q = extract_remaining_qty(oo)
            if rem_q <= 0.0:
                continue
            ord_ts = extract_timestamp_s(oo, default=None)
            age_sec = max(0.0, now_ts - ord_ts) if ord_ts is not None else 0.0
            oid_str = extract_order_id(oo, default="") or ""
            if age_sec >= stale_sec and live_allowed and oid_str:
                if bapi_mod._cancel_and_resolve(self.BNB_SYMBOL, oid_str):
                    canceled_stale_ids.append(oid_str)
                    audit.record(
                        "cancel_stale_fee_order",
                        intent_id=coid,
                        venue="binance",
                        symbol=self.BNB_SYMBOL,
                        order_id=oid_str,
                        age_sec=round(age_sec, 1),
                    )
                    continue
            fresh_open_bnb_qty += rem_q
            has_pending_bnb_order = True

        held_bnb_usdc = total_bnb * best_bid
        effective_bnb_usdc = (total_bnb + fresh_open_bnb_qty) * best_bid
        reserve_min_usdc = cfg["binance_bnb_reserve_min_usdc"]
        reserve_target_usdc = cfg["binance_bnb_reserve_target_usdc"]
        min_free_usdc = cfg["binance_bnb_min_free_usdc"]

        topup_action = "none"
        placed_order_id: Optional[str] = None
        retry_soon = False

        if effective_bnb_usdc < reserve_min_usdc and not has_pending_bnb_order:
            deficit_usdc = reserve_target_usdc - effective_bnb_usdc
            required_free_usdc = max(min_free_usdc, deficit_usdc * 1.01)
            if free_usdc < required_free_usdc:
                topup_action = "skipped_low_free_usdc"
            else:
                rules = BinanceOrderRules.from_symbol_info(cli.get_symbol_info(self.BNB_SYMBOL))
                norm_qty_dec, norm_px_dec = rules.normalize(
                    quantity=deficit_usdc / best_bid,
                    price=best_bid,
                    market=False,
                )
                qty_f = safe_pos_float(str(norm_qty_dec), default=None)
                px_f = safe_pos_float(str(norm_px_dec), default=None)
                if qty_f is None or px_f is None:
                    raise RuntimeError("Normalized BNBUSDC reserve top-up quantity or price is non-positive")
                ts_tag = exact_pos_int(math.trunc(now_ts), default=1) or 1
                coid = f"{self.CLIENT_ORDER_PREFIX}{ts_tag}"
                if _parse_bool_flag(dry_run, False):
                    topup_action = "dry_run_would_buy"
                elif not botcore.is_trade_enabled():
                    topup_action = "trading_disabled"
                else:
                    intent_id = new_intent_id("binance", self.BNB_SYMBOL, "fee_reserve")
                    if callable(self._intent_kwargs_builder):
                        _fee_intent, fee_place_kw = self._intent_kwargs_builder(
                            intent_id=intent_id,
                            venue="binance",
                            symbol=self.BNB_SYMBOL,
                            qty=qty_f,
                            price=px_f,
                            client_order_id=coid,
                            ttl_sec=stale_sec,
                        )
                    else:
                        fee_place_kw = {
                            "client_order_id": coid,
                            "kind": "fee_reserve",
                            "post_only": True,
                            "smart": False,
                            "module": "venue_fee_maintenance",
                            "ttl_sec": stale_sec,
                        }
                    audit.record(
                        "submit_requested",
                        intent_id=intent_id,
                        venue="binance",
                        symbol=self.BNB_SYMBOL,
                        side="buy",
                        qty=qty_f,
                        price=px_f,
                        market=False,
                        kind=str(fee_place_kw.get("kind") or "fee_reserve"),
                        client_order_id=str(fee_place_kw.get("client_order_id") or coid),
                    )
                    try:
                        order = placeorder_mod._submit_binance_order(
                            "BUY",
                            self.BNB_SYMBOL,
                            qty_f,
                            price=px_f,
                            market=False,
                            client_order_id=str(fee_place_kw.get("client_order_id") or coid),
                            api_client=cli,
                            kind=str(fee_place_kw.get("kind") or "fee_reserve"),
                            post_only=_parse_bool_flag(fee_place_kw.get("post_only"), True),
                        )
                    except SubmissionRefused as ref_exc:
                        audit.record(
                            "submit_refused",
                            intent_id=intent_id,
                            venue="binance",
                            symbol=self.BNB_SYMBOL,
                            submission_state="refused",
                            reason=str(ref_exc),
                            side="buy",
                            qty=qty_f,
                            price=px_f,
                            market=False,
                            kind="fee_reserve",
                            client_order_id=coid,
                        )
                        topup_action = f"refused:{ref_exc}"
                        retry_soon = True
                        order = None

                    if (
                        isinstance(order, dict)
                        and not zero_fill_terminal_non_fill_status(order)
                        and (oid := extract_order_id(order, default=None))
                    ):
                        placed_order_id = str(oid)
                        sub_px = safe_pos_float(order.get("price"), default=px_f) or px_f
                        topup_action = "placed_limit_maker"
                        has_pending_bnb_order = True
                        audit.record(
                            "submit_accepted",
                            intent_id=intent_id,
                            venue="binance",
                            symbol=self.BNB_SYMBOL,
                            order_id=placed_order_id,
                            submission_state="accepted",
                            side="buy",
                            qty=qty_f,
                            price=sub_px,
                            market=False,
                            kind="fee_reserve",
                            client_order_id=coid,
                        )
                        events.append(
                            {
                                "kind": "order_placed",
                                "venue": "binance",
                                "symbol": self.BNB_SYMBOL,
                                "side": "BUY",
                                "order_id": placed_order_id,
                                "price": sub_px,
                                "qty": qty_f,
                                "notional_usd": round(sub_px * qty_f, 2),
                                "order_type": "LIMIT_MAKER",
                                "owner": "FEE_MAINTAINER",
                                "thesis": (
                                    f"BNB reserve {held_bnb_usdc:.2f} USDC < {reserve_min_usdc:.0f} USDC; "
                                    f"passive LIMIT_MAKER top-up to {reserve_target_usdc:.0f} USDC target."
                                ),
                            }
                        )
                    elif not retry_soon:
                        rej_st = zero_fill_terminal_non_fill_status(order)
                        audit.record(
                            "submit_refused" if rej_st else "submit_unknown",
                            intent_id=intent_id,
                            venue="binance",
                            symbol=self.BNB_SYMBOL,
                            submission_state="refused" if rej_st else "unknown",
                            reason=f"venue_status:{rej_st}" if rej_st else "submit_failed",
                            side="buy",
                            qty=qty_f,
                            price=px_f,
                            market=False,
                            kind="fee_reserve",
                            client_order_id=coid,
                            **({"order_id": str(rej_oid)} if isinstance(order, dict) and (rej_oid := extract_order_id(order, default=None)) else {}),
                            **({"venue_status": rej_st} if rej_st else {}),
                        )
                        topup_action = "submit_failed"
                        retry_soon = True

        base_maker_bps, base_taker_bps, sym_schedule = self._extract_symbol_fee_schedule_bps(cli)
        discount_active = bool(spot_bnb_burn) and held_bnb_usdc >= 1.0
        disc = self.SPOT_BNB_DISCOUNT_FACTOR if discount_active else 1.0
        eff_maker_bps = base_maker_bps * disc
        eff_taker_bps = base_taker_bps * disc
        fee_tier = "VIP0_BNB" if discount_active else "VIP0"
        by_symbol: Dict[str, Dict[str, Any]] = {
            s_k: self.build_fee_spec(fee_tier, m_b * disc, t_b * disc)
            for s_k, (m_b, t_b) in sym_schedule.items()
        }
        limit_syms = list(
            dict.fromkeys(
                [
                    *(
                        s
                        for raw_s in symbols_for("binance")
                        if (s := clean_upper_scalar(raw_s)) is not None and not has_equity_suffix(s)
                    ),
                    *by_symbol.keys(),
                ]
            )
        )
        symbol_limits = self._extract_symbol_limits(cli, limit_syms)

        out: Dict[str, Any] = {
            "ts": round(now_ts, 3),
            "fee_spec": self.build_fee_spec(fee_tier, eff_maker_bps, eff_taker_bps),
            "by_symbol": by_symbol,
            **({"symbol_limits": symbol_limits} if symbol_limits else {}),
            "spot_bnb_burn": spot_bnb_burn,
            "bnb_free": round(bnb_free, 6),
            "bnb_locked": round(bnb_locked, 6),
            "bnb_price_usdc": round(best_bid, 4),
            "held_bnb_usdc": round(held_bnb_usdc, 2),
            "effective_bnb_usdc": round(effective_bnb_usdc, 2),
            "free_usdc": round(free_usdc, 2),
            "has_pending_bnb_order": has_pending_bnb_order,
            "retry_soon": retry_soon,
            "topup_action": topup_action,
            "events": events,
        }
        if placed_order_id:
            out["placed_order_id"] = placed_order_id
        if canceled_stale_ids:
            out["canceled_stale_ids"] = canceled_stale_ids
        prev_burn_ts = safe_pos_float(prev_venue_state.get("last_bnb_burn_error_ts"), default=None)
        valid_prev_burn_ts = prev_burn_ts if (prev_burn_ts is not None and prev_burn_ts <= now_ts + 60.0) else None
        if bnb_burn_error:
            out["bnb_burn_error"] = bnb_burn_error
            if bnb_burn_alert_fired and not dry_run:
                out["last_bnb_burn_error_ts"] = round(now_ts, 3)
            elif valid_prev_burn_ts is not None:
                out["last_bnb_burn_error_ts"] = valid_prev_burn_ts
        elif valid_prev_burn_ts is not None:
            out["last_bnb_burn_error_ts"] = valid_prev_burn_ts
        return out


class KrakenFeeMaintainer(VenueFeeMaintainerBase):
    """Level 3 maintainer querying live Kraken 30d TradeVolume fee tiers and monitoring idle USDC."""

    venue = "kraken"

    def __init__(self, *, provider: Optional[KrakenProvider] = None) -> None:
        self._provider = provider

    @classmethod
    def static_symbol_fee_override(cls, symbol: str) -> Optional[Dict[str, Any]]:
        if symbol and resolve_kraken_tokenized_pair(symbol)[1]:
            return cls.build_fee_spec("XSTOCK_ZERO_FEE", 0.0, 0.0)
        return None

    def maintain(
        self,
        now_ts: float,
        prev_venue_state: Dict[str, Any],
        cfg: Dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        kp = self._provider if self._provider is not None else KrakenProvider()
        events: List[Dict[str, Any]] = []
        fee_tier, maker_bps, taker_bps = self._default_venue_fee_tuple()
        volume_30d_usd: Optional[float] = None
        by_symbol: Dict[str, Dict[str, Any]] = {}

        spot_pairs = [
            s
            for raw_s in symbols_for("kraken")
            if (s := clean_upper_scalar(raw_s)) is not None
            and not resolve_kraken_tokenized_pair(raw_s)[1]
            and not has_equity_suffix(s)
        ]
        cli = kp._client()
        priv_fn = getattr(cli, "_private", None)
        if callable(priv_fn) and spot_pairs:
            vol_resp = priv_fn("TradeVolume", {"pair": ",".join(spot_pairs)})
            if isinstance(vol_resp, dict):
                volume_30d_usd = safe_nonneg_float(vol_resp.get("volume"), default=None)
                fees_taker = vol_resp.get("fees") if isinstance(vol_resp.get("fees"), dict) else {}
                fees_maker = vol_resp.get("fees_maker") if isinstance(vol_resp.get("fees_maker"), dict) else {}
                pair_keys = list(dict.fromkeys([*fees_taker.keys(), *fees_maker.keys()]))
                for p_key in pair_keys:
                    t_row = fees_taker.get(p_key) if isinstance(fees_taker.get(p_key), dict) else {}
                    m_row = fees_maker.get(p_key) if isinstance(fees_maker.get(p_key), dict) else {}
                    t_pct = safe_nonneg_float(t_row.get("fee"), default=None)
                    m_pct = safe_nonneg_float(m_row.get("fee"), default=t_pct)
                    if t_pct is not None and m_pct is not None:
                        spec = self.build_fee_spec("PRO_LIVE", m_pct * 100.0, t_pct * 100.0)
                        by_symbol[str(p_key).strip().upper()] = spec
                if by_symbol:
                    first_spec = next(iter(by_symbol.values()))
                    fee_tier = first_spec["fee_tier"]
                    maker_bps = first_spec["maker_fee_bps"]
                    taker_bps = first_spec["taker_fee_bps"]

        idle_usdc = 0.0
        bd_fn = getattr(kp, "usd_cash_breakdown", None)
        if callable(bd_fn):
            raw_bd = bd_fn()
            if isinstance(raw_bd, dict):
                idle_usdc = safe_nonneg_float(raw_bd.get("USDC"), default=0.0) or 0.0

        raw_last_alert = safe_nonneg_float(prev_venue_state.get("last_idle_usdc_alert_ts"), default=0.0) or 0.0
        last_alert_ts = raw_last_alert if raw_last_alert <= now_ts + 60.0 else 0.0
        if (
            idle_usdc >= cfg["kraken_idle_usdc_alert_min"]
            and is_interval_due(now_ts, last_alert_ts, cfg["kraken_idle_usdc_alert_cooldown_sec"])
        ):
            events.append(
                {
                    "kind": "ops_notice",
                    "venue": "kraken",
                    "symbol": "USDCUSD",
                    "title": "[KRAKEN:FEE_MAINTAINER] Idle USDC Detected (Convert Free 1:1 to USD)",
                    "body": (
                        f"Kraken holds {idle_usdc:.2f} USDC idle. Convert USDC -> USD 1:1 with 0% fee in Kraken Convert "
                        f"to avoid the 20 bps USDCUSD orderbook fee."
                    ),
                }
            )
            if not _parse_bool_flag(dry_run, False):
                last_alert_ts = round(now_ts, 3)

        symbol_limits: Dict[str, Dict[str, float]] = {}
        kr_all_syms = [
            str(raw_s).strip()
            for raw_s in symbols_for("kraken")
            if str(raw_s).strip() and not has_equity_suffix(str(raw_s).strip())
        ]
        if callable(ap_fn := getattr(cli, "asset_pairs", None)) and kr_all_syms:
            try:
                ap_fn()
            except Exception:
                pass
        for raw_ks in kr_all_syms:
            try:
                lim = self._extract_symbol_limit_fields(KrakenProvider.extract_cached_fee_and_limits(kp, raw_ks))
                if lim:
                    symbol_limits[raw_ks] = lim
            except Exception:
                continue

        out: Dict[str, Any] = {
            "ts": round(now_ts, 3),
            "fee_spec": self.build_fee_spec(fee_tier, maker_bps, taker_bps),
            "by_symbol": by_symbol,
            **({"symbol_limits": symbol_limits} if symbol_limits else {}),
            "idle_usdc": round(idle_usdc, 2),
            "events": events,
        }
        if volume_30d_usd is not None:
            out["volume_30d_usd"] = round(volume_30d_usd, 2)
        if last_alert_ts > 0.0:
            out["last_idle_usdc_alert_ts"] = last_alert_ts
        return out


class HyperliquidFeeMaintainer(VenueFeeMaintainerBase):
    """Level 3 maintainer querying live Hyperliquid user_fees schedule and referral/staking discounts."""

    venue = "hyperliquid"

    def __init__(self, *, provider: Optional[HyperliquidProvider] = None) -> None:
        self._provider = provider

    def maintain(
        self,
        now_ts: float,
        prev_venue_state: Dict[str, Any],
        cfg: Dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        del prev_venue_state, cfg, dry_run
        hp = self._provider if self._provider is not None else HyperliquidProvider()
        fee_tier, maker_bps, taker_bps = self._default_venue_fee_tuple()
        ref_disc = 0.0
        stake_disc = 0.0

        cli = hp._hl()
        addr = hp._env_account_address(cli)
        info_obj = getattr(cli, "info", None)
        uf_fn = getattr(info_obj, "user_fees", None)
        if callable(uf_fn) and addr:
            uf = _call_hl_info_read(uf_fn, addr)
            if isinstance(uf, dict):
                add_rate = safe_nonneg_float(uf.get("userSpotAddRate"), default=None)
                cross_rate = safe_nonneg_float(uf.get("userSpotCrossRate"), default=None)
                if add_rate is not None:
                    maker_bps = add_rate * 10000.0
                if cross_rate is not None:
                    taker_bps = cross_rate * 10000.0
                ref_disc = safe_nonneg_float(uf.get("activeReferralDiscount"), default=0.0) or 0.0
                stake_disc = safe_nonneg_float(uf.get("activeStakingDiscount"), default=0.0) or 0.0
                fee_tier = "SPOT_LIVE_DISC" if (ref_disc > 0.0 or stake_disc > 0.0) else "SPOT_TIER0"

        symbol_limits: Dict[str, Dict[str, float]] = {}
        for raw_hs in symbols_for("hyperliquid"):
            hs_u = clean_upper_scalar(raw_hs)
            if not hs_u or has_equity_suffix(hs_u):
                continue
            try:
                lim = self._extract_symbol_limit_fields(
                    HyperliquidProvider.extract_cached_fee_and_limits(hp, hs_u),
                    include_tick=False,
                )
                if lim:
                    symbol_limits[hs_u] = lim
            except Exception:
                continue

        return {
            "ts": round(now_ts, 3),
            "fee_spec": self.build_fee_spec(fee_tier, maker_bps, taker_bps),
            **({"symbol_limits": symbol_limits} if symbol_limits else {}),
            "active_referral_discount": round(ref_disc, 6),
            "active_staking_discount": round(stake_disc, 6),
            "events": [],
        }


class T212FeeMaintainer(VenueFeeMaintainerBase):
    """Level 3 maintainer publishing canonical Trading 212 FX conversion fee metadata without API rate-limit usage."""

    venue = "t212"

    def maintain(
        self,
        now_ts: float,
        prev_venue_state: Dict[str, Any],
        cfg: Dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        del prev_venue_state, cfg, dry_run
        fee_tier, maker_bps, taker_bps = self._default_venue_fee_tuple()
        return {
            "ts": round(now_ts, 3),
            "fee_spec": self.build_fee_spec(fee_tier, maker_bps, taker_bps),
            "events": [],
        }


def _extract_venue_fee_spec_from_schedule(
    payload: Any,
    venue: str,
    symbol: str = "",
    *,
    eff_now: float,
) -> Dict[str, Any]:
    v_norm = normalize_venue_name(venue)
    if not v_norm:
        return {}
    m_cls = VENUE_FEE_MAINTAINER_REGISTRY.get(v_norm)
    sym_override = m_cls.static_symbol_fee_override(symbol) if m_cls is not None else None
    if not isinstance(payload, dict) or not payload:
        return dict(sym_override) if sym_override else {}
    venues_map = payload.get("venues")
    if not isinstance(venues_map, dict):
        return dict(sym_override) if sym_override else {}
    v_entry = venues_map.get(v_norm)
    if not isinstance(v_entry, dict):
        return dict(sym_override) if sym_override else {}
    max_age_sec = safe_pos_float(payload.get("state_max_age_sec"), default=None)
    if max_age_sec is None:
        iv_sec = safe_pos_float(payload.get("interval_sec"), default=14400.0) or 14400.0
        max_age_sec = iv_sec * 6.0
    entry_ts = (
        safe_pos_float(v_entry.get("ts"), default=None)
        if "ts" in v_entry
        else safe_pos_float(payload.get("ts"), default=None)
    )
    if not is_cache_fresh(entry_ts, eff_now, max_age_sec):
        return dict(sym_override) if sym_override else {}

    spec: Dict[str, Any] = {}
    base_spec = v_entry.get("fee_spec")
    if isinstance(base_spec, dict):
        spec.update(base_spec)
    by_sym = v_entry.get("by_symbol")
    if symbol and isinstance(by_sym, dict):
        sym_spec = casefold_get(by_sym, symbol)
        if isinstance(sym_spec, dict):
            spec.update(sym_spec)
    if sym_override:
        spec.update(sym_override)

    out: Dict[str, Any] = {}
    if clean_scalar_str(spec.get("fee_tier")):
        out["fee_tier"] = str(spec["fee_tier"]).strip()
    if (m_bps := safe_nonneg_float(spec.get("maker_fee_bps"), default=None)) is not None:
        out["maker_fee_bps"] = round(m_bps, 2)
    if (t_bps := safe_nonneg_float(spec.get("taker_fee_bps"), default=None)) is not None:
        out["taker_fee_bps"] = round(t_bps, 2)
    sym_lims = v_entry.get("symbol_limits")
    if symbol and isinstance(sym_lims, dict):
        lim_entry = casefold_get(sym_lims, symbol)
        if isinstance(lim_entry, dict):
            out.update(VenueFeeMaintainerBase._extract_symbol_limit_fields(lim_entry))
    return out


def read_persisted_venue_fee_spec(
    venue: str,
    symbol: str = "",
    *,
    cache_dir: Optional[str | os.PathLike[str]] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Read live persisted fee tier and maker/taker bps when an explicit cache_dir is provided."""
    cdir = _clean_cache_dir(cache_dir)
    if not cdir:
        return {}
    v_norm = normalize_venue_name(venue)
    if not v_norm:
        return {}
    payload = read_persisted_venue_fee_schedule(cdir)
    return _extract_venue_fee_spec_from_schedule(payload, v_norm, symbol, eff_now=resolve_now_ts(now_ts))


def build_persisted_venue_fee_resolver(
    cache_dir: Optional[str | os.PathLike[str]],
    *,
    now_ts: Optional[float] = None,
) -> Optional[Callable[[str, str], Dict[str, Any]]]:
    """Preload persisted ``cache_fee_schedule.json`` once and return a pure memoized ``(venue, symbol) -> fee_spec`` resolver."""
    cdir = _clean_cache_dir(cache_dir)
    if not cdir:
        return None
    payload = read_persisted_venue_fee_schedule(cdir)
    eff_now = resolve_now_ts(now_ts)
    memo: dict[tuple[str, str], Dict[str, Any]] = {}

    def _resolve(venue: str, symbol: str = "") -> Dict[str, Any]:
        key = (normalize_venue_name(venue), clean_scalar_str(symbol) or "")
        if key not in memo:
            memo[key] = _extract_venue_fee_spec_from_schedule(payload, venue, symbol, eff_now=eff_now)
        return dict(memo[key])

    return _resolve


_FEE_SCHEDULE_MEM_CACHE: dict[str, tuple[Optional[tuple[int, int]], Dict[str, Any]]] = {}


def _read_cached_venue_fee_schedule(cache_dir: str) -> Dict[str, Any]:
    sched_path = resolve_fee_schedule_cache_path(cache_dir)
    sig: Optional[tuple[int, int]] = None
    try:
        st = os.stat(sched_path)
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        sig = None
    cached = _FEE_SCHEDULE_MEM_CACHE.get(cache_dir)
    if cached is not None and cached[0] == sig:
        return cached[1]
    payload = read_persisted_venue_fee_schedule(cache_dir)
    _FEE_SCHEDULE_MEM_CACHE[cache_dir] = (sig, payload)
    return payload


def resolve_effective_venue_fee_spec(
    venue: str,
    symbol: str = "",
    *,
    cache_dir: Optional[str | os.PathLike[str]] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Return effective ``{fee_tier, maker_fee_bps, taker_fee_bps}`` for ``(venue, symbol)``.

    Reads the fresh persisted ``cache_fee_schedule.json`` (stat-memoized for 0 ms hot-loop reads)
    with static symbol overrides (e.g. Kraken 0-fee xStocks), and falls back to the venue's
    declarative ``MarketDataProvider._DEFAULT_FEE_SPEC`` when the persisted schedule is absent
    or stale.
    """
    v_norm = normalize_venue_name(venue)
    if not v_norm:
        return {}
    cdir = _clean_cache_dir(cache_dir) if cache_dir is not None else get_cachedb_dir()
    spec: Dict[str, Any] = {}
    if cdir:
        payload = _read_cached_venue_fee_schedule(cdir)
        spec = _extract_venue_fee_spec_from_schedule(
            payload, v_norm, symbol, eff_now=resolve_now_ts(now_ts)
        )
    if "maker_fee_bps" not in spec or "taker_fee_bps" not in spec:
        fee_tier, def_maker_bps, def_taker_bps, _ = MarketDataProvider.resolve_venue_default_fee_spec(v_norm)
        spec.setdefault("fee_tier", fee_tier)
        if "maker_fee_bps" not in spec:
            spec["maker_fee_bps"] = round(safe_nonneg_float(def_maker_bps, default=0.0) or 0.0, 2)
        if "taker_fee_bps" not in spec:
            spec["taker_fee_bps"] = round(safe_nonneg_float(def_taker_bps, default=0.0) or 0.0, 2)
    return spec


def allows_near_market_crossing(
    venue: str,
    symbol: str = "",
    *,
    fee_spec: Optional[Mapping[str, Any]] = None,
    max_fee_premium_bps: Optional[float] = None,
    cache_dir: Optional[str | os.PathLike[str]] = None,
    now_ts: Optional[float] = None,
) -> bool:
    """Return True when near-market LIMIT orders should cross (``post_only=False``) for ``(venue, symbol)``."""
    if max_fee_premium_bps is not None:
        threshold = safe_nonneg_float(max_fee_premium_bps, default=None)
    else:
        try:
            raw_threshold = required_float_env("NEAR_MARKET_CROSS_MAX_FEE_PREMIUM_BPS")
        except ValueError:
            load_env_stack()
            raw_threshold = required_float_env("NEAR_MARKET_CROSS_MAX_FEE_PREMIUM_BPS")
        threshold = safe_nonneg_float(raw_threshold, default=None)
    if threshold is None:
        raise ValueError("NEAR_MARKET_CROSS_MAX_FEE_PREMIUM_BPS must be a non-negative finite number")
    maker_bps = (
        safe_nonneg_float(fee_spec.get("maker_fee_bps"), default=None)
        if isinstance(fee_spec, Mapping)
        else None
    )
    taker_bps = (
        safe_nonneg_float(fee_spec.get("taker_fee_bps"), default=None)
        if isinstance(fee_spec, Mapping)
        else None
    )
    if (maker_bps is None or taker_bps is None) and normalize_venue_name(venue):
        spec = resolve_effective_venue_fee_spec(venue, symbol, cache_dir=cache_dir, now_ts=now_ts)
        if maker_bps is None:
            maker_bps = safe_nonneg_float(spec.get("maker_fee_bps"), default=None)
        if taker_bps is None:
            taker_bps = safe_nonneg_float(spec.get("taker_fee_bps"), default=None)
    if maker_bps is None or taker_bps is None:
        return False
    return (taker_bps - maker_bps) <= threshold + 1e-9


def compute_near_market_limit_price(
    side: str,
    spot_price: float,
    offset_ratio: float,
    *,
    crossing: bool,
) -> float:
    """Compute a symmetric near-market LIMIT price around ``spot_price``.

    When ``crossing=True``, applies ``offset_ratio`` through spot as a bounded slippage cap
    (``BUY = spot * (1 + offset)``, ``SELL = spot * (1 - offset)``). When ``crossing=False``,
    places passively behind spot (``BUY = spot * (1 - offset)``, ``SELL = spot * (1 + offset)``).
    """
    side_u = normalize_side(side)
    if side_u not in ("BUY", "SELL"):
        raise ValueError(f"Invalid side for near-market limit price: {side!r}")
    spot_f = require_pos_float(spot_price, "spot_price")
    off_f = safe_nonneg_float(offset_ratio, default=0.0) or 0.0
    if crossing:
        return spot_f * (1.0 + off_f) if side_u == "BUY" else spot_f * max(1e-9, 1.0 - off_f)
    return spot_f * max(1e-9, 1.0 - off_f) if side_u == "BUY" else spot_f * (1.0 + off_f)


def _effective_due_interval_sec(prev_state: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    venues_map = prev_state.get("venues") if isinstance(prev_state, dict) else None
    if isinstance(venues_map, dict):
        bn_state = venues_map.get("binance")
        if isinstance(bn_state, dict) and (
            _parse_bool_flag(bn_state.get("has_pending_bnb_order"), False)
            or _parse_bool_flag(bn_state.get("retry_soon"), False)
        ):
            return min(cfg["interval_sec"], cfg["binance_bnb_order_stale_sec"])
        for v_state in venues_map.values():
            if not isinstance(v_state, dict):
                continue
            err_ts = safe_pos_float(v_state.get("last_error_ts"), default=None)
            ok_ts = safe_nonneg_float(v_state.get("ts"), default=0.0) or 0.0
            if err_ts is not None and err_ts >= ok_ts:
                return min(cfg["interval_sec"], cfg["binance_bnb_order_stale_sec"])
    return cfg["interval_sec"]


def run_venue_fee_maintenance(
    *,
    venues: Optional[List[str]] = None,
    force: bool = False,
    dry_run: bool = False,
    cache_dir: Optional[str] = None,
    cfg_map: Optional[Dict[str, Any]] = None,
    maintainers: Optional[Dict[str, VenueFeeMaintainerInterface]] = None,
    event_handler: Optional[Callable[[Dict[str, Any]], None]] = None,
    now_ts: Optional[float] = None,
    fee_order_intent_builder: Optional[Callable[..., tuple[Any, dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Run serialized cross-venue fee hygiene and persist state atomically under FileLock."""
    cfg = load_fee_maintenance_config(cfg_map)
    eff_now = resolve_now_ts(now_ts)
    if not cfg["enabled"] and not _parse_bool_flag(force, False):
        return {"status": "disabled", "ts": round(eff_now, 3), "venues": {}, "events": []}

    dry_run_b = _parse_bool_flag(dry_run, False)
    with VenueFeeMaintenanceStateStore.locked_read_for_update(cache_dir, dry_run=dry_run_b) as (state_path, prev_state):
        sched_path = resolve_fee_schedule_cache_path(cache_dir)
        prev_sched = (
            read_persisted_venue_fee_schedule(cache_dir)
            if cache_dir
            else (
                CacheFeeScheduleStore.read_file_dict(sched_path, default=None, recover_previous=True)
                or prev_state
            )
        )
        if not isinstance(prev_sched, dict):
            prev_sched = {}
        prev_sched_venues = prev_sched.get("venues") if isinstance(prev_sched.get("venues"), dict) else {}
        prev_workflow_venues = prev_state.get("venues") if isinstance(prev_state.get("venues"), dict) else {}

        def _merge_venue_views(
            sched_map: Dict[str, Any], wf_map: Dict[str, Any]
        ) -> Dict[str, Any]:
            merged: Dict[str, Any] = {}
            for vk in dict.fromkeys((*sched_map.keys(), *wf_map.keys())):
                s_row = sched_map.get(vk) if isinstance(sched_map.get(vk), dict) else {}
                w_row = wf_map.get(vk) if isinstance(wf_map.get(vk), dict) else {}
                merged[vk] = {**s_row, **w_row}
            return merged

        last_run_ts = safe_nonneg_float(prev_state.get("last_run_ts"), default=0.0) or 0.0
        due_interval = _effective_due_interval_sec(prev_state, cfg)
        if last_run_ts > 0.0 and not is_interval_due(eff_now, last_run_ts, due_interval, force=force):
            return {
                "status": "not_due",
                "ts": round(eff_now, 3),
                "last_run_ts": last_run_ts,
                "due_in_sec": round(max(0.0, (last_run_ts + due_interval) - eff_now), 1),
                "venues": _merge_venue_views(prev_sched_venues, prev_workflow_venues),
                "events": [],
            }

        target_venues = [
            normalize_venue_name(v)
            for v in (venues if venues else list(VENUE_FEE_MAINTAINER_REGISTRY.keys()))
            if normalize_venue_name(v)
        ]
        updated_sched_venues: Dict[str, Any] = {
            vk: _partition_venue_maintenance_payload(v_row)[0]
            for vk, v_row in prev_sched_venues.items()
            if isinstance(v_row, dict)
        }
        updated_workflow_venues: Dict[str, Any] = {
            vk: _partition_venue_maintenance_payload(v_row)[1]
            for vk, v_row in prev_workflow_venues.items()
            if isinstance(v_row, dict)
        }
        all_events: List[Dict[str, Any]] = []
        errors: Dict[str, str] = {}

        for v_key in target_venues:
            inst = (maintainers or {}).get(v_key)
            if inst is None:
                cls = VENUE_FEE_MAINTAINER_REGISTRY.get(v_key)
                if cls is None:
                    errors[v_key] = f"Unknown venue fee maintainer: {v_key}"
                    continue
                if cls is BinanceFeeMaintainer and callable(fee_order_intent_builder):
                    inst = cls(intent_kwargs_builder=fee_order_intent_builder)
                else:
                    inst = cls()
            prev_v_sched = updated_sched_venues.get(v_key) if isinstance(updated_sched_venues.get(v_key), dict) else {}
            prev_v_wf = updated_workflow_venues.get(v_key) if isinstance(updated_workflow_venues.get(v_key), dict) else {}
            prev_v = {**prev_v_sched, **prev_v_wf}
            try:
                res = dict(inst.maintain(eff_now, prev_v, cfg, dry_run=dry_run_b))
                v_events = list(res.pop("events", None) or ())
                v_sched, v_wf = _partition_venue_maintenance_payload(res)
                updated_sched_venues[v_key] = v_sched
                updated_workflow_venues[v_key] = v_wf
                for ev in v_events:
                    all_events.append(ev)
                    if callable(event_handler):
                        event_handler(ev)
            except Exception as exc:
                err_msg = " ".join(str(exc).split())
                errors[v_key] = err_msg
                preserved_wf = dict(prev_v_wf)
                preserved_wf["last_error"] = err_msg
                preserved_wf["last_error_ts"] = round(eff_now, 3)
                updated_workflow_venues[v_key] = preserved_wf

        any_venue_succeeded = (not errors) or (len(errors) < len(target_venues))
        prev_sched_ts = safe_pos_float(prev_sched.get("ts"), default=None)
        new_schedule: Dict[str, Any] = {
            "schema_version": 1,
            "ts": round(eff_now, 3) if any_venue_succeeded else (prev_sched_ts if prev_sched_ts is not None else round(eff_now, 3)),
            "interval_sec": cfg["interval_sec"],
            "state_max_age_sec": cfg["state_max_age_sec"],
            "venues": updated_sched_venues,
        }
        new_state: Dict[str, Any] = {
            "schema_version": 1,
            "ts": round(eff_now, 3),
            "last_run_ts": round(eff_now, 3) if any_venue_succeeded else last_run_ts,
            "interval_sec": cfg["interval_sec"],
            "state_max_age_sec": cfg["state_max_age_sec"],
            "venues": updated_workflow_venues,
        }
        if not dry_run_b:
            sched_path = resolve_fee_schedule_cache_path(cache_dir, migrate=True)
            CacheFeeScheduleStore.save_schedule(sched_path, new_schedule, indent=2)
            VenueFeeMaintenanceStateStore.save_state(state_path, new_state, indent=2)

        return {
            "status": "partial_error" if errors else "ok",
            "ts": round(eff_now, 3),
            "last_run_ts": new_state["last_run_ts"],
            "venues": _merge_venue_views(updated_sched_venues, updated_workflow_venues),
            "events": all_events,
            "errors": errors,
        }


__all__ = [
    "BinanceFeeMaintainer",
    "HyperliquidFeeMaintainer",
    "KrakenFeeMaintainer",
    "T212FeeMaintainer",
    "VENUE_FEE_MAINTAINER_REGISTRY",
    "VenueFeeMaintainerBase",
    "VenueFeeMaintainerInterface",
    "allows_near_market_crossing",
    "build_persisted_venue_fee_resolver",
    "compute_near_market_limit_price",
    "load_fee_maintenance_config",
    "read_persisted_venue_fee_schedule",
    "read_persisted_venue_fee_spec",
    "resolve_effective_venue_fee_spec",
    "resolve_fee_maintenance_state_path",
    "resolve_fee_schedule_cache_path",
    "run_venue_fee_maintenance",
]
