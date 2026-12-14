#!/usr/bin/env python3
"""Unified multi-venue trailing-stop crash circuit breaker with re-buy support.

Consolidates the Binance, Kraken, and Hyperliquid trailing-stop adapters into a single
canonical module backed by the venue-agnostic ``trailing_core.TrailingCore``,
``TrailingAdapterBase``, ``StrategyExecutorTrailingAdapter``, and
``MultiVenueTrailingRunner``.

Per-venue membership and thresholds live in ``instruments.conf`` (``role.trailing=yes``)
and per-venue policy files live in ``<venue_dir>/trailing_stop.conf`` (registered on
``cachepaths.VenueCapabilities.trailing_config_filename``). Persisted state remains
strictly isolated per venue at ``statedb/bots/trailing_state_<venue>.json``.

Usage:
  python3 trailing_stop.py                       # multi-venue loop (--venue all)
  python3 trailing_stop.py --venue binance       # single-venue loop
  python3 trailing_stop.py --once                # one check across all venues
  python3 trailing_stop.py --status              # read-only persisted state (no keys needed)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
import socket
import statistics
import sys
import time
from typing import Any

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clean_upper_scalar,
    clone_process_env,
    extract_order_side,
    load_layered_env_config,
    log,
    optional_env,
    required_bool_env,
    required_float_env,
    required_int_env,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
    single_instance,
    split_csv,
)
from cachepaths import (
    CACHE_SHORT_TREND_FILENAME,
    cache_path,
    canonical_base_asset,
    kraken_pair_matches,
    normalize_venue_name,
    resolve_venue_trailing_state_path,
    split_kraken_pair,
    venue_capabilities,
)
import instrument_registry as _sym_registry
from instrument_registry import casefold_get
from notify_engine.ntfyapi import bind_notify
from order_executor import build_producer_place_kwargs
from order_lifecycle import (
    MONITOR_MIN_PROC,
    TrackedOrderLifecycle,
    propagate_submission_refusal,
)
from providers.execution_audit import AuditedStrategyExecutor
from providers.strategy_executor import SubmissionRefused
from providers.venue_fee_maintenance import (
    allows_near_market_crossing,
    compute_near_market_limit_price,
)
from state_stores.trailing_state import TrailingStateStore
from trailing_core import (
    COST_BASIS_LOOKBACK_S,
    MultiVenueTrailingRunner,
    StrategyExecutorTrailingAdapter,
    TrailingAdapterBase,
    add_once_status_cli_args,
    load_trailing_common_env,
    load_venue_trailing_registry,
)

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _finite(
    value: object,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    parsed = safe_float(value, default=None)
    if parsed is None:
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return parsed


@dataclass(frozen=True)
class VenueTrailingSpec:
    """Declarative configuration contract for one trailing-stop venue."""

    venue: str
    env_prefix: str
    key_by_asset: bool
    rebuy_mode_attr: str
    resolve_state_subdir: bool = False
    fixed_min_notional_usd: float | None = None
    has_default_trail_pct: bool = True
    has_trailing_market: bool = True
    has_sell_fraction: bool = False
    has_rebuy_tranches: bool = False
    has_rebuy_trend_days: bool = False
    use_cache_trend_file: bool = True
    notify_env_keys: tuple[str, ...] = ()
    notify_default_label: str = ""


class VenueTrailingConfig:
    """Isolated per-venue trailing configuration namespace (no global env pollution)."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.__dict__.update(values)


def _venue_config_layer_paths(venue: str, root_dir: str = _ROOT) -> tuple[str, ...]:
    caps = venue_capabilities(venue)
    code_dir = caps.code_dir or venue
    venue_dir = os.path.join(root_dir, code_dir)
    layers: list[str] = [
        os.path.join(root_dir, "config.env"),
        os.path.join(root_dir, ".env"),
    ]
    if caps.provider_config_filename:
        layers.append(os.path.join(venue_dir, caps.provider_config_filename))
    if caps.bot_config_filename:
        layers.append(os.path.join(venue_dir, caps.bot_config_filename))
    trailing_conf = caps.trailing_config_filename or "trailing_stop.conf"
    layers.append(os.path.join(venue_dir, trailing_conf))
    layers.append(os.path.join(venue_dir, ".env"))
    return tuple(layers)


def load_venue_trailing_config(spec: VenueTrailingSpec, *, root_dir: str = _ROOT) -> VenueTrailingConfig:
    """Load one venue's isolated trailing config and instrument maps without mutating os.environ."""
    file_env = load_layered_env_config(*_venue_config_layer_paths(spec.venue, root_dir=root_dir))
    eff_env = dict(file_env)
    eff_env.update(clone_process_env())

    prefix = spec.env_prefix
    (
        check_seconds,
        rebuy_enabled,
        rebuy_bounce_pct,
        rebuy_skip_if_trend_down,
        sell_skip_if_trend_up,
        sell_trend_defer_max_sec,
        min_profit_pct,
    ) = load_trailing_common_env(prefix, env=eff_env)

    default_trail_pct = (
        required_float_env(f"{prefix}DEFAULT_PCT", eff_env)
        if spec.has_default_trail_pct
        else None
    )
    min_notional_usd = (
        spec.fixed_min_notional_usd
        if spec.fixed_min_notional_usd is not None
        else required_float_env(f"{prefix}MIN_NOTIONAL_USD", eff_env)
    )
    trailing_enabled = required_bool_env(f"{prefix}ENABLED", eff_env)
    trailing_market = (
        required_bool_env(f"{prefix}MARKET", eff_env)
        if spec.has_trailing_market
        else True
    )
    sell_fraction = (
        required_float_env(f"{prefix}SELL_FRACTION", eff_env)
        if spec.has_sell_fraction
        else 1.0
    )
    rebuy_tranches = (
        required_int_env(f"{prefix}REBUY_TRANCHES", eff_env)
        if spec.has_rebuy_tranches
        else 1
    )
    rebuy_trend_days = 0
    if spec.has_rebuy_trend_days:
        rebuy_trend_days = required_int_env(f"{prefix}REBUY_TREND_DAYS", eff_env)
        if not 1 <= rebuy_trend_days < 1000:
            raise ValueError(f"{prefix}REBUY_TREND_DAYS must be in [1, 999]")

    (
        trailing_instruments,
        trail_pct,
        pair_for,
        rebuy_mode,
        quote_for,
    ) = load_venue_trailing_registry(
        spec.venue,
        env_prefix=prefix if spec.has_default_trail_pct else "",
        key_by_asset=spec.key_by_asset,
        default_trail_pct=default_trail_pct,
        env=eff_env,
    )

    state_file = resolve_venue_trailing_state_path(
        spec.venue,
        resolve_subdir=spec.resolve_state_subdir,
    )
    notify_fn = (
        bind_notify(spec.notify_env_keys, spec.notify_default_label)
        if spec.notify_env_keys
        else None
    )

    values: dict[str, Any] = {
        "VENUE": spec.venue,
        "_ENV_MAP": file_env,
        "STATE_FILE": state_file,
        "DEFAULT_STATE": state_file,
        "TRAILING_INSTRUMENTS": trailing_instruments,
        "TRAIL_PCT": trail_pct,
        "PAIR_FOR": pair_for,
        spec.rebuy_mode_attr: rebuy_mode,
        "QUOTE_FOR": quote_for,
        "TRAILING_ENABLED": trailing_enabled,
        "MIN_NOTIONAL_USD": min_notional_usd,
        "CHECK_SECONDS": check_seconds,
        "REBUY_ENABLED": rebuy_enabled,
        "REBUY_BOUNCE_PCT": rebuy_bounce_pct,
        "REBUY_SKIP_IF_TREND_DOWN": rebuy_skip_if_trend_down,
        "SELL_SKIP_IF_TREND_UP": sell_skip_if_trend_up,
        "SELL_TREND_DEFER_MAX_SEC": sell_trend_defer_max_sec,
        "MIN_PROFIT_PCT": min_profit_pct,
        "TRAILING_MARKET": trailing_market,
        "SELL_FRACTION": sell_fraction,
        "REBUY_TRANCHES": rebuy_tranches,
        "REBUY_TREND_DAYS": rebuy_trend_days,
        "notify": notify_fn,
    }
    if spec.use_cache_trend_file:
        values["CACHE_TREND"] = cache_path(CACHE_SHORT_TREND_FILENAME)
    if spec.has_default_trail_pct:
        values["DEFAULT_TRAIL_PCT"] = default_trail_pct
    return VenueTrailingConfig(values)


_VENUE_CONFIG_CACHE: dict[str, VenueTrailingConfig] = {}


def get_venue_config(venue: str, *, reload: bool = False) -> VenueTrailingConfig:
    """Return the cached isolated ``VenueTrailingConfig`` for ``venue`` (loading lazily on first use)."""
    norm = normalize_venue_name(venue) or (clean_scalar_str(venue) or "").lower()
    adapter_cls = VENUE_ADAPTER_REGISTRY.get(norm)
    if adapter_cls is None:
        raise KeyError(f"Unsupported trailing-stop venue: {venue!r}")
    if reload or norm not in _VENUE_CONFIG_CACHE:
        _VENUE_CONFIG_CACHE[norm] = load_venue_trailing_config(adapter_cls._TRAILING_SPEC)
    return _VENUE_CONFIG_CACHE[norm]


def _resolve_persisted_enabled(adapter_cls: type[TrailingAdapterBase], cfg: VenueTrailingConfig) -> bool:
    merged = dict(cfg._ENV_MAP)
    merged.update(clone_process_env())
    return required_bool_env(adapter_cls._ENABLED_ENV_VAR, merged)


def _print_persisted_status_for_venue(adapter_cls: type[TrailingAdapterBase]) -> None:
    """Print persisted trailing state for ``adapter_cls`` without creating live venue clients."""
    cfg = adapter_cls.venue_config()
    enabled = _resolve_persisted_enabled(adapter_cls, cfg)
    state = TrailingStateStore.load_state(
        cfg.STATE_FILE,
        fail_closed=False,
        label="trailing status",
        read_only=True,
    )
    if not isinstance(state, dict):
        state = {}
    trail_map = cfg.TRAIL_PCT if isinstance(cfg.TRAIL_PCT, dict) else {}
    if adapter_cls._PREFER_ASSET_LABEL:
        for asset, trail in trail_map.items():
            entry = casefold_get(state, asset, {})
            if not isinstance(entry, dict):
                entry = {}
            peak = safe_pos_float(entry.get("peak"), default=None)
            t_f = safe_nonneg_float(trail, default=0.0)
            rb = entry.get("rebuy") if isinstance(entry.get("rebuy"), dict) else None
            print(
                f"{asset}: peak={peak} trailing={trail}% "
                + (f"sells below {peak * (1 - t_f / 100):.4f}" if peak else "(no peak yet)")
                + (f"  | re-buy ARMED (qty {rb.get('qty')}, min {rb.get('low')})" if rb else "")
            )
        print(f"ENABLED={enabled}  REBUY={cfg.REBUY_ENABLED} (bounce {cfg.REBUY_BOUNCE_PCT}%)")
        return

    for symbol, trail in trail_map.items():
        entry = casefold_get(state, symbol, {})
        if not isinstance(entry, dict):
            entry = {}
        peak = safe_pos_float(entry.get("peak"), default=None)
        tr_f = safe_nonneg_float(trail, default=0.0)
        mode = (
            "pending order" if entry.get("pending_order") else
            "warming up" if "warmup_at" in entry else
            "waiting for rebuy" if entry.get("rebuy") else
            "tracking" if peak else "uninitialized"
        )
        stop = peak * (1 - tr_f / 100) if peak else None
        print(
            f"{symbol}: state={mode} peak={peak} trailing={trail}% threshold={stop} "
            f"warmup_at={entry.get('warmup_at')}"
        )
    print("Persisted state only; this does not confirm a running bot or a fresh price.")
    print(f"ENABLED={enabled} (a dry run if False)")


class TrailingStop(TrailingAdapterBase):
    """Binance adapter for TrailingCore (routed through MarketApi/Instrument.place)."""

    _VENUE_SLUG = "binance"
    _VENUE_LABEL = "Binance"
    _HEARTBEAT_NAME = "Binance-trailing"
    _LOG_TAG = "[TRAIL]"
    _ENABLED_ENV_VAR = "TRAILING_ENABLED"
    _TRAILING_SPEC = VenueTrailingSpec(
        venue="binance",
        env_prefix="TRAILING_",
        key_by_asset=False,
        rebuy_mode_attr="REBUY_MODE_BY_SYMBOL",
        resolve_state_subdir=True,
        fixed_min_notional_usd=11.0,
        has_default_trail_pct=False,
        has_trailing_market=False,
        has_sell_fraction=True,
        has_rebuy_tranches=True,
        has_rebuy_trend_days=True,
        use_cache_trend_file=False,
    )

    @classmethod
    def venue_config(cls) -> VenueTrailingConfig:
        return get_venue_config(cls._VENUE_SLUG)

    @classmethod
    def build_runtime(cls, *, log=log) -> TrailingStop:
        from providers.binance_provider import BinanceProvider
        from providers.market_api import api as po

        return cls(BinanceProvider.trailing_api(), po, _sym_registry, log=log)

    def __init__(
        self,
        api,
        po,
        sym,
        log=log,
        enabled=None,
        sell_fraction=None,
        state_file=None,
        min_profit_pct=None,
    ):
        cfg = self.venue_config()
        self._venue_cfg = cfg
        self.api = api
        self.po = po
        self.sym = sym
        eff_sell_fraction = cfg.SELL_FRACTION if sell_fraction is None else sell_fraction
        eff_state_file = cfg.STATE_FILE if state_file is None else state_file
        eff_min_profit = cfg.MIN_PROFIT_PCT if min_profit_pct is None else min_profit_pct
        self.sell_fraction = _finite(
            eff_sell_fraction, name="TRAILING_SELL_FRACTION", minimum=0.0, maximum=1.0
        )
        eff_min_profit = _finite(
            eff_min_profit, name="TRAILING_MIN_PROFIT_PCT", minimum=0.0
        )
        _finite(cfg.CHECK_SECONDS, name="TRAILING_CHECK_SECONDS", minimum=0.1)
        _finite(cfg.REBUY_BOUNCE_PCT, name="TRAILING_REBUY_BOUNCE_PCT", minimum=0.0)
        if cfg.REBUY_TRANCHES != 1:
            raise ValueError("TRAILING_REBUY_TRANCHES currently supports only the value 1")
        self._balances = []
        self._long_trend_cache = {}
        default_enabled = self._resolve_default_enabled() if enabled is None else False
        self._init_adapter_core(
            log=log,
            enabled=enabled,
            default_enabled=default_enabled,
            state_file=eff_state_file,
            min_notional=cfg.MIN_NOTIONAL_USD,
            rebuy_enabled=cfg.REBUY_ENABLED,
            rebuy_bounce_pct=cfg.REBUY_BOUNCE_PCT,
            rebuy_skip_if_trend_down=cfg.REBUY_SKIP_IF_TREND_DOWN,
            sell_skip_if_trend_up=cfg.SELL_SKIP_IF_TREND_UP,
            sell_trend_defer_max_sec=cfg.SELL_TREND_DEFER_MAX_SEC,
            sell_fraction=self.sell_fraction,
            item_isolation=True,
            min_profit_pct=eff_min_profit,
        )
        self.order_lifecycle = TrackedOrderLifecycle(
            self.po,
            provider_name="BINANCE",
            venue="Binance",
            missing_confirmations=1,
            retry_on_lookup_error=True,
            max_age_seconds=180,
        )

    def _long_trend_up(self, symbol: str) -> bool:
        """Compare a fresh price with a complete, contiguous closed-day SMA."""
        symbol = clean_upper_scalar(symbol)
        if symbol is None:
            return False
        trend_days = self._module_attr("REBUY_TREND_DAYS", 100)
        now = time.time()
        day = math.floor(now / 86400.0)
        cached = self._long_trend_cache.get(symbol)
        try:
            if cached and cached[1] == day:
                sma = cached[0]
            else:
                klines = self.api.client.get_klines(
                    symbol=symbol, interval="1d", limit=trend_days + 1
                ) or []
                closed = [
                    k for k in klines
                    if isinstance(k, (list, tuple)) and len(k) >= 7
                    and not any(isinstance(k[i], bool) for i in (0, 4, 6))
                    and (
                        safe_float(k[6], default=None) is not None
                        and safe_float(k[6], default=0.0) < day * 86400000
                    )
                ]
                window = closed[-trend_days:]
                if len(window) != trend_days:
                    raise ValueError("insufficient completed daily history")
                closes = []
                for index, kline in enumerate(window):
                    expected_open = (day - trend_days + index) * 86400000
                    close = safe_pos_float(kline[4], default=None)
                    open_t = safe_float(kline[0], default=None)
                    close_t = safe_float(kline[6], default=None)
                    if (
                        open_t != expected_open
                        or close_t != expected_open + 86400000 - 1
                        or close is None
                    ):
                        raise ValueError("stale, discontinuous or invalid daily history")
                    closes.append(close)
                sma = safe_pos_float(statistics.fmean(closes), default=None)
                if sma is None:
                    raise ValueError("invalid daily average")
                self._long_trend_cache[symbol] = (sma, day)
            price = _finite(self.api.get_current_price(symbol), name="re-buy price", minimum=0)
            return price > 0 and price > sma
        except Exception as e:  # noqa: BLE001
            self.log(f"  [TRAIL] long-trend({symbol}) unavailable ({e}) \u2014 auto rebuy OFF")
            return False

    @staticmethod
    def _find_balance_row(balances: list | None, asset: str, *, unique: bool = False) -> dict | None:
        if (target := clean_upper_scalar(asset)) is None:
            return None
        matches = [
            row for row in (balances or [])
            if isinstance(row, dict)
            and clean_upper_scalar(row.get("asset")) == target
        ]
        if not matches or (unique and len(matches) != 1):
            return None
        return matches[0]

    def cost_basis(self, pair: str):
        """Use reconciled BUY/SELL inventory for new-position warm-up, when known."""
        if (pair_norm := clean_upper_scalar(pair)) is None:
            return None
        try:
            inst_map = self._module_attr("TRAILING_INSTRUMENTS") or {}
            spec = self._lookup_symbol_entry(inst_map, pair) or inst_map[pair]
            asset = spec.base
            balance = self._find_balance_row(self._balances, asset, unique=True)
            if balance is None:
                return None
            free = safe_nonneg_float(balance.get("free"), default=None)
            locked = safe_nonneg_float(balance.get("locked"), default=None)
            if free is None or locked is None:
                return None
            return self.po.position_cost_basis(
                pair_norm or pair, free + locked, COST_BASIS_LOOKBACK_S, provider_name=self._VENUE_SLUG
            )
        except Exception as e:  # noqa: BLE001
            return self._log_cost_basis_unavailable(pair, e, "\u2014")

    def assets(self):
        inst_map = self._module_attr("TRAILING_INSTRUMENTS") or {}
        for symbol in self.sym.symbols:
            spec = self._lookup_symbol_entry(inst_map, symbol)
            if spec is not None:
                yield (symbol, spec.base, symbol, self.trail_pct_for(symbol))

    def begin_tick(self) -> bool:
        try:
            balances = self.api.get_account_assets_balances()
            if not isinstance(balances, list) or not balances:
                self._balances = []
                self.log("  ! [TRAIL] empty or invalid balance snapshot \u2014 skipping the tick")
                return False
            self._balances = balances
            return True
        except Exception as e:  # noqa: BLE001
            self.log(f"  ! [TRAIL] balances unavailable ({e}) \u2014 skipping the tick")
            return False

    def has_valid_balance(self, asset: str) -> bool:
        bal = self._find_balance_row(self._balances, asset)
        if bal is None:
            return True
        f = safe_nonneg_float(bal.get("free", 0.0), default=None)
        l = safe_nonneg_float(bal.get("locked", 0.0), default=None)
        return f is not None and l is not None

    def free_qty(self, asset: str) -> float:
        bal = self._find_balance_row(self._balances, asset)
        return safe_nonneg_float(bal.get("free"), default=0.0) if bal is not None else 0.0

    def total_qty(self, asset: str) -> float | None:
        bal = self._find_balance_row(self._balances, asset)
        if bal is None:
            return 0.0
        f = safe_nonneg_float(bal.get("free", 0.0), default=None)
        l = safe_nonneg_float(bal.get("locked", 0.0), default=None)
        if f is None or l is None:
            return None
        return safe_nonneg_float(f + l, default=None)

    def unlock_qty(self, pair: str) -> bool:
        """Cancel open SELL orders to release locked quantity for emergency stop."""
        try:
            cancel_fn = getattr(self.api, "cancel_open_orders", None)
            if callable(cancel_fn):
                inst_map = self._module_attr("TRAILING_INSTRUMENTS") or {}
                spec = self._lookup_symbol_entry(inst_map, pair)
                asset = spec.base if spec is not None else None
                if asset and self._balances:
                    bal = self._find_balance_row(self._balances, asset)
                    if bal is not None and safe_pos_float(bal.get("locked", 0.0), default=0.0) <= 0.0:
                        return False
                cancel_fn("SELL", pair)
                refreshed = self.api.get_account_assets_balances()
                if isinstance(refreshed, list) and refreshed:
                    self._balances = refreshed
                    return True
                return False
        except Exception as e:  # noqa: BLE001
            self.log(f"  ! [TRAIL] failed to cancel open orders for {pair}: {e}")
        return False

    def price(self, pair: str):
        return safe_pos_float(self.api.get_current_price(pair), None)

    def _submit_lifecycle_order(
        self,
        intent,
        persist,
        pair,
        side,
        qty,
        price,
        kind="TRAIL",
        bypass_guards=None,
        market=False,
    ):
        """Submit through Instrument without losing its typed refusal state."""
        outcome_context = {}
        side_u = clean_upper_scalar(side) or ""
        if bypass_guards is None:
            bypass_guards = {"all"} if side_u == "SELL" else {"math_reference"}
        is_market = _parse_bool_flag(market, False)
        use_crossing = (not is_market) and allows_near_market_crossing(self._VENUE_SLUG, pair)
        price_f = safe_pos_float(price, None)
        submit_price = price
        if side_u in {"BUY", "SELL"} and use_crossing and price_f is not None:
            cand = compute_near_market_limit_price(
                side_u, price_f, MONITOR_MIN_PROC / 100.0, crossing=True
            )
            sell_anchor = safe_pos_float(
                intent.get("sell_price") if isinstance(intent, dict) else None, default=None
            )
            if side_u == "BUY" and sell_anchor is not None and price_f < sell_anchor <= cand:
                cand = price_f
            submit_price = cand

        def submit_once():
            if side_u not in {"BUY", "SELL"}:
                outcome_context.update(accepted=False, state="refused", reason="invalid_side")
                raise SubmissionRefused("invalid_side")
            if not is_market and safe_pos_float(submit_price, default=None) is None:
                outcome_context.update(accepted=False, state="refused", reason="invalid_price")
                raise SubmissionRefused("invalid_price")
            coid = intent.get("client_order_id") if isinstance(intent, dict) else None
            place_kw = build_producer_place_kwargs(
                owner="trailing_stop",
                venue=self._VENUE_SLUG,
                symbol=pair,
                side=side_u,
                qty=qty,
                limit_price=submit_price,
                reference_price=price_f if price_f is not None else submit_price,
                is_market=is_market,
                crossing_allowed=use_crossing,
                wait_for_trend=(side_u != "SELL"),
                force=is_market,
                kind=kind,
                intent_id=intent.get("intent_id") if isinstance(intent, dict) else None,
                client_order_id=coid,
                bypass_guards=bypass_guards,
                outcome_context=outcome_context,
            )
            if coid:
                place_kw.setdefault("client_order_id", coid)
            response = self.po.place(pair, side_u, submit_price, qty, **place_kw)
            return propagate_submission_refusal(response, outcome_context)

        return self._submit_and_clear_if_refused(intent, persist, submit_once)

    def run(self):
        mode = "\u26a0 ACTIVE (it really sells)" if self.enabled else "DRY RUN (it only logs)"
        check_sec = safe_pos_float(self._module_attr("CHECK_SECONDS", 60.0), default=60.0) or 60.0
        self._run_trailing_loop(
            check_sec,
            [
                f"=== TRAILING STOP started \u2014 {mode} ===",
                "    coins/thresholds: "
                + ", ".join(f"{symbol}={trail}%" for symbol, _asset, _pair, trail in self.assets()),
            ],
        )


class KrakenTrailing(StrategyExecutorTrailingAdapter):
    """Kraken adapter delegating shared trailing lifecycle logic to ``StrategyExecutorTrailingAdapter``."""

    _VENUE_SLUG = "kraken"
    _VENUE_LABEL = "Kraken"
    _HEARTBEAT_NAME = "Kraken-trailing"
    _LOG_TAG = "[TRAIL-K]"
    _ENABLED_ENV_VAR = "KRAKEN_TRAILING_ENABLED"
    _TRAILING_SPEC = VenueTrailingSpec(
        venue="kraken",
        env_prefix="KRAKEN_TRAILING_",
        key_by_asset=True,
        rebuy_mode_attr="REBUY_MODE_BY_ASSET",
        has_default_trail_pct=True,
        has_trailing_market=True,
        has_rebuy_trend_days=False,
        notify_env_keys=("SYMBOL_LABEL", "KRAKEN_PAIR"),
        notify_default_label="CRYPTO",
    )

    @classmethod
    def venue_config(cls) -> VenueTrailingConfig:
        return get_venue_config(cls._VENUE_SLUG)

    @classmethod
    def build_runtime(cls, *, log=log) -> KrakenTrailing:
        from providers.kraken_provider import KrakenProvider

        # Dedicated trailing credentials keep nonce separate from _BOT.
        return cls(KrakenProvider.build_trailing_client(), log=log)

    def __init__(
        self,
        client,
        log=log,
        enabled=None,
        state_file=None,
        min_profit_pct=None,
        trailing_market: bool | None = None,
    ):
        from providers.kraken_provider import KrakenProvider

        cfg = self.venue_config()
        self._venue_cfg = cfg
        self.client = client
        self._init_executor_adapter(
            KrakenProvider(client=client),
            log=log,
            enabled=enabled,
            state_file=cfg.STATE_FILE if state_file is None else state_file,
            min_profit_pct=cfg.MIN_PROFIT_PCT if min_profit_pct is None else min_profit_pct,
            trailing_market=trailing_market,
            notify_fn=cfg.notify,
        )

    def _balance_ex_map(self) -> dict | None:
        if self._tick_balances is not None:
            return self._tick_balances
        try:
            bx_map = self.client._private("BalanceEx")
        except Exception as e:  # noqa: BLE001
            self.log(f"  ! {self._LOG_TAG} BalanceEx failed ({e.__class__.__name__}: {e})")
            return None
        if not isinstance(bx_map, dict) or not bx_map:
            return None
        return bx_map

    def _fetch_balances_snapshot(self) -> dict | None:
        return self._balance_ex_map()

    def _balance_ex_entries(self, asset: str) -> list[object]:
        if isinstance(asset, bool) or not isinstance(asset, str) or not asset.strip():
            return []
        bx_map = self._balance_ex_map()
        if not isinstance(bx_map, dict):
            return []
        from providers.kraken_provider import _kraken_balance_asset_candidates

        cand_folded = {
            c.casefold()
            for c in _kraken_balance_asset_candidates(asset)
            if isinstance(c, str) and c
        }
        if not cand_folded:
            return []
        return [
            val
            for k, val in bx_map.items()
            if isinstance(k, str) and k.strip().casefold() in cand_folded
        ]

    def has_valid_balance(self, asset: str) -> bool:
        if self._balance_ex_map() is None:
            return False
        for bx in self._balance_ex_entries(asset):
            if not isinstance(bx, dict):
                return False
            bal_f = safe_nonneg_float(bx.get("balance"), default=None)
            hold_f = safe_nonneg_float(bx.get("hold_trade", 0.0), default=None)
            if bal_f is None or hold_f is None:
                return False
        return True

    def free_qty(self, asset: str) -> float:
        """Return FREE balance (total minus order holds), excluding locked orders."""
        total_free = 0.0
        for bx in self._balance_ex_entries(asset):
            if not isinstance(bx, dict):
                return 0.0
            bal_f = safe_nonneg_float(bx.get("balance"), default=None)
            hold_f = safe_nonneg_float(bx.get("hold_trade", 0.0), default=None)
            if bal_f is None or hold_f is None:
                return 0.0
            total_free += safe_nonneg_float(bal_f - hold_f, default=0.0)
        return total_free

    def total_qty(self, asset: str) -> float | None:
        if self._balance_ex_map() is None:
            return None
        total_bal = 0.0
        for bx in self._balance_ex_entries(asset):
            if not isinstance(bx, dict):
                return None
            bal_f = safe_nonneg_float(bx.get("balance", 0), default=None)
            if bal_f is None:
                return None
            total_bal += bal_f
        return total_bal

    def _asset_for_pair(self, pair: str) -> str:
        resolved = super()._asset_for_pair(pair)
        return resolved or split_kraken_pair(pair)[0]

    def _open_sell_orders_for_unlock(self, pair: str) -> list[str]:
        open_ords = self.client.open_orders() or {}
        if not isinstance(open_ords, dict):
            return []
        oids: list[str] = []
        for txid, ord_info in open_ords.items():
            if not isinstance(ord_info, dict):
                continue
            raw_descr = ord_info.get("descr")
            descr = raw_descr if isinstance(raw_descr, dict) else {}
            ord_pair = str(descr.get("pair") or ord_info.get("pair") or "")
            if extract_order_side(ord_info) == "SELL" and (
                ord_pair == pair or kraken_pair_matches(pair, ord_pair)
            ):
                oids.append(str(txid))
        return oids

    def _cancel_open_order_for_unlock(self, pair: str, oid: str) -> bool:
        _ = pair
        res = self.client.cancel_order(oid)
        if res is False or (
            isinstance(res, dict)
            and "count" in res
            and safe_pos_float(res.get("count"), default=0.0) <= 0.0
        ):
            return False
        return True


class HyperliquidTrailing(StrategyExecutorTrailingAdapter):
    """Hyperliquid spot adapter delegating all trailing logic to ``StrategyExecutorTrailingAdapter``."""

    _VENUE_SLUG = "hyperliquid"
    _VENUE_LABEL = "Hyperliquid"
    _HEARTBEAT_NAME = "HL-trailing"
    _LOG_TAG = "[TRAIL-HL]"
    _ENABLED_ENV_VAR = "HL_TRAILING_ENABLED"
    _TRAILING_SPEC = VenueTrailingSpec(
        venue="hyperliquid",
        env_prefix="HL_TRAILING_",
        key_by_asset=True,
        rebuy_mode_attr="REBUY_MODE_BY_ASSET",
        has_default_trail_pct=True,
        has_trailing_market=True,
        has_rebuy_trend_days=True,
        notify_env_keys=("SYMBOL_LABEL", "HL_COIN"),
        notify_default_label="HL",
    )

    @classmethod
    def venue_config(cls) -> VenueTrailingConfig:
        return get_venue_config(cls._VENUE_SLUG)

    @classmethod
    def build_runtime(cls, *, log=log) -> HyperliquidTrailing:
        if socket.getdefaulttimeout() is None:
            socket.setdefaulttimeout(30)
        return cls(log=log)

    @classmethod
    def _default_primary_token(cls, cfg: VenueTrailingConfig) -> str:
        if cfg.TRAIL_PCT:
            return next(iter(cfg.TRAIL_PCT))
        merged = dict(cfg._ENV_MAP)
        merged.update(clone_process_env())
        for env_key in ("HL_SPOT_TOKEN", "HL_COIN"):
            raw = clean_upper_scalar(optional_env(env_key, "", env=merged))
            if raw:
                return raw
        return "HYPE"

    def __init__(
        self,
        client=None,
        *,
        provider=None,
        log=log,
        enabled=None,
        state_file=None,
        min_profit_pct=None,
        trailing_market: bool | None = None,
        rebuy_trend_days: int | None = None,
    ):
        cfg = self.venue_config()
        self._venue_cfg = cfg
        self.client = client
        self._explicit_provider = provider is not None
        primary_tok = self._default_primary_token(cfg)
        if provider is not None:
            primary_provider = provider
        else:
            from providers.hyperliquid_provider import HyperliquidProvider

            primary_provider = HyperliquidProvider(token=primary_tok, client=client)
        self._init_executor_adapter(
            primary_provider,
            log=log,
            enabled=enabled,
            state_file=cfg.STATE_FILE if state_file is None else state_file,
            min_profit_pct=cfg.MIN_PROFIT_PCT if min_profit_pct is None else min_profit_pct,
            trailing_market=trailing_market,
            notify_fn=cfg.notify,
            rebuy_trend_days=cfg.REBUY_TREND_DAYS if rebuy_trend_days is None else rebuy_trend_days,
        )
        self._executors_by_asset[primary_tok] = self.executor

    def _executor_for(self, pair: str = ""):
        if self._explicit_provider or not pair:
            return self.executor
        base = canonical_base_asset(pair) or clean_upper_scalar(pair) or ""
        if not base:
            return self.executor
        cached = self._executors_by_asset.get(base)
        if cached is not None:
            return cached
        from providers.hyperliquid_provider import HyperliquidProvider

        exec_api = AuditedStrategyExecutor(
            HyperliquidProvider(token=base, client=self.client),
            venue=self._VENUE_LABEL,
        )
        self._executors_by_asset[base] = exec_api
        return exec_api


VENUE_ADAPTER_REGISTRY: dict[str, type[TrailingAdapterBase]] = {
    TrailingStop._VENUE_SLUG: TrailingStop,
    KrakenTrailing._VENUE_SLUG: KrakenTrailing,
    HyperliquidTrailing._VENUE_SLUG: HyperliquidTrailing,
}


def resolve_selected_venues(raw_venue: str = "all") -> list[str]:
    """Parse ``--venue`` (``all`` or comma-separated venue slugs) into validated registry keys."""
    clean = (clean_scalar_str(raw_venue) or "all").lower()
    if clean == "all":
        return list(VENUE_ADAPTER_REGISTRY.keys())
    selected: list[str] = []
    for token in split_csv(clean):
        norm = normalize_venue_name(token) or token.strip().lower()
        if norm not in VENUE_ADAPTER_REGISTRY:
            supported = ", ".join(VENUE_ADAPTER_REGISTRY)
            raise ValueError(f"Unknown trailing-stop venue {token!r} (expected 'all' or one of: {supported})")
        if norm not in selected:
            selected.append(norm)
    if not selected:
        raise ValueError("At least one venue must be selected")
    return selected


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified multi-venue trailing-stop crash circuit breaker (Binance, Kraken, Hyperliquid).",
    )
    parser.add_argument(
        "--venue",
        default="all",
        help="venue(s) to run: 'all' (default) or comma-separated slugs (binance,kraken,hyperliquid)",
    )
    add_once_status_cli_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    venues = resolve_selected_venues(args.venue)
    if _parse_bool_flag(args.status, default=False):
        for idx, venue in enumerate(venues):
            adapter_cls = VENUE_ADAPTER_REGISTRY[venue]
            if len(venues) > 1:
                if idx > 0:
                    print()
                print(f"=== {adapter_cls._VENUE_LABEL} ===")
            _print_persisted_status_for_venue(adapter_cls)
        return 0

    import log as _log_mirror  # noqa: F401 -- ensure daily logger/trailing_stop_YYYY-MM-DD.log mirror

    if socket.getdefaulttimeout() is None:
        socket.setdefaulttimeout(30)

    if len(venues) == 1:
        venue = venues[0]
        single_instance(f"{venue}_trailing")
        adapter = VENUE_ADAPTER_REGISTRY[venue].build_runtime(log=log)
        return adapter.dispatch_cli(args)

    single_instance("trailing_stop")
    for venue in venues:
        single_instance(f"{venue}_trailing")
    adapters: dict[str, TrailingAdapterBase] = {}
    init_errors: dict[str, dict[str, object]] = {}
    for venue in venues:
        try:
            adapters[venue] = VENUE_ADAPTER_REGISTRY[venue].build_runtime(log=log)
        except Exception as exc:  # noqa: BLE001 -- isolate one venue's startup failure from sibling venues
            err_msg = f"{exc.__class__.__name__}: {exc}"
            init_errors[venue] = {"status": "error", "error": err_msg}
            log(f"  ! [TRAIL] {venue}: runtime init failed ({err_msg}) -- continuing with remaining venues")
    if not adapters:
        log("  ! [TRAIL] all selected venues failed runtime initialization -- exiting")
        return 1
    runner = MultiVenueTrailingRunner(
        adapters,
        log=log,
        heartbeat_name="trailing_stop",
        init_errors=init_errors,
    )
    return runner.dispatch_cli(args)


if __name__ == "__main__":
    sys.exit(main())
