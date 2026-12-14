#!/usr/bin/env python3
"""Unified multi-venue trailing-stop crash circuit breaker with re-buy support.

Consolidates Binance, Kraken, and Hyperliquid trailing-stop adapters into one canonical
module over ``trailing_core`` (``TrailingCore``, ``TrailingAdapterBase``,
``StrategyExecutorTrailingAdapter``, ``MultiVenueTrailingRunner``).

Per-venue membership/thresholds live in ``instruments.conf`` (``role.trailing=yes``),
per-venue policies in ``*/trailing_stop.conf``, and persisted state per venue in
``statedb/bots/trailing_state_<venue>.json``.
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
    load_layered_env_config,
    log,
    optional_env,
    required_bool_env,
    required_float_env,
    required_int_env,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
    safe_pos_int,
    single_instance,
    split_csv,
)
from cachepaths import (
    CACHE_SHORT_TREND_FILENAME,
    cache_path,
    canonical_base_asset,
    normalize_venue_name,
    resolve_venue_trailing_state_path,
    split_kraken_pair,
    venue_capabilities,
)
import instrument_registry as _sym_registry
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
    print_trailing_status,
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
    vdir = os.path.join(root_dir, caps.code_dir or venue)
    layers = [os.path.join(root_dir, "config.env"), os.path.join(root_dir, ".env")]
    for fname in (caps.provider_config_filename, caps.bot_config_filename):
        if fname:
            layers.append(os.path.join(vdir, fname))
    layers.append(os.path.join(vdir, caps.trailing_config_filename or "trailing_stop.conf"))
    layers.append(os.path.join(vdir, ".env"))
    return tuple(layers)


def load_venue_trailing_config(spec: VenueTrailingSpec, *, root_dir: str = _ROOT) -> VenueTrailingConfig:
    """Load one venue's isolated trailing config and instrument maps without mutating os.environ."""
    file_env = load_layered_env_config(*_venue_config_layer_paths(spec.venue, root_dir=root_dir))
    eff_env = {**file_env, **clone_process_env()}
    p = spec.env_prefix
    check_s, rebuy_en, bounce, skip_down, skip_up, defer_s, min_prof = load_trailing_common_env(p, env=eff_env)
    default_pct = required_float_env(f"{p}DEFAULT_PCT", eff_env) if spec.has_default_trail_pct else None
    trend_days = required_int_env(f"{p}REBUY_TREND_DAYS", eff_env) if spec.has_rebuy_trend_days else 0
    if spec.has_rebuy_trend_days and not 1 <= trend_days < 1000:
        raise ValueError(f"{p}REBUY_TREND_DAYS must be in [1, 999]")
    instruments, trail_pct, pair_for, rebuy_mode, quote_for = load_venue_trailing_registry(
        spec.venue,
        env_prefix=p if spec.has_default_trail_pct else "",
        key_by_asset=spec.key_by_asset,
        default_trail_pct=default_pct,
        env=eff_env,
    )
    state_file = resolve_venue_trailing_state_path(spec.venue, resolve_subdir=spec.resolve_state_subdir)
    notify_default = next(
        (val for key in spec.notify_env_keys if (val := clean_scalar_str(eff_env.get(key)))),
        spec.notify_default_label,
    )
    values: dict[str, Any] = {
        "VENUE": spec.venue,
        "_ENV_MAP": file_env,
        "STATE_FILE": state_file,
        "DEFAULT_STATE": state_file,
        "TRAILING_INSTRUMENTS": instruments,
        "TRAIL_PCT": trail_pct,
        "PAIR_FOR": pair_for,
        spec.rebuy_mode_attr: rebuy_mode,
        "QUOTE_FOR": quote_for,
        "TRAILING_ENABLED": required_bool_env(f"{p}ENABLED", eff_env),
        "MIN_NOTIONAL_USD": (
            spec.fixed_min_notional_usd
            if spec.fixed_min_notional_usd is not None
            else required_float_env(f"{p}MIN_NOTIONAL_USD", eff_env)
        ),
        "CHECK_SECONDS": check_s,
        "REBUY_ENABLED": rebuy_en,
        "REBUY_BOUNCE_PCT": bounce,
        "REBUY_SKIP_IF_TREND_DOWN": skip_down,
        "SELL_SKIP_IF_TREND_UP": skip_up,
        "SELL_TREND_DEFER_MAX_SEC": defer_s,
        "MIN_PROFIT_PCT": min_prof,
        "TRAILING_MARKET": required_bool_env(f"{p}MARKET", eff_env) if spec.has_trailing_market else True,
        "SELL_FRACTION": required_float_env(f"{p}SELL_FRACTION", eff_env) if spec.has_sell_fraction else 1.0,
        "REBUY_TRANCHES": required_int_env(f"{p}REBUY_TRANCHES", eff_env) if spec.has_rebuy_tranches else 1,
        "REBUY_TREND_DAYS": trend_days,
        "notify": bind_notify(spec.notify_env_keys, notify_default) if spec.notify_env_keys else None,
    }
    if spec.use_cache_trend_file:
        values["CACHE_TREND"] = cache_path(CACHE_SHORT_TREND_FILENAME)
    if spec.has_default_trail_pct:
        values["DEFAULT_TRAIL_PCT"] = default_pct
    return VenueTrailingConfig(values)


_VENUE_CONFIG_CACHE: dict[str, VenueTrailingConfig] = {}


def get_venue_config(venue: str, *, reload: bool = False) -> VenueTrailingConfig:
    """Return the cached isolated ``VenueTrailingConfig`` for ``venue`` (loaded lazily)."""
    norm = normalize_venue_name(venue) or (clean_scalar_str(venue) or "").lower()
    adapter_cls = VENUE_ADAPTER_REGISTRY.get(norm)
    if adapter_cls is None:
        raise KeyError(f"Unsupported trailing-stop venue: {venue!r}")
    if reload or norm not in _VENUE_CONFIG_CACHE:
        _VENUE_CONFIG_CACHE[norm] = load_venue_trailing_config(adapter_cls._TRAILING_SPEC)
    return _VENUE_CONFIG_CACHE[norm]


class _VenueConfiguredMixin:
    """Bind per-venue lazy ``VenueTrailingConfig`` lookup onto leaf trailing adapters."""

    _VENUE_SLUG: str = ""

    @classmethod
    def venue_config(cls) -> VenueTrailingConfig:
        return get_venue_config(cls._VENUE_SLUG)


def _print_persisted_status_for_venue(adapter_cls: type[TrailingAdapterBase]) -> None:
    """Print persisted trailing state for ``adapter_cls`` without creating live venue clients."""
    cfg = adapter_cls.venue_config()
    enabled = required_bool_env(adapter_cls._ENABLED_ENV_VAR, {**cfg._ENV_MAP, **clone_process_env()})
    state = TrailingStateStore.load_state(
        cfg.STATE_FILE, fail_closed=False, label="trailing status", read_only=True,
    )
    rows = list(cfg.TRAIL_PCT.items()) if isinstance(cfg.TRAIL_PCT, dict) else []
    print_trailing_status(
        state,
        rows,
        enabled=enabled,
        prefer_asset_label=adapter_cls._PREFER_ASSET_LABEL,
        rebuy_enabled=cfg.REBUY_ENABLED,
        rebuy_bounce_pct=cfg.REBUY_BOUNCE_PCT,
    )


class TrailingStop(_VenueConfiguredMixin, TrailingAdapterBase):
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
        self.api, self.po, self.sym = api, po, sym
        self.sell_fraction = _finite(
            cfg.SELL_FRACTION if sell_fraction is None else sell_fraction,
            name="TRAILING_SELL_FRACTION", minimum=0.0, maximum=1.0,
        )
        eff_min_profit = _finite(
            cfg.MIN_PROFIT_PCT if min_profit_pct is None else min_profit_pct,
            name="TRAILING_MIN_PROFIT_PCT", minimum=0.0,
        )
        _finite(cfg.CHECK_SECONDS, name="TRAILING_CHECK_SECONDS", minimum=0.1)
        _finite(cfg.REBUY_BOUNCE_PCT, name="TRAILING_REBUY_BOUNCE_PCT", minimum=0.0)
        if cfg.REBUY_TRANCHES != 1:
            raise ValueError("TRAILING_REBUY_TRANCHES currently supports only the value 1")
        self._balances = []
        self._long_trend_cache = {}
        self._init_adapter_core(
            log=log,
            enabled=enabled,
            default_enabled=self._resolve_default_enabled() if enabled is None else False,
            state_file=cfg.STATE_FILE if state_file is None else state_file,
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
            self.po, provider_name="BINANCE", venue="Binance",
            missing_confirmations=1, retry_on_lookup_error=True, max_age_seconds=180,
        )

    def _long_trend_up(self, symbol: str) -> bool:
        """Compare a fresh price with a complete, contiguous closed-day SMA."""
        symbol = clean_upper_scalar(symbol)
        trend_days = safe_pos_int(self._module_attr("REBUY_TREND_DAYS", 100), default=0) or 0
        if symbol is None or not (1 <= trend_days < 1000):
            return False
        day = math.floor(time.time() / 86400.0)
        cached = self._long_trend_cache.get(symbol)
        try:
            if cached and cached[1] == day:
                sma = cached[0]
            else:
                klines = self.api.client.get_klines(symbol=symbol, interval="1d", limit=trend_days + 1) or []
                closed = [
                    k for k in klines
                    if isinstance(k, (list, tuple)) and len(k) >= 7
                    and not any(isinstance(k[i], bool) for i in (0, 4, 6))
                    and (safe_float(k[6], default=None) is not None and safe_float(k[6], default=0.0) < day * 86400000)
                ]
                window = closed[-trend_days:]
                if len(window) != trend_days:
                    raise ValueError("insufficient completed daily history")
                closes = []
                for idx, kline in enumerate(window):
                    exp_open = (day - trend_days + idx) * 86400000
                    close = safe_pos_float(kline[4], default=None)
                    if (
                        safe_float(kline[0], default=None) != exp_open
                        or safe_float(kline[6], default=None) != exp_open + 86400000 - 1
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
    def _matching_balance_rows(balances: list | None, asset: str) -> list[dict] | None:
        if (target := clean_upper_scalar(asset)) is None:
            return None
        return [
            row for row in (balances or [])
            if isinstance(row, dict) and clean_upper_scalar(row.get("asset")) == target
        ]

    @classmethod
    def _find_balance_row(cls, balances: list | None, asset: str, *, unique: bool = False) -> dict | None:
        matches = cls._matching_balance_rows(balances, asset)
        return None if (not matches or (unique and len(matches) != 1)) else matches[0]

    def _lookup_balance_pair(self, asset: str) -> tuple[float, float | None] | None:
        matches = self._matching_balance_rows(self._balances, asset)
        if matches is None or len(matches) > 1:
            return None
        if not matches:
            return 0.0, 0.0
        bal = matches[0]
        free = safe_nonneg_float(bal.get("free", 0.0), default=None)
        locked = safe_nonneg_float(bal.get("locked", 0.0), default=None)
        return None if (free is None or locked is None) else (free, locked)

    def cost_basis(self, pair: str):
        """Use reconciled BUY/SELL inventory for new-position warm-up, when known."""
        if (pair_norm := clean_upper_scalar(pair)) is None:
            return None
        try:
            inst_map = self._module_attr("TRAILING_INSTRUMENTS") or {}
            asset = (self._lookup_symbol_entry(inst_map, pair) or inst_map[pair]).base
            bal = self._find_balance_row(self._balances, asset, unique=True)
            if bal is None:
                return None
            free = safe_nonneg_float(bal.get("free"), default=None)
            locked = safe_nonneg_float(bal.get("locked"), default=None)
            if free is None or locked is None:
                return None
            return self.po.position_cost_basis(
                pair_norm or pair, free + locked, COST_BASIS_LOOKBACK_S, provider_name=self._VENUE_SLUG,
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

    def unlock_qty(self, pair: str) -> bool:
        """Cancel open SELL orders to release locked quantity for emergency stop."""
        try:
            cancel_fn = getattr(self.api, "cancel_open_orders", None)
            if not callable(cancel_fn):
                return False
            inst_map = self._module_attr("TRAILING_INSTRUMENTS") or {}
            spec = self._lookup_symbol_entry(inst_map, pair)
            if spec is not None and self._balances:
                bal = self._find_balance_row(self._balances, spec.base, unique=True)
                if bal is not None and safe_nonneg_float(bal.get("locked", 0.0), default=None) == 0.0:
                    return False
            cancel_fn("SELL", pair)
            refreshed = self.api.get_account_assets_balances()
            if isinstance(refreshed, list) and refreshed:
                self._balances = refreshed
                return True
        except Exception as e:  # noqa: BLE001
            self.log(f"  ! [TRAIL] failed to cancel open orders for {pair}: {e}")
        return False

    def price(self, pair: str):
        return safe_pos_float(self.api.get_current_price(pair), None)

    def _submit_lifecycle_order(
        self, intent, persist, pair, side, qty, price, kind="TRAIL", bypass_guards=None, market=False,
    ):
        """Submit through Instrument without losing its typed refusal state."""
        outcome_context: dict[str, Any] = {}
        side_u = clean_upper_scalar(side) or ""
        if bypass_guards is None:
            bypass_guards = {"all"} if side_u == "SELL" else {"math_reference"}
        is_market = _parse_bool_flag(market, False)
        use_crossing = (not is_market) and allows_near_market_crossing(self._VENUE_SLUG, pair)
        price_f = safe_pos_float(price, None)
        submit_price = price
        if side_u in {"BUY", "SELL"} and use_crossing and price_f is not None:
            cand = compute_near_market_limit_price(side_u, price_f, MONITOR_MIN_PROC / 100.0, crossing=True)
            sell_anchor = safe_pos_float(intent.get("sell_price") if isinstance(intent, dict) else None, default=None)
            submit_price = price_f if (side_u == "BUY" and sell_anchor is not None and price_f < sell_anchor <= cand) else cand

        def submit_once():
            if side_u not in {"BUY", "SELL"}:
                outcome_context.update(accepted=False, state="refused", reason="invalid_side")
                raise SubmissionRefused("invalid_side")
            if not is_market and safe_pos_float(submit_price, default=None) is None:
                outcome_context.update(accepted=False, state="refused", reason="invalid_price")
                raise SubmissionRefused("invalid_price")
            coid = intent.get("client_order_id") if isinstance(intent, dict) else None
            place_kw = build_producer_place_kwargs(
                owner="trailing_stop", venue=self._VENUE_SLUG, symbol=pair, side=side_u, qty=qty,
                limit_price=submit_price, reference_price=price_f if price_f is not None else submit_price,
                is_market=is_market, crossing_allowed=use_crossing, wait_for_trend=(side_u != "SELL"),
                force=is_market, kind=kind,
                intent_id=intent.get("intent_id") if isinstance(intent, dict) else None,
                client_order_id=coid, bypass_guards=bypass_guards, outcome_context=outcome_context,
            )
            if coid:
                place_kw.setdefault("client_order_id", coid)
            return propagate_submission_refusal(self.po.place(pair, side_u, submit_price, qty, **place_kw), outcome_context)

        return self._submit_and_clear_if_refused(intent, persist, submit_once)


class KrakenTrailing(_VenueConfiguredMixin, StrategyExecutorTrailingAdapter):
    """Kraken adapter delegating balances, unlock, and lifecycle to ``KrakenProvider``."""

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
        notify_env_keys=("SYMBOL_LABEL", "KRAKEN_PAIR"),
        notify_default_label="CRYPTO",
    )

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

    def _asset_for_pair(self, pair: str) -> str:
        return super()._asset_for_pair(pair) or split_kraken_pair(pair)[0]


class HyperliquidTrailing(_VenueConfiguredMixin, StrategyExecutorTrailingAdapter):
    """Hyperliquid spot adapter delegating all trailing logic to ``HyperliquidProvider``."""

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
        has_rebuy_trend_days=True,
        notify_env_keys=("SYMBOL_LABEL", "HL_COIN"),
        notify_default_label="HL",
    )

    @classmethod
    def build_runtime(cls, *, log=log) -> HyperliquidTrailing:
        if socket.getdefaulttimeout() is None:
            socket.setdefaulttimeout(30)
        return cls(log=log)

    @classmethod
    def _default_primary_token(cls, cfg: VenueTrailingConfig) -> str:
        if cfg.TRAIL_PCT:
            return next(iter(cfg.TRAIL_PCT))
        merged = {**cfg._ENV_MAP, **clone_process_env()}
        for env_key in ("HL_SPOT_TOKEN", "HL_COIN"):
            if raw := clean_upper_scalar(optional_env(env_key, "", env=merged)):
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
        if provider is None:
            from providers.hyperliquid_provider import HyperliquidProvider

            provider = HyperliquidProvider(token=primary_tok, client=client)
        self._init_executor_adapter(
            provider,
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
        if (cached := self._executors_by_asset.get(base)) is not None:
            return cached
        from providers.hyperliquid_provider import HyperliquidProvider

        exec_api = AuditedStrategyExecutor(
            HyperliquidProvider(token=base, client=self.client), venue=self._VENUE_LABEL,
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
        return list(VENUE_ADAPTER_REGISTRY)
    selected: list[str] = []
    for token in split_csv(clean):
        norm = normalize_venue_name(token) or token.strip().lower()
        if norm not in VENUE_ADAPTER_REGISTRY:
            raise ValueError(f"Unknown trailing-stop venue {token!r} (expected 'all' or one of: {', '.join(VENUE_ADAPTER_REGISTRY)})")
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
        return VENUE_ADAPTER_REGISTRY[venue].build_runtime(log=log).dispatch_cli(args)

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
    return MultiVenueTrailingRunner(
        adapters, log=log, heartbeat_name="trailing_stop", init_errors=init_errors,
    ).dispatch_cli(args)


if __name__ == "__main__":
    sys.exit(main())
