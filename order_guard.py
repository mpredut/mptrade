# order_guard.py
"""Platform-agnostic profit guard.

Rule: do not BUY above the last SELL or SELL below the last BUY, subject to a minimum
margin. Decoupled from Binance, it accepts any `provider` implementing
`last_opposite_fill(symbol, order_type)` and an optional caller-computed `window_ref`
(for example, min(sell)/max(buy) from the Binance order cache). The SAME profit logic
therefore runs on every venue instead of being embedded only in bapi_placeorder.

Market-regime data sources and provider lookup are injected by callers, while the
shared market-regime types remain provider-neutral. Reference read failures from
provider.last_opposite_fill propagate so the caller can fail closed.
Returns True when placement is allowed and False when blocked.

The profit threshold is configured per venue in versioned, non-sensitive
`order_guard.conf`. A missing file or required key aborts startup immediately."""
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
import math
import statistics
from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clean_scale,
    clean_upper_scalar,
    exact_nonneg_int,
    extract_order_id,
    extract_order_price,
    extract_order_qty,
    extract_timestamp_ms,
    extract_timestamp_s,
    is_cache_fresh,
    load_dotenv,
    normalize_side,
    obj_attr,
    opposite_side,
    profit_diff_pct,
    require_buy_sell_side,
    require_int,
    require_nonneg_float,
    require_pos_float,
    required_bool_env,
    required_float_env,
    resolve_now_ts,
    resolve_order_notional,
    resolve_patched_attr,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from typing import Optional, Callable, Any, Tuple
from cachepaths import (
    CACHE_LONG_HORIZON_FILENAME,
    cache_path,
    clean_symbol_key,
    get_cachedb_dir,  # noqa: F401
    normalize_venue_name,
)
from core.math_coercion import split_csv
from state_io import cachedb_exists, read_json_dict
import guard_hierarchy as _gh
from guard_hierarchy import (
    GUARD_REGISTRY,
    _is_valid_regime_context,
    _load_margins,
    _validate_margins_cfg,
    _venue_cfg,
    is_category_bypassed,
    is_master_bypass,
    make_intel_cache_key,
    merge_guard_scale,
    normalize_bypassed_guards,
    normalize_intel_bypass_with_qlimit2_subs,
    preflight_intelligence_guard_entry,
    profit_release_active,
    resolve_effective_bypass_guards,
    resolve_high_stake_min_notional_usd,
    set_regime_context_attrs,
    validate_guard_mode_cfg,
    validate_profit_guard_mode_cfg,
)
import external_order_guard as _ext_order_guard
from instrument_registry import with_adopted_symbols
from intelligence.internal.state.survival import (
    _read_cached_price_history,
    _resolve_trend_direction,
    _resolve_trend_duration,
    get_weight_for_cash_permission_at_quant_time,
    resolve_effective_trend_duration,
)
from intelligence.macro_sentiment_ssot import (
    load_cached_sentiment_advisor_eval,
    resolve_derived_telemetry_intervals,
    sentiment_buy_regime,
)
import llm_order_guard as _llm_order_guard
from market_regime import MarketRegimeService, MarketRegimeDecision, MarketRegimeContext
import providers.market_api as _market_api_mod
import providers.order_id_context as _order_id_ctx
from providers.ai_survival_guard import is_hold_bias_explosive_fall
from providers.intent_state_store import load_ai_order_ids
from providers.ohlc_utils import ProviderError
from providers.order_ledger import OrderLedgerReader
from providers.order_ohlc_utils import extract_remaining_qty
from providers.strategy_executor import SubmissionRefused
import qlimit_order_guard as _qlimit_order_guard

_DEFAULT_REGIME_SERVICE = MarketRegimeService()
_ORIG_GET_WEIGHT_FOR_CASH_PERMISSION = get_weight_for_cash_permission_at_quant_time
_MARGINS = _gh._MARGINS
_MARGINS_FILE_MTIME: float = _gh._MARGINS_FILE_MTIME
_MARGINS_LAST_CHECK: float = _gh._MARGINS_LAST_CHECK
_load_margins()
load_dotenv()
GT_S_ENFORCE_SELL: bool = required_bool_env("GT_S_ENFORCE_SELL")


def gt_s_enforce_sell_enabled() -> bool:
    """Return True when the short-trend deferral gate (GT_S) is enabled for SELL orders."""
    return bool(GT_S_ENFORCE_SELL)


_PROCESS_TO_MODULE = {
    "AG": "assetguardian",
    "MT": "monitortrades",
    "TA": "tradeall",
    "RT": "rtrade",
}
_KNOWN_GUARD_MODULES = frozenset(_PROCESS_TO_MODULE.values())


def resolve_caller_module(
    module: Optional[str] = None,
    *,
    prefix: Optional[str] = None,
    client_order_id: Optional[str] = None,
) -> Optional[str]:
    """Resolve canonical module identity from explicit module, order lineage prefix, or process name."""
    if (m_raw := clean_scalar_str(module)) is not None:
        m_up = m_raw.upper()
        if m_up in _PROCESS_TO_MODULE:
            return _PROCESS_TO_MODULE[m_up]
        m_low = m_raw.lower()
        return "assetguardian" if m_low == "asset_guardian" else m_low
    for candidate in (client_order_id, prefix):
        if (cand_s := clean_scalar_str(candidate)) is not None:
            try:
                owner = _order_id_ctx.resolve_order_owner(cand_s)
                if owner in _KNOWN_GUARD_MODULES:
                    return owner
            except Exception:
                pass
    try:
        return _PROCESS_TO_MODULE.get(_order_id_ctx.get_process_name())
    except Exception:
        return None


def select_extreme_reference(prices, order_type: str, *, strict: bool = True):
    """Select the directional extreme reference symmetrically for BUY and SELL."""
    side = require_buy_sell_side(order_type, name="order_type")
    if prices is None or isinstance(prices, (bool, str, bytes)) or not isinstance(prices, Iterable):
        return None
    clean_prices = [pf for p in prices if (pf := safe_pos_float(p, default=None)) is not None]
    if not clean_prices:
        return None
    if _parse_bool_flag(strict, True):
        return min(clean_prices) if side == "BUY" else max(clean_prices)
    return max(clean_prices) if side == "BUY" else min(clean_prices)


def get_profit_guard_mode_cfg(
    provider_name,
    order_type: str,
    *,
    module: Optional[str] = None,
    reference_mode: Optional[str] = None,
) -> str:
    """Read the BUY or SELL profit guard difficulty mode strictly from order_guard.conf.

    Fails fast (ValueError / KeyError) if any key or value is missing or invalid.
    """
    if reference_mode is not None:
        return validate_profit_guard_mode_cfg(reference_mode)

    side_u = require_buy_sell_side(order_type, name="order_type")
    side_l = side_u.lower()

    venue = normalize_venue_name(provider_name, default="").strip().lower()
    if not venue:
        raise ValueError(f"Missing provider_name for get_profit_guard_mode_cfg({provider_name!r}, {order_type!r})")

    m = _load_margins()
    mod = resolve_caller_module(module)

    if mod:
        mod_key = f"{mod}_{side_l}_reference"
        if mod_key in m:
            mod_val = (clean_scalar_str(m[mod_key]) or "").lower()
            if mod_val != "venue":
                return validate_profit_guard_mode_cfg(mod_val)
        elif mod_key not in _gh._OPTIONAL_MODULE_REFERENCE_KEYS:
            raise KeyError(f"Missing required module config key {mod_key!r} in order_guard.conf")

    return validate_profit_guard_mode_cfg(
        _venue_cfg(venue, f"_{side_l}_reference", margins=m, required=True)
    )


def symbol_regime(
    symbol: str,
    provider=None,
    *,
    regime_service: Optional[MarketRegimeService] = None,
    now: Optional[float] = None,
    allow_fallback: bool = True,
    snapshot_resolver: Optional[Callable[[str, Optional[float]], Optional[dict]]] = None,
    provider_resolver: Optional[Callable[[Any], Any]] = None,
) -> MarketRegimeDecision:
    """Resolve the authoritative market regime decision for symbol via MarketRegimeService.

    Verifies freshness, observation timestamps, candle continuity, and provider fallback.
    Resolvers can be injected to avoid hidden imports and global state dependencies.
    """
    svc = regime_service or _DEFAULT_REGIME_SERVICE
    if not symbol:
        return svc.evaluator.unknown("missing_symbol")
    allow_fallback = _parse_bool_flag(allow_fallback, True)

    if hasattr(provider, "market_regime"):
        try:
            return provider.market_regime(symbol, allow_fallback=allow_fallback)
        except Exception:
            pass

    snap = None
    if snapshot_resolver is not None:
        try:
            snap = snapshot_resolver(symbol, now=now)
        except Exception:
            snap = None
    elif allow_fallback:
        # Graceful fallback for direct callers that did not inject a snapshot resolver
        try:
            snap = _market_api_mod._runtime_market_regime_snapshot(symbol, now=now)
        except Exception:
            snap = None

    target_provider = provider
    if provider_resolver is not None:
        try:
            target_provider = provider_resolver(provider)
        except Exception:
            target_provider = None
    elif allow_fallback and isinstance(provider, str) and provider:
        try:
            target_provider = _market_api_mod.api.provider_by_name(provider) or provider
        except Exception:
            target_provider = provider

    try:
        resolution = svc.resolve_with_evidence(
            target_provider,
            symbol,
            horizon="short",
            snapshot=snap,
            snapshot_max_age_seconds=svc.default_snapshot_max_age_seconds(),
            allow_fallback=allow_fallback,
            now=now,
        )
        return resolution.decision
    except Exception:
        return svc.evaluator.unknown("regime_resolution_failed")


def symbol_regime_context(
    symbol: str,
    provider=None,
    *,
    regime_service: Optional[MarketRegimeService] = None,
    now: Optional[float] = None,
    allow_fallback: bool = True,
    snapshot_resolver: Optional[Callable[[str, Optional[float]], Optional[dict]]] = None,
    provider_resolver: Optional[Callable[[Any], Any]] = None,
    trend_duration_seconds: float = 0.0,
    benchmark_symbol: Optional[str] = None,
) -> MarketRegimeContext:
    """Resolve and bundle MarketRegimeContext once for multi-guard placement pipelines."""
    now_ts = resolve_now_ts(now, allow_zero=True)
    allow_fallback = _parse_bool_flag(allow_fallback, True)
    decision = symbol_regime(
        symbol,
        provider=provider,
        regime_service=regime_service,
        now=now_ts,
        allow_fallback=allow_fallback,
        snapshot_resolver=snapshot_resolver,
        provider_resolver=provider_resolver,
    )
    provider_name = getattr(provider, "name", None) or (provider if isinstance(provider, str) else None)
    dur_sec = resolve_effective_trend_duration(symbol, trend_duration_seconds)
    return MarketRegimeContext.from_decision(
        decision,
        evaluated_at=now_ts,
        symbol=symbol,
        provider=provider_name,
        trend_duration_seconds=dur_sec,
        benchmark_symbol=benchmark_symbol,
    )


def _symbol_trend(
    symbol: str,
    provider=None,
    regime_service=None,
    now=None,
    *,
    regime_context: Optional[MarketRegimeContext] = None,
    snapshot_resolver=None,
    provider_resolver=None,
) -> str:
    """Detect current macro/instant trend for symbol ('bull', 'bear', 'flat', 'unknown').

    Consumes the unified MarketRegimeDecision from MarketRegimeService.
    """
    if _is_valid_regime_context(regime_context, symbol, provider, now=now):
        return regime_context.resolved_trend
    try:
        decision = symbol_regime(
            symbol,
            provider=provider,
            regime_service=regime_service,
            now=now,
            snapshot_resolver=snapshot_resolver,
            provider_resolver=provider_resolver,
        )
        regime = decision.regime
        if regime == "sideways":
            return "flat"
        return regime
    except Exception:
        return "unknown"


def get_margin_cfg(provider_name):
    """Return the venue's configured minimum profit percentage from order_guard.conf."""
    return _venue_cfg(provider_name)


def load_long_horizon_record(symbol: str, path: Optional[str] = None) -> Optional[dict]:
    """The symbol's record of ``long_horizon_collect.json`` (52-week bounds, daily range); None when absent."""
    lh_path = path or cache_path(CACHE_LONG_HORIZON_FILENAME)
    if not cachedb_exists(lh_path, include_previous=True):
        return None
    items = read_json_dict(lh_path, default={}, recover_previous=True).get("items")
    items = items if isinstance(items, dict) else {}
    sym_raw = str(symbol or "").strip()
    sym_ck = clean_symbol_key(sym_raw) or sym_raw.upper()
    rec = items.get(sym_raw) or items.get(sym_raw.upper())
    if not isinstance(rec, dict):
        rec = next(
            (
                v for k, v in items.items()
                if isinstance(v, dict) and (clean_symbol_key(str(k)) or str(k).upper()) == sym_ck
            ),
            None,
        )
    return rec if isinstance(rec, dict) else None


def sell_margin_cfg(provider_name, symbol: str, price: float, *, long_horizon_rec=None) -> float:
    """The profit a SELL of ``symbol`` at ``price`` must clear over a lot, in percent.

    The venue margin, raised on a hold-bias symbol (``autonomous_trading_hold_bias_symbols``) to
    ``hold_bias_seller_profit_adr_mult`` x its mean daily range (``adr_7d_pct``): every seller, the bots
    included, waits for a share of the symbol's own movement, while a BUY keeps the venue margin. As for the
    by=AI floor (``evaluate_ai_hold_bias_sell_guard``) the raise is lifted in an explosive fall, except on a firm
    symbol (``autonomous_trading_hold_bias_firm_symbols``), and an unknown range leaves the venue margin.

    ``long_horizon_rec``, when given, is the symbol's already-loaded ``long_horizon_collect.json`` record
    (``load_long_horizon_record``): a caller judging many lots of one symbol reads it once, not per lot.
    """
    margin = get_margin_cfg(provider_name)
    conf = _load_margins()
    held = with_adopted_symbols(split_csv(conf["autonomous_trading_hold_bias_symbols"]))
    if clean_symbol_key(symbol) not in held:
        return margin
    rec = (load_long_horizon_record(symbol) if long_horizon_rec is None else long_horizon_rec) or {}
    adr = safe_pos_float(rec.get("adr_7d_pct"), default=None)
    fall_mult = require_nonneg_float(conf["autonomous_trading_hold_bias_fall_adr_mult"], name="hold_bias_fall_adr_mult")
    firm = clean_symbol_key(symbol) in with_adopted_symbols(split_csv(conf["autonomous_trading_hold_bias_firm_symbols"]))
    if adr is None or (not firm and is_hold_bias_explosive_fall(price, adr, rec.get("high_2d"), fall_mult)):
        return margin
    adr_mult = require_nonneg_float(conf["hold_bias_seller_profit_adr_mult"], name="hold_bias_seller_profit_adr_mult")
    return max(margin, adr_mult * adr)


def is_resting_bid(provider_name, side: str, price: float, spot_price: Optional[float]) -> bool:
    """Return True for a BUY at least the venue profit margin under ``spot_price``.

    Such a bid fills only on a further drop, so the short-trend gate (GT_S), which judges an order that
    can execute now, does not apply to it. An unknown price or spot never qualifies.
    """
    px, spot = safe_pos_float(price, default=None), safe_pos_float(spot_price, default=None)
    return (
        normalize_side(side) == "BUY"
        and px is not None
        and spot is not None
        and profit_diff_pct("BUY", px, spot) >= get_margin_cfg(provider_name)
    )


def _trend_matches_sides(side: str, trend: Any, buy_trend: str, sell_trend: str) -> bool:
    side_u = normalize_side(side)
    trend_l = trend.strip().lower() if isinstance(trend, str) else ""
    return (side_u == "BUY" and trend_l == buy_trend) or (side_u == "SELL" and trend_l == sell_trend)


_is_favorable_trend = partial(_trend_matches_sides, buy_trend="bull", sell_trend="bear")
is_adverse_trend = partial(_trend_matches_sides, buy_trend="bear", sell_trend="bull")


def get_dynamic_window_sec_cfg(
    symbol=None,
    provider=None,
    order_type: str = "BUY",
    regime_service=None,
    now=None,
    *,
    resolved_trend=None,
    regime_context=None,
    snapshot_resolver=None,
    provider_resolver=None,
) -> float:
    """Calculate the dynamic lookback window (in seconds) symmetrically for BUY and SELL:
    - Favorable trend (BUY in bull / SELL in bear): 4h - 12h (configured via dynamic_window_favorable_h)
    - Adverse trend (BUY in bear / SELL in bull): 48h - 168h (configured via dynamic_window_adverse_h)
    - Flat / unknown trend: 12h - 48h (configured via dynamic_window_flat_h)
    """
    side = "BUY" if (order_type is None or order_type == "") else require_buy_sell_side(order_type, name="order_type")

    m = _load_margins()

    trend = resolved_trend
    if trend is None and _is_valid_regime_context(regime_context, symbol, provider, margins=m, now=now):
        trend = getattr(regime_context, "resolved_trend", None)
    if trend not in {"bull", "bear", "flat", "sideways", "unknown"}:
        trend = (
            _symbol_trend(
                symbol,
                provider=provider,
                regime_service=regime_service,
                now=now,
                regime_context=regime_context,
                snapshot_resolver=snapshot_resolver,
                provider_resolver=provider_resolver,
            )
            if symbol
            else "unknown"
        )
    if side == "BUY":  # In enforce mode the SentimentAdvisor's read replaces the price trend for every BUY caller.
        ai_trend, ai_mode = ai_bias_buy_trend(now, margins=m)
        if ai_trend is not None and ai_mode == "enforce":
            trend = ai_trend
    return _dynamic_window_sec_for_trend(side, trend, m)


def _dynamic_window_sec_for_trend(side: str, trend, margins) -> float:
    """Pure: the reference window of ``trend`` for ``side`` (favorable 4-12h, flat 12-48h, adverse 48-168h)."""
    if _is_favorable_trend(side, trend):
        hours = max(4.0, min(12.0, safe_pos_float(margins.get("dynamic_window_favorable_h"), 2.0)))
    elif is_adverse_trend(side, trend):
        hours = max(48.0, min(168.0, safe_pos_float(margins.get("dynamic_window_adverse_h"), 2.0)))
    else:  # flat, sideways, chop, or unknown
        hours = max(12.0, min(48.0, safe_pos_float(margins.get("dynamic_window_flat_h"), 2.0)))
    return hours * 3600.0


# A verdict older than the advisor's longest scheduled interval means the advisor is not running.
_AI_BIAS_MAX_AGE_SEC = resolve_derived_telemetry_intervals()["max_dynamic_sentiment_interval_sec"]
_AI_BIAS_MEMO: dict = {}


def ai_bias_buy_trend(now: Optional[float] = None, *, margins=None) -> Tuple[Optional[str], str]:
    """Return ``(trend, mode)`` for the BUY profit window.

    ``trend`` is the SentimentAdvisor's directional read of the market (``bull`` | ``bear``), or None when
    ``dynamic_window_ai_bias_mode`` is off, its verdict is missing or stale, or it reads neither: the price
    trend then stands. ``mode`` is that setting.
    """
    m = _load_margins() if margins is None else margins
    mode = validate_guard_mode_cfg(m["dynamic_window_ai_bias_mode"], "dynamic_window_ai_bias_mode")
    if mode == "off":
        return None, mode
    now_ts = resolve_now_ts(now)
    # The verdict file is read once per regime-context lifetime, not on every BUY evaluation.
    if not is_cache_fresh(_AI_BIAS_MEMO.get("at"), now_ts, m["regime_context_max_age_sec"]):
        try:
            verdict = load_cached_sentiment_advisor_eval(get_cachedb_dir())
        except Exception:
            verdict = None
        _AI_BIAS_MEMO.update(at=now_ts, verdict=verdict)
    verdict = _AI_BIAS_MEMO["verdict"]
    if not isinstance(verdict, dict) or not is_cache_fresh(verdict.get("ts"), now_ts, _AI_BIAS_MAX_AGE_SEC):
        return None, mode
    regime = sentiment_buy_regime(verdict)
    return (None if regime == "flat" else regime), mode


def get_window_cfg(
    provider_name,
    symbol=None,
    order_type=None,
    *,
    regime_context=None,
    module=None,
    reference_mode=None,
) -> float:
    """Return the configured reference window in seconds from order_guard.conf symmetrically
    for the given venue and side.

    When dynamic windowing is active (mode == 'dynamic'), returns get_dynamic_window_sec_cfg(...)
    scaling lookback from 4h-12h in favorable trend to 48h-168h in adverse trend.
    Otherwise returns `<venue>_window_h` (or default_window_h) in seconds.
    """
    name = normalize_venue_name(provider_name, default="")
    side = normalize_side(order_type)

    if side in ("BUY", "SELL"):
        mode = get_profit_guard_mode_cfg(
            name, side, module=module, reference_mode=reference_mode
        )
        if mode == "off":
            return 0.0
        if mode == "dynamic":
            return get_dynamic_window_sec_cfg(
                symbol,
                provider=name,
                order_type=side,
                regime_context=regime_context,
            )

    return require_nonneg_float(_venue_cfg(name, "_window_h"), name="window_h") * 3600.0


def _order_ts_qty_price(o):
    if not isinstance(o, dict):
        return 0.0, 0.0, 0.0
    return (
        extract_timestamp_s(o, default=0.0) or 0.0,
        extract_order_qty(o, default=0.0) or 0.0,
        extract_order_price(o, default=0.0) or 0.0,
    )


def _aggregate_reference_prices(active_lots, valid_opp, side: str, mode: str, order_qty=None):
    """Aggregate active lots into a reference price symmetrically for BUY and SELL.

    In ``dynamic`` mode an order of a known quantity closes the open lots that suit it best first (a BUY the
    dearest sales, a SELL the cheapest buys) and is judged against the last lot it reaches; with no quantity,
    or with more than is open, against the strict extreme. A small buy-back of what was sold dear is thus not
    held under the cheapest sale still open."""
    active_prices = []
    valid_weighted = []
    for item in (active_lots or []):
        try:
            q_raw, px_raw = item
        except (TypeError, ValueError):
            continue
        px_f = safe_pos_float(px_raw, 0.0)
        if px_f > 0.0:
            active_prices.append(px_f)
            q_f = safe_pos_float(q_raw, 0.0)
            if q_f > 0.0:
                valid_weighted.append((q_f, px_f))
    if not active_prices:
        return None
    strict_ref = select_extreme_reference(active_prices, side, strict=True)
    if mode == "dynamic" and (uncovered := safe_pos_float(order_qty, default=None)) is not None:
        for lot_qty, lot_px in sorted(valid_weighted, key=lambda lot: lot[1], reverse=side == "BUY"):
            uncovered -= lot_qty
            if uncovered <= 1e-12:
                return lot_px
    if mode in ("on", "strict", "dynamic"):
        return strict_ref
    if mode == "off":
        return None
    weighted_qty = sum(q for q, _ in valid_weighted)
    if weighted_qty > 0:
        avg_ref = sum(q * px for q, px in valid_weighted) / weighted_qty
    else:
        avg_ref = statistics.fmean(active_prices)
    finite_ts_opp = []
    for item in (valid_opp or []):
        try:
            ts_raw, _, px_raw = item
        except (TypeError, ValueError):
            continue
        ts_f = safe_nonneg_float(ts_raw, -1.0)
        px_f = safe_pos_float(px_raw, 0.0)
        if ts_f >= 0.0 and px_f > 0.0:
            finite_ts_opp.append((ts_f, px_f))
    if finite_ts_opp:
        last_ref = max(finite_ts_opp, key=lambda x: x[0])[1]
    else:
        last_ref = active_prices[-1]
    if mode == "average":
        return avg_ref
    if mode == "last":
        return last_ref
    if mode == "hybrid":
        return select_extreme_reference([avg_ref, last_ref], side, strict=False)
    return strict_ref


def active_cycle_window_ref(
    opp_orders, same_orders=None, order_type="SELL", *, margin_pct: float, reference_mode=None, order_qty=None,
):
    """The window reference of the price-reference modes, from the opposite-side fills the lot book still
    holds open (``open_lots``: the one account of which fills later same-side fills have closed).

    When every opposite fill has been closed all of them count again: while a window holds a sale, a BUY
    answers to one. The result is therefore not monotone in the window length (a wider window can keep one old
    lot open and be the more permissive one), and the dynamic mode nests its windows
    (``_nested_dynamic_window_ref``)."""
    side = normalize_side(order_type)
    if side not in ("BUY", "SELL"):
        return None
    mode = validate_profit_guard_mode_cfg(reference_mode or "strict")
    if mode == "off":
        return None
    lots = open_lots(opp_orders, same_orders, side, margin_pct) or open_lots(opp_orders, (), side, margin_pct)
    return _aggregate_reference_prices(
        # A fill that names only its price still binds: it is no lot, but it is a reference.
        [(lot[0], lot[1]) for lot in lots] or [(0.0, _order_ts_qty_price(o)[2]) for o in opp_orders or ()],
        [(_order_ts_qty_price(lot[3])[0], lot[0], lot[1]) for lot in lots],
        side,
        mode,
        order_qty,
    )


def held_base_qty(provider, symbol: str) -> Optional[tuple]:
    """``(free, locked in resting orders)`` of ``symbol``'s base asset in the venue wallet; None when the venue
    cannot tell. ``open_lots`` clips the lot book to it."""
    spec = provider.resolve_venue_instrument_spec(provider.name, symbol)
    pair = provider.free_and_locked_balance(spec.base) if spec is not None else None
    free = safe_nonneg_float(pair[0], default=None) if pair is not None else None
    return None if free is None else (free, safe_nonneg_float(pair[1], default=None) or 0.0)


LOT_DUST_RATIO = 0.02  # A remnant of a lot, or a closing of one, under this share of the lot is dust.

# How long a lot of an isolated owner (``ISOLATED_FILL_OWNERS``) stays that owner's alone. An rtrade lot has its
# exit for RTRADE_FOLLOWUP_HOURS and RTRADE_DEFAULT_ORDER_TTL_SEC on top for the market close. One still unsold then
# missed its moment: it joins the lots of the fleet, which sells it only in profit (owner's rule, 31 Dec 2026).
ISOLATED_LOT_HOLD_SEC = {
    "rtrade": required_float_env("RTRADE_FOLLOWUP_HOURS") * 3600.0 + required_float_env("RTRADE_DEFAULT_ORDER_TTL_SEC"),
}
# The rule starts here: the sales before it closed the lots they closed, and are not matched again.
ISOLATED_LOTS_SHARED_SINCE_TS = required_float_env("ISOLATED_LOTS_SHARED_SINCE_TS")


def _isolated_lots(events, isolated_owners) -> list:
    """What the isolated owners bought and have not sold, as ``(fill time, quantity, price, owner, fill)``.

    Each keeps a book of its own: its sale closes the latest of its buys, and a round that began with the SELL is
    closed by its next buy."""
    left = []
    for owner, hold_s in isolated_owners.items():
        lots, short_qty, short_ts = [], 0.0, 0.0
        for ts, is_same, qty, px, fill in events:
            if _order_id_ctx.fill_owner(fill) != owner:
                continue
            if ts - short_ts > hold_s:
                short_qty = 0.0  # Its buy is not in this history: it is not the next one's to close.
            if not is_same:
                closed = min(qty, short_qty)
                short_qty -= closed
                if qty - closed > qty * LOT_DUST_RATIO:
                    lots.append([ts, qty - closed, px, owner, fill, qty])
                continue
            while lots and qty > 1e-12:
                sold = min(qty, lots[-1][1])
                qty -= sold
                lots[-1][1] -= sold
                if lots[-1][1] <= lots[-1][5] * LOT_DUST_RATIO:
                    lots.pop()
            short_qty, short_ts = short_qty + qty, ts
        left += [tuple(lot[:5]) for lot in lots]
    return left


def open_lots(
    opp_orders, same_orders, order_type: str, margin_pct: float, held: Optional[tuple] = None,
    isolated_owners=(), closings: Optional[list] = None,
    seller: Optional[str] = None, now_ts: Optional[float] = None,
) -> list:
    """Opposite-side fills still open for an order of ``order_type``, as ``[qty, price, owner, fill]`` lots, the
    most favourable first (for a SELL the cheapest buys).

    Each same-side fill closed, in time order, the lots it cleared ``margin_pct`` against, most favourable first;
    what it sold beyond them closed its owner's own lots (a loss exit belongs to the lot's buyer), then the rest.
    A lot therefore stays open until a sale has paid for it, whoever bought last, and the reference of the next
    order is the lot that order would close. A remnant under ``LOT_DUST_RATIO`` of its lot is dust.
    ``closings``, when given, receives ``(same-side fill, lot, quantity)`` for every lot a fill closed (the lot
    as ``[its quantity when opened, price, owner, fill]``): the record the lot audit judges sales by.

    ``held`` (``held_base_qty``: free, locked) is what the wallet holds: a book larger than it has lots that
    left the account some other way (a transfer, a fee paid in the asset, a sale on another pair), and the
    oldest are dropped until it fits. On 14 Dec 2026 the 180-day TAO book kept 23.8 TAO bought near 290 against
    a wallet of 0.19. Dust the clip leaves of a lot goes too, unless it is the only lot left: on 19 Dec 2026 a
    remnant of 0.0021 TAO was the only lot in profit, so the gate passed 249 sales cut to a size no venue takes.

    ``isolated_owners`` (``ISOLATED_LOT_HOLD_SEC``: owner -> seconds) keep a book of their own: their fills open and
    close no lot here, and what they bought and have not sold is not this book's to hold. It rests in their exit
    orders, so it comes off the locked part only: a fill the history has not caught up with can never take the
    free part out of the book. Left in, 1.64 TAO rtrade had just bought let 1.55 TAO of gone lots back. In a SELL
    book a lot such an owner has not sold within its seconds is a lot like any other from then on. ``seller``, the
    owner who asks, also sees its lots that still have time: only its own sales close them.
    """
    side = require_buy_sell_side(order_type, name="order_type")
    events = []
    for is_same, orders in ((0, opp_orders), (1, same_orders)):
        for o in orders or ():
            ts, qty, px = _order_ts_qty_price(o)
            if ts > 0 and qty > 0 and px > 0:
                events.append((ts, is_same, qty, px, o))
    events.sort(key=lambda ev: ev[:2])
    isolated_qty, own_lots = 0.0, []  # What the isolated owners still hold as theirs; the part ``seller`` holds.
    if isolated_owners:
        isolated = _isolated_lots(events, isolated_owners) if side == "SELL" else ()
        events = [ev for ev in events if _order_id_ctx.fill_owner(ev[4]) not in isolated_owners]
        for ts, qty, px, owner, fill in isolated:
            shared_ts = max(ts + isolated_owners[owner], ISOLATED_LOTS_SHARED_SINCE_TS)
            if shared_ts <= resolve_now_ts(now_ts):
                events.append((shared_ts, 0, qty, px, fill))
            elif owner == seller:
                own_lots.append([qty, px, owner, fill, qty, ts])
            else:
                isolated_qty += qty
        events.sort(key=lambda ev: ev[:2])
    lots: list = []  # [remaining qty, price, owner, fill, initial qty, fill time]
    for ts, is_same, qty, px, fill in events:
        owner = _order_id_ctx.fill_owner(fill)
        if not is_same:
            lots.append([qty, px, owner, fill, qty, ts])
            continue
        lots.sort(
            key=lambda lot: (
                profit_diff_pct(side, px, lot[1]) < margin_pct,
                lot[2] != owner,
                lot[1] if side == "SELL" else -lot[1],
            )
        )
        for lot in lots:
            take = min(qty, lot[0])
            lot[0] -= take
            qty -= take
            if closings is not None and take > 1e-12:
                closings.append((fill, [lot[4], *lot[1:4]], take))
            if qty <= 1e-12:
                break
        lots = [lot for lot in lots if lot[0] > lot[4] * LOT_DUST_RATIO + 1e-12]
    lots += own_lots
    excess = 0.0
    if held is not None:
        excess = sum(lot[0] for lot in lots) - held[0] - max(held[1] - isolated_qty, 0.0)
    for lot in sorted(lots, key=lambda lot: lot[5]):  # The oldest lots are the ones no longer in the wallet.
        if excess <= 1e-12:
            break
        drop = min(excess, lot[0])
        lot[0] -= drop
        excess -= drop
    lots = [lot for lot in lots if lot[0] > 1e-12]
    lots = [lot for lot in lots if lot[0] > lot[4] * LOT_DUST_RATIO] or lots  # The clip leaves dust as well.
    return [lot[:4] for lot in sorted(lots, key=lambda lot: lot[1], reverse=side == "BUY")]


def lot_book(
    provider, symbol: str, order_type: str,
    isolated_owners=ISOLATED_LOT_HOLD_SEC, closings: Optional[list] = None,
    seller: Optional[str] = None,
) -> list:
    """The lots of ``symbol`` still open for an order of ``order_type`` (``open_lots``) on the venue's fills of the
    profit window: the one book the profit gate, the exposure cap, the AI gateway and the lot audit judge by.

    A fill the durable intents name is the AI executor's also where the venue hides the client id. The book
    closes by the venue margin: a candidate's own threshold (``sell_margin_cfg``) judges the new order in
    ``lot_reference`` only, never which lots a past fill closed. A read error propagates.
    """
    side = require_buy_sell_side(order_type, name="order_type")
    venue = normalize_venue_name(provider, default="")
    window_s = get_window_cfg(venue, symbol, side, reference_mode="lots")
    ai_ids = load_ai_order_ids(venue, symbol)
    fills = [
        [
            {**row, "owner": _order_id_ctx.AI_OWNER} if _order_id_ctx.resolve_order_actor(row, ai_ids) == "AI" else row
            for row in provider.get_trade_orders(fill_side, symbol, window_s)
        ]
        for fill_side in (opposite_side(side), side)
    ]
    held = held_base_qty(provider, symbol) if side == "SELL" else None
    return open_lots(*fills, side, get_margin_cfg(venue), held, isolated_owners, closings, seller)


def unsold_lot_qty(provider, symbol: str, client_order_id: str) -> Optional[float]:
    """How much of what one BUY order bought is still an open lot (``lot_book``): what its bot may still sell as its
    own. None while the history does not show the fill of that order."""
    native_ids = _order_id_ctx.all_venue_native_client_order_ids(client_order_id)
    closings: list = []
    lots = lot_book(provider, symbol, "SELL", closings=closings)
    own = [
        qty for qty, lot in [(lot[0], lot) for lot in lots] + [(0.0, closed[1]) for closed in closings]
        if str(_order_id_ctx.extract_client_order_id(lot[3])).lower() in native_ids
    ]
    return sum(own) if own else None


def closable_qty(lots, price: float, margin_pct: float, seller: Optional[str], origins=None) -> float:
    """The quantity of ``lots`` a sale of ``seller`` may close at ``price``: the lots it bought itself and the lots in
    profit by ``margin_pct``. Nobody but its buyer sells a lot at a loss (owner's rule, 10 Dec 2026). Without another
    buyer's lot under the margin there is nothing to keep, so no limit: as for the gate, what no lot covers has no
    reference. ``origins`` (order id -> (owner, ...)) names the buyer where the venue hides the client order id."""
    own = [
        lot[0] for lot in lots
        if profit_diff_pct("SELL", price, lot[1]) >= margin_pct
        or (seller is not None and seller in (lot[2], (origins or {}).get(extract_order_id(lot[3]), (None, None))[0]))
    ]
    return sum(own) if len(own) < len(lots) else math.inf


def loss_exit_qty(provider, symbol: str, price: float, margin_pct: float, seller: Optional[str]) -> float:
    """``closable_qty`` of the open lots for a sale of ``seller`` that skips the profit gate. Where a venue hides the
    client order id of its fills, the Order Ledger names the buyer."""
    lots = lot_book(provider, symbol, "SELL", seller=seller)
    hidden = any(lot[2].startswith("alt:") for lot in lots)
    origins = OrderLedgerReader().load_recent_order_origins() if hidden else None
    return closable_qty(lots, price, margin_pct, seller, origins)


def resting_sell_cover(lots, sells, margin_pct: float, seller: Optional[str]) -> dict:
    """``{order id: quantity}``: how much of each resting SELL of ``seller`` (``(order id, price, quantity)``) the open
    ``lots`` still cover (``closable_qty``). The lowest price fills first, and what one order closes is gone for the
    next."""
    covered, taken = {}, 0.0
    for order_id, price, qty in sorted(sells, key=lambda sell: sell[1]):
        covered[order_id] = min(qty, max(closable_qty(lots, price, margin_pct, seller) - taken, 0.0))
        taken += covered[order_id]
    return covered


def lot_reference(lots, order_type: str, price: float, margin_pct: float, order_qty=None):
    """``(reference price, quantity cap)`` of an order at ``price`` against ``lots`` (``open_lots``).

    The order closes the most favourable lots first and answers to the last lot it reaches. When it asks for more
    than the lots it clears ``margin_pct`` against, those lots are all it may close: the cap is their quantity and
    the reference the last of them. With no quantity it answers to the most favourable lot, the sized order is
    judged again; with more than is open, to every lot (what is older than the window has no reference).
    ``(None, None)`` without lots.
    """
    if not lots:
        return None, None
    side = require_buy_sell_side(order_type, name="order_type")
    cleared = sum(1 for lot in lots if profit_diff_pct(side, price, lot[1]) >= margin_pct)  # a prefix of the sorted lots
    want = safe_pos_float(order_qty, default=None)
    if cleared == 0 or want is None:
        return lots[0][1], None
    covered = 0.0
    for lot in lots[:cleared]:
        covered += lot[0]
        if covered + 1e-12 >= want:
            return lot[1], None
    return lots[cleared - 1][1], (None if cleared == len(lots) else covered)


def _reference_fills(provider, symbol: str, side: str, window_s: float, module: Optional[str] = None):
    """Fills a profit reference is built from: the venue history without the fills of isolated owners
    (``ISOLATED_FILL_OWNERS``), which only such an owner counts in its own reference. A read error propagates."""
    fills = provider.get_orders(symbol, side, window_s)
    if not fills or resolve_caller_module(module) in _order_id_ctx.ISOLATED_FILL_OWNERS:
        return fills
    return [o for o in fills if not _order_id_ctx.is_isolated_owner_row(o)]


def _resolve_window_ref_from_orders(
    provider,
    symbol: str,
    side: str,
    window_s: float,
    recent: list,
    eff_mode: str = "strict",
    module: Optional[str] = None,
    order_qty=None,
):
    """Compute window reference price from `recent` opposite-side orders and optional same-side orders."""
    lot_modes = ("average", "last", "hybrid", "dynamic")  # Modes that read the quantities of the open lots.
    margin_pct = get_margin_cfg(normalize_venue_name(provider, default=""))  # The lot book closes by it.
    prices = [
        px
        for o in recent
        if (px := extract_order_price(o, default=0.0)) > 0.0
    ]
    if not prices:
        return None
    if len(recent) > 1 and all(
        isinstance(o, dict) and (extract_timestamp_ms(o, default=0) or 0) > 0
        for o in recent
    ):
        try:
            same_orders = _reference_fills(provider, symbol, side, window_s, module) or []
        except Exception:
            same_orders = []
        if same_orders or eff_mode in lot_modes:
            active_ref = active_cycle_window_ref(
                recent, same_orders, side, margin_pct=margin_pct, reference_mode=eff_mode, order_qty=order_qty
            )
            if active_ref is not None and active_ref > 0:
                return active_ref
    if eff_mode in lot_modes:
        return active_cycle_window_ref(
            recent, None, side, margin_pct=margin_pct, reference_mode=eff_mode, order_qty=order_qty
        )
    return select_extreme_reference(prices, side, strict=True)


def _nested_dynamic_window_ref(
    provider, symbol: str, side: str, window_s: float, module: Optional[str] = None, order_qty=None,
):
    """Dynamic-mode reference of ``window_s``: the strictest of its own active-cycle reference and of those
    of the shorter configured dynamic windows, for an order of ``order_qty`` when that is known
    (``_aggregate_reference_prices``).

    A window counts only the opposite fills that later same-side fills have not closed, so a wider window can
    keep one old, far lot as its only open one and be more permissive than a narrower window. Nesting keeps a
    more defensive regime from ever being looser than a less defensive one. None when no window holds a fill;
    a history read error propagates so the caller fails closed.
    """
    margins = _load_margins()
    opp = opposite_side(side)
    tiers = {_dynamic_window_sec_for_trend(side, trend, margins) for trend in ("bull", "flat", "bear")}
    refs = []
    for win_s in sorted({window_s} | {tier for tier in tiers if tier < window_s}):
        recent = _reference_fills(provider, symbol, opp, win_s, module)
        if recent is None:
            raise ProviderError(f"window_reference({symbol}): failed to read order history")
        ref = (
            _resolve_window_ref_from_orders(provider, symbol, side, win_s, recent, "dynamic", module, order_qty)
            if recent
            else None
        )
        if ref is not None:
            refs.append(ref)
    return select_extreme_reference(refs, side, strict=True) if refs else None


def window_reference(
    provider,
    symbol,
    order_type,
    window_s,
    *,
    reference_mode: Optional[str] = None,
    module: Optional[str] = None,
):
    """Return a time-windowed reference from opposite-side orders/fills symmetrically
    for BUY and SELL according to the resolved difficulty mode ('on'/'strict', 'average',
    'last', 'hybrid', 'dynamic', or 'off').
    Return None for an empty or disabled window. Read errors propagate so the caller fails closed."""
    window_s_f = safe_pos_float(window_s, default=None)
    if window_s_f is None:
        return None
    side = normalize_side(order_type)
    eff_mode = get_profit_guard_mode_cfg(
        provider, side, module=module, reference_mode=reference_mode
    )
    if eff_mode in ("off", "lots"):  # "lots" is judged in evaluate_math_profit_reference, with the order quantity
        return None
    if eff_mode == "dynamic":
        return _nested_dynamic_window_ref(provider, symbol, side, window_s_f, module)
    opp = opposite_side(side)
    recent = _reference_fills(provider, symbol, opp, window_s_f, module)
    if recent is None:
        raise ProviderError(f"window_reference({symbol}): failed to read order history")
    return _resolve_window_ref_from_orders(provider, symbol, side, window_s_f, recent, eff_mode, module)


def get_chop_weight_cfg(provider_name):
    """Return the venue's conservative chop fallback weight from order_guard.conf."""
    raw = _venue_cfg(provider_name, "_chop_weight")
    val = safe_pos_float(raw, default=None)
    if val is None:
        raise ValueError(f"Invalid chop_weight in order_guard.conf: {raw!r}")
    return val


def resolve_trade_weight(symbol, order_type, provider_name=None, *, default_weight=None, raise_on_error=False):
    """Resolve trade weight using survival Gaussian curve, proxy, or conservative fallback.

    1. Gaussian weight for symbol when long trend exists.
    2. Proxy Gaussian weight (e.g. BTCUSDC) when symbol has no trend.
    3. Conservative chop fallback (default 0.03 or venue-configured chop weight).
    """

    def _gauss(sym):
        try:
            weight_fn = resolve_patched_attr(
                "get_weight_for_cash_permission_at_quant_time",
                _ORIG_GET_WEIGHT_FOR_CASH_PERMISSION,
                local_val=get_weight_for_cash_permission_at_quant_time,
                defaults=(_ORIG_GET_WEIGHT_FOR_CASH_PERMISSION,),
                modules=("order_guard", "priceAnalysis", "intelligence.internal.state.survival"),
                require_callable=True,
            )
            val = weight_fn(sym, order_type)
            fval = safe_pos_float(val, default=None)
            if fval is not None and fval <= 1.0:
                return fval
            if val is not None:
                if raise_on_error and sym == symbol:
                    raise SubmissionRefused("invalid_weight_policy_weight")
                return None
            return None
        except Exception as e:
            if raise_on_error and sym == symbol:
                raise
            print(f"[WEIGHT] {sym}: cannot compute the gauss value ({e})")
            return None

    weight = _gauss(symbol)
    if weight is None:
        proxy = _venue_cfg(provider_name, "_weight_proxy")
        if proxy and proxy != symbol:
            try:
                pw = _gauss(proxy)
                if pw is not None:
                    weight = pw
                    print(f"[WEIGHT] {symbol}: no trend of its own -> proxy {proxy} (weight={weight})")
            except Exception as e:
                print(f"[WEIGHT] {symbol}: proxy {proxy} lookup failed ({e})")

    if weight is None:
        if default_weight is None:
            default_weight = get_chop_weight_cfg(provider_name)
        weight = default_weight
        print(f"[WEIGHT] {symbol}: no trend or proxy -> fallback weight={weight}")

    return safe_pos_float(weight, default=0.0) or 0.0


def _clean_required_qty_or_inf(required_qty) -> float:
    """Parse required_qty (>0), preserving +inf for auto-quantity while rejecting None/bool/NaN/<=0."""
    if isinstance(required_qty, (int, float)) and not isinstance(required_qty, bool) and math.isinf(required_qty):
        return math.inf if required_qty > 0 else 0.0
    if isinstance(required_qty, str) and required_qty.strip().lower() in ("inf", "+inf", "infinity", "+infinity"):
        return math.inf
    return safe_pos_float(required_qty, 0.0)


def compute_weight_capped_qty(
    weight, price, required_qty, available_qty, traded_24h_value, opp_traded_24h_value=0.0
):
    """Cap per-order quantity using Gaussian/chop weight and net 24h traded quote reference."""
    w = min(1.0, safe_pos_float(weight, 0.0))
    px = safe_pos_float(price, 0.0)
    req = _clean_required_qty_or_inf(required_qty)
    if req <= 0.0 or w <= 0.0 or px <= 0.0:
        return 0.0
    avail = safe_pos_float(available_qty, 0.0)
    same_traded = safe_pos_float(traded_24h_value, 0.0)
    opp_traded = safe_pos_float(opp_traded_24h_value, 0.0)
    traded = max(0.0, same_traded - opp_traded)

    total_ref = traded + avail * px
    max_trade_value = total_ref * w
    remaining_value = max(0.0, max_trade_value - traded)
    remaining_qty = remaining_value / px if px > 0 else 0.0
    return min(req, remaining_qty)


def weight_limit(provider, symbol, order_type, price, required_qty, *, available_qty):
    """Cap per-order quantity using the Gaussian curve, the platform-agnostic equivalent
    of bapi.apply_weight_limit. Allocate tradable value by trend position so the whole
    amount is not bought or sold at once. priceAnalysis supplies the Gaussian weight;
    provider.get_orders supplies 24-hour net traded value (same-side minus closed
    opposite-side fills in the window). The shared quantity decision must supply the
    side-aware balance, which this guard does not re-read. Return the smaller of
    requested and permitted quantity. Errors propagate so the caller fails closed."""
    side = require_buy_sell_side(order_type, name="order_type")
    provider_name = normalize_venue_name(provider, default="")
    weight = resolve_trade_weight(symbol, side, provider_name)
    recent = provider.get_orders(symbol, side, 86400)
    if recent is None:
        raise ProviderError(f"weight_limit({symbol}): order history unavailable")
    gross_traded_value = sum(
        qty * px
        for o in recent
        for _ts, qty, px in (_order_ts_qty_price(o),)
    )
    opp_side = opposite_side(side)
    opp_traded_value = 0.0
    try:
        opp_recent = provider.get_orders(symbol, opp_side, 86400)
    except Exception:
        opp_recent = None
    if isinstance(opp_recent, list) and opp_recent is not recent:
        opp_traded_value = sum(
            qty * px
            for o in opp_recent
            if (normalize_side(o.get("side")) if isinstance(o, dict) and o.get("side") is not None else opp_side) == opp_side
            for _ts, qty, px in (_order_ts_qty_price(o),)
        )
    traded_value = max(0.0, gross_traded_value - opp_traded_value)
    available = safe_pos_float(available_qty, 0.0)
    px_clean = safe_pos_float(price, 0.0)
    req_clean = _clean_required_qty_or_inf(required_qty)
    adjusted = compute_weight_capped_qty(
        weight, px_clean, req_clean, available, gross_traded_value, opp_traded_value
    )
    total_ref = traded_value + available * px_clean
    max_trade_value = total_ref * weight
    remaining_value = max(0.0, max_trade_value - traded_value)
    print(f"[WEIGHT] {side} {symbol}: weight={weight} traded24h={traded_value:.2f} "
          f"(gross={gross_traded_value:.2f}, opp={opp_traded_value:.2f}) "
          f"avail={available:.6f} max={max_trade_value:.2f} remaining={remaining_value:.2f} "
          f"requested={req_clean:.6f} -> {adjusted:.6f}")
    return adjusted


def symbol_cap_cfg(module) -> Optional[float]:
    """``symbol_cap_nav_pct`` for a BUY of ``module``; None when the module buys outside the per-symbol exposure
    cap (``symbol_cap_exempt_modules``)."""
    conf = _load_margins()
    if module in split_csv(conf["symbol_cap_exempt_modules"]):
        return None
    return require_nonneg_float(conf["symbol_cap_nav_pct"], "symbol_cap_nav_pct")


def symbol_cap_qty(lots, price: float, qty: float, nav_usd, cap_nav_pct: float) -> float:
    """Pure: the part of a BUY of ``qty`` at ``price`` the per-symbol exposure cap leaves.

    The cost of the open ``lots`` (``open_lots`` for a SELL: what the account still holds of the symbol and what
    it paid) plus the order stays within ``cap_nav_pct`` percent of ``nav_usd``. An unknown NAV raises: the
    caller fails closed."""
    cap_usd = require_nonneg_float(nav_usd, "nav_usd") * cap_nav_pct / 100.0
    return max(0.0, min(qty, (cap_usd - sum(lot[0] * lot[1] for lot in lots)) / price))


def symbol_cap_nav_needed(lots, cap_nav_pct: float, min_notional_usd: float = 0.0) -> float:
    """Pure: the NAV from which the open ``lots`` leave at least ``min_notional_usd`` of room under a
    per-symbol exposure cap of ``cap_nav_pct`` percent (``symbol_cap_qty``); ``cap_nav_pct`` is positive."""
    return (
        sum(lot[0] * lot[1] for lot in lots) + require_nonneg_float(min_notional_usd, "min_notional_usd")
    ) * 100.0 / require_pos_float(cap_nav_pct, "cap_nav_pct")


def compute_symbol_risk_budget(
    filled_buys, open_buys, price, nav_usd, budget_nav_pct, replaced_buys=()
) -> Optional[dict]:
    """Per-symbol 24h add budget shared by every buyer (bots, AI, operator) but the isolated owners, whose
    lot is their own cash cap (``ISOLATED_FILL_OWNERS``).

    ``budget = nav_usd * budget_nav_pct / 100``; ``used`` is the filled BUY notional of the window plus
    resting BUY orders. ``underwater`` is True when ``price`` is below the volume-weighted fill price of
    the window, i.e. a new BUY would add to a losing position. ``replaced_buys`` are resting BUY orders
    the candidate order replaces: they are not counted as used and their notional may always be re-used,
    so a swap that adds no resting exposure is never blocked. Returns None when the inputs are unusable.
    """
    nav = safe_pos_float(nav_usd, default=None)
    pct = safe_pos_float(budget_nav_pct, default=None)
    px = safe_pos_float(price, default=None)
    if nav is None or pct is None or px is None:
        return None

    def _qty_and_notional(orders, *, remaining: bool = False) -> Tuple[float, float]:
        qty_sum = usd_sum = 0.0
        for o in (orders or ()):
            if not isinstance(o, dict) or _order_id_ctx.is_isolated_owner_row(o):
                continue
            o_px = extract_order_price(o, default=0.0) or 0.0
            o_qty = (
                (extract_remaining_qty(o, default=0.0) or 0.0)
                if remaining
                else (extract_order_qty(o, default=0.0) or 0.0)
            )
            if o_qty > 0.0 and o_px > 0.0:
                qty_sum += o_qty
                usd_sum += o_qty * o_px
        return qty_sum, usd_sum

    qty, cost = _qty_and_notional(filled_buys)
    resting = _qty_and_notional(open_buys, remaining=True)[1]
    replaced = _qty_and_notional(replaced_buys, remaining=True)[1]
    budget = nav * pct / 100.0
    avg_cost = cost / qty if qty > 0.0 else None
    return {
        "budget_usd": round(budget, 2),
        "used_usd": round(cost + resting, 2),
        "left_usd": round(max(0.0, budget - cost - resting, replaced), 2),
        "replaced_usd": round(replaced, 2),
        "avg_cost": avg_cost,
        "underwater": bool(avg_cost is not None and px < avg_cost),
    }


DAILY_LIMIT_WINDOW_SEC = 86400.0


def daily_limit_guard(provider, symbol, order_type, max_daily_trades=None, *, bypass_guards=None):
    """Enforce GO1 symmetrically per symbol and side:
    maximum filled orders per 24 hours (86400s).

    Return (True, None) or (False, "daily_limit" | "history_unavailable").
    """
    if bypass_guards:
        bypassed = normalize_bypassed_guards(bypass_guards=bypass_guards)
        if GUARD_REGISTRY["GO1"].is_bypassed(bypassed):
            return True, None
    name = normalize_venue_name(provider, default="")
    order_type = normalize_side(order_type)
    if order_type not in ("BUY", "SELL"):
        return False, "invalid_side"
    resolved_max_trades = exact_nonneg_int(max_daily_trades, default=None)
    max_daily_trades = (
        resolved_max_trades
        if resolved_max_trades is not None
        else require_int(_venue_cfg(name, "_max_daily_trades"), name="max_daily_trades", min_value=0)
    )
    def _block_history_unavailable(detail: str) -> Tuple[bool, str]:
        print(f"[DAILY-LIMIT] {order_type} {symbol}: {detail} -> BLOCKED")
        return False, "history_unavailable"

    try:
        trades = provider.get_orders(symbol, order_type, DAILY_LIMIT_WINDOW_SEC)
    except ProviderError as exc:
        return _block_history_unavailable(f"history unavailable ({exc})")
    except Exception as exc:
        return _block_history_unavailable(f"history read failed ({exc})")
    if trades is None:
        return _block_history_unavailable("history unavailable")
    if len(trades) >= max_daily_trades:
        print(f"[DAILY-LIMIT] {order_type} {symbol}: {len(trades)} trades in 24h, "
              f"cap of {max_daily_trades}/24h -> BLOCKED")
        return False, "daily_limit"
    return True, None


def _record_context_suggested_scale(
    regime_context: Any,
    side: str,
    scale: float,
    reason: str,
    *,
    reason_attr: str = "intelligence_reason",
    only_if_smaller: bool = False,
) -> None:
    """Update `_suggested_scale_by_side` and (for BUY) `suggested_scale` on `regime_context`."""
    if regime_context is None:
        return
    is_dict = isinstance(regime_context, dict)
    try:
        scales_by_side = obj_attr(regime_context, "_suggested_scale_by_side")
        if not isinstance(scales_by_side, dict):
            scales_by_side = {}
        curr_side = clean_scale(scales_by_side.get(side), default=None, allow_percent=True)
        if not only_if_smaller or curr_side is None or scale < curr_side:
            scales_by_side[side] = scale
        if is_dict:
            regime_context["_suggested_scale_by_side"] = scales_by_side
        else:
            object.__setattr__(regime_context, "_suggested_scale_by_side", scales_by_side)
        if side == "BUY":
            curr = clean_scale(obj_attr(regime_context, "suggested_scale"), default=None, allow_percent=True)
            if not only_if_smaller or curr is None or scale < curr:
                if is_dict:
                    regime_context["suggested_scale"] = scale
                    regime_context[reason_attr] = reason
                else:
                    object.__setattr__(regime_context, "suggested_scale", scale)
                    object.__setattr__(regime_context, reason_attr, reason)
    except Exception:
        pass


def _update_context_intel_cache(
    regime_context: Any,
    cache_key: Any,
    price: Any,
    notional: Any,
    *,
    dur_sec: Optional[float] = None,
    decision: Any = None,
) -> None:
    if regime_context is None:
        return
    try:
        decisions_map = getattr(regime_context, "_intelligence_decisions_by_key", None)
        if not isinstance(decisions_map, dict):
            decisions_map = {}
        raw_prev = decisions_map.get(cache_key)
        entry = dict(raw_prev) if isinstance(raw_prev, dict) else {}
        entry["price"] = price
        if decision is not None:
            entry["decision"] = decision
            entry["notional"] = notional
            if dur_sec is not None:
                entry["trend_duration_seconds"] = dur_sec
            decisions_map[cache_key] = entry
            set_regime_context_attrs(
                regime_context,
                _intelligence_decisions_by_key=decisions_map,
                _intelligence_decision_key=cache_key,
                _intelligence_decision=decision,
                _intelligence_notional=notional,
                **(
                    {"_intelligence_trend_duration_seconds": dur_sec}
                    if dur_sec is not None
                    else {}
                ),
            )
        elif cache_key in decisions_map:
            if notional is not None:
                entry["notional"] = notional
            decisions_map[cache_key] = entry
        object.__setattr__(regime_context, "_intelligence_price", price)
        if decision is None and notional is not None:
            object.__setattr__(regime_context, "_intelligence_notional", notional)
    except Exception:
        pass


def _preflight_intelligence_guards_with_qlimit2(
    order_type: Any,
    bypass_guards: Any = None,
) -> tuple[Optional[tuple[bool, str, float]], str, dict[str, Any], set[str], bool, bool]:
    bypassed, parabolic_only_bypass, weibull_only_bypass = normalize_intel_bypass_with_qlimit2_subs(bypass_guards)
    early, side, m, bypassed = preflight_intelligence_guard_entry(
        order_type,
        load_margins_fn=_load_margins,
        pre_normalized_bypassed=bypassed,
        require_master_key=True,
        check_master_before_side=True,
    )
    return early, side, m, bypassed, parabolic_only_bypass, weibull_only_bypass


def check_intelligence_guards(
    provider,
    symbol: str,
    order_type: str,
    price: float,
    *,
    price_history=None,
    trend_duration_seconds: float = 0.0,
    regime_context=None,
    qty: Optional[float] = None,
    notional_eur: Optional[float] = None,
    now: Optional[float] = None,
    bypass_guards: Optional[set[str]] = None,
    profit_depth: Optional[float] = None,
) -> tuple[bool, str, float]:
    """Evaluate intelligence guards across all active pillars.

    Supports staged rollouts via order_guard.conf:
    - 'intelligence_guards_mode': 'off' | 'shadow' | 'enforce' (Pillar 1)
    - 'gemini_guard_mode': 'off' | 'shadow' | 'enforce' (Pillar 3, purchases >= 1000 EUR)
    - 'geopolitical_guard_mode': 'off' | 'shadow' | 'enforce' (Pillar 4, Black Swan Shield)
    - 'whale_guard_mode': 'off' | 'shadow' | 'enforce' (Pillar 2, Whale Flow & OI Divergence)
    - 'orderbook_wall_guard_mode': 'off' | 'shadow' | 'enforce' (Pillar 2, Orderbook Depth & Ask Walls)
    - 'funding_guard_mode': 'off' | 'shadow' | 'enforce' (Pillar 2, Derivatives Funding Crowding)

    Returns:
        (allowed: bool, reason: str, suggested_scale: float)
    """
    early, side, m, bypassed, parabolic_only_bypass, weibull_only_bypass = _preflight_intelligence_guards_with_qlimit2(
        order_type, bypass_guards
    )
    if early is not None:
        return early
    valid_context = _is_valid_regime_context(regime_context, symbol, provider, margins=m, now=now)

    px_clean = safe_pos_float(price, 0.0)
    computed_notional = resolve_order_notional(notional_eur, px_clean, qty, default=None)
    explicit_dur_sec = safe_pos_float(trend_duration_seconds, 0.0)

    # Check if expensive static analysis is already cached on regime_context for this (side, intel_bypass) key.
    # The static verdict (GI_WHALE/GI_OBOOK release) depends on the profit depth; the GLLM1 verdict does not, so
    # the LLM keeps the base key and is never re-asked when a SELL crosses the release multiple.
    is_profit_release = profit_release_active(side, profit_depth, m)
    base_cache_key = make_intel_cache_key(side, bypassed)
    cache_key = make_intel_cache_key(side, bypassed, profit_release=is_profit_release)
    # Legacy (side, frozenset(bypassed)) entries never carry PROFIT_RELEASE: never fall back to them when
    # profit_release is active, otherwise a cached shallow-profit SELL veto leaks into a deep-profit SELL.
    legacy_cache_key = None if is_profit_release else (side, frozenset(bypassed))
    decisions_map = getattr(regime_context, "_intelligence_decisions_by_key", None) if valid_context else None
    if isinstance(decisions_map, dict) and (
        cache_key in decisions_map or (legacy_cache_key is not None and legacy_cache_key in decisions_map)
    ):
        raw_entry = decisions_map.get(cache_key)
        if not isinstance(raw_entry, dict) and legacy_cache_key is not None:
            raw_entry = decisions_map.get(legacy_cache_key)
        cached_entry = raw_entry if isinstance(raw_entry, dict) else {}
        cached_res = cached_entry.get("decision")
        cached_price = cached_entry.get("price")
        cached_dur = safe_pos_float(cached_entry.get("trend_duration_seconds"), 0.0)
    elif valid_context and getattr(regime_context, "_intelligence_decision_key", cache_key) in (
        (cache_key,) if legacy_cache_key is None else (cache_key, legacy_cache_key)
    ):
        cached_res = getattr(regime_context, "_intelligence_decision", None)
        cached_price = getattr(regime_context, "_intelligence_price", None)
        cached_dur = safe_pos_float(getattr(regime_context, "_intelligence_trend_duration_seconds", 0.0), 0.0)
    else:
        cached_res = cached_price = None
        cached_dur = 0.0

    if not (isinstance(cached_res, (tuple, list)) and len(cached_res) == 3):
        cached_res = None

    if (
        cached_res is not None
        and (
            (
                not cached_res[0]
                and side in ("BUY", "SELL")
                and ("parabolic_surge" in str(cached_res[1]) or "parabolic_dump" in str(cached_res[1]))
                and (price != cached_price or now is not None)
            )
            or (
                ("weibull_exhaustion" in str(cached_res[1]) or "trend_exhausted" in str(cached_res[1]))
                and explicit_dur_sec != cached_dur
            )
        )
    ):
        cached_res = None

    was_cached = cached_res is not None
    if cached_res is None:
        raw_bypass = (bypassed | {"gllm1"}) if valid_context else bypassed
        cached_res = _evaluate_intelligence_guards_raw(
            provider,
            symbol,
            side,
            price,
            price_history=price_history,
            trend_duration_seconds=explicit_dur_sec,
            regime_context=regime_context if valid_context else None,
            qty=qty,
            notional_eur=computed_notional,
            now=now,
            bypass_guards=raw_bypass,
            profit_depth=profit_depth,
        )
        if valid_context:
            _update_context_intel_cache(
                regime_context, cache_key, price, computed_notional, dur_sec=explicit_dur_sec, decision=cached_res
            )

    static_allowed, static_reason, static_scale = cached_res
    if not static_allowed:
        # Rejected by baseline or macro guard (e.g. Black Swan, Whale divergence, Ask Wall)
        return False, static_reason, 0.0

    if not valid_context:
        return cached_res

    effective_scale = static_scale
    active_reason = static_reason

    # 1. Dynamic G_QLIMIT2 re-evaluation (ParabolicSurgeGuard + WeibullExhaustionGuard) when cached inputs changed
    qlimit2_inputs_changed = (
        price != cached_price
        or explicit_dur_sec != cached_dur
        or price_history is not None
        or now is not None
    )
    if was_cached and qlimit2_inputs_changed:
        q_ok, active_reason, effective_scale = _evaluate_and_merge_qlimit2_guard(
            effective_scale, active_reason, symbol=symbol, side=side, price=px_clean,
            price_history=price_history, trend_duration_seconds=explicit_dur_sec,
            regime_context=regime_context, margins=m, now=now, bypassed=bypassed,
            parabolic_only_bypass=parabolic_only_bypass, weibull_only_bypass=weibull_only_bypass,
        )
        if not q_ok:
            return False, active_reason, 0.0

    # 2. Dynamic LLM Pre-Trade Guard (GLLM1) if notional crossed the threshold
    dur_sec = resolve_effective_trend_duration(symbol, explicit_dur_sec, regime_context)

    hs_ok, active_reason, effective_scale = _llm_order_guard.evaluate_and_merge_high_stake_guard(
        effective_scale,
        active_reason,
        symbol=symbol,
        side=side,
        price=price,
        qty=qty,
        computed_notional=computed_notional,
        regime_context=regime_context,
        valid_context=valid_context,
        cache_key=base_cache_key,
        margins=m,
        bypassed=bypassed,
        now=now,
        dur_sec=dur_sec,
        notify_on_eval=True,
    )
    if not hs_ok:
        return False, active_reason, 0.0

    final_res = (True, active_reason if effective_scale < 1.0 else "ok", effective_scale)
    if valid_context:
        _update_context_intel_cache(regime_context, cache_key, price, computed_notional)
        _record_context_suggested_scale(regime_context, side, effective_scale, active_reason)
    return final_res


def _evaluate_and_merge_qlimit2_guard(
    effective_scale: float, active_reason: str, *, symbol: str, side: str, price: float,
    price_history=None, trend_duration_seconds: float = 0.0, regime_context=None,
    margins=None, now: Optional[float] = None, bypassed: set[str],
    parabolic_only_bypass: bool, weibull_only_bypass: bool,
) -> tuple[bool, str, float]:
    if GUARD_REGISTRY["G_QLIMIT2"].is_bypassed(bypassed) and not parabolic_only_bypass and not weibull_only_bypass:
        return True, active_reason, effective_scale
    ok, reason, scale = _qlimit_order_guard.check_qlimit2_order_guards(
        symbol=symbol, side=side, price=price, price_history=price_history,
        trend_duration_seconds=trend_duration_seconds, regime_context=regime_context,
        margins=margins, now=now, bypass_guards=bypassed,
    )
    if not ok:
        return False, reason, 0.0
    eff_s, act_r = merge_guard_scale(effective_scale, active_reason, scale, reason)
    return True, act_r, eff_s


def _evaluate_intelligence_guards_raw(
    provider,
    symbol: str,
    order_type: str,
    price: float,
    *,
    price_history=None,
    trend_duration_seconds: float = 0.0,
    regime_context=None,
    qty: Optional[float] = None,
    notional_eur: Optional[float] = None,
    now: Optional[float] = None,
    bypass_guards: Optional[set[str]] = None,
    profit_depth: Optional[float] = None,
) -> tuple[bool, str, float]:
    if (early := (pre := _preflight_intelligence_guards_with_qlimit2(order_type, bypass_guards))[0]) is not None:
        return early
    _, side, m, bypassed, parabolic_only_bypass, weibull_only_bypass = pre

    sym_u = clean_upper_scalar(symbol) or ""
    if any(fake in sym_u for fake in ("ZZZFAKE", "FAKEUSD", "TESTPAIR", "TSTX", "FAKE_VENUE")):
        return True, "test_symbol_exempt", 1.0

    computed_notional = resolve_order_notional(notional_eur, price, qty, default=None)
    effective_scale, active_reason = 1.0, "ok"

    # 1. Internal Quantitative Mathematical Guards (G_QLIMIT2: Parabolic Surge, Weibull Exhaustion)
    int_ok, active_reason, effective_scale = _evaluate_and_merge_qlimit2_guard(
        effective_scale, active_reason, symbol=symbol, side=side, price=price,
        price_history=price_history, trend_duration_seconds=trend_duration_seconds,
        regime_context=regime_context, margins=m, now=now, bypassed=bypassed,
        parabolic_only_bypass=parabolic_only_bypass, weibull_only_bypass=weibull_only_bypass,
    )
    if not int_ok:
        return False, active_reason, 0.0

    # 2. External Microstructure & Derivatives Guards (GI_OBOOK, GI_WHALE, GI_FUNDING)
    if not is_category_bypassed("intelligence", bypassed):
        ext_ok, ext_reason, ext_scale = _ext_order_guard.check_external_order_guards(
            symbol=symbol,
            side=side,
            price=price,
            venue=normalize_venue_name(provider, default=""),
            margins=m,
            now=now,
            bypass_guards=bypassed,
            profit_depth=profit_depth,
        )
        if not ext_ok:
            return False, ext_reason, 0.0
        effective_scale, active_reason = merge_guard_scale(effective_scale, active_reason, ext_scale, ext_reason)

    # 3. LLM Guards (GLLM1 High-Stake + GLLM2 Sentiment + GLLM3 Geopolitical)
    if not is_category_bypassed("llm", bypassed):
        intel_ok, intel_reason, intel_scale = _llm_order_guard.check_llm_order_guards(
            provider=provider,
            symbol=symbol,
            order_type=side,
            price=price,
            qty=qty,
            notional_eur=computed_notional,
            regime_context=regime_context,
            margins=m,
            now=now,
            bypass_guards=bypassed,
        )
        if not intel_ok:
            return False, intel_reason, 0.0
        effective_scale, active_reason = merge_guard_scale(effective_scale, active_reason, intel_scale, intel_reason)

    return True, active_reason if effective_scale < 1.0 else "ok", effective_scale


@dataclass(frozen=True)
class ProfitRefVerdict:
    """Explicit Stage-1 deterministic profit-reference verdict (eliminates thread-local profit context)."""

    allowed: bool
    diff_pct: Optional[float] = None
    threshold_pct: Optional[float] = None
    reason: Optional[str] = None
    qty_cap: Optional[float] = None  # "lots" mode: the quantity in profit, when the order asked for more

    @property
    def profit_depth(self) -> Optional[float]:
        """Return ``diff_pct / threshold_pct`` when both are valid and threshold > 0, else ``None``."""
        thr = safe_pos_float(self.threshold_pct, default=None)
        diff = safe_float(self.diff_pct, default=None)
        if thr is None or diff is None:
            return None
        return diff / thr


@dataclass(frozen=True)
class ProfitGuardVerdict:
    """Explicit combined Stage-1 + Stage-2 profit-guard verdict carrying ``suggested_scale`` without side channels."""

    allowed: bool
    reason: Optional[str] = None
    suggested_scale: float = 1.0
    profit_depth: Optional[float] = None
    intel_reason: str = "ok"
    qty_cap: Optional[float] = None  # ``ProfitRefVerdict.qty_cap``
    pass_price: Optional[float] = None  # ``profit_gate_pass_price`` when Stage 1 refused


def evaluate_math_profit_reference(
    provider,
    symbol: str,
    order_type: str,
    price: float,
    profit_percentage: float,
    window_ref=None,
    *,
    regime_context=None,
    reference_mode: Optional[str] = None,
    module: Optional[str] = None,
    qty: Optional[float] = None,
) -> ProfitRefVerdict:
    """Evaluate deterministic price reference and margin thresholds, returning a structured ``ProfitRefVerdict``.

    Pure mathematical calculation (0 tokens, deterministic, no AI or macro push alerts). ``qty`` is the order
    quantity when the caller knows it: the dynamic mode pairs it with the open lots it would close.
    ``diff_pct``/``threshold_pct`` are populated only when a concrete historical reference cleared,
    so bypassed/off/no-reference paths stay fail-closed (``profit_depth=None``) for profit release.
    """
    side = normalize_side(order_type)
    opp_side = opposite_side(order_type)
    provider_name = normalize_venue_name(provider, default="")
    mode = get_profit_guard_mode_cfg(
        provider_name, side, module=module, reference_mode=reference_mode
    )

    if mode == "off":
        print(f"[GUARD] {side} {symbol}: the historical {opp_side.lower()} reference is off "
              f"for this venue/module (order_guard.conf); price {price} is not compared with past {opp_side.lower()}s")
        return ProfitRefVerdict(True)

    px_val = safe_pos_float(price, default=None)
    prof_pct = safe_float(profit_percentage, default=None)
    if px_val is None or prof_pct is None:
        return ProfitRefVerdict(False, reason="invalid_order")

    if mode == "dynamic":
        trend = (
            getattr(regime_context, "resolved_trend", None)
            if _is_valid_regime_context(regime_context, symbol, provider_name)
            else None
        )
        if trend is None:
            trend = _symbol_trend(symbol, provider=provider)
        ai_trend, ai_mode = ai_bias_buy_trend() if side == "BUY" else (None, "off")
        if ai_trend is not None:
            window_margins = _load_margins()
            ai_window_s = _dynamic_window_sec_for_trend(side, ai_trend, window_margins)
            price_window_s = _dynamic_window_sec_for_trend(side, trend, window_margins)
            if ai_window_s != price_window_s:
                print(
                    f"[PROFIT_WINDOW_AI_{ai_mode.upper()}] {side} {symbol}: SentimentAdvisor reads '{ai_trend}' "
                    f"(price trend '{trend}') -> {ai_window_s / 3600.0:.1f}h reference window "
                    f"instead of {price_window_s / 3600.0:.1f}h"
                )
            if ai_mode == "enforce":
                trend = ai_trend
        dyn_window_s = get_dynamic_window_sec_cfg(
            symbol,
            provider=provider,
            order_type=side,
            resolved_trend=trend,
            regime_context=regime_context,
        )
        dyn_hours = dyn_window_s / 3600.0
        pos_window_ref = safe_pos_float(window_ref, default=None)

        def _fetch_dyn_window_ref() -> tuple[bool, Optional[float]]:
            try:
                return True, _nested_dynamic_window_ref(provider, symbol, side, dyn_window_s, module, qty)
            except (ProviderError, Exception) as exc:
                print(f"[GUARD] {side} {symbol}: dynamic window history unavailable ({exc}) -> BLOCKED")
                return False, None

        if hasattr(provider, "get_orders"):
            ok_hist, resolved_dyn_ref = _fetch_dyn_window_ref()
            if not ok_hist:
                return ProfitRefVerdict(False, reason="history_unavailable")
            if resolved_dyn_ref is None:
                if pos_window_ref is not None and profit_diff_pct(side, px_val, pos_window_ref) < prof_pct:
                    print(f"[GUARD] {side} {symbol}: dynamic window ({dyn_hours:.1f}h, trend='{trend}') has no fills; "
                          f"anchor {pos_window_ref} from older period bypassed")
                else:
                    print(f"[GUARD] {side} {symbol}: dynamic mode ({dyn_hours:.1f}h window, trend='{trend}') "
                          f"has no recent {opp_side.lower()} reference; price {px_val} permitted")
                return ProfitRefVerdict(True)
            # Dynamic mode with history access uses the nested dynamic-window reference exclusively,
            # preserving strict monotonicity across prices and never leaking expired out-of-window anchors.
            pos_window_ref = resolved_dyn_ref
        elif pos_window_ref is not None and profit_diff_pct(side, px_val, pos_window_ref) < prof_pct:
            if _is_favorable_trend(side, trend):
                print(f"[GUARD] {side} {symbol}: dynamic mode bypassed historical {opp_side.lower()} reference "
                      f"during confirmed {trend.upper()} trend; price {px_val} permitted")
                return ProfitRefVerdict(True)

        if pos_window_ref is None:
            print(f"[GUARD] {side} {symbol}: dynamic mode ({dyn_hours:.1f}h window, trend='{trend}') "
                  f"has no recent {opp_side.lower()} reference; price {px_val} permitted")
            return ProfitRefVerdict(True)
        diff = profit_diff_pct(side, px_val, pos_window_ref)
        if diff < prof_pct:
            print(
                f"[GUARD] {side} {symbol}: dynamic mode ({dyn_hours:.1f}h window, trend='{trend}') "
                f"found recent {opp_side.lower()} ref {pos_window_ref}, price {px_val}, diff {diff:.2f}%, threshold {prof_pct}%\n"
                f"Percentage difference ({diff:.2f}%) below threshold {prof_pct}%. The {side} {symbol} order is BLOCKED."
            )
            return ProfitRefVerdict(False, diff_pct=diff, threshold_pct=prof_pct, reason="profit_guard")
        print(f"[GUARD] {side} {symbol}: dynamic mode ({dyn_hours:.1f}h window, trend='{trend}') "
              f"recent {opp_side.lower()} ref {pos_window_ref}, price {px_val}, diff {diff:.2f}% >= {prof_pct}%. Permitted.")
        return ProfitRefVerdict(True, diff_pct=diff, threshold_pct=prof_pct)

    if mode == "lots" and hasattr(provider, "get_orders"):
        isolated = ISOLATED_LOT_HOLD_SEC
        try:
            # Only an isolated owner counts its own fills (as ``_reference_fills`` has it for the other modes).
            lots = lot_book(provider, symbol, side, () if resolve_caller_module(module) in isolated else isolated)
        except Exception as exc:
            print(f"[GUARD] {side} {symbol} (mode=lots): order history unavailable ({exc}) -> BLOCKED")
            return ProfitRefVerdict(False, reason="history_unavailable")
        ref, qty_cap = lot_reference(lots, side, px_val, prof_pct, qty)
        if ref is None:
            print(f"[GUARD] {side} {symbol} (mode=lots): no open {opp_side.lower()} lot in the window; price {px_val} permitted")
            return ProfitRefVerdict(True)
        diff = profit_diff_pct(side, px_val, ref)
        open_qty = sum(lot[0] for lot in lots)
        print(f"[GUARD] {side} {symbol} (mode=lots): ref {ref} ({len(lots)} open lots, qty {open_qty:.8g}), "
              f"price {px_val}, diff {diff:.2f}%, threshold {prof_pct}%"
              + (f", in profit only qty {qty_cap:.8g}" if qty_cap is not None else ""))
        if diff < prof_pct:
            print(f"Percentage difference ({diff:.2f}%) below threshold {prof_pct}%. The {side} {symbol} order is BLOCKED.")
            return ProfitRefVerdict(False, diff_pct=diff, threshold_pct=prof_pct, reason="profit_guard")
        return ProfitRefVerdict(True, diff_pct=diff, threshold_pct=prof_pct, qty_cap=qty_cap)

    if (
        (reference_mode is not None or module is not None or mode in ("average", "last", "hybrid"))
        and window_ref is None
        and hasattr(provider, "get_orders")
    ):
        try:
            window_ref = window_reference(
                provider, symbol, side, safe_nonneg_float(_venue_cfg(provider_name, "_safeback_sec"), 120.0),
                reference_mode=mode, module=module,
            )
        except ProviderError as exc:
            print(f"[GUARD] {side} {symbol} (mode={mode}): window history unavailable ({exc}) -> BLOCKED")
            return ProfitRefVerdict(False, reason="history_unavailable")
        except Exception:
            pass

    raw_ref = (
        window_ref
        if window_ref is not None
        else (provider.last_opposite_fill(symbol, side) if hasattr(provider, "last_opposite_fill") else None)
    )

    ref = safe_pos_float(raw_ref, default=None)
    if ref is None:
        return ProfitRefVerdict(True)
    diff = profit_diff_pct(side, px_val, ref)
    src = "the window" if window_ref is not None else "the provider"
    print(f"[GUARD] {side} {symbol} (mode={mode}): ref {ref} ({src}), price {px_val}, "
          f"diff {diff:.2f}%, threshold {prof_pct}%")
    if diff < prof_pct:
        print(f"Percentage difference ({diff:.2f}%) below threshold {prof_pct}%. The {side} {symbol} order is BLOCKED.")
        return ProfitRefVerdict(False, diff_pct=diff, threshold_pct=prof_pct, reason="profit_guard")
    return ProfitRefVerdict(True, diff_pct=diff, threshold_pct=prof_pct)


def check_math_profit_reference(
    provider,
    symbol: str,
    order_type: str,
    price: float,
    profit_percentage: float,
    window_ref=None,
    *,
    regime_context=None,
    reference_mode: Optional[str] = None,
    module: Optional[str] = None,
    qty: Optional[float] = None,
) -> bool:
    """Boolean compatibility wrapper around ``evaluate_math_profit_reference``."""
    return evaluate_math_profit_reference(
        provider,
        symbol,
        order_type,
        price,
        profit_percentage,
        window_ref=window_ref,
        regime_context=regime_context,
        reference_mode=reference_mode,
        module=module,
        qty=qty,
    ).allowed


_ORIG_CHECK_MATH_PROFIT_REFERENCE = check_math_profit_reference


def profit_reference_price(order_type: str, price: float, verdict: ProfitRefVerdict) -> Optional[float]:
    """Pure: the reference the profit gate judged ``price`` against, or None when the verdict compared none.

    ``verdict.diff_pct`` is the signed favourable distance of ``price`` to the reference, in percent of the
    reference, so the reference follows from the verdict alone.
    """
    side = normalize_side(order_type)
    px = safe_pos_float(price, default=None)
    diff = safe_float(verdict.diff_pct, default=None)
    if side not in ("BUY", "SELL") or px is None or diff is None:
        return None
    to_ref = 1.0 - (1.0 if side == "BUY" else -1.0) * diff / 100.0
    return px / to_ref if to_ref > 0.0 else None


def profit_gate_pass_price(order_type: str, price: float, verdict: ProfitRefVerdict) -> Optional[float]:
    """Pure: the price at which an order the profit reference refused would have passed it, or None: the
    reference of ``profit_reference_price`` and ``threshold_pct`` beyond it."""
    ref = profit_reference_price(order_type, price, verdict)
    thr = safe_pos_float(verdict.threshold_pct, default=None)
    if verdict.allowed or ref is None or thr is None:
        return None
    side = normalize_side(order_type)
    pass_px = ref * (1.0 - (1.0 if side == "BUY" else -1.0) * thr / 100.0)
    px = safe_pos_float(price, default=None)
    diff = safe_float(verdict.diff_pct, default=None)
    if px is not None and diff is not None and diff < thr and not profit_gate_holds(side, px, pass_px):
        # Round-trip float loss in ref = px / to_ref can land pass_px on px (1 ULP); step strictly past px.
        pass_px = math.nextafter(px, -math.inf if side == "BUY" else math.inf)
    return pass_px


def profit_gate_holds(order_type: str, price: float, pass_px: float) -> bool:
    """Pure: whether ``price`` is still on the refused side of ``pass_px``, the line of ``profit_gate_pass_price``:
    over it for a BUY, under it for a SELL."""
    return price > pass_px if require_buy_sell_side(order_type, name="order_type") == "BUY" else price < pass_px


def resolve_math_profit_reference_verdict(
    provider,
    symbol: str,
    order_type: str,
    price: float,
    profit_percentage: float,
    window_ref=None,
    *,
    regime_context=None,
    reference_mode: Optional[str] = None,
    module: Optional[str] = None,
    qty: Optional[float] = None,
) -> ProfitRefVerdict:
    """Return a structured ``ProfitRefVerdict`` while honoring ``check_math_profit_reference`` monkeypatches."""
    cm_kwargs: dict[str, Any] = {"window_ref": window_ref, "regime_context": regime_context}
    if reference_mode is not None:
        cm_kwargs["reference_mode"] = reference_mode
    if module is not None:
        cm_kwargs["module"] = module
    if qty is not None:
        cm_kwargs["qty"] = qty
    if check_math_profit_reference is _ORIG_CHECK_MATH_PROFIT_REFERENCE:
        return evaluate_math_profit_reference(
            provider, symbol, order_type, price, profit_percentage, **cm_kwargs
        )
    allowed = bool(
        check_math_profit_reference(
            provider, symbol, order_type, price, profit_percentage, **cm_kwargs
        )
    )
    return ProfitRefVerdict(allowed, reason=None if allowed else "profit_guard")


def unpack_daily_limit_result(
    limit_result: Any, default_reason: str = "daily_limit"
) -> Tuple[bool, Optional[str]]:
    """Unpack a boolean or ``(allowed, reason)`` tuple from ``daily_limit_guard``."""
    if isinstance(limit_result, (tuple, list)):
        if not limit_result:
            return False, default_reason
        allowed = bool(_parse_bool_flag(limit_result[0], default=False))
        raw_reason: Any = None
        if len(limit_result) >= 2:
            if isinstance(limit_result[1], str) or len(limit_result) < 4:
                raw_reason = limit_result[1]
            else:
                raw_reason = limit_result[3]
        reason_str = clean_scalar_str(raw_reason) or ""
        return (True, reason_str or None) if allowed else (False, reason_str or default_reason)
    allowed = bool(_parse_bool_flag(limit_result, default=False))
    return (True, None) if allowed else (False, default_reason)


def evaluate_profit_guard(
    provider,
    symbol,
    order_type,
    price,
    profit_percentage,
    window_ref=None,
    *,
    regime_context=None,
    qty: Optional[float] = None,
    notional_eur: Optional[float] = None,
    evaluate_intelligence: bool = True,
    bypass_guards: Optional[set[str]] = None,
    reference_mode: Optional[str] = None,
    module: Optional[str] = None,
) -> ProfitGuardVerdict:
    """Evaluate Stage-1 (G_PROF) and Stage-2 (intelligence guards), returning an explicit ``ProfitGuardVerdict``.

    Carries ``profit_depth`` from Stage 1 into Stage 2 and returns ``suggested_scale`` explicitly so callers
    (including ``Instrument.place()`` without a ``regime_context``) never lose partial-exit scaling to a side channel.
    """
    bypassed = normalize_intel_bypass_with_qlimit2_subs(bypass_guards)[0]
    if is_master_bypass(bypassed):
        return ProfitGuardVerdict(True)

    # Stage 1: Deterministic Mathematical Reference Check (G_PROF)
    profit_depth: Optional[float] = None
    qty_cap: Optional[float] = None
    if not GUARD_REGISTRY["G_PROF"].is_bypassed(bypassed):
        ref_verdict = resolve_math_profit_reference_verdict(
            provider,
            symbol,
            order_type,
            price,
            profit_percentage,
            window_ref=window_ref,
            regime_context=regime_context,
            reference_mode=reference_mode,
            module=module,
            qty=qty,
        )
        if not ref_verdict.allowed:
            return ProfitGuardVerdict(
                False,
                reason="profit_guard",
                profit_depth=ref_verdict.profit_depth,
                pass_price=profit_gate_pass_price(order_type, price, ref_verdict),
            )
        profit_depth = ref_verdict.profit_depth
        qty_cap = ref_verdict.qty_cap

    has_valid_qty = safe_pos_float(qty, 0.0) > 0.0
    has_valid_notional = safe_pos_float(notional_eur, 0.0) > 0.0
    if not _parse_bool_flag(evaluate_intelligence, True) or (not has_valid_qty and not has_valid_notional):
        return ProfitGuardVerdict(True, profit_depth=profit_depth, qty_cap=qty_cap)

    # Stage 2: Intelligence, Macro & Sentiment Guards
    intel_ok, intel_reason, suggested_scale = check_intelligence_guards(
        provider, symbol, order_type, price, regime_context=regime_context, qty=qty, notional_eur=notional_eur,
        bypass_guards=bypassed, profit_depth=profit_depth,
    )
    if not intel_ok:
        print(f"[GUARD] {order_type} {symbol}: blocked by intelligence guard ({intel_reason})")
        verdict_reason = (
            "defer_wait"
            if isinstance(intel_reason, str) and intel_reason.upper().startswith("DEFER_WAIT:")
            else "intelligence_guard"
        )
        return ProfitGuardVerdict(
            False, reason=verdict_reason, suggested_scale=0.0, profit_depth=profit_depth, intel_reason=intel_reason
        )

    s_scale = clean_scale(suggested_scale, default=1.0)
    if regime_context is not None and s_scale < 1.0:
        _record_context_suggested_scale(
            regime_context,
            normalize_side(order_type),
            s_scale,
            intel_reason,
            reason_attr="intelligence_scale_reason",
            only_if_smaller=True,
        )

    return ProfitGuardVerdict(
        True, suggested_scale=s_scale, profit_depth=profit_depth, intel_reason=intel_reason, qty_cap=qty_cap
    )


def profit_guard(
    provider,
    symbol,
    order_type,
    price,
    profit_percentage,
    window_ref=None,
    *,
    regime_context=None,
    qty: Optional[float] = None,
    notional_eur: Optional[float] = None,
    evaluate_intelligence: bool = True,
    bypass_guards: Optional[set[str]] = None,
    reference_mode: Optional[str] = None,
    module: Optional[str] = None,
):
    """Boolean form of ``evaluate_profit_guard``."""
    return evaluate_profit_guard(
        provider,
        symbol,
        order_type,
        price,
        profit_percentage,
        window_ref=window_ref,
        regime_context=regime_context,
        qty=qty,
        notional_eur=notional_eur,
        evaluate_intelligence=evaluate_intelligence,
        bypass_guards=bypass_guards,
        reference_mode=reference_mode,
        module=module,
    ).allowed


from intelligence.internal.guards.guard_decision import (
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
)


class MathProfitReferenceGuardEvaluator(OrderGuardEvaluatorBase):
    """Concrete evaluator (Level 3) for Stage-1 deterministic mathematical profit reference (`G_PROF`)."""

    cls_name = "MathProfitReferenceGuardEvaluator"
    GUARD_ID = "math_profit_reference"

    def evaluate(self, *args: Any, **kwargs: Any) -> bool:
        return check_math_profit_reference(*args, **kwargs)


class IntelligenceMacroSentimentGuardEvaluator(OrderGuardEvaluatorBase):
    """Concrete evaluator (Level 3) for Stage-2 Intelligence, Macro & Sentiment guards."""

    cls_name = "IntelligenceMacroSentimentGuardEvaluator"
    GUARD_ID = "intelligence_guards"

    def evaluate(self, *args: Any, **kwargs: Any) -> Tuple[bool, str, float]:
        return check_intelligence_guards(*args, **kwargs)


class CompositeProfitGuardEvaluator(OrderGuardEvaluatorBase):
    """Concrete composite evaluator (Level 3) orchestrating Stage-1 math reference and Stage-2 intelligence guards."""

    cls_name = "CompositeProfitGuardEvaluator"
    GUARD_ID = "profit_guard"

    def evaluate(self, *args: Any, **kwargs: Any) -> bool:
        return profit_guard(*args, **kwargs)


for _og_cls in (
    MathProfitReferenceGuardEvaluator,
    IntelligenceMacroSentimentGuardEvaluator,
    CompositeProfitGuardEvaluator,
):
    OrderGuardEvaluatorFactory.register(_og_cls.GUARD_ID, _og_cls)

from providers.base import MarketDataProvider as _MarketDataProvider  # noqa: E402

_MarketDataProvider.bind_order_guard_hooks(
    weight_limit_fn=lambda *a, **kw: weight_limit(*a, **kw),
    window_cfg_fn=lambda *a, **kw: get_window_cfg(*a, **kw),
    window_reference_fn=lambda *a, **kw: window_reference(*a, **kw),
    resolve_trade_weight_fn=lambda *a, **kw: resolve_trade_weight(*a, **kw),
    compute_weight_capped_qty_fn=lambda *a, **kw: compute_weight_capped_qty(*a, **kw),
)

