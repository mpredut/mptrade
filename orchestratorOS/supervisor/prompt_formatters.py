"""Pure formatting helpers for Autonomous AI Reconciler Gemini prompts.

Separates prompt presentation (Sections 1, 2, 3A, 3B, 3C) and symbol price
resolution from telemetry harvesting and order execution in
`autonomous_ai_reconciler.py`.
Section-level and line-level formatters live in `orchestratorOS.supervisor.prompt_sections`.
"""

from datetime import datetime
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from botcore import (
    first_epoch_sec,
    is_us_rth_open,
    load_key_value_conf,
    normalize_epoch_sec,
    parse_symbol_list,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    topic_spec,
)
from cachepaths import is_kraken_tokenized_asset
from instrument_registry import discover_tradable_specs
from intelligence.macro_sentiment_ssot import (
    CRYPTO_ONLY_MACRO_SENSOR_KEYS,
    format_age_sec_compact,
    format_telemetry_domain_age_tag,
    resolve_telemetry_domain_stale_thresholds_sec,
)
from intelligence.sentiment.evaluators.prompt_view_evaluator import resolve_scope_presentation
from orchestratorOS.lib.technical_repair_ssot import (
    ALL_DIAGNOSED_CATEGORIES,
    ALL_REPAIR_ACTIONS,
    AUDITED_CONFIG_FILES,
    DIAGNOSED_SEVERITIES,
)
from orchestratorOS.supervisor.crypto_executor_delta_gate import (
    _extract_open_order_filled_qty,
    _extract_open_order_orig_qty,
)
from orchestratorOS.supervisor.prompt_sections import (
    _extract_active_portfolio_symbols,
    _fmt_plain_float,
    _format_macro_and_news_section,
    _format_market_prices_section,
    _format_microstructure_section,
    _format_operator_regime_note_line,
    _format_portfolio_section,
    _format_sre_and_fleet_section,
    _format_unified_markets_and_bellwethers_sections,
)
from providers.ai_circuit_breaker import (
    DEFAULT_ADVISORY_MODE,
    DEFAULT_FLIP_COOLDOWN_MIN,
    DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE,
    DEFAULT_MARKET_MIN_CONFIDENCE,
    DEFAULT_MAX_HOURLY_REPLACES_PER_SYMBOL,
    DEFAULT_MIN_TARGET_RR,
    DEFAULT_REPLACE_MIN_PRICE_DELTA_PCT,
    DEFAULT_RISK_BUDGET_NAV_PCT,
    DEFAULT_STOP_LOSS_BOT_ENTRY_GRACE_MIN,
    DEFAULT_TARGET_EV_FEE_MULT,
    DEFAULT_XSTOCK_SELL_COOLDOWN_HOURS,
    DEFAULT_XSTOCK_SELL_CRASH_MIN_CONFIDENCE,
    DEFAULT_XSTOCK_SELL_CRASH_MIN_TARGET_DROP_PCT,
    DEFAULT_XSTOCK_SELL_MIN_CONFIDENCE,
    DEFAULT_XSTOCK_SELL_MIN_PROFIT_PCT,
    DEFAULT_XSTOCK_SELL_MIN_TARGET_DROP_PCT,
    parse_intent_circuit_breaker_config,
)
from providers.ai_survival_guard import (
    DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE,
    DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT,
    _MAX_BOT_FLIP_COOLDOWN_SEC,
)
from providers.intent_execution import (
    resolve_ai_deep_passive_ttl_cap_sec,
    resolve_ai_default_order_ttl_sec,
)
from providers.intent_telemetry import evaluate_open_order_front_run_rr

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LIVE_DOMAIN_AGE_KEYS = frozenset({
    "prices",
    "prices_newest",
    "prices_oldest",
    "orderbook",
    "orderbook_newest",
    "orderbook_oldest",
    "derivatives_oldest",
    "whale_oldest",
    "short_trends",
    "venue_balances",
})
_TRIGGER_SYM_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]{2,18}\b")

# SSOT dip-accumulation, anti-chase, structural-invalidation & adaptive MARKET/LIMIT + auto-TTL execution clauses
# shared by cold (FULL_KEYFRAME) and warm (WARM_DELTA) prompts.
_CRYPTO_DIP_ACCUM_CONDITIONS: str = (
    "decel+absorb (`acc_90s`/`5m` above noise ~0.04 or flat `vel_5m`, bid/`spot_cvd` support near `VAL`/`POC` or 24h `pricewatcher` `DROP`; no falling knives; weigh cross-symbol whale + geopolitical risk_score)"
)
_CRYPTO_NO_CHASE_POLICY: str = (
    "no 90s/15m breakout chasing (top of 15m/1h impulse) or chasing BUY limits higher to front-run walls; enter support pullbacks (`BTC` 24h `RISE` confirms trend)"
)
_CRYPTO_STRUCTURAL_INVALIDATION_CLAUSE: str = (
    "`invalidation_px` on 4h/1d structure (>=2.5-4% crypto, no tight -0.8%..-1.2% noise stops)"
)


def _format_crypto_exec_clauses(
    *,
    market_min_conf: float,
    near_ttl_min: float,
    deep_cap_h: float,
) -> Tuple[str, str]:
    """Build SSOT full-execution and compact-execution clauses from configured thresholds."""
    mkt_enabled = market_min_conf > 0.0
    full_spec = (
        f'adaptive `"order_type": "MARKET"` (`conf>={market_min_conf:g}` on HL/Binance; HL IOC 50bp cap) or fee-aware `"LIMIT"` '
        f"(crossing <=+/-0.25% on Binance USDC `taker <= maker`; post-only maker on HL/Kraken; "
        f"auto-TTL `monitororder`: {near_ttl_min:g}m near <=0.5%; deep >0.5% per `horizon_h` (cap {deep_cap_h:g}h) or `ttl_min`)"
        if mkt_enabled
        else (
            'fee-aware `"order_type": "LIMIT"` (crossing on Binance USDC `taker <= maker`; post-only maker on HL/Kraken; '
            f"auto-TTL {near_ttl_min:g}m near; deep per `horizon_h` (cap {deep_cap_h:g}h) or `ttl_min`)"
        )
    )
    compact_spec = (
        f"adaptive `MARKET` (`conf>={market_min_conf:g}` HL/Binance) or fee-aware `LIMIT` "
        f"(crossing Binance, post-only HL/Kraken; auto-TTL {near_ttl_min:g}m near / `horizon_h` deep cap {deep_cap_h:g}h)"
        if mkt_enabled
        else f"fee-aware `LIMIT` (crossing Binance, post-only HL/Kraken; auto-TTL {near_ttl_min:g}m near / `horizon_h` deep cap {deep_cap_h:g}h)"
    )
    return full_spec, compact_spec


def _default_crypto_ttl_params() -> Tuple[float, float]:
    base_s = resolve_ai_default_order_ttl_sec()
    cap_h = resolve_ai_deep_passive_ttl_cap_sec() / 3600.0
    return round(base_s / 60.0, 1), round(cap_h, 1)


_DEFAULT_NEAR_TTL_MIN, _DEFAULT_DEEP_CAP_H = _default_crypto_ttl_params()
(
    _CRYPTO_POST_ONLY_LIMIT_EXEC_SPEC,
    _CRYPTO_POST_ONLY_LIMIT_COMPACT_SPEC,
) = _format_crypto_exec_clauses(
    market_min_conf=DEFAULT_MARKET_MIN_CONFIDENCE,
    near_ttl_min=_DEFAULT_NEAR_TTL_MIN,
    deep_cap_h=_DEFAULT_DEEP_CAP_H,
)


_SWING_RUNNER_EXIT_CLAUSE: str = (
    "scale `target_px`/`horizon_h` to `7d`/`swing_wave`/`major_high` volatility (avoid +2-3% micro-scalps); "
    "trim 30-50% on 15m/1h fade or alt `pricewatcher` `RISE` and hold a 50-70% runner while HTF structure holds"
)
_SWING_RUNNER_COMPACT_CLAUSE: str = (
    "dynamic `7d`/`swing_wave` targets (no +2-3% micro-scalps; trim 30-50% on fade/alt RISE, hold runner)"
)
_EQUITY_SWING_RUNNER_EXIT_CLAUSE: str = (
    "scale `target_px`/`horizon_h` to `7d`/`swing_wave`/`major_high` volatility (avoid +2-3% micro-scalps); "
    "trim 30-50% on 15m/1h fade and hold a 50-70% runner while HTF structure holds"
)
_EQUITY_SWING_RUNNER_COMPACT_CLAUSE: str = (
    "dynamic `7d`/`swing_wave` targets (no +2-3% micro-scalps; trim 30-50% on 15m/1h fade, hold runner)"
)

# Shared anti-panic defensive-exit clauses (crypto & equities): never panic-sell near 1y lows without HTF break.
_ANTI_PANIC_POS52W_FULL_CLAUSE: str = (
    "before any loss SELL, check `Pos52w`/12m chart -- when `Pos52w<=25%` (near 1y low), "
    "do NOT panic-sell normal dips/annual-support retests; exit only on confirmed HTF support break + unabsorbed selling; "
    f"hard breaker: loss SELL @ `Pos52w<={DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT:g}%` (`spot>=low_52w`) requires `conf>={DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE:g}` & `urgency:\"HIGH\"`; "
    "bots profit-only; you own crash exits -- act on extreme-accel cascades, not HOLD"
)
_ANTI_PANIC_POS52W_COMPACT_CLAUSE: str = (
    f"check `Pos52w`/12m chart (no panic <=25%; <=20% loss SELL needs `conf>={DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE:g}`+HIGH); "
    "bots profit-only, you own crash loss-exits"
)

_EQUITY_DIP_ACCUM_CONDITIONS: str = (
    "decel+absorb (`acc_90s`/`acc_5m>=0` or flat `vel_90s`/`vel_5m` [or fallback `vel_15m`/`acc_15m`], `cvd_15m`/`taker_ratio` absorption near `VAL`/`POC`/`session_vwap`; no falling knives)"
)
_EQUITY_NO_CHASE_POLICY: str = (
    "no chasing 15m/1h impulse highs or BUY limits higher; enter support pullbacks; "
    "avoid new passive entries near the RTH close (DAY limits expire unfilled)"
)
_EQUITY_STRUCTURAL_INVALIDATION_CLAUSE: str = (
    "`invalidation_px` on 4h/1d structure (~1x `atr(4h)` or wider, no tight -0.5%..-1% noise stops)"
)


def _format_equity_entry_playbook_clauses(
    half_max_usd: float,
    full_max_usd: float,
    *,
    compact: bool,
) -> str:
    """Render equities deep-dip, anti-chase, structural-invalidation, swing/runner and anti-panic rules (RTH/DAY scoped)."""
    if compact:
        return (
            f"- Playbook: (1) Dips ({_EQUITY_DIP_ACCUM_CONDITIONS}): ${half_max_usd:g}-${full_max_usd:g} (`urgency:\"NORMAL\"`) when cash ample; "
            f"(2) No-chase: {_EQUITY_NO_CHASE_POLICY}; "
            f"(3) Stops: {_EQUITY_STRUCTURAL_INVALIDATION_CLAUSE}; "
            f"(4) Swings: {_EQUITY_SWING_RUNNER_COMPACT_CLAUSE}; "
            f"(5) Loss SELL: {_ANTI_PANIC_POS52W_COMPACT_CLAUSE}.\n"
        )
    return (
        f"1) Deep dips ({_EQUITY_DIP_ACCUM_CONDITIONS}): size ${half_max_usd:g}-${full_max_usd:g} (`urgency:\"NORMAL\"`) when cash ample. "
        f"2) No-chase: {_EQUITY_NO_CHASE_POLICY}. "
        f"3) Structural stops: {_EQUITY_STRUCTURAL_INVALIDATION_CLAUSE}. "
        f"4) Swings: {_EQUITY_SWING_RUNNER_EXIT_CLAUSE}. "
        f"5) Defensive exits: {_ANTI_PANIC_POS52W_FULL_CLAUSE}.\n"
    )


def _format_crypto_entry_playbook_clauses(
    half_max_usd: float,
    full_max_usd: float,
    *,
    compact: bool,
) -> str:
    """Render crypto deep-dip, anti-chase, structural-invalidation, and swing/runner rules from one SSOT definition."""
    if compact:
        return (
            f"- Playbook: (1) Dips ({_CRYPTO_DIP_ACCUM_CONDITIONS}): ${half_max_usd:g}-${full_max_usd:g} (`urgency:\"NORMAL\"`) when cash ample; "
            f"(2) No-chase: {_CRYPTO_NO_CHASE_POLICY}; "
            f"(3) Stops: {_CRYPTO_STRUCTURAL_INVALIDATION_CLAUSE}; "
            f"(4) Swings: {_SWING_RUNNER_COMPACT_CLAUSE}; "
            f"(5) Loss SELL: {_ANTI_PANIC_POS52W_COMPACT_CLAUSE}.\n"
        )
    return (
        f"1) Deep dips ({_CRYPTO_DIP_ACCUM_CONDITIONS}): size ${half_max_usd:g}-${full_max_usd:g} (`urgency:\"NORMAL\"`) when cash ample. "
        f"2) No-chase: {_CRYPTO_NO_CHASE_POLICY}. "
        f"3) Structural stops: {_CRYPTO_STRUCTURAL_INVALIDATION_CLAUSE}. "
        f"4) Swings: {_SWING_RUNNER_EXIT_CLAUSE}. "
        f"5) Defensive exits: {_ANTI_PANIC_POS52W_FULL_CLAUSE}.\n"
    )


def _format_equity_supervisor_rules(
    *,
    annual_low_pos52w_pct: float,
    annual_low_min_conf: float,
    compact: bool,
) -> str:
    """Render the equities supervisor judgment rules modeled on the crypto regime-first template while preserving
    T212 US equities specifics (observe-only t212_bot, RTH/DAY-validity LIMIT execution, synthetic 5m ob_proxy,
    overnight/earnings gap risk, Pos52w annual-low breaker, and Kraken 24/7 SPCXxUSD sibling context)."""
    if compact:
        return (
            "- Playbook: (1) Regime first: DOWN on 4h/1d (or weak `SPY`/`QQQ` + negative `ExtVsRTH` gap) = no BUY without a completed 1h/4h base + constructive RTH flow (`rvol_1h`/`cvd_15m`/`session_vwap`); "
            f"(2) Exits: stop out on a close beyond `invalidation_px`, never widen it or average down; check `Pos52w`/12m chart (`Pos52w<={annual_low_pos52w_pct:g}%` loss SELL needs `conf>={annual_low_min_conf:g}`+HIGH); TP into resistance/15m-1h fade, runner while 4h holds; "
            "(3) Orders: `t212_bot` is observe-only (AI owns entries/exits); manage `by=AI` `DAY` limits, avoid cancelling `by=MANUAL`; "
            "(4) Entries: resting `LIMIT` at support (`VAL`/`session_vwap`/swing low; `ob_proxy` is 5m proxy, not L2), size to `t212` cash, adds only at a lower level, no 90s/5m triggers, no passive entries near RTH close; "
            f"(5) Stops: {_EQUITY_STRUCTURAL_INVALIDATION_CLAUSE}; "
            "(6) Confidence = P(right at `horizon_h`) vs Scorecard/Calibration.\n"
        )
    return (
        "   - ROLE: You are the primary portfolio manager for `t212` US equities (`t212_bot` is observe-only and reconciles fills/positions; no competing bot profit/trend gates). "
        "You own entries, take-profits, and stop-losses. Maximize risk-adjusted net NAV after FX and spread.\n"
        "   - PRIORITIES (earlier wins): 1) preserve capital: exit positions whose structure has broken; "
        "2) add no risk in a falling market or deteriorating macro/earnings tape; 3) let profit-taking work; "
        "4) enter only when regime, structure and RTH flow/volume agree.\n"
        "   - REGIME FIRST: Classify each ticker from `long_trend`, 4h/1d structure, `7d`, US macro (`SPY`/`QQQ`/`VIX`/`Futures_Lead`) and `ExtVsRTH` gap first. "
        "DOWN (lower highs and lows on 4h/1d): no BUY by default; a dip, a bounce, a low `Pos52w` or an exhausted-trend label is no reason to buy; "
        "a BUY needs a completed base (a held 1h/4h higher low with constructive RTH volume/flow: `rvol_1h`, `cvd_15m`/`taker_ratio`, `session_vwap` hold). "
        "RANGE: buy support (`VAL`, `session_vwap`, prior swing low), sell resistance. UP: buy pullbacks, never chase. "
        "Weigh overnight gap/earnings risk and 24/7 Kraken `SPCXxUSD` sibling context for `SPCX_US_EQ`.\n"
        f"   - EXITS: Stop-loss: every position carries {_EQUITY_STRUCTURAL_INVALIDATION_CLAUSE}; "
        "when price closes beyond it on volume, SELL with `urgency:\"HIGH\"`; never widen the stop or average down instead; "
        "being below cost is no reason to hold (cost basis `avg_cost`/`lifo_avg`/`open_lifo_lots` is informational, never a hold constraint). "
        "Before any loss SELL near annual lows, inspect `Pos52w`/12m chart: when `Pos52w<=25%`, do NOT panic-sell normal support retests, exit only on confirmed HTF breakdown + unabsorbed selling; "
        f"hard code breaker: loss SELL at `Pos52w<={annual_low_pos52w_pct:g}%` (`spot>=low_52w`) requires `conf>={annual_low_min_conf:g}` & `urgency:\"HIGH\"`. "
        "Take-profit: trim 30-50% into resistance, 15m/1h fade or extension, keep a runner only while 4h structure holds, "
        "scale `target_px`/`horizon_h` to `atr`/`swing_wave` (avoid +2-3% micro-scalps).\n"
        "   - ORDERS (`by=AI` vs `by=MANUAL`): Manage your own resting `DAY` orders via `replace_open_orders: true` or `\"decision\":\"CANCEL\"`+`cancel_order_ids:[...]`. "
        "Do not cancel `by=MANUAL` operator orders unless an urgent risk-reducing exit requires freeing locked inventory (`cancel_bot_open_orders:true` or `cancel_order_ids:[...]`).\n"
        "   - ENTRIES: Prefer resting `LIMIT` bids at support (`VAL`, `session_vwap`, prior swing low) over chasing 15m/1h impulse highs; "
        "`ob_proxy[yahoo_5m_vol_profile]` (`est_bid_zone`/`est_ask_zone`) are synthetic 5m OHLCV proxies, NOT real L2 walls. "
        "Size tranches proportionally to available `t212` free cash and equity NAV (keep a first tranche conservative, never add at the same level twice and never while a prior add is beyond its `invalidation_px`). "
        "Avoid new passive entries near the RTH close (`DAY` limits expire unfilled at 16:00 ET). "
        "Do not enter on 90s/5m kinematics (`vel_90s/5m`, `acc_90s/5m`, `kalman_z` -- noisy/stale by execution); "
        "use 15m/1h/4h structure, `session_vwap`, `spot_vol_1h`, `rvol_1h`, `bottom_6h` (when present) and RTH CLV flow (`cvd_15m`, `taker_ratio`).\n"
        "   - CONFIDENCE: your estimate that the trade is right at `horizon_h`; check it against `AI Decision Scorecard` (48h advisory BUY cooldown on loss streaks) and `Plan Calibration` "
        "and size down after a loss streak. "
        "Code breakers (no need to reason about them): flip cooldown (reclaim/edge bypass), whipsaw, replace-churn, daily BUY budget, EV/RR floors.\n"
    )


def _format_crypto_supervisor_rules(
    *,
    override_conf: float,
    budget_nav_pct: float,
    sl_grace_min: float,
    annual_low_pos52w_pct: float,
    xs_exception_sfx: str,
    compact: bool,
) -> str:
    """Render the crypto supervisor judgment rules (two-lane policy: bots enter and take profit, the AI owns
    stop-losses, order corrections and exceptional entries). Mechanical limits stay in code; only their
    thresholds are stated so the model knows when an order needs the override confidence."""
    if compact:
        budget_compact = (
            f"first tranche <= 1/3 of the {budget_nav_pct:g}%-NAV symbol budget, " if budget_nav_pct > 0.0 else ""
        )
        return (
            "- Playbook: (1) Regime first: DOWN on 4h/1d = no BUY without a completed 1h/4h base + positive 1h spot flow; "
            "a 52w-low break on volume is an exit; "
            "(2) Exits: stop out on a close beyond `invalidation_px`, never widen it or average down; "
            "TP into resistance, runner while 4h holds; "
            "(3) Bot/operator orders: never cancel or replace them (only a HIGH-urgency stop-loss frees inventory locked in their SELLs); "
            f"(4) Entries: resting bids at support, adds only at a new lower level, {budget_compact}no 90s/5m entry triggers; "
            f"(5) Stops: {_CRYPTO_STRUCTURAL_INVALIDATION_CLAUSE}; "
            "(6) Confidence = P(right at `horizon_h`) vs Scorecard/Calibration.\n"
        )
    budget_full = (
        f"Adds to a losing position are capped by code at {budget_nav_pct:g}% of NAV per symbol per 24h (all buyers): "
        "keep a first tranche under a third of that, "
        if budget_nav_pct > 0.0
        else "Keep a first tranche small, "
    )
    return (
        "   - ROLE: Bots open positions and take profits behind profit and trend gates. You decide what they cannot: "
        "loss exits, wrong orders, exceptional entries. Maximize risk-adjusted net NAV after fees.\n"
        "   - PRIORITIES (earlier wins): 1) preserve capital: exit positions whose structure has broken; "
        "2) add no risk in a falling market; 3) let profit-taking work; 4) enter only when regime, structure and flow agree.\n"
        "   - REGIME FIRST: Classify each symbol from `long_trend`, 4h/1d structure and `7d` first. "
        "DOWN (lower highs and lows on 4h/1d): no BUY by default; a dip, a bounce, a low `Pos52w` or an exhausted-trend label is no reason to buy; "
        "a BUY needs a completed base (a held 1h/4h higher low with real spot flow positive on 1h, not only 15m). "
        "RANGE: buy support, sell resistance. UP: buy pullbacks, never chase. "
        "The 52-week low is not support: its break, or a break of the 4h/1d swing low, on volume is an exit signal, not a reason to hold or add.\n"
        f"   - EXITS (your main job): Stop-loss: every position you open carries {_CRYPTO_STRUCTURAL_INVALIDATION_CLAUSE}; "
        "when price closes beyond it on volume, SELL with `urgency:\"HIGH\"`; never move the stop away or average down instead; "
        "being below cost is no reason to hold; stop out bot and operator positions the same way. "
        "Take-profit: trim into resistance, exhaustion or fading flow, keep a runner only while 4h structure holds, "
        "scale `target_px`/`horizon_h` to `atr`/`swing_wave`. "
        f"A SELL below the profit gate is a stop-loss: allowed at ordinary confidence, also near the 52-week low{xs_exception_sfx}. "
        + (
            f"Code defers a stop-loss for {sl_grace_min:g}m after a bot or operator BUY of that symbol and during a sharp "
            "5m fall (selling into it loses on average): re-issue it next cycle if still valid.\n"
            if sl_grace_min > 0.0
            else "\n"
        )
        + "   - BOT & OPERATOR ORDERS (`by=BOT`/`by=MANUAL`): not yours to cancel or replace; code ignores such requests. "
        f"Only a stop-loss SELL (`urgency:\"HIGH\"`, `confidence>={override_conf:g}`) may free inventory locked in their SELL orders "
        "(`cancel_bot_open_orders:true` or `cancel_order_ids:[...]`). "
        "A standalone `\"decision\":\"CANCEL\"` removes only your own (`by=AI`) orders.\n"
        "   - ENTRIES: Your BUY passes the same profit and trend gates as a bot order; prefer resting bids at support "
        "(`VAL`, prior swing low, bid wall) to buying near spot. "
        f"A BUY with `confidence>={override_conf:g}` bypasses the profit gate only (use it for a completed base with strong 1h/4h spot inflow, not a bounce); "
        "the trend gate always refuses a BUY near spot while the short trend falls (a deep resting bid is exempt). "
        f"{budget_full}never add at the same level twice and never while your previous add is beyond its `invalidation_px`. "
        "Do not enter on 90s/5m kinematics (stale by execution, reversing within minutes); "
        "use 15m/1h structure, `flow_horizons` (1h, 4h) and `spot_cvd_15m[real_spot]`.\n"
        "   - CONFIDENCE: your estimate that the trade is right at `horizon_h`; check it against `AI Decision Scorecard` and `Plan Calibration` "
        "and size down after a loss streak. "
        "Code breakers (no need to reason about them): flip cooldown, whipsaw, replace-churn, daily BUY budget, EV/RR floors.\n"
    )


def _build_section0_trigger_context(
    wake_reason: Optional[str],
    focus_symbols: Optional[List[str]],
    portfolio_summary: Dict[str, Any],
    known_symbols: set[str],
    *,
    now_ts: Optional[float] = None,
    min_target_rr: float = DEFAULT_MIN_TARGET_RR,
) -> Tuple[Optional[str], set[str]]:
    """Build Section 0 Trigger line and extract symbols that should be promoted to top of Section 3."""
    parts: List[str] = []
    trigger_syms: set[str] = set()
    known_upper = {str(s).strip().upper(): str(s).strip() for s in known_symbols if s}

    clean_wake = str(wake_reason or "").strip()
    wake_lc = clean_wake.lower()
    is_prev_actionable_wake = wake_lc == "prev_eval_actionable" or wake_lc.startswith("prev_eval_actionable")
    if clean_wake and not is_prev_actionable_wake:
        parts.append(clean_wake)
        for tok in _TRIGGER_SYM_TOKEN_RE.findall(clean_wake):
            tu = tok.upper()
            if tu in known_upper:
                trigger_syms.add(known_upper[tu])

    if is_prev_actionable_wake and isinstance(portfolio_summary, dict):
        raw_lces_pa = portfolio_summary.get("last_cycle_execution_status")
        lces_pa_items = (
            raw_lces_pa
            if isinstance(raw_lces_pa, list)
            else ([raw_lces_pa] if isinstance(raw_lces_pa, dict) else [])
        )
        pa_summaries: List[str] = []
        seen_pa: set[Tuple[str, str, str, str]] = set()
        for item in lces_pa_items:
            if not isinstance(item, dict):
                continue
            age_m = safe_float(item.get("age_min"), None)
            if age_m is not None and age_m > 30.0:
                continue
            pa_sym = str(item.get("symbol") or "").strip()
            if not pa_sym:
                continue
            pa_side = str(item.get("side") or item.get("decision") or "").strip().upper()
            raw_st_pa = str(item.get("status") or "").strip().upper()
            ven_st_pa = str(item.get("venue_status") or "").strip().upper()
            pa_st = "RESTING_IN_BOOK" if raw_st_pa == "RESTING_IN_BOOK" else (ven_st_pa or raw_st_pa)
            if pa_side in ("HOLD", "SKIPPED", "NOOP") or pa_st in ("HOLD", "SKIPPED", "NOOP"):
                continue
            pa_ven = str(item.get("venue") or "").strip()
            ven_lbl = pa_ven.capitalize() if pa_ven else ""
            pa_otype = str(item.get("order_type") or "").strip().upper()
            pa_px = item.get("fill_px")
            if pa_px is None:
                pa_px = item.get("limit_px") if item.get("limit_px") is not None else item.get("limit_price")
            dedup_pa = (ven_lbl.lower(), pa_sym.upper(), pa_side, pa_st)
            if dedup_pa in seen_pa:
                continue
            seen_pa.add(dedup_pa)
            ven_pfx = f"{ven_lbl}:" if ven_lbl else ""
            otype_s = f" {pa_otype}" if pa_otype else ""
            px_s = f"@{_fmt_plain_float(pa_px)}" if pa_px is not None else ""
            st_s = f" {pa_st}" if pa_st else ""
            pa_summaries.append(f"{ven_pfx}{pa_sym} {pa_side}{otype_s}{px_s}{st_s}".strip())
            trigger_syms.add(pa_sym)
            if len(pa_summaries) >= 3:
                break
        if pa_summaries:
            parts.append("post_action")
            parts.extend(pa_summaries)
        else:
            parts.append(clean_wake)
    elif is_prev_actionable_wake:
        parts.append(clean_wake)

    clean_focus = parse_symbol_list(focus_symbols) if focus_symbols else []
    if clean_focus:
        trigger_syms.update(clean_focus)
        if not clean_wake or "focus_symbols(" not in wake_lc:
            parts.append(f"focus={','.join(clean_focus)}")

    raw_open = (
        portfolio_summary.get("open_limit_orders")
        if isinstance(portfolio_summary, dict) and isinstance(portfolio_summary.get("open_limit_orders"), list)
        else (portfolio_summary.get("open_orders") if isinstance(portfolio_summary, dict) else None)
    )
    raw_plans = (
        portfolio_summary.get("active_ai_trade_plans")
        if isinstance(portfolio_summary, dict) and isinstance(portfolio_summary.get("active_ai_trade_plans"), list)
        else []
    )
    eff_min_rr = max(0.0, safe_float(min_target_rr, default=DEFAULT_MIN_TARGET_RR) or 0.0)
    used_wt_plans: set[int] = set()
    if isinstance(raw_open, list):
        for oo in raw_open:
            if not isinstance(oo, dict):
                continue
            sym = str(oo.get("symbol") or "").strip()
            if not sym:
                continue
            raw_qty_v = _extract_open_order_orig_qty(oo)
            qty_v = safe_pos_float(raw_qty_v, default=None)
            filled_v = _extract_open_order_filled_qty(oo)
            st_u = str(oo.get("status") or "").strip().upper()
            if filled_v > 0.0 or st_u == "PARTIALLY_FILLED":
                rem_s = ""
                if qty_v is not None and qty_v > filled_v:
                    rem_str = _fmt_plain_float(round(max(0.0, qty_v - filled_v), 8))
                    if rem_str.endswith(".0"):
                        rem_str = rem_str[:-2]
                    rem_s = f"(rem={rem_str})"
                qty_s = f"/{_fmt_plain_float(qty_v)}" if qty_v is not None else ""
                parts.append(f"{sym} partial_fill {_fmt_plain_float(filled_v)}{qty_s}{rem_s}")
                trigger_syms.add(sym)
            if "open_order_wall_trapped" in wake_lc and (fr_v := safe_pos_float(oo.get("recommended_front_run_px"), default=None)) is not None:
                fr_ok, rr_fr = evaluate_open_order_front_run_rr(
                    oo, raw_plans, used_plan_indices=used_wt_plans, min_target_rr=eff_min_rr
                )
                if fr_ok:
                    rr_sfx = f",RR={rr_fr:.2f}x" if rr_fr is not None else ""
                    fr_lbl = _fmt_plain_float(fr_v) if (0.0 < abs(fr_v) < 1e-4 or abs(fr_v) >= 1e6) else f"{fr_v:g}"
                    parts.append(f"{sym} wall_trapped(front_run={fr_lbl}{rr_sfx})")
                    trigger_syms.add(sym)
            if "open_order_stale_or_far" in wake_lc:
                dist_v = safe_float(oo.get("dist_from_spot_pct"), None)
                fp_v = safe_float(oo.get("fill_prob_1h_pct"), None)
                if (fp_v is not None and fp_v <= 5.0) or (dist_v is not None and abs(dist_v) > 4.0):
                    parts.append(f"{sym} stale_or_far")
                    trigger_syms.add(sym)

    want_fill_ctx = "new_fill" in wake_lc
    want_fresh_fill_with_focus = not want_fill_ctx and "focus_symbols(" in wake_lc
    if (want_fill_ctx or want_fresh_fill_with_focus) and isinstance(portfolio_summary, dict):
        fill_max_age = 20.0 if want_fill_ctx else 5.0
        seen_fills: set[Tuple[str, str]] = set()
        raw_lces = portfolio_summary.get("last_cycle_execution_status")
        lces_items = raw_lces if isinstance(raw_lces, list) else ([raw_lces] if isinstance(raw_lces, dict) else [])
        for item in lces_items:
            if not isinstance(item, dict):
                continue
            st_l = str(item.get("status") or item.get("venue_status") or "").strip().upper()
            age_m = safe_float(item.get("age_min"), None)
            if st_l in ("FILLED", "PARTIALLY_FILLED") and (
                (age_m is None and want_fill_ctx) or (age_m is not None and age_m <= fill_max_age)
            ):
                if f_sym := str(item.get("symbol") or "").strip():
                    f_side = str(item.get("side") or item.get("decision") or "").strip().upper()
                    f_px = item.get("fill_px") or item.get("limit_px") or item.get("limit_price")
                    px_s = f"@{_fmt_plain_float(f_px)}" if f_px is not None else ""
                    parts.append(f"{f_sym} {f_side} {st_l}{px_s}".strip())
                    trigger_syms.add(f_sym)
                    seen_fills.add((f_sym.upper(), f_side))
        recent_orders = portfolio_summary.get("recent_orders") if want_fill_ctx else None
        if isinstance(recent_orders, dict):
            eff_now_nf = safe_pos_float(now_ts, default=None) or time.time()
            recent_hits: List[Tuple[float, str, str, Any, str]] = []
            for ro_sym, ro_info in recent_orders.items():
                if not isinstance(ro_info, dict) or not str(ro_sym or "").strip():
                    continue
                ro_sym_s = str(ro_sym).strip()
                for leg_k, leg_side in (("last_buy", "BUY"), ("last_sell", "SELL")):
                    leg = ro_info.get(leg_k)
                    if not isinstance(leg, dict) or (ro_sym_s.upper(), leg_side) in seen_fills:
                        continue
                    leg_ts = first_epoch_sec(
                        leg.get("ts_ms"),
                        leg.get("ts"),
                        default=0.0,
                        allow_iso=True,
                    ) or 0.0
                    if leg_ts > 0.0 and -60.0 <= (eff_now_nf - leg_ts) <= 1200.0:
                        actor_u = str(leg.get("actor") or "").strip().upper()
                        recent_hits.append((leg_ts, ro_sym_s, leg_side, leg.get("price"), actor_u))
            for _, ro_sym_s, leg_side, leg_px, actor_u in sorted(recent_hits, key=lambda x: x[0], reverse=True):
                px_s = f"@{_fmt_plain_float(leg_px)}" if leg_px is not None else ""
                act_s = f"({actor_u})" if actor_u in ("BOT", "MANUAL") else ""
                parts.append(f"{ro_sym_s} {leg_side} FILLED{px_s}{act_s}")
                trigger_syms.add(ro_sym_s)
                seen_fills.add((ro_sym_s.upper(), leg_side))

    if ("invalidat" in wake_lc or "target_hit" in wake_lc) and isinstance(portfolio_summary, dict):
        raw_plans = portfolio_summary.get("active_ai_trade_plans")
        if isinstance(raw_plans, list):
            for pl in raw_plans:
                if not isinstance(pl, dict):
                    continue
                pl_st = str(pl.get("status") or "").strip().upper()
                if (pl_st == "INVALIDATED" and "invalidat" in wake_lc) or (pl_st == "TARGET_HIT" and "target_hit" in wake_lc):
                    if p_sym := str(pl.get("symbol") or "").strip():
                        trigger_syms.add(p_sym)

    if not parts:
        return None, trigger_syms
    return f"- Trigger: {' | '.join(parts)}", trigger_syms


def _resolve_gateway_survival_prompt_thresholds(
    workspace_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Read AI survival circuit-breaker and tokenized-equity sell thresholds from order_guard.conf SSOT."""
    ws = workspace_dir or _ROOT_DIR
    try:
        conf = load_key_value_conf(ws, _ROOT_DIR)
        cb_cfg = parse_intent_circuit_breaker_config(conf)
    except Exception:
        cb_cfg = {}
    return {
        "xstock_sell_min_profit_pct": safe_nonneg_float(
            cb_cfg.get("xstock_sell_min_profit_pct"), default=DEFAULT_XSTOCK_SELL_MIN_PROFIT_PCT
        ),
        "xstock_sell_min_target_drop_pct": safe_nonneg_float(
            cb_cfg.get("xstock_sell_min_target_drop_pct"), default=DEFAULT_XSTOCK_SELL_MIN_TARGET_DROP_PCT
        ),
        "xstock_sell_min_confidence": safe_nonneg_float(
            cb_cfg.get("xstock_sell_min_confidence"), default=DEFAULT_XSTOCK_SELL_MIN_CONFIDENCE
        ),
        "xstock_sell_cooldown_hours": safe_nonneg_float(
            cb_cfg.get("xstock_sell_cooldown_hours"), default=DEFAULT_XSTOCK_SELL_COOLDOWN_HOURS
        ),
        "xstock_sell_crash_min_target_drop_pct": safe_nonneg_float(
            cb_cfg.get("xstock_sell_crash_min_target_drop_pct"),
            default=DEFAULT_XSTOCK_SELL_CRASH_MIN_TARGET_DROP_PCT,
        ),
        "xstock_sell_crash_min_confidence": safe_nonneg_float(
            cb_cfg.get("xstock_sell_crash_min_confidence"), default=DEFAULT_XSTOCK_SELL_CRASH_MIN_CONFIDENCE
        ),
        "target_ev_fee_mult": safe_nonneg_float(
            cb_cfg.get("target_ev_fee_mult"), default=DEFAULT_TARGET_EV_FEE_MULT
        ),
        "min_target_rr": safe_nonneg_float(
            cb_cfg.get("min_target_rr"), default=DEFAULT_MIN_TARGET_RR
        ),
        "max_hourly_replaces_per_symbol": safe_nonneg_int(
            cb_cfg.get("max_hourly_replaces_per_symbol"),
            default=DEFAULT_MAX_HOURLY_REPLACES_PER_SYMBOL,
        ),
        "replace_min_price_delta_pct": safe_nonneg_float(
            cb_cfg.get("replace_min_price_delta_pct"), default=DEFAULT_REPLACE_MIN_PRICE_DELTA_PCT
        ),
        "market_min_confidence": safe_nonneg_float(
            cb_cfg.get("market_min_confidence"), default=DEFAULT_MARKET_MIN_CONFIDENCE
        ),
        "flip_cooldown_min": safe_nonneg_float(
            cb_cfg.get("flip_cooldown_min"), default=DEFAULT_FLIP_COOLDOWN_MIN
        ),
        "bot_flip_cooldown_min": min(
            safe_nonneg_float(cb_cfg.get("flip_cooldown_min"), default=DEFAULT_FLIP_COOLDOWN_MIN),
            _MAX_BOT_FLIP_COOLDOWN_SEC / 60.0,
        ),
        "annual_low_sell_pos52w_pct": DEFAULT_ANNUAL_LOW_SELL_POS52W_PCT,
        "annual_low_sell_min_confidence": DEFAULT_ANNUAL_LOW_SELL_MIN_CONFIDENCE,
        "scorecard_cooldown_mode": cb_cfg.get("scorecard_cooldown_mode") or DEFAULT_ADVISORY_MODE,
        "guard_override_min_confidence": safe_nonneg_float(
            cb_cfg.get("guard_override_min_confidence"), default=DEFAULT_GUARD_OVERRIDE_MIN_CONFIDENCE
        ),
        "risk_budget_nav_pct": safe_nonneg_float(
            cb_cfg.get("risk_budget_nav_pct"), default=DEFAULT_RISK_BUDGET_NAV_PCT
        ),
        "stop_loss_bot_entry_grace_min": safe_nonneg_float(
            cb_cfg.get("stop_loss_bot_entry_grace_min"), default=DEFAULT_STOP_LOSS_BOT_ENTRY_GRACE_MIN
        ),
    }


def _resolve_xstock_sell_prompt_thresholds(
    workspace_dir: Optional[str] = None,
) -> Tuple[float, float, float, float, float]:
    """Read SELL-only tokenized equity profit/drop/confidence/crash thresholds from order_guard.conf SSOT."""
    th = _resolve_gateway_survival_prompt_thresholds(workspace_dir)
    return (
        th["xstock_sell_min_profit_pct"],
        th["xstock_sell_min_target_drop_pct"],
        th["xstock_sell_min_confidence"],
        th["xstock_sell_crash_min_target_drop_pct"],
        th["xstock_sell_crash_min_confidence"],
    )


def _build_dynamic_target_desc(
    is_equities: bool, *, workspace_dir: Optional[str] = None
) -> Tuple[str, str]:
    """Format active tradable instruments per venue dynamically from instruments.conf SSOT."""
    ws = workspace_dir or _ROOT_DIR
    scope = "equities" if is_equities else "crypto"
    try:
        specs = discover_tradable_specs(ws, asset_scope=scope, include_closed_rth=True)
    except Exception:
        specs = {}
    by_venue: Dict[str, List[str]] = {}
    xstock_syms: List[str] = []
    for item in specs.values():
        prov = str(getattr(item, "provider", "") or "").strip().lower()
        sym = str(getattr(item, "symbol", "") or "").strip()
        if not (prov and sym):
            continue
        is_xs = is_kraken_tokenized_asset(sym)
        if is_xs and sym not in xstock_syms:
            xstock_syms.append(sym)
        lbl = f"0bps SELL-only xStock {sym}" if (not is_equities and is_xs) else sym
        bucket = by_venue.setdefault(prov, [])
        if lbl not in bucket:
            bucket.append(lbl)

    if is_equities:
        eq_syms = [s for syms in by_venue.values() for s in syms]
        eq_list = ", ".join(eq_syms) if eq_syms else "enabled T212 US equities"
        return (
            f"ALL live tradable US equity shares on 't212' ({eq_list} during US Regular Trading Hours, "
            "cross-referencing Kraken 24/7 xStock exposure)",
            "xStocks",
        )
    venue_parts = [f"{', '.join(syms)} on '{prov}'" for prov, syms in by_venue.items() if syms]
    target_desc = (
        f"ALL live tradable crypto & 24/7 tokenized xStock pairs ({'; '.join(venue_parts)})"
        if venue_parts
        else "ALL live tradable crypto & 24/7 tokenized xStock pairs configured in instruments.conf"
    )
    xs_lbl = (
        ", ".join(f"`{s}`" for s in xstock_syms)
        if xstock_syms
        else "tokenized xStocks"
    )
    return target_desc, xs_lbl


def build_supervisor_prompt(
    sensors: Any,
    logs: Any,
    spec: Any = None,
    lookback_hours: float = 1.0,
    focus_symbols: Optional[List[str]] = None,
    *,
    min_usd: float = 10.0,
    max_usd: float = 2000.0,
    min_conf: float = 0.85,
    topic_key: Optional[str] = None,
    min_notional_usd: Optional[float] = None,
    max_notional_usd: Optional[float] = None,
    min_confidence: Optional[float] = None,
    compact_rules: bool = False,
    delta_plan: Optional[Any] = None,
    wake_reason: Optional[str] = None,
    iteration_num: Optional[int] = None,
    prev_eval_elapsed_sec: Optional[float] = None,
    stateless_headless: bool = False,
    **_extra: Any,
) -> str:
    """Build the topic-specific prompt for Gemini (auto_technical_repair or auto_*trade_executor)."""
    if spec is None:
        spec = topic_spec(topic_key or _extra.get("topic") or "auto_cryptotrade_executor")
    lookback_hours = safe_pos_float(lookback_hours, default=1.0)
    min_usd = safe_pos_float(min_notional_usd if min_notional_usd is not None else min_usd, default=10.0)
    max_usd = safe_pos_float(max_notional_usd if max_notional_usd is not None else max_usd, default=2000.0)
    min_conf = safe_pos_float(min_confidence if min_confidence is not None else min_conf, default=0.85)

    is_pure_sre = bool(spec.can_self_heal and not spec.can_trade)
    eval_now_ts = safe_pos_float(getattr(sensors, "evaluated_at_ts", None), default=None)
    clock_dt = (
        datetime.fromtimestamp(eval_now_ts, tz=ZoneInfo("Europe/Bucharest"))
        if eval_now_ts is not None
        else datetime.now(ZoneInfo("Europe/Bucharest"))
    )
    now_ts_str = clock_dt.strftime("%Y-%m-%d %H:%M:%S %Z (%a)").strip()
    iter_n = safe_nonneg_int(iteration_num, default=0) if iteration_num is not None else 0
    elapsed_f = safe_nonneg_float(prev_eval_elapsed_sec, default=None) if prev_eval_elapsed_sec is not None else None
    if elapsed_f is not None and 0.0 <= elapsed_f < 7 * 86400.0:
        if elapsed_f >= 48 * 3600.0:
            elapsed_lbl = f"{elapsed_f / 86400.0:.1f}d"
        elif elapsed_f >= 3600.0:
            elapsed_lbl = f"{elapsed_f / 3600.0:.1f}h"
        else:
            elapsed_lbl = format_age_sec_compact(elapsed_f)
        dt_sfx = f" (+{elapsed_lbl} vs prev)"
    else:
        dt_sfx = ""
    iter_hdr_sfx = (
        f" | Iter #{iter_n}{dt_sfx}"
        if iter_n > 0
        else (f" |{dt_sfx}" if dt_sfx else "")
    )
    context_items: List[str] = [
        f"### 0. CLOCK & SNAPSHOT: {now_ts_str}{iter_hdr_sfx}\n"
    ]
    prices_and_trends = getattr(sensors, "prices_and_trends", None) or {}
    microstructure = getattr(sensors, "microstructure", None) or {}
    portfolio_summary = getattr(sensors, "portfolio_summary", None) or {}
    trigger_syms: set[str] = set()
    gw_th = _resolve_gateway_survival_prompt_thresholds()
    op_note_rendered_in_s0 = False
    if not is_pure_sre:
        known_syms = set(prices_and_trends.keys()) | set(microstructure.keys())
        trigger_line, trigger_syms = _build_section0_trigger_context(
            wake_reason,
            focus_symbols,
            portfolio_summary,
            known_syms,
            now_ts=eval_now_ts,
            min_target_rr=gw_th["min_target_rr"],
        )
        if trigger_line:
            context_items.append(trigger_line)
        wake_is_op_note_upd = bool(wake_reason and "operator_note_updated" in str(wake_reason).lower())
        delta_op_note_new = bool(
            delta_plan is not None and delta_plan.action_for("operator_regime_note") == "SHOW_NEW"
        )
        if wake_is_op_note_upd or delta_op_note_new:
            op_note_s0_line = _format_operator_regime_note_line(
                sensors,
                asset_scope=str(getattr(spec, "asset_scope", "all") or "all").strip().lower(),
                delta_plan=delta_plan,
                force_show=wake_is_op_note_upd,
            )
            if op_note_s0_line:
                context_items.append(op_note_s0_line)
                op_note_rendered_in_s0 = True
    domain_ages = getattr(sensors, "source_ages_sec", None)
    spec_scope_norm = str(getattr(spec, "asset_scope", "all") or "all").strip().lower()
    skip_domain_keys = (
        CRYPTO_ONLY_MACRO_SENSOR_KEYS | {"derivatives_oldest", "whale_oldest"}
        if spec_scope_norm in ("equities", "equity")
        else frozenset()
    )
    if not is_pure_sre and isinstance(domain_ages, dict) and domain_ages:
        eff_now_s0 = eval_now_ts if eval_now_ts is not None else time.time()
        stale_thrs = resolve_telemetry_domain_stale_thresholds_sec(spec_scope_norm, now_ts=eff_now_s0)
        us_rth_open = is_us_rth_open(eff_now_s0)
        live_age_tokens: List[str] = []
        macro_age_tokens: List[str] = []
        for k, v in domain_ages.items():
            if k in skip_domain_keys:
                continue
            v_f = safe_pos_float(v, default=None)
            if v_f is None and v != 0.0:
                continue
            stale_tag = format_telemetry_domain_age_tag(
                k,
                v_f or 0.0,
                asset_scope=spec_scope_norm,
                us_rth_open=us_rth_open,
                thresholds=stale_thrs,
            )
            tok = f"{k}={format_age_sec_compact(v_f or 0.0)}{stale_tag}"
            if k in _LIVE_DOMAIN_AGE_KEYS:
                live_age_tokens.append(tok)
            else:
                macro_age_tokens.append(tok)
        if live_age_tokens and macro_age_tokens:
            context_items.append("- Snapshot Domain Ages:")
            context_items.append(f"  * Live: {', '.join(live_age_tokens)}")
            context_items.append(f"  * Macro: {', '.join(macro_age_tokens)}")
        elif live_age_tokens or macro_age_tokens:
            context_items.append(f"- Snapshot Domain Ages: {', '.join(live_age_tokens or macro_age_tokens)}")
    if not is_pure_sre and delta_plan is not None:
        context_items.extend(delta_plan.format_section0_lines())
    if spec.can_self_heal:
        context_items.extend(_format_sre_and_fleet_section(sensors, logs, lookback_hours))
    scope_spec = resolve_scope_presentation(spec_scope_norm)
    is_equities = scope_spec.is_equities
    active_obs_syms = (
        _extract_active_portfolio_symbols(portfolio_summary, focus_symbols=focus_symbols)
        if not is_pure_sre
        else set()
    )
    if not is_pure_sre and portfolio_summary:
        context_items.extend(
            _format_portfolio_section(
                portfolio_summary,
                getattr(spec, "asset_scope", "all"),
                min_usd=min_usd,
                max_usd=max_usd,
                include_macro_benchmarks=False,
                include_cross_market=False,
                now_ts=eval_now_ts,
                delta_plan=delta_plan,
            )
        )
    if not is_pure_sre:
        context_items.extend(
            _format_macro_and_news_section(
                sensors,
                getattr(spec, "asset_scope", "all"),
                now_ts=eval_now_ts,
                delta_plan=delta_plan,
                include_cross_market=True,
                suppress_operator_note=op_note_rendered_in_s0,
                include_chart_view_hint=not stateless_headless,
            )
        )
    if not is_pure_sre and (prices_and_trends or microstructure):
        held_syms = {
            str(p.get("symbol") or "").strip().upper()
            for p in (portfolio_summary.get("tradable_positions") or ())
            if isinstance(p, dict)
            and p.get("symbol")
            and (
                (safe_nonneg_float(p.get("value_usd"), default=0.0) or 0.0) >= 2.0
                or (safe_nonneg_float(p.get("locked_base_qty"), default=0.0) or 0.0) > 0.0
            )
        }
        open_ord_syms = {
            str(o.get("symbol") or "").strip().upper()
            for o in (portfolio_summary.get("open_limit_orders") or ())
            if isinstance(o, dict) and o.get("symbol")
        }
        compact_illiquid_syms: set[str] = set()
        dust_cap_usd = max(min_usd, 10.0)
        for p in (portfolio_summary.get("tradable_positions") or ()):
            if not isinstance(p, dict) or not p.get("symbol"):
                continue
            p_sym_u = str(p.get("symbol") or "").strip().upper()
            if not p_sym_u or p_sym_u in open_ord_syms or p_sym_u in trigger_syms:
                continue
            val_u = safe_nonneg_float(p.get("value_usd"), default=0.0) or 0.0
            locked_b = safe_nonneg_float(p.get("locked_base_qty"), default=0.0) or 0.0
            locked_q = safe_nonneg_float(p.get("locked_quote_usd"), default=0.0) or 0.0
            eff_ms = safe_float(p.get("effective_max_sell_usd"), default=None)
            is_unexitable_dust = (
                0.0 < val_u < dust_cap_usd
                and locked_b <= 0.0
                and locked_q <= 0.0
                and (
                    bool(p.get("max_sell_below_min"))
                    or (eff_ms is not None and eff_ms <= 0.0)
                    or val_u < min_usd
                )
            )
            if not is_unexitable_dust:
                continue
            m_ent = microstructure.get(p_sym_u) or microstructure.get(str(p.get("symbol") or ""))
            if not isinstance(m_ent, dict):
                continue
            slip_2k = safe_float(m_ent.get("est_slip_2k_bps"), default=None)
            spr_bps = safe_float(m_ent.get("spread_bps"), default=None)
            if (slip_2k is not None and slip_2k >= 100.0) or (spr_bps is not None and spr_bps >= 50.0):
                compact_illiquid_syms.add(p_sym_u)
        context_items.extend(
            _format_unified_markets_and_bellwethers_sections(
                prices_and_trends,
                microstructure,
                now_ts=eval_now_ts,
                asset_scope=spec_scope_norm,
                compact_observe_only=True,
                active_symbols=active_obs_syms,
                held_symbols=held_syms,
                open_order_symbols=open_ord_syms,
                priority_symbols=trigger_syms,
                compact_illiquid_symbols=compact_illiquid_syms,
            )
        )
    if not is_pure_sre and focus_symbols:
        clean_syms = parse_symbol_list(focus_symbols)
        if clean_syms:
            context_items.append(
                f"\n### 5. TACTICAL PRIORITY SYMBOLS: {', '.join(clean_syms)}\n"
                f"- Trigger-only inspection (NOT a trade mandate): verify whether this short-horizon impulse reflects genuine multi-TF absorption/breakdown or transient noise across these symbols (and all live tradable {scope_spec.priority_universe_lbl}); default is HOLD unless 15m/1h flow + structure confirm."
            )

    context_str = "\n".join(context_items)
    tasks: List[str] = []
    schema: List[str] = []
    if spec.can_self_heal:
        sev_union = " | ".join(f'"{s}"' for s in DIAGNOSED_SEVERITIES)
        cat_union = " | ".join(f'"{c}"' for c in ALL_DIAGNOSED_CATEGORIES)
        act_union = " | ".join(f'"{a}"' for a in ALL_REPAIR_ACTIONS)
        cfg_list_str = ", ".join(AUDITED_CONFIG_FILES)
        tasks.extend([
            f"1. Audit functional system anomalies: fleet processes and modules (procs.conf), bot heartbeats, Linux OS resources (CPU load, RAM, disk), internet & VPN tunnel (wgpia0), configuration files ({cfg_list_str}), LLM model catalog availability (config.env vs agy models), and persistent unresolved errors in logs: explain the technical root cause of any bot exceptions, fail-closed blocks, stale heartbeats, OS/network/VPN issues, or configuration errors.",
            "2. Determine whether hung/errored bots or modules require restart (RESTART_BOT / RESTART_MODULE), whether the entire fleet or VPN/DNS/clock requires repair (RESTART_FLEET / RESTART_VPN / PIN_DNS / SYNC_CLOCK), or whether a critical unrecoverable Linux OS / kernel / system-wide hang requires a full machine reboot (REBOOT_SYSTEM).",
            "3. If a reproducible code bug or configuration error exists in the workspace, formulate an exact search_block and replace_block in `code_remediation` to fix the code or configuration file. Every `search_block` MUST match verbatim and uniquely (exactly 1 occurrence in `target_file`, with 3-5 surrounding context lines); keep patches minimal and targeted. Note: when AUTO_CONFIG_UPDATES or MISSING_CONFIGURED_MODELS are reported for config.env, auto_technical_repair updates config.env automatically via verified code_remediation so the next fleet hot-reload adopts the new models.",
        ])
        schema.extend([
            '  "summary": "1-2 sentence executive technical assessment of functional system, Linux OS, internet/VPN, configurations, and fleet health"',
            f'  "diagnosed_issues": [{{"severity": {sev_union}, '
            f'"category": {cat_union}, '
            '"description": "Short explanation", "root_cause": "Detailed technical root cause"}]',
            f'  "venue_actions": [{{"action": {act_union}, '
            '"venue": "fleet" | "system" | "binance" | "kraken" | "hyperliquid" | "t212", "symbol": "bot_or_module_name or SYSTEM", '
            '"order_id": "optional order id", "reason": "Why this technical repair or restart/reboot action is needed"}]',
            '  "code_remediation": {"has_fix": false, "target_file": "", "rationale": "", '
            '"search_block": "", "replace_block": ""}',
        ])
    else:
        schema.append(
            f'  "summary": "1-2 sentence concise English assessment of {scope_spec.summary_scope_lbl} posture and decisions"'
        )
    xs_min_profit_pct = gw_th["xstock_sell_min_profit_pct"]
    xs_min_drop_pct = gw_th["xstock_sell_min_target_drop_pct"]
    xs_min_conf = gw_th["xstock_sell_min_confidence"]
    xs_cd_h = gw_th["xstock_sell_cooldown_hours"]
    xs_crash_drop_pct = gw_th["xstock_sell_crash_min_target_drop_pct"]
    xs_crash_conf = gw_th["xstock_sell_crash_min_confidence"]
    ev_fee_mult = gw_th["target_ev_fee_mult"]
    min_tgt_rr = gw_th["min_target_rr"]
    max_hr_rep = gw_th["max_hourly_replaces_per_symbol"]
    rep_min_delta_pct = gw_th["replace_min_price_delta_pct"]
    mkt_min_conf = gw_th["market_min_confidence"]
    flip_cd_min = gw_th["flip_cooldown_min"]
    bot_flip_cd_min = gw_th["bot_flip_cooldown_min"]
    ann_pos52w = gw_th["annual_low_sell_pos52w_pct"]
    ann_min_conf = gw_th["annual_low_sell_min_confidence"]
    sc_cd_mode = gw_th["scorecard_cooldown_mode"]
    override_conf = gw_th["guard_override_min_confidence"]
    budget_nav_pct = gw_th["risk_budget_nav_pct"]
    sl_grace_min = gw_th["stop_loss_bot_entry_grace_min"]
    near_ttl_m, deep_cap_h = _default_crypto_ttl_params()
    crypto_exec_spec, crypto_compact_spec = _format_crypto_exec_clauses(
        market_min_conf=mkt_min_conf,
        near_ttl_min=near_ttl_m,
        deep_cap_h=deep_cap_h,
    )
    xs_target_lbl = "tokenized xStocks"
    xs_sell_guard_active = any(
        v > 0.0 for v in (xs_min_profit_pct, xs_min_drop_pct, xs_min_conf, xs_cd_h)
    )
    if spec.can_trade:
        target_desc, xs_target_lbl = _build_dynamic_target_desc(is_equities)
        xs_conf_sfx = f" `conf>={xs_min_conf:g}`" if xs_min_conf > 0 else ""
        xs_crash_sfx = (
            f", OR imminent crash `urgency=HIGH` `conf>={xs_crash_conf:g}` `target_px` >={xs_crash_drop_pct:g}% lower"
            if xs_crash_drop_pct > 0
            else ""
        )
        xs_cd_sfx = f"; {xs_cd_h:g}h cooldown" if xs_cd_h > 0 else ""
        if is_equities:
            xs_exception_sfx = ""
        elif xs_sell_guard_active:
            xs_exception_sfx = (
                f" (EXCEPTION: SELL-only Kraken {xs_target_lbl} = long-term `HOLD`, heavy manual rebuy fee; "
                f"sell rarely on >+{xs_min_profit_pct:g}% profit{xs_conf_sfx} + `target_px` >={xs_min_drop_pct:g}% lower{xs_crash_sfx}{xs_cd_sfx}; emailed)"
            )
        else:
            xs_exception_sfx = (
                f" (Kraken {xs_target_lbl}: SELL-only via API -- no automated BUY; owner gets emailed on SELL to rebuy manually)"
            )
        venue_schema = scope_spec.venue_schema
        venue_list_desc = scope_spec.venue_list_desc
        ex_sym = scope_spec.example_symbol
        half_max_usd = round(max_usd * 0.5)
        full_max_usd = round(max_usd)
        dip_flow_rule = (
            "   - CONTRARIAN DIP ACCUMULATION (SCALE-IN) & KINEMATICS: Weigh `kinematics(vel_90s/5m, acc_90s/5m, kalman_z)` (or fallback `vel_15m`/`acc_15m` on sparse feeds), `kalman_vel`, `bottom_6h` (when present), "
            "RTH CLV flow (`cvd_5m`/`cvd_15m`, `taker_ratio`), `spot_vol_1h` & `rvol_1h`, "
            "and `ob_proxy[yahoo_5m_vol_profile]` (`est_bid_zone`/`est_ask_zone` are synthetic 5m OHLCV proxies, NOT real L2 walls). "
            + _format_equity_entry_playbook_clauses(half_max_usd, full_max_usd, compact=False)
            if is_equities
            else (
                "   - CONTRARIAN DIP ACCUMULATION (SCALE-IN), KINEMATICS & ANTI-CHASE: Weigh `kinematics(vel_90s/5m, acc_90s/5m, kalman_z)`, `kalman_vel`, "
                "`bottom_6h`, `vs_btc`, `cvd_5m/15m`, `spot_cvd_15m` (`[real_spot]` vs `[est:ob+15m]`, no double-count with `ob_imbalance`), `rvol`, `taker_ratio`, L2 walls, & Section 2 `Price Watcher Alerts`. "
                + _format_crypto_entry_playbook_clauses(
                    half_max_usd, full_max_usd, compact=False
                )
            )
        )
        limit_exec_rule = (
            "   - SPOT 'LIMIT' EXECUTION (PASSIVE OR NEAR-SPOT): Submit `\"order_type\": \"LIMIT\"` (never MARKET) to control fill price and spread: "
            "passive `limit_price` near `vol_profile`/`session_vwap` for swings; explicit near-spot `limit_price` (`urgency:\"NORMAL\"`) for momentum; `limit_price: null` (`urgency:\"HIGH\"`) only for urgent defensive exits/reversals. "
            "Audit `open_limit_orders` (`Dist`, `Fill1h`), `last_cycle_execution_status`, and TCA `mk15m`/`mk1h`/`unf_miss1h`/`arr_bps`/`slip_bps`/`unfilled_off_bps` "
            "(when `unf_miss1h>+30bp` & `FR<50%`, place `limit_price` <=15-25bp from spot or cross on confirmed setups): "
            "re-anchor stale/far (`Fill1h<=5%` or `|Dist|>4%`) orders via `replace_open_orders: true` -- always re-evaluate R:R from the new `limit_price` (`\"CANCEL\"`+`cancel_order_ids` or `HOLD` instead of chasing into poor R:R); `'HOLD'` keeps resting orders. "
            "T212 limits are DAY-validity: unfilled orders expire at the RTH close (no overnight resting); near the close prefer crossing fills or re-plan for the next session.\n"
            if is_equities
            else (
                f"   - SPOT ADAPTIVE EXECUTION (HIGH-CONVICTION 'MARKET' & FEE-AWARE 'LIMIT' + TTL): Submit {crypto_exec_spec}; "
                "passive `LIMIT` (maker fee) rests at walls/BBO (`[agg_X]`). "
                "Audit `open_limit_orders` (`Dist`, `Fill1h`, `Note`; watch `[ob_stale]` when `ob_age > 30s`), `last_cycle_execution_status`, and TCA `mk15m`/`mk1h`/`unf_miss1h`/`arr_bps`/`unfilled_off_bps`: "
                "re-anchor stale/far (`|Dist|>4%`) orders via `replace_open_orders: true` -- always re-evaluate R:R from the new `limit_price` and do NOT chase BUY limits higher to front-run walls (`\"CANCEL\"`+`cancel_order_ids` or `HOLD` instead of chasing into poor R:R); `'HOLD'` keeps resting orders.\n"
            )
        )
        structure_macro_rule = (
            "   - STRUCTURE & CROSS-ASSET MACRO: Combine `vol_profile` (`POC`/`VAL`/`VAH`/`LVN`, `REAL_VOL` vs `TPO`), "
            "`session_vwap`, venue fees/spread/`limits`, and Section 2 macro "
            "(`SPY/QQQ/ES=F/NQ=F/VIX/DXY/US10Y`, `Futures_Lead`; note `delayed=`).\n"
            if is_equities
            else (
                "   - STRUCTURE, LIQUIDATIONS & CROSS-ASSET MACRO: Combine `vol_profile` (`POC`/`VAL`/`VAH`/`LVN`, `REAL_VOL` vs `TPO`; dist `(level-spot)/spot`), "
                "`realized_liq_15m`, `book_window` caps, venue fees/spread/`limits`, and Section 2 macro "
                "(`SPY/QQQ/ES=F/NQ=F/VIX/DXY/US10Y`, `Futures_Lead`, `IBIT`, `CB_Premium`, `BTC_DVOL/ETH_DVOL`, `BTC_Options`/`ETH_Options`; `Skew_25d`=Put-Call IV, >0 fear).\n"
            )
        )
        stale_data_rule = (
            "   - STALE TELEMETRY POLICY: on Section 0 `[stale]` live domains or `STALE_FROZEN` books, no new BUY entries or BUY-limit re-anchors on stale signals; HOLD or risk-reducing SELL/CANCEL only.\n"
        )
        read_access_clause = (
            ""
            if stateless_headless
            else (
                "   - FULL READ ACCESS TO `cachedb/` & `statedb/` (`mptrade` workspace): Read `cachedb/` (`cachedb/account/`), "
                "`statedb/orders/`, `logs/`, `providers.market_api`, and multi-year zoom via `verify_tools/chart_view.py`.\n"
            )
        )
        # AGENTS.md "AI Prompt = Judgment Only": mechanical guards the AI cannot override (replace-churn,
        # whipsaw count, daily BUY budget) live in code and stay out of the prompt; only judgment signals remain.
        # Crypto two-lane policy (order_guard.conf autonomous_trading_guard_override_min_confidence > 0): bots enter
        # and take profit, the AI owns stop-losses, order corrections and exceptional entries.
        crypto_lanes = bool(not is_equities and override_conf > 0.0)
        legacy_judgment_rules = (
            "   - ZERO PROFIT OR STRATEGY GUARDS (AI SURVIVAL BREAKERS ONLY): Maximize risk-adjusted net NAV (after fees). Deterministic order_guard gates "
            "(G_PROF, GO1, GT_*, G_QLIMIT*, GI_*, GLLM*) are BYPASSED on BUY & SELL \u2014 zero artificial cooldowns or dedup locks; parallel bots are advisory only. "
            "Active AI breakers (deterministic, enforced in code): flip cooldown (reclaim/edge bypass), whipsaw, replace-churn, daily BUY budget, EV/RR target floors. "
            + f"loss SELL @ `Pos52w<={ann_pos52w:g}%` (`spot>=low_52w`) -> `conf>={ann_min_conf:g}` & `urgency:\"HIGH\"`, "
            + (
                "48h `AI Decision Scorecard` BUY cooldown (ADVISORY: you MAY override on a confirmed reclaim = `bottom_6h(reclaim>0%)` "
                + ("or swept 52w low reclaimed + `rvol`>0" if is_equities else "or swept 52w low reclaimed + `rvol`/`spot_cvd_15m`>0")
                + "; re-enter near-BBO with reduced ATR-aware size, justify in `thesis`).\n"
                if sc_cd_mode == "advisory"
                else "48h `AI Decision Scorecard` BUY shadow cooldown.\n"
            )
            + "   - SUPERVISORY AUTHORITY TO AUDIT & REPAIR / REVERSE UNWANTED BOT OR FLEET TRADES (`by=BOT`/`by=MANUAL` vs `by=AI`): "
            "Audit interim bot/manual fills/orders independently. Pre-fill `CANCEL` is immediate via `\"decision\":\"CANCEL\"`+`cancel_order_ids:[...]` "
            f"(or `cancel_bot_open_orders:true`); do NOT sell minutes after a bot fill unless structure genuinely breaks down "
            f"(post-fill reversal `<{bot_flip_cd_min:g}m` after `by=BOT` requires net edge>=`flip_min_edge` or emergency SELL drop). When repair is warranted, submit "
            + (
                "`LIMIT` at live spot:\n"
                "     1) If a bot SOLD prematurely or when it should NOT have, submit corrective `BUY` `LIMIT` at live spot.\n"
                "     2) If a bot BOUGHT prematurely or when it should NOT have (breakdown), submit corrective `SELL` `LIMIT` at live spot.\n"
                if is_equities
                else (
                    "spot `LIMIT` right at live BBO (`best_bid` for BUY / `best_ask` for SELL):\n"
                    "     1) If a bot SOLD prematurely or when it should NOT have, submit corrective `BUY` `LIMIT` at `best_bid`.\n"
                    "     2) If a bot BOUGHT prematurely or when it should NOT have (breakdown), submit corrective `SELL` `LIMIT` at `best_ask`.\n"
                )
            )
            + "     3) `cancel_order_ids:[...]` cancels only listed IDs (standalone `CANCEL` targets AI/bot; `BUY`/`SELL` without it cancels same-side only; failed cancel aborts replace).\n"
            f"   - UNBIASED QUANTITATIVE FREEDOM & DYNAMIC POSITION SIZING: Decide freely WHEN/WHAT/HOW MUCH/WHICH venue ({venue_list_desc}). "
            f"Cost basis (`avg_cost`, `lifo_avg`, `open_lifo_lots`) is informational, NEVER a constraint on 2-way {'equities' if is_equities else 'pairs'}: avoid +2-3% micro-scalps in intact trends (trim 30-50% + hold runner; up to 100%/{max_usd:g} USD on swing extension or breakdown, even at breakeven or below cost basis){xs_exception_sfx}.\n"
            + dip_flow_rule
        )
        xs_rubric_sfx = "/xStock" if xs_sell_guard_active else ""
        if is_equities:
            conf_rubric = (
                f"`0.85-0.87`=valid, `0.88-0.91`=regime+structure+flow, `>={ann_min_conf:g}`=very sure "
                f"[Pos52w<={ann_pos52w:g}% loss SELL]"
            )
            judgment_block = _format_equity_supervisor_rules(
                annual_low_pos52w_pct=ann_pos52w,
                annual_low_min_conf=ann_min_conf,
                compact=False,
            )
            limit_px_hint = (
                "Set numeric `limit_price` for `LIMIT` (`null` only for `urgency:\"HIGH\"` defensive exits), "
                "plus numeric `invalidation_px`, `target_px`, optional `horizon_h` on BUY/SELL."
            )
        elif crypto_lanes:
            conf_rubric = (
                f"`0.85-0.87`=valid, `0.88-0.91`=regime+structure+flow, `>={override_conf:g}`=very sure "
                f"[BUY profit-gate override/freeing bot inventory{xs_rubric_sfx}]"
            )
            judgment_block = _format_crypto_supervisor_rules(
                override_conf=override_conf,
                budget_nav_pct=budget_nav_pct,
                sl_grace_min=sl_grace_min,
                annual_low_pos52w_pct=ann_pos52w,
                xs_exception_sfx=xs_exception_sfx,
                compact=False,
            )
            limit_px_hint = (
                "Set numeric `limit_price` for `LIMIT` (`null` only for `MARKET`), "
                "plus numeric `invalidation_px`, `target_px`, optional `horizon_h` on BUY/SELL."
            )
        else:
            conf_rubric = (
                f"`0.85-0.87`=valid, `0.88-0.91`=multi-TF+flow, `>=0.92`=extreme [MARKET{xs_rubric_sfx}/Pos52w<=20% loss SELL]"
            )
            judgment_block = legacy_judgment_rules
            limit_px_hint = (
                "Set numeric `limit_price` for `LIMIT` (`null` only for `MARKET`), "
                "plus numeric `invalidation_px`, `target_px`, optional `horizon_h` on BUY/SELL."
            )
        tasks.append(
            f"{len(tasks) + 1}. Formulate symmetric autonomous trading decisions across {target_desc}:\n"
            + read_access_clause
            + judgment_block
            + limit_exec_rule
            + structure_macro_rule
            + stale_data_rule
            + f"   - Emit one entry per actionable instrument in `market_trading_decisions` (`confidence >= {min_conf:g}`, `suggested_notional_usd` between {min_usd:g} and {max_usd:g} USD; "
            f"gateway clamps to free balance; `conf` rubric: {conf_rubric}), or a single `'HOLD'` entry. "
            + limit_px_hint
        )
        order_type_schema = '"LIMIT"' if is_equities else ('"LIMIT" | "MARKET"' if mkt_min_conf > 0.0 else '"LIMIT"')
        ttl_schema_field = "" if is_equities else '"ttl_min": null, '
        ex_limit_px = "150.5" if is_equities else "59200.0"
        schema.append(
            f'  "market_trading_decisions": [{{"decision": "BUY" | "SELL" | "CANCEL" | "HOLD", "symbol": {ex_sym}, '
            f'"venue": {venue_schema}, "order_type": {order_type_schema}, "limit_price": {ex_limit_px}, {ttl_schema_field}'
            f'"invalidation_px": null, "target_px": null, "horizon_h": null, '
            f'"replace_open_orders": false, "cancel_bot_open_orders": false, "cancel_order_ids": [], '
            f'"confidence": 0.90, "suggested_notional_usd": 1000.0, "urgency": "NORMAL" | "HIGH", "thesis": "concise English rationale"}}]'
        )

    unit_by_unit = scope_spec.unit_by_unit
    unit_tables = scope_spec.unit_tables
    ro_all_assets = scope_spec.ro_all_assets
    if compact_rules and not spec.can_self_heal:
        compact_conf_sfx = f" `conf>={xs_min_conf:g}`" if xs_min_conf > 0 else ""
        compact_crash_sfx = (
            f", OR imminent crash (`urgency=HIGH`, `conf>={xs_crash_conf:g}`, `target_px` >={xs_crash_drop_pct:g}% lower)"
            if xs_crash_drop_pct > 0
            else ""
        )
        compact_cd_sfx = f"; {xs_cd_h:g}h cooldown" if xs_cd_h > 0 else ""
        if is_equities:
            compact_xs_sfx = ""
        elif xs_sell_guard_active:
            compact_xs_sfx = (
                f"; SELL-only Kraken {xs_target_lbl}=HOLD: "
                f"sell rarely on >+{xs_min_profit_pct:g}% profit{compact_conf_sfx} + `target_px` >={xs_min_drop_pct:g}% lower{compact_crash_sfx}{compact_cd_sfx}"
            )
        else:
            compact_xs_sfx = f"; Kraken {xs_target_lbl}=SELL-only API (emailed on SELL for manual rebuy)"
        compact_exec_desc = (
            "spot DAY-validity LIMIT execution (unfilled expire at RTH close), active open-order management"
            if is_equities
            else crypto_compact_spec
        )
        surv_bits: List[str] = []
        surv_bits.append("flip(reclaim)/whipsaw/churn/EV-RR")
        if is_equities or override_conf <= 0.0:  # crypto lanes: a loss exit is the stop-loss lane, not confidence-gated
            surv_bits.append(f"Pos52w<={ann_pos52w:g}%-loss-SELL(conf>={ann_min_conf:g}+HIGH)")
        surv_bits.append("scorecard")
        compact_surv = ", ".join(surv_bits)
        compact_half_usd = round(max_usd * 0.5)
        compact_full_usd = round(max_usd)
        compact_lanes = bool(not is_equities and override_conf > 0.0)
        compact_entry_bullet = (
            _format_equity_supervisor_rules(
                annual_low_pos52w_pct=ann_pos52w,
                annual_low_min_conf=ann_min_conf,
                compact=True,
            )
            if is_equities
            else (
                _format_crypto_supervisor_rules(
                    override_conf=override_conf,
                    budget_nav_pct=budget_nav_pct,
                    sl_grace_min=sl_grace_min,
                    annual_low_pos52w_pct=ann_pos52w,
                    xs_exception_sfx="",
                    compact=True,
                )
                if compact_lanes
                else _format_crypto_entry_playbook_clauses(compact_half_usd, compact_full_usd, compact=True)
            )
        )
        compact_gate_policy = (
            "t212_bot observe-only (no bot profit/trend gates); AI survival breakers active"
            if is_equities
            else (
                f"bots' profit+trend gates apply to your orders, `conf>={override_conf:g}` lifts only the profit gate; AI survival breakers active"
                if compact_lanes
                else "no order_guard gates; AI survival breakers active"
            )
        )
        compact_read_access_sfx = (
            ""
            if stateless_headless
            else ", `mptrade` read access to `cachedb/`, `statedb/`, `logs/` & `verify_tools/chart_view.py`"
        )
        compact_chat_line = (
            ""
            if stateless_headless
            else "- Honor user chat overrides for their stated scope.\n"
        )
        compact_hold_chat_sfx = "" if stateless_headless else "/chat"
        compact_prefix = (
            ("STATELESS CONTINUATION TURN:\n" if stateless_headless else "CONTINUATION TURN (THREAD POLICY):\n")
            + f"- Thread: {compact_exec_desc}, `by=BOT`/`by=AI`{compact_read_access_sfx}; "
            f"{compact_gate_policy}: {compact_surv}; `conf>={min_conf:g}`, {min_usd:g}-{max_usd:g} USD{compact_xs_sfx}; "
            "re-evaluate R:R from new `limit_price` on replace (`CANCEL`+`cancel_order_ids` or `HOLD` instead of chasing into poor R:R).\n"
            + compact_entry_bullet
            + "- Stale feeds (`[stale]`/`STALE_FROZEN`): no new BUY; HOLD or risk-reducing SELL/CANCEL only.\n"
            + compact_chat_line
            + "- TWO parts: "
            f"1) Concise Markdown in **Romanian** (`### \u23f1\ufe0f Raport Execu\u021bie [YYYY-MM-DD HH:MM:SS EET]`): "
            f"routine `HOLD` (no action/Sec 5{compact_hold_chat_sfx}): 2-3 bullets (NAV+cash, pulse, HOLD); else concise {unit_by_unit} breakdown. "
            "2) Fenced ```json``` (concise English in `summary`/`thesis`):\n"
            "```json\n{\n" + ",\n".join(schema) + "\n}\n```\n\n"
            "LIVE TELEMETRY SNAPSHOT:\n"
        )
        return compact_prefix + context_str

    if spec.can_self_heal:
        role_intro = (
            "You are the Lead SRE and Autonomous Technical Repair Supervisor for MPTrade.\n"
            "Your STRICT mandate is solely to detect functional system anomalies (bots, fleet modules, heartbeats), "
            "Linux OS resource issues, internet & VPN (wgpia0) connectivity failures, configuration errors, and "
            "persistent unresolved errors in logs, and to remediate them by patching code or configurations and "
            "restarting/rebooting bots, modules, the trading fleet, VPN/DNS, or the entire Linux system.\n"
            "Do NOT analyze or report on market prices, trends/slopes, macro sentiment, portfolio balances, or active trading positions.\n\n"
            "Perform an executive technical diagnostic and self-healing audit based on the live telemetry snapshot below:\n"
            + "\n".join(tasks)
            + "\n\n"
        )
        tool_rule = (
            "- If you diagnose a reproducible code bug or configuration error and need to verify exact lines before proposing `code_remediation`, "
            "you MAY read the target file in the workspace so `search_block` matches verbatim. "
            "Do NOT edit or modify workspace files directly with tools; propose all fixes exclusively in `code_remediation`.\n"
        )
        report_format_rule = (
            "- Format your response in TWO parts so this thread stays cleanly readable in the Web UI:\n"
            "  1) A concise, well-structured Markdown report in **Romanian** strictly covering technical & SRE health "
            "with the cycle timestamp in the main header (e.g. `### \U0001f6e0\ufe0f Raport Audit Sistem [YYYY-MM-DD HH:MM:SS EET]`) "
            "(bullet points for: Starea Flotei, Bo\u021bilor, Sistemului Linux & VPN (wgpia0) & Loguri, "
            "Conectivitate Internet & Audit Configura\u021bii, Erori Persistente Nerezolvate, \u0219i "
            "Ac\u021biuni de Remediere Cod/Config & Reboot Bo\u021bi/Module/Flot\u0103/Sistem). "
            "NU analiza \u0219i NU men\u021biona pre\u021buri de pia\u021b\u0103, pante, portofoliu, solduri sau pozi\u021bii active!\n"
        )
        rules_header = (
            "INTERACTIVE THREAD RULES:\n"
            "- Honor any earlier user instructions, targets, overrides, or questions in this thread with top priority.\n"
        )
    else:
        role_intro = (
            "You are the Quantitative Autonomous Portfolio Manager and Trade Executor for MPTrade.\n"
            "Evaluate the telemetry snapshot below and formulate autonomous BUY/SELL trading decisions:\n"
            + "\n".join(tasks)
            + "\n\n"
        )
        if stateless_headless:
            rules_header = (
                "STATELESS DECISION RULES:\n"
                "- Base decisions strictly on the live telemetry snapshot and `[TOPIC MEMORY]`; "
                "you have NO shell, filesystem, or workspace tools.\n"
            )
            tool_rule = "- Focus strictly on market telemetry, portfolio management, and BUY/SELL execution.\n"
            report_format_rule = (
                "- Format your response in TWO parts:\n"
                "  1) Concise Markdown in **Romanian** (`### \u23f1\ufe0f Raport Execu\u021bie [YYYY-MM-DD HH:MM:SS EET]`):\n"
                "     - Routine pure `HOLD` (no action, no Section 5 priority): keep ULTRA-COMPACT (2-3 short bullet lines max: "
                f"NAV + free cash, market pulse, HOLD rationale; omit {unit_tables}).\n"
                "     - Otherwise: concise bullet points for: "
                f"Pia\u021ba Live & Pante ({ro_all_assets}), Portofoliu/Pozi\u021bii Active, Decizia AI.\n"
            )
        else:
            rules_header = (
                "INTERACTIVE THREAD RULES:\n"
                "- Honor any earlier user instructions, targets, overrides, or questions in this thread with top priority.\n"
            )
            tool_rule = "- Keep this thread focused on market analysis, portfolio management, and BUY/SELL execution.\n"
            report_format_rule = (
                "- Format your response in TWO parts:\n"
                "  1) Concise Markdown in **Romanian** (`### \u23f1\ufe0f Raport Execu\u021bie [YYYY-MM-DD HH:MM:SS EET]`):\n"
                "     - Routine pure `HOLD` (no action, no Section 5 priority, no user chat): keep ULTRA-COMPACT (2-3 short bullet lines max: "
                f"NAV + free cash, market pulse, HOLD rationale; omit {unit_tables}).\n"
                "     - Otherwise: concise bullet points for: "
                f"Pia\u021ba Live & Pante ({ro_all_assets}), Portofoliu/Pozi\u021bii Active, Decizia AI / R\u0103spuns chat.\n"
            )

    json_lang_note = "" if spec.can_self_heal else " (concise English in `summary`/`thesis`)"
    static_prefix = (
        role_intro
        + rules_header
        + tool_rule
        + report_format_rule
        + f"  2) At the very end, a single fenced ```json ... ``` block matching this exact schema{json_lang_note}:\n"
        "```json\n{\n" + ",\n".join(schema) + "\n}\n```\n\n"
        "LIVE TELEMETRY SNAPSHOT:\n"
    )
    return static_prefix + context_str

