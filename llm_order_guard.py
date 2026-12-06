"""LLM Pre-Trade Order Guard Coordinator (GLLM1, GLLM2, GLLM3).

Single symmetric coordinator for all LLM-powered trading guards:
- GLLM1 (LLMHighStakeGuardSpec / llm_high_stake):
    Real-time pre-trade LLM validation (HighStakeGuard >= 700 USD & PostStopReentryGuard).
    Sub-700 USD orders pass with 0 ms latency (zero overhead).
- GLLM2 (LLMSentimentGuardSpec / llm_sentiment):
    3h periodic LLM Macro Sentiment Advisor evaluation (sentiment_eval.json:
    Fear & Greed, Market Breadth, Crypto News).
- GLLM3 (LLMGeopoliticalGuardSpec / llm_geopolitical):
    4.5h periodic LLM Geopolitical & Energy Black Swan shock shield (geopolitical_eval.json:
    CRITICAL_SHOCK -> BUY veto, ELEVATED -> 50% BUY downscale, NORMAL -> 0 ms pass).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional, Tuple

from botcore import (
    _parse_bool_flag,
    check_cooldown_gate,
    clean_scalar_str,
    clean_scale,
    clean_upper_scalar,
    first_pos_float,
    format_notify_price,
    normalize_epoch_sec,
    normalize_side,
    obj_attr,
    resolve_now_ts,
    resolve_order_notional,
    safe_pos_float,
    topic_spec,
)
import cachepaths as _cachepaths
from cachepaths import clean_symbol_key
from guard_hierarchy import (
    GUARD_REGISTRY,
    _is_valid_regime_context,
    _load_margins,
    is_intelligence_master_off,
    make_intel_cache_key,
    merge_guard_scale,
    preflight_intelligence_guard_entry,
    resolve_high_stake_min_notional_usd,
    set_regime_context_attrs,
    validate_guard_mode_cfg,
)
from instrument_registry import is_equity_or_tokenized_symbol
from intelligence.internal.guards.guard_decision import (
    BrakeAction,
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
    tag_defer_wait_reason,
    unpack_guard_decision,
)
import intelligence.macro.geopolitical_analyzer as _geo_analyzer
import intelligence.macro.geopolitical_guard as _geo_guard
import intelligence.macro_sentiment_ssot as _mss
import intelligence.sentiment.collectors.macro_telemetry_collector as _mtc
import intelligence.sentiment.guards.high_stake_guard as _high_stake_guard
import notify_engine.ntfyapi as _ntfyapi

logger = logging.getLogger("llm_order_guard")

_LLM_SHADOW_NOTIFY_COOLDOWN: Dict[Tuple[str, str], float] = {}
_GEO_SHADOW_NOTIFY_COOLDOWN: Dict[Tuple[str, str], float] = {}
_HIGH_STAKE_REASON_PREFIX_RE = re.compile(
    r"^(?:Gemini|LLM) (?:vetoed|approved|downscaled) high-stake (?:BUY|SELL):\s*"
)


# ============================================================================
# GLLM1: Live Pre-Trade High-Stake LLM Guard (>= 700 USD)
# ============================================================================

def _get_cached_gemini_field(
    regime_context: Any,
    valid_context: bool,
    cache_key: Tuple[Any, ...],
    entry_for_key: Dict[str, Any],
    entry_field: str,
    context_attr: str,
) -> Any:
    if entry_field in entry_for_key:
        return entry_for_key.get(entry_field)
    if valid_context and getattr(regime_context, "_gemini_decision_key", cache_key) == cache_key:
        return getattr(regime_context, context_attr, None)
    return None


def evaluate_high_stake_order_guard(
    *,
    symbol: str,
    side: str,
    price: float,
    qty: Optional[float],
    computed_notional: Optional[float],
    regime_context: Any,
    valid_context: bool,
    cache_key: Tuple[Any, ...],
    margins: Dict[str, Any],
    bypassed: set[str],
    now: Optional[float] = None,
    dur_sec: Optional[float] = None,
    fallback_notional: Optional[float] = None,
    notify_on_eval: bool = True,
) -> Tuple[bool, str, float]:
    """SSOT evaluator for HighStakeGuard (GLLM1) across both initial and cached-context re-evaluations."""
    side = normalize_side(side)
    if side not in ("BUY", "SELL"):
        return True, "not_supported_side", 1.0

    if is_intelligence_master_off(margins):
        return True, "ok", 1.0

    skip_llm = GUARD_REGISTRY["GLLM1"].is_bypassed(bypassed) or _high_stake_guard.is_llm_guard_exempt()
    llm_mode = validate_guard_mode_cfg(margins["llm_guard_mode"], "llm_guard_mode")
    if skip_llm or llm_mode == "off":
        return True, "ok", 1.0

    min_notional = resolve_high_stake_min_notional_usd(margins, side=side, require_key=True)
    comp_notional = safe_pos_float(computed_notional, 0.0)
    if comp_notional <= 0.0 or comp_notional < min_notional:
        return True, "ok", 1.0
    computed_notional = comp_notional

    decisions_map = getattr(regime_context, "_intelligence_decisions_by_key", None) if valid_context else None
    raw_entry = decisions_map.get(cache_key) if isinstance(decisions_map, dict) else None
    entry_for_key = raw_entry if isinstance(raw_entry, dict) else {}
    prev_notional = _get_cached_gemini_field(
        regime_context, valid_context, cache_key, entry_for_key,
        "gemini_notional", "_gemini_evaluated_notional",
    )
    if prev_notional is None and fallback_notional is not None and not (isinstance(decisions_map, dict) and cache_key in decisions_map):
        prev_notional = fallback_notional

    prev_notional_f = safe_pos_float(prev_notional, -1.0)
    prev_notional = prev_notional_f if prev_notional_f > 0.0 else None

    notional_jump = (
        prev_notional is not None
        and (computed_notional - prev_notional) / max(prev_notional, 1.0) > _high_stake_guard.HIGH_STAKE_NOTIONAL_JUMP_RATIO
    )
    if prev_notional is None or prev_notional < min_notional or notional_jump:
        ctx_usable = valid_context or isinstance(regime_context, dict)
        if dur_sec is None and ctx_usable:
            dur_sec = first_pos_float(
                obj_attr(regime_context, "trend_duration_seconds"),
                obj_attr(regime_context, "resolved_duration_sec"),
                default=None,
            )
        timeout_sec = safe_pos_float(margins.get("llm_timeout_sec"), topic_spec("guard_high_stake").default_timeout_sec)
        fallback = (clean_scalar_str(margins.get("llm_fallback")) or "allow").lower()
        llm_guard = _high_stake_guard.HighStakeGuard(
            min_notional_eur=min_notional,
            min_notional_usd=min_notional,
            timeout_sec=timeout_sec,
            fallback_action=fallback,
        )
        g_dec = llm_guard.check(
            symbol, side, price, qty if qty is not None else 1.0,
            notional_eur=computed_notional,
            regime_context=regime_context if ctx_usable else None,
            dur_sec=dur_sec,
            now=now,
        )
        g_allowed_bool, g_brake, g_scale, g_reason_str = unpack_guard_decision(
            g_dec, default_reason="high_stake_guard"
        )
        g_meta = obj_attr(g_dec, "metadata", None)
        g_meta = g_meta if isinstance(g_meta, dict) else {}
        eval_notional = safe_pos_float(g_meta.get("evaluated_notional_eur"), computed_notional)
        is_cache_hit = bool(_parse_bool_flag(g_meta.get("cache_hit"), False))
        is_transient_fallback = bool(
            _parse_bool_flag(g_meta.get("llm_timeout_fallback"), False)
            or g_meta.get("telemetry_unavailable_reason")
            or str(g_reason_str or "").startswith(
                ("llm_query_timeout_", "telemetry_unavailable", "telemetry_stale")
            )
        )
        if valid_context and not is_transient_fallback:
            try:
                cached_reason = tag_defer_wait_reason(g_brake, g_reason_str) if not g_allowed_bool else g_reason_str
                g_tuple = (g_allowed_bool, cached_reason, g_scale)
                if not isinstance(decisions_map, dict):
                    decisions_map = {}
                raw_entry_cur = decisions_map.get(cache_key)
                entry = dict(raw_entry_cur) if isinstance(raw_entry_cur, dict) else {}
                entry["gemini_notional"] = eval_notional
                entry["gemini_decision"] = g_tuple
                decisions_map[cache_key] = entry
                set_regime_context_attrs(
                    regime_context,
                    _intelligence_decisions_by_key=decisions_map,
                    _gemini_decision_key=cache_key,
                    _gemini_evaluated_notional=eval_notional,
                    _gemini_decision=g_tuple,
                )
            except Exception:
                pass

        ccy_sym = "\u20ac" if _cachepaths.is_eur_pair(symbol) else "$"
        do_notify = _parse_bool_flag(notify_on_eval, True)
        if not is_cache_hit and (do_notify or not g_allowed_bool or g_brake == BrakeAction.DOWNSCALE_QTY):
            prefix = "[LLM_GUARD_SHADOW]" if llm_mode == "shadow" else "[LLM_GUARD_ENFORCE]"
            print(
                f"{prefix} {side} {symbol} {ccy_sym}{computed_notional:.2f}: {g_reason_str} "
                f"(brake={g_brake}, suggested_scale={g_scale})"
            )

        if not is_cache_hit and do_notify and check_cooldown_gate(_LLM_SHADOW_NOTIFY_COOLDOWN, (clean_symbol_key(symbol), side), resolve_now_ts(now)):
            try:
                hs_tag = topic_spec("guard_high_stake").bracket_tag
                scale_pct = round(g_scale * 100)
                if not g_allowed_bool:
                    g_title = f"\U0001f6e1 {hs_tag} BLOCK {side} {symbol}"
                elif g_brake == BrakeAction.DOWNSCALE_QTY:
                    g_title = f"\U0001f6e1 {hs_tag} SCALE {scale_pct}% {side} {symbol}"
                else:
                    g_title = f"\U0001f9ed {hs_tag} ACCEPT {side} {symbol}"

                meta_reason = clean_scalar_str(g_meta.get("gemini_reason"))
                clean_reason = (meta_reason or _HIGH_STAKE_REASON_PREFIX_RE.sub(
                    "",
                    str(g_reason_str or ""),
                )).strip()

                px_clean = safe_pos_float(price, 0.0)
                qty_clean = safe_pos_float(qty, 0.0)
                price_str = f"{ccy_sym}{format_notify_price(px_clean)}" if px_clean > 0.0 else ""
                qty_str = f"{qty_clean:g} " if qty_clean > 0.0 else ""
                order_header = f"Order: {side} {qty_str}{symbol}" + (f" @ {price_str}" if price_str else "")
                order_header += f" \u00b7 {ccy_sym}{computed_notional:,.0f} (Scale: {scale_pct}%)"
                _ntfyapi.notify(title=g_title, body=f"{order_header}\n{clean_reason}", source="order_guard", symbol=symbol)
            except Exception:
                pass

        if llm_mode == "enforce":
            if not g_allowed_bool or g_scale <= 0.0:
                return False, tag_defer_wait_reason(g_brake, g_reason_str), 0.0
            if g_scale < 1.0:
                return True, g_reason_str, g_scale
        return True, "ok", 1.0

    cached_g_dec = _get_cached_gemini_field(
        regime_context, valid_context, cache_key, entry_for_key,
        "gemini_decision", "_gemini_decision",
    )
    if isinstance(cached_g_dec, (tuple, list)) and len(cached_g_dec) == 3 and llm_mode == "enforce":
        g_allowed, g_reason, raw_g_scale = cached_g_dec
        g_scale = clean_scale(raw_g_scale, default=1.0, allow_percent=True)
        reason_clean = clean_scalar_str(g_reason) or "high_stake_guard"
        if not _parse_bool_flag(g_allowed, True) or g_scale <= 0.0:
            return False, reason_clean, 0.0
        if g_scale < 1.0:
            return True, reason_clean, g_scale
    return True, "ok", 1.0


# ============================================================================
# GLLM3: Geopolitical & Energy Crisis Shock Guard (4.5h LLM Assessment)
# ============================================================================

def check_geopolitical_order_guards(
    symbol: str,
    side: str,
    *,
    margins: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
    bypass_guards: Optional[set[str]] = None,
) -> Tuple[bool, str, float]:
    """Evaluate pre-trade orders against published geopolitical threat assessment (GLLM3)."""
    early, order_side, m, _bypassed = preflight_intelligence_guard_entry(
        side,
        margins=margins,
        load_margins_fn=_load_margins,
        bypass_guards=bypass_guards,
        guard_code="GLLM3",
        guard_bypass_reason="ok",
        allowed_sides=("BUY",),
        unsupported_side_reason="not_buy_side",
    )
    if early is not None:
        return early

    geo_mode = validate_guard_mode_cfg(m["geopolitical_guard_mode"], "geopolitical_guard_mode")
    if geo_mode == "off":
        return True, "geopolitical_guard_off", 1.0

    shadow_notify = _parse_bool_flag(m.get("shadow_notify"), False)

    try:
        analyzer = _geo_analyzer.GeopoliticalThreatAnalyzer(start_sync=False)
        cached_geo = getattr(analyzer, "_cached_assessment", None)
        if cached_geo is not None:
            now_ts = resolve_now_ts(now)
            geo_ts = normalize_epoch_sec(obj_attr(cached_geo, "ts", None), allow_iso=True) or 0.0
            if geo_ts > now_ts + 60.0:
                return True, "geopolitical_cache_future_ts", 1.0
            geo_level = clean_upper_scalar(obj_attr(cached_geo, "threat_level", "NORMAL")) or "NORMAL"
            market_absorbed = False
            if geo_level == "ELEVATED" and geo_ts > 0.0 and (now_ts - geo_ts) >= 1800.0:
                try:
                    cdir = (
                        analyzer._effective_cache_dir()
                        if hasattr(analyzer, "_effective_cache_dir")
                        else _cachepaths.get_cachedb_dir()
                    )
                    sa_data, _ = _mss.read_first_cached_dict(cdir, "sentiment_advisor_files", "sentiment_eval.json")
                    if isinstance(sa_data, dict):
                        sa_ts = normalize_epoch_sec(sa_data.get("ts"), allow_iso=True) or 0.0
                        sa_action = (
                            clean_upper_scalar(sa_data.get("recommended_action"))
                            or clean_upper_scalar(sa_data.get("recommended_posture"))
                            or ""
                        )
                        if (
                            sa_ts > 0.0
                            and 0.0 <= (now_ts - sa_ts) <= 7200.0
                            and (clean_upper_scalar(sa_data.get("market_bias")) or "") != "BEARISH"
                            and sa_action == "ACCUMULATE"
                        ):
                            market_absorbed = True
                    if not market_absorbed:
                        mb_data = _mtc.load_cached_macro_benchmarks(cdir)
                        mb_ts = (
                            (normalize_epoch_sec(mb_data.get("ts"), allow_iso=True) or 0.0)
                            if isinstance(mb_data, dict)
                            else 0.0
                        )
                        if isinstance(mb_data, dict) and mb_ts > 0.0 and 0.0 <= (now_ts - mb_ts) <= 1800.0:
                            ca_reg = clean_upper_scalar(mb_data.get("cross_asset_regime")) or ""
                            target_decouple = (
                                "EQUITY_BULLISH_DECOUPLING"
                                if is_equity_or_tokenized_symbol(symbol)
                                else "CRYPTO_BULLISH_DECOUPLING"
                            )
                            if ca_reg in ("COUPLED_RISK_ON", target_decouple):
                                market_absorbed = True
                except Exception:
                    market_absorbed = False
            geo_dec = _geo_guard.GeopoliticalShockGuard().check(
                symbol, order_side, cached_geo, market_absorbed=market_absorbed
            )
            geo_allowed, geo_brake, geo_scale, geo_reason = unpack_guard_decision(
                geo_dec, default_reason="geopolitical_guard"
            )
            if market_absorbed and geo_allowed and geo_scale >= 1.0 and geo_brake != BrakeAction.DOWNSCALE_QTY:
                return True, geo_reason, 1.0
            if not geo_allowed or geo_brake == BrakeAction.DOWNSCALE_QTY or geo_scale < 1.0:
                prefix = "[GEOPOLITICAL_GUARD_SHADOW]" if geo_mode == "shadow" else "[GEOPOLITICAL_GUARD_ENFORCE]"
                print(f"{prefix} {order_side} {symbol}: {geo_reason} (brake={geo_brake}, suggested_scale={geo_scale})")
                if (
                    geo_mode == "shadow"
                    and shadow_notify
                    and check_cooldown_gate(_GEO_SHADOW_NOTIFY_COOLDOWN, (clean_symbol_key(symbol), order_side), now_ts)
                ):
                    try:
                        geo_tag = topic_spec("macro_geopolitical").bracket_tag
                        scale_pct = round(geo_scale * 100)
                        geo_title = (
                            f"\U0001f6d1 {geo_tag} BLOCK {order_side} {symbol}"
                            if not geo_allowed or geo_scale <= 0.0
                            else f"\U0001f6e1 {geo_tag} SCALE {scale_pct}% {order_side} {symbol}"
                        )
                        clean_summary = obj_attr(cached_geo, "summary") or geo_reason
                        if "(" in geo_reason and geo_reason.endswith(")"):
                            clean_summary = geo_reason.split("(", 1)[1].rstrip(")")
                        raw_tl = obj_attr(cached_geo, "threat_level", "UNKNOWN")
                        raw_rs = clean_scale(obj_attr(cached_geo, "risk_score", 0.0), default=0.0, allow_percent=True)
                        _ntfyapi.notify(
                            title=geo_title,
                            body=f"Threat: {raw_tl} (Risk: {raw_rs:.2f}, Scale: {scale_pct}%)\n{clean_summary}",
                            source="macro_shadow",
                            symbol=symbol,
                        )
                    except Exception:
                        pass
                if geo_mode == "enforce":
                    if not geo_allowed or geo_scale <= 0.0:
                        return False, tag_defer_wait_reason(geo_brake, geo_reason), 0.0
                    return True, geo_reason, geo_scale
    except Exception as e:
        logger.debug("Geopolitical guard evaluation exception: %s", e)

    return True, "ok", 1.0


def evaluate_and_merge_high_stake_guard(
    effective_scale: float,
    active_reason: str,
    **kwargs: Any,
) -> Tuple[bool, str, float]:
    """Evaluate HighStakeGuard (GLLM1) and merge its scale into ``(effective_scale, active_reason)``."""
    hs_ok, hs_reason, hs_scale = evaluate_high_stake_order_guard(**kwargs)
    if not hs_ok:
        return False, hs_reason, 0.0
    eff_scale, act_reason = merge_guard_scale(effective_scale, active_reason, hs_scale, hs_reason)
    return True, act_reason, eff_scale


# ============================================================================
# Unified LLM Order Guards Coordinator (GLLM1 + GLLM2 + GLLM3)
# ============================================================================

def check_llm_order_guards(
    provider: Optional[str],
    symbol: str,
    order_type: str,
    price: float,
    *,
    qty: Optional[float] = None,
    notional_eur: Optional[float] = None,
    regime_context: Any = None,
    margins: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
    bypass_guards: Optional[set[str]] = None,
) -> Tuple[bool, str, float]:
    """Evaluate LLM pre-trade guards (GLLM1 High-Stake, GLLM2 Sentiment Advisor, GLLM3 Geopolitical Shock).

    Returns:
        (allowed: bool, reason: str, suggested_scale: float)
    """
    early, side, m, bypassed = preflight_intelligence_guard_entry(
        order_type, margins=margins, load_margins_fn=_load_margins, bypass_guards=bypass_guards
    )
    if early is not None:
        return early

    effective_scale, active_reason = 1.0, "ok"
    computed_notional = resolve_order_notional(notional_eur, price, qty, default=0.0) or 0.0

    # 1. GLLM1: High-Stake LLM Pre-Trade Guard (symmetric for BUY & SELL >= high_stake_min_notional_usd)
    has_id = bool(getattr(regime_context, "symbol", None) and getattr(regime_context, "provider", None))
    valid_context = bool(
        hasattr(regime_context, "__dict__")
        and _is_valid_regime_context(
            regime_context,
            symbol,
            provider,
            margins=m,
            now=now,
            require_identity=has_id,
            default_max_age=300.0,
        )
    )
    intel_cache_key = make_intel_cache_key(side, bypassed)
    hs_ok, active_reason, effective_scale = evaluate_and_merge_high_stake_guard(
        effective_scale,
        active_reason,
        symbol=symbol,
        side=side,
        price=price,
        qty=qty,
        computed_notional=computed_notional,
        regime_context=regime_context,
        valid_context=valid_context,
        cache_key=intel_cache_key,
        margins=m,
        bypassed=bypassed,
        now=now,
        notify_on_eval=True,
    )
    if not hs_ok:
        return False, active_reason, 0.0

    # 2. GLLM3: Geopolitical & Energy Shock Guard
    skip_geo = GUARD_REGISTRY["GLLM3"].is_bypassed(bypassed)
    if not skip_geo:
        geo_ok, geo_reason, geo_scale = check_geopolitical_order_guards(
            symbol=symbol,
            side=side,
            margins=m,
            now=now,
        )
        if not geo_ok:
            return False, geo_reason, 0.0
        effective_scale, active_reason = merge_guard_scale(effective_scale, active_reason, geo_scale, geo_reason)

    return True, active_reason if effective_scale < 1.0 else "ok", effective_scale




class LLMOrderGuardsEvaluator(OrderGuardEvaluatorBase):
    """Concrete evaluator (Level 3) for LLM & Macro pre-trade guards (GLLM1 High-Stake, GLLM3 Geopolitical Shock)."""

    cls_name = "LLMOrderGuardsEvaluator"
    GUARD_ID = "llm_order_guards"

    def evaluate(
        self,
        provider: Optional[str],
        symbol: str,
        order_type: str,
        price: float,
        *,
        qty: Optional[float] = None,
        notional_eur: Optional[float] = None,
        regime_context: Any = None,
        margins: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None,
        bypass_guards: Optional[set[str]] = None,
    ) -> Tuple[bool, str, float]:
        return check_llm_order_guards(
            provider,
            symbol,
            order_type,
            price,
            qty=qty,
            notional_eur=notional_eur,
            regime_context=regime_context,
            margins=margins,
            now=now,
            bypass_guards=bypass_guards,
        )


OrderGuardEvaluatorFactory.register(LLMOrderGuardsEvaluator.GUARD_ID, LLMOrderGuardsEvaluator)
