"""Pure stateless 3-tier Bitcoin on-chain exchange-flow, stablecoin & valuation evaluator.

Strictly pure (zero network, zero disk I/O, zero implicit clock calls):
all evaluations depend solely on ``(collect_doc, cfg, now_ts)`` for live/replay parity.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import statistics
from typing import Any, Dict, Mapping, Tuple

from botcore import (
    LazyPluginRegistryFactory,
    _parse_bool_flag,
    clean_scale,
    is_cache_fresh,
    safe_float,
    safe_int,
    safe_nonneg_float,
)


def _clamp_score(val: float) -> float:
    parsed = safe_float(val, default=None)
    eff = 50.0 if parsed is None else parsed
    return round(max(0.0, min(100.0, eff)), 2)


# A feed whose newest reading is older than this has stalled upstream: its signal is dropped (fail-open).
_UPSTREAM_STALL_SEC = 72.0 * 3600.0


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(safe_float(ts, 0.0) or 0.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True, slots=True)
class OnChainFlowConfig:
    """Declarative SSOT parameters loaded fail-fast from macro_intelligence.conf [onchain_flow]."""

    coinmetrics_asset_metrics_url: str
    coinmetrics_asset: str
    coinmetrics_metrics: Tuple[str, ...]
    defillama_stablecoins_url: str
    http_timeout_sec: float
    daily_flow_lookback_days: int
    interval_sec: float
    max_stale_sec: float
    clean_min_days: int
    trailing_days: int
    zscore_cap: float
    zscore_slope: float
    favorable_z: float
    mad_outlier_z: float
    stable_d24h_strong_usd: float
    stable_d7d_strong_usd: float
    mvrv_overheated: float
    mvrv_undervalued: float
    weights: Dict[str, float]
    risk_low_max: float
    risk_moderate_max: float
    risk_elevated_max: float
    risk_high_max: float
    stale_fail_safe_scale: float
    min_confidence_full_scale: float
    inflow_elevated_z: float = 1.0
    inflow_high_z: float = 2.0
    inflow_elevated_scale: float = 0.50
    inflow_high_scale: float = 0.50


@dataclass(frozen=True, slots=True)
class PillarScore:
    pillar_name: str
    score: float
    state: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    flags: Tuple[str, ...] = ()
    reasons: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pillar_name": self.pillar_name,
            "score": self.score,
            "state": self.state,
            "metrics": dict(self.metrics),
            "flags": list(self.flags),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class OnChainFlowEvalSnapshot:
    """Canonical pure-evaluator output persisted to cachedb/telemetry/onchain_flow_eval.json."""

    schema_version: str
    ts: float
    evaluated_utc: str
    source_collected_ts: float
    asset: str
    btc_price_usd: float | None
    composite_score: float
    risk_level: str
    regime: str
    action_bias: str
    max_position_multiplier: float
    confidence: float
    is_stale: bool
    staleness_sec: int
    exchange_flow_state: str
    exchange_flow_zscore: float | None
    stablecoin_state: str
    stablecoin_d7d_pct: float | None
    pillars: Dict[str, PillarScore]
    weights: Dict[str, float]
    flags: Tuple[str, ...]
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ts": self.ts,
            "evaluated_utc": self.evaluated_utc,
            "source_collected_ts": self.source_collected_ts,
            "asset": self.asset,
            "btc_price_usd": self.btc_price_usd,
            "decision_gate": {
                "action_bias": self.action_bias,
                "max_position_multiplier": self.max_position_multiplier,
                "short_term_risk_score": self.composite_score,
                "risk_level": self.risk_level,
                "regime": self.regime,
                "confidence": self.confidence,
                "is_stale": self.is_stale,
                "staleness_sec": self.staleness_sec,
            },
            "exchange_flow_state": self.exchange_flow_state,
            "exchange_flow_zscore": self.exchange_flow_zscore,
            "stablecoin_state": self.stablecoin_state,
            "stablecoin_d7d_pct": self.stablecoin_d7d_pct,
            "filters": {k: v.to_dict() for k, v in self.pillars.items()},
            "weights": dict(self.weights),
            "flags": list(self.flags),
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OnChainFlowEvalSnapshot | None":
        if not isinstance(raw, Mapping) or "ts" not in raw:
            return None
        gate = raw.get("decision_gate")
        if not isinstance(gate, Mapping):
            return None
        pillars: Dict[str, PillarScore] = {}
        raw_filters = raw.get("filters")
        if isinstance(raw_filters, Mapping):
            for k, v in raw_filters.items():
                if isinstance(v, Mapping):
                    p_score_v = safe_float(v.get("score"), default=None)
                    pillars[str(k)] = PillarScore(
                        pillar_name=str(v.get("pillar_name", k)),
                        score=50.0 if p_score_v is None else p_score_v,
                        state=str(v.get("state", "UNKNOWN")),
                        metrics=dict(v.get("metrics", {})) if isinstance(v.get("metrics"), Mapping) else {},
                        flags=tuple(str(x) for x in (v.get("flags") or ())),
                        reasons=tuple(str(x) for x in (v.get("reasons") or ())),
                    )
        comp_score_v = safe_float(gate.get("short_term_risk_score"), default=None)
        return cls(
            schema_version=str(raw.get("schema_version", "1.0")),
            ts=safe_float(raw.get("ts"), 0.0) or 0.0,
            evaluated_utc=str(raw.get("evaluated_utc", "")),
            source_collected_ts=safe_float(raw.get("source_collected_ts"), 0.0) or 0.0,
            asset=str(raw.get("asset", "BTC")),
            btc_price_usd=safe_float(raw.get("btc_price_usd"), default=None),
            composite_score=50.0 if comp_score_v is None else comp_score_v,
            risk_level=str(gate.get("risk_level", "MODERATE")),
            regime=str(gate.get("regime", "ONCHAIN_NEUTRAL")),
            action_bias=str(gate.get("action_bias", "NEUTRAL_CAUTION")),
            max_position_multiplier=clean_scale(gate.get("max_position_multiplier"), default=1.0),
            confidence=clean_scale(gate.get("confidence"), default=0.5),
            is_stale=bool(gate.get("is_stale", False)),
            staleness_sec=safe_int(gate.get("staleness_sec"), 0) or 0,
            exchange_flow_state=str(raw.get("exchange_flow_state", "UNKNOWN")),
            exchange_flow_zscore=safe_float(raw.get("exchange_flow_zscore"), default=None),
            stablecoin_state=str(raw.get("stablecoin_state", "UNKNOWN")),
            stablecoin_d7d_pct=safe_float(raw.get("stablecoin_d7d_pct"), default=None),
            pillars=pillars,
            weights={str(k): safe_float(v, 0.0) or 0.0 for k, v in (raw.get("weights") or {}).items()},
            flags=tuple(str(x) for x in (raw.get("flags") or ())),
            reasons=tuple(str(x) for x in (raw.get("reasons") or ())),
        )


def is_onchain_snapshot_fresh(snapshot: Any, now_ts: float, max_stale_sec: float) -> bool:
    """Single SSOT freshness contract for onchain_flow_eval snapshots across collector, guard, probe, and summaries."""
    if snapshot is None:
        return False
    if isinstance(snapshot, Mapping):
        gate = snapshot.get("decision_gate") if isinstance(snapshot.get("decision_gate"), Mapping) else {}
        if _parse_bool_flag(snapshot.get("is_stale"), False) or _parse_bool_flag(gate.get("is_stale"), False):
            return False
        raw_ts = snapshot.get("ts") if snapshot.get("ts") is not None else snapshot.get("collected_ts")
    else:
        if _parse_bool_flag(getattr(snapshot, "is_stale", False), False):
            return False
        raw_ts = getattr(snapshot, "ts", None)
    return is_cache_fresh(raw_ts, now_ts, max_stale_sec)


class OnChainPillarContract(ABC):
    """Level 1 pure contract for stateless on-chain risk pillars."""

    pillar_name: str = ""

    @abstractmethod
    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarScore:
        raise NotImplementedError


class OnChainPillarBase(OnChainPillarContract):
    """Level 2 reusable base for pure on-chain pillar evaluators."""

    pass


class OnChainPillarFactory(LazyPluginRegistryFactory):
    """Declarative Level-3 registry for pure on-chain pillar evaluators."""

    _unknown_id_label = "onchain_pillar"

    @classmethod
    def create(cls, pillar_id: str) -> OnChainPillarBase:
        return cls._resolve_registered_class(pillar_id)()

    @classmethod
    def keys(cls) -> Tuple[str, ...]:
        return tuple(cls._registry.keys())


class ExchangeFlowPillarEvaluator(OnChainPillarBase):
    pillar_name = "exchange_flow"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarScore:
        score, flags, reasons, metrics = 50.0, [], [], {}
        z_tr: float | None = None
        outlier_filtered = False
        flows = collect_doc.get("exchange_flows_daily") or []

        if not isinstance(flows, list) or not flows:
            flags.append("missing_daily_exchange_flows")
        else:
            usable = [r for r in flows if isinstance(r, Mapping) and safe_float(r.get("netflow_btc"), default=None) is not None]
            latest = (usable or flows)[-1]  # freshness follows the last netflow row, not a newer price-only row
            latest_date_s = str(latest.get("date_utc", "")).strip()
            metrics["latest_daily_date"] = latest_date_s
            series_stale = False
            if latest_date_s and now_ts > 0.0:
                try:
                    latest_eod_ts = datetime.strptime(latest_date_s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() + 86400.0
                    # Daily CoinMetrics series normally lags UTC midnight by 2-26h; >72h indicates upstream stall.
                    if (now_ts - latest_eod_ts) > _UPSTREAM_STALL_SEC:
                        series_stale = True
                        flags.append(f"exchange_flow_series_stale:{latest_date_s}")
                        reasons.append(f"Daily exchange flow series stale (latest {latest_date_s} > 72h behind now).")
                except ValueError:
                    pass
            if not series_stale and latest.get("is_anomaly_outlier"):
                outlier_filtered = True
                flags.append(f"exchange_flow_outlier_excluded:{metrics['latest_daily_date']}")
                reasons.append(f"Outlier exchange flow on {metrics['latest_daily_date']} excluded as likely CEX migration.")

            clean = [r for r in usable if not r.get("is_anomaly_outlier")]
            if not series_stale and len(clean) >= cfg.clean_min_days:
                nfs = [safe_float(r.get("netflow_btc"), 0.0) or 0.0 for r in clean]
                mu = statistics.mean(nfs)
                sd = max(statistics.stdev(nfs) if len(nfs) > 1 else 1.0, 1.0)
                trailing = nfs[-cfg.trailing_days :]
                avg_tr, sum_tr = statistics.mean(trailing), sum(trailing)
                z_tr = (avg_tr - mu) / sd
                z_clamped = max(-cfg.zscore_cap, min(cfg.zscore_cap, z_tr))
                score += z_clamped * cfg.zscore_slope
                metrics.update({
                    "netflow_trailing_btc": round(sum_tr, 2),
                    "trailing_days": cfg.trailing_days,
                    "zscore_trailing": round(z_tr, 3),
                    "outlier_filtered": outlier_filtered,
                })
                if z_tr >= cfg.inflow_elevated_z:
                    reasons.append(f"{cfg.trailing_days}d BTC net exchange inflows elevated ({sum_tr:+,.0f} BTC, z={z_tr:+.2f})")
                elif z_tr <= cfg.favorable_z:
                    reasons.append(f"{cfg.trailing_days}d BTC net exchange outflows ({sum_tr:+,.0f} BTC, z={z_tr:+.2f})")
            elif not series_stale:
                flags.append("short_exchange_flow_history")

        if z_tr is not None and z_tr >= cfg.inflow_high_z:
            state = "HIGH"
        elif z_tr is not None and z_tr >= cfg.inflow_elevated_z:
            state = "ELEVATED"
        elif z_tr is not None and z_tr <= cfg.favorable_z:
            state = "FAVORABLE_OUTFLOW"
        else:
            state = "NEUTRAL"

        return PillarScore(self.pillar_name, _clamp_score(score), state, metrics, tuple(flags), tuple(reasons))


class StablecoinLiquidityPillarEvaluator(OnChainPillarBase):
    pillar_name = "stablecoin_liquidity"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarScore:
        st = collect_doc.get("stablecoin_liquidity")
        total = (safe_nonneg_float(st.get("total_stablecoin_usd"), 0.0) or 0.0) if isinstance(st, Mapping) else 0.0
        if total <= 0.0:
            return PillarScore(self.pillar_name, 50.0, "UNKNOWN", {}, ("missing_stablecoin_liquidity",), ())

        d24 = safe_float(st.get("stable_d24h_usd"), 0.0) or 0.0
        d7 = safe_float(st.get("stable_d7d_usd"), 0.0) or 0.0
        # Percent change of total supply over 7 days (GI_ONCHAIN second leg); absent once the reading has stalled.
        # Two decimals, so the guard, its reason and the prompt line all act on the number they show.
        d7_pct = round(100.0 * d7 / (total - d7), 2) + 0.0 if total > d7 and is_cache_fresh(st.get("ts"), now_ts, _UPSTREAM_STALL_SEC) else None
        score, reasons = 50.0, []
        if d24 >= cfg.stable_d24h_strong_usd:
            score -= 16.0
            reasons.append(f"24h USD stablecoin expansion (+${d24/1e6:.0f}M)")
        elif d24 <= -cfg.stable_d24h_strong_usd:
            score += 16.0
            reasons.append(f"24h USD stablecoin contraction (-${abs(d24)/1e6:.0f}M)")
        if d7 >= cfg.stable_d7d_strong_usd:
            score -= 12.0
        elif d7 <= -cfg.stable_d7d_strong_usd:
            score += 12.0
            reasons.append(f"7d USD stablecoin contraction (-${abs(d7)/1e6:.0f}M)")

        if d24 >= cfg.stable_d24h_strong_usd and d7 >= 0.0:
            state = "EXPANDING"
        elif d24 <= -cfg.stable_d24h_strong_usd and d7 <= -cfg.stable_d7d_strong_usd / 2.0:
            state = "CONTRACTING"
        else:
            state = "MIXED"

        return PillarScore(
            self.pillar_name,
            _clamp_score(score),
            state,
            {"d24h_usd": round(d24, 2), "d7d_usd": round(d7, 2), "d7d_pct": d7_pct},
            (),
            tuple(reasons),
        )


class OnChainContextPillarEvaluator(OnChainPillarBase):
    pillar_name = "onchain_context"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarScore:
        score, flags, reasons = 50.0, [], []
        flows = collect_doc.get("exchange_flows_daily")
        # The newest row is price-only until CoinMetrics publishes the day (~02:30 UTC): read the last row with MVRV.
        mvrv = next(
            (
                v
                for r in reversed(flows if isinstance(flows, list) else ())
                if isinstance(r, Mapping) and (v := safe_float(r.get("mvrv"), default=None)) is not None
            ),
            None,
        )
        if mvrv is not None:
            if mvrv >= cfg.mvrv_overheated:
                score += 18.0
                flags.append("mvrv_overheated")
                reasons.append(f"Elevated MVRV ({mvrv:.2f})")
            elif mvrv <= cfg.mvrv_undervalued:
                score -= 12.0
                flags.append("mvrv_value_zone")
                reasons.append(f"Compressed MVRV ({mvrv:.2f})")

        state = "STRESSED" if score >= 65.0 else ("VALUE_ZONE" if score <= 40.0 else "NORMAL")
        return PillarScore(
            self.pillar_name,
            _clamp_score(score),
            state,
            {"mvrv": round(mvrv, 4) if mvrv is not None else None},
            tuple(flags),
            tuple(reasons),
        )


for _cls in (
    ExchangeFlowPillarEvaluator,
    StablecoinLiquidityPillarEvaluator,
    OnChainContextPillarEvaluator,
):
    OnChainPillarFactory.register(_cls.pillar_name, _cls)


class OnChainFlowEvaluator:
    """Pure stateless composite evaluator: ``(collect_doc, cfg, now_ts) -> OnChainFlowEvalSnapshot``."""

    SCHEMA_VERSION = "1.0"

    @classmethod
    def evaluate(cls, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, *, now_ts: float) -> OnChainFlowEvalSnapshot:
        pillars = {k: OnChainPillarFactory.create(k).evaluate(collect_doc, cfg, now_ts) for k in cfg.weights}
        flags = [f for p in pillars.values() for f in p.flags]
        reasons = [r for p in pillars.values() for r in p.reasons]
        composite = _clamp_score(sum(pillars[k].score * w for k, w in cfg.weights.items()))

        collected_ts = safe_float(collect_doc.get("collected_ts"), 0.0) or 0.0
        staleness_sec = max(0, safe_int(now_ts - collected_ts, 0) or 0) if collected_ts > 0.0 else 999999
        is_stale = not is_cache_fresh(collected_ts, now_ts, cfg.max_stale_sec)
        if is_stale:
            flags.append("collect_snapshot_stale")

        tel = collect_doc.get("feed_telemetry") or []
        failed = sum(1 for t in tel if isinstance(t, Mapping) and t.get("status") == "error")
        partial = sum(1 for t in tel if isinstance(t, Mapping) and t.get("status") == "partial")
        conf = 1.0 - (0.35 if is_stale else 0.0) - 0.15 * failed - 0.05 * partial
        conf -= 0.15 if any(f.startswith("missing_") for f in flags) else 0.0
        conf -= 0.05 if any(f.startswith("exchange_flow_outlier_excluded") for f in flags) else 0.0
        confidence = round(max(0.10, min(1.0, conf)), 2)

        risk_level = (
            "LOW" if composite <= cfg.risk_low_max else
            "MODERATE" if composite <= cfg.risk_moderate_max else
            "ELEVATED" if composite <= cfg.risk_elevated_max else
            "HIGH" if composite <= cfg.risk_high_max else "CRITICAL"
        )

        ef, lq = pillars["exchange_flow"], pillars["stablecoin_liquidity"]
        if composite >= cfg.risk_high_max:
            regime, bias, mult = "CRITICAL_ONCHAIN_DISTRIBUTION", "BLOCK_NEW_LONGS", 0.0
        elif ef.state == "HIGH" or composite >= cfg.risk_elevated_max:
            regime = "HEAVY_EXCHANGE_INFLOW" if ef.state == "HIGH" else "HIGH_DISTRIBUTION_CAUTION"
            bias, mult = "DEFENSIVE_HOLD", cfg.inflow_high_scale
        elif ef.state == "ELEVATED" or composite > cfg.risk_moderate_max:
            regime, bias, mult = "EXCHANGE_INFLOW_CAUTION", "REDUCE_SIZE", cfg.inflow_elevated_scale
        elif composite <= cfg.risk_low_max and lq.state != "CONTRACTING":
            regime, bias, mult = "ONCHAIN_ACCUMULATION_FAVORABLE", "ALLOW", 1.0
        else:
            bias = "NEUTRAL_CAUTION" if composite > 42.0 else "ALLOW"
            regime, mult = "ONCHAIN_NEUTRAL", (0.85 if bias == "NEUTRAL_CAUTION" else 1.0)

        if is_stale or confidence < cfg.min_confidence_full_scale:
            mult = min(mult, cfg.stale_fail_safe_scale)

        flows = collect_doc.get("exchange_flows_daily") or []
        btc_px = safe_float(flows[-1].get("price_usd"), default=None) if (isinstance(flows, list) and flows and isinstance(flows[-1], Mapping)) else None
        return OnChainFlowEvalSnapshot(
            schema_version=cls.SCHEMA_VERSION,
            ts=now_ts,
            evaluated_utc=_utc_iso(now_ts),
            source_collected_ts=collected_ts,
            asset=str(collect_doc.get("asset", "BTC")),
            btc_price_usd=btc_px,
            composite_score=composite,
            risk_level=risk_level,
            regime=regime,
            action_bias=bias,
            max_position_multiplier=round(mult, 2),
            confidence=confidence,
            is_stale=is_stale,
            staleness_sec=staleness_sec,
            exchange_flow_state=ef.state,
            exchange_flow_zscore=safe_float(ef.metrics.get("zscore_trailing"), default=None),
            stablecoin_state=lq.state,
            stablecoin_d7d_pct=safe_float(lq.metrics.get("d7d_pct"), default=None),
            pillars=pillars,
            weights=dict(cfg.weights),
            flags=tuple(sorted(set(flags))),
            reasons=tuple(reasons),
        )
