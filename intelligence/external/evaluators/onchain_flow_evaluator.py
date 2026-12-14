"""Pure stateless evaluator of the Bitcoin on-chain readings: exchange flow, stablecoin supply, MVRV.

Strictly pure (zero network, zero disk I/O, zero implicit clock calls):
all evaluations depend solely on ``(collect_doc, cfg, now_ts)`` for live/replay parity.

Three readings leave this module and each has one consumer rule: the trailing exchange-netflow z-score
and the 7-day change of the stablecoin supply brake BUY orders (GI_ONCHAIN), and MVRV below
``onchain_value_zone_mvrv`` lifts both brakes. All three are shown to the AI on one prompt line.

Removed on 14 Dec 2026, read by nothing since the guard went live on 7 Dec: a 0-100 composite risk score
(hand-set weights 0.60 exchange flow / 0.27 stablecoins / 0.13 MVRV), its risk level, regime,
``action_bias``, ``max_position_multiplier`` and confidence. Tested on 9 Dec 2026 and not used: inflows as
a timing signal (z >= 1 is near a coin flip for the next day), sustained outflows (z <= -0.8: +3.3% over
7 days on BTC in 2017-2026, nothing in 2022-2026 and nothing for how long a bought lot stays open).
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
    is_cache_fresh,
    safe_float,
    safe_int,
    safe_nonneg_float,
)

ONCHAIN_EVAL_SCHEMA_VERSION = "2.0"

# A feed whose newest reading is older than this has stalled upstream: its signal is dropped (fail-open).
_UPSTREAM_STALL_SEC = 72.0 * 3600.0


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(safe_float(ts, 0.0) or 0.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _daily_row_stalled(date_utc: Any, now_ts: float) -> bool:
    """True when the UTC day of a daily row ended more than the stall bound ago (the series lags 2-26h)."""
    try:
        day_end = datetime.strptime(str(date_utc)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() + 86400.0
    except ValueError:
        return False
    return now_ts > 0.0 and (now_ts - day_end) > _UPSTREAM_STALL_SEC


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
    favorable_z: float
    mad_outlier_z: float
    inflow_elevated_z: float = 1.0
    inflow_high_z: float = 2.0


@dataclass(frozen=True, slots=True)
class PillarReading:
    pillar_name: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    flags: Tuple[str, ...] = ()
    reasons: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pillar_name": self.pillar_name,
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
    is_stale: bool
    staleness_sec: int
    exchange_flow_state: str
    exchange_flow_zscore: float | None
    stablecoin_d7d_pct: float | None
    mvrv: float | None
    pillars: Dict[str, PillarReading]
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
            "is_stale": self.is_stale,
            "staleness_sec": self.staleness_sec,
            "exchange_flow_state": self.exchange_flow_state,
            "exchange_flow_zscore": self.exchange_flow_zscore,
            "stablecoin_d7d_pct": self.stablecoin_d7d_pct,
            "mvrv": self.mvrv,
            "filters": {k: v.to_dict() for k, v in self.pillars.items()},
            "flags": list(self.flags),
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OnChainFlowEvalSnapshot | None":
        if not isinstance(raw, Mapping) or "ts" not in raw:
            return None
        pillars: Dict[str, PillarReading] = {}
        raw_filters = raw.get("filters")
        if isinstance(raw_filters, Mapping):
            for k, v in raw_filters.items():
                if isinstance(v, Mapping):
                    pillars[str(k)] = PillarReading(
                        pillar_name=str(v.get("pillar_name", k)),
                        metrics=dict(v.get("metrics", {})) if isinstance(v.get("metrics"), Mapping) else {},
                        flags=tuple(str(x) for x in (v.get("flags") or ())),
                        reasons=tuple(str(x) for x in (v.get("reasons") or ())),
                    )
        return cls(
            schema_version=str(raw.get("schema_version", ONCHAIN_EVAL_SCHEMA_VERSION)),
            ts=safe_float(raw.get("ts"), 0.0) or 0.0,
            evaluated_utc=str(raw.get("evaluated_utc", "")),
            source_collected_ts=safe_float(raw.get("source_collected_ts"), 0.0) or 0.0,
            asset=str(raw.get("asset", "BTC")),
            btc_price_usd=safe_float(raw.get("btc_price_usd"), default=None),
            is_stale=_parse_bool_flag(raw.get("is_stale"), False),
            staleness_sec=safe_int(raw.get("staleness_sec"), 0) or 0,
            exchange_flow_state=str(raw.get("exchange_flow_state", "UNKNOWN")),
            exchange_flow_zscore=safe_float(raw.get("exchange_flow_zscore"), default=None),
            stablecoin_d7d_pct=safe_float(raw.get("stablecoin_d7d_pct"), default=None),
            mvrv=safe_float(raw.get("mvrv"), default=None),
            pillars=pillars,
            flags=tuple(str(x) for x in (raw.get("flags") or ())),
            reasons=tuple(str(x) for x in (raw.get("reasons") or ())),
        )


def is_onchain_snapshot_fresh(snapshot: Any, now_ts: float, max_stale_sec: float) -> bool:
    """Single SSOT freshness contract for onchain_flow_eval snapshots across collector, guard, probe, and summaries."""
    if snapshot is None:
        return False
    if isinstance(snapshot, Mapping):
        if _parse_bool_flag(snapshot.get("is_stale"), False):
            return False
        raw_ts = snapshot.get("ts") if snapshot.get("ts") is not None else snapshot.get("collected_ts")
    else:
        if _parse_bool_flag(getattr(snapshot, "is_stale", False), False):
            return False
        raw_ts = getattr(snapshot, "ts", None)
    return is_cache_fresh(raw_ts, now_ts, max_stale_sec)


class OnChainPillarContract(ABC):
    """Level 1 pure contract for stateless on-chain readings."""

    pillar_name: str = ""

    @abstractmethod
    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarReading:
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

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarReading:
        flags, reasons, metrics = [], [], {}
        z_tr: float | None = None
        flows = collect_doc.get("exchange_flows_daily") or []

        if not isinstance(flows, list) or not flows:
            flags.append("missing_daily_exchange_flows")
        else:
            usable = [r for r in flows if isinstance(r, Mapping) and safe_float(r.get("netflow_btc"), default=None) is not None]
            latest = (usable or flows)[-1]  # freshness follows the last netflow row, not a newer price-only row
            latest_date_s = str(latest.get("date_utc", "")).strip()
            metrics["latest_daily_date"] = latest_date_s
            series_stale = bool(latest_date_s) and _daily_row_stalled(latest_date_s, now_ts)
            if series_stale:
                flags.append(f"exchange_flow_series_stale:{latest_date_s}")
                reasons.append(f"Daily exchange flow series stale (latest {latest_date_s} > 72h behind now).")
            outlier_filtered = not series_stale and bool(latest.get("is_anomaly_outlier"))
            if outlier_filtered:
                flags.append(f"exchange_flow_outlier_excluded:{latest_date_s}")
                reasons.append(f"Outlier exchange flow on {latest_date_s} excluded as likely CEX migration.")

            clean = [r for r in usable if not r.get("is_anomaly_outlier")]
            if not series_stale and len(clean) >= cfg.clean_min_days:
                nfs = [safe_float(r.get("netflow_btc"), 0.0) or 0.0 for r in clean]
                mu = statistics.mean(nfs)
                sd = max(statistics.stdev(nfs) if len(nfs) > 1 else 1.0, 1.0)
                trailing = nfs[-cfg.trailing_days :]
                sum_tr = sum(trailing)
                z_tr = (statistics.mean(trailing) - mu) / sd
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
            metrics["state"] = "HIGH"
        elif z_tr is not None and z_tr >= cfg.inflow_elevated_z:
            metrics["state"] = "ELEVATED"
        elif z_tr is not None and z_tr <= cfg.favorable_z:
            metrics["state"] = "FAVORABLE_OUTFLOW"
        else:
            metrics["state"] = "NEUTRAL"
        return PillarReading(self.pillar_name, metrics, tuple(flags), tuple(reasons))


class StablecoinLiquidityPillarEvaluator(OnChainPillarBase):
    pillar_name = "stablecoin_liquidity"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarReading:
        st = collect_doc.get("stablecoin_liquidity")
        total = (safe_nonneg_float(st.get("total_stablecoin_usd"), 0.0) or 0.0) if isinstance(st, Mapping) else 0.0
        if total <= 0.0:
            return PillarReading(self.pillar_name, {}, ("missing_stablecoin_liquidity",), ())
        d24 = safe_float(st.get("stable_d24h_usd"), 0.0) or 0.0
        d7 = safe_float(st.get("stable_d7d_usd"), 0.0) or 0.0
        # Percent change of total supply over 7 days (GI_ONCHAIN second leg); absent once the reading has stalled.
        # Two decimals, so the guard, its reason and the prompt line all act on the number they show.
        d7_pct = round(100.0 * d7 / (total - d7), 2) + 0.0 if total > d7 and is_cache_fresh(st.get("ts"), now_ts, _UPSTREAM_STALL_SEC) else None
        return PillarReading(self.pillar_name, {"d24h_usd": round(d24, 2), "d7d_usd": round(d7, 2), "d7d_pct": d7_pct})


class OnChainContextPillarEvaluator(OnChainPillarBase):
    pillar_name = "onchain_context"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarReading:
        flows = collect_doc.get("exchange_flows_daily")
        # The newest row is price-only until CoinMetrics publishes the day (~02:30 UTC): read the last row with
        # MVRV, and drop it like the netflow once that row is older than the stall bound.
        row = next(
            (
                r
                for r in reversed(flows if isinstance(flows, list) else ())
                if isinstance(r, Mapping) and safe_float(r.get("mvrv"), default=None) is not None
            ),
            None,
        )
        if row is None or _daily_row_stalled(row.get("date_utc", ""), now_ts):
            return PillarReading(self.pillar_name, {"mvrv": None})
        return PillarReading(self.pillar_name, {"mvrv": round(safe_float(row.get("mvrv"), 0.0) or 0.0, 4)})


for _cls in (
    ExchangeFlowPillarEvaluator,
    StablecoinLiquidityPillarEvaluator,
    OnChainContextPillarEvaluator,
):
    OnChainPillarFactory.register(_cls.pillar_name, _cls)


class OnChainFlowEvaluator:
    """Pure stateless evaluator: ``(collect_doc, cfg, now_ts) -> OnChainFlowEvalSnapshot``."""

    @classmethod
    def evaluate(cls, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, *, now_ts: float) -> OnChainFlowEvalSnapshot:
        pillars = {k: OnChainPillarFactory.create(k).evaluate(collect_doc, cfg, now_ts) for k in OnChainPillarFactory.keys()}
        flags = [f for p in pillars.values() for f in p.flags]
        reasons = [r for p in pillars.values() for r in p.reasons]

        collected_ts = safe_float(collect_doc.get("collected_ts"), 0.0) or 0.0
        staleness_sec = max(0, safe_int(now_ts - collected_ts, 0) or 0) if collected_ts > 0.0 else 999999
        is_stale = not is_cache_fresh(collected_ts, now_ts, cfg.max_stale_sec)
        if is_stale:
            flags.append("collect_snapshot_stale")

        ef = pillars[ExchangeFlowPillarEvaluator.pillar_name].metrics
        flows = collect_doc.get("exchange_flows_daily") or []
        btc_px = safe_float(flows[-1].get("price_usd"), default=None) if (isinstance(flows, list) and flows and isinstance(flows[-1], Mapping)) else None
        return OnChainFlowEvalSnapshot(
            schema_version=ONCHAIN_EVAL_SCHEMA_VERSION,
            ts=now_ts,
            evaluated_utc=_utc_iso(now_ts),
            source_collected_ts=collected_ts,
            asset=str(collect_doc.get("asset", "BTC")),
            btc_price_usd=btc_px,
            is_stale=is_stale,
            staleness_sec=staleness_sec,
            exchange_flow_state=ef["state"],
            exchange_flow_zscore=safe_float(ef.get("zscore_trailing"), default=None),
            stablecoin_d7d_pct=safe_float(pillars[StablecoinLiquidityPillarEvaluator.pillar_name].metrics.get("d7d_pct"), default=None),
            mvrv=safe_float(pillars[OnChainContextPillarEvaluator.pillar_name].metrics.get("mvrv"), default=None),
            pillars=pillars,
            flags=tuple(sorted(set(flags))),
            reasons=tuple(reasons),
        )
