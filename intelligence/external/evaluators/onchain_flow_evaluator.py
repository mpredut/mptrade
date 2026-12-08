"""Pure stateless 3-tier Bitcoin on-chain whale, exchange-flow & stablecoin evaluator.

Strictly pure (zero network, zero disk I/O, zero implicit clock calls):
all evaluations depend solely on ``(collect_doc, cfg, now_ts)`` for live/replay parity.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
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


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(safe_float(ts, 0.0) or 0.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True, slots=True)
class OnChainFlowConfig:
    """Declarative SSOT parameters loaded fail-fast from macro_intelligence.conf [onchain_flow]."""

    esplora_primary_base_url: str
    esplora_fallback_base_url: str
    coinmetrics_asset_metrics_url: str
    coinmetrics_asset: str
    coinmetrics_metrics: Tuple[str, ...]
    defillama_stablecoins_url: str
    http_timeout_sec: float
    esplora_pacing_sec: float
    daily_flow_lookback_days: int
    interval_sec: float
    max_stale_sec: float
    clean_min_days: int
    trailing_days: int
    zscore_cap: float
    zscore_slope: float
    favorable_z: float
    mad_outlier_z: float
    reserve_sig_delta_btc: float
    reserve_max_adj: float
    whale_lookback_hours: int
    whale_dormant_base_score: float
    whale_large_migration_noise_btc: float
    whale_min_inbound_log_btc: float
    stable_d24h_strong_usd: float
    stable_d7d_strong_usd: float
    mvrv_overheated: float
    mvrv_undervalued: float
    mempool_high_fee_sat_vb: int
    mempool_extreme_fee_sat_vb: int
    weights: Dict[str, float]
    risk_low_max: float
    risk_moderate_max: float
    risk_elevated_max: float
    risk_high_max: float
    stale_fail_safe_scale: float
    min_confidence_full_scale: float
    exchange_entity_keywords: Tuple[str, ...]
    whale_entity_keywords: Tuple[str, ...]
    watchlist_seed: Dict[str, Dict[str, Any]]
    inflow_elevated_z: float = 1.0
    inflow_high_z: float = 2.0
    inflow_elevated_scale: float = 0.50
    inflow_high_scale: float = 0.25
    whale_warn_btc: float = 50.0
    whale_critical_btc: float = 250.0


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
    whale_state: str
    whale_to_exchange_24h_btc: float
    stablecoin_state: str
    pillars: Dict[str, PillarScore]
    weights: Dict[str, float]
    flags: Tuple[str, ...]
    reasons: Tuple[str, ...]
    whale_unconfirmed_outflow_btc: float = 0.0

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
            "whale_state": self.whale_state,
            "whale_to_exchange_24h_btc": self.whale_to_exchange_24h_btc,
            "whale_unconfirmed_outflow_btc": self.whale_unconfirmed_outflow_btc,
            "stablecoin_state": self.stablecoin_state,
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
            whale_state=str(raw.get("whale_state", "UNKNOWN")),
            whale_to_exchange_24h_btc=safe_nonneg_float(raw.get("whale_to_exchange_24h_btc"), 0.0) or 0.0,
            whale_unconfirmed_outflow_btc=safe_nonneg_float(
                raw.get("whale_unconfirmed_outflow_btc")
                if raw.get("whale_unconfirmed_outflow_btc") is not None
                else (pillars.get("whale_liquidation").metrics.get("unconfirmed_out_btc") if "whale_liquidation" in pillars else 0.0),
                0.0,
            ) or 0.0,
            stablecoin_state=str(raw.get("stablecoin_state", "UNKNOWN")),
            pillars=pillars,
            weights={str(k): safe_float(v, 0.0) or 0.0 for k, v in (raw.get("weights") or {}).items()},
            flags=tuple(str(x) for x in (raw.get("flags") or ())),
            reasons=tuple(str(x) for x in (raw.get("reasons") or ())),
        )


_WHALE_SOURCE_PRIORITY: Dict[str, int] = {
    "satoshi_whale": 3,
    "custom_whale": 2,
    "p2pk_satoshi": 1,
    "external": 0,
}
_WHALE_DIRECTION_PRIORITY: Dict[str, int] = {
    "outflow": 3,
    "satoshi_migration": 2,
    "inflow": 1,
}


def normalize_whale_movements(movements: Any) -> list[Dict[str, Any]]:
    """Canonical SSOT output-level normalizer & deduplicator keyed by ``(txid, vout_index)``.

    Prevents transactions with multiple watched inputs from double-counting the same output while
    preserving explicit confirmation state (``confirmed: bool``) and merging ``source_addresses``.
    """
    deduped: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    order: list[Tuple[Any, ...]] = []
    for raw in movements or ():
        if not isinstance(raw, Mapping):
            continue
        txid = str(raw.get("txid") or "").strip()
        vout_idx = safe_int(raw.get("vout_index"), default=None)
        if vout_idx is not None and vout_idx < 0:
            vout_idx = None
        direction = str(raw.get("direction") or "outflow").strip().lower()
        dest = str(raw.get("dest_address") or "").strip()
        amt = round(safe_nonneg_float(raw.get("amount_btc"), 0.0) or 0.0, 8)
        if amt <= 0.0:
            continue
        src_addr = str(raw.get("source_address") or "").strip()
        src_addrs: list[str] = []
        raw_src_list = raw.get("source_addresses")
        if isinstance(raw_src_list, (list, tuple)):
            for a in raw_src_list:
                s_a = str(a or "").strip()
                if s_a and s_a not in src_addrs:
                    src_addrs.append(s_a)
        if src_addr and src_addr not in src_addrs:
            src_addrs.append(src_addr)
        src_cat = str(raw.get("source_category") or "external").strip().lower()
        dest_is_ex = _parse_bool_flag(raw.get("dest_is_exchange"), False)
        confirmed = _parse_bool_flag(raw.get("confirmed"), True) if "confirmed" in raw else True
        is_p2pk = _parse_bool_flag(raw.get("is_p2pk_legacy"), False)
        tx_ts = safe_float(raw.get("tx_ts"), 0.0) or 0.0
        block_height = safe_int(raw.get("block_height"), default=None)

        if txid and vout_idx is not None:
            key: Tuple[Any, ...] = ("vout", txid, vout_idx)
        elif txid:
            key = ("tx_fallback", txid, dest, amt)
        else:
            key = ("anon", len(order), direction, dest, amt)

        existing = deduped.get(key)
        if existing is None:
            rec: Dict[str, Any] = {
                "tx_ts": tx_ts,
                "txid": txid,
                "vout_index": vout_idx,
                "direction": direction,
                "source_address": src_addrs[0] if src_addrs else src_addr,
                "source_addresses": src_addrs,
                "source_category": src_cat,
                "dest_address": dest,
                "dest_is_exchange": dest_is_ex,
                "amount_btc": amt,
                "confirmed": confirmed,
                "is_p2pk_legacy": is_p2pk,
            }
            if block_height is not None:
                rec["block_height"] = block_height
            deduped[key] = rec
            order.append(key)
        else:
            for a in src_addrs:
                if a not in existing["source_addresses"]:
                    existing["source_addresses"].append(a)
            if _WHALE_SOURCE_PRIORITY.get(src_cat, -1) > _WHALE_SOURCE_PRIORITY.get(existing["source_category"], -1):
                existing["source_category"] = src_cat
                if src_addr:
                    existing["source_address"] = src_addr
            if _WHALE_DIRECTION_PRIORITY.get(direction, -1) > _WHALE_DIRECTION_PRIORITY.get(existing["direction"], -1):
                existing["direction"] = direction
            existing["dest_is_exchange"] = bool(existing["dest_is_exchange"] or dest_is_ex)
            existing["confirmed"] = bool(existing["confirmed"] or confirmed)
            existing["is_p2pk_legacy"] = bool(existing["is_p2pk_legacy"] or is_p2pk)
            if tx_ts > existing["tx_ts"]:
                existing["tx_ts"] = tx_ts
            if block_height is not None and existing.get("block_height") is None:
                existing["block_height"] = block_height
    return [deduped[k] for k in order]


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
                    if (now_ts - latest_eod_ts) > 72.0 * 3600.0:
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
                    "zscore_trailing": round(z_tr, 3),
                    "outlier_filtered": outlier_filtered,
                })
                if z_tr >= cfg.inflow_elevated_z:
                    reasons.append(f"{cfg.trailing_days}d BTC net exchange inflows elevated ({sum_tr:+,.0f} BTC, z={z_tr:+.2f})")
                elif z_tr <= cfg.favorable_z:
                    reasons.append(f"{cfg.trailing_days}d BTC net exchange outflows ({sum_tr:+,.0f} BTC, z={z_tr:+.2f})")
            elif not series_stale:
                flags.append("short_exchange_flow_history")

        wallets = collect_doc.get("wallets") or []
        cold_delta = sum(
            safe_float(w.get("delta_btc_prev"), 0.0) or 0.0
            for w in wallets
            if isinstance(w, Mapping) and w.get("category") == "exchange_cold"
        )
        metrics["tracked_exchange_cold_delta_btc"] = round(cold_delta, 4)
        if abs(cold_delta) >= cfg.reserve_sig_delta_btc:
            adj = max(-cfg.reserve_max_adj, min(cfg.reserve_max_adj, (cold_delta / cfg.reserve_sig_delta_btc) * 8.0))
            score += adj
            reasons.append(f"Tracked exchange cold reserves delta {cold_delta:+,.1f} BTC")

        if z_tr is not None and z_tr >= cfg.inflow_high_z:
            state = "HIGH"
        elif z_tr is not None and z_tr >= cfg.inflow_elevated_z:
            state = "ELEVATED"
        elif z_tr is not None and z_tr <= cfg.favorable_z:
            state = "FAVORABLE_OUTFLOW"
        else:
            state = "NEUTRAL"

        return PillarScore(self.pillar_name, _clamp_score(score), state, metrics, tuple(flags), tuple(reasons))


class WhaleLiquidationPillarEvaluator(OnChainPillarBase):
    pillar_name = "whale_liquidation"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarScore:
        wallets = [
            w for w in (collect_doc.get("wallets") or [])
            if isinstance(w, Mapping) and w.get("category") in ("satoshi_whale", "custom_whale")
        ]
        cutoff = now_ts - cfg.whale_lookback_hours * 3600.0
        norm_mvs = [
            mv for mv in normalize_whale_movements(collect_doc.get("movements_24h") or ())
            if (safe_float(mv.get("tx_ts"), 0.0) or 0.0) >= cutoff
            and mv.get("source_category") in ("satoshi_whale", "custom_whale", "p2pk_satoshi")
        ]
        if not wallets and not norm_mvs:
            return PillarScore(self.pillar_name, 45.0, "UNKNOWN", {"watched_whales_count": 0}, ("no_whale_wallets_tracked",), ())

        score, reasons = cfg.whale_dormant_base_score, []
        unconf_max_age_s = max(cfg.max_stale_sec, 3600.0)
        doc_collected_ts = safe_float(collect_doc.get("collected_ts"), default=None)
        unconf_out = 0.0
        for w in wallets:
            u_val = safe_float(w.get("unconfirmed_btc"), 0.0) or 0.0
            if u_val >= -1.0:
                continue
            w_ts = safe_float(w.get("ts"), default=None)
            eff_w_ts = w_ts if (w_ts is not None and w_ts > 0.0) else doc_collected_ts
            if eff_w_ts is not None and eff_w_ts > 0.0 and (now_ts - eff_w_ts) > unconf_max_age_s:
                continue
            unconf_out += abs(u_val)
        if unconf_out > 0.0:
            score += min(35.0, 15.0 + math.log1p(unconf_out) * 5.0)
            reasons.append(f"Watched whale unconfirmed mempool outflow: {unconf_out:,.2f} BTC")

        confirmed_to_ex = unconf_to_ex = non_ex = 0.0
        for mv in norm_mvs:
            amt = safe_nonneg_float(mv.get("amount_btc"), 0.0) or 0.0
            is_conf = _parse_bool_flag(mv.get("confirmed"), True)
            if mv.get("dest_is_exchange"):
                if is_conf:
                    confirmed_to_ex += amt
                else:
                    unconf_to_ex += amt
            elif mv.get("direction") in ("outflow", "satoshi_migration"):
                non_ex += amt

        total_to_ex = round(confirmed_to_ex, 4)
        total_unconf_to_ex = round(unconf_to_ex, 4)
        eff_unconf_out = round(max(unconf_out, total_unconf_to_ex), 4)
        if total_to_ex >= cfg.whale_critical_btc:
            score += 65.0
            state = "CRITICAL_EXCHANGE_DUMP"
            reasons.append(
                f"CRITICAL: watched whales sent {total_to_ex:,.1f} BTC confirmed to exchanges in {cfg.whale_lookback_hours}h"
            )
        elif total_to_ex >= cfg.whale_warn_btc or eff_unconf_out >= cfg.whale_warn_btc:
            score += 38.0
            state = "WARNING_OUTFLOW"
            reasons.append(
                f"Watched whale outflow detected ({total_to_ex:,.1f} BTC confirmed, {eff_unconf_out:,.1f} BTC unconfirmed)"
            )
        elif non_ex >= cfg.whale_large_migration_noise_btc:
            score += 20.0
            state = "MIGRATION_NOISE_ONLY"
            reasons.append(f"Large non-exchange whale migration ({non_ex:,.1f} BTC) -- not confirmed CEX dump")
        elif non_ex >= cfg.whale_warn_btc:
            score += 10.0
            state = "MIGRATION_NOISE_ONLY"
            reasons.append(f"Wallet-to-wallet P2PK/whale migration ({non_ex:,.1f} BTC, non-exchange)")
        else:
            state = "CLEAR"
            reasons.append(f"All {len(wallets)} watched Satoshi-era/whale addresses dormant in {cfg.whale_lookback_hours}h")

        metrics = {
            "watched_whales_count": len(wallets),
            "to_exchange_24h_btc": total_to_ex,
            "unconfirmed_to_exchange_24h_btc": total_unconf_to_ex,
            "non_exchange_migration_24h_btc": round(non_ex, 4),
            "unconfirmed_out_btc": eff_unconf_out,
        }
        return PillarScore(self.pillar_name, _clamp_score(score), state, metrics, (), tuple(reasons))


class StablecoinLiquidityPillarEvaluator(OnChainPillarBase):
    pillar_name = "stablecoin_liquidity"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarScore:
        st = collect_doc.get("stablecoin_liquidity")
        if not isinstance(st, Mapping) or (safe_nonneg_float(st.get("total_stablecoin_usd"), 0.0) or 0.0) <= 0.0:
            return PillarScore(self.pillar_name, 50.0, "UNKNOWN", {}, ("missing_stablecoin_liquidity",), ())

        d24 = safe_float(st.get("stable_d24h_usd"), 0.0) or 0.0
        d7 = safe_float(st.get("stable_d7d_usd"), 0.0) or 0.0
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
            {"d24h_usd": round(d24, 2), "d7d_usd": round(d7, 2)},
            (),
            tuple(reasons),
        )


class OnChainContextPillarEvaluator(OnChainPillarBase):
    pillar_name = "onchain_context"

    def evaluate(self, collect_doc: Mapping[str, Any], cfg: OnChainFlowConfig, now_ts: float) -> PillarScore:
        score, flags, reasons = 50.0, [], []
        flows = collect_doc.get("exchange_flows_daily") or []
        mvrv = safe_float(flows[-1].get("mvrv"), default=None) if (isinstance(flows, list) and flows and isinstance(flows[-1], Mapping)) else None
        mp = collect_doc.get("mempool")
        fee = safe_int(mp.get("fastest_fee_sat_vb"), default=None) if isinstance(mp, Mapping) else None

        if mvrv is not None:
            if mvrv >= cfg.mvrv_overheated:
                score += 18.0
                flags.append("mvrv_overheated")
                reasons.append(f"Elevated MVRV ({mvrv:.2f})")
            elif mvrv <= cfg.mvrv_undervalued:
                score -= 12.0
                flags.append("mvrv_value_zone")
                reasons.append(f"Compressed MVRV ({mvrv:.2f})")
        if fee is not None:
            if fee >= cfg.mempool_extreme_fee_sat_vb:
                score += 22.0
                flags.append("mempool_extreme_congestion")
                reasons.append(f"Extreme mempool fee surge ({fee} sat/vB)")
            elif fee >= cfg.mempool_high_fee_sat_vb:
                score += 10.0

        state = "STRESSED" if score >= 65.0 else ("VALUE_ZONE" if score <= 40.0 else "NORMAL")
        return PillarScore(
            self.pillar_name,
            _clamp_score(score),
            state,
            {"mvrv": round(mvrv, 4) if mvrv is not None else None, "fastest_fee_sat_vb": fee},
            tuple(flags),
            tuple(reasons),
        )


for _cls in (
    ExchangeFlowPillarEvaluator,
    WhaleLiquidationPillarEvaluator,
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

        ef, wh, lq = pillars["exchange_flow"], pillars["whale_liquidation"], pillars["stablecoin_liquidity"]
        if wh.state == "CRITICAL_EXCHANGE_DUMP" or composite >= cfg.risk_high_max:
            regime = "ACTIVE_WHALE_EXCHANGE_DUMP" if wh.state == "CRITICAL_EXCHANGE_DUMP" else "CRITICAL_ONCHAIN_DISTRIBUTION"
            bias, mult = "BLOCK_NEW_LONGS", 0.0
        elif ef.state == "HIGH" or wh.state == "WARNING_OUTFLOW" or composite >= cfg.risk_elevated_max:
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
            whale_state=wh.state,
            whale_to_exchange_24h_btc=safe_nonneg_float(wh.metrics.get("to_exchange_24h_btc"), 0.0) or 0.0,
            whale_unconfirmed_outflow_btc=safe_nonneg_float(wh.metrics.get("unconfirmed_out_btc"), 0.0) or 0.0,
            stablecoin_state=lq.state,
            pillars=pillars,
            weights=dict(cfg.weights),
            flags=tuple(sorted(set(flags))),
            reasons=tuple(reasons),
        )


def format_brief_onchain_signal(
    eval_snap: OnChainFlowEvalSnapshot | None,
    *,
    now_ts: float,
    max_age_sec: float,
) -> Dict[str, Any]:
    """Brief judgment-only summary for AI supervisor prompts (deterministic guards stay in code)."""
    if eval_snap is None:
        return {"available": False, "reason": "no_onchain_eval_snapshot"}
    age_sec = max(0, safe_int(now_ts - eval_snap.ts, 0) or 0)
    return {
        "available": True,
        "asset": eval_snap.asset,
        "regime": eval_snap.regime,
        "risk_score": eval_snap.composite_score,
        "risk_level": eval_snap.risk_level,
        "action_bias": eval_snap.action_bias,
        "max_position_multiplier": eval_snap.max_position_multiplier,
        "exchange_flow_state": eval_snap.exchange_flow_state,
        "exchange_flow_zscore": eval_snap.exchange_flow_zscore,
        "whale_state": eval_snap.whale_state,
        "stablecoin_state": eval_snap.stablecoin_state,
        "confidence": eval_snap.confidence,
        "is_stale": not is_onchain_snapshot_fresh(eval_snap, now_ts, max_age_sec),
        "age_sec": age_sec,
    }
