"""Single-writer Producer collector & passive read-only reader for Bitcoin On-Chain Flow Intelligence.

Follows mptrade SSOT, SoC, 3-tier polymorphic design, and Producer-Consumer decoupling:
- Producer (`--once` via cron): sole writer of `cachedb/telemetry/onchain_flow_collect.json`,
  `cachedb/telemetry/onchain_flow_eval.json`, `statedb/system/onchain_watchlist_state.json`, and
  `cachedb/system/heartbeat/onchain_flow_collector.heartbeat`.
- Passive Reader (`OnChainFlowCollector.fetch(..., allow_network=False)`): 0 ms read-only
  access for `external_order_guard.py` (`GI_ONCHAIN`) and AI supervisor (`format_brief_onchain_signal`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
import statistics
import sys
import time
from typing import Any, Dict, Mapping, Optional, Tuple
import urllib.parse

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from botcore import (
    LazyPluginRegistryFactory,
    clean_scalar_str,
    load_ini_config,
    parse_ratio_or_pct,
    resolve_now_ts,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import (
    CACHE_ONCHAIN_FLOW_COLLECT_FILENAME,
    CACHE_ONCHAIN_FLOW_EVAL_FILENAME,
    ONCHAIN_WATCHLIST_STATE_FILENAME,
    cache_path,
    resolve_cachedb_filepath,
    resolve_statedb_filepath,
    state_path,
)
from core.heartbeat_runtime import touch_module_heartbeat
from core.http import fetch_public_json
from core.lock import single_instance
from guard_hierarchy import _load_margins
from intelligence.external.evaluators.onchain_flow_evaluator import (
    OnChainFlowConfig,
    OnChainFlowEvalSnapshot,
    OnChainFlowEvaluator,
    format_brief_onchain_signal,
    is_onchain_snapshot_fresh,
    normalize_whale_movements,
)
from state_io import atomic_write_json, generation_file_lock, read_json_dict
from state_stores.onchain_watchlist_state import OnchainWatchlistStateStore

_SATS_PER_BTC = 1e8


def _parse_ratio_val(raw: str) -> float:
    s = (clean_scalar_str(raw) or "").strip()
    if "/" in s:
        a, _, b = s.partition("/")
        num, den = safe_float(a, default=None), safe_pos_float(b, default=None)
        if num is None or den is None:
            raise ValueError(f"Invalid ratio: {raw!r}")
        return num / den
    v = safe_pos_float(s, default=None)
    if v is None:
        raise ValueError(f"Expected positive numeric ratio: {raw!r}")
    return v


def _req_str(cfg: Any, sec: str, key: str) -> str:
    if not cfg.has_option(sec, key):
        raise KeyError(f"Missing required [{sec}].{key} in macro_intelligence.conf")
    val = clean_scalar_str(cfg.get(sec, key))
    if not val:
        raise ValueError(f"Empty [{sec}].{key} in macro_intelligence.conf")
    return val


def _req_float(cfg: Any, sec: str, key: str) -> float:
    raw = _req_str(cfg, sec, key)
    val = safe_float(raw, default=None)
    if val is None:
        raise ValueError(f"Invalid float [{sec}].{key}={raw!r}")
    return val


def _req_pos_float(cfg: Any, sec: str, key: str) -> float:
    raw = _req_str(cfg, sec, key)
    val = safe_pos_float(raw, default=None)
    if val is None:
        raise ValueError(f"Expected positive float [{sec}].{key}={raw!r}")
    return val


def _req_pos_int(cfg: Any, sec: str, key: str) -> int:
    raw = _req_str(cfg, sec, key)
    val = safe_int(raw, default=None)
    if val is None or val <= 0:
        raise ValueError(f"Expected positive int [{sec}].{key}={raw!r}")
    return val


def _req_csv(cfg: Any, sec: str, key: str, *, lower: bool = False) -> Tuple[str, ...]:
    raw = _req_str(cfg, sec, key)
    items = tuple((t.lower() if lower else t) for t in (x.strip() for x in raw.replace("\n", ",").split(",")) if t)
    if not items:
        raise ValueError(f"Empty CSV list for [{sec}].{key}")
    return items


def load_onchain_flow_ssot_config(
    *,
    conf_path: Optional[str] = None,
    margins: Optional[Mapping[str, Any]] = None,
) -> OnChainFlowConfig:
    """Fail-fast SSOT loader reading [intervals], [onchain_flow], and [onchain_watchlist_seed]."""
    path = conf_path or os.path.join(_ROOT, "macro_intelligence.conf")
    cfg = load_ini_config(path, preserve_case=True)
    if not cfg.has_section("onchain_flow"):
        raise KeyError(f"Missing required [onchain_flow] section in {path}")

    anchor = _req_pos_float(cfg, "intervals", "crypto_executor_interval_sec")
    interval_sec = anchor * _parse_ratio_val(_req_str(cfg, "intervals", "onchain_flow_interval_mult"))
    max_stale_sec = anchor * _parse_ratio_val(_req_str(cfg, "intervals", "onchain_flow_stale_mult"))

    weights = {
        "exchange_flow": _req_pos_float(cfg, "onchain_flow", "weight_exchange_flow"),
        "whale_liquidation": _req_pos_float(cfg, "onchain_flow", "weight_whale_liquidation"),
        "stablecoin_liquidity": _req_pos_float(cfg, "onchain_flow", "weight_stablecoin_liquidity"),
        "onchain_context": _req_pos_float(cfg, "onchain_flow", "weight_onchain_context"),
    }
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"[onchain_flow] weights must sum to 1.00, got {sum(weights.values()):.6f}")

    seed: Dict[str, Dict[str, Any]] = {}
    if cfg.has_section("onchain_watchlist_seed"):
        for label, spec in cfg.items("onchain_watchlist_seed"):
            parts = [p.strip() for p in spec.split("|")]
            if len(parts) < 3 or not parts[0]:
                raise ValueError(f"Invalid [onchain_watchlist_seed] entry {label!r}: {spec!r}")
            seed[parts[0]] = {
                "address": parts[0],
                "label": label.strip(),
                "category": parts[1].lower(),
                "entity": parts[2],
                "notes": parts[3] if len(parts) > 3 else "",
                "active": True,
            }

    m: Mapping[str, Any]
    if isinstance(margins, Mapping):
        m = margins
    else:
        try:
            loaded_m = _load_margins()
            m = loaded_m if isinstance(loaded_m, Mapping) else {}
        except Exception:
            m = {}
    return OnChainFlowConfig(
        esplora_primary_base_url=_req_str(cfg, "onchain_flow", "esplora_primary_base_url").rstrip("/"),
        esplora_fallback_base_url=_req_str(cfg, "onchain_flow", "esplora_fallback_base_url").rstrip("/"),
        coinmetrics_asset_metrics_url=_req_str(cfg, "onchain_flow", "coinmetrics_asset_metrics_url"),
        coinmetrics_asset=_req_str(cfg, "onchain_flow", "coinmetrics_asset").lower(),
        coinmetrics_metrics=_req_csv(cfg, "onchain_flow", "coinmetrics_metrics"),
        defillama_stablecoins_url=_req_str(cfg, "onchain_flow", "defillama_stablecoins_url"),
        http_timeout_sec=_req_pos_float(cfg, "onchain_flow", "http_timeout_sec"),
        esplora_pacing_sec=_req_pos_float(cfg, "onchain_flow", "esplora_pacing_sec"),
        daily_flow_lookback_days=_req_pos_int(cfg, "onchain_flow", "daily_flow_lookback_days"),
        interval_sec=interval_sec,
        max_stale_sec=max_stale_sec,
        clean_min_days=_req_pos_int(cfg, "onchain_flow", "exchange_flow_clean_min_days"),
        trailing_days=_req_pos_int(cfg, "onchain_flow", "exchange_flow_trailing_days"),
        zscore_cap=_req_pos_float(cfg, "onchain_flow", "exchange_flow_zscore_cap"),
        zscore_slope=_req_pos_float(cfg, "onchain_flow", "exchange_flow_zscore_slope"),
        favorable_z=_req_float(cfg, "onchain_flow", "exchange_flow_favorable_z"),
        mad_outlier_z=_req_pos_float(cfg, "onchain_flow", "exchange_flow_mad_outlier_z"),
        reserve_sig_delta_btc=_req_pos_float(cfg, "onchain_flow", "exchange_reserve_sig_delta_btc"),
        reserve_max_adj=_req_pos_float(cfg, "onchain_flow", "exchange_reserve_max_adj"),
        whale_lookback_hours=_req_pos_int(cfg, "onchain_flow", "whale_lookback_hours"),
        whale_dormant_base_score=_req_pos_float(cfg, "onchain_flow", "whale_dormant_base_score"),
        whale_large_migration_noise_btc=_req_pos_float(cfg, "onchain_flow", "whale_large_migration_noise_btc"),
        whale_min_inbound_log_btc=_req_pos_float(cfg, "onchain_flow", "whale_min_inbound_log_btc"),
        stable_d24h_strong_usd=_req_pos_float(cfg, "onchain_flow", "stable_d24h_strong_usd"),
        stable_d7d_strong_usd=_req_pos_float(cfg, "onchain_flow", "stable_d7d_strong_usd"),
        mvrv_overheated=_req_pos_float(cfg, "onchain_flow", "mvrv_overheated"),
        mvrv_undervalued=_req_pos_float(cfg, "onchain_flow", "mvrv_undervalued"),
        mempool_high_fee_sat_vb=_req_pos_int(cfg, "onchain_flow", "mempool_high_fee_sat_vb"),
        mempool_extreme_fee_sat_vb=_req_pos_int(cfg, "onchain_flow", "mempool_extreme_fee_sat_vb"),
        weights=weights,
        risk_low_max=_req_pos_float(cfg, "onchain_flow", "risk_low_max"),
        risk_moderate_max=_req_pos_float(cfg, "onchain_flow", "risk_moderate_max"),
        risk_elevated_max=_req_pos_float(cfg, "onchain_flow", "risk_elevated_max"),
        risk_high_max=_req_pos_float(cfg, "onchain_flow", "risk_high_max"),
        stale_fail_safe_scale=_req_pos_float(cfg, "onchain_flow", "stale_fail_safe_scale"),
        min_confidence_full_scale=_req_pos_float(cfg, "onchain_flow", "min_confidence_full_scale"),
        exchange_entity_keywords=_req_csv(cfg, "onchain_flow", "exchange_entity_keywords", lower=True),
        whale_entity_keywords=_req_csv(cfg, "onchain_flow", "whale_entity_keywords", lower=True),
        watchlist_seed=seed,
        inflow_elevated_z=safe_pos_float(m.get("onchain_inflow_elevated_z"), 1.0) or 1.0,
        inflow_high_z=safe_pos_float(m.get("onchain_inflow_high_z"), 2.0) or 2.0,
        inflow_elevated_scale=safe_pos_float(m.get("onchain_inflow_elevated_scale"), 0.50) or 0.50,
        inflow_high_scale=safe_pos_float(m.get("onchain_inflow_high_scale"), 0.25) or 0.25,
        whale_warn_btc=safe_pos_float(m.get("onchain_whale_warn_btc"), 50.0) or 50.0,
        whale_critical_btc=safe_pos_float(m.get("onchain_whale_critical_btc"), 250.0) or 250.0,
    )


def resolve_onchain_flow_max_stale_sec(
    *,
    conf_path: Optional[str] = None,
    margins: Optional[Mapping[str, Any]] = None,
) -> float:
    """Single SSOT resolver for on-chain snapshot maximum freshness age (seconds)."""
    try:
        return load_onchain_flow_ssot_config(conf_path=conf_path, margins=margins).max_stale_sec
    except Exception:
        return 1800.0


class OnChainFeedContract(ABC):
    """Level 1 pure contract for on-chain telemetry producer feeds."""

    feed_name: str = ""

    @abstractmethod
    def collect(self, cfg: OnChainFlowConfig, now_ts: float, prev_collect: Mapping[str, Any], watchlist: Mapping[str, Mapping[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        raise NotImplementedError


class OnChainFeedBase(OnChainFeedContract):
    """Level 2 reusable base wrapping bounded timing and fault isolation."""

    def collect(
        self,
        cfg: OnChainFlowConfig,
        now_ts: float,
        prev_collect: Mapping[str, Any],
        watchlist: Mapping[str, Mapping[str, Any]],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            payload, status, count, err = self._fetch_impl(cfg, now_ts, prev_collect, watchlist)
        except Exception as exc:
            payload, status, count, err = {}, "error", 0, f"{type(exc).__name__}: {exc}"
        tel = {
            "feed_name": self.feed_name,
            "status": status,
            "records_collected": count,
            "duration_ms": safe_int((time.perf_counter() - t0) * 1000, 0) or 0,
            "ts": now_ts,
            "error_msg": err[:300],
        }
        return payload, tel

    @abstractmethod
    def _fetch_impl(
        self,
        cfg: OnChainFlowConfig,
        now_ts: float,
        prev_collect: Mapping[str, Any],
        watchlist: Mapping[str, Mapping[str, Any]],
    ) -> Tuple[Dict[str, Any], str, int, str]:
        raise NotImplementedError


class OnChainFeedFactory(LazyPluginRegistryFactory):
    """Declarative Level-3 registry for on-chain producer feeds."""

    _unknown_id_label = "onchain_feed"

    @classmethod
    def create(cls, feed_id: str) -> OnChainFeedBase:
        return cls._resolve_registered_class(feed_id)()

    @classmethod
    def keys(cls) -> Tuple[str, ...]:
        return tuple(cls._registry.keys())


class CoinMetricsExchangeFeed(OnChainFeedBase):
    feed_name = "coinmetrics_flows"

    def _fetch_impl(self, cfg: OnChainFlowConfig, now_ts: float, prev_collect: Mapping[str, Any], watchlist: Mapping[str, Mapping[str, Any]]) -> Tuple[Dict[str, Any], str, int, str]:
        start_iso = datetime.fromtimestamp(now_ts - cfg.daily_flow_lookback_days * 86400.0, tz=timezone.utc).strftime("%Y-%m-%dT00:00:00Z")
        qs = urllib.parse.urlencode({
            "assets": cfg.coinmetrics_asset,
            "metrics": ",".join(cfg.coinmetrics_metrics),
            "start_time": start_iso,
            "page_size": 1000,
        })
        payload = fetch_public_json(f"{cfg.coinmetrics_asset_metrics_url}?{qs}", timeout=cfg.http_timeout_sec)
        if not isinstance(payload, Mapping) or payload.get("error"):
            raise RuntimeError(f"CoinMetrics error: {payload}")

        rows: list[Dict[str, Any]] = []
        for item in payload.get("data") or []:
            in_btc = safe_float(item.get("FlowInExNtv"), default=None)
            out_btc = safe_float(item.get("FlowOutExNtv"), default=None)
            rows.append({
                "date_utc": str(item.get("time", ""))[:10],
                "source": "coinmetrics",
                "inflow_btc": in_btc,
                "outflow_btc": out_btc,
                "netflow_btc": round(in_btc - out_btc, 4) if (in_btc is not None and out_btc is not None) else None,
                "inflow_usd": safe_float(item.get("FlowInExUSD"), default=None),
                "outflow_usd": safe_float(item.get("FlowOutExUSD"), default=None),
                "exchange_supply_btc": safe_float(item.get("SplyExNtv"), default=None),
                "mvrv": safe_float(item.get("CapMVRVCur"), default=None),
                "price_usd": safe_float(item.get("PriceUSD"), default=None),
                "is_anomaly_outlier": False,
            })

        nfs = [r["netflow_btc"] for r in rows if r["netflow_btc"] is not None]
        if len(nfs) >= cfg.clean_min_days:
            med = statistics.median(nfs)
            mad = statistics.median([abs(x - med) for x in nfs]) or 1.0
            for r in rows:
                if r["netflow_btc"] is not None and abs(0.6745 * (r["netflow_btc"] - med) / mad) >= cfg.mad_outlier_z:
                    r["is_anomaly_outlier"] = True

        return {"exchange_flows_daily": rows}, "ok", len(rows), ""


class DefiLlamaStablecoinFeed(OnChainFeedBase):
    feed_name = "defillama_stablecoins"

    def _fetch_impl(self, cfg: OnChainFlowConfig, now_ts: float, prev_collect: Mapping[str, Any], watchlist: Mapping[str, Mapping[str, Any]]) -> Tuple[Dict[str, Any], str, int, str]:
        data = fetch_public_json(cfg.defillama_stablecoins_url, timeout=cfg.http_timeout_sec)
        assets = data.get("peggedAssets") if isinstance(data, Mapping) else []
        total = usdt = usdc = d24 = d7 = 0.0
        for a in assets or []:
            if not isinstance(a, Mapping) or a.get("pegType") != "peggedUSD":
                continue
            curr = safe_nonneg_float((a.get("circulating") or {}).get("peggedUSD"), 0.0) or 0.0
            prev_d = safe_nonneg_float((a.get("circulatingPrevDay") or {}).get("peggedUSD"), 0.0) or 0.0
            prev_w = safe_nonneg_float((a.get("circulatingPrevWeek") or {}).get("peggedUSD"), 0.0) or 0.0
            total += curr
            if prev_d > 0.0:
                d24 += curr - prev_d
            if prev_w > 0.0:
                d7 += curr - prev_w
            sym = str(a.get("symbol", "")).upper()
            if sym == "USDT":
                usdt = curr
            elif sym == "USDC":
                usdc = curr

        snap = {
            "ts": now_ts,
            "total_stablecoin_usd": round(total, 2),
            "usdt_circ_usd": round(usdt, 2),
            "usdc_circ_usd": round(usdc, 2),
            "stable_d24h_usd": round(d24, 2),
            "stable_d7d_usd": round(d7, 2),
        }
        return {"stablecoin_liquidity": snap}, "ok", 1, ""


class EsploraWalletFeed(OnChainFeedBase):
    feed_name = "esplora_wallets"

    @staticmethod
    def _esplora_json(cfg: OnChainFlowConfig, path: str) -> Any:
        last_err: Exception | None = None
        for base in (cfg.esplora_primary_base_url, cfg.esplora_fallback_base_url):
            try:
                return fetch_public_json(f"{base}{path}", timeout=cfg.http_timeout_sec)
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Esplora failed for {path}: {last_err}")

    def _fetch_impl(self, cfg: OnChainFlowConfig, now_ts: float, prev_collect: Mapping[str, Any], watchlist: Mapping[str, Mapping[str, Any]]) -> Tuple[Dict[str, Any], str, int, str]:
        active = [w for w in watchlist.values() if isinstance(w, Mapping) and w.get("active", True)]
        if not active:
            return {"wallets": [], "movements_24h": [], "mempool": None}, "skipped", 0, "empty_watchlist"

        prev_by_addr = {
            str(w.get("address", "")): w
            for w in (prev_collect.get("wallets") or [])
            if isinstance(w, Mapping)
        }
        cutoff_prev = now_ts - cfg.whale_lookback_hours * 3600.0
        prev_mvs_by_addr: Dict[str, list[Dict[str, Any]]] = {}
        for pmv in prev_collect.get("movements_24h") or ():
            if not isinstance(pmv, Mapping):
                continue
            if (safe_float(pmv.get("tx_ts"), 0.0) or 0.0) < cutoff_prev:
                continue
            touched: set[str] = set()
            if sa := str(pmv.get("source_address") or "").strip():
                touched.add(sa)
            if isinstance(pmv.get("source_addresses"), (list, tuple)):
                for sa2 in pmv["source_addresses"]:
                    if s2 := str(sa2 or "").strip():
                        touched.add(s2)
            if da := str(pmv.get("dest_address") or "").strip():
                touched.add(da)
            for t_addr in touched:
                prev_mvs_by_addr.setdefault(t_addr, []).append(dict(pmv))

        exchange_map = {str(w["address"]): w for w in active if w.get("category") in ("exchange_cold", "exchange_hot")}
        whale_addrs = {str(w["address"]) for w in active if w.get("category") in ("satoshi_whale", "custom_whale")}
        wallets_out: list[Dict[str, Any]] = []
        movements: list[Dict[str, Any]] = []
        errors: list[str] = []

        for item in active:
            addr = str(item["address"])
            cat = str(item.get("category", "custom_whale"))
            prev_w = prev_by_addr.get(addr)
            prev_addr_mvs = [
                {**m, "dest_is_exchange": str(m.get("dest_address") or "") in exchange_map}
                for m in (prev_mvs_by_addr.get(addr) or ())
            ]
            has_unconf_prev = any(m.get("confirmed") is False for m in prev_addr_mvs)
            try:
                info = self._esplora_json(cfg, f"/address/{addr}")
                cs, ms = (info.get("chain_stats") or {}), (info.get("mempool_stats") or {})
                conf = round(((cs.get("funded_txo_sum", 0) or 0) - (cs.get("spent_txo_sum", 0) or 0)) / _SATS_PER_BTC, 8)
                unconf = round(((ms.get("funded_txo_sum", 0) or 0) - (ms.get("spent_txo_sum", 0) or 0)) / _SATS_PER_BTC, 8)
                tx_cnt = (safe_int(cs.get("tx_count"), 0) or 0) + (safe_int(ms.get("tx_count"), 0) or 0)

                if prev_w is not None:
                    prev_unconf = safe_float(prev_w.get("unconfirmed_btc"), 0.0) or 0.0
                    prev_tot = (safe_float(prev_w.get("confirmed_btc"), 0.0) or 0.0) + prev_unconf
                    delta_btc = round((conf + unconf) - prev_tot, 8)
                    delta_tx = tx_cnt - (safe_int(prev_w.get("tx_count"), 0) or 0)
                else:
                    prev_unconf = 0.0
                    delta_btc, delta_tx = 0.0, 0

                is_whale_cat = cat in ("satoshi_whale", "custom_whale")
                is_exchange_cat = cat in ("exchange_cold", "exchange_hot")
                addr_unchanged_dormant = (
                    prev_w is not None
                    and str(prev_w.get("category") or "") == cat
                    and delta_tx == 0
                    and delta_btc == 0.0
                    and unconf == 0.0
                    and prev_unconf == 0.0
                    and not has_unconf_prev
                )
                need_tx_inspect = (
                    (is_whale_cat and not addr_unchanged_dormant)
                    or (
                        is_exchange_cat
                        and (
                            abs(unconf) >= cfg.whale_min_inbound_log_btc
                            or delta_btc >= cfg.whale_min_inbound_log_btc
                            or has_unconf_prev
                        )
                    )
                    or (not is_whale_cat and not is_exchange_cat and abs(unconf) >= cfg.whale_min_inbound_log_btc)
                )
                # Inspect /txs BEFORE committing updated tx_count/confirmed_btc to wallets_out so a transient /txs
                # error never advances prev_w and blinds future addr_unchanged_dormant checks.
                addr_mvs = (
                    self._inspect_txs(cfg, addr, cat, str(item.get("label", "")), exchange_map, now_ts, whale_addrs=whale_addrs)
                    if need_tx_inspect
                    else prev_addr_mvs
                )
                movements.extend(addr_mvs)
                wallets_out.append({
                    "address": addr,
                    "label": str(item.get("label", addr[:12])),
                    "category": cat,
                    "entity": str(item.get("entity", "Unknown")),
                    "confirmed_btc": conf,
                    "unconfirmed_btc": unconf,
                    "tx_count": tx_cnt,
                    "delta_btc_prev": delta_btc,
                    "delta_tx_prev": delta_tx,
                    "ts": now_ts,
                })
                time.sleep(cfg.esplora_pacing_sec)
            except Exception as exc:
                errors.append(f"{item.get('label', addr[:10])}: {exc}")
                # Preserve prior wallet checkpoint and immutable <24h movements on transient API failures.
                if prev_w is not None:
                    wallets_out.append(dict(prev_w))
                if prev_addr_mvs:
                    movements.extend(prev_addr_mvs)

        mempool_snap: Optional[Dict[str, Any]] = None
        try:
            mp = self._esplora_json(cfg, "/mempool")
            fees = self._esplora_json(cfg, "/v1/fees/recommended")
            mempool_snap = {
                "ts": now_ts,
                "tx_count": safe_int(mp.get("count"), 0) or 0,
                "vsize_mb": round((safe_int(mp.get("vsize"), 0) or 0) / 1_000_000.0, 2),
                "fastest_fee_sat_vb": safe_int(fees.get("fastestFee"), 0) or 0,
                "half_hour_fee_sat_vb": safe_int(fees.get("halfHourFee"), 0) or 0,
            }
        except Exception as exc:
            errors.append(f"mempool: {exc}")

        status = "ok" if not errors else ("partial" if wallets_out or mempool_snap else "error")
        norm_movements = normalize_whale_movements(movements)
        return {"wallets": wallets_out, "movements_24h": norm_movements, "mempool": mempool_snap}, status, len(wallets_out) + len(norm_movements), "; ".join(errors[:5])

    def _inspect_txs(
        self,
        cfg: OnChainFlowConfig,
        addr: str,
        cat: str,
        label: str,
        exchange_map: Mapping[str, Mapping[str, Any]],
        now_ts: float,
        *,
        whale_addrs: Optional[set[str]] = None,
    ) -> list[Dict[str, Any]]:
        txs = self._esplora_json(cfg, f"/address/{addr}/txs")
        cutoff = now_ts - cfg.whale_lookback_hours * 3600.0
        out: list[Dict[str, Any]] = []
        tracked_in_addrs = (whale_addrs | {addr}) if whale_addrs else {addr}
        for tx in (txs or [])[:10]:
            st = tx.get("status") or {}
            is_confirmed = bool(st.get("confirmed"))
            block_height = safe_int(st.get("block_height"), default=None) if is_confirmed else None
            bt = safe_float(st.get("block_time"), default=None)
            tx_ts = bt if bt else now_ts
            if tx_ts < cutoff:
                continue
            txid = str(tx.get("txid", "")).strip()
            vin, vout = tx.get("vin") or [], tx.get("vout") or []
            in_self = sum((v.get("prevout") or {}).get("value", 0) for v in vin if (v.get("prevout") or {}).get("scriptpubkey_address") == addr)
            in_tracked = sum((v.get("prevout") or {}).get("value", 0) for v in vin if (v.get("prevout") or {}).get("scriptpubkey_address") in tracked_in_addrs)
            has_p2pk = any((v.get("prevout") or {}).get("scriptpubkey_type") == "p2pk" for v in vin)
            if in_self > 0:
                budget = round(max(in_self, in_tracked) / _SATS_PER_BTC, 8)  # tx-level cap, spent on exchange outputs first
                for vout_idx, o in sorted(enumerate(vout), key=lambda io: io[1].get("scriptpubkey_address") not in exchange_map):
                    dest = o.get("scriptpubkey_address") or "unknown"
                    amt = min(round((o.get("value", 0) or 0) / _SATS_PER_BTC, 8), budget)
                    if dest == addr or amt < 0.01:
                        continue
                    budget = round(budget - amt, 8)
                    rec: Dict[str, Any] = {
                        "tx_ts": tx_ts,
                        "txid": txid,
                        "vout_index": vout_idx,
                        "direction": "outflow",
                        "source_address": addr,
                        "source_addresses": [addr],
                        "source_category": cat,
                        "dest_address": dest,
                        "dest_is_exchange": dest in exchange_map,
                        "amount_btc": amt,
                        "confirmed": is_confirmed,
                        "is_p2pk_legacy": has_p2pk,
                    }
                    if block_height is not None:
                        rec["block_height"] = block_height
                    out.append(rec)
            else:
                matching_vouts = [
                    (vout_idx, round((o.get("value", 0) or 0) / _SATS_PER_BTC, 8))
                    for vout_idx, o in enumerate(vout)
                    if o.get("scriptpubkey_address") == addr
                ]
                amt_in_total = sum(amt for _, amt in matching_vouts)
                if amt_in_total >= cfg.whale_min_inbound_log_btc:
                    for vout_idx, amt in matching_vouts:
                        if amt < 0.01:
                            continue
                        rec_in: Dict[str, Any] = {
                            "tx_ts": tx_ts,
                            "txid": txid,
                            "vout_index": vout_idx,
                            "direction": "satoshi_migration" if has_p2pk else "inflow",
                            "source_address": "p2pk_satoshi" if has_p2pk else "external",
                            "source_addresses": ["p2pk_satoshi" if has_p2pk else "external"],
                            "source_category": "p2pk_satoshi" if has_p2pk else "external",
                            "dest_address": addr,
                            "dest_is_exchange": addr in exchange_map,
                            "amount_btc": amt,
                            "confirmed": is_confirmed,
                            "is_p2pk_legacy": has_p2pk,
                        }
                        if block_height is not None:
                            rec_in["block_height"] = block_height
                        out.append(rec_in)
        return out


for _feed_cls in (CoinMetricsExchangeFeed, DefiLlamaStablecoinFeed, EsploraWalletFeed):
    OnChainFeedFactory.register(_feed_cls.feed_name, _feed_cls)


class OnChainFlowCollector:
    """Dual-mode SSOT collector: Producer (`run_once`) vs Passive Read-Only Consumer (`fetch`)."""

    MODULE_NAME = "onchain_flow_collector"

    def __init__(
        self,
        *,
        start_sync: bool = False,
        cachedb_dir: Optional[str] = None,
        statedb_dir: Optional[str] = None,
        conf_path: Optional[str] = None,
        margins: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.start_sync = bool(start_sync)
        self.cachedb_dir = cachedb_dir
        self.conf_path = conf_path
        self.margins = margins
        self._max_stale_sec: Optional[float] = None
        self.collect_path = (
            os.path.join(cachedb_dir, "telemetry", CACHE_ONCHAIN_FLOW_COLLECT_FILENAME)
            if cachedb_dir
            else str(resolve_cachedb_filepath(cache_path(CACHE_ONCHAIN_FLOW_COLLECT_FILENAME)))
        )
        self.eval_path = (
            os.path.join(cachedb_dir, "telemetry", CACHE_ONCHAIN_FLOW_EVAL_FILENAME)
            if cachedb_dir
            else str(resolve_cachedb_filepath(cache_path(CACHE_ONCHAIN_FLOW_EVAL_FILENAME)))
        )
        self.watchlist_path = (
            os.path.join(statedb_dir, "system", ONCHAIN_WATCHLIST_STATE_FILENAME)
            if statedb_dir
            else str(resolve_statedb_filepath(state_path(ONCHAIN_WATCHLIST_STATE_FILENAME)))
        )

    def _resolve_max_stale_sec(self) -> float:
        if self._max_stale_sec is None:
            self._max_stale_sec = resolve_onchain_flow_max_stale_sec(
                conf_path=self.conf_path, margins=self.margins
            )
        return self._max_stale_sec

    def fetch(
        self,
        symbol: str = "BTCUSDC",
        *,
        now: Optional[float] = None,
        allow_network: bool = False,
        allow_stale: bool = False,
    ) -> Optional[OnChainFlowEvalSnapshot]:
        """Passive read-only consumer entrypoint for external_order_guard.py (0 ms, repair_files=False)."""
        if allow_network:
            _, eval_snap = self.run_once(now_ts=now)
            return eval_snap
        raw = read_json_dict(self.eval_path, default=None, recover_previous=True, repair_files=False)
        if not isinstance(raw, Mapping):
            return None
        snap = OnChainFlowEvalSnapshot.from_dict(raw)
        if not allow_stale and not is_onchain_snapshot_fresh(snap, resolve_now_ts(now), self._resolve_max_stale_sec()):
            return None
        return snap

    def read_brief_signal(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        cfg = load_onchain_flow_ssot_config(conf_path=self.conf_path, margins=self.margins)
        snap = self.fetch(allow_network=False, allow_stale=True)
        return format_brief_onchain_signal(snap, now_ts=resolve_now_ts(now), max_age_sec=cfg.max_stale_sec)

    def run_once(self, *, now_ts: Optional[float] = None) -> Tuple[Dict[str, Any], OnChainFlowEvalSnapshot]:
        """Producer-only parallel collection + pure evaluation + atomic publication (single-writer locked)."""
        with generation_file_lock(self.collect_path):
            return self._run_once_locked(now_ts=now_ts)

    def _run_once_locked(self, *, now_ts: Optional[float] = None) -> Tuple[Dict[str, Any], OnChainFlowEvalSnapshot]:
        ts = resolve_now_ts(now_ts)
        cfg = load_onchain_flow_ssot_config(conf_path=self.conf_path, margins=self.margins)
        utc_now = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        wl_doc = OnchainWatchlistStateStore.read_watchlist_doc(self.watchlist_path)
        existing_addrs = wl_doc.get("addresses") if isinstance(wl_doc.get("addresses"), dict) else {}
        missing_seed = {k: v for k, v in cfg.watchlist_seed.items() if k not in existing_addrs}
        if missing_seed:
            wl_doc = OnchainWatchlistStateStore.upsert_entries(self.watchlist_path, missing_seed, updated_utc=utc_now)
        watchlist = wl_doc.get("addresses") if isinstance(wl_doc.get("addresses"), dict) else dict(cfg.watchlist_seed)

        prev_collect = read_json_dict(self.collect_path, default={}, recover_previous=True, repair_files=False) or {}
        feeds = [OnChainFeedFactory.create(k) for k in OnChainFeedFactory.keys()]
        merged: Dict[str, Any] = {}
        telemetry: list[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=len(feeds), thread_name_prefix="onchain-feed") as pool:
            futs = [pool.submit(f.collect, cfg, ts, prev_collect, watchlist) for f in feeds]
            for fut in as_completed(futs):
                payload, tel = fut.result()
                merged.update(payload)
                telemetry.append(tel)
        telemetry.sort(key=lambda t: str(t.get("feed_name", "")))

        any_feed_ok = any(t.get("status") in ("ok", "partial") for t in telemetry)
        core_feed_ok = any(
            t.get("feed_name") in ("coinmetrics_flows", "esplora_wallets")
            and t.get("status") in ("ok", "partial")
            for t in telemetry
        )
        all_feeds_ok = all(t.get("status") in ("ok", "skipped") for t in telemetry)
        eff_collected_ts = ts if core_feed_ok else (safe_float(prev_collect.get("collected_ts"), default=None) or ts)
        eff_collected_utc = (
            utc_now
            if core_feed_ok
            else str(prev_collect.get("collected_utc") or utc_now)
        )
        # Preserve prior valid feed data on individual feed timeout/error so transient API hiccups never
        # overwrite active GI_ONCHAIN protection with empty arrays. Only bump collected_ts / eval.ts when
        # at least one core GI_ONCHAIN feed (coinmetrics_flows or esplora_wallets) succeeded so DefiLlama-only
        # refreshes cannot keep stale whale/exchange snapshots artificially fresh forever.
        collect_doc: Dict[str, Any] = {
            "schema_version": "1.0",
            "collected_ts": eff_collected_ts,
            "collected_utc": eff_collected_utc,
            "asset": cfg.coinmetrics_asset.upper(),
            "wallets": merged.get("wallets") if "wallets" in merged else (prev_collect.get("wallets") or []),
            "movements_24h": (
                merged.get("movements_24h")
                if "movements_24h" in merged
                else (prev_collect.get("movements_24h") or [])
            ),
            "exchange_flows_daily": (
                merged.get("exchange_flows_daily")
                if "exchange_flows_daily" in merged
                else (prev_collect.get("exchange_flows_daily") or [])
            ),
            "stablecoin_liquidity": (
                merged.get("stablecoin_liquidity")
                if "stablecoin_liquidity" in merged
                else prev_collect.get("stablecoin_liquidity")
            ),
            "mempool": merged.get("mempool") if "mempool" in merged else prev_collect.get("mempool"),
            "feed_telemetry": telemetry,
        }
        if core_feed_ok or not prev_collect:
            atomic_write_json(self.collect_path, collect_doc)
            eval_snap = OnChainFlowEvaluator.evaluate(collect_doc, cfg, now_ts=ts)
            atomic_write_json(self.eval_path, eval_snap.to_dict())
        else:
            eval_snap = OnChainFlowEvaluator.evaluate(collect_doc, cfg, now_ts=ts)

        status_lbl = "ok" if all_feeds_ok else ("partial" if core_feed_ok else ("degraded" if any_feed_ok else "error"))
        hb_path = os.path.join(self.cachedb_dir, f"{self.MODULE_NAME}.heartbeat") if self.cachedb_dir else None
        touch_module_heartbeat(
            self.MODULE_NAME,
            force=True,
            now=ts,
            status={"status": status_lbl, "ts": ts, "regime": eval_snap.regime, "score": eval_snap.composite_score},
            intervals={"onchain_flow_sec": cfg.interval_sec, "max_stale_sec": cfg.max_stale_sec},
            extra={"action_bias": eval_snap.action_bias, "confidence": eval_snap.confidence},
            path=hb_path,
        )
        return collect_doc, eval_snap


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="mptrade Bitcoin On-Chain Flow Producer")
    parser.add_argument("--once", action="store_true", help="Run one parallel collection + evaluation cycle")
    parser.add_argument("--signal", action="store_true", help="Print passive read-only brief AI signal (zero network)")
    args = parser.parse_args(argv)

    collector = OnChainFlowCollector(start_sync=False)
    if args.signal:
        print(collector.read_brief_signal())
        return 0

    single_instance("onchain_flow_collector")
    _, ev = collector.run_once()
    print(
        f"[onchain_flow_collector] score={ev.composite_score:.2f} ({ev.risk_level}) "
        f"regime={ev.regime} z={ev.exchange_flow_zscore} whale={ev.whale_state} "
        f"bias={ev.action_bias} mult={ev.max_position_multiplier}x conf={ev.confidence:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
