"""Single-writer Producer collector & passive read-only reader for Bitcoin On-Chain Flow Intelligence.

Follows mptrade SSOT, SoC, 3-tier polymorphic design, and Producer-Consumer decoupling:
- Producer (`--once` via cron): sole writer of `cachedb/telemetry/onchain_flow_collect.json`,
  `cachedb/telemetry/onchain_flow_eval.json`, and `cachedb/system/heartbeat/onchain_flow_collector.heartbeat`.
- Passive Reader (`OnChainFlowCollector.fetch(..., allow_network=False)`): 0 ms read-only
  access for `external_order_guard.py` (`GI_ONCHAIN`). The AI supervisor reads the persisted eval through
  its sensor snapshot (`format_onchain_flow_summary_line`, Section 2).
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
    resolve_now_ts,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import (
    CACHE_ONCHAIN_FLOW_COLLECT_FILENAME,
    CACHE_ONCHAIN_FLOW_EVAL_FILENAME,
    cache_path,
    resolve_cachedb_filepath,
)
from core.heartbeat_runtime import touch_module_heartbeat
from core.http import fetch_public_json
from core.lock import single_instance
from guard_hierarchy import _load_margins
from intelligence.external.evaluators.onchain_flow_evaluator import (
    OnChainFlowConfig,
    OnChainFlowEvalSnapshot,
    OnChainFlowEvaluator,
    is_onchain_snapshot_fresh,
)
from state_io import atomic_write_json, generation_file_lock, read_json_dict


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


def _req_csv(cfg: Any, sec: str, key: str) -> Tuple[str, ...]:
    raw = _req_str(cfg, sec, key)
    items = tuple(t for t in (x.strip() for x in raw.replace("\n", ",").split(",")) if t)
    if not items:
        raise ValueError(f"Empty CSV list for [{sec}].{key}")
    return items


def load_onchain_flow_ssot_config(
    *,
    conf_path: Optional[str] = None,
    margins: Optional[Mapping[str, Any]] = None,
) -> OnChainFlowConfig:
    """Fail-fast SSOT loader reading [intervals] and [onchain_flow]."""
    path = conf_path or os.path.join(_ROOT, "macro_intelligence.conf")
    cfg = load_ini_config(path, preserve_case=True)
    if not cfg.has_section("onchain_flow"):
        raise KeyError(f"Missing required [onchain_flow] section in {path}")

    anchor = _req_pos_float(cfg, "intervals", "crypto_executor_interval_sec")
    interval_sec = anchor * _parse_ratio_val(_req_str(cfg, "intervals", "onchain_flow_interval_mult"))
    max_stale_sec = anchor * _parse_ratio_val(_req_str(cfg, "intervals", "onchain_flow_stale_mult"))

    weights = {
        "exchange_flow": _req_pos_float(cfg, "onchain_flow", "weight_exchange_flow"),
        "stablecoin_liquidity": _req_pos_float(cfg, "onchain_flow", "weight_stablecoin_liquidity"),
        "onchain_context": _req_pos_float(cfg, "onchain_flow", "weight_onchain_context"),
    }
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"[onchain_flow] weights must sum to 1.00, got {sum(weights.values()):.6f}")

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
        coinmetrics_asset_metrics_url=_req_str(cfg, "onchain_flow", "coinmetrics_asset_metrics_url"),
        coinmetrics_asset=_req_str(cfg, "onchain_flow", "coinmetrics_asset").lower(),
        coinmetrics_metrics=_req_csv(cfg, "onchain_flow", "coinmetrics_metrics"),
        defillama_stablecoins_url=_req_str(cfg, "onchain_flow", "defillama_stablecoins_url"),
        http_timeout_sec=_req_pos_float(cfg, "onchain_flow", "http_timeout_sec"),
        daily_flow_lookback_days=_req_pos_int(cfg, "onchain_flow", "daily_flow_lookback_days"),
        interval_sec=interval_sec,
        max_stale_sec=max_stale_sec,
        clean_min_days=_req_pos_int(cfg, "onchain_flow", "exchange_flow_clean_min_days"),
        trailing_days=_req_pos_int(cfg, "onchain_flow", "exchange_flow_trailing_days"),
        zscore_cap=_req_pos_float(cfg, "onchain_flow", "exchange_flow_zscore_cap"),
        zscore_slope=_req_pos_float(cfg, "onchain_flow", "exchange_flow_zscore_slope"),
        favorable_z=_req_float(cfg, "onchain_flow", "exchange_flow_favorable_z"),
        mad_outlier_z=_req_pos_float(cfg, "onchain_flow", "exchange_flow_mad_outlier_z"),
        stable_d24h_strong_usd=_req_pos_float(cfg, "onchain_flow", "stable_d24h_strong_usd"),
        stable_d7d_strong_usd=_req_pos_float(cfg, "onchain_flow", "stable_d7d_strong_usd"),
        mvrv_overheated=_req_pos_float(cfg, "onchain_flow", "mvrv_overheated"),
        mvrv_undervalued=_req_pos_float(cfg, "onchain_flow", "mvrv_undervalued"),
        weights=weights,
        risk_low_max=_req_pos_float(cfg, "onchain_flow", "risk_low_max"),
        risk_moderate_max=_req_pos_float(cfg, "onchain_flow", "risk_moderate_max"),
        risk_elevated_max=_req_pos_float(cfg, "onchain_flow", "risk_elevated_max"),
        risk_high_max=_req_pos_float(cfg, "onchain_flow", "risk_high_max"),
        stale_fail_safe_scale=_req_pos_float(cfg, "onchain_flow", "stale_fail_safe_scale"),
        min_confidence_full_scale=_req_pos_float(cfg, "onchain_flow", "min_confidence_full_scale"),
        inflow_elevated_z=safe_pos_float(m.get("onchain_inflow_elevated_z"), 1.0) or 1.0,
        inflow_high_z=safe_pos_float(m.get("onchain_inflow_high_z"), 2.0) or 2.0,
        inflow_elevated_scale=safe_pos_float(m.get("onchain_inflow_elevated_scale"), 0.50) or 0.50,
        inflow_high_scale=safe_pos_float(m.get("onchain_inflow_high_scale"), 0.25) or 0.25,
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
    def collect(self, cfg: OnChainFlowConfig, now_ts: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        raise NotImplementedError


class OnChainFeedBase(OnChainFeedContract):
    """Level 2 reusable base wrapping bounded timing and fault isolation."""

    def collect(self, cfg: OnChainFlowConfig, now_ts: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            payload, status, count, err = self._fetch_impl(cfg, now_ts)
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
    def _fetch_impl(self, cfg: OnChainFlowConfig, now_ts: float) -> Tuple[Dict[str, Any], str, int, str]:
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

    def _fetch_impl(self, cfg: OnChainFlowConfig, now_ts: float) -> Tuple[Dict[str, Any], str, int, str]:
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

    def _fetch_impl(self, cfg: OnChainFlowConfig, now_ts: float) -> Tuple[Dict[str, Any], str, int, str]:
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


for _feed_cls in (CoinMetricsExchangeFeed, DefiLlamaStablecoinFeed):
    OnChainFeedFactory.register(_feed_cls.feed_name, _feed_cls)


class OnChainFlowCollector:
    """Dual-mode SSOT collector: Producer (`run_once`) vs Passive Read-Only Consumer (`fetch`)."""

    MODULE_NAME = "onchain_flow_collector"

    def __init__(
        self,
        *,
        start_sync: bool = False,
        cachedb_dir: Optional[str] = None,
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
    ) -> Optional[OnChainFlowEvalSnapshot]:
        """Passive read-only consumer entrypoint for external_order_guard.py (0 ms, repair_files=False)."""
        if allow_network:
            _, eval_snap = self.run_once(now_ts=now)
            return eval_snap
        raw = read_json_dict(self.eval_path, default=None, recover_previous=True, repair_files=False)
        if not isinstance(raw, Mapping):
            return None
        snap = OnChainFlowEvalSnapshot.from_dict(raw)
        if not is_onchain_snapshot_fresh(snap, resolve_now_ts(now), self._resolve_max_stale_sec()):
            return None
        return snap

    def run_once(self, *, now_ts: Optional[float] = None) -> Tuple[Dict[str, Any], OnChainFlowEvalSnapshot]:
        """Producer-only parallel collection + pure evaluation + atomic publication (single-writer locked)."""
        with generation_file_lock(self.collect_path):
            return self._run_once_locked(now_ts=now_ts)

    def _run_once_locked(self, *, now_ts: Optional[float] = None) -> Tuple[Dict[str, Any], OnChainFlowEvalSnapshot]:
        ts = resolve_now_ts(now_ts)
        cfg = load_onchain_flow_ssot_config(conf_path=self.conf_path, margins=self.margins)
        prev_collect = read_json_dict(self.collect_path, default={}, recover_previous=True, repair_files=False) or {}
        feeds = [OnChainFeedFactory.create(k) for k in OnChainFeedFactory.keys()]
        merged: Dict[str, Any] = {}
        telemetry: list[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=len(feeds), thread_name_prefix="onchain-feed") as pool:
            for fut in as_completed([pool.submit(f.collect, cfg, ts) for f in feeds]):
                payload, tel = fut.result()
                merged.update(payload)
                telemetry.append(tel)
        telemetry.sort(key=lambda t: str(t.get("feed_name", "")))

        # A failed feed keeps its previous payload: the daily rows carry their own dates and the evaluator stops
        # trusting the series 72h after its last day, so a transient API error never blanks the guard.
        collect_doc: Dict[str, Any] = {
            "schema_version": "1.0",
            "collected_ts": ts,
            "collected_utc": datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "asset": cfg.coinmetrics_asset.upper(),
            "exchange_flows_daily": (
                merged["exchange_flows_daily"]
                if "exchange_flows_daily" in merged
                else (prev_collect.get("exchange_flows_daily") or [])
            ),
            "stablecoin_liquidity": (
                merged["stablecoin_liquidity"]
                if "stablecoin_liquidity" in merged
                else prev_collect.get("stablecoin_liquidity")
            ),
            "feed_telemetry": telemetry,
        }
        atomic_write_json(self.collect_path, collect_doc)
        eval_snap = OnChainFlowEvaluator.evaluate(collect_doc, cfg, now_ts=ts)
        atomic_write_json(self.eval_path, eval_snap.to_dict())

        ok_feeds = {t.get("feed_name") for t in telemetry if t.get("status") == "ok"}
        status_lbl = (
            "ok" if len(ok_feeds) == len(telemetry)
            else "partial" if CoinMetricsExchangeFeed.feed_name in ok_feeds
            else "degraded" if ok_feeds
            else "error"
        )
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
    parser.parse_args(argv)

    collector = OnChainFlowCollector(start_sync=False)
    single_instance("onchain_flow_collector")
    _, ev = collector.run_once()
    print(
        f"[onchain_flow_collector] score={ev.composite_score:.2f} ({ev.risk_level}) "
        f"regime={ev.regime} z={ev.exchange_flow_zscore} "
        f"bias={ev.action_bias} mult={ev.max_position_multiplier}x conf={ev.confidence:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
