"""Binance top-trader whale positioning and Open Interest flow collector.

Fetches public, unauthenticated metrics from Binance Futures:
- topLongShortPositionRatio: Long/short ratio of the top 20% largest balance accounts (whales).
- takerlongshortRatio: Taker buy volume vs taker sell volume (whale aggression).
- openInterestHist: Historical Open Interest flow (USD & coin amounts).
- Evaluates OI-Price divergence regimes (accumulation vs short-covering vs distribution).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from botcore import (
    clean_scale,
    is_cache_fresh,
    normalize_epoch_sec,
    normalize_timestamp_ms,
    obj_attr,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import (
    cache_symbol_variants,
    normalize_cache_base_asset,
    resolve_binance_lookup_symbol,
    telemetry_cache_file_path,
)
from state_io import read_json_dict
from intelligence.external.collectors.base_collector import (
    TelemetryCollectorFactory,
    _clean_dict_float,
    _clean_snapshot_symbol,
    _clean_snapshot_ts,
    _DiskBackedSymbolCollector,
    _has_hyperliquid_instrument,
)
from intelligence.macro_sentiment_ssot import (
    EQUITY_FLOW_HORIZON_SEC,
    _extract_sorted_ts_px,
    fetch_public_json,
    filter_bars_within_horizon,
)
from providers.ohlc_utils import split_bar_clv_turnover_usd

logger = logging.getLogger("intelligence.external.whale_positioning")


@dataclass(frozen=True)
class WhalePositioningSnapshot:
    """Consolidated snapshot of whale positioning and OI flow."""

    symbol: str
    top_traders_long_ratio: float      # e.g. 1.83
    top_traders_long_pct: float        # e.g. 0.647 (64.7% longs)
    taker_buy_sell_ratio: float        # e.g. 1.43 (>1.0 = aggressive taker buying)
    taker_buy_vol_usd: float
    taker_sell_vol_usd: float
    open_interest_usd: float
    open_interest_1h_change_pct: float # e.g. +2.5%
    divergence_regime: str             # "accumulation", "short_covering", "aggressive_shorting", "long_liquidation", "neutral", "short_squeeze", "short_squeeze_primed", "long_unwinding"
    ts: float
    funding_rate: Optional[float] = None
    taker_ratio_5m: Optional[float] = None
    taker_ratio_1h: Optional[float] = None
    taker_ratio_4h: Optional[float] = None
    cvd_5m_usd: Optional[float] = None
    cvd_1h_usd: Optional[float] = None
    cvd_4h_usd: Optional[float] = None
    taker_bar_ts_ms: Optional[int] = None
    open_interest_15m_change_pct: Optional[float] = None
    perp_flow_source: Optional[str] = None
    funding_interval_hours: Optional[float] = None

    to_dict = asdict

    @classmethod
    def from_dict(cls, data: Dict[str, Any], symbol: str = "") -> WhalePositioningSnapshot:
        if not isinstance(data, dict):
            data = {}
        raw_reg = data.get("divergence_regime") if data.get("divergence_regime") is not None else data.get("div_regime")
        reg_str = raw_reg.strip() if isinstance(raw_reg, str) and raw_reg.strip() else "neutral"
        raw_long_val = data.get("top_traders_long_pct") if data.get("top_traders_long_pct") is not None else data.get("whale_long_pct")
        long_pct_clean = clean_scale(raw_long_val, default=0.5, allow_percent=True, clamp=True)
        raw_pfs = data.get("perp_flow_source")
        pfs_str = raw_pfs.strip() if isinstance(raw_pfs, str) and raw_pfs.strip() else None
        return cls(
            symbol=_clean_snapshot_symbol(data, symbol),
            top_traders_long_ratio=_clean_dict_float(data, "top_traders_long_ratio", 1.0, "whale_long_ratio", nonneg=True),
            top_traders_long_pct=long_pct_clean,
            taker_buy_sell_ratio=_clean_dict_float(data, "taker_buy_sell_ratio", 1.0, nonneg=True),
            taker_buy_vol_usd=_clean_dict_float(data, "taker_buy_vol_usd", 0.0, nonneg=True),
            taker_sell_vol_usd=_clean_dict_float(data, "taker_sell_vol_usd", 0.0, nonneg=True),
            open_interest_usd=_clean_dict_float(data, "open_interest_usd", 0.0, "oi_usd", nonneg=True),
            open_interest_1h_change_pct=_clean_dict_float(data, "open_interest_1h_change_pct", 0.0, "oi_1h_chg_pct"),
            divergence_regime=reg_str,
            ts=_clean_snapshot_ts(data),
            funding_rate=safe_float(data.get("funding_rate"), default=None),
            taker_ratio_5m=safe_pos_float(data.get("taker_ratio_5m"), default=None),
            taker_ratio_1h=safe_pos_float(data.get("taker_ratio_1h"), default=None),
            taker_ratio_4h=safe_pos_float(data.get("taker_ratio_4h"), default=None),
            cvd_5m_usd=safe_float(data.get("cvd_5m_usd"), default=None),
            cvd_1h_usd=safe_float(data.get("cvd_1h_usd"), default=None),
            cvd_4h_usd=safe_float(data.get("cvd_4h_usd"), default=None),
            taker_bar_ts_ms=normalize_timestamp_ms(data.get("taker_bar_ts_ms"), default=None),
            open_interest_15m_change_pct=safe_float(
                data.get("open_interest_15m_change_pct")
                if data.get("open_interest_15m_change_pct") is not None
                else data.get("oi_15m_chg_pct"),
                default=None,
            ),
            perp_flow_source=pfs_str,
            funding_interval_hours=safe_pos_float(data.get("funding_interval_hours"), default=None),
        )


class WhalePositioningCollector(_DiskBackedSymbolCollector):
    """Collects and caches Binance Futures top trader and open interest metrics."""

    cls_name = "WhalePositioningCollector"
    COLLECTOR_ID = "external_whale_positioning"
    _DISK_FILE_PREFIX = "whale_snapshot"
    _SNAPSHOT_CLS = WhalePositioningSnapshot
    _SKIP_TOKENIZED_XSTOCKS = True
    _DEFAULT_DISK_TTL_SEC = 180.0
    _FALLBACK_CACHE_TTL_SEC = 120.0
    _FALLBACK_DISK_TTL_SEC = 300.0

    def _resolve_price_1h_change_pct(self, symbol: str) -> float:
        """Resolve 1-hour price change percentage from cached price history (0 ms local)."""
        cache_dir = self._effective_cache_dir()
        if not cache_dir or not isinstance(symbol, str) or not symbol.strip():
            return 0.0
        try:
            series_24h, _ = TelemetryCollectorFactory.get_price_series_loader().collect(
                cache_dir, symbol.upper(), include_7d=False
            )
            pts = _extract_sorted_ts_px(series_24h or [])
            if len(pts) >= 2:
                now_ms, latest_p = pts[-1]
                target_ms = now_ms - 3_600_000.0
                ref_p = next(
                    (pt[1] for pt in reversed(pts) if pt[0] <= target_ms),
                    pts[0][1],
                )
                if ref_p > 0:
                    return (latest_p - ref_p) / ref_p * 100.0
        except Exception as e:
            logger.debug("Failed calculating 1h price change from cache for %s: %s", symbol, e)
        return 0.0

    def _resolve_cached_funding_rate(self, symbol: str, now: Optional[float] = None) -> Optional[float]:
        """Lookup cached 8h-equivalent funding rate from derivatives telemetry if available and fresh."""
        if not self._effective_cache_dir() or not isinstance(symbol, str) or not symbol.strip():
            return None
        try:
            now_ts = resolve_now_ts(now)
            max_age = max(self.cache_ttl_sec, self.disk_ttl_sec)
            for s in cache_symbol_variants(symbol):
                if not (p := telemetry_cache_file_path(self.cache_dir, "derivatives_telemetry", s)):
                    continue
                try:
                    d = self._read_disk_json(p)
                    if isinstance(d, dict) and is_cache_fresh(d.get("ts"), now_ts, max_age):
                        if (ann_val := safe_float(d.get("funding_annualized_pct"), default=None)) is not None:
                            return ann_val / 109500.0
                        if (fr_val := safe_float(d.get("funding_rate"), default=None)) is not None:
                            itv_h = safe_pos_float(d.get("funding_interval_hours"), default=None)
                            return fr_val * (8.0 / itv_h) if itv_h is not None else fr_val
                except Exception:
                    continue
        except Exception as e:
            logger.debug("Failed reading funding rate from cache for %s: %s", symbol, e)
        return None

    @staticmethod
    def classify_regime(
        price_1h_change_pct: float,
        oi_change_pct: float,
        taker_ratio: float,
        funding_rate: Optional[float] = None,
        prev_regime: Optional[str] = None,
        top_long_pct: Optional[float] = None,
    ) -> str:
        """Classify derivatives OI-Price divergence regime with short squeeze & liquidation distinction.

        Correlates:
        1. Price 1h change (trend direction)
        2. Open Interest 1h change (capital expansion vs contraction)
        3. Taker Buy/Sell ratio (aggressive market execution dominance)
        4. Funding Rate (crowded short vs long pressure)
        """
        price_1h_change_pct = safe_float(price_1h_change_pct, default=0.0)
        oi_change_pct = safe_float(oi_change_pct, default=0.0)
        taker_ratio = safe_nonneg_float(taker_ratio, default=1.0)
        funding_rate = safe_float(funding_rate, default=None)
        top_long_pct = clean_scale(top_long_pct, default=None, allow_percent=True) if top_long_pct is not None else None
        prev_reg_norm = prev_regime.strip().lower() if isinstance(prev_regime, str) else ""
        # 1. Price rising (> +0.2%)
        if price_1h_change_pct > 0.2:
            if oi_change_pct > 0.3:
                # True accumulation vs Trapped shorts / Short Squeeze Primed
                is_trapped_shorts = (
                    taker_ratio >= 1.15
                    and (
                        (funding_rate is not None and funding_rate < -0.00005)
                        or prev_reg_norm in ("aggressive_shorting", "short_squeeze_primed")
                        or (top_long_pct is not None and top_long_pct < 0.45)
                    )
                )
                return "short_squeeze_primed" if is_trapped_shorts else "accumulation"
            elif oi_change_pct < -0.3:
                # Distinguish active short squeeze (forced buying cascade) from passive short covering (fakeout)
                if taker_ratio >= 1.25 or (oi_change_pct <= -2.5 and taker_ratio >= 1.10):
                    return "short_squeeze"
                return "short_covering"
            else:
                # Flat OI with rising price: check for trapped shorts pressure
                if taker_ratio >= 1.20 and (
                    prev_reg_norm in ("aggressive_shorting", "short_squeeze_primed")
                    or (funding_rate is not None and funding_rate < 0.0)
                ):
                    return "short_squeeze_primed"
                return "neutral"

        # 2. Price falling (< -0.2%)
        elif price_1h_change_pct < -0.2:
            if oi_change_pct > 0.3:
                # Aggressive short expansion vs mild short building
                return "aggressive_shorting" if (taker_ratio < 0.85 or oi_change_pct > 1.0) else "short_building"
            elif oi_change_pct < -0.3:
                # Distinguish forced liquidation cascade from orderly voluntary position unwinding
                is_severe_oi_drop = oi_change_pct <= -3.0
                is_aggressive_sell = taker_ratio < 0.85
                is_violent_dump = price_1h_change_pct < -1.5 and taker_ratio < 0.80
                if (is_severe_oi_drop and is_aggressive_sell) or is_violent_dump or (taker_ratio < 0.80 and oi_change_pct <= -1.5):
                    return "long_liquidation"
                return "long_unwinding"
            else:
                if taker_ratio < 0.80:
                    return "aggressive_shorting"
                return "neutral"

        # 3. Flat price (abs <= 0.2%): consolidation / range absorption
        else:
            if oi_change_pct > 0.8 and taker_ratio < 0.85:
                return "aggressive_shorting"
            elif oi_change_pct > 0.8 and taker_ratio > 1.15:
                if funding_rate is not None and funding_rate < -0.00005:
                    return "short_squeeze_primed"
                return "accumulation"
            return "neutral"

    def _resolve_previous_whale_state(
        self,
        symbol: str,
        now: float,
        cached: Any,
        *,
        oi_usd: Optional[float] = None,
        exact_only: bool = False,
        preserve_recent_oi_change: bool = False,
    ) -> tuple[Any, float, Optional[str]]:
        prev_snap = (
            (cached[1] if (isinstance(cached, tuple) and len(cached) >= 2) else cached)
            if cached
            else self._load_from_disk(symbol, now, ignore_ttl=True, exact_only=exact_only)
        )
        oi_chg_pct = 0.0
        if oi_usd is not None:
            prev_oi = safe_pos_float(obj_attr(prev_snap, "open_interest_usd", None), default=0.0) or 0.0
            oi_chg_pct = round(((oi_usd - prev_oi) / prev_oi) * 100.0, 2) if (oi_usd > 0.0 and prev_oi > 0.0) else 0.0
            if preserve_recent_oi_change and oi_chg_pct == 0.0 and prev_snap is not None:
                prev_ts = safe_pos_float(obj_attr(prev_snap, "ts", None), default=0.0) or 0.0
                if 0.0 <= (now - prev_ts) < 900.0:
                    oi_chg_pct = safe_float(obj_attr(prev_snap, "open_interest_1h_change_pct", None), default=0.0) or 0.0
        prev_reg = obj_attr(prev_snap, "divergence_regime", None) if prev_snap else None
        return prev_snap, oi_chg_pct, prev_reg

    def _fetch_equity_whale(
        self,
        symbol: str,
        now: float,
        price_1h_change_pct: float,
        cached: Any,
    ) -> Optional[WhalePositioningSnapshot]:
        resolved = self._resolve_equity_context_bars_and_price(
            symbol, now, require_positive_price=False
        )
        if resolved is None:
            return None
        ctx, bars, mark_px = resolved

        def _bars_buy_sell(bar_slice: list) -> tuple[float, float]:
            b_usd = 0.0
            s_usd = 0.0
            for idx, (_t, o_p, h_p, l_p, c_p, vol) in enumerate(bar_slice):
                if vol <= 0.0 or c_p <= 0.0:
                    continue
                prev_c = 0.0
                if h_p <= l_p:
                    prev_c = bar_slice[idx - 1][4] if idx > 0 else o_p
                    if abs(c_p - prev_c) <= 1e-9:
                        prev_c = next(
                            (b_prev[4] for b_prev in reversed(bars) if b_prev[0] < _t and abs(b_prev[4] - c_p) > 1e-9),
                            prev_c,
                        )
                b_bar, s_bar = split_bar_clv_turnover_usd(o_p, h_p, l_p, c_p, vol, prev_c)
                b_usd += b_bar
                s_usd += s_bar
            return round(b_usd, 2), round(s_usd, 2)

        def _horizon_stats(bar_slice: list) -> tuple[Optional[float], Optional[float]]:
            b_u, s_u = _bars_buy_sell(bar_slice)
            if (b_u + s_u) <= 0.0:
                return None, None
            r_val = round(b_u / s_u, 4) if b_u > 0.0 and s_u > 0.0 else (2.0 if b_u > 0.0 else 0.5)
            return r_val, round(b_u - s_u, 0)

        active_bars = [b for b in bars if b[5] > 0.0]
        bars_5m = filter_bars_within_horizon(active_bars, now, EQUITY_FLOW_HORIZON_SEC["5m"], max_bars=1)
        bars_15m = filter_bars_within_horizon(active_bars, now, EQUITY_FLOW_HORIZON_SEC["15m"], max_bars=3)
        bars_1h = filter_bars_within_horizon(active_bars, now, EQUITY_FLOW_HORIZON_SEC["1h"], max_bars=12)
        bars_4h = filter_bars_within_horizon(active_bars, now, EQUITY_FLOW_HORIZON_SEC["4h"], max_bars=48)
        taker_buy, taker_sell = _bars_buy_sell(bars_15m)
        taker_ratio = (
            round(taker_buy / taker_sell, 4)
            if taker_buy > 0.0 and taker_sell > 0.0
            else (1.25 if taker_buy > 0.0 else (0.8 if taker_sell > 0.0 else 1.0))
        )
        tr_5m, cvd_5m = _horizon_stats(bars_5m)
        tr_1h, cvd_1h = _horizon_stats(bars_1h) if len(bars_1h) >= 4 else (None, None)
        tr_4h, cvd_4h = _horizon_stats(bars_4h) if len(bars_4h) >= 13 else (None, None)
        taker_bar_ts_ms = normalize_timestamp_ms(bars_15m[-1][0], default=None) if bars_15m else None

        call_oi, put_oi, total_opt, _, oi_usd = self._extract_equity_options_oi(ctx, mark_px)
        if total_opt > 0.0:
            top_long_pct = round(call_oi / total_opt, 4)
            top_ratio = round(call_oi / put_oi, 4) if put_oi > 0.0 else 2.0
        else:
            b_1h, s_1h = _bars_buy_sell(bars_1h) if len(bars_1h) >= 4 else (taker_buy, taker_sell)
            top_long_pct = round(b_1h / (b_1h + s_1h), 4) if (b_1h + s_1h) > 0.0 else 0.5
            top_ratio = round(b_1h / s_1h, 4) if b_1h > 0.0 and s_1h > 0.0 else taker_ratio
            oi_usd = 0.0

        if abs(price_1h_change_pct) < 1e-6 and len(bars_1h) >= 12 and bars_1h[0][4] > 0.0:
            price_1h_change_pct = ((bars_1h[-1][4] - bars_1h[0][4]) / bars_1h[0][4]) * 100.0

        _, oi_chg_pct, prev_reg = self._resolve_previous_whale_state(
            symbol, now, cached, oi_usd=oi_usd, exact_only=True
        )
        funding_rate = 0.0
        regime = self.classify_regime(
            price_1h_change_pct=price_1h_change_pct,
            oi_change_pct=oi_chg_pct,
            taker_ratio=taker_ratio,
            funding_rate=funding_rate,
            prev_regime=prev_reg,
            top_long_pct=top_long_pct,
        )
        eq_snapshot = WhalePositioningSnapshot(
            symbol=symbol,
            top_traders_long_ratio=top_ratio,
            top_traders_long_pct=top_long_pct,
            taker_buy_sell_ratio=taker_ratio,
            taker_buy_vol_usd=taker_buy,
            taker_sell_vol_usd=taker_sell,
            open_interest_usd=oi_usd,
            open_interest_1h_change_pct=oi_chg_pct,
            divergence_regime=regime,
            ts=now,
            funding_rate=funding_rate,
            taker_ratio_5m=tr_5m,
            taker_ratio_1h=tr_1h,
            taker_ratio_4h=tr_4h,
            cvd_5m_usd=cvd_5m,
            cvd_1h_usd=cvd_1h,
            cvd_4h_usd=cvd_4h,
            taker_bar_ts_ms=taker_bar_ts_ms,
        )
        return self._commit_snapshot(symbol, now, eq_snapshot)

    def fetch(
        self,
        symbol: str,
        price_1h_change_pct: float = 0.0,
        allow_network: Optional[bool] = None,
        now: Optional[float] = None,
    ) -> Optional[WhalePositioningSnapshot]:
        """Fetch latest whale positioning metrics from public Binance Futures endpoints."""
        chg_in = safe_float(price_1h_change_pct, default=0.0)
        symbol, now, cached, ready, should_fetch = self._prepare_fetch_or_equity(
            symbol,
            allow_network,
            now,
            lambda s, n, c: self._fetch_equity_whale(
                s, n, self._resolve_price_1h_change_pct(s) if abs(chg_in) < 1e-6 else chg_in, c
            ),
            "equity whale positioning",
            logger,
        )
        if not should_fetch or symbol is None:
            return ready
        price_1h_change_pct = self._resolve_price_1h_change_pct(symbol) if abs(chg_in) < 1e-6 else chg_in

        lookup_sym = resolve_binance_lookup_symbol(symbol)
        try:
            # 1. Top Trader Long/Short Position Ratio (5m granularity for fresh intra-cycle updates)
            url_top = f"https://fapi.binance.com/futures/data/topLongShortPositionRatio?symbol={lookup_sym}&period=5m&limit=2"
            latest_top, _ = self._fetch_latest_json_row(url_top, "topLongShortPositionRatio", lookup_sym)
            top_ratio = _clean_dict_float(latest_top, "longShortRatio", 1.0)
            top_long_pct = clean_scale(latest_top.get("longAccount"), default=0.5, allow_percent=True)

            # 2. Taker Buy/Sell Volume Ratio (48x5m = 4h multi-horizon 5m/15m/1h/4h rolling windows for live CVD / taker flow)
            url_taker = f"https://fapi.binance.com/futures/data/takerlongshortRatio?symbol={lookup_sym}&period=5m&limit=48"
            latest_taker, data_taker = self._fetch_latest_json_row(url_taker, "takerlongshortRatio", lookup_sym)
            all_taker_rows = [r for r in (data_taker if isinstance(data_taker, list) else []) if isinstance(r, dict)] or [latest_taker]
            taker_bar_ts_ms = normalize_timestamp_ms(latest_taker.get("timestamp"), default=None)
            if taker_bar_ts_ms is None:
                bar_ts_vals = [
                    t_ms
                    for r in all_taker_rows
                    if (t_ms := normalize_timestamp_ms(r.get("timestamp"), default=None)) is not None
                ]
                taker_bar_ts_ms = max(bar_ts_vals) if bar_ts_vals else None
            taker_rows = all_taker_rows[-3:]
            taker_buy = sum(max(0.0, _clean_dict_float(r, "buyVol", 0.0)) for r in taker_rows)
            taker_sell = sum(max(0.0, _clean_dict_float(r, "sellVol", 0.0)) for r in taker_rows)
            taker_ratio = (
                round(taker_buy / taker_sell, 4)
                if taker_buy > 0.0 and taker_sell > 0.0
                else _clean_dict_float(latest_taker, "buySellRatio", 1.0)
            )
            def _horizon_taker_stats(rows_slice: list[Dict[str, Any]], px_mult: float) -> tuple[Optional[float], Optional[float]]:
                if not rows_slice:
                    return None, None
                b_sum = sum(max(0.0, _clean_dict_float(r, "buyVol", 0.0)) for r in rows_slice)
                s_sum = sum(max(0.0, _clean_dict_float(r, "sellVol", 0.0)) for r in rows_slice)
                r_val = round(b_sum / s_sum, 4) if b_sum > 0.0 and s_sum > 0.0 else None
                cvd_val = round((b_sum - s_sum) * (px_mult if px_mult > 0.0 else 1.0), 0) if (b_sum + s_sum) > 0.0 else None
                return r_val, cvd_val

            # 3. Open Interest History (13x5m = 1h rolling window for live 1h OI change and USD volume conversion)
            url_oi = f"https://fapi.binance.com/futures/data/openInterestHist?symbol={lookup_sym}&period=5m&limit=13"
            latest_oi, data_oi = self._fetch_latest_json_row(url_oi, "openInterestHist", lookup_sym)
            latest_oi_usd = max(0.0, _clean_dict_float(latest_oi, "sumOpenInterestValue", 0.0))
            latest_oi_coins = max(0.0, _clean_dict_float(latest_oi, "sumOpenInterest", 0.0))
            mark_px = 0.0
            if latest_oi_usd > 0.0 and latest_oi_coins > 0.0:
                mark_px = latest_oi_usd / latest_oi_coins
            else:
                mark_px = self._resolve_ssot_price(symbol, now=now) or 0.0
            if mark_px > 0.0:
                taker_buy = round(taker_buy * mark_px, 2)
                taker_sell = round(taker_sell * mark_px, 2)
            tr_5m, cvd_5m = _horizon_taker_stats(all_taker_rows[-1:], mark_px)
            tr_1h, cvd_1h = _horizon_taker_stats(all_taker_rows[-12:], mark_px) if len(all_taker_rows) >= 4 else (None, None)
            tr_4h, cvd_4h = _horizon_taker_stats(all_taker_rows[-48:], mark_px) if len(all_taker_rows) >= 13 else (None, None)
            perp_flow_source = "rest_taker_5m"
            ws_hub = getattr(self, "ws_hub", None)
            if ws_hub is not None and hasattr(ws_hub, "get_binance_futures_flow"):
                ws_flow = ws_hub.get_binance_futures_flow(lookup_sym, now=now)
                if (
                    (ws_flow is None or ws_flow.get("taker_ratio_1h") is None)
                    and getattr(ws_hub, "binance_futures_kline_stream", None) is not None
                ):
                    try:
                        seed_url = f"https://fapi.binance.com/fapi/v1/klines?symbol={lookup_sym}&interval=5m&limit=13"
                        raw_seed = fetch_public_json(seed_url, timeout=3.0)
                        if isinstance(raw_seed, list) and raw_seed:
                            ws_hub.seed_binance_futures_bars(lookup_sym, raw_seed, now=now)
                            ws_flow = ws_hub.get_binance_futures_flow(lookup_sym, now=now) or ws_flow
                    except Exception:
                        pass
                if isinstance(ws_flow, dict):
                    taker_buy = ws_flow["taker_buy_vol_usd"]
                    taker_sell = ws_flow["taker_sell_vol_usd"]
                    taker_ratio = ws_flow["taker_buy_sell_ratio"]
                    taker_bar_ts_ms = normalize_timestamp_ms(ws_flow.get("taker_bar_ts_ms"), default=taker_bar_ts_ms)
                    perp_flow_source = str(ws_flow.get("perp_flow_source") or "ws_kline_5m")
                    if ws_flow.get("taker_ratio_5m") is not None and ws_flow.get("cvd_5m_usd") is not None:
                        tr_5m = ws_flow["taker_ratio_5m"]
                        cvd_5m = ws_flow["cvd_5m_usd"]
                    if ws_flow.get("taker_ratio_1h") is not None and ws_flow.get("cvd_1h_usd") is not None:
                        tr_1h = ws_flow["taker_ratio_1h"]
                        cvd_1h = ws_flow["cvd_1h_usd"]
            oi_rows = [r for r in (data_oi if isinstance(data_oi, list) else []) if isinstance(r, dict)]
            prev_oi_dict = oi_rows[0] if len(oi_rows) >= 2 else None
            prev_oi_usd = (
                max(0.0, _clean_dict_float(prev_oi_dict, "sumOpenInterestValue", latest_oi_usd))
                if prev_oi_dict is not None
                else latest_oi_usd
            )
            if abs(price_1h_change_pct) < 1e-6 and mark_px > 0.0 and prev_oi_dict is not None:
                prev_oi_coins = max(0.0, _clean_dict_float(prev_oi_dict, "sumOpenInterest", 0.0))
                if prev_oi_usd > 0.0 and prev_oi_coins > 0.0:
                    prev_mark_px = prev_oi_usd / prev_oi_coins
                    if prev_mark_px > 0.0:
                        price_1h_change_pct = (mark_px - prev_mark_px) / prev_mark_px * 100.0
            oi_change_pct = ((latest_oi_usd - prev_oi_usd) / prev_oi_usd * 100.0) if prev_oi_usd > 0 else 0.0
            oi_15m_change_pct: Optional[float] = None
            if len(oi_rows) >= 4:
                prev_15m_oi = max(0.0, _clean_dict_float(oi_rows[-4], "sumOpenInterestValue", 0.0))
                if prev_15m_oi > 0.0:
                    oi_15m_change_pct = round(((latest_oi_usd - prev_15m_oi) / prev_15m_oi) * 100.0, 2) + 0.0

            # 4. Classify OI-Price divergence regime
            _, _, prev_reg = self._resolve_previous_whale_state(symbol, now, cached)
            funding_rate = self._resolve_cached_funding_rate(symbol, now=now)

            regime = self.classify_regime(
                price_1h_change_pct=price_1h_change_pct,
                oi_change_pct=oi_change_pct,
                taker_ratio=taker_ratio,
                funding_rate=funding_rate,
                prev_regime=prev_reg,
                top_long_pct=top_long_pct,
            )

            snapshot = WhalePositioningSnapshot(
                symbol=symbol,
                top_traders_long_ratio=top_ratio,
                top_traders_long_pct=top_long_pct,
                taker_buy_sell_ratio=taker_ratio,
                taker_buy_vol_usd=taker_buy,
                taker_sell_vol_usd=taker_sell,
                open_interest_usd=latest_oi_usd,
                open_interest_1h_change_pct=round(oi_change_pct, 2) + 0.0,
                divergence_regime=regime,
                ts=now,
                funding_rate=funding_rate,
                taker_ratio_5m=tr_5m,
                taker_ratio_1h=tr_1h,
                taker_ratio_4h=tr_4h,
                cvd_5m_usd=cvd_5m,
                cvd_1h_usd=cvd_1h,
                cvd_4h_usd=cvd_4h,
                taker_bar_ts_ms=taker_bar_ts_ms,
                open_interest_15m_change_pct=oi_15m_change_pct,
                perp_flow_source=perp_flow_source,
            )
            return self._commit_snapshot(symbol, now, snapshot)
        except Exception as e:
            try:
                if (hl_snap := self._fetch_hyperliquid_whale_fallback(symbol, price_1h_change_pct, now, cached)) is not None:
                    return hl_snap
            except Exception:
                pass
            return self._warn_and_fallback_stale(logger, "whale positioning", symbol, e, cached)

    def _fetch_hyperliquid_whale_fallback(
        self,
        symbol: str,
        price_1h_change_pct: float,
        now: float,
        cached: Any,
    ) -> Optional[WhalePositioningSnapshot]:
        """Fallback to Hyperliquid L1 recentTrades and metaAndAssetCtxs for HYPE/HL symbols."""
        if not _has_hyperliquid_instrument(symbol) or not (base_coin := normalize_cache_base_asset(symbol)):
            return None
        trades_raw = self._fetch_json_dict(
            f"https://api.hyperliquid.xyz/info?type=recentTrades&coin={base_coin}",
            "recentTrades",
            base_coin,
            timeout=4.0,
        )
        trades = trades_raw.get("result_list") if isinstance(trades_raw, dict) else None
        if not isinstance(trades, list) or not trades:
            return None
        taker_buy = 0.0
        taker_sell = 0.0
        hl_last_trade_ts_ms: Optional[int] = None
        for tr in trades:
            if not isinstance(tr, dict):
                continue
            if (tr_ms := normalize_timestamp_ms(tr.get("time"), default=None)) is not None:
                hl_last_trade_ts_ms = max(hl_last_trade_ts_ms or 0, tr_ms)
            px = safe_pos_float(tr.get("px"), default=0.0) or 0.0
            sz = safe_pos_float(tr.get("sz"), default=0.0) or 0.0
            side = str(tr.get("side") or "").strip().upper()
            if px > 0.0 and sz > 0.0:
                if side == "B":
                    taker_buy += px * sz
                elif side == "A":
                    taker_sell += px * sz
        taker_buy = round(taker_buy, 2)
        taker_sell = round(taker_sell, 2)
        taker_ratio = (
            round(taker_buy / taker_sell, 4)
            if taker_buy > 0.0 and taker_sell > 0.0
            else (9.99 if taker_buy > 0.0 else (0.0 if taker_sell > 0.0 else 1.0))
        )
        oi_usd = 0.0
        funding_rate = self._resolve_cached_funding_rate(symbol, now=now)
        funding_interval_hours: Optional[float] = 8.0 if funding_rate is not None else None
        funding_rate_8h_equiv = funding_rate
        try:
            ws_hub = getattr(self, "ws_hub", None)
            ctx = ws_hub.get_hyperliquid_asset_ctx(symbol, now=now) if ws_hub is not None else None
            if not isinstance(ctx, dict):
                ctx = self._fetch_hyperliquid_asset_ctx(symbol, timeout=4.0)
            if isinstance(ctx, dict):
                oi_c = max(0.0, _clean_dict_float(ctx, "openInterest", 0.0))
                m_px = max(0.0, _clean_dict_float(ctx, "markPx", 0.0, "oraclePx"))
                oi_usd = round(oi_c * m_px, 2)
                if funding_rate is None:
                    funding_rate = _clean_dict_float(ctx, "funding", 0.0)
                    funding_interval_hours = 1.0
                    # Hyperliquid quotes 1h funding; scale to 8h-equivalent only for classify_regime thresholds.
                    funding_rate_8h_equiv = funding_rate * 8.0
        except Exception:
            pass
        _, oi_chg_pct, prev_reg = self._resolve_previous_whale_state(
            symbol, now, cached, oi_usd=oi_usd, exact_only=True, preserve_recent_oi_change=True
        )
        regime = self.classify_regime(
            price_1h_change_pct=price_1h_change_pct,
            oi_change_pct=oi_chg_pct,
            taker_ratio=taker_ratio,
            funding_rate=funding_rate_8h_equiv,
            prev_regime=prev_reg,
            top_long_pct=0.5,
        )
        snapshot = WhalePositioningSnapshot(
            symbol=symbol,
            top_traders_long_ratio=1.0,
            top_traders_long_pct=0.5,
            taker_buy_sell_ratio=taker_ratio,
            taker_buy_vol_usd=taker_buy,
            taker_sell_vol_usd=taker_sell,
            open_interest_usd=oi_usd,
            open_interest_1h_change_pct=oi_chg_pct,
            divergence_regime=regime,
            ts=now,
            funding_rate=funding_rate,
            taker_ratio_5m=taker_ratio if (taker_buy + taker_sell) > 0.0 and taker_ratio > 0.0 else None,
            cvd_5m_usd=round(taker_buy - taker_sell, 0) if (taker_buy + taker_sell) > 0.0 else None,
            taker_bar_ts_ms=hl_last_trade_ts_ms,
            perp_flow_source="hl_recent_trades",
            funding_interval_hours=funding_interval_hours,
        )
        return self._commit_snapshot(symbol, now, snapshot)


TelemetryCollectorFactory.register(WhalePositioningCollector.COLLECTOR_ID, WhalePositioningCollector)
