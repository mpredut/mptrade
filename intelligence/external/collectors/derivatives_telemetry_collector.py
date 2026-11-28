"""Perpetual derivatives telemetry collector.

Collects public funding rates and open interest without private API credentials.
Used to detect extreme crowd positioning, leverage exhaustion, and funding squeeze.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from botcore import clean_upper_scalar, safe_pos_float
from cachepaths import resolve_binance_lookup_symbol
from instrument_registry import venue_for_symbol
from providers.base import MarketDataProvider
from intelligence.external.collectors.base_collector import (
    TelemetryCollectorFactory,
    _DiskBackedSymbolCollector,
    _clean_dict_float,
    _clean_snapshot_symbol,
    _clean_snapshot_ts,
)
from intelligence.macro_sentiment_ssot import fetch_public_json

logger = logging.getLogger("intelligence.external.derivatives_telemetry")


@dataclass(frozen=True)
class DerivativesTelemetry:
    """Normalized derivatives market state."""

    symbol: str
    funding_rate: float            # 8h rate (e.g. +0.0001 = 0.01% / 8h)
    predicted_funding_rate: float
    open_interest: float           # total open interest contracts/coins
    open_interest_usd: float       # total open interest in USD
    ts: float
    mark_price: float = 0.0
    index_price: float = 0.0
    perp_spot_basis_bps: float = 0.0
    funding_annualized_pct: float = 0.0
    funding_interval_hours: float = 8.0

    to_dict = asdict

    @classmethod
    def from_dict(cls, data: Dict[str, Any], symbol: str = "") -> DerivativesTelemetry:
        if not isinstance(data, dict):
            data = {}
        fr = _clean_dict_float(data, "funding_rate", 0.0) + 0.0
        mark_px = _clean_dict_float(data, "mark_price", 0.0, "markPx", nonneg=True)
        idx_px = _clean_dict_float(data, "index_price", 0.0, "oraclePx", nonneg=True)
        basis_bps = _clean_dict_float(
            data,
            "perp_spot_basis_bps",
            round(((mark_px - idx_px) / idx_px) * 10000.0, 2) if idx_px > 0.0 and mark_px > 0.0 else 0.0,
        ) + 0.0
        itv_h = safe_pos_float(data.get("funding_interval_hours"), default=8.0) or 8.0
        ann_pct = _clean_dict_float(
            data, "funding_annualized_pct", round(fr * (24.0 / itv_h) * 365.0 * 100.0, 2)
        ) + 0.0
        return cls(
            symbol=_clean_snapshot_symbol(data, symbol),
            funding_rate=fr,
            predicted_funding_rate=_clean_dict_float(data, "predicted_funding_rate", 0.0, "pred_funding_rate") + 0.0,
            open_interest=_clean_dict_float(data, "open_interest", 0.0, nonneg=True),
            open_interest_usd=_clean_dict_float(data, "open_interest_usd", 0.0, "oi_usd", nonneg=True),
            ts=_clean_snapshot_ts(data),
            mark_price=mark_px,
            index_price=idx_px,
            perp_spot_basis_bps=basis_bps,
            funding_annualized_pct=ann_pct,
            funding_interval_hours=itv_h,
        )


class DerivativesTelemetryCollector(_DiskBackedSymbolCollector):
    """Fetches and caches public derivatives market metrics."""

    cls_name = "DerivativesTelemetryCollector"
    COLLECTOR_ID = "external_derivatives_telemetry"
    _DISK_FILE_PREFIX = "derivatives_telemetry"
    _SNAPSHOT_CLS = DerivativesTelemetry
    _SKIP_TOKENIZED_XSTOCKS = True
    _FUNDING_INFO_TTL_SEC = 21600.0
    _funding_info_lock = threading.Lock()
    _funding_info_ts: float = 0.0
    _funding_info_hours: Dict[str, float] = {}

    @classmethod
    def _resolve_binance_funding_interval_hours(cls, lookup_sym: str, now: float) -> float:
        """Resolve exact Binance USD-M Futures settlement interval (e.g. 4h for TAOUSDT/HYPEUSDT, default 8h)."""
        sym_u = clean_upper_scalar(lookup_sym) or ""
        if not sym_u:
            return 8.0
        with cls._funding_info_lock:
            if cls._funding_info_ts > 0.0 and 0.0 <= (now - cls._funding_info_ts) < cls._FUNDING_INFO_TTL_SEC:
                return cls._funding_info_hours.get(sym_u, 8.0)
        parsed_map: Optional[Dict[str, float]] = None
        try:
            raw = fetch_public_json("https://fapi.binance.com/fapi/v1/fundingInfo", timeout=3.0)
            if isinstance(raw, list):
                parsed_map = {}
                for row in raw:
                    if not isinstance(row, dict):
                        continue
                    s_k = clean_upper_scalar(row.get("symbol"))
                    itv_v = safe_pos_float(row.get("fundingIntervalHours"), default=None)
                    if s_k and itv_v is not None and 0.25 <= itv_v <= 24.0:
                        parsed_map[s_k] = itv_v
        except Exception:
            parsed_map = None
        if parsed_map is not None:
            with cls._funding_info_lock:
                cls._funding_info_hours = parsed_map
                cls._funding_info_ts = now
                return cls._funding_info_hours.get(sym_u, 8.0)
        with cls._funding_info_lock:
            return cls._funding_info_hours.get(sym_u, 8.0)

    def _fetch_hyperliquid_derivatives(self, symbol: str, now: float) -> Optional[DerivativesTelemetry]:
        """Fetch native funding rate and open interest from Hyperliquid L1 WS cache or REST metaAndAssetCtxs."""
        ws_hub = getattr(self, "ws_hub", None)
        ctx = ws_hub.get_hyperliquid_asset_ctx(symbol, now=now) if ws_hub is not None else None
        if not isinstance(ctx, dict):
            ctx = self._fetch_hyperliquid_asset_ctx(symbol, timeout=4.0)
        if not isinstance(ctx, dict):
            return None
        funding_rate = _clean_dict_float(ctx, "funding", 0.0)
        oi = max(0.0, _clean_dict_float(ctx, "openInterest", 0.0))
        mark_px = max(0.0, _clean_dict_float(ctx, "markPx", 0.0, "oraclePx"))
        oracle_px = max(0.0, _clean_dict_float(ctx, "oraclePx", 0.0))
        if oracle_px <= 0.0 or oracle_px == mark_px:
            ssot_px = self._resolve_ssot_price(symbol, now=now)
            if ssot_px is not None and ssot_px > 0.0:
                oracle_px = ssot_px
            elif oracle_px <= 0.0:
                oracle_px = mark_px
        oi_usd = oi * mark_px
        basis_bps = round(((mark_px - oracle_px) / oracle_px) * 10000.0, 2) if oracle_px > 0.0 and mark_px > 0.0 else 0.0
        telemetry = DerivativesTelemetry(
            symbol=symbol,
            funding_rate=funding_rate,
            predicted_funding_rate=funding_rate,
            open_interest=oi,
            open_interest_usd=oi_usd,
            ts=now,
            mark_price=mark_px,
            index_price=oracle_px,
            perp_spot_basis_bps=basis_bps,
            funding_annualized_pct=round(funding_rate * 24.0 * 365.0 * 100.0, 2),
            funding_interval_hours=1.0,
        )
        return self._commit_snapshot(symbol, now, telemetry)

    def _fetch_equity_derivatives(self, symbol: str, now: float) -> Optional[DerivativesTelemetry]:
        """Build a DerivativesTelemetry snapshot for an equity symbol using Cboe options Open Interest & skew."""
        resolved = self._resolve_equity_context_bars_and_price(symbol, now)
        if resolved is None:
            return None
        ctx, _, mark_px = resolved
        _, _, _, oi_shares, oi_usd = self._extract_equity_options_oi(ctx, mark_px)
        idx_px = mark_px
        funding_equiv = 0.0
        basis_bps = 0.0
        telemetry = DerivativesTelemetry(
            symbol=symbol,
            funding_rate=funding_equiv,
            predicted_funding_rate=funding_equiv,
            open_interest=round(oi_shares, 2),
            open_interest_usd=oi_usd,
            ts=now,
            mark_price=round(mark_px, 4),
            index_price=round(idx_px, 4),
            perp_spot_basis_bps=basis_bps,
            funding_annualized_pct=0.0,
        )
        return self._commit_snapshot(symbol, now, telemetry)

    def fetch(
        self,
        symbol: str,
        allow_network: Optional[bool] = None,
        now: Optional[float] = None,
    ) -> Optional[DerivativesTelemetry]:
        """Fetch funding rate and open interest from public Binance Futures or Hyperliquid L1 endpoint."""
        symbol, now, cached, ready, should_fetch = self._prepare_fetch_or_equity(
            symbol,
            allow_network,
            now,
            lambda s, n, _c: self._fetch_equity_derivatives(s, n),
            "equity derivatives telemetry",
            logger,
        )
        if not should_fetch or symbol is None:
            return ready

        is_hl_primary = MarketDataProvider.has_native_l1_derivatives(venue_for_symbol(symbol))
        if is_hl_primary:
            try:
                if (hl_tel := self._fetch_hyperliquid_derivatives(symbol, now)) is not None:
                    return hl_tel
            except Exception:
                pass

        # Use USDT-perp pair as proxy for non-USDT quotes
        lookup_sym = resolve_binance_lookup_symbol(symbol)
        try:
            # 1. Mark/index price & funding rate (0 ms from live WS markPrice stream when fresh, else REST premiumIndex)
            ws_hub = getattr(self, "ws_hub", None)
            ws_mp = ws_hub.get_binance_mark_price(lookup_sym, now=now) if ws_hub is not None else None
            if isinstance(ws_mp, dict):
                funding_rate = _clean_dict_float(ws_mp, "funding_rate", 0.0)
                next_funding = funding_rate
                mark_price = max(0.0, _clean_dict_float(ws_mp, "mark_price", 0.0))
                index_price = max(0.0, _clean_dict_float(ws_mp, "index_price", 0.0))
            else:
                url_fund = f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={lookup_sym}"
                data_fund = self._fetch_json_dict(url_fund, "premiumIndex", lookup_sym)
                funding_rate = _clean_dict_float(data_fund, "lastFundingRate", 0.0)
                next_funding = _clean_dict_float(data_fund, "nextFundingRate", funding_rate)
                mark_price = max(0.0, _clean_dict_float(data_fund, "markPrice", 0.0))
                index_price = max(0.0, _clean_dict_float(data_fund, "indexPrice", 0.0))

            # 2. Open interest endpoint (REST-only on Binance Futures)
            url_oi = f"https://fapi.binance.com/fapi/v1/openInterest?symbol={lookup_sym}"
            data_oi = self._fetch_json_dict(url_oi, "openInterest", lookup_sym)

            oi = max(0.0, _clean_dict_float(data_oi, "openInterest", 0.0))
            if index_price <= 0.0:
                ssot_px = self._resolve_ssot_price(symbol, now=now)
                index_price = ssot_px if (ssot_px is not None and ssot_px > 0.0) else mark_price
            oi_usd = oi * mark_price
            basis_bps = round(((mark_price - index_price) / index_price) * 10000.0, 2) if index_price > 0.0 and mark_price > 0.0 else 0.0

            funding_interval_h = self._resolve_binance_funding_interval_hours(lookup_sym, now)
            periods_per_day = 24.0 / funding_interval_h
            telemetry = DerivativesTelemetry(
                symbol=symbol,
                funding_rate=funding_rate,
                predicted_funding_rate=next_funding,
                open_interest=oi,
                open_interest_usd=oi_usd,
                ts=now,
                mark_price=mark_price,
                index_price=index_price,
                perp_spot_basis_bps=basis_bps,
                funding_annualized_pct=round(funding_rate * periods_per_day * 365.0 * 100.0, 2),
                funding_interval_hours=funding_interval_h,
            )
            return self._commit_snapshot(symbol, now, telemetry)
        except Exception as e:
            if not is_hl_primary:
                try:
                    if (hl_tel := self._fetch_hyperliquid_derivatives(symbol, now)) is not None:
                        return hl_tel
                except Exception:
                    pass
            return self._warn_and_fallback_stale(logger, "derivatives telemetry", symbol, e, cached)


TelemetryCollectorFactory.register(DerivativesTelemetryCollector.COLLECTOR_ID, DerivativesTelemetryCollector)
