"""Stateless public WebSocket telemetry streams & hub (Binance Futures markPrice, Hyperliquid activeAssetCtx, Binance Spot 5m kline flow).

Reuses the shared ``JsonPublicWsStreamBase`` reconnect loop from ``providers.ws_stream`` and
stateless protocol framing/parsing from ``providers.venue_ws_protocols`` (SSOT). All streams
hold lightweight thread-safe in-memory state consumed in 0 ms by external collectors with
transparent fallback to existing REST endpoints when warming up or disconnected.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from botcore import (
    clean_upper_scalar,
    exact_pos_int,
    resolve_now_ts,
    safe_nonneg_float,
)
from cachepaths import (
    canonical_base_asset,
    clean_symbol_key,
    resolve_binance_lookup_symbol,
)
from instrument_registry import resolve_symbol_identity, venue_for_symbol
from providers.base import MarketDataProvider
from providers.venue_ws_protocols import BinancePublicWsMixin, HyperliquidWsMixin
from providers.ws_stream import JsonPublicWsStreamBase

logger = logging.getLogger("intelligence.external.telemetry_ws")

_KLINE_5M_STEP_MS: int = 300_000
_KLINE_5M_MAX_BARS: int = 4
_FUTURES_KLINE_5M_MAX_BARS: int = 13
_KLINE_5M_FRESH_LAG_MS: int = 360_000
_WS_FUTURE_SKEW_TOL_SEC: float = 60.0


class BinanceFuturesMarkPriceStream(JsonPublicWsStreamBase):
    """Live Binance USD-M Futures ``@markPrice@1s`` stream (funding rate + mark/index basis)."""

    _default_thread_name = "BinanceMarkPriceWS"

    def __init__(self, symbols: Sequence[str], *, stale_reconnect_sec: float = 60.0) -> None:
        super().__init__(stale_reconnect_sec=stale_reconnect_sec)
        self._symbols: Tuple[str, ...] = tuple(
            dict.fromkeys(
                s
                for raw in symbols
                if (s := (clean_symbol_key(raw) or "").upper())
            )
        )
        # symbol -> (ts, mark_price, index_price, funding_rate)
        self._by_symbol: Dict[str, Tuple[float, float, float, float]] = {}

    def _resolve_ws_url(self) -> Optional[str]:
        return BinancePublicWsMixin.build_ws_mark_price_url(self._symbols, interval_sec=1)

    def _handle_payload(self, payload: Any, now_ts: float) -> bool:
        parsed = BinancePublicWsMixin.extract_ws_mark_price(payload)
        if parsed is None:
            return False
        sym = parsed["symbol"]
        with self._state_lock:
            self._by_symbol[sym] = (
                now_ts,
                parsed["mark_price"],
                parsed["index_price"],
                parsed["funding_rate"],
            )
        return True

    def get_mark_price(
        self,
        symbol: str,
        *,
        now: Optional[float] = None,
        max_age_sec: float = 15.0,
    ) -> Optional[Dict[str, float]]:
        """Return fresh ``{mark_price, index_price, funding_rate, ts}`` for ``symbol`` or ``None``."""
        lookup = (clean_symbol_key(symbol) or "").upper()
        if not lookup:
            return None
        eff_now = resolve_now_ts(now)
        with self._state_lock:
            if self._disconnected_since_ts > 0.0 and not self._connected:
                return None
            rec = self._by_symbol.get(lookup)
        if rec is None:
            return None
        ts_val, mark_px, index_px, fr = rec
        if not (-_WS_FUTURE_SKEW_TOL_SEC <= (eff_now - ts_val) <= max_age_sec):
            return None
        return {
            "mark_price": mark_px,
            "index_price": index_px,
            "funding_rate": fr,
            "ts": ts_val,
        }

    def status(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        eff_now = resolve_now_ts(now)
        with self._state_lock:
            last_ts = self._last_msg_ts
            conn = self._connected
            ready = len(self._by_symbol)
        return {
            "running": bool(self.is_running),
            "connected": bool(conn),
            "tracked": len(self._symbols),
            "ready": ready,
            "last_msg_age_sec": round(max(0.0, eff_now - last_ts), 1) if 0.0 < last_ts <= eff_now + _WS_FUTURE_SKEW_TOL_SEC else None,
        }


class HyperliquidAssetCtxStream(JsonPublicWsStreamBase):
    """Live Hyperliquid public ``activeAssetCtx`` stream (funding, open interest, mark & oracle)."""

    _default_thread_name = "HyperliquidAssetCtxWS"

    def __init__(
        self,
        coins: Sequence[str],
        *,
        app_ping_interval_sec: float = 45.0,
        stale_reconnect_sec: float = 120.0,
    ) -> None:
        super().__init__(
            app_ping_interval_sec=app_ping_interval_sec,
            stale_reconnect_sec=stale_reconnect_sec,
        )
        self._coins: Tuple[str, ...] = tuple(
            dict.fromkeys(
                c
                for raw in coins
                if (c := (canonical_base_asset(raw) or clean_upper_scalar(raw) or ""))
            )
        )
        # coin -> (ts, ctx_dict)
        self._by_coin: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def _resolve_ws_url(self) -> Optional[str]:
        return HyperliquidWsMixin.PUBLIC_WS_URL if self._coins else None

    def _build_subscribe_payloads(self) -> tuple[str, ...]:
        return HyperliquidWsMixin.build_ws_active_asset_ctx_subscriptions(self._coins)

    def _app_ping_payload(self) -> Optional[str]:
        return HyperliquidWsMixin.build_ws_ping_payload()

    def _handle_payload(self, payload: Any, now_ts: float) -> bool:
        parsed = HyperliquidWsMixin.extract_ws_active_asset_ctx(payload)
        if parsed is None:
            return False
        coin, ctx = parsed
        with self._state_lock:
            self._by_coin[coin] = (now_ts, ctx)
        return True

    def get_asset_ctx(
        self,
        symbol_or_coin: str,
        *,
        now: Optional[float] = None,
        max_age_sec: float = 30.0,
    ) -> Optional[Dict[str, Any]]:
        """Return a shallow copy of the fresh Hyperliquid ``ctx`` dict or ``None``."""
        coin = canonical_base_asset(symbol_or_coin) or clean_upper_scalar(symbol_or_coin)
        if not coin:
            return None
        eff_now = resolve_now_ts(now)
        with self._state_lock:
            if self._disconnected_since_ts > 0.0 and not self._connected:
                return None
            rec = self._by_coin.get(coin)
        if rec is None:
            return None
        ts_val, ctx = rec
        if not (-_WS_FUTURE_SKEW_TOL_SEC <= (eff_now - ts_val) <= max_age_sec):
            return None
        return dict(ctx)

    def status(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        eff_now = resolve_now_ts(now)
        with self._state_lock:
            last_ts = self._last_msg_ts
            conn = self._connected
            ready = len(self._by_coin)
        return {
            "running": bool(self.is_running),
            "connected": bool(conn),
            "tracked": len(self._coins),
            "ready": ready,
            "last_msg_age_sec": round(max(0.0, eff_now - last_ts), 1) if 0.0 < last_ts <= eff_now + _WS_FUTURE_SKEW_TOL_SEC else None,
        }


class _BinanceKline5mStreamBase(JsonPublicWsStreamBase):
    """Level-2 shared Binance ``@kline_5m`` bucket stream (Spot & USD-M Futures share identical kline flow schema)."""

    _max_bars: int = _KLINE_5M_MAX_BARS
    _default_thread_name = "BinanceKline5mWS"

    def __init__(self, symbols: Sequence[str], *, stale_reconnect_sec: float = 90.0) -> None:
        super().__init__(stale_reconnect_sec=stale_reconnect_sec)
        self._symbols: Tuple[str, ...] = tuple(
            dict.fromkeys(
                s
                for raw in symbols
                if (s := (clean_symbol_key(raw) or "").upper())
            )
        )
        # symbol -> {open_time_ms: (tot_quote_usd, buy_quote_usd)}
        self._bars: Dict[str, Dict[int, Tuple[float, float]]] = {}
        self._sym_ts: Dict[str, float] = {}

    def _upsert_bar_locked(
        self,
        sym: str,
        open_ms: int,
        tot_q: float,
        buy_q: float,
        *,
        prefer_higher_vol: bool = False,
    ) -> None:
        bucket = self._bars.setdefault(sym, {})
        clamped_buy = min(tot_q, buy_q)
        if prefer_higher_vol and open_ms in bucket:
            prev_tot, _prev_buy = bucket[open_ms]
            if prev_tot >= tot_q:
                return
        bucket[open_ms] = (tot_q, clamped_buy)
        if len(bucket) > self._max_bars:
            for old_ms in sorted(bucket)[: -self._max_bars]:
                bucket.pop(old_ms, None)

    def _handle_payload(self, payload: Any, now_ts: float) -> bool:
        parsed = BinancePublicWsMixin.extract_ws_kline_5m_flow(payload)
        if parsed is None:
            return False
        sym, open_ms, tot_q, buy_q = parsed
        with self._state_lock:
            self._upsert_bar_locked(sym, open_ms, tot_q, buy_q, prefer_higher_vol=False)
            self._sym_ts[sym] = now_ts
        return True

    def seed_from_rest_klines(
        self,
        symbol: str,
        raw_klines: Any,
        *,
        now: Optional[float] = None,
    ) -> int:
        """Seed 5m buckets from a REST klines response without regressing newer WS bars."""
        sym = (clean_symbol_key(symbol) or "").upper()
        if not sym or not isinstance(raw_klines, list):
            return 0
        eff_now = resolve_now_ts(now)
        seeded = 0
        with self._state_lock:
            for row in raw_klines[-self._max_bars :]:
                if not isinstance(row, (list, tuple)) or len(row) < 11:
                    continue
                open_ms = exact_pos_int(row[0], default=None)
                tot_q = safe_nonneg_float(row[7], default=None)
                buy_q = safe_nonneg_float(row[10], default=None)
                if open_ms is None or tot_q is None or buy_q is None:
                    continue
                self._upsert_bar_locked(sym, open_ms, tot_q, buy_q, prefer_higher_vol=True)
                seeded += 1
            if seeded > 0:
                self._sym_ts[sym] = max(self._sym_ts.get(sym, 0.0), eff_now)
        return seeded

    def _snapshot_fresh_bars(
        self,
        symbol: str,
        *,
        now: Optional[float] = None,
        max_age_sec: float = 30.0,
        min_bars: int = 3,
        max_take: int = 4,
    ) -> Optional[Tuple[float, List[Tuple[int, float, float]]]]:
        sym = (clean_symbol_key(symbol) or "").upper()
        if not sym:
            return None
        eff_now = resolve_now_ts(now)
        with self._state_lock:
            if self._disconnected_since_ts > 0.0 and not self._connected:
                return None
            last_global = self._last_msg_ts
            sym_ts = self._sym_ts.get(sym, 0.0)
            global_fresh = last_global > 0.0 and -_WS_FUTURE_SKEW_TOL_SEC <= (eff_now - last_global) <= max_age_sec
            sym_fresh = sym_ts > 0.0 and -_WS_FUTURE_SKEW_TOL_SEC <= (eff_now - sym_ts) <= max_age_sec
            if not (global_fresh or (not self._connected and last_global > 0.0 and sym_fresh)):
                return None
            bucket = self._bars.get(sym)
            if not bucket or len(bucket) < min_bars:
                return None
            latest_keys = sorted(bucket)[-max_take:]
            bars = [(k, bucket[k][0], bucket[k][1]) for k in latest_keys]
        if len(bars) < min_bars:
            return None
        tail = bars[-min_bars:]
        for i in range(1, len(tail)):
            if (tail[i][0] - tail[i - 1][0]) != _KLINE_5M_STEP_MS:
                return None
        newest_lag_ms = eff_now * 1000.0 - tail[-1][0]
        if newest_lag_ms < -60_000.0 or newest_lag_ms > _KLINE_5M_FRESH_LAG_MS:
            return None
        return eff_now, bars

    @staticmethod
    def _prorated_window_flow(
        bars: Sequence[Tuple[int, float, float]],
        n_full_bars: int,
        newest_lag_ms: float,
    ) -> Optional[Tuple[float, float]]:
        """Sum the latest ``n_full_bars`` contiguous 5m bars plus prorated oldest overlap bar when available."""
        if len(bars) < n_full_bars:
            return None
        core = bars[-n_full_bars:]
        for i in range(1, len(core)):
            if (core[i][0] - core[i - 1][0]) != _KLINE_5M_STEP_MS:
                return None
        tot_quote = sum(b[1] for b in core)
        buy_quote = sum(min(b[1], b[2]) for b in core)
        if len(bars) >= n_full_bars + 1:
            overlap = bars[-(n_full_bars + 1)]
            if (core[0][0] - overlap[0]) == _KLINE_5M_STEP_MS:
                elapsed_ms = max(0.0, min(_KLINE_5M_STEP_MS, newest_lag_ms))
                w0 = (_KLINE_5M_STEP_MS - elapsed_ms) / _KLINE_5M_STEP_MS
                tot_quote += w0 * overlap[1]
                buy_quote += w0 * min(overlap[1], overlap[2])
        return tot_quote, buy_quote

    def status(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        eff_now = resolve_now_ts(now)
        with self._state_lock:
            last_ts = self._last_msg_ts
            conn = self._connected
            ready_3bars = sum(1 for b in self._bars.values() if len(b) >= 3)
        return {
            "running": bool(self.is_running),
            "connected": bool(conn),
            "tracked": len(self._symbols),
            "ready": ready_3bars,
            "last_msg_age_sec": round(max(0.0, eff_now - last_ts), 1) if 0.0 < last_ts <= eff_now + _WS_FUTURE_SKEW_TOL_SEC else None,
        }


class BinanceSpotKline5mStream(_BinanceKline5mStreamBase):
    """Level-3 Binance Spot ``@kline_5m`` stream maintaining 4 contiguous 5m buckets (prorated 15m Spot CVD)."""

    _max_bars: int = _KLINE_5M_MAX_BARS
    _default_thread_name = "BinanceSpotKline5mWS"

    def _resolve_ws_url(self) -> Optional[str]:
        return BinancePublicWsMixin.build_ws_spot_kline_5m_url(self._symbols)

    def get_spot_flow_15m(
        self,
        symbol: str,
        *,
        now: Optional[float] = None,
        max_age_sec: float = 30.0,
    ) -> Optional[Tuple[float, float]]:
        """Return ``(spot_cvd_15m_usd, spot_vol_15m_usd)`` from live 5m bars (prorated 4-bar 15m window when 4 contiguous bars exist, else 3-bar fallback), else ``None``."""
        snap = self._snapshot_fresh_bars(symbol, now=now, max_age_sec=max_age_sec, min_bars=3, max_take=4)
        if snap is None:
            return None
        eff_now, bars = snap
        newest_lag_ms = eff_now * 1000.0 - bars[-1][0]
        res = self._prorated_window_flow(bars, 3, newest_lag_ms)
        if res is None:
            return None
        tot_quote, buy_quote = res
        return round(2.0 * buy_quote - tot_quote, 0), round(tot_quote, 0)


class BinanceFuturesKline5mStream(_BinanceKline5mStreamBase):
    """Level-3 Binance USD-M Futures ``@kline_5m`` stream providing zero-lag live 5m/15m/1h perp taker flow."""

    _max_bars: int = _FUTURES_KLINE_5M_MAX_BARS
    _default_thread_name = "BinanceFuturesKline5mWS"

    def _resolve_ws_url(self) -> Optional[str]:
        return BinancePublicWsMixin.build_ws_futures_kline_5m_url(self._symbols)

    def get_futures_flow(
        self,
        symbol: str,
        *,
        now: Optional[float] = None,
        max_age_sec: float = 30.0,
    ) -> Optional[Dict[str, Any]]:
        """Return live prorated 5m/15m/1h USD-M Futures taker buy/sell flow or ``None`` when cold/stale."""
        snap = self._snapshot_fresh_bars(
            symbol,
            now=now,
            max_age_sec=max_age_sec,
            min_bars=3,
            max_take=_FUTURES_KLINE_5M_MAX_BARS,
        )
        if snap is None:
            return None
        eff_now, bars = snap
        newest_lag_ms = eff_now * 1000.0 - bars[-1][0]

        def _flow_stats(n_bars: int) -> Optional[Tuple[float, float, float, float]]:
            win = self._prorated_window_flow(bars, n_bars, newest_lag_ms)
            if win is None:
                return None
            tot_q, buy_q = win
            sell_q = max(0.0, tot_q - buy_q)
            if tot_q <= 0.0:
                return None
            ratio = round(buy_q / sell_q, 4) if (buy_q > 0.0 and sell_q > 0.0) else (2.0 if buy_q > 0.0 else 0.5)
            return round(buy_q, 2), round(sell_q, 2), ratio, round(buy_q - sell_q, 0)

        f15 = _flow_stats(3)
        if f15 is None:
            return None
        buy_15m, sell_15m, tr_15m, cvd_15m = f15
        out: Dict[str, Any] = {
            "taker_buy_vol_usd": buy_15m,
            "taker_sell_vol_usd": sell_15m,
            "taker_buy_sell_ratio": tr_15m,
            "cvd_15m_usd": cvd_15m,
            "taker_bar_ts_ms": round(eff_now * 1000.0),
            "perp_flow_source": "ws_kline_5m",
        }
        if (f5 := _flow_stats(1)) is not None:
            out["taker_ratio_5m"] = f5[2]
            out["cvd_5m_usd"] = f5[3]
        if (f1h := _flow_stats(12)) is not None:
            out["taker_ratio_1h"] = f1h[2]
            out["cvd_1h_usd"] = f1h[3]
        return out


class TelemetryWsHub:
    """Lifecycle and 0-ms read facade over the lightweight stateless telemetry WebSocket streams."""

    def __init__(self, symbols: Sequence[str]) -> None:
        fut_syms: List[str] = []
        fut_kline_syms: List[str] = []
        hl_coins: List[str] = []
        bn_spot_syms: List[str] = []
        seen_fut: set[str] = set()
        seen_fut_kl: set[str] = set()
        seen_hl: set[str] = set()
        seen_bn: set[str] = set()

        for raw_s in symbols:
            ident = resolve_symbol_identity(raw_s)
            if ident.is_rth_equity or ident.is_tokenized_equity:
                continue
            ven = (venue_for_symbol(raw_s, default="") or "").strip().lower()
            base = canonical_base_asset(ident.wire_symbol)
            if not base:
                continue
            if ident.has_crypto_perpetuals:
                fut_s = resolve_binance_lookup_symbol(raw_s)
                if fut_s and fut_s not in seen_fut_kl:
                    seen_fut_kl.add(fut_s)
                    fut_kline_syms.append(fut_s)
                if MarketDataProvider.has_native_l1_derivatives(ven):
                    if base not in seen_hl:
                        seen_hl.add(base)
                        hl_coins.append(base)
                else:
                    if fut_s and fut_s not in seen_fut:
                        seen_fut.add(fut_s)
                        fut_syms.append(fut_s)
            for spec_fn in (
                MarketDataProvider.resolve_spot_flow_15m_spec,
                MarketDataProvider.resolve_agg_spot_flow_15m_spec,
            ):
                req_spec, _ = spec_fn(raw_s, venue=ven, now_ts=0.0)
                if req_spec is None:
                    continue
                bn_sym = BinancePublicWsMixin.extract_kline_5m_symbol_from_url(req_spec[0])
                if bn_sym and bn_sym not in seen_bn:
                    seen_bn.add(bn_sym)
                    bn_spot_syms.append(bn_sym)

        self.mark_price_stream: Optional[BinanceFuturesMarkPriceStream] = (
            BinanceFuturesMarkPriceStream(fut_syms) if fut_syms else None
        )
        self.hl_asset_ctx_stream: Optional[HyperliquidAssetCtxStream] = (
            HyperliquidAssetCtxStream(hl_coins) if hl_coins else None
        )
        self.binance_spot_kline_stream: Optional[BinanceSpotKline5mStream] = (
            BinanceSpotKline5mStream(bn_spot_syms) if bn_spot_syms else None
        )
        self.binance_futures_kline_stream: Optional[BinanceFuturesKline5mStream] = (
            BinanceFuturesKline5mStream(fut_kline_syms) if fut_kline_syms else None
        )
        self._lock = threading.Lock()

    def _all_streams(self) -> List[JsonPublicWsStreamBase]:
        return [
            st
            for st in (
                self.mark_price_stream,
                self.hl_asset_ctx_stream,
                self.binance_spot_kline_stream,
                self.binance_futures_kline_stream,
            )
            if st is not None
        ]

    def start(self) -> "TelemetryWsHub":
        with self._lock:
            for st in self._all_streams():
                try:
                    st.start()
                except Exception as exc:
                    logger.debug("Could not start %s: %s", st.__class__.__name__, exc)
        return self

    def stop(self, timeout: float = 3.0) -> None:
        with self._lock:
            streams = self._all_streams()
        for st in streams:
            try:
                st.request_stop()
            except Exception:
                pass
        for st in streams:
            try:
                st.stop(timeout=timeout)
            except Exception:
                pass

    def get_binance_mark_price(
        self, symbol: str, *, now: Optional[float] = None, max_age_sec: float = 15.0
    ) -> Optional[Dict[str, float]]:
        st = self.mark_price_stream
        return st.get_mark_price(symbol, now=now, max_age_sec=max_age_sec) if st is not None else None

    def get_hyperliquid_asset_ctx(
        self, symbol: str, *, now: Optional[float] = None, max_age_sec: float = 30.0
    ) -> Optional[Dict[str, Any]]:
        st = self.hl_asset_ctx_stream
        return st.get_asset_ctx(symbol, now=now, max_age_sec=max_age_sec) if st is not None else None

    def get_binance_spot_flow_15m(
        self, symbol: str, *, now: Optional[float] = None, max_age_sec: float = 30.0
    ) -> Optional[Tuple[float, float]]:
        st = self.binance_spot_kline_stream
        return st.get_spot_flow_15m(symbol, now=now, max_age_sec=max_age_sec) if st is not None else None

    def seed_binance_spot_bars(
        self, symbol: str, raw_klines: Any, *, now: Optional[float] = None
    ) -> int:
        st = self.binance_spot_kline_stream
        return st.seed_from_rest_klines(symbol, raw_klines, now=now) if st is not None else 0

    def get_binance_futures_flow(
        self, symbol: str, *, now: Optional[float] = None, max_age_sec: float = 30.0
    ) -> Optional[Dict[str, Any]]:
        st = self.binance_futures_kline_stream
        return st.get_futures_flow(symbol, now=now, max_age_sec=max_age_sec) if st is not None else None

    def seed_binance_futures_bars(
        self, symbol: str, raw_klines: Any, *, now: Optional[float] = None
    ) -> int:
        st = self.binance_futures_kline_stream
        return st.seed_from_rest_klines(symbol, raw_klines, now=now) if st is not None else 0

    def status(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        eff_now = resolve_now_ts(now)
        out: Dict[str, Any] = {}
        if self.mark_price_stream is not None:
            out["binance_mark_price"] = self.mark_price_stream.status(now=eff_now)
        if self.hl_asset_ctx_stream is not None:
            out["hyperliquid_asset_ctx"] = self.hl_asset_ctx_stream.status(now=eff_now)
        if self.binance_spot_kline_stream is not None:
            out["binance_spot_kline_5m"] = self.binance_spot_kline_stream.status(now=eff_now)
        if self.binance_futures_kline_stream is not None:
            out["binance_futures_kline_5m"] = self.binance_futures_kline_stream.status(now=eff_now)
        return out
