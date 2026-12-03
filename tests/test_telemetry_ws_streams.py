"""Unit tests for shared JsonPublicWsStreamBase, venue WS telemetry parsers, and TelemetryWsHub integration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
import pytest

from intelligence.external.collectors.derivatives_telemetry_collector import DerivativesTelemetryCollector
from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
from intelligence.external.collectors.telemetry_ws_streams import (
    BinanceFuturesMarkPriceStream,
    BinanceSpotKline5mStream,
    HyperliquidAssetCtxStream,
    TelemetryWsHub,
)
from intelligence.globaltelemetry_collector import GlobalTelemetryCollector
from providers.binance_provider import BinanceProvider
from providers.venue_ws_protocols import BinancePublicWsMixin, HyperliquidWsMixin
from state_io import encode_json_payload, read_json_dict


def test_binance_and_hyperliquid_ws_protocol_parsers_and_url_builders():
    """Verify stateless URL builders, subscribe payloads, and payload parsers in providers/venue_ws_protocols.py."""
    mp_url = BinancePublicWsMixin.build_ws_mark_price_url(["BTCUSDT", "btcusdt", "ETHUSDT"], interval_sec=1)
    assert mp_url == "wss://fstream.binance.com/market/stream?streams=btcusdt@markPrice@1s/ethusdt@markPrice@1s"

    kl_url = BinancePublicWsMixin.build_ws_spot_kline_5m_url(["BTCUSDC", "BTCUSDT", "btcusdc"])
    assert kl_url == "wss://stream.binance.com:9443/stream?streams=btcusdc@kline_5m/btcusdt@kline_5m"

    mp_env = {
        "stream": "btcusdt@markPrice@1s",
        "data": {
            "e": "markPriceUpdate",
            "s": "BTCUSDT",
            "p": "60500.25",
            "i": "60480.00",
            "r": "-0.000125",
            "T": 1_760_006_400_000,
        },
    }
    parsed_mp = BinancePublicWsMixin.extract_ws_mark_price(mp_env)
    assert parsed_mp is not None
    assert parsed_mp["symbol"] == "BTCUSDT"
    assert parsed_mp["mark_price"] == pytest.approx(60500.25)
    assert parsed_mp["index_price"] == pytest.approx(60480.00)
    assert parsed_mp["funding_rate"] == pytest.approx(-0.000125)
    assert BinancePublicWsMixin.extract_ws_mark_price({"e": "other"}) is None

    kl_env = {
        "stream": "btcusdc@kline_5m",
        "data": {
            "e": "kline",
            "s": "BTCUSDC",
            "k": {"t": 1_760_000_000_000, "s": "BTCUSDC", "i": "5m", "q": "100000.0", "Q": "120000.0"},
        },
    }
    # Buy quote volume must be clamped safely to total quote volume
    assert BinancePublicWsMixin.extract_ws_kline_5m_flow(kl_env) == (
        "BTCUSDC",
        1_760_000_000_000,
        100000.0,
        100000.0,
    )
    # Non-5m intervals are ignored
    kl_1m = {"e": "kline", "s": "BTCUSDC", "k": {"t": 1_760_000_000_000, "i": "1m", "q": "10", "Q": "5"}}
    assert BinancePublicWsMixin.extract_ws_kline_5m_flow(kl_1m) is None

    subs = HyperliquidWsMixin.build_ws_active_asset_ctx_subscriptions(["HYPEUSDC", "HYPE"])
    assert len(subs) == 1
    assert '"activeAssetCtx"' in subs[0] and '"HYPE"' in subs[0]
    assert '"ping"' in HyperliquidWsMixin.build_ws_ping_payload()

    hl_env = {
        "channel": "activeAssetCtx",
        "data": {
            "coin": "HYPE",
            "ctx": {
                "funding": "0.000015",
                "openInterest": "250000.5",
                "markPx": "61.25",
                "oraclePx": "61.20",
            },
        },
    }
    hl_parsed = HyperliquidWsMixin.extract_ws_active_asset_ctx(hl_env)
    assert hl_parsed is not None
    coin, ctx = hl_parsed
    assert coin == "HYPE"
    assert ctx["funding"] == pytest.approx(0.000015)
    assert ctx["openInterest"] == pytest.approx(250000.5)
    assert ctx["markPx"] == pytest.approx(61.25)
    assert ctx["oraclePx"] == pytest.approx(61.20)
    assert HyperliquidWsMixin.extract_ws_active_asset_ctx({"channel": "pong"}) is None


def test_binance_spot_kline_5m_stream_seed_parity_gap_detection_and_disconnect():
    """Verify exact CVD parity with REST extractor, non-regressing seed, VPN gap detection, and disconnect fail-closed."""
    stream = BinanceSpotKline5mStream(["BTCUSDC", "ARBUSDC"])
    t0_ms = 1_760_000_100_000  # aligned 5m bucket base
    t1_ms = t0_ms + 300_000
    t2_ms = t1_ms + 300_000
    now_s = (t2_ms + 45_000) / 1000.0

    # REST payload with 3 contiguous 5m bars
    rest_rows = [
        [t0_ms, "1", "1", "1", "1", "10", t0_ms + 299_999, "100000.0", 50, "6", "60000.0", "0"],
        [t1_ms, "1", "1", "1", "1", "10", t1_ms + 299_999, "200000.0", 80, "4", "80000.0", "0"],
        [t2_ms, "1", "1", "1", "1", "10", t2_ms + 299_999, "150000.0", 60, "5", "90000.0", "0"],
    ]
    rest_cvd, rest_vol = BinanceProvider.extract_spot_flow_15m_usd(rest_rows)

    # Seed from REST before WS frame arrives -> still needs live WS activity to return from RAM
    assert stream.seed_from_rest_klines("BTCUSDC", rest_rows, now=now_s) == 3
    assert stream.get_spot_flow_15m("BTCUSDC", now=now_s) is None

    # Feed live WS update for newest bar (same volumes -> bit-for-bit parity with REST)
    ws_frame = encode_json_payload({
        "stream": "btcusdc@kline_5m",
        "data": {"e": "kline", "s": "BTCUSDC", "k": {"t": t2_ms, "s": "BTCUSDC", "i": "5m", "q": "150000.0", "Q": "90000.0"}},
    })
    assert stream.ingest_raw_message(ws_frame, now_ts=now_s) is True
    assert stream.get_spot_flow_15m("BTCUSDC", now=now_s + 5.0) == (rest_cvd, rest_vol)

    # Newer WS update increases live bucket volume; re-seeding with stale REST must NOT regress volume
    ws_frame_newer = encode_json_payload({
        "stream": "btcusdc@kline_5m",
        "data": {"e": "kline", "s": "BTCUSDC", "k": {"t": t2_ms, "s": "BTCUSDC", "i": "5m", "q": "180000.0", "Q": "120000.0"}},
    })
    stream.ingest_raw_message(ws_frame_newer, now_ts=now_s + 6.0)
    stream.seed_from_rest_klines("BTCUSDC", rest_rows, now=now_s + 7.0)
    # Total vol = 100k + 200k + 180k = 480k; buy = 60k + 80k + 120k = 260k; cvd = 520k - 480k = +40k
    assert stream.get_spot_flow_15m("BTCUSDC", now=now_s + 8.0) == (40000.0, 480000.0)

    # Quiet symbol (ARBUSDC) seeded with 3 contiguous bars remains valid while combined socket stays fresh via BTCUSDC
    stream._connected = True
    assert stream.seed_from_rest_klines("ARBUSDC", rest_rows, now=now_s - 40.0) == 3
    assert stream.get_spot_flow_15m("ARBUSDC", now=now_s + 10.0) == (rest_cvd, rest_vol)

    # VPN gap detection: if a 5m bucket is skipped (t2 -> t2 + 10m), get_spot_flow_15m fails closed -> REST re-seed
    t_gap_ms = t2_ms + 600_000
    gap_frame = encode_json_payload({
        "stream": "btcusdc@kline_5m",
        "data": {"e": "kline", "s": "BTCUSDC", "k": {"t": t_gap_ms, "s": "BTCUSDC", "i": "5m", "q": "50000.0", "Q": "25000.0"}},
    })
    stream.ingest_raw_message(gap_frame, now_ts=(t_gap_ms + 10_000) / 1000.0)
    assert stream.get_spot_flow_15m("BTCUSDC", now=(t_gap_ms + 15_000) / 1000.0) is None

    # Disconnect fail-closed: _on_session_end immediately disables WS reads until reconnected
    stream._on_session_end(RuntimeError("vpn_reset"))
    assert stream.get_spot_flow_15m("ARBUSDC", now=now_s + 12.0) is None


def test_collectors_use_ws_hub_fast_path_and_transparently_fallback_to_rest(tmp_path, monkeypatch):
    """Verify DerivativesTelemetryCollector, OrderbookDepthCollector, and GlobalTelemetryCollector heartbeat integration."""
    hub = TelemetryWsHub(["BTCUSDC", "HYPEUSDC", "SPCX_US_EQ", "SPCXxUSD"])
    assert hub.mark_price_stream is not None
    assert hub.hl_asset_ctx_stream is not None
    assert hub.binance_spot_kline_stream is not None

    t0_ms = 1_760_010_000_000
    t1_ms = t0_ms + 300_000
    t2_ms = t1_ms + 300_000
    now_s = (t2_ms + 30_000) / 1000.0

    # 1. DerivativesTelemetryCollector: Binance uses WS markPrice (skips premiumIndex REST, fetches openInterest only)
    hub.mark_price_stream.ingest_raw_message(
        {
            "stream": "btcusdt@markPrice@1s",
            "data": {"e": "markPriceUpdate", "s": "BTCUSDT", "p": "61000.0", "i": "60969.5", "r": "0.0001"},
        },
        now_ts=now_s,
    )
    deriv_col = DerivativesTelemetryCollector(cache_dir=str(tmp_path), start_sync=True)
    deriv_col.ws_hub = hub
    deriv_urls = []

    def _fake_deriv_fetch(url, label, lookup_sym, **_kw):
        deriv_urls.append(label)
        if label == "openInterest":
            return {"openInterest": "1000.0"}
        if label == "premiumIndex":
            return {"lastFundingRate": "0.0002", "nextFundingRate": "0.0002", "markPrice": "61100.0", "indexPrice": "61050.0"}
        return {}

    monkeypatch.setattr(deriv_col, "_fetch_json_dict", _fake_deriv_fetch)
    # The settlement interval comes from a separate fundingInfo REST call; pin the 8h default instead.
    monkeypatch.setattr(deriv_col, "_resolve_binance_funding_interval_hours", lambda _sym, _now: 8.0)
    snap_ws = deriv_col.fetch("BTCUSDC", allow_network=True, now=now_s + 2.0)
    assert snap_ws is not None
    assert deriv_urls == ["openInterest"]
    assert snap_ws.mark_price == pytest.approx(61000.0)
    assert snap_ws.funding_rate == pytest.approx(0.0001)
    assert snap_ws.open_interest_usd == pytest.approx(61_000_000.0)

    # Disconnect -> transparently falls back to REST premiumIndex + openInterest once TTL expires
    hub.mark_price_stream._on_session_end(RuntimeError("closed"))
    deriv_urls.clear()
    snap_rest = deriv_col.fetch("BTCUSDC", allow_network=True, now=now_s + 180.0)
    assert snap_rest is not None
    assert deriv_urls == ["premiumIndex", "openInterest"]
    assert snap_rest.funding_rate == pytest.approx(0.0002)

    # 2. DerivativesTelemetryCollector: Hyperliquid uses WS activeAssetCtx with ZERO REST calls
    hub.hl_asset_ctx_stream.ingest_raw_message(
        {
            "channel": "activeAssetCtx",
            "data": {
                "coin": "HYPE",
                "ctx": {"funding": "0.00002", "openInterest": "500000.0", "markPx": "60.0", "oraclePx": "59.94"},
            },
        },
        now_ts=now_s,
    )
    hl_rest_called = [False]
    monkeypatch.setattr(deriv_col, "_fetch_hyperliquid_asset_ctx", lambda *_a, **_kw: hl_rest_called.__setitem__(0, True) or None)
    hl_snap = deriv_col._fetch_hyperliquid_derivatives("HYPEUSDC", now_s + 3.0)
    assert hl_snap is not None
    assert hl_rest_called[0] is False
    assert hl_snap.open_interest_usd == pytest.approx(30_000_000.0)
    assert hl_snap.funding_rate == pytest.approx(0.00002)

    # 3. OrderbookDepthCollector: seeds BinanceSpotKline5mStream on 1st REST call, then serves 0-REST WS flow
    ob_col = OrderbookDepthCollector(cache_dir=str(tmp_path), start_sync=True)
    ob_col.ws_hub = hub
    kline_rest_calls = []

    def _fake_cvd_payload(url, _body, timeout=3.5):
        kline_rest_calls.append(url)
        return [
            [t0_ms, "1", "1", "1", "1", "10", t0_ms + 299_999, "100000.0", 50, "6", "60000.0", "0"],
            [t1_ms, "1", "1", "1", "1", "10", t1_ms + 299_999, "100000.0", 50, "6", "60000.0", "0"],
            [t2_ms, "1", "1", "1", "1", "10", t2_ms + 299_999, "100000.0", 50, "6", "60000.0", "0"],
        ]

    monkeypatch.setattr(ob_col, "_fetch_spot_cvd_payload", _fake_cvd_payload)
    # 1st call: WS not yet seeded -> hits REST for BTCUSDC + BTCUSDT and seeds both
    cvd_1 = ob_col._resolve_real_spot_cvd_15m("BTCUSDC", venue="binance", now=now_s)
    assert cvd_1 == pytest.approx(60000.0)
    assert len(kline_rest_calls) == 2

    # Push WS updates for both BTCUSDC and BTCUSDT -> 2nd call uses 0 REST calls and reflects live WS delta
    hub.binance_spot_kline_stream.ingest_raw_message(
        {"stream": "btcusdc@kline_5m", "data": {"e": "kline", "s": "BTCUSDC", "k": {"t": t2_ms, "s": "BTCUSDC", "i": "5m", "q": "150000.0", "Q": "125000.0"}}},
        now_ts=now_s + 10.0,
    )
    hub.binance_spot_kline_stream.ingest_raw_message(
        {"stream": "btcusdt@kline_5m", "data": {"e": "kline", "s": "BTCUSDT", "k": {"t": t2_ms, "s": "BTCUSDT", "i": "5m", "q": "200000.0", "Q": "150000.0"}}},
        now_ts=now_s + 10.0,
    )
    kline_rest_calls.clear()
    cvd_2 = ob_col._resolve_real_spot_cvd_15m("BTCUSDC", venue="binance", now=now_s + 15.0)
    assert kline_rest_calls == []
    # BTCUSDC bars: (100k,60k)+(100k,60k)+(150k,125k) => tot=350k, buy=245k => cvd = 490k - 350k = +140k
    assert cvd_2 == pytest.approx(140000.0)
    assert ob_col._agg_spot_cvd_memo[("binance", "BTCUSDC")][1] == pytest.approx(140000.0 + 140000.0)

    # 4. GlobalTelemetryCollector heartbeat includes compact ws_streams status when hub attached
    gtc = GlobalTelemetryCollector(symbols=["BTCUSDC", "HYPEUSDC"], cache_dir=str(tmp_path), skip_news=True, skip_external=True)
    gtc.telemetry_ws_hub = hub
    gtc.write_heartbeat({"ts": now_s})
    hb_doc = read_json_dict(gtc.heartbeat_path)
    assert isinstance(hb_doc, dict)
    assert "ws_streams" in hb_doc
    assert "binance_mark_price" in hb_doc["ws_streams"]
    assert "hyperliquid_asset_ctx" in hb_doc["ws_streams"]
    assert "binance_spot_kline_5m" in hb_doc["ws_streams"]


def test_telemetry_ws_streams_concurrent_stress():
    """Verify thread-safety across 8 concurrent writers/readers on all 3 telemetry WS stream classes."""
    mp_st = BinanceFuturesMarkPriceStream(["BTCUSDT", "ETHUSDT"])
    hl_st = HyperliquidAssetCtxStream(["HYPE"])
    kl_st = BinanceSpotKline5mStream(["BTCUSDC", "ETHUSDC"])
    t0_ms = 1_760_020_000_000
    t1_ms = t0_ms + 300_000
    t2_ms = t1_ms + 300_000
    base_now = (t2_ms + 20_000) / 1000.0
    errs = []

    def _worker(i: int) -> None:
        try:
            for j in range(30):
                now_v = base_now + j * 0.1
                mp_st.ingest_raw_message(
                    {"e": "markPriceUpdate", "s": "BTCUSDT", "p": str(60000 + i + j), "i": "60000", "r": "0.0001"},
                    now_ts=now_v,
                )
                mp_st.get_mark_price("BTCUSDT", now=now_v)
                hl_st.ingest_raw_message(
                    {"channel": "activeAssetCtx", "data": {"coin": "HYPE", "ctx": {"funding": "0.00001", "openInterest": "100", "markPx": str(60 + j * 0.01), "oraclePx": "60.0"}}},
                    now_ts=now_v,
                )
                hl_st.get_asset_ctx("HYPEUSDC", now=now_v)
                kl_st.seed_from_rest_klines(
                    "BTCUSDC",
                    [
                        [t0_ms, "1", "1", "1", "1", "1", t0_ms + 299_999, "1000", 1, "1", "600", "0"],
                        [t1_ms, "1", "1", "1", "1", "1", t1_ms + 299_999, "1000", 1, "1", "600", "0"],
                    ],
                    now=now_v,
                )
                kl_st.ingest_raw_message(
                    {"e": "kline", "s": "BTCUSDC", "k": {"t": t2_ms, "s": "BTCUSDC", "i": "5m", "q": str(1000 + j * 10), "Q": str(600 + j * 5)}},
                    now_ts=now_v,
                )
                kl_st.get_spot_flow_15m("BTCUSDC", now=now_v)
        except Exception as exc:
            errs.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))
    assert errs == []


def test_ws_pong_does_not_mask_staleness_silent_socket_reconnects_and_whale_uses_ws_hub(tmp_path, monkeypatch):
    """Verify non-data frames (pong) do not refresh last_message_ts, silent sockets break for reconnect, and WhalePositioningCollector uses ws_hub."""
    import asyncio
    from intelligence.external.collectors.whale_positioning_collector import WhalePositioningCollector
    import providers.ws_stream as ws_mod

    # 1. Pong / control frames must NOT update last_message_ts
    hl_st = HyperliquidAssetCtxStream(["HYPE"])
    t0 = 1_760_030_000.0
    assert hl_st.ingest_raw_message({"channel": "pong"}, now_ts=t0) is False
    assert hl_st.last_message_ts() == 0.0
    assert hl_st.ingest_raw_message(
        {"channel": "activeAssetCtx", "data": {"coin": "HYPE", "ctx": {"funding": "0.00001", "openInterest": "2000", "markPx": "60.0", "oraclePx": "60.0"}}},
        now_ts=t0 + 1.0,
    ) is True
    assert hl_st.last_message_ts() == pytest.approx(t0 + 1.0)
    assert hl_st.ingest_raw_message({"channel": "pong"}, now_ts=t0 + 50.0) is False
    assert hl_st.last_message_ts() == pytest.approx(t0 + 1.0)

    # 2. Silent zombie socket breaks cleanly out of _connect_and_run once stale_reconnect_sec elapses
    class _SilentFakeWs:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def send(self, _msg):
            return None

        async def recv(self):
            await asyncio.sleep(0.05)
            raise asyncio.TimeoutError()

    class _FakeWsLib:
        class exceptions:
            ConnectionClosed = RuntimeError

        @staticmethod
        def connect(*_a, **_kw):
            return _SilentFakeWs()

    monkeypatch.setattr(ws_mod, "_websockets", _FakeWsLib)
    monkeypatch.setattr(ws_mod, "WS_RECV_TIMEOUT", 0.02)
    silent_st = BinanceFuturesMarkPriceStream(["BTCUSDT"], stale_reconnect_sec=0.08)
    t_start = time.monotonic()
    asyncio.run(silent_st._connect_and_run())
    elapsed = time.monotonic() - t_start
    assert 0.06 <= elapsed < 2.0

    # 3. WhalePositioningCollector uses HyperliquidAssetCtxStream from ws_hub with 0 REST metaAndAssetCtxs calls
    hub = TelemetryWsHub(["HYPEUSDC"])
    hub.hl_asset_ctx_stream.ingest_raw_message(
        {"channel": "activeAssetCtx", "data": {"coin": "HYPE", "ctx": {"funding": "0.000025", "openInterest": "100000.0", "markPx": "60.0", "oraclePx": "60.0"}}},
        now_ts=t0,
    )
    wh_col = WhalePositioningCollector(cache_dir=str(tmp_path), start_sync=True)
    wh_col.ws_hub = hub
    monkeypatch.setattr(
        wh_col,
        "_fetch_json_dict",
        lambda url, label, *_a, **_kw: {"result_list": [{"px": "60.0", "sz": "10.0", "side": "B", "time": int(t0 * 1000)}]} if label == "recentTrades" else {},
    )
    hl_rest_called = [False]
    monkeypatch.setattr(wh_col, "_fetch_hyperliquid_asset_ctx", lambda *_a, **_kw: hl_rest_called.__setitem__(0, True) or None)
    snap = wh_col._fetch_hyperliquid_whale_fallback("HYPEUSDC", 0.0, t0 + 2.0, None)
    assert snap is not None
    assert hl_rest_called[0] is False
    assert snap.open_interest_usd == pytest.approx(6_000_000.0)
    assert snap.funding_rate == pytest.approx(0.000025)


def test_public_price_stream_stale_reconnect_watchdog(monkeypatch):
    """Verify BinancePriceStream, HyperliquidPriceStream, and KrakenPriceStream expose silent-socket stale reconnect."""
    import asyncio
    from binance_api import bapi_ws
    from providers import price_poller as pp_mod

    bn = bapi_ws.BinancePriceStream(["BTCUSDC"])
    hl = pp_mod.HyperliquidPriceStream(["HYPEUSDC"])
    kr = pp_mod.KrakenPriceStream(["HYPEUSD"])
    assert bn._stale_reconnect_sec == 120.0
    assert hl._stale_reconnect_sec == 120.0
    assert kr._stale_reconnect_sec == 300.0

    # Silent recv loop exits quickly once stale_reconnect_sec elapses without price frames
    class _SilentWs:
        async def recv(self):
            await asyncio.sleep(5.0)
            return "{}"

    bn_fast = bapi_ws.BinancePriceStream(["BTCUSDC"], stale_reconnect_sec=0.06)
    monkeypatch.setattr(bapi_ws, "WS_RECV_TIMEOUT", 0.02)
    t0 = time.monotonic()
    asyncio.run(bn_fast._recv_loop(_SilentWs()))
    elapsed = time.monotonic() - t0
    assert 0.05 <= elapsed < 2.0

    # Receiving a price tick resets the silent-socket timer
    bn_fast._notify_subscribers("BTCUSDC", [[int(time.time() * 1000), 60000.0]])
    assert bn_fast._is_price_stream_stale(t0) is False


def test_public_price_stream_per_symbol_staleness_and_kraken_xstock_exclusion(monkeypatch):
    """Invariant: one ticking sibling symbol must never mask a silent subscribed symbol, while REST-polled Kraken xStocks are excluded."""
    from binance_api import bapi_ws
    from providers import price_poller as pp_mod
    from providers import ws_stream as ws_mod

    mono_now = [1000.0]
    monkeypatch.setattr(ws_mod.time, "monotonic", lambda: mono_now[0])
    monkeypatch.setattr(pp_mod.time, "monotonic", lambda: mono_now[0])

    # 1. Multi-symbol Binance stream: BTCUSDC ticking must NOT mask silent ETHUSDC once limit elapses.
    bn = bapi_ws.BinancePriceStream(["BTCUSDC", "ETHUSDC"], stale_reconnect_sec=120.0)
    session_start = mono_now[0]
    bn._notify_subscribers("BTCUSDC", [[1_795_760_000_000, 60000.0]])
    bn._notify_subscribers("ETHUSDC", [[1_795_760_000_000, 1700.0]])
    assert bn._is_price_stream_stale(session_start) is False

    mono_now[0] = 1125.0  # +125s: keep BTCUSDC fresh, leave ETHUSDC silent -> MUST detect staleness!
    bn._notify_subscribers("BTCUSDC", [[1_795_760_125_000, 60100.0]])
    assert bn._is_price_stream_stale(session_start) is True

    # Once ETHUSDC ticks too, stream is healthy again.
    bn._notify_subscribers("ETHUSDC", [[1_795_760_125_000, 1705.0]])
    assert bn._is_price_stream_stale(session_start) is False

    # Dynamically adding SOLUSDC starts its staleness grace at add time, not old session_start.
    assert bn.add_symbol("SOLUSDC") is True
    assert bn._is_price_stream_stale(session_start) is False
    mono_now[0] = 1250.0  # +125s after add_symbol without SOLUSDC ticks -> stale even if BTC/ETH ticked
    bn._notify_subscribers("BTCUSDC", [[1_795_760_250_000, 60200.0]])
    bn._notify_subscribers("ETHUSDC", [[1_795_760_250_000, 1710.0]])
    assert bn._is_price_stream_stale(session_start) is True

    # 2. Hyperliquid multi-symbol stream enforces the same per-symbol staleness invariant.
    mono_now[0] = 2000.0
    hl = pp_mod.HyperliquidPriceStream(["HYPEUSDC", "SOLUSDC"], stale_reconnect_sec=120.0)
    hl._notify_subscribers("HYPEUSDC", [[1_795_760_000_000, 62.0]])
    hl._notify_subscribers("SOLUSDC", [[1_795_760_000_000, 71.0]])
    mono_now[0] = 2125.0
    hl._notify_subscribers("HYPEUSDC", [[1_795_760_125_000, 62.5]])
    assert hl._is_price_stream_stale(2000.0) is True

    # 3. Kraken stream excludes REST-polled tokenized xStocks (SPCXxUSD) from WS staleness checks.
    mono_now[0] = 3000.0
    kr = pp_mod.KrakenPriceStream(["HYPEUSD", "SPCXxUSD"], stale_reconnect_sec=300.0)
    assert kr._active_staleness_symbols() == {"HYPEUSD"}
    kr._notify_subscribers("HYPEUSD", [[1_795_760_000_000, 62.0]])
    mono_now[0] = 3310.0
    kr._notify_subscribers("HYPEUSD", [[1_795_760_310_000, 62.2]])
    assert kr._is_price_stream_stale(3000.0) is False
    # If HYPEUSD itself goes silent for >300s, Kraken stream DOES report stale.
    mono_now[0] = 3620.0
    assert kr._is_price_stream_stale(3000.0) is True


def test_pass19_smart_sl_future_start_ts_and_ws_status_invariants_crosscheck(monkeypatch):
    """Pass 19 invariant & cross-check: telemetry WS status rejects far-future last_msg_ts (> now+60s), and SmartStopLossGuard fails safe on corrupt/future start_ts while normalizing epoch-ms."""
    from intelligence.external.guards import smart_stop_loss_guard as ssl_mod

    now_s = 1_795_000_000.0

    # 1. Pure invariant: all 3 telemetry WS stream status() reporters return last_msg_age_sec=None for corrupt far-future _last_msg_ts
    mp_st = BinanceFuturesMarkPriceStream(["BTCUSDT"])
    hl_st = HyperliquidAssetCtxStream(["HYPE"])
    kl_st = BinanceSpotKline5mStream(["BTCUSDC"])
    for st in (mp_st, hl_st, kl_st):
        st._last_msg_ts = now_s + 7200.0
        assert st.status(now=now_s)["last_msg_age_sec"] is None
        st._last_msg_ts = now_s - 12.5
        assert st.status(now=now_s)["last_msg_age_sec"] == pytest.approx(12.5)

    # 2. Dependent cross-check: SmartStopLossGuard.evaluate handles sim start_ts=0.0 (never clamping elapsed=0),
    #    normalizes epoch-ms start_ts, and resets corrupt far-future start_ts so stop-loss expires on schedule.
    from types import SimpleNamespace

    orig_tracker = dict(ssl_mod._GRACE_TRACKER)
    try:
        guard = ssl_mod.SmartStopLossGuard(mode="enforce", grace_seconds=90.0)
        monkeypatch.setattr(ssl_mod, "_send_ntfy_alert", lambda *a, **k: None)
        supportive_whale = SimpleNamespace(
            top_traders_long_pct=0.72,
            taker_buy_sell_ratio=1.35,
            divergence_regime="neutral",
        )

        # Case A: relative simulation start_ts=0.0 at now=100.0 (>90s grace) MUST expire and execute stop-loss
        ssl_mod._GRACE_TRACKER.clear()
        ssl_mod._GRACE_TRACKER["BTCUSDC"] = {
            "start_ts": 0.0,
            "provider": "sim",
            "buy_price": 70000.0,
            "current_price": 66300.0,
        }
        should_exec_0, reason_0, meta_0 = guard.evaluate(
            "BTCUSDC",
            price_decrease=0.052,
            lost_threshold=0.05,
            now=100.0,
            provider="sim",
            current_price=66300.0,
            buy_price=70000.0,
            whale_snapshot=supportive_whale,
        )
        assert should_exec_0 is True
        assert "grace_period_expired" in reason_0
        assert meta_0["grace_elapsed_sec"] == pytest.approx(100.0)

        # Case B: corrupt far-future start_ts (now_s + 7200s) is purged/reset to bounded grace (never deferred 2 hours!)
        ssl_mod._GRACE_TRACKER.clear()
        ssl_mod._GRACE_TRACKER["BTCUSDC"] = {
            "start_ts": now_s + 7200.0,
            "provider": "sim",
            "buy_price": 70000.0,
            "current_price": 66300.0,
        }
        should_exec_f1, _, _ = guard.evaluate(
            "BTCUSDC",
            price_decrease=0.052,
            lost_threshold=0.05,
            now=now_s,
            provider="sim",
            current_price=66300.0,
            buy_price=70000.0,
            whale_snapshot=supportive_whale,
        )
        assert should_exec_f1 is False
        assert ssl_mod._GRACE_TRACKER["BTCUSDC"]["start_ts"] == pytest.approx(now_s)
        should_exec_f2, reason_f2, _ = guard.evaluate(
            "BTCUSDC",
            price_decrease=0.052,
            lost_threshold=0.05,
            now=now_s + 95.0,
            provider="sim",
            current_price=66300.0,
            buy_price=70000.0,
            whale_snapshot=supportive_whale,
        )
        assert should_exec_f2 is True
        assert "grace_period_expired" in reason_f2

        # Case C: valid epoch-ms start_ts (30s ago) normalizes cleanly and defers inside 90s grace window
        ssl_mod._GRACE_TRACKER.clear()
        ssl_mod._GRACE_TRACKER["BTCUSDC"] = {
            "start_ts": (now_s - 30.0) * 1000.0,
            "provider": "sim",
            "buy_price": 70000.0,
            "current_price": 66300.0,
        }
        should_exec_ms, reason_ms, meta_ms = guard.evaluate(
            "BTCUSDC",
            price_decrease=0.052,
            lost_threshold=0.05,
            now=now_s,
            provider="sim",
            current_price=66300.0,
            buy_price=70000.0,
            whale_snapshot=supportive_whale,
        )
        assert should_exec_ms is False
        assert "grace_active" in reason_ms
        assert meta_ms["grace_elapsed_sec"] == pytest.approx(30.0)
    finally:
        ssl_mod._GRACE_TRACKER.clear()
        ssl_mod._GRACE_TRACKER.update(orig_tracker)


def test_pass21_json_ws_stream_recv_error_breaks_and_bapi_watchdog_monotonic(monkeypatch):
    """Pass 21 pure invariants & cross-checks: JsonPublicWsStreamBase breaks on ws.recv() errors instead of CPU-spinning, and BinanceAccountStream._watchdog_loop uses monotonic age against NTP rollbacks."""
    import asyncio
    from binance_api import bapi_ws
    from providers import ws_stream as ws_mod

    # 1. Pure invariant: non-TimeoutError from ws.recv() breaks _connect_and_run() after 1 recv() call (zero spin loop)
    recv_calls = 0

    class _BrokenWs:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send(self, _msg):
            return None

        async def recv(self):
            nonlocal recv_calls
            recv_calls += 1
            raise OSError("socket reset")

    class _FakeWebsocketsModule:
        class exceptions:
            class ConnectionClosed(Exception):
                pass

        @staticmethod
        def connect(*_a, **_kw):
            return _BrokenWs()

    st = BinanceFuturesMarkPriceStream(["BTCUSDT"], stale_reconnect_sec=120.0)
    monkeypatch.setattr(ws_mod, "_websockets", _FakeWebsocketsModule)
    asyncio.run(st._connect_and_run())
    assert recv_calls == 1

    # 2. Dependent cross-check: BinanceAccountStream._watchdog_loop detects silence monotonically even if wall clock steps backwards,
    #    and treats corrupt far-future _last_event_ts (without _last_event_mono) as unhealthy rather than clamping age=0.
    wall_t = [1_795_000_000.0]
    mono_t = [100.0]
    monkeypatch.setattr(bapi_ws.time, "time", lambda: wall_t[0])
    monkeypatch.setattr(bapi_ws.time, "monotonic", lambda: mono_t[0])

    unhealthy_hits: list[str] = []
    acc = bapi_ws.BinanceAccountStream(
        on_event=lambda _e: None,
        on_unhealthy=lambda: (unhealthy_hits.append("unhealthy"), acc._stop_event.set()),
        loss_timeout_sec=10.0,
    )
    acc._available = True
    acc._mark_event()  # records wall=1_795_000_000, mono=100.0
    wall_t[0] = 1_794_999_000.0  # NTP rollback by -1000s!
    mono_t[0] = 115.0            # +15s monotonic silence (> 10s loss_timeout_sec)
    acc._watchdog_loop()
    assert unhealthy_hits == ["unhealthy"]

    # Case B: directly injected far-future _last_event_ts without _last_event_mono triggers fallback instead of age=0.0
    unhealthy_hits.clear()
    acc._stop_event.clear()
    acc._available = True
    acc._healthy = True
    acc._last_event_mono = 0.0
    acc._last_event_ts = wall_t[0] + 7200.0
    acc._watchdog_loop()
    assert unhealthy_hits == ["unhealthy"]


def test_ws_streams_accept_small_caller_skew_after_rest_calls_and_reject_far_future():
    """WS getters must stay fresh when WS ticks arrive seconds after a caller captured ``now`` before REST calls, while rejecting far-future >60s skew."""
    from intelligence.external.collectors.telemetry_ws_streams import BinanceFuturesKline5mStream

    t0_ms = 1_760_040_000_000
    t1_ms = t0_ms + 300_000
    t2_ms = t1_ms + 300_000
    caller_now = (t2_ms + 30_000) / 1000.0
    ws_later_ts = caller_now + 1.5
    ws_corrupt_ts = caller_now + 120.0

    # 1. BinanceFuturesKline5mStream: live WS tick +1.5s after caller_now still serves ws_kline_5m
    fut_kl = BinanceFuturesKline5mStream(["BTCUSDT"])
    fut_kl.seed_from_rest_klines(
        "BTCUSDT",
        [
            [t0_ms, "1", "1", "1", "1", "10", t0_ms + 299_999, "100000.0", 10, "6", "60000.0", "0"],
            [t1_ms, "1", "1", "1", "1", "10", t1_ms + 299_999, "100000.0", 10, "6", "60000.0", "0"],
        ],
        now=caller_now,
    )
    fut_kl._connected = True
    fut_kl.ingest_raw_message(
        {"stream": "btcusdt@kline_5m", "data": {"e": "kline", "s": "BTCUSDT", "k": {"t": t2_ms, "s": "BTCUSDT", "i": "5m", "q": "100000.0", "Q": "70000.0"}}},
        now_ts=ws_later_ts,
    )
    flow = fut_kl.get_futures_flow("BTCUSDT", now=caller_now)
    assert flow is not None
    assert flow["perp_flow_source"] == "ws_kline_5m"
    assert flow["taker_buy_vol_usd"] > flow["taker_sell_vol_usd"]

    fut_kl._last_msg_ts = ws_corrupt_ts
    assert fut_kl.get_futures_flow("BTCUSDT", now=caller_now) is None

    # 2. BinanceSpotKline5mStream: live WS tick +1.5s after caller_now still serves 0-REST spot flow
    spot_kl = BinanceSpotKline5mStream(["BTCUSDC"])
    spot_kl.seed_from_rest_klines(
        "BTCUSDC",
        [
            [t0_ms, "1", "1", "1", "1", "10", t0_ms + 299_999, "100000.0", 10, "6", "60000.0", "0"],
            [t1_ms, "1", "1", "1", "1", "10", t1_ms + 299_999, "100000.0", 10, "6", "60000.0", "0"],
        ],
        now=caller_now,
    )
    spot_kl._connected = True
    spot_kl.ingest_raw_message(
        {"stream": "btcusdc@kline_5m", "data": {"e": "kline", "s": "BTCUSDC", "k": {"t": t2_ms, "s": "BTCUSDC", "i": "5m", "q": "100000.0", "Q": "60000.0"}}},
        now_ts=ws_later_ts,
    )
    assert spot_kl.get_spot_flow_15m("BTCUSDC", now=caller_now) == (60000.0, 300000.0)
    spot_kl._last_msg_ts = ws_corrupt_ts
    assert spot_kl.get_spot_flow_15m("BTCUSDC", now=caller_now) is None

    # 3. BinanceFuturesMarkPriceStream & HyperliquidAssetCtxStream: accept +1.5s skew, reject +120s corrupt future
    mp_st = BinanceFuturesMarkPriceStream(["BTCUSDT"])
    mp_st.ingest_raw_message(
        {"stream": "btcusdt@markPrice@1s", "data": {"e": "markPriceUpdate", "s": "BTCUSDT", "p": "60000.0", "i": "59990.0", "r": "0.0001"}},
        now_ts=ws_later_ts,
    )
    assert mp_st.get_mark_price("BTCUSDT", now=caller_now) is not None
    mp_st.ingest_raw_message(
        {"stream": "btcusdt@markPrice@1s", "data": {"e": "markPriceUpdate", "s": "BTCUSDT", "p": "60000.0", "i": "59990.0", "r": "0.0001"}},
        now_ts=ws_corrupt_ts,
    )
    assert mp_st.get_mark_price("BTCUSDT", now=caller_now) is None

    hl_st = HyperliquidAssetCtxStream(["HYPE"])
    hl_st.ingest_raw_message(
        {"channel": "activeAssetCtx", "data": {"coin": "HYPE", "ctx": {"funding": "0.00001", "openInterest": "1000", "markPx": "62.0", "oraclePx": "62.0"}}},
        now_ts=ws_later_ts,
    )
    assert hl_st.get_asset_ctx("HYPEUSDC", now=caller_now) is not None
    hl_st.ingest_raw_message(
        {"channel": "activeAssetCtx", "data": {"coin": "HYPE", "ctx": {"funding": "0.00001", "openInterest": "1000", "markPx": "62.0", "oraclePx": "62.0"}}},
        now_ts=ws_corrupt_ts,
    )
    assert hl_st.get_asset_ctx("HYPEUSDC", now=caller_now) is None


def test_json_public_ws_stream_is_fresh_accepts_small_skew_and_rejects_far_future():
    """JsonPublicWsStreamBase.is_fresh() must tolerate small negative caller skew while rejecting far-future or stale timestamps."""
    caller_now = 1_760_045_000.0
    st = BinanceFuturesMarkPriceStream(["BTCUSDT"])
    st.ingest_raw_message(
        {"stream": "btcusdt@markPrice@1s", "data": {"e": "markPriceUpdate", "s": "BTCUSDT", "p": "60000.0", "i": "59995.0", "r": "0.0001"}},
        now_ts=caller_now + 1.5,
    )
    assert st.is_fresh(30.0, now=caller_now) is True
    st._last_msg_ts = caller_now + 120.0
    assert st.is_fresh(30.0, now=caller_now) is False
    st._last_msg_ts = caller_now - 35.0
    assert st.is_fresh(30.0, now=caller_now) is False


def test_orderbook_ws_gap_reseed_non_binance_agg_refresh_and_transient_error_no_poison(tmp_path, monkeypatch):
    """Verify immediate REST re-seed after WS dropout, 0-REST WS agg refresh for non-Binance venues, and no 5m negative cache on transient errors."""
    t0_ms = 1_760_050_200_000
    t1_ms = t0_ms + 300_000
    t2_ms = t1_ms + 300_000
    now_s = (t2_ms + 20_000) / 1000.0

    # 1. Binance WS dropout immediately triggers REST re-seed instead of serving stale 60s WS memo, then respects 60s REST TTL
    hub = TelemetryWsHub(["BTCUSDC"])
    ob_col = OrderbookDepthCollector(cache_dir=str(tmp_path / "bn"), start_sync=True)
    ob_col.ws_hub = hub
    seed_rows = [
        [t0_ms, "1", "1", "1", "1", "10", t0_ms + 299_999, "100000.0", 10, "6", "60000.0", "0"],
        [t1_ms, "1", "1", "1", "1", "10", t1_ms + 299_999, "100000.0", 10, "6", "60000.0", "0"],
        [t2_ms, "1", "1", "1", "1", "10", t2_ms + 299_999, "100000.0", 10, "6", "60000.0", "0"],
    ]
    reseed_rows = [
        [t0_ms, "1", "1", "1", "1", "10", t0_ms + 299_999, "200000.0", 10, "8", "160000.0", "0"],
        [t1_ms, "1", "1", "1", "1", "10", t1_ms + 299_999, "200000.0", 10, "8", "160000.0", "0"],
        [t2_ms, "1", "1", "1", "1", "10", t2_ms + 299_999, "200000.0", 10, "8", "160000.0", "0"],
    ]
    hub.seed_binance_spot_bars("BTCUSDC", seed_rows, now=now_s)
    hub.seed_binance_spot_bars("BTCUSDT", seed_rows, now=now_s)
    hub.binance_spot_kline_stream._connected = True
    hub.binance_spot_kline_stream.ingest_raw_message(
        {"stream": "btcusdc@kline_5m", "data": {"e": "kline", "s": "BTCUSDC", "k": {"t": t2_ms, "s": "BTCUSDC", "i": "5m", "q": "100000.0", "Q": "60000.0"}}},
        now_ts=now_s,
    )
    hub.binance_spot_kline_stream.ingest_raw_message(
        {"stream": "btcusdt@kline_5m", "data": {"e": "kline", "s": "BTCUSDT", "k": {"t": t2_ms, "s": "BTCUSDT", "i": "5m", "q": "100000.0", "Q": "60000.0"}}},
        now_ts=now_s,
    )
    rest_calls = []

    def _fake_bn_rest(url, _body, timeout=3.5):
        rest_calls.append(url)
        return reseed_rows

    monkeypatch.setattr(ob_col, "_fetch_spot_cvd_payload", _fake_bn_rest)
    assert ob_col._resolve_real_spot_cvd_15m("BTCUSDC", venue="binance", now=now_s + 5.0) == pytest.approx(60000.0)
    assert rest_calls == []

    # Simulate WS disconnect just 15s later (still well within 60s memo TTL) -> must bypass WS memo and re-seed via REST
    hub.binance_spot_kline_stream._on_session_end(RuntimeError("vpn_reset"))
    cvd_reseed = ob_col._resolve_real_spot_cvd_15m("BTCUSDC", venue="binance", now=now_s + 20.0)
    assert len(rest_calls) >= 1
    assert cvd_reseed == pytest.approx(360000.0)

    # Next tick 15s later while WS stays down -> honors 60s REST memo without hammering REST
    rest_calls.clear()
    cvd_cached = ob_col._resolve_real_spot_cvd_15m("BTCUSDC", venue="binance", now=now_s + 35.0)
    assert rest_calls == []
    assert cvd_cached == pytest.approx(360000.0)

    # 2. Non-Binance venue (Hyperliquid HYPEUSDC) refreshes Binance USDT agg_spot_cvd from WS RAM during 60s local memo TTL with 0 REST calls
    hub_hl = TelemetryWsHub(["HYPEUSDC"])
    ob_hl = OrderbookDepthCollector(cache_dir=str(tmp_path / "hl"), start_sync=True)
    ob_hl.ws_hub = hub_hl
    hl_calls = []

    def _fake_hl_and_bn(url, body, timeout=3.5):
        hl_calls.append(url)
        if body is not None:
            return [{"t": t2_ms, "T": t2_ms + 59_999, "o": "50.0", "h": "51.0", "l": "50.0", "c": "51.0", "v": "100.0"}]
        return seed_rows

    monkeypatch.setattr(ob_hl, "_fetch_spot_cvd_payload", _fake_hl_and_bn)
    local_1 = ob_hl._resolve_real_spot_cvd_15m("HYPEUSDC", venue="hyperliquid", now=now_s)
    assert local_1 is not None
    assert len(hl_calls) == 2

    hub_hl.binance_spot_kline_stream._connected = True
    hub_hl.binance_spot_kline_stream.ingest_raw_message(
        {"stream": "hypeusdt@kline_5m", "data": {"e": "kline", "s": "HYPEUSDT", "k": {"t": t2_ms, "s": "HYPEUSDT", "i": "5m", "q": "200000.0", "Q": "180000.0"}}},
        now_ts=now_s + 10.0,
    )
    hl_calls.clear()
    local_2 = ob_hl._resolve_real_spot_cvd_15m("HYPEUSDC", venue="hyperliquid", now=now_s + 15.0)
    assert hl_calls == []
    assert local_2 == pytest.approx(local_1)
    # Seeded bars: (100k,60k) + (100k,60k) + live WS (200k,180k) => tot=400k, buy=300k => sib_cvd=+200k
    assert ob_hl._agg_spot_cvd_memo[("hyperliquid", "HYPEUSDC")][1] == pytest.approx(local_1 + 200000.0)

    # 3. Transient TimeoutError must NOT poison _agg_spot_cvd_memo for 5 min, whereas HTTP 400 still caches negative
    ob_err = OrderbookDepthCollector(cache_dir=str(tmp_path / "err"), start_sync=True)
    attempts = {"BTCUSDC": 0, "ETHUSDC": 0}

    class _Http400(Exception):
        code = 400

    def _fake_agg_errors(url, _body, timeout=3.5):
        if "BTCUSDT" in url:
            attempts["BTCUSDC"] += 1
            if attempts["BTCUSDC"] == 1:
                raise TimeoutError("transient_vpn_hiccup")
            return seed_rows
        attempts["ETHUSDC"] += 1
        raise _Http400("HTTP Error 400: Bad Request")

    monkeypatch.setattr(ob_err, "_fetch_spot_cvd_payload", _fake_agg_errors)
    res_fail = ob_err._resolve_agg_spot_cvd_15m(
        "BTCUSDC", venue="binance", now=now_s, local_url="https://api.binance.com/api/v3/klines?symbol=BTCUSDC&interval=5m&limit=3",
        local_cvd=10000.0, local_vol=50000.0, ttl_sec=60.0,
    )
    assert res_fail is None
    assert ("binance", "BTCUSDC") not in ob_err._agg_spot_cvd_memo

    res_ok = ob_err._resolve_agg_spot_cvd_15m(
        "BTCUSDC", venue="binance", now=now_s + 15.0, local_url="https://api.binance.com/api/v3/klines?symbol=BTCUSDC&interval=5m&limit=3",
        local_cvd=10000.0, local_vol=50000.0, ttl_sec=60.0,
    )
    assert res_ok is not None
    assert res_ok[0] == pytest.approx(70000.0)
    assert attempts["BTCUSDC"] == 2

    res_400_1 = ob_err._resolve_agg_spot_cvd_15m(
        "ETHUSDC", venue="binance", now=now_s, local_url="https://api.binance.com/api/v3/klines?symbol=ETHUSDC&interval=5m&limit=3",
        local_cvd=10000.0, local_vol=50000.0, ttl_sec=60.0,
    )
    assert res_400_1 is None
    assert ob_err._agg_spot_cvd_memo[("binance", "ETHUSDC")][1] is None
    res_400_2 = ob_err._resolve_agg_spot_cvd_15m(
        "ETHUSDC", venue="binance", now=now_s + 15.0, local_url="https://api.binance.com/api/v3/klines?symbol=ETHUSDC&interval=5m&limit=3",
        local_cvd=10000.0, local_vol=50000.0, ttl_sec=60.0,
    )
    assert res_400_2 is None
    assert attempts["ETHUSDC"] == 1


def test_whale_collector_reseeds_1h_ws_flow_and_preserves_live_15m_on_seed_error(tmp_path, monkeypatch):
    """When BinanceFuturesKline5mStream has only 3 bars (no 1h stats yet), WhalePositioningCollector seeds 13 bars to unlock WS 1h flow and preserves live 5m/15m on seed error."""
    import intelligence.external.collectors.whale_positioning_collector as wp_mod
    from intelligence.external.collectors.whale_positioning_collector import WhalePositioningCollector

    base_ms = 1_760_060_400_000
    bars_13 = [
        [base_ms + i * 300_000, "1", "1", "1", "1", "10", base_ms + i * 300_000 + 299_999, "100000.0", 20, "7", "70000.0", "0"]
        for i in range(13)
    ]
    now_s = (bars_13[-1][0] + 30_000) / 1000.0

    def _mock_latest_row(url, label, *_a, **_kw):
        if "topLongShortPositionRatio" in url:
            row = {"longShortRatio": "1.2", "longAccount": "0.55", "shortAccount": "0.45"}
            return row, [row]
        if "takerlongshortRatio" in url:
            row = {"buyVol": "10.0", "sellVol": "10.0", "buySellRatio": "1.0", "timestamp": int((now_s - 600) * 1000)}
            return row, [row]
        oi_rows = [
            {"sumOpenInterest": "1000", "sumOpenInterestValue": "60000000"},
            {"sumOpenInterest": "1010", "sumOpenInterestValue": "60600000"},
        ]
        return oi_rows[-1], oi_rows

    # 1. Successful 1h re-seed unlocks WS taker_ratio_1h / cvd_1h_usd
    hub = TelemetryWsHub(["BTCUSDC"])
    hub.seed_binance_futures_bars("BTCUSDT", bars_13[-3:], now=now_s)
    hub.binance_futures_kline_stream._connected = True
    hub.binance_futures_kline_stream.ingest_raw_message(
        {"stream": "btcusdt@kline_5m", "data": {"e": "kline", "s": "BTCUSDT", "k": {"t": bars_13[-1][0], "s": "BTCUSDT", "i": "5m", "q": "100000.0", "Q": "70000.0"}}},
        now_ts=now_s,
    )
    pre_flow = hub.get_binance_futures_flow("BTCUSDT", now=now_s)
    assert pre_flow is not None and pre_flow.get("taker_ratio_1h") is None

    wh_col = WhalePositioningCollector(cache_dir=str(tmp_path / "ok"), start_sync=True)
    wh_col.ws_hub = hub
    monkeypatch.setattr(wh_col, "_fetch_latest_json_row", _mock_latest_row)
    seed_urls = []

    def _fake_seed_ok(url, **_kw):
        seed_urls.append(url)
        return bars_13

    monkeypatch.setattr(wp_mod, "fetch_public_json", _fake_seed_ok)
    snap = wh_col.fetch("BTCUSDC", allow_network=True, now=now_s + 2.0)
    assert snap is not None
    assert len(seed_urls) == 1
    assert snap.perp_flow_source == "ws_kline_5m"
    assert snap.taker_ratio_1h == pytest.approx(70000.0 / 30000.0, rel=1e-3)
    assert snap.cvd_1h_usd is not None and snap.cvd_1h_usd > 400_000.0

    # 2. Failed 1h re-seed preserves live 5m/15m ws_flow rather than downgrading to stale REST
    hub_err = TelemetryWsHub(["ETHUSDC"])
    hub_err.seed_binance_futures_bars("ETHUSDT", bars_13[-3:], now=now_s)
    hub_err.binance_futures_kline_stream._connected = True
    hub_err.binance_futures_kline_stream.ingest_raw_message(
        {"stream": "ethusdt@kline_5m", "data": {"e": "kline", "s": "ETHUSDT", "k": {"t": bars_13[-1][0], "s": "ETHUSDT", "i": "5m", "q": "100000.0", "Q": "70000.0"}}},
        now_ts=now_s,
    )
    wh_err = WhalePositioningCollector(cache_dir=str(tmp_path / "err"), start_sync=True)
    wh_err.ws_hub = hub_err
    monkeypatch.setattr(wh_err, "_fetch_latest_json_row", _mock_latest_row)
    monkeypatch.setattr(wp_mod, "fetch_public_json", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("seed_timeout")))
    snap_err = wh_err.fetch("ETHUSDC", allow_network=True, now=now_s + 2.0)
    assert snap_err is not None
    assert snap_err.perp_flow_source == "ws_kline_5m"
    assert snap_err.taker_buy_sell_ratio == pytest.approx(70000.0 / 30000.0, rel=1e-3)


def test_microstructure_evaluator_normalizes_1h_and_4h_funding_rates_to_8h():
    """Verify enrich_microstructure_cvd and compute_liquidation_clusters normalize 1h/4h funding to 8h-equivalent rate."""
    from intelligence.sentiment.evaluators.microstructure_evaluator import (
        compute_liquidation_clusters,
        enrich_microstructure_cvd,
    )

    def _base_minfo(**overrides):
        d = {
            "best_bid": 59.99,
            "best_ask": 60.01,
            "ob_mid_price": 60.0,
            "ob_imbalance": 0.66,
            "spot_cvd_15m_usd": 150_000.0,
            "spot_cvd_source": "real_spot",
            "spot_vol_15m_usd": 400_000.0,
            "cvd_15m_usd": -100_000.0,
            "cvd_5m_usd": -20_000.0,
            "cvd_1h_usd": -80_000.0,
            "taker_buy_vol_usd": 150_000.0,
            "taker_sell_vol_usd": 250_000.0,
            "taker_buy_sell_ratio": 0.6,
            "oi_usd": 15_000_000.0,
            "whale_long_pct": 55.0,
            "perp_flow_source": "ws_kline_5m",
        }
        d.update(overrides)
        return d

    pinfo = {"price": 60.0, "chg_15m_pct": 0.30, "vol_1h_pct": 1.5}

    # Overheated Hyperliquid 1h funding (+0.00009/1h = +78.84%/yr, 8h-equiv +0.00072 >> 0.0001) must NOT trigger squeeze
    m_hl_hot = _base_minfo(funding_rate=0.00009, funding_annualized_pct=78.84, funding_interval_hours=1)
    enrich_microstructure_cvd(m_hl_hot, pinfo)
    assert m_hl_hot["spot_perp_flow_regime"] != "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"

    # Overheated 4h funding (+0.00009/4h = 8h-equiv +0.00018 > 0.0001) without annualized field must also block squeeze
    m_4h_hot = _base_minfo(funding_rate=0.00009, funding_interval_hours=4)
    enrich_microstructure_cvd(m_4h_hot, pinfo)
    assert m_4h_hot["spot_perp_flow_regime"] != "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"

    # Negative Hyperliquid 1h funding (-0.00001/1h = -8.76%/yr, 8h-equiv -0.00008 <= 0.0001) DOES trigger squeeze
    m_hl_neg = _base_minfo(funding_rate=-0.00001, funding_annualized_pct=-8.76, funding_interval_hours=1)
    enrich_microstructure_cvd(m_hl_neg, pinfo)
    assert m_hl_neg["spot_perp_flow_regime"] == "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"

    # compute_liquidation_clusters gives identical result with funding_interval_hours=1 vs funding_annualized_pct=87.6
    c_itv = compute_liquidation_clusters(_base_minfo(funding_rate=0.0001, funding_interval_hours=1), pinfo)
    c_ann = compute_liquidation_clusters(_base_minfo(funding_rate=0.0001, funding_annualized_pct=87.6), pinfo)
    assert c_itv == c_ann


def test_hyperliquid_extract_spot_flow_15m_respects_since_ts():
    """HyperliquidProvider.extract_spot_flow_15m_usd must exclude bars older than since_ts while keeping legacy timestamp-less bars working."""
    from providers.hyperliquid_provider import HyperliquidProvider

    win_start_s = 1_760_070_000.0
    stale_bar = {"t": int((win_start_s - 7200) * 1000), "T": int((win_start_s - 7140) * 1000), "o": "60.0", "h": "60.0", "l": "55.0", "c": "55.0", "v": "1000.0"}
    fresh_bar = {"t": int((win_start_s + 60) * 1000), "T": int((win_start_s + 120) * 1000), "o": "55.0", "h": "56.0", "l": "55.0", "c": "56.0", "v": "100.0"}

    # Stale bar excluded, fresh bar included
    res_mix = HyperliquidProvider.extract_spot_flow_15m_usd([stale_bar, fresh_bar], since_ts=win_start_s)
    assert res_mix is not None
    assert res_mix[0] > 0.0
    assert res_mix[1] == pytest.approx(5550.0, rel=0.05)

    # All bars stale -> returns (0.0, 0.0) instead of stale CVD
    assert HyperliquidProvider.extract_spot_flow_15m_usd([stale_bar], since_ts=win_start_s) == (0.0, 0.0)

    # Legacy bars without timestamps remain supported
    res_legacy = HyperliquidProvider.extract_spot_flow_15m_usd([{"o": "55.0", "h": "56.0", "l": "55.0", "c": "56.0", "v": "100.0"}], since_ts=win_start_s)
    assert res_legacy is not None and res_legacy[0] > 0.0


def test_bybit_liquidation_collector_uses_exchange_event_timestamp():
    """BybitLiquidationCollector._ingest must use exchange item['T'] timestamp rather than local wall clock."""
    from intelligence.external.collectors.bybit_liquidations_collector import BybitLiquidationCollector

    col = BybitLiquidationCollector(symbols=["BTCUSDT"], start_sync=False)
    ev_ts = 1_760_080_000.0
    payload = encode_json_payload({
        "topic": "allLiquidation.BTCUSDT",
        "ts": int((ev_ts + 2.0) * 1000),
        "data": [{"T": int(ev_ts * 1000), "s": "BTCUSDT", "S": "Sell", "v": "0.5", "p": "100000.0"}],
    })
    col._ingest(payload)
    snap_fresh = col.get_summary("BTCUSDT", now=ev_ts + 5.0)
    assert snap_fresh.events_count == 1
    assert snap_fresh.short_liq_usd == pytest.approx(50000.0)
    assert snap_fresh.last_event_ts == pytest.approx(ev_ts)
    snap_aged = col.get_summary("BTCUSDT", now=ev_ts + 1000.0)
    assert snap_aged.events_count == 0






