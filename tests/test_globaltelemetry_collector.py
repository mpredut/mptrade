"""Unit tests for GlobalTelemetryCollector."""

import botcore
import external_order_guard as eog
import json
import order_guard
import os
import pytest
import subprocess
import threading
import time
from cacheaccount import (
    CacheAccountManagerBase,
    CacheAssetValueManager,
    CacheOrderFilledManager,
    CacheTradeManager,
)
from cachepaths import (
    TRAILING_STATE_FILENAME,
    iter_venue_cycle_state_files,
    resolve_cachedb_filepath,
    resolve_venue_runtime_dir,
    resolve_venue_trailing_state_path,
)
from cacheprice import (
    Cache24PriceManager,
    Cache365PriceManager,
    CacheCurrentPriceManager,
    CachePriceManagerBase,
    CacheSparsePriceManager,
)
from cachetrend import CacheLongTrendManager, CacheShortTrendManager
from external_order_guard import ExternalOrderGuardsEvaluator
from instrument_registry import venue_for_symbol
from intelligence.composite import CompositeMarketIntelligence
from intelligence.external.collectors.base_collector import (
    TelemetryCacheCollectorInterface,
    TelemetryCollectorFactory,
    _DiskBackedSymbolCollector,
)
from intelligence.external.collectors.bybit_liquidations_collector import BybitLiquidationCollector
from intelligence.external.collectors.derivatives_telemetry_collector import (
    DerivativesTelemetry,
    DerivativesTelemetryCollector,
)
from intelligence.external.collectors.orderbook_depth_collector import (
    OrderbookDepthCollector,
    OrderbookSnapshot,
)
from intelligence.external.collectors.whale_positioning_collector import (
    WhalePositioningCollector,
    WhalePositioningSnapshot,
)
from intelligence.external.guards.cascade_guard import LiquidationCascadeGuard
from intelligence.external.guards.funding_crowding_guard import FundingCrowdingGuard
from intelligence.external.guards.orderbook_wall_guard import OrderbookWallGuard
from intelligence.external.guards.smart_stop_loss_guard import SmartStopLossGuard
from intelligence.external.guards.whale_divergence_guard import WhaleDivergenceGuard
from intelligence.globaltelemetry_collector import GlobalTelemetryCollector
from intelligence.internal.guards.exhaustion_guard import WeibullExhaustionGuard
from intelligence.internal.guards.guard_decision import (
    BrakeAction,
    OrderGuardEvaluatorBase,
    OrderGuardEvaluatorFactory,
    OrderGuardEvaluatorInterface,
    fetch_guard_snapshot,
)
from intelligence.internal.guards.noise_guard import NoiseFloorGuard
from intelligence.internal.guards.parabolic_guard import ParabolicSurgeGuard
from intelligence.internal.guards.trend_significance_guard import TrendSignificanceGuard
from intelligence.internal.state import survival as surv_mod
from intelligence.macro.geopolitical_analyzer import GeopoliticalThreatAnalyzer
from intelligence.macro.geopolitical_guard import GeopoliticalShockGuard
from intelligence.macro.news_feed_collector import NewsFeedCollector
from intelligence.macro_analyzer import MacroAnalyzer
from intelligence.sentiment.collectors import (
    microstructure_collector as mc_mod,
    pretrade_telemetry_collector as ptc_mod,
)
from intelligence.sentiment.collectors.fear_greed_collector import (
    FearGreedCollector,
    FearGreedSnapshot,
)
from intelligence.sentiment.collectors.macro_telemetry_collector import (
    InitialPricesAndTrendsCollector,
    MacroAndNewsSensorsCollector,
    MacroBenchmarksSnapshotCollector,
    MacroTelemetryCollectorBase,
    MarketAndPortfolioSnapshotOrchestrator,
    PortfolioAndVenueCyclesCollector,
)
from intelligence.sentiment.collectors.market_breadth_collector import (
    MarketBreadthCollector,
    MarketBreadthSnapshot,
)
from intelligence.sentiment.collectors.microstructure_collector import (
    CompositeSymbolPriceSeriesLoader,
    EquityYahoo5dChartCollector,
    Fleet24hAndMicrostructureEnricher,
    MicrostructureCacheCollectorBase,
    PriceSeriesCacheCollectorBase,
    SymbolMicrostructureSnapshotCollector,
    update_microstructure_cycle_deltas,
)
from intelligence.sentiment.collectors.portfolio_collector import (
    BotRuntimeStatesCollector,
    KrakenXstocksCollector,
    PortfolioCacheCollectorBase,
    RecentOrdersAndPositionEnricherCollector,
    SymbolBestRecentFillsCollector,
    TradablePositionsAndOrdersCollector,
    VenueCyclesCollector,
    VenueTrailingMapsCollector,
    _resolve_order_cache_files,
)
from intelligence.sentiment.collectors.pretrade_telemetry_collector import (
    PretradeEvaluationContext,
    PretradePillarCollectorBase,
    PretradeTelemetryOrchestrator,
    PretradeTelemetrySnapshot,
    collect_pretrade_telemetry,
    read_pretrade_telemetry_snapshot,
    refresh_pretrade_telemetry_caches,
)
from intelligence.sentiment.evaluators.macro_telemetry_evaluator import (
    AssetScopeFilterEvaluator,
    CrossAssetRegimeEvaluator,
    DeribitOptionsSurfaceEvaluator,
    EquityMacroRegimeEvaluator,
    FuturesPremarketLeadEvaluator,
    InstitutionalPostureDivergenceEvaluator,
    LiveVenueEquityReconciliationEvaluator,
    MacroTelemetryEvaluatorBase,
)
from intelligence.sentiment.evaluators.microstructure_evaluator import (
    CrossVenueSiblingArbEvaluator,
    CrossVenueTrendsEnricherEvaluator,
    LiquidationClusterEvaluator,
    MicrostructureCycleDeltaEvaluator,
    MicrostructureEvaluatorBase,
    OrderbookCvdFlowEvaluator,
    SiblingSymbolTelemetrySyncEvaluator,
    enrich_cross_venue_trends,
)
from intelligence.sentiment.evaluators.portfolio_evaluator import (
    PortfolioEvaluatorBase,
    PositionCostBasisEnrichmentEvaluator,
    SymbolRecentFillsEvaluator,
    VenueCycleReconciliationEvaluator,
    VenueCycleStateEvaluator,
)
from intelligence.sentiment.evaluators.asset_session_policy import (
    AssetSessionPolicy,
    Crypto24x7SessionPolicy,
    EquityRthSessionPolicy,
    resolve_asset_session_policy,
)
from intelligence.sentiment.evaluators.price_series_evaluator import (
    Horizon24hPriceEvaluator,
    PriceSeriesEvaluatorBase,
    ShortTrendAndKalmanEvaluator,
    Structural7dWaveEvaluator,
    TelemetryEvaluatorFactory,
    TelemetryEvaluatorInterface,
    VolumeProfileEvaluator,
    apply_24h_series_enrichment,
    recalculate_live_price_geometry,
)
from intelligence.sentiment.evaluators.tca_risk_evaluator import (
    CrossMarketContextEvaluator,
    EnterprisePortfolioRiskEvaluator,
    OpenLimitOrdersTcaEvaluator,
    TcaRiskEvaluatorBase,
    VenueFeeAndLimitsEvaluator,
)
from intelligence.sentiment.guards.extreme_greed_guard import ExtremeGreedGuard
from intelligence.sentiment.guards.high_stake_guard import (
    HighStakeGuard,
    PreTradeLLMGuardBase,
    _HIGH_STAKE_DECISION_CACHE,
)
from intelligence.sentiment.guards.panic_washout_guard import PanicWashoutGuard
from intelligence.sentiment.guards.post_stop_reentry_guard import (
    PostStopReentryGuard,
    clear_post_stop_reentry_cache,
)
from intelligence.sentiment.sentiment_advisor import SentimentAdvisor
from llm_order_guard import LLMOrderGuardsEvaluator
from orchestratorOS.supervisor.autonomous_ai_reconciler import TelemetrySensorSnapshot
from order_guard import (
    CompositeProfitGuardEvaluator,
    IntelligenceMacroSentimentGuardEvaluator,
    MathProfitReferenceGuardEvaluator,
)
from qlimit_order_guard import QLimit2OrderGuardEvaluator
from state_io import save_json_state
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class _CustomAuditStage(PretradePillarCollectorBase):
    def evaluate(self, ctx: PretradeEvaluationContext) -> None:
        ctx.telemetry["Custom Polymorphic Pillar"] = f"{ctx.symbol}:{ctx.session_policy.cls_name}"


def test_collector_initialization(temp_cache_dir):
    collector = GlobalTelemetryCollector(
        symbols=["BTCUSDC", "TAOUSDC"],
        cache_dir=temp_cache_dir,
        orderbook_interval_sec=10.0,
        derivatives_interval_sec=20.0,
        whale_interval_sec=30.0,
        news_interval_sec=60.0,
        fear_greed_interval_sec=120.0,
        breadth_interval_sec=90.0,
    )
    assert collector.symbols == ["BTCUSDC", "TAOUSDC"]
    assert collector.orderbook_interval_sec == 10.0
    assert collector.orderbook_collector.cache_ttl_sec == 8.0
    assert collector.orderbook_collector.disk_ttl_sec == 8.0
    assert collector.derivatives_interval_sec == 20.0
    assert collector.derivatives_collector.cache_ttl_sec == 16.0
    assert collector.derivatives_collector.disk_ttl_sec == 16.0
    assert collector.whale_interval_sec == 30.0
    assert collector.whale_collector.cache_ttl_sec == 24.0
    assert collector.whale_collector.disk_ttl_sec == 24.0
    assert collector.news_interval_sec == 60.0
    assert collector.fear_greed_interval_sec == 120.0
    assert collector.breadth_interval_sec == 90.0


def test_collector_run_cycle_mocked(temp_cache_dir):
    collector = GlobalTelemetryCollector(
        symbols=["BTCUSDC"],
        cache_dir=temp_cache_dir,
    )

    mock_ob = OrderbookSnapshot(
        symbol="BTCUSDC",
        mid_price=60000.0,
        bid_depth_usd=100000.0,
        ask_depth_usd=80000.0,
        imbalance_ratio=0.55,
        largest_bid_wall_usd=20000.0,
        largest_bid_wall_price=59900.0,
        largest_ask_wall_usd=15000.0,
        largest_ask_wall_price=60100.0,
        ts=time.time(),
    )
    mock_deriv = DerivativesTelemetry(
        symbol="BTCUSDC",
        funding_rate=0.0001,
        predicted_funding_rate=0.0001,
        open_interest=5000.0,
        open_interest_usd=300000000.0,
        ts=time.time(),
    )
    mock_whale = WhalePositioningSnapshot(
        symbol="BTCUSDC",
        top_traders_long_ratio=1.5,
        top_traders_long_pct=0.6,
        taker_buy_sell_ratio=1.2,
        taker_buy_vol_usd=500000.0,
        taker_sell_vol_usd=400000.0,
        open_interest_usd=300000000.0,
        open_interest_1h_change_pct=1.5,
        divergence_regime="accumulation",
        ts=time.time(),
    )
    mock_fg = FearGreedSnapshot(
        value=65,
        classification="Greed",
        timestamp=time.time(),
        historical_values=(65, 60),
        trend_7d_change=5,
        is_extreme_fear=False,
        is_extreme_greed=False,
    )
    mock_breadth = MarketBreadthSnapshot(
        advance_ratio=0.62,
        advancing_count=217,
        declining_count=133,
        total_count=350,
        median_change_pct=1.45,
        mean_change_pct=1.20,
        dispersion_std=0.85,
        regime="BULLISH_BREADTH",
        top_gainers=(),
        top_losers=(),
        ts=time.time(),
    )

    with patch.object(collector.orderbook_collector, "fetch", return_value=mock_ob), \
         patch.object(collector.derivatives_collector, "fetch", return_value=mock_deriv), \
         patch.object(collector.whale_collector, "fetch", return_value=mock_whale), \
         patch.object(collector.news_collector, "fetch", return_value=MagicMock()), \
         patch.object(collector.fear_greed_collector, "fetch", return_value=mock_fg), \
         patch.object(collector.breadth_collector, "fetch", return_value=mock_breadth), \
         patch.object(collector, "update_macro_benchmarks", return_value=True), \
         patch.object(collector, "update_macro_calendar", return_value=True), \
         patch.object(collector, "update_etf_flows", return_value=True), \
         patch.object(collector, "update_onchain_flow", return_value=True), \
         patch.object(collector, "update_long_horizon", return_value=True), \
         patch.object(collector, "update_intraday_ohlc_archives", return_value=True), \
         patch.object(collector, "update_pretrade_caches", return_value=True):

        res = collector.run_cycle(force=True)

        assert res["orderbook_updated"] == 1
        assert res["derivatives_updated"] == 1
        assert res["whale_updated"] == 1
        assert res["news_updated"] is True
        assert res["fear_greed_updated"] is True
        assert res["breadth_updated"] is True
        assert res["macro_benchmarks_updated"] is True
        assert res["pretrade_caches_updated"] is True

        # Heartbeat verification
        hb_path = os.path.join(temp_cache_dir, "globaltelemetry_collector.heartbeat")
        assert os.path.exists(hb_path)
        with open(hb_path, "r", encoding="utf-8") as f:
            hb = json.load(f)
        assert hb["status"] == "alive"
        assert hb["symbols"] == ["BTCUSDC"]

        # Cache file verifications
        fg_path = os.path.join(temp_cache_dir, "fear_greed_collect.json")
        assert os.path.exists(fg_path)
        with open(fg_path, "r", encoding="utf-8") as f:
            fg_data = json.load(f)
        assert fg_data["value"] == 65
        assert fg_data["sentiment"] == "Greed"


def test_collector_bounded_step_timeout_still_writes_heartbeat(temp_cache_dir):
    collector = GlobalTelemetryCollector(
        symbols=["BTCUSDC"],
        cache_dir=temp_cache_dir,
        skip_external=True,
        skip_news=False,
    )
    hb_path = os.path.join(temp_cache_dir, "globaltelemetry_collector.heartbeat")

    def slow_step():
        time.sleep(0.5)
        return True

    ok = collector._run_step_bounded(slow_step, timeout_sec=0.05, label="hung_dns_test")
    assert ok is False

    collector.write_heartbeat({"ts": time.time(), "symbols": ["BTCUSDC"]})
    assert os.path.exists(hb_path)


def test_bounded_step_skips_overlapping_thread_and_backs_off(temp_cache_dir):

    collector = GlobalTelemetryCollector(
        symbols=["HYPEUSD"],
        cache_dir=temp_cache_dir,
        orderbook_interval_sec=60.0,
        derivatives_interval_sec=60.0,
        whale_interval_sec=60.0,
    )

    gate = threading.Event()
    calls = 0

    def blocked_step():
        nonlocal calls
        calls += 1
        gate.wait(timeout=2.0)
        return True

    try:
        assert collector._run_step_bounded(blocked_step, timeout_sec=0.05, label="overlap_test") is False
        # While the first timed-out thread is still alive, a second call with the same label must not spawn a duplicate thread
        assert collector._run_step_bounded(blocked_step, timeout_sec=0.05, label="overlap_test") is False
        assert calls == 1
    finally:
        gate.set()

    # Verify failed step applies retry backoff instead of retrying 1s later
    with patch.object(collector, "update_orderbook", return_value=False) as mock_ob, \
         patch.object(collector, "update_derivatives", return_value=True), \
         patch.object(collector, "update_whale", return_value=True), \
         patch.object(collector, "update_news", return_value=True), \
         patch.object(collector, "update_fear_greed", return_value=True), \
         patch.object(collector, "update_market_breadth", return_value=True), \
         patch.object(collector, "update_macro_benchmarks", return_value=True), \
         patch.object(collector, "update_onchain_flow", return_value=True):
        collector.run_cycle(force=False, now=1000.0)
        assert mock_ob.call_count == 1
        # 1 second later (now=1001.0), orderbook must still be in backoff (15s for 60s interval)
        collector.run_cycle(force=False, now=1001.0)
        assert mock_ob.call_count == 1
        # 16 seconds later (now=1016.0), retry backoff has elapsed and it retries
        collector.run_cycle(force=False, now=1016.0)
        assert mock_ob.call_count == 2

    # Verify OrderbookDepthCollector remembers the working URL per symbol after fallback
    ob_col = OrderbookDepthCollector(cache_dir=temp_cache_dir, cache_ttl_sec=0.0, disk_ttl_sec=0.0)
    urls_called = []

    def fake_fetch_json(url, label, lookup_sym, **kwargs):
        urls_called.append(url)
        if "api.binance.com" in url:
            raise RuntimeError("HTTP 400 Invalid symbol")
        return {
            "result": {
                "SUIUSD": {
                    "bids": [["20.0", "10.0"]],
                    "asks": [["20.1", "10.0"]],
                }
            }
        }

    with patch.object(ob_col, "_fetch_json_dict", side_effect=fake_fetch_json):
        s1 = ob_col.fetch("SUIUSD", allow_network=True, now=1000.0)
        assert s1 is not None
        assert len(urls_called) == 3  # SUIUSDC spot, SUIUSDT spot, then Kraken SUIUSD
        assert "api.kraken.com" in urls_called[-1]

        urls_called.clear()
        s2 = ob_col.fetch("SUIUSD", allow_network=True, now=1010.0)
        assert s2 is not None
        assert len(urls_called) == 1  # Goes straight to preferred Kraken URL on subsequent fetch!
        assert "api.kraken.com" in urls_called[0]


def test_three_tier_polymorphic_telemetry_evaluators_and_collectors(temp_cache_dir):

    for abstract_cls in (
        TelemetryEvaluatorInterface,
        PriceSeriesEvaluatorBase,
        MicrostructureEvaluatorBase,
        AssetSessionPolicy,
        TelemetryCacheCollectorInterface,
        PriceSeriesCacheCollectorBase,
        MicrostructureCacheCollectorBase,
        PretradePillarCollectorBase,
    ):
        with pytest.raises(TypeError):
            abstract_cls()

    crypto_pol = resolve_asset_session_policy("BTCUSDC")
    eq_pol = resolve_asset_session_policy("NVDA_US_EQ")
    assert isinstance(crypto_pol, Crypto24x7SessionPolicy)
    assert isinstance(eq_pol, EquityRthSessionPolicy)
    assert crypto_pol.is_equity is False and eq_pol.is_equity is True

    series = [[1_700_000_000_000 + i * 3600_000, 100.0 + i * 0.5, 1000.0] for i in range(25)]
    vp_ev = VolumeProfileEvaluator()
    h24_ev = Horizon24hPriceEvaluator()
    s7d_ev = Structural7dWaveEvaluator()
    stk_ev = ShortTrendAndKalmanEvaluator()
    assert isinstance(vp_ev, PriceSeriesEvaluatorBase)
    assert "poc_px" in vp_ev.evaluate(series)
    m24 = h24_ev.evaluate(series)
    assert m24.get("chg_24h_pct") == 12.0 and "poc_px" in m24 and "bounce_24h_low_pct" in m24
    m7d = s7d_ev.evaluate([100.0, 105.0, 98.0, 112.0], cur_px=112.0)
    assert m7d.get("high_7d") == 112.0
    st_out = stk_ev.evaluate(series, live_px=112.5)
    assert st_out.get("price") == 112.5

    cvd_ev = OrderbookCvdFlowEvaluator()
    liq_ev = LiquidationClusterEvaluator()
    arb_ev = CrossVenueSiblingArbEvaluator()
    cd_ev = MicrostructureCycleDeltaEvaluator()
    assert isinstance(cvd_ev, MicrostructureEvaluatorBase)
    m_sample = {"ob_imbalance": 0.62, "taker_buy_sell_ratio": 1.25, "cvd_15m_usd": 500_000.0, "oi_usd": 10_000_000.0}
    cvd_ev.evaluate(m_sample, price_info={"price": 112.0, "chg_15m_pct": 0.4})
    assert "cvd_regime" in m_sample
    liq_res = liq_ev.evaluate({"price": 112.0, "low_24h": 100.0, "high_24h": 115.0}, micro_info=m_sample)
    assert "long_liq_px" in liq_res
    assert isinstance(arb_ev, MicrostructureEvaluatorBase)
    assert isinstance(cd_ev, MicrostructureEvaluatorBase)

    loader = TelemetryCollectorFactory.get_price_series_loader()
    assert isinstance(loader, CompositeSymbolPriceSeriesLoader)
    assert loader.price_24_cls is Cache24PriceManager
    assert loader.price_365_cls is Cache365PriceManager
    assert loader.price_sparse_cls is CacheSparsePriceManager
    assert loader.current_price_cls is CacheCurrentPriceManager
    assert Cache365PriceManager.disk_filename_for_symbol("BTCUSDC") == "cache_365_price_BTCUSDC.jsonl"
    assert Cache24PriceManager.disk_filename_for_symbol("BTCUSDC") == "cache_24_price_BTCUSDC.jsonl"
    assert CacheSparsePriceManager.disk_filename_for_symbol("BTCUSDC") == "cache_sparse_price_BTCUSDC.jsonl"
    assert CacheCurrentPriceManager.disk_filename_for_symbol() == "cache_current_price.json"

    assert CacheShortTrendManager.disk_filename_for_symbol() == "cache_short_trend.json"
    assert CacheShortTrendManager.live_window_relpath_for_symbol("BTCUSDC").replace("\\", "/") == "24trend/live_BTCUSDC.json"
    assert CacheShortTrendManager.live_window_relpath_for_symbol("SPCXxUSD").replace("\\", "/") == "24trend/live_SPCXxUSD.json"
    assert CacheShortTrendManager.live_window_relpath_for_symbol("SPCXXUSD").replace("\\", "/") == "24trend/live_SPCXxUSD.json"
    assert CacheShortTrendManager.live_window_relpath_for_symbol("ANTXUSD").replace("\\", "/") == "24trend/live_ANTxUSD.json"
    assert Cache24PriceManager.disk_filename_for_symbol("SPCXXUSD") == "cache_24_price_SPCXxUSD.jsonl"
    assert Cache365PriceManager.disk_filename_for_symbol("ANTXUSD") == "cache_365_price_ANTxUSD.jsonl"
    assert CacheSparsePriceManager.disk_filename_for_symbol("SPCXXUSD") == "cache_sparse_price_SPCXxUSD.jsonl"
    stm_case = CacheShortTrendManager(
        symbols=["SPCXxUSD"],
        filename=os.path.join(temp_cache_dir, "cache_short_trend.json"),
        data_sync_mode="disk_reader",
    )
    assert os.path.basename(stm_case._live_trend_file("SPCXXUSD")) == "live_SPCXxUSD.json"
    assert os.path.basename(stm_case._live_trend_file("ANTXUSD")) == "live_ANTxUSD.json"
    assert CacheLongTrendManager.disk_filename_for_symbol() == "cache_long_trend.json"
    assert CacheTradeManager.disk_filename_for_symbol() == "cache_trade_binance.jsonl"
    assert CacheOrderFilledManager.disk_filename_for_symbol() == "cache_order_filled_binance.json"
    assert CacheAssetValueManager.disk_filename_for_symbol() == "cache_asset_value.jsonl"
    assert CachePriceManagerBase.extract_jsonl_series_point({"s": "BTCUSDC", "i": [1700000000000, 95000.5]}, {"BTCUSDC"}) == [
        1700000000000,
        95000.5,
    ]
    assert CachePriceManagerBase.extract_jsonl_series_point({"s": "ETHUSDC", "i": [1700000000000, 3000.0]}, {"BTCUSDC"}) is None
    assert isinstance(TelemetryCollectorFactory.get_collector(SymbolMicrostructureSnapshotCollector), SymbolMicrostructureSnapshotCollector)
    assert isinstance(TelemetryCollectorFactory.get_fleet_enricher(), Fleet24hAndMicrostructureEnricher)
    assert isinstance(TelemetryCollectorFactory.get_yahoo_chart_collector(), EquityYahoo5dChartCollector)
    assert isinstance(TelemetryCollectorFactory.get_collector(PretradeTelemetryOrchestrator), PretradeTelemetryOrchestrator)

    custom_tel = collect_pretrade_telemetry("BTCUSDC", cachedb_dir=temp_cache_dir, stages=(_CustomAuditStage(),))
    assert custom_tel == {"Custom Polymorphic Pillar": "BTCUSDC:Crypto24x7SessionPolicy"}


def test_runtime_services_dependency_injection_and_zero_pytest_branches():

    slept = []
    botcore.configure_runtime_services(
        clock_fn=lambda: 1_750_000_000.0,
        sleep_fn=lambda s: slept.append(s),
        stale_cache_retry_delay_sec=0.125,
        enforce_rth_gate=True,
        allow_live_network_backfill=True,
        allow_unmocked_llm_queries=True,
        allow_shared_disk_cache=True,
    )
    assert botcore.resolve_now_ts() == 1_750_000_000.0
    assert botcore.resolve_now_ms() == 1_750_000_000_000
    assert botcore.get_stale_cache_retry_delay_sec() == 0.125
    assert botcore.is_rth_gate_enabled() is True
    assert botcore.is_live_network_backfill_enabled() is True
    assert botcore.is_unmocked_llm_query_allowed() is True
    assert botcore.is_shared_disk_cache_enabled() is True

    res = subprocess.run(
        [
            "git",
            "grep",
            "-nE",
            r"PYTEST_CURRENT_TEST|\"pytest\" in sys\.modules|\"unittest\" in sys\.modules|\"unittest\" not in sys\.modules|\"PYTEST\"|\"UNITTE\"",
            "--",
            "*.py",
            ":!tests",
            ":!offline",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.stdout.strip() == "", f"Unexpected test-detection branches in app modules:\n{res.stdout}"


def test_pretrade_telemetry_read_write_separation_and_explicit_snapshot_contract(temp_cache_dir, monkeypatch):

    _HIGH_STAKE_DECISION_CACHE.clear()
    clear_post_stop_reentry_cache()

    now_ts = 1_750_000_000.0
    ob_payload = {
        "symbol": "NVDA_US_EQ",
        "mid_price": 135.50,
        "best_bid": 135.48,
        "best_ask": 135.52,
        "bid_depth_usd": 45000.0,
        "ask_depth_usd": 40000.0,
        "imbalance_ratio": 0.56,
        "largest_bid_wall_usd": 12000.0,
        "largest_bid_wall_price": 135.00,
        "largest_ask_wall_usd": 10000.0,
        "largest_ask_wall_price": 136.00,
        "spread_bps": 2.95,
        "ts": now_ts - 25.0,
    }
    with open(os.path.join(temp_cache_dir, "orderbook_depth_NVDA_US_EQ.json"), "w", encoding="utf-8") as f:
        json.dump(ob_payload, f)
    with open(os.path.join(temp_cache_dir, "venue_balances_state.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "pos:t212:NVDA_US_EQ": {
                    "symbol": "NVDA_US_EQ",
                    "free": 5.0,
                    "price": 135.50,
                    "value_usd": 677.50,
                    "ts": now_ts - 600.0,
                }
            },
            f,
        )

    # Enable live network backfill flag to prove read-only consumer path still never triggers network/writes
    monkeypatch.setattr(ptc_mod, "is_live_network_backfill_enabled", lambda: True)
    monkeypatch.setattr(mc_mod, "is_live_network_backfill_enabled", lambda: True)
    monkeypatch.setattr(ptc_mod, "get_cachedb_dir", lambda: temp_cache_dir)

    network_calls: list[str] = []
    monkeypatch.setattr(
        ptc_mod,
        "ensure_fresh_symbol_microstructure",
        lambda *a, **kw: network_calls.append("microstructure"),
    )
    monkeypatch.setattr(
        ptc_mod,
        "refresh_stale_t212_cached_positions",
        lambda *a, **kw: network_calls.append("t212_refresh") or True,
    )
    monkeypatch.setattr(
        mc_mod.EquityYahoo5dChartCollector,
        "collect",
        lambda self, *a, **kw: network_calls.append("yahoo_chart") or ([], [], [], False, False, 0.0, 0),
    )

    orchestrator = PretradeTelemetryOrchestrator()
    assert orchestrator.start_sync is False

    # 1. Read-only snapshot extraction has explicit identity, source, and age and triggers zero network calls
    snap = read_pretrade_telemetry_snapshot("NVDA_US_EQ", cachedb_dir=temp_cache_dir, now_ts=now_ts)
    assert isinstance(snap, PretradeTelemetrySnapshot)
    assert snap.symbol == "NVDA_US_EQ"
    assert snap.canonical_symbol == "NVDAUSEQ"
    assert snap.asset_scope == "EQUITY"
    assert snap.source == "cachedb"
    assert snap.pillar_sources.get("orderbook") in ("cachedb", "memory_cache")
    assert snap.ts == pytest.approx(now_ts - 25.0)
    assert snap.age_sec == pytest.approx(25.0)
    assert snap.is_fresh is True
    assert snap.is_available is True
    assert "Orderbook Depth Imbalance" in snap
    assert network_calls == []

    # 2. HighStakeGuard and PostStopReentryGuard accept explicit snapshot or read-only snapshot without network I/O
    prompts_seen: list[str] = []
    monkeypatch.setattr(
        "intelligence.sentiment.guards.high_stake_guard.query_topic_json",
        lambda client, topic, prompt, **kw: prompts_seen.append(prompt)
        or {"decision": "APPROVED", "suggested_scale": 1.0, "reason": "ok"},
    )
    hs_guard = HighStakeGuard(llm_client=object(), min_notional_eur=500.0, cache_ttl_sec=0.0)
    dec_hs = hs_guard.check("NVDA_US_EQ", "BUY", price=135.50, qty=10.0, snapshot=snap, now=now_ts)
    assert dec_hs.allowed is True
    assert dec_hs.metadata["telemetry_symbol"] == "NVDAUSEQ"
    assert dec_hs.metadata["telemetry_source"] == "cachedb"
    assert snap.source_freshness["orderbook"]["age_sec"] == pytest.approx(25.0)
    assert snap.source_freshness["orderbook"]["interval_sec"] == pytest.approx(15.0)
    assert snap.source_freshness["orderbook"]["fresh"] is True
    assert "microstructure" not in snap.source_freshness
    assert snap.source_freshness["price_series_24h"]["age_sec"] == pytest.approx(600.0)
    assert snap.source_freshness["price_series_24h"]["interval_sec"] == pytest.approx(60.0)
    assert snap.source_freshness["price_series_24h"]["fresh"] is False
    assert dec_hs.metadata["telemetry_age_sec"] == pytest.approx(25.0)
    assert dec_hs.metadata["telemetry_fresh"] is True
    assert dec_hs.metadata["telemetry_source_freshness"] == snap.source_freshness
    assert any("Telemetry Snapshot: symbol=NVDAUSEQ" in p and "newest_age=25.0s, gate_fresh=True" in p for p in prompts_seen)
    assert any(
        "Telemetry Source Ages (age/interval): orderbook=25.0s/15s (1.7x, fresh), price_series_24h=600.0s/60s (10.0x, stale)" in p
        for p in prompts_seen
    )
    assert network_calls == []

    # 3. Unavailable/stale telemetry preserves fallback_action and shadow/enforce policies without blocking on LLM
    prompts_seen.clear()
    unavail_snap = PretradeTelemetrySnapshot.unavailable("BTCUSDC", reason="telemetry_stale", now_ts=now_ts)
    for fb_action, mode_val, exp_allowed, exp_brake, exp_scale in (
        ("veto", "enforce", False, BrakeAction.HARD_VETO, 0.0),
        ("downscale", "enforce", True, BrakeAction.DOWNSCALE_QTY, 0.5),
        ("allow", "enforce", True, BrakeAction.NONE, 1.0),
        ("veto", "shadow", True, BrakeAction.NONE, 1.0),
    ):
        g_hs = HighStakeGuard(
            llm_client=object(),
            min_notional_eur=500.0,
            fallback_action=fb_action,
            mode=mode_val,
            cache_ttl_sec=0.0,
        )
        d_hs = g_hs.check("BTCUSDC", "BUY", price=60000.0, qty=0.02, snapshot=unavail_snap, now=now_ts)
        assert d_hs.allowed is exp_allowed
        assert d_hs.brake_action == exp_brake
        assert d_hs.suggested_scale == pytest.approx(exp_scale)
        assert d_hs.metadata["telemetry_available"] is False
        assert d_hs.metadata["telemetry_unavailable_reason"] == "telemetry_stale"
        if mode_val == "shadow":
            assert d_hs.shadow_decision is not None
            assert d_hs.shadow_decision.allowed is False
            assert d_hs.shadow_decision.brake_action == BrakeAction.HARD_VETO

        g_ps = PostStopReentryGuard(
            llm_client=object(),
            fallback_action=fb_action,
            mode=mode_val,
            notify_enabled=False,
            cache_ttl_sec=0.0,
        )
        d_ps = g_ps.check(
            "BTCUSDC",
            current_price=60500.0,
            last_sell_price=60000.0,
            trough=59000.0,
            bounce_pct=0.025,
            snapshot=unavail_snap,
            now=now_ts,
        )
        assert d_ps.allowed is exp_allowed
        assert d_ps.brake_action == exp_brake
    assert prompts_seen == []

    # 4. fetch_guard_snapshot defaults to allow_network=False for all Pillar 2 guards
    seen_fetch_kwargs: list[dict] = []
    fetch_guard_snapshot(
        SimpleNamespace(fetch=lambda symbol, **kwargs: seen_fetch_kwargs.append(kwargs) or {"symbol": symbol}),
        "BTCUSDC",
        now=now_ts,
    )
    assert seen_fetch_kwargs == [{"allow_network": False, "now": now_ts}]

    # 5. Producer refresh_pretrade_telemetry_caches / GlobalTelemetryCollector.update_pretrade_caches performs refresh
    #    for microstructure and T212 positions while leaving equity 24h/5d OHLCV series ownership to cacheManager.
    status = refresh_pretrade_telemetry_caches("NVDA_US_EQ", cachedb_dir=temp_cache_dir, now_ts=now_ts)
    assert status["microstructure_refreshed"] is True
    assert status["t212_positions_refreshed"] is True
    assert status["equity_chart_refreshed"] is False
    assert "microstructure" in network_calls
    assert "t212_refresh" in network_calls
    assert "yahoo_chart" not in network_calls


def test_portfolio_tca_and_macro_3tier_polymorphic_hierarchy_and_cache_contracts(temp_cache_dir: str):
    """Verify 3-tier polymorphic collectors/evaluators across portfolio, TCA/risk, and macro telemetry and cache contract reuse."""

    # 1. Level-2 abstract base classes enforce non-instantiation and inherit Level-1 contracts
    for l2_col_cls in (PortfolioCacheCollectorBase, MacroTelemetryCollectorBase):
        assert issubclass(l2_col_cls, TelemetryCacheCollectorInterface)
        with pytest.raises(TypeError):
            l2_col_cls()

    for l2_eval_cls in (PortfolioEvaluatorBase, TcaRiskEvaluatorBase, MacroTelemetryEvaluatorBase):
        assert issubclass(l2_eval_cls, TelemetryEvaluatorInterface)
        with pytest.raises(TypeError):
            l2_eval_cls()

    # 2. All Level-3 portfolio & macro collectors are registered in TelemetryCollectorFactory
    expected_collectors = (
        ("portfolio_trailing_maps", VenueTrailingMapsCollector, PortfolioCacheCollectorBase),
        ("portfolio_venue_cycles", VenueCyclesCollector, PortfolioCacheCollectorBase),
        ("portfolio_kraken_xstocks", KrakenXstocksCollector, PortfolioCacheCollectorBase),
        ("portfolio_tradable_positions", TradablePositionsAndOrdersCollector, PortfolioCacheCollectorBase),
        ("portfolio_symbol_recent_fills", SymbolBestRecentFillsCollector, PortfolioCacheCollectorBase),
        ("portfolio_recent_orders", RecentOrdersAndPositionEnricherCollector, PortfolioCacheCollectorBase),
        ("portfolio_bot_runtime_states", BotRuntimeStatesCollector, PortfolioCacheCollectorBase),
        ("macro_benchmarks_snapshot", MacroBenchmarksSnapshotCollector, MacroTelemetryCollectorBase),
        ("macro_and_news_sensors", MacroAndNewsSensorsCollector, MacroTelemetryCollectorBase),
        ("macro_initial_prices_trends", InitialPricesAndTrendsCollector, MacroTelemetryCollectorBase),
        ("macro_portfolio_venue_cycles", PortfolioAndVenueCyclesCollector, MacroTelemetryCollectorBase),
        ("macro_market_portfolio_snapshot", MarketAndPortfolioSnapshotOrchestrator, MacroTelemetryCollectorBase),
    )
    for col_id, col_cls, base_cls in expected_collectors:
        assert issubclass(col_cls, base_cls)
        inst = TelemetryCollectorFactory.create(col_id)
        assert isinstance(inst, col_cls)
        assert TelemetryCollectorFactory.get_collector(col_cls) is inst

    # 3. Cache hierarchy filename & schema contracts are reused
    assert (CacheOrderFilledManager.DEFAULT_FILENAME, "binance") in _resolve_order_cache_files()
    assert _resolve_order_cache_files() == CacheAccountManagerBase.venue_order_and_trade_cache_contracts()

    assert venue_for_symbol("BTCUSDC") == "binance"
    assert venue_for_symbol("TAOUSD") == "kraken"
    assert venue_for_symbol("HYPEUSDC") == "hyperliquid"
    assert venue_for_symbol("NVDA_US_EQ") == "t212"
    assert CacheTradeManager.venue_for_symbol("TAOUSD") == "kraken"
    assert CacheTradeManager.venue_for_symbol("HYPEUSDC") == "hyperliquid"

    for expected_venue, expected_fname, expected_fmt in (
        ("binance", "cache_trade_binance.jsonl", "jsonl"),
        ("kraken", "cache_trade_kraken.json", "json"),
        ("hyperliquid", "cache_trade_hyperliquid.json", "json"),
        ("t212", "cache_trade_t212.json", "json"),
    ):
        assert issubclass(CacheTradeManager, CacheAccountManagerBase)
        assert CacheTradeManager.disk_filename(expected_venue) == expected_fname
        trd_inst = CacheTradeManager(
            venue=expected_venue,
            filename=os.path.join(temp_cache_dir, expected_fname),
            read_only=True,
        )
        assert trd_inst.venue == expected_venue
        assert trd_inst.stream_format == expected_fmt
        assert trd_inst.append_persist is (expected_fmt == "jsonl")

    kraken_trd_path = os.path.join(temp_cache_dir, CacheTradeManager.disk_filename("kraken"))

    save_json_state(
        kraken_trd_path,
        {
            "items": {
                "TAOUSD": [
                    {"id": "tx-1", "orderId": "k-1", "symbol": "TAOUSD", "isBuyer": False, "price": 412.5, "qty": 1.2, "time": 1700000100000},
                    {"id": "tx-2", "orderId": "k-2", "symbol": "TAOUSD", "isBuyer": True, "price": 405.0, "qty": 1.2, "time": 1700000200000},
                ]
            },
            "fetchtime": {"TAOUSD": 1700000200},
        },
        indent=2,
    )
    sanitized = CacheTradeManager.load_sanitized_trade_snapshot(kraken_trd_path, venue="kraken")
    assert len(sanitized["items"].get("TAOUSD", [])) == 2
    assert sanitized["fetchtime"].get("TAOUSD") == 1700000200
    k_mgr = CacheTradeManager(filename=kraken_trd_path, venue="kraken", stream_format="json", read_only=True)
    assert k_mgr.get_last_opposite_fill_price("TAOUSD", "BUY") == pytest.approx(412.5)
    assert k_mgr.get_last_opposite_fill_price("TAOUSD", "SELL") == pytest.approx(405.0)

    for col_id, col_cls in (
        ("sentiment_fear_greed", FearGreedCollector),
        ("sentiment_market_breadth", MarketBreadthCollector),
    ):
        assert issubclass(col_cls, TelemetryCacheCollectorInterface)
        assert isinstance(TelemetryCollectorFactory.create(col_id), col_cls)

    for og_id, og_cls in (
        ("math_profit_reference", MathProfitReferenceGuardEvaluator),
        ("intelligence_guards", IntelligenceMacroSentimentGuardEvaluator),
        ("profit_guard", CompositeProfitGuardEvaluator),
    ):
        assert issubclass(og_cls, OrderGuardEvaluatorBase)
        assert issubclass(og_cls, OrderGuardEvaluatorInterface)
        og_inst = OrderGuardEvaluatorFactory.create(og_id)
        assert isinstance(og_inst, og_cls)
        assert OrderGuardEvaluatorFactory.get_evaluator(og_cls) is og_inst
    assert CacheCurrentPriceManager.DEFAULT_FILENAME == "cache_current_price.json"
    assert CacheShortTrendManager.DEFAULT_FILENAME == "cache_short_trend.json"
    assert CacheShortTrendManager.KALMAN_TREND_FILENAME == "cache_kalman_trend.json"
    assert CacheShortTrendManager.LIVE_TREND_SUBDIR == "24trend"
    assert CacheLongTrendManager.DEFAULT_FILENAME == "cache_long_trend.json"
    assert CacheLongTrendManager.SOURCE_ANALYSIS_FILENAME == "priceanalysis.json"
    assert CacheLongTrendManager.T_TREND_FILENAME == "cache_T_trend.json"
    assert Cache24PriceManager.disk_filename_for_symbol("BTCUSDC") == "cache_24_price_BTCUSDC.jsonl"
    assert Cache365PriceManager.disk_filename_for_symbol("BTCUSDC") == "cache_365_price_BTCUSDC.jsonl"
    assert CacheSparsePriceManager.disk_filename_for_symbol("BTCUSDC") == "cache_sparse_price_BTCUSDC.jsonl"

    av_rec = {
        "t": 1700000000,
        "i": {
            "total_value_usdc": 12500.5,
            "venues_usd": {"binance": 12500.5, "kraken": 3500.0},
            "portfolio_total_usd": 16000.5,
        },
    }
    av_summary = CacheAssetValueManager.extract_asset_value_summary(av_rec, now_ts=1700000300.0)
    assert av_summary == {
        "total_value_usdc": 12500.5,
        "venues_value_usd": {"binance": 12500.5, "kraken": 3500.0},
        "portfolio_total_usd": 16000.5,
        "total_value_usdc_age_min": 5.0,
    }

    # 4. Level-3 evaluators inherit from Level-2 bases, register in TelemetryEvaluatorFactory, and evaluate statelessly

    for eval_id, eval_cls, l2_base in (
        ("price_volume_profile", VolumeProfileEvaluator, PriceSeriesEvaluatorBase),
        ("price_horizon_24h", Horizon24hPriceEvaluator, PriceSeriesEvaluatorBase),
        ("price_structural_7d_wave", Structural7dWaveEvaluator, PriceSeriesEvaluatorBase),
        ("price_short_trend_kalman", ShortTrendAndKalmanEvaluator, PriceSeriesEvaluatorBase),
        ("micro_orderbook_cvd_flow", OrderbookCvdFlowEvaluator, MicrostructureEvaluatorBase),
        ("micro_liquidation_clusters", LiquidationClusterEvaluator, MicrostructureEvaluatorBase),
        ("micro_cross_venue_sibling_arb", CrossVenueSiblingArbEvaluator, MicrostructureEvaluatorBase),
        ("micro_cycle_delta", MicrostructureCycleDeltaEvaluator, MicrostructureEvaluatorBase),
        ("micro_cross_venue_trends", CrossVenueTrendsEnricherEvaluator, MicrostructureEvaluatorBase),
        ("micro_sibling_symbol_sync", SiblingSymbolTelemetrySyncEvaluator, MicrostructureEvaluatorBase),
        ("portfolio_venue_cycle_state", VenueCycleStateEvaluator, PortfolioEvaluatorBase),
        ("portfolio_symbol_recent_fills", SymbolRecentFillsEvaluator, PortfolioEvaluatorBase),
        ("portfolio_venue_cycle_reconciliation", VenueCycleReconciliationEvaluator, PortfolioEvaluatorBase),
        ("portfolio_position_cost_basis", PositionCostBasisEnrichmentEvaluator, PortfolioEvaluatorBase),
        ("tca_venue_fee_and_limits", VenueFeeAndLimitsEvaluator, TcaRiskEvaluatorBase),
        ("tca_open_limit_orders", OpenLimitOrdersTcaEvaluator, TcaRiskEvaluatorBase),
        ("tca_enterprise_portfolio_risk", EnterprisePortfolioRiskEvaluator, TcaRiskEvaluatorBase),
        ("tca_cross_market_context", CrossMarketContextEvaluator, TcaRiskEvaluatorBase),
        ("macro_futures_premarket_lead", FuturesPremarketLeadEvaluator, MacroTelemetryEvaluatorBase),
        ("macro_equity_regime", EquityMacroRegimeEvaluator, MacroTelemetryEvaluatorBase),
        ("macro_cross_asset_regime", CrossAssetRegimeEvaluator, MacroTelemetryEvaluatorBase),
        ("macro_deribit_options_surface", DeribitOptionsSurfaceEvaluator, MacroTelemetryEvaluatorBase),
        ("macro_institutional_posture_divergence", InstitutionalPostureDivergenceEvaluator, MacroTelemetryEvaluatorBase),
        ("macro_asset_scope_filter", AssetScopeFilterEvaluator, MacroTelemetryEvaluatorBase),
        ("macro_live_venue_equity_reconciliation", LiveVenueEquityReconciliationEvaluator, MacroTelemetryEvaluatorBase),
    ):
        assert issubclass(eval_cls, l2_base)
        ev = TelemetryEvaluatorFactory.create(eval_id)
        assert isinstance(ev, eval_cls)
        assert isinstance(ev, TelemetryEvaluatorInterface)
        assert TelemetryEvaluatorFactory.get_evaluator(eval_cls) is ev


def test_external_collectors_and_survival_producer_consumer_decoupling(
    temp_cache_dir: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Step 2 Producer-Consumer decoupling across external symbol collectors, survival estimation, and cycle deltas."""

    monkeypatch.setenv("MPTRADE_ENABLE_LIVE_BACKFILL", "1")
    monkeypatch.setattr(eog, "_whale_collector", None)
    monkeypatch.setattr(eog, "_orderbook_collector", None)
    monkeypatch.setattr(eog, "_derivatives_collector", None)

    # 1. External order guard initializes collectors as read-only consumers (start_sync=False)
    wh_reader, ob_reader, dt_reader = eog.get_whale_collector(), eog.get_orderbook_collector(), eog.get_derivatives_collector()
    for col in (wh_reader, ob_reader, dt_reader):
        assert col.start_sync is False

    # 2. GlobalTelemetryCollector (ExternalTelemetryMixin) initializes collectors as producers (start_sync=True)
    daemon = GlobalTelemetryCollector(symbols=["BTCUSDC"], cache_dir=temp_cache_dir)
    for col in (daemon.orderbook_collector, daemon.derivatives_collector, daemon.whale_collector):
        assert col.start_sync is True

    # 3. Read-only consumer collectors never trigger HTTP fetches or sibling disk writes on cache miss
    http_calls: list[str] = []
    monkeypatch.setattr(
        OrderbookDepthCollector,
        "_fetch_json_dict",
        classmethod(lambda cls, url, *a, **kw: http_calls.append(url) or {}),
    )
    ob_consumer = OrderbookDepthCollector(cache_dir=temp_cache_dir, start_sync=False)
    assert ob_consumer.fetch("UNLISTEDUSDC", now=1700000100.0) is None
    assert ob_consumer.read_snapshot("UNLISTEDUSDC", now=1700000100.0) is None
    assert http_calls == []

    # 4. estimate_remaining_trend_hours and enrich_cross_venue_trends do not trigger live kline fetches by default
    kline_calls: list[str] = []
    monkeypatch.setattr(
        surv_mod,
        "fetch_klines",
        surv_mod._ORIG_FETCH_KLINES,
    )
    monkeypatch.setattr(
        surv_mod,
        "get_cached_t_entry",
        lambda sym: None,
    )
    rem_h = surv_mod.estimate_remaining_trend_hours(48.0, symbol="UNLISTEDUSDC")
    assert rem_h == pytest.approx(24.0)

    pt_map = {"UNLISTEDUSDC": {"price": 10.0, "long_trend_hours": 24.0}}
    enrich_cross_venue_trends(pt_map, {}, {}, {}, {}, {}, {})
    assert "weibull_median_d" not in pt_map["UNLISTEDUSDC"]
    assert kline_calls == []

    # 5. update_microstructure_cycle_deltas with persist=False computes cycle_delta in-memory without writing disk
    mhist_path = str(resolve_cachedb_filepath(os.path.join(temp_cache_dir, "microstructure_cycle_history.json")))
    if os.path.exists(mhist_path):
        os.remove(mhist_path)
    micro_map = {"BTCUSDC": {"ob_imbalance": 0.62, "cvd_15m_usd": 120000.0}}
    update_microstructure_cycle_deltas(temp_cache_dir, micro_map, now_ts=1700000100.0, persist=False)
    assert not os.path.exists(mhist_path)
    update_microstructure_cycle_deltas(temp_cache_dir, micro_map, now_ts=1700000100.0, persist=True)
    assert os.path.exists(str(resolve_cachedb_filepath(os.path.join(temp_cache_dir, "microstructure_cycle_history.json"))))


def test_read_market_and_portfolio_snapshot_read_only_consumer(
    temp_cache_dir: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Step 3: MarketAndPortfolioSnapshotOrchestrator.read_snapshot performs 0 live venue/network calls and 0 disk writes while stamping snapshot identity and age."""

    monkeypatch.setenv("MPTRADE_ENABLE_LIVE_BACKFILL", "1")
    now_ts = 1700000500.0

    # Seed cachedb files including venue_balances_state.json and stale market_breadth
    save_json_state(
        os.path.join(temp_cache_dir, "cache_current_price.json"),
        {"ts": now_ts - 15.0, "items": {"BTCUSDC": {"price": 65000.0, "ts": now_ts - 15.0}}},
        indent=2,
    )
    save_json_state(
        os.path.join(temp_cache_dir, "cache_short_trend.json"),
        {"ts": now_ts - 15.0, "items": {"BTCUSDC": {"trend": 1, "growth_coefficient": 0.012}}},
        indent=2,
    )
    save_json_state(
        os.path.join(temp_cache_dir, "market_breadth_collect.json"),
        {
            "advance_ratio": 0.55,
            "median_change_pct": 1.2,
            "mean_change_pct": 1.4,
            "dispersion_std": 2.1,
            "regime": "BULLISH_BROAD",
            "total_symbols": 10,
            "total_count": 10,
            "advancing": 6,
            "declining": 4,
            "ts": now_ts - 7200.0,  # Stale (>30m), would normally trigger live MarketBreadthCollector refresh
        },
        indent=2,
    )
    bals_path = os.path.join(temp_cache_dir, "venue_balances_state.json")
    save_json_state(
        bals_path,
        {
            "binance:BTC": 0.25,
            "binance:USDC": 1500.0,
            "cash:binance:USDC": {"venue": "binance", "asset": "USDC", "free": 1500.0},
        },
        indent=2,
    )
    save_json_state(
        os.path.join(temp_cache_dir, "cache_order_open_binance.json"),
        {
            "items": {
                "BTCUSDC": [
                    {"orderId": "ord-1", "symbol": "BTCUSDC", "side": "SELL", "price": 68000.0, "origQty": 0.1, "executedQty": 0.0, "status": "NEW"}
                ]
            },
            "fetchtime": {"BTCUSDC": int(time.time() * 1000)},
            "verified_ts": time.time(),
        },
        indent=1,
    )

    # Create dummy instruments whose live provider methods fail if invoked
    def _fail_live(msg: str):
        raise AssertionError(msg)

    failing_provider = SimpleNamespace(
        free_balance=lambda asset: _fail_live(f"live free_balance({asset}) must not be called in read_snapshot mode"),
        get_current_price=lambda symbol: _fail_live(f"live get_current_price({symbol}) must not be called in read_snapshot mode"),
        usd_cash_breakdown=lambda: _fail_live("live usd_cash_breakdown() must not be called in read_snapshot mode"),
        get_orders=lambda *args, **kwargs: _fail_live("live get_orders() must not be called in read_snapshot mode"),
    )
    dummy_inst = SimpleNamespace(
        symbol="BTCUSDC",
        provider_name="binance",
        base="BTC",
        quote="USDC",
        params={"trailing.pct": 2.5},
        _provider=failing_provider,
        open_orders=lambda: _fail_live("live open_orders() must not be called in read_snapshot mode"),
    )
    dummy_hl_inst = SimpleNamespace(
        symbol="SOLUSDC",
        provider_name="hyperliquid",
        base="SOL",
        quote="USDC",
        params={},
        _provider=failing_provider,
        open_orders=lambda: _fail_live("live open_orders() must not be called in read_snapshot mode"),
    )
    dummy_gateway = SimpleNamespace(
        max_notional_usd=2000.0,
        load_all_intents=lambda: [],
        load_tradable_instruments=lambda **_kwargs: {"binance:BTCUSDC": dummy_inst, "hyperliquid:SOLUSDC": dummy_hl_inst},
    )

    # Ensure instruments.conf exists in workspace so load_tradable_instruments is exercised
    with open(os.path.join(temp_cache_dir, "instruments.conf"), "w", encoding="utf-8") as fh:
        fh.write("BTCUSDC\n")

    mhist_path = str(resolve_cachedb_filepath(os.path.join(temp_cache_dir, "microstructure_cycle_history.json")))
    if os.path.exists(mhist_path):
        os.remove(mhist_path)
    bals_mtime_before = os.path.getmtime(bals_path)

    snap = TelemetrySensorSnapshot()
    out = MarketAndPortfolioSnapshotOrchestrator(start_sync=False).read_snapshot(
        temp_cache_dir,
        "*",
        snapshot=snap,
        workspace_dir=temp_cache_dir,
        logs_dirs=[],
        intent_gateway=dummy_gateway,
        scope="crypto",
        now_ts=now_ts,
    )

    assert out is snap
    assert snap.source == "cachedb_read_only"
    assert snap.asset_scope == "crypto"
    assert snap.snapshot_id.startswith("market_portfolio:crypto:")
    assert snap.ts == pytest.approx(now_ts - 15.0)
    assert snap.evaluated_at_ts == pytest.approx(now_ts)
    assert snap.age_sec == pytest.approx(15.0)

    # Verify positions and open orders were reconstructed from cached venue_balances_state.json without live calls
    positions = snap.portfolio_summary.get("tradable_positions") or []
    btc_pos = next((p for p in positions if p.get("symbol") == "BTCUSDC"), None)
    assert btc_pos is not None
    assert btc_pos["free_base"] == pytest.approx(0.25)
    assert btc_pos["free_quote"] == pytest.approx(1500.0)
    open_orders = snap.portfolio_summary.get("open_orders") or []
    assert len(open_orders) == 1
    assert open_orders[0]["order_id"] == "ord-1"

    # Verify 0 disk mutations occurred during read-only snapshot population
    assert not os.path.exists(mhist_path)
    assert os.path.getmtime(bals_path) == pytest.approx(bals_mtime_before)

    # Verify FearGreedCollector, MarketBreadthCollector, and NewsFeedCollector start_sync=False / read_snapshot()

    fg_ro = FearGreedCollector(start_sync=False)
    mb_ro = MarketBreadthCollector(start_sync=False)
    nf_ro = NewsFeedCollector(history_file=os.path.join(temp_cache_dir, "news_feed_collect.json"), start_sync=False)
    assert fg_ro.start_sync is False
    assert mb_ro.start_sync is False
    assert nf_ro.start_sync is False
    assert fg_ro.read_snapshot(now_ts=now_ts) is None
    assert mb_ro.read_snapshot(now_ts=now_ts) is None
    nf_snap = nf_ro.read_snapshot(now_ts=now_ts)
    assert nf_snap is not None and nf_snap.total_fetched == 0


def test_telemetry_collector_factory_and_topic_agents_start_sync_contract(temp_cache_dir):

    # 1. TelemetryCollectorFactory start_sync consumer vs producer separation
    mb_consumer = TelemetryCollectorFactory.create("macro_benchmarks_snapshot", start_sync=False)
    mb_producer = TelemetryCollectorFactory.create("macro_benchmarks_snapshot", start_sync=True)
    assert mb_consumer is not mb_producer
    assert mb_consumer.start_sync is False
    assert mb_producer.start_sync is True

    # MacroBenchmarksSnapshotCollector.read_snapshot reads from disk with 0 network calls
    save_json_state(
        os.path.join(temp_cache_dir, "macro_benchmarks_collect.json"),
        {"ts": 1_750_000_000.0, "equity_regime": "RISK_ON", "items": {"SPY": {"price": 550.0}}},
    )
    cached_mb = mb_consumer.read_snapshot(temp_cache_dir)
    assert isinstance(cached_mb, dict)
    assert cached_mb["equity_regime"] == "RISK_ON"

    # EquityYahoo5dChartCollector.read_snapshot returns empty tuple with 0 network calls
    yc_consumer = TelemetryCollectorFactory.get_yahoo_chart_collector(start_sync=False)
    assert yc_consumer.start_sync is False
    assert yc_consumer.read_snapshot(temp_cache_dir, "NVDA_US_EQ") == ([], [], [], False, False, 0.0, 0)

    # 2. CachedTopicAssessmentAgent (GeopoliticalThreatAnalyzer & SentimentAdvisor) consumer vs producer
    geo_path = os.path.join(temp_cache_dir, "geopolitical_eval.json")
    adv_path = os.path.join(temp_cache_dir, "sentiment_eval.json")
    save_json_state(
        geo_path,
        {
            "threat_level": "ELEVATED",
            "risk_score": 0.65,
            "summary": "Cached geopolitical warning.",
            "recommended_brake": "DOWNSCALE_50",
            "headlines_analyzed": 3,
            "ts": 1_750_000_000.0,
        },
    )
    save_json_state(
        adv_path,
        {
            "market_bias": "CAUTION",
            "risk_level": "HIGH",
            "confidence": 0.8,
            "summary": "Cached advisor caution.",
            "key_risks": ["liquidity"],
            "recommended_action": "REDUCE",
            "ts": 1_750_000_000.0,
        },
    )

    geo_consumer = GeopoliticalThreatAnalyzer(state_file=geo_path, start_sync=False)
    adv_consumer = SentimentAdvisor(cache_file=adv_path, start_sync=False)
    assert geo_consumer.start_sync is False
    assert adv_consumer.start_sync is False
    assert geo_consumer.assess(None, force_refresh=True).threat_level == "ELEVATED"
    assert adv_consumer.review(force_refresh=True).market_bias == "CAUTION"

    daemon = MacroAnalyzer(cache_dir=temp_cache_dir)
    assert daemon.geopolitical_analyzer.start_sync is True
    assert daemon.sentiment_advisor.start_sync is True

    # 3. Border cases: PretradeTelemetrySnapshot age recomputation on later guard check + corrupted explicit telemetry

    snap_t0 = PretradeTelemetrySnapshot.from_raw(
        {"Orderbook Depth Imbalance": "0.58 (58% bids vs 42% asks)"},
        symbol="BTCUSDC",
        now_ts=1_750_000_000.0,
        ts=1_750_000_000.0,
    )
    assert snap_t0.age_sec == 0.0
    snap_t1 = PretradeTelemetrySnapshot.from_raw(snap_t0, symbol="BTCUSDC", now_ts=1_750_000_125.0)
    assert snap_t1.age_sec == 125.0

    guard = HighStakeGuard(
        llm_client=MagicMock(),
        min_notional_eur=500.0,
        fallback_action="veto",
        mode="enforce",
        cache_ttl_sec=0.0,
    )
    dec_corrupt = guard.check("BTCUSDC", "BUY", 65000.0, 0.02, notional_eur=1300.0, telemetry="corrupted", now=1_750_000_125.0)
    assert dec_corrupt.allowed is False
    assert dec_corrupt.metadata["telemetry_available"] is False

    # MarketAndPortfolioSnapshotOrchestrator.read_snapshot with snapshot=None and tick-only cache_current_price.json
    save_json_state(
        os.path.join(temp_cache_dir, "cache_current_price.json"),
        {"items": {"BTCUSDC": [[1_750_000_050_000, 65100.0]]}},
    )
    orch = TelemetryCollectorFactory.create("macro_market_portfolio_snapshot", start_sync=False)
    auto_snap = orch.read_snapshot(temp_cache_dir, now_ts=1_750_000_100.0)
    assert auto_snap.source == "cachedb_read_only"
    assert auto_snap.ts == 1_750_000_050.0
    assert auto_snap.age_sec == 50.0

    # 4. Cross-venue CacheTradeManager.get_last_opposite_fill_price & equity order_guard._read_cached_price_history

    krk_tm = CacheTradeManager(
        venue="kraken",
        filename=os.path.join(temp_cache_dir, "cache_trade_kraken.json"),
        read_only=True,
    )
    krk_tm._persist_items(
        "XBTUSD",
        [{"id": "KRK-XBT-1", "symbol": "XBTUSD", "isBuyer": True, "price": 67890.0, "time": 1_750_000_000_000}],
    )
    assert krk_tm.get_last_opposite_fill_price("BTCUSD", "SELL") == pytest.approx(67890.0)

    t212_tm = CacheTradeManager(
        venue="t212",
        filename=os.path.join(temp_cache_dir, "cache_trade_t212.json"),
        read_only=True,
    )
    t212_tm._persist_items(
        "NVDA_US_EQ",
        [{"id": "T212-NVDA-1", "symbol": "NVDA_US_EQ", "side": "BUY", "price": 138.5, "time": 1_750_000_000_000}],
    )
    assert t212_tm.get_last_opposite_fill_price("NVDA", "SELL") == pytest.approx(138.5)
    assert t212_tm.get_last_opposite_fill_price("NVDA_US_EQ", "SELL") == pytest.approx(138.5)

    p24_eq_dir = os.path.join(temp_cache_dir, "prices")
    os.makedirs(p24_eq_dir, exist_ok=True)
    save_json_state(
        os.path.join(p24_eq_dir, "cache_24_price_NVDA_US_EQ.json"),
        {"items": {"NVDA_US_EQ": [[1_749_999_000_000, 137.0], [1_750_000_000_000, 138.5]]}},
    )
    eq_hist = order_guard._read_cached_price_history("NVDA_US_EQ", window_seconds=3600.0, now=1_750_000_010.0)
    assert eq_hist is not None and len(eq_hist) == 2
    assert eq_hist[-1][1] == pytest.approx(138.5)
    assert CacheTradeManager.venue_for_symbol("XXBTZUSD") == "kraken"
    assert CacheTradeManager.venue_for_symbol("XDGUSD") == "kraken"


def test_unified_external_macro_collectors_four_pillar_guards_and_venue_runtime_paths(
    temp_cache_dir: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Areas 1, 2, and 3:
    1. External (_DiskBackedSymbolCollector subclasses) & Macro (NewsFeedCollector) collectors inherit from
       TelemetryCacheCollectorInterface and register in TelemetryCollectorFactory.
    2. All 4 pillars of guards inherit from OrderGuardEvaluatorBase and register in OrderGuardEvaluatorFactory.
    3. Parameterized runtime state path resolution in cachepaths.py for trailing_state.json and .state_<SYM>.json.
    """

    # Area 1: External & Macro Collectors under TelemetryCacheCollectorInterface & TelemetryCollectorFactory
    assert issubclass(_DiskBackedSymbolCollector, TelemetryCacheCollectorInterface)
    with pytest.raises(TypeError):
        _DiskBackedSymbolCollector(5.0, 5.0, temp_cache_dir, 60.0, 60.0)

    for col_id, col_cls in (
        ("external_orderbook_depth", OrderbookDepthCollector),
        ("external_derivatives_telemetry", DerivativesTelemetryCollector),
        ("external_whale_positioning", WhalePositioningCollector),
        ("external_bybit_liquidations", BybitLiquidationCollector),
        ("macro_news_feed", NewsFeedCollector),
    ):
        assert issubclass(col_cls, TelemetryCacheCollectorInterface)
        consumer = TelemetryCollectorFactory.create(col_id, start_sync=False)
        producer = TelemetryCollectorFactory.create(col_id, start_sync=True)
        assert isinstance(consumer, col_cls)
        assert isinstance(producer, col_cls)
        assert consumer is not producer
        assert consumer.start_sync is False
        assert producer.start_sync is True

    bybit_col = TelemetryCollectorFactory.create("external_bybit_liquidations", start_sync=False)
    bybit_col.record_event("BTCUSDT", "Sell", 75000.0, ts=1_750_000_000.0)
    liq_snap = bybit_col.read_snapshot(temp_cache_dir, "BTCUSDT", window_sec=300.0, now=1_750_000_010.0)
    assert liq_snap.symbol == "BTCUSDT" and liq_snap.short_liq_usd == pytest.approx(75000.0)

    ob_col = OrderbookDepthCollector(cache_dir=temp_cache_dir, start_sync=False)
    assert ob_col.read_snapshot("UNLISTEDUSDC", now=1_750_000_000.0) is None
    assert ob_col.read_snapshot(temp_cache_dir, "UNLISTEDUSDC", now=1_750_000_000.0) is None
    assert ob_col.collect(temp_cache_dir, "UNLISTEDUSDC", allow_network=False, now=1_750_000_000.0) is None

    nf_col = NewsFeedCollector(history_file=os.path.join(temp_cache_dir, "news_feed_collect.json"), start_sync=False)
    nf_snap = nf_col.collect(temp_cache_dir, "*", allow_network=False, now_ts=1_750_000_000.0)
    assert nf_snap is not None and nf_snap.total_fetched == 0

    # Area 2: 4 Pillars of Guards under OrderGuardEvaluatorBase & OrderGuardEvaluatorFactory
    assert issubclass(PreTradeLLMGuardBase, OrderGuardEvaluatorBase)
    with pytest.raises(TypeError):
        PreTradeLLMGuardBase()

    expected_guards = (
        ("internal_noise_floor", NoiseFloorGuard),
        ("internal_weibull_exhaustion", WeibullExhaustionGuard),
        ("internal_parabolic_surge", ParabolicSurgeGuard),
        ("internal_trend_significance", TrendSignificanceGuard),
        ("qlimit2_order_guards", QLimit2OrderGuardEvaluator),
        ("external_liquidation_cascade", LiquidationCascadeGuard),
        ("external_funding_crowding", FundingCrowdingGuard),
        ("external_orderbook_wall", OrderbookWallGuard),
        ("external_whale_divergence", WhaleDivergenceGuard),
        ("external_smart_stop_loss", SmartStopLossGuard),
        ("external_order_guards", ExternalOrderGuardsEvaluator),
        ("sentiment_extreme_greed", ExtremeGreedGuard),
        ("sentiment_panic_washout", PanicWashoutGuard),
        ("sentiment_high_stake_llm", HighStakeGuard),
        ("sentiment_post_stop_reentry_llm", PostStopReentryGuard),
        ("llm_order_guards", LLMOrderGuardsEvaluator),
        ("macro_geopolitical_shock", GeopoliticalShockGuard),
        ("composite_market_intelligence", CompositeMarketIntelligence),
    )
    for guard_id, guard_cls in expected_guards:
        assert issubclass(guard_cls, OrderGuardEvaluatorBase)
        assert issubclass(guard_cls, OrderGuardEvaluatorInterface)
        g_inst = OrderGuardEvaluatorFactory.create(guard_id)
        assert isinstance(g_inst, guard_cls)
        assert OrderGuardEvaluatorFactory.get_evaluator(guard_cls) is g_inst

    # Verify polymorphic evaluate() <-> check() delegation
    nf_guard = OrderGuardEvaluatorFactory.create("internal_noise_floor", min_strength_ratio=2.0)
    dec_eval = nf_guard.evaluate("BTCUSDC", "BUY", 0.001, 0.002)
    dec_check = nf_guard.check("BTCUSDC", "BUY", 0.001, 0.002)
    assert dec_eval.allowed is False and dec_check.allowed is False

    ts_guard = OrderGuardEvaluatorFactory.create("internal_trend_significance")
    assert ts_guard.check(None, [100.0, 101.0]).allowed is True

    comp_guard = OrderGuardEvaluatorFactory.create("composite_market_intelligence")
    assert comp_guard.check("BTCUSDC", "BUY", 70000.0, gradient=0.0005, epsilon=0.001).allowed is False

    # Area 3: Parameterized Runtime State Path Resolution in cachepaths.py
    ws_dir = os.path.join(temp_cache_dir, "ws")
    for v_name in ("kraken", "hyperliquid", "t212"):
        os.makedirs(os.path.join(ws_dir, "statedb", "bots", v_name), exist_ok=True)
    assert resolve_venue_runtime_dir("binance", cache_dir="cachedb") == "cachedb"
    assert resolve_venue_runtime_dir("binance", cache_dir=temp_cache_dir) == temp_cache_dir
    assert resolve_venue_runtime_dir("kraken", workspace_dir=ws_dir) == os.path.join(ws_dir, "statedb", "bots", "kraken")
    assert resolve_venue_runtime_dir("hyperliquid", workspace_dir=ws_dir) == os.path.join(ws_dir, "statedb", "bots", "hyperliquid")
    assert resolve_venue_runtime_dir("t212", workspace_dir=ws_dir) == os.path.join(ws_dir, "statedb", "bots", "t212")

    assert resolve_venue_trailing_state_path("binance", cache_dir="cachedb").endswith(
        os.path.join("statedb", "bots", "trailing_state_binance.json")
    )
    assert resolve_venue_trailing_state_path("binance", cache_dir=temp_cache_dir) == os.path.join(
        os.path.dirname(temp_cache_dir), "statedb", "bots", "trailing_state_binance.json"
    )
    assert resolve_venue_trailing_state_path("kraken", workspace_dir=ws_dir) == os.path.join(
        ws_dir, "statedb", "bots", "trailing_state_kraken.json"
    )
    assert resolve_venue_trailing_state_path(
        "t212", workspace_dir=ws_dir, filename="trailing_peaks.json"
    ) == os.path.join(ws_dir, "statedb", "bots", "trailing_peaks.json")


    tm_str_flag = CacheTradeManager(
        60,
        [],
        os.path.join(temp_cache_dir, "str_flag_trade.jsonl"),
        read_only="false",
        data_sync_mode="producer",
    )
    assert tm_str_flag.read_only is False
    assert tm_str_flag.data_sync_mode == "producer"

    krk_st = os.path.join(ws_dir, "statedb", "bots", "kraken", ".state_TAOUSD.json")
    hl_st = os.path.join(ws_dir, "statedb", "bots", "hyperliquid", ".state_HYPE_LONG.json")

    for st_p in (
        krk_st,
        hl_st,
        os.path.join(ws_dir, "statedb", "bots", "hyperliquid", ".state_HYPE.json"),
    ):
        with open(st_p, "w", encoding="utf-8") as fh:
            fh.write("{}")
    assert iter_venue_cycle_state_files("kraken", workspace_dir=ws_dir) == [krk_st]
    hl_files = iter_venue_cycle_state_files("hyperliquid", workspace_dir=ws_dir)
    assert hl_files[0] == hl_st

    rgnt_entry = {
        "price": 1.50,
        "low_7d": 1.16,
        "high_7d": 1.60,
        "swing_low_px": 1.27,
        "swing_high_px": 1.60,
        "major_swing_low_px": 1.16,
        "rally_from_swing_low_pct": 18.11,
        "rally_from_major_low_pct": 29.31,
        "recent_swings_7d": ["+37.9%", "-20.6%", "+18.1%"],
    }
    apply_24h_series_enrichment(
        "RGNT_US_EQ",
        rgnt_entry,
        {"low_24h": 1.15, "high_24h": 1.55},
        [[1000, 1.15], [2000, 1.50]],
        None,
    )
    assert rgnt_entry["low_7d"] == pytest.approx(1.15)
    assert rgnt_entry["swing_low_px"] == pytest.approx(1.27)
    assert rgnt_entry["major_swing_low_px"] == pytest.approx(1.15)
    recalculate_live_price_geometry(rgnt_entry, 1.50)
    assert rgnt_entry["swing_low_px"] == pytest.approx(1.27)
    assert rgnt_entry["major_swing_low_px"] == pytest.approx(1.15)
    assert rgnt_entry["rally_from_major_low_pct"] == pytest.approx(30.43, abs=0.02)

    rgnt_breakdown = {
        "price": 1.15,
        "low_7d": 1.16,
        "high_7d": 1.60,
        "swing_low_px": 1.27,
        "swing_high_px": 1.60,
        "major_swing_low_px": 1.16,
        "rally_from_swing_low_pct": 18.11,
        "rally_from_major_low_pct": 29.31,
        "recent_swings_7d": ["+37.9%", "-20.6%", "+18.1%"],
    }
    apply_24h_series_enrichment(
        "RGNT_US_EQ",
        rgnt_breakdown,
        {"low_24h": 1.15, "high_24h": 1.55},
        [[1000, 1.50], [2000, 1.15]],
        None,
    )
    assert rgnt_breakdown["swing_low_px"] == pytest.approx(1.15)
    assert "major_swing_low_px" not in rgnt_breakdown
    assert "rally_from_major_low_pct" not in rgnt_breakdown


def test_bare_equity_symbol_matches_suffixed_equity_in_pretrade_telemetry(tmp_path):
    """Bare equity ticker ('NVDA') must resolve EquityRthSessionPolicy and match 'NVDA_US_EQ' without crypto BTC relative strength."""

    assert resolve_asset_session_policy("NVDA").is_equity is True
    assert resolve_asset_session_policy("NVDA_US_EQ").is_equity is True

    now_ms = int(time.time() * 1000)
    pts_24h = [[now_ms - (24 - i) * 3600 * 1000, 170.0 + i * 0.25, 1000.0 + i * 10.0] for i in range(25)]
    btc_24h = [[now_ms - (24 - i) * 3600 * 1000, 70000.0 + i * 100.0, 500.0] for i in range(25)]
    (tmp_path / "cache_24_price_NVDA_US_EQ.json").write_text(
        json.dumps({"items": {"NVDA_US_EQ": pts_24h}}), encoding="utf-8"
    )
    (tmp_path / "cache_ohlc_24h_NVDA_US_EQ.json").write_text(
        json.dumps({"ts": now_ms / 1000.0, "symbol": "NVDA_US_EQ", "points": pts_24h}), encoding="utf-8"
    )
    (tmp_path / "cache_24_price_BTCUSDC.json").write_text(
        json.dumps({"items": {"BTCUSDC": btc_24h}}), encoding="utf-8"
    )

    t_bare = collect_pretrade_telemetry("NVDA", cachedb_dir=str(tmp_path), allow_network=False)
    t_eq = collect_pretrade_telemetry("NVDA_US_EQ", cachedb_dir=str(tmp_path), allow_network=False)
    assert "Relative Strength vs BTC (24h Benchmark)" not in t_bare
    assert "Relative Strength vs BTC (24h Benchmark)" not in t_eq
    assert t_bare.get("24h Multi-Horizon Price Evolution") == t_eq.get("24h Multi-Horizon Price Evolution")
    assert t_bare.get("24h Volume Profile (POC / Value Area)") == t_eq.get("24h Volume Profile (POC / Value Area)")


def test_global_telemetry_collector_publishes_venue_balances_and_cycle_deltas(tmp_path):
    """GlobalTelemetryCollector owns periodic persistence of venue_balances_state.json and microstructure_cycle_history.json."""
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "instruments.conf").write_text("BTCUSDC binance\n", encoding="utf-8")

    # Pin the canonical runtime clock: the venue-balances harvest stamps open-orders `verified_ts` via
    # resolve_now_ts(), so a wall-clock anchor drifted past any tolerance under full-suite load.
    now_s = 1_750_200_000.0
    now_ms = int(now_s * 1000)
    botcore.configure_runtime_services(clock_fn=lambda: now_s)
    save_json_state(
        str(resolve_cachedb_filepath(str(cache_dir / "cache_current_price.json"))),
        {"items": {"BTCUSDC": [[now_ms, 95000.0]]}, "fetchtime": {"BTCUSDC": now_ms}},
    )
    save_json_state(
        str(resolve_cachedb_filepath(str(cache_dir / "orderbook_depth_BTCUSDC.json"))),
        {
            "symbol": "BTCUSDC",
            "mid_price": 95000.0,
            "bid_depth_usd": 120000.0,
            "ask_depth_usd": 80000.0,
            "imbalance_ratio": 0.20,
            "largest_bid_wall_usd": 30000.0,
            "largest_bid_wall_price": 94800.0,
            "largest_ask_wall_usd": 25000.0,
            "largest_ask_wall_price": 95200.0,
            "ts": now_s,
        },
    )

    btc_inst = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    btc_inst._provider.free_balance.side_effect = lambda asset: 0.25 if asset == "BTC" else 400.0
    btc_inst._provider.get_current_price.return_value = 95000.0
    btc_inst.open_orders.return_value = [
        {"orderId": "77", "side": "SELL", "price": "96000.0", "origQty": "0.10", "executedQty": "0.0"}
    ]

    collector = GlobalTelemetryCollector(symbols=["BTCUSDC"], cache_dir=str(cache_dir), skip_news=True)
    with (
        patch("intelligence.globaltelemetry_collector.load_tradable_instruments", return_value={"BIN_BTC": btc_inst}),
        patch.object(collector, "_step_external_symbols"),
        patch.object(collector, "update_fear_greed", return_value=True),
        patch.object(collector, "update_market_breadth", return_value=True),
        patch.object(collector, "update_macro_benchmarks", return_value=True),
        patch.object(collector, "update_macro_calendar", return_value=True),
        patch.object(collector, "update_etf_flows", return_value=True),
        patch.object(collector, "update_onchain_flow", return_value=True),
        patch.object(collector, "update_long_horizon", return_value=True),
        patch.object(collector, "update_intraday_ohlc_archives", return_value=True),
        patch.object(collector, "update_pretrade_caches", return_value=True),
    ):
        res = collector.run_cycle(force=True, now=now_s)

    assert res["venue_balances_updated"] is True
    bal_path = resolve_cachedb_filepath(str(cache_dir / "cache_balance_binance.json"))
    pos_path = resolve_cachedb_filepath(str(cache_dir / "portfolio_positions_state.json"))
    assert os.path.exists(bal_path)
    assert os.path.exists(pos_path)
    with open(bal_path, encoding="utf-8") as fh:
        bal_doc = json.load(fh)
    assert bal_doc["items"]["BTC"]["free"] == pytest.approx(0.25)
    assert bal_doc["items"]["USDC"]["free"] == pytest.approx(400.0)
    with open(pos_path, encoding="utf-8") as fh:
        pos_doc = json.load(fh)
    assert pos_doc["pos:binance:BTCUSDC"]["free_base"] == pytest.approx(0.25)
    assert all(k.startswith("pos:") for k in pos_doc)
    from providers.portfolio_state_store import load_venue_balances_state_dict as _load_vb_gtc

    bals = _load_vb_gtc(str(cache_dir))
    assert bals["pos:binance:BTCUSDC"]["free_base"] == pytest.approx(0.25)
    assert bals["cash:binance:USDC"]["free"] == pytest.approx(400.0)
    assert not any(k.startswith(("open_orders:", "open_orders_verified_ts:")) for k in bals)
    open_path = resolve_cachedb_filepath(str(cache_dir / "cache_order_open_binance.json"))
    assert os.path.exists(open_path)
    with open(open_path, encoding="utf-8") as fh:
        open_doc = json.load(fh)
    assert len(open_doc["items"]["BTCUSDC"]) == 1
    assert open_doc["verified_ts"] == now_s

    mhist_path = resolve_cachedb_filepath(str(cache_dir / "microstructure_cycle_history.json"))
    assert os.path.exists(mhist_path)


def test_pretrade_telemetry_per_source_ages_expose_stale_derivatives_and_whale_without_changing_gate_policy(
    temp_cache_dir, monkeypatch
):
    _HIGH_STAKE_DECISION_CACHE.clear()
    clear_post_stop_reentry_cache()
    monkeypatch.setattr(ptc_mod, "get_cachedb_dir", lambda: temp_cache_dir)

    now_ts = 1_750_100_000.0
    save_json_state(
        os.path.join(temp_cache_dir, "cache_current_price.json"),
        {"items": {"BTCUSDC": [[int((now_ts - 2.0) * 1000), 68000.0]]}},
    )
    save_json_state(
        os.path.join(temp_cache_dir, "orderbook_depth_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "mid_price": 68000.0,
            "best_bid": 67999.0,
            "best_ask": 68001.0,
            "bid_depth_usd": 500000.0,
            "ask_depth_usd": 400000.0,
            "imbalance_ratio": 0.55,
            "largest_bid_wall_usd": 120000.0,
            "largest_bid_wall_price": 67800.0,
            "largest_ask_wall_usd": 110000.0,
            "largest_ask_wall_price": 68200.0,
            "spread_bps": 0.29,
            "ts": now_ts - 8.0,
        },
    )
    save_json_state(
        os.path.join(temp_cache_dir, "derivatives_telemetry_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "funding_rate": 0.0001,
            "predicted_funding_rate": 0.0001,
            "open_interest": 1000.0,
            "open_interest_usd": 68000000.0,
            "ts": now_ts - 420.0,
        },
    )
    save_json_state(
        os.path.join(temp_cache_dir, "whale_snapshot_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "top_traders_long_ratio": 1.5,
            "top_traders_long_pct": 0.60,
            "taker_buy_sell_ratio": 1.12,
            "taker_buy_vol_usd": 5000000.0,
            "taker_sell_vol_usd": 4460000.0,
            "open_interest_usd": 68000000.0,
            "ts": now_ts - 900.0,
        },
    )
    save_json_state(
        os.path.join(temp_cache_dir, "cache_short_trend.json"),
        {"items": {"BTCUSDC": {"price": 68000.0, "slope_90s": 0.0002, "slope_15m": 0.0005, "ts": now_ts - 4.0}}},
    )
    save_json_state(
        os.path.join(temp_cache_dir, "sentiment_eval.json"),
        {"market_bias": "NEUTRAL", "risk_level": "MODERATE", "recommended_action": "HOLD", "ts": now_ts - 36000.0},
    )
    save_json_state(
        os.path.join(temp_cache_dir, "fear_greed_collect.json"),
        {"value": 52, "classification": "Neutral", "ts": now_ts - 900.0},
    )

    snap = read_pretrade_telemetry_snapshot(
        "BTCUSDC", cachedb_dir=temp_cache_dir, now_ts=now_ts, max_age_sec=300.0, enforce_freshness=True
    )
    assert snap.is_available is True
    assert snap.is_fresh is True
    assert snap.age_sec == pytest.approx(2.0)

    sf = snap.source_freshness
    assert sf["price_series_24h"] == {
        "ts": pytest.approx(now_ts - 2.0),
        "age_sec": 2.0,
        "interval_sec": 30.0,
        "age_ratio": 0.07,
        "fresh": True,
    }
    assert sf["orderbook"]["fresh"] is True
    assert sf["short_slopes"]["fresh"] is True
    assert sf["fear_greed"]["fresh"] is True
    assert sf["derivatives"]["age_sec"] == pytest.approx(420.0)
    assert sf["derivatives"]["interval_sec"] == pytest.approx(30.0)
    assert sf["derivatives"]["age_ratio"] == pytest.approx(14.0)
    assert sf["derivatives"]["fresh"] is False
    assert sf["whale"]["age_sec"] == pytest.approx(900.0)
    assert sf["whale"]["interval_sec"] == pytest.approx(60.0)
    assert sf["whale"]["age_ratio"] == pytest.approx(15.0)
    assert sf["whale"]["fresh"] is False
    assert sf["sentiment_eval"]["fresh"] is False

    prompts_seen: list[str] = []
    monkeypatch.setattr(
        "intelligence.sentiment.guards.high_stake_guard.query_topic_json",
        lambda client, topic, prompt, **kw: prompts_seen.append(prompt)
        or {"decision": "APPROVED", "suggested_scale": 1.0, "reason": "ok"},
    )
    ps_guard = PostStopReentryGuard(llm_client=object(), notify_enabled=False, cache_ttl_sec=0.0)
    dec_ps = ps_guard.check(
        "BTCUSDC",
        current_price=68000.0,
        last_sell_price=67500.0,
        trough=66800.0,
        bounce_pct=0.018,
        qty=0.02,
        snapshot=snap,
        now=now_ts,
    )
    assert dec_ps.allowed is True
    assert len(prompts_seen) == 1
    assert "derivatives=420.0s/30s (14.0x, stale)" in prompts_seen[0]
    assert "whale=900.0s/60s (15.0x, stale)" in prompts_seen[0]
    assert "price_series_24h=2.0s/30s (0.1x, fresh)" in prompts_seen[0]

    snap_later = PretradeTelemetrySnapshot.from_raw(snap, symbol="BTCUSDC", now_ts=now_ts + 60.0)
    assert snap_later.source_freshness["price_series_24h"]["age_sec"] == pytest.approx(62.0)
    assert snap_later.source_freshness["price_series_24h"]["fresh"] is False

    # Display-only macro/short_slopes timestamps never mask stale symbol market data under enforce_freshness
    os.remove(os.path.join(temp_cache_dir, "cache_current_price.json"))
    os.remove(os.path.join(temp_cache_dir, "orderbook_depth_BTCUSDC.json"))
    stale_sym_snap = read_pretrade_telemetry_snapshot(
        "BTCUSDC", cachedb_dir=temp_cache_dir, now_ts=now_ts, max_age_sec=300.0, enforce_freshness=True
    )
    assert stale_sym_snap.age_sec == pytest.approx(420.0)
    assert stale_sym_snap.is_available is False
    assert stale_sym_snap.unavailable_reason == "telemetry_stale"


def test_update_pretrade_caches_checks_t212_portfolio_once_and_reports_effective_publication(
    temp_cache_dir, monkeypatch
):
    now_s = 1_750_200_000.0
    save_json_state(
        os.path.join(temp_cache_dir, "venue_balances_state.json"),
        {"pos:t212:NVDA_US_EQ": {"symbol": "NVDA_US_EQ", "free": 2.0, "price": 135.0, "ts": now_s - 10.0}},
    )

    t212_calls: list[float] = []
    micro_calls: list[str] = []
    publish_t212 = False

    monkeypatch.setattr(
        ptc_mod,
        "_ensure_fresh_pretrade_microstructure",
        lambda cachedb_dir, sym, *a, **kw: micro_calls.append(sym) or False,
    )
    monkeypatch.setattr(
        ptc_mod,
        "refresh_stale_t212_cached_positions",
        lambda vb_d, vb_path, ts: t212_calls.append(ts) or publish_t212,
    )

    collector = GlobalTelemetryCollector(
        symbols=["BTCUSDC", "ETHUSDC", "NVDA_US_EQ", "SPCX_US_EQ"],
        cache_dir=temp_cache_dir,
        skip_news=True,
    )
    with (
        patch.object(collector, "_step_external_symbols"),
        patch.object(collector, "update_fear_greed", return_value=True),
        patch.object(collector, "update_market_breadth", return_value=True),
        patch.object(collector, "update_macro_benchmarks", return_value=True),
        patch.object(collector, "update_macro_calendar", return_value=True),
        patch.object(collector, "update_etf_flows", return_value=True),
        patch.object(collector, "update_onchain_flow", return_value=True),
        patch.object(collector, "update_long_horizon", return_value=True),
        patch.object(collector, "update_intraday_ohlc_archives", return_value=True),
        patch.object(collector, "update_venue_balances", return_value=True),
    ):
        res_noop = collector.run_cycle(force=True, now=now_s)

    assert micro_calls == ["BTCUSDC", "ETHUSDC", "NVDA_US_EQ", "SPCX_US_EQ"]
    assert len(t212_calls) == 1
    assert res_noop["pretrade_caches_updated"] is False

    # Crypto-only symbol roster still checks T212 portfolio once per round and sets True on actual publish
    t212_calls.clear()
    micro_calls.clear()
    publish_t212 = True
    crypto_collector = GlobalTelemetryCollector(
        symbols=["BTCUSDC", "ETHUSDC"],
        cache_dir=temp_cache_dir,
        skip_news=True,
    )
    with (
        patch.object(crypto_collector, "_step_external_symbols"),
        patch.object(crypto_collector, "update_fear_greed", return_value=True),
        patch.object(crypto_collector, "update_market_breadth", return_value=True),
        patch.object(crypto_collector, "update_macro_benchmarks", return_value=True),
        patch.object(crypto_collector, "update_macro_calendar", return_value=True),
        patch.object(crypto_collector, "update_etf_flows", return_value=True),
        patch.object(crypto_collector, "update_onchain_flow", return_value=True),
        patch.object(crypto_collector, "update_long_horizon", return_value=True),
        patch.object(crypto_collector, "update_intraday_ohlc_archives", return_value=True),
        patch.object(crypto_collector, "update_venue_balances", return_value=True),
    ):
        res_pub = crypto_collector.run_cycle(force=True, now=now_s + 120.0)

    assert micro_calls == ["BTCUSDC", "ETHUSDC"]
    assert len(t212_calls) == 1
    assert res_pub["pretrade_caches_updated"] is True


def test_stale_http_fallbacks_preserve_disk_ts_and_section3b_and_domain_ages_render(
    temp_cache_dir, monkeypatch
):
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
    from state_io import read_json_dict

    now_0 = 1_750_300_000.0
    collector = GlobalTelemetryCollector(
        symbols=["BTCUSDC"],
        cache_dir=temp_cache_dir,
        skip_news=True,
    )

    # 1. Seed fresh Fear & Greed, Market Breadth, and Orderbook at now_0
    monkeypatch.setattr(
        "intelligence.sentiment.collectors.fear_greed_collector.fetch_public_json",
        lambda *a, **kw: {"data": [{"value": "48", "value_classification": "Neutral", "timestamp": str(round(now_0 - 60))}]},
    )
    monkeypatch.setattr(
        "intelligence.sentiment.collectors.market_breadth_collector.fetch_public_json",
        lambda *a, **kw: [
            {"symbol": "BTCUSDT", "priceChangePercent": "2.0", "lastPrice": "68000", "quoteVolume": "50000000"},
            {"symbol": "ETHUSDT", "priceChangePercent": "-1.0", "lastPrice": "3400", "quoteVolume": "25000000"},
            {"symbol": "SOLUSDT", "priceChangePercent": "3.5", "lastPrice": "155", "quoteVolume": "20000000"},
            {"symbol": "XRPUSDT", "priceChangePercent": "1.2", "lastPrice": "0.62", "quoteVolume": "18000000"},
            {"symbol": "ADAUSDT", "priceChangePercent": "-0.5", "lastPrice": "0.45", "quoteVolume": "15000000"},
        ],
    )
    assert collector.update_fear_greed(force=True, now=now_0) is True
    assert collector.update_market_breadth(force=True, now=now_0) is True

    fg_path = os.path.join(temp_cache_dir, "fear_greed_collect.json")
    mb_path = os.path.join(temp_cache_dir, "market_breadth_collect.json")
    assert read_json_dict(fg_path)["ts"] == pytest.approx(now_0)

    save_json_state(
        os.path.join(temp_cache_dir, "orderbook_depth_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "mid_price": 68000.0,
            "best_bid": 67999.0,
            "best_ask": 68001.0,
            "bid_depth_usd": 500000.0,
            "ask_depth_usd": 450000.0,
            "imbalance_ratio": 0.53,
            "largest_bid_wall_usd": 120000.0,
            "largest_bid_wall_price": 67800.0,
            "largest_ask_wall_usd": 110000.0,
            "largest_ask_wall_price": 68200.0,
            "spread_bps": 0.29,
            "ts": now_0 - 300.0,
        },
    )

    # 2. Simulate network outage at now_1: fallback returns cached object, but daemon neither overwrites ts nor marks updated=True
    now_1 = now_0 + 7200.0
    def _boom(*_a, **_kw):
        raise RuntimeError("upstream_timeout")

    monkeypatch.setattr("intelligence.sentiment.collectors.fear_greed_collector.fetch_public_json", _boom)
    monkeypatch.setattr("intelligence.sentiment.collectors.market_breadth_collector.fetch_public_json", _boom)
    monkeypatch.setattr("intelligence.external.collectors.orderbook_depth_collector.fetch_public_json", _boom)

    assert collector.update_fear_greed(force=True, now=now_1) is False
    assert collector.update_market_breadth(force=True, now=now_1) is False
    assert read_json_dict(fg_path)["ts"] == pytest.approx(now_0)

    collector._active_cycle_ts = now_1
    assert collector.update_orderbook("BTCUSDC") is False
    collector._active_cycle_ts = None

    # 3. Empty workspace with zero instruments and zero microstructure returns False from update_venue_balances
    empty_cdir = os.path.join(temp_cache_dir, "empty_sub")
    os.makedirs(empty_cdir, exist_ok=True)
    empty_col = GlobalTelemetryCollector(symbols=[], cache_dir=empty_cdir, skip_news=True, skip_external=True)
    assert empty_col.update_venue_balances(force=True, now=now_1) is False

    # 4. Section 3B per-source microstructure ages & MarketAndPortfolioSnapshotOrchestrator domain ages
    save_json_state(
        os.path.join(temp_cache_dir, "cache_current_price.json"),
        {
            "items": {
                "BTCUSDC": [[round((now_1 - 2.0) * 1000.0), 68100.0]],
                "ETHUSDC": [[round((now_1 - 180.0) * 1000.0), 3410.0]],
            }
        },
    )
    save_json_state(
        os.path.join(temp_cache_dir, "derivatives_telemetry_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "funding_rate": 0.0001,
            "predicted_funding_rate": 0.0001,
            "open_interest": 1000.0,
            "open_interest_usd": 68100000.0,
            "ts": now_1 - 420.0,
        },
    )
    save_json_state(
        os.path.join(temp_cache_dir, "whale_snapshot_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "top_traders_long_ratio": 1.5,
            "top_traders_long_pct": 0.60,
            "taker_buy_sell_ratio": 1.08,
            "taker_buy_vol_usd": 4000000.0,
            "taker_sell_vol_usd": 3700000.0,
            "open_interest_usd": 68100000.0,
            "ts": now_1 - 15.0,
        },
    )
    save_json_state(
        os.path.join(temp_cache_dir, "venue_balances_state.json"),
        {"open_orders_verified_ts:binance": now_1 - 240.0},
    )

    save_json_state(
        os.path.join(temp_cache_dir, "onchain_flow_eval.json"),
        {
            "ts": now_1 - 120.0,
            "exchange_flow_zscore": -1.62,
            "exchange_flow_state": "FAVORABLE_OUTFLOW",
            "filters": {
                "exchange_flow": {"metrics": {"netflow_trailing_btc": -41300.0, "trailing_days": 3, "latest_daily_date": "2026-11-25"}},
            },
            "mvrv": 0.9231,
        },
    )

    orch = TelemetryCollectorFactory.create("macro_market_portfolio_snapshot", start_sync=False)
    snap = orch.read_snapshot(temp_cache_dir, now_ts=now_1)
    assert orch.read_snapshot(temp_cache_dir, scope="equities", now_ts=now_1).onchain_flow is None
    assert snap.source_ages_sec["prices_newest"] == pytest.approx(2.0)
    assert snap.source_ages_sec["prices_oldest"] == pytest.approx(180.0)
    assert snap.source_ages_sec["venue_balances"] == pytest.approx(240.0)
    assert snap.source_ages_sec["fear_greed"] == pytest.approx(7200.0)

    prompt_txt = build_supervisor_prompt(snap, [], topic_key="auto_cryptotrade_executor")
    assert "- Snapshot Domain Ages:" in prompt_txt
    assert "prices_newest=2.0s" in prompt_txt
    assert "prices_oldest=3.0m" in prompt_txt
    assert "venue_balances=4.0m" in prompt_txt
    assert "source_ages(ob=125.0m/15s[stale], deriv=7.0m/30s[stale])" in prompt_txt
    assert (
        "- BTC On-Chain (CoinMetrics daily; netflow>0 = net deposits to exchanges): "
        "exch_netflow_3d=-41.3K BTC (z=-1.62 FAVORABLE_OUTFLOW, as_of=2026-11-25) | MVRV=0.92 (age=2.0m)"
    ) in prompt_txt


def test_reverify_scheduled_step_noop_scope_isolation_and_sibling_ob_ts(temp_cache_dir, monkeypatch):
    """Verify clean scheduled no-ops do not trigger 0.25x retry spin, snapshot domain ages isolate crypto vs equities scopes, and sibling orderbook timestamps stay pair-local."""
    from intelligence.sentiment.evaluators.microstructure_evaluator import sync_sibling_symbol_telemetry
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
    from orchestratorOS.supervisor.prompt_sections import _format_microstructure_section
    from state_io import save_json_state

    # 1. Clean no-op on update_pretrade_caches / update_venue_balances advances full interval without 15s spin,
    #    whereas exceptions still apply compute_step_retry_ts backoff.
    noop_ws = os.path.join(os.path.dirname(temp_cache_dir), "empty_ws")
    noop_dir = os.path.join(noop_ws, "cachedb")
    os.makedirs(noop_dir, exist_ok=True)
    col = GlobalTelemetryCollector(
        symbols=["BTCUSDC"],
        cache_dir=noop_dir,
        skip_news=True,
        fear_greed_interval_sec=3600.0,
        breadth_interval_sec=3600.0,
        macro_benchmarks_interval_sec=3600.0,
    )
    col.pretrade_caches_interval_sec = 60.0
    col.venue_balances_interval_sec = 60.0
    monkeypatch.setattr(col, "_step_external_symbols", lambda *_a, **_kw: None)
    for net_step in ("update_fear_greed", "update_market_breadth", "update_macro_benchmarks", "update_macro_calendar",
                     "update_etf_flows", "update_onchain_flow", "update_long_horizon", "update_intraday_ohlc_archives"):
        monkeypatch.setattr(col, net_step, lambda *_a, **_kw: True)

    pretrade_calls = []

    def _clean_noop_refresh(sym="", cachedb_dir="", **kwargs):
        pretrade_calls.append((sym, kwargs.get("include_t212_portfolio")))
        return {"microstructure_refreshed": False, "t212_positions_refreshed": False, "equity_chart_refreshed": False}

    monkeypatch.setattr("intelligence.globaltelemetry_collector.refresh_pretrade_telemetry_caches", _clean_noop_refresh)

    t0 = 1_760_100_000.0
    res0 = col.run_cycle(force=False, now=t0)
    assert res0["pretrade_caches_updated"] is False
    assert res0["venue_balances_updated"] is False
    assert col._last_pretrade_caches_ts == pytest.approx(t0)
    assert col._last_venue_balances_ts == pytest.approx(t0)
    assert len(pretrade_calls) == 2

    # 20s later (< 60s interval, > 15s retry window): must NOT re-run clean no-op steps
    res_20s = col.run_cycle(force=False, now=t0 + 20.0)
    assert res_20s["pretrade_caches_updated"] is False
    assert len(pretrade_calls) == 2

    # On exception, retry backoff (0.25 * 60s = 15s) MUST remain active
    def _failing_refresh(*_a, **_kw):
        raise RuntimeError("transient_broker_timeout")

    monkeypatch.setattr("intelligence.globaltelemetry_collector.refresh_pretrade_telemetry_caches", _failing_refresh)
    t1 = t0 + 61.0
    res_fail = col.run_cycle(force=False, now=t1)
    assert res_fail["pretrade_caches_updated"] is False
    assert col._last_pretrade_caches_ts == pytest.approx(t1 - 45.0)

    # 2. Cross-scope & retired-position isolation in TelemetrySensorSnapshot domain ages
    scope_ws = os.path.join(os.path.dirname(temp_cache_dir), "scope_ws")
    scope_dir = os.path.join(scope_ws, "cachedb")
    os.makedirs(scope_dir, exist_ok=True)
    now_s = 1_760_200_000.0
    save_json_state(
        os.path.join(scope_dir, "cache_current_price.json"),
        {
            "ts": now_s - 3.0,
            "items": {
                "BTCUSDC": [[round((now_s - 3.0) * 1000.0), 68500.0]],
                "ETHUSDC": [[round((now_s - 9.0) * 1000.0), 3450.0]],
                "NVDA_US_EQ": [[round((now_s - 54000.0) * 1000.0), 141.2]],
            },
        },
    )
    save_json_state(
        os.path.join(scope_dir, "fear_greed_collect.json"),
        {"value": 55, "classification": "Neutral", "ts": now_s - 600.0},
    )
    save_json_state(
        os.path.join(scope_dir, "venue_balances_state.json"),
        {
            "open_orders_verified_ts:binance": now_s - 6.0,
            "open_orders_verified_ts:t212": now_s - 54000.0,
            "pos:binance:RETIREDCOINUSDC": {
                "venue": "binance",
                "symbol": "RETIREDCOINUSDC",
                "free_base": 0.0,
                "ts": now_s - 900000.0,
            },
        },
    )

    orch = MarketAndPortfolioSnapshotOrchestrator(start_sync=False)
    snap_crypto = orch.read_snapshot(scope_dir, scope="crypto", now_ts=now_s)
    assert snap_crypto.source_ages_sec["prices_newest"] == pytest.approx(3.0)
    assert snap_crypto.source_ages_sec["prices_oldest"] == pytest.approx(9.0)
    assert snap_crypto.source_ages_sec["venue_balances"] == pytest.approx(6.0)
    assert snap_crypto.source_ages_sec["fear_greed"] == pytest.approx(600.0)

    snap_eq = orch.read_snapshot(scope_dir, scope="equities", now_ts=now_s)
    assert snap_eq.age_sec == pytest.approx(54000.0)
    assert snap_eq.source_ages_sec["prices_newest"] == pytest.approx(54000.0)
    assert "prices_oldest" not in snap_eq.source_ages_sec
    assert snap_eq.source_ages_sec["venue_balances"] == pytest.approx(54000.0)
    assert "fear_greed" not in snap_eq.source_ages_sec
    assert "market_breadth" not in snap_eq.source_ages_sec
    assert "sentiment_advisor" not in snap_eq.source_ages_sec

    eq_prompt = build_supervisor_prompt(snap_eq, [], topic_key="auto_sharetrade_executor")
    assert "fear_greed=" not in eq_prompt

    # 3. Sibling orderbook timestamp isolation when a symbol already has its own orderbook
    pt_sib = {
        "BTCUSDC": {"price": 68500.0, "trend": 1, "growth_coefficient": 0.01},
        "BTCUSD": {"price": 68505.0, "trend": 1, "growth_coefficient": 0.01},
    }
    micro_sib = {
        "BTCUSDC": {
            "ob_mid_price": 68500.0,
            "best_bid": 68499.0,
            "best_ask": 68501.0,
            "ob_imbalance": 0.54,
            "bid_depth_usd": 400000.0,
            "ask_depth_usd": 350000.0,
            "bid_wall_px": 68300.0,
            "bid_wall_usd": 90000.0,
            "ask_wall_px": 68700.0,
            "ask_wall_usd": 85000.0,
        },
        "BTCUSD": {
            "ob_mid_price": 68505.0,
            "best_bid": 68504.0,
            "best_ask": 68506.0,
            "ob_imbalance": 0.51,
            "bid_depth_usd": 200000.0,
            "ask_depth_usd": 190000.0,
            "bid_wall_px": 68310.0,
            "bid_wall_usd": 50000.0,
            "ask_wall_px": 68710.0,
            "ask_wall_usd": 48000.0,
            "_ob_raw_ts": now_s - 120.0,
            "_ob_ts": now_s - 120.0,
            "funding_rate": 0.0001,
            "oi_usd": 50000000.0,
            "_deriv_ts": now_s - 12.0,
        },
    }
    sync_sibling_symbol_telemetry(pt_sib, micro_sib, now_ts=now_s, persist_cycle_deltas=False)
    assert "_ob_raw_ts" not in micro_sib["BTCUSDC"]
    assert micro_sib["BTCUSDC"].get("_deriv_ts") == pytest.approx(now_s - 12.0)

    lines_3b = "\n".join(_format_microstructure_section(micro_sib, pt_sib, now_ts=now_s))
    for ln in lines_3b.splitlines():
        if ln.strip().startswith("* BTCUSDC"):
            assert "ob=120.0s" not in ln
            assert "ob=2.0m" not in ln
            assert "source_ages(" not in ln


def test_reverify_pass2_stale_microstructure_news_fallback_and_cross_quote_ages(temp_cache_dir, monkeypatch):
    """Verify Pass-2 audit fixes: stale microstructure & RSS fallbacks do not report refreshed=True, cross-quote pretrade ages resolve cleanly, and zero-OI equity omits deriv age."""
    from intelligence.sentiment.collectors.microstructure_collector import ensure_fresh_symbol_microstructure
    from orchestratorOS.supervisor.prompt_sections import _format_microstructure_section
    from state_io import save_json_state

    now_s = 1_760_300_000.0
    sub_dir = os.path.join(temp_cache_dir, "pass2_sub")
    os.makedirs(sub_dir, exist_ok=True)

    # 1. ensure_fresh_symbol_microstructure returns False when HTTP fails and collector serves stale disk fallback
    monkeypatch.setenv("MPTRADE_ENABLE_LIVE_BACKFILL", "1")
    ob_file = os.path.join(sub_dir, "orderbook_depth_BTCUSDC.json")
    save_json_state(
        ob_file,
        {
            "symbol": "BTCUSDC",
            "mid_price": 68000.0,
            "best_bid": 67999.0,
            "best_ask": 68001.0,
            "bid_depth_usd": 300000.0,
            "ask_depth_usd": 290000.0,
            "imbalance_ratio": 0.51,
            "largest_bid_wall_usd": 60000.0,
            "largest_bid_wall_price": 67800.0,
            "largest_ask_wall_usd": 58000.0,
            "largest_ask_wall_price": 68200.0,
            "spread_bps": 0.29,
            "ts": now_s - 900.0,
        },
    )
    os.utime(ob_file, (now_s - 900.0, now_s - 900.0))

    def _fail_http(*_a, **_kw):
        raise RuntimeError("http_down")

    monkeypatch.setattr("intelligence.external.collectors.orderbook_depth_collector.fetch_public_json", _fail_http)
    monkeypatch.setattr("intelligence.external.collectors.whale_positioning_collector.fetch_public_json", _fail_http)
    monkeypatch.setattr("intelligence.external.collectors.derivatives_telemetry_collector.fetch_public_json", _fail_http)
    assert (
        ensure_fresh_symbol_microstructure(
            sub_dir,
            "BTCUSDC",
            now_ts=now_s,
            max_age_ob_sec=60.0,
            max_age_whale_sec=60.0,
            include_derivatives=True,
            allow_network=True,
        )
        is False
    )

    # 2. NewsFeedCollector & GlobalTelemetryCollector.update_news return False on stale RSS fallback
    rss_xml = (
        b"<?xml version='1.0' encoding='UTF-8'?><rss version='2.0'><channel><title>Feed</title>"
        b"<item><title>Federal Reserve signals steady interest rates amid inflation data</title>"
        b"<link>https://example.com/fed-rates</link><source>Reuters</source></item></channel></rss>"
    )
    monkeypatch.setattr("intelligence.macro.news_feed_collector.fetch_public_bytes", lambda *_a, **_kw: rss_xml)
    news_col = GlobalTelemetryCollector(
        symbols=["BTCUSDC"],
        cache_dir=sub_dir,
        skip_external=True,
        news_interval_sec=300.0,
        fear_greed_interval_sec=3600.0,
        breadth_interval_sec=3600.0,
    )
    news_col.news_collector.rss_urls = ("https://example.com/rss",)
    assert news_col.update_news(force=True, now=now_s - 400.0) is True

    monkeypatch.setattr("intelligence.macro.news_feed_collector.fetch_public_bytes", _fail_http)
    assert news_col.update_news(force=True, now=now_s) is False

    # 3. Cross-quote BTCEUR pretrade snapshot records orderbook age from BTCUSDC and envelope short_slopes ts
    save_json_state(
        os.path.join(sub_dir, "cache_current_price.json"),
        {"items": {"BTCEUR": [[round((now_s - 4.0) * 1000.0), 62500.0]]}},
    )
    save_json_state(
        os.path.join(sub_dir, "cache_short_trend.json"),
        {"ts": now_s - 25.0, "items": {"BTCEUR": {"trend": 1, "growth_coefficient": 0.015, "slope_15m": 0.002}}},
    )
    pt_snap = read_pretrade_telemetry_snapshot("BTCEUR", cachedb_dir=sub_dir, now_ts=now_s)
    assert pt_snap.is_fresh is True
    assert pt_snap.source_freshness["orderbook"]["age_sec"] == pytest.approx(900.0)
    assert pt_snap.source_freshness["orderbook"]["fresh"] is False
    assert pt_snap.source_freshness["short_slopes"]["age_sec"] == pytest.approx(25.0)

    # 4. Zero-OI equity in Section 3B omits phantom deriv/flow ages when metrics are hidden, and labels active flow as rth_flow
    eq_pt = {"RGNT_US_EQ": {"price": 24.5, "trend": 0, "growth_coefficient": 0.0}}
    eq_micro = {
        "RGNT_US_EQ": {
            "ob_mid_price": 24.5,
            "best_bid": 24.48,
            "best_ask": 24.52,
            "ob_imbalance": 0.50,
            "bid_depth_usd": 12000.0,
            "ask_depth_usd": 12000.0,
            "bid_wall_px": 24.2,
            "bid_wall_usd": 4000.0,
            "ask_wall_px": 24.8,
            "ask_wall_usd": 4000.0,
            "whale_long_pct": 50.0,
            "taker_buy_sell_ratio": 1.0,
            "oi_usd": 0.0,
            "funding_rate": 0.0,
            "_ob_raw_ts": now_s - 10.0,
            "_deriv_ts": now_s - 500.0,
            "_whale_ts": now_s - 20.0,
        }
    }
    eq_lines_3b = "\n".join(_format_microstructure_section(eq_micro, eq_pt, now_ts=now_s))
    assert "source_ages(" not in eq_lines_3b
    assert "intraday_rth_flow=N/A[no_fresh_vol_bars]" in eq_lines_3b
    assert "deriv=" not in eq_lines_3b
    assert "whale=" not in eq_lines_3b
    assert ", rth_flow=" not in eq_lines_3b
    assert "rth_flow=20.0s" not in eq_lines_3b

    eq_micro_with_rth_flow = {
        "RGNT_US_EQ": {
            **eq_micro["RGNT_US_EQ"],
            "taker_buy_vol_usd": 15000.0,
            "taker_sell_vol_usd": 10000.0,
        }
    }
    eq_flow_lines_3b = "\n".join(_format_microstructure_section(eq_micro_with_rth_flow, eq_pt, now_ts=now_s))
    assert "source_ages(" not in eq_flow_lines_3b
    assert "deriv=" not in eq_flow_lines_3b
    assert "whale=" not in eq_flow_lines_3b

    # 5. Zero-OI equity pretrade snapshot omits phantom derivatives age; sensor-only snapshot excludes synthetic macro_calendar=0.0s
    eq_dir = os.path.join(os.path.dirname(temp_cache_dir), "pass3_eq_ws", "cachedb")
    os.makedirs(eq_dir, exist_ok=True)
    save_json_state(
        os.path.join(eq_dir, "orderbook_depth_RGNT_US_EQ.json"),
        {
            "symbol": "RGNT_US_EQ",
            "mid_price": 1.23,
            "best_bid": 1.225,
            "best_ask": 1.235,
            "bid_depth_usd": 50.0,
            "ask_depth_usd": 60.0,
            "imbalance_ratio": 0.45,
            "largest_bid_wall_usd": 20.0,
            "largest_bid_wall_price": 1.22,
            "largest_ask_wall_usd": 25.0,
            "largest_ask_wall_price": 1.24,
            "spread_bps": 81.3,
            "ts": now_s - 12.0,
        },
    )
    save_json_state(
        os.path.join(eq_dir, "derivatives_telemetry_RGNT_US_EQ.json"),
        {
            "symbol": "RGNT_US_EQ",
            "funding_rate": 0.0,
            "predicted_funding_rate": 0.0,
            "open_interest": 0.0,
            "open_interest_usd": 0.0,
            "ts": now_s - 12.0,
        },
    )
    save_json_state(
        os.path.join(eq_dir, "fear_greed_collect.json"),
        {"value": 42, "classification": "Fear", "ts": now_s - 3600.0},
    )
    rgnt_snap = read_pretrade_telemetry_snapshot("RGNT_US_EQ", cachedb_dir=eq_dir, now_ts=now_s)
    assert "Derivatives Open Interest" not in rgnt_snap
    assert "Perpetual Funding Rate" not in rgnt_snap
    assert "orderbook" in rgnt_snap.source_freshness
    assert "derivatives" not in rgnt_snap.source_freshness

    sensor_only_snap = MarketAndPortfolioSnapshotOrchestrator(start_sync=False).read_snapshot(
        eq_dir, scope="crypto", now_ts=now_s
    )
    assert "macro_calendar" not in sensor_only_snap.source_ages_sec
    assert sensor_only_snap.age_sec == pytest.approx(3600.0)

    # 6. refresh_stale_t212_cached_positions skips polling outside US RTH and advances stale ts during RTH even when price is unchanged
    import intelligence.sentiment.collectors.microstructure_collector as mc_mod

    vb_rth_path = os.path.join(eq_dir, "venue_balances_state.json")
    vb_rth_doc = {
        "pos:t212:RGNT_US_EQ": {
            "symbol": "RGNT_US_EQ",
            "free": 3.93,
            "price": 1.22,
            "value_usd": 4.79,
            "ts": now_s - 3600.0,
        }
    }
    save_json_state(vb_rth_path, vb_rth_doc)
    t212_poll_count = 0

    class _StubT212Provider:
        def portfolio_mark_prices(self):
            nonlocal t212_poll_count
            t212_poll_count += 1
            return {"RGNT_US_EQ": 1.22}

    monkeypatch.setattr(mc_mod._t212_prov_mod, "T212Provider", _StubT212Provider)
    monkeypatch.setattr(mc_mod, "_LAST_T212_PORTFOLIO_POLL_TS", 0.0)
    monkeypatch.setattr(mc_mod, "is_symbol_market_open", lambda sym, ts=None: False)
    assert mc_mod.refresh_stale_t212_cached_positions(vb_rth_doc, vb_rth_path, now_s, max_age_sec=180.0) is False
    assert t212_poll_count == 0
    assert vb_rth_doc["pos:t212:RGNT_US_EQ"]["ts"] == pytest.approx(now_s - 3600.0)

    monkeypatch.setattr(mc_mod, "is_symbol_market_open", lambda sym, ts=None: True)
    assert mc_mod.refresh_stale_t212_cached_positions(vb_rth_doc, vb_rth_path, now_s, max_age_sec=180.0) is True
    assert t212_poll_count == 1
    assert vb_rth_doc["pos:t212:RGNT_US_EQ"]["ts"] == pytest.approx(now_s)


def test_scope_all_off_rth_domain_ages_and_multilot_lifo_reconciliation(temp_cache_dir, monkeypatch):
    """Verify scope='all' excludes closed off-RTH equities from prices_oldest/venue_balances and >6-lot LIFO stacks reconcile held_qty without 2025 phantom splice."""
    import intelligence.sentiment.collectors.macro_telemetry_collector as mtc_mod
    from intelligence.sentiment.evaluators.portfolio_evaluator import (
        extract_symbol_recent_fills,
        format_recent_fill_subcycle_parts,
        reconcile_fresh_lots_vwap,
        select_fresh_open_lots,
    )
    from state_io import save_json_state

    ws_dir = os.path.join(os.path.dirname(temp_cache_dir), "all_rth_ws")
    c_dir = os.path.join(ws_dir, "cachedb")
    os.makedirs(c_dir, exist_ok=True)
    now_s = 1_760_300_000.0
    save_json_state(
        os.path.join(c_dir, "cache_current_price.json"),
        {
            "ts": now_s - 1.0,
            "items": {
                "BTCUSDC": [[round((now_s - 1.0) * 1000.0), 68500.0]],
                "TAOUSDC": [[round((now_s - 4.0) * 1000.0), 192.0]],
                "NVDA_US_EQ": [[round((now_s - 54000.0) * 1000.0), 155.2]],
            },
        },
    )
    save_json_state(
        os.path.join(c_dir, "venue_balances_state.json"),
        {
            "open_orders_verified_ts:binance": now_s - 8.0,
            "open_orders_verified_ts:t212": now_s - 54000.0,
        },
    )
    orch = MarketAndPortfolioSnapshotOrchestrator(start_sync=False)
    monkeypatch.setattr(mtc_mod, "is_us_rth_open", lambda _ts=None: False)
    snap_off = orch.read_snapshot(c_dir, scope="all", now_ts=now_s)
    assert snap_off.source_ages_sec["prices_oldest"] == pytest.approx(4.0)
    assert snap_off.source_ages_sec["venue_balances"] == pytest.approx(8.0)

    monkeypatch.setattr(mtc_mod, "is_us_rth_open", lambda _ts=None: True)
    snap_on = orch.read_snapshot(c_dir, scope="all", now_ts=now_s)
    assert snap_on.source_ages_sec["prices_oldest"] == pytest.approx(54000.0)
    assert snap_on.source_ages_sec["venue_balances"] == pytest.approx(54000.0)

    # Multi-lot (>6 lots) LIFO stack preserves middle lots and reconciles 10 recent lots to held_qty while dropping 400d phantom lots
    day_ms = 86_400_000
    t0_ms = 1_794_900_000_000
    orders = [
        {"orderId": f"old_{idx}", "side": "BUY", "status": "FILLED", "executedQty": "10.0", "price": "380.0", "time": t0_ms - (400 - idx) * day_ms}
        for idx in range(5)
    ] + [
        {"orderId": f"cur_{idx}", "side": "BUY", "status": "FILLED", "executedQty": "3.0", "price": str(200.0 + idx * 2.0), "time": t0_ms - (25 - idx * 2) * day_ms}
        for idx in range(10)
    ]
    fills = extract_symbol_recent_fills(orders, symbol="TAOUSDC")
    assert len(fills["open_lots"]) == 15
    fresh_lots, _ = select_fresh_open_lots(fills["open_lots"], held_qty=30.0)
    assert len(fresh_lots) == 10
    vwap_rec, fq_rec = reconcile_fresh_lots_vwap(fills, fills["open_lots"], fresh_lots, 30.0)
    assert fq_rec == pytest.approx(30.0)
    assert vwap_rec == pytest.approx(209.0)
    assert fills["active_avg_buy_px"] == pytest.approx(209.0)

    # Partial 4-lot subset (<90% of held_qty) must not emit misleading lifo_avg
    sub_parts = format_recent_fill_subcycle_parts(
        {"active_avg_buy_px": 220.0, "held_qty": 30.0, "open_lots": fresh_lots[-4:]},
        open_lots=fresh_lots[-4:],
    )
    assert not any(p.startswith("lifo_avg=") for p in sub_parts)

    # UNKNOWN/FAILED orders without explicit executedQty must not pollute recent fills as 0-qty last_sell/last_buy
    assert (
        extract_symbol_recent_fills(
            [{"orderId": "unk_1", "side": "SELL", "status": "UNKNOWN", "origQty": "7753.6", "price": "0.10", "time": t0_ms}],
            symbol="ARBUSDC",
        )
        is None
    )


def test_xstock_canonical_case_coalescing_adopted_ipo_pnl_and_ob_mid_rounding(tmp_path):
    """Verify single canonical SPCXxUSD key across caches, adopted IPO partial-sell PnL (+$17.34), and IEEE-754 ob_mid_price rounding."""
    from cachetrend import KalmanStateTracker
    from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
    from intelligence.sentiment.collectors.macro_telemetry_collector import MarketAndPortfolioSnapshotOrchestrator
    from intelligence.sentiment.collectors.microstructure_collector import load_symbol_microstructure
    from intelligence.sentiment.evaluators.microstructure_evaluator import evaluate_microstructure_cycle_deltas
    from instrument_registry import canonical_display_symbol, coalesce_symbol_case_variants
    from state_io import atomic_write_json

    assert canonical_display_symbol("SPCXXUSD") == "SPCXxUSD"
    assert canonical_display_symbol("ANTXUSD") == "ANTxUSD"
    assert canonical_display_symbol("btcusdc") == "BTCUSDC"

    merged_d = coalesce_symbol_case_variants(
        {
            "SPCXXUSD": {"price": 144.0, "low_24h": 140.0},
            "SPCXxUSD": {"price": 145.355, "high_24h": 148.0},
        }
    )
    assert list(merged_d.keys()) == ["SPCXxUSD"]
    assert merged_d["SPCXxUSD"] == {"price": 145.355, "low_24h": 140.0, "high_24h": 148.0}

    # KalmanStateTracker preserves SPCXxUSD case and migrates legacy uppercase SPCXXUSD
    kst = KalmanStateTracker(state_path=None, compute_vol=False)
    kst._state["SPCXXUSD"] = {"kalman_trend": 1, "ts": 1_795_000_000.0}
    kst.update("SPCXxUSD", 1_795_000_060.0, 145.0, 0.05, [144.5, 145.0], 1.0)
    assert "SPCXxUSD" in kst._state and "SPCXXUSD" not in kst._state

    # IEEE-754 (145.30 + 145.41) / 2.0 == 145.35500000000002 -> cleanly rounded to 145.355
    ws_dir = tmp_path / "ws"
    c_dir = ws_dir / "cachedb"
    for sub in ("prices", "trends", "orders", "state", "telemetry"):
        (c_dir / sub).mkdir(parents=True, exist_ok=True)
    (ws_dir / "kraken").mkdir(parents=True, exist_ok=True)

    now_s = 1_795_060_000.0
    from providers.base import MarketDataProvider

    assert MarketDataProvider.resolve_orderbook_depth_urls("SPCXxUSD", venue="kraken", multi_venue=True)[0] == (
        "https://api.kraken.com/0/public/Depth?pair=SPCXxUSD&count=200&asset_class=tokenized_asset",
    )
    assert MarketDataProvider.resolve_orderbook_depth_urls("ANTxUSD", venue="kraken", multi_venue=True)[0] == (
        "https://api.kraken.com/0/public/Depth?pair=ANTxUSD&count=200&asset_class=tokenized_asset",
    )
    flow_req, _ = MarketDataProvider.resolve_spot_flow_15m_spec("SPCXxUSD", venue="kraken", now_ts=now_s)
    assert flow_req is not None and "pair=SPCXxUSD" in flow_req[0] and "asset_class=tokenized_asset" in flow_req[0]

    seen_ob_urls = []
    ob_col = OrderbookDepthCollector(cache_dir=str(c_dir), start_sync=True)
    ob_col._fetch_json_dict = lambda url, *_a, **_kw: (
        seen_ob_urls.append(url)
        or {"error": [], "result": {"SPCXxUSD": {"bids": [["145.30", "20.0", 1]], "asks": [["145.41", "20.0", 1]]}}}
    )
    ob_col._fetch_spot_cvd_payload = lambda url, _body: (
        seen_ob_urls.append(url)
        or {"error": [], "result": {"SPCXxUSD": [[145.35, 10.0, now_s - 30.0, "b", "l", ""]], "last": "1"}}
    )
    ob_snap = ob_col.fetch("SPCXxUSD", allow_network=True, now=now_s)
    assert any("Depth?pair=SPCXxUSD" in u and "asset_class=tokenized_asset" in u for u in seen_ob_urls)
    assert any("Trades?pair=SPCXxUSD" in u and "asset_class=tokenized_asset" in u for u in seen_ob_urls)
    assert not any("binance.com" in u for u in seen_ob_urls)
    assert ob_snap is not None
    assert ob_snap.spot_cvd_15m_usd == pytest.approx(1454.0)
    assert ob_snap.symbol == "SPCXxUSD"
    assert ob_snap.mid_price == 145.355
    assert "0000000" not in repr(ob_snap.mid_price)
    assert (c_dir / "telemetry" / "orderbook_depth_SPCXxUSD.json").exists()
    assert not (c_dir / "telemetry" / "orderbook_depth_SPCXXUSD.json").exists()

    from cacheaccount import CacheTradeManager
    from cachepaths import cache_ohlc_24h_filename, telemetry_cache_file_path
    from providers.kraken_provider import KrakenProvider
    from providers.quantity import resolve_assets

    assert cache_ohlc_24h_filename("SPCXxUSD") == "cache_ohlc_24h_SPCXxUSD.json"
    assert cache_ohlc_24h_filename("SPCXXUSD") == "cache_ohlc_24h_SPCXxUSD.json"
    assert telemetry_cache_file_path(str(c_dir), "orderbook_depth", "SPCXxUSD").endswith("orderbook_depth_SPCXxUSD.json")
    assert telemetry_cache_file_path(str(c_dir), "orderbook_depth", "SPCXXUSD").endswith("orderbook_depth_SPCXxUSD.json")
    assert telemetry_cache_file_path(str(c_dir), "orderbook_depth", "ANTXUSD").endswith("orderbook_depth_ANTxUSD.json")
    assert KrakenProvider.format_strategy_heartbeat_name("SPCXxUSD") == "Kraken-SPCXxUSD"
    assert KrakenProvider.format_strategy_heartbeat_name("SPCXXUSD") == "Kraken-SPCXxUSD"
    assert resolve_assets("SPCXxUSD") == ("SPCXx", "USD")

    # Collector stale-fallback tracking and Kalman tracker resolve SPCXXUSD -> SPCXxUSD via the Symbol API
    from intelligence.external.collectors.base_collector import collector_used_stale_fallback

    ob_col._stale_fallback_symbols.add("SPCXxUSD")
    assert ob_col.used_stale_fallback("SPCXxUSD") is True
    assert ob_col.used_stale_fallback("SPCXXUSD") is True
    assert collector_used_stale_fallback(ob_col, "SPCXXUSD") is True
    ob_col._stale_fallback_symbols.discard("SPCXxUSD")
    kst.update("SPCXXUSD", now_s + 5.0, 145.5)
    assert "SPCXxUSD" in kst._state and "SPCXXUSD" not in kst._state
    from intelligence.cli import _normalize_cli_symbol
    from intelligence.sentiment.evaluators.macro_telemetry_evaluator import build_cycle_fallback_prices

    assert _normalize_cli_symbol("SPCXXUSD") == "SPCXxUSD"
    assert _normalize_cli_symbol("BTC/USDC") == "BTC/USDC"
    fb_px = build_cycle_fallback_prices({}, {"SPCXXUSD": [[now_s, 145.25]]})
    assert fb_px == {"SPCXxUSD": 145.25}

    # Initial live_24trend harvest preserves canonical mixed-case xStock keys without creating SPCXXUSD/ANTXUSD duplicates
    from intelligence.sentiment.collectors.macro_telemetry_collector import _harvest_initial_prices_and_trends_impl
    from strategies.base_spot_mixin import BaseSpotMixin

    t24_dir = c_dir / "trends" / "24trend"
    t24_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(t24_dir / "live_SPCXxUSD.json"), {"222": {"final_trend": 1, "current_price": 145.355, "ts": now_s}})
    atomic_write_json(str(t24_dir / "live_ANTxUSD.json"), {"222": {"final_trend": -1, "current_price": 90.8, "ts": now_s}})
    harvested = _harvest_initial_prices_and_trends_impl(
        str(c_dir),
        {"items": {"SPCXxUSD": 145.355, "ANTxUSD": 90.8}},
        {"items": {}},
    )
    assert "SPCXxUSD" in harvested and "SPCXXUSD" not in harvested
    assert "ANTxUSD" in harvested and "ANTXUSD" not in harvested
    assert harvested["SPCXxUSD"].get("trend_3_7m") == 1
    assert harvested["ANTxUSD"].get("trend_3_7m") == -1

    # Strategy heartbeat preserves canonical xStock symbol case in both filename and payload
    hb_calls = []

    class _DummyKrakenStrat(BaseSpotMixin):
        venue_label = "Kraken"
        pair = "SPCXXUSD"

    with patch("strategies.base_spot_mixin.touch_module_heartbeat", side_effect=lambda *a, **kw: hb_calls.append((a, kw))):
        _DummyKrakenStrat()._touch_strategy_heartbeat(145.355, 15.0, force=True)
    assert len(hb_calls) == 1
    assert hb_calls[0][0][0] == "Kraken-SPCXxUSD"
    assert hb_calls[0][1]["symbols"] == ["SPCXxUSD"]
    assert hb_calls[0][1]["status"]["symbol"] == "SPCXxUSD"

    # SSOT cache readers and state_path_for resolve uppercase SPCXXUSD/ANTXUSD to canonical mixed-case files
    from cacheprice import resolve_cached_symbol_price, resolve_ssot_price_from_cache
    from providers.ssot_bridge import ProviderSsotBridgeMixin
    from strategies.state_store import state_path_for

    assert os.path.basename(state_path_for("SPCXXUSD", venue="kraken")) == ".state_SPCXxUSD.json"
    assert os.path.basename(state_path_for("ANTXUSD", venue="kraken")) == ".state_ANTxUSD.json"
    assert os.path.basename(state_path_for("dn_HYPE", venue="hyperliquid")) == ".state_dn_HYPE.json"

    iso_dir = tmp_path / "xstock_iso_cache"
    (iso_dir / "prices").mkdir(parents=True, exist_ok=True)
    (iso_dir / "telemetry").mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        str(iso_dir / "telemetry" / "orderbook_depth_SPCXxUSD.json"),
        {"ts": now_s, "symbol": "SPCXxUSD", "mid_price": 144.25},
    )
    assert resolve_cached_symbol_price("SPCXxUSD", cache_dir=str(iso_dir)) == pytest.approx(144.25)
    assert resolve_cached_symbol_price("SPCXXUSD", cache_dir=str(iso_dir)) == pytest.approx(144.25)
    atomic_write_json(
        str(iso_dir / "prices" / "cache_24_price_SPCXxUSD.json"),
        {"items": {"SPCXxUSD": [[int(now_s * 1000), 146.5]]}},
    )
    assert resolve_ssot_price_from_cache("SPCXxUSD", cache_dir=str(iso_dir), now_ts=now_s) == pytest.approx(146.5)
    atomic_write_json(
        str(iso_dir / "prices" / "cache_ohlc_24h_SPCXxUSD.json"),
        {"ts": now_s, "symbol": "SPCXxUSD", "points": [[int(now_s * 1000), 145.0], [int(now_s * 1000) + 300_000, 146.0]]},
    )
    with patch("providers.ssot_bridge.resolve_now_ts", return_value=now_s):
        assert ProviderSsotBridgeMixin.read_ssot_ohlc_24h_closes(["SPCXXUSD"], cache_dir_override=str(iso_dir)) == [145.0, 146.0]
    stm_iso = CacheShortTrendManager(
        symbols=["SPCXxUSD"],
        filename=str(iso_dir / "trends" / "cache_short_trend.json"),
        data_sync_mode="disk_reader",
    )
    assert stm_iso._load_disk_cache24_entries("SPCXXUSD") == [[int(now_s * 1000), 146.5]]
    tr_doc = {"items": {"SPCXXUSD": [{"id": "T1", "symbol": "SPCXXUSD", "time": 1000, "price": 144.89, "qty": 5.5}]}, "fetchtime": {"SPCXXUSD": 1000}}
    CacheTradeManager.merge_venue_fills_into_dict(tr_doc, {"SPCXxUSD": []}, now_ms=2000)
    assert "SPCXxUSD" in tr_doc["items"] and "SPCXXUSD" not in tr_doc["items"]
    assert "SPCXxUSD" in tr_doc["fetchtime"] and "SPCXXUSD" not in tr_doc["fetchtime"]

    m_loaded = load_symbol_microstructure(str(c_dir), "SPCXxUSD")
    assert m_loaded is not None and m_loaded["ob_mid_price"] == 145.355
    assert "0000000" not in repr(m_loaded["ob_mid_price"])

    # Microstructure cycle history migrates legacy SPCXXUSD -> SPCXxUSD
    m_in = {"SPCXXUSD": {"ob_imbalance": 0.54, "cvd_15m_usd": 1200.0}}
    h_in = {"SPCXXUSD": [{"ts": now_s - 420.0, "ob_imbalance": 0.48, "cvd_15m_usd": 400.0}]}
    m_out, h_out, dirty = evaluate_microstructure_cycle_deltas(m_in, h_in, now_ts=now_s)
    assert dirty is True
    assert list(m_out.keys()) == ["SPCXxUSD"]
    assert list(h_out.keys()) == ["SPCXxUSD"]
    assert m_out["SPCXxUSD"]["cycle_delta"]["ob_imbalance_delta"] == pytest.approx(0.06)

    # Full snapshot orchestrator: legacy pos:kraken:SPCXXUSD + adopted IPO cycle + partial AI SELL -> single SPCXxUSD + $17.34 realized PnL
    entry_ts_s = 1_795_003_935.8948
    sell_ts_ms = 1_795_054_452_963
    atomic_write_json(
        str(c_dir / "prices" / "cache_current_price.json"),
        {"items": {"SPCXxUSD": 145.355}, "fetchtime": {"SPCXxUSD": now_s - 2.0}},
    )
    atomic_write_json(
        str(c_dir / "prices" / "cache_24_price_SPCXxUSD.json"),
        {"items": {"SPCXxUSD": [[int((now_s - 600) * 1000), 144.0], [int((now_s - 2) * 1000), 145.355]]}},
    )
    atomic_write_json(
        str(c_dir / "state" / "venue_balances_state.json"),
        {
            "pos:kraken:SPCXXUSD": {
                "venue": "kraken",
                "symbol": "SPCXXUSD",
                "base": "SPCXx",
                "quote": "USD",
                "free_base": 10.22512,
                "free_quote": 500.0,
                "price": 145.355,
                "ts": now_s - 5.0,
            }
        },
    )
    atomic_write_json(
        str(c_dir / "orders" / "cache_trade_kraken.json"),
        {
            "items": {
                "SPCXXUSD": [
                    {
                        "orderId": "OXT5HX-TJHEI-JU7VJR",
                        "symbol": "SPCXXUSD",
                        "side": "SELL",
                        "status": "FILLED",
                        "executedQty": 5.52143,
                        "price": 144.89,
                        "timestamp": sell_ts_ms,
                    }
                ]
            }
        },
    )
    atomic_write_json(
        str(ws_dir / "statedb" / "bots" / "kraken" / ".state_SPCXxUSD.json"),
        {
            "cycle": 1,
            "qty": 10.22512,
            "cost": 1449.41076,
            "dca_buys": 0,
            "entry_price": 141.75,
            "last_buy_price": 141.75,
            "realized_net": 0.0,
            "entry_ts": entry_ts_s,
            "adopted": True,
        },
    )

    orch = MarketAndPortfolioSnapshotOrchestrator(start_sync=False)
    snap = orch.read_snapshot(str(c_dir), scope="crypto", now_ts=now_s)
    assert "SPCXxUSD" in snap.prices_and_trends and "SPCXXUSD" not in snap.prices_and_trends
    assert "SPCXxUSD" in snap.microstructure and "SPCXXUSD" not in snap.microstructure
    assert snap.microstructure["SPCXxUSD"]["ob_mid_price"] == 145.355
    pos_syms = [p["symbol"] for p in snap.portfolio_summary["tradable_positions"]]
    assert pos_syms == ["SPCXxUSD"]
    ro_map = snap.portfolio_summary["recent_orders"]
    assert "SPCXxUSD" in ro_map and "SPCXXUSD" not in ro_map
    assert ro_map["SPCXxUSD"]["lifo_realized_pnl_usd"] == pytest.approx(17.34)
    k_cyc = snap.portfolio_summary["kraken_cycles"]["SPCXxUSD"]
    assert k_cyc["realized_pnl_usd"] == pytest.approx(17.34)
    assert k_cyc["subcycle_realized_pnl_usd"] == pytest.approx(17.34)


def test_microstructure_history_retention_is_24h_time_based():
    """Retention derives to 24h from the executor cadence anchor; max_points=0 keeps it purely time-based."""
    from intelligence.macro_sentiment_ssot import resolve_derived_telemetry_intervals
    from state_stores.microstructure_cycle_history import _merge_symbol_history_series

    derived = resolve_derived_telemetry_intervals()
    assert derived["microstructure_history_retention_sec"] == pytest.approx(86400.0)  # 240 x 360s

    now = 1_800_000_000.0
    rows = [{"ts": now - i * 60.0, "v": i} for i in range(2000)]  # ~33h of 1-min cycles
    # No count cap (max_points=0): the 24h age window governs, keeping ~1440 points, not the old 90.
    kept = _merge_symbol_history_series([], rows, max_age_sec=86400.0, max_points=0, now_ts=now)
    assert len(kept) == 1441
    assert kept[0]["ts"] >= now - 86400.0
    # Legacy count cap still binds when explicitly requested.
    capped = _merge_symbol_history_series([], rows, max_age_sec=86400.0, max_points=90, now_ts=now)
    assert len(capped) == 90


def test_cycle_history_records_realized_liquidation_aggregates():
    """Per-cycle realized liquidation aggregates are persisted so the 24h history keeps the cascade trail."""
    from intelligence.sentiment.evaluators.microstructure_evaluator import evaluate_microstructure_cycle_deltas

    now = 1_800_000_000.0
    micro = {"BTCUSDC": {
        "ob_imbalance": 0.88, "cvd_15m_usd": -5_000_000.0, "whale_long_pct": 0.675,
        "oi_usd": 4_900_000_000.0, "taker_buy_sell_ratio": 0.84,
        "realized_liq_15m_long_usd": 2_400_000.0, "realized_liq_15m_short_usd": 600_000.0,
        "realized_liq_15m_events": 249,
    }}
    _, hist, dirty = evaluate_microstructure_cycle_deltas(micro, {}, now_ts=now)
    assert dirty is True
    rec = hist["BTCUSDC"][-1]
    assert rec["realized_liq_15m_long_usd"] == 2_400_000.0
    assert rec["realized_liq_15m_short_usd"] == 600_000.0
    assert rec["realized_liq_15m_events"] == 249


def test_live_cycle_avoids_start_ts_backdating_and_fast_microstructure_deltas(tmp_path, monkeypatch):
    """Verify live run_cycle(now=None) stamps real step wall-clock timestamps and update_venue_balances skips 24h/7d archive I/O."""
    from intelligence.macro import daemon_ssot as ds_mod
    from intelligence.sentiment.collectors import microstructure_collector as mc_mod
    from intelligence.macro_sentiment_ssot import load_microstructure_cycle_history
    from state_io import save_json_state

    ws_dir = tmp_path / "ws"
    cdir = ws_dir / "cachedb"
    (cdir / "telemetry").mkdir(parents=True)
    (cdir / "prices").mkdir(parents=True)
    (cdir / "state").mkdir(parents=True)

    t_now = 1_760_200_000.0
    save_json_state(
        str(cdir / "prices" / "cache_current_price.json"),
        {"items": {"BTCUSDC": 62000.0, "SPCXxUSD": 133.5}},
    )
    save_json_state(
        str(cdir / "telemetry" / "orderbook_depth_BTCUSDC.json"),
        {"symbol": "BTCUSDC", "mid_price": 62000.0, "imbalance_ratio": 0.61, "ts": t_now},
    )
    save_json_state(
        str(cdir / "telemetry" / "derivatives_telemetry_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "funding_rate": 0.00002,
            "open_interest_usd": 5_000_000_000.0,
            "perp_spot_basis_bps": -4.25,
            "ts": t_now,
        },
    )
    save_json_state(
        str(cdir / "telemetry" / "whale_snapshot_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "top_traders_long_pct": 0.65,
            "taker_buy_sell_ratio": 0.88,
            "taker_buy_vol_usd": 12_000_000.0,
            "taker_sell_vol_usd": 14_000_000.0,
            "open_interest_usd": 5_000_000_000.0,
            "ts": t_now,
        },
    )
    save_json_state(
        str(cdir / "telemetry" / "orderbook_depth_SPCXxUSD.json"),
        {"symbol": "SPCXxUSD", "mid_price": 133.5, "imbalance_ratio": 0.44, "ts": t_now},
    )

    # 1. update_venue_balances must load microstructure via fast local loader without touching 24h/7d archive series.
    def _forbid_archive_load(*_a, **_kw):
        raise AssertionError("update_venue_balances must not invoke heavy 24h/7d archive loading")

    monkeypatch.setattr(mc_mod, "load_symbol_price_series", _forbid_archive_load)
    monkeypatch.setattr(mc_mod, "enrich_24h_and_microstructure", _forbid_archive_load)

    col = GlobalTelemetryCollector(
        symbols=["BTCUSDC", "SPCXxUSD"],
        cache_dir=str(cdir),
        skip_news=True,
        orderbook_interval_sec=15.0,
        derivatives_interval_sec=30.0,
        whale_interval_sec=60.0,
        fear_greed_interval_sec=3600.0,
        breadth_interval_sec=3600.0,
        macro_benchmarks_interval_sec=3600.0,
    )
    assert col.update_venue_balances(force=True, now=t_now) is True
    hist = load_microstructure_cycle_history(str(cdir))
    assert "BTCUSDC" in hist and "SPCXxUSD" in hist
    btc_rec = hist["BTCUSDC"][-1]
    assert btc_rec["ob_imbalance"] == pytest.approx(0.61)
    assert btc_rec["cvd_15m_usd"] == pytest.approx(-2_000_000.0)
    assert btc_rec["perp_spot_basis_bps"] == pytest.approx(-4.25)
    assert hist["SPCXxUSD"][-1]["ob_imbalance"] == pytest.approx(0.44)

    # 2. Live run_cycle(now=None) stamps real step wall-clock timestamps instead of backdating to cycle start.
    clock = [t_now]

    def _live_now(val=None):
        return float(val) if val is not None else clock[0]

    monkeypatch.setattr(ds_mod, "resolve_now_ts", _live_now)
    monkeypatch.setattr("intelligence.globaltelemetry_collector.resolve_now_ts", _live_now)

    seen_active_ts = []
    liq_written_ts = []

    import threading as _th

    clock_lock = _th.Lock()

    def _fake_ob(sym):
        with clock_lock:
            seen_active_ts.append((sym, col._active_cycle_ts))
            clock[0] += 10.0
        return True

    def _fake_liq(force=False, now=None):
        with clock_lock:
            liq_written_ts.append((now, col._resolve_step_now(now), clock[0]))
            clock[0] += 2.0
        return True

    col.symbols = ["BTCUSDC", "ADAUSD"]
    col._explicit_symbols = True
    col._last_fear_greed_ts = t_now + 1000.0
    col._last_breadth_ts = t_now + 1000.0
    col._last_macro_benchmarks_ts = t_now + 1000.0
    col._last_macro_calendar_ts = t_now + 1000.0
    col._last_etf_flows_ts = t_now + 1000.0
    col._last_pretrade_caches_ts = t_now + 1000.0
    col._last_venue_balances_ts = t_now + 1000.0
    for net_step in ("update_fear_greed", "update_market_breadth", "update_macro_benchmarks", "update_macro_calendar",
                     "update_etf_flows", "update_onchain_flow", "update_long_horizon", "update_intraday_ohlc_archives"):
        monkeypatch.setattr(col, net_step, lambda *_a, **_kw: True)
    monkeypatch.setattr(col, "update_orderbook", _fake_ob)
    monkeypatch.setattr(col, "update_derivatives", lambda _s: True)
    monkeypatch.setattr(col, "update_whale", lambda _s: True)
    monkeypatch.setattr(col, "_active_liquidation_collectors", lambda: [object()])
    monkeypatch.setattr(col, "update_realized_liquidations", _fake_liq)

    hb_ts_log = []
    orig_write_hb = col.write_heartbeat
    monkeypatch.setattr(col, "write_heartbeat", lambda st: (hb_ts_log.append(st.get("ts")), orig_write_hb(st)))

    res_live = col.run_cycle(force=False)
    assert set(seen_active_ts) == {("BTCUSDC", None), ("ADAUSD", None)}
    assert len(seen_active_ts) == 2
    assert t_now + 10.0 <= col._last_orderbook_ts["BTCUSDC"] <= t_now + 20.0
    assert t_now + 10.0 <= col._last_orderbook_ts["ADAUSD"] <= t_now + 20.0
    assert liq_written_ts == [(None, None, t_now + 20.0)]
    assert col._last_realized_liq_ts == pytest.approx(t_now + 22.0)
    assert res_live["ts"] == pytest.approx(t_now + 22.0)
    assert hb_ts_log[0] == pytest.approx(t_now)
    assert hb_ts_log[-1] == pytest.approx(t_now + 22.0)
    assert len(hb_ts_log) in (3, 4)
    assert all(hb_ts_log[i] < hb_ts_log[i + 1] for i in range(len(hb_ts_log) - 1))

    # 3. Deterministic run_cycle(now=t_det) still pins _active_cycle_ts to t_det for replay/test reproducibility.
    t_det = t_now + 500.0
    seen_active_ts.clear()
    liq_written_ts.clear()
    res_det = col.run_cycle(force=True, now=t_det)
    assert seen_active_ts == [("BTCUSDC", t_det), ("ADAUSD", t_det)]
    assert col._last_orderbook_ts["BTCUSDC"] == pytest.approx(t_det)
    assert col._last_orderbook_ts["ADAUSD"] == pytest.approx(t_det)
    assert liq_written_ts == [(None, t_det, clock[0] - 2.0)]
    assert res_det["ts"] == pytest.approx(t_det)


def test_orderbook_shared_deadline_singleton_cache_isolation_and_pre_faza3_seams(tmp_path, monkeypatch):
    """Verify shared wall-clock timeout budget in OrderbookDepthCollector/MacroBenchmarks, cross-dir cache isolation, and Faza 3 SSOT primitives."""
    from botcore import resolve_remaining_timeout_sec
    from intelligence.external.collectors import orderbook_depth_collector as ob_mod
    from intelligence.sentiment.collectors import macro_telemetry_collector as mtc_mod
    from providers.ohlc_utils import resolve_yahoo_chart_market_state_and_price
    from state_io import save_json_state

    # 1. Shared deadline primitive (core/time_market.py)
    assert resolve_remaining_timeout_sec(None, 4.0) == pytest.approx(4.0)
    assert resolve_remaining_timeout_sec(100.0, 4.0, min_timeout=2.0, now_mono=90.0) == pytest.approx(4.0)
    assert resolve_remaining_timeout_sec(100.0, 4.0, min_timeout=2.0, now_mono=97.5) == pytest.approx(2.5)
    assert resolve_remaining_timeout_sec(100.0, 4.0, min_timeout=2.0, now_mono=98.5) is None
    assert resolve_remaining_timeout_sec(100.0, 4.0, min_timeout=0.0, now_mono=100.1) is None

    # 2. OrderbookDepthCollector skips slow auxiliary nSigFigs=3 & agg_spot_cvd when remaining budget drops below floor
    #    while still committing the primary Hyperliquid orderbook with post-fetch wall-clock ts.
    mono_clock = [1000.0]
    wall_clock = [1_795_400_000.0]
    monkeypatch.setattr(ob_mod.time, "monotonic", lambda: mono_clock[0])
    monkeypatch.setattr("core.time_market._time.monotonic", lambda: mono_clock[0])
    monkeypatch.setattr(ob_mod, "resolve_now_ts", lambda v=None: float(v) if v is not None else wall_clock[0])
    monkeypatch.setattr("intelligence.external.collectors.base_collector.resolve_now_ts", lambda v=None: float(v) if v is not None else wall_clock[0])

    ob_col = OrderbookDepthCollector(cache_dir=str(tmp_path / "ob_budget"), cache_ttl_sec=0.0, disk_ttl_sec=0.0, start_sync=True)
    calls_seen: list[tuple[str, float]] = []

    def _fake_fetch_json_dict(url, label, _sym, *, timeout=5.0, user_agent=""):
        calls_seen.append((label, float(timeout)))
        if label == "depth":
            mono_clock[0] += 5.5
            wall_clock[0] += 5.5
            # Narrow 20-level HL book (< +/-0.8% around mid=65.0) triggers nSigFigs extension
            return {
                "levels": [
                    [{"px": f"{64.99 - i * 0.01:.2f}", "sz": "100"} for i in range(20)],
                    [{"px": f"{65.01 + i * 0.01:.2f}", "sz": "100"} for i in range(20)],
                ]
            }
        if label == "depth_agg" and "nSigFigs=4" in url:
            mono_clock[0] += 5.1  # 10.6s elapsed out of 12.5s budget -> only 1.9s left (< 2.0s floor)
            wall_clock[0] += 5.1
            return {
                "levels": [
                    [{"px": "64.40", "sz": "250"}],
                    [{"px": "65.60", "sz": "250"}],
                ]
            }
        raise AssertionError(f"Unexpected auxiliary call after budget exhaustion: {label} {url}")

    monkeypatch.setattr(ob_col, "_fetch_json_dict", _fake_fetch_json_dict)
    snap_hl = ob_col.fetch("HYPEUSDC", allow_network=True)
    assert snap_hl is not None
    assert snap_hl.mid_price == pytest.approx(65.0)
    # nSigFigs=4 ran with remaining budget (min(4.0, 7.0) == 4.0), nSigFigs=3 and spot CVD were skipped cleanly
    assert [lbl for lbl, _ in calls_seen] == ["depth", "depth_agg"]
    assert calls_seen[1][1] == pytest.approx(4.0)
    # Post-fetch live timestamp was stamped after HTTP latency (not backdated to pre-fetch start)
    assert snap_hl.ts == pytest.approx(1_795_400_010.6)

    # 2b. When spot_cvd succeeds but leaves < 2.5s budget, agg_spot_cvd is skipped without dropping local spot_cvd or primary book
    ob_cvd = OrderbookDepthCollector(cache_dir=str(tmp_path / "ob_agg_skip"), cache_ttl_sec=0.0, disk_ttl_sec=0.0, start_sync=True)
    cvd_urls_seen: list[str] = []
    mono_clock[0] = 2000.0
    wall_clock[0] = 1_795_400_050.0

    def _fake_spot_cvd_payload(url, _body):
        cvd_urls_seen.append(url)
        mono_clock[0] += 10.2  # Leaves 2.3s < 2.5s _AGG_CVD_MIN_BUDGET_SEC -> agg_spot_cvd must skip
        wall_clock[0] += 10.2
        return [
            [1_795_399_200_000, "100", "101", "99", "100.5", "500", 1_795_399_260_000, "50000", 10, "350", "35000", "0"]
        ]

    monkeypatch.setattr(ob_cvd, "_fetch_spot_cvd_payload", _fake_spot_cvd_payload)
    local_cvd = ob_cvd._resolve_real_spot_cvd_15m(
        "TAOUSDC",
        venue="binance",
        now=wall_clock[0],
        deadline_mono=mono_clock[0] + ob_cvd._FETCH_DEADLINE_SEC,
    )
    assert local_cvd is not None and local_cvd > 0.0
    assert len(cvd_urls_seen) == 1  # Local spot CVD ran; agg_spot_cvd was cleanly skipped under tight budget
    assert ("binance", "TAOUSDC") not in ob_cvd._agg_spot_cvd_memo

    # 3. _DiskBackedSymbolCollector clears in-memory cache automatically when MPTRADE_CACHEDB_DIR changes
    dir_a = tmp_path / "cache_a"
    dir_b = tmp_path / "cache_b"
    dir_a.mkdir()
    dir_b.mkdir()
    t_base = 1_795_400_100.0
    save_json_state(
        str(dir_a / "orderbook_depth_BTCUSDC.json"),
        {"symbol": "BTCUSDC", "mid_price": 71000.0, "best_bid": 70999.0, "best_ask": 71001.0, "bid_depth_usd": 5e5, "ask_depth_usd": 5e5, "imbalance_ratio": 0.5, "ts": t_base},
    )
    save_json_state(
        str(dir_b / "orderbook_depth_BTCUSDC.json"),
        {"symbol": "BTCUSDC", "mid_price": 62000.0, "best_bid": 61999.0, "best_ask": 62001.0, "bid_depth_usd": 5e5, "ask_depth_usd": 5e5, "imbalance_ratio": 0.5, "ts": t_base - 5.0},
    )
    monkeypatch.setenv("MPTRADE_CACHEDB_DIR", str(dir_a))
    iso_col = OrderbookDepthCollector(cache_dir="cachedb", cache_ttl_sec=60.0, disk_ttl_sec=120.0, start_sync=False)
    s_a = iso_col.fetch("BTCUSDC", allow_network=False, now=t_base + 1.0)
    assert s_a is not None and s_a.mid_price == pytest.approx(71000.0)
    monkeypatch.setenv("MPTRADE_CACHEDB_DIR", str(dir_b))
    s_b = iso_col.fetch("BTCUSDC", allow_network=False, now=t_base + 1.0)
    assert s_b is not None and s_b.mid_price == pytest.approx(62000.0)

    # 4. Pre-Faza-3 SSOT seams: Yahoo extended-hours price/state resolver & MacroTelemetryCollectorBase fresh cache guard
    st_pre, px_pre, ext_pre = resolve_yahoo_chart_market_state_and_price(
        {"marketState": "PRE", "regularMarketPrice": 150.0, "preMarketPrice": 154.5, "postMarketPrice": 148.0},
        now_ts=t_base,
    )
    assert (st_pre, px_pre, ext_pre) == ("PRE", 154.5, 154.5)

    st_post, px_post, ext_post = resolve_yahoo_chart_market_state_and_price(
        {"marketState": "POST", "regularMarketPrice": 150.0, "preMarketPrice": 154.5, "postMarketPrice": 147.25},
        now_ts=t_base,
    )
    assert (st_post, px_post, ext_post) == ("POST", 147.25, 147.25)

    st_inf, px_inf, ext_inf = resolve_yahoo_chart_market_state_and_price(
        {
            "hasPrePostMarketData": True,
            "regularMarketPrice": 200.0,
            "regularMarketTime": t_base - 1200.0,
            "currentTradingPeriod": {
                "pre": {"start": t_base - 30000.0, "end": t_base - 15000.0},
                "regular": {"start": t_base - 15000.0, "end": t_base - 1200.0},
                "post": {"start": t_base - 1200.0, "end": t_base + 3600.0},
            },
        },
        pts=[(t_base - 1500.0, 200.0), (t_base - 60.0, 205.5)],
        now_ts=t_base,
    )
    assert (st_inf, px_inf, ext_inf) == ("POST", 205.5, 205.5)

    # MacroTelemetryCollectorBase._read_fresh_cached_snapshot honors skip_if_fresh_sec & health predicate
    mb_col = MacroBenchmarksSnapshotCollector(start_sync=False)
    cal_dir = tmp_path / "macro_cal_guard"
    cal_dir.mkdir()
    save_json_state(str(cal_dir / "macro_calendar_collect.json"), {"ts": t_base - 300.0, "events_ok": True, "earnings_ok": False})
    prev_unhealthy, is_fresh_bad = mb_col._read_fresh_cached_snapshot(
        str(cal_dir),
        "macro_calendar_files",
        "macro_calendar_collect.json",
        now_ts=t_base,
        skip_if_fresh_sec=1800.0,
        is_healthy_fn=lambda d: bool(d.get("events_ok") and d.get("earnings_ok")),
    )
    assert prev_unhealthy is not None and is_fresh_bad is False
    save_json_state(str(cal_dir / "macro_calendar_collect.json"), {"ts": t_base - 300.0, "events_ok": True, "earnings_ok": True})
    prev_ok, is_fresh_ok = mb_col._read_fresh_cached_snapshot(
        str(cal_dir),
        "macro_calendar_files",
        "macro_calendar_collect.json",
        now_ts=t_base,
        skip_if_fresh_sec=1800.0,
        is_healthy_fn=lambda d: bool(d.get("events_ok") and d.get("earnings_ok")),
    )
    assert prev_ok is not None and is_fresh_ok is True
    assert hasattr(mtc_mod.MacroBenchmarksSnapshotCollector, "_FETCH_DEADLINE_SEC")


def test_step_external_symbols_cadence_first_and_slow_task_interleave(tmp_path, monkeypatch):
    """Verify tier-first ob->deriv->whale sweep and fast ob/deriv interleave after slow scheduled tasks."""
    import intelligence.globaltelemetry_collector as gtc_mod

    col = GlobalTelemetryCollector(
        symbols=["BTCUSDC", "TAOUSD"],
        cache_dir=str(tmp_path),
        orderbook_interval_sec=15.0,
        derivatives_interval_sec=30.0,
        whale_interval_sec=60.0,
        skip_news=True,
        skip_external=False,
    )
    order_log = []
    monkeypatch.setattr(col, "update_orderbook", lambda s: (order_log.append(("ob", s)), True)[1])
    monkeypatch.setattr(col, "update_derivatives", lambda s: (order_log.append(("deriv", s)), True)[1])
    monkeypatch.setattr(col, "update_whale", lambda s: (order_log.append(("whale", s)), True)[1])

    # 1. Cadence-first sweep updates all orderbooks before any derivatives or whales
    res = col._new_external_cycle_results(1000.0)
    col._step_external_symbols(1000.0, True, res, bounded=False)
    assert order_log == [
        ("ob", "BTCUSDC"), ("ob", "TAOUSD"),
        ("deriv", "BTCUSDC"), ("deriv", "TAOUSD"),
        ("whale", "BTCUSDC"), ("whale", "TAOUSD"),
    ]
    assert res["orderbook_updated"] == 2 and res["derivatives_updated"] == 2 and res["whale_updated"] == 2

    # 2. Tier filter runs only requested fast tiers
    order_log.clear()
    res_fast = col._new_external_cycle_results(1020.0)
    col._step_external_symbols(1020.0, False, res_fast, bounded=False, tiers=("ob", "deriv"))
    assert order_log == [("ob", "BTCUSDC"), ("ob", "TAOUSD")]

    # 3. Live steady-state run_cycle interleaves ("ob", "deriv") after a slow (>=3s) scheduled task
    step_calls = []
    monkeypatch.setattr(col, "_step_external_symbols", lambda *a, **kw: step_calls.append(kw.get("tiers")))
    mono_vals = iter([100.0, 108.0] + [110.0] * 30)
    monkeypatch.setattr(gtc_mod.time, "monotonic", lambda: next(mono_vals, 110.0))
    for attr in ("update_fear_greed", "update_market_breadth", "update_macro_benchmarks", "update_macro_calendar",
                 "update_etf_flows", "update_onchain_flow", "update_long_horizon", "update_intraday_ohlc_archives",
                 "update_pretrade_caches", "update_venue_balances"):
        monkeypatch.setattr(col, attr, lambda *_a, **_kw: True)
    col.run_cycle(force=False, now=None)
    assert step_calls[0] is None
    assert ("ob", "deriv") in step_calls[1:]


def test_parallel_live_tier_poll_equity_bars_reuse_and_disabled_pretrade_skip(tmp_path, monkeypatch):
    """Verify concurrent live-clock tier polling, decoupled equity L1/bars TTL, and disabled-symbol skip in pretrade refresh."""
    import threading
    from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
    import intelligence.sentiment.collectors.pretrade_telemetry_collector as ptc_mod

    # 1. Parallel live-clock sweep executes multiple due symbols concurrently and records all outcomes cleanly
    col = GlobalTelemetryCollector(
        symbols=["BTCUSDC", "ETHUSDC", "SOLUSDC", "AMD_US_EQ"],
        cache_dir=str(tmp_path),
        orderbook_interval_sec=15.0,
        derivatives_interval_sec=30.0,
        whale_interval_sec=60.0,
        skip_news=True,
        skip_external=False,
    )
    barrier = threading.Barrier(4, timeout=3.0)
    seen_syms: set[str] = set()
    seen_lock = threading.Lock()
    hb_count = [0]

    def _par_ob(sym: str) -> bool:
        barrier.wait()
        with seen_lock:
            seen_syms.add(sym)
        return True

    monkeypatch.setattr(col, "update_orderbook", _par_ob)
    monkeypatch.setattr(col, "_run_step_bounded", lambda fn, sym, **_kw: fn(sym))
    res_par = col._new_external_cycle_results(time.time())
    col._step_external_symbols(
        time.time(),
        True,
        res_par,
        bounded=True,
        live_clock=True,
        tiers=("ob",),
        on_symbol_done=lambda: hb_count.__setitem__(0, hb_count[0] + 1),
    )
    assert seen_syms == {"BTCUSDC", "ETHUSDC", "SOLUSDC", "AMD_US_EQ"}
    assert res_par["orderbook_updated"] == 4
    assert hb_count[0] == 4

    # 2. Equity L1 quote refreshes after ~12s while Yahoo 5d/5m bars are reused for 60s
    ob_col = OrderbookDepthCollector(cache_dir=str(tmp_path), start_sync=True)
    ob_col._EQUITY_CTX_MEMO.pop("AMD", None)
    ob_col._EQUITY_OPTIONS_MEMO.pop("AMD", None)
    ob_col._EQUITY_NO_OPTIONS_TS.pop("AMD", None)
    http_calls = []

    def _fake_fetch_json(url, label, lookup_sym, **_kw):
        http_calls.append(label)
        if label == "nasdaq_quote":
            px = "410.50" if http_calls.count("nasdaq_quote") == 1 else "411.25"
            return {"data": {"primaryData": {"lastSalePrice": f"${px}", "bidPrice": f"${px}", "askPrice": f"${px}", "bidSize": "100", "askSize": "100", "volume": "1000000"}}}
        if label == "yahoo_chart_5m":
            return {
                "chart": {
                    "result": [{
                        "meta": {"regularMarketPrice": 410.50, "marketState": "REGULAR"},
                        "timestamp": [1_795_540_000, 1_795_540_300],
                        "indicators": {"quote": [{"open": [410.0, 410.2], "high": [411.0, 411.1], "low": [409.5, 410.0], "close": [410.2, 410.5], "volume": [50000, 60000]}]},
                    }]
                }
            }
        return {}

    monkeypatch.setattr(ob_col, "_fetch_json_dict", _fake_fetch_json)
    monkeypatch.setattr("intelligence.external.collectors.base_collector.resolve_symbol_market_session", lambda _s, _n: "REGULAR")
    t0 = 1_795_540_500.0
    ctx1 = ob_col._fetch_equity_market_context("AMD_US_EQ", t0, include_options=False)
    assert ctx1 is not None and ctx1["last_price"] == pytest.approx(410.50)
    assert http_calls == ["nasdaq_quote", "yahoo_chart_5m"]
    # 20s later (> 12s L1 TTL, < 60s bars TTL): refreshes Nasdaq L1 without hitting Yahoo 5m bars again
    ctx2 = ob_col._fetch_equity_market_context("AMD_US_EQ", t0 + 20.0, include_options=False)
    assert ctx2 is not None and ctx2["last_price"] == pytest.approx(411.25)
    assert len(ctx2["bars"]) == 2
    assert http_calls == ["nasdaq_quote", "yahoo_chart_5m", "nasdaq_quote"]

    # 3. _ensure_fresh_pretrade_microstructure skips disabled registry symbols (TAOUSD/ADAUSD) even if old disk files exist
    tel_dir = tmp_path / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    for sym_f in ("TAOUSDC", "TAOUSD", "ADAUSD"):
        (tel_dir / f"orderbook_depth_{sym_f}.json").write_text("{}", encoding="utf-8")
    refreshed_syms = []
    monkeypatch.setattr(ptc_mod, "ensure_fresh_symbol_microstructure", lambda _cd, s, **_kw: (refreshed_syms.append(s), True)[1])
    monkeypatch.setattr(ptc_mod, "is_live_network_backfill_enabled", lambda: True)
    monkeypatch.setattr(ptc_mod, "disabled_registry_symbols", lambda: frozenset({"TAOUSD", "ADAUSD"}))
    ok_ref = ptc_mod._ensure_fresh_pretrade_microstructure(
        str(tmp_path), "TAOUSDC", ["TAOUSDC", "TAOUSD", "ADAUSD"], True, False, ptc_mod._default_read_json_cached, allow_network=True
    )
    assert ok_ref is True
    assert refreshed_syms == ["TAOUSDC"]


def test_per_venue_concurrency_caps_orderbook_thread_safety_and_pretrade_btc_dedup(tmp_path, monkeypatch):
    """Verify per-venue semaphores cap concurrent US equity REST calls at <=2, OrderbookDepthCollector memos stay thread-safe, and update_pretrade_caches deduplicates BTCUSDC."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
    from intelligence.macro.daemon_ssot import interleave_items_by_venue, resolve_telemetry_venue_bucket
    import intelligence.sentiment.collectors.pretrade_telemetry_collector as ptc_mod

    # 1. Round-robin venue interleaving spreads adjacent equities/venues so worker pools do not hammer one provider
    mixed = ["BTCUSDC", "ETHUSDC", "SOLUSDC", "SPCX_US_EQ", "NVDA_US_EQ", "RGNT_US_EQ", "SPCXxUSD"]
    interleaved = interleave_items_by_venue(mixed, resolve_telemetry_venue_bucket)
    assert len(interleaved) == len(mixed)
    assert set(interleaved) == set(mixed)
    assert resolve_telemetry_venue_bucket(interleaved[0]) != resolve_telemetry_venue_bucket(interleaved[1])

    # 2. Five adjacent US equities run in live parallel sweep must NEVER exceed 2 simultaneous in-flight calls
    eq_syms = ["SPCX_US_EQ", "NVDA_US_EQ", "RGNT_US_EQ", "ANT_US_EQ", "AMD_US_EQ"]
    col = GlobalTelemetryCollector(
        symbols=eq_syms,
        cache_dir=str(tmp_path),
        orderbook_interval_sec=15.0,
        skip_news=True,
        skip_external=False,
    )
    in_flight = [0]
    max_in_flight = [0]
    cnt_lock = threading.Lock()

    def _slow_eq_ob(_sym: str) -> bool:
        with cnt_lock:
            in_flight[0] += 1
            max_in_flight[0] = max(max_in_flight[0], in_flight[0])
        time.sleep(0.05)
        with cnt_lock:
            in_flight[0] -= 1
        return True

    monkeypatch.setattr(col, "update_orderbook", _slow_eq_ob)
    monkeypatch.setattr(col, "_run_step_bounded", lambda fn, sym, **_kw: fn(sym))
    res_eq = col._new_external_cycle_results(time.time())
    col._step_external_symbols(time.time(), True, res_eq, bounded=True, live_clock=True, tiers=("ob",))
    assert res_eq["orderbook_updated"] == 5
    assert max_in_flight[0] == 2

    # 3. OrderbookDepthCollector internal memo dicts withstand concurrent reads/writes/evictions across 8 threads
    ob_col = OrderbookDepthCollector(cache_dir=str(tmp_path), start_sync=True)
    monkeypatch.setattr(
        ob_col,
        "_fetch_spot_cvd_payload",
        lambda url, _body, timeout=3.5: [{"q": "10", "p": "100", "m": False, "T": int(time.time() * 1000)}],
    )
    errors = []

    def _stress_worker(idx: int) -> None:
        try:
            for j in range(25):
                sym_s = f"SYM{idx}_{j}USDC"
                with ob_col._get_ob_state_lock():
                    ob_col._preferred_url[sym_s] = f"https://api.binance.com/api/v3/depth?symbol={sym_s}"
                    ob_col._unlisted_xstock_until[sym_s] = 12345.0
                ob_col._resolve_real_spot_cvd_15m(sym_s, venue="binance", now=time.time() + j)
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_stress_worker, range(8)))
    assert errors == []

    # 4. update_pretrade_caches deduplicates shared BTCUSDC anchor across concurrent crypto workers
    tel_dir = tmp_path / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    for s_f in ("BTCUSDC", "ETHUSDC", "SOLUSDC", "ADAUSDC", "ARBUSDC"):
        (tel_dir / f"orderbook_depth_{s_f}.json").write_text("{}", encoding="utf-8")
    calls_list: list[str] = []
    calls_lock = threading.Lock()

    def _track_fresh(_cd: str, s: str, **_kw):
        time.sleep(0.02)
        with calls_lock:
            calls_list.append(s)
        return True

    monkeypatch.setattr(ptc_mod, "ensure_fresh_symbol_microstructure", _track_fresh)
    monkeypatch.setattr(ptc_mod, "is_live_network_backfill_enabled", lambda: True)
    monkeypatch.setattr(ptc_mod, "disabled_registry_symbols", lambda: frozenset())
    monkeypatch.setattr(ptc_mod, "load_stitched_24h_ohlc_points", lambda *_a, **_kw: [])
    col_pt = GlobalTelemetryCollector(
        symbols=["ETHUSDC", "SOLUSDC", "ADAUSDC", "ARBUSDC"],
        cache_dir=str(tmp_path),
        skip_news=True,
        skip_external=True,
    )
    assert col_pt.update_pretrade_caches() is True
    assert calls_list.count("BTCUSDC") == 1
    assert set(calls_list) >= {"ETHUSDC", "SOLUSDC", "ADAUSDC", "ARBUSDC", "BTCUSDC"}


def test_step_external_symbols_anti_starvation_refreshes_ob_during_slow_whale(tmp_path, monkeypatch):
    """Verify a slow whale tier exceeding orderbook_interval_sec triggers an interleaved ob refresh."""
    from intelligence.macro import daemon_ssot as ds_mod

    clock = [10_000.0]
    monkeypatch.setattr(ds_mod, "resolve_now_ts", lambda _now=None: clock[0])

    col = GlobalTelemetryCollector(
        symbols=["BTCUSDC", "ETHUSDC"],
        cache_dir=str(tmp_path),
        orderbook_interval_sec=15.0,
        derivatives_interval_sec=60.0,
        whale_interval_sec=60.0,
        skip_news=True,
    )
    events: list[tuple[str, str, float]] = []

    def _fake_ob(sym: str) -> bool:
        events.append(("ob", sym, clock[0]))
        return True

    def _fake_deriv(sym: str) -> bool:
        events.append(("deriv", sym, clock[0]))
        return True

    def _fake_whale(sym: str) -> bool:
        events.append(("whale", sym, clock[0]))
        if sym == "BTCUSDC":
            # Simulate an 18s slow whale fetch exceeding orderbook_interval_sec=15s
            clock[0] += 18.0
        return True

    monkeypatch.setattr(col, "update_orderbook", _fake_ob)
    monkeypatch.setattr(col, "update_derivatives", _fake_deriv)
    monkeypatch.setattr(col, "update_whale", _fake_whale)

    results = col._new_external_cycle_results(clock[0])
    col._step_external_symbols(clock[0], force=False, results=results, bounded=False, live_clock=True)

    # Initial ob (2) + anti-starvation interleaved ob refresh after slow BTCUSDC whale (2) = 4
    assert results["orderbook_updated"] == 4
    assert results["derivatives_updated"] == 2
    assert results["whale_updated"] == 2
    # Confirm the anti-starvation ob refresh ran BEFORE ETHUSDC whale
    eth_whale_idx = next(i for i, e in enumerate(events) if e[0] == "whale" and e[1] == "ETHUSDC")
    ob_events_before_eth_whale = [e for e in events[:eth_whale_idx] if e[0] == "ob"]
    assert len(ob_events_before_eth_whale) == 4


def test_prune_disabled_symbol_telemetry_files_removes_only_disabled_orphans(tmp_path, monkeypatch):
    """Verify startup cleanup removes stale telemetry files for disabled symbols without touching active or non-telemetry files."""
    import intelligence.globaltelemetry_collector as gtc_mod

    cache_dir = tmp_path / "cachedb"
    tel_dir = cache_dir / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    for pref in ("orderbook_depth", "derivatives_telemetry", "whale_snapshot"):
        (tel_dir / f"{pref}_ADAUSD.json").write_text("{}", encoding="utf-8")
        (tel_dir / f"{pref}_TAOUSD.json").write_text("{}", encoding="utf-8")
        (tel_dir / f"{pref}_BTCUSDC.json").write_text("{}", encoding="utf-8")
    (tel_dir / "orderbook_depth_ANTxUSD.json").write_text("{}", encoding="utf-8")
    (tel_dir / "orderbook_depth_ADAUSD.json.previous").write_text("{}", encoding="utf-8")
    keep_non_tel = cache_dir / "cache_current_price.json"
    keep_non_tel.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(gtc_mod, "disabled_registry_symbols", lambda *_a, **_kw: frozenset({"ADAUSD", "TAOUSD", "ANTXUSD"}))
    col = GlobalTelemetryCollector(symbols=["BTCUSDC"], cache_dir=str(cache_dir), skip_news=True)
    removed = col.prune_disabled_symbol_telemetry_files()
    assert removed == 8
    for pref in ("orderbook_depth", "derivatives_telemetry", "whale_snapshot"):
        assert not (tel_dir / f"{pref}_ADAUSD.json").exists()
        assert not (tel_dir / f"{pref}_TAOUSD.json").exists()
        assert (tel_dir / f"{pref}_BTCUSDC.json").exists()
    assert not (tel_dir / "orderbook_depth_ANTxUSD.json").exists()
    assert not (tel_dir / "orderbook_depth_ADAUSD.json.previous").exists()
    assert keep_non_tel.exists()


def test_globaltelemetry_ephemeral_heartbeat_and_macro_skip_fsync(tmp_path, monkeypatch):
    """Verify GlobalTelemetryCollector writes ephemeral heartbeat, fear_greed, and market_breadth without fsync."""
    from types import SimpleNamespace

    fsync_calls: list[int] = []
    monkeypatch.setattr(os, "fsync", lambda fd: fsync_calls.append(fd))

    col = GlobalTelemetryCollector(symbols=["BTCUSDC"], cache_dir=str(tmp_path), skip_news=True)
    col.write_heartbeat({"status": "alive", "ts": 1_760_000_000.0})
    assert fsync_calls == []
    assert os.path.isfile(col.heartbeat_path)

    fg_snap = SimpleNamespace(
        value=42,
        classification="Fear",
        historical_values=[40, 42],
        trend_7d_change=2,
        is_extreme_fear=False,
        is_extreme_greed=False,
        timestamp=1_760_000_000.0,
    )
    monkeypatch.setattr(col, "_fetch_fresh_collector_snapshot", lambda _c, **_kw: (fg_snap, 1_760_000_000.0))
    assert col.update_fear_greed(force=True, now=1_760_000_000.0) is True
    assert fsync_calls == []


def test_ai_impulse_wakeup_host_guard_blocks_non_executor_hosts_and_disabled_trade(tmp_path, monkeypatch):
    """Fail-closed guard prevents DEV/WSL telemetry hosts from spawning live auto_cryptotrade_executor runs."""
    from types import SimpleNamespace
    import intelligence.globaltelemetry_collector as gtc_mod

    # 1. Crontab parser recognizes only active uncommented auto_cryptotrade_executor entries.
    assert gtc_mod._crontab_has_active_crypto_executor("") is False
    assert gtc_mod._crontab_has_active_crypto_executor(
        "# */6 * * * * cd $HOME/mptrade && autonomous_ai_reconciler.py --topic-key auto_cryptotrade_executor\n"
    ) is False
    assert gtc_mod._crontab_has_active_crypto_executor(
        "*/2 * * * * cd $HOME/mptrade && ./offline/runners/run_dev_regression.sh watch\n"
    ) is False
    assert gtc_mod._crontab_has_active_crypto_executor(
        "*/6 * * * * cd $HOME/mptrade && /usr/bin/flock -n logs/.auto_cryptotrade_executor.lock "
        "/usr/bin/timeout 780 ./orchestratorOS/run_python.sh orchestratorOS/supervisor/autonomous_ai_reconciler.py "
        "--topic-key auto_cryptotrade_executor >> logs/auto_trade_executor.log 2>&1\n"
    ) is True

    # 2. _host_schedules_crypto_executor_cron fails closed on missing/empty crontab and caches result.
    gtc_mod._CRON_SCHEDULE_CACHE.update({"ts": 0.0, "scheduled": False})
    monkeypatch.setattr(
        gtc_mod.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="", stderr="no crontab"),
    )
    assert gtc_mod._host_schedules_crypto_executor_cron(now_ts=1_795_500_000.0) is False

    # 3. Full wakeup gate blocks when TRADE_ENABLED=false OR host has no active executor cron (WSL/DEV),
    #    even if AI_IMPULSE_TRIGGER_ENABLED=true and a kinematic shock is present.
    cdb = tmp_path / "cachedb"
    cdb.mkdir(parents=True, exist_ok=True)
    popen_calls = []
    popen_kwargs = []
    monkeypatch.setattr(
        gtc_mod.subprocess,
        "Popen",
        lambda cmd, **kw: (popen_calls.append(cmd), popen_kwargs.append(kw)) and SimpleNamespace(pid=42),
    )
    monkeypatch.setattr(gtc_mod.os.path, "isfile", lambda _p: True)
    monkeypatch.setattr(gtc_mod, "evaluate_kinematic_impulse_symbols", lambda *_a, **_k: ["HYPEUSDC"])
    monkeypatch.setattr(gtc_mod, "_filter_actionable_impulse_symbols", lambda syms, *_a, **_k: list(syms))

    gtc = gtc_mod.GlobalTelemetryCollector(cache_dir=str(cdb), symbols=["HYPEUSDC"], skip_news=True, skip_external=True)
    mid_ts = 1_795_500_000.0 - (1_795_500_000.0 % 360.0) + 120.0

    # Non-executor host (DEV / WSL): blocked even when AI_IMPULSE_TRIGGER_ENABLED=true and TRADE_ENABLED=true
    monkeypatch.setenv("AI_IMPULSE_TRIGGER_ENABLED", "true")
    monkeypatch.setenv("AI_IMPULSE_REQUIRE_ACTIVE_CRON", "true")
    monkeypatch.setattr(gtc_mod, "is_trade_enabled", lambda: True)
    monkeypatch.setattr(gtc_mod, "_host_schedules_crypto_executor_cron", lambda **_kw: False)
    assert gtc.maybe_trigger_kinematic_ai_wakeup(now=mid_ts) is None
    assert popen_calls == []

    # TRADE_ENABLED=false: blocked even if host crontab schedules auto_cryptotrade_executor
    monkeypatch.setattr(gtc_mod, "is_trade_enabled", lambda: False)
    monkeypatch.setattr(gtc_mod, "_host_schedules_crypto_executor_cron", lambda **_kw: True)
    assert gtc.maybe_trigger_kinematic_ai_wakeup(now=mid_ts) is None
    assert popen_calls == []

    # All 3 gates satisfied (PROD): allowed and spawns wakeup
    monkeypatch.setattr(gtc_mod, "is_trade_enabled", lambda: True)
    monkeypatch.setenv("MPTRADE_ORCHESTRATED", "1")
    assert gtc.maybe_trigger_kinematic_ai_wakeup(now=mid_ts) == ["HYPEUSDC"]
    assert len(popen_calls) == 1
    # The wakeup child logs to a file. With the fleet collector's orchestrated flag inherited it printed its
    # notifications there as orchestrator intents and nothing delivered them (21 trade pushes lost, 10-15 Dec 2026).
    child_env = popen_kwargs[0]["env"]
    assert "MPTRADE_ORCHESTRATED" not in child_env
    assert child_env["PATH"] == os.environ["PATH"]


def test_kinematic_impulse_vol_scaling_and_tokenized_equity_exclusion():
    """Verify kinematic impulse thresholds scale with realized ATR/vol_1h and exclude tokenized xStocks."""
    import intelligence.globaltelemetry_collector as gtc_mod
    from orchestratorOS.supervisor.crypto_executor_delta_gate import _collect_delta_gate_atr_15m

    shocked = gtc_mod.evaluate_kinematic_impulse_symbols(
        {
            # Tokenized xStock (SELL-only multi-day equity) must NEVER trigger mid-cycle crypto impulse wakeups
            "SPCXxUSD": {"chg_3m_pct": 1.80, "chg_5m_pct": 2.40, "vel_90s_pct_min": 0.90},
            "ANTxUSD": {"chg_3m_pct": -1.60, "vel_90s_pct_min": -0.80},
            # Calm major (vol_1h=0.44% -> atr_15m=0.22% <= 0.35% -> vol_scale=1.0): keeps baseline 0.55% 3m sensitivity
            "BTCUSDC": {"vol_1h_pct": 0.44, "chg_3m_pct": 0.60},
            # High-vol alt (vol_1h=1.40% -> atr_15m=0.70% -> vol_scale=2.0 -> 3m floor 1.10%): 0.75% chop suppressed
            "ARBUSDC": {"vol_1h_pct": 1.40, "chg_3m_pct": 0.75, "chg_5m_pct": 0.95, "vel_90s_pct_min": 0.45},
            # High-vol alt with explicit atr_15m_pct=0.70 experiencing genuine 1.25% 3m shock: wakes cleanly
            "HYPEUSDC": {"atr_15m_pct": 0.70, "chg_3m_pct": -1.25},
        }
    )
    assert shocked == ["BTCUSDC", "HYPEUSDC"]

    # Delta-Gate ATR collector symmetrically falls back to vol_1h_pct * 0.5 when atr_15m_pct is absent
    atr_map = _collect_delta_gate_atr_15m(
        {
            "BTCUSDC": {"atr_15m_pct": 0.42, "vol_1h_pct": 1.00},
            "ARBUSDC": {"vol_1h_pct": 1.40},
        }
    )
    assert atr_map["BTCUSDC"] == pytest.approx(0.42)
    assert atr_map["ARBUSDC"] == pytest.approx(0.70)


def test_pass6_carryover_per_sibling_expiry_partial_retry_and_short_trends_min(tmp_path, monkeypatch):
    """Pass 6 invariants: fresh siblings never rejuvenate stale carried-over Deribit/calendar/ETF legs,
    partial calendar/ETF updates return False so GlobalTelemetryCollector retries, and short_trends uses min."""
    import json
    import intelligence.globaltelemetry_collector as gtc_mod
    import intelligence.sentiment.collectors.macro_telemetry_collector as mtc_mod
    from state_io import save_json_state

    t0 = 1_795_900_000.0
    cdir = tmp_path / "cachedb"
    macro_dir = cdir / "macro"
    macro_dir.mkdir(parents=True)

    # 1. Deribit per-currency carryover: fresh BTC MUST NOT rejuvenate failing ETH past 3600s
    (macro_dir / "macro_benchmarks_collect.json").write_text(
        json.dumps(
            {
                "ts": t0,
                "deribit_ts": t0,
                "btc_deribit_ts": t0,
                "eth_deribit_ts": t0,
                "items": {"SPY": {"symbol": "SPY", "price": 690.0, "chg_24h_pct": 0.1}},
                "btc_dvol": 55.0,
                "eth_dvol": 65.0,
            }
        ),
        encoding="utf-8",
    )

    def _btc_only_deribit_fetch(url, timeout=3.0, headers=None):
        if "yahoo" in url:
            return {
                "chart": {
                    "result": [
                        {
                            "meta": {"regularMarketPrice": 691.0, "previousClose": 690.0, "marketState": "REGULAR"},
                            "timestamp": [int(t0), int(t0 + 1800)],
                            "indicators": {"quote": [{"close": [690.0, 691.0]}]},
                        }
                    ]
                }
            }
        if "currency=BTC" in url and "volatility_index" in url:
            return {"result": {"data": [[int((t0 + 1800) * 1000), 56.0, 57.0, 55.0, 56.5]]}}
        raise RuntimeError("ETH unavailable")

    monkeypatch.setattr(mtc_mod, "fetch_public_json", _btc_only_deribit_fetch)
    snap_mid = mtc_mod.MacroBenchmarksSnapshotCollector().collect(str(cdir), now_ts=t0 + 1800.0, persist=True)
    assert snap_mid is not None
    assert snap_mid["btc_dvol"] == 56.5 and snap_mid["eth_dvol"] == 65.0
    assert snap_mid["btc_deribit_ts"] == pytest.approx(t0 + 1800.0)
    assert snap_mid["eth_deribit_ts"] == pytest.approx(t0)
    assert snap_mid["deribit_ts"] == pytest.approx(t0)

    # At t0 + 4000s (>3600s since ETH's true t0, <3600s since BTC's t0+1800s), ETH MUST expire even though BTC succeeded!
    snap_late = mtc_mod.MacroBenchmarksSnapshotCollector().collect(str(cdir), now_ts=t0 + 4000.0, persist=True)
    assert snap_late is not None
    assert snap_late["btc_dvol"] == 56.5
    assert "eth_dvol" not in snap_late
    assert snap_late["deribit_ts"] == pytest.approx(t0 + 4000.0)

    # 2. MacroEconomicCalendarCollector + GlobalTelemetryCollector partial failure retry & 24h expiry
    (macro_dir / "macro_calendar_collect.json").write_text(
        json.dumps(
            {
                "ts": t0,
                "events_ok": True,
                "earnings_ok": True,
                "events_ts": t0,
                "earnings_ts": t0,
                "events": [{"title": "CPI", "ts": t0 + 3600.0}],
                "earnings": [{"symbol": "NVDA", "date_iso": "2026-11-27", "timing": "AMC"}],
            }
        ),
        encoding="utf-8",
    )

    def _events_only_cal_fetch(url, **_kw):
        if "nfs.faireconomy" in url or "forexfactory" in url or "ff_calendar" in url:
            return []
        raise RuntimeError("nasdaq timeout")

    cal_mid = mtc_mod.MacroEconomicCalendarCollector().collect(
        str(cdir), now_ts=t0 + 43200.0, persist=True, fetch_fn=_events_only_cal_fetch, tracked_equity_tickers=["NVDA"]
    )
    assert cal_mid is not None and cal_mid["events_ok"] is True and cal_mid["earnings_ok"] is False
    assert cal_mid["earnings"] and cal_mid["earnings_ts"] == pytest.approx(t0)

    # At t0 + 90000s (>24h since original earnings_ts=t0), stale earnings MUST expire even though events refreshed at +12h!
    cal_exp = mtc_mod.MacroEconomicCalendarCollector().collect(
        str(cdir), now_ts=t0 + 90000.0, persist=True, fetch_fn=_events_only_cal_fetch, tracked_equity_tickers=["NVDA"]
    )
    assert cal_exp is not None and cal_exp["earnings"] == []
    assert "earnings_ts" not in cal_exp

    # Dependent cross-check: GlobalTelemetryCollector returns False on partial calendar or partial ETF snapshot
    gtc = GlobalTelemetryCollector(symbols=["BTCUSDC"], cache_dir=str(cdir), skip_external=True, skip_news=True)
    monkeypatch.setattr(gtc_mod, "collect_macro_calendar_snapshot", lambda *_a, **_kw: cal_mid)
    assert gtc.update_macro_calendar(force=True, now=t0 + 43200.0) is False

    # 3. SpotEtfFlowsCollector per-asset carryover expiry + partial retry
    (macro_dir / "etf_flows_collect.json").write_text(
        json.dumps(
            {
                "ts": t0,
                "btc_ok": True,
                "eth_ok": True,
                "btc_ts": t0,
                "eth_ts": t0,
                "assets": {
                    "BTC": {"asset": "BTC", "latest_date": "2026-11-26", "latest_net_m": 100.0},
                    "ETH": {"asset": "ETH", "latest_date": "2026-11-26", "latest_net_m": 25.0},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        mtc_mod,
        "parse_farside_etf_flows_html",
        lambda _html, asset, max_days=10: {"asset": asset, "latest_date": "2026-11-27", "latest_net_m": 110.0},
    )

    def _btc_only_etf_text(url, **_kw):
        if "btc" in url.lower() or "bitcoin" in url.lower():
            return "<table>ok</table>"
        raise RuntimeError("eth farside 503")

    etf_mid = mtc_mod.SpotEtfFlowsCollector().collect(
        str(cdir), now_ts=t0 + 43200.0, persist=True, fetch_text_fn=_btc_only_etf_text
    )
    assert etf_mid is not None and etf_mid["btc_ok"] is True and etf_mid["eth_ok"] is False
    assert "ETH" in etf_mid["assets"] and etf_mid["eth_ts"] == pytest.approx(t0)

    monkeypatch.setattr(gtc_mod, "collect_spot_etf_flows_snapshot", lambda *_a, **_kw: etf_mid)
    assert gtc.update_etf_flows(force=True, now=t0 + 43200.0) is False

    etf_exp = mtc_mod.SpotEtfFlowsCollector().collect(
        str(cdir), now_ts=t0 + 90000.0, persist=True, fetch_text_fn=_btc_only_etf_text
    )
    assert etf_exp is not None and "BTC" in etf_exp["assets"] and "ETH" not in etf_exp["assets"]

    # 4. short_trends domain timestamp uses min across in-scope symbols (and fetchtime fallback), not max
    ws_st = tmp_path / "st_ws"
    c_st = ws_st / "cachedb"
    c_st.mkdir(parents=True)
    save_json_state(
        str(c_st / "cache_current_price.json"),
        {
            "ts": t0,
            "items": {
                "BTCUSDC": [[round((t0 - 1.0) * 1000.0), 60000.0]],
                "TAOUSDC": [[round((t0 - 2.0) * 1000.0), 180.0]],
                "NVDA_US_EQ": [[round((t0 - 50000.0) * 1000.0), 150.0]],
            },
        },
    )
    save_json_state(
        str(c_st / "cache_short_trend.json"),
        {
            "items": {
                "BTCUSDC": {"growth_coefficient": 0.01, "price": 60000.0},
                "TAOUSDC": {"growth_coefficient": -0.01, "price": 180.0},
                "NVDA_US_EQ": {"growth_coefficient": 0.0, "price": 150.0},
            },
            "fetchtime": {
                "BTCUSDC": int((t0 - 3.0) * 1000),
                "TAOUSDC": int((t0 - 95.0) * 1000),
                "NVDA_US_EQ": int((t0 - 50000.0) * 1000),
            },
        },
    )
    orch = MarketAndPortfolioSnapshotOrchestrator(start_sync=False)
    monkeypatch.setattr(mtc_mod, "is_us_rth_open", lambda _ts=None: False)
    snap_crypto = orch.read_snapshot(str(c_st), scope="crypto", now_ts=t0)
    assert snap_crypto.source_ages_sec["short_trends"] == pytest.approx(95.0)
    snap_all_off = orch.read_snapshot(str(c_st), scope="all", now_ts=t0)
    assert snap_all_off.source_ages_sec["short_trends"] == pytest.approx(95.0)


def test_equity_context_outage_cboe_transient_and_stale_agg_cvd_invariants(tmp_path, monkeypatch):
    """Invariants & cross-checks for equity Cboe transient errors, 100% equity outage honesty, and stale agg CVD memo."""
    from intelligence.external.collectors.base_collector import _DiskBackedSymbolCollector
    from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
    from state_io import save_json_state

    t0 = 1_796_100_000.0
    ob_col = OrderbookDepthCollector(
        cache_dir=str(tmp_path / "eq_outage"),
        cache_ttl_sec=0.0,
        disk_ttl_sec=0.0,
        start_sync=True,
    )
    with _DiskBackedSymbolCollector._EQUITY_MEMO_LOCK:
        _DiskBackedSymbolCollector._EQUITY_OPTIONS_MEMO["NVDA"] = (t0 - 500.0, (1200.0, 800.0, 50.0, 40.0))
        _DiskBackedSymbolCollector._EQUITY_NO_OPTIONS_TS.pop("NVDA", None)
        _DiskBackedSymbolCollector._EQUITY_CTX_MEMO.pop("NVDA", None)

    # 1. Transient Cboe network timeout must NOT lock out ticker in _EQUITY_NO_OPTIONS_TS or zero prior options OI.
    monkeypatch.setattr(
        ob_col,
        "_fetch_json_dict",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("cboe timeout")),
    )
    ctx_transient: dict = {}
    ob_col._populate_equity_options_context("NVDA", ctx_transient, t0, allow_cboe_fetch=True)
    assert "NVDA" not in _DiskBackedSymbolCollector._EQUITY_NO_OPTIONS_TS
    assert ctx_transient["call_oi"] == pytest.approx(1200.0)
    assert ctx_transient["put_oi"] == pytest.approx(800.0)
    assert ctx_transient["_options_loaded"] is False

    # Explicit valid empty Cboe payload DOES record _EQUITY_NO_OPTIONS_TS and marks _options_loaded=True.
    monkeypatch.setattr(ob_col, "_fetch_json_dict", lambda *_a, **_kw: {"data": {"options": []}})
    ctx_empty: dict = {}
    ob_col._populate_equity_options_context("NVDA", ctx_empty, t0 + 5.0, allow_cboe_fetch=True)
    assert "NVDA" in _DiskBackedSymbolCollector._EQUITY_NO_OPTIONS_TS
    assert ctx_empty["_options_loaded"] is True

    # 2. 100% network outage (both Nasdaq & Yahoo fail, expired bars) must fall back to stale disk snapshot with honest ts.
    old_ts = t0 - 1000.0
    save_json_state(
        str(tmp_path / "eq_outage" / "telemetry" / "orderbook_depth_NVDA_US_EQ.json"),
        {
            "symbol": "NVDA_US_EQ",
            "mid_price": 150.0,
            "best_bid": 149.95,
            "best_ask": 150.05,
            "bid_depth_usd": 50000.0,
            "ask_depth_usd": 50000.0,
            "imbalance_ratio": 0.5,
            "spread_bps": 6.67,
            "ts": old_ts,
        },
    )
    with _DiskBackedSymbolCollector._EQUITY_MEMO_LOCK:
        _DiskBackedSymbolCollector._EQUITY_CTX_MEMO["NVDA"] = (
            old_ts,
            {
                "ticker": "NVDA",
                "last_price": 150.0,
                "bars": [(old_ts, 149.5, 150.5, 149.0, 150.0, 10000.0)],
                "_bars_ts": old_ts,
                "market_state": "REGULAR",
            },
        )
    monkeypatch.setattr(ob_col, "_resolve_ssot_price", lambda *_a, **_kw: 150.0)
    monkeypatch.setattr(
        ob_col,
        "_fetch_json_dict",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("total network outage")),
    )
    monkeypatch.setattr("intelligence.external.collectors.base_collector.resolve_symbol_market_session", lambda _s, _n: "REGULAR")
    snap_outage = ob_col.fetch("NVDA_US_EQ", allow_network=True, now=t0)
    assert snap_outage is not None
    assert snap_outage.ts == pytest.approx(old_ts)
    assert ob_col.used_stale_fallback("NVDA_US_EQ") is True

    # 3. OrderbookDepthCollector.fetch must NOT stamp expired _agg_spot_cvd_memo into a fresh OrderbookSnapshot.
    ob_btc = OrderbookDepthCollector(
        cache_dir=str(tmp_path / "btc_stale_agg"),
        cache_ttl_sec=0.0,
        disk_ttl_sec=0.0,
        start_sync=True,
    )
    ob_btc._spot_cvd_memo[("binance", "BTCUSDC")] = (t0 - 5.0, 50000.0, 200000.0)
    ob_btc._agg_spot_cvd_memo[("binance", "BTCUSDC")] = (t0 - 900.0, 999999.0, 5000000.0, "usdc+usdt")
    monkeypatch.setattr(
        ob_btc,
        "_fetch_json_dict",
        lambda *_a, **_kw: {"bids": [["90000.0", "2.0"]], "asks": [["90001.0", "2.0"]]},
    )
    monkeypatch.setattr(ob_btc, "_fetch_spot_cvd_payload", lambda *_a, **_kw: [])
    snap_btc = ob_btc.fetch("BTCUSDC", allow_network=True, now=t0)
    assert snap_btc is not None
    assert snap_btc.spot_cvd_15m_usd == pytest.approx(50000.0)
    assert snap_btc.spot_vol_15m_usd == pytest.approx(200000.0)
    assert snap_btc.agg_spot_cvd_15m_usd is None
    assert snap_btc.agg_spot_vol_15m_usd is None
    assert snap_btc.agg_spot_cvd_source is None


def test_pass13_microstructure_collector_and_tca_invariants_and_crosscheck(tmp_path, monkeypatch):
    """Pass 13 invariants & cross-check for microstructure_collector and tca_risk_evaluator:
    1. SymbolMicrostructureSnapshotCollector.collect(ensure_fresh=True) does not raise TypeError.
    2. ensure_fresh_symbol_microstructure treats far-future file mtime (> now + 60s) as stale needing refresh.
    3. _extract_fresh_layer3_t212_prices never lets file-wide doc_ts rejuvenate stale per-symbol quotes or
       lets a corrupt far-future ft_ts reject a valid fresh item_ts.
    4. refresh_stale_t212_cached_positions heals far-future prev_ts in Stage 1 (without copying far-future ts into
       base_bal_ts/quote_bal_ts), checks any(is_symbol_market_open) across all remaining_stale entries, and never
       lets a fresh sibling throttle healing a corrupt far-future sibling.
    5. load_symbol_microstructure(..., now_ts=...) demotes far-future sibling variants, and
       enrich_open_limit_orders_tca flags far-future L2 books as [ob_stale] without wall/front-run advice.
    6. Cross-check: enrich_24h_and_microstructure + enrich_open_limit_orders_tca end-to-end with corrupt timestamps.
    """
    import intelligence.sentiment.collectors.microstructure_collector as mc_mod
    from intelligence.sentiment.collectors.microstructure_collector import (
        SymbolMicrostructureSnapshotCollector,
        _extract_fresh_layer3_t212_prices,
        enrich_24h_and_microstructure,
        ensure_fresh_symbol_microstructure,
        load_symbol_microstructure,
        refresh_stale_t212_cached_positions,
    )
    from intelligence.sentiment.evaluators.tca_risk_evaluator import enrich_open_limit_orders_tca
    from state_io import save_json_state

    now_s = 1_796_200_000.0
    cdir = tmp_path / "cachedb"
    (cdir / "prices").mkdir(parents=True, exist_ok=True)
    (cdir / "state").mkdir(parents=True, exist_ok=True)
    (cdir / "telemetry").mkdir(parents=True, exist_ok=True)

    # 1. SymbolMicrostructureSnapshotCollector.collect(ensure_fresh=True) works without TypeError
    ensure_calls: list[tuple[str, str, float | None, bool]] = []
    orig_ensure = mc_mod.ensure_fresh_symbol_microstructure
    monkeypatch.setattr(
        mc_mod,
        "ensure_fresh_symbol_microstructure",
        lambda cd, sym, *, now_ts=None, allow_network=True, **_kw: ensure_calls.append((cd, sym, now_ts, allow_network)) or False,
    )
    col_snap = SymbolMicrostructureSnapshotCollector()
    res_collect = col_snap.collect(str(cdir), "BTCUSDC", ensure_fresh=True, now_ts=now_s, allow_network=False)
    assert res_collect is None
    assert ensure_calls == [(str(cdir), "BTCUSDC", now_s, False)]
    monkeypatch.setattr(mc_mod, "ensure_fresh_symbol_microstructure", orig_ensure)

    # 2. ensure_fresh_symbol_microstructure triggers refresh when file mtime is corrupt far-future (> now + 60s)
    #    while leaving a sibling fresh-mtime whale snapshot untouched
    monkeypatch.setattr(mc_mod, "is_live_network_backfill_enabled", lambda: True)
    ob_path = cdir / "telemetry" / "orderbook_depth_BTCUSDC.json"
    wh_path = cdir / "telemetry" / "whale_snapshot_BTCUSDC.json"
    save_json_state(str(ob_path), {"symbol": "BTCUSDC", "mid_price": 70000.0, "ts": now_s - 5.0})
    save_json_state(str(wh_path), {"symbol": "BTCUSDC", "taker_buy_sell_ratio": 1.0, "ts": now_s - 5.0})
    os.utime(ob_path, (now_s + 7200.0, now_s + 7200.0))
    os.utime(wh_path, (now_s - 5.0, now_s - 5.0))
    fetched_collectors: list[tuple[str, str]] = []

    def _make_stub_col(kind: str):
        class _StubFreshCol:
            def __init__(self, cache_dir=None, start_sync=False):
                _ = (cache_dir, start_sync)

            def fetch(self, sym, allow_network=True, now=None):
                _ = (allow_network, now)
                fetched_collectors.append((kind, sym))
                return {"ok": True}

        return _StubFreshCol

    monkeypatch.setattr(mc_mod, "OrderbookDepthCollector", _make_stub_col("ob"))
    monkeypatch.setattr(mc_mod, "WhalePositioningCollector", _make_stub_col("whale"))
    monkeypatch.setattr(mc_mod, "collector_used_stale_fallback", lambda _c, _s: False)
    assert ensure_fresh_symbol_microstructure(str(cdir), "BTCUSDC", now_ts=now_s, max_age_ob_sec=180.0, max_age_whale_sec=180.0) is True
    assert fetched_collectors == [("ob", "BTCUSDC")]
    monkeypatch.setattr(mc_mod, "is_live_network_backfill_enabled", lambda: False)

    # 3. _extract_fresh_layer3_t212_prices per-symbol isolation & far-future guard
    vb_path = cdir / "state" / "venue_balances_state.json"
    cp_path = cdir / "prices" / "cache_current_price.json"
    save_json_state(
        str(cp_path),
        {
            "ts": now_s - 1.0,  # fresh doc_ts written by BTCUSDC sibling
            "items": {
                "NVDA_US_EQ": [[int((now_s - 10800.0) * 1000), 140.0]],  # 3h stale
                "AAPL_US_EQ": [[int((now_s - 15.0) * 1000), 220.0]],     # fresh item_ts, corrupt future ft_ts
                "MSFT_US_EQ": 410.0,                                      # legacy bare scalar -> doc_ts fallback OK
                "AMD_US_EQ": 160.0,                                       # corrupt future ft_ts only -> rejected
            },
            "fetchtime": {
                "NVDA_US_EQ": now_s - 10800.0,
                "AAPL_US_EQ": now_s + 86400.0,
                "AMD_US_EQ": now_s + 86400.0,
            },
        },
    )
    l3_marks = _extract_fresh_layer3_t212_prices(
        str(vb_path), ["NVDA_US_EQ", "AAPL_US_EQ", "MSFT_US_EQ", "AMD_US_EQ"], now_s, max_age_sec=180.0
    )
    assert "NVDA_US_EQ" not in l3_marks
    assert "AMD_US_EQ" not in l3_marks
    assert l3_marks["AAPL_US_EQ"] == pytest.approx((220.0, now_s - 15.0))
    assert l3_marks["MSFT_US_EQ"] == pytest.approx((410.0, now_s - 1.0))

    # 4a. Stage 1 heals corrupt far-future prev_ts without copying corrupt future ts into base_bal_ts/quote_bal_ts
    vb_stage1 = {
        "pos:t212:AAPL_US_EQ": {
            "symbol": "AAPL_US_EQ",
            "free": 2.0,
            "price": 215.0,
            "value_usd": 430.0,
            "ts": now_s + 86400.0,
        }
    }
    save_json_state(str(vb_path), vb_stage1)
    assert refresh_stale_t212_cached_positions(vb_stage1, str(vb_path), now_s, max_age_sec=180.0) is True
    assert vb_stage1["pos:t212:AAPL_US_EQ"]["price"] == pytest.approx(220.0)
    assert vb_stage1["pos:t212:AAPL_US_EQ"]["ts"] == pytest.approx(now_s - 15.0)
    assert "base_bal_ts" not in vb_stage1["pos:t212:AAPL_US_EQ"]
    assert "quote_bal_ts" not in vb_stage1["pos:t212:AAPL_US_EQ"]

    # 4b. Stage 2 checks any(is_symbol_market_open) across all remaining_stale AND does not let a fresh sibling mask far-future sibling
    vb_stage2 = {
        "pos:t212:FRESH_US_EQ": {"symbol": "FRESH_US_EQ", "free": 1.0, "price": 50.0, "ts": now_s - 10.0},
        "pos:t212:CLOSED_EU_EQ": {"symbol": "CLOSED_EU_EQ", "free": 1.0, "price": 10.0, "ts": now_s - 3600.0},
        "pos:t212:OPEN_US_EQ": {"symbol": "OPEN_US_EQ", "free": 1.0, "price": 99.0, "ts": now_s + 86400.0},
    }
    save_json_state(str(vb_path), vb_stage2)
    stage2_polls: list[int] = []

    class _StubT212Multi:
        def portfolio_mark_prices(self):
            stage2_polls.append(1)
            return {"OPEN_US_EQ": 101.5}

    monkeypatch.setattr(mc_mod._t212_prov_mod, "T212Provider", _StubT212Multi)
    monkeypatch.setattr(mc_mod, "_LAST_T212_PORTFOLIO_POLL_TS", 0.0)
    monkeypatch.setattr(mc_mod, "is_symbol_market_open", lambda sym, ts=None: sym == "OPEN_US_EQ")
    assert refresh_stale_t212_cached_positions(vb_stage2, str(vb_path), now_s, max_age_sec=180.0) is True
    assert len(stage2_polls) == 1
    assert vb_stage2["pos:t212:OPEN_US_EQ"]["price"] == pytest.approx(101.5)
    assert vb_stage2["pos:t212:OPEN_US_EQ"]["ts"] == pytest.approx(now_s)

    # 5. load_symbol_microstructure demotes far-future sibling variant, and enrich_open_limit_orders_tca flags far-future L2 book
    save_json_state(
        str(cdir / "telemetry" / "derivatives_telemetry_BTCUSDC.json"),
        {"symbol": "BTCUSDC", "funding_rate": 0.0001, "open_interest_usd": 50_000_000.0, "ts": now_s - 15.0},
    )
    save_json_state(
        str(cdir / "telemetry" / "derivatives_telemetry_BTCUSDT.json"),
        {"symbol": "BTCUSDT", "funding_rate": 0.0099, "open_interest_usd": 99_000_000.0, "ts": now_s + 86400.0},
    )
    save_json_state(
        str(cdir / "telemetry" / "orderbook_depth_BTCUSDC.json"),
        {
            "symbol": "BTCUSDC",
            "mid_price": 70000.0,
            "best_bid": 69995.0,
            "best_ask": 70005.0,
            "bid_depth_usd": 500000.0,
            "ask_depth_usd": 500000.0,
            "imbalance_ratio": 0.5,
            "largest_bid_wall_price": 69800.0,
            "largest_bid_wall_usd": 150000.0,
            "largest_ask_wall_price": 70200.0,
            "largest_ask_wall_usd": 150000.0,
            "spread_bps": 1.43,
            "ts": now_s + 7200.0,
        },
    )
    loaded_m = load_symbol_microstructure(str(cdir), "BTCUSDC", now_ts=now_s)
    assert loaded_m is not None
    assert loaded_m["funding_rate"] == pytest.approx(0.0001)

    # Dependent cross-check: enrich_24h_and_microstructure -> enrich_open_limit_orders_tca end-to-end
    pt_xc = {"BTCUSDC": {"price": 70000.0, "trend": 0, "growth_coefficient": 0.0}}
    micro_xc: dict = {}
    enrich_24h_and_microstructure(str(cdir), str(tmp_path), pt_xc, micro_xc, {}, {}, now_s, allow_network=False)
    assert micro_xc["BTCUSDC"]["funding_rate"] == pytest.approx(0.0001)
    orders_xc = [{"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "price": 69600.0, "qty": 0.02}]
    enrich_open_limit_orders_tca(orders_xc, pt_xc, micro_xc, now_ts=now_s)
    assert orders_xc[0].get("ob_flag") == "[ob_stale]"
    assert "ob_age_s" not in orders_xc[0]
    assert "wall_queue_pos" not in orders_xc[0]
    assert "recommended_front_run_px" not in orders_xc[0]














