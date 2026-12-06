"""Targeted regression suite for all 11 Critical (#1-#5) and High (#6-#11) crypto AI prompt telemetry fixes."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import pytest


def test_fix1_binance_futures_ws_flow_staleness_guard_and_bar_close_age(tmp_path) -> None:
    """#1: Live WS futures kline_5m produces zero-lag perp flow; REST >480s bars suppress cross-clock absorption."""
    from intelligence.external.collectors.telemetry_ws_streams import (
        BinanceFuturesKline5mStream,
        TelemetryWsHub,
    )
    from intelligence.external.collectors.whale_positioning_collector import WhalePositioningCollector
    from intelligence.sentiment.collectors.macro_telemetry_collector import MarketAndPortfolioSnapshotOrchestrator
    from intelligence.sentiment.evaluators.microstructure_evaluator import enrich_microstructure_cvd
    from orchestratorOS.supervisor.prompt_sections import _format_3b_source_ages_suffix

    t0 = 1_795_800_000.0
    stream = BinanceFuturesKline5mStream(["BTCUSDT"])
    bar0_ms = int((t0 - 750.0) * 1000)
    bar1_ms = int((t0 - 450.0) * 1000)
    bar2_ms = int((t0 - 150.0) * 1000)
    stream.seed_from_rest_klines(
        "BTCUSDT",
        [
            [bar0_ms, "0", "0", "0", "0", "0", bar0_ms + 299999, "1000000.0", 0, "0", "600000.0"],
            [bar1_ms, "0", "0", "0", "0", "0", bar1_ms + 299999, "1000000.0", 0, "0", "700000.0"],
        ],
        now=t0,
    )
    # Inject live current open 5m kline via WS payload handler
    stream._connected = True
    stream._last_msg_ts = t0
    stream._handle_payload(
        {
            "stream": "btcusdt@kline_5m",
            "data": {
                "e": "kline",
                "s": "BTCUSDT",
                "k": {"s": "BTCUSDT", "i": "5m", "t": bar2_ms, "q": "1000000.0", "Q": "650000.0"},
            },
        },
        t0,
    )
    flow = stream.get_futures_flow("BTCUSDT", now=t0)
    assert flow is not None
    assert flow["perp_flow_source"] == "ws_kline_5m"
    assert flow["taker_bar_ts_ms"] == int(round(t0 * 1000.0))
    assert flow["taker_ratio_5m"] > 1.0 and flow["cvd_5m_usd"] > 0.0
    assert flow["taker_buy_vol_usd"] > flow["taker_sell_vol_usd"]

    hub = TelemetryWsHub(["BTCUSDC"])
    hub.binance_futures_kline_stream = stream
    w_col = WhalePositioningCollector(cache_dir=str(tmp_path))
    w_col.ws_hub = hub
    def _mock_whale_rest(url: str, *args, **kwargs):
        if "takerlongshortRatio" in url:
            # Lagged bearish REST bar (10m old) that MUST be overridden by live bullish WS futures flow
            return [{"buyVol": "100.0", "sellVol": "300.0", "buySellRatio": "0.3333", "timestamp": int((t0 - 600.0) * 1000)}]
        if "topLongShortPositionRatio" in url:
            return [{"longAccount": "0.62", "shortAccount": "0.38", "longShortRatio": "1.63", "timestamp": int(t0 * 1000)}]
        if "openInterestHist" in url:
            return [
                {"sumOpenInterest": "1000.0", "sumOpenInterestValue": "60000000.0", "timestamp": int((t0 - 3600.0) * 1000)},
                {"sumOpenInterest": "1010.0", "sumOpenInterestValue": "60600000.0", "timestamp": int(t0 * 1000)},
            ]
        return []

    with patch("intelligence.external.collectors.whale_positioning_collector.fetch_public_json", side_effect=_mock_whale_rest):
        snap = w_col.fetch("BTCUSDC", allow_network=True, now=t0)
    assert snap is not None
    assert snap.perp_flow_source == "ws_kline_5m"
    assert snap.taker_buy_sell_ratio > 1.0
    assert snap.taker_bar_ts_ms == int(round(t0 * 1000.0))

    # Cross-clock staleness guard: REST perp bar >480s old must NOT emit synthetic absorption divergence labels
    stale_minfo = {
        "taker_buy_sell_ratio": 0.65,
        "cvd_15m_usd": -2_000_000.0,
        "spot_cvd_15m_usd": 250_000.0,
        "spot_cvd_source": "real_spot",
        "perp_flow_source": "rest_taker_5m",
        "_taker_bar_ts_ms": int((t0 - 700.0) * 1000),
    }
    enrich_microstructure_cvd(stale_minfo, {"price": 60000.0, "chg_15m_pct": 0.35}, now_ts=t0)
    assert "absorbing" not in str(stale_minfo.get("cvd_regime") or "").lower()
    assert stale_minfo.get("spot_perp_divergence") in (None, "NEUTRAL")

    from intelligence.macro_sentiment_ssot import resolve_derived_telemetry_intervals

    # Prompt source_ages surfaces lagged REST bar age explicitly
    age_sfx = _format_3b_source_ages_suffix(
        {
            "_ob_ts": t0 - 2.0,
            "_whale_ts": t0 - 15.0,
            "_taker_bar_ts_ms": int((t0 - 700.0) * 1000),
            "perp_flow_source": "rest_taker_5m",
        },
        now_ts=t0,
        intervals=resolve_derived_telemetry_intervals(),
    )
    assert "perp_bar=" in age_sfx and "[lag]" in age_sfx

    # Domain timestamp helper reflects true REST bar-close age instead of HTTP poll time
    snap_obj = MagicMock()
    snap_obj.evaluated_at_ts = t0
    snap_obj.prices_and_trends = {"BTCUSDC": {"price": 60000.0}}
    snap_obj.microstructure = {
        "BTCUSDC": {
            "_whale_ts": t0 - 10.0,
            "_taker_bar_ts_ms": int((t0 - 900.0) * 1000),
            "perp_flow_source": "rest_taker_5m",
        }
    }
    snap_obj.portfolio_summary = {}
    snap_obj.source_ages_sec = {}
    snap_obj.source_timestamps = {}
    MarketAndPortfolioSnapshotOrchestrator._stamp_snapshot_domain_timestamps(
        snap_obj,
        scope="crypto",
        allow_network=False,
        persist=False,
        now_ts=t0,
        cache_dir="",
        read_json_fn=lambda *a, **k: {},
        macro_sensors={},
        prices_data={},
        cur_p_items={"BTCUSDC": [t0 - 2.0, 60000.0]},
        trends_data={},
        inst_by_sym={},
        t212_cycles={},
    )
    assert snap_obj.source_ages_sec["whale_oldest"] >= 599.0


def test_fix2_tca_post_fill_markouts_and_unfilled_missed_move() -> None:
    """#2: Calibration TCA computes 15m/1h post-fill markout (adverse selection) and 1h missed move on unfilled LIMITs."""
    from providers.ai_survival_guard import (
        evaluate_ai_calibration_feedback,
        format_ai_calibration_feedback_line,
    )

    now_s = 1_795_800_000.0
    t_fill = now_s - 7200.0
    t_unf = now_s - 5400.0
    bars = [
        [int(t_fill * 1000), 100.0, 10.0, 100.5, 99.5],
        [int((t_fill + 900.0) * 1000), 99.5, 10.0, 100.0, 99.4],   # -50 bps 15m markout on BUY @ 100
        [int((t_fill + 3600.0) * 1000), 99.0, 10.0, 99.6, 98.9],  # -100 bps 1h markout on BUY @ 100
        [int(t_unf * 1000), 100.0, 10.0, 100.2, 99.9],
        [int((t_unf + 3600.0) * 1000), 101.2, 10.0, 101.5, 100.0],  # +120 bps missed move on unfilled BUY ref=100
    ]
    intents = [
        {
            "intent_id": "mk_fill_1",
            "timestamp": t_fill,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 100.0,
            "reference_price": 100.2,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "o1", "status": "FILLED", "executedQty": "5", "avg_fill_price": 100.0},
        },
        {
            "intent_id": "mk_unf_1",
            "timestamp": t_unf,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 99.5,
            "reference_price": 100.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "o2", "status": "CANCELED", "executedQty": "0"},
        },
    ]
    cal = evaluate_ai_calibration_feedback(
        intents,
        now_ts=now_s,
        live_prices={"TAOUSDC": 101.0},
        price_bars_by_symbol={"TAOUSDC": bars},
        scope="crypto",
    )
    vt = cal["venue_tca"]["binance"]
    assert vt["avg_markout_15m_bps"] == pytest.approx(-50.0, abs=0.5)
    assert vt["avg_markout_1h_bps"] == pytest.approx(-100.0, abs=0.5)
    assert vt["avg_unfilled_missed_1h_bps"] == pytest.approx(120.0, abs=0.5)
    line = format_ai_calibration_feedback_line(cal)
    assert "mk15m=-50.0bp" in line
    assert "mk1h=-100.0bp" in line
    assert "unf_miss1h=+120.0bp" in line


def test_fix3_fill_prob_1h_uses_brownian_reflection_principle() -> None:
    """#3: Fill1h uses true first-passage probability erfc(z/sqrt(2)) instead of inflated Student-t PDF ratio."""
    from intelligence.sentiment.evaluators.tca_risk_evaluator import enrich_open_limit_orders_tca

    orders = [
        {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "price": 59400.0},  # -1.0% => z=1.0
        {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "price": 58800.0},  # -2.0% => z=2.0
    ]
    enrich_open_limit_orders_tca(orders, {"BTCUSDC": {"price": 60000.0, "vol_1h_pct": 1.0}}, {})
    assert orders[0]["fill_prob_1h_pct"] == pytest.approx(math.erfc(1.0 / math.sqrt(2.0)) * 100.0, abs=0.5)
    assert orders[1]["fill_prob_1h_pct"] == pytest.approx(math.erfc(2.0 / math.sqrt(2.0)) * 100.0, abs=0.5)


def test_fix4_fee_inverted_binance_crossing_limit_and_post_only_routing() -> None:
    """#4: Fee-inverted pairs (taker<=maker) allow bounded crossing LIMIT with post_only=False; maker venues stay post-only."""
    from binance_api.bapi_placeorder import order_candidate_price
    from providers.intent_execution import resolve_intent_execution_price

    now_s = 1_795_800_000.0
    # Binance USDC fee-inverted (maker=7.50 > taker=7.12): explicit crossing BUY up to +0.25% honored with post_only=False
    intent_cross = {"order_type": "LIMIT", "limit_price": 100.15, "urgency": "NORMAL"}
    ok_c, px_cross, is_lim_c = resolve_intent_execution_price(
        intent_cross,
        intent_id="i_cross",
        decision="BUY",
        symbol="TAOUSDC",
        live_price=100.0,
        now_ts=now_s,
        fee_spec={"maker_fee_bps": 7.50, "taker_fee_bps": 7.12},
    )
    assert ok_c is True and is_lim_c is True
    assert px_cross == pytest.approx(100.15)
    assert intent_cross["post_only"] is False

    # Urgent null limit_price on fee-inverted pair crosses by +0.08%
    intent_urg = {"order_type": "LIMIT", "limit_price": None, "urgency": "HIGH"}
    ok_u, px_urg, is_lim_u = resolve_intent_execution_price(
        intent_urg,
        intent_id="i_urg",
        decision="BUY",
        symbol="TAOUSDC",
        live_price=100.0,
        now_ts=now_s,
        fee_spec={"maker_fee_bps": 7.50, "taker_fee_bps": 7.12},
    )
    assert ok_u is True and is_lim_u is True
    assert px_urg == pytest.approx(100.08)
    assert intent_urg["post_only"] is False

    # Hyperliquid (4/7 bps, +3 bps <= 5 bps policy ceiling): crossing BUY up to +0.25% honored with post_only=False
    intent_hl = {"order_type": "LIMIT", "limit_price": 100.15, "urgency": "NORMAL"}
    ok_hl, px_hl, is_lim_hl = resolve_intent_execution_price(
        intent_hl,
        intent_id="i_hl",
        decision="BUY",
        symbol="HYPEUSDC",
        live_price=100.0,
        now_ts=now_s,
        fee_spec={"maker_fee_bps": 4.0, "taker_fee_bps": 7.0},
    )
    assert ok_hl is True and is_lim_hl is True
    assert px_hl == pytest.approx(100.15)
    assert intent_hl["post_only"] is False

    # High taker-premium venue (Kraken crypto 16/26 bps, +10 bps > 5 bps ceiling): clamped back to passive maker
    intent_krk = {"order_type": "LIMIT", "limit_price": 100.15, "urgency": "NORMAL"}
    ok_krk, px_krk, is_lim_krk = resolve_intent_execution_price(
        intent_krk,
        intent_id="i_krk",
        decision="BUY",
        symbol="HYPEUSD",
        live_price=100.0,
        now_ts=now_s,
        venue="kraken",
        fee_spec={"maker_fee_bps": 16.0, "taker_fee_bps": 26.0},
    )
    assert ok_krk is True and is_lim_krk is True
    assert px_krk <= 100.0
    assert intent_krk.get("post_only") is not False

    # Near-spot non-crossing AI LIMIT (<= 0.15%) on fee-eligible venue disables post_only; deep passive keeps it omitted
    intent_near = {"order_type": "LIMIT", "limit_price": 99.90, "urgency": "NORMAL"}
    ok_near, px_near, is_lim_near = resolve_intent_execution_price(
        intent_near,
        intent_id="i_near",
        decision="BUY",
        symbol="TAOUSDC",
        live_price=100.0,
        now_ts=now_s,
        venue="binance",
        fee_spec={},  # empty/stale cache falls back to SSOT effective venue schedule
    )
    assert ok_near is True and is_lim_near is True
    assert px_near == pytest.approx(99.90)
    assert intent_near["post_only"] is False

    intent_deep = {"order_type": "LIMIT", "limit_price": 98.0, "urgency": "NORMAL"}
    ok_deep, px_deep, is_lim_deep = resolve_intent_execution_price(
        intent_deep,
        intent_id="i_deep",
        decision="BUY",
        symbol="TAOUSDC",
        live_price=100.0,
        now_ts=now_s,
        venue="binance",
        fee_spec={},
    )
    assert ok_deep is True and is_lim_deep is True
    assert px_deep == pytest.approx(98.0)
    assert "post_only" not in intent_deep

    # Kraken 0-fee xStock (NVDAxUSD) resolves via static symbol override even with empty fee_spec
    intent_xstk = {"order_type": "LIMIT", "limit_price": 100.12, "urgency": "NORMAL"}
    ok_xs, px_xs, is_lim_xs = resolve_intent_execution_price(
        intent_xstk,
        intent_id="i_xstk",
        decision="BUY",
        symbol="NVDAxUSD",
        live_price=100.0,
        now_ts=now_s,
        venue="kraken",
        fee_spec={},
    )
    assert ok_xs is True and is_lim_xs is True
    assert px_xs == pytest.approx(100.12)
    assert intent_xstk["post_only"] is False

    # Binance order_candidate_price skips min/max(requested_price, cp) clamping when post_only=False
    assert order_candidate_price("BUY", 100.15, 100.0, post_only=True) == pytest.approx(100.0)
    assert order_candidate_price("BUY", 100.15, 100.0, post_only=False) == pytest.approx(100.15)
    assert order_candidate_price("SELL", 99.85, 100.0, post_only=True) == pytest.approx(100.0)
    assert order_candidate_price("SELL", 99.85, 100.0, post_only=False) == pytest.approx(99.85)


def test_fix5_and_fix6_incremental_cvd5m_delta_and_bidirectional_spot_vol_and_vs6h() -> None:
    """#5 & #6: d_cvd5m avoids 15m roll-off artifacts; spot_vol_1h moves down too; rvol_15m_6h renders vs_6h=."""
    from intelligence.sentiment.evaluators.microstructure_evaluator import (
        enrich_microstructure_cvd,
        evaluate_microstructure_cycle_deltas,
    )
    from intelligence.sentiment.evaluators.price_series_evaluator import compute_volume_rvol_metrics
    from orchestratorOS.supervisor.prompt_sections import _format_microstructure_section

    now_s = 1_795_800_000.0
    hist = {
        "BTCUSDC": [
            {
                "ts": now_s - 360.0,
                "ob_imbalance": 0.50,
                "cvd_15m_usd": 10_000_000.0,
                "cvd_5m_usd": 500_000.0,
                "taker_buy_sell_ratio": 1.20,
                "taker_ratio_5m": 1.05,
                "taker_bar_ts_ms": int((now_s - 360.0) * 1000),
            }
        ]
    }
    # 15m rolling window drops from +$10M to +$2M due to old spike rolling off, while fresh 5m rose from +$500K to +$900K
    micro = {
        "BTCUSDC": {
            "ob_imbalance": 0.52,
            "cvd_15m_usd": 2_000_000.0,
            "cvd_5m_usd": 900_000.0,
            "taker_buy_sell_ratio": 1.10,
            "taker_ratio_5m": 1.25,
            "_taker_bar_ts_ms": int((now_s - 60.0) * 1000),
        }
    }
    out_m, _, _ = evaluate_microstructure_cycle_deltas(micro, hist, now_ts=now_s)
    cd = out_m["BTCUSDC"]["cycle_delta"]
    assert cd["cvd_5m_delta_usd"] == pytest.approx(400_000.0)
    assert cd["taker_ratio_5m_delta"] == pytest.approx(0.20)
    sec3b = "\n".join(_format_microstructure_section(out_m, {"BTCUSDC": {"price": 60000.0}}, now_ts=now_s))
    assert "d_cvd5m=+$400.0K" in sec3b
    assert "d_tr5m=+0.20" in sec3b

    # #6a: spot_vol_1h moves DOWN when live 15m volume drops below prior 15m slice (no upward ratchet)
    m_vol = {"spot_vol_15m_usd": 100_000.0, "spot_vol_1h_usd": 1_000_000.0, "spot_cvd_source": "real_spot"}
    pt_vol = {
        "price": 100.0,
        "spot_vol_15m_usd": 400_000.0,
        "spot_vol_1h_usd": 1_000_000.0,
        "spot_vol_24h_avg_15m_usd": 200_000.0,
        "spot_vol_6h_avg_15m_usd": 70_000.0,
    }
    enrich_microstructure_cvd(m_vol, pt_vol, now_ts=now_s)
    # 1_000_000 - 400_000 + 100_000 = 700_000 (down from 1_000_000!)
    assert m_vol["spot_vol_1h_usd"] == pytest.approx(700_000.0)
    assert m_vol["rvol_15m"] == pytest.approx(0.5, abs=0.01)
    assert m_vol["rvol_15m_6h"] == pytest.approx(100_000.0 / 70_000.0, abs=0.02)

    # #6b: compute_volume_rvol_metrics produces session-local rvol_15m_6h alongside 24h rvol_15m
    # 18h of high volume (1000/bar) followed by 5h45m quiet (100/bar), then 15m surge (250/bar)
    bars_24h = []
    for i in range(288):  # 288 * 5m = 24h
        ts_ms = int((now_s - (287 - i) * 300.0) * 1000)
        vol = 1000.0 if i < 216 else (100.0 if i < 285 else 250.0)
        bars_24h.append([ts_ms, 100.0, vol])
    rvol_out = compute_volume_rvol_metrics(bars_24h, now_ts=now_s)
    assert rvol_out["rvol_15m"] < 0.5
    assert rvol_out["rvol_15m_6h"] > 2.0


def test_fix7_scorecard_wallet_reconcile_and_partial_sell_union_find() -> None:
    """#7: Scorecard prunes phantom <$5 open_buys via wallet reconciliation and merges 1 BUY->2 partial SELLs into 1 outcome."""
    from providers.ai_survival_guard import evaluate_ai_decision_scorecard

    now_s = 1_795_800_000.0
    intents = [
        # 1 BUY exited via 2 partial SELLs (must count as ONE losing trade, not 2!)
        {
            "intent_id": "uf_b1",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "ob1", "status": "FILLED", "executedQty": "10.0", "avg_fill_price": 100.0},
        },
        {
            "intent_id": "uf_s1",
            "timestamp": now_s - 5400.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 490.0,
            "execution_payload": {"orderId": "os1", "status": "FILLED", "executedQty": "5.0", "avg_fill_price": 98.0},
        },
        {
            "intent_id": "uf_s2",
            "timestamp": now_s - 4800.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 485.0,
            "execution_payload": {"orderId": "os2", "status": "FILLED", "executedQty": "5.0", "avg_fill_price": 97.0},
        },
        # Phantom open BUY whose position was already sold externally (wallet holds $0.40 dust)
        {
            "intent_id": "phantom_b1",
            "timestamp": now_s - 3600.0,
            "decision": "BUY",
            "symbol": "ARBUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "opb1", "status": "FILLED", "executedQty": "5000.0", "avg_fill_price": 0.12},
        },
    ]
    positions = [
        {"venue": "binance", "symbol": "TAOUSDC", "value_usd": 0.0, "price": 97.0},
        {"venue": "binance", "symbol": "ARBUSDC", "value_usd": 0.40, "price": 0.10},
    ]
    sc = evaluate_ai_decision_scorecard(
        intents,
        now_ts=now_s,
        live_prices={"TAOUSDC": 97.0, "ARBUSDC": 0.10},
        tradable_positions=positions,
        scope="crypto",
    )
    assert sc["total_outcomes"] == 1
    assert sc["losses"] == 1


def test_fix8_fix9_fix10_fix11_liq_long_trend_funding_interval_hl_walls_and_sibling_arb(tmp_path) -> None:
    """#8-#11: Suppress synthetic liq; reject opposing long_trend & remove +48h backdate; 4h funding; HL [agg_step] & sibling arb."""
    import inspect

    from intelligence.external.collectors.derivatives_telemetry_collector import DerivativesTelemetryCollector
    from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
    from intelligence.internal.state.persistence import detect_long_term_trend
    from orchestratorOS.supervisor.prompt_sections import (
        _format_microstructure_section,
        _format_unified_markets_and_bellwethers_sections,
    )
    import priceAnalysis

    # #9a: priceAnalysis.getTrendLongTerm_fixed no longer adds synthetic +48h detection_lag_hours
    sig = inspect.signature(priceAnalysis.getTrendLongTerm_fixed)
    assert sig.parameters["detection_lag_hours"].default == 0.0

    # #9b: detect_long_term_trend refuses to emit DOWN when local blocks slope down yet confirmed span net-rises
    t0_s = 1_795_000_000.0
    ts_saw: list[float] = []
    px_saw: list[float] = []
    for blk in range(4):
        base_t = t0_s + blk * 8.0 * 3600.0
        base_p = 100.0 + blk * 5.0
        for h_i in range(6):
            ts_saw.append(base_t + h_i * 3600.0)
            px_saw.append(base_p - h_i * 0.25)  # negative slope inside every 6h block, but +15 net upward staircase
    assert (
        detect_long_term_trend(
            ts_saw,
            px_saw,
            window_hours=6,
            step_hours=8,
            min_consecutive_blocks=3,
            noise_tolerance=0,
        )
        is None
    )

    # #9c & #11: long_trend renders EXHAUSTED(>p90) & diverges_7d; contradictory cross-clock sibling diff% is suppressed
    sec3a = "\n".join(
        _format_unified_markets_and_bellwethers_sections(
            {
                "HYPEUSDC": {
                    "price": 60.00,
                    "chg_7d_pct": 12.5,
                    "long_trend_dir": "DOWN",
                    "long_trend_hours": 240.0,
                    "weibull_median_d": 3.0,
                    "weibull_p90_d": 6.5,
                    "long_trend_est_rem_hours": 1.0,
                },
                "HYPEUSD": {"price": 60.60, "chg_7d_pct": 12.5},  # stale +1.0% vs HYPEUSDC
            },
            {
                "HYPEUSDC": {"cross_venue_peer": "HYPEUSD", "cross_venue_arb_bps": 2.0},  # synced says HYPEUSDC > HYPEUSD
                "HYPEUSD": {"cross_venue_peer": "HYPEUSDC", "cross_venue_arb_bps": -2.0},
            },
            asset_scope="crypto",
        )
    )
    assert "EXHAUSTED(>p90)" in sec3a
    assert "diverges_7d" in sec3a
    assert "[+1.00%]" not in sec3a

    # #10a: DerivativesTelemetryCollector annualizes 4h Binance contracts at 6x/day via fundingInfo
    now_s = 1_795_800_000.0
    DerivativesTelemetryCollector._funding_info_hours.clear()
    DerivativesTelemetryCollector._funding_info_ts = 0.0

    def _mock_bn_4h(url: str, *args, **kwargs):
        if "fundingInfo" in url:
            return [{"symbol": "TAOUSDT", "fundingIntervalHours": 4}]
        if "premiumIndex" in url:
            return {"lastFundingRate": "0.0001", "markPrice": "180.0", "indexPrice": "180.0"}
        if "openInterest" in url:
            return {"openInterest": "100000"}
        return None

    with patch("intelligence.external.collectors.derivatives_telemetry_collector.fetch_public_json", side_effect=_mock_bn_4h):
        snap_4h = DerivativesTelemetryCollector(cache_dir=str(tmp_path)).fetch("TAOUSDC", allow_network=True, now=now_s)
    assert snap_4h is not None
    assert snap_4h.funding_interval_hours == pytest.approx(4.0)
    # 0.0001 * 6/day * 365 * 100 = 21.9% (NOT 10.95% from hardcoded 3/day!)
    assert snap_4h.funding_annualized_pct == pytest.approx(21.9, abs=0.05)

    # #11: Hyperliquid aggregated nSigFigs walls get [agg_0.1] tag; #10b: perp_flow_src OI share & pred_funding_4h
    def _mock_hl_fetch_dict(self_col, url: str, *args, **kwargs):
        if "hyperliquid.xyz" not in url:
            raise ValueError("not hyperliquid")
        if "nSigFigs=4" in url:
            return {
                "levels": [
                    [{"px": "63.4", "sz": "30000.0"}, {"px": "63.3", "sz": "100.0"}],
                    [{"px": "64.2", "sz": "25000.0"}, {"px": "64.3", "sz": "100.0"}],
                ]
            }
        if "nSigFigs=3" in url:
            return {"levels": [[], []]}
        return {"levels": [[{"px": "63.80", "sz": "10.0"}], [{"px": "63.82", "sz": "10.0"}]]}

    with (
        patch.object(OrderbookDepthCollector, "_fetch_json_dict", _mock_hl_fetch_dict),
        patch.object(OrderbookDepthCollector, "_call_spot_cvd_payload", return_value=None),
    ):
        hl_ob = OrderbookDepthCollector(cache_dir=str(tmp_path)).fetch("HYPEUSDC", allow_network=True, now=now_s)
    assert hl_ob is not None
    # For price ~63.8, nSigFigs=4 gives bucket step 10^(floor(log10(63.8)) - 4 + 1) = 10^(1 - 3) = 0.01
    assert hl_ob.bid_wall_bucket_step == pytest.approx(0.01)
    assert hl_ob.ask_wall_bucket_step == pytest.approx(0.01)

    sec3b = "\n".join(
        _format_microstructure_section(
            {
                "HYPEUSDC": {
                    "ob_imbalance": 0.55,
                    "bid_depth_usd": 5_000_000.0,
                    "ask_depth_usd": 4_000_000.0,
                    "bid_wall_px": 63.4,
                    "bid_wall_usd": 2_000_000.0,
                    "bid_wall_bucket_step": 0.1,
                    "ask_wall_px": 64.2,
                    "ask_wall_usd": 1_800_000.0,
                    "ask_wall_bucket_step": 0.1,
                    "ob_mid_price": 63.81,
                    "funding_rate": 0.0001,
                    "pred_funding_rate": 0.00015,
                    "funding_interval_hours": 4.0,
                    "funding_annualized_pct": 21.9,
                    "oi_usd": 200_000_000.0,
                    "native_l1_oi_usd": 800_000_000.0,
                    "long_liq_px": 61.0,
                    "long_liq_usd": 500_000.0,
                    "short_liq_px": 66.0,
                    "short_liq_usd": 500_000.0,
                    "liq_source": "model_est",
                    "realized_liq_15m_long_usd": 42_000.0,
                    "realized_liq_15m_short_usd": 15_000.0,
                }
            },
            {"HYPEUSDC": {"price": 63.81}},
            now_ts=now_s,
        )
    )
    assert "[agg_0.1]" in sec3b
    assert "pred_funding_4h=0.00015" in sec3b
    assert "perp_flow_src=bn_perp(20%_oi)" in sec3b
    assert "liq_clusters(" not in sec3b
    assert "realized_liq_15m(" in sec3b
