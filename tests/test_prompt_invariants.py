"""Regression tests for unified AI intent LIFO windowing, TimedQuote, single-path portfolio normalization, and prompt invariants."""
from __future__ import annotations

import pytest

from botcore import TimedQuote, quote_spread_bps, resolve_aligned_quote_pair
from intelligence.sentiment.collectors.portfolio_collector import derive_runtime_portfolio_view
from intelligence.sentiment.evaluators.microstructure_evaluator import compute_cross_venue_arb_metrics
from providers.ai_attribution import evaluate_ai_attribution
from providers.ai_survival_guard import (
    evaluate_ai_calibration_feedback,
    evaluate_ai_decision_scorecard,
    match_filled_intent_rows_lifo_in_window,
)
from providers.intent_telemetry import summarize_active_ai_trade_plans
from intelligence.sentiment.evaluators.prompt_invariants_evaluator import (
    audit_consecutive_snapshot_invariants,
    audit_rendered_prompt_text,
    audit_scorecard_temporal_invariants,
    audit_snapshot_invariants,
    evaluate_live_prompt_invariants,
    extract_temporal_invariant_anchor,
)


def _filled_intent(
    iid: str,
    ts: float,
    side: str,
    symbol: str,
    venue: str,
    px: float,
    qty: float,
    *,
    model: str = "gemini-4-neon-high",
) -> dict:
    return {
        "intent_id": iid,
        "timestamp": ts,
        "decision": side,
        "symbol": symbol,
        "venue": venue,
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "model_used": model,
        "clamped_notional_usd": round(px * qty, 2),
        "execution_payload": {
            "orderId": f"oid_{iid}",
            "status": "FILLED",
            "avg_fill_price": px,
            "executedQty": str(qty),
        },
    }


def test_scorecard_and_attribution_match_lifo_before_window_cutoff() -> None:
    """Pre-cutoff BUY entries must stay on the LIFO stack so in-window stop-loss SELLs are never inverted into phantom wins."""
    now_s = 1_800_000_000.0
    h = 3600.0
    # Real live failure pattern reproduced from PROD:
    # - BUY @ 66.15 (51.8h ago, BEFORE 48h cutoff) -> SELL @ 63.72 (45.5h ago, INSIDE 48h): real LOSS (-3.76%)
    # - BUY @ 62.35 (40.4h ago) -> SELL @ 63.55 (39.7h ago): real WIN (+1.84%)
    # Previously, dropping the 51.8h BUY pre-cutoff left SELL @ 63.72 orphaned and paired it with BUY @ 62.35 as a fake +2.06% WIN!
    intents = [
        _filled_intent("b1", now_s - 51.8 * h, "BUY", "HYPEUSDC", "hyperliquid", 66.15, 6.0),
        _filled_intent("s1", now_s - 45.5 * h, "SELL", "HYPEUSDC", "hyperliquid", 63.72, 6.0),
        _filled_intent("b2", now_s - 40.4 * h, "BUY", "HYPEUSDC", "hyperliquid", 62.35, 11.0),
        _filled_intent("s2", now_s - 39.7 * h, "SELL", "HYPEUSDC", "hyperliquid", 63.55, 11.0),
    ]

    sc = evaluate_ai_decision_scorecard(intents, now_ts=now_s, window_trades=5, lookback_hours=48.0, scope="crypto")
    assert sc["count"] == 2
    assert sc["total_outcomes"] == 2
    assert sc["losses"] == 1
    assert sc["wins"] == 1
    assert sc["unmatched_sells"] == 0
    # Net USD: real loss (~-$14.90) + real win (~+$12.65) < 0 (NOT inflated fake wins!)
    assert sc["net_usd"] < 0.0

    # Temporal stability: advancing clock 1h with zero new fills must keep overlapping closed pairs immutable.
    violations = audit_scorecard_temporal_invariants(
        intents, t_early=now_s - 1.0 * h, t_late=now_s, scope="crypto", lookback_hours=48.0
    )
    assert violations == []

    # Same pre-cutoff boundary tested on compute_ai_attribution (lookback_days=2.0 -> 48h) AND execution_audit actors.
    audit_recs = [
        {
            "ts": now_s - 51.8 * h,
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "order_id": "oid_b1",
            "client_order_id": "ai_exec_b1",
            "side": "BUY",
            "event": "filled",
            "filled_qty": 6.0,
            "price": 66.15,
            "cost_usd": 396.9,
        },
        {
            "ts": now_s - 45.5 * h,
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "order_id": "oid_s1",
            "client_order_id": "ai_exec_s1",
            "side": "SELL",
            "event": "filled",
            "filled_qty": 6.0,
            "price": 63.72,
            "cost_usd": 382.32,
        },
        {
            "ts": now_s - 40.4 * h,
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "order_id": "oid_b2",
            "client_order_id": "ai_exec_b2",
            "side": "BUY",
            "event": "filled",
            "filled_qty": 11.0,
            "price": 62.35,
            "cost_usd": 685.85,
        },
        {
            "ts": now_s - 39.7 * h,
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "order_id": "oid_s2",
            "client_order_id": "ai_exec_s2",
            "side": "SELL",
            "event": "filled",
            "filled_qty": 11.0,
            "price": 63.55,
            "cost_usd": 699.05,
        },
    ]
    attr = evaluate_ai_attribution(
        intents,
        now_ts=now_s,
        lookback_days=2.0,
        scope="crypto",
        audit_records=audit_recs,
    )
    # Only the 3 in-window intents count toward 48h fill volume, yet LIFO matches all 2 real round-trips accurately.
    assert attr["ai_filled_total"] == 3
    assert attr["ai_summary"]["closed_trades"] == 2
    assert attr["ai_summary"]["wins"] == 1
    assert attr["ai_summary"]["losses"] == 1
    assert attr["ai_summary"]["realized_net_usd"] < 0.0
    # Execution audit actor comparison must also match the pre-window BUY and report negative net_usd (not fake reload win).
    ai_audit = attr["execution_audit_ai_vs_bot"]["by_actor"]["AI"]
    assert attr["execution_audit_ai_vs_bot"]["total_filled_orders"] == 3
    assert ai_audit["matched_round_trips"] == 2
    assert ai_audit["realized_net_usd"] < 0.0


def test_lifo_window_helper_excludes_pre_window_open_buys_and_closed_exits() -> None:
    rows = [
        {"ts": 100.0, "inst_key": ("binance", "BTC", ("USD",)), "side": "BUY", "px": 50000.0, "qty": 0.1, "usd": 5000.0},
        {"ts": 200.0, "inst_key": ("binance", "BTC", ("USD",)), "side": "SELL", "px": 51000.0, "qty": 0.1, "usd": 5100.0},
        {"ts": 250.0, "inst_key": ("binance", "ETH", ("USD",)), "side": "BUY", "px": 2000.0, "qty": 1.0, "usd": 2000.0},
        {"ts": 900.0, "inst_key": ("binance", "ETH", ("USD",)), "side": "SELL", "px": 1900.0, "qty": 1.0, "usd": 1900.0},
        {"ts": 150.0, "inst_key": ("binance", "TAO", ("USD",)), "side": "BUY", "px": 180.0, "qty": 2.0, "usd": 360.0},
    ]
    closed, open_b, open_s = match_filled_intent_rows_lifo_in_window(rows, cutoff_ts=500.0)
    assert len(closed) == 1
    assert closed[0][0] == "BUY->SELL"
    assert closed[0][1]["px"] == 2000.0 and closed[0][2]["px"] == 1900.0
    # Pre-window open BUY (TAO @ ts=150) is filtered out by post-match cutoff=500.
    assert open_b == []
    assert open_s == []


def test_timed_quote_alignment_and_arb_consistency() -> None:
    now_s = 1_700_000_100.0
    ob_a = TimedQuote.from_raw(61.635, now_s - 1.0, source="ob_mid")
    ob_b = TimedQuote.from_raw(61.640, now_s - 1.5, source="ob_mid")
    spot_a = TimedQuote.from_raw(61.636, source="spot")
    spot_b = TimedQuote.from_raw(61.641, source="spot")
    pair = resolve_aligned_quote_pair(ob_a, ob_b, spot_a, spot_b, now_ts=now_s)
    assert pair is not None
    assert pair[0] == ob_a and pair[1] == ob_b
    assert quote_spread_bps(pair[0], pair[1]) == pytest.approx(-0.8, abs=0.1)

    # Skewed OB timestamps with consistent live spot fall back to aligned spot quotes.
    stale_ob_b = TimedQuote.from_raw(61.640, now_s - 25.0, source="ob_mid")
    pair_fb = resolve_aligned_quote_pair(ob_a, stale_ob_b, spot_a, spot_b, now_ts=now_s)
    assert pair_fb == (spot_a, spot_b)

    # Skewed OB timestamps with a badly diverged (>1%) stale spot refuse to corrupt the spread with stale spot.
    bad_spot_b = TimedQuote.from_raw(55.0, source="spot")
    pair_guard = resolve_aligned_quote_pair(ob_a, stale_ob_b, spot_a, bad_spot_b, now_ts=now_s)
    assert pair_guard == (ob_a, stale_ob_b)

    # End-to-end mutual symmetry in compute_cross_venue_arb_metrics
    micro = {
        "HYPEUSDC": {"venue": "hyperliquid", "ob_mid_price": 61.635, "_ob_raw_ts": now_s - 1.0, "spread_bps": 0.2},
        "HYPEUSD": {"venue": "kraken", "ob_mid_price": 61.640, "_ob_raw_ts": now_s - 1.5, "spread_bps": 1.6},
    }
    pt = {"HYPEUSDC": {"price": 61.635}, "HYPEUSD": {"price": 61.640}}
    compute_cross_venue_arb_metrics("HYPEUSDC", micro["HYPEUSDC"], pt["HYPEUSDC"], micro, pt, now_ts=now_s)
    compute_cross_venue_arb_metrics("HYPEUSD", micro["HYPEUSD"], pt["HYPEUSD"], micro, pt, now_ts=now_s)
    assert micro["HYPEUSDC"]["cross_venue_arb_bps"] == pytest.approx(-micro["HYPEUSD"]["cross_venue_arb_bps"], abs=0.2)

    # Pass 6 regression: aged same-sweep OB mid drifted >5bps behind live spot with tighter spot spread switches to spot
    micro_drift = {
        "HYPEUSDC": {"venue": "hyperliquid", "ob_mid_price": 63.5375, "_ob_raw_ts": now_s - 21.4, "spread_bps": 0.4},
        "HYPEUSD": {"venue": "kraken", "ob_mid_price": 63.585, "_ob_raw_ts": now_s - 18.8, "spread_bps": 1.6},
    }
    pt_drift = {"HYPEUSDC": {"price": 63.6155}, "HYPEUSD": {"price": 63.59}}
    compute_cross_venue_arb_metrics("HYPEUSDC", micro_drift["HYPEUSDC"], pt_drift["HYPEUSDC"], micro_drift, pt_drift, now_ts=now_s)
    compute_cross_venue_arb_metrics("HYPEUSD", micro_drift["HYPEUSD"], pt_drift["HYPEUSD"], micro_drift, pt_drift, now_ts=now_s)
    assert micro_drift["HYPEUSDC"]["cross_venue_arb_bps"] == pytest.approx(4.0, abs=0.1)
    assert micro_drift["HYPEUSD"]["cross_venue_arb_bps"] == pytest.approx(-4.0, abs=0.1)

    # Guardrail: stale thin-venue last-trade spot (>5bps from tight L2 mids, wider spot spread) MUST NOT override L2 mids
    micro_tight = {
        "HYPEUSDC": {"venue": "hyperliquid", "ob_mid_price": 63.615, "_ob_raw_ts": now_s - 5.0, "spread_bps": 0.4},
        "HYPEUSD": {"venue": "kraken", "ob_mid_price": 63.615, "_ob_raw_ts": now_s - 6.0, "spread_bps": 1.6},
    }
    pt_stale_trade = {"HYPEUSDC": {"price": 63.615}, "HYPEUSD": {"price": 63.550}}
    compute_cross_venue_arb_metrics("HYPEUSDC", micro_tight["HYPEUSDC"], pt_stale_trade["HYPEUSDC"], micro_tight, pt_stale_trade, now_ts=now_s)
    compute_cross_venue_arb_metrics("HYPEUSD", micro_tight["HYPEUSD"], pt_stale_trade["HYPEUSD"], micro_tight, pt_stale_trade, now_ts=now_s)
    assert micro_tight["HYPEUSDC"]["cross_venue_arb_bps"] == pytest.approx(0.0, abs=0.1)
    assert micro_tight["HYPEUSD"]["cross_venue_arb_bps"] == pytest.approx(0.0, abs=0.1)


def test_single_path_portfolio_normalizer_filters_ghosts_and_reconciles_quote_breakdown(tmp_path) -> None:
    """derive_runtime_portfolio_view enforces registry ghost filtering and quote breakdown reconciliation uniformly."""
    (tmp_path / "instruments.conf").write_text(
        "[KRAKEN_ANT]\n"
        "role.mt = no\n"
        "role.tradeall_fire = no\n"
        "role.kalman_primary = no\n"
        "role.trailing = no\n"
        "role.assetguardian = no\n"
        "role.archive = yes\n"
        "role.rtrade = no\n"
        "ai.tradable = no\n"
        "provider = kraken\n"
        "symbol = ANTxUSD\n"
        "base = ANTx\n"
        "quote = USD\n"
        "enabled = yes\n"
        "isolation = own_ledger\n"
        "market_hours = 24x7\n"
        "\n"
        "[KRAKEN_SPCXX]\n"
        "role.mt = no\n"
        "role.tradeall_fire = no\n"
        "role.kalman_primary = no\n"
        "role.trailing = no\n"
        "role.assetguardian = no\n"
        "role.archive = yes\n"
        "role.rtrade = no\n"
        "ai.tradable = yes\n"
        "provider = kraken\n"
        "symbol = SPCXxUSD\n"
        "base = SPCXx\n"
        "quote = USD\n"
        "enabled = yes\n"
        "isolation = own_ledger\n"
        "market_hours = 24x7\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir()
    now_s = 1_700_000_000.0
    positions = [
        {"venue": "kraken", "symbol": "ANTxUSD", "base": "ANTx", "quote": "USD", "free_base": 1.0, "free_quote": 1660.0, "price": 82.0},
        {
            "venue": "kraken",
            "symbol": "SPCXxUSD",
            "base": "SPCXx",
            "quote": "USD",
            "free_base": 12.0,
            "free_quote": 1660.02,
            "free_quote_breakdown": {"USD": 1100.0, "USDC": 10.0},  # stale >5% mismatch
            "price": 127.3,
        },
        {
            "venue": "kraken",
            "symbol": "SPCXxUSD",  # duplicate
            "base": "SPCXx",
            "quote": "USD",
            "free_base": 12.0,
            "free_quote": 1660.02,
            "price": 127.3,
        },
    ]
    derive_runtime_portfolio_view(
        [],
        positions,
        {"kraken:USD": {"venue": "kraken", "asset": "USD", "free": 1660.02}},
        {},
        {"SPCXxUSD": {"price": 127.3}},
        {},
        {},
        now_ts_oo=now_s,
        gateway_max_usd=2000.0,
        cache_dir=str(cache_dir),
        fresh_bal_cache_bd={("kraken", "USD"): {"USD": 1657.71, "USDC": 0.56, "USDG": 1.75}},
    )
    assert [p["symbol"] for p in positions] == ["SPCXxUSD"]
    assert positions[0]["free_quote_breakdown"] == {"USD": 1657.71, "USDC": 0.56, "USDG": 1.75}

    # If no fresh breakdown matches updated free_quote (e.g., >5% stale), stale breakdown is stripped instead of rendered.
    positions_stale = [
        {
            "venue": "kraken",
            "symbol": "SPCXxUSD",
            "base": "SPCXx",
            "quote": "USD",
            "free_base": 12.0,
            "free_quote": 500.0,
            "free_quote_breakdown": {"USD": 1657.71},
            "price": 127.3,
        }
    ]
    derive_runtime_portfolio_view(
        [],
        positions_stale,
        {"kraken:USD": {"venue": "kraken", "asset": "USD", "free": 500.0}},
        {},
        {"SPCXxUSD": {"price": 127.3}},
        {},
        {},
        now_ts_oo=now_s,
        gateway_max_usd=2000.0,
        cache_dir=str(cache_dir),
    )
    assert "free_quote_breakdown" not in positions_stale[0]


def test_prompt_and_snapshot_invariant_verifier_passes_clean_and_catches_bugs() -> None:
    clean_snap = {
        "prices_and_trends": {
            "BTCUSDC": {
                "price": 60000.0,
                "low_24h": 58000.0,
                "high_24h": 62000.0,
                "pos_24h_pct": 50.0,
                "major_high": 62000.0,
                "major_low": 58000.0,
            }
        },
        "microstructure": {
            "HYPEUSDC": {"cross_venue_peer": "HYPEUSD", "cross_venue_arb_bps": -0.8, "ob_mid_price": 61.635, "bid_wall_px": 61.5, "ask_wall_px": 61.8},
            "HYPEUSD": {"cross_venue_peer": "HYPEUSDC", "cross_venue_arb_bps": 0.8, "ob_mid_price": 61.640},
        },
        "portfolio_summary": {
            "portfolio_risk": {
                "crypto_nav_usd": 10000.0,
                "invested_usd": 1500.0,
                "free_cash_usd": 7600.0,
                "locked_quote_usd": 900.0,
                "venue_nav_usd": {"binance": 6000.0, "kraken": 4000.0},
            },
            "tradable_positions": [
                {"venue": "kraken", "symbol": "SPCXxUSD", "free_quote": 1660.02, "free_quote_breakdown": {"USD": 1657.71, "USDC": 0.56, "USDG": 1.75}}
            ],
        },
    }
    assert audit_snapshot_invariants(clean_snap, non_tradable_symbols={"ANTxUSD"}) == []

    # Intentionally inject multiple known bug classes and assert every single one is caught.
    broken_snap = {
        "prices_and_trends": {
            "BTCUSDC": {
                "price": 63000.0,
                "low_24h": 58000.0,
                "high_24h": 62000.0,
                "pos_24h_pct": 50.0,  # should be 100%
                "major_high": 62000.0,  # live price > major_high
            }
        },
        "microstructure": {
            "HYPEUSDC": {"cross_venue_peer": "HYPEUSD", "cross_venue_arb_bps": -15.0, "ob_mid_price": 61.6, "bid_wall_px": 63.0},
            "HYPEUSD": {"cross_venue_peer": "HYPEUSDC", "cross_venue_arb_bps": 0.8},
        },
        "portfolio_summary": {
            "portfolio_risk": {
                "crypto_nav_usd": 10000.0,
                "invested_usd": 1500.0,
                "free_cash_usd": 7000.0,
                "locked_quote_usd": 900.0,
                "venue_nav_usd": {"binance": 5000.0, "kraken": 4000.0},
            },
            "tradable_positions": [
                {"venue": "kraken", "symbol": "ANTxUSD", "free_quote": 1660.0, "free_quote_breakdown": {"USD": 1000.0}},
            ],
        },
    }
    codes = {v.code for v in audit_snapshot_invariants(broken_snap, non_tradable_symbols={"ANTxUSD"})}
    assert {
        "NAV_CONSERVATION",
        "NO_NON_TRADABLE_GHOSTS",
        "FREE_QUOTE_BREAKDOWN_CONSISTENCY",
        "CROSS_VENUE_ARB_SYMMETRY",
        "RANGE_POS_MATH",
        "SWING_WAVE_EXTREMES",
        "ORDERBOOK_WALL_ORDERING",
    }.issubset(codes)

    # Rendered prompt text audit catches prompt-level math regressions directly.
    good_prompt = (
        "  - BTCUSDC: Price=60000.0 | 24h_range=[58000.0..62000.0] (pos=50.0%)\n"
        "  - HYPEUSDC: arb_vs_HYPEUSD=-0.8bps\n"
        "  - HYPEUSD: arb_vs_HYPEUSDC=+0.8bps\n"
        "  * Portfolio Risk Engine: crypto_nav=$10,000.00, invested=$1,500.00, free_cash=$7,600.00 (76.0%), locked_quote=$900.00 (9.0%), venues(binance=$6,000.00, kraken=$4,000.00)\n"
        "    - [kraken] SPCXxUSD: free_SPCXx=12.0 ($1500 USD), free_USD=$1660.02 (USD=$1,657.71, USDC=$0.56, USDG=$1.75), limits(min_notional=$1)\n"
    )
    assert audit_rendered_prompt_text(good_prompt, non_tradable_symbols={"ANTxUSD"}) == []

    bad_prompt = (
        "  - BTCUSDC: Price=60000.0 | 24h_range=[58000.0..62000.0] (pos=12.0%)\n"
        "  - HYPEUSDC: arb_vs_HYPEUSD=-12.0bps\n"
        "  - HYPEUSD: arb_vs_HYPEUSDC=+0.8bps\n"
        "  * Portfolio Risk Engine: crypto_nav=$10,000.00, invested=$1,500.00, free_cash=$7,000.00 (70.0%), locked_quote=$900.00 (9.0%), venues(binance=$5,000.00, kraken=$4,000.00)\n"
        "    - [kraken] ANTxUSD: free_ANTx=1.0 ($82 USD), free_USD=$1660.02 (USD=$900.00), limits(min_notional=$1)\n"
    )
    bad_codes = {v.code for v in audit_rendered_prompt_text(bad_prompt, non_tradable_symbols={"ANTxUSD"})}
    assert {
        "PROMPT_NAV_CONSERVATION",
        "PROMPT_NO_NON_TRADABLE_GHOSTS",
        "PROMPT_FREE_QUOTE_BREAKDOWN",
        "PROMPT_RANGE_POS_MATH",
        "PROMPT_CROSS_VENUE_ARB_SYMMETRY",
    }.issubset(bad_codes)

    # Extended rendered prompt invariants catch vol_profile order/deltas, session_vwap delta,
    # OB imbalance/walls, T212 static precision regressions, and sub-gateway-min caps.
    ext_bad_prompt = (
        "  * NVDA_US_EQ: Price=$150.00 | vol_profile(POC=160.0[+5.00%], VAL=145.0[+3.45%], VAH=155.0[-3.23%], va_pos=50.0%, vp_source=REAL_VOL) "
        "| session_vwap=$140.00 (+1.00%, z=+1.0, prev_rth)\n"
        "  * BTCUSDC: ob_imbalance=0.900 (bid_depth=$50000.0, ask_depth=$50000.0), bid_wall=61000.0 ($10000.0, dist=+1.67%), ask_wall=59000.0 ($10000.0, dist=-1.67%), ob_mid=60000.0\n"
        "    - [t212] RGNT_US_EQ: free_RGNT_US_EQ=3.93 ($3.54 USD), free_USD=$608.63, px=0.9, limits(min_notional=$1, min_qty=0.001, step=0.001, tick=0.01, max_buy=$605.59, max_sell=$3.54)\n"
    )
    ext_codes = {v.code for v in audit_rendered_prompt_text(ext_bad_prompt, gateway_min_usd=10.0)}
    assert {
        "PROMPT_VOL_PROFILE_ORDER",
        "PROMPT_VOL_PROFILE_DELTA",
        "PROMPT_SESSION_VWAP_DELTA",
        "PROMPT_OB_IMBALANCE_MATH",
        "PROMPT_OB_WALL_ORDERING",
        "PROMPT_VENUE_PRECISION",
        "PROMPT_SUB_GATEWAY_MIN_CAP",
    }.issubset(ext_codes)


def test_frozen_resolved_plan_status_persists_write_once_and_survives_4h_bar_rollover(tmp_path) -> None:
    """Once a filled plan hits TARGET_HIT on 5m bars and is frozen in durable state, coarse 4h bars never flip it to INVALIDATED."""
    from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway

    ws = tmp_path / "ws"
    (ws / "cachedb").mkdir(parents=True)
    (ws / "order_guard.conf").write_text(
        "autonomous_trading_mode = shadow\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n",
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb", mode="shadow")

    t0 = 1_800_000_000.0
    buy_intent = {
        **_filled_intent("buy_plan_1", t0, "BUY", "ARBUSDC", "binance", 0.1100, 1000.0),
        "target_px": 0.1115,
        "invalidation_px": 0.1080,
    }
    assert gw.save_all_intents([buy_intent]) is True

    # 1. Within 24h on fine 5m bars ([ts, close, vol, high, low]):
    #    bar 1 hits target (high=0.1122), bar 2 later reverses past invalidation (low=0.1075).
    fine_bars = [
        [t0 + 300.0, 0.1118, 100.0, 0.1122, 0.1098],
        [t0 + 600.0, 0.1078, 100.0, 0.1115, 0.1075],
    ]
    newly_resolved: dict[str, str] = {}
    cal_fine = evaluate_ai_calibration_feedback(
        gw.load_all_intents(),
        now_ts=t0 + 3600.0,
        live_prices={"binance:ARBUSDC": 0.1078},
        price_bars_by_symbol={"ARBUSDC": fine_bars},
        lookback_days=7.0,
        scope="crypto",
        newly_resolved_out=newly_resolved,
    )
    assert cal_fine["by_side"]["BUY"]["TARGET_HIT"] == 1
    assert cal_fine["by_side"]["BUY"]["INVALIDATED"] == 0
    assert newly_resolved == {"buy_plan_1": "TARGET_HIT"}

    # 2. Persist write-once via AutonomousIntentGateway; subsequent conflicting write must be ignored.
    assert gw.persist_resolved_trade_plan_statuses(newly_resolved, now_ts=t0 + 3600.0) == 1
    assert gw.persist_resolved_trade_plan_statuses({"buy_plan_1": "INVALIDATED"}, now_ts=t0 + 7200.0) == 0

    persisted = gw.load_all_intents()
    assert persisted[0]["resolved_plan_status"] == "TARGET_HIT"
    assert persisted[0]["resolved_plan_ts"] == pytest.approx(t0 + 3600.0)

    # 3. Past 24h rollover into coarse 4h bar ([ts, close, vol, high, low]) spanning BOTH target and invalidation:
    #    verify unfrozen intent WOULD flip to INVALIDATED, while frozen persisted intent stays TARGET_HIT across all evaluators!
    coarse_4h_bars = [
        [t0 + 14400.0, 0.1078, 5000.0, 0.1125, 0.1075],
    ]
    unfrozen_cal = evaluate_ai_calibration_feedback(
        [buy_intent],
        now_ts=t0 + 90000.0,
        live_prices={"binance:ARBUSDC": 0.1078},
        price_bars_by_symbol={"ARBUSDC": coarse_4h_bars},
        lookback_days=7.0,
        scope="crypto",
    )
    assert unfrozen_cal["by_side"]["BUY"]["INVALIDATED"] == 1

    recheck_resolved: dict[str, str] = {}
    cal_4h = evaluate_ai_calibration_feedback(
        persisted,
        now_ts=t0 + 90000.0,
        live_prices={"binance:ARBUSDC": 0.1078},
        price_bars_by_symbol={"ARBUSDC": coarse_4h_bars},
        lookback_days=7.0,
        scope="crypto",
        newly_resolved_out=recheck_resolved,
    )
    assert cal_4h["by_side"]["BUY"]["TARGET_HIT"] == 1
    assert cal_4h["by_side"]["BUY"]["INVALIDATED"] == 0
    assert recheck_resolved == {}

    attr_4h = evaluate_ai_attribution(
        persisted,
        now_ts=t0 + 90000.0,
        live_prices={"binance:ARBUSDC": 0.1120},
        price_bars_by_symbol={"ARBUSDC": coarse_4h_bars},
        lookback_days=7.0,
        scope="crypto",
    )
    assert attr_4h["trade_plan_calibration"]["status_counts"]["TARGET_HIT"] == 1
    assert attr_4h["trade_plan_calibration"]["status_counts"]["INVALIDATED"] == 0

    active_plans = summarize_active_ai_trade_plans(
        persisted,
        "crypto",
        t0 + 3600.0,
        lambda it, default=0.0: it.get("clamped_notional_usd", default),
        prices_and_trends={"ARBUSDC": {"price": 0.1120}},
        price_bars_by_symbol={"ARBUSDC": coarse_4h_bars},
    )
    assert active_plans and active_plans[0]["status"] == "TARGET_HIT"

    # 4. CLOSED_EARLY without price bars is NOT prematurely frozen, whereas with bars it IS frozen.
    early_intents = [
        {
            **_filled_intent("buy_early_1", t0, "BUY", "BTCUSDC", "binance", 60000.0, 0.01),
            "target_px": 62000.0,
            "invalidation_px": 58000.0,
        },
        _filled_intent("sell_early_1", t0 + 1800.0, "SELL", "BTCUSDC", "binance", 60200.0, 0.01),
    ]
    res_no_bars: dict[str, str] = {}
    evaluate_ai_calibration_feedback(
        early_intents,
        now_ts=t0 + 3600.0,
        live_prices={"binance:BTCUSDC": 60200.0},
        price_bars_by_symbol=None,
        newly_resolved_out=res_no_bars,
    )
    assert res_no_bars == {}

    res_with_bars: dict[str, str] = {}
    evaluate_ai_calibration_feedback(
        early_intents,
        now_ts=t0 + 3600.0,
        live_prices={"binance:BTCUSDC": 60200.0},
        price_bars_by_symbol={"BTCUSDC": [[t0 + 900.0, 60150.0, 50.0, 60300.0, 59900.0]]},
        newly_resolved_out=res_with_bars,
    )
    assert res_with_bars == {"buy_early_1": "CLOSED_EARLY"}


def test_lifo_window_bounds_pre_window_hydration_against_ancient_ghost_buys() -> None:
    """Weeks-old unmatched AI BUYs (sold by BOT/MANUAL on shared wallet) must not poison recent SELLs as fake -25% losses."""
    now_s = 1_800_000_000.0
    d = 86400.0
    intents = [
        # 25-day-old AI BUY that was sold weeks ago by a deterministic bot (absent from AI intent log)
        _filled_intent("ancient_b", now_s - 25.0 * d, "BUY", "HYPEUSDC", "hyperliquid", 90.0, 10.0),
        # Recent AI SELL of bot-bought inventory at $65 (should be standalone unmatched sell, NOT a -27.8% loss!)
        _filled_intent("recent_s", now_s - 1.0 * d, "SELL", "HYPEUSDC", "hyperliquid", 65.0, 10.0),
        # One real recent winning round-trip so scorecard is non-empty and reports unmatched_sells=1
        _filled_intent("win_b", now_s - 6.0 * 3600.0, "BUY", "BTCUSDC", "binance", 60000.0, 0.01),
        _filled_intent("win_s", now_s - 2.0 * 3600.0, "SELL", "BTCUSDC", "binance", 61200.0, 0.01),
    ]
    sc = evaluate_ai_decision_scorecard(intents, now_ts=now_s, window_trades=5, lookback_hours=48.0, scope="crypto")
    assert sc["count"] == 1
    assert sc["wins"] == 1
    assert sc["losses"] == 0
    assert sc["unmatched_sells"] == 1
    assert sc["net_usd"] > 0.0

    attr = evaluate_ai_attribution(intents, now_ts=now_s, lookback_days=7.0, scope="crypto")
    assert attr["ai_summary"]["closed_trades"] == 1
    assert attr["ai_summary"]["wins"] == 1
    assert attr["ai_summary"]["losses"] == 0
    assert attr["ai_summary"]["realized_net_usd"] > 0.0


def test_cycle11_12_acute_geo_escalation_gateway_min_snapshot_and_equity_ob_precision() -> None:
    """Verify Cycle 11 & 12 fixes:
    1. New acute unassessed geo headline escalates Delta-Gate to high-effort & urgent routing.
    2. BUY active trade plan clears symmetrically when effective_max_sell_usd == 0.0 (unsellable dust).
    3. derive_runtime_portfolio_view & PositionCostBasisEnrichmentEvaluator propagate gateway_min_usd
       and preserve T212 static precision.
    4. align_equity_orderbook_to_spot caps sub-dollar US equity OB quotes to <=4 decimal places.
    """
    from types import SimpleNamespace
    from intelligence.sentiment.evaluators.microstructure_evaluator import align_equity_orderbook_to_spot
    from intelligence.sentiment.evaluators.portfolio_evaluator import enrich_positions_with_orders_and_cycles
    from orchestratorOS.supervisor.crypto_executor_delta_gate import (
        evaluate_crypto_executor_delta_gate,
        is_urgent_delta_gate_wakeup,
    )

    t0 = 1_800_000_000.0
    acute_note = "BREAKING: Emergency missile strike hits Strait of Hormuz oil tanker"
    sensors_acute = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 60500.0}},
        microstructure={},
        portfolio_summary={"tradable_positions": [], "open_orders": [], "recent_orders": {}},
        sentiment_advisor={"market_bias": "NEUTRAL", "recommended_action": "HOLD"},
        geopolitical_threat={
            "threat_level": "NORMAL",
            "recommended_brake": "NONE",
            "risk_score": 0.15,
            "live_unassessed_high_sev_note": acute_note,
        },
        source_timestamps={},
    )
    prev_hold = {
        "ts": t0 - 300.0,
        "model_used": "gemini-4-neon-medium",
        "market_trading_decisions": [{"decision": "HOLD", "symbol": "BTCUSDC"}],
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 60500.0},
            "macro_ts": t0 - 600.0,
            "macro_verdict": "NEUTRAL||HOLD|",
            "geo_ts": t0 - 1200.0,
            "geo_verdict": "NORMAL|NONE",
            "latest_fill_ts": 0.0,
            "open_order_ids": [],
            "order_attention_flags": {},
            "plan_states": {},
        },
    }
    skip_a, rsn_a, high_a, meta_a = evaluate_crypto_executor_delta_gate(sensors_acute, prev_hold, now_ts=t0)
    assert skip_a is False
    assert rsn_a == "geo_unassessed_acute_headline"
    assert high_a is True
    assert is_urgent_delta_gate_wakeup(rsn_a) is True
    assert is_urgent_delta_gate_wakeup("max_idle_elapsed", sensors=sensors_acute, prev_eval=prev_hold) is True
    prev_ack = {**prev_hold, "ts": t0, "delta_gate_meta": meta_a}
    assert is_urgent_delta_gate_wakeup("max_idle_elapsed", sensors=sensors_acute, prev_eval=prev_ack) is False

    # 2. BUY plan clears when effective_max_sell_usd == 0.0 (e.g. $7 unsellable dust < $10 gateway min)
    buy_dust_intent = {
        **_filled_intent("buy_rgnt_1", t0 - 3600.0, "BUY", "RGNT_US_EQ", "t212", 0.90, 8.0),
        "target_px": 1.10,
        "invalidation_px": 0.80,
    }
    plans_dust = summarize_active_ai_trade_plans(
        [buy_dust_intent],
        "equities",
        t0,
        lambda it, default=0.0: it.get("clamped_notional_usd", default),
        tradable_positions=[
            {
                "venue": "t212",
                "symbol": "RGNT_US_EQ",
                "value_usd": 7.20,
                "effective_max_buy_usd": 500.0,
                "effective_max_sell_usd": 0.0,
            }
        ],
        prices_and_trends={"RGNT_US_EQ": {"price": 0.90}},
    )
    assert plans_dust == []

    # 3. PositionCostBasisEnrichmentEvaluator propagates gateway_min_usd and enforces T212 static precision
    pos_list = [
        {
            "venue": "t212",
            "symbol": "RGNT_US_EQ",
            "price": 0.90,
            "free_base": 3.93,
            "free_quote": 500.0,
            "value_usd": 3.54,
            "min_qty": 0.001,
            "step_size": 0.001,
            "tick_size": 0.001,
        }
    ]
    enrich_positions_with_orders_and_cycles(
        pos_list,
        {"RGNT_US_EQ": {"price": 0.90}},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        gateway_max_usd=2000.0,
        gateway_min_usd=10.0,
        now_ts=t0,
    )
    assert pos_list[0]["effective_max_sell_usd"] == 0.0
    assert (pos_list[0]["min_qty"], pos_list[0]["step_size"], pos_list[0]["tick_size"]) == (0.01, 0.01, 0.01)

    # 4. align_equity_orderbook_to_spot caps sub-dollar US equities to <=4 decimals (no 0.895001)
    rgnt_ob = {
        "best_bid": 0.8951,
        "best_ask": 0.9051,
        "ob_mid_price": 0.9001,
        "bid_wall_px": 0.8951,
        "ask_wall_px": 0.9051,
        "spread_bps": 111.1,
    }
    assert align_equity_orderbook_to_spot(rgnt_ob, 0.90) is True
    for k in ("best_bid", "best_ask", "ob_mid_price", "bid_wall_px", "ask_wall_px"):
        frac = f"{rgnt_ob[k]:.8f}".rstrip("0").partition(".")[2]
        assert len(frac) <= 4, f"{k}={rgnt_ob[k]} has >4 decimals"


def test_cycle13_closed_equity_pruning_open_order_wall_notes_and_plain_venue_specs() -> None:
    """Verify Cycle 13 fixes:
    1. Closed-market equities prune bottom_structure_6h, kalman_vel_z, and elapsed 3h/6h/12h horizons
       in both EquityRthSessionPolicy and CrossMarketContextEvaluator while preserving 24h/7d/slope_2_5h
       (and preserving 3h/6h/12h when market closed <180m ago).
    2. Open-limit-orders table surfaces blocking wall_queue_pos + wall details in Note
       (symmetrically for BUY and SELL) without cluttering FRONT_OF_* orders.
    3. Venue Specs table and inline limits emit plain decimals (no scientific notation 1e-05/1e-08),
       and audit_snapshot_invariants / audit_rendered_prompt_text validate all rows & stale closed-equity leaks.
    """
    from intelligence.sentiment.evaluators.asset_session_policy import EquityRthSessionPolicy
    from intelligence.sentiment.evaluators.tca_risk_evaluator import build_cross_market_context
    from orchestratorOS.supervisor.prompt_sections import (
        _format_open_limit_orders_table,
        _format_tradable_position_line,
        _format_venue_specs_table,
    )

    # 1a. Closed holiday/overnight equity (quote_age_min=751.2m = 12.5h) prunes intraday, bottom_6h, kalman_vel_z, 3h/6h/12h.
    pol = EquityRthSessionPolicy()
    holiday_entry = {
        "price": 0.90,
        "quote_age_min": 751.2,
        "chg_15m_pct": 0.1,
        "chg_1h_pct": -0.2,
        "chg_3h_pct": -0.25,
        "chg_6h_pct": 3.69,
        "chg_12h_pct": 12.5,
        "chg_24h_pct": 12.5,
        "chg_7d_pct": -1.1,
        "slope_2_5h": -0.00025,
        "kalman_vel": -0.12,
        "kalman_vel_std": 0.04,
        "kalman_vel_z": -2.78,
        "kalman_trend": -1,
        "bottom_structure_6h": "FRESH_6H_LOW_TEST",
        "prior_6h_low_px": 0.9023,
        "recent_1h_low_px": 0.90,
        "higher_low_vs_prior_pct": 0.5,
        "reclaim_above_prior_low_pct": 0.2,
    }
    holiday_m24 = dict(holiday_entry)
    pol.prune_stale_short_metrics(holiday_entry, holiday_m24, [], 1_800_000_000.0, post_rth_series_replaced=True)
    for pruned_k in (
        "chg_15m_pct", "chg_1h_pct", "chg_3h_pct", "chg_6h_pct", "chg_12h_pct",
        "kalman_vel", "kalman_vel_std", "kalman_vel_z", "kalman_trend",
        "bottom_structure_6h", "prior_6h_low_px", "recent_1h_low_px",
        "higher_low_vs_prior_pct", "reclaim_above_prior_low_pct",
    ):
        assert pruned_k not in holiday_entry, f"expected {pruned_k} pruned from entry"
        assert pruned_k not in holiday_m24, f"expected {pruned_k} pruned from m24"
    assert holiday_entry["chg_24h_pct"] == 12.5
    assert holiday_entry["chg_7d_pct"] == -1.1
    assert holiday_entry["slope_2_5h"] == pytest.approx(-0.00025)

    # 1b. Recently closed equity (45m ago) prunes 15m/1h/bottom_6h/kalman_vel_z but keeps 3h/6h/12h RTH changes.
    recent_closed = {
        "price": 151.3,
        "quote_age_min": 45.0,
        "chg_1h_pct": 0.4,
        "chg_3h_pct": 1.87,
        "chg_6h_pct": 2.33,
        "chg_12h_pct": 3.24,
        "kalman_vel_z": -0.69,
        "bottom_structure_6h": "HIGHER_LOW_DOUBLE_BOTTOM",
        "recent_1h_low_px": 150.0,
        "prior_6h_low_px": 149.0,
    }
    pol.prune_stale_short_metrics(recent_closed, {}, [], 1_800_000_000.0, post_rth_series_replaced=True)
    assert "chg_1h_pct" not in recent_closed and "kalman_vel_z" not in recent_closed and "bottom_structure_6h" not in recent_closed
    assert recent_closed["chg_3h_pct"] == 1.87 and recent_closed["chg_6h_pct"] == 2.33 and recent_closed["chg_12h_pct"] == 3.24

    # 1c. Cross-market equity bellwethers also prune elapsed 3h/6h/12h & bottom_structure_6h.
    cmc = build_cross_market_context(
        {
            "ANT_US_EQ": {
                "price": 84.29,
                "quote_age_min": 751.2,
                "chg_3h_pct": 1.97,
                "chg_6h_pct": -0.49,
                "chg_12h_pct": 7.8,
                "chg_24h_pct": 4.59,
                "bottom_structure_6h": "HIGHER_LOW_DOUBLE_BOTTOM",
                "prior_6h_low_px": 81.955,
                "recent_1h_low_px": 84.1,
            }
        },
        {},
    )
    ant_bw = cmc["equity_bellwethers"]["ANT_US_EQ"]
    assert "chg_3h_pct" not in ant_bw and "chg_6h_pct" not in ant_bw and "chg_12h_pct" not in ant_bw
    assert "bottom_structure_6h" not in ant_bw and "recent_1h_low_px" not in ant_bw
    assert ant_bw["chg_24h_pct"] == 4.59

    # 1d. Snapshot invariant catches leaked closed-equity stale keys in both prices_and_trends and equity_bellwethers.
    stale_snap = {
        "prices_and_trends": {
            "RGNT_US_EQ": {"price": 0.90, "quote_age_min": 751.2, "chg_6h_pct": 3.69, "bottom_structure_6h": "FRESH_6H_LOW_TEST"}
        },
        "portfolio_summary": {
            "cross_market_context": {
                "equity_bellwethers": {"ANT_US_EQ": {"price": 84.29, "quote_age_min": 751.2, "chg_6h_pct": -0.49}}
            }
        },
    }
    stale_vs = [v for v in audit_snapshot_invariants(stale_snap) if v.code == "CLOSED_EQUITY_STALE_METRICS"]
    assert len(stale_vs) == 2

    # 2. PortfolioPromptViewEvaluator preserves wall_queue_pos and open limit orders table surfaces blocking
    #    wall_queue_pos + wall px/usd symmetrically.
    from intelligence.sentiment.evaluators.prompt_view_evaluator import evaluate_portfolio_prompt_view

    raw_oo_list = [
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "side": "BUY",
            "price": 59680.0,
            "qty": 0.01508,
            "filled_qty": 0.0,
            "order_id": "10976647800",
            "actor": "AI",
            "age": "13.3h",
            "dist_from_spot_pct": -1.81,
            "fill_prob_1h_pct": 14.1,
            "wall_queue_pos": "DEEP_PASSIVE_BID",
            "bid_wall_ahead_px": 60711.36,
            "bid_wall_ahead_usd": 440480.0,
        },
        {
            "venue": "binance",
            "symbol": "ARBUSDC",
            "side": "BUY",
            "price": 0.1125,
            "qty": 2666.6,
            "filled_qty": 0.0,
            "order_id": "568650889",
            "actor": "AI",
            "age": "8.8h",
            "dist_from_spot_pct": -0.18,
            "fill_prob_1h_pct": 98.4,
            "wall_queue_pos": "FRONT_OF_BID_WALL",
        },
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "side": "SELL",
            "price": 63.0,
            "qty": 10.0,
            "filled_qty": 0.0,
            "order_id": "999",
            "actor": "AI",
            "age": "1.0h",
            "dist_from_spot_pct": 2.5,
            "fill_prob_1h_pct": 12.0,
            "wall_queue_pos": "FAR_ABOVE_ASK_WALL",
            "ask_wall_ahead_px": 61.5,
            "ask_wall_ahead_usd": 1250000.0,
        },
    ]
    pv_oo = evaluate_portfolio_prompt_view({"open_limit_orders": raw_oo_list}, asset_scope="crypto")
    oo_lines = "\n".join(_format_open_limit_orders_table(pv_oo["clean_open_limit_orders"]))
    assert "DEEP_PASSIVE_BID(wall=60711.36/$440.5K)" in oo_lines
    assert "FAR_ABOVE_ASK_WALL(wall=61.5/$1.25M)" in oo_lines
    assert "FRONT_OF_BID_WALL" not in oo_lines

    # 3. Venue Specs table & inline limits emit plain decimals (0.00001 / 0.00000001) and audit catches sci-notation too.
    vspec_lines = "\n".join(
        _format_venue_specs_table(
            [
                {
                    "venue": "binance",
                    "disp_symbol": "BTCUSDC",
                    "fee_tier": "STANDARD",
                    "maker_bps": 10.0,
                    "taker_bps": 10.0,
                    "min_notional_usd": 5.0,
                    "limit_items": [("min_qty=", 1e-05), ("step=", 1e-05), ("tick=", 0.01)],
                },
                {
                    "venue": "kraken",
                    "disp_symbol": "HYPEUSD",
                    "fee_tier": "TIER_0",
                    "maker_bps": 22.0,
                    "taker_bps": 37.0,
                    "min_notional_usd": 1.0,
                    "limit_items": [("min_qty=", 0.06), ("step=", 1e-08), ("tick=", 0.01)],
                },
            ]
        )
    )
    assert "1e-05" not in vspec_lines and "1e-08" not in vspec_lines
    assert "| 0.00001 | 0.00001 | 0.01 |" in vspec_lines
    assert "| 0.06 | 0.00000001 | 0.01 |" in vspec_lines
    pos_line = _format_tradable_position_line(
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "price": 60000.0,
            "free_base": 0.01,
            "value_usd": 600.0,
            "free_quote": 1000.0,
            "min_qty": 1e-05,
            "step_size": 1e-05,
            "tick_size": 0.01,
        },
        max_usd=2000.0,
        min_usd=10.0,
        include_static_specs=True,
    )
    assert "min_qty=0.00001, step=0.00001" in pos_line and "1e-05" not in pos_line
    sci_bad_t212 = "    | t212 | RGNT_US_EQ | T212_ZERO_COMM | 0 (0/0) | $1 | 1e-05 | 1e-05 | 0.01 |"
    sci_codes = {v.code for v in audit_rendered_prompt_text(sci_bad_t212)}
    assert "PROMPT_VENUE_PRECISION" in sci_codes


def test_cycle14_section0_recent_order_new_fill_rules_parity_and_active_plan_rr_invariant() -> None:
    """Verify Cycle 14 fixes:
    1. Section 0 new_fill trigger detects fresh BOT/MANUAL/resting fills from recent_orders (<=20m),
       promotes the filled symbol ahead of BTCUSDC in Section 3, ignores stale fills (>20m),
       deduplicates against last_cycle_execution_status, and formats tiny partial_fill rem without sci notation.
    2. Full rules prose references actual rendered open_limit_orders table labels (Dist, Fill1h, Note)
       instead of stale pre-table JSON keys (dist_from_spot_pct, fill_prob_1h_pct, recommended_front_run_px).
    3. audit_rendered_prompt_text validates unlinked Active AI Trade Plans dist% & RR math symmetrically.
    """
    from types import SimpleNamespace
    from botcore import topic_spec
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt

    t0 = 1_800_000_000.0
    sensors = SimpleNamespace(
        evaluated_at_ts=t0,
        prices_and_trends={
            "BTCUSDC": {"price": 60000.0, "chg_24h_pct": 1.0},
            "ARBUSDC": {"price": 0.1132, "chg_24h_pct": 5.0},
            "TAOUSDC": {"price": 182.8, "chg_24h_pct": 3.0},
        },
        microstructure={},
        portfolio_summary={
            "tradable_positions": [
                {"venue": "binance", "symbol": "BTCUSDC", "price": 60000.0, "free_base": 0.01, "value_usd": 600.0, "free_quote": 1000.0},
                {"venue": "binance", "symbol": "ARBUSDC", "price": 0.1132, "free_base": 2000.0, "value_usd": 226.4, "free_quote": 1000.0},
                {"venue": "binance", "symbol": "TAOUSDC", "price": 182.8, "free_base": 0.0, "value_usd": 0.0, "free_quote": 1000.0},
            ],
            "open_orders": [
                {
                    "venue": "binance",
                    "symbol": "BTCUSDC",
                    "side": "BUY",
                    "price": 59500.0,
                    "qty": 0.00008,
                    "filled_qty": 0.00001,
                    "status": "PARTIALLY_FILLED",
                    "order_id": "101",
                    "actor": "AI",
                }
            ],
            "last_cycle_execution_status": [
                {"venue": "binance", "symbol": "TAOUSDC", "side": "BUY", "status": "OPEN_RESTING", "limit_px": 180.5, "age_min": 5.0}
            ],
            "recent_orders": {
                "ARBUSDC": {
                    "last_buy": {"price": 0.1125, "qty": 2666.6, "ts_ms": (t0 - 180.0) * 1000.0, "actor": "BOT"},
                    "last_sell": {"price": 0.1093, "qty": 1000.0, "ts_ms": (t0 - 7200.0) * 1000.0, "actor": "AI"},
                },
                "TAOUSDC": {
                    "last_buy": {"price": 171.1, "qty": 4.0, "ts_ms": (t0 - 3600.0) * 1000.0, "actor": "AI"},
                },
            },
        },
        source_ages_sec={},
    )
    txt_cr = build_supervisor_prompt(
        sensors, None, spec=topic_spec("auto_cryptotrade_executor"), compact_rules=False, wake_reason="new_fill"
    )
    assert "ARBUSDC BUY FILLED@0.1125(BOT)" in txt_cr
    assert "0.1093" not in txt_cr.splitlines()[txt_cr.splitlines().index(next(l for l in txt_cr.splitlines() if l.startswith("- Trigger:")))]
    assert "BTCUSDC partial_fill 0.00001/0.00008(rem=0.00007)" in txt_cr
    assert "7e-05" not in txt_cr
    s3_cr = txt_cr[txt_cr.index("### 3. TRADABLE MARKETS"):]
    assert s3_cr.index("  * ARBUSDC:") < s3_cr.index("  * BTCUSDC:")

    # 2. Rules prose matches rendered open_limit_orders table labels in both crypto and equities.
    rules_cr = txt_cr.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    for stale_tok in ("dist_from_spot_pct", "fill_prob_1h_pct", "recommended_front_run_px"):
        assert stale_tok not in rules_cr
    assert "(`Dist`, `Fill1h`, `Note`; watch `[ob_stale]` when `ob_age > 30s`)" in rules_cr
    assert "re-anchor stale/far (`|Dist|>4%`) orders via `replace_open_orders: true`" in rules_cr
    assert "do NOT move limits toward spot to front-run walls" in rules_cr

    txt_eq = build_supervisor_prompt(
        SimpleNamespace(evaluated_at_ts=t0), None, spec=topic_spec("auto_sharetrade_executor"), compact_rules=False
    )
    rules_eq = txt_eq.split("LIVE TELEMETRY SNAPSHOT:", 1)[0]
    for stale_tok in ("dist_from_spot_pct", "fill_prob_1h_pct", "recommended_front_run_px"):
        assert stale_tok not in rules_eq
    assert "Audit `open_limit_orders` (`Dist`, `Fill1h`)" in rules_eq
    assert "re-anchor stale/far (`Fill1h<=5%` or `|Dist|>4%`)" in rules_eq

    # 3. PROMPT_ACTIVE_PLAN_RR_MATH validates unlinked FILLED & RESTING plans symmetrically (explicit @spot/@limit and legacy bare RR=).
    good_plans = (
        "    - [binance] ARBUSDC BUY@0.1125 (FILLED, spot=0.1132, age=0.4h): target=0.1156 (+2.12% vs_spot), invalidation=0.11 (-2.83% vs_spot), RR@spot=0.75x [ACTIVE]\n"
        "    - [t212] NVDA_US_EQ SELL@155.0 (RESTING, age=1.0h): target=145.0 (-6.45% vs_limit), invalidation=160.0 (+3.23% vs_limit), RR@limit=2.00x [ACTIVE]\n"
    )
    assert audit_rendered_prompt_text(good_plans) == []
    bad_plan_rr = (
        "    - [binance] ARBUSDC BUY@0.1125 (FILLED, spot=0.1132, age=0.4h): target=0.1156 (+5.00% vs_spot), invalidation=0.11 (-2.83% vs_spot), RR@spot=1.99x [ACTIVE]\n"
    )
    bad_vs = [v for v in audit_rendered_prompt_text(bad_plan_rr) if v.code == "PROMPT_ACTIVE_PLAN_RR_MATH"]
    assert len(bad_vs) == 2
    bad_anchor_tag = (
        "    - [binance] ARBUSDC BUY@0.1125 (FILLED, spot=0.1132, age=0.4h): target=0.1156 (+2.12% vs_spot), invalidation=0.11 (-2.83% vs_spot), RR@limit=0.75x [ACTIVE]\n"
    )
    bad_anc_vs = [v for v in audit_rendered_prompt_text(bad_anchor_tag) if v.code == "PROMPT_ACTIVE_PLAN_RR_MATH"]
    assert len(bad_anc_vs) == 1 and "rr_anchor" in bad_anc_vs[0].subject

    # 4. Linked open-order plan aligns dist% and RR@limit= to displayed exchange order price o_px even after an amend drift.
    from orchestratorOS.supervisor.prompt_sections import _format_open_limit_orders_table

    oo_amended_lines = "\n".join(
        _format_open_limit_orders_table(
            [
                {
                    "venue": "binance",
                    "symbol": "BTCUSDC",
                    "side": "BUY",
                    "price": 60000.0,
                    "qty": 0.01,
                    "filled_qty": 0.0,
                    "order_id": "202",
                    "actor": "AI",
                    "age": "0.5h",
                    "dist_from_spot_pct": -0.5,
                    "fill_prob_1h_pct": 40,
                }
            ],
            active_plans=[
                {
                    "venue": "binance",
                    "symbol": "BTCUSDC",
                    "side": "BUY",
                    "order_state": "RESTING",
                    "entry_px": 59500.0,
                    "target_px": 61200.0,
                    "target_dist_pct": 2.86,
                    "invalidation_px": 58800.0,
                    "invalidation_dist_pct": -1.18,
                    "status": "ACTIVE",
                }
            ],
        )
    )
    assert "61200.0(+2.00%)/58800.0(-2.00%) RR@limit=1.00x [ACTIVE]" in oo_amended_lines
    assert audit_rendered_prompt_text(oo_amended_lines) == []
    bad_oo_pct = oo_amended_lines.replace("61200.0(+2.00%)", "61200.0(+5.00%)")
    assert any(v.code == "PROMPT_OPEN_ORDER_RR_MATH" and v.subject.endswith(":target") for v in audit_rendered_prompt_text(bad_oo_pct))

    # 5. Terminal plans (INVALIDATED / TARGET_HIT) omit misleading forward RR@spot, and active_retry_queue renders cleanly without raw dict repr.
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section

    sec1_lines = "\n".join(
        _format_portfolio_section(
            {
                "active_ai_trade_plans": [
                    {
                        "venue": "binance",
                        "symbol": "ARBUSDC",
                        "side": "BUY",
                        "order_state": "FILLED",
                        "entry_px": 0.1125,
                        "spot_px": 0.1112,
                        "target_px": 0.1156,
                        "target_dist_pct": 3.96,
                        "invalidation_px": 0.11,
                        "invalidation_dist_pct": -1.08,
                        "status": "INVALIDATED",
                        "age_h": 2.0,
                    },
                    {
                        "venue": "hyperliquid",
                        "symbol": "HYPEUSDC",
                        "side": "BUY",
                        "order_state": "FILLED",
                        "entry_px": 59.5,
                        "spot_px": 60.0,
                        "target_px": 61.5,
                        "target_dist_pct": 2.5,
                        "invalidation_px": 58.5,
                        "invalidation_dist_pct": -2.5,
                        "status": "ACTIVE",
                        "age_h": 0.5,
                    },
                ],
                "active_retry_queue": [
                    {
                        "venue": "binance",
                        "symbol": "ARBUSDC",
                        "side": "BUY",
                        "qty": 63039.4,
                        "requested_price": 0.110611,
                        "kind": "trend_confirmed_up",
                        "attempts": 1,
                        "last_failure_reason": "qty_zero_after_policy",
                        "age_min": 19.9,
                    }
                ],
            },
            asset_scope="crypto",
            now_ts=t0,
        )
    )
    arb_plan_ln = next(l for l in sec1_lines.splitlines() if "ARBUSDC BUY@0.1125" in l)
    hype_plan_ln = next(l for l in sec1_lines.splitlines() if "HYPEUSDC BUY@59.5" in l)
    assert "[INVALIDATED]" in arb_plan_ln and "RR@spot=" not in arb_plan_ln
    assert "RR@spot=1.00x [ACTIVE]" in hype_plan_ln
    assert "{'venue':" not in sec1_lines
    assert "[binance] ARBUSDC BUY (qty=63039.4, px=0.110611, kind=trend_confirmed_up, attempts=1, reason=qty_zero_after_policy, age=19.9m)" in sec1_lines
    assert audit_rendered_prompt_text(sec1_lines) == []

    # 6. Bot runtime states (assetguardian / monitortrades / smart_stop_loss) render without raw Python dicts,
    #    RAW_PYTHON_DICT hygiene catches any leaked dict repr, and _BOTTOM_6H_RE validates live `reclaim=` math.
    rt_lines = "\n".join(
        _format_portfolio_section(
            {
                "assetguardian_state": {"BTCUSDC": {"buy": {"active": True, "tier": 1, "drawdown_pct": -4.2}}},
                "monitortrades_active_state": {"tp_ride_state": {"BTCUSDC": {"peak_px": 61200.0}}},
                "smart_stop_loss_state": {"TAOUSDC": {"armed": True, "trigger_px": 175.0}},
            },
            asset_scope="crypto",
            now_ts=t0,
        )
    )
    assert "BTCUSDC: buy(active=true, tier=1, drawdown_pct=-4.2)" in rt_lines
    assert "tp_ride_state: BTCUSDC(peak_px=61200.0)" in rt_lines
    assert "TAOUSDC: armed=true, trigger_px=175.0" in rt_lines
    assert audit_rendered_prompt_text(rt_lines) == []
    assert any(
        v.code == "PROMPT_NUMERIC_HYGIENE" and v.subject == "RAW_PYTHON_DICT"
        for v in audit_rendered_prompt_text("LIVE TELEMETRY SNAPSHOT:\n  * Active Queued Retry Orders: [{'venue': 'binance'}]\n")
    )
    good_reclaim = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "  * HYPEUSDC: Price=$60.763\n"
        "    - Trend: 24h_range=[56.281, 62.785] pos_24h=68.9% (dd_high=-3.22%, bounce_low=+7.96%, span=11.56%) "
        "| 15m_range=[60.442, 60.892] pos_15m=71.3% | bottom_6h(prior_low=59.6365, 1h_low=59.4845, reclaim=+1.89%)\n"
    )
    assert audit_rendered_prompt_text(good_reclaim) == []
    bad_reclaim = good_reclaim.replace("reclaim=+1.89%", "reclaim=+8.50%")
    assert any(
        v.code == "PROMPT_BOTTOM_STRUCTURE_MATH" and v.subject == "HYPEUSDC:reclaim"
        for v in audit_rendered_prompt_text(bad_reclaim)
    )


def test_prompt_nav_conservation_independent_of_venue_breakdown() -> None:
    """NAV sums must be validated through the real formatter even when the optional venues(...) breakdown is absent."""
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section

    broken = {"unified_nav_usd": 100.0, "invested_exposure_usd": 30.0, "global_free_cash_usd": 50.0}
    consistent = {"unified_nav_usd": 100.0, "invested_exposure_usd": 30.0, "global_free_cash_usd": 70.0}
    for scope in ("crypto", "equities", "all"):
        for pre in (broken, consistent):
            for breakdown in (None, {"binance": 60.0, "kraken": 40.0}):
                ps = {"portfolio_risk_engine": dict(pre)}
                if breakdown is not None:
                    ps["portfolio_risk_engine"]["venue_nav_breakdown_usd"] = breakdown
                rendered = "\n".join(_format_portfolio_section(ps, asset_scope=scope))
                has_venues = "venues(" in rendered
                assert has_venues == (breakdown is not None), (scope, rendered)
                codes = {v.code for v in audit_rendered_prompt_text(rendered)}
                if pre is broken:
                    assert "PROMPT_NAV_CONSERVATION" in codes, (scope, breakdown, rendered)
                else:
                    assert "PROMPT_NAV_CONSERVATION" not in codes, (scope, breakdown, rendered)


def test_prompt_text_contracts_match_real_formatter_output() -> None:
    """Text-audit regexes must parse what the formatters actually emit: optional LH Swings column, comma thousands,
    compact CVD, MARKET fills, depth_1pct-only orderbooks, bare plans=N and the pre-IPO None sentinel."""
    from intelligence.sentiment.evaluators.long_horizon_evaluator import format_long_horizon_section_lines

    # 1. Long-Horizon rows: crypto scope keeps compact 12m Swings (with now: anchor) while omitting 3y Range,
    #    and $1k-$10k prices render with comma thousands; both must still be parsed and math-checked.
    item = {
        "low_52w": 1800.0, "high_52w": 4000.0, "low_horizon": 1200.0, "high_horizon": 4800.0,
        "ma50": 3000.0, "ma200": 2800.0, "ytd_ref": 2500.0, "ref_30d": 2900.0, "ref_90d": 3100.0,
        "swings": [{"ym": "25-03", "px": 2000.0}, {"ym": "25-09", "px": 3800.0}],
    }
    snap = {"items": {"ETHUSDC": item}, "months": 36}
    pt = {"ETHUSDC": {"price": 3000.0}}
    crypto = "\n".join(format_long_horizon_section_lines(snap, prices_and_trends=pt, asset_scope="crypto"))
    assert "Swings (12m" in crypto and "3y Range" not in crypto and "now:3,000" in crypto and "$1,800" in crypto
    assert not any(v.code == "PROMPT_LONG_HORIZON_MATH" for v in audit_rendered_prompt_text(crypto))
    bad_crypto = crypto.replace("+20.0%", "-150.0%")
    assert any(
        v.code == "PROMPT_LONG_HORIZON_MATH" and v.subject.endswith(":lh_impossible_return")
        for v in audit_rendered_prompt_text(bad_crypto)
    )
    full = "\n".join(format_long_horizon_section_lines(snap, prices_and_trends=pt, asset_scope="all"))
    assert "$1,800..$4,000" in full and "now:3,000" in full and "(54.5%)" in full
    assert not any(v.code == "PROMPT_LONG_HORIZON_MATH" for v in audit_rendered_prompt_text(full))
    bad_full = full.replace("(54.5%)", "(90.0%)")
    assert any(
        v.code == "PROMPT_LONG_HORIZON_MATH" and v.subject.endswith(":Pos52w")
        for v in audit_rendered_prompt_text(bad_full)
    )

    # 2. Orderbook imbalance: live books with depth_1pct omit (bid_depth=...) -- the text regex must not
    #    require it, and the snapshot audit must validate imbalance from bid/ask_depth_usd directly.
    live_fmt = "  * BTCUSDC: ob_imbalance=0.900, depth_1pct=(bid=$50.0K/ask=$50.0K)\n"
    assert "PROMPT_OB_IMBALANCE_MATH" not in {v.code for v in audit_rendered_prompt_text(live_fmt)}
    old_fmt = "  * BTCUSDC: ob_imbalance=0.900 (bid_depth=$50000.0, ask_depth=$50000.0)\n"
    assert "PROMPT_OB_IMBALANCE_MATH" in {v.code for v in audit_rendered_prompt_text(old_fmt)}
    snap_bad = {"microstructure": {"BTCUSDC": {"ob_imbalance": 0.9, "bid_depth_usd": 50000.0, "ask_depth_usd": 50000.0}}}
    assert "OB_IMBALANCE_MATH" in {v.code for v in audit_snapshot_invariants(snap_bad)}
    snap_ok = {"microstructure": {"BTCUSDC": {"ob_imbalance": 0.5, "bid_depth_usd": 50000.0, "ask_depth_usd": 50000.0}}}
    assert "OB_IMBALANCE_MATH" not in {v.code for v in audit_snapshot_invariants(snap_ok)}

    # 3. cvd_15m renders as compact signed USD (cvd_15m=+$100.0K), not base-quantity + regime;
    #    the buy_v/sell_v conservation check must run on that real format.
    cvd_ok = "  * BTCUSDC: taker_ratio=1.2 (buy_v=$600.0K/sell_v=$500.0K), cvd_15m=+$100.0K\n"
    assert "PROMPT_FLOW_DEPTH_EDGE_MATH" not in {v.code for v in audit_rendered_prompt_text(cvd_ok)}
    cvd_bad = cvd_ok.replace("cvd_15m=+$100.0K", "cvd_15m=+$300.0K")
    assert any(
        v.code == "PROMPT_FLOW_DEPTH_EDGE_MATH" and v.subject.endswith(":cvd_vs_buy_sell")
        for v in audit_rendered_prompt_text(cvd_bad)
    )

    # 4. MARKET fills (and intents without order_type) must get the same notional math as LIMIT fills.
    mkt_bad = "  - [binance] BTCUSDC BUY MARKET FILLED (fill_px=60000.0, qty=0.01, notional=$500.00, id=oid_m1)\n"
    assert any(
        v.code == "PROMPT_EXEC_AND_CROSS_MARKET_MATH" and v.subject == "Exec.BUY.notional"
        for v in audit_rendered_prompt_text(mkt_bad)
    )
    mkt_ok = mkt_bad.replace("notional=$500.00", "notional=$600.00")
    assert not any(v.subject == "Exec.BUY.notional" for v in audit_rendered_prompt_text(mkt_ok))

    # 5. Cross-Market equities rows with comma thousands (px >= $1000) must get ExtVsRTH math.
    eq_bad = "    | NVDA_US_EQ | $1,500.00 | +1.0% | +2.0% | 50.0% | +5.00% | $1,400.00 | t212 (5m) |\n"
    assert any(
        v.code == "PROMPT_EXEC_AND_CROSS_MARKET_MATH" and v.subject.endswith(":ExtVsRTH")
        for v in audit_rendered_prompt_text(eq_bad)
    )
    eq_ok = eq_bad.replace("+5.00%", "+7.14%")
    assert not any(v.subject.endswith(":ExtVsRTH") for v in audit_rendered_prompt_text(eq_ok))

    # 6. Calibration plans=N without a side breakdown (empty by_side) must fail the plans-sum check.
    cal_bare = "  * AI Execution & Plan Calibration (crypto, last 7d): plans=3\n"
    assert any(
        v.code == "PROMPT_CALIBRATION_MATH" and v.subject == "Calibration.plans"
        for v in audit_rendered_prompt_text(cal_bare)
    )
    cal_ok = "  * AI Execution & Plan Calibration (crypto, last 7d): plans=3 (BUY:1hit/1inv/0early/1open, hit=50%)\n"
    assert not any(v.code == "PROMPT_CALIBRATION_MATH" for v in audit_rendered_prompt_text(cal_ok))

    # 7. The intentional pre-IPO unlisted sentinel is not a NONE_LITERAL hygiene violation.
    sentinel = "    - [t212] SPCX_US_EQ: px=None[pre_ipo_unlisted], free_base=0\n"
    assert not any(v.code == "PROMPT_NUMERIC_HYGIENE" for v in audit_rendered_prompt_text(sentinel))
    assert any(
        v.code == "PROMPT_NUMERIC_HYGIENE" and v.subject == "NONE_LITERAL"
        for v in audit_rendered_prompt_text("    - [t212] SPCX_US_EQ: px=None, free_base=0\n")
    )


def test_snapshot_cycle_cost_conservation_and_fresh_fill_promotion() -> None:
    """Wave 3-4: the compact venue-cycle text line omits qty/avg_cost, so cost conservation must
    be checked at snapshot level; and a fill aged 0 min must promote (falsy-zero `or 99.0` bug)."""
    from orchestratorOS.supervisor.prompt_sections import _extract_active_portfolio_symbols

    bad = {"portfolio_summary": {"binance_cycles": {"BTCUSDC": {"qty": 7.75, "avg_cost_px": 140.0, "cost_usd": 2085.0}}}}
    assert any(
        v.code == "POSITION_VALUE_AND_ANCHOR_MATH" and v.subject.endswith(":cycle_cost")
        for v in audit_snapshot_invariants(bad)
    )
    ok = {"portfolio_summary": {"binance_cycles": {"BTCUSDC": {"qty": 7.75, "avg_cost_px": 140.0, "cost_usd": 1085.0}}}}
    assert not any(v.subject.endswith(":cycle_cost") for v in audit_snapshot_invariants(ok))

    fresh = {"last_cycle_execution_status": [{"status": "FILLED", "age_min": 0.0, "symbol": "BTCUSDC"}]}
    assert "BTCUSDC" in _extract_active_portfolio_symbols(fresh)
    stale = {"last_cycle_execution_status": [{"status": "FILLED", "age_min": 30.0, "symbol": "ETHUSDC"}]}
    assert "ETHUSDC" not in _extract_active_portfolio_symbols(stale)


def test_snapshot_recent_fills_avg_drift_detected_despite_text_dedup() -> None:
    """Wave 3-4 dedup hides RO cost anchors in text; the snapshot cross-check must still catch
    recent_orders vs position active_avg_buy_px drift."""
    bad = {"portfolio_summary": {
        "tradable_positions": [{"symbol": "BTCUSDC", "active_avg_buy_px": 59000.0}],
        "recent_orders": {"BTCUSDC": {"active_avg_buy_px": 59500.0}},
    }}
    assert any(
        v.code == "POSITION_VALUE_AND_ANCHOR_MATH" and v.subject.endswith(":recent_fills_avg_drift")
        for v in audit_snapshot_invariants(bad)
    )
    ok = {"portfolio_summary": {
        "tradable_positions": [{"symbol": "BTCUSDC", "active_avg_buy_px": 59000.0}],
        "recent_orders": {"BTCUSDC": {"active_avg_buy_px": 59000.0}},
    }}
    assert not any(v.subject.endswith(":recent_fills_avg_drift") for v in audit_snapshot_invariants(ok))


def test_full_mathematical_audit_snapshot_and_rendered_prompt_invariants() -> None:
    """Verify full mathematical audit suite across snapshot and rendered prompt text (clean passes, every corruption caught)."""
    clean_snap = {
        "prices_and_trends": {
            "BTCUSDC": {
                "price": 60000.0,
                "chg_15m_pct": 0.20,
                "chg_1h_pct": 1.00,
                "chg_24h_pct": 4.00,
                "low_15m": 59800.0,
                "high_15m": 60200.0,
                "pos_15m_pct": 50.0,
                "low_24h": 57000.0,
                "high_24h": 61000.0,
                "pos_24h_pct": 75.0,
                "dd_24h_high_pct": -1.64,
                "bounce_24h_low_pct": 5.26,
                "span_24h_pct": 7.02,
                "swing_low_px": 57000.0,
                "swing_high_px": 61000.0,
                "dist_vs_session_vwap_pct": 0.50,
                "session_vwap_z": 1.20,
            },
            "ARBUSDC": {
                "price": 0.1132,
                "chg_15m_pct": 0.50,
                "chg_1h_pct": 0.40,
                "chg_24h_pct": 6.50,
                "vs_btc_15m_pct": 0.30,
                "vs_btc_1h_pct": -0.60,
                "vs_btc_24h_pct": 2.50,
                "low_15m": 0.1125,
                "high_15m": 0.1135,
                "pos_15m_pct": 70.0,
                "low_24h": 0.1050,
                "high_24h": 0.1160,
                "pos_24h_pct": 74.55,
                "dd_24h_high_pct": -2.41,
                "bounce_24h_low_pct": 7.81,
                "span_24h_pct": 10.48,
                "bottom_structure_6h": "HIGHER_LOW_DOUBLE_BOTTOM",
                "prior_6h_low_px": 0.1110,
                "recent_1h_low_px": 0.1120,
                "dist_vs_session_vwap_pct": -0.80,
                "session_vwap_z": -1.40,
            },
            "SPCXxUSD": {"price": 129.85},
        },
        "microstructure": {
            "BTCUSDC": {
                "best_bid": 59999.0,
                "best_ask": 60001.0,
                "ob_mid_price": 60000.0,
                "spread_bps": 0.33,
                "bid_wall_px": 59700.0,
                "bid_wall_dist_pct": -0.50,
                "ask_wall_px": 60300.0,
                "ask_wall_dist_pct": 0.50,
            },
        },
        "portfolio_summary": {
            "tradable_positions": [
                {
                    "venue": "binance",
                    "symbol": "ARBUSDC",
                    "price": 0.1132,
                    "free_base": 2000.0,
                    "value_usd": 226.40,
                    "active_avg_buy_px": 0.1125,
                    "pnl_vs_avg_pct": 0.62,
                    "trailing_peak": 0.1150,
                    "dd_from_peak_pct": -1.57,
                },
                {
                    "venue": "kraken",
                    "symbol": "SPCXxUSD",
                    "price": 129.85,
                    "free_base": 10.0,
                    "value_usd": 1298.50,
                    "active_avg_buy_px": 134.84,
                    "pnl_vs_avg_pct": -3.70,
                },
            ],
            "kraken_cycles": {"SPCXxUSD": {"avg_cost_px": 134.84}},
            "open_limit_orders": [
                {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "price": 59400.0, "dist_from_spot_pct": -1.00}
            ],
            "kraken_xstocks": {"listed_pair": "SPCXxUSD", "underlying_px": 128.95, "xstock_vs_underlying_pct": 0.70},
        },
    }
    assert audit_snapshot_invariants(clean_snap) == []

    # Corrupt every mathematical relation in snapshot and assert every invariant code fires.
    bad_snap = {
        "prices_and_trends": {
            "BTCUSDC": {
                "price": 60000.0,
                "chg_1h_pct": 1.00,
                "low_24h": 57000.0,
                "high_24h": 61000.0,
                "dd_24h_high_pct": -5.00,  # wrong (exp -1.64%)
                "bounce_24h_low_pct": 1.00,  # wrong (exp +5.26%)
                "span_24h_pct": 2.00,  # wrong (exp 7.02%)
                "swing_low_px": 60500.0,  # price below swing_low
                "swing_high_px": 61000.0,
                "dist_vs_session_vwap_pct": 0.80,
                "session_vwap_z": -1.50,  # opposite sign
            },
            "ARBUSDC": {
                "price": 0.1132,
                "chg_1h_pct": 0.40,
                "vs_btc_1h_pct": 2.50,  # wrong (exp -0.60%)
                "low_15m": 0.1120,
                "low_24h": 0.1100,
                "bottom_structure_6h": "HIGHER_LOW_DOUBLE_BOTTOM",
                "prior_6h_low_px": 0.1130,
                "recent_1h_low_px": 0.1125,  # > low_15m AND < prior_6h_low
            },
            "SPCXxUSD": {"price": 129.85},
        },
        "microstructure": {
            "BTCUSDC": {
                "best_bid": 60010.0,
                "best_ask": 60000.0,  # crossed book
                "ob_mid_price": 60000.0,
                "spread_bps": 25.0,  # wrong spread
                "bid_wall_px": 59700.0,
                "bid_wall_dist_pct": -4.00,  # wrong wall dist (exp -0.50%)
            },
        },
        "portfolio_summary": {
            "tradable_positions": [
                {
                    "venue": "binance",
                    "symbol": "ARBUSDC",
                    "price": 0.1132,
                    "free_base": 2000.0,
                    "value_usd": 300.00,  # wrong (exp 226.40)
                    "active_avg_buy_px": 0.1125,
                    "pnl_vs_avg_pct": 9.99,  # wrong
                    "trailing_peak": 0.1100,  # px > peak
                    "dd_from_peak_pct": -5.00,  # wrong
                },
                {
                    "venue": "kraken",
                    "symbol": "SPCXxUSD",
                    "price": 129.85,
                    "free_base": 10.0,
                    "value_usd": 1298.50,
                    "active_avg_buy_px": 134.84,
                },
            ],
            "kraken_cycles": {"SPCXxUSD": {"avg_cost_px": 140.00}},  # diverges from position avg_cost
            "open_limit_orders": [
                {"venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "price": 59400.0, "dist_from_spot_pct": -5.00}
            ],
            "kraken_xstocks": {"listed_pair": "SPCXxUSD", "underlying_px": 128.95, "xstock_vs_underlying_pct": 5.50},
        },
    }
    bad_snap_codes = {v.code for v in audit_snapshot_invariants(bad_snap)}
    assert {
        "POSITION_VALUE_AND_ANCHOR_MATH",
        "OPEN_ORDER_DIST_MATH",
        "XSTOCK_PREMIUM_MATH",
        "VS_BTC_MATH",
        "RANGE_BOUNDS_AND_EXTREMES_MATH",
        "BOTTOM_STRUCTURE_MATH",
        "SESSION_VWAP_SIGN_MATH",
        "ORDERBOOK_SPREAD_AND_WALL_DIST_MATH",
    }.issubset(bad_snap_codes)

    # Rendered prompt text mathematical audit: clean prompt passes with 0 violations.
    clean_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO:\n"
        "    - [binance] ARBUSDC: free_ARB=2000.0 ($226.40 USD), px=0.1132, avg_cost=0.1125 (pnl_vs_cost=0.62%), peak_px=0.115 (dd_from_peak=-1.57%), limits(max_buy=$1000.0, max_sell=$226.4)\n"
        "    - [kraken] SPCXxUSD: free_SPCXx=10.0 ($1298.50 USD), px=129.85, avg_cost=134.84 (pnl_vs_cost=-3.70%), limits(max_buy=$0.0, max_sell=$1298.5)\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | binance | BTCUSDC | BUY | 59400.0 | 0.01 | 0 | 1 | AI | 1.0h | -1.00% | 20% | 60600.0(+2.02%)/58800.0(-1.01%) RR@limit=2.00x [ACTIVE] | - |\n"
        "    - [kraken] SPCXxUSD: qty=10.0, cost=$1348.40, avg_cost=134.84, pnl_vs_cost=-3.70%\n"
        "  * Kraken xStocks: SPCX=$128.95, EXT_CLOSE, xstock_vs_underlying=+0.70%\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 15m=+0.20% 1h=+1.00% 24h=+4.00% 24h_range=[57000.0, 61000.0] pos_24h=75.0% (dd_high=-1.64%, bounce_low=+5.26%, span=7.02%) | session_vwap=$59,700.00 (+0.50%, z=+1.20, utc_00) | atr(15m=0.28%, 1h=0.88%, 4h=1.74%)\n"
        "    - Book: ob_imbalance=0.500 (bid_depth=$100.0K, ask_depth=$100.0K), bid_wall=59700.0 ($50.0K, dist=-0.50%), ask_wall=60300.0 ($50.0K, dist=+0.50%), spread=0.33bps (bid=59999.0/ask=60001.0), ob_mid=60000.0\n"
        "  * ARBUSDC: Price=$0.1132\n"
        "    - Trend: 15m=+0.50% 1h=+0.40% 24h=+6.50% 24h_range=[0.105, 0.116] pos_24h=74.5% (dd_high=-2.41%, bounce_low=+7.81%, span=10.48%) | 15m_range=[0.1125, 0.1135] pos_15m=70.0% | vs_btc(15m=+0.30%, 1h=-0.60%, 24h=+2.50%) | bottom_6h(prior_low=0.111, 1h_low=0.112, higher_low_pct=+0.90%)\n"
        "  * SPCXxUSD: Price=$129.85\n"
        "    - Trend: 24h=+1.00%\n"
    )
    assert audit_rendered_prompt_text(clean_prompt) == []

    # Corrupt every rendered prompt mathematical invariant and verify all codes fire.
    bad_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO:\n"
        "    - [binance] ARBUSDC: free_ARB=2000.0 ($350.00 USD), px=0.1132, avg_cost=0.1125 (pnl_vs_cost=9.50%), peak_px=0.110 (dd_from_peak=-5.00%), limits(max_buy=$1000.0, max_sell=$226.4)\n"
        "    - [kraken] SPCXxUSD: free_SPCXx=10.0 ($1298.50 USD), px=129.85, avg_cost=134.84 (pnl_vs_cost=-3.70%), limits(max_buy=$0.0, max_sell=$1298.5)\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | binance | BTCUSDC | BUY | 59400.0 | 0.01 | 0 | 1 | AI | 1.0h | -5.50% | 20% | 60600.0(+2.02%)/58800.0(-1.01%) RR@limit=2.00x [ACTIVE] | - |\n"
        "    - [kraken] SPCXxUSD: qty=10.0, cost=$1348.40, avg_cost=141.00, pnl_vs_cost=-3.70%\n"
        "  * Kraken xStocks: SPCX=$128.95, EXT_CLOSE, xstock_vs_underlying=+4.20%\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 15m=+0.20% 1h=+1.00% 24h=+4.00% 24h_range=[57000.0, 61000.0] pos_24h=75.0% (dd_high=-4.00%, bounce_low=+1.00%, span=2.00%) | session_vwap=$59,700.00 (+0.50%, z=-1.20, utc_00)\n"
        "    - Book: ob_imbalance=0.500 (bid_depth=$100.0K, ask_depth=$100.0K), bid_wall=59700.0 ($50.0K, dist=-3.50%), spread=15.0bps (bid=59999.0/ask=60001.0), ob_mid=60000.0\n"
        "  * ARBUSDC: Price=$0.1132\n"
        "    - Trend: 15m=+0.50% 1h=+0.40% 24h=+6.50% 24h_range=[0.105, 0.116] pos_24h=74.5% (dd_high=-2.41%, bounce_low=+7.81%, span=10.48%) | 15m_range=[0.1120, 0.1135] pos_15m=80.0% | vs_btc(1h=+3.00%) | bottom_6h(prior_low=0.111, 1h_low=0.1125, higher_low_pct=+5.00%)\n"
        "  * SPCXxUSD: Price=$129.85\n"
        "    - Trend: 24h=-0.00%, bad_val=None\n"
    )
    bad_prompt_codes = {v.code for v in audit_rendered_prompt_text(bad_prompt)}
    assert {
        "PROMPT_POSITION_MATH",
        "PROMPT_CYCLE_ANCHOR_PARITY",
        "PROMPT_OPEN_ORDER_DIST_MATH",
        "PROMPT_XSTOCK_PREMIUM_MATH",
        "PROMPT_RANGE_EXTREMES_MATH",
        "PROMPT_SESSION_VWAP_DELTA",
        "PROMPT_OB_SPREAD_AND_WALL_DIST",
        "PROMPT_VS_BTC_MATH",
        "PROMPT_BOTTOM_STRUCTURE_MATH",
        "PROMPT_NUMERIC_HYGIENE",
    }.issubset(bad_prompt_codes)

    # MicrostructurePromptViewEvaluator must suppress whale_long_pct when absent so prompts never emit '=None'.
    from intelligence.sentiment.evaluators.prompt_view_evaluator import evaluate_microstructure_prompt_view

    rows_no_whale = evaluate_microstructure_prompt_view(
        {"BTCUSDC": {"ob_imbalance": 0.5, "bid_depth_usd": 100000.0, "ask_depth_usd": 100000.0, "ob_mid_price": 60000.0}},
        prices_and_trends={"BTCUSDC": {"price": 60000.0}},
    )
    assert rows_no_whale and rows_no_whale[0]["show_whale_long"] is False


def test_cross_section_prompt_invariants_and_live_evaluator() -> None:
    """Verify all 6 cross-section mathematical invariants (clean passes, every corruption caught) + live deduplication."""
    clean_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine (Crypto Scope): crypto_nav=$10,000.00, invested=$4,000.00, "
        "free_cash=$5,000.00 (50.0%), locked_quote=$1,000.00 (10.0%), venues(binance=$7,000.00, kraken=$3,000.00)\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$3,000.00 [locked_quote_usd=$1,000.00]; kraken USD=$2,000.00\n"
        "  * Tradable Spot Positions:\n"
        "    - [binance] BTCUSDC: free_BTC=0.05 ($3,000.00 USD), px=60000.0, limits(max_buy=$2000.0, max_sell=$3000.0)\n"
        "    - [kraken] HYPEUSD: free_HYPE=20.0 ($1,000.00 USD), px=50.0, limits(max_buy=$2000.0, max_sell=$1000.0)\n"
        "  * Open Limit Orders:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | binance | BTCUSDC | BUY | 59400.0 | 0.015 | 0 | 11 | AI | 1.0h | -1.00% | 20% | 60600.0(+2.02%)/58800.0(-1.01%) RR@limit=2.00x [ACTIVE] | DEEP_PASSIVE_BID(wall=59700.0/$50.0K) |\n"
        "  * Venue Specs:\n"
        "    | Venue | Symbol | Tier | Fee bps (M/T) | MinNotional | MinQty | Step | Tick |\n"
        "    |---|---|---|---|---|---|---|---|\n"
        "    | hyperliquid | HYPEUSDC | TIER_0 | 4 (4.0/4.5) | $10 | 0.01 | 0.01 | 0.01 |\n"
        "    | kraken | HYPEUSD | TIER_0 | 22 (22.0/37.0) | $1 | 0.06 | 0.00000001 | 0.01 |\n"
        "  * AI Execution & Plan Calibration (7d): plans=10 (BUY:3hit/1inv/1early/1open, SELL:2hit/1inv/0early/1open, hit=71%) | "
        "binance: LIM 4/6[67%] | fill_by_offset(<0.2%:100%[2/2], 0.2-0.5%:50%[2/4])\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "  * Market Breadth: advance_ratio=0.4138, advancing=12/29, BTC_vol_share=38.5%, Alt_vol_share=61.5%\n"
        "  * Macro Sentiment Advisor (conf=0.75): Neutral | live_btc_flow_delta=(BTC=$60,000.00(POC=$59,500.00), taker_ratio=1.20)\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 24h=+1.00% | vol_profile(POC=59500.0[-0.83%], VAL=59000.0[-1.67%], VAH=60500.0[+0.83%], va_pos=66.7%)\n"
        "    - Book: ob_imbalance=0.500 (bid_depth=$100.0K, ask_depth=$100.0K), depth_1pct=(bid=$60.0K/ask=$50.0K), "
        "bid_wall=59700.0 ($50.0K, dist=-0.50%), ask_wall=60300.0 ($50.0K, dist=+0.50%), spread=0.33bps (bid=59999.0/ask=60001.0), ob_mid=60000.0\n"
        "    - Flow: taker_ratio=1.20 (buy_v=$1.20M/sell_v=$1.00M), cvd_15m=+$200.0K\n"
        "  * HYPEUSDC: Price=$50.01\n"
        "    - Trend: 24h=+2.00%\n"
        "    - Flow: arb_vs_HYPEUSD=+2.0bps, net_buy_edge=+16.0bps[maker]\n"
        "  * HYPEUSD: Price=$50.00\n"
        "    - Trend: 24h=+2.00%\n"
        "    - Flow: arb_vs_HYPEUSDC=-2.0bps, net_buy_edge=-16.0bps[maker]\n"
    )
    assert audit_rendered_prompt_text(clean_prompt) == []

    bad_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine (Crypto Scope): crypto_nav=$10,000.00, invested=$4,000.00, "
        "free_cash=$5,000.00 (50.0%), locked_quote=$1,000.00 (10.0%), venues(binance=$7,000.00, kraken=$3,000.00)\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$4,200.00 [locked_quote_usd=$1,500.00]; kraken USD=$2,000.00\n"
        "  * Tradable Spot Positions:\n"
        "    - [binance] BTCUSDC: free_BTC=0.05 ($3,000.00 USD), px=60000.0, limits(max_buy=$2000.0, max_sell=$3000.0)\n"
        "    - [kraken] HYPEUSD: free_HYPE=40.0 ($2,000.00 USD), px=50.0, limits(max_buy=$2000.0, max_sell=$2000.0)\n"
        "  * Open Limit Orders:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | binance | BTCUSDC | BUY | 59400.0 | 0.03 | 0 | 11 | AI | 1.0h | -1.00% | 20% | 60600.0(+2.02%)/58800.0(-1.01%) RR@limit=2.00x [ACTIVE] | DEEP_PASSIVE_BID(wall=58000.0/$50.0K) |\n"
        "  * Venue Specs:\n"
        "    | Venue | Symbol | Tier | Fee bps (M/T) | MinNotional | MinQty | Step | Tick |\n"
        "    |---|---|---|---|---|---|---|---|\n"
        "    | hyperliquid | HYPEUSDC | TIER_0 | 4 (4.0/4.5) | $10 | 0.01 | 0.01 | 0.01 |\n"
        "    | kraken | HYPEUSD | TIER_0 | 22 (22.0/37.0) | $1 | 0.06 | 0.00000001 | 0.01 |\n"
        "  * AI Execution & Plan Calibration (7d): plans=12 (BUY:3hit/1inv/1early/1open, SELL:2hit/1inv/0early/1open, hit=95%) | "
        "binance: LIM 4/5[20%] | fill_by_offset(<0.2%:10%[2/2], 0.2-0.5%:50%[2/4])\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "  * Market Breadth: advance_ratio=0.7500, advancing=12/29, BTC_vol_share=65.0%, Alt_vol_share=55.0%\n"
        "  * Macro Sentiment Advisor (conf=0.75): Neutral | live_btc_flow_delta=(BTC=$62,500.00(POC=$58,000.00), taker_ratio=0.75)\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 24h=+1.00% | vol_profile(POC=59500.0[-0.83%], VAL=59000.0[-1.67%], VAH=60500.0[+0.83%], va_pos=66.7%)\n"
        "    - Book: ob_imbalance=0.500 (bid_depth=$100.0K, ask_depth=$100.0K), depth_1pct=(bid=$150.0K/ask=$150.0K), "
        "bid_wall=59700.0 ($50.0K, dist=-0.50%), ask_wall=60300.0 ($50.0K, dist=+0.50%), spread=0.33bps (bid=59999.0/ask=60001.0), ob_mid=60000.0\n"
        "    - Flow: taker_ratio=2.50 (buy_v=$1.20M/sell_v=$1.00M), cvd_15m=+1.00 BTC (-$500.0K)\n"
        "  * HYPEUSDC: Price=$50.01\n"
        "    - Trend: 24h=+2.00%\n"
        "    - Flow: arb_vs_HYPEUSD=+2.0bps, net_buy_edge=+5.0bps[maker]\n"
        "  * HYPEUSD: Price=$50.00\n"
        "    - Trend: 24h=+2.00%\n"
        "    - Flow: arb_vs_HYPEUSDC=-2.0bps, net_buy_edge=+5.0bps[maker]\n"
    )
    bad_vs = audit_rendered_prompt_text(bad_prompt)
    bad_codes = {v.code for v in bad_vs}
    assert {
        "PROMPT_SECTION1_SUM_CONSERVATION",
        "PROMPT_OPEN_ORDER_WALL_BOOK_MATH",
        "PROMPT_ADVISOR_BTC_PARITY",
        "PROMPT_FLOW_DEPTH_EDGE_MATH",
        "PROMPT_CALIBRATION_MATH",
        "PROMPT_BREADTH_MATH",
    }.issubset(bad_codes)
    # All 4 Section 1 sub-checks fired independently
    s1_subjects = {v.subject for v in bad_vs if v.code == "PROMPT_SECTION1_SUM_CONSERVATION"}
    assert {
        "Section1.InvestedSum",
        "Section1.FreeCashSum",
        "Section1.LockedQuoteSum",
        "Section1.OpenBuyVsLockedQuote",
    }.issubset(s1_subjects)

    # evaluate_live_prompt_invariants deduplicates identical violations across full + warm prompts
    warm_extra = bad_prompt + "\n    - Trend: 24h=+1.00%, bad_warm=None\n"
    combined = evaluate_live_prompt_invariants({}, bad_prompt, resume_prompt_text=warm_extra)
    assert len(combined) == len(bad_vs) + 1
    assert any(v.code == "PROMPT_NUMERIC_HYGIENE" for v in combined)


def test_reconciler_continuous_runtime_prompt_invariant_validation(tmp_path, caplog) -> None:
    """Verify AutonomousAIReconciler validates rendered prompts inline before LLM calls, logs ERROR, persists on report, and rate-limits ntfy across runs."""
    import logging
    from unittest.mock import patch

    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler

    ws = tmp_path / "ws_inv"
    (ws / "cachedb").mkdir(parents=True)
    (ws / "order_guard.conf").write_text(
        "supervisor_mode = shadow\n"
        "supervisor_notify_enabled = true\n"
        "ntfy_url = https://ntfy.example.test\n"
        "ntfy_topic_server = srv-topic\n"
        "ntfy_topic_error = err-topic\n"
        "ntfy_topic_guard = grd-topic\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n",
        encoding="utf-8",
    )

    def _make_snap(*, bad_breadth: bool = False) -> TelemetrySensorSnapshot:
        snap = TelemetrySensorSnapshot()
        snap.evaluated_at_ts = 1_800_000_000.0
        snap.market_breadth = {
            "advance_ratio": 0.9000 if bad_breadth else 0.4138,
            "advancing": 12,
            "total_symbols": 29,
        }
        snap.prices_and_trends = {"BTCUSDC": {"price": 60000.0, "chg_24h_pct": 1.0}}
        snap.portfolio_summary = {
            "portfolio_risk_engine": {
                "unified_nav_usd": 5000.0,
                "invested_exposure_usd": 3000.0,
                "global_free_cash_usd": 2000.0,
                "global_free_cash_pct": 40.0,
                "venue_nav_breakdown_usd": {"binance": 5000.0},
            },
            "venue_quote_cash": {"binance": {"venue": "binance", "asset": "USDC", "free": 2000.0}},
            "tradable_positions": [
                {"venue": "binance", "symbol": "BTCUSDC", "free_base": 0.05, "value_usd": 3000.0, "free_quote": 2000.0, "price": 60000.0}
            ],
        }
        return snap

    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    ntfy_calls: list[tuple[str, str]] = []

    def _fake_ntfy(title, body, *_args, **_kwargs):
        ntfy_calls.append((title, body))
        return True

    fake_resp = {"summary": "Hold steady.", "market_trading_decisions": [{"decision": "HOLD", "confidence": 0.0}]}
    rec = AutonomousAIReconciler(mode="shadow", workspace_dir=str(ws), notify_enabled=True)

    with (
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.query_topic_json", return_value=fake_resp),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.send_supervisor_ntfy_http", side_effect=_fake_ntfy),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.get_topic_thread_state", return_value=("cid-1", 0, False)),
        caplog.at_level(logging.ERROR, logger="orchestratorOS.supervisor"),
    ):
        # 1. Clean snapshot + prompt -> zero violations, zero logs, zero ntfy alerts
        rec.synthesize_and_diagnose(_make_snap(bad_breadth=False), logs, topic_key="auto_cryptotrade_executor")
        assert rec._last_prompt_invariant_violations == []
        assert ntfy_calls == []
        assert "[PROMPT_INVARIANT_VIOLATION]" not in caplog.text

        # 2. Corrupted breadth -> detects violation, logs ERROR for auto_technical_repair, sends 1 ntfy alert
        rec.synthesize_and_diagnose(_make_snap(bad_breadth=True), logs, topic_key="auto_cryptotrade_executor")
        assert any("PROMPT_BREADTH_MATH" in line for line in rec._last_prompt_invariant_violations)
        assert "[PROMPT_INVARIANT_VIOLATION]" in caplog.text
        assert len(ntfy_calls) == 1
        assert "PROMPT_BREADTH_MATH" in ntfy_calls[0][1]

        # 3. Immediate repeat within 4h cooldown -> still records violation, suppresses duplicate ntfy alert
        rec.synthesize_and_diagnose(_make_snap(bad_breadth=True), logs, topic_key="auto_cryptotrade_executor")
        assert any("PROMPT_BREADTH_MATH" in line for line in rec._last_prompt_invariant_violations)
        assert len(ntfy_calls) == 1

    # 4. Cross-process persistence via run_cycle(): SupervisorAuditReport persists violations + alert cooldowns
    rec2 = AutonomousAIReconciler(mode="shadow", workspace_dir=str(ws), notify_enabled=True)
    with (
        patch.object(rec2, "harvest_sensors_telemetry", return_value=_make_snap(bad_breadth=True)),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.query_topic_json", return_value=fake_resp),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.send_supervisor_ntfy_http", side_effect=_fake_ntfy),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.get_topic_thread_state", return_value=("cid-1", 0, False)),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.bool_env", return_value=False),
    ):
        rep1 = rec2.run_cycle(topic_key="auto_cryptotrade_executor")
        assert any("PROMPT_BREADTH_MATH" in line for line in rep1.prompt_invariant_violations)
        assert rep1.prompt_invariant_alert_ts
        assert len(ntfy_calls) == 2

    # Fresh process reading persisted {topic_key}_eval.json honors cross-process 4h cooldown
    rec3 = AutonomousAIReconciler(mode="shadow", workspace_dir=str(ws), notify_enabled=True)
    with (
        patch.object(rec3, "harvest_sensors_telemetry", return_value=_make_snap(bad_breadth=True)),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.query_topic_json", return_value=fake_resp),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.send_supervisor_ntfy_http", side_effect=_fake_ntfy),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.get_topic_thread_state", return_value=("cid-1", 0, False)),
        patch("orchestratorOS.supervisor.autonomous_ai_reconciler.bool_env", return_value=False),
    ):
        rep2 = rec3.run_cycle(topic_key="auto_cryptotrade_executor")
        assert any("PROMPT_BREADTH_MATH" in line for line in rep2.prompt_invariant_violations)
        assert len(ntfy_calls) == 2


def test_cycle15_fill_lifecycle_pruning_lot_harvested_and_four_new_invariants() -> None:
    """Verify Cycle 15 fixes and 4 new continuous invariants:
    1. prune_reconciled_terminal_open_orders drops stale open-order ghosts once reconciled terminal in intents,
       and format_prompt_intent_status preserves FILLED over a lagging in_open_book=True flag.
    2. is_last_buy_lot_harvested & PortfolioPromptViewEvaluator never label a fresh BUY newer than the last SELL
       as lot_harvested even while balance cache still shows dust.
    3. Equities Cross-Venue Kraken xStock reference rounds alloc_price cleanly to <=6 decimals.
    4. PROMPT_VA_POS_AND_LIQ_MATH, PROMPT_ORDER_LIFECYCLE_CONSISTENCY, PROMPT_WARM_ELISION_TRUTHFULNESS,
       and PROMPT_LONG_HORIZON_MATH pass cleanly on valid prompts and catch every corruption.
    """
    from intelligence.sentiment.evaluators.portfolio_evaluator import is_last_buy_lot_harvested
    from intelligence.sentiment.evaluators.prompt_view_evaluator import evaluate_portfolio_prompt_view
    from orchestratorOS.supervisor.prompt_sections import _format_kraken_xstocks_line
    from providers.intent_state import prune_reconciled_terminal_open_orders
    from providers.order_status_ssot import format_prompt_intent_status

    # 1a. format_prompt_intent_status monotonic lattice: terminal FILLED is never downgraded by stale in_open_book=True
    assert (
        format_prompt_intent_status(
            "EXECUTED", "FILLED", in_open_book=True, filled_qty=16.8, section="last_cycle_execution_status"
        )
        == "FILLED"
    )
    assert (
        format_prompt_intent_status(
            "EXECUTED", "NEW", in_open_book=True, filled_qty=5.0, section="last_cycle_execution_status"
        )
        == "PARTIALLY_FILLED"
    )

    # 1b. prune_reconciled_terminal_open_orders drops stale HYPEUSDC ghost while keeping live BTCUSDC order
    open_orders = [
        {"venue": "binance", "symbol": "BTCUSDC", "order_id": "10976647800", "status": "NEW"},
        {"venue": "hyperliquid", "symbol": "HYPEUSDC", "order_id": "617202101915", "status": "OPEN"},
    ]
    intents = [
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "status": "EXECUTED",
            "execution_payload": {
                "orderId": "617202101915",
                "status": "FILLED",
                "executedQty": "16.8",
                "reconciled_terminal": True,
            },
        },
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "10976647800", "status": "NEW", "executedQty": "0"},
        },
    ]
    pruned = prune_reconciled_terminal_open_orders(open_orders, intents)
    assert [o["order_id"] for o in pruned] == ["10976647800"]

    # 2. Fresh BUY fill newer than last SELL is never labeled lot_harvested even when balance cache still shows dust
    now_ms = 1_800_000_000_000
    assert (
        is_last_buy_lot_harvested(
            59.5, [], last_buy_ts_ms=now_ms, last_sell_ts_ms=now_ms - 86_400_000, is_flat_dust=True
        )
        is False
    )
    assert (
        is_last_buy_lot_harvested(
            59.5, [], last_buy_ts_ms=now_ms - 86_400_000, last_sell_ts_ms=now_ms, is_flat_dust=True
        )
        is True
    )
    pv = evaluate_portfolio_prompt_view(
        {
            "tradable_positions": [
                {
                    "venue": "hyperliquid",
                    "symbol": "HYPEUSDC",
                    "price": 59.48,
                    "free_base": 0.0068,
                    "value_usd": 0.41,
                    "free_quote": 3100.0,
                    "last_buy_px": 59.5,
                    "last_buy_ts_ms": now_ms,
                    "last_sell_px": 57.785,
                    "last_sell_ts_ms": now_ms - 80_000_000,
                }
            ]
        },
        asset_scope="crypto",
    )
    lb_anchor = next(a for a in pv["tradable_positions"][0]["anchors"] if a["lbl"] == "last_buy_px")
    assert lb_anchor["lot_harvested"] is False

    # 3. Equities xStocks sibling reference rounds alloc_price cleanly to 6 decimals
    pv_xs = evaluate_portfolio_prompt_view(
        {
            "kraken_xstocks": {
                "listed_pair": "SPCXxUSD",
                "live_price": 129.05,
                "alloc_price": 134.84400571,
                "pnl_vs_alloc_pct": -4.30,
            }
        },
        asset_scope="equities",
    )
    xs_line = _format_kraken_xstocks_line(pv_xs["kraken_xstocks"], scope_s="equities")
    assert "vs alloc 134.844006)" in xs_line
    assert "134.84400571" not in xs_line

    # 4. All 4 new continuous invariants pass on clean prompt and catch every corruption
    clean_c15 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 0. CLOCK & SNAPSHOT: 2026-11-26 17:15:00 EET (Thu)\n"
        "- Unchanged in thread (active from prior turn): Calendar(1/3), Cycle_Anchors(1/3)\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | binance | BTCUSDC | BUY | 59680.0 | 0.015 | 0 | 10976647800 | AI | 1.0h | -0.53% | 80% | 60850.0(+1.96%)/58500.0(-1.98%) RR@limit=0.99x [ACTIVE] | - |\n"
        "  * Last Cycle Execution Status: [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=59.5, qty=16.8, id=617202101915, age=0.2m)\n"
        "  * Recent Autonomous Intents:\n"
        "    - [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=59.5, qty=16.8, id=617202101915, age=0.0h)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "  * Multi-Month & Annual Structure (3y / 36m lookback):\n"
        "    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) | 3y Range (Pos) | vs MA50 | vs MA200 | Swings (3y, YY-MM:px) |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | BTCUSDC | -31.5% | -25.8% | -23.0% | [$55.0K..$95.0K] (12.5%) | [$40.0K..$120.0K] (25.0%) | -19.8% | -16.8% | 23-11:40.0K->25-10:120.0K->now:60.0K |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 24h=+1.00% | vol_profile(POC=59500.0[-0.83%], VAL=59000.0[-1.67%], VAH=61000.0[+1.67%], va_pos=50.0%, vp_source=REAL_VOL)\n"
        "    - Book: ob_imbalance=0.500 (bid_depth=$100.0K, ask_depth=$100.0K), spread=0.33bps (bid=59999.0/ask=60001.0), ob_mid=60000.0, "
        "liq_clusters(long_liq=$58800.0[$10.0M, -2.00%], short_liq=$61200.0[$10.0M, +2.00%], src=model_est)\n"
    )
    assert audit_rendered_prompt_text(clean_c15) == []

    bad_c15 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 0. CLOCK & SNAPSHOT: 2026-11-26 17:15:00 EET (Thu)\n"
        "- Unchanged in thread (active from prior turn): Calendar(1/3), Cycle_Anchors(1/3)\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | hyperliquid | HYPEUSDC | BUY | 59.5 | 16.8 | 0 | 617202101915 | AI | 4.2h | +0.03% | 99% | 61.4(+3.19%)/58.2(-2.18%) RR@limit=1.46x [ACTIVE] | - |\n"
        "  * Kraken Active Cycle Cost & Drawdown Anchors:\n"
        "    - [kraken] SPCXxUSD: qty=12.0, cost=$1600.00, avg_cost=134.84\n"
        "  * Last Cycle Execution Status: [hyperliquid] HYPEUSDC BUY LIMIT PARTIALLY_FILLED (fill_px=59.5, qty=16.8, id=617202101915, age=0.2m)\n"
        "  * Recent Autonomous Intents:\n"
        "    - [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=59.5, qty=16.8, id=617202101915, age=0.0h)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "  * Multi-Month & Annual Structure (3y / 36m lookback):\n"
        "    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) | 3y Range (Pos) | vs MA50 | vs MA200 | Swings (3y, YY-MM:px) |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | BTCUSDC | -31.5% | -25.8% | -23.0% | [$55.0K..$95.0K] (45.0%) | [$40.0K..$120.0K] (70.0%) | -19.8% | -16.8% | 23-11:40.0K->25-10:120.0K->now:62.0K |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 24h=+1.00% | vol_profile(POC=59500.0[-0.83%], VAL=59000.0[-1.67%], VAH=61000.0[+1.67%], va_pos=12.0%, vp_source=REAL_VOL)\n"
        "    - Book: ob_imbalance=0.500 (bid_depth=$100.0K, ask_depth=$100.0K), spread=0.33bps (bid=59999.0/ask=60001.0), ob_mid=60000.0, "
        "liq_clusters(long_liq=$58800.0[$10.0M, -5.50%], short_liq=$61200.0[$10.0M, +2.00%], src=model_est)\n"
        "  * HYPEUSDC: Price=$59.48\n"
        "    - Trend: 24h=+1.00%\n"
    )
    bad_codes = {v.code for v in audit_rendered_prompt_text(bad_c15)}
    assert {
        "PROMPT_VA_POS_AND_LIQ_MATH",
        "PROMPT_ORDER_LIFECYCLE_CONSISTENCY",
        "PROMPT_WARM_ELISION_TRUTHFULNESS",
        "PROMPT_LONG_HORIZON_MATH",
    }.issubset(bad_codes)


def test_cycle16_extended_mathematical_invariants() -> None:
    """Verify Cycle 16 continuous mathematical invariants across Sections 1-4 (clean passes, every corruption caught)."""
    clean_c16 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine (Crypto Scope): crypto_nav=$10,000.00, invested=$3,000.00, "
        "free_cash=$6,000.00 (60.0%), locked_quote=$1,000.00 (10.0%), venues(binance=$10,000.00), "
        "intraday_var_95=$150.00 (1.50%), cvar_975=$220.00 (2.20%)\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$6,000.00 [locked_quote_usd=$1,000.00]\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [binance] BTCUSDC: free_BTC=0.05 ($3,000.00 USD), px=60000.0, avg_cost=60000.0 (pnl_vs_cost=0.0%), "
        "last_buy_px=59000.0 (pnl_vs_last_buy=+1.69%), last_sell_px=61000.0 (chg_vs_last_sell=-1.64%), "
        "open_lifo_lots=[0.02@58000.0(+3.45%), 0.03@61000.0(-1.64%)], lifo_avg=59800.0 (pnl_vs_lifo=+0.33%), "
        "limits(max_buy=$2000.0, max_sell=$3000.0)\n"
        "  * Active Cycle Cost & Drawdown Anchors:\n"
        "    - [binance] BTCUSDC: qty=0.05, cost=$3000.00, avg_cost=60000.0, pnl_vs_cost=+0.00%\n"
        "  * Last Cycle Execution Status: [binance] BTCUSDC BUY LIMIT FILLED "
        "(fill_px=59400.0, limit_px=59400.0, ref_px=60000.0, qty=0.01, notional=$594.00, slippage_bps=0.0, arr_bps=-100.0, id=777, age=1.0m)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "- Market Breadth: advance_ratio=0.5000, advancing=10/20, ETH/BTC=0.03000, ETH=$1800.00\n"
        "  * Cross-Market US Equities Telemetry:\n"
        "    | Symbol | Px | 24h | 7d | Pos24h | ExtVsRTH | Close | Source (Age) |\n"
        "    |---|---|---|---|---|---|---|---|\n"
        "    | NVDA_US_EQ | $151.50 | +1.00% | +2.00% | 80.0% | +1.00% | $150.00 | yahoo_ext_cached (10m) |\n"
        "  * Multi-Month & Annual Structure (3y / 36m lookback):\n"
        "    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) | 3y Range (Pos) | vs MA50 | vs MA200 | Swings (3y, YY-MM:px) |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | BTCUSDC | -20.0% | -10.0% | -5.0% | [$55.0K..$95.0K] (12.5%) | [$40.0K..$120.0K] (25.0%) | -10.0% | -5.0% | 23-11:40.0K->25-10:120.0K->now:60.0K |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 1m=+0.00% 3m=+0.50% 5m=+1.00% 15m=+2.00% 1h=+1.00% 24h=+4.00% "
        "24h_range=[57000.0, 61000.0] pos_24h=75.0% (dd_high=-1.64%, bounce_low=+5.26%, span=7.02%) | "
        "tape_15m=[-15m:58823.53, -10m:59000.0, -5m:59405.94, -3m:59701.49, -1m:60000.0, now:60000.0] "
        "15m_range=[58800.0, 60100.0] pos_15m=92.3% | sessions(asia=[58000.0, 60500.0], ldn=[59000.0, 61000.0]) | "
        "swing_wave(low=58000.0, high=61000.0, rally_low=+3.45%, pullback_high=-1.64%, major_low=57000.0(rally=+5.26%), major_high=62000.0(pb=-3.23%))\n"
        "    - Flow: agg_spot_cvd_15m=+$200.0K[usdc+usdt, vol=$1.00M], spot_vol_15m=$300.0K, spot_vol_1h=$1.20M\n"
        "### 4. MARKET BELLWETHERS (OBSERVE-ONLY):\n"
        "  | Symbol | Price | 15m | 1h | 6h | 24h | Pos24h | Context | Flow & Deriv |\n"
        "  |---|---|---|---|---|---|---|---|---|\n"
        "  | ETHUSDC | $1,800.00 | +0.50% | +2.50% | +1.00% | +6.00% | 70.0% | vs_btc(1h=+1.50%, 24h=+2.00%) | taker_ratio=1.10 |\n"
    )
    assert audit_rendered_prompt_text(clean_c16) == []

    bad_c16 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine (Crypto Scope): crypto_nav=$10,000.00, invested=$3,000.00, "
        "free_cash=$6,000.00 (45.0%), locked_quote=$1,000.00 (25.0%), venues(binance=$10,000.00), "
        "intraday_var_95=$150.00 (5.00%), cvar_975=$100.00 (1.00%)\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$6,000.00 [locked_quote_usd=$1,000.00]\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [binance] BTCUSDC: free_BTC=0.05 ($3,000.00 USD), px=60000.0, avg_cost=60000.0 (pnl_vs_cost=0.0%), "
        "last_buy_px=59000.0 (pnl_vs_last_buy=+9.99%), last_sell_px=61000.0 (chg_vs_last_sell=+5.00%), "
        "open_lifo_lots=[0.02@58000.0(+9.00%), 0.03@61000.0(-1.64%)], lifo_avg=55000.0 (pnl_vs_lifo=+1.00%), "
        "limits(max_buy=$2000.0, max_sell=$4500.0)\n"
        "  * Active Cycle Cost & Drawdown Anchors:\n"
        "    - [binance] BTCUSDC: qty=0.05, cost=$4500.00, avg_cost=60000.0, pnl_vs_cost=+5.00%\n"
        "  * Last Cycle Execution Status: [binance] BTCUSDC BUY LIMIT FILLED "
        "(fill_px=59400.0, limit_px=59400.0, ref_px=60000.0, qty=0.01, notional=$800.00, slippage_bps=0.0, arr_bps=+100.0, id=777, age=1.0m)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "- Market Breadth: advance_ratio=0.5000, advancing=10/20, ETH/BTC=0.05000, ETH=$1800.00\n"
        "  * Cross-Market US Equities Telemetry:\n"
        "    | Symbol | Px | 24h | 7d | Pos24h | ExtVsRTH | Close | Source (Age) |\n"
        "    |---|---|---|---|---|---|---|---|\n"
        "    | NVDA_US_EQ | $151.50 | +1.00% | +2.00% | 80.0% | +5.50% | $150.00 | yahoo_ext_cached (10m) |\n"
        "  * Multi-Month & Annual Structure (3y / 36m lookback):\n"
        "    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) | 3y Range (Pos) | vs MA50 | vs MA200 | Swings (3y, YY-MM:px) |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | BTCUSDC | -20.0% | -10.0% | -5.0% | [$35.0K..$130.0K] (26.3%) | [$40.0K..$120.0K] (25.0%) | -10.0% | -5.0% | 25-10:120.0K->23-11:40.0K->now:60.0K |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 1m=+0.00% 3m=+0.50% 5m=+1.00% 15m=+6.00% 1h=+1.00% 24h=+4.00% "
        "24h_range=[57000.0, 61000.0] pos_24h=75.0% (dd_high=-1.64%, bounce_low=+5.26%, span=7.02%) | "
        "tape_15m=[-15m:58000.0, -10m:59000.0, -5m:59405.94, -3m:59701.49, -1m:60000.0, now:60000.0] "
        "15m_range=[58800.0, 60100.0] pos_15m=92.3% | sessions(asia=[56000.0, 60500.0], ldn=[62000.0, 61000.0]) | "
        "swing_wave(low=58000.0, high=61000.0, rally_low=+9.00%, pullback_high=-5.00%, major_low=57000.0(rally=+1.00%), major_high=62000.0(pb=-9.00%))\n"
        "    - Flow: agg_spot_cvd_15m=+$1.50M[usdc+usdt, vol=$1.00M], spot_vol_15m=$2.00M, spot_vol_1h=$1.20M\n"
        "### 4. MARKET BELLWETHERS (OBSERVE-ONLY):\n"
        "  | Symbol | Price | 15m | 1h | 6h | 24h | Pos24h | Context | Flow & Deriv |\n"
        "  |---|---|---|---|---|---|---|---|---|\n"
        "  | ETHUSDC | $1,800.00 | +0.50% | +2.50% | +1.00% | +6.00% | 70.0% | vs_btc(1h=+5.00%, 24h=-1.00%) | taker_ratio=1.10 |\n"
    )
    bad_vs = audit_rendered_prompt_text(bad_c16)
    bad_codes = {v.code for v in bad_vs}
    assert {
        "PROMPT_PRE_PERCENT_MATH",
        "PROMPT_POSITION_ANCHORS_AND_CYCLE_MATH",
        "PROMPT_TAPE_SWING_AND_FLOW_BOUNDS",
        "PROMPT_EXEC_AND_CROSS_MARKET_MATH",
    }.issubset(bad_codes)


def test_symmetric_sell_locked_base_and_replace_cap_invariants() -> None:
    """Validate locked_base_qty*px, replace_max_sell cap, open SELL vs locked_base_qty, and total-value position sort."""
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section

    clean_prompt = (
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine: crypto_nav=$5,000.00, invested=$1,055.79, free_cash=$3,944.21 (78.9%), "
        "venues(binance=$2,000.00, hyperliquid=$3,000.00)\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$1,965.05, hyperliquid USDC=$1,979.16\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [hyperliquid] HYPEUSDC: free_HYPE=0.000095 ($0.01 USD), locked_base_qty=16.8 ($1020.84 USD), "
        "px=60.764, limits(max_buy=$1979.16, max_sell=$0.0, replace_max_sell=$1020.84)\n"
        "    - [binance] BTCUSDC: free_BTC=0.00058 ($34.95 USD), px=60258.62, limits(max_buy=$1965.05, max_sell=$34.95)\n"
        "  * Active Open Orders on Exchange (Locking Liquidity) -- open_limit_orders:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | hyperliquid | HYPEUSDC | SELL | 60.98 | 16.8 | 0 | 617354053121 | AI | 2m | +0.36% | 55% | - |\n"
    )
    assert audit_rendered_prompt_text(clean_prompt, gateway_min_usd=10.0) == []

    # 1. Corrupted locked_base_usd valuation
    bad_lb = clean_prompt.replace("locked_base_qty=16.8 ($1020.84 USD)", "locked_base_qty=16.8 ($500.00 USD)")
    assert any(
        v.code == "PROMPT_POSITION_MATH" and "locked_base_usd" in v.subject
        for v in audit_rendered_prompt_text(bad_lb)
    )

    # 2. Corrupted replace_max_sell exceeding total free + locked position value
    bad_rep = clean_prompt.replace("replace_max_sell=$1020.84", "replace_max_sell=$1500.00")
    assert any(
        v.code == "PROMPT_POSITION_ANCHORS_AND_CYCLE_MATH" and "replace_max_sell" in v.subject
        for v in audit_rendered_prompt_text(bad_rep)
    )

    # 3. Corrupted open SELL rem_qty exceeding locked_base_qty
    bad_sell_qty = clean_prompt.replace("| SELL | 60.98 | 16.8 |", "| SELL | 60.98 | 24.5 |")
    assert any(
        v.code == "PROMPT_SECTION1_SUM_CONSERVATION" and "OpenSellVsLockedBase" in v.subject
        for v in audit_rendered_prompt_text(bad_sell_qty)
    )

    # 4. Snapshot-level locked_base_qty * px == locked_base_usd invariant
    bad_snap = {
        "portfolio_summary": {
            "tradable_positions": [
                {
                    "venue": "hyperliquid",
                    "symbol": "HYPEUSDC",
                    "free_base": 0.000095,
                    "value_usd": 0.01,
                    "locked_base_qty": 16.8,
                    "locked_base_usd": 400.0,
                    "price": 60.764,
                }
            ]
        }
    }
    assert any(
        v.code == "POSITION_VALUE_AND_ANCHOR_MATH" and "locked_base_usd" in v.subject
        for v in audit_snapshot_invariants(bad_snap)
    )

    # 5. Live Tradable Spot Instruments sorts by total position value (value_usd + locked_base_usd)
    ps_sort = {
        "tradable_positions": [
            {
                "venue": "binance",
                "symbol": "BTCUSDC",
                "base": "BTC",
                "quote": "USDC",
                "free_base": 0.00058,
                "value_usd": 34.95,
                "free_quote": 1000.0,
                "price": 60258.62,
            },
            {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "base": "HYPE",
                "quote": "USDC",
                "free_base": 0.000095,
                "value_usd": 0.01,
                "locked_base_qty": 16.8,
                "locked_base_usd": 1020.84,
                "free_quote": 1000.0,
                "price": 60.764,
            },
        ]
    }
    sec1_text = "\n".join(_format_portfolio_section(ps_sort, asset_scope="crypto", min_usd=10.0, max_usd=2000.0))
    assert sec1_text.index("[hyperliquid] HYPEUSDC:") < sec1_text.index("[binance] BTCUSDC:")


def test_cycle18_sre_no_raw_python_dicts_and_unassessed_word_boundary() -> None:
    """Verify auto_technical_repair formats watchdog/state/config dicts cleanly and unassessed headlines truncate cleanly."""
    from types import SimpleNamespace
    from botcore import topic_spec
    from intelligence.sentiment.collectors.macro_telemetry_collector import MacroAndNewsSensorsCollector
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt

    sensors = SimpleNamespace(
        evaluated_at_ts=1_795_713_000.0,
        active_heartbeats={"tradeall.heartbeat": 12.0},
        state_files={"resource_watchdog_state.json": {"offenders": 1, "rss_mb": 1269}},
        fleet_processes=[{"name": "tradeall", "is_running": True, "heartbeat_fresh": True}],
        system_and_vpn={
            "load_avg": [1.2, 1.1, 1.0],
            "mem_used_pct": 55.0,
            "mem_avail_mb": 2400.0,
            "disk_used_pct": 65.0,
            "disk_free_gb": 10.0,
            "vpn_interface": "wgpia0",
            "vpn_tunnel_up": True,
            "internet_healthy": True,
            "default_route_present": True,
            "dns_servers": ["127.0.0.53"],
            "vpn_outage_active": False,
            "config_audit": {"checked_files": ["procs.conf"], "issues": [{"file": "config.env", "issue": "stale_key"}]},
            "resource_watchdog_offenders": [
                {
                    "key": "1621659:226304488",
                    "command": "python intelligence/globaltelemetry_collector.py",
                    "reasons": ["RSS 1269 MB"],
                    "consecutive_high": 3,
                }
            ],
            "llm_catalog_audit": {
                "agy_models_ok": True,
                "configured_models": ["gemini-4"],
                "available_count": 27,
                "binary_versions": {"agy": "1.5.18"},
                "recommended_config_updates": {"AI_EXECUTOR_MODEL": "gemini-4-pro"},
            },
        },
    )
    logs = LogEventSummary(total_scanned_files=16, error_count=0, warning_count=0)
    tr_prompt = build_supervisor_prompt(sensors, logs=logs, spec=topic_spec("auto_technical_repair"), compact_rules=False)
    assert audit_rendered_prompt_text(tr_prompt) == []
    assert "{'" not in tr_prompt.split("LIVE TELEMETRY SNAPSHOT:", 1)[1]
    assert "RSS 1269 MB" in tr_prompt
    assert "AI_EXECUTOR_MODEL=gemini-4-pro" in tr_prompt

    long_title = (
        "Russian lawmakers propose up to five years in prison for sharing photos and videos of drone strike aftermath"
    )
    gt_cur: dict[str, object] = {"ts": 1000.0, "summary": "Calm", "headlines_digest": ""}
    valid_news = [{"title": long_title, "is_high_severity": True, "first_seen_ts": 1200.0, "age_min": 5.0}]
    MacroAndNewsSensorsCollector._reconcile_geopolitical_deescalation(
        gt_cur,
        valid_news,
        valid_news,
        set(),
        cache_dir="cachedb",
        now_ts=1500.0,
        allow_network=False,
        persist=False,
        read_json_fn=None,
    )
    note = str(gt_cur.get("live_unassessed_high_sev_note") or "")
    assert "of dron)" not in note
    assert note.endswith("...)")


def test_cycle18_section1_parity_scorecard_and_structure_options_invariants() -> None:
    """Validate Scorecard, Binance reconciled, RecentFills parity, domain ages, options VRP, LVN, Kalman, sibling & disjointness."""
    clean_c18 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 0. CLOCK & SNAPSHOT: 2026-11-26 19:10:03 EET (Thu)\n"
        "- Snapshot Domain Ages:\n"
        "  * Live: prices_newest=8.6s, prices_oldest=9.5s, orderbook_newest=7.2s, orderbook_oldest=20.6s\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine: crypto_nav=$10,000.00, invested=$2,000.00, free_cash=$8,000.00 (80.0%), "
        "venues(binance=$6,000.00, hyperliquid=$4,000.00)\n"
        "  * Total Binance Portfolio Value: $6,110.00 USDC (snapshot_age=5.0m, live_reconciled=$6,000.00 USDC)\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$4,000.00, hyperliquid USDC=$4,000.00\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [binance] BTCUSDC: free_BTC=0.033333 ($2000.00 USD), px=60000.0, avg_cost=59000.0 (pnl_vs_cost=+1.69%), "
        "last_buy_px=59000.0 (pnl_vs_last_buy=+1.69%), last_sell_px=61000.0 (chg_vs_last_sell=-1.64%), "
        "lifo_avg=59000.0 (pnl_vs_lifo=+1.69%), lifo_realized_pnl=+$45.20, limits(max_buy=$2000.0, max_sell=$2000.0)\n"
        "  * AI Decision Scorecard (48h, last 5/7): 2W/0BE/3L, avg=-1.50%, net=-$20\n"
        "  * BTCUSDC Last Action=BUY (by=AI): Last BUY=0.033333 @ 59000.0 (age=2.0h, by=AI) | "
        "Last SELL=0.01 @ 61000.0 (age=10.0h, by=AI) | avg_cost=59000.0 | lifo_avg=59000.0 | Sub-Cycle LIFO Realized PnL=+$45.20\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "- US Equities, Futures & Macro Rates Benchmarks: SPY=$716.70 (+0.23% 24h) | QQQ=$633.93 (-0.23% 24h) | "
        "BTC_DVOL=51.9%/ETH_DVOL=65.5% | ETH_Options(RV=79.8%, VRP=-14.3%, PC_OI=0.55)\n"
        "  * Multi-Month & Annual Structure (3y / 36m lookback):\n"
        "    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) | 3y Range (Pos) | vs MA50 | vs MA200 | Swings (3y, YY-MM:px) |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | SPY | +5.1% | -6.9% | -6.8% | [$629.28..$781.62] (57.4%) | [$453.34..$781.62] (80.2%) | -5.4% | -2.2% | 23-11:453.3->now:716.7 |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: vol_profile(POC=59500.0[-0.83%], sec_POC=60800.0, LVN=60100.0, VAL=59000.0[-1.67%], VAH=61000.0[+1.67%], va_pos=50.0%) | "
        "kalman_vel=+0.00767 | kinematics(vel_90s=+0.0500%/m, kalman_z=+0.21)\n"
        "  * HYPEUSDC (sibling venue: HYPEUSD=$60.47 [+0.05%]): Price=$60.4425\n"
        "    - Trend: kalman_vel=-0.02638 | kinematics(vel_5m=-0.0178%/m, kalman_z=-0.37)\n"
        "### 4. MARKET BELLWETHERS (OBSERVE-ONLY):\n"
        "  | Symbol | Price | 15m | 1h | 6h | 24h | Pos24h | Context | Flow & Deriv |\n"
        "  |---|---|---|---|---|---|---|---|---|\n"
        "  | ETHUSDC | $1,692.86 | +0.24% | +0.17% | -0.02% | +2.19% | 64.0% | - | taker_ratio=1.25 |\n"
    )
    assert audit_rendered_prompt_text(clean_c18) == []

    bad_c18 = (
        clean_c18
        .replace("prices_newest=8.6s, prices_oldest=9.5s", "prices_newest=25.0s, prices_oldest=9.5s")
        .replace("live_reconciled=$6,000.00 USDC", "live_reconciled=$5,500.00 USDC")
        .replace("last 5/7): 2W/0BE/3L", "last 5/4): 2W/0BE/4L")
        .replace("Last BUY=0.033333 @ 59000.0", "Last BUY=0.033333 @ 57500.0")
        .replace("Sub-Cycle LIFO Realized PnL=+$45.20", "Sub-Cycle LIFO Realized PnL=+$12.00")
        .replace("VRP=-14.3%", "VRP=-5.0%")
        .replace("now:716.7 |", "now:680.0 |")
        .replace("LVN=60100.0", "LVN=61500.0")
        .replace("kalman_z=+0.21", "kalman_z=-0.85")
        .replace("HYPEUSD=$60.47 [+0.05%]", "HYPEUSD=$60.47 [+2.50%]")
        + "  | BTCUSDC | $60,000.00 | +0.00% | +0.00% | +0.00% | +0.00% | 50.0% | - | taker_ratio=1.00 |\n"
    )
    viols = audit_rendered_prompt_text(bad_c18)
    subjs = {v.subject for v in viols}
    codes = {v.code for v in viols}
    assert {
        "PROMPT_SECTION1_PARITY_AND_SCORECARD_MATH",
        "PROMPT_STRUCTURE_AND_OPTIONS_MATH",
    }.issubset(codes)
    assert {
        "Scorecard.outcome_sum",
        "Scorecard.window_bounds",
        "Section1.VenueReconciled:binance",
        "RecentFillsParity:BTCUSDC:last_buy_px",
        "RecentFillsParity:BTCUSDC:lifo_pnl",
        "Section0.DomainAgeOrder:prices",
        "Options.ETH_VRP",
        "LongHorizon.SPY_vs_Sec2",
        "BTCUSDC:vol_profile_LVN",
        "BTCUSDC:kalman_sign",
        "HYPEUSDC:sibling_header:HYPEUSD",
        "Section3_4_Overlap:BTCUSDC",
    }.issubset(subjs)


def test_macro_prints_hl_cash_and_new_invariants() -> None:
    """Verify live_macro_prints formatting, HL cash_usd/free_cash_usd parity, and new prompt invariants."""
    from intelligence.sentiment.evaluators.prompt_delta_evaluator import evaluate_prompt_delta_plan
    from orchestratorOS.supervisor.prompt_sections import (
        _format_hyperliquid_summary_line,
        _format_macro_calendar_line,
    )

    # 1. live_macro_prints renders structured dicts cleanly with zero RAW_PYTHON_DICT leaks.
    mc_line = _format_macro_calendar_line({
        "session_label": "US Cash Open",
        "next_high_impact_event": "US CPI at 15:30 EET",
        "next_event_is_high_impact": True,
        "live_macro_prints": [
            {
                "event": "US CPI",
                "actual": "3.2%",
                "consensus": "3.1%",
                "prior": "3.0%",
                "surprise": "+0.1%",
                "surprise_zscore": 1.0,
                "stance": "HAWKISH_HEADWIND",
            }
        ],
    })
    assert mc_line is not None
    assert "live_macro_prints=[US CPI: act=3.2% vs cons=3.1% (prior=3.0%, surprise=+0.1%, z=+1.00, HAWKISH_HEADWIND)]" in mc_line
    assert "{'event':" not in mc_line
    assert audit_rendered_prompt_text(f"LIVE TELEMETRY SNAPSHOT:\n{mc_line}\n") == []

    # 2. _format_hyperliquid_summary_line supports legacy cash_usd AND prompt_delta_evaluator detects free_cash_usd/locked_quote_usd changes.
    hl_legacy = _format_hyperliquid_summary_line(
        {"engine": "HL HYPE (long-hold)", "paper": False, "qty": 16.8, "value_usd": 1016.01, "cash_usd": 3102.38}
    )
    assert "free_cash=$3,102.38" in hl_legacy and "qty=16.8 ($1,016.01)" in hl_legacy

    class _HLWrap:
        def __init__(self, hl_dict: dict) -> None:
            self.evaluated_at_ts = 1795700000.0
            self.macro_and_sentiment = {}
            self.portfolio_summary = {"hyperliquid_readonly": hl_dict}
            self.breaking_news = []
            self.source_ages_sec = {}

    s_hl1 = _HLWrap({"engine": "hl", "paper": False, "qty": 10.0, "free_cash_usd": 3100.0, "locked_quote_usd": 0.0})
    p_hl1 = evaluate_prompt_delta_plan(s_hl1, asset_scope="crypto", now_ts=1795700000.0, is_warm_resume=False, conversation_id="cid-hl")
    s_hl2 = _HLWrap({"engine": "hl", "paper": False, "qty": 10.0, "free_cash_usd": 2100.0, "locked_quote_usd": 1000.0})
    p_hl2 = evaluate_prompt_delta_plan(s_hl2, asset_scope="crypto", now_ts=1795700300.0, is_warm_resume=True, prev_state=p_hl1.next_state, conversation_id="cid-hl")
    assert p_hl2.action_for("hyperliquid_readonly") == "SHOW_NEW"

    # 3. New invariants: terminal plan RR prohibition and Section 1 vs Section 3 price parity.
    clean_new = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 0. CLOCK & SNAPSHOT: 2026-11-26 19:00:00 EET (Thu)\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "    - [hyperliquid] HYPEUSDC: free_HYPE=10.0 ($603.73 USD), px=60.3725, limits(max_buy=$2000.0, max_sell=$603.73)\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | hyperliquid | HYPEUSDC | SELL | 60.78 | 16.8 | 0 | 617365492660 | AI | 49.1m | +0.67% | 69% | 59.5(-2.11%)/61.95(+1.92%) RR@limit=1.09x [ACTIVE] | - |\n"
        "  * Active AI Trade Plans (Persistent Exit/Invalidation Memory):\n"
        "    - [binance] ARBUSDC BUY@0.1125 (FILLED, spot=0.113, age=3.7h): target=0.1156 (+2.30% vs_spot), invalidation=0.11 (-2.65% vs_spot) [INVALIDATED]\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * HYPEUSDC: Price=$60.3725\n"
        "    - Trend: 24h=+1.00%\n"
    )
    assert audit_rendered_prompt_text(clean_new) == []

    bad_new = (
        clean_new
        .replace("px=60.3725", "px=62.50")
        .replace("invalidation=0.11 (-2.65% vs_spot) [INVALIDATED]", "invalidation=0.11 (-2.65% vs_spot), RR@spot=0.87x [INVALIDATED]")
    )
    new_viols = audit_rendered_prompt_text(bad_new)
    new_codes = {v.code for v in new_viols}
    new_subjs = {v.subject for v in new_viols}
    assert {
        "PROMPT_SEC1_SEC3_PRICE_PARITY",
        "PROMPT_ACTIVE_PLAN_RR_MATH",
    }.issubset(new_codes)
    assert {
        "hyperliquid:HYPEUSDC",
        "binance:ARBUSDC:terminal_rr",
    }.issubset(new_subjs)


def test_cycle19_kalman_sci_hygiene_and_wave2_micro_flow_nesting_invariants() -> None:
    """Verify signed SCI_NOTATION detection, plain-decimal kalman_vel/_fmt_px, and Wave-2 flow/range/book/plan invariants."""
    from orchestratorOS.supervisor.prompt_sections import _build_market_price_symbol_record, _fmt_px

    # 1. Tiny kalman_vel and sub-1e-4 price avoid scientific notation (e.g. +7.00e-05 -> +0.00007)
    rec = _build_market_price_symbol_record(
        "SPCXxUSD",
        {"price": 129.25, "kalman_vel": 7e-05, "chg_24h_pct": 1.0},
        [],
        btc_entry=None,
        obs_syms=set(),
        compact_observe_only=False,
        active_symbols=None,
    )
    assert "kalman_vel=+0.00007" in rec["legacy_line"]
    assert "e-05" not in rec["legacy_line"].lower()
    assert _fmt_px(5e-05) == "$0.00005"

    # 2. Signed scientific notation (+7.00e-05) is now caught by PROMPT_NUMERIC_HYGIENE
    sci_prompt = "LIVE TELEMETRY SNAPSHOT:\n### 3. TRADABLE MARKETS:\n  * SPCXxUSD: Price=$129.25\n    - Trend: kalman_vel=+7.00e-05\n"
    assert any(
        v.code == "PROMPT_NUMERIC_HYGIENE" and v.subject == "SCI_NOTATION"
        for v in audit_rendered_prompt_text(sci_prompt)
    )

    # 3. Clean Wave-2 prompt (range nesting, alt_btc_24h, ob_mid, liq order, buy-sell=cvd, flow_horizons, slippage_bps, plan geom)
    clean_c19 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Active AI Trade Plans (Persistent Exit/Invalidation Memory):\n"
        "    - [binance] ADAUSDC BUY@0.1496 (FILLED, spot=0.1495, age=0.1h): target=0.1538 (+2.88% vs_spot), invalidation=0.1478 (-1.14% vs_spot), RR@spot=2.53x [ACTIVE]\n"
        "    - [binance] TAOUSDC SELL@182.9 (FILLED, spot=182.9, age=0.3h): target=180.5 (-1.31% vs_spot), invalidation=185.1 (+1.20% vs_spot), RR@spot=1.09x [ACTIVE]\n"
        "  * Last Cycle Execution Status: [binance] ADAUSDC BUY LIMIT FILLED (fill_px=0.1496, limit_px=0.1497, ref_px=0.1497, qty=6680.0, notional=$999.33, slippage_bps=-6.68, id=1706227251, age=8.6m)\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 15m=+0.10% 24h=+2.00% 24h_range=[58000.0, 61000.0] pos_24h=66.7% (dd_high=-1.64%, bounce_low=+3.45%, span=5.17%) | "
        "15m_range=[59500.0, 60500.0] pos_15m=50.0% | 7d_range=[55000.0, 64000.0] pos_7d=55.6% (dd_high=-6.25%, bounce_low=+9.09%, span=16.36%) | "
        "alt_btc_24h(pos=51.3%, dd_high=-1.75%, bounce_low=+1.91%, beta=1.10, corr=0.78) | kalman_vel=+0.00007\n"
        "    - Book: spread=0.33bps (bid=59999.0/ask=60001.0), ob_mid=60000.0, "
        "liq_clusters(long_liq=$59000.0[$50.0M, -1.67%], short_liq=$61000.0[$30.0M, +1.67%], deep_long=$57000.0[$80.0M, -5.00%], deep_short=$63000.0[$50.0M, +5.00%], src=model_est)\n"
        "    - Flow: taker_ratio=1.2000 (buy_v=$12.00M/sell_v=$10.00M), cvd_15m=+$2.00M, "
        "flow_horizons(5m=tr:1.15/cvd:+$250.0K, 1h=tr:0.85/cvd:-$400.0K, 4h=tr:1.05/cvd:+$1.20M)\n"
    )
    assert audit_rendered_prompt_text(clean_c19) == []

    # 4. Corrupted Wave-2 prompt trips every new check
    bad_c19 = (
        clean_c19
        .replace("target=0.1538 (+2.88% vs_spot), invalidation=0.1478 (-1.14% vs_spot), RR@spot=2.53x",
                 "target=0.1450 (-3.01% vs_spot), invalidation=0.1520 (+1.67% vs_spot)")
        .replace("slippage_bps=-6.68", "slippage_bps=+25.00")
        .replace("15m_range=[59500.0, 60500.0]", "15m_range=[57000.0, 60500.0]")
        .replace("7d_range=[55000.0, 64000.0]", "7d_range=[59000.0, 64000.0]")
        .replace("alt_btc_24h(pos=51.3%, dd_high=-1.75%, bounce_low=+1.91%, beta=1.10, corr=0.78)",
                 "alt_btc_24h(pos=120.0%, dd_high=+2.00%, bounce_low=-1.50%, beta=1.10, corr=1.50)")
        .replace("ob_mid=60000.0", "ob_mid=60500.0")
        .replace("deep_long=$57000.0[$80.0M, -5.00%]", "deep_long=$59800.0[$80.0M, -1.16%]")
        .replace("buy_v=$12.00M/sell_v=$10.00M", "buy_v=$15.00M/sell_v=$10.00M")
        .replace("5m=tr:1.15/cvd:+$250.0K", "5m=tr:1.45/cvd:-$250.0K")
    )
    bad_vs = audit_rendered_prompt_text(bad_c19)
    bad_subjs = {v.subject for v in bad_vs}
    assert {
        "binance:ADAUSDC:plan_geometry",
        "Exec.BUY.slippage_bps",
        "BTCUSDC:15m_in_24h",
        "BTCUSDC:24h_in_7d",
        "BTCUSDC:alt_btc_24h",
        "BTCUSDC:ob_mid",
        "BTCUSDC:liq_order",
        "BTCUSDC:cvd_vs_buy_sell",
        "BTCUSDC:flow_horizon_5m",
    }.issubset(bad_subjs)

    # 5. Snapshot-level range nesting & ob_mid checks
    bad_snap = {
        "prices_and_trends": {
            "BTCUSDC": {
                "price": 60000.0,
                "low_15m": 57000.0,
                "high_15m": 60500.0,
                "low_24h": 58000.0,
                "high_24h": 61000.0,
                "low_7d": 59000.0,
                "high_7d": 64000.0,
            }
        },
        "microstructure": {
            "BTCUSDC": {
                "best_bid": 59999.0,
                "best_ask": 60001.0,
                "ob_mid_price": 60500.0,
            }
        },
    }
    snap_subjs = {v.subject for v in audit_snapshot_invariants(bad_snap)}
    assert {"BTCUSDC:15m_in_24h", "BTCUSDC:24h_in_7d", "BTCUSDC:ob_mid"}.issubset(snap_subjs)


def test_cycle20_wave3_per_venue_nav_spot_flow_va_hold_weibull_atr_and_cross_parity() -> None:
    """Validate per-venue NAV conservation, spot_cvd<=spot_vol<=agg_vol, whale bounds, VA hold tags, Weibull, ATR, parity & IDs."""
    clean_c20 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine: crypto_nav=$10,000.00, invested=$2,500.00, free_cash=$7,500.00 (75.0%), "
        "venues(binance=$6,500.00, kraken=$3,500.00)\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$5,000.00, kraken USD=$2,500.00\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [binance] BTCUSDC: free_BTC=0.025 ($1500.00 USD), px=60000.0, limits(max_buy=$2000.0, max_sell=$1500.0)\n"
        "    - [kraken] SPCXxUSD: free_SPCXx=7.751938 ($1000.00 USD), px=129.0, limits(max_buy=$0.0, max_sell=$1000.0)\n"
        "  * Kraken Tokenized Equities / xStocks: SPCX=$128.95, EXT_CLOSE, xstock_vs_underlying=+0.04%\n"
        "  * Recent Autonomous Intents:\n"
        "    - [binance] BTCUSDC BUY LIMIT FILLED (fill_px=60000.0, qty=0.01, notional=$600.00, id=1001, age=0.5h)\n"
        "    - [binance] BTCUSDC SELL LIMIT FILLED (fill_px=60500.0, qty=0.01, notional=$605.00, id=1002, age=0.2h)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "- Market Breadth: advance_ratio=0.5000, advancing=10/20, ETH/BTC=0.02833, ETH=$1700.00 (+1.00% 24h)\n"
        "  * Cross-Market US Equities Telemetry:\n"
        "    | Symbol | Px | 24h | 7d | Pos24h | ExtVsRTH | Close | Source (Age) |\n"
        "    |---|---|---|---|---|---|---|---|\n"
        "    | SPCX_US_EQ | $128.95 | +2.15% | -10.08% | 98.6% | +1.31% | $127.28 | yahoo_ext_cached (900m) |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: vol_profile(POC=58500.0[-2.50%], VAL=58000.0[-3.33%], VAH=59500.0[-0.83%], va_pos=133.3%, above_vah=45m, vp_source=REAL_VOL) | "
        "atr(15m=0.35%, 1h=0.75%, 4h=1.80%) | long_trend=UP(40.0h, est_rem=20.0h, med_d=3.0d/p90=6.5d)\n"
        "    - Flow: whale_long_pct=65.0%, spot_cvd_15m=+$40.0K[real_spot], agg_spot_cvd_15m=+$120.0K[usdc+usdt, vol=$500.0K], spot_vol_15m=$150.0K, spot_vol_1h=$600.0K\n"
        "### 4. MARKET BELLWETHERS (OBSERVE-ONLY):\n"
        "  | Symbol | Price | 15m | 1h | 6h | 24h | Pos24h | Context | Flow & Deriv |\n"
        "  |---|---|---|---|---|---|---|---|---|\n"
        "  | ETHUSDC | $1,698.00 | +0.00% | +0.00% | +0.00% | +1.00% | 50.0% | - | taker_ratio=1.00 |\n"
    )
    assert audit_rendered_prompt_text(clean_c20) == []

    bad_c20 = (
        clean_c20
        .replace("venues(binance=$6,500.00, kraken=$3,500.00)", "venues(binance=$5,500.00, kraken=$4,500.00)")
        .replace("id=1002", "id=1001")
        .replace("va_pos=133.3%, above_vah=45m", "va_pos=133.3%, below_val=45m")
        .replace("med_d=3.0d/p90=6.5d", "med_d=9.0d/p90=6.5d")
        .replace("atr(15m=0.35%, 1h=0.75%, 4h=1.80%)", "atr(15m=2.50%, 1h=0.75%, 4h=1.80%)")
        .replace("whale_long_pct=65.0%", "whale_long_pct=112.0%")
        .replace("spot_cvd_15m=+$40.0K[real_spot]", "spot_cvd_15m=+$250.0K[real_spot]")
        .replace("vol=$500.0K", "vol=$80.0K")
        .replace("ETH=$1700.00", "ETH=$1950.00")
        .replace("| SPCX_US_EQ | $128.95 |", "| SPCX_US_EQ | $138.00 |")
    )
    bad_vs = audit_rendered_prompt_text(bad_c20)
    bad_subjs = {v.subject for v in bad_vs}
    assert {
        "Section1.VenueNavSum:binance",
        "Section1.RecentIntents.DuplicateID:1001",
        "BTCUSDC:va_hold_dir",
        "BTCUSDC:weibull_quantiles",
        "BTCUSDC:atr_bounds",
        "BTCUSDC:whale_long_pct",
        "BTCUSDC:spot_cvd_vs_vol",
        "BTCUSDC:spot_vol_vs_agg",
        "MarketBreadth.ETH_vs_Sec4",
        "xStocks.SPCX_vs_CrossEq",
    }.issubset(bad_subjs)


def test_multi_order_last_cycle_execution_status_no_false_status_conflict() -> None:
    """Semicolon-separated multi-order last_cycle_execution_status must pair each status with its own id."""
    clean_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Active Open Orders & Linked Trade Plans (Locking Liquidity) — open_limit_orders:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | binance | ARBUSDC | SELL | 0.115 | 2353.9 | 0 | 568763607 | AI | 19.6m | +0.44% | 74% | - | - |\n"
        "  * Last Cycle Execution Status — last_cycle_execution_status: "
        "[binance] ARBUSDC SELL LIMIT OPEN_RESTING (limit_px=0.115, ref_px=0.1138, notional=$270.98, id=568763607, age=19.6m); "
        "[hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=62.06, limit_px=62.06, ref_px=62.088, qty=19.33, notional=$1,199.62, slippage_bps=0.0, arr_bps=-4.51, id=617441855947, age=2.3m)\n"
        "  * Recent Autonomous Intents:\n"
        "    - [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=62.06, qty=19.33, notional=$1,199.62, target=63.3, inval=61.5, slippage_bps=0.0, arr_bps=-4.51, id=617441855947, age=0.04h)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
    )
    assert audit_rendered_prompt_text(clean_prompt) == []

    # Cross-venue same native order ID (binance:ARBUSDC open 568763607 vs hyperliquid:HYPEUSDC filled 568763607)
    # must NOT fire false-positive PROMPT_ORDER_LIFECYCLE_CONSISTENCY or Section1.FillParity violations.
    cross_venue_same_id = clean_prompt.replace("id=617441855947", "id=568763607")
    assert audit_rendered_prompt_text(cross_venue_same_id) == []

    # True same-venue/same-symbol contradiction on the FIRST semicolon-separated item (568763607) must still be caught.
    bad_first = clean_prompt.replace(
        "- [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=62.06, qty=19.33, notional=$1,199.62, target=63.3, inval=61.5, slippage_bps=0.0, arr_bps=-4.51, id=617441855947, age=0.04h)",
        "- [binance] ARBUSDC SELL LIMIT FILLED (fill_px=0.115, qty=2353.9, notional=$270.70, id=568763607, age=0.04h)",
    )
    bad_viols = [v for v in audit_rendered_prompt_text(bad_first) if v.code == "PROMPT_ORDER_LIFECYCLE_CONSISTENCY"]
    assert any("568763607" in v.detail for v in bad_viols)


def test_cycle21_wave4_lifo_qty_active_plan_breach_spot_perp_sibling_ext_fg_cal_and_fill_parity() -> None:
    """Validate LIFO lot qty cap, active-plan breach/spot parity, Spot/Perp equity, xStocks sibling, header ExtVsRTH, Fear&Greed, calibration offset sum, and LCES/RecentIntents fill parity."""
    clean_c21 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine: crypto_nav=$5,000.00, invested=$2,500.00, free_cash=$2,500.00 (50.0%), "
        "venues(hyperliquid=$4,000.00, t212=$1,000.00)\n"
        "  * Available Free Quote Cash per Venue: hyperliquid USDC=$2,500.00\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [hyperliquid] HYPEUSDC: free_HYPE=25.0 ($1500.00 USD), px=60.0, avg_cost=58.0 (pnl_vs_cost=3.45%), "
        "open_lifo_lots=[10.0@56.0(+7.14%), 15.0@59.333333(+1.12%)], lifo_avg=58.0 (pnl_vs_lifo=3.45%), limits(max_buy=$2000.0, max_sell=$1500.0)\n"
        "    - [t212] SPCX_US_EQ: free_SPCX_US_EQ=7.751938 ($1000.00 USD), px=129.0, limits(max_buy=$0.0, max_sell=$1000.0)\n"
        "  * Active AI Trade Plans (Persistent Exit/Invalidation Memory):\n"
        "    - [hyperliquid] HYPEUSDC BUY@58.0 (FILLED, spot=60.0, age=0.5h): target=63.0 (+5.00% vs_spot), invalidation=57.0 (-5.00% vs_spot), RR@spot=1.00x [ACTIVE]\n"
        "  * AI Execution & Plan Calibration (7d): plans=10 (BUY:4hit/2inv/2early/2open, hit=67%); "
        "venue_tca(hyperliquid: LIM 6/10[60%] slip_bps=-0.2 arr_bps=-10.0); fill_by_offset(<=40bp:75%[3/4], 40-100bp:50%[3/6])\n"
        "  * Kraken Tokenized Equities / xStocks: SPCX=$129.00, EXT_CLOSE, xstock_vs_underlying=+0.00% | "
        "t212_sibling(SPCX_US_EQ: qty=7.751938, avg_cost=140.0, pnl_vs_cost=-7.86%, peak_px=160.0[-19.38%], last_sell=125.0(REDUCE))\n"
        "  * Hyperliquid Spot/Perp Equity Summary: engine=HL HYPE, paper=False, equity=$4,000.00, free_cash=$2,500.00, qty=25.0 ($1,500.00)\n"
        "  * Last Cycle Execution Status — last_cycle_execution_status: "
        "[hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=58.0, limit_px=58.0, ref_px=58.0, qty=10.0, notional=$580.00, slippage_bps=0.0, arr_bps=0.0, id=9001, age=5.0m)\n"
        "  * Recent Autonomous Intents:\n"
        "    - [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=58.0, qty=10.0, notional=$580.00, target=63.0, inval=57.0, slippage_bps=0.0, arr_bps=0.0, id=9001, age=0.08h)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "- Fear & Greed: 15 (Extreme Fear, 7d_chg=-5, 7d_hist=[15, 18, 17, 16, 18, 19, 20], age=2.0m)\n"
        "### 3. TRADABLE US EQUITIES (UNIFIED PRICE, VOLUME ZONES & FLOW):\n"
        "  * SPCX_US_EQ: Price=$129.00 [src=yahoo_ext_cached, age=10.0m, ext_vs_rth=+1.57%, t212_close=$127.00]\n"
        "    - Trend: 24h=+1.57%\n"
    )
    assert audit_rendered_prompt_text(clean_c21) == []

    bad_c21 = (
        clean_c21
        .replace("open_lifo_lots=[10.0@56.0(+7.14%), 15.0@59.333333(+1.12%)]", "open_lifo_lots=[15.0@56.0(+7.14%), 20.0@59.333333(+1.12%)]")
        .replace("spot=60.0, age=0.5h): target=63.0 (+5.00% vs_spot), invalidation=57.0 (-5.00% vs_spot), RR@spot=1.00x [ACTIVE]", "spot=55.0, age=0.5h): target=63.0 (+14.55% vs_spot), invalidation=57.0 (+3.64% vs_spot), RR@spot=4.00x [ACTIVE]")
        .replace("40-100bp:50%[3/6]", "40-100bp:50%[5/10]")
        .replace("pnl_vs_cost=-7.86%, peak_px=160.0[-19.38%]", "pnl_vs_cost=-2.00%, peak_px=160.0[-5.00%]")
        .replace("equity=$4,000.00, free_cash=$2,500.00, qty=25.0 ($1,500.00)", "equity=$4,500.00, free_cash=$2,500.00, qty=25.0 ($1,500.00)")
        .replace("- [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=58.0, qty=10.0, notional=$580.00,", "- [hyperliquid] HYPEUSDC BUY LIMIT FILLED (fill_px=59.0, qty=10.0, notional=$590.00,")
        .replace("Fear & Greed: 15 (Extreme Fear, 7d_chg=-5, 7d_hist=[15, 18, 17, 16, 18, 19, 20]", "Fear & Greed: 15 (Extreme Fear, 7d_chg=-2, 7d_hist=[22, 18, 17, 16, 18, 19, 20]")
        .replace("ext_vs_rth=+1.57%, t212_close=$127.00", "ext_vs_rth=+5.00%, t212_close=$127.00")
    )
    bad_subjs = {v.subject for v in audit_rendered_prompt_text(bad_c21)}
    assert {
        "hyperliquid:HYPEUSDC:lifo_lots_qty",
        "hyperliquid:HYPEUSDC:spot_parity",
        "hyperliquid:HYPEUSDC:active_status_breach",
        "Calibration.offset_vs_venue_tca",
        "xStocks.sibling:SPCX_US_EQ:pnl_vs_cost",
        "xStocks.sibling:SPCX_US_EQ:peak_dd",
        "Section1.SpotPerpEquitySum:hyperliquid",
        "Section1.SpotPerpVenueParity:hyperliquid",
        "Section1.FillParity:9001:fill_px",
        "Section2.FearGreed:hist_parity",
        "Section2.FearGreed:chg_7d",
        "SPCX_US_EQ:HeaderExtVsRTH",
    }.issubset(bad_subjs)


def test_temporal_peak_px_monotonicity_and_nav_jump_conservation() -> None:
    """Validate consecutive-snapshot peak_px monotonicity and anti-phantom NAV-jump conservation."""
    snap_t1 = {
        "evaluated_at_ts": 1_700_000_000.0,
        "asset_scope": "crypto",
        "portfolio_summary": {
            "portfolio_risk_engine": {
                "unified_nav_usd": 17000.0,
                "invested_exposure_usd": 2000.0,
                "global_free_cash_usd": 15000.0,
                "locked_quote_usd": 0.0,
            },
            "tradable_positions": [
                {
                    "venue": "binance",
                    "symbol": "ADAUSDC",
                    "free_base": 6666.6667,
                    "locked_base_qty": 0.0,
                    "price": 0.15,
                    "active_avg_buy_px": 0.148,
                    "trailing_peak": 0.155,
                },
                {
                    "venue": "hyperliquid",
                    "symbol": "HYPEUSDC",
                    "free_base": 16.0,
                    "locked_base_qty": 0.0,
                    "price": 62.5,
                    "active_avg_buy_px": 62.0,
                    "trailing_peak": 62.88,
                },
            ],
            "recent_orders": {
                "HYPEUSDC": {"last_buy": {"ts_ms": 1_699_999_000_000}},
            },
        },
    }
    anchor_t1 = extract_temporal_invariant_anchor(snap_t1)
    assert anchor_t1["nav_usd"] == 17000.0
    assert anchor_t1["positions"]["binance:ADAUSDC"]["peak_px"] == 0.155
    assert anchor_t1["latest_fill_ts"] == 1_699_999_000.0

    # Clean next cycle: ADA ticks up +0.01 (+$66.67 MTM), peak_px climbs monotonically, NAV follows MTM
    snap_t2_clean = {
        "evaluated_at_ts": 1_700_000_360.0,
        "asset_scope": "crypto",
        "portfolio_summary": {
            "portfolio_risk_engine": {
                "unified_nav_usd": 17066.67,
                "invested_exposure_usd": 2066.67,
                "global_free_cash_usd": 15000.0,
                "locked_quote_usd": 0.0,
            },
            "tradable_positions": [
                {
                    "venue": "binance",
                    "symbol": "ADAUSDC",
                    "free_base": 6666.6667,
                    "locked_base_qty": 0.0,
                    "price": 0.16,
                    "active_avg_buy_px": 0.148,
                    "trailing_peak": 0.16,
                },
                {
                    "venue": "hyperliquid",
                    "symbol": "HYPEUSDC",
                    "free_base": 16.0,
                    "locked_base_qty": 0.0,
                    "price": 62.5,
                    "active_avg_buy_px": 62.0,
                    "trailing_peak": 62.88,
                },
            ],
            "recent_orders": {
                "HYPEUSDC": {"last_buy": {"ts_ms": 1_699_999_000_000}},
            },
        },
    }
    assert audit_consecutive_snapshot_invariants(anchor_t1, snap_t2_clean) == []
    assert audit_consecutive_snapshot_invariants(snap_t1, snap_t2_clean) == []

    # Confirmed external deposit of +$1,000 is accounted for cleanly
    snap_t2_deposit = {
        **snap_t2_clean,
        "portfolio_summary": {
            **snap_t2_clean["portfolio_summary"],
            "portfolio_risk_engine": {
                **snap_t2_clean["portfolio_summary"]["portfolio_risk_engine"],
                "unified_nav_usd": 18066.67,
                "global_free_cash_usd": 16000.0,
                "confirmed_cashflow_usd": 1000.0,
            },
        },
    }
    assert audit_consecutive_snapshot_invariants(anchor_t1, snap_t2_deposit) == []

    # Different scope or gap > max_gap_sec is skipped without false positive
    snap_other_scope = {**snap_t2_clean, "asset_scope": "equities"}
    assert audit_consecutive_snapshot_invariants(anchor_t1, snap_other_scope) == []
    snap_stale_gap = {**snap_t2_clean, "evaluated_at_ts": 1_700_010_000.0}
    assert audit_consecutive_snapshot_invariants(anchor_t1, snap_stale_gap) == []

    # Fault injection: HYPE peak_px regresses on unchanged (qty, avg_cost) AND phantom -$966 NAV dip
    snap_t2_bad = {
        "evaluated_at_ts": 1_700_000_360.0,
        "asset_scope": "crypto",
        "portfolio_summary": {
            "portfolio_risk_engine": {
                "unified_nav_usd": 16034.0,
                "invested_exposure_usd": 1034.0,
                "global_free_cash_usd": 15000.0,
                "locked_quote_usd": 0.0,
            },
            "tradable_positions": [
                {
                    "venue": "binance",
                    "symbol": "ADAUSDC",
                    "free_base": 0.0,
                    "locked_base_qty": 0.0,
                    "price": 0.15,
                    "active_avg_buy_px": 0.148,
                    "trailing_peak": 0.155,
                },
                {
                    "venue": "hyperliquid",
                    "symbol": "HYPEUSDC",
                    "free_base": 16.0,
                    "locked_base_qty": 0.0,
                    "price": 62.5,
                    "active_avg_buy_px": 62.0,
                    "trailing_peak": 62.55,
                },
            ],
            "recent_orders": {
                "HYPEUSDC": {"last_buy": {"ts_ms": 1_699_999_000_000}},
            },
        },
    }
    bad_viols = evaluate_live_prompt_invariants(
        snap_t2_bad,
        "",
        prev_temporal_anchor=anchor_t1,
    )
    bad_codes = {v.code for v in bad_viols}
    assert {"TEMPORAL_PEAK_PX_MONOTONICITY", "TEMPORAL_NAV_JUMP_CONSERVATION"}.issubset(bad_codes)


def test_nav_jump_conservation_explains_real_fill_notional() -> None:
    """A confirmed fill (e.g. the operator's manual exchange-app order) explains a NAV jump up to its
    notional, so real trading is not flagged as phantom; an identical jump with no new fill still is."""
    t1 = 1_700_000_000.0
    base_ps = {
        "portfolio_risk_engine": {
            "unified_nav_usd": 15000.0,
            "global_free_cash_usd": 14000.0,
            "locked_quote_usd": 0.0,
        },
        "tradable_positions": [
            {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "free_base": 16.0,
                "locked_base_qty": 0.0,
                "price": 62.5,
                "active_avg_buy_px": 62.0,
                "trailing_peak": 62.88,
            },
        ],
        "recent_orders": {
            "HYPEUSDC": {
                "last_buy": {"ts_ms": int((t1 - 3600) * 1000), "qty": 16.0, "price": 62.5, "actor": "BOT"},
            },
        },
    }
    snap_t1 = {"evaluated_at_ts": t1, "asset_scope": "crypto", "portfolio_summary": base_ps}
    anchor_t1 = extract_temporal_invariant_anchor(snap_t1)
    assert anchor_t1["latest_fill_notional_usd"] == 1000.0

    t2 = t1 + 360.0
    jumped_risk = {
        **base_ps["portfolio_risk_engine"],
        "unified_nav_usd": 16000.0,
        "global_free_cash_usd": 15000.0,
    }
    # Manual app SELL confirmed between cycles: +$1,000 cash lands and NAV jumps $1,000 while the
    # tracked view position is unchanged (the manual base leg reconciles outside the AI lot book).
    snap_manual = {
        "evaluated_at_ts": t2,
        "asset_scope": "crypto",
        "portfolio_summary": {
            **base_ps,
            "portfolio_risk_engine": jumped_risk,
            "last_cycle_execution_status": [
                {"status": "FILLED", "side": "SELL", "qty": 16.0, "price": 62.5,
                 "ts_ms": int((t2 - 60) * 1000), "actor": "MANUAL"},
            ],
        },
    }
    assert audit_consecutive_snapshot_invariants(anchor_t1, snap_manual) == []

    # Same $1,000 jump with no new fill -> genuinely unexplained phantom, still flagged.
    snap_phantom = {
        "evaluated_at_ts": t2,
        "asset_scope": "crypto",
        "portfolio_summary": {**base_ps, "portfolio_risk_engine": jumped_risk},
    }
    phantom_codes = {v.code for v in audit_consecutive_snapshot_invariants(anchor_t1, snap_phantom)}
    assert "TEMPORAL_NAV_JUMP_CONSERVATION" in phantom_codes


def test_wave5_risk_engine_lifo_max_buy_and_alloc_invariants() -> None:
    """Validate subcycle_lifo_pnl conservation, max_buy caps, SELL-only enforcement, alloc math, and Risk Engine bounds."""
    clean_prompt = (
        "1. Formulate decisions (BTCUSDC on 'binance'; HYPEUSD, 0bps SELL-only xStock SPCXxUSD on 'kraken'):\n"
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine: crypto_nav=$10,000.00, invested=$2,500.00, free_cash=$7,500.00 (75.0%), "
        "venues(binance=$7,000.00, kraken=$3,000.00), portfolio_btc_beta=0.25, avg_corr_24h=0.67, "
        "intraday_var_95=$120.00 (1.20%), nav_dd_day=-0.07%, subcycle_lifo_pnl=-$184.13\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$5,500.00, kraken USD=$2,000.00\n"
        "  * Live Tradable Spot Instruments [per-order max_buy <= $2000; simultaneous BUYs share venue free cash above]:\n"
        "    - [binance] BTCUSDC: free_BTC=0.025 ($1500.00 USD), px=60000.0, lifo_realized_pnl=-$70.58, limits(max_buy=$2000.0, max_sell=$1500.0)\n"
        "    - [kraken] HYPEUSD: free_HYPE=0.0 ($0.00 USD), px=62.5, limits(max_buy=$1990.0, max_sell=$0.0)\n"
        "    - [kraken] SPCXxUSD: free_SPCXx=7.722008 ($1000.00 USD), px=129.5, lifo_realized_pnl=-$113.55, limits(max_buy=$0.0, max_sell=$1000.0)\n"
        "  * Cross-Venue Kraken Tokenized Sibling Reference: SPCXxUSD=$129.5 (-3.96% vs alloc 134.844006) | SPCX=$128.95, xstock_vs_underlying=+0.43%\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
    )
    assert audit_rendered_prompt_text(clean_prompt) == []

    # Clean zero-invested portfolio
    zero_inv_clean = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine: crypto_nav=$5,000.00, invested=$0.00, free_cash=$5,000.00 (100.0%), "
        "venues(binance=$5,000.00), portfolio_btc_beta=0.0, avg_corr_24h=0.0, intraday_var_95=$0.00 (0.00%), nav_dd_day=0.00%\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
    )
    assert audit_rendered_prompt_text(zero_inv_clean) == []

    bad_prompt = (
        clean_prompt
        .replace("subcycle_lifo_pnl=-$184.13", "subcycle_lifo_pnl=-$120.00")
        .replace("nav_dd_day=-0.07%", "nav_dd_day=+0.45%")
        .replace("avg_corr_24h=0.67", "avg_corr_24h=1.25")
        .replace("BTCUSDC: free_BTC=0.025 ($1500.00 USD), px=60000.0, lifo_realized_pnl=-$70.58, limits(max_buy=$2000.0", "BTCUSDC: free_BTC=0.025 ($1500.00 USD), px=60000.0, lifo_realized_pnl=-$70.58, limits(max_buy=$2500.0")
        .replace("HYPEUSD: free_HYPE=0.0 ($0.00 USD), px=62.5, limits(max_buy=$1990.0", "HYPEUSD: free_HYPE=0.0 ($0.00 USD), px=62.5, limits(max_buy=$2000.0")
        .replace("kraken USD=$2,000.00", "kraken USD=$1,500.00")
        .replace("free_cash=$7,500.00 (75.0%), venues(binance=$7,000.00, kraken=$3,000.00)", "free_cash=$7,000.00 (73.7%), venues(binance=$7,000.00, kraken=$2,500.00)")
        .replace("crypto_nav=$10,000.00", "crypto_nav=$9,500.00")
        .replace("intraday_var_95=$120.00 (1.20%)", "intraday_var_95=$120.00 (1.26%)")
        .replace("SPCXxUSD: free_SPCXx=7.722008 ($1000.00 USD), px=129.5, lifo_realized_pnl=-$113.55, limits(max_buy=$0.0", "SPCXxUSD: free_SPCXx=7.722008 ($1000.00 USD), px=129.5, lifo_realized_pnl=-$113.55, limits(max_buy=$500.0")
        .replace("SPCXxUSD=$129.5 (-3.96% vs alloc 134.844006)", "SPCXxUSD=$129.5 (+2.50% vs alloc 134.844006)")
    )
    bad_subjs = {v.subject for v in audit_rendered_prompt_text(bad_prompt)}
    assert {
        "Section1.subcycle_lifo_pnl",
        "Section1.nav_dd_day",
        "Section1.avg_corr_24h",
        "binance:BTCUSDC:max_buy_vs_gateway",
        "kraken:HYPEUSD:max_buy_vs_cash",
        "kraken:SPCXxUSD:sell_only_max_buy",
        "xStocks.alloc:SPCXxUSD",
    }.issubset(bad_subjs)

    zero_inv_bad = zero_inv_clean.replace(
        "portfolio_btc_beta=0.0, avg_corr_24h=0.0, intraday_var_95=$0.00 (0.00%)",
        "portfolio_btc_beta=0.35, avg_corr_24h=0.0, intraday_var_95=$45.00 (0.90%)",
    )
    z_subjs = {v.subject for v in audit_rendered_prompt_text(zero_inv_bad)}
    assert {"Section1.zero_invested_var", "Section1.zero_invested_beta"}.issubset(z_subjs)

    # Snapshot-level equivalents
    bad_snap = {
        "portfolio_summary": {
            "portfolio_risk_engine": {
                "unified_nav_usd": 5000.0,
                "invested_exposure_usd": 0.0,
                "global_free_cash_usd": 5000.0,
                "daily_nav_drawdown_pct": 0.50,
                "avg_corr_vs_btc_24h": -1.5,
                "intraday_var_95_usd": 25.0,
                "portfolio_btc_beta": 0.25,
                "subcycle_lifo_realized_pnl_usd": -99.0,
            },
            "recent_orders": {
                "BTCUSDC": {"lifo_realized_pnl_usd": -10.0},
            },
            "tradable_positions": [
                {
                    "venue": "kraken",
                    "symbol": "SPCXxUSD",
                    "free_quote": 500.0,
                    "effective_max_buy_usd": 800.0,
                    "sell_only": True,
                }
            ],
            "kraken_xstocks": {
                "listed_pair": "SPCXxUSD",
                "live_price": 129.5,
                "alloc_price": 134.844006,
                "pnl_vs_alloc_pct": 3.0,
            },
        }
    }
    snap_subjs = {v.subject for v in audit_snapshot_invariants(bad_snap)}
    assert {
        "portfolio_risk.daily_nav_drawdown_pct",
        "portfolio_risk.avg_corr_vs_btc_24h",
        "portfolio_risk.zero_invested_var",
        "portfolio_risk.zero_invested_beta",
        "portfolio_risk.subcycle_lifo_pnl",
        "kraken:SPCXxUSD:max_buy_vs_cash",
        "kraken:SPCXxUSD:sell_only_max_buy",
        "SPCXxUSD:pnl_vs_alloc",
    }.issubset(snap_subjs)


def test_wave5_trigger_iter_geo_unassessed_and_etf_streak_invariants() -> None:
    """Validate Section 0 Iter/Trigger promotion parity, Geo Shield live_unassessed truthfulness, and ETF streak sign."""
    clean_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 0. CLOCK & SNAPSHOT: 2026-11-26 22:19:05 EET (Thu) | Iter #7 (+3.1m vs prev)\n"
        "- Trigger: focus_symbols(HYPEUSD, ARBUSDC)\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [binance] ARBUSDC: free_ARB=10.0 ($1.13 USD), px=0.113, limits(max_buy=$2000.0, max_sell=$0.0)\n"
        "    - [hyperliquid] HYPEUSDC: free_HYPE=10.0 ($625.50 USD), px=62.55, limits(max_buy=$2000.0, max_sell=$625.5)\n"
        "    - [binance] BTCUSDC: free_BTC=0.0 ($0.00 USD), px=60000.0, limits(max_buy=$2000.0, max_sell=$0.0)\n"
        "    - [binance] TAOUSDC: free_TAO=0.0 ($0.00 USD), px=184.0, limits(max_buy=$2000.0, max_sell=$0.0)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "- Geopolitical Threat Shield: risk_score=0.35, age=30.0m | live_unassessed=UNASSESSED_FRESH_HIGH_SEV (1 headline(s) arrived after shield eval: Strike reported) | summary=Calm prior window.\n"
        "- US Spot Crypto ETF Net Flows (Farside Daily): BTC_ETF(2026-11-25): -$453.00M [IBIT -$329.70M] (5d=-$2.51B, streak=-7d) | ETH_ETF(2026-11-25): +$68.50M (5d=+$120.00M, streak=+3d) (age=31.0m)\n"
        "- Live Breaking News Feed:\n"
        "  * Breaking high-severity headline (age=5.0m)\n"
        "  * Older headline (age=90.0m)\n"
        "### 3. TRADABLE MARKETS (UNIFIED PRICE, BOOK & FLOW — ALL COINS):\n"
        "  * ARBUSDC: Price=$0.1130\n"
        "    - Trend: 24h=+1.00%\n"
        "  * HYPEUSDC (sibling venue: HYPEUSD=$62.53 [-0.03%]): Price=$62.55\n"
        "    - Trend: 24h=+1.00%\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 24h=+1.00%\n"
        "  * TAOUSDC: Price=$184.00\n"
        "    - Trend: 24h=+1.00%\n"
    )
    assert audit_rendered_prompt_text(clean_prompt) == []

    bad_prompt = (
        clean_prompt
        .replace("Iter #7 (+3.1m vs prev)", "Iter #0 (-2.5m vs prev)")
        .replace("focus_symbols(HYPEUSD, ARBUSDC)", "focus_symbols(BTCUSDC, TAOUSDC)")
        .replace("  * TAOUSDC: Price=$184.00\n    - Trend: 24h=+1.00%\n", "")
        .replace("(age=5.0m)", "(age=75.0m)")
        .replace("streak=-7d", "streak=+7d")
    )
    bad_subjs = {v.subject for v in audit_rendered_prompt_text(bad_prompt)}
    assert {
        "Section0.Iter",
        "Section0.PrevElapsed",
        "Section0.TriggerPromo:BTCUSDC",
        "Section0.TriggerPromo:TAOUSDC",
        "Section2.GeoShield.live_unassessed",
        "Section2.ETF:BTC_ETF:streak_sign",
    }.issubset(bad_subjs)

    # Snapshot-level geo shield & ETF streak checks
    bad_snap = {
        "macro_context": {
            "geopolitical_threat": {
                "ts": 1_700_005_000.0,
                "live_unassessed_high_sev_note": "UNASSESSED_FRESH_HIGH_SEV (1 headline)",
            },
            "etf_flows": {
                "assets": {
                    "BTC": {"latest_net_flow_musd": -250.0, "streak_days": 4},
                }
            },
        },
        "breaking_news": [
            {"title": "Stale headline", "first_seen_ts": 1_700_001_000.0},
        ],
    }
    snap_codes = {v.code for v in audit_snapshot_invariants(bad_snap)}
    assert {"GEO_SHIELD_UNASSESSED_TRUTHFULNESS", "ETF_FLOW_STREAK_SIGN"}.issubset(snap_codes)


def test_wave5_long_horizon_bridge_and_realized_liq_invariants() -> None:
    """Validate Section 3 7d/24h range nesting inside Section 2 52w Range and realized_liq_15m coherence."""
    clean_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "  * Multi-Month & Annual Structure (Long Horizon):\n"
        "    | Symbol | 30d | 90d | 180d | 52w Range (Pos) | 3y Range (Pos) | vs50d | vs200d | Swings |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | BTCUSDC | -30.0% | -25.0% | -22.0% | [$55.1K..$98.0K] (12.8%) | [$36.7K..$126.3K] (26.7%) | -18.0% | -15.0% | 25-10:126.3K->26-11:55.1K->now:60.6K |\n"
        "### 3. TRADABLE MARKETS (UNIFIED PRICE, BOOK & FLOW — ALL COINS):\n"
        "  * BTCUSDC: Price=$60,600.00\n"
        "    - Trend: 24h_range=[59000.0, 61500.0] pos_24h=64.0% (dd_high=-1.46%, bounce_low=+2.71%, span=4.24%) | "
        "7d_range=[55300.0, 64200.0] pos_7d=59.6% (dd_high=-5.61%, bounce_low=+9.58%, span=16.09%)\n"
        "    - Book: ob_mid=60600.0, realized_liq_15m(long=$0, short=$22.1K, n=1, src=bybit+binance+okx)\n"
        "  * ADAUSDC: Price=$0.1500\n"
        "    - Book: ob_mid=0.1500, realized_liq_15m(long=$131, short=$0, n=1, src=bybit+binance+okx)\n"
    )
    assert audit_rendered_prompt_text(clean_prompt) == []

    bad_prompt = (
        clean_prompt
        .replace("24h_range=[59000.0, 61500.0] pos_24h=64.0% (dd_high=-1.46%, bounce_low=+2.71%, span=4.24%)", "24h_range=[50000.0, 61500.0] pos_24h=92.2% (dd_high=-1.46%, bounce_low=+21.20%, span=23.00%)")
        .replace("7d_range=[55300.0, 64200.0] pos_7d=59.6% (dd_high=-5.61%, bounce_low=+9.58%, span=16.09%)", "7d_range=[50000.0, 105000.0] pos_7d=19.3% (dd_high=-42.29%, bounce_low=+21.20%, span=110.00%)")
        .replace("realized_liq_15m(long=$0, short=$22.1K, n=1", "realized_liq_15m(long=$0, short=$0, n=3")
        .replace("realized_liq_15m(long=$131, short=$0, n=1", "realized_liq_15m(long=$131, short=$0, n=0")
    )
    bad_subjs = {v.subject for v in audit_rendered_prompt_text(bad_prompt)}
    assert {
        "BTCUSDC:7d_in_52w",
        "BTCUSDC:24h_in_52w",
        "BTCUSDC:realized_liq_15m",
        "ADAUSDC:realized_liq_15m",
    }.issubset(bad_subjs)

    bad_snap = {
        "microstructure": {
            "BTCUSDC": {"realized_liq_15m_long_usd": 0.0, "realized_liq_15m_short_usd": 0.0, "realized_liq_15m_events": 2},
            "ADAUSDC": {"realized_liq_15m_long_usd": 500.0, "realized_liq_15m_short_usd": 0.0, "realized_liq_15m_events": 0},
            "TAOUSDC": {"realized_liq_15m_long_usd": -10.0, "realized_liq_15m_short_usd": 0.0, "realized_liq_15m_events": 1},
        }
    }
    snap_subjs = {v.subject for v in audit_snapshot_invariants(bad_snap) if v.code == "REALIZED_LIQ_COHERENCE"}
    assert {"BTCUSDC:realized_liq_15m", "ADAUSDC:realized_liq_15m", "TAOUSDC:realized_liq_15m"}.issubset(snap_subjs)


def test_audit_cli_check_cross_cache_and_reconciler_temporal_anchor(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Validate --check-cross-cache CLI integration (scoped venues + failure surfacing) and reconciler temporal anchor."""
    from verify_tools import audit_prompt_invariants as audit_cli
    from verify_tools.account_cache_coherence import CoherenceViolation
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler, SupervisorAuditReport

    captured_venues: list[tuple[str, ...]] = []

    def _fake_clean(_cache_dir: str, *, venues=()):
        captured_venues.append(tuple(venues))
        return []

    monkeypatch.setattr(audit_cli, "audit_account_cache_coherence", _fake_clean)
    assert audit_cli.main(["--check-cross-cache", "--scope", "crypto"]) == 0
    assert "t212" not in captured_venues[-1]
    assert "binance" in captured_venues[-1]

    assert audit_cli.main(["--check-cross-cache", "--scope", "equities"]) == 0
    assert captured_venues[-1] == ("t212",)

    def _fake_dirty(_cache_dir: str, *, venues=()):
        return [CoherenceViolation("binance", "open_order_missing_lock", "locked_base=0 for open SELL")]

    monkeypatch.setattr(audit_cli, "audit_account_cache_coherence", _fake_dirty)
    rc = audit_cli.main(["--check-cross-cache", "--scope", "crypto"])
    err_out = capsys.readouterr().err
    assert rc == 1
    assert "CROSS_CACHE_COHERENCE" in err_out
    assert "binance:open_order_missing_lock" in err_out

    # Verify SupervisorAuditReport holds temporal_invariant_anchor and reconciler passes prev_temporal_anchor through
    rep = SupervisorAuditReport(ts=1.0, mode="shadow", summary="ok", temporal_invariant_anchor={"nav_usd": 100.0})
    assert rep.temporal_invariant_anchor == {"nav_usd": 100.0}

    rec = AutonomousAIReconciler.__new__(AutonomousAIReconciler)
    rec.workspace_dir = "."
    rec.notify_enabled = False
    rec._prompt_invariant_alert_ts = {}
    prev_anchor = {
        "ts": 1_700_000_000.0,
        "scope": "crypto",
        "nav_usd": 10000.0,
        "latest_fill_ts": 0.0,
        "positions": {"binance:ADAUSDC": {"qty": 1000.0, "px": 0.15, "avg_cost": 0.14, "peak_px": 0.16}},
    }
    cur_snap = {
        "evaluated_at_ts": 1_700_000_300.0,
        "asset_scope": "crypto",
        "portfolio_summary": {
            "portfolio_risk_engine": {"unified_nav_usd": 10000.0, "invested_exposure_usd": 150.0, "global_free_cash_usd": 9850.0},
            "tradable_positions": [
                {"venue": "binance", "symbol": "ADAUSDC", "free_base": 1000.0, "price": 0.15, "active_avg_buy_px": 0.14, "trailing_peak": 0.152}
            ],
        },
    }
    viol_lines = rec._validate_runtime_prompt_invariants(
        cur_snap,  # type: ignore[arg-type]
        "",
        None,
        topic_key="auto_cryptotrade_executor",
        min_usd=10.0,
        prev_temporal_anchor=prev_anchor,
    )
    assert any("TEMPORAL_PEAK_PX_MONOTONICITY" in ln for ln in viol_lines)


def test_cycle22_pre_submit_rejection_fix_and_wave5_invariants() -> None:
    """Verify pre-submit rejections never become CANCELED_OR_EXPIRED + Wave-5 chronology/tranches/edge/swings/bounds/open-order invariants."""
    from providers.intent_state import extract_intent_notional
    from providers.intent_telemetry import summarize_recent_ai_intents

    now_s = 1_795_727_400.0
    rej_intent = {
        "intent_id": "intent_1795725010_sell_hypeusdc",
        "timestamp": now_s - 2400.0,
        "decision": "SELL",
        "symbol": "HYPEUSDC",
        "venue": "hyperliquid",
        "suggested_notional_usd": 1225.0,
        "order_type": "LIMIT",
        "limit_price": 63.28,
        "status": "REJECTED_AI_CIRCUIT_BREAKER",
        "execution_payload": None,
        "circuit_breaker_reason": "ai_ping_pong_whipsaw_cap(HYPEUSDC@hyperliquid:2/2 flips in 6h)",
    }
    summaries = summarize_recent_ai_intents(
        [rej_intent],
        "crypto",
        now_s,
        extract_intent_notional,
        open_orders=[],
        verified_open_venues={"hyperliquid"},
    )
    assert len(summaries) == 1
    assert summaries[0]["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "venue_status" not in summaries[0]

    # Snapshot invariant catches pre-submit rejection stamped with venue_status
    bad_snap = {
        "portfolio_summary": {
            "recent_ai_intents": [
                {"symbol": "HYPEUSDC", "status": "REJECTED_AI_CIRCUIT_BREAKER", "venue_status": "CANCELED_OR_EXPIRED"}
            ]
        }
    }
    assert any(v.subject == "recent_ai_intents:HYPEUSDC:pre_submit_venue_status" for v in audit_snapshot_invariants(bad_snap))

    clean_c22 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Active Open Orders & Linked Trade Plans (Locking Liquidity) — open_limit_orders:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | hyperliquid | HYPEUSDC | SELL | 63.49 | 19.32 | 0 | 617468930935 | AI | 27.6m | +0.13% | 99% | - | - |\n"
        "  * HYPEUSDC Last Action=BUY (by=AI): Last BUY=19.33 @ 62.06 (age=1.8h, by=AI) | "
        "Last SELL=16.8 @ 60.38 (age=3.3h, by=AI) | Recent SELL Tranches=[12.34@57.785, 16.8@60.38]\n"
        "  * Recent Autonomous Intents:\n"
        "    - [hyperliquid] HYPEUSDC SELL LIMIT REJECTED_AI_CIRCUIT_BREAKER (limit_px=63.28, notional=$1,225.00, age=0.68h, reason=ai_ping_pong_whipsaw_cap(HYPEUSDC@hyperliquid:2/2 flips in 6h))\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "- Macro Sentiment Advisor: conf=0.79, age=3.0m | summary=Calm.\n"
        "- Geopolitical Threat Shield: risk_score=0.68, age=5.0m | summary=Elevated.\n"
        "  * Multi-Month & Annual Structure:\n"
        "    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) | 3y Range (Pos) | vs MA50 | vs MA200 | Swings (3y, YY-MM:px) |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | HYPEUSDC | +149.1% | -21.9% | -21.7% | [$20.46..$98.00] (55.4%) | [$9.306..$98.00] (61.0%) | -16.7% | -9.9% | 25-04:9.31->26-09:98.00->now:63.41 |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * HYPEUSDC: Price=$63.41\n"
        "    - Trend: 24h=+2.00%\n"
        "    - Flow: arb_vs_HYPEUSD=+7.2bps, net_buy_edge=+10.8bps[maker](best_buy=hyperliquid:HYPEUSDC)\n"
        "  * HYPEUSD (sibling of HYPEUSDC):\n"
        "    - Flow: arb_vs_HYPEUSDC=-7.2bps, net_buy_edge=-10.8bps[maker](best_buy=hyperliquid:HYPEUSDC)\n"
    )
    assert audit_rendered_prompt_text(clean_c22) == []

    bad_c22 = (
        clean_c22
        .replace("| 19.32 | 0 |", "| 19.32 | 25.0 |")
        .replace("| +0.13% | 99% |", "| +0.13% | 125% |")
        .replace("HYPEUSDC Last Action=BUY", "HYPEUSDC Last Action=SELL")
        .replace("Recent SELL Tranches=[12.34@57.785, 16.8@60.38]", "Recent SELL Tranches=[12.34@57.785, 9.9@55.0]")
        .replace("SELL LIMIT REJECTED_AI_CIRCUIT_BREAKER", "SELL LIMIT CANCELED_OR_EXPIRED")
        .replace("conf=0.79", "conf=1.45")
        .replace("risk_score=0.68", "risk_score=1.25")
        .replace("25-04:9.31->26-09:98.00->now:63.41", "25-04:9.31->26-09:150.00->now:63.41")
        .replace("net_buy_edge=+10.8bps[maker](best_buy=hyperliquid:HYPEUSDC)", "net_buy_edge=+10.8bps[maker](best_buy=kraken:HYPEUSD)")
    )
    bad_subjs = {v.subject for v in audit_rendered_prompt_text(bad_c22)}
    assert {
        "hyperliquid:HYPEUSDC:filled_vs_qty",
        "hyperliquid:HYPEUSDC:fill1h_bounds",
        "RecentFillsChronology:HYPEUSDC",
        "RecentFillsTrancheTail:HYPEUSDC:SELL",
        "Section1.PreSubmitRejectionMisstatus",
        "Section2.Advisor.conf",
        "Section2.GeoShield.risk_score",
        "HYPEUSDC:lh_swings_bounds",
        "HYPEUSDC:net_buy_edge_best_buy",
    }.issubset(bad_subjs)


def test_cycle23_vs_btc_7d_after_block_tape_now_and_lh_return_bounds() -> None:
    """Validate vs_btc(7d=...) when 7d appears after vs_btc(...), tape_15m now vs Price parity, and Long_Horizon >-100% returns."""
    clean_c23 = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
        "  * Multi-Month & Annual Structure:\n"
        "    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) | 3y Range (Pos) | vs MA50 | vs MA200 | Swings (3y, YY-MM:px) |\n"
        "    |---|---|---|---|---|---|---|---|---|\n"
        "    | TAOUSDC | -15.4% | -27.6% | -21.7% | [$142.80..$377.60] (18.1%) | [$139.10..$999.90] (5.4%) | -20.6% | -21.1% | 24-12:402.0->25-04:167.6->now:185.2 |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * BTCUSDC: Price=$60,000.00\n"
        "    - Trend: 15m=+0.10% 1h=+0.20% 6h=+1.00% 24h=+1.00% | 7d=-2.00%\n"
        "  * TAOUSDC: Price=$185.20\n"
        "    - Trend: 15m=+0.30% 1h=+0.40% 6h=+3.00% 24h=+1.50% | "
        "tape_15m=[-15m:184.65, -1m:185.20, now:185.20] 15m_range=[184.65, 185.25] pos_15m=91.7% | "
        "vs_btc(15m=+0.20%, 1h=+0.20%, 6h=+2.00%, 24h=+0.50%, 7d=-1.50%) | 7d=-3.50%\n"
    )
    assert audit_rendered_prompt_text(clean_c23) == []

    bad_c23 = (
        clean_c23
        .replace("7d=-1.50%)", "7d=+4.00%)")
        .replace("now:185.20] 15m_range=[184.65, 185.25]", "now:180.00] 15m_range=[179.50, 185.25]")
        .replace("| -27.6% |", "| -105.0% |")
    )
    bad_subjs = {v.subject for v in audit_rendered_prompt_text(bad_c23)}
    assert {
        "TAOUSDC:7d",
        "TAOUSDC:tape_now_vs_price",
        "TAOUSDC:lh_impossible_return",
    }.issubset(bad_subjs)


def test_cycle25_limit_dust_snap_preserves_tick_fill_and_tight_slippage_bps_invariant() -> None:
    """Verify real tick fills (62.651 vs 62.6505) are preserved while IEEE-754 dust snaps cleanly, and fill==limit with non-zero slippage_bps is caught."""
    from providers.intent_state import extract_intent_notional
    from providers.intent_telemetry import (
        build_last_cycle_execution_status,
        summarize_active_ai_trade_plans,
        summarize_recent_ai_intents,
    )

    now_s = 1_795_731_900.0
    intents = [
        {
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "decision": "SELL",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "limit_price": 62.6505,
            "requested_price": 62.6505,
            "target_px": 61.8,
            "invalidation_px": 63.35,
            "suggested_notional_usd": 1210.56,
            "timestamp": now_s - 1200.0,
            "execution_payload": {
                "orderId": "617497252477",
                "status": "FILLED",
                "price": 62.651,
                "executedQty": "19.32",
                "cost": 1210.41732,
                "filled_at": now_s - 1100.0,
            },
        },
        {
            "venue": "kraken",
            "symbol": "SPCXxUSD",
            "decision": "SELL",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "limit_price": 130.07,
            "suggested_notional_usd": 646.31,
            "timestamp": now_s - 3600.0,
            "execution_payload": {
                "order_id": "DUST-1",
                "status": "FILLED",
                "price": 130.0700008,
                "executedQty": "4.968943",
            },
        },
    ]
    rec_sum = {r["symbol"]: r for r in summarize_recent_ai_intents(intents, "crypto", now_s, extract_intent_notional)}
    assert rec_sum["HYPEUSDC"]["fill_px"] == 62.651
    assert rec_sum["HYPEUSDC"]["slippage_bps"] == -0.08
    assert rec_sum["SPCXxUSD"]["fill_px"] == 130.07
    assert rec_sum["SPCXxUSD"]["slippage_bps"] == 0.0

    lces = build_last_cycle_execution_status(intents, "crypto", now_s, extract_intent_notional)
    assert isinstance(lces, dict) and lces["fill_px"] == 62.651 and lces["limit_px"] == 62.6505
    plans = summarize_active_ai_trade_plans(
        intents, "crypto", now_s, extract_intent_notional, prices_and_trends={"HYPEUSDC": {"price": 62.47}}
    )
    # Filled spot-only SELL exits into cash are not tracked as active short trade plans.
    assert plans == []
    buy_snap_intent = {
        **intents[0],
        "intent_id": "hype_buy_snap",
        "decision": "BUY",
        "target_px": 64.5,
        "invalidation_px": 61.2,
    }
    plans_buy = summarize_active_ai_trade_plans(
        [buy_snap_intent], "crypto", now_s, extract_intent_notional, prices_and_trends={"HYPEUSDC": {"price": 62.47}}
    )
    assert plans_buy[0]["entry_px"] == 62.651

    clean_p = (
        "LIVE TELEMETRY SNAPSHOT:\n### 1. PORTFOLIO:\n"
        "  * Last Cycle Execution Status — last_cycle_execution_status: "
        "[hyperliquid] HYPEUSDC SELL LIMIT FILLED (fill_px=62.651, limit_px=62.6505, ref_px=62.6505, qty=19.32, notional=$1,210.42, slippage_bps=-0.08, id=617497252477, age=19.5m)\n"
        "### 2. MACRO:\n"
    )
    assert audit_rendered_prompt_text(clean_p) == []

    bad_p = clean_p.replace("fill_px=62.651,", "fill_px=62.6505,")
    assert any(v.subject == "Exec.SELL.slippage_bps" for v in audit_rendered_prompt_text(bad_p))


def test_pass12_va_pos_clamp_alignment_invariant_and_crosscheck() -> None:
    """Pass #12: PROMPT_VA_POS_AND_LIQ_MATH must match [-100%, 200%] va_pos clamping across producer, renderer, and auditor."""
    from intelligence.sentiment.evaluators.price_series_evaluator import build_vp_position_dict

    # 1. Pure invariants: extreme breakouts above VAH (raw 211.9% -> 200.0%) and below VAL (raw -250.0% -> -100.0%) pass cleanly
    clamped_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * SPCXxUSD: Price=$130.98\n"
        "    - Trend: 24h=+1.50% | vol_profile(POC=129.35[-1.24%], VAL=128.84[-1.63%], VAH=129.85[-0.86%], va_pos=200.0%, above_vah=12m, vp_source=REAL_VOL)\n"
        "  * ANTxUSD: Price=$95.00\n"
        "    - Trend: 24h=-4.00% | vol_profile(POC=101.00[+6.32%], VAL=100.00[+5.26%], VAH=102.00[+7.37%], va_pos=-100.0%, below_val=20m, vp_source=REAL_VOL)\n"
    )
    assert [v for v in audit_rendered_prompt_text(clamped_prompt) if v.code == "PROMPT_VA_POS_AND_LIQ_MATH"] == []

    # 2. Negative invariants: wrong clamped values and unclamped out-of-bounds values are still caught
    for bad_va_str, expected_subj in (
        ("va_pos=150.0%", "SPCXxUSD:va_pos"),
        ("va_pos=211.9%", "SPCXxUSD:va_pos"),
        ("va_pos=-50.0%", "ANTxUSD:va_pos"),
    ):
        if "SPCX" in expected_subj:
            mutated = clamped_prompt.replace("va_pos=200.0%", bad_va_str)
        else:
            mutated = clamped_prompt.replace("va_pos=-100.0%", bad_va_str)
        va_viols = [v for v in audit_rendered_prompt_text(mutated) if v.code == "PROMPT_VA_POS_AND_LIQ_MATH"]
        assert any(v.subject == expected_subj for v in va_viols), f"Expected {expected_subj} violation for {bad_va_str}"

    # 3. Dependent cross-check: build_vp_position_dict -> prompt format -> audit_rendered_prompt_text agrees across all regimes
    for sym, px, poc, val, vah in (
        ("BTCUSDC", 60000.0, 59500.0, 59000.0, 61000.0),
        ("SPCXxUSD", 130.98, 129.35, 128.84, 129.85),
        ("ETHUSDC", 1600.0, 1750.0, 1700.0, 1760.0),
    ):
        vp = build_vp_position_dict(px, poc, val, vah)
        rendered_line = (
            "LIVE TELEMETRY SNAPSHOT:\n### 3. TRADABLE MARKETS:\n"
            f"  * {sym}: Price=${px:.2f}\n"
            f"    - Trend: 24h=+0.50% | vol_profile("
            f"POC={poc:.2f}[{vp['poc_dist_pct']:+.2f}%], "
            f"VAL={val:.2f}[{vp['val_dist_pct']:+.2f}%], "
            f"VAH={vah:.2f}[{vp['vah_dist_pct']:+.2f}%], "
            f"va_pos={vp['va_pos_pct']:.1f}%, vp_source=REAL_VOL)\n"
        )
        assert [v for v in audit_rendered_prompt_text(rendered_line) if v.code == "PROMPT_VA_POS_AND_LIQ_MATH"] == []


def test_pass14_timed_quote_and_aligned_pair_future_timestamp_invariants() -> None:
    """Pass #14 invariants & cross-checks: far-future corrupt quote timestamps are never treated as fresh
    in TimedQuote.is_fresh or trusted as primaries in resolve_aligned_quote_pair / compute_cross_venue_arb_metrics."""
    now_s = 1_750_000_000.0

    # 1. Pure invariants on TimedQuote.is_fresh
    fresh_q = TimedQuote.from_raw(61.5, now_s - 2.0, source="ob_mid")
    jitter_q = TimedQuote.from_raw(61.5, now_s + 5.0, source="ob_mid")
    future_q = TimedQuote.from_raw(61.5, now_s + 3600.0, source="ob_mid")
    stale_q = TimedQuote.from_raw(61.5, now_s - 30.0, source="ob_mid")
    untimed_q = TimedQuote.from_raw(61.5, None, source="spot")
    assert fresh_q is not None and fresh_q.is_fresh(now_s, 10.0) is True
    assert jitter_q is not None and jitter_q.is_fresh(now_s, 10.0) is True
    assert future_q is not None and future_q.is_fresh(now_s, 10.0) is False
    assert stale_q is not None and stale_q.is_fresh(now_s, 10.0) is False
    assert untimed_q is not None and untimed_q.is_fresh(now_s, 10.0) is True

    # 2. Pure invariant: resolve_aligned_quote_pair rejects BOTH far-future primaries (even when mutually close in ts)
    #    and switches to consistent spot fallbacks.
    fut_ob_a = TimedQuote.from_raw(61.60, now_s + 3600.0, source="ob_mid")
    fut_ob_b = TimedQuote.from_raw(61.65, now_s + 3600.2, source="ob_mid")
    spot_a = TimedQuote.from_raw(61.62, source="spot")
    spot_b = TimedQuote.from_raw(61.64, source="spot")
    pair = resolve_aligned_quote_pair(fut_ob_a, fut_ob_b, spot_a, spot_b, now_ts=now_s)
    assert pair == (spot_a, spot_b)

    # 3. Dependent cross-check: compute_cross_venue_arb_metrics uses spot fallback when both OB timestamps are far-future
    micro = {
        "HYPEUSDC": {"venue": "hyperliquid", "ob_mid_price": 61.60, "_ob_raw_ts": now_s + 3600.0, "spread_bps": 0.2},
        "HYPEUSD": {"venue": "kraken", "ob_mid_price": 61.65, "_ob_raw_ts": now_s + 3600.2, "spread_bps": 1.6},
    }
    pt = {"HYPEUSDC": {"price": 61.62}, "HYPEUSD": {"price": 61.64}}
    compute_cross_venue_arb_metrics("HYPEUSDC", micro["HYPEUSDC"], pt["HYPEUSDC"], micro, pt, now_ts=now_s)
    compute_cross_venue_arb_metrics("HYPEUSD", micro["HYPEUSD"], pt["HYPEUSD"], micro, pt, now_ts=now_s)
    expected_bps = quote_spread_bps(spot_a, spot_b)
    assert micro["HYPEUSDC"]["cross_venue_arb_bps"] == pytest.approx(expected_bps, abs=0.1)
    assert micro["HYPEUSD"]["cross_venue_arb_bps"] == pytest.approx(-expected_bps, abs=0.1)


def test_pass15_small_btc_lifo_lot_plain_decimal_and_section3b_future_ob_invariants() -> None:
    """Pass #15 invariants & cross-checks:
    1) Sub-1e-4 BTC LIFO lots (e.g. 0.00006 BTC = $3.70) render in plain decimal without scientific notation
       across _format_tradable_position_line, _format_recent_order_line, and format_recent_fill_subcycle_parts,
       eliminating live PROD PROMPT_NUMERIC_HYGIENE ('6e-05') and PROMPT_POSITION_ANCHORS_AND_CYCLE_MATH failures.
    2) Section 3B / microstructure evaluators fall back from truthy '0' _ob_raw_ts to _ob_ts, freeze far-future L2
       orderbooks, prune far-future cycle_delta poison, normalize epoch-ms timestamps, and handle epoch-ms now_ts."""
    from intelligence.sentiment.evaluators.microstructure_evaluator import (
        evaluate_microstructure_cycle_deltas,
        reconcile_sibling_flow_and_liq_regimes,
        reconcile_spot_and_orderbook_microstructure,
        select_reconciled_spot_or_ob_price,
        should_rescale_usd_sibling_walls,
    )
    from intelligence.sentiment.evaluators.portfolio_evaluator import format_recent_fill_subcycle_parts
    from intelligence.sentiment.evaluators.price_series_evaluator import compute_volume_rvol_metrics
    from intelligence.sentiment.evaluators.prompt_view_evaluator import evaluate_microstructure_prompt_view
    from orchestratorOS.supervisor.prompt_sections import (
        _fmt_plain_float,
        _format_recent_order_line,
        _format_tradable_position_line,
        _resolve_sensor_age_min,
    )

    # 1. Pure invariants on _fmt_plain_float & portfolio sub-1e-4 formatting
    assert _fmt_plain_float(0.00006, compact=True) == "0.00006"
    assert _fmt_plain_float(1_500_000.0, compact=True) == "1500000"
    assert _fmt_plain_float(0.025017, compact=True) == "0.025017"
    assert _fmt_plain_float(10.0, compact=True) == "10"

    now_s = 1_795_750_000.0
    now_ms = int(now_s * 1000)

    # Exact live PROD binance:BTCUSDC position that triggered '[6e-05' & sum=5.02507 > 0.025077
    btc_pos = {
        "venue": "binance",
        "symbol": "BTCUSDC",
        "base": "BTC",
        "quote": "USDC",
        "free_base": 0.025077,
        "value_usd": 1546.42,
        "free_quote": 2000.0,
        "price": 61666.985,
        "active_avg_buy_px": 61334.478221,
        "pnl_vs_avg_pct": 0.54,
        "open_lots": [
            {"qty": 0.00006, "entry_px": 61334.478221, "ts_ms": now_ms - 3600_000},
            {"qty": 0.025017, "entry_px": 61334.478221, "ts_ms": now_ms - 1800_000},
        ],
    }
    pos_line = _format_tradable_position_line(btc_pos, max_usd=2000.0, min_usd=10.0)
    assert "e-05" not in pos_line.lower()
    assert "0.00006@61334.478221" in pos_line
    assert "0.025017@61334.478221" in pos_line

    # Dependent cross-check: rendered prompt passes audit_rendered_prompt_text with ZERO violations!
    prompt_txt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        f"{pos_line}\n"
        "### 2. MACRO:\n"
    )
    viols = audit_rendered_prompt_text(prompt_txt)
    assert viols == [], [f"{v.code}:{v.subject}:{v.detail}" for v in viols]

    # Same plain-decimal invariant in format_recent_fill_subcycle_parts & _format_recent_order_line
    ro_sample = {
        "last_action_side": "BUY",
        "last_buy": {"qty": 0.00006, "price": 61334.478221, "ts_ms": now_ms - 600_000, "actor": "BOT"},
        "open_lots": btc_pos["open_lots"],
        "recent_buys": [
            {"qty": 0.00006, "price": 61334.478221},
            {"qty": 0.025017, "price": 61334.478221},
        ],
    }
    sub_parts = format_recent_fill_subcycle_parts(ro_sample, include_open_lots=True)
    assert all("e-05" not in p.lower() for p in sub_parts)
    assert any("0.00006@61334.478221" in p for p in sub_parts)
    ro_line = _format_recent_order_line("BTCUSDC", ro_sample, now_ms)
    assert "e-05" not in ro_line.lower() and "0.00006 @ 61334.478221" in ro_line

    # 2. _resolve_sensor_age_min: "0" ts falls back to valid timestamp; far-future ts returns None
    assert _resolve_sensor_age_min({"ts": "0", "timestamp": now_s - 120.0}, now_ts=now_s) == pytest.approx(2.0)
    assert _resolve_sensor_age_min({"ts": now_s + 3600.0, "age_min": 0.0}, now_ts=now_s) is None

    # 3. MicrostructurePromptViewEvaluator: "0" _ob_raw_ts falls back to _ob_ts; far-future _ob_raw_ts freezes L2 book
    rows_view = evaluate_microstructure_prompt_view(
        {
            "BTCUSDC": {
                "ob_mid_price": 61600.0,
                "bid_depth_usd": 100000.0,
                "ask_depth_usd": 100000.0,
                "spot_cvd_15m_usd": 15000.0,
                "spot_cvd_source": "real_spot",
                "_ob_raw_ts": "0",
                "_ob_ts": now_s - 5.0,
            },
            "ETHUSDC": {
                "ob_mid_price": 2000.0,
                "bid_depth_usd": 80000.0,
                "ask_depth_usd": 80000.0,
                "spot_cvd_15m_usd": 12000.0,
                "spot_cvd_source": "real_spot",
                "_ob_raw_ts": now_s + 3600.0,
            },
        },
        {"BTCUSDC": {"price": 61600.0}, "ETHUSDC": {"price": 2000.0}},
        now_ts=now_s,
    )
    by_sym = {r["sym"]: r for r in rows_view}
    assert by_sym["BTCUSDC"]["ob_is_frozen"] is False and by_sym["BTCUSDC"]["ob_age_s"] == pytest.approx(5.0)
    assert by_sym["ETHUSDC"]["ob_is_frozen"] is True and by_sym["ETHUSDC"]["show_spot_cvd"] is False

    # 4. Cross-venue arb falls back from "0" _ob_raw_ts to valid _ob_ts
    m_arb = {
        "HYPEUSDC": {"venue": "hyperliquid", "ob_mid_price": 61.635, "_ob_raw_ts": "0", "_ob_ts": now_s - 1.0, "spread_bps": 0.2},
        "HYPEUSD": {"venue": "kraken", "ob_mid_price": 61.640, "_ob_raw_ts": now_s - 1.5, "spread_bps": 1.6},
    }
    pt_arb = {"HYPEUSDC": {"price": 61.635}, "HYPEUSD": {"price": 61.640}}
    compute_cross_venue_arb_metrics("HYPEUSDC", m_arb["HYPEUSDC"], pt_arb["HYPEUSDC"], m_arb, pt_arb, now_ts=now_s)
    assert m_arb["HYPEUSDC"]["cross_venue_arb_bps"] == pytest.approx(-0.8, abs=0.1)

    # 5. Cycle delta history prunes far-future poison so recording unfreezes immediately
    hist_poison = {"BTCUSDC": [{"ts": now_s - 400.0, "ob_imbalance": 0.45}, {"ts": now_s + 86400.0, "ob_imbalance": 0.99}]}
    m_cd = {"BTCUSDC": {"ob_imbalance": 0.55}}
    _, hist_out, dirty = evaluate_microstructure_cycle_deltas(m_cd, hist_poison, now_ts=now_s)
    assert dirty is True
    assert all(rec["ts"] <= now_s + 60.0 for rec in hist_out["BTCUSDC"])
    assert hist_out["BTCUSDC"][-1]["ts"] == pytest.approx(now_s, abs=0.05)
    assert m_cd["BTCUSDC"]["cycle_delta"]["ob_imbalance_delta"] == pytest.approx(0.10, abs=1e-4)

    # 6. Far-future ob_ts rejected in select_reconciled_spot_or_ob_price, wall rescaling, & sibling ms/sec normalization
    assert select_reconciled_spot_or_ob_price(0.0, 61.5, now_s + 3600.0, now_s) is None
    assert should_rescale_usd_sibling_walls("HYPEUSD", 63.0, 61.0, 61.0, ob_ts=now_s + 3600.0, now_ts=now_s) is False
    m_wall = {"ob_mid_price": 61.0, "best_bid": 60.9, "best_ask": 61.1, "bid_wall_px": 60.0, "ask_wall_px": 62.0}
    _, _, action_fut = reconcile_spot_and_orderbook_microstructure(
        "HYPEUSD", 63.0, m_wall, is_usd_sym=True, is_eq_sym=False, is_exact_ob_sym=False, ob_ts_sec=now_s + 3600.0, now_ts=now_s
    )
    assert action_fut == "none"

    # Sibling reconciliation normalizes epoch-ms vs epoch-sec _deriv_ts (newer sec wins over older ms)
    sib_m = {
        "BTCUSDC": {"oi_usd": 1_000_000.0, "funding_rate": 0.0005, "_deriv_ts": now_s - 5.0},
        "BTCUSD": {"oi_usd": 1_000_000.0, "funding_rate": 0.0001, "_deriv_ts": (now_s - 300.0) * 1000.0},
    }
    reconcile_sibling_flow_and_liq_regimes(sib_m, {"BTCUSDC": {"price": 61000.0}, "BTCUSD": {"price": 61000.0}})
    assert sib_m["BTCUSD"]["funding_rate"] == pytest.approx(0.0005)

    # 7. compute_volume_rvol_metrics produces identical results for epoch-sec and epoch-ms now_ts
    bars_vol = [[int((now_s - (24 - k) * 600.0) * 1000.0), 100.0, 50.0] for k in range(25)]
    r_sec = compute_volume_rvol_metrics(bars_vol, now_ts=now_s)
    r_ms = compute_volume_rvol_metrics(bars_vol, now_ts=now_s * 1000.0)
    assert r_sec and r_sec == r_ms


def test_pass30_prompt_view_partial_fill_clean_and_portfolio_lot_future_ts_invariants() -> None:
    """Pass 30 pure invariants & dependent cross-checks:
    1. PortfolioPromptViewEvaluator._clean_open_orders preserves venue-shaped partial fills (executedQty, vol_exec,
       Hyperliquid origSz - sz) instead of stripping orig_qty/remaining_qty and losing filled_qty.
    2. select_fresh_open_lots(now_ms=...) ignores corrupt far-future lot timestamps, skips '0' entry_px shadowing,
       is_last_buy_lot_harvested normalizes mixed sec/ms timestamps, and _resolve_cycle_high_since rejects far-future oldest_ts.
    """
    from intelligence.sentiment.evaluators.portfolio_evaluator import (
        _resolve_cycle_high_since,
        compute_open_lots_vwap,
        is_last_buy_lot_harvested,
        select_fresh_open_lots,
    )
    from intelligence.sentiment.evaluators.prompt_view_evaluator import (
        evaluate_portfolio_prompt_view,
        evaluate_tradable_position_prompt_view,
    )

    # 1. Pure invariant + dependent cross-check on _clean_open_orders via evaluate_portfolio_prompt_view
    ps = {
        "open_limit_orders": [
            {
                "venue": "binance",
                "symbol": "BTCUSDC",
                "side": "BUY",
                "price": 60000.0,
                "qty": 0.5,
                "orig_qty": 0.5,
                "remaining_qty": 0.3,
                "executedQty": 0.2,
                "orderId": "bn-p30-1",
            },
            {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "side": "SELL",
                "price": 66.0,
                "qty": 10.0,
                "orig_qty": 10.0,
                "remaining_qty": 6.0,
                "origSz": "10.0",
                "sz": "6.0",
                "order_id": "hl-p30-1",
            },
            {
                "venue": "binance",
                "symbol": "ETHUSDC",
                "side": "BUY",
                "price": 1700.0,
                "qty": 1.0,
                "orig_qty": 1.0,
                "remaining_qty": 1.0,
                "order_id": "bn-p30-unfilled",
            },
        ]
    }
    pview = evaluate_portfolio_prompt_view(ps, asset_scope="crypto")
    cleaned = pview["clean_open_limit_orders"]
    assert cleaned[0]["filled_qty"] == pytest.approx(0.2)
    assert cleaned[0]["orig_qty"] == pytest.approx(0.5)
    assert cleaned[0]["remaining_qty"] == pytest.approx(0.3)
    assert cleaned[1]["filled_qty"] == pytest.approx(4.0)
    assert cleaned[1]["orig_qty"] == pytest.approx(10.0)
    assert "orig_qty" not in cleaned[2] and "remaining_qty" not in cleaned[2]
    assert "filled_qty" not in cleaned[2]

    # 2. Pure invariants & cross-checks on open-lot helpers & _resolve_cycle_high_since
    now_s = 1_796_250_000.0
    now_ms = int(now_s * 1000)
    day_ms = 86_400_000
    lots_with_poison = [
        {"qty": 0.5, "entry_px": "0", "price": 59000.0, "ts_ms": now_ms - 3 * day_ms},
        {"qty": 0.5, "entry_px": 60000.0, "ts_ms": now_ms - 1 * day_ms},
        {"qty": 0.1, "entry_px": 99999.0, "ts_ms": now_ms + 365 * day_ms},
    ]
    fresh_lots, newest_ts = select_fresh_open_lots(lots_with_poison, held_qty=1.0, now_ms=now_ms)
    assert newest_ts == now_ms - 1 * day_ms
    assert len(fresh_lots) == 3
    assert fresh_lots[0]["entry_px"] == pytest.approx(59000.0)

    vwap_legacy, q_leg, _ = compute_open_lots_vwap([{"qty": 1.0, "entry_px": "0", "price": 100.0}, {"qty": 1.0, "price": 120.0}])
    assert q_leg == pytest.approx(2.0)
    assert vwap_legacy == pytest.approx(110.0)

    # evaluate_tradable_position handles legacy price-only open_lots too
    tp_view = evaluate_tradable_position_prompt_view(
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "price": 62000.0,
            "free_base": 0.02,
            "active_avg_buy_px": 59500.0,
            "open_lots": [{"qty": 0.01, "entry_px": "0", "price": 59000.0}, {"qty": 0.01, "price": 60000.0}],
        }
    )
    assert len(tp_view["shown_lifo_lots"]) == 2

    # Mixed sec vs ms in is_last_buy_lot_harvested must NOT miscompare
    assert (
        is_last_buy_lot_harvested(
            61000.0,
            [{"qty": 0.01, "price": 59000.0}],
            last_buy_ts_ms=now_s - 10.0,          # newer buy in seconds
            last_sell_ts_ms=(now_s - 600.0) * 1000.0,  # older sell in milliseconds
        )
        is False
    )

    # _resolve_cycle_high_since normalizes seconds and rejects far-future oldest_ts_ms without calling archive resolver
    resolver_calls: list[int] = []
    pt_h = {"BTCUSDC": {"price": 60000.0, "high_24h": 65000.0, "high_15m": 60500.0}}
    assert (
        _resolve_cycle_high_since(
            "BTCUSDC",
            (),
            int(now_ms + 3600_000),
            pt_h,
            now_ms=now_ms,
            archive_high_resolver=lambda _c, t, b: resolver_calls.append(t) or 70000.0,
        )
        == 0.0
    )
    assert resolver_calls == []
    # Seconds-epoch 60s ago must NOT look 56 years old and pull 24h high
    assert (
        _resolve_cycle_high_since(
            "BTCUSDC",
            (),
            int(now_s - 60.0),
            pt_h,
            now_ms=now_ms,
            allow_24h_fallback=True,
        )
        == 0.0
    )


def test_cross_venue_arb_and_edge_exact_multiplicative_reciprocity() -> None:
    """Wide synchronous cross-venue spreads (+63.4 vs -63.0 bps) must pass exact reciprocity without masking stale drift."""
    # Exact synchronous dislocation from live 04:07:43: (A-B)/B = +63.4bps, (B-A)/A = -63.0bps,
    # residual = 63.4 - 63.0 + (63.4 * -63.0) / 10000 = +0.00058 bps.
    wide_clean_snap = {
        "microstructure": {
            "HYPEUSD": {"cross_venue_peer": "HYPEUSDC", "cross_venue_arb_bps": 63.4},
            "HYPEUSDC": {"cross_venue_peer": "HYPEUSD", "cross_venue_arb_bps": -63.0},
        }
    }
    assert audit_snapshot_invariants(wide_clean_snap) == []

    wide_stale_snap = {
        "microstructure": {
            "HYPEUSD": {"cross_venue_peer": "HYPEUSDC", "cross_venue_arb_bps": 63.4},
            "HYPEUSDC": {"cross_venue_peer": "HYPEUSD", "cross_venue_arb_bps": -61.0},
        }
    }
    assert {v.code for v in audit_snapshot_invariants(wide_stale_snap)} == {"CROSS_VENUE_ARB_SYMMETRY"}

    # Prompt-level: HYPEUSDC maker=4.0bps, HYPEUSD maker=22.0bps -> fee_diff=+/-18.0bps.
    wide_clean_prompt = (
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Venue Specs:\n"
        "    | Venue | Symbol | Tier | Fee bps (M/T) | MinNotional | MinQty | Step | Tick |\n"
        "    |---|---|---|---|---|---|---|---|\n"
        "    | hyperliquid | HYPEUSDC | TIER_0 | 4 (4.0/4.5) | $10 | 0.01 | 0.01 | 0.01 |\n"
        "    | kraken | HYPEUSD | TIER_0 | 22 (22.0/37.0) | $1 | 0.06 | 0.00000001 | 0.01 |\n"
        "### 3. TRADABLE MARKETS:\n"
        "  * HYPEUSDC: Price=$62.00\n"
        "    - Flow: arb_vs_HYPEUSD=-63.0bps, net_buy_edge=+81.0bps[maker](best_buy=hyperliquid:HYPEUSDC)\n"
        "  * HYPEUSD: Price=$62.393\n"
        "    - Flow: arb_vs_HYPEUSDC=+63.4bps, net_buy_edge=-81.4bps[maker](best_buy=hyperliquid:HYPEUSDC)\n"
    )
    assert audit_rendered_prompt_text(wide_clean_prompt) == []

    wide_bad_prompt = (
        wide_clean_prompt
        .replace("arb_vs_HYPEUSD=-63.0bps, net_buy_edge=+81.0bps", "arb_vs_HYPEUSD=-61.0bps, net_buy_edge=+83.0bps")
    )
    bad_codes = {v.code for v in audit_rendered_prompt_text(wide_bad_prompt)}
    assert {"PROMPT_CROSS_VENUE_ARB_SYMMETRY", "PROMPT_FLOW_DEPTH_EDGE_MATH"}.issubset(bad_codes)


def test_stale_spot_sell_reload_expiry_scorecard_consolidation_and_empty_prompt_guard() -> None:
    """Verify 24h spot SELL->BUY reload expiry, per-exit-fill scorecard aggregation, 24h planned-SELL MTM bound, and PROMPT_EMPTY."""
    now_s = 1_800_000_000.0
    h = 3600.0

    # 1. Two stale (>24h) spot SELL liquidations (72h & 58h ago) must NOT hijack a fresh breakout BUY
    #    into phantom multi-slice SELL->BUY losses or hide the fresh BUY from open_buys; a fresh <=24h SELL still matches.
    intents_stale_sell = [
        {
            **_filled_intent("s_old_1", now_s - 72.0 * h, "SELL", "ARBUSDC", "binance", 0.1100, 5000.0),
            "target_px": 0.1050,
            "invalidation_px": 0.1130,
        },
        {
            **_filled_intent("s_old_2", now_s - 58.0 * h, "SELL", "ARBUSDC", "binance", 0.1090, 5000.0),
            "target_px": 0.1040,
            "invalidation_px": 0.1120,
        },
        # Fresh breakout BUY 2h ago at 0.1180 (above the stale 3d-old sells): should stay open long, zero SELL->BUY loss.
        _filled_intent("b_fresh", now_s - 2.0 * h, "BUY", "ARBUSDC", "binance", 0.1180, 10000.0),
        # Separate symbol with a genuine tactical SELL->BUY reload inside 24h (8h apart -> must match as WIN).
        _filled_intent("s_tact", now_s - 10.0 * h, "SELL", "TAOUSDC", "binance", 185.0, 5.0),
        _filled_intent("b_tact", now_s - 2.0 * h, "BUY", "TAOUSDC", "binance", 180.0, 5.0),
    ]
    # Default spot-only scorecard (allow_sell_reloads=False) ignores synthetic SELL->BUY short reloads:
    # scores only the 2 open BUY MTM positions (ARB + TAO) and records 3 unmatched cash SELL exits.
    sc_stale = evaluate_ai_decision_scorecard(
        intents_stale_sell,
        now_ts=now_s,
        live_prices={"ARBUSDC": 0.1185, "TAOUSDC": 180.5},
        window_trades=5,
        lookback_hours=48.0,
        scope="crypto",
    )
    assert sc_stale["total_outcomes"] == 2
    assert sc_stale["losses"] == 0
    assert sc_stale["unmatched_sells"] == 1
    assert sc_stale["buy_shadow_active"] is False
    assert sc_stale["net_usd"] > 0.0

    # With explicit allow_sell_reloads=True, <=24h TAO reload matches as WIN while >24h stale ARB sells still expire.
    sc_reload = evaluate_ai_decision_scorecard(
        intents_stale_sell,
        now_ts=now_s,
        live_prices={"ARBUSDC": 0.1185, "TAOUSDC": 180.5},
        window_trades=5,
        lookback_hours=48.0,
        scope="crypto",
        allow_sell_reloads=True,
    )
    assert sc_reload["total_outcomes"] == 2
    assert sc_reload["losses"] == 0
    assert sc_reload["wins"] == 2
    assert sc_reload["buy_shadow_active"] is False
    assert sc_reload["net_usd"] > 0.0
    assert audit_scorecard_temporal_invariants(
        intents_stale_sell, t_early=now_s - 1.0 * h, t_late=now_s, scope="crypto", lookback_hours=48.0
    ) == []

    # Attribution: spot-only SELL plans are excluded from directional short calibration.
    intents_attr = list(intents_stale_sell) + [
        {
            **_filled_intent("s_fresh_plan", now_s - 3.0 * h, "SELL", "HYPEUSDC", "hyperliquid", 65.0, 10.0),
            "target_px": 62.0,
            "invalidation_px": 67.0,
        }
    ]
    rep = evaluate_ai_attribution(
        intents_attr,
        now_ts=now_s,
        lookback_days=7.0,
        scope="crypto",
        live_prices={"ARBUSDC": 0.1185, "TAOUSDC": 180.5, "HYPEUSDC": 63.0},
    )
    # Closed trade is ONLY the tactical TAO SELL->BUY; fresh ARB BUY is tracked as open_mtm (NOT swallowed into reloaded_buys).
    assert rep["ai_summary"]["closed_trades"] == 1
    assert rep["ai_summary"]["open_mtm"] == 1
    assert rep["ai_summary"]["realized_net_usd"] > 0.0
    p_perf = rep["trade_plan_calibration"]["planned_performance"]
    assert p_perf["scored"] == 0

    # 2. Split-order scorecard consolidation: ONE exit SELL closing 3 stacked DCA BUYs must count as 1 LOSS (not 3L cooldown!).
    intents_split = [
        _filled_intent("dca_b1", now_s - 10.0 * h, "BUY", "BTCUSDC", "binance", 62000.0, 0.005),
        _filled_intent("dca_b2", now_s - 8.0 * h, "BUY", "BTCUSDC", "binance", 61500.0, 0.005),
        _filled_intent("dca_b3", now_s - 6.0 * h, "BUY", "BTCUSDC", "binance", 61000.0, 0.005),
        _filled_intent("dca_s_all", now_s - 1.0 * h, "SELL", "BTCUSDC", "binance", 60000.0, 0.015),
    ]
    sc_split = evaluate_ai_decision_scorecard(
        intents_split,
        now_ts=now_s,
        window_trades=5,
        max_loss_streak=3,
        cooldown_hours=4.0,
        lookback_hours=48.0,
        scope="crypto",
    )
    assert sc_split["count"] == 1
    assert sc_split["total_outcomes"] == 1
    assert sc_split["losses"] == 1
    assert sc_split["loss_streak"] == 1
    assert sc_split["buy_shadow_active"] is False

    # 3. Empty/whitespace prompt text must fail closed with PROMPT_EMPTY instead of returning 0 violations.
    assert [v.code for v in audit_rendered_prompt_text("")] == ["PROMPT_EMPTY"]
    assert [v.code for v in audit_rendered_prompt_text("   \n\t  ")] == ["PROMPT_EMPTY"]


def test_calibration_math_counts_100pct_filled_venue_without_denominator():
    """Verify venue_tca 'LIM N' (0 unfilled, 100% fill rate) is counted toward vt_fills/vt_total alongside 'LIM f/t[p%]'."""
    line = (
        "AI Execution & Plan Calibration (7d): "
        "venue_tca(binance: LIM 57/103[55%] slip_bps=-3.0, hyperliquid: LIM 23/65[35%] slip_bps=-0.2, "
        "kraken: LIM 4 slip_bps=+0.0 arr_bps=-29.1); "
        "fill_by_offset(<=40bp:74%[46/62], 40-100bp:51%[29/57], >100bp:17%[9/53])\n"
    )
    assert [v for v in audit_rendered_prompt_text(line) if v.code == "PROMPT_CALIBRATION_MATH"] == []

    # True overflow (85/173 > 84/172) still trips Calibration.offset_vs_venue_tca
    bad_line = line.replace("<=40bp:74%[46/62]", "<=40bp:75%[47/63]")
    bad_codes = [(v.code, v.subject) for v in audit_rendered_prompt_text(bad_line)]
    assert ("PROMPT_CALIBRATION_MATH", "Calibration.offset_vs_venue_tca") in bad_codes


def test_ssot_macro_benchmark_weekend_and_postclose_closed_state():
    """SSOT helper coerces NY weekend DXY/ES=F/NQ=F and post-close SPY/QQQ/IBIT to closed across all consumers."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from intelligence.sentiment.evaluators.macro_telemetry_evaluator import (
        enrich_macro_benchmarks_live_state,
        format_macro_benchmarks_summary_line,
        resolve_effective_macro_benchmark_market_state,
    )

    et = ZoneInfo("America/New_York")
    # Black Friday 2026-11-27 17:45 EST (45m after 17:00 ET FX/equity extended close)
    ts_fri_post = datetime(2026, 11, 27, 17, 45, tzinfo=et).timestamp()
    # Friday 17:20 EST (20m after 17:00 ET close: <30m PRE/POST threshold, >=10m session-closed threshold)
    ts_fri_20m = datetime(2026, 11, 27, 17, 20, tzinfo=et).timestamp()

    assert resolve_effective_macro_benchmark_market_state("DXY", "", bar_age_min=36.0, now_ts=ts_fri_post) == "CLOSED"
    assert resolve_effective_macro_benchmark_market_state("SPY", "POST", bar_age_min=15.0, now_ts=ts_fri_20m) == "CLOSED"
    assert resolve_effective_macro_benchmark_market_state("DXY", "", bar_age_min=None, now_ts=ts_fri_post) == ""
    assert resolve_effective_macro_benchmark_market_state("DXY", "", bar_age_min=5.0, now_ts=ts_fri_20m) == ""

    raw_mb = {
        "ts": ts_fri_20m,
        "items": {
            "SPY": {"price": 731.30, "chg_24h_pct": 2.04, "chg_1h_pct": 0.04, "market_state": "POST", "last_bar_ts": ts_fri_20m - 1200.0},
            "DXY": {"price": 104.01, "chg_24h_pct": 0.34, "unit": "index", "last_bar_ts": ts_fri_20m - 1200.0},
        },
    }
    enriched = enrich_macro_benchmarks_live_state(raw_mb, update_summary_line=True)
    summary = enriched["summary_line"]
    assert "SPY=$731.30 (+2.04% 24h, closed, bar_age=20m)" in summary
    assert "DXY=104.01 (+0.34% 24h, closed, bar_age=20m)" in summary
    assert "delayed=" not in summary
    assert "+0.04% 1h" not in summary
    assert format_macro_benchmarks_summary_line(raw_mb) == summary


def test_active_trade_plans_annotate_prior_breach_and_prior_touch_symmetrically():
    """Frozen INVALIDATED/TARGET_HIT plans whose live spot retracted back inside the band annotate prior_breach/prior_touch."""
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section

    ps = {
        "active_ai_trade_plans": [
            {
                "venue": "binance",
                "symbol": "TAOUSDC",
                "side": "SELL",
                "order_state": "FILLED",
                "status": "INVALIDATED",
                "dist_anchor": "spot",
                "entry_px": 185.3,
                "spot_px": 185.3,
                "target_px": 183.4,
                "target_dist_pct": -1.03,
                "invalidation_px": 187.2,
                "invalidation_dist_pct": 1.03,
                "age_h": 9.1,
            },
            {
                "venue": "binance",
                "symbol": "BTCUSDC",
                "side": "SELL",
                "order_state": "FILLED",
                "status": "INVALIDATED",
                "dist_anchor": "spot",
                "entry_px": 59165.0,
                "spot_px": 60350.0,
                "target_px": 58050.0,
                "target_dist_pct": -3.81,
                "invalidation_px": 60200.0,
                "invalidation_dist_pct": -0.25,
                "age_h": 4.0,
            },
            {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "side": "BUY",
                "order_state": "FILLED",
                "status": "TARGET_HIT",
                "dist_anchor": "spot",
                "entry_px": 63.0,
                "spot_px": 64.2,
                "target_px": 65.0,
                "target_dist_pct": 1.25,
                "invalidation_px": 62.0,
                "invalidation_dist_pct": -3.43,
                "age_h": 2.0,
            },
        ],
    }
    rendered = "\n".join(_format_portfolio_section(ps, asset_scope="crypto"))
    tao_ln = next(ln for ln in rendered.splitlines() if "TAOUSDC SELL@185.3" in ln)
    btc_ln = next(ln for ln in rendered.splitlines() if "BTCUSDC SELL@59165.0" in ln)
    hype_ln = next(ln for ln in rendered.splitlines() if "HYPEUSDC BUY@63.0" in ln)
    assert "prior_breach [INVALIDATED]" in tao_ln
    assert "prior_breach" not in btc_ln and "[INVALIDATED]" in btc_ln
    assert "prior_touch [TARGET_HIT]" in hype_ln


def test_p0_breakout_rules_cold_warm_ssot_and_vp_distance_sign_convention() -> None:
    """P0 regression: cold/warm prompts share SSOT breakout/execution rules and VP distances use (level / cur_px - 1) * 100."""
    from botcore import topic_spec
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
    from intelligence.sentiment.evaluators.price_series_evaluator import build_vp_position_dict
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.prompt_formatters import (
        _CRYPTO_DIP_ACCUM_CONDITIONS,
        _CRYPTO_NO_CHASE_POLICY,
        _CRYPTO_POST_ONLY_LIMIT_COMPACT_SPEC,
        _CRYPTO_POST_ONLY_LIMIT_EXEC_SPEC,
        _CRYPTO_STRUCTURAL_INVALIDATION_CLAUSE,
        build_supervisor_prompt,
    )

    # 1. P0-2 pure math invariants on build_vp_position_dict: below < 0, equal == 0, above > 0
    vp_spcx = build_vp_position_dict(131.93, 131.65, 130.60, 132.67)
    assert vp_spcx["val_dist_pct"] == pytest.approx(-1.01)
    assert vp_spcx["poc_dist_pct"] == pytest.approx(-0.21)
    assert vp_spcx["vah_dist_pct"] == pytest.approx(0.56)

    vp_eq = build_vp_position_dict(130.60, 130.60, 129.00, 132.00)
    assert vp_eq["poc_dist_pct"] == pytest.approx(0.0)
    assert vp_eq["val_dist_pct"] < 0.0
    assert vp_eq["vah_dist_pct"] > 0.0

    # 2. P0-1 & P0-2 end-to-end across BOTH cold (compact_rules=False) and warm (compact_rules=True) prompts,
    #    including stale cached inverted dist values in pinfo being recomputed cleanly from live price.
    sensors = TelemetrySensorSnapshot(
        evaluated_at_ts=1_795_852_800.0,
        prices_and_trends={
            "SPCXxUSD": {
                "price": 131.93,
                "chg_24h_pct": -0.86,
                "poc_px": 131.65,
                "val_px": 130.6,
                "vah_px": 132.67,
                # Deliberately inject legacy inverted signs to ensure renderer recomputes from live price.
                "poc_dist_pct": 0.21,
                "val_dist_pct": 1.02,
                "vah_dist_pct": -0.56,
                "vp_source": "REAL_VOL",
            },
            "BTCUSDC": {
                "price": 60000.0,
                "chg_24h_pct": 0.5,
                "poc_px": 60000.0,
                "val_px": 59400.0,
                "vah_px": 60600.0,
                "vp_source": "REAL_VOL",
            },
        },
    )
    spec = topic_spec("auto_cryptotrade_executor")
    logs = LogEventSummary(0, 0, 0)
    cold = build_supervisor_prompt(sensors, logs, spec=spec, compact_rules=False)
    warm = build_supervisor_prompt(sensors, logs, spec=spec, compact_rules=True)

    for label, prompt_txt in (("cold", cold), ("warm", warm)):
        # Two-lane crypto policy (live order_guard.conf): regime-first supervisor rules replace the dip-accumulation playbook
        assert _CRYPTO_DIP_ACCUM_CONDITIONS not in prompt_txt, f"Legacy dip accumulation conditions must be absent in {label}"
        assert _CRYPTO_NO_CHASE_POLICY not in prompt_txt, f"Legacy no-chase policy must be absent in {label}"
        exp_regime = "REGIME FIRST: Classify each symbol" if label == "cold" else "Regime first: DOWN on 4h/1d = no BUY"
        assert exp_regime in prompt_txt, f"Missing regime-first rule in {label}"
        # Reversal lane: a completed base (higher low, then a 1h close above the prior swing high) ends DOWN for the
        # symbol and is what the profit-gate override is for; negative 5m/15m flow on a pullback is not a veto.
        exp_base = (
            "1h close above the prior swing high on positive 1h flow: then trade it as RANGE/UP despite `7d`/macro"
            if label == "cold"
            else "1h/4h higher low + 1h close above prior swing high on positive 1h flow"
        )
        assert exp_base in prompt_txt, f"Missing completed-base rule in {label}"
        exp_lane = (
            "your lane for a completed base above `last_sell_px`"
            if label == "cold"
            else "= completed base above `last_sell_px`: buy the pullback holding that high"
        )
        assert exp_lane in prompt_txt and "is no veto" in prompt_txt, f"Missing reversal override-lane rule in {label}"
        assert "not only 15m" not in prompt_txt and "positive 1h spot flow;" not in prompt_txt, f"Stale base wording in {label}"
        assert _CRYPTO_STRUCTURAL_INVALIDATION_CLAUSE in prompt_txt, f"Missing SSOT structural invalidation clause in {label}"
        assert "tight `invalidation_px`" not in prompt_txt, f"Legacy tight invalidation_px must be absent in {label}"
        exp_exec = _CRYPTO_POST_ONLY_LIMIT_EXEC_SPEC if label == "cold" else _CRYPTO_POST_ONLY_LIMIT_COMPACT_SPEC
        assert exp_exec in prompt_txt, f"Missing SSOT adaptive execution spec in {label}"
        assert "MARKET" in prompt_txt and "post-only" in prompt_txt and "auto-TTL" in prompt_txt
        assert "VAL=130.6[-1.01%]" in prompt_txt, f"Expected VAL=-1.01% in {label}"
        assert "POC=131.65[-0.21%]" in prompt_txt, f"Expected POC=-0.21% in {label}"
        assert "VAH=132.67[+0.56%]" in prompt_txt, f"Expected VAH=+0.56% in {label}"
        assert "POC=60000.0[+0.00%]" in prompt_txt, f"Expected equal POC=+0.00% in {label}"
        assert "VAL=59400.0[-1.00%]" in prompt_txt, f"Expected VAL=-1.00% in {label}"
        assert "VAH=60600.0[+1.00%]" in prompt_txt, f"Expected VAH=+1.00% in {label}"
        assert audit_rendered_prompt_text(prompt_txt) == []

    # 3. Negative invariant: legacy inverted sign (+1.02% for VAL=130.6 below px=131.93) is caught by auditor
    inverted = cold.replace("VAL=130.6[-1.01%]", "VAL=130.6[+1.02%]")
    viols = [v for v in audit_rendered_prompt_text(inverted) if v.code == "PROMPT_VOL_PROFILE_DELTA"]
    assert any(v.subject == "SPCXxUSD:VAL" for v in viols)


def test_dynamic_swing_runner_playbook_and_tightened_xstock_thresholds() -> None:
    """Verify SSOT swing/runner clause across crypto & equities cold/warm prompts, tightened xStock guard, and clean operator note."""
    from pathlib import Path
    from botcore import load_key_value_conf, topic_spec
    from intelligence.sentiment.collectors.long_horizon_collector import load_active_operator_regime_note
    from intelligence.sentiment.collectors.macro_telemetry_collector import TelemetrySensorSnapshot
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.prompt_formatters import (
        _EQUITY_SWING_RUNNER_COMPACT_CLAUSE,
        _EQUITY_SWING_RUNNER_EXIT_CLAUSE,
        _SWING_RUNNER_COMPACT_CLAUSE,
        _SWING_RUNNER_EXIT_CLAUSE,
        build_supervisor_prompt,
    )
    from providers.ai_circuit_breaker import parse_intent_circuit_breaker_config

    root_dir = str(Path(__file__).resolve().parent.parent)
    cb_cfg = parse_intent_circuit_breaker_config(load_key_value_conf(root_dir, root_dir))
    assert cb_cfg["xstock_sell_min_profit_pct"] == pytest.approx(0.0)
    assert cb_cfg["xstock_sell_min_target_drop_pct"] == pytest.approx(0.0)
    assert cb_cfg["xstock_sell_min_confidence"] == pytest.approx(0.0)
    assert cb_cfg["xstock_sell_cooldown_hours"] == pytest.approx(0.0)
    assert cb_cfg["xstock_sell_crash_min_target_drop_pct"] == pytest.approx(0.0)
    assert cb_cfg["xstock_sell_crash_min_confidence"] == pytest.approx(0.0)

    logs = LogEventSummary(0, 0, 0)
    snap = TelemetrySensorSnapshot()
    for topic in ("auto_cryptotrade_executor", "auto_sharetrade_executor"):
        spec = topic_spec(topic)
        for compact in (False, True):
            prompt_txt = build_supervisor_prompt(snap, logs, spec=spec, compact_rules=compact)
            if topic == "auto_cryptotrade_executor":
                # Two-lane crypto policy: the runner rule lives in the supervisor exit rules, not the swing playbook
                assert _SWING_RUNNER_COMPACT_CLAUSE not in prompt_txt and _SWING_RUNNER_EXIT_CLAUSE not in prompt_txt
                assert ("runner while 4h holds" if compact else "keep a runner only while 4h structure holds") in prompt_txt
                # xStock hold restrictions disabled -> factual SELL-only API + manual rebuy email wording only
                assert "SELL-only" in prompt_txt and "emailed" in prompt_txt and "manual" in prompt_txt
                assert "sell rarely" not in prompt_txt and "long-term `HOLD`" not in prompt_txt
            elif compact:
                assert _EQUITY_SWING_RUNNER_COMPACT_CLAUSE not in prompt_txt
                assert "runner while 4h holds" in prompt_txt
                assert "alt RISE" not in prompt_txt
            else:
                assert _EQUITY_SWING_RUNNER_EXIT_CLAUSE not in prompt_txt
                assert "keep a runner only while 4h structure holds" in prompt_txt
                assert "avoid +2-3% micro-scalps" in prompt_txt
                assert "[MARKET/" not in prompt_txt

    note = load_active_operator_regime_note(root_dir)
    if note is not None:
        assert not note["text"].endswith("...")
        assert "SPCX" not in note["text"]


def test_price_watcher_alerts_prompt_integration_delta_and_gate(tmp_path) -> None:
    """Verify read-only pricewatcher state loading, Section 2 rendering, G3 delta elision, and fresh-alert delta-gate wake."""
    from botcore import topic_spec
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
    from intelligence.sentiment.collectors.long_horizon_collector import load_recent_price_watcher_alerts
    from intelligence.sentiment.evaluators.long_horizon_evaluator import evaluate_price_watcher_alerts
    from intelligence.sentiment.evaluators.prompt_delta_evaluator import evaluate_prompt_delta_plan
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.crypto_executor_delta_gate import evaluate_crypto_executor_delta_gate
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
    from state_stores.price_watcher_state import PriceWatcherStateStore

    now_s = 1_796_220_000.0
    state_path = PriceWatcherStateStore.default_state_path(str(tmp_path))
    raw_state = {
        "BTC_up": {"ts": now_s - 7200.0, "tier": 1, "last_pct": 6.12},
        "BTCUSDC_up": {"ts": now_s - 14400.0, "tier": 1, "last_pct": 6.01},  # older duplicate of BTC RISE
        "HYPE_down": {"ts": now_s - 1800.0, "tier": 2, "last_pct": 9.85},
        "SPCX_up": {"ts": now_s - 3600.0, "tier": 1, "last_pct": 5.10},
        "ARBUSDC_up": {"ts": now_s - 100000.0, "tier": 1, "last_pct": 4.20},  # >24h stale -> filtered
        "TAO_down": {"ts": now_s + 500.0, "tier": 1, "last_pct": 7.0},  # future-skewed -> filtered
    }
    assert PriceWatcherStateStore.save_state(state_path, raw_state) is True

    # 1. Pure evaluator deduplicates BTC/BTCUSDC, filters >24h & future ts, signs DROP negative, sorts newest-first
    loaded = load_recent_price_watcher_alerts(str(tmp_path), now_ts=now_s)
    assert loaded is not None
    alerts = loaded["alerts"]
    assert [a["symbol"] for a in alerts] == ["HYPE", "SPCX", "BTC"]
    assert alerts[0]["direction"] == "DROP" and alerts[0]["pct"] == pytest.approx(-9.85) and alerts[0]["tier"] == 2
    assert alerts[2]["direction"] == "RISE" and alerts[2]["pct"] == pytest.approx(6.12)
    assert evaluate_price_watcher_alerts({}, now_ts=now_s) is None

    # 2. Section 2 renders all fresh alerts on crypto scope and only equity bases (SPCX) on equities scope
    snap = TelemetrySensorSnapshot(evaluated_at_ts=now_s, price_watcher_alerts=loaded)
    logs = LogEventSummary(0, 0, 0)
    cr_txt = build_supervisor_prompt(snap, logs, spec=topic_spec("auto_cryptotrade_executor"), compact_rules=False)
    assert "Price Watcher Alerts (ntfy-price-1978, 24h): HYPE DROP -9.85% (t2, 30m ago), SPCX RISE +5.10% (t1, 1.0h ago), BTC RISE +6.12% (t1, 2.0h ago)" in cr_txt
    eq_txt = build_supervisor_prompt(snap, logs, spec=topic_spec("auto_sharetrade_executor"), compact_rules=False)
    assert "Price Watcher Alerts (ntfy-price-1978, 24h): SPCX RISE +5.10% (t1, 1.0h ago)" in eq_txt
    assert "HYPE DROP" not in eq_txt

    # 3. G3 event-only delta plan omits unchanged alerts on warm turn and flags [NEW] on escalation
    plan_cold = evaluate_prompt_delta_plan(snap, prev_state=None, is_warm_resume=False, now_ts=now_s)
    plan_warm_same = evaluate_prompt_delta_plan(snap, prev_state=plan_cold.next_state, is_warm_resume=True, now_ts=now_s + 360.0)
    assert plan_warm_same.action_for("price_watcher_alerts") == "OMIT"
    warm_same_txt = build_supervisor_prompt(
        snap, logs, spec=topic_spec("auto_cryptotrade_executor"), compact_rules=True, delta_plan=plan_warm_same
    )
    assert "Price Watcher Alerts (ntfy-price-1978" not in warm_same_txt

    raw_escalated = {**raw_state, "HYPE_down": {"ts": now_s + 300.0, "tier": 3, "last_pct": 12.40}}
    snap_esc = TelemetrySensorSnapshot(
        evaluated_at_ts=now_s + 360.0,
        price_watcher_alerts=evaluate_price_watcher_alerts(raw_escalated, now_ts=now_s + 360.0),
    )
    plan_warm_new = evaluate_prompt_delta_plan(snap_esc, prev_state=plan_cold.next_state, is_warm_resume=True, now_ts=now_s + 360.0)
    assert plan_warm_new.action_for("price_watcher_alerts") == "SHOW_NEW"
    warm_new_txt = build_supervisor_prompt(
        snap_esc, logs, spec=topic_spec("auto_cryptotrade_executor"), compact_rules=True, delta_plan=plan_warm_new
    )
    assert "Price Watcher Alerts (ntfy-price-1978, 24h) [NEW]: HYPE DROP -12.40% (t3, 1m ago)" in warm_new_txt

    # 4. Delta-gate ignores old alerts (ts <= prev_ts) on quiet cycles, but wakes immediately on a fresh alert (ts > prev_ts)
    prev_eval = {
        "ts": now_s - 600.0,
        "summary": "HOLD",
        "market_trading_decisions": [{"decision": "HOLD"}],
        "model_used": "gemini-4-neon-medium",
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 60000.0},
            "macro_verdict": "",
            "geo_risk": 0.0,
            "latest_fill_ts": 0.0,
            "open_order_ids": [],
            "order_attention_flags": [],
            "plan_states": {},
            "price_watcher_latest_ts": now_s - 1800.0,
        },
    }
    snap_quiet = TelemetrySensorSnapshot(
        evaluated_at_ts=now_s,
        prices_and_trends={"BTCUSDC": {"price": 60010.0}},
        price_watcher_alerts=loaded,
    )
    skip_old, _, _, _ = evaluate_crypto_executor_delta_gate(snap_quiet, prev_eval, now_ts=now_s)
    assert skip_old is True

    snap_fresh_alert = TelemetrySensorSnapshot(
        evaluated_at_ts=now_s + 360.0,
        prices_and_trends={"BTCUSDC": {"price": 60010.0}},
        price_watcher_alerts=evaluate_price_watcher_alerts(raw_escalated, now_ts=now_s + 360.0),
    )
    skip_new, wake_rsn, high_eff_new, meta_new = evaluate_crypto_executor_delta_gate(snap_fresh_alert, prev_eval, now_ts=now_s + 360.0)
    assert skip_new is False and wake_rsn == "price_watcher_alert"
    assert meta_new["price_watcher_latest_ts"] == pytest.approx(now_s + 300.0)
    # 5. A fresh severe DROP breach escalates to high effort; a fresh RISE alone does not.
    assert high_eff_new is True
    raw_rise_only = {"BTC_up": {"ts": now_s + 300.0, "tier": 1, "last_pct": 6.5}}
    snap_rise = TelemetrySensorSnapshot(
        evaluated_at_ts=now_s + 360.0,
        prices_and_trends={"BTCUSDC": {"price": 60010.0}},
        price_watcher_alerts=evaluate_price_watcher_alerts(raw_rise_only, now_ts=now_s + 360.0),
    )
    skip_rise, rsn_rise, high_eff_rise, _ = evaluate_crypto_executor_delta_gate(snap_rise, prev_eval, now_ts=now_s + 360.0)
    assert skip_rise is False and rsn_rise == "price_watcher_alert" and high_eff_rise is False
    # A fresh RISE wake with an already-acknowledged old DROP in the 24h window does not escalate.
    raw_mixed = {
        "BTC_up": {"ts": now_s + 300.0, "tier": 1, "last_pct": 6.5},
        "HYPE_down": {"ts": now_s - 1800.0, "tier": 2, "last_pct": 9.85},
    }
    snap_mixed = TelemetrySensorSnapshot(
        evaluated_at_ts=now_s + 360.0,
        prices_and_trends={"BTCUSDC": {"price": 60010.0}},
        price_watcher_alerts=evaluate_price_watcher_alerts(raw_mixed, now_ts=now_s + 360.0),
    )
    skip_mixed, rsn_mixed, high_eff_mixed, _ = evaluate_crypto_executor_delta_gate(snap_mixed, prev_eval, now_ts=now_s + 360.0)
    assert skip_mixed is False and rsn_mixed == "price_watcher_alert" and high_eff_mixed is False


def test_sre_section_surfaces_self_reported_heartbeat_failures_with_duration() -> None:
    """Section 1 lists running heartbeats whose own last_run.status is degraded/error/corrupted, with the
    duration anchored on evaluated_at_ts (never the wall clock), skipping healthy, stopped, and mtime-only
    entries, and omits the line entirely when the fleet reports no failure."""
    from types import SimpleNamespace
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.prompt_sections import _format_sre_and_fleet_section

    now = 1_800_000_000.0
    heartbeats = {
        "order_retry.heartbeat": {"last_run": {"status": "error", "error": "TimeoutError: venue"}, "status_since": now - 420.0},
        "cacheManager.heartbeat": {"last_run": {"status": "degraded"}, "status_since": now - 90.0},
        "monitororder.heartbeat": {"last_run": {"status": "corrupted"}},
        "tradeall.heartbeat": {"last_run": {"status": "ok"}, "status_since": now - 9000.0},
        "xStock-watch.heartbeat": {"last_run": {"status": "error"}, "status_since": now - 60.0},
        "rtrade.heartbeat": 12.0,
    }

    def _sre_lines(hbs: dict) -> list:
        sensors = SimpleNamespace(
            evaluated_at_ts=now,
            active_heartbeats=hbs,
            state_files={},
            fleet_processes=[{"name": "xStock-watch", "is_running": False, "heartbeat_fresh": True}],
            system_and_vpn={},
        )
        return _format_sre_and_fleet_section(sensors, LogEventSummary(), 1.0)

    lines = _sre_lines(heartbeats)
    hb_idx = next(i for i, l in enumerate(lines) if l.startswith("- Active Heartbeats:"))
    assert lines[hb_idx + 1] == (
        "- Self-Reported Heartbeat Failures: ['order_retry.heartbeat=error for 7.0m (TimeoutError: venue)', "
        "'cacheManager.heartbeat=degraded for 90.0s', 'monitororder.heartbeat=corrupted']"
    )
    assert _sre_lines(heartbeats) == lines
    healthy = _sre_lines({k: v for k, v in heartbeats.items() if k in ("tradeall.heartbeat", "rtrade.heartbeat")})
    assert not any("Self-Reported Heartbeat Failures" in l for l in healthy)


def test_microstructure_flow_regime_tag_exposes_cascade_and_squeeze():
    """The composite flow regime is exposed as a factual tag only when significant (cascade/trap/squeeze);
    balanced flow adds no tag, so the empty-sensors prompt budget is unaffected."""
    from orchestratorOS.supervisor.prompt_sections import _flow_regime_tag, _format_microstructure_section

    # Pure helper: factual tag only for significant regimes; balanced/neutral adds nothing.
    assert _flow_regime_tag({"divergence_regime": "long_liquidation"}) == ",flow_regime=liq_cascade"
    assert _flow_regime_tag({"spot_perp_flow_regime": "RETAIL_PERP_LONG_TRAP"}) == ",flow_regime=long_trap"
    assert _flow_regime_tag({"spot_perp_flow_regime": "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"}) == ",flow_regime=spot_squeeze"
    assert _flow_regime_tag({"divergence_regime": "short_squeeze"}) == ",flow_regime=short_squeeze"
    assert _flow_regime_tag({"divergence_regime": "short_squeeze_primed"}) == ",flow_regime=short_squeeze"
    assert _flow_regime_tag({"divergence_regime": "neutral", "spot_perp_flow_regime": "BALANCED_CROSS_VENUE_FLOW"}) == ""
    assert _flow_regime_tag({}) == ""

    # Integration: divergence_regime passes through the prompt view, so the cascade tag renders live.
    now_s = 1_795_750_000.0
    base = {
        "ob_mid_price": 42000.0, "bid_depth_usd": 100000.0, "ask_depth_usd": 100000.0,
        "taker_buy_sell_ratio": 0.84, "cvd_15m_usd": -5_000_000.0,
        "whale_long_pct": 0.675, "oi_1h_chg_pct": -3.4,
        "_ob_raw_ts": now_s - 5.0, "_ob_ts": now_s - 5.0,
    }
    prices = {"BTCUSDC": {"price": 42000.0}}
    cascade = _format_microstructure_section({"BTCUSDC": dict(base, divergence_regime="long_liquidation")}, prices, now_ts=now_s)
    assert "flow_regime=liq_cascade" in "\n".join(cascade)
    balanced = _format_microstructure_section({"BTCUSDC": dict(base, divergence_regime="neutral")}, prices, now_ts=now_s)
    assert "flow_regime=" not in "\n".join(balanced)


def test_cross_venue_recent_orders_scoping_rendering_and_invariant_parity(tmp_path) -> None:
    """Off-venue manual fills (e.g. Binance HYPEUSDC while HYPEUSDC trades on Hyperliquid) must be
    excluded by per-venue allowlists in harvest_recent_orders_and_enrich_positions and deprioritized
    in load_symbol_best_recent_fills; and even when two venues genuinely collide on the same symbol
    in recent_orders, rendering, dedup, guard lookup, and snapshot/text invariants stay venue-scoped."""
    from types import SimpleNamespace
    from intelligence.sentiment.collectors.guard_probe_collector import _lookup_symbol_entry
    from intelligence.sentiment.collectors.portfolio_collector import (
        harvest_recent_orders_and_enrich_positions,
        load_symbol_best_recent_fills,
    )
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section
    from state_io import atomic_write_json

    now_s = 1_796_660_000.0
    now_ms = int(now_s * 1000)

    # 1. Collector: off-venue Binance HYPEUSDC fill is excluded when Binance has an active fleet,
    #    so Hyperliquid HYPEUSDC retains the canonical bare key without collision.
    cdir = tmp_path / "cachedb"
    ord_dir = cdir / "orders"
    ord_dir.mkdir(parents=True, exist_ok=True)
    # Seed a minimal instruments.conf configuring HYPEUSDC strictly on Hyperliquid.
    (tmp_path / "instruments.conf").write_text(
        "[BINANCE_BTC]\nprovider = binance\nsymbol = BTCUSDC\nbase = BTC\nquote = USDC\nenabled = yes\n"
        "isolation = own_ledger\nmarket_hours = 24x7\nrole.mt = no\nrole.tradeall_fire = no\n"
        "role.kalman_primary = no\nrole.trailing = no\nrole.assetguardian = no\nrole.archive = no\n"
        "role.rtrade = no\nai.tradable = yes\n\n"
        "[HYPERLIQUID_HYPE]\nprovider = hyperliquid\nsymbol = HYPEUSDC\nbase = HYPE\nquote = USDC\nenabled = yes\n"
        "isolation = own_ledger\nmarket_hours = 24x7\nrole.mt = no\nrole.tradeall_fire = no\n"
        "role.kalman_primary = no\nrole.trailing = no\nrole.assetguardian = no\nrole.archive = no\n"
        "role.rtrade = no\nai.tradable = yes\n",
        encoding="utf-8",
    )
    atomic_write_json(
        str(ord_dir / "cache_order_filled_binance.json"),
        {
            "items": {
                "BTCUSDC": [
                    {"orderId": 101, "symbol": "BTCUSDC", "side": "BUY", "status": "FILLED", "price": 47500.0, "quantity": 0.01, "timestamp": now_ms - 3600_000}
                ],
                # Intentionally NEWER than the Hyperliquid fill to verify configured-venue priority.
                "HYPEUSDC": [
                    {"orderId": 102, "symbol": "HYPEUSDC", "side": "BUY", "status": "FILLED", "price": 61.11, "quantity": 16.363, "timestamp": now_ms - 600_000}
                ],
            }
        },
    )
    atomic_write_json(
        str(ord_dir / "cache_order_filled_hyperliquid.json"),
        {
            "items": {
                "HYPEUSDC": [
                    {"orderId": 201, "symbol": "HYPEUSDC", "side": "BUY", "status": "FILLED", "price": 61.20, "quantity": 8.16, "timestamp": now_ms - 7200_000}
                ],
            }
        },
    )
    inst_map = {
        "binance:BTCUSDC": SimpleNamespace(symbol="BTCUSDC", provider_name="binance"),
        "hyperliquid:HYPEUSDC": SimpleNamespace(symbol="HYPEUSDC", provider_name="hyperliquid"),
    }
    positions = [
        {"venue": "binance", "symbol": "BTCUSDC", "free_base": 0.01, "price": 47600.0, "free_quote": 1000.0},
        {"venue": "hyperliquid", "symbol": "HYPEUSDC", "free_base": 8.16, "price": 60.5, "free_quote": 1000.0},
    ]
    ro_out = harvest_recent_orders_and_enrich_positions(
        str(cdir),
        inst_map,
        positions,
        {"BTCUSDC": {"price": 47600.0}, "HYPEUSDC": {"price": 60.5}},
        {},
        {},
        {},
        allow_network=False,
        now_ts=now_s,
    )
    assert "HYPEUSDC" in ro_out
    assert "hyperliquid:HYPEUSDC" not in ro_out
    assert "binance:HYPEUSDC" not in ro_out
    assert ro_out["HYPEUSDC"]["venue"] == "hyperliquid"
    assert ro_out["HYPEUSDC"]["last_buy"]["price"] == 61.20
    assert ro_out["HYPEUSDC"]["active_avg_buy_px"] == 61.20
    assert positions[1]["last_buy_px"] == 61.20

    # 1B. SymbolBestRecentFillsCollector also prefers the configured Hyperliquid venue over a newer
    #     off-venue Binance fill in pretrade telemetry (both pair and bare base lookup), and never
    #     leaks Binance's off-venue fill even if Hyperliquid's filled-order cache is empty.
    best_hype = load_symbol_best_recent_fills(str(cdir), "HYPEUSDC", ("HYPEUSDC", "HYPE"))
    assert isinstance(best_hype, dict)
    assert best_hype["venue"] == "hyperliquid"
    assert best_hype["last_buy"]["price"] == 61.20
    best_hype_bare = load_symbol_best_recent_fills(str(cdir), "HYPE", ("HYPE", "HYPEUSDC"))
    assert isinstance(best_hype_bare, dict) and best_hype_bare["venue"] == "hyperliquid"
    atomic_write_json(str(ord_dir / "cache_order_filled_hyperliquid.json"), {"items": {}})
    assert load_symbol_best_recent_fills(str(cdir), "HYPEUSDC", ("HYPEUSDC", "HYPE")) is None

    # 2. Multi-venue collision defense-in-depth: even if both binance and hyperliquid entries
    #    coexist in recent_orders, rendering disambiguates venues, deduplicates per (venue, symbol),
    #    and both snapshot and rendered-text invariants pass with zero false positives.
    colliding_ps = {
        "portfolio_risk_engine": {
            "unified_nav_usd": 3915.0,
            "invested_exposure_usd": 2915.0,
            "global_free_cash_usd": 1000.0,
            "global_free_cash_pct": 25.5,
            "subcycle_lifo_realized_pnl_usd": 31.46,
        },
        "venue_quote_cash": {
            "hyperliquid": {"venue": "hyperliquid", "asset": "USDC", "free": 1000.0},
        },
        "tradable_positions": [
            {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "base": "HYPE",
                "quote": "USDC",
                "free_base": 50.0,
                "price": 58.3,
                "value_usd": 2915.0,
                "free_quote": 1000.0,
                "active_avg_buy_px": 59.25,
                "pnl_vs_avg_pct": -1.60,
                "last_buy_px": 59.199,
                "pnl_vs_last_buy_pct": -1.52,
                "lifo_realized_pnl_usd": 18.96,
                "effective_max_buy_usd": 950.0,
                "effective_max_sell_usd": 2000.0,
            }
        ],
        "recent_orders": {
            "HYPEUSDC": {
                "venue": "binance",
                "last_action_side": "BUY",
                "last_action_actor": "MANUAL",
                "last_buy": {"price": 61.11, "qty": 16.363, "actor": "MANUAL", "ts_ms": now_ms - 7200_000},
                "active_avg_buy_px": 61.11,
                "lifo_realized_pnl_usd": 12.50,
            },
            "hyperliquid:HYPEUSDC": {
                "venue": "hyperliquid",
                "last_action_side": "BUY",
                "last_action_actor": "MANUAL",
                "last_buy": {"price": 59.199, "qty": 50.0, "actor": "MANUAL", "ts_ms": now_ms - 1800_000},
                "active_avg_buy_px": 59.25,
                "lifo_realized_pnl_usd": 18.96,
            },
        },
    }
    snap_ok = {"portfolio_summary": colliding_ps}
    assert not any(v.subject.endswith(":recent_fills_avg_drift") for v in audit_snapshot_invariants(snap_ok))

    sec1_txt = "\n".join(_format_portfolio_section(colliding_ps, asset_scope="crypto", now_ts=now_s))
    bn_line = next(ln for ln in sec1_txt.splitlines() if "binance:HYPEUSDC Last Action=" in ln)
    hl_line = next(ln for ln in sec1_txt.splitlines() if "hyperliquid:HYPEUSDC Last Action=" in ln)
    assert "avg_cost=61.11" in bn_line
    assert "Sub-Cycle LIFO Realized PnL=+$12.50" in bn_line
    assert "avg_cost=" not in hl_line
    assert "Sub-Cycle LIFO Realized PnL=" not in hl_line
    assert not any(
        "RecentFillsParity" in v.subject or v.subject == "Section1.subcycle_lifo_pnl"
        for v in audit_rendered_prompt_text(sec1_txt)
    )

    # 3. Genuine same-venue drift on a venue-prefixed entry IS caught in both snapshot and text audits.
    bad_snap = {
        "portfolio_summary": {
            "tradable_positions": colliding_ps["tradable_positions"],
            "recent_orders": {
                "hyperliquid:HYPEUSDC": {
                    **colliding_ps["recent_orders"]["hyperliquid:HYPEUSDC"],
                    "active_avg_buy_px": 60.50,
                }
            },
        }
    }
    assert any(
        v.code == "POSITION_VALUE_AND_ANCHOR_MATH" and v.subject == "hyperliquid:HYPEUSDC:recent_fills_avg_drift"
        for v in audit_snapshot_invariants(bad_snap)
    )
    bad_sec1_txt = sec1_txt.replace("Last BUY=50.0 @ 59.199", "Last BUY=50.0 @ 55.0")
    assert any(
        v.subject == "RecentFillsParity:hyperliquid:HYPEUSDC:last_buy_px"
        for v in audit_rendered_prompt_text(bad_sec1_txt)
    )

    # 4. Guard probe lookup must not return another venue's bare recent_orders entry.
    ro_only_binance = {"HYPEUSDC": {"venue": "binance", "last_buy": {"price": 61.11}}}
    assert _lookup_symbol_entry(ro_only_binance, "hyperliquid", "HYPEUSDC", require_venue_match=True) is None
    assert _lookup_symbol_entry(ro_only_binance, "binance", "HYPEUSDC", require_venue_match=True) is not None


def test_audit_scorecard_temporal_and_flat_tradable_recent_fills_lifo_parity() -> None:
    """Audit #13.2 & #13.3 regressions: scorecard temporal audit honors allow_sell_reloads=False & max_ts skew,
    and Section1.subcycle_lifo_pnl counts Recent_Fills LIFO PnL when a flat tradable row omits lifo_realized_pnl."""
    from intelligence.sentiment.evaluators.prompt_invariants_evaluator import (
        audit_scorecard_temporal_invariants,
    )

    t_early = 1_796_670_000.0
    t_late = t_early + 3600.0
    # Sequence: BUY@t_early-215.5h, SELL@t_early-50h, BUY@t_early-40h (no BUY->SELL round-trip in 48h window).
    # Production scorecard uses allow_sell_reloads=False so both t_early and t_late are identical (0 pairs).
    intents = [
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "decision": "BUY",
            "status": "EXECUTED",
            "timestamp": t_early - 215.5 * 3600.0,
            "execution_payload": {"orderId": "b1", "status": "FILLED", "price": 50000.0, "executedQty": 0.02},
        },
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "decision": "SELL",
            "status": "EXECUTED",
            "timestamp": t_early - 50.0 * 3600.0,
            "execution_payload": {"orderId": "s1", "status": "FILLED", "price": 52000.0, "executedQty": 0.02},
        },
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "decision": "BUY",
            "status": "EXECUTED",
            "timestamp": t_early - 40.0 * 3600.0,
            # Future-skewed filled_at must fall back to base timestamp via max_ts=ts_limit+60.0 (matching scorecard)
            "execution_payload": {"orderId": "b2", "status": "FILLED", "price": 51000.0, "executedQty": 0.02, "filled_at": t_late + 99999.0},
        },
    ]
    assert audit_scorecard_temporal_invariants(intents, t_early=t_early, t_late=t_late, scope="crypto") == []

    # Flat tradable row [binance] BTCUSDC omits lifo_realized_pnl, while Recent_Fills carries Sub-Cycle LIFO Realized PnL=+$50.00.
    flat_lifo_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Portfolio Risk Engine: crypto_nav=$5,000.00, invested=$0.00, free_cash=$5,000.00 (100.0%), "
        "venues(binance=$5,000.00), subcycle_lifo_pnl=+$50.00\n"
        "  * Available Free Quote Cash per Venue: binance USDC=$5,000.00\n"
        "  * Live Tradable Spot Instruments:\n"
        "    - [binance] BTCUSDC: free_BTC=0.0 ($0.00 USD), px=50000.0, limits(max_buy=$2000.0, max_sell=$0.0)\n"
        "  * binance:BTCUSDC Last Action=SELL: Last BUY=0.02 @ 50000.0 | Last SELL=0.02 @ 52500.0 | Sub-Cycle LIFO Realized PnL=+$50.00\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
    )
    assert audit_rendered_prompt_text(flat_lifo_prompt) == []
    bad_flat_lifo = flat_lifo_prompt.replace("subcycle_lifo_pnl=+$50.00", "subcycle_lifo_pnl=+$10.00")
    assert any(v.subject == "Section1.subcycle_lifo_pnl" for v in audit_rendered_prompt_text(bad_flat_lifo))


def test_reverify_p0_cancel_unscoped_sentinel_delayed_fill_and_multivenue_lifo() -> None:
    """Re-verification regressions A1, A2, A11:
    - Standalone CANCEL / reason with ';' / sentinel id=0 must NEVER raise NameError or AttributeError.
    - Delayed limit fills executing in (t_early, t_late] must NOT fire false SCORECARD_TEMPORAL_STABILITY.
    - Multi-venue tradable symbols (binance + hyperliquid HYPEUSDC) prefix bare recent_orders so LIFO sums cleanly.
    """
    from intelligence.sentiment.evaluators.prompt_invariants_evaluator import (
        audit_scorecard_temporal_invariants,
    )
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section

    # A1: CANCEL line, semicolon inside reason=(...), and sentinel id=0 must not crash and must catch same-venue conflict.
    cancel_prompt = (
        "LIVE TELEMETRY SNAPSHOT:\n"
        "### 1. PORTFOLIO, OPEN ORDERS & TRADE PLANS:\n"
        "  * Active Open Orders & Linked Trade Plans (Locking Liquidity) \u2014 open_limit_orders:\n"
        "    | Venue | Symbol | Side | Price | Qty | Filled | ID | Actor | Age | Dist | Fill1h | Plan (Tgt/Inv) | Note |\n"
        "    |---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "    | binance | BTCUSDC | BUY | 50000 | 0.01 | 0 | 100 | AI | 5.0m | -1.00% | 50% | - | - |\n"
        "    | binance | ETHUSDC | BUY | 1500 | 0.1 | 0 | 0 | AI | 5.0m | -1.00% | 50% | - | - |\n"
        "  * Last Cycle Execution Status \u2014 last_cycle_execution_status: "
        "[hyperliquid] ETHUSDC CANCEL CANCELED (reason=stale; replaced, id=100); "
        "[binance] ETHUSDC BUY FILLED (id=0)\n"
        "### 2. MACRO, REGIME & CROSS-MARKET:\n"
    )
    assert audit_rendered_prompt_text(cancel_prompt) == []
    # Same-venue CANCEL for open order 100 IS caught (no NameError, real violation emitted)
    bad_cancel = cancel_prompt.replace("[hyperliquid] ETHUSDC CANCEL", "[binance] BTCUSDC CANCEL")
    assert any(v.code == "PROMPT_ORDER_LIFECYCLE_CONSISTENCY" and "100" in v.detail for v in audit_rendered_prompt_text(bad_cancel))
    # Unscoped status line without [venue] SYMBOL must not raise NameError on open_order_ids_by_bare
    unscoped_cancel = cancel_prompt.replace("[hyperliquid] ETHUSDC CANCEL CANCELED (reason=stale; replaced, id=100)", "CANCELED (id=100)")
    assert any(v.code == "PROMPT_ORDER_LIFECYCLE_CONSISTENCY" and "100" in v.detail for v in audit_rendered_prompt_text(unscoped_cancel))

    # A2: Resting SELL created at base < t_early and filled in (t_early + 60, t_late] must NOT trip SCORECARD_TEMPORAL_STABILITY
    delayed_intents = [
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "decision": "BUY",
            "status": "EXECUTED",
            "timestamp": 1796600000.0,
            "execution_payload": {"orderId": "b1", "status": "FILLED", "price": 100.0, "executedQty": 1.0},
        },
        {
            "venue": "binance",
            "symbol": "BTCUSDC",
            "decision": "SELL",
            "status": "EXECUTED",
            "timestamp": 1796601000.0,
            "execution_payload": {"orderId": "s1", "status": "FILLED", "price": 110.0, "executedQty": 1.0, "filled_at": 1796601500.0},
        },
    ]
    assert audit_scorecard_temporal_invariants(
        delayed_intents, t_early=1796601200.0, t_late=1796601800.0, scope="crypto"
    ) == []

    # A11: Multi-venue tradable HYPEUSDC (binance + hyperliquid) prefixes bare hyperliquid recent_orders line
    now_s = 1_796_670_000.0
    ps_mv = {
        "portfolio_risk_engine": {
            "unified_nav_usd": 5000.0,
            "invested_usd": 1000.0,
            "free_cash_usd": 4000.0,
            "global_free_cash_pct": 80.0,
            "venues": {"binance": 3000.0, "hyperliquid": 2000.0},
            "subcycle_lifo_realized_pnl_usd": 15.0,
        },
        "tradable_positions": [
            {
                "venue": "binance",
                "symbol": "HYPEUSDC",
                "base_asset": "HYPE",
                "free_qty": 10.0,
                "value_usd": 600.0,
                "price": 60.0,
                "lifo_realized_pnl_usd": 10.0,
                "effective_max_buy_usd": 2000.0,
                "effective_max_sell_usd": 600.0,
            },
            {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "base_asset": "HYPE",
                "free_qty": 0.0,
                "value_usd": 0.0,
                "price": 60.0,
                "lifo_realized_pnl_usd": None,
                "effective_max_buy_usd": 2000.0,
                "effective_max_sell_usd": 0.0,
            },
        ],
        "recent_orders": {
            "HYPEUSDC": {
                "venue": "hyperliquid",
                "last_action_side": "SELL",
                "last_buy": {"price": 59.0, "qty": 5.0, "ts_ms": int((now_s - 600) * 1000)},
                "last_sell": {"price": 60.0, "qty": 5.0, "ts_ms": int((now_s - 300) * 1000)},
                "lifo_realized_pnl_usd": 5.0,
            }
        },
    }
    mv_txt = "\n".join(_format_portfolio_section(ps_mv, asset_scope="crypto", now_ts=now_s))
    assert "hyperliquid:HYPEUSDC Last Action=" in mv_txt
    assert not any(v.subject == "Section1.subcycle_lifo_pnl" for v in audit_rendered_prompt_text(mv_txt))


def test_venue_cycle_line_numeric_hygiene_flat_avg_and_resting_orders():
    """A flat cycle renders avg_cost=N/A (not None) and resting orders as a compact summary (not a raw dict).

    Live share executor (24 Dec 2026) flagged PROMPT_NUMERIC_HYGIENE every cycle: avg_cost=None for flat
    NVDA and resting_orders=[{'side': ...}] for RGNT once the bot went live and rested orders.
    """
    from orchestratorOS.supervisor.prompt_sections import _format_venue_cycle_line

    flat = {
        "qty": 0.0, "cost_usd": 0.0, "avg_cost_px": None, "last_buy_price": 127.4,
        "last_sell_price": 120.77, "last_exit_kind": "REDUCE", "dca_buys": 0,
    }
    full = _format_venue_cycle_line("t212", "NVDA_US_EQ", flat)
    assert "avg_cost=N/A" in full
    assert "=None" not in full

    resting = {
        "qty": 0.0, "cost_usd": 5.64, "avg_cost_px": None, "last_sell_price": 1.5,
        "last_exit_kind": "TP", "dca_buys": 0,
        "resting_orders": [{"side": "BUY", "px": 0.88, "sz": 76.9, "role": "ENTRY"}],
    }
    compact = _format_venue_cycle_line("t212", "RGNT_US_EQ", resting, compact_in_tradable=True)
    assert "resting_orders=BUY 76.9@0.88(ENTRY)" in compact
    assert "{'side'" not in compact and "=None" not in compact

    codes = {v.code for v in audit_rendered_prompt_text(full + "\n" + compact)}
    assert "PROMPT_NUMERIC_HYGIENE" not in codes
