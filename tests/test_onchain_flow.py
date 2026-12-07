"""Unit & integration tests for native mptrade Bitcoin On-Chain Flow Intelligence (GI_ONCHAIN)."""
from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import external_order_guard
from guard_hierarchy import GUARD_REGISTRY, IntelligenceGuard
from intelligence.external.collectors.onchain_flow_collector import (
    OnChainFlowCollector,
    load_onchain_flow_ssot_config,
)
from intelligence.external.evaluators.onchain_flow_evaluator import (
    OnChainFlowEvalSnapshot,
    OnChainFlowEvaluator,
    format_brief_onchain_signal,
)
from intelligence.external.guards.onchain_flow_guard import OnChainFlowGuard
from intelligence.internal.guards.guard_decision import BrakeAction
from state_io import atomic_write_json
from state_stores.onchain_watchlist_state import OnchainWatchlistStateStore
from tests.conftest import make_test_margins


def _synthetic_daily_flows(days: int = 35, *, high_end: bool = False, outlier_last: bool = False) -> list[dict]:
    rows = []
    px = 55000.0
    for i in range(days):
        nf = ((i % 7) - 3) * 1500.0
        if high_end and i >= days - 3:
            nf = 22000.0
        inflow = 25000.0 + max(0.0, nf)
        outflow = 25000.0 + max(0.0, -nf)
        rows.append({
            "date_utc": f"2026-10-{i+1:02d}" if i < 31 else f"2026-11-{i-30:02d}",
            "source": "coinmetrics",
            "inflow_btc": inflow,
            "outflow_btc": outflow,
            "netflow_btc": nf,
            "mvrv": 1.2,
            "price_usd": px,
            "is_anomaly_outlier": False,
        })
    if outlier_last:
        rows[-1]["netflow_btc"] = -350000.0
        rows[-1]["is_anomaly_outlier"] = True
    return rows


def test_ssot_config_and_guard_registry():
    cfg = load_onchain_flow_ssot_config()
    assert cfg.interval_sec == 600.0
    assert cfg.max_stale_sec == 1800.0
    assert abs(sum(cfg.weights.values()) - 1.0) < 1e-6
    assert "GI_ONCHAIN" in GUARD_REGISTRY
    assert isinstance(GUARD_REGISTRY["GI_ONCHAIN"], IntelligenceGuard)


def test_pure_evaluator_migration_noise_vs_cex_dump_and_outlier_exclusion():
    cfg = load_onchain_flow_ssot_config()
    now_ts = 1796660000.0
    collect_mig = {
        "schema_version": "1.0",
        "collected_ts": now_ts,
        "collected_utc": "2026-12-07T16:00:00Z",
        "asset": "BTC",
        "wallets": [
            {"address": "bc1q_sat", "category": "satoshi_whale", "confirmed_btc": 50.0, "unconfirmed_btc": 0.0, "delta_btc_prev": 0.0},
            {"address": "3M219_bin", "category": "exchange_cold", "confirmed_btc": 180000.0, "unconfirmed_btc": 0.0, "delta_btc_prev": 0.0},
        ],
        "movements_24h": [
            {
                "tx_ts": now_ts - 1800.0,
                "direction": "satoshi_migration",
                "source_category": "p2pk_satoshi",
                "dest_is_exchange": False,
                "amount_btc": 50.0,
            }
        ],
        "exchange_flows_daily": _synthetic_daily_flows(35, outlier_last=True),
        "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 400e6, "stable_d7d_usd": 1.1e9},
        "mempool": {"fastest_fee_sat_vb": 6},
        "feed_telemetry": [{"feed_name": "coinmetrics_flows", "status": "ok"}],
    }
    ev_mig = OnChainFlowEvaluator.evaluate(collect_mig, cfg, now_ts=now_ts)
    assert ev_mig == OnChainFlowEvaluator.evaluate(collect_mig, cfg, now_ts=now_ts)
    assert ev_mig.whale_state == "MIGRATION_NOISE_ONLY"
    assert any("exchange_flow_outlier_excluded" in f for f in ev_mig.flags)

    # Confirmed whale -> CEX dump triggers CRITICAL_EXCHANGE_DUMP & HARD_VETO BUY (SELL still allowed)
    collect_dump = dict(collect_mig)
    collect_dump["movements_24h"] = [
        {
            "tx_ts": now_ts - 600.0,
            "direction": "outflow",
            "source_category": "satoshi_whale",
            "dest_is_exchange": True,
            "amount_btc": 350.0,
        }
    ]
    ev_dump = OnChainFlowEvaluator.evaluate(collect_dump, cfg, now_ts=now_ts)
    assert ev_dump.whale_state == "CRITICAL_EXCHANGE_DUMP"
    guard = OnChainFlowGuard()
    dec_buy = guard.check("BTCUSDC", "BUY", snapshot=ev_dump)
    assert not dec_buy.allowed
    assert dec_buy.brake_action == BrakeAction.HARD_VETO
    dec_sell = guard.check("BTCUSDC", "SELL", snapshot=ev_dump)
    assert dec_sell.allowed


def test_external_order_guard_wiring_shadow_and_enforce():
    cfg = load_onchain_flow_ssot_config()
    now_ts = 1796660000.0
    collect_high = {
        "schema_version": "1.0",
        "collected_ts": now_ts,
        "asset": "BTC",
        "wallets": [{"address": "bc1q_sat", "category": "satoshi_whale", "confirmed_btc": 50.0, "unconfirmed_btc": 0.0, "delta_btc_prev": 0.0}],
        "movements_24h": [],
        "exchange_flows_daily": _synthetic_daily_flows(35, high_end=True),
        "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 0.0, "stable_d7d_usd": 0.0},
        "mempool": {"fastest_fee_sat_vb": 8},
        "feed_telemetry": [{"feed_name": "coinmetrics_flows", "status": "ok"}],
    }
    ev_high = OnChainFlowEvaluator.evaluate(collect_high, cfg, now_ts=now_ts)
    assert ev_high.exchange_flow_state == "HIGH"

    with tempfile.TemporaryDirectory() as tmp:
        col = OnChainFlowCollector(start_sync=False, cachedb_dir=tmp, statedb_dir=tmp)
        os.makedirs(os.path.dirname(col.eval_path), exist_ok=True)
        atomic_write_json(col.eval_path, ev_high.to_dict())

        # Passive read roundtrip + brief AI signal
        loaded = col.fetch("BTCUSDC", now=now_ts, allow_network=False)
        assert isinstance(loaded, OnChainFlowEvalSnapshot)
        brief = format_brief_onchain_signal(loaded, now_ts=now_ts, max_age_sec=cfg.max_stale_sec)
        assert brief["available"] is True
        assert brief["exchange_flow_state"] == "HIGH"
        assert brief["is_stale"] is False

        # Watchlist state store roundtrip
        wl_doc = OnchainWatchlistStateStore.upsert_entries(
            col.watchlist_path,
            {"bc1q_test": {"address": "bc1q_test", "label": "Test", "category": "satoshi_whale", "entity": "Test", "active": True}},
            updated_utc="2026-12-07T16:00:00Z",
        )
        assert "bc1q_test" in wl_doc["addresses"]

        # Shadow mode allows full scale (1.0)
        margins_shadow = make_test_margins(
            disable_external_pillars=True,
            intelligence_guards_mode="enforce",
            external_guard_mode="enforce",
            onchain_flow_guard_mode="shadow",
            shadow_notify=0,
        )
        with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col):
            allowed, _reason, scale = external_order_guard.check_external_order_guards(
                "BTCUSDC", "BUY", 47000.0, margins=margins_shadow, now=now_ts
            )
            assert allowed is True
            assert scale == 1.0

            # Enforce mode downscales BUY to onchain_inflow_high_scale (0.25), SELL stays 1.0
            margins_enf = dict(margins_shadow, onchain_flow_guard_mode="enforce")
            allowed_e, reason_e, scale_e = external_order_guard.check_external_order_guards(
                "BTCUSDC", "BUY", 47000.0, margins=margins_enf, now=now_ts
            )
            assert allowed_e is True
            assert abs(scale_e - 0.25) < 1e-6
            assert "high_btc_exchange_net_inflow" in reason_e

            allowed_s, _reason_s, scale_s = external_order_guard.check_external_order_guards(
                "BTCUSDC", "SELL", 47000.0, margins=margins_enf, now=now_ts
            )
            assert allowed_s is True
            assert scale_s == 1.0


def test_globaltelemetry_collector_onchain_flow_wiring_and_fresh_guard(tmp_path):
    """GlobalTelemetryCollector schedules update_onchain_flow with derived cadence, fresh guard, and heartbeat."""
    from intelligence.globaltelemetry_collector import GlobalTelemetryCollector
    from intelligence.macro_sentiment_ssot import resolve_derived_telemetry_intervals

    gtc = GlobalTelemetryCollector(
        symbols=["BTCUSDC"],
        cache_dir=str(tmp_path),
        skip_news=True,
        skip_external=True,
    )
    derived = resolve_derived_telemetry_intervals()
    assert abs(gtc.onchain_flow_interval_sec - derived["onchain_flow_interval_sec"]) < 1e-6

    now_ts = 1796670000.0
    cfg = load_onchain_flow_ssot_config()
    sample_doc = {
        "schema_version": "1.0",
        "collected_ts": now_ts,
        "collected_utc": "2026-12-07T16:00:00Z",
        "asset": "BTC",
        "exchange_flows_daily": _synthetic_daily_flows(35, high_end=True),
        "movements_24h": [],
        "stablecoin_liquidity": {"stable_d7d_usd": 1e9, "stable_d24h_usd": 1e8},
        "mempool": {"fastest_fee_sat_vb": 5, "vsize_mb": 1.0},
        "feed_telemetry": [{"feed_name": "coinmetrics_flows", "status": "ok", "records_collected": 35}],
    }
    sample_eval = OnChainFlowEvaluator.evaluate(sample_doc, cfg, now_ts=now_ts)

    calls = {"n": 0}

    def _fake_run_once(*, now_ts=None):
        calls["n"] += 1
        atomic_write_json(gtc.onchain_flow_collector.eval_path, sample_eval.to_dict())
        return sample_doc, sample_eval

    with patch.object(gtc.onchain_flow_collector, "run_once", side_effect=_fake_run_once):
        assert gtc.update_onchain_flow(force=False, now=now_ts) is True
        assert calls["n"] == 1
        # Fresh guard skips redundant network refresh within cadence window when force=False
        assert gtc.update_onchain_flow(force=False, now=now_ts + 30.0) is True
        assert calls["n"] == 1
        # Explicit force=True bypasses fresh guard
        assert gtc.update_onchain_flow(force=True, now=now_ts + 30.0) is True
        assert calls["n"] == 2


def test_guard_probe_parity_equity_skip_and_stale_fail_open(tmp_path):
    """GI_ONCHAIN matches order_guard 1:1 in guard_probe_collector, skips equities, and fails open when stale."""
    from intelligence.sentiment.collectors.guard_probe_collector import (
        format_guard_advisory_line,
        probe_deterministic_guards,
        summarize_symbol_guard_advisories,
    )

    now_ts = 1796670000.0
    cfg = load_onchain_flow_ssot_config()
    high_doc = {
        "schema_version": "1.0",
        "collected_ts": now_ts,
        "collected_utc": "2026-12-07T16:00:00Z",
        "asset": "BTC",
        "exchange_flows_daily": _synthetic_daily_flows(35, high_end=True),
        "movements_24h": [],
        "stablecoin_liquidity": {"stable_d7d_usd": 1e9, "stable_d24h_usd": 1e8},
        "mempool": {"fastest_fee_sat_vb": 5, "vsize_mb": 1.0},
    }
    high_snap = OnChainFlowEvaluator.evaluate(high_doc, cfg, now_ts=now_ts)
    clear_doc = dict(high_doc, exchange_flows_daily=_synthetic_daily_flows(35, high_end=False))
    clear_snap = OnChainFlowEvaluator.evaluate(clear_doc, cfg, now_ts=now_ts)

    margins_enf = make_test_margins(
        disable_external_pillars=True,
        intelligence_guards_mode="enforce",
        external_guard_mode="enforce",
        onchain_flow_guard_mode="enforce",
        shadow_notify=0,
    )

    # 1. Clear on-chain state -> zero flags (0 noise)
    p_clear = probe_deterministic_guards(
        "BTCUSDC", "BUY", 47000.0, venue="binance", margins=margins_enf,
        onchain_snapshot=clear_snap, now_ts=now_ts, allow_disk_cache=False,
    )
    assert p_clear["overall"] == "OK" and p_clear["flags"] == [] and p_clear["suggested_scale"] == 1.0

    # 2. High inflow on crypto BUY -> SCALE(0.25x):GI_ONCHAIN; SELL & equities stay clean
    p_high = probe_deterministic_guards(
        "BTCUSDC", "BUY", 47000.0, venue="binance", margins=margins_enf,
        onchain_snapshot=high_snap, now_ts=now_ts, allow_disk_cache=False,
    )
    assert p_high["overall"] == "SCALE" and abs(p_high["suggested_scale"] - 0.25) < 1e-6
    assert [f["guard"] for f in p_high["flags"]] == ["GI_ONCHAIN"]

    p_sell = probe_deterministic_guards(
        "BTCUSDC", "SELL", 47000.0, venue="binance", margins=margins_enf,
        onchain_snapshot=high_snap, now_ts=now_ts, allow_disk_cache=False,
    )
    assert p_sell["overall"] == "OK" and p_sell["flags"] == []

    p_eq = probe_deterministic_guards(
        "NVDA_US_EQ", "BUY", 150.0, venue="t212", margins=margins_enf,
        onchain_snapshot=high_snap, now_ts=now_ts, allow_disk_cache=False,
    )
    assert p_eq["overall"] == "OK" and p_eq["flags"] == []

    # 3. summarize_symbol_guard_advisories formats GI_ONCHAIN for flagged crypto BUY only
    adv = summarize_symbol_guard_advisories(
        tradable_positions=[{"venue": "binance", "symbol": "BTCUSDC", "price": 47000.0}],
        prices_and_trends={},
        microstructure={},
        recent_orders={},
        geopolitical_threat=None,
        now_ts=now_ts,
        margins=margins_enf,
        scope="crypto",
        onchain_snapshot=high_snap,
    )
    assert len(adv) == 1
    assert "SCALE(0.25x):GI_ONCHAIN" in format_guard_advisory_line(adv[0])

    # 4. external_order_guard skips equities and fails open on stale onchain_flow_eval.json
    col = OnChainFlowCollector(start_sync=False, cachedb_dir=str(tmp_path / "cachedb"), statedb_dir=str(tmp_path / "statedb"))
    atomic_write_json(col.eval_path, high_snap.to_dict())
    with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col):
        ok_eq, _rsn_eq, sc_eq = external_order_guard.check_external_order_guards(
            "NVDA_US_EQ", "BUY", 150.0, margins=margins_enf, now=now_ts
        )
        assert ok_eq is True and sc_eq == 1.0

        ok_tok, _rsn_tok, sc_tok = external_order_guard.check_external_order_guards(
            "SPCXxUSD", "BUY", 120.0, margins=margins_enf, now=now_ts
        )
        assert ok_tok is True and sc_tok == 1.0

        # Stale snapshot (> 1800s old) -> passive fetch returns None -> fail-open (1.0)
        ok_stale, _rsn_stale, sc_stale = external_order_guard.check_external_order_guards(
            "BTCUSDC", "BUY", 47000.0, margins=margins_enf, now=now_ts + 3600.0
        )
        assert ok_stale is True and sc_stale == 1.0
