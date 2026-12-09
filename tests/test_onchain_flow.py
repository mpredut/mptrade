"""Unit & integration tests for native mptrade Bitcoin On-Chain Flow Intelligence (GI_ONCHAIN)."""
from __future__ import annotations

from datetime import datetime, timezone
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
)
from intelligence.external.guards.onchain_flow_guard import OnChainFlowGuard
from intelligence.internal.guards.guard_decision import BrakeAction
from intelligence.sentiment.evaluators.macro_telemetry_evaluator import format_onchain_flow_summary_line
from state_io import atomic_write_json
from state_stores.onchain_watchlist_state import OnchainWatchlistStateStore
from tests.conftest import make_test_margins


def _synthetic_daily_flows(
    days: int = 35,
    *,
    high_end: bool = False,
    outlier_last: bool = False,
    end_ts: float = 1796660000.0,
) -> list[dict]:
    rows = []
    px = 55000.0
    for i in range(days):
        nf = ((i % 7) - 3) * 1500.0
        if high_end and i >= days - 3:
            nf = 22000.0
        inflow = 25000.0 + max(0.0, nf)
        outflow = 25000.0 + max(0.0, -nf)
        day_ts = end_ts - (days - i) * 86400.0
        rows.append({
            "date_utc": datetime.fromtimestamp(day_ts, tz=timezone.utc).strftime("%Y-%m-%d"),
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
    dec_buy = guard.check("BTCUSDC", "BUY", snapshot=ev_dump, now=now_ts)
    assert not dec_buy.allowed
    assert dec_buy.brake_action == BrakeAction.HARD_VETO
    dec_sell = guard.check("BTCUSDC", "SELL", snapshot=ev_dump, now=now_ts)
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

        # Passive read roundtrip + the one-line summary the AI prompt shows (Section 2)
        loaded = col.fetch("BTCUSDC", now=now_ts, allow_network=False)
        assert isinstance(loaded, OnChainFlowEvalSnapshot)
        last_day = collect_high["exchange_flows_daily"][-1]["date_utc"]
        assert format_onchain_flow_summary_line(loaded.to_dict()) == (
            f"exch_netflow_3d=+66.0K BTC (z={ev_high.exchange_flow_zscore:+.2f} HIGH, as_of={last_day}) | MVRV=1.20"
        )
        assert format_onchain_flow_summary_line({}) == "" and format_onchain_flow_summary_line(None) == ""

        # Until CoinMetrics publishes a day (~02:30 UTC) its row carries only a price: MVRV and z keep the last full row
        price_only = {"date_utc": "2026-12-08", "netflow_btc": None, "mvrv": None, "price_usd": 55100.0}
        ev_partial = OnChainFlowEvaluator.evaluate(
            {**collect_high, "exchange_flows_daily": [*collect_high["exchange_flows_daily"], price_only]}, cfg, now_ts=now_ts
        )
        assert ev_partial.pillars["onchain_context"] == ev_high.pillars["onchain_context"]
        assert ev_partial.exchange_flow_zscore == ev_high.exchange_flow_zscore and ev_partial.btc_price_usd == 55100.0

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


def test_p1_output_dedupe_confirmation_freshness_and_threshold_ssot():
    """Verify P1 fixes: (txid, vout_index) dedupe, unconfirmed tx separation, stale direct check, numeric threshold SSOT."""
    from intelligence.external.collectors.onchain_flow_collector import EsploraWalletFeed

    cfg = load_onchain_flow_ssot_config()
    now_ts = 1796670000.0
    base_wallets = [
        {"address": "W1", "category": "satoshi_whale", "confirmed_btc": 200.0, "unconfirmed_btc": 0.0, "delta_btc_prev": 0.0},
        {"address": "W2", "category": "satoshi_whale", "confirmed_btc": 200.0, "unconfirmed_btc": 0.0, "delta_btc_prev": 0.0},
        {"address": "E1", "category": "exchange_cold", "confirmed_btc": 100000.0, "unconfirmed_btc": 0.0, "delta_btc_prev": 0.0},
    ]

    # 1. Single 150 BTC output to CEX in a tx co-spent by TWO watched whales must NOT double-count to 300 BTC
    cospend_tx = {
        "txid": "tx_cospend_150",
        "status": {"confirmed": True, "block_time": now_ts - 600.0, "block_height": 979100},
        "vin": [
            {"prevout": {"scriptpubkey_address": "W1", "value": int(100 * 1e8), "scriptpubkey_type": "v0_p2wsh"}},
            {"prevout": {"scriptpubkey_address": "W2", "value": int(100 * 1e8), "scriptpubkey_type": "v0_p2wsh"}},
        ],
        "vout": [
            {"scriptpubkey_address": "E1", "value": int(150 * 1e8)},
            {"scriptpubkey_address": "bc1q_change", "value": int(50 * 1e8)},
        ],
    }
    feed = EsploraWalletFeed()
    wl = {
        "W1": {"address": "W1", "label": "W1", "category": "satoshi_whale", "entity": "Satoshi", "active": True},
        "W2": {"address": "W2", "label": "W2", "category": "satoshi_whale", "entity": "Satoshi", "active": True},
        "E1": {"address": "E1", "label": "Bin", "category": "exchange_cold", "entity": "Binance", "active": True},
    }

    def _fake_esplora(_cfg, path):
        if path.endswith("/txs"):
            return [cospend_tx]
        if path == "/mempool":
            return {"count": 1000, "vsize": 1_000_000}
        if path == "/v1/fees/recommended":
            return {"fastestFee": 5, "halfHourFee": 4}
        return {"chain_stats": {"funded_txo_sum": int(200 * 1e8), "spent_txo_sum": 0, "tx_count": 2}, "mempool_stats": {}}

    with patch.object(feed, "_esplora_json", side_effect=_fake_esplora), patch("time.sleep"):
        payload, _status, _cnt, _err = feed._fetch_impl(cfg, now_ts, {}, wl)
    ex_mvs = [m for m in payload["movements_24h"] if m.get("dest_is_exchange")]
    assert len(ex_mvs) == 1
    assert ex_mvs[0]["amount_btc"] == 150.0
    assert ex_mvs[0]["confirmed"] is True
    assert set(ex_mvs[0]["source_addresses"]) == {"W1", "W2"}

    ev_cospend = OnChainFlowEvaluator.evaluate(
        {
            "schema_version": "1.0",
            "collected_ts": now_ts,
            "asset": "BTC",
            "wallets": base_wallets,
            "movements_24h": payload["movements_24h"],
            "exchange_flows_daily": _synthetic_daily_flows(35, high_end=False),
            "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 0.0, "stable_d7d_usd": 0.0},
            "mempool": {"fastest_fee_sat_vb": 5},
        },
        cfg,
        now_ts=now_ts,
    )
    assert ev_cospend.whale_to_exchange_24h_btc == 150.0
    assert ev_cospend.whale_state == "WARNING_OUTFLOW"
    dec_150 = OnChainFlowGuard(whale_warn_btc=50.0, whale_critical_btc=250.0).check("BTCUSDC", "BUY", snapshot=ev_cospend, now=now_ts)
    assert dec_150.allowed is True and dec_150.brake_action == BrakeAction.DOWNSCALE_QTY

    # 2. Unconfirmed 300 BTC transfer to CEX must NOT trigger confirmed_whale_exchange_dump / HARD_VETO
    ev_unconf = OnChainFlowEvaluator.evaluate(
        {
            "schema_version": "1.0",
            "collected_ts": now_ts,
            "asset": "BTC",
            "wallets": base_wallets,
            "movements_24h": [
                {
                    "tx_ts": now_ts - 60.0,
                    "txid": "tx_unconf_300",
                    "vout_index": 0,
                    "direction": "outflow",
                    "source_address": "W1",
                    "source_category": "satoshi_whale",
                    "dest_address": "E1",
                    "dest_is_exchange": True,
                    "amount_btc": 300.0,
                    "confirmed": False,
                }
            ],
            "exchange_flows_daily": _synthetic_daily_flows(35, high_end=False),
            "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 0.0, "stable_d7d_usd": 0.0},
            "mempool": {"fastest_fee_sat_vb": 5},
        },
        cfg,
        now_ts=now_ts,
    )
    assert ev_unconf.whale_to_exchange_24h_btc == 0.0
    assert ev_unconf.whale_unconfirmed_outflow_btc == 300.0
    assert ev_unconf.whale_state == "WARNING_OUTFLOW"
    dec_unconf = OnChainFlowGuard(whale_warn_btc=50.0, whale_critical_btc=250.0).check("BTCUSDC", "BUY", snapshot=ev_unconf, now=now_ts)
    assert dec_unconf.allowed is True
    assert dec_unconf.brake_action == BrakeAction.DOWNSCALE_QTY
    assert "unconfirmed_whale_outflow_warning" in dec_unconf.reason

    # 3. Direct guard check on 2-day-old snapshot fails open identically to brief summary & collector fetch
    ev_conf_300 = OnChainFlowEvaluator.evaluate(
        {
            "schema_version": "1.0",
            "collected_ts": now_ts,
            "asset": "BTC",
            "wallets": base_wallets,
            "movements_24h": [
                {
                    "tx_ts": now_ts - 300.0,
                    "txid": "tx_conf_300",
                    "vout_index": 0,
                    "direction": "outflow",
                    "source_address": "W1",
                    "source_category": "satoshi_whale",
                    "dest_address": "E1",
                    "dest_is_exchange": True,
                    "amount_btc": 300.0,
                    "confirmed": True,
                }
            ],
            "exchange_flows_daily": _synthetic_daily_flows(35, high_end=False),
            "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 0.0, "stable_d7d_usd": 0.0},
            "mempool": {"fastest_fee_sat_vb": 5},
        },
        cfg,
        now_ts=now_ts,
    )
    assert ev_conf_300.whale_state == "CRITICAL_EXCHANGE_DUMP"
    dec_old = OnChainFlowGuard(whale_critical_btc=250.0, max_stale_sec=1800.0).check(
        "BTCUSDC", "BUY", snapshot=ev_conf_300, now=now_ts + 2 * 86400.0
    )
    assert dec_old.allowed is True and dec_old.reason == "stale_onchain_eval_snapshot"
    assert format_onchain_flow_summary_line(ev_conf_300.to_dict()).endswith(" | whales=CRITICAL_EXCHANGE_DUMP")

    # 4. Raising guard critical threshold from 250 -> 500 BTC eliminates HARD_VETO on 300 BTC despite pre-baked label
    dec_raised = OnChainFlowGuard(whale_warn_btc=50.0, whale_critical_btc=500.0, max_stale_sec=1800.0).check(
        "BTCUSDC", "BUY", snapshot=ev_conf_300, now=now_ts
    )
    assert dec_raised.allowed is True and dec_raised.brake_action == BrakeAction.DOWNSCALE_QTY
    dec_raised_all = OnChainFlowGuard(whale_warn_btc=400.0, whale_critical_btc=500.0, max_stale_sec=1800.0).check(
        "BTCUSDC", "BUY", snapshot=ev_conf_300, now=now_ts
    )
    assert dec_raised_all.allowed is True and dec_raised_all.brake_action == BrakeAction.NONE

    # 5. Dict explicitly marked is_stale=True fails open even without a `ts` key
    dec_no_ts_stale = OnChainFlowGuard(whale_critical_btc=250.0).check(
        "BTCUSDC", "BUY", snapshot={"decision_gate": {"is_stale": True}, "whale_to_exchange_24h_btc": 300.0}, now=now_ts
    )
    assert dec_no_ts_stale.allowed is True and dec_no_ts_stale.reason == "stale_onchain_eval_snapshot"

    # 6. Dormant unchanged watched whale skips redundant /txs poll while preserving in-window prev movements
    tx_calls: list[str] = []

    def _fake_esplora_dormant(_cfg, path):
        if path.endswith("/txs"):
            tx_calls.append(path)
            return []
        if path == "/mempool":
            return {"count": 1000, "vsize": 1_000_000}
        if path == "/v1/fees/recommended":
            return {"fastestFee": 5, "halfHourFee": 4}
        return {"chain_stats": {"funded_txo_sum": int(200 * 1e8), "spent_txo_sum": 0, "tx_count": 2}, "mempool_stats": {}}

    prev_collect = {
        "wallets": payload["wallets"],
        "movements_24h": payload["movements_24h"],
    }
    with patch.object(feed, "_esplora_json", side_effect=_fake_esplora_dormant), patch("time.sleep"):
        p_dormant, _st_d, _cnt_d, _err_d = feed._fetch_impl(cfg, now_ts + 600.0, prev_collect, wl)
    assert tx_calls == []
    assert len([m for m in p_dormant["movements_24h"] if m.get("dest_is_exchange")]) == 1


def test_wave1_p0_p1_guard_cache_key_esplora_resilience_stale_series_and_bare_equity():
    """Cover Wave 1 adversarial P0/P1 fixes across guard_hierarchy, Esplora, evaluator, guard, and external_order_guard."""
    from guard_hierarchy import make_intel_cache_key, normalize_bypassed_guards
    from intelligence.external.collectors.onchain_flow_collector import EsploraWalletFeed
    from intelligence.external.evaluators.onchain_flow_evaluator import _clamp_score

    # 1. [P0] GI_ONCHAIN included in MarketRegimeContext intel cache key (no bypass/enforce collision)
    k_enf = make_intel_cache_key("BUY", set())
    k_byp = make_intel_cache_key("BUY", normalize_bypassed_guards({"GI_ONCHAIN"}))
    assert k_enf != k_byp and "GI_ONCHAIN" in k_byp[1]

    # 2. [P0] Transient /txs failure must NOT advance wallets_out tx_count and blind next poll
    cfg = load_onchain_flow_ssot_config()
    now_ts = 1796670000.0
    feed = EsploraWalletFeed()
    wl = {
        "W1": {"address": "W1", "label": "W1", "category": "satoshi_whale", "entity": "Satoshi", "active": True},
        "EX1": {"address": "EX1", "label": "Bin", "category": "exchange_hot", "entity": "Binance", "active": True},
    }
    prev_c = {
        "wallets": [
            {"address": "W1", "label": "W1", "category": "satoshi_whale", "entity": "Satoshi", "confirmed_btc": 500.0, "unconfirmed_btc": 0.0, "tx_count": 1},
            {"address": "EX1", "label": "Bin", "category": "exchange_hot", "entity": "Binance", "confirmed_btc": 100.0, "unconfirmed_btc": 0.0, "tx_count": 10},
        ],
        "movements_24h": [],
    }
    dump_tx = {
        "txid": "tx_dump_500",
        "status": {"confirmed": True, "block_time": now_ts - 60.0, "block_height": 979200},
        "vin": [{"prevout": {"scriptpubkey_address": "W1", "value": int(500 * 1e8), "scriptpubkey_type": "v0_p2wsh"}}],
        "vout": [{"scriptpubkey_address": "EX1", "value": int(500 * 1e8)}],
    }

    def _poll1(_cfg, path):
        if path == "/address/W1":
            return {"chain_stats": {"funded_txo_sum": int(500 * 1e8), "spent_txo_sum": int(500 * 1e8), "tx_count": 2}, "mempool_stats": {}}
        if path == "/address/W1/txs":
            raise RuntimeError("429 Too Many Requests")
        if path == "/address/EX1":
            return {"chain_stats": {"funded_txo_sum": int(600 * 1e8), "spent_txo_sum": 0, "tx_count": 11}, "mempool_stats": {}}
        if path == "/address/EX1/txs":
            return []
        return {"count": 100, "vsize": 100000, "fastestFee": 5, "halfHourFee": 4}

    with patch.object(feed, "_esplora_json", side_effect=_poll1), patch("time.sleep"):
        p1, _, _, _ = feed._fetch_impl(cfg, now_ts, prev_c, wl)
    w1_after_err = next(w for w in p1["wallets"] if w["address"] == "W1")
    # Prior checkpoint preserved (tx_count stays 1) so Poll 2 retries /txs and catches the 500 BTC dump!
    assert w1_after_err["tx_count"] == 1

    def _poll2(_cfg, path):
        if path == "/address/W1":
            return {"chain_stats": {"funded_txo_sum": int(500 * 1e8), "spent_txo_sum": int(500 * 1e8), "tx_count": 2}, "mempool_stats": {}}
        if path == "/address/W1/txs":
            return [dump_tx]
        if path == "/address/EX1":
            return {"chain_stats": {"funded_txo_sum": int(600 * 1e8), "spent_txo_sum": 0, "tx_count": 11}, "mempool_stats": {}}
        return {"count": 100, "vsize": 100000, "fastestFee": 5, "halfHourFee": 4}

    with patch.object(feed, "_esplora_json", side_effect=_poll2), patch("time.sleep"):
        p2, _, _, _ = feed._fetch_impl(cfg, now_ts + 600.0, p1, wl)
    assert any(m["txid"] == "tx_dump_500" and m["amount_btc"] == 500.0 and m["dest_is_exchange"] for m in p2["movements_24h"])

    # 3. [P1] Stale CoinMetrics daily series (>72h old) fails open instead of downscaling indefinitely
    stale_flows = _synthetic_daily_flows(35, high_end=True, end_ts=now_ts - 10 * 86400.0)
    # A newer price-only row (no netflow yet) must not make the 10-day-old netflow look fresh.
    stale_flows += [{**stale_flows[-1], "date_utc": datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%d"), "netflow_btc": None}]
    ev_stale_cm = OnChainFlowEvaluator.evaluate(
        {
            "schema_version": "1.0",
            "collected_ts": now_ts,
            "asset": "BTC",
            "wallets": prev_c["wallets"],
            "movements_24h": [],
            "exchange_flows_daily": stale_flows,
            "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 0.0, "stable_d7d_usd": 0.0},
            "mempool": {"fastest_fee_sat_vb": 5},
        },
        cfg,
        now_ts=now_ts,
    )
    assert ev_stale_cm.exchange_flow_zscore is None
    assert any(f.startswith("exchange_flow_series_stale:") for f in ev_stale_cm.flags)
    assert _clamp_score(0.0) == 0.0

    # 4. [P1] OnChainFlowGuard fails open on dict with stale collected_ts (no `ts` key)
    dec_col_stale = OnChainFlowGuard(max_stale_sec=1800.0).check(
        "BTCUSDC",
        "BUY",
        snapshot={"collected_ts": 1000.0, "whale_state": "CRITICAL_EXCHANGE_DUMP", "whale_to_exchange_24h_btc": 500.0},
        now=100000.0,
    )
    assert dec_col_stale.allowed is True and dec_col_stale.reason == "stale_onchain_eval_snapshot"

    # 5. [P1] Bare RTH equity ticker ("NVDA") excluded from crypto-only GI_ONCHAIN
    high_doc = {
        "schema_version": "1.0",
        "collected_ts": now_ts,
        "asset": "BTC",
        "wallets": prev_c["wallets"],
        "movements_24h": [],
        "exchange_flows_daily": _synthetic_daily_flows(35, high_end=True, end_ts=now_ts),
        "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 0.0, "stable_d7d_usd": 0.0},
        "mempool": {"fastest_fee_sat_vb": 5},
    }
    high_ev = OnChainFlowEvaluator.evaluate(high_doc, cfg, now_ts=now_ts)
    with tempfile.TemporaryDirectory() as tmp:
        col = OnChainFlowCollector(start_sync=False, cachedb_dir=tmp, statedb_dir=tmp)
        atomic_write_json(col.eval_path, high_ev.to_dict())
        m_enf = make_test_margins(
            disable_external_pillars=True,
            intelligence_guards_mode="enforce",
            external_guard_mode="enforce",
            onchain_flow_guard_mode="enforce",
            shadow_notify=0,
        )
        with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col):
            ok_nvda, _rsn_nvda, sc_nvda = external_order_guard.check_external_order_guards(
                "NVDA", "BUY", 150.0, margins=m_enf, now=now_ts
            )
            assert ok_nvda is True and sc_nvda == 1.0

    # 6. [P2] PayJoin/CoinJoin dust input (546 sats) from watched whale must NOT attribute 300 BTC co-spent output
    payjoin_tx = {
        "txid": "tx_payjoin_dust",
        "status": {"confirmed": True, "block_time": now_ts - 60.0, "block_height": 979201},
        "vin": [
            {"prevout": {"scriptpubkey_address": "W1", "value": 546, "scriptpubkey_type": "v0_p2wsh"}},
            {"prevout": {"scriptpubkey_address": "OTHER_EX", "value": int(300 * 1e8), "scriptpubkey_type": "v0_p2wpkh"}},
        ],
        "vout": [{"scriptpubkey_address": "EX1", "value": int(300 * 1e8)}],
    }
    with patch.object(feed, "_esplora_json", return_value=[payjoin_tx]):
        pj_mvs = feed._inspect_txs(cfg, "W1", "satoshi_whale", "W1", {"EX1": wl["EX1"]}, now_ts, whale_addrs={"W1"})
    assert pj_mvs == []

    # 6b. 150 BTC from the whale co-spent with 150 BTC external into two exchange outputs attributes 150 BTC, not 300
    cospend_tx = {**payjoin_tx, "vin": [{"prevout": {"scriptpubkey_address": a, "value": int(150 * 1e8)}} for a in ("W1", "OTHER_EX")], "vout": payjoin_tx["vout"] * 2}
    with patch.object(feed, "_esplora_json", return_value=[cospend_tx]):
        co_mvs = feed._inspect_txs(cfg, "W1", "satoshi_whale", "W1", {"EX1": wl["EX1"]}, now_ts, whale_addrs={"W1"})
    assert [m["amount_btc"] for m in co_mvs] == [150.0]

    # 7. [P1] Venue-identified equity ("AAPL" on t212) skips GI_ONCHAIN; guard_probe respects shadow mode,
    # bypass_guards, and GLLM3 market_absorbed parity.
    from intelligence.sentiment.collectors.guard_probe_collector import probe_deterministic_guards

    with tempfile.TemporaryDirectory() as tmp2:
        col2 = OnChainFlowCollector(start_sync=False, cachedb_dir=tmp2, statedb_dir=tmp2)
        atomic_write_json(col2.eval_path, high_ev.to_dict())
        m_enf2 = make_test_margins(
            disable_external_pillars=True,
            intelligence_guards_mode="enforce",
            external_guard_mode="enforce",
            onchain_flow_guard_mode="enforce",
            shadow_notify=0,
        )
        with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col2):
            ok_aapl, _rsn_aapl, sc_aapl = external_order_guard.check_external_order_guards(
                "AAPL", "BUY", 200.0, venue="t212", margins=m_enf2, now=now_ts
            )
            assert ok_aapl is True and sc_aapl == 1.0

        # Shadow mode on GI_ONCHAIN must NOT emit SCALE/VETO flags in probe_deterministic_guards
        m_shadow = dict(m_enf2, onchain_flow_guard_mode="shadow")
        p_sh = probe_deterministic_guards(
            "BTCUSDC", "BUY", 47000.0, venue="binance", margins=m_shadow,
            onchain_snapshot=high_ev, now_ts=now_ts, allow_disk_cache=False,
        )
        assert p_sh["overall"] == "OK" and p_sh["flags"] == []

        # Explicit bypass_guards={"GI_ONCHAIN"} suppresses GI_ONCHAIN flag in probe
        p_byp = probe_deterministic_guards(
            "BTCUSDC", "BUY", 47000.0, venue="binance", margins=m_enf2,
            onchain_snapshot=high_ev, now_ts=now_ts, allow_disk_cache=False,
            bypass_guards={"GI_ONCHAIN"},
        )
        assert p_byp["overall"] == "OK" and p_byp["flags"] == []

        # GLLM3 market_absorbed parity in guard_probe_collector when allow_disk_cache=True
        m_geo = dict(m_enf2, geopolitical_guard_mode="enforce")
        elev_geo = {"ts": now_ts - 3600.0, "threat_level": "ELEVATED", "recommended_brake": "DOWNSCALE_50", "risk_score": 0.65}
        with patch(
            "intelligence.sentiment.collectors.guard_probe_collector.is_geopolitical_threat_market_absorbed",
            return_value=True,
        ):
            p_abs = probe_deterministic_guards(
                "BTCUSDC", "BUY", 47000.0, venue="binance", margins=m_geo,
                geopolitical_assessment=elev_geo, now_ts=now_ts, allow_disk_cache=True,
            )
        assert not any(f["guard"] == "GLLM3" for f in p_abs["flags"])

        # A7: DefiLlama-only refresh when both core feeds fail must NOT stamp eval as fresh or pin stale unconfirmed_btc forever
        stale_t = now_ts + 3 * 86400.0
        stale_unconf_doc = {
            "schema_version": "1.0",
            "collected_ts": now_ts,
            "asset": "BTC",
            "wallets": [{"address": "W1", "category": "satoshi_whale", "unconfirmed_btc": -100.0, "ts": now_ts}],
            "movements_24h": [],
            "exchange_flows_daily": [],
            "stablecoin_liquidity": {"total_stablecoin_usd": 280e9, "stable_d24h_usd": 0.0, "stable_d7d_usd": 0.0},
            "mempool": {"fastest_fee_sat_vb": 5},
        }
        ev_stale_unconf = OnChainFlowEvaluator.evaluate(stale_unconf_doc, cfg, now_ts=stale_t)
        assert ev_stale_unconf.is_stale is True
        assert ev_stale_unconf.whale_state == "CLEAR"
        dec_stale_u = OnChainFlowGuard(max_stale_sec=cfg.max_stale_sec).check("BTCUSDC", "BUY", snapshot=ev_stale_unconf, now=stale_t)
        assert dec_stale_u.allowed is True and dec_stale_u.suggested_scale == 1.0

        # A9: G_QLIMIT2 sub-guard bypass (parabolic_surge) must NOT suppress Weibull exhaustion in guard_probe_collector
        m_ql = dict(
            m_enf2,
            internal_guard_mode="enforce",
            weibull_exhaustion_policy="downscale",
            weibull_p90_days=5.0,
            weibull_exhausted_scale=0.25,
        )
        p_weib = probe_deterministic_guards(
            "BTCUSDC", "BUY", 47000.0, venue="binance", margins=m_ql,
            price_info={"long_trend_hours": 240.0, "long_trend_dir": "UP", "weibull_p90_d": 5.0},
            now_ts=now_ts, allow_disk_cache=False, bypass_guards={"parabolic_surge"},
        )
        assert p_weib["overall"] == "SCALE" and abs(p_weib["suggested_scale"] - 0.25) < 1e-6
        assert [f["guard"] for f in p_weib["flags"]] == ["G_QLIMIT2:weibull"]
