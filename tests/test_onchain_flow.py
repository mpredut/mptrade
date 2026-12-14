"""Unit & integration tests for native mptrade Bitcoin On-Chain Flow Intelligence (GI_ONCHAIN)."""
from __future__ import annotations

from datetime import datetime, timezone
import tempfile
from unittest.mock import patch

import external_order_guard
from guard_hierarchy import GUARD_REGISTRY, IntelligenceGuard
from intelligence.external.collectors import onchain_flow_collector as ofc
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
from tests.conftest import make_test_margins

NOW_TS = 1796670000.0
ELEVATED_NF, HIGH_NF = 5000.0, 22000.0  # last-3-day netflow giving z ~ +1.49 and z ~ +2.93 on the synthetic series


def _synthetic_daily_flows(
    days: int = 35,
    *,
    tail_nf: float | None = None,
    outlier_last: bool = False,
    end_ts: float = NOW_TS,
) -> list[dict]:
    rows = []
    for i in range(days):
        nf = ((i % 7) - 3) * 1500.0
        if tail_nf is not None and i >= days - 3:
            nf = tail_nf
        day_ts = end_ts - (days - i) * 86400.0
        rows.append({
            "date_utc": datetime.fromtimestamp(day_ts, tz=timezone.utc).strftime("%Y-%m-%d"),
            "source": "coinmetrics",
            "inflow_btc": 25000.0 + max(0.0, nf),
            "outflow_btc": 25000.0 + max(0.0, -nf),
            "netflow_btc": nf,
            "mvrv": 1.2,
            "price_usd": 55000.0,
            "is_anomaly_outlier": False,
        })
    if outlier_last:
        rows[-1]["netflow_btc"] = -350000.0
        rows[-1]["is_anomaly_outlier"] = True
    return rows


def _collect_doc(flows: list[dict], now_ts: float = NOW_TS, *, stable_d7d_usd: float = 0.0, stable_age_sec: float = 600.0) -> dict:
    return {
        "schema_version": "1.0",
        "collected_ts": now_ts,
        "asset": "BTC",
        "exchange_flows_daily": flows,
        "stablecoin_liquidity": {
            "ts": now_ts - stable_age_sec,
            "total_stablecoin_usd": 280e9,
            "stable_d24h_usd": 0.0,
            "stable_d7d_usd": stable_d7d_usd,
        },
        "feed_telemetry": [{"feed_name": "coinmetrics_flows", "status": "ok"}],
    }


def _evaluate(flows: list[dict], now_ts: float = NOW_TS, **stable) -> OnChainFlowEvalSnapshot:
    return OnChainFlowEvaluator.evaluate(_collect_doc(flows, now_ts, **stable), load_onchain_flow_ssot_config(), now_ts=now_ts)


def _enforce_margins(**overrides) -> dict:
    """GI_ONCHAIN alone in enforce with distinct tier scales, independent of the live order_guard.conf values."""
    return make_test_margins(**{
        "disable_external_pillars": True,
        "intelligence_guards_mode": "enforce",
        "external_guard_mode": "enforce",
        "onchain_flow_guard_mode": "enforce",
        "onchain_inflow_elevated_scale": 0.50,
        "onchain_inflow_high_scale": 0.25,
        "shadow_notify": 0,
        **overrides,
    })


def test_ssot_config_and_guard_registry():
    cfg = load_onchain_flow_ssot_config()
    assert cfg.interval_sec == 600.0
    assert cfg.max_stale_sec == 1800.0
    assert make_test_margins()["onchain_value_zone_mvrv"] == 1.0
    assert "GI_ONCHAIN" in GUARD_REGISTRY
    assert isinstance(GUARD_REGISTRY["GI_ONCHAIN"], IntelligenceGuard)


def test_pure_evaluator_tiers_guard_scales_and_partial_rows():
    ev_clear, ev_elev, ev_high = (_evaluate(_synthetic_daily_flows(tail_nf=nf)) for nf in (None, ELEVATED_NF, HIGH_NF))
    assert ev_high == _evaluate(_synthetic_daily_flows(tail_nf=HIGH_NF))
    assert [e.exchange_flow_state for e in (ev_clear, ev_elev, ev_high)] == ["NEUTRAL", "ELEVATED", "HIGH"]
    assert set(ev_high.pillars) == {"exchange_flow", "stablecoin_liquidity", "onchain_context"}

    # The guard only ever scales a BUY down, per tier; SELL exits are never restricted
    guard = OnChainFlowGuard(inflow_elevated_scale=0.50, inflow_high_scale=0.25)
    dec_clear, dec_elev, dec_high = (guard.check("BTCUSDC", "BUY", snapshot=e, now=NOW_TS) for e in (ev_clear, ev_elev, ev_high))
    assert dec_clear.allowed and dec_clear.brake_action == BrakeAction.NONE and dec_clear.suggested_scale == 1.0
    assert dec_elev.allowed and dec_elev.brake_action == BrakeAction.DOWNSCALE_QTY and dec_elev.suggested_scale == 0.50
    assert dec_elev.reason == f"elevated_btc_exchange_net_inflow (z={ev_elev.exchange_flow_zscore:+.2f})"
    assert dec_high.allowed and dec_high.brake_action == BrakeAction.DOWNSCALE_QTY and dec_high.suggested_scale == 0.25
    assert dec_high.reason.startswith("high_btc_exchange_net_inflow")
    assert guard.check("BTCUSDC", "SELL", snapshot=ev_high, now=NOW_TS).reason == "sell_exit_unrestricted"
    # The configured z thresholds govern; the state label is only read when the z-score is absent
    assert OnChainFlowGuard(inflow_elevated_z=3.0, inflow_high_z=4.0).check("BTCUSDC", "BUY", snapshot=ev_high, now=NOW_TS).suggested_scale == 1.0
    by_label = {s: guard.check("BTCUSDC", "BUY", snapshot={"ts": NOW_TS, "exchange_flow_state": s}, now=NOW_TS) for s in ("HIGH", "ELEVATED", "NEUTRAL")}
    assert [by_label[s].suggested_scale for s in ("HIGH", "ELEVATED", "NEUTRAL")] == [0.25, 0.50, 1.0]
    assert by_label["HIGH"].reason == "high_btc_exchange_net_inflow"

    # An outlier day is excluded from the z-score and flagged
    assert any("exchange_flow_outlier_excluded" in f for f in _evaluate(_synthetic_daily_flows(outlier_last=True)).flags)

    # Until CoinMetrics publishes a day (~02:30 UTC) its row carries only a price: MVRV and z keep the last full row
    price_only = {"date_utc": "2026-12-08", "netflow_btc": None, "mvrv": None, "price_usd": 55100.0}
    ev_partial = _evaluate([*_synthetic_daily_flows(tail_nf=HIGH_NF), price_only])
    assert ev_partial.pillars["onchain_context"] == ev_high.pillars["onchain_context"]
    assert ev_partial.exchange_flow_zscore == ev_high.exchange_flow_zscore and ev_partial.btc_price_usd == 55100.0


def test_stablecoin_supply_leg_scales_buy_only_while_the_supply_shrinks(tmp_path):
    """Second leg: a total stablecoin supply that shrank over 7 days sizes a BUY down; anything else leaves it alone."""
    from intelligence.sentiment.collectors.guard_probe_collector import probe_deterministic_guards

    flows = _synthetic_daily_flows()
    ev_shrink, ev_grow, ev_flat = (_evaluate(flows, stable_d7d_usd=d7) for d7 in (-1.4e9, 1.4e9, 0.0))
    assert ev_shrink.stablecoin_d7d_pct == -0.5 and ev_grow.stablecoin_d7d_pct == 0.5 and ev_flat.stablecoin_d7d_pct == 0.0
    assert OnChainFlowEvalSnapshot.from_dict(ev_shrink.to_dict()).stablecoin_d7d_pct == -0.5
    # A shrink that rounds to zero at the two decimals shown is no shrink for the guard either
    ev_tiny = _evaluate(flows, stable_d7d_usd=-1.0e7)
    assert ev_tiny.stablecoin_d7d_pct == 0.0 and format_onchain_flow_summary_line(ev_tiny.to_dict()).endswith("stablecoin_supply_7d=+0.00%")
    assert OnChainFlowGuard(stable_shrink_pct=0.0).check("BTCUSDC", "BUY", snapshot=ev_tiny, now=NOW_TS).suggested_scale == 1.0

    guard = OnChainFlowGuard(inflow_elevated_scale=0.50, inflow_high_scale=0.25, stable_shrink_pct=0.0, stable_shrink_scale=0.40)
    dec = guard.check("BTCUSDC", "BUY", snapshot=ev_shrink, now=NOW_TS)
    assert dec.allowed and dec.brake_action == BrakeAction.DOWNSCALE_QTY and dec.suggested_scale == 0.40
    assert dec.reason == "stablecoin_supply_shrinking (7d=-0.50%)"
    assert guard.check("BTCUSDC", "SELL", snapshot=ev_shrink, now=NOW_TS).reason == "sell_exit_unrestricted"
    for ev in (ev_grow, ev_flat):
        assert guard.check("BTCUSDC", "BUY", snapshot=ev, now=NOW_TS).suggested_scale == 1.0
    # The threshold is the configured percent; without one the leg is off
    assert OnChainFlowGuard(stable_shrink_pct=-1.0).check("BTCUSDC", "BUY", snapshot=ev_shrink, now=NOW_TS).suggested_scale == 1.0
    assert OnChainFlowGuard().check("BTCUSDC", "BUY", snapshot=ev_shrink, now=NOW_TS).suggested_scale == 1.0

    # With an inflow tier active as well, the strictest scale sizes the order and names its own reason
    ev_both_high, ev_both_elev = (_evaluate(_synthetic_daily_flows(tail_nf=nf), stable_d7d_usd=-1.4e9) for nf in (HIGH_NF, ELEVATED_NF))
    dec_high, dec_elev = (guard.check("BTCUSDC", "BUY", snapshot=e, now=NOW_TS) for e in (ev_both_high, ev_both_elev))
    assert dec_high.suggested_scale == 0.25 and dec_high.reason.startswith("high_btc_exchange_net_inflow")
    assert dec_elev.suggested_scale == 0.40 and dec_elev.reason.startswith("stablecoin_supply_shrinking")

    # A reading the collector could not refresh for more than 72h, or one without a timestamp, is dropped (fail-open)
    ev_stalled = _evaluate(flows, stable_d7d_usd=-1.4e9, stable_age_sec=73 * 3600.0)
    doc_no_ts = _collect_doc(flows, stable_d7d_usd=-1.4e9)
    del doc_no_ts["stablecoin_liquidity"]["ts"]
    ev_no_ts = OnChainFlowEvaluator.evaluate(doc_no_ts, load_onchain_flow_ssot_config(), now_ts=NOW_TS)
    for ev in (ev_stalled, ev_no_ts):
        assert ev.stablecoin_d7d_pct is None and guard.check("BTCUSDC", "BUY", snapshot=ev, now=NOW_TS).suggested_scale == 1.0

    # order_guard.conf wires the leg into the order path and the AI guard probe; the prompt line shows the reading
    col = OnChainFlowCollector(start_sync=False, cachedb_dir=str(tmp_path))
    atomic_write_json(col.eval_path, ev_shrink.to_dict())
    margins = _enforce_margins(onchain_stable_shrink_pct=0.0, onchain_stable_shrink_scale=0.40)
    with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col):
        allowed, reason, scale = external_order_guard.check_external_order_guards("ARBUSDC", "BUY", 0.5, margins=margins, now=NOW_TS)
        assert allowed is True and abs(scale - 0.40) < 1e-6 and reason.startswith("stablecoin_supply_shrinking")
        assert external_order_guard.check_external_order_guards("ARBUSDC", "SELL", 0.5, margins=margins, now=NOW_TS)[2] == 1.0
        off = _enforce_margins(onchain_stable_shrink_pct=-100.0)
        assert external_order_guard.check_external_order_guards("ARBUSDC", "BUY", 0.5, margins=off, now=NOW_TS)[2] == 1.0
    probe = probe_deterministic_guards(
        "ARBUSDC", "BUY", 0.5, venue="binance", margins=margins, onchain_snapshot=ev_shrink, now_ts=NOW_TS, allow_disk_cache=False
    )
    assert probe["overall"] == "SCALE" and abs(probe["suggested_scale"] - 0.40) < 1e-6
    assert format_onchain_flow_summary_line(ev_shrink.to_dict()).endswith(" | MVRV=1.20 | stablecoin_supply_7d=-0.50%")
    assert make_test_margins()["onchain_stable_shrink_scale"] == 0.50 and make_test_margins()["onchain_stable_shrink_pct"] == 0.0


def test_value_zone_lifts_both_brakes_while_btc_mvrv_is_below_the_threshold(tmp_path):
    """BTC MVRV under onchain_value_zone_mvrv: neither the inflow tier nor the stablecoin leg sizes a BUY."""
    flows = _synthetic_daily_flows(tail_nf=HIGH_NF)
    low_flows = [{**r, "mvrv": 0.94} for r in flows]
    ev_norm, ev_low = (_evaluate(f, stable_d7d_usd=-1.4e9) for f in (flows, low_flows))
    assert ev_norm.mvrv == 1.2 and ev_low.mvrv == 0.94 and OnChainFlowEvalSnapshot.from_dict(ev_low.to_dict()) == ev_low
    legs = {"inflow_elevated_scale": 0.50, "inflow_high_scale": 0.25, "stable_shrink_pct": 0.0, "stable_shrink_scale": 0.40}
    guard = OnChainFlowGuard(value_zone_mvrv=1.0, **legs)
    dec = guard.check("BTCUSDC", "BUY", snapshot=ev_low, now=NOW_TS)
    assert dec.allowed and dec.brake_action == BrakeAction.NONE and dec.suggested_scale == 1.0
    assert dec.reason.startswith("onchain_value_zone (mvrv=0.94; waived: high_btc_exchange_net_inflow")
    assert guard.check("BTCUSDC", "BUY", snapshot=ev_norm, now=NOW_TS).suggested_scale == 0.25
    # With nothing to waive the guard answers as before; at the threshold itself the brakes stay
    assert guard.check("BTCUSDC", "BUY", snapshot=_evaluate([{**r, "mvrv": 0.94} for r in _synthetic_daily_flows()]), now=NOW_TS).reason.startswith("onchain_clear")
    assert guard.check("BTCUSDC", "BUY", snapshot=_evaluate([{**r, "mvrv": 1.0} for r in flows]), now=NOW_TS).suggested_scale == 0.25
    # Off without a threshold or at 0
    for off in (OnChainFlowGuard(**legs), OnChainFlowGuard(value_zone_mvrv=0.0, **legs)):
        assert off.check("BTCUSDC", "BUY", snapshot=ev_low, now=NOW_TS).suggested_scale == 0.25
    # An MVRV last published more than 72h ago is dropped, and the brakes act again
    old_mvrv = [{**r, "mvrv": None} if i >= len(low_flows) - 5 else r for i, r in enumerate(low_flows)]
    ev_old = _evaluate(old_mvrv, stable_d7d_usd=-1.4e9)
    assert ev_old.mvrv is None and guard.check("BTCUSDC", "BUY", snapshot=ev_old, now=NOW_TS).suggested_scale == 0.25

    # order_guard.conf carries the threshold into the order path
    col = OnChainFlowCollector(start_sync=False, cachedb_dir=str(tmp_path))
    atomic_write_json(col.eval_path, ev_low.to_dict())
    with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col):
        for zone, expected in ((1.0, 1.0), (0.0, 0.25)):
            margins = _enforce_margins(onchain_stable_shrink_pct=0.0, onchain_value_zone_mvrv=zone)
            scale = external_order_guard.check_external_order_guards("ARBUSDC", "BUY", 0.5, margins=margins, now=NOW_TS)[2]
            assert abs(scale - expected) < 1e-6


def test_external_order_guard_wiring_shadow_and_enforce():
    flows = _synthetic_daily_flows(tail_nf=HIGH_NF)
    ev_high = _evaluate(flows)

    with tempfile.TemporaryDirectory() as tmp:
        col = OnChainFlowCollector(start_sync=False, cachedb_dir=tmp)
        atomic_write_json(col.eval_path, ev_high.to_dict())

        # Passive read roundtrip + the one-line summary the AI prompts show
        loaded = col.fetch("BTCUSDC", now=NOW_TS, allow_network=False)
        assert isinstance(loaded, OnChainFlowEvalSnapshot)
        assert format_onchain_flow_summary_line(loaded.to_dict()) == (
            f"exch_netflow_3d=+66.0K BTC (z={ev_high.exchange_flow_zscore:+.2f} HIGH, as_of={flows[-1]['date_utc']}) | MVRV=1.20"
            " | stablecoin_supply_7d=+0.00%"
        )
        assert format_onchain_flow_summary_line({}) == "" and format_onchain_flow_summary_line(None) == ""

        with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col):
            # Shadow mode allows full scale (1.0)
            allowed, _reason, scale = external_order_guard.check_external_order_guards(
                "BTCUSDC", "BUY", 47000.0, margins=_enforce_margins(onchain_flow_guard_mode="shadow"), now=NOW_TS
            )
            assert allowed is True and scale == 1.0

            # Enforce mode downscales BUY to onchain_inflow_high_scale, SELL stays 1.0
            allowed_e, reason_e, scale_e = external_order_guard.check_external_order_guards(
                "BTCUSDC", "BUY", 47000.0, margins=_enforce_margins(), now=NOW_TS
            )
            assert allowed_e is True and abs(scale_e - 0.25) < 1e-6
            assert "high_btc_exchange_net_inflow" in reason_e

            allowed_s, _reason_s, scale_s = external_order_guard.check_external_order_guards(
                "BTCUSDC", "SELL", 47000.0, margins=_enforce_margins(), now=NOW_TS
            )
            assert allowed_s is True and scale_s == 1.0


def test_collector_publishes_every_run_and_keeps_rows_when_a_feed_fails(tmp_path):
    """A failed feed keeps its previous payload and the evaluation is still republished fresh."""
    cfg = load_onchain_flow_ssot_config()
    cm_rows = [
        {
            "time": f"{r['date_utc']}T00:00:00.000000000Z",
            "FlowInExNtv": str(r["inflow_btc"]),
            "FlowOutExNtv": str(r["outflow_btc"]),
            "CapMVRVCur": "1.2",
            "PriceUSD": "55000",
        }
        for r in _synthetic_daily_flows(tail_nf=HIGH_NF)
    ]
    stable = {"peggedAssets": [{"pegType": "peggedUSD", "symbol": "USDT", "circulating": {"peggedUSD": 170e9},
                                "circulatingPrevDay": {"peggedUSD": 169e9}, "circulatingPrevWeek": {"peggedUSD": 168e9}}]}
    coinmetrics_down = {"flag": False}

    def _fake_fetch(url, timeout=None):
        if url.startswith(cfg.coinmetrics_asset_metrics_url):
            if coinmetrics_down["flag"]:
                raise RuntimeError("429 Too Many Requests")
            return {"data": cm_rows}
        return stable

    col = OnChainFlowCollector(start_sync=False, cachedb_dir=str(tmp_path))
    with patch.object(ofc, "fetch_public_json", side_effect=_fake_fetch):
        doc1, ev1 = col.run_once(now_ts=NOW_TS)
        assert [t["status"] for t in doc1["feed_telemetry"]] == ["ok", "ok"]
        assert set(doc1) == {"schema_version", "collected_ts", "collected_utc", "asset", "exchange_flows_daily", "stablecoin_liquidity", "feed_telemetry"}
        assert len(doc1["exchange_flows_daily"]) == 35 and doc1["exchange_flows_daily"][-1]["netflow_btc"] == HIGH_NF
        assert ev1.exchange_flow_state == "HIGH" and doc1["stablecoin_liquidity"]["stable_d24h_usd"] == 1e9

        coinmetrics_down["flag"] = True
        doc2, ev2 = col.run_once(now_ts=NOW_TS + 600.0)
    assert {t["feed_name"]: t["status"] for t in doc2["feed_telemetry"]} == {"coinmetrics_flows": "error", "defillama_stablecoins": "ok"}
    assert doc2["exchange_flows_daily"] == doc1["exchange_flows_daily"] and doc2["collected_ts"] == NOW_TS + 600.0
    assert ev2.exchange_flow_zscore == ev1.exchange_flow_zscore and ev2.ts == NOW_TS + 600.0
    assert col.fetch(now=NOW_TS + 900.0).exchange_flow_state == "HIGH"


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

    sample_doc = _collect_doc(_synthetic_daily_flows(tail_nf=HIGH_NF))
    sample_eval = _evaluate(sample_doc["exchange_flows_daily"])
    calls = {"n": 0}

    def _fake_run_once(*, now_ts=None):
        calls["n"] += 1
        atomic_write_json(gtc.onchain_flow_collector.eval_path, sample_eval.to_dict())
        return sample_doc, sample_eval

    with patch.object(gtc.onchain_flow_collector, "run_once", side_effect=_fake_run_once):
        assert gtc.update_onchain_flow(force=False, now=NOW_TS) is True
        assert calls["n"] == 1
        # Fresh guard skips redundant network refresh within cadence window when force=False
        assert gtc.update_onchain_flow(force=False, now=NOW_TS + 30.0) is True
        assert calls["n"] == 1
        # Explicit force=True bypasses fresh guard
        assert gtc.update_onchain_flow(force=True, now=NOW_TS + 30.0) is True
        assert calls["n"] == 2
        # A run whose exchange-flow feed failed reports False so the step retries early
        sample_doc["feed_telemetry"] = [{"feed_name": "coinmetrics_flows", "status": "error"}]
        assert gtc.update_onchain_flow(force=True, now=NOW_TS + 60.0) is False


def test_guard_probe_parity_equity_skip_and_stale_fail_open(tmp_path):
    """GI_ONCHAIN matches order_guard 1:1 in guard_probe_collector, skips equities, and fails open when stale."""
    from intelligence.sentiment.collectors.guard_probe_collector import (
        format_guard_advisory_line,
        probe_deterministic_guards,
        summarize_symbol_guard_advisories,
    )

    high_snap = _evaluate(_synthetic_daily_flows(tail_nf=HIGH_NF))
    clear_snap = _evaluate(_synthetic_daily_flows())
    margins_enf = _enforce_margins()

    def _probe(symbol, side, price, venue, snap, **kw):
        return probe_deterministic_guards(
            symbol, side, price, venue=venue, margins=kw.pop("margins", margins_enf),
            onchain_snapshot=snap, now_ts=NOW_TS, allow_disk_cache=False, **kw,
        )

    # 1. Clear on-chain state -> zero flags (0 noise)
    p_clear = _probe("BTCUSDC", "BUY", 47000.0, "binance", clear_snap)
    assert p_clear["overall"] == "OK" and p_clear["flags"] == [] and p_clear["suggested_scale"] == 1.0

    # 2. High inflow on crypto BUY -> SCALE(0.25x):GI_ONCHAIN; SELL & equities stay clean
    p_high = _probe("BTCUSDC", "BUY", 47000.0, "binance", high_snap)
    assert p_high["overall"] == "SCALE" and abs(p_high["suggested_scale"] - 0.25) < 1e-6
    assert [f["guard"] for f in p_high["flags"]] == ["GI_ONCHAIN"]
    for sym, side, px, venue in (("BTCUSDC", "SELL", 47000.0, "binance"), ("NVDA_US_EQ", "BUY", 150.0, "t212")):
        p_skip = _probe(sym, side, px, venue, high_snap)
        assert p_skip["overall"] == "OK" and p_skip["flags"] == []

    # 3. Shadow mode and an explicit bypass emit no flag
    assert _probe("BTCUSDC", "BUY", 47000.0, "binance", high_snap, margins=_enforce_margins(onchain_flow_guard_mode="shadow"))["flags"] == []
    assert _probe("BTCUSDC", "BUY", 47000.0, "binance", high_snap, bypass_guards={"GI_ONCHAIN"})["flags"] == []

    # 4. summarize_symbol_guard_advisories formats GI_ONCHAIN for flagged crypto BUY only
    adv = summarize_symbol_guard_advisories(
        tradable_positions=[{"venue": "binance", "symbol": "BTCUSDC", "price": 47000.0}],
        prices_and_trends={},
        microstructure={},
        recent_orders={},
        geopolitical_threat=None,
        now_ts=NOW_TS,
        margins=margins_enf,
        scope="crypto",
        onchain_snapshot=high_snap,
    )
    assert len(adv) == 1
    assert "SCALE(0.25x):GI_ONCHAIN" in format_guard_advisory_line(adv[0])

    # 5. external_order_guard skips equities (suffix, tokenized, bare ticker, venue) and fails open on a stale eval
    col = OnChainFlowCollector(start_sync=False, cachedb_dir=str(tmp_path / "cachedb"))
    atomic_write_json(col.eval_path, high_snap.to_dict())
    with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=col):
        for sym, px, venue in (("NVDA_US_EQ", 150.0, ""), ("SPCXxUSD", 120.0, ""), ("NVDA", 150.0, ""), ("AAPL", 200.0, "t212")):
            ok_eq, _rsn_eq, sc_eq = external_order_guard.check_external_order_guards(
                sym, "BUY", px, venue=venue, margins=margins_enf, now=NOW_TS
            )
            assert ok_eq is True and sc_eq == 1.0, sym

        # Stale snapshot (> 1800s old) -> passive fetch returns None -> fail-open (1.0)
        ok_stale, _rsn_stale, sc_stale = external_order_guard.check_external_order_guards(
            "BTCUSDC", "BUY", 47000.0, margins=margins_enf, now=NOW_TS + 3600.0
        )
        assert ok_stale is True and sc_stale == 1.0


def test_freshness_contract_and_stale_daily_series():
    """Every stale shape fails open: old snapshot, marked-stale dict, old collected_ts, stale CoinMetrics series."""
    cfg = load_onchain_flow_ssot_config()
    ev_high = _evaluate(_synthetic_daily_flows(tail_nf=HIGH_NF))
    guard = OnChainFlowGuard(max_stale_sec=cfg.max_stale_sec)
    assert guard.check("BTCUSDC", "BUY", snapshot=ev_high, now=NOW_TS).brake_action == BrakeAction.DOWNSCALE_QTY

    # 1. A 2-day-old snapshot, a dict marked is_stale and a dict with an old collected_ts all fail open
    for snap, now in (
        (ev_high, NOW_TS + 2 * 86400.0),
        ({"is_stale": True, "exchange_flow_zscore": 3.0}, NOW_TS),
        ({"collected_ts": 1000.0, "exchange_flow_zscore": 3.0}, 100000.0),
    ):
        dec = guard.check("BTCUSDC", "BUY", snapshot=snap, now=now)
        assert dec.allowed is True and dec.reason == "stale_onchain_eval_snapshot"

    # 2. A collect doc that is 3 days old evaluates as stale and the guard allows the full size
    ev_old_collect = OnChainFlowEvaluator.evaluate(_collect_doc(_synthetic_daily_flows(tail_nf=HIGH_NF)), cfg, now_ts=NOW_TS + 3 * 86400.0)
    assert ev_old_collect.is_stale is True
    assert guard.check("BTCUSDC", "BUY", snapshot=ev_old_collect, now=NOW_TS + 3 * 86400.0).suggested_scale == 1.0

    # 3. A CoinMetrics series older than 72h stops scaling BUY down; a newer price-only row does not make it fresh
    stale_flows = _synthetic_daily_flows(tail_nf=HIGH_NF, end_ts=NOW_TS - 10 * 86400.0)
    stale_flows += [{**stale_flows[-1], "date_utc": datetime.fromtimestamp(NOW_TS, tz=timezone.utc).strftime("%Y-%m-%d"), "netflow_btc": None}]
    ev_stale_cm = _evaluate(stale_flows)
    assert ev_stale_cm.exchange_flow_zscore is None
    assert any(f.startswith("exchange_flow_series_stale:") for f in ev_stale_cm.flags)
    assert guard.check("BTCUSDC", "BUY", snapshot=ev_stale_cm, now=NOW_TS).suggested_scale == 1.0
    # ... and the prompt line disappears instead of showing an undated MVRV
    assert format_onchain_flow_summary_line(ev_stale_cm.to_dict()) == ""


def test_guard_cache_key_and_probe_sibling_guards():
    """GI_ONCHAIN is part of the intel cache key; GLLM3 absorption and G_QLIMIT2 sub-bypass parity in the probe."""
    from guard_hierarchy import make_intel_cache_key, normalize_bypassed_guards
    from intelligence.sentiment.collectors.guard_probe_collector import probe_deterministic_guards

    # 1. [P0] GI_ONCHAIN included in MarketRegimeContext intel cache key (no bypass/enforce collision)
    k_enf = make_intel_cache_key("BUY", set())
    k_byp = make_intel_cache_key("BUY", normalize_bypassed_guards({"GI_ONCHAIN"}))
    assert k_enf != k_byp and "GI_ONCHAIN" in k_byp[1]

    # 2. GLLM3 market_absorbed parity in guard_probe_collector when allow_disk_cache=True
    m_geo = _enforce_margins(geopolitical_guard_mode="enforce")
    elev_geo = {"ts": NOW_TS - 3600.0, "threat_level": "ELEVATED", "recommended_brake": "DOWNSCALE_50", "risk_score": 0.65}
    with patch(
        "intelligence.sentiment.collectors.guard_probe_collector.is_geopolitical_threat_market_absorbed",
        return_value=True,
    ):
        p_abs = probe_deterministic_guards(
            "BTCUSDC", "BUY", 47000.0, venue="binance", margins=m_geo,
            geopolitical_assessment=elev_geo, now_ts=NOW_TS, allow_disk_cache=True,
        )
    assert not any(f["guard"] == "GLLM3" for f in p_abs["flags"])

    # 3. G_QLIMIT2 sub-guard bypass (parabolic_surge) must NOT suppress Weibull exhaustion in guard_probe_collector
    m_ql = _enforce_margins(
        internal_guard_mode="enforce",
        weibull_exhaustion_policy="downscale",
        weibull_p90_days=5.0,
        weibull_exhausted_scale=0.25,
    )
    p_weib = probe_deterministic_guards(
        "BTCUSDC", "BUY", 47000.0, venue="binance", margins=m_ql,
        price_info={"long_trend_hours": 240.0, "long_trend_dir": "UP", "weibull_p90_d": 5.0},
        now_ts=NOW_TS, allow_disk_cache=False, bypass_guards={"parabolic_surge"},
    )
    assert p_weib["overall"] == "SCALE" and abs(p_weib["suggested_scale"] - 0.25) < 1e-6
    assert [f["guard"] for f in p_weib["flags"]] == ["G_QLIMIT2:weibull"]
