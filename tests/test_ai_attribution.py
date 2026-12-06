"""Unit and CLI tests for standalone multi-venue AI attribution, model_used audit, and override evaluation."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import pytest

from providers.ai_attribution import (
    evaluate_ai_attribution,
    format_ai_attribution_report,
)
from providers.ai_attribution_store import load_and_evaluate_ai_attribution
from verify_tools import ai_attribution_report as attr_cli


def _make_sample_fixture(now_s: float):
    intents = [
        # 1. Binance BTCUSDC BUY -> SELL winning round-trip on gemini-4-neon-high with plan TARGET_HIT + G_PROF override (AI_RIGHT)
        {
            "intent_id": "ai_1_buy",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-high",
            "clamped_notional_usd": 1000.0,
            "invalidation_px": 68000.0,
            "target_px": 71400.0,
            "advisory_guards_overridden": ["G_PROF:VETO(buying above last sell)"],
            "execution_payload": {"orderId": "bn_ai_1", "status": "FILLED", "executedQty": "0.0142857", "avg_fill_price": 70000.0},
        },
        {
            "intent_id": "ai_1_sell",
            "timestamp": now_s - 3600.0,
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-high",
            "clamped_notional_usd": 1020.0,
            "execution_payload": {"orderId": "bn_ai_2", "status": "FILLED", "executedQty": "0.0142857", "avg_fill_price": 71400.0},
        },
        # 2. Hyperliquid HYPEUSDC BUY -> SELL losing round-trip on gemini-4-neon-medium with plan INVALIDATED + GI_WHALE override on BUY (GUARD_RIGHT)
        #    and G_PROF override on defensive SELL exit (MUST NOT falsely blame G_PROF for the entry loss!)
        {
            "intent_id": "ai_2_buy",
            "timestamp": now_s - 5400.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-medium",
            "clamped_notional_usd": 500.0,
            "invalidation_px": 49.0,
            "target_px": 53.0,
            "advisory_guards_overridden": ["GI_WHALE:SCALE(heavy taker selling)"],
            "execution_payload": {"orderId": "hl_ai_1", "status": "FILLED", "executedQty": "10.0", "avg_fill_price": 50.0},
        },
        {
            "intent_id": "ai_2_sell",
            "timestamp": now_s - 1800.0,
            "decision": "SELL",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-medium",
            "clamped_notional_usd": 490.0,
            "advisory_guards_overridden": ["G_PROF:VETO(selling below cost basis)"],
            "execution_payload": {"orderId": "hl_ai_2", "status": "FILLED", "executedQty": "10.0", "avg_fill_price": 49.0},
        },
        # 3. Kraken xStock SPCXxUSD open BUY (0 bps fee, unplanned, claude-sonnet-5-5-medium) -> open MTM gain +2.0%
        {
            "intent_id": "ai_3_buy",
            "timestamp": now_s - 4000.0,
            "decision": "BUY",
            "symbol": "SPCXxUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "claude-sonnet-5-5-medium",
            "clamped_notional_usd": 400.0,
            "execution_payload": {"orderId": "kr_ai_1", "status": "FILLED", "executedQty": "40.0", "avg_fill_price": 10.0},
        },
        # 4. Rejected by 4B-1 negative-EV target guard -> tracked in lifecycle + guard trigger stats, never in PnL
        {
            "intent_id": "ai_4_rej",
            "timestamp": now_s - 900.0,
            "decision": "BUY",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "status": "REJECTED_AI_CIRCUIT_BREAKER",
            "model_used": "gemini-4-neon-medium",
            "circuit_breaker_reason": "ai_negative_ev_target(TAOUSD@kraken:target=200.5, gross=0.25%<min=0.64%, rt_fee=32bps)",
        },
        # 5. Out-of-scope equity intent on T212 (for scope isolation testing)
        {
            "intent_id": "ai_eq_1",
            "timestamp": now_s - 3000.0,
            "decision": "BUY",
            "symbol": "NVDA_US_EQ",
            "venue": "t212",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-high",
            "clamped_notional_usd": 300.0,
            "execution_payload": {"orderId": "t212_ai_1", "status": "FILLED", "executedQty": "2.0", "avg_fill_price": 150.0},
        },
    ]

    # Multi-venue execution_audit JSONL records (including duplicate order_status polls to verify deduplication)
    audit_records = [
        {"ts": now_s - 7200.0, "event": "submit_accepted", "intent_id": "ex_ai_1", "venue": "binance", "symbol": "BTCUSDC", "order_id": "bn_ai_1", "side": "buy", "qty": 0.0142857, "price": 70000.0, "client_order_id": "AI_1"},
        {"ts": now_s - 7195.0, "event": "order_status", "intent_id": "ex_ai_1", "venue": "binance", "symbol": "BTCUSDC", "order_id": "bn_ai_1", "status": "filled", "filled_qty": 0.0142857, "cost": 1000.0, "fee": 1.0},
        {"ts": now_s - 7190.0, "event": "order_status", "intent_id": "ex_ai_1", "venue": "binance", "symbol": "BTCUSDC", "order_id": "bn_ai_1", "status": "filled", "filled_qty": 0.0142857, "cost": 1000.0, "fee": 1.0},
        {"ts": now_s - 3600.0, "event": "submit_accepted", "intent_id": "ex_ai_2", "venue": "binance", "symbol": "BTCUSDC", "order_id": "bn_ai_2", "side": "sell", "qty": 0.0142857, "price": 71400.0, "client_order_id": "AI_2"},
        {"ts": now_s - 3595.0, "event": "order_status", "intent_id": "ex_ai_2", "venue": "binance", "symbol": "BTCUSDC", "order_id": "bn_ai_2", "status": "filled", "filled_qty": 0.0142857, "cost": 1020.0, "fee": 1.0},
        # BOT (tradeall) profitable round-trip on Binance TAOUSDC
        {"ts": now_s - 6000.0, "event": "submit_accepted", "intent_id": "ex_bot_1", "venue": "binance", "symbol": "TAOUSDC", "order_id": "bn_bot_1", "side": "buy", "qty": 5.0, "price": 200.0, "client_order_id": "TA_101"},
        {"ts": now_s - 5995.0, "event": "order_status", "intent_id": "ex_bot_1", "venue": "binance", "symbol": "TAOUSDC", "order_id": "bn_bot_1", "status": "filled", "filled_qty": 5.0, "cost": 1000.0, "fee": 1.0},
        {"ts": now_s - 2000.0, "event": "submit_accepted", "intent_id": "ex_bot_2", "venue": "binance", "symbol": "TAOUSDC", "order_id": "bn_bot_2", "side": "sell", "qty": 5.0, "price": 206.0, "client_order_id": "TA_102"},
        {"ts": now_s - 1995.0, "event": "order_status", "intent_id": "ex_bot_2", "venue": "binance", "symbol": "TAOUSDC", "order_id": "bn_bot_2", "status": "filled", "filled_qty": 5.0, "cost": 1030.0, "fee": 1.0},
        # MANUAL fill on Binance
        {"ts": now_s - 1000.0, "event": "submit_accepted", "intent_id": "ex_mn_1", "venue": "binance", "symbol": "BTCUSDC", "order_id": "bn_mn_1", "side": "buy", "qty": 0.005, "price": 70000.0, "client_order_id": "and_999"},
        {"ts": now_s - 995.0, "event": "order_status", "intent_id": "ex_mn_1", "venue": "binance", "symbol": "BTCUSDC", "order_id": "bn_mn_1", "status": "filled", "filled_qty": 0.005, "cost": 350.0},
    ]

    ts_lbl = datetime.fromtimestamp(now_s - 1200.0, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    stale_ts_lbl = datetime.fromtimestamp(now_s - 7.5 * 86400.0, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    log_lines = [
        f"{stale_ts_lbl} INFO Autonomous AI Supervisor cycle complete: Stale 7.5d entry outside 7d window.",
        f"{ts_lbl} INFO [DELTA GATE] Delta-Gate HOLD carry-forward (quiet_flat); redundant LLM call skipped.",
        f"{ts_lbl} INFO [DELTA GATE] Delta-Gate HOLD carry-forward (quiet_flat); redundant LLM call skipped.",
        f"{ts_lbl} INFO [DELTA GATE] Delta-Gate HOLD carry-forward (quiet_flat); redundant LLM call skipped.",
        f"{ts_lbl} INFO [auto_cryptotrade_executor] Escalating reasoning effort to gemini-4-neon-high for high-signal cycle.",
        f"{ts_lbl} INFO Autonomous AI Supervisor cycle complete: Executed BTCUSDC take profit.",
        f"{ts_lbl} INFO Autonomous AI Supervisor cycle complete: HOLD.",
    ]
    live_prices = {"SPCXxUSD": 10.20, "NVDA_US_EQ": 153.0}
    return intents, audit_records, log_lines, live_prices


def test_ai_attribution_pure_evaluation_and_override_audit():
    """Verify fee-adjusted LIFO PnL, model_used grouping, override accuracy, 4A plan calibration, AI vs BOT, and Delta-Gate stats."""
    now_s = 1_795_300_000.0
    intents, audit_records, log_lines, live_prices = _make_sample_fixture(now_s)

    rep = evaluate_ai_attribution(
        intents,
        now_ts=now_s,
        lookback_days=7.0,
        scope="crypto",
        live_prices=live_prices,
        audit_records=audit_records,
        reconciler_log_lines=log_lines,
        crypto_eval_state={"model_used": "gemini-4-neon-high", "ts": now_s - 300.0},
    )

    # Scope='crypto' excludes NVDA_US_EQ (T212 equity)
    assert rep["ai_intents_total"] == 6
    assert rep["ai_filled_total"] == 5
    assert rep["ai_status_counts"]["EXECUTED_FILLED"] == 5
    assert rep["ai_status_counts"]["REJECTED_AI_CIRCUIT_BREAKER"] == 1
    assert rep["ai_circuit_breaker_triggers"]["ai_negative_ev_target"] == 1

    # Fee-adjusted PnL math:
    # - BTCUSDC Binance: +2.00% gross on $1000 = +$20.00 minus 20bps ($2.00) = +$18.00 net
    # - HYPEUSDC HL: -2.00% gross on $500 (entry basis) = -$10.00 minus 8bps ($0.40) = -$10.40 net
    # - SPCXxUSD Kraken xStock open MTM: +2.00% gross on $400 = +$8.00 minus 0bps ($0.00) = +$8.00 net
    ai_sum = rep["ai_summary"]
    assert ai_sum["closed_trades"] == 2
    assert ai_sum["open_mtm"] == 1
    assert ai_sum["wins"] == 2 and ai_sum["losses"] == 1
    assert ai_sum["realized_gross_usd"] == pytest.approx(10.00, abs=0.05)
    assert ai_sum["realized_net_usd"] == pytest.approx(7.60, abs=0.05)
    assert ai_sum["open_mtm_net_usd"] == pytest.approx(8.00, abs=0.05)
    assert ai_sum["total_net_usd"] == pytest.approx(15.60, abs=0.05)
    assert ai_sum["profit_factor"] == pytest.approx((18.0 + 8.0) / 10.40, abs=0.05)

    # Breakdown by model_used
    by_m = rep["ai_by_model"]
    assert by_m["gemini-4-neon-high"]["realized_net_usd"] == pytest.approx(18.00, abs=0.05)
    assert by_m["gemini-4-neon-medium"]["realized_net_usd"] == pytest.approx(-10.40, abs=0.05)
    assert by_m["claude-sonnet-5-5-medium"]["open_mtm_net_usd"] == pytest.approx(8.00, abs=0.05)

    # Advisory guard override audit: G_PROF scored ONLY on the BTCUSDC BUY entry (AI_RIGHT=1, GUARD_RIGHT=0),
    # NOT falsely blamed for the HYPEUSDC defensive SELL exit!
    ov = rep["advisory_guard_override_audit"]
    assert ov["G_PROF"]["ai_right"] == 1 and ov["G_PROF"]["guard_right"] == 0
    assert ov["G_PROF"]["net_usd"] == pytest.approx(18.00, abs=0.05)
    assert ov["GI_WHALE"]["ai_right"] == 0 and ov["GI_WHALE"]["guard_right"] == 1
    assert ov["GI_WHALE"]["net_usd"] == pytest.approx(-10.40, abs=0.05)

    # 4A Trade Plan Calibration
    plans = rep["trade_plan_calibration"]
    assert plans["planned_filled"] == 2 and plans["unplanned_filled"] == 3
    assert plans["status_counts"]["TARGET_HIT"] == 1
    assert plans["status_counts"]["INVALIDATED"] == 1

    # Multi-venue execution_audit AI vs BOT vs MANUAL (deduplicated polls!)
    actors = rep["execution_audit_ai_vs_bot"]["by_actor"]
    assert actors["AI"]["filled_orders"] == 2 and actors["AI"]["matched_round_trips"] == 1
    assert actors["AI"]["realized_net_usd"] == pytest.approx(18.00, abs=0.05)
    assert actors["BOT"]["filled_orders"] == 2 and actors["BOT"]["matched_round_trips"] == 1
    assert actors["BOT"]["realized_net_usd"] == pytest.approx(28.00, abs=0.05)
    assert actors["MANUAL"]["filled_orders"] == 1
    assert rep["execution_audit_ai_vs_bot"]["by_owner"]["tradeall"]["filled_orders"] == 2

    # Delta-Gate efficiency
    dg = rep["delta_gate_efficiency"]
    assert dg["delta_gate_skips"] == 3
    assert dg["llm_cycles_completed"] == 2
    assert dg["calls_saved_pct"] == pytest.approx(60.0)
    assert dg["high_effort_escalations"] == 1
    assert dg["last_eval_model"] == "gemini-4-neon-high"

    # Equities scope isolates NVDA_US_EQ cleanly
    rep_eq = evaluate_ai_attribution(intents, now_ts=now_s, lookback_days=7.0, scope="equities", live_prices=live_prices)
    assert rep_eq["ai_intents_total"] == 1 and rep_eq["ai_summary"]["open_mtm"] == 1
    assert "t212:NVDA_US_EQ" in rep_eq["ai_by_symbol"]


def test_ai_attribution_guard_lane_audit_scores_each_power_by_the_move_since_the_fill():
    """Filled intents carrying ``guard_lane`` are grouped by lane, side and bot-order replacement and scored
    by the price move since the fill in the order's favor (BUY up, SELL down)."""
    now_s = 1_795_300_000.0

    def _filled(iid, side, px, lane, age_s, **extra):
        return {
            "intent_id": iid, "timestamp": now_s - age_s, "decision": side, "symbol": "BTCUSDC", "venue": "binance",
            "order_type": "MARKET", "status": "EXECUTED", "model_used": "m", "clamped_notional_usd": 500.0,
            "guard_lane": lane,
            "execution_payload": {"orderId": iid, "status": "FILLED", "executedQty": "0.01", "avg_fill_price": px},
            **extra,
        }

    intents = [
        _filled("stop_1", "SELL", 52000.0, "override", 7200.0),                      # price fell to 50000 -> right
        _filled("stop_2", "SELL", 49000.0, "override", 6000.0),                      # price rose to 50000 -> wrong
        _filled("entry_1", "BUY", 49500.0, "guarded", 5000.0),                       # right
        _filled("swap_1", "SELL", 51000.0, "override", 4000.0, replaced_orders=[{"order_id": "bot_1", "price": 50500.0}]),
        _filled("legacy_1", "BUY", 49000.0, None, 3000.0),                           # no lane -> not audited
    ]
    rep = evaluate_ai_attribution(intents, now_ts=now_s, lookback_days=7.0, scope="crypto", live_prices={"BTCUSDC": 50000.0})
    lanes = rep["ai_guard_lane_audit"]
    assert set(lanes) == {"guarded:BUY", "override:SELL", "override:SELL:replaced"}
    assert lanes["override:SELL"] == {"filled": 2, "scored": 2, "right_rate_pct": 50.0, "avg_edge_pct": pytest.approx(0.903, abs=0.01)}
    assert lanes["guarded:BUY"]["right_rate_pct"] == 100.0 and lanes["guarded:BUY"]["avg_edge_pct"] == pytest.approx(1.01, abs=0.01)
    assert lanes["override:SELL:replaced"]["filled"] == 1

    # Without a live price the fills are counted but not scored
    unscored = evaluate_ai_attribution(intents, now_ts=now_s, lookback_days=7.0, scope="crypto")["ai_guard_lane_audit"]
    assert unscored["override:SELL"] == {"filled": 2, "scored": 0, "right_rate_pct": None, "avg_edge_pct": None}

    txt = format_ai_attribution_report(rep)
    assert "-- Guard lanes (price move since the fill, in the order's favor) --" in txt
    assert "override:SELL" in txt and "50.0%" in txt


def test_ai_attribution_workspace_loader_and_cli(tmp_path, capsys):
    """Verify workspace loader and standalone CLI verify_tools/ai_attribution_report.py emit valid JSON and text reports."""
    now_s = datetime.now(timezone.utc).timestamp()
    intents, audit_records, log_lines, live_prices = _make_sample_fixture(now_s)
    day_str = datetime.fromtimestamp(now_s, timezone.utc).strftime("%Y-%m-%d")

    (tmp_path / "cachedb" / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cachedb" / "system").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cachedb" / "prices").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logger" / "execution_audit").mkdir(parents=True, exist_ok=True)

    (tmp_path / "cachedb" / "state" / "autonomous_trade_intents_state.json").write_text(
        json.dumps(intents), encoding="utf-8"
    )
    (tmp_path / "cachedb" / "system" / "auto_cryptotrade_executor_eval.json").write_text(
        json.dumps({"ts": now_s - 60.0, "model_used": "gemini-4-neon-high"}), encoding="utf-8"
    )
    (tmp_path / "cachedb" / "prices" / "cache_current_price.json").write_text(
        json.dumps({"items": {"SPCXxUSD": [[int(now_s * 1000), live_prices["SPCXxUSD"]]], "NVDA_US_EQ": live_prices["NVDA_US_EQ"]}}),
        encoding="utf-8",
    )
    (tmp_path / "logger" / "execution_audit" / f"execution_audit_{day_str}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in audit_records) + "\n", encoding="utf-8"
    )
    (tmp_path / "logger" / f"autonomous_ai_reconciler_{day_str}.log").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )

    loaded = load_and_evaluate_ai_attribution(str(tmp_path), lookback_days=7.0, scope="all", now_ts=now_s)
    assert loaded["ai_intents_total"] == 7
    txt = format_ai_attribution_report(loaded)
    assert "MPTrade AI Attribution & Audit Report" in txt
    assert "gemini-4-neon-high" in txt
    assert "Advisory Guard Override Audit" in txt
    assert "Multi-Venue Execution Audit (AI vs BOT vs MANUAL)" in txt
    assert "Delta-Gate Efficiency" in txt

    # CLI --json mode emits strict JSON stdout
    rc_json = attr_cli.main(["--workspace", str(tmp_path), "--days", "7", "--scope", "crypto", "--json"])
    assert rc_json == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["scope"] == "crypto"
    assert cli_payload["ai_summary"]["closed_trades"] == 2
    assert cli_payload["delta_gate_efficiency"]["delta_gate_skips"] == 3

    # CLI default text mode emits formatted table and --out-json atomically persists status JSON
    out_json_path = tmp_path / "cachedb" / "system" / "ai_attribution_status.json"
    rc_txt = attr_cli.main(["--workspace", str(tmp_path), "--days", "7", "--out-json", str(out_json_path)])
    assert rc_txt == 0
    cli_out = capsys.readouterr().out
    assert "=== MPTrade AI Attribution & Audit Report" in cli_out
    assert out_json_path.is_file()
    persisted = json.loads(out_json_path.read_text(encoding="utf-8"))
    assert persisted["ai_intents_total"] == 7

    # Persisted live Binance BNB discount fee (7.5 bps maker = 15 bps RT) and LIMIT execution quality metrics
    from cachepaths import resolve_cache_subdomain

    assert resolve_cache_subdomain("ai_attribution_status.json") == "llm"
    assert resolve_cache_subdomain("ai_attribution_30d.json") == "llm"
    intents_with_lim = [
        {
            **intents[0],
            "limit_price": 70000.0,
            "reference_price": 70350.0,  # filled 50 bps better than arrival spot (-50 bps shortfall)
        },
        *intents[1:],
    ]
    (tmp_path / "cachedb" / "state" / "autonomous_trade_intents_state.json").write_text(
        json.dumps(intents_with_lim), encoding="utf-8"
    )
    (tmp_path / "cachedb" / "state" / "venue_fee_maintenance_state.json").write_text(
        json.dumps({
            "schema_version": 1,
            "ts": now_s - 60.0,
            "state_max_age_sec": 43200.0,
            "venues": {
                "binance": {
                    "ts": now_s - 60.0,
                    "fee_spec": {
                        "fee_tier": "VIP0_BNB25",
                        "maker_fee_bps": 7.5,
                        "taker_fee_bps": 7.5,
                    },
                }
            },
        }),
        encoding="utf-8",
    )
    loaded_bnb = load_and_evaluate_ai_attribution(str(tmp_path), lookback_days=7.0, scope="crypto", now_ts=now_s)
    # BTCUSDC $1000 RT with 15 bps BNB fee = $1.50 fee -> $18.50 net (instead of $18.00 at static 20 bps)
    assert loaded_bnb["ai_by_symbol"]["binance:BTCUSDC"]["realized_net_usd"] == pytest.approx(18.50, abs=0.05)
    assert loaded_bnb["execution_quality"]["limit_filled"] == 5
    assert loaded_bnb["execution_quality"]["avg_limit_slippage_bps"] == pytest.approx(0.0, abs=0.05)
    assert loaded_bnb["execution_quality"]["avg_arrival_shortfall_bps"] == pytest.approx(-49.75, abs=0.5)
    assert "Execution Quality: LIMIT(" in format_ai_attribution_report(loaded_bnb)


def test_execution_audit_monotonic_merge_never_downgrades_fill_on_out_of_order_records():
    """Verify out-of-order submit_accepted record linked by intent_id cannot overwrite an already-merged fill record."""
    now_s = 1_795_000_000.0
    audit_recs = [
        # Pre-oid record created first under intent:i1 (not filled)
        {
            "ts": now_s - 120.0,
            "event": "order_submitted",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "intent_id": "i1",
            "side": "BUY",
            "client_order_id": "AI_i1",
        },
        # Filled record arrives under real order_id without intent_id
        {
            "ts": now_s - 60.0,
            "event": "order_filled",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "order_id": "ord_999",
            "side": "BUY",
            "filled_qty": 0.01,
            "price": 70000.0,
            "cost": 700.0,
            "client_order_id": "AI_i1",
        },
        # Late non-fill status update linking intent_id + order_id must NOT overwrite is_fill / filled_qty / cost
        {
            "ts": now_s - 30.0,
            "event": "status_checked",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "order_id": "ord_999",
            "intent_id": "i1",
            "side": "BUY",
            "client_order_id": "AI_i1",
        },
    ]
    rep = evaluate_ai_attribution([], now_ts=now_s, lookback_days=7.0, audit_records=audit_recs)
    ai_actor = rep["execution_audit_ai_vs_bot"]["by_actor"].get("AI")
    assert ai_actor is not None
    assert ai_actor["filled_orders"] == 1
    assert ai_actor["buy_notional_usd"] == pytest.approx(700.0)


def test_ai_attribution_symmetric_sell_trade_plan_calibration():
    """Verify unmatched planned SELL trims are scored in trade_plan_calibration without distorting spot ai_summary."""
    now_s = 1_795_300_000.0
    intents = [
        # Planned SELL hitting lower re-buy target ($184.20) -> TARGET_HIT, positive MTM avoided drawdown
        {
            "intent_id": "ai_sell_hit",
            "timestamp": now_s - 3600.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-medium",
            "clamped_notional_usd": 600.0,
            "invalidation_px": 191.5,
            "target_px": 184.2,
            "execution_payload": {"orderId": "bn_s1", "status": "FILLED", "executedQty": "3.2", "avg_fill_price": 187.5},
        },
        # Planned SELL invalidated by breakout above invalidation_px ($66.40) -> INVALIDATED, negative MTM edge
        {
            "intent_id": "ai_sell_inv",
            "timestamp": now_s - 2400.0,
            "decision": "SELL",
            "symbol": "HYPEUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-high",
            "clamped_notional_usd": 500.0,
            "invalidation_px": 66.4,
            "target_px": 64.2,
            "execution_payload": {"orderId": "kr_s1", "status": "FILLED", "executedQty": "7.6", "avg_fill_price": 65.45},
        },
        # Planned SELL without live price -> counted as ACTIVE
        {
            "intent_id": "ai_sell_act",
            "timestamp": now_s - 1800.0,
            "decision": "SELL",
            "symbol": "ADAUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "model_used": "gemini-4-neon-medium",
            "clamped_notional_usd": 300.0,
            "invalidation_px": 0.16,
            "target_px": 0.14,
            "execution_payload": {"orderId": "kr_s2", "status": "FILLED", "executedQty": "2000.0", "avg_fill_price": 0.15},
        },
    ]
    rep = evaluate_ai_attribution(
        intents,
        now_ts=now_s,
        lookback_days=7.0,
        scope="crypto",
        live_prices={"TAOUSDC": 183.0, "HYPEUSD": 67.0},
    )
    # Spot ai_summary and directional trade_plan_calibration exclude unmatched spot-only cash SELL exits
    assert rep["ai_summary"]["scored"] == 0
    plans = rep["trade_plan_calibration"]
    assert plans["planned_filled"] == 0
    assert plans["status_counts"] == {"TARGET_HIT": 0, "INVALIDATED": 0, "ACTIVE": 0, "CLOSED_EARLY": 0}
    p_perf = plans["planned_performance"]
    assert p_perf["scored"] == 0
    assert p_perf["closed_trades"] == 0
    assert p_perf["open_mtm"] == 0


def test_delta_gate_log_summary_tracks_wake_reasons():
    """Verify summarize_delta_gate_logs and format_ai_attribution_report surface Delta-Gate wake reasons."""
    from providers.ai_attribution import summarize_delta_gate_logs

    logs = [
        "2026-11-20 12:00:01 [INFO] [DELTA GATE] Delta-Gate HOLD carry-forward (quiet_flat); redundant LLM call skipped.",
        "2026-11-20 12:06:01 [INFO] [DELTA GATE] Wake LLM (price_move(HYPEUSDC:0.82%>=0.60%), high_effort=False).",
        "2026-11-20 12:06:15 [INFO] Autonomous AI Supervisor cycle complete: HOLD",
        "2026-11-20 12:12:01 [INFO] [DELTA GATE] Wake LLM (open_orders_changed, high_effort=False).",
        "2026-11-20 12:12:14 [INFO] Autonomous AI Supervisor cycle complete: HOLD",
        "2026-11-20 12:18:01 [INFO] [DELTA GATE] Wake LLM (price_move(BTCUSDC:0.50%>=0.35%), high_effort=False).",
        "2026-11-20 12:18:16 [INFO] Autonomous AI Supervisor cycle complete: HOLD",
    ]
    dg = summarize_delta_gate_logs(logs)
    assert dg["delta_gate_skips"] == 1
    assert dg["llm_cycles_completed"] == 3
    assert dg["wake_reasons"] == {"price_move": 2, "open_orders_changed": 1}

    rep = evaluate_ai_attribution([], now_ts=1_795_300_000.0, reconciler_log_lines=logs)
    rendered = format_ai_attribution_report(rep)
    assert "Wake reasons: price_move=2, open_orders_changed=1" in rendered


def test_faza4_prep_shared_ssot_primitives(monkeypatch):
    """Verify Faza 4 prep SSOT helpers across cachepaths, survival guard, attribution TCA, and quota router."""
    from cachepaths import (
        AI_ATTRIBUTION_30D_FILENAME,
        AI_ATTRIBUTION_STATUS_FILENAME,
        LLM_QUOTA_STATUS_FILENAME,
        resolve_cache_subdomain,
    )
    from intelligence.sentiment.llm_quota_router import (
        evaluate_model_quota_escalation_allowed,
        resolve_quota_low_warn_fraction,
        summarize_quota_pool_remaining,
    )
    from providers.ai_attribution import (
        extract_fill_execution_slippage,
        format_execution_quality_parts,
        summarize_execution_quality_bucket,
    )
    from providers.ai_survival_guard import (
        build_intent_live_price_map,
        compute_signed_price_edge_pct,
        extract_live_prices_from_cache_payload,
        format_signed_usd,
        match_filled_intent_rows_lifo,
        resolve_matched_notional_usd,
    )

    # 1. LLM cache filename SSOT constants
    for fn in (AI_ATTRIBUTION_STATUS_FILENAME, AI_ATTRIBUTION_30D_FILENAME, LLM_QUOTA_STATUS_FILENAME):
        assert resolve_cache_subdomain(fn) == "llm"

    # 2. Pure LIFO matching, signed edge, USD formatting, and live-price payload helpers
    assert compute_signed_price_edge_pct("BUY", 100.0, 102.5) == pytest.approx(2.5)
    assert compute_signed_price_edge_pct("SELL", 100.0, 97.5) == pytest.approx(2.5)
    assert compute_signed_price_edge_pct("BUY", 0.0, 100.0) == 0.0
    assert resolve_matched_notional_usd(500.0, 300.0) == 300.0
    assert resolve_matched_notional_usd(500.0, 0.0) == 500.0
    assert format_signed_usd(12.345) == "+$12.35"
    assert format_signed_usd(-12.345, decimals=0) == "-$12"

    rows = [
        {"ts": 20.0, "inst_key": ("binance", "BTC", ("USD",)), "side": "SELL", "px": 102.0, "usd": 500.0},
        {"ts": 10.0, "inst_key": ("binance", "BTC", ("USD",)), "side": "BUY", "px": 100.0, "usd": 500.0},
        {"ts": 30.0, "inst_key": ("kraken", "ETH", ("USD",)), "side": "BUY", "px": 2000.0, "usd": 400.0},
        {"ts": 40.0, "inst_key": ("kraken", "TAO", ("USD",)), "side": "SELL", "px": 200.0, "usd": 300.0},
    ]
    closed, open_b, open_s = match_filled_intent_rows_lifo(rows)
    assert len(closed) == 1 and closed[0][0] == "BUY->SELL" and closed[0][1]["ts"] == 10.0 and closed[0][2]["ts"] == 20.0
    assert len(open_b) == 1 and open_b[0]["ts"] == 30.0
    assert len(open_s) == 1 and open_s[0]["ts"] == 40.0

    parsed_px = extract_live_prices_from_cache_payload({
        "items": {
            "BTCUSDC": 70000.0,
            "ETHUSDC": [[1_795_000_000.0, 2500.0]],
            "TAOUSDC": {"price": 190.5},
            "BAD": -5.0,
        }
    })
    assert parsed_px == {"BTCUSDC": 70000.0, "ETHUSDC": 2500.0, "TAOUSDC": 190.5}
    live_map = build_intent_live_price_map(
        {"BTCUSDC": {"price": 70000.0}},
        [{"venue": "kraken", "symbol": "TAOUSD", "price": 190.5}],
    )
    assert live_map["BTCUSDC"] == {"price": 70000.0}
    assert live_map["TAOUSD"] == 190.5
    assert live_map["kraken:TAOUSD"] == 190.5

    # 3. Modular TCA execution quality helpers (global + per-venue slicing)
    lim_s, arr_s, mkt_s = extract_fill_execution_slippage(
        {"limit_price": 100.0, "reference_price": 100.5}, side="BUY", exec_px=99.9, order_type="LIMIT"
    )
    assert lim_s == pytest.approx(-10.0, abs=0.05)
    assert arr_s == pytest.approx(-59.7, abs=0.1)
    assert mkt_s is None
    lim_s2, arr_s2, mkt_s2 = extract_fill_execution_slippage(
        {"reference_price": 100.0}, side="SELL", exec_px=99.8, order_type="MARKET"
    )
    assert lim_s2 is None and arr_s2 is None and mkt_s2 == pytest.approx(20.0, abs=0.05)

    eq_bucket = summarize_execution_quality_bucket([
        {"order_type": "LIMIT", "limit_slip_bps": lim_s, "arrival_sf_bps": arr_s, "market_slip_bps": None},
        {"order_type": "MARKET", "limit_slip_bps": None, "arrival_sf_bps": None, "market_slip_bps": mkt_s2},
    ])
    assert eq_bucket["limit_filled"] == 1 and eq_bucket["market_filled"] == 1
    parts = format_execution_quality_parts(eq_bucket)
    assert len(parts) == 2 and parts[0].startswith("LIMIT(n=1") and parts[1].startswith("MARKET(n=1")
    assert format_execution_quality_parts({"limit_filled": 0, "market_filled": 0}) == []

    # 4. Shared quota pool & escalation policy helpers
    monkeypatch.setenv("LLM_QUOTA_LOW_WARN_FRACTION", "0.15")
    assert resolve_quota_low_warn_fraction() == pytest.approx(0.15)
    monkeypatch.setenv("LLM_QUOTA_LOW_WARN_FRACTION", "0.0")
    assert resolve_quota_low_warn_fraction() == pytest.approx(0.0)
    monkeypatch.setenv("LLM_QUOTA_LOW_WARN_FRACTION", "0.10")

    q_snap = {
        "available_credits": 0.0,
        "buckets": {
            "gemini-4-neon-high": 0.08,
            "claude-sonnet-5-5-medium": 0.99,
            "gemini-3.8-flash-low": 1.0,
        },
    }
    pool = summarize_quota_pool_remaining(
        q_snap,
        paid_gemini_models=("gemini-4-neon-high",),
        flash_gemini_models=("gemini-3.8-flash-low",),
        claude_models=("claude-sonnet-5-5-medium",),
    )
    assert pool == {"available_credits": 0.0, "primary_rem": 0.08, "claude_rem": 0.99, "flash_rem": 1.0}
    assert evaluate_model_quota_escalation_allowed(q_snap, "gemini-4-neon-high") == (False, 0.08, 0.10)
    assert evaluate_model_quota_escalation_allowed(q_snap, " GEMINI-4-NEON-HIGH ") == (False, 0.08, 0.10)
    assert evaluate_model_quota_escalation_allowed(q_snap, "claude-sonnet-5-5-medium", min_remaining_fraction=0.995) == (False, 0.99, 0.995)
    assert evaluate_model_quota_escalation_allowed({}, "gemini-4-neon-high") == (True, None, 0.10)
    assert evaluate_model_quota_escalation_allowed({**q_snap, "available_credits": 50.0}, "gemini-4-neon-high") == (True, 0.08, 0.10)
    assert evaluate_model_quota_escalation_allowed(q_snap, "claude-sonnet-5-5-medium") == (True, 0.99, 0.10)

    # 5. Defensive edge cases: lowercase/invalid sides, NaN/non-positive prices, corrupt slippage fields
    assert compute_signed_price_edge_pct("buy", 100.0, 102.5) == pytest.approx(2.5)
    assert compute_signed_price_edge_pct("HOLD", 100.0, 102.5) == 0.0
    assert compute_signed_price_edge_pct("BUY", float("nan"), 100.0) == 0.0
    assert resolve_matched_notional_usd(float("nan"), 250.0) == 250.0
    closed_d, open_bd, open_sd = match_filled_intent_rows_lifo([
        {"ts": 1.0, "inst_key": ("binance", "BTC", ("USD",)), "side": "HOLD", "px": 100.0, "usd": 100.0},
        {"ts": 2.0, "inst_key": ("binance", "BTC", ("USD",)), "side": "buy", "px": 100.0, "usd": 100.0},
        {"ts": 3.0, "inst_key": ("binance", "BTC", ("USD",)), "side": "sell", "px": 101.0, "usd": 100.0},
    ])
    assert len(closed_d) == 1 and len(open_bd) == 0 and len(open_sd) == 0
    assert extract_fill_execution_slippage({"limit_price": 100.0}, side="buy", exec_px=99.9, order_type="limit")[0] == pytest.approx(-10.0, abs=0.05)
    assert extract_fill_execution_slippage({"limit_price": 100.0}, side="HOLD", exec_px=99.9, order_type="LIMIT") == (None, None, None)
    assert extract_fill_execution_slippage({"limit_price": 100.0}, side="BUY", exec_px=float("nan"), order_type="LIMIT") == (None, None, None)
    eq_dirty = summarize_execution_quality_bucket([
        {"order_type": "limit", "limit_slip_bps": float("nan"), "arrival_sf_bps": -5.0},
    ])
    assert eq_dirty["limit_filled"] == 1 and eq_dirty["avg_limit_slippage_bps"] is None and eq_dirty["avg_arrival_shortfall_bps"] == -5.0
    assert format_execution_quality_parts({"limit_filled": 1, "market_filled": 0, "avg_limit_slippage_bps": "nan"}) == ["LIMIT(n=1)"]


def test_faza4_per_venue_order_type_tca_fill_rate_and_quota_logs():
    """Verify Faza 4B per-(venue, order_type) TCA breakdown, LIMIT fill rate, and quota log telemetry."""
    now_s = 1_795_400_000.0
    intents = [
        # Binance LIMIT BUY filled with -10bps limit improvement and -20bps arrival improvement
        {
            "intent_id": "tca_1",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 70000.0,
            "reference_price": 70070.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "bn_1", "status": "FILLED", "executedQty": "0.0143", "avg_fill_price": 69930.0},
        },
        # Binance LIMIT BUY unfilled (resting/canceled) -> drives 50.0% fill rate on binance:LIMIT
        {
            "intent_id": "tca_2",
            "timestamp": now_s - 5400.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 180.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "bn_2", "status": "NEW", "executedQty": "0.0"},
        },
        # Hyperliquid MARKET SELL filled with +20bps adverse market slippage
        {
            "intent_id": "tca_3",
            "timestamp": now_s - 3600.0,
            "decision": "SELL",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "MARKET",
            "reference_price": 50.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 600.0,
            "execution_payload": {"orderId": "hl_1", "status": "FILLED", "executedQty": "12.0", "avg_fill_price": 49.9},
        },
        # Kraken unfilled-only LIMIT order -> still visible in by_venue / by_venue_order_type with 0.0% fill rate
        {
            "intent_id": "tca_4",
            "timestamp": now_s - 1800.0,
            "decision": "BUY",
            "symbol": "ADAUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 0.14,
            "status": "EXECUTED",
            "clamped_notional_usd": 300.0,
            "execution_payload": {"orderId": "kr_1", "status": "CANCELED", "executedQty": "0.0"},
        },
    ]
    logs = [
        "2026-11-20 12:00:01 [INFO] [auto_cryptotrade_executor] Escalating reasoning effort to gemini-4-neon-high for high-signal cycle.",
        "2026-11-20 12:06:01 [INFO] [auto_cryptotrade_executor] Suppressing high-effort escalation to gemini-4-neon-high (suppress_soft_conserve(gemini-4-neon-high:22.0%<=25.0%)).",
        "2026-11-20 12:12:01 [INFO] [auto_cryptotrade_executor] Quota soft-conserve routing routine cycle to claude-sonnet-5-5-medium (soft_conserve_fallback(gemini-4-neon-medium:21.0%<=25.0%->claude-sonnet-5-5-medium:99.0%)).",
        "2026-11-20 12:18:01 [INFO] [auto_cryptotrade_executor] Quota soft-conserve routing routine cycle to openai_compat:glm-5.4 (soft_conserve_fallback(gemini-4-neon-medium:20.0%<=25.0%->openai_compat:glm-5.4)).",
        "2026-11-20 12:12:15 [INFO] Autonomous AI Supervisor cycle complete: HOLD",
    ]
    rep = evaluate_ai_attribution(intents, now_ts=now_s, lookback_days=7.0, scope="crypto", reconciler_log_lines=logs)
    eq = rep["execution_quality"]
    assert eq["limit_filled"] == 1
    assert eq["limit_unfilled"] == 2
    assert eq["limit_fill_rate_pct"] == pytest.approx(33.3, abs=0.1)
    assert eq["market_filled"] == 1
    assert eq["by_venue"]["binance"]["limit_filled"] == 1
    assert eq["by_venue"]["binance"]["limit_unfilled"] == 1
    assert eq["by_venue"]["binance"]["limit_fill_rate_pct"] == pytest.approx(50.0)
    assert eq["by_venue"]["kraken"]["limit_filled"] == 0
    assert eq["by_venue"]["kraken"]["limit_unfilled"] == 1
    assert eq["by_venue"]["kraken"]["limit_fill_rate_pct"] == pytest.approx(0.0)

    vot = eq["by_venue_order_type"]
    assert vot["binance:LIMIT"]["filled"] == 1 and vot["binance:LIMIT"]["unfilled"] == 1
    assert vot["binance:LIMIT"]["fill_rate_pct"] == pytest.approx(50.0)
    assert vot["binance:LIMIT"]["avg_slippage_bps"] == pytest.approx(-10.0, abs=0.05)
    assert vot["binance:LIMIT"]["avg_arrival_shortfall_bps"] == pytest.approx(-19.98, abs=0.1)
    assert vot["hyperliquid:MARKET"]["filled"] == 1 and vot["hyperliquid:MARKET"]["avg_slippage_bps"] == pytest.approx(20.0, abs=0.05)
    assert vot["kraken:LIMIT"]["filled"] == 0 and vot["kraken:LIMIT"]["unfilled"] == 1

    dg = rep["delta_gate_efficiency"]
    assert dg["high_effort_escalations"] == 1
    assert dg["quota_escalation_suppressions"] == 1
    assert dg["quota_soft_conserve_shifts"] == 2
    assert dg["soft_shift_models"] == {"claude-sonnet-5-5-medium": 1, "openai_compat:glm-5.4": 1}

    rendered = format_ai_attribution_report(rep)
    assert "Execution TCA by Venue:OrderType" in rendered
    assert "binance:LIMIT" in rendered and "hyperliquid:MARKET" in rendered and "kraken:LIMIT" in rendered
    assert "fill_rate=33.3%" in rendered
    assert "quota_suppressed=1, soft_shifts=2" in rendered


def test_faza4_closed_loop_calibration_feedback_and_section_3c_prompt():
    """Verify Faza 4C 0ms BUY/SELL calibration + venue TCA evaluation, scope isolation, and Section 3C rendering."""
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section
    from providers.ai_survival_guard import (
        evaluate_ai_calibration_feedback,
        format_ai_calibration_feedback_line,
    )

    now_s = 1_795_400_000.0
    intents = [
        # Closed BUY -> SELL hitting BUY target_px -> BUY TARGET_HIT
        {
            "intent_id": "cal_b1",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 70000.0,
            "reference_price": 70100.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "invalidation_px": 68500.0,
            "target_px": 71400.0,
            "execution_payload": {"orderId": "c1", "status": "FILLED", "executedQty": "0.0143", "avg_fill_price": 70000.0},
        },
        {
            "intent_id": "cal_s1",
            "timestamp": now_s - 5000.0,
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 71500.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 1020.0,
            "execution_payload": {"orderId": "c2", "status": "FILLED", "executedQty": "0.0143", "avg_fill_price": 71500.0},
        },
        # Open planned SELL invalidated by live price breakout -> SELL INVALIDATED
        {
            "intent_id": "cal_s2",
            "timestamp": now_s - 3600.0,
            "decision": "SELL",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 190.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "invalidation_px": 194.0,
            "target_px": 182.0,
            "execution_payload": {"orderId": "c3", "status": "FILLED", "executedQty": "2.63", "avg_fill_price": 190.0},
        },
        # Canceled Binance LIMIT intent -> 2/3 (67%) fill rate
        {
            "intent_id": "cal_u1",
            "timestamp": now_s - 1800.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 69000.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "c4", "status": "CANCELED", "executedQty": "0.0"},
        },
        # Fresh resting Binance LIMIT intent placed 5m ago -> MUST NOT penalize fill rate while actively working
        {
            "intent_id": "cal_u_fresh",
            "timestamp": now_s - 300.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 69500.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "c4_fresh", "status": "NEW", "executedQty": "0.0"},
        },
        # Out-of-scope equities fill (must stay isolated from scope="crypto")
        {
            "intent_id": "cal_eq1",
            "timestamp": now_s - 1200.0,
            "decision": "BUY",
            "symbol": "NVDA_US_EQ",
            "venue": "t212",
            "order_type": "MARKET",
            "reference_price": 150.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 400.0,
            "invalidation_px": 145.0,
            "target_px": 160.0,
            "execution_payload": {"orderId": "c5", "status": "FILLED", "executedQty": "2.66", "avg_fill_price": 150.15},
        },
    ]

    cal_crypto = evaluate_ai_calibration_feedback(
        intents, now_ts=now_s, live_prices={"TAOUSD": 196.0}, lookback_days=7.0, scope="crypto"
    )
    assert cal_crypto["filled_total"] == 3
    # Spot-only SELL exit (cal_s2) is excluded from directional plan calibration; BUY plan is scored cleanly.
    assert cal_crypto["planned_filled"] == 1
    assert cal_crypto["by_side"]["BUY"]["TARGET_HIT"] == 1
    assert cal_crypto["by_side"]["SELL"]["INVALIDATED"] == 0
    assert cal_crypto["resolved_hit_rate_pct"] == pytest.approx(100.0)
    assert "t212" not in cal_crypto["venue_tca"]
    assert cal_crypto["venue_tca"]["binance"]["limit_filled"] == 2
    assert cal_crypto["venue_tca"]["binance"]["limit_unfilled"] == 1

    cal_line = format_ai_calibration_feedback_line(cal_crypto)
    assert cal_line.startswith("AI Execution & Plan Calibration (7d): ")
    assert "plans=1 (BUY:1hit/0inv/0early/0open, hit=100%)" in cal_line
    assert "binance: LIM 2/3[67%]" in cal_line
    assert "kraken: LIM 1" in cal_line
    assert "t212" not in cal_line
    assert format_ai_calibration_feedback_line({}) == ""
    assert format_ai_calibration_feedback_line(evaluate_ai_calibration_feedback([], now_ts=now_s)) == ""

    # Section 3C prompt integration renders calibration directly alongside AI Decision Scorecard
    sec_3c = "\n".join(
        _format_portfolio_section(
            {
                "ai_decision_scorecard": {
                    "count": 2,
                    "wins": 1,
                    "scratches": 0,
                    "losses": 1,
                    "avg_edge_pct": 0.35,
                    "net_usd": 12.0,
                    "loss_streak": 0,
                    "status": "HEALTHY",
                },
                "ai_calibration_feedback": cal_crypto,
            },
            asset_scope="crypto",
        )
    )
    assert "AI Decision Scorecard (48h, n=2):" in sec_3c
    assert cal_line in sec_3c


def test_planned_reentry_exit_row_plans_are_evaluated_consistently():
    """Verify SELL->BUY re-entry plans where BOTH legs carry trade plans are evaluated without dropping the BUY leg."""
    from providers.ai_survival_guard import (
        evaluate_ai_calibration_feedback,
        format_ai_calibration_feedback_line,
    )

    now_s = 1_795_200_000.0
    intents = [
        {
            "intent_id": "re_s1",
            "timestamp": now_s - 7200.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 184.4,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "invalidation_px": 187.5,
            "target_px": 182.11,
            "execution_payload": {"orderId": "r1", "status": "FILLED", "executedQty": "2.71", "avg_fill_price": 184.4},
        },
        {
            "intent_id": "re_b1",
            "timestamp": now_s - 3600.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 178.8,
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "invalidation_px": 175.8,
            "target_px": 184.4,
            "execution_payload": {"orderId": "r2", "status": "FILLED", "executedQty": "2.79", "avg_fill_price": 178.8},
        },
    ]
    live_px = {"TAOUSDC": 175.1}
    cal = evaluate_ai_calibration_feedback(intents, now_ts=now_s, live_prices=live_px, lookback_days=7.0, scope="crypto")
    # Spot-only SELL exit is excluded; the re-entry BUY leg's trade plan is still evaluated accurately.
    assert cal["planned_filled"] == 1
    assert sum(cal["status_counts"].values()) == 1
    assert cal["by_side"]["SELL"]["TARGET_HIT"] == 0
    assert cal["by_side"]["BUY"]["INVALIDATED"] == 1
    assert cal["resolved_hit_rate_pct"] == pytest.approx(0.0)
    line = format_ai_calibration_feedback_line(cal)
    assert "plans=1 (BUY:0hit/1inv/0early/0open, hit=0%)" in line

    attr = evaluate_ai_attribution(intents, now_ts=now_s, live_prices=live_px, lookback_days=7.0, scope="crypto")
    plans = attr["trade_plan_calibration"]
    assert plans["planned_filled"] == 1
    assert plans["status_counts"] == {"TARGET_HIT": 0, "INVALIDATED": 1, "ACTIVE": 0, "CLOSED_EARLY": 0}


def test_crypto_executor_prompt_coherence_active_plans_calibration_xstocks_and_deribit_budget(monkeypatch, tmp_path):
    """Verify cross-section prompt coherence fixes for active trade plans, calibration, xStock T212 siblings, and Deribit budget."""
    import intelligence.sentiment.collectors.macro_telemetry_collector as mtc_mod
    from intelligence.sentiment.evaluators.prompt_view_evaluator import PortfolioPromptViewEvaluator
    from providers.ai_survival_guard import evaluate_ai_calibration_feedback
    from providers.intent_state import extract_intent_notional
    from providers.intent_telemetry import summarize_active_ai_trade_plans

    now_s = 1_795_220_000.0

    # 1. Active AI Trade Plans:
    #    - Resting SELL LIMIT on BTCUSDC must NOT suppress the held FILLED BUY position's plan
    #    - Resting plan distances anchor to entry_px (limit price), while FILLED plans anchor to spot_px
    #    - Resolved flat FILLED SELL plans expire after 24h without resurrecting closed prior BUY plans
    plan_intents = [
        {
            "intent_id": "old_closed_buy",
            "timestamp": now_s - 40 * 3600.0,
            "decision": "BUY",
            "venue": "kraken",
            "symbol": "TAOUSD",
            "order_type": "LIMIT",
            "limit_price": 180.0,
            "target_px": 192.0,
            "invalidation_px": 174.0,
            "status": "EXECUTED",
            "execution_payload": {"order_id": "K-OLD-BUY", "status": "FILLED", "price": 180.0, "filled_qty": 1.0},
        },
        {
            "intent_id": "stale_resolved_sell",
            "timestamp": now_s - 30 * 3600.0,
            "decision": "SELL",
            "venue": "kraken",
            "symbol": "TAOUSD",
            "order_type": "LIMIT",
            "limit_price": 187.4,
            "target_px": 184.2,
            "invalidation_px": 192.5,
            "status": "EXECUTED",
            "execution_payload": {"order_id": "K-STALE-SELL", "status": "FILLED", "price": 187.4, "filled_qty": 1.0},
        },
        {
            "intent_id": "btc_filled_buy",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "order_type": "LIMIT",
            "limit_price": 70000.0,
            "target_px": 72100.0,
            "invalidation_px": 68600.0,
            "status": "EXECUTED",
            "execution_payload": {"order_id": "B-BTC-BUY", "status": "FILLED", "price": 70000.0, "filled_qty": 0.04},
        },
        {
            "intent_id": "btc_resting_tp_sell",
            "timestamp": now_s - 1800.0,
            "decision": "SELL",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "order_type": "LIMIT",
            "limit_price": 71500.0,
            "target_px": 69355.0,
            "invalidation_px": 72930.0,
            "status": "EXECUTED",
            "execution_payload": {"order_id": "B-BTC-REST", "status": "NEW", "price": 71500.0, "executedQty": "0.0"},
        },
    ]
    positions = [
        {"venue": "binance", "symbol": "BTCUSDC", "price": 69500.0, "value_usd": 2780.0, "effective_max_buy_usd": 2000.0, "effective_max_sell_usd": 2000.0},
        {"venue": "kraken", "symbol": "TAOUSD", "price": 175.0, "value_usd": 0.0, "effective_max_buy_usd": 2000.0, "effective_max_sell_usd": 0.0},
    ]
    open_orders = [
        {"venue": "binance", "symbol": "BTCUSDC", "side": "SELL", "order_id": "B-BTC-REST", "price": 71500.0, "status": "NEW"}
    ]
    active_plans = summarize_active_ai_trade_plans(
        plan_intents,
        "crypto",
        now_s,
        extract_intent_notional,
        tradable_positions=positions,
        open_orders=open_orders,
        prices_and_trends={"BTCUSDC": {"price": 69500.0}, "TAOUSD": {"price": 175.0}},
    )
    assert all(p["symbol"] != "TAOUSD" for p in active_plans)
    btc_by_state = {p["order_state"]: p for p in active_plans if p["symbol"] == "BTCUSDC"}
    assert set(btc_by_state) == {"FILLED", "RESTING"}
    assert btc_by_state["FILLED"]["side"] == "BUY"
    assert btc_by_state["FILLED"]["target_dist_pct"] == pytest.approx(((72100.0 - 69500.0) / 69500.0) * 100.0, abs=0.02)
    assert btc_by_state["RESTING"]["side"] == "SELL"
    assert btc_by_state["RESTING"]["target_dist_pct"] == pytest.approx(((69355.0 - 71500.0) / 71500.0) * 100.0, abs=0.02)
    assert btc_by_state["RESTING"]["invalidation_dist_pct"] == pytest.approx(((72930.0 - 71500.0) / 71500.0) * 100.0, abs=0.02)

    # 2. Calibration & Attribution:
    #    - Sell-only Kraken xStock (SPCXxUSD) FILLED SELL exits do not inflate directional SELL plan hit-rate
    #    - Chronological intermediate same-side fill breaching invalidation_px resolves INVALIDATED even if spot later reverses
    cal_intents = [
        {
            "intent_id": "xs_sell_1",
            "timestamp": now_s - 10800.0,
            "decision": "SELL",
            "venue": "kraken",
            "symbol": "SPCXxUSD",
            "order_type": "LIMIT",
            "limit_price": 130.0,
            "target_px": 128.0,
            "invalidation_px": 132.0,
            "status": "EXECUTED",
            "execution_payload": {"order_id": "XS-1", "status": "FILLED", "price": 130.0, "filled_qty": 2.0},
        },
        {
            "intent_id": "tao_b1",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "venue": "binance",
            "symbol": "TAOUSDC",
            "order_type": "LIMIT",
            "limit_price": 180.0,
            "target_px": 186.0,
            "invalidation_px": 176.0,
            "status": "EXECUTED",
            "execution_payload": {"order_id": "T-B1", "status": "FILLED", "avg_fill_price": 180.0, "executedQty": "2.0"},
        },
        {
            "intent_id": "tao_b2_breach",
            "timestamp": now_s - 3600.0,
            "decision": "BUY",
            "venue": "binance",
            "symbol": "TAOUSDC",
            "order_type": "LIMIT",
            "limit_price": 174.0,
            "status": "EXECUTED",
            "execution_payload": {"order_id": "T-B2", "status": "FILLED", "avg_fill_price": 174.0, "executedQty": "1.0"},
        },
    ]
    cal_res = evaluate_ai_calibration_feedback(
        cal_intents, now_ts=now_s, live_prices={"SPCXxUSD": 126.0, "TAOUSDC": 188.0}, lookback_days=7.0, scope="crypto"
    )
    assert cal_res["filled_total"] == 3
    assert cal_res["planned_filled"] == 1
    assert cal_res["by_side"]["BUY"]["INVALIDATED"] == 1
    assert cal_res["by_side"]["BUY"]["TARGET_HIT"] == 0
    assert cal_res["venue_tca"]["kraken"]["limit_filled"] == 1
    attr_res = evaluate_ai_attribution(
        cal_intents, now_ts=now_s, live_prices={"SPCXxUSD": 126.0, "TAOUSDC": 188.0}, lookback_days=7.0, scope="crypto"
    )
    assert attr_res["trade_plan_calibration"]["planned_filled"] == 1
    assert attr_res["trade_plan_calibration"]["status_counts"]["INVALIDATED"] == 1

    # 3. PortfolioPromptViewEvaluator surfaces funded non-primary T212 sibling cycles (SPCX_US_EQ) on scope="crypto"
    view = PortfolioPromptViewEvaluator().evaluate(
        {
            "tradable_positions": [
                {"venue": "kraken", "symbol": "SPCXxUSD", "price": 127.8, "free_base": 0.0, "value_usd": 0.0},
                {"venue": "kraken", "symbol": "ANTxUSD", "price": 87.5, "free_base": 0.0, "value_usd": 0.0},
            ],
            "kraken_xstocks": {
                "underlying": "ANT",
                "t212_sibling": "ANT_US_EQ",
                "t212_sibling_cycle": {"qty": 0.0, "cost_usd": 0.0},
            },
            "cross_market_context": {
                "equity_bellwethers": {
                    "SPCX_US_EQ": {
                        "price": 127.8,
                        "chg_24h_pct": -1.5,
                        "t212_cycle": {"qty": 4.442965, "cost_usd": 635.94, "avg_cost_px": 143.1341, "dd_pct": -10.8},
                    }
                }
            },
        },
        asset_scope="crypto",
    )
    xs_payload = view["kraken_xstocks"]["payload"]
    assert "other_t212_sibling_cycles" in xs_payload
    assert xs_payload["other_t212_sibling_cycles"]["SPCX_US_EQ"]["cost_usd"] == pytest.approx(635.94)

    # 4. MacroBenchmarksSnapshotCollector reserves post-Yahoo wall-clock budget so slow Yahoo responses cannot starve Deribit
    import time

    fake_clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: fake_clock[0])

    def _slow_yahoo_fast_deribit(url, timeout=3.5, headers=None):
        if "yahoo" in url:
            fake_clock[0] += 3.0
            return {
                "chart": {
                    "result": [
                        {
                            "meta": {"regularMarketPrice": 580.0, "previousClose": 575.0, "marketState": "REGULAR"},
                            "timestamp": [int(now_s - 3600), int(now_s - 60)],
                            "indicators": {"quote": [{"open": [575.0, 579.0], "high": [576.0, 581.0], "low": [574.0, 578.0], "close": [575.5, 580.0], "volume": [1000, 1200]}]},
                        }
                    ]
                }
            }
        if "coinbase" in url:
            return {"price": "70050.0"}
        if "get_volatility_index_data" in url:
            return {"result": {"data": [[int(now_s * 1000), 51.0, 52.0, 50.5, 51.4]]}}
        if "get_historical_volatility" in url:
            return {"result": [[int(now_s * 1000), 46.2]]}
        if "get_book_summary_by_currency" in url:
            return {"result": []}
        return {}

    monkeypatch.setattr(mtc_mod, "fetch_public_json", _slow_yahoo_fast_deribit)
    snap = mtc_mod.MacroBenchmarksSnapshotCollector().collect(
        cachedb_dir=str(tmp_path), now_ts=now_s, allow_network=True, persist=False
    )
    assert snap is not None
    assert snap.get("btc_dvol") == pytest.approx(51.4)


def test_crypto_executor_prompt_data_accuracy_guards(tmp_path):
    """Verify prompt data accuracy fixes: plan anchor labels, flow-scaled wall TCA, 5m VP impulse tolerance, one-sided hit tag, L1/proxy OI tag, and crypto venue scope."""
    import json
    from types import SimpleNamespace
    from botcore import topic_spec
    from intelligence.sentiment.collectors.microstructure_collector import upgrade_tpo_vp_from_ohlc
    from intelligence.sentiment.evaluators.tca_risk_evaluator import enrich_open_limit_orders_tca
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
    from orchestratorOS.supervisor.prompt_sections import (
        _format_microstructure_section,
        _format_portfolio_section,
    )
    from providers.ai_survival_guard import format_ai_calibration_feedback_line

    # 1. Active AI Trade Plans explicitly label vs_spot (+ spot=...) on FILLED vs vs_limit on RESTING
    sec3c = "\n".join(
        _format_portfolio_section(
            {
                "active_ai_trade_plans": [
                    {
                        "venue": "kraken",
                        "symbol": "TAOUSD",
                        "side": "SELL",
                        "order_state": "FILLED",
                        "dist_anchor": "spot",
                        "entry_px": 187.42,
                        "spot_px": 178.38,
                        "target_px": 184.2,
                        "target_dist_pct": 3.26,
                        "invalidation_px": 192.5,
                        "invalidation_dist_pct": 7.92,
                        "age_h": 11.2,
                        "status": "TARGET_HIT",
                    },
                    {
                        "venue": "binance",
                        "symbol": "BTCUSDC",
                        "side": "SELL",
                        "order_state": "RESTING",
                        "dist_anchor": "limit",
                        "entry_px": 60050.0,
                        "spot_px": 59247.69,
                        "target_px": 58300.0,
                        "target_dist_pct": -2.91,
                        "invalidation_px": 61650.0,
                        "invalidation_dist_pct": 2.66,
                        "age_h": 0.1,
                        "status": "ACTIVE",
                    },
                ],
                "kraken_xstocks": {"underlying": "ANT", "t212_sibling": "ANT_US_EQ", "listed_pair": "ANTxUSD"},
            },
            asset_scope="crypto",
        )
    )
    assert "SELL@187.42 (FILLED, spot=178.38, age=11.2h): target=184.2 (+3.26% vs_spot)" in sec3c
    assert "SELL@60050.0 (RESTING, age=0.1h): target=58300.0 (-2.91% vs_limit)" in sec3c
    assert "API-TRADABLE 24/7 on 'kraken' at 0bps maker/taker fee [SELL-ONLY EU API]" in sec3c

    # 2. OpenLimitOrdersTcaEvaluator ignores sub-8% BTC noise quote ($230K on $4.41M depth / $7.95M 15m vol) while keeping real walls
    btc_oo = [{"venue": "binance", "symbol": "BTCUSDC", "side": "SELL", "price": 60050.0}]
    enrich_open_limit_orders_tca(
        btc_oo,
        {"BTCUSDC": {"price": 59247.69, "vol_1h_pct": 1.0}},
        {
            "BTCUSDC": {
                "ob_mid_price": 59233.685,
                "best_bid": 59233.68,
                "best_ask": 59233.69,
                "ask_depth_usd": 4_405_564.0,
                "spot_vol_15m_usd": 7_950_000.0,
                "ask_wall_px": 59414.34,
                "ask_wall_usd": 230_840.0,
            }
        },
    )
    assert "wall_queue_pos" not in btc_oo[0]
    assert "recommended_front_run_px" not in btc_oo[0]

    # 3. upgrade_tpo_vp_from_ohlc keeps REAL_VOL across +2.2% 5m impulse when OHLC bar tail is fresh (<=30m)
    now_vp = 1_795_211_000.0
    ohlc_pts = [
        [int((now_vp - 20 * 3600 + i * 900) * 1000), 60.0 + (i % 3) * 0.5, 1000.0, 61.5, 59.8, 60.2]
        for i in range(80)
    ]
    (tmp_path / "cache_ohlc_24h_HYPEUSDC.json").write_text(
        json.dumps({"ts": now_vp - 180.0, "symbol": "HYPEUSDC", "points": ohlc_pts}),
        encoding="utf-8",
    )
    m24_hype = {"vp_source": "TPO", "low_24h": 59.7, "high_24h": 62.5}
    upgrade_tpo_vp_from_ohlc(
        "HYPEUSDC",
        m24_hype,
        cur_px=61.85,  # +2.23% above last bar close 60.5 -> previously dropped to TPO (>1.5%)
        now_ts=now_vp,
        s24_is_live_clock=True,
        cache_dir=str(tmp_path),
        allow_network=False,
    )
    assert m24_hype["vp_source"] == "REAL_VOL"

    # 4. Calibration line tags one-sided resolved hit rate (hit=95%[SELL_only])
    cal_line = format_ai_calibration_feedback_line(
        {
            "lookback_days": 7.0,
            "planned_filled": 32,
            "by_side": {
                "BUY": {"TARGET_HIT": 0, "INVALIDATED": 0, "CLOSED_EARLY": 3, "ACTIVE": 5},
                "SELL": {"TARGET_HIT": 19, "INVALIDATED": 1, "CLOSED_EARLY": 0, "ACTIVE": 4},
            },
            "resolved_hit_rate_pct": 95.0,
            "venue_tca": {},
        }
    )
    assert "hit=95%[SELL_only]" in cal_line

    # 5. Section 3B marks perp_flow_src=bn_perp when native L1 OI differs from flow-venue OI
    sec3b = "\n".join(
        _format_microstructure_section(
            {
                "HYPEUSDC": {
                    "ob_imbalance": 0.54,
                    "bid_depth_usd": 8_000_000.0,
                    "ask_depth_usd": 7_000_000.0,
                    "whale_long_pct": 0.69,
                    "taker_buy_sell_ratio": 1.27,
                    "taker_buy_vol_usd": 2_800_000.0,
                    "taker_sell_vol_usd": 2_200_000.0,
                    "oi_usd": 308_802_875.55,
                    "native_l1_oi_usd": 1_165_366_228.40,
                    "oi_1h_chg_pct": 0.89,
                    "funding_annualized_pct": 10.9,
                }
            },
            {"HYPEUSDC": {"price": 61.63}},
        )
    )
    assert "oi_usd=$308.80M (l1_oi=$1.17B)" in sec3b
    assert "perp_flow_src=bn_perp" in sec3b

    # 6. Crypto prompt instructions omit 't212' from allowed venues and state SELL-only xStocks
    crypto_prompt = build_supervisor_prompt(
        SimpleNamespace(),
        LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0),
        topic_spec("auto_cryptotrade_executor"),
    )
    assert '"venue": "binance" | "kraken" | "hyperliquid"' in crypto_prompt and "t212" not in crypto_prompt
    assert "0bps SELL-only xStock SPCXxUSD" in crypto_prompt


def test_critical_path_aware_trade_plans_and_fee_adjusted_reload_scorecard():
    """Verify path-aware trade plan evaluation/expiry, Delta-Gate status preservation, reload->exit LIFO pairing, net-of-fee scorecard, and last N/M label."""
    from orchestratorOS.supervisor.crypto_executor_delta_gate import _evaluate_delta_gate_trade_plans
    from providers.ai_survival_guard import (
        evaluate_ai_calibration_feedback,
        evaluate_ai_decision_scorecard,
        format_ai_decision_scorecard_line,
        match_filled_intent_rows_lifo,
    )
    from providers.intent_state import extract_intent_notional
    from providers.intent_telemetry import (
        evaluate_trade_plan_path_status,
        summarize_active_ai_trade_plans,
    )

    now_s = 1_795_300_000.0

    # 1. Path-aware status resolves rebound-after-hit plans and avoids pre-fill wick contamination on straddling bars
    fill_ts = now_s - 29 * 3600.0
    tao_bars = [
        [int((fill_ts - 600.0) * 1000), 188.0, 100.0, 195.0, 180.0, 187.5],
        # Straddling candle covering [fill_ts - 180s, fill_ts + 120s]: pre-fill high 194 > inv 192.5, close 187.0 inside band
        [int((fill_ts + 120.0) * 1000), 187.0, 120.0, 194.0, 186.0, 188.0],
        # Subsequent fully post-fill candle drops to 165.42 (<= target 184.2), then rebounds to 186.96
        [int((fill_ts + 420.0) * 1000), 167.5, 250.0, 187.0, 165.42, 187.0],
        [int((now_s - 300.0) * 1000), 186.96, 110.0, 187.2, 186.1, 186.5],
    ]
    # Straddling bar alone must NOT falsely invalidate on pre-fill wick
    assert (
        evaluate_trade_plan_path_status(
            "SELL",
            186.96,
            192.5,
            184.2,
            start_ts=fill_ts,
            price_bars=tao_bars[:2],
        )
        == "ACTIVE"
    )
    # Full path hits target 184.2 even though live spot rebounded to 186.96
    assert (
        evaluate_trade_plan_path_status(
            "SELL",
            186.96,
            192.5,
            184.2,
            start_ts=fill_ts,
            price_bars=tao_bars,
        )
        == "TARGET_HIT"
    )

    # 29h-old flat kraken:TAOUSD SELL plan is pruned once path-resolved to TARGET_HIT (>24h expiry)
    stale_tao_intents = [
        {
            "intent_id": "tao_old_sell",
            "timestamp": fill_ts,
            "decision": "SELL",
            "venue": "kraken",
            "symbol": "TAOUSD",
            "order_type": "LIMIT",
            "limit_price": 187.42,
            "target_px": 184.2,
            "invalidation_px": 192.5,
            "status": "EXECUTED",
            "clamped_notional_usd": 650.0,
            "execution_payload": {"order_id": "KR-TAO-1", "status": "FILLED", "avg_fill_price": 187.42, "executedQty": "3.47"},
        }
    ]
    tao_positions = [{"venue": "kraken", "symbol": "TAOUSD", "price": 186.96, "value_usd": 0.0}]
    # Filled spot-only SELL exits into cash are never tracked as active directional short plans.
    plans_without_bars = summarize_active_ai_trade_plans(
        stale_tao_intents,
        "crypto",
        now_s,
        extract_intent_notional,
        tradable_positions=tao_positions,
        prices_and_trends={"TAOUSD": {"price": 186.96}},
    )
    assert plans_without_bars == []
    plans_with_bars = summarize_active_ai_trade_plans(
        stale_tao_intents,
        "crypto",
        now_s,
        extract_intent_notional,
        tradable_positions=tao_positions,
        prices_and_trends={"TAOUSD": {"price": 186.96}},
        price_bars_by_symbol={"TAOUSD": tao_bars},
    )
    assert plans_with_bars == []

    # 2. Delta-Gate ignores already-FILLED spot SELL exits while preserving path-resolved BUY statuses
    dg_sell_states, dg_sell_reason = _evaluate_delta_gate_trade_plans(
        {
            "active_ai_trade_plans": [
                {
                    "venue": "kraken",
                    "symbol": "TAOUSD",
                    "side": "SELL",
                    "order_state": "FILLED",
                    "status": "TARGET_HIT",
                    "target_px": 184.2,
                    "invalidation_px": 192.5,
                }
            ]
        },
        {"TAOUSD": 186.96},
        {"kraken:TAOUSD:SELL": "TARGET_HIT"},
    )
    assert dg_sell_states == {}
    assert dg_sell_reason == ""

    dg_states, dg_reason = _evaluate_delta_gate_trade_plans(
        {
            "active_ai_trade_plans": [
                {
                    "venue": "kraken",
                    "symbol": "TAOUSD",
                    "side": "BUY",
                    "order_state": "FILLED",
                    "status": "TARGET_HIT",
                    "target_px": 192.5,
                    "invalidation_px": 184.2,
                }
            ]
        },
        {"TAOUSD": 186.96},
        {"kraken:TAOUSD:BUY": "TARGET_HIT"},
    )
    assert dg_states == {"kraken:TAOUSD:BUY": "TARGET_HIT"}
    assert dg_reason == ""

    # 3. Path-aware calibration & attribution catch intermediate stop-breach (INVALIDATED vs CLOSED_EARLY) and target-hit rebound
    btc_buy_ts = now_s - 6 * 3600.0
    btc_sell_ts = now_s - 2 * 3600.0
    btc_bars = [
        [int((btc_buy_ts + 300.0) * 1000), 56800.0, 50.0, 57000.0, 56500.0, 56942.0],
        [int((btc_buy_ts + 1800.0) * 1000), 55400.0, 90.0, 56200.0, 55056.0, 56100.0],
        [int((btc_sell_ts - 300.0) * 1000), 58200.0, 70.0, 58300.0, 57900.0, 58000.0],
    ]
    path_intents = [
        {
            "intent_id": "btc_b_path",
            "timestamp": btc_buy_ts,
            "decision": "BUY",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "invalidation_px": 55600.0,
            "target_px": 59500.0,
            "execution_payload": {"orderId": "bn_p1", "status": "FILLED", "avg_fill_price": 56942.0, "executedQty": "0.0175"},
        },
        {
            "intent_id": "btc_s_path",
            "timestamp": btc_sell_ts,
            "decision": "SELL",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "clamped_notional_usd": 1022.0,
            "execution_payload": {"orderId": "bn_p2", "status": "FILLED", "avg_fill_price": 58210.0, "executedQty": "0.0175"},
        },
        stale_tao_intents[0],
    ]
    bars_map = {"BTCUSDC": btc_bars, "TAOUSD": tao_bars}
    cal_path = evaluate_ai_calibration_feedback(
        path_intents,
        now_ts=now_s,
        live_prices={"BTCUSDC": 58210.0, "TAOUSD": 186.96},
        price_bars_by_symbol=bars_map,
        lookback_days=7.0,
        scope="crypto",
    )
    assert cal_path["by_side"]["BUY"]["INVALIDATED"] == 1
    assert cal_path["by_side"]["BUY"]["CLOSED_EARLY"] == 0
    assert cal_path["by_side"]["SELL"]["TARGET_HIT"] == 0
    assert cal_path["by_side"]["SELL"]["ACTIVE"] == 0
    attr_path = evaluate_ai_attribution(
        path_intents,
        now_ts=now_s,
        live_prices={"BTCUSDC": 58210.0, "TAOUSD": 186.96},
        price_bars_by_symbol=bars_map,
        lookback_days=7.0,
        scope="crypto",
    )
    assert attr_path["trade_plan_calibration"]["status_counts"] == {
        "TARGET_HIT": 0,
        "INVALIDATED": 1,
        "ACTIVE": 0,
        "CLOSED_EARLY": 0,
    }

    # 4. Reload->exit LIFO pairing, fee-adjusted scorecard PnL, and last N/M window label
    #    - SELL -> BUY (still held) produces only SELL->BUY without duplicate open BUY_MTM
    held_reload = [
        {"ts": 10.0, "inst_key": ("binance", "TAO", ("USD",)), "side": "SELL", "px": 187.42, "usd": 600.0},
        {"ts": 20.0, "inst_key": ("binance", "TAO", ("USD",)), "side": "BUY", "px": 169.50, "usd": 600.0},
    ]
    c_held, ob_held, os_held = match_filled_intent_rows_lifo(held_reload)
    assert len(c_held) == 1 and c_held[0][0] == "SELL->BUY"
    assert ob_held == [] and os_held == []

    #    - SELL -> BUY -> SELL scores BOTH reload (SELL->BUY) and subsequent stop-loss exit (BUY->SELL)
    reload_then_stop = [
        *held_reload,
        {"ts": 30.0, "inst_key": ("binance", "TAO", ("USD",)), "side": "SELL", "px": 166.00, "usd": 588.0},
    ]
    c_stop, ob_stop, os_stop = match_filled_intent_rows_lifo(reload_then_stop)
    assert [p[0] for p in c_stop] == ["SELL->BUY", "BUY->SELL"]
    assert c_stop[1][1]["px"] == 169.50 and c_stop[1][2]["px"] == 166.00
    assert ob_stop == [] and os_stop == []

    #    - Scorecard deducts venue RT fees (marginal +0.15% gross on Binance 20bps RT -> -0.05% net, negative USD)
    #      and renders `last 5/6` when total_outcomes exceeds window_trades=5
    sc_intents = [
        # Outcome 1 (older, dropped from last-5 window): BUY 100 -> SELL 102 (+2.00% gross, +1.80% net)
        {"intent_id": "s1b", "timestamp": now_s - 20000.0, "decision": "BUY", "venue": "binance", "symbol": "BTCUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 1000.0, "execution_payload": {"orderId": "o1b", "status": "FILLED", "avg_fill_price": 100.0, "executedQty": "10"}},
        {"intent_id": "s1s", "timestamp": now_s - 19000.0, "decision": "SELL", "venue": "binance", "symbol": "BTCUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 1020.0, "execution_payload": {"orderId": "o1s", "status": "FILLED", "avg_fill_price": 102.0, "executedQty": "10"}},
        # Outcome 2: BUY 100 -> SELL 100.15 (+0.15% gross on Binance 20bps RT -> -0.05% net, -$0.50 USD!)
        {"intent_id": "s2b", "timestamp": now_s - 16000.0, "decision": "BUY", "venue": "binance", "symbol": "ETHUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 1000.0, "execution_payload": {"orderId": "o2b", "status": "FILLED", "avg_fill_price": 100.0, "executedQty": "10"}},
        {"intent_id": "s2s", "timestamp": now_s - 15000.0, "decision": "SELL", "venue": "binance", "symbol": "ETHUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 1001.5, "execution_payload": {"orderId": "o2s", "status": "FILLED", "avg_fill_price": 100.15, "executedQty": "10"}},
        # Outcomes 3 & 4: SELL@187.42 -> BUY@169.50 (WIN reload) -> SELL@166.00 (LOSS stop-out!)
        {"intent_id": "s3s1", "timestamp": now_s - 12000.0, "decision": "SELL", "venue": "binance", "symbol": "TAOUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 600.0, "execution_payload": {"orderId": "o3s1", "status": "FILLED", "avg_fill_price": 187.42, "executedQty": "3.2"}},
        {"intent_id": "s3b1", "timestamp": now_s - 10000.0, "decision": "BUY", "venue": "binance", "symbol": "TAOUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 600.0, "execution_payload": {"orderId": "o3b1", "status": "FILLED", "avg_fill_price": 169.50, "executedQty": "3.54"}},
        {"intent_id": "s3s2", "timestamp": now_s - 8000.0, "decision": "SELL", "venue": "binance", "symbol": "TAOUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 588.0, "execution_payload": {"orderId": "o3s2", "status": "FILLED", "avg_fill_price": 166.00, "executedQty": "3.54"}},
        # Outcome 5: BUY 100 -> SELL 99.0 (-1.00% gross, -1.20% net)
        {"intent_id": "s4b", "timestamp": now_s - 6000.0, "decision": "BUY", "venue": "binance", "symbol": "ARBUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 500.0, "execution_payload": {"orderId": "o4b", "status": "FILLED", "avg_fill_price": 100.0, "executedQty": "5"}},
        {"intent_id": "s4s", "timestamp": now_s - 4000.0, "decision": "SELL", "venue": "binance", "symbol": "ARBUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 495.0, "execution_payload": {"orderId": "o4s", "status": "FILLED", "avg_fill_price": 99.0, "executedQty": "5"}},
        # Outcome 6: BUY 50 -> SELL 51 (+2.00% gross, +1.92% net on Hyperliquid 8bps RT)
        {"intent_id": "s5b", "timestamp": now_s - 3000.0, "decision": "BUY", "venue": "hyperliquid", "symbol": "HYPEUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 500.0, "execution_payload": {"orderId": "o5b", "status": "FILLED", "avg_fill_price": 50.0, "executedQty": "10"}},
        {"intent_id": "s5s", "timestamp": now_s - 1000.0, "decision": "SELL", "venue": "hyperliquid", "symbol": "HYPEUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 510.0, "execution_payload": {"orderId": "o5s", "status": "FILLED", "avg_fill_price": 51.0, "executedQty": "10"}},
    ]
    sc_fee = evaluate_ai_decision_scorecard(sc_intents[2:4], now_ts=now_s, window_trades=5, scope="crypto")
    assert sc_fee["count"] == 1 and sc_fee["total_outcomes"] == 1
    assert sc_fee["avg_edge_pct"] == pytest.approx(-0.05, abs=0.01)
    assert sc_fee["net_usd"] == pytest.approx(-0.5, abs=0.05)

    # Default spot-only mode (allow_sell_reloads=False) counts only genuine BUY->SELL outcomes (no synthetic SELL->BUY short).
    sc_spot_stop = evaluate_ai_decision_scorecard(sc_intents[4:7], now_ts=now_s, window_trades=5, scope="crypto")
    assert sc_spot_stop["count"] == 1 and sc_spot_stop["losses"] == 1 and sc_spot_stop["unmatched_sells"] == 1
    sc_spot_full = evaluate_ai_decision_scorecard(sc_intents, now_ts=now_s, window_trades=5, scope="crypto")
    assert sc_spot_full["count"] == 5 and sc_spot_full["total_outcomes"] == 5 and sc_spot_full["unmatched_sells"] == 1

    # Explicit allow_sell_reloads=True retains SELL->BUY reload scoring and renders last 5/6.
    sc_reload_stop = evaluate_ai_decision_scorecard(
        sc_intents[4:7], now_ts=now_s, window_trades=5, scope="crypto", allow_sell_reloads=True
    )
    assert sc_reload_stop["count"] == 2 and sc_reload_stop["total_outcomes"] == 2
    assert sc_reload_stop["wins"] == 1 and sc_reload_stop["losses"] == 1 and sc_reload_stop["loss_streak"] == 1

    sc_full = evaluate_ai_decision_scorecard(
        sc_intents, now_ts=now_s, window_trades=5, scope="crypto", allow_sell_reloads=True
    )
    assert sc_full["count"] == 5
    assert sc_full["total_outcomes"] == 6
    assert sc_full["wins"] == 2 and sc_full["scratches"] == 1 and sc_full["losses"] == 2
    sc_line = format_ai_decision_scorecard_line(sc_full)
    assert sc_line.startswith("AI Decision Scorecard (48h, last 5/6): 2W/1BE/2L,")

    # 5. Oversized reload BUY split across reloaded_buys + pending_buys and closed by 1 SELL coalesces into ONE BUY->SELL
    split_reload_exit = [
        {"ts": 100.0, "inst_key": ("hyperliquid", "HYPE", ("USD",)), "side": "SELL", "px": 63.0, "qty": 2.919, "usd": 183.90},
        {"ts": 200.0, "inst_key": ("hyperliquid", "HYPE", ("USD",)), "side": "BUY", "px": 62.35, "qty": 11.158, "usd": 695.70},
        {"ts": 300.0, "inst_key": ("hyperliquid", "HYPE", ("USD",)), "side": "SELL", "px": 63.55, "qty": 11.158, "usd": 709.09},
    ]
    c_split, ob_split, os_split = match_filled_intent_rows_lifo(split_reload_exit)
    assert [p[0] for p in c_split] == ["SELL->BUY", "BUY->SELL"]
    assert c_split[1][1]["qty"] == pytest.approx(11.158, abs=1e-4)
    assert c_split[1][2]["usd"] == pytest.approx(709.09, abs=0.05)
    assert ob_split == [] and os_split == []

    # 6. Deep-book BTC ask wall ($360.7K at $60,100) is detected ahead of SELL @ $60,180
    from intelligence.sentiment.evaluators.tca_risk_evaluator import enrich_open_limit_orders_tca

    btc_orders = [
        {"venue": "binance", "symbol": "BTCUSDC", "side": "SELL", "price": 60180.0, "notional_usd": 2000.0}
    ]
    enrich_open_limit_orders_tca(
        btc_orders,
        {"BTCUSDC": {"price": 59950.0, "vol_1h_pct": 0.9}},
        {
            "BTCUSDC": {
                "best_bid": 59949.0,
                "best_ask": 59951.0,
                "spread_bps": 0.3,
                "ask_depth_usd": 4_756_000.0,
                "spot_vol_15m_usd": 3_962_000.0,
                "ask_wall_px": 60100.0,
                "ask_wall_usd": 360_700.0,
            }
        },
        now_ts=now_s,
    )
    assert btc_orders[0]["wall_queue_pos"] == "BEHIND_ASK_WALL"
    assert btc_orders[0]["recommended_front_run_px"] is not None
    assert btc_orders[0]["recommended_front_run_px"] < 60100.0

    # 7. Equity open limit orders NEVER emit synthetic wall queue traps / recommended_front_run_px
    eq_orders = [
        {"venue": "t212", "symbol": "NVDA_US_EQ", "side": "BUY", "price": 146.85, "notional_usd": 250.0}
    ]
    enrich_open_limit_orders_tca(
        eq_orders,
        {"NVDA_US_EQ": {"price": 148.00, "vol_1h_pct": 0.9}},
        {
            "NVDA_US_EQ": {
                "best_bid": 147.99,
                "best_ask": 148.01,
                "spread_bps": 1.4,
                "bid_depth_usd": 4_988_000.0,
                "spot_vol_15m_usd": 848_000_000.0,
                "bid_wall_px": 147.46,
                "bid_wall_usd": 1_450_000.0,
            }
        },
        now_ts=now_s,
    )
    assert "wall_queue_pos" not in eq_orders[0]
    assert "recommended_front_run_px" not in eq_orders[0]
    assert eq_orders[0]["fill_prob_1h_pct"] > 0.0

    # 8. Scorecard surfaces standalone unmatched SELL exits transparently without penalizing wins/losses
    unm_intents = [
        *sc_intents[2:4],
        {"intent_id": "u_s1", "timestamp": now_s - 2500.0, "decision": "SELL", "venue": "binance", "symbol": "SOLUSDC", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 800.0, "execution_payload": {"orderId": "ou1", "status": "FILLED", "avg_fill_price": 80.0, "executedQty": "10"}},
        {"intent_id": "u_s2", "timestamp": now_s - 2000.0, "decision": "SELL", "venue": "kraken", "symbol": "SPCXxUSD", "order_type": "LIMIT", "status": "EXECUTED", "clamped_notional_usd": 900.0, "execution_payload": {"orderId": "ou2", "status": "FILLED", "avg_fill_price": 130.0, "executedQty": "6.9"}},
    ]
    sc_unm = evaluate_ai_decision_scorecard(unm_intents, now_ts=now_s, window_trades=5, scope="crypto")
    assert sc_unm["count"] == 1 and sc_unm["unmatched_sells"] == 2
    assert ", excl_unmatched_sells=2" in format_ai_decision_scorecard_line(sc_unm)


def test_cross_section_coherence_futures_cash_close_lead_live_calibration_fees_and_sibling_agg_spot_cvd(tmp_path):
    """Verify Futures_Lead since-cash-close anchor, live fee_resolver in calibration TCA, and cross-venue sibling agg_spot_cvd reconciliation."""
    from intelligence.sentiment.collectors.macro_telemetry_collector import MacroBenchmarksSnapshotCollector
    from intelligence.sentiment.evaluators.macro_telemetry_evaluator import compute_futures_premarket_lead
    from intelligence.sentiment.evaluators.microstructure_evaluator import reconcile_sibling_flow_and_liq_regimes
    from providers.ai_survival_guard import evaluate_ai_calibration_feedback

    now_s = 1_795_676_000.0
    cash_close_ts = int(now_s - 6 * 3600)
    fut_now_ts = int(now_s - 600)

    # 1. MacroBenchmarksSnapshotCollector computes exact since_cash_close_pct for ES=F/NQ=F vs SPY/QQQ close;
    #    FuturesPremarketLeadEvaluator uses it instead of subtracting 6h-shifted 24h rolling windows.
    def _mock_yahoo_holiday(url, timeout=3.5, headers=None):
        if "/SPY?" in url:
            return {
                "chart": {
                    "result": [{
                        "meta": {"regularMarketPrice": 716.70, "regularMarketChangePercent": 0.23, "marketState": "CLOSED"},
                        "timestamp": [cash_close_ts - 3600, cash_close_ts],
                        "indicators": {"quote": [{"open": [715.0, 716.0], "high": [717.0, 717.5], "low": [714.5, 715.5], "close": [715.2, 716.70], "volume": [1000, 1200]}]},
                    }]
                }
            }
        if "/QQQ?" in url:
            return {
                "chart": {
                    "result": [{
                        "meta": {"regularMarketPrice": 633.93, "regularMarketChangePercent": -0.23, "marketState": "CLOSED"},
                        "timestamp": [cash_close_ts - 3600, cash_close_ts],
                        "indicators": {"quote": [{"open": [635.0, 634.5], "high": [636.0, 635.0], "low": [633.0, 633.2], "close": [635.1, 633.93], "volume": [1000, 1200]}]},
                    }]
                }
            }
        if "/ES%3DF?" in url or "/ES=F?" in url:
            return {
                "chart": {
                    "result": [{
                        "meta": {"regularMarketPrice": 7221.5, "regularMarketChangePercent": 0.36, "marketState": "REGULAR"},
                        "timestamp": [cash_close_ts - 3600, cash_close_ts, fut_now_ts],
                        "indicators": {"quote": [{"open": [7200.0, 7215.0, 7220.0], "high": [7216.0, 7222.0, 7225.0], "low": [7198.0, 7210.0, 7218.0], "close": [7210.0, 7215.0, 7221.5], "volume": [500, 600, 700]}]},
                    }]
                }
            }
        if "/NQ%3DF?" in url or "/NQ=F?" in url:
            # NQ=F is +0.49% 24h vs QQQ -0.23% 24h (naive diff +0.72%), but only +0.10% since QQQ closed at cash_close_ts!
            return {
                "chart": {
                    "result": [{
                        "meta": {"regularMarketPrice": 26227.0, "regularMarketChangePercent": 0.49, "marketState": "REGULAR"},
                        "timestamp": [cash_close_ts - 3600, cash_close_ts, fut_now_ts],
                        "indicators": {"quote": [{"open": [26150.0, 26200.0, 26210.0], "high": [26210.0, 26230.0, 26240.0], "low": [26140.0, 26190.0, 26205.0], "close": [26180.0, 26200.0, 26227.0], "volume": [500, 600, 700]}]},
                    }]
                }
            }
        return {}

    snap = MacroBenchmarksSnapshotCollector().collect(
        cachedb_dir=str(tmp_path), now_ts=now_s, allow_network=True, persist=False, fetch_fn=_mock_yahoo_holiday
    )
    assert snap is not None
    assert snap["items"]["NQ=F"]["since_cash_close_pct"] == pytest.approx(0.10, abs=0.01)
    assert snap["items"]["ES=F"]["since_cash_close_pct"] == pytest.approx(0.09, abs=0.01)
    assert "futures_lead_pct" not in snap

    # Genuine +0.65% futures rally since cash close IS reported accurately
    snap_gap = {
        "items": {
            "QQQ": {"price": 633.93, "chg_24h_pct": -0.23, "market_state": "CLOSED", "last_bar_ts": cash_close_ts},
            "NQ=F": {"price": 26370.0, "chg_24h_pct": 0.49, "since_cash_close_pct": 0.65, "last_bar_ts": fut_now_ts},
        }
    }
    gap_res = compute_futures_premarket_lead(snap_gap)
    assert gap_res["futures_lead_pct"] == pytest.approx(0.65)
    assert gap_res["futures_lead_regime"] == "FUTURES_PREMARKET_GAP_UP"

    # 2. evaluate_ai_calibration_feedback honors live persisted fee_resolver (7.5bps Binance VIP0_BNB, 22bps Kraken PRO_LIVE)
    cal_intents = [
        {
            "intent_id": "fee_b1",
            "timestamp": now_s - 3600.0,
            "decision": "BUY",
            "venue": "binance",
            "symbol": "BTCUSDC",
            "order_type": "LIMIT",
            "limit_price": 60000.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 600.0,
            "execution_payload": {"orderId": "fb1", "status": "FILLED", "avg_fill_price": 60000.0, "executedQty": "0.01"},
        },
        {
            "intent_id": "fee_k1",
            "timestamp": now_s - 1800.0,
            "decision": "BUY",
            "venue": "kraken",
            "symbol": "HYPEUSD",
            "order_type": "LIMIT",
            "limit_price": 60.0,
            "status": "EXECUTED",
            "clamped_notional_usd": 600.0,
            "execution_payload": {"orderId": "fk1", "status": "FILLED", "avg_fill_price": 60.0, "executedQty": "10.0"},
        },
    ]
    live_fee_fn = lambda v, s, ot: {"binance": 15.0, "kraken": 44.0}.get(v)
    cal = evaluate_ai_calibration_feedback(
        cal_intents, now_ts=now_s, live_prices={"BTCUSDC": 60500.0, "HYPEUSD": 60.5}, scope="crypto", fee_resolver=live_fee_fn
    )
    assert cal["venue_tca"]["binance"]["avg_leg_fee_bps"] == pytest.approx(7.5)
    assert cal["venue_tca"]["kraken"]["avg_leg_fee_bps"] == pytest.approx(22.0)

    # 3. Cross-venue sibling agg_spot_cvd_15m reconciles Hyperliquid + Kraken + Binance USDT without double-counting and stays idempotent
    micro = {
        "HYPEUSDC": {
            "venue": "hyperliquid",
            "ob_mid_price": 60.9555,
            "bid_depth_usd": 10_000_000.0,
            "ask_depth_usd": 9_000_000.0,
            "spot_cvd_15m_usd": -169_700.0,
            "spot_vol_15m_usd": 482_100.0,
            "spot_cvd_source": "real_spot",
            "agg_spot_cvd_15m_usd": -252_500.0,
            "agg_spot_vol_15m_usd": 702_400.0,
            "agg_spot_cvd_source": "hyperliquid+bn_usdt",
        },
        "HYPEUSD": {
            "venue": "kraken",
            "ob_mid_price": 60.94,
            "bid_depth_usd": 1_940_000.0,
            "ask_depth_usd": 748_000.0,
            "spot_cvd_15m_usd": -18_600.0,
            "spot_vol_15m_usd": 71_500.0,
            "spot_cvd_source": "real_spot",
            "agg_spot_cvd_15m_usd": -101_400.0,
            "agg_spot_vol_15m_usd": 292_000.0,
            "agg_spot_cvd_source": "kraken+bn_usdt",
        },
    }
    pt = {"HYPEUSDC": {"price": 60.9555, "chg_15m_pct": -0.46}, "HYPEUSD": {"price": 60.94, "chg_15m_pct": -0.51}}
    reconcile_sibling_flow_and_liq_regimes(micro, pt)
    reconcile_sibling_flow_and_liq_regimes(micro, pt)  # Idempotency check
    assert micro["HYPEUSDC"]["spot_cvd_15m_usd"] == pytest.approx(-169_700.0)
    assert micro["HYPEUSD"]["spot_cvd_15m_usd"] == pytest.approx(-18_600.0)
    assert micro["HYPEUSDC"]["agg_spot_cvd_15m_usd"] == pytest.approx(-271_100.0)
    assert micro["HYPEUSD"]["agg_spot_cvd_15m_usd"] == pytest.approx(-271_100.0)
    assert micro["HYPEUSDC"]["agg_spot_vol_15m_usd"] == pytest.approx(773_900.0)
    assert micro["HYPEUSD"]["agg_spot_vol_15m_usd"] == pytest.approx(773_900.0)
    assert micro["HYPEUSDC"]["agg_spot_cvd_source"] == "hyperliquid+kraken+bn_usdt"
    assert micro["HYPEUSD"]["agg_spot_cvd_source"] == "hyperliquid+kraken+bn_usdt"


def test_crypto_prompt_var_24_7_xstock_at_spot_arrival_shortfall_section_clock_and_3b_liq_anchor():
    """Verify:
    1. 24/7 Kraken tokenized xStocks (SPCXxUSD) scale vol_1h_pct by sqrt(24) and span_7d_pct by sqrt(7)
       in PortfolioRiskEngine instead of NYSE 6.5h/5d RTH equity factors.
    2. extract_fill_execution_slippage includes at-spot LIMIT fills (reference_price == limit_price)
       in arrival_sf_bps instead of dropping them as None.
    3. Section 1 macro ages align to Section 0 evaluated_at_ts (including sentiment_advisor live_btc_flow_delta).
    4. Section 3B liq_clusters distances share the same ob_mid anchor as bid_wall/ask_wall on the same line.
    """
    import math
    from types import SimpleNamespace

    from intelligence.sentiment.evaluators.tca_risk_evaluator import compute_enterprise_portfolio_risk_metrics
    from orchestratorOS.supervisor.prompt_sections import (
        _format_macro_and_news_section,
        _format_microstructure_section,
    )
    from providers.ai_survival_guard import (
        evaluate_ai_calibration_feedback,
        extract_fill_execution_slippage,
    )

    # 1. 24/7 xStock SPCXxUSD vs 6.5h RTH SPCX_US_EQ VaR scaling
    ps_xstock = {
        "tradable_positions": [
            {"venue": "kraken", "symbol": "SPCXxUSD", "base": "SPCXx", "free_base": 10.0, "price": 150.0, "value_usd": 1500.0},
        ],
        "venue_quote_cash": {"kraken:USD": {"venue": "kraken", "asset": "USD", "free": 8500.0}},
    }
    ps_rth = {
        "tradable_positions": [
            {"venue": "t212", "symbol": "SPCX_US_EQ", "base": "SPCX", "free_base": 10.0, "price": 150.0, "value_usd": 1500.0},
        ],
        "venue_quote_cash": {"t212:USD": {"venue": "t212", "asset": "USD", "free": 8500.0}},
    }
    risk_xs = compute_enterprise_portfolio_risk_metrics(
        ps_xstock, {"SPCXxUSD": {"price": 150.0, "vol_1h_pct": 1.0, "corr_btc_24h": 0.4}}, {}
    )
    risk_rth = compute_enterprise_portfolio_risk_metrics(
        ps_rth, {"SPCX_US_EQ": {"price": 150.0, "vol_1h_pct": 1.0, "corr_btc_24h": 0.4}}, {}
    )
    assert risk_xs["intraday_var_95_usd"] == pytest.approx(1500.0 * (math.sqrt(24.0) / 100.0) * 1.645, abs=0.05)
    assert risk_rth["intraday_var_95_usd"] == pytest.approx(1500.0 * (math.sqrt(6.5) / 100.0) * 1.645, abs=0.05)
    assert risk_xs["intraday_var_95_usd"] / risk_rth["intraday_var_95_usd"] == pytest.approx(math.sqrt(24.0 / 6.5), abs=0.02)

    # 2. At-spot LIMIT fills (reference_price == limit_price) retained in arrival_sf_bps
    lim_s, arr_s, mkt_s = extract_fill_execution_slippage(
        {"limit_price": 173.7, "reference_price": 173.7},
        side="SELL",
        exec_px=173.7,
        order_type="LIMIT",
    )
    assert lim_s == pytest.approx(0.0, abs=1e-6)
    assert arr_s == pytest.approx(0.0, abs=1e-6)
    assert mkt_s is None

    now_s = 1_795_676_500.0
    cal_intents = [
        {
            "intent_id": "at_spot_sell",
            "timestamp": now_s - 3600.0,
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "limit_price": 60000.0,
            "reference_price": 60000.0,
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "bn_1", "status": "FILLED", "executedQty": "0.0166", "avg_fill_price": 60000.0},
        },
        {
            "intent_id": "passive_sell",
            "timestamp": now_s - 1800.0,
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "limit_price": 60600.0,
            "reference_price": 60000.0,
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "bn_2", "status": "FILLED", "executedQty": "0.0165", "avg_fill_price": 60600.0},
        },
    ]
    cal_res = evaluate_ai_calibration_feedback(cal_intents, now_ts=now_s, scope="crypto")
    # Average of 0.0 bps and -100.0 bps = -50.0 bps (instead of -100.0 bps when at-spot fill was dropped)
    assert cal_res["venue_tca"]["binance"]["avg_arrival_shortfall_bps"] == pytest.approx(-50.0, abs=0.5)

    # 3. Section 1 macro ages align to Section 0 evaluated_at_ts (even if age_min was pre-stamped 90s earlier)
    eval_now = 1_795_676_500.0
    sensors_stub = SimpleNamespace(
        evaluated_at_ts=eval_now,
        fear_greed={"value": 11, "classification": "Extreme Fear", "trend_7d_change": -1, "ts": eval_now - 150.0, "age_min": 1.0},
        market_breadth={
            "advance_ratio": 0.89,
            "median_change_pct": 3.0,
            "mean_change_pct": 3.2,
            "dispersion_std": 4.0,
            "advancing": 41,
            "total_symbols": 46,
            "ts": eval_now - 150.0,
            "age_min": 1.0,
        },
        sentiment_advisor={
            "confidence": 0.74,
            "ts": eval_now - 1350.0,
            "age_min": 21.0,
            "live_flow_divergence": "(taker_ratio=1.01, cvd_15m=+0.59M vs 21.0m-old summary)",
            "summary": "Calm tape.",
        },
        geopolitical_threat={"risk_score": 0.15, "ts": eval_now - 2208.0, "age_min": 35.3, "summary": "No escalation."},
        macro_benchmarks={"summary_line": "SPY=$716.70 (+0.23% 24h)", "ts": eval_now - 144.0, "age_min": 0.9},
        etf_flows={"summary_line": "BTC_ETF: -$453.00M", "ts": eval_now - 750.0, "age_min": 11.0},
        macro_calendar={"session_label": "EU", "next_high_impact_event": "London Fix", "fomc_today": False},
        breaking_news=[],
        macro_and_sentiment={},
        portfolio_summary={},
        microstructure={},
    )
    sec1_txt = "\n".join(_format_macro_and_news_section(sensors_stub, "crypto", now_ts=eval_now))
    assert "Fear & Greed: 11 (Extreme Fear, 7d_chg=-1, age=2.5m)" in sec1_txt
    assert "Market Breadth:" in sec1_txt and "age=2.5m" in sec1_txt
    assert "Macro Sentiment Advisor: conf=0.74, age=22.5m | live_btc_flow_delta=(taker_ratio=1.01, cvd_15m=+0.59M vs 22.5m-old summary)" in sec1_txt
    assert "Geopolitical Threat Shield: risk_score=0.15, age=36.8m" in sec1_txt
    assert "SPY=$716.70 (+0.23% 24h) (age=2.4m)" in sec1_txt
    assert "BTC_ETF: -$453.00M (fetched=12.5m)" in sec1_txt

    # 4. Section 3B liq_clusters distances share ob_mid anchor with bid_wall/ask_wall on the same line
    ms_3b = {
        "ADAUSDC": {
            "ob_imbalance": 0.61,
            "bid_depth_usd": 133608.0,
            "ask_depth_usd": 84978.0,
            "bid_wall_px": 0.147,
            "bid_wall_usd": 19645.0,
            "ask_wall_px": 0.1484,
            "ask_wall_usd": 17434.0,
            "best_bid": 0.148,
            "best_ask": 0.1481,
            "ob_mid_price": 0.14805,
            "spread_bps": 6.75,
            "_ob_raw_ts": eval_now - 5.0,
            "long_liq_px": 0.144291,
            "long_liq_usd": 453700.0,
            "long_liq_dist_pct": -2.37,  # stale vs cur_px=0.1478; vs ob_mid=0.14805 it is -2.54%
            "short_liq_px": 0.149702,
            "short_liq_usd": 332000.0,
            "short_liq_dist_pct": 1.29,  # stale vs cur_px=0.1478; vs ob_mid=0.14805 it is +1.12%
            "liq_source": "model_est",
        }
    }
    pt_3b = {"ADAUSDC": {"price": 0.1478}}
    # Synthetic model_est liq_clusters are suppressed from the AI prompt; real exchange-backed liq_clusters share ob_mid anchor.
    sec3b_synth = "\n".join(_format_microstructure_section(ms_3b, pt_3b, now_ts=eval_now, asset_scope="crypto"))
    assert "bid_wall=0.147 ($19.6K, dist=-0.71%)" in sec3b_synth
    assert "liq_clusters(" not in sec3b_synth
    ms_3b["ADAUSDC"]["liq_source"] = "coinglass"
    sec3b_txt = "\n".join(_format_microstructure_section(ms_3b, pt_3b, now_ts=eval_now, asset_scope="crypto"))
    assert "bid_wall=0.147 ($19.6K, dist=-0.71%)" in sec3b_txt
    assert "long_liq=$0.144291[$453.7K, -2.54%]" in sec3b_txt
    assert "short_liq=$0.149702[$332.0K, +1.12%]" in sec3b_txt


def test_crypto_prompt_pass2_real_spot_cvd_zero_vol_and_holiday_clickbait(tmp_path):
    """Pass 2 live crypto prompt audit regressions:
    1. Synchronized real-spot + perp selling/buying overrides contradictory cvd_regime absorption labels.
    2. Explicit zero 15m spot volume on real_spot (e.g. illiquid SPCXxUSD) is preserved & rendered as spot_vol_15m=$0.
    3. Holiday market-hours clickbait headlines are filtered out of breaking news without suppressing real tariff news.
    """
    from intelligence.macro.lexicon_ssot import (
        has_financial_or_geopolitical_context,
        is_off_topic_general_news_title,
    )
    from intelligence.sentiment.collectors.microstructure_collector import load_symbol_microstructure
    from intelligence.sentiment.evaluators.microstructure_evaluator import (
        enrich_microstructure_cvd,
        format_spot_volume_rvol_parts,
    )

    # 1a. Live ADAUSDC pattern: perp + local real_spot + agg_spot all selling must not emit spot_absorbing
    ada_sell = {
        "ob_imbalance": 0.588,
        "bid_depth_usd": 136431.0,
        "ask_depth_usd": 95554.0,
        "taker_buy_sell_ratio": 0.9062,
        "cvd_15m_usd": -39200.0,
        "cvd_5m_usd": 108500.0,
        "cvd_1h_usd": -211500.0,
        "spot_cvd_15m_usd": -9500.0,
        "spot_cvd_source": "real_spot",
        "spot_vol_15m_usd": 26600.0,
        "agg_spot_cvd_15m_usd": -183600.0,
        "agg_spot_vol_15m_usd": 298500.0,
        "funding_rate": 0.0001,
    }
    enrich_microstructure_cvd(ada_sell, {"price": 0.1478, "chg_15m_pct": 0.07})
    assert ada_sell["cvd_regime"] == "aggressive_market_dumps"
    assert ada_sell["spot_perp_flow_regime"] == "SYNCHRONIZED_SPOT_PERP_SELLING"

    # 1a-alt. Perp-heavy altcoin (10x perp CVD vs spot volume): >=10% real-spot directional sell still overrides spot_absorbing
    ada_perp_heavy = {
        "ob_imbalance": 0.591,
        "bid_depth_usd": 135989.0,
        "ask_depth_usd": 94103.0,
        "taker_buy_sell_ratio": 0.72,
        "cvd_15m_usd": -424948.0,
        "spot_cvd_15m_usd": -1436.0,
        "spot_cvd_source": "real_spot",
        "spot_vol_15m_usd": 7214.0,
        "agg_spot_cvd_15m_usd": -24513.0,
        "agg_spot_vol_15m_usd": 181058.0,
        "funding_rate": 0.0001,
    }
    enrich_microstructure_cvd(ada_perp_heavy, {"price": 0.14785, "chg_15m_pct": 0.05})
    assert ada_perp_heavy["cvd_regime"] == "aggressive_market_dumps"
    assert ada_perp_heavy["spot_perp_flow_regime"] == "SYNCHRONIZED_SPOT_PERP_SELLING"

    # 1b. Symmetric buy-side override: perp + real_spot both buying overrides ask_absorbing
    sym_buy = {
        "ob_imbalance": 0.45,
        "bid_depth_usd": 90000.0,
        "ask_depth_usd": 110000.0,
        "taker_buy_sell_ratio": 1.12,
        "cvd_15m_usd": 40000.0,
        "spot_cvd_15m_usd": 12000.0,
        "spot_cvd_source": "real_spot",
        "spot_vol_15m_usd": 18000.0,
        "agg_spot_cvd_15m_usd": 150000.0,
        "agg_spot_vol_15m_usd": 210000.0,
        "funding_rate": 0.0001,
    }
    enrich_microstructure_cvd(sym_buy, {"price": 1.0, "chg_15m_pct": 0.0})
    assert sym_buy["cvd_regime"] == "aggressive_buying"
    assert sym_buy["spot_perp_flow_regime"] == "SYNCHRONIZED_SPOT_PERP_BUYING"

    # 1c. Genuine real-spot absorption (perp selling absorbed by real spot buying) remains spot_absorbing
    btc_abs = {
        "ob_imbalance": 0.588,
        "bid_depth_usd": 136431.0,
        "ask_depth_usd": 95554.0,
        "taker_buy_sell_ratio": 0.9062,
        "cvd_15m_usd": -39200.0,
        "spot_cvd_15m_usd": 12000.0,
        "spot_cvd_source": "real_spot",
        "spot_vol_15m_usd": 30000.0,
        "agg_spot_cvd_15m_usd": 95000.0,
        "agg_spot_vol_15m_usd": 250000.0,
        "funding_rate": 0.00005,
    }
    enrich_microstructure_cvd(btc_abs, {"price": 60494.0, "chg_15m_pct": 0.07})
    assert btc_abs["cvd_regime"] == "spot_absorbing"
    assert btc_abs["spot_perp_flow_regime"] == "INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE"

    # 2. Zero 15m spot volume on real_spot (illiquid SPCXxUSD) is preserved through collector, evaluator, and formatter
    ob_spcx = {
        "symbol": "SPCXxUSD",
        "mid_price": 128.225,
        "best_bid": 128.2,
        "best_ask": 128.25,
        "spread_bps": 3.9,
        "imbalance_ratio": 0.506,
        "bid_depth_usd": 99468.0,
        "ask_depth_usd": 97297.0,
        "spot_cvd_15m_usd": 0.0,
        "spot_cvd_source": "real_spot",
        "spot_vol_15m_usd": 0.0,
        "ts": 1795677700.0,
    }
    m_spcx = load_symbol_microstructure(str(tmp_path), "SPCXxUSD", ob=ob_spcx)
    assert isinstance(m_spcx, dict)
    assert m_spcx["spot_cvd_source"] == "real_spot"
    assert m_spcx["spot_vol_15m_usd"] == 0.0
    enrich_microstructure_cvd(
        m_spcx,
        {"price": 128.225, "spot_vol_24h_avg_15m_usd": 11000.0, "spot_vol_1h_usd": 2200.0, "rvol_1h": 0.05},
    )
    assert m_spcx["spot_vol_15m_usd"] == 0.0
    assert m_spcx["rvol_15m"] == 0.0
    parts = format_spot_volume_rvol_parts(m_spcx, lambda v: f"${v:,.0f}")
    assert parts[0] == "spot_vol_15m=$0 (rvol_15m=0.00x)"
    assert parts[1] == "spot_vol_1h=$2,200 (rvol_1h=0.05x)"
    # Non-real_spot 0.0 volume stays omitted
    assert format_spot_volume_rvol_parts({"spot_vol_15m_usd": 0.0}, lambda v: f"${v:,.0f}") == []

    # 3. Holiday market-hours clickbait is filtered while genuine tariff headlines stay eligible
    clickbait = "Is the stock market open for Thanksgiving? The answer might surprise you."
    assert has_financial_or_geopolitical_context(clickbait) is False
    assert is_off_topic_general_news_title(clickbait) is True
    assert has_financial_or_geopolitical_context("US announces new tariffs on host of countries including China") is True


def test_crypto_prompt_pass4_arb_ob_freshness_live_fut_lead_and_essay_severity_filter():
    """Pass 4 live crypto prompt coherence regressions:
    1. compute_cross_venue_arb_metrics uses formulaic OB freshness budget (2 * orderbook_interval_sec = 30s)
       so same-sweep L2 orderbooks (~17s/19s old, 2.3s skew) compute true L2 arb instead of flipping sign on stale spot.
    2. Section 1 Macro Sentiment Advisor live_btc_flow_delta appends live Fut_Lead when stale summary cites Fut
       or live Futures_Lead is active.
    3. Editorial opinion / feature / ICC-judge profile headlines are excluded from high-severity crisis keywords
       while real kinetic drone/warship strikes and nuclear arsenal escalation stay high-severity.
    """
    from types import SimpleNamespace
    from intelligence.macro.lexicon_ssot import match_high_severity_keywords
    from intelligence.sentiment.evaluators.microstructure_evaluator import compute_cross_venue_arb_metrics
    from orchestratorOS.supervisor.prompt_sections import _format_macro_and_news_section

    now_s = 1_795_678_000.0
    # 1. Same-sweep L2 books (16.9s & 19.2s old, 2.3s skew) must use L2 mids (+0.7bps), not stale Kraken last trade (-5.6bps)
    micro_arb = {
        "HYPEUSDC": {
            "venue": "hyperliquid",
            "ob_mid_price": 61.0695,
            "_ob_raw_ts": now_s - 16.9,
            "spread_bps": 0.16,
        },
        "HYPEUSD": {
            "venue": "kraken",
            "ob_mid_price": 61.065,
            "_ob_raw_ts": now_s - 19.2,
            "spread_bps": 1.64,
        },
    }
    pt_arb = {"HYPEUSDC": {"price": 61.0555}, "HYPEUSD": {"price": 61.09}}
    compute_cross_venue_arb_metrics("HYPEUSDC", micro_arb["HYPEUSDC"], pt_arb["HYPEUSDC"], micro_arb, pt_arb, now_ts=now_s)
    compute_cross_venue_arb_metrics("HYPEUSD", micro_arb["HYPEUSD"], pt_arb["HYPEUSD"], micro_arb, pt_arb, now_ts=now_s)
    assert micro_arb["HYPEUSDC"]["cross_venue_arb_bps"] == pytest.approx(0.7, abs=0.1)
    assert micro_arb["HYPEUSD"]["cross_venue_arb_bps"] == pytest.approx(-0.7, abs=0.1)

    # 2. Section 1 live_btc_flow_delta reconciles stale 'Fut +0.67%' in aged summary with live Fut_Lead
    mb_live = {
        "ts": now_s - 60.0,
        "coinbase_premium_bps": -1.9,
        "items": {
            "SPY": {"price": 716.70, "chg_24h_pct": 0.23, "market_state": "CLOSED", "bar_age_min": 380.0},
            "QQQ": {"price": 633.93, "chg_24h_pct": -0.23, "market_state": "CLOSED", "bar_age_min": 380.0},
            "ES=F": {"price": 7213.25, "chg_24h_pct": 0.24, "since_cash_close_pct": -0.30, "bar_age_min": 12.0},
            "NQ=F": {"price": 26182.50, "chg_24h_pct": 0.32, "since_cash_close_pct": -0.32, "bar_age_min": 12.0},
        },
    }
    sec1_fut = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor={
                    "confidence": 0.76,
                    "ts": now_s - 1320.0,
                    "summary": "BTC $60.4k <6h low, CB -2.4bps, Fut +0.67%.",
                },
                geopolitical_threat=None,
                macro_benchmarks=mb_live,
                microstructure={"BTCUSDC": {"taker_buy_sell_ratio": 0.94, "cvd_15m_usd": -2_250_000.0}},
                breaking_news=[],
            ),
            asset_scope="crypto",
            now_ts=now_s,
        )
    )
    assert "CB_Prem=-1.9bps, Fut_Lead=-0.32% vs 22.0m-old summary" in sec1_fut

    # 3. Opinion/feature essays and ICC-judge profiles do not match high-severity crisis keywords,
    #    while real kinetic strikes and nuclear arsenal expansion still match.
    assert match_high_severity_keywords("The world must choose between nuclear abolition and nuclear catastrophe") == ()
    assert match_high_severity_keywords("How Silicon Valley became central to Israel's war on Palestinians") == ()
    assert match_high_severity_keywords("ICC judge Kimberly Prost tries war crimes. She's a target of US sanctions") == ()
    assert match_high_severity_keywords("Two Libyan sailors die after Ukrainian drone strike on Russian warship in Benghazi") != ()
    assert match_high_severity_keywords("North Korea's Kim calls for nuclear arsenal expansion, says status 'will never change'") != ()
    assert match_high_severity_keywords("US imposes new treasury sanctions package targeting Russian oil exports") != ()


def test_pass5_futures_since_close_and_lexicon_noise_coherence() -> None:
    """Verify ES=F/NQ=F surface since_close inside the Futures_Lead deadband and curly-apostrophe/mining/central noise is filtered."""
    from types import SimpleNamespace
    from intelligence.macro.lexicon_ssot import has_financial_or_geopolitical_context
    from intelligence.sentiment.evaluators.macro_telemetry_evaluator import (
        format_macro_benchmarks_summary_line,
    )
    from orchestratorOS.supervisor.prompt_sections import _format_macro_and_news_section

    now_s = 1_795_680_000.0
    # 1. ES=F / NQ=F surface since_cash_close_pct when SPY/QQQ are CLOSED and 24h settlement diverges (>=0.15pp)
    mb_deadband = {
        "ts": now_s - 60.0,
        "coinbase_premium_bps": -2.7,
        "items": {
            "SPY": {"price": 716.70, "chg_24h_pct": 0.23, "market_state": "CLOSED", "bar_age_min": 418.4},
            "QQQ": {"price": 633.93, "chg_24h_pct": -0.23, "market_state": "CLOSED", "bar_age_min": 418.3},
            "ES=F": {"price": 7225.25, "chg_24h_pct": 0.41, "since_cash_close_pct": -0.14, "bar_age_min": 11.0},
            "NQ=F": {"price": 26254.50, "chg_24h_pct": 0.59, "since_cash_close_pct": 0.05, "bar_age_min": 11.0},
        },
    }
    mb_line = format_macro_benchmarks_summary_line(mb_deadband)
    assert "ES=F=$7,225.25 (+0.41% 24h, -0.14% since_close, delayed=11m)" in mb_line
    assert "NQ=F=$26,254.50 (+0.59% 24h, +0.05% since_close, delayed=11m)" in mb_line
    assert "Futures_Lead=" not in mb_line

    # Omit redundant since_close when it agrees with 24h (<0.15pp) or when cash ETF is live REGULAR RTH
    mb_rth = {
        "ts": now_s - 30.0,
        "items": {
            "SPY": {"price": 716.70, "chg_24h_pct": 0.23, "market_state": "REGULAR", "bar_age_min": 1.0},
            "QQQ": {"price": 633.93, "chg_24h_pct": 0.50, "market_state": "CLOSED", "bar_age_min": 418.0},
            "ES=F": {"price": 7225.25, "chg_24h_pct": 0.41, "since_cash_close_pct": -0.14, "bar_age_min": 11.0},
            "NQ=F": {"price": 26254.50, "chg_24h_pct": 0.59, "since_cash_close_pct": 0.55, "bar_age_min": 11.0},
        },
    }
    assert "since_close" not in format_macro_benchmarks_summary_line(mb_rth)

    # 2. Stale Macro Sentiment Advisor summary citing 'ES/NQ +0.45%/+0.63%' gets reconciled with live Fut_Lead=+0.05%
    sec1_deadband = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor={
                    "confidence": 0.72,
                    "ts": now_s - 1464.0,
                    "summary": "Breadth 89.1%, ES/NQ +0.45%/+0.63%, 15m/1h tr 1.39/1.01.",
                },
                geopolitical_threat=None,
                macro_benchmarks=mb_deadband,
                microstructure={"BTCUSDC": {"taker_buy_sell_ratio": 0.60, "cvd_15m_usd": -14_190_000.0}},
                breaking_news=[],
            ),
            asset_scope="crypto",
            now_ts=now_s,
        )
    )
    assert "CB_Prem=-2.7bps, Fut_Lead=+0.05% vs 24.4m-old summary" in sec1_deadband

    # 3. Curly-apostrophe clickbait, local gold-mine flood, and non-financial 'central' prose are excluded;
    #    central bank rate decisions, bullion market moves, and equity wraps remain included.
    assert not has_financial_or_geopolitical_context(
        "Wealthy Europeans look beyond stocks amid AI selloff. Here\u2019s where they\u2019re investing"
    )
    assert not has_financial_or_geopolitical_context(
        "What\u2019s open and closed on Thanksgiving Day 2026: banks and stock market"
    )
    assert not has_financial_or_geopolitical_context(
        "At least 13 dead in Indonesia gold mine flood as rescue efforts intensify"
    )
    assert not has_financial_or_geopolitical_context(
        "How Silicon Valley became central to Israel\u2019s war on Palestinians"
    )
    assert has_financial_or_geopolitical_context(
        "South Korea\u2019s central bank hikes interest rates amid AI chip boom"
    )
    assert has_financial_or_geopolitical_context(
        "Central Bank of Japan keeps policy rate unchanged"
    )
    assert has_financial_or_geopolitical_context(
        "Gold surges 3% to record high as Treasury yields slide"
    )
    assert has_financial_or_geopolitical_context(
        "Stocks, Nasdaq Futures Climb as AI Trade Rebounds: Markets Wrap"
    )


def test_pass6_sentiment_advisor_real_vol_vp_and_geo_shield_macro_delta(tmp_path) -> None:
    """Verify SentimentAdvisor upgrades BTC/ETH VP to REAL_VOL matching crypto executor and aged Geo Shield flags live futures/skew divergence."""
    import re
    from types import SimpleNamespace
    from cachepaths import cache_24_price_filename, cache_ohlc_24h_filename
    from intelligence.sentiment.sentiment_advisor import SentimentAdvisor
    from orchestratorOS.supervisor.prompt_sections import _format_macro_and_news_section
    from state_io import save_json_state

    now_s = 1_795_682_400.0
    # 1. SentimentAdvisor upgrades TPO VP to REAL_VOL using cached 24h OHLCV (matching auto_cryptotrade_executor)
    prices_dir = tmp_path / "prices"
    prices_dir.mkdir(parents=True, exist_ok=True)
    # Time spent mostly around 60750 (so TPO POC ~= 60750), while heavy real volume occurred at 60180 (REAL_VOL POC ~= 60180)
    pts_24h = []
    ohlc_24h = []
    for i in range(96):
        ts_ms = int((now_s - (95 - i) * 900.0) * 1000.0)
        px = 60180.0 if i < 20 else 60750.0
        vol = 5000.0 if i < 20 else 50.0
        pts_24h.append([ts_ms, px])
        ohlc_24h.append([ts_ms, px, vol])
    save_json_state(str(prices_dir / cache_24_price_filename("BTCUSDC", ext=".json")), {"items": {"BTCUSDC": pts_24h}})
    save_json_state(str(prices_dir / cache_ohlc_24h_filename("BTCUSDC")), {"points": ohlc_24h})

    class _CaptureClient:
        def __init__(self) -> None:
            self.last_prompt = ""

        def query_json(self, prompt: str, **kwargs):
            self.last_prompt = prompt
            return {
                "market_bias": "NEUTRAL",
                "risk_level": "MODERATE",
                "confidence": 0.7,
                "summary": "Balanced tape.",
                "key_risks": [],
                "recommended_action": "HOLD",
            }

    cap = _CaptureClient()
    adv = SentimentAdvisor(
        llm_client=cap,
        cache_file=str(tmp_path / "macro" / "sentiment_eval.json"),
        start_sync=False,
    )
    adv.review(now_ts=now_s, force_refresh=True, allow_llm=True)
    m_vp = re.search(r"BTC Intraday Structure:.*VP\(VAL=\$([0-9.]+), POC=\$([0-9.]+), VAH=\$([0-9.]+)\)", cap.last_prompt)
    assert m_vp is not None
    poc_val = float(m_vp.group(2))
    assert abs(poc_val - 60180.0) < 100.0, f"Expected REAL_VOL POC near 60180, got {poc_val}"

    # 2. Aged Geopolitical Threat Shield claiming advancing futures & steady vol gets live_macro_delta when live Fut_Lead turned negative & skew jumped
    mb_bear = {
        "ts": now_s - 120.0,
        "btc_skew_25d_pct": 5.62,
        "items": {
            "SPY": {"price": 716.70, "chg_24h_pct": 0.23, "market_state": "CLOSED", "bar_age_min": 450.0},
            "QQQ": {"price": 633.93, "chg_24h_pct": -0.23, "market_state": "CLOSED", "bar_age_min": 450.0},
            "ES=F": {"price": 7219.00, "chg_24h_pct": 0.32, "since_cash_close_pct": -0.23, "bar_age_min": 12.0},
            "NQ=F": {"price": 26174.50, "chg_24h_pct": 0.28, "since_cash_close_pct": -0.26, "bar_age_min": 12.0},
        },
    }
    sec1_bear = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor=None,
                geopolitical_threat={
                    "risk_score": 0.25,
                    "ts": now_s - 3000.0,
                    "summary": "Cross-asset markets remain calm, with US equity futures advancing (ES=F +0.44%, NQ=F +0.62%) and crypto implied volatility steady.",
                },
                macro_benchmarks=mb_bear,
                microstructure={},
                breaking_news=[],
            ),
            asset_scope="crypto",
            now_ts=now_s,
        )
    )
    assert "live_macro_delta=(Fut_Lead=-0.26%, Skew_25d=+5.62% vs 50.0m-old summary)" in sec1_bear

    # Symmetric bullish flip: aged shield claims falling futures while live Futures_Lead rallied +0.45%
    mb_bull = {
        "ts": now_s - 120.0,
        "btc_skew_25d_pct": 1.2,
        "items": {
            "SPY": {"price": 716.70, "chg_24h_pct": -0.50, "market_state": "CLOSED", "bar_age_min": 450.0},
            "QQQ": {"price": 633.93, "chg_24h_pct": -0.80, "market_state": "CLOSED", "bar_age_min": 450.0},
            "ES=F": {"price": 7250.00, "chg_24h_pct": 0.40, "since_cash_close_pct": 0.40, "bar_age_min": 12.0},
            "NQ=F": {"price": 26400.00, "chg_24h_pct": 0.45, "since_cash_close_pct": 0.45, "bar_age_min": 12.0},
        },
    }
    sec1_bull = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor=None,
                geopolitical_threat={
                    "risk_score": 0.55,
                    "ts": now_s - 1800.0,
                    "summary": "US equity futures falling (ES=F -0.60%, NQ=F -0.85%) on tariff headlines.",
                },
                macro_benchmarks=mb_bull,
                microstructure={},
                breaking_news=[],
            ),
            asset_scope="crypto",
            now_ts=now_s,
        )
    )
    assert "live_macro_delta=(Fut_Lead=+0.45% vs 30.0m-old summary)" in sec1_bull

    # Fresh shield (<15m) does not emit redundant live_macro_delta
    sec1_fresh = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor=None,
                geopolitical_threat={
                    "risk_score": 0.25,
                    "ts": now_s - 300.0,
                    "summary": "US equity futures advancing (ES=F +0.44%, NQ=F +0.62%).",
                },
                macro_benchmarks=mb_bear,
                microstructure={},
                breaking_news=[],
            ),
            asset_scope="crypto",
            now_ts=now_s,
        )
    )
    assert "live_macro_delta=" not in sec1_fresh


def test_prompt_agg_spot_cvd_dedup_fill_prob_int_and_confidence_horizon_calibration():
    """Verify:
    1. Section 3B suppresses duplicate identical agg_spot_cvd_15m across sibling pairs (e.g. HYPEUSDC + HYPEUSD)
       while retaining each venue's own real_spot CVD.
    2. PortfolioPromptViewEvaluator rounds open_limit_orders fill_prob_1h_pct >= 1% to integers (no false decimals)
       while preserving sub-1% precision.
    3. evaluate_ai_attribution + format_ai_attribution_report track empirical TARGET_HIT vs INVALIDATED rates
       per confidence bucket and within declared horizon_h.
    """
    from intelligence.sentiment.evaluators.prompt_view_evaluator import evaluate_portfolio_prompt_view
    from orchestratorOS.supervisor.prompt_sections import _format_microstructure_section
    from providers.ai_attribution import evaluate_ai_attribution, format_ai_attribution_report

    now_s = 1_795_660_000.0
    # 1. Sibling agg_spot_cvd_15m emitted once on primary HYPEUSDC and suppressed on secondary HYPEUSD
    micro_hype = {
        "HYPEUSDC": {
            "venue": "hyperliquid",
            "ob_mid_price": 60.95,
            "best_bid": 60.94,
            "best_ask": 60.96,
            "spread_bps": 3.3,
            "ob_imbalance": 0.52,
            "bid_depth_usd": 10_000_000.0,
            "ask_depth_usd": 9_000_000.0,
            "bid_wall_px": 60.5,
            "bid_wall_usd": 500_000.0,
            "ask_wall_px": 61.5,
            "ask_wall_usd": 450_000.0,
            "taker_buy_sell_ratio": 1.15,
            "taker_buy_vol_usd": 1_200_000.0,
            "taker_sell_vol_usd": 1_040_000.0,
            "oi_usd": 50_000_000.0,
            "spot_cvd_15m_usd": 25_000.0,
            "spot_vol_15m_usd": 300_000.0,
            "spot_cvd_source": "real_spot",
            "agg_spot_cvd_15m_usd": 33_800.0,
            "agg_spot_vol_15m_usd": 380_000.0,
            "agg_spot_cvd_source": "hyperliquid+kraken",
            "_ob_raw_ts": now_s - 5.0,
        },
        "HYPEUSD": {
            "venue": "kraken",
            "ob_mid_price": 60.94,
            "best_bid": 60.93,
            "best_ask": 60.95,
            "spread_bps": 3.3,
            "ob_imbalance": 0.65,
            "bid_depth_usd": 2_000_000.0,
            "ask_depth_usd": 1_100_000.0,
            "bid_wall_px": 60.4,
            "bid_wall_usd": 150_000.0,
            "ask_wall_px": 61.6,
            "ask_wall_usd": 120_000.0,
            "taker_buy_sell_ratio": 1.15,
            "taker_buy_vol_usd": 1_200_000.0,
            "taker_sell_vol_usd": 1_040_000.0,
            "oi_usd": 50_000_000.0,
            "spot_cvd_15m_usd": 8_800.0,
            "spot_vol_15m_usd": 80_000.0,
            "spot_cvd_source": "real_spot",
            "agg_spot_cvd_15m_usd": 33_800.0,
            "agg_spot_vol_15m_usd": 380_000.0,
            "agg_spot_cvd_source": "hyperliquid+kraken",
            "_ob_raw_ts": now_s - 5.0,
        },
    }
    sec3b = "\n".join(
        _format_microstructure_section(
            micro_hype,
            {"HYPEUSDC": {"price": 60.95}, "HYPEUSD": {"price": 60.94}},
            now_ts=now_s,
            asset_scope="crypto",
        )
    )
    assert sec3b.count("agg_spot_cvd_15m=+$33.8K[hyperliquid+kraken") == 1
    assert "spot_cvd_15m=+$25.0K[real_spot]" in sec3b
    assert "spot_cvd_15m=+$8.8K[real_spot]" in sec3b

    # 2. fill_prob_1h_pct rounds >= 1% to integers while keeping sub-1% values intact
    pview = evaluate_portfolio_prompt_view(
        {
            "open_limit_orders": [
                {"order_id": "o1", "symbol": "BTCUSDC", "fill_prob_1h_pct": 17.6},
                {"order_id": "o2", "symbol": "HYPEUSDC", "fill_prob_1h_pct": 0.1},
            ]
        },
        asset_scope="crypto",
    )
    assert pview["clean_open_limit_orders"][0]["fill_prob_1h_pct"] == 18
    assert isinstance(pview["clean_open_limit_orders"][0]["fill_prob_1h_pct"], int)
    assert pview["clean_open_limit_orders"][1]["fill_prob_1h_pct"] == pytest.approx(0.1)

    # 3. Confidence bucket & horizon_h calibration in attribution report
    intents = [
        {
            "intent_id": "cal_hit_1",
            "timestamp": now_s - 20_000.0,
            "venue": "binance",
            "symbol": "BTCUSDC",
            "decision": "BUY",
            "order_type": "LIMIT",
            "confidence": 0.91,
            "suggested_notional_usd": 500.0,
            "target_px": 61_000.0,
            "invalidation_px": 59_000.0,
            "horizon_h": 4.0,
            "status": "EXECUTED",
            "execution_payload": {"status": "FILLED", "avgPrice": "60000.0", "executedQty": "0.00833", "cummulativeQuoteQty": "500.0"},
        },
        {
            "intent_id": "cal_exp_2",
            "timestamp": now_s - 30_000.0,
            "venue": "binance",
            "symbol": "ETHUSDC",
            "decision": "BUY",
            "order_type": "LIMIT",
            "confidence": 0.87,
            "suggested_notional_usd": 500.0,
            "target_px": 2_200.0,
            "invalidation_px": 1_900.0,
            "horizon_h": 2.0,
            "status": "EXECUTED",
            "execution_payload": {"status": "FILLED", "avgPrice": "2000.0", "executedQty": "0.25", "cummulativeQuoteQty": "500.0"},
        },
    ]
    bars = {
        "BTCUSDC": [
            [now_s - 18_000.0, 61_100.0, 100.0, 61_200.0, 59_900.0],
        ],
        "ETHUSDC": [
            [now_s - 26_000.0, 2_020.0, 100.0, 2_050.0, 1_980.0],
            [now_s - 10_000.0, 1_890.0, 100.0, 2_040.0, 1_880.0],
        ],
    }
    rep = evaluate_ai_attribution(
        intents,
        now_ts=now_s,
        live_prices={"BTCUSDC": 61_100.0, "ETHUSDC": 1_890.0},
        price_bars_by_symbol=bars,
        lookback_days=7.0,
        scope="crypto",
    )
    cc = rep["trade_plan_calibration"]["confidence_calibration"]
    assert cc["by_confidence_bucket"]["0.90_0.94"] == {"target_hit": 1, "invalidated": 0, "resolved": 1, "hit_rate_pct": 100.0}
    assert cc["by_confidence_bucket"]["0.85_0.89"] == {"target_hit": 0, "invalidated": 1, "resolved": 1, "hit_rate_pct": 0.0}
    assert cc["horizon_declared"] == 2
    assert cc["within_horizon_target_hit"] == 1
    assert cc["within_horizon_expired"] == 1
    assert cc["within_horizon_hit_rate_pct"] == pytest.approx(50.0)
    txt = format_ai_attribution_report(rep)
    assert "Confidence/Horizon Calibration:" in txt
    assert "0.90_0.94:100%[1/1]" in txt
    assert "horizon(n=2, in_hor=50%[1T/0I/1X])" in txt


def test_observe_only_3_3b_compression_and_aged_advisor_live_poc_labeling():
    """Verify:
    1. build_supervisor_prompt compresses OBSERVE-ONLY symbols (ETHUSDC, ANTxUSD) in Sections 3 & 3B
       into compact bellwether lines while keeping tradable symbols (BTCUSDC) and focused/held observe-only
       symbols at full detail.
    2. Aged SentimentAdvisor (>=5m) citing POC/VA labels its prose as historical_summary and injects
       live BTC price & POC from Section 3 into live_btc_flow_delta.
    """
    from types import SimpleNamespace
    from botcore import topic_spec
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
    from orchestratorOS.supervisor.prompt_sections import _format_macro_and_news_section

    now_s = 1_795_660_000.0
    pt = {
        "BTCUSDC": {
            "price": 60_693.81,
            "chg_15m_pct": 0.25,
            "chg_1h_pct": 0.50,
            "chg_6h_pct": 1.10,
            "chg_24h_pct": 3.20,
            "chg_7d_pct": -1.50,
            "low_24h": 58_000.0,
            "high_24h": 61_200.0,
            "poc_px": 60_179.54,
            "val_px": 59_400.0,
            "vah_px": 60_950.0,
            "recent_tape_15m": ["-15m:60540", "-10m:60600", "-5m:60650"],
            "slope_90s": 0.00012,
        },
        "ETHUSDC": {
            "price": 1_702.71,
            "chg_1m_pct": -0.04,
            "chg_15m_pct": 0.35,
            "chg_1h_pct": 0.78,
            "chg_6h_pct": 1.40,
            "chg_24h_pct": 4.10,
            "chg_7d_pct": -2.10,
            "low_24h": 1_610.0,
            "high_24h": 1_720.0,
            "poc_px": 1_675.0,
            "val_px": 1_640.0,
            "vah_px": 1_705.0,
            "recent_tape_15m": ["-15m:1696", "-10m:1699", "-5m:1701"],
            "slope_90s": 0.00025,
            "long_trend_dir": "BEAR",
            "long_trend_hours": 18.0,
        },
        "ANTxUSD": {
            "price": 83.46,
            "chg_15m_pct": 0.09,
            "chg_1h_pct": -0.02,
            "chg_24h_pct": 1.25,
            "low_24h": 81.5,
            "high_24h": 84.0,
            "poc_px": 82.8,
            "val_px": 82.0,
            "vah_px": 83.6,
            "recent_tape_15m": ["-15m:83.3", "-5m:83.4"],
        },
    }
    micro = {
        "BTCUSDC": {
            "venue": "binance",
            "ob_mid_price": 60_694.0,
            "best_bid": 60_693.5,
            "best_ask": 60_694.5,
            "spread_bps": 0.2,
            "ob_imbalance": 0.57,
            "bid_depth_usd": 2_000_000.0,
            "ask_depth_usd": 1_500_000.0,
            "bid_wall_px": 60_500.0,
            "bid_wall_usd": 420_000.0,
            "ask_wall_px": 61_100.0,
            "ask_wall_usd": 380_000.0,
            "taker_buy_sell_ratio": 1.05,
            "taker_buy_vol_usd": 10_000_000.0,
            "taker_sell_vol_usd": 9_500_000.0,
            "cvd_15m_usd": 500_000.0,
            "oi_usd": 5_000_000_000.0,
            "oi_1h_chg_pct": 0.4,
            "funding_annualized_pct": 6.5,
            "_ob_raw_ts": now_s - 4.0,
        },
        "ETHUSDC": {
            "venue": "binance",
            "ob_mid_price": 1_702.7,
            "best_bid": 1_702.6,
            "best_ask": 1_702.8,
            "spread_bps": 1.2,
            "ob_imbalance": 0.63,
            "bid_depth_usd": 1_000_000.0,
            "ask_depth_usd": 580_000.0,
            "bid_wall_px": 1_690.0,
            "bid_wall_usd": 200_000.0,
            "ask_wall_px": 1_725.0,
            "ask_wall_usd": 180_000.0,
            "taker_buy_sell_ratio": 1.12,
            "taker_buy_vol_usd": 4_000_000.0,
            "taker_sell_vol_usd": 3_570_000.0,
            "cvd_15m_usd": 430_000.0,
            "oi_usd": 2_000_000_000.0,
            "oi_1h_chg_pct": 0.9,
            "funding_annualized_pct": 7.2,
            "perp_spot_basis_bps": -1.5,
            "rvol_1h": 1.25,
            "_ob_raw_ts": now_s - 4.0,
        },
        "ANTxUSD": {
            "venue": "kraken",
            "ob_mid_price": 83.46,
            "best_bid": 83.40,
            "best_ask": 83.52,
            "spread_bps": 14.4,
            "ob_imbalance": 0.55,
            "bid_depth_usd": 83_000.0,
            "ask_depth_usd": 67_000.0,
            "bid_wall_px": 83.1,
            "bid_wall_usd": 25_000.0,
            "ask_wall_px": 83.9,
            "ask_wall_usd": 22_000.0,
            "spot_cvd_15m_usd": 4_200.0,
            "spot_cvd_source": "real_spot",
            "rvol_1h": 0.85,
            "_ob_raw_ts": now_s - 4.0,
        },
    }
    snap = TelemetrySensorSnapshot(
        evaluated_at_ts=now_s,
        prices_and_trends=pt,
        microstructure=micro,
        portfolio_summary={"tradable_positions": [{"venue": "binance", "symbol": "BTCUSDC", "free_base": 0.01, "price": 60_693.81}]},
    )
    prompt = build_supervisor_prompt(snap, LogEventSummary(0, 0, 0), topic_spec("auto_cryptotrade_executor"), compact_rules=True)
    # Tradable BTC keeps full unified 3-line card (VP + tape + L2 walls) in Section 3
    s3_part, s4_part = prompt.split("### 4. MARKET BELLWETHERS (OBSERVE-ONLY):", 1)
    assert "  * BTCUSDC: Price=" in s3_part
    assert "    - Trend: " in s3_part and "vol_profile(POC=60179.54" in s3_part
    assert "    - Book: " in s3_part and "bid_wall=60500.0" in s3_part
    assert "  * ETHUSDC" not in s3_part and "  * ANTxUSD" not in s3_part
    # Observe-only ETH & ANTx render compact rows in Section 4 bellwether table (no tape/VP/L2 walls)
    eth_row = next(ln for ln in s4_part.splitlines() if ln.strip().startswith("| ETHUSDC |"))
    ant_row = next(ln for ln in s4_part.splitlines() if ln.strip().startswith("| ANTxUSD |"))
    assert "vs_btc(" in eth_row and "taker_ratio=1.12" in eth_row and "vol_profile(" not in eth_row and "bid_wall=" not in eth_row
    assert "ob_imbalance=0.55" in ant_row and "vol_profile(" not in ant_row and "bid_wall=" not in ant_row
    # Focusing ETHUSDC explicitly restores full unified card detail in Section 3
    prompt_focus = build_supervisor_prompt(
        snap, LogEventSummary(0, 0, 0), topic_spec("auto_cryptotrade_executor"), focus_symbols=["ETHUSDC"], compact_rules=True
    )
    assert "  * ETHUSDC: Price=" in prompt_focus
    assert "vol_profile(POC=1675.0" in prompt_focus
    assert "bid_wall=1690.0" in prompt_focus

    # 2. Aged SentimentAdvisor citing POC surfaces live BTC/POC anchor & historical_summary tag
    sec1_poc = "\n".join(
        _format_macro_and_news_section(
            SimpleNamespace(
                sentiment_advisor={
                    "confidence": 0.72,
                    "ts": now_s - 23.8 * 60.0,
                    "summary": "Breadth 90.7%, BTC > POC ($60.85k) on intraday bounce.",
                },
                prices_and_trends=pt,
                microstructure=micro,
                geopolitical_threat=None,
                macro_benchmarks={},
                breaking_news=[],
            ),
            asset_scope="crypto",
            now_ts=now_s,
        )
    )
    assert "BTC=$60,693.81(POC=$60,179.54) vs 23.8m-old summary" in sec1_poc
    assert "historical_summary(as_of -23.8m; use Sec 3 live px/POC)=" in sec1_poc


def test_wave_c_attribution_preserves_ledger_owner_and_annual_low_uses_exec_price():
    """Wave C: _evaluate_execution_audit_actors preserves OrderLedger owner for opaque/empty CIDs; annual low guard uses _extract_intent_exec_price."""
    from providers.ai_attribution import _evaluate_execution_audit_actors
    from providers.ai_survival_guard import evaluate_ai_annual_low_sell_guard

    t0 = 1_796_000_000.0
    res = _evaluate_execution_audit_actors(
        [
            {
                "ts": t0 - 100.0,
                "event": "order_terminal",
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "order_id": "hl-fill-1",
                "client_order_id": "0x" + "12" * 16,
                "owner": "tradeall",
                "side": "BUY",
                "status": "closed",
                "venue_status": "FILLED",
                "filled_qty": 2.0,
                "price": 30.0,
            },
            {
                "ts": t0 - 50.0,
                "event": "order_terminal",
                "venue": "t212",
                "symbol": "NVDA_US_EQ",
                "order_id": "t212-fill-1",
                "client_order_id": "",
                "owner": "assetguardian",
                "side": "BUY",
                "status": "closed",
                "venue_status": "FILLED",
                "filled_qty": 1.0,
                "price": 150.0,
            },
        ],
        known_ai_order_ids=set(),
        cutoff_ts=t0 - 3600.0,
        eff_now=t0,
        scope="all",
    )
    assert res["by_actor"]["BOT"]["filled_orders"] == 2
    assert "OTHER" not in res["by_actor"]
    assert set(res["by_owner"].keys()) == {"tradeall", "assetguardian"}

    # Annual low sell guard reads fill_px from history/execution_payload via _extract_intent_exec_price
    past_buy = {
        "intent_id": "buy-1",
        "timestamp": t0 - 7200.0,
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "status": "EXECUTED",
        "fill_px": 100.0,
        "execution_payload": {"orderId": "o-1", "status": "FILLED", "executedQty": "1.0", "avgPrice": "100.0"},
    }
    ok_low, reason_low, metrics_low = evaluate_ai_annual_low_sell_guard(
        {"intent_id": "sell-1", "decision": "SELL", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.6},
        [past_buy],
        decision="SELL",
        venue="binance",
        symbol="BTCUSDC",
        price=82.0,
        spot_price=82.0,
        low_52w=80.0,
        high_52w=120.0,
        confidence=0.6,
        min_confidence=0.88,
        max_pos52w_pct=15.0,
    )
    assert ok_low is False and "annual_low" in reason_low
    assert metrics_low["ref_cost_px"] == pytest.approx(100.0)









