"""Regression tests for live-audit fixes (passive TP protection, MARKET TTL cap, NOT_FOUND state clear),
persistent MonitororderStateStore across restarts, and compaction SSOT invariants.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import monitororder
import order_retry as oq
import order_retry_worker as orw
from order_executor import (
    MARKET_ESCALATION_RETRY_TTL_SEC,
    OrderExecutorEngine,
    REPLACE_BYPASS_GUARDS,
)
from providers.strategy_executor import OrderReconciliationCapabilities, OrderStatus
from state_stores import MonitororderStateStore


def _isolated_queue(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "order_retry_queue.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "order_retry_queue.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    oq.rewrite([])


def _mock_monitor_place_env(monkeypatch, open_orders_fn, price_fn):
    placed: list[tuple] = []
    canceled: list[tuple] = []
    monkeypatch.setattr(monitororder.api, "get_open_orders", lambda side, sym: open_orders_fn(side, sym))
    monkeypatch.setattr(monitororder.api, "get_current_price", lambda sym: price_fn(sym))
    monkeypatch.setattr(monitororder.api, "cancel_order", lambda sym, oid: (canceled.append((sym, str(oid))), True)[1])
    monkeypatch.setattr(monitororder.mkt, "cancel_order", lambda sym, oid: (canceled.append((sym, str(oid))), True)[1])
    monkeypatch.setattr(monitororder.mkt, "order_filter_refusal", lambda *a, **kw: None)
    monkeypatch.setattr(monitororder.mkt, "preflight_order", lambda *a, **kw: {"permit": True})
    monkeypatch.setattr(monitororder.mkt, "round_price", lambda _sym, px: px)
    monkeypatch.setattr(
        monitororder.mkt,
        "order_status",
        lambda _sym, _oid: OrderStatus("canceled", 0.0, 0.0, 0.0, venue_status="CANCELED"),
    )
    monkeypatch.setattr(
        monitororder.mkt,
        "place",
        lambda sym, side, px, qty, **kw: (
            placed.append((sym, side, px, qty, dict(kw))),
            {"orderId": f"99{len(placed)}", "status": "NEW"},
        )[1],
    )
    monkeypatch.setattr(monitororder, "_native_replace_enabled_for", lambda *_a, **_kw: False)
    monkeypatch.setattr(monitororder, "_resolve_provider_name", lambda _sym: "binance")
    monkeypatch.setattr(
        monitororder,
        "_resolve_provider",
        lambda *_a, **_kw: SimpleNamespace(
            name="binance",
            requires_cache_permit=lambda: False,
            defers_preflight_quantity=lambda: False,
        ),
    )
    monkeypatch.setattr(monitororder, "allows_near_market_crossing", lambda *_a, **_kw: True)
    monkeypatch.setattr(monitororder, "_reprice_clears_profit_reference", lambda *_a, **_kw: True)
    monkeypatch.setattr(monitororder, "_notify_order_launched", lambda *_a, **_kw: None)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_ENABLED", True)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_SEC", 180.0)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 1.5)
    return placed, canceled


def test_bug_live_1_manual_passive_tp_protected_on_approach_and_across_restart(tmp_path, monkeypatch) -> None:
    """Exact live replay of manual TP 735097003 / 735123082: passive manual TP must never dump at MARKET when spot approaches."""
    _isolated_queue(tmp_path, monkeypatch)
    monitororder.reset_monitororder_state_for_test()
    state_file = str(tmp_path / "monitororder_state.json")
    monitororder.load_monitororder_state(state_file, now_ts=1_796_560_000.0)

    now_box = [1_796_560_000.0]
    spot_box = [153.70]
    monkeypatch.setattr(monitororder.time, "time", lambda: now_box[0])

    # Manual TP SELL 12.9617 TAO @ 155.30 placed 10 minutes earlier while spot is 153.70 (1.04% > 0.5%)
    open_tp = {
        "735123082": {
            "orderId": "735123082",
            "clientOrderId": "and_ddb10c535768417a9b86b1d2d349c25a",
            "price": 155.30,
            "origQty": 12.9617,
            "quantity": 12.9617,
            "time": int((now_box[0] - 600.0) * 1000),
        }
    }
    placed, canceled = _mock_monitor_place_env(
        monkeypatch,
        lambda side, _sym: dict(open_tp) if side == "SELL" else {},
        lambda _sym: spot_box[0],
    )

    # Tick 1 at spot 153.70 (1.04% away) -> tagged as passive target and persisted
    monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed == []
    assert canceled == []
    assert "735123082" in monitororder._passive_target_order_ids

    # Tick 2: spot climbs to 154.55 (0.48% away, inside 0.5% band!) -> STILL 100% protected!
    now_box[0] += 300.0
    spot_box[0] = 154.55
    monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed == []
    assert canceled == []

    # Simulate full daemon restart while spot is STILL at 154.55 (inside 0.5% band!)
    monitororder.reset_monitororder_state_for_test()
    assert monitororder.load_monitororder_state(state_file, now_ts=now_box[0]) is True
    assert "735123082" in monitororder._passive_target_order_ids
    monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed == []
    assert canceled == []

    # Cold-start old non-derived manual order (already 3173s > 180s) seen first time at 0.5% -> ALSO protected!
    monitororder.reset_monitororder_state_for_test()
    cold_tp = {
        "735097003": {
            "orderId": "735097003",
            "clientOrderId": "and_e4d50e4013814fd5b040c3b8f37802ae",
            "price": 154.80,
            "origQty": 6.6594,
            "quantity": 6.6594,
            "time": int((now_box[0] - 3173.0) * 1000),
        }
    }
    placed2, canceled2 = _mock_monitor_place_env(
        monkeypatch,
        lambda side, _sym: dict(cold_tp) if side == "SELL" else {},
        lambda _sym: 154.05,
    )
    monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed2 == []
    assert canceled2 == []
    assert "735097003" in monitororder._passive_target_order_ids
    monitororder.reset_monitororder_state_for_test()


def test_bug_live_1_near_market_dwell_clock_for_fresh_manual_and_bot_orders(tmp_path, monkeypatch) -> None:
    """Near-market dwell timer propagates across LIMIT replacements and resets fresh when a bot order enters the band."""
    _isolated_queue(tmp_path, monkeypatch)
    monitororder.reset_monitororder_state_for_test()
    now_box = [1_796_560_000.0]
    spot_box = [100.0]
    monkeypatch.setattr(monitororder.time, "time", lambda: now_box[0])

    # Bot order created at t-500s at price 95.0 (5% below spot 100.0 -> outside 2% band)
    bot_order = {
        "8001": {
            "orderId": "8001",
            "clientOrderId": "TA_OR_bot_1",
            "price": 95.0,
            "origQty": 1.0,
            "quantity": 1.0,
            "time": int((now_box[0] - 500.0) * 1000),
        }
    }
    placed, _ = _mock_monitor_place_env(
        monkeypatch,
        lambda side, _sym: dict(bot_order) if side == "BUY" else {},
        lambda _sym: spot_box[0],
    )

    # Tick 1: outside band -> no action, recorded as seen outside band
    monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert placed == []
    assert "8001" in monitororder._seen_outside_band_order_ids

    # Tick 2: spot drops to 96.0 (1.05% away -> enters band!). Even though total age is 510s >= 180s,
    # near-market dwell age is 0s -> MUST do LIMIT chase (NOT instant MARKET escalation!)
    now_box[0] += 10.0
    spot_box[0] = 96.0
    monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert len(placed) == 1
    assert placed[0][4]["kind"] == "monitor_order_replace"
    assert "force" not in placed[0][4]
    # Derived replacement 991 inherits _near_market_since from 8001
    assert "991" in monitororder._near_market_since

    # Tick 3: 185s later, replacement 991 still unfilled near market -> NOW escalates to MARKET!
    now_box[0] += 185.0
    bot_order.clear()
    bot_order["991"] = {
        "orderId": "991",
        "clientOrderId": "MO_TA_OR_991_0",
        "price": 96.05,
        "origQty": 1.0,
        "quantity": 1.0,
        "time": int((now_box[0] - 185.0) * 1000),
    }
    spot_box[0] = 96.20
    monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert len(placed) == 2
    assert placed[1][4]["kind"] == "monitor_order_replace_market"
    assert placed[1][4]["force"] is True
    assert placed[1][4]["market"] is True
    monitororder.reset_monitororder_state_for_test()


def test_bug_live_2_market_escalation_ttl_cap_expires_legacy_24h_records(tmp_path, monkeypatch) -> None:
    """monitor_order_replace_market records are capped at 300s TTL even if persisted with legacy 24h TTL or deferred."""
    _isolated_queue(tmp_path, monkeypatch)
    created = 1_796_565_033.0
    legacy_market_rec = {
        "id": "231ce6782c044beab1f5067dc4222417",
        "symbol": "TAOUSDC",
        "side": "BUY",
        "qty": 6.6269,
        "kind": "monitor_order_replace_market",
        "lifecycle": "submit_pending",
        "submission_state": "refused",
        "last_failure_reason": "intelligence_guard",
        "created_ts": created,
        "ttl_started_ts": created,
        "ttl_sec": 86043.8,
        "expires_at_ts": created + 86043.8,
        "attempts": 1,
        "revision": 0,
        "place_kwargs": {"force": True, "market": True, "client_order_id": "MO_MN_OR_old_0"},
    }
    assert oq.resolve_record_ttl(legacy_market_rec) == pytest.approx(MARKET_ESCALATION_RETRY_TTL_SEC)
    assert oq.is_expired(legacy_market_rec, now=created + 250.0) is False
    assert oq.is_expired(legacy_market_rec, now=created + 305.0) is True

    # Even under defer_wait, a MARKET escalation hard-expires after 300s
    deferred_mkt = {**legacy_market_rec, "last_failure_reason": "defer_wait"}
    assert oq.is_expired(deferred_mkt, now=created + 305.0) is True


def test_bug_live_3_reliable_not_found_clears_unknown_submission_state_on_price_skip(tmp_path, monkeypatch) -> None:
    """Exact live replay of HL d28fffee: reliable NOT_FOUND clears submission_state='unknown' before price_gate release."""
    _isolated_queue(tmp_path, monkeypatch)
    t0 = 1_796_564_670.0
    rec_id = oq.enqueue(
        "HYPEUSDC",
        "BUY",
        1.43,
        {"client_order_id": "TA_OR_hl_ambig_0", "hours": 0.3},
        requested_price=61.988,
        ref_price=61.938,
        now=t0,
        attempts=2,
        last_attempt_ts=t0,
        failure_reason="response_without_order_id",
        provider_name="Hyperliquid",
        kind="accel_surge_up",
        submission_state="unknown",
    )
    assert rec_id is not None
    assert oq.is_possibly_submitted(oq.get(rec_id)) is True

    lookup_calls: list[str] = []
    caps = OrderReconciliationCapabilities(
        lookup_by_client_order_id=True,
        status_by_order_id=True,
        cancel_by_order_id=True,
        list_open_orders=True,
        not_found_reliable_for_seconds=86400.0,
        replace_by_order_id=True,
    )
    fake_prov = SimpleNamespace(name="Hyperliquid", reconciliation_capabilities=lambda: caps)
    fake_mkt = SimpleNamespace(
        provider_by_name=lambda _n: fake_prov,
        reconciliation_capabilities=lambda sym, provider_name=None: caps,
        order_by_client_id=lambda sym, cid, provider_name=None: (lookup_calls.append(cid), None)[1],
        get_current_price=lambda sym, provider_name=None: 62.40,  # Above 61.988 -> price_gate_ok is False
        place=MagicMock(),
    )

    # Pass 1 (within 18m TTL): reconciles NOT_FOUND reliably, clears unknown -> refused, then skips price
    stats1 = orw.process_once(fake_mkt, now=t0 + 600.0)
    assert stats1["quarantined"] == 0
    assert stats1["skipped_price"] == 1
    assert len(lookup_calls) == 1
    after_rec = oq.get(rec_id)
    assert after_rec is not None
    assert after_rec["submission_state"] == "refused"
    assert after_rec["last_failure_reason"] == "reconciled_absent"
    assert oq.is_possibly_submitted(after_rec) is False

    # Pass 2 (still within TTL): NO redundant HTTP lookup!
    stats2 = orw.process_once(fake_mkt, now=t0 + 950.0)
    assert stats2["skipped_price"] == 1
    assert len(lookup_calls) == 1

    # Pass 3 (past 18m accel_surge_up TTL): expires cleanly out of the queue!
    with patch.object(orw, "_alert_giveups"):
        stats3 = orw.process_once(fake_mkt, now=t0 + 1500.0)
    assert stats3["expired"] == 1
    assert oq.get(rec_id) is None
    assert len(lookup_calls) == 1


def test_monitororder_state_store_persists_all_anti_churn_and_drift_maps(tmp_path) -> None:
    """MonitororderStateStore round-trips initial prices, active cooldowns, near-market clocks, and passive targets."""
    monitororder.reset_monitororder_state_for_test()
    state_path = str(tmp_path / "monitororder_state.json")
    now_ts = 1_796_560_000.0
    monitororder.load_monitororder_state(state_path, now_ts=now_ts)

    monitororder.initial_sell_prices["101"] = 155.3
    monitororder.initial_buy_prices["102"] = 59.8
    monitororder._record_reprice_refusal_cooldown("103", "profit_guard", now_ts=now_ts)
    monitororder._record_reprice_refusal_cooldown("104", "transient_err", now_ts=now_ts - 500.0)  # already expired
    monitororder._near_market_since["105"] = now_ts - 45.0
    monitororder._passive_target_order_ids.add("101")
    monitororder._seen_outside_band_order_ids.add("106")
    monitororder._mark_state_dirty()

    assert monitororder.save_monitororder_state(now_ts=now_ts) is True
    raw_saved = MonitororderStateStore.load_state(state_path)
    assert raw_saved["initial_sell_prices"]["101"] == pytest.approx(155.3)
    assert "104" not in raw_saved["reprice_refusal_cooldowns"]

    monitororder.reset_monitororder_state_for_test()
    assert monitororder.load_monitororder_state(state_path, now_ts=now_ts) is True
    assert monitororder.initial_sell_prices["101"] == pytest.approx(155.3)
    assert monitororder.initial_buy_prices["102"] == pytest.approx(59.8)
    assert "103" in monitororder._reprice_refusal_cooldowns
    assert "104" not in monitororder._reprice_refusal_cooldowns
    assert monitororder._near_market_since["105"] == pytest.approx(now_ts - 45.0)
    assert "101" in monitororder._passive_target_order_ids
    assert "106" in monitororder._seen_outside_band_order_ids
    monitororder.reset_monitororder_state_for_test()


def test_ssot_replace_bypass_guards_and_engine_outbox_mutation_seq() -> None:
    """REPLACE_BYPASS_GUARDS includes both GT_S and math_reference; engine detects in-place outbox mutations."""
    assert {"G_PROF", "math_reference", "GT_S", "G_QLIMIT1", "G_QLIMIT2", "intelligence", "llm", "daily_limit"} <= REPLACE_BYPASS_GUARDS

    seq_box = [10]
    load_all_spy = MagicMock(return_value=[])
    retry_mod = SimpleNamespace(
        RETRY_ENABLED=True,
        RetryQueueCorruptionError=RuntimeError,
        outbox_mutation_seq=lambda: seq_box[0],
        load_all=load_all_spy,
    )
    retry_worker_mod = SimpleNamespace(
        WORKER_POLL_SEC=30.0,
        process_once=lambda _mkt, now=None: {"attempted": 0, "expired": 0, "observed": 0, "remaining": 1},
    )

    def _mon_mutate(symbol, side, _cycle_maps=None):
        if symbol == "TAOUSDC" and side == "SELL":
            seq_box[0] += 1  # Simulates in-place awaiting_cancel refresh without changing queue length!

    monitor_mod = SimpleNamespace(
        MONITOR_OPEN_ORDER_INTERVAL=3.0,
        TIME_SLEEP_ERROR=1.0,
        monitor_open_orders_by_type=_mon_mutate,
    )
    engine = OrderExecutorEngine(
        mkt_api=SimpleNamespace(stop=False),
        retry_mod=retry_mod,
        retry_worker_mod=retry_worker_mod,
        monitor_mod=monitor_mod,
        symbols_fn=lambda: ("TAOUSDC",),
        heartbeat_fn=lambda *_a, **_kw: None,
    )
    rep1 = engine.run_cycle(now=1000.0)
    assert rep1.retry_ran is True
    assert engine._immediate_retry_requested is True
    load_all_spy.assert_not_called()

    # Next tick 3s later triggers immediate retry even though retry_poll_sec is 30s
    rep2 = engine.run_cycle(now=1003.0)
    assert rep2.retry_ran is True
