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
    monkeypatch.setattr(monitororder.mkt, "price_tick_size", lambda *_a, **_kw: 0.001)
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


def test_bug_live_1_manual_order_picked_up_on_band_entry_with_fresh_dwell_clock(tmp_path, monkeypatch) -> None:
    """Resting manual order stays untouched outside the adaptive band, then is picked up via LIMIT chase (fresh 0s dwell, never instant MARKET) once spot enters the band."""
    _isolated_queue(tmp_path, monkeypatch)
    monitororder.reset_monitororder_state_for_test()
    state_file = str(tmp_path / "monitororder_state.json")
    monitororder.load_monitororder_state(state_file, now_ts=1_796_560_000.0)

    now_box = [1_796_560_000.0]
    spot_box = [153.70]
    monkeypatch.setattr(monitororder.time, "time", lambda: now_box[0])
    # TAO live vol_1h_pct ~ 1.55% -> atr_15m ~ 0.775% adaptive band
    monkeypatch.setattr(monitororder, "resolve_cached_volatility_1h_pct", lambda _sym: 1.55)

    # Manual SELL 12.9617 TAO @ 155.30 placed 10 minutes earlier while spot is 153.70 (1.04% > 0.78% band)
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

    # Tick 1 at spot 153.70 (1.04% away > 0.78% band) -> rests untouched and recorded as seen outside band
    monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed == []
    assert canceled == []
    assert "735123082" in monitororder._seen_outside_band_order_ids

    # Simulate daemon restart while spot climbs to 154.55 (0.48% away <= 0.78% band!)
    # Order MUST be picked up immediately via LIMIT chase with fresh 0s dwell (NOT instant MARKET dump!)
    now_box[0] += 300.0
    spot_box[0] = 154.55
    monitororder.reset_monitororder_state_for_test()
    assert monitororder.load_monitororder_state(state_file, now_ts=now_box[0]) is True
    assert "735123082" in monitororder._seen_outside_band_order_ids
    monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert len(placed) == 1
    assert placed[0][4]["kind"] == "monitor_order_replace"
    assert "force" not in placed[0][4]
    assert placed[0][2] < 154.55
    assert "991" in monitororder._near_market_since

    # Cold-start old non-derived manual order (already 3173s > 180s) first seen inside band ->
    # picked up via LIMIT chase with fresh 0s dwell clock (NOT instant MARKET dump on tick 0!)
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
    placed2, _ = _mock_monitor_place_env(
        monkeypatch,
        lambda side, _sym: dict(cold_tp) if side == "SELL" else {},
        lambda _sym: 154.05,
    )
    monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert len(placed2) == 1
    assert placed2[0][4]["kind"] == "monitor_order_replace"
    assert "force" not in placed2[0][4]
    monitororder.reset_monitororder_state_for_test()


def test_bug_live_1_near_market_dwell_clock_for_fresh_manual_and_bot_orders(tmp_path, monkeypatch) -> None:
    """Near-market dwell timer propagates across LIMIT replacements and resets fresh when a bot order enters the band."""
    _isolated_queue(tmp_path, monkeypatch)
    monitororder.reset_monitororder_state_for_test()
    now_box = [1_796_560_000.0]
    spot_box = [100.0]
    monkeypatch.setattr(monitororder.time, "time", lambda: now_box[0])
    monkeypatch.setattr(monitororder, "resolve_cached_volatility_1h_pct", lambda _sym: 1.60)  # band ~ 0.80%

    # Bot order created at t-500s at price 95.0 (5% below spot 100.0 -> outside 0.80% adaptive band)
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

    # Tick 2: spot drops to 95.6 (0.63% away <= 0.80% -> enters band!). Even though total age is 510s >= 180s,
    # near-market dwell age is 0s -> MUST do LIMIT chase (NOT instant MARKET escalation!)
    now_box[0] += 10.0
    spot_box[0] = 95.6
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
        "price": 95.65,
        "origQty": 1.0,
        "quantity": 1.0,
        "time": int((now_box[0] - 185.0) * 1000),
    }
    spot_box[0] = 95.80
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
    """MonitororderStateStore round-trips initial prices, cooldowns, near-market clocks, and migrates legacy passive_target_order_ids."""
    monitororder.reset_monitororder_state_for_test()
    state_path = str(tmp_path / "monitororder_state.json")
    now_ts = 1_796_560_000.0
    monitororder.load_monitororder_state(state_path, now_ts=now_ts)

    monitororder.initial_sell_prices["101"] = 155.3
    monitororder.initial_buy_prices["102"] = 59.8
    monitororder._record_reprice_refusal_cooldown("103", "profit_guard", now_ts=now_ts)
    monitororder._record_reprice_refusal_cooldown("104", "transient_err", now_ts=now_ts - 500.0)  # already expired
    monitororder._near_market_since["105"] = now_ts - 45.0
    monitororder._seen_outside_band_order_ids.add("106")
    monitororder._mark_state_dirty()

    assert monitororder.save_monitororder_state(now_ts=now_ts) is True
    raw_saved = MonitororderStateStore.load_state(state_path)
    assert raw_saved["initial_sell_prices"]["101"] == pytest.approx(155.3)
    assert "104" not in raw_saved["reprice_refusal_cooldowns"]
    assert "passive_target_order_ids" not in raw_saved

    # Verify legacy passive_target_order_ids on disk migrates cleanly into seen_outside_band_order_ids
    raw_saved["passive_target_order_ids"] = ["627257311539"]
    MonitororderStateStore.save_state(raw_saved, state_path)

    monitororder.reset_monitororder_state_for_test()
    assert monitororder.load_monitororder_state(state_path, now_ts=now_ts) is True
    assert monitororder.initial_sell_prices["101"] == pytest.approx(155.3)
    assert monitororder.initial_buy_prices["102"] == pytest.approx(59.8)
    assert "103" in monitororder._reprice_refusal_cooldowns
    assert "104" not in monitororder._reprice_refusal_cooldowns
    assert monitororder._near_market_since["105"] == pytest.approx(now_ts - 45.0)
    assert "106" in monitororder._seen_outside_band_order_ids
    assert "627257311539" in monitororder._seen_outside_band_order_ids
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


def test_step_5b1_hl_top_level_error_logging_and_cancel_cooldown(capsys, monkeypatch) -> None:
    """HL top-level status=='err' responses are logged explicitly, and unconfirmed cancel triggers anti-churn cooldown."""
    from providers.hyperliquid_provider import HyperliquidProvider, _hl_client_module
    from providers.strategy_executor import SubmissionRefused

    hlc = _hl_client_module()

    logged: list[str] = []
    monkeypatch.setattr(hlc, "log", lambda msg: logged.append(str(msg)))
    cli = object.__new__(hlc.HLClient)
    cli.exchange = SimpleNamespace(
        cancel=lambda coin, oid: {"status": "err", "response": "User or API Wallet 0x54f6 does not exist."}
    )
    assert cli.cancel("@107", 627229917736) is False
    assert any("User or API Wallet 0x54f6 does not exist." in m for m in logged)

    # HyperliquidProvider.replace_order logs rejection message before raising SubmissionRefused
    hp = HyperliquidProvider(live_enabled=True)
    monkeypatch.setattr(hp, "_resolve_spot_order_price_and_tif", lambda *a, **kw: (62.0, "Gtc"))
    monkeypatch.setattr(hp, "round_quantity", lambda _s, q: q)
    monkeypatch.setattr(hp, "_pair", lambda: "@107")
    monkeypatch.setattr(hp, "_signer", lambda: SimpleNamespace(
        sz_decimals=lambda _t: 2,
        modify_spot_order=lambda *a, **kw: (False, None, "User or API Wallet 0x54f6 does not exist."),
    ))
    with pytest.raises(SubmissionRefused, match="replace_not_attempted"):
        hp.replace_order("HYPEUSDC", "627229917736", "BUY", 62.0, 1.72, post_only=False)
    assert "User or API Wallet 0x54f6 does not exist." in capsys.readouterr().out

    # monitororder records an anti-churn cooldown when cancel is not confirmed and order stays OPEN
    monitororder.reset_monitororder_state_for_test()
    monkeypatch.setattr(monitororder, "_native_replace_enabled_for", lambda *_a, **_kw: False)
    monkeypatch.setattr(monitororder.api, "cancel_order", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        monitororder.mkt,
        "order_status",
        lambda *_a, **_kw: OrderStatus("open", 0.0, 0.0, 0.0, venue_status="OPEN"),
    )
    monkeypatch.setattr(monitororder.order_retry, "complete_claim", lambda *_a, **_kw: True)
    monitororder._dispatch_native_or_cancel_replace(
        symbol="HYPEUSDC",
        order_type="BUY",
        order_id="627229917736",
        oid_str="627229917736",
        price=61.872,
        price_f=61.872,
        new_price=62.05,
        quantity=1.72,
        original_quantity=1.72,
        provider_name="hyperliquid",
        replacement_claim={"id": "c1"},
        client_order_id="MO_OR_test_0",
        cache_permit=None,
        preflight_qty=1.72,
        replace_bypass_guards=sorted(REPLACE_BYPASS_GUARDS),
        replace_wait_for_trend=False,
        replace_post_only=False,
        escalate_to_market=False,
        orders={},
        initial_prices={},
    )
    cd_info = monitororder._active_reprice_refusal_cooldown("627229917736")
    assert cd_info is not None
    assert cd_info[1] == "cancel_not_confirmed"
    monitororder.reset_monitororder_state_for_test()


def test_step_5b1_hl_ui_manual_order_picked_up_when_entering_volatility_adaptive_band(tmp_path, monkeypatch) -> None:
    """External HL UI order without cloid rests outside volatility-adaptive band, then is picked up via LIMIT chase (bypassing G_PROF) once spot enters band."""
    import order_lifecycle

    # 0. Direct SSOT unit checks for resolve_near_market_band_pct & is_close_to_market
    # Calm asset (vol_1h=0.40% -> atr_15m=0.20%) clamps to floor 0.35%
    assert order_lifecycle.resolve_near_market_band_pct("SPCXxUSD", 100.0, vol_1h_pct=0.40, tick_size=0.0) == pytest.approx(0.35)
    # Mid-vol HYPE (vol_1h=0.95% -> atr_15m=0.475%)
    hype_band = order_lifecycle.resolve_near_market_band_pct("HYPEUSDC", 61.5, vol_1h_pct=0.95, tick_size=0.0)
    assert hype_band == pytest.approx(0.475)
    assert order_lifecycle.is_close_to_market(61.443, 61.928, band_pct=hype_band) is False  # 0.79% > 0.475%
    assert order_lifecycle.is_close_to_market(61.6685, 61.928, band_pct=hype_band) is True  # 0.42% <= 0.475%
    # Extreme vol (vol_1h=4.0% -> atr_15m=2.0%) clamps to cap 1.50%
    assert order_lifecycle.resolve_near_market_band_pct("ARBUSDC", 0.12, vol_1h_pct=4.0, tick_size=0.0) == pytest.approx(1.50)
    # Missing vol cache falls back cleanly to 1.0% (matching botcore.are_close default)
    assert order_lifecycle.resolve_near_market_band_pct("BTCUSDC", 50000.0, vol_1h_pct=None, tick_size=0.0) == pytest.approx(1.0)

    _isolated_queue(tmp_path, monkeypatch)
    monitororder.reset_monitororder_state_for_test()
    now_box = [1_796_570_000.0]
    spot_box = [61.443]
    monkeypatch.setattr(monitororder.time, "time", lambda: now_box[0])
    monkeypatch.setattr(monitororder, "resolve_cached_volatility_1h_pct", lambda _sym: 0.9484)  # HYPE live vol -> ~0.474%

    # 1. Exact replay of live HL UI SELL 627257311539 @ 61.928 placed at spot 61.443 (0.79% > 0.47% band)
    orig_reprice_clears_profit = monitororder._reprice_clears_profit_reference
    hl_ui_sell = {
        "627257311539": {
            "orderId": "627257311539",
            "price": 61.928,
            "origQty": 0.44,
            "quantity": 0.44,
            "time": int((now_box[0] - 20.0) * 1000),
        }
    }
    placed, canceled = _mock_monitor_place_env(
        monkeypatch,
        lambda side, _sym: dict(hl_ui_sell) if side == "SELL" else {},
        lambda _sym: spot_box[0],
    )
    # Verify real _reprice_clears_profit_reference ALSO bypasses G_PROF for external HL UI manual orders
    monkeypatch.setattr(monitororder, "_reprice_clears_profit_reference", orig_reprice_clears_profit)
    monkeypatch.setattr(monitororder.order_guard, "get_margin_cfg", lambda *_a, **_kw: 0.0115)
    with patch.object(monitororder.order_guard, "check_math_profit_reference", return_value=False):
        monitororder.monitor_open_orders_by_type("HYPEUSDC", "SELL")
        assert placed == [] and canceled == []
        assert "627257311539" in monitororder._seen_outside_band_order_ids

        # Spot rises to 61.6685 (0.42% <= 0.47% band) 300s later -> MUST be picked up immediately via LIMIT chase!
        spot_box[0] = 61.6685
        now_box[0] += 300.0
        monitororder.monitor_open_orders_by_type("HYPEUSDC", "SELL")
        assert len(placed) == 1
        assert placed[0][1] == "SELL"
        assert placed[0][4]["kind"] == "monitor_order_replace"
        assert "force" not in placed[0][4]
        assert placed[0][4]["post_only"] is False
        assert placed[0][2] < 61.6685

    # 2. Fresh external HL UI BUY without clientOrderId at 0.24% (<= 0.47%) -> chased immediately!
    monitororder.reset_monitororder_state_for_test()
    hl_ui_near = {
        "627300002": {
            "orderId": "627300002",
            "price": 61.872,
            "origQty": 1.72,
            "quantity": 1.72,
            "time": int((now_box[0] - 10.0) * 1000),
        }
    }
    placed2, _ = _mock_monitor_place_env(
        monkeypatch,
        lambda side, _sym: dict(hl_ui_near) if side == "BUY" else {},
        lambda _sym: 62.02,
    )
    monitororder.monitor_open_orders_by_type("HYPEUSDC", "BUY")
    assert len(placed2) == 1
    assert placed2[0][4]["post_only"] is False
    monitororder.reset_monitororder_state_for_test()


def test_step_5b1_hl_agent_wallet_expiry_health_and_email_alert(monkeypatch, tmp_path) -> None:
    """HyperliquidProvider.check_execution_auth_health detects invalid/missing/expiring keys via decoupled credentials monitor."""
    from orchestratorOS.admin import monitor_credentials_health as mch
    from orchestratorOS.lib.credentials_health import (
        AllVenuesCredentialProbe,
        run_credentials_health_check,
    )
    from providers.hyperliquid_provider import HyperliquidProvider

    now_s = 1_796_570_000.0
    hp = HyperliquidProvider(live_enabled=True)
    hp._env_loaded = True
    hp._client_tried = True

    # 1. Invalid key -> critical alert
    monkeypatch.setattr(hp, "_signer", lambda: (_ for _ in ()).throw(ValueError("Non-hexadecimal digit found")))
    rep_bad = hp.check_execution_auth_health(now_ts=now_s)
    assert rep_bad["status"] == "invalid_key"
    assert rep_bad["severity"] == "critical"
    assert rep_bad["alert"] is True

    # Helper to mock valid signer with controlled extra_agents payload
    def _mock_agents(agents_payload):
        signer = SimpleNamespace(
            exchange=SimpleNamespace(
                wallet=SimpleNamespace(address="0x1ea400f6aebe6cc35544fde4b21ff8b99981e540"),
                account_address="0xBf48fd0c624c1ab06FDc87F919C0A9108bD90233",
            ),
            info=SimpleNamespace(extra_agents=lambda _addr: agents_payload),
        )
        monkeypatch.setattr(hp, "_signer", lambda: signer)

    # 2. Missing/revoked agent -> critical alert
    _mock_agents([])
    rep_miss = hp.check_execution_auth_health(now_ts=now_s)
    assert rep_miss["status"] == "missing_agent"
    assert rep_miss["alert"] is True

    # 3. Expiring in 10 days (<= 14d warn) -> warning alert
    _mock_agents([{
        "name": "mptrade",
        "address": "0x1ea400f6aebe6cc35544fde4b21ff8b99981e540",
        "validUntil": int((now_s + 10.0 * 86400.0) * 1000),
    }])
    rep_warn = hp.check_execution_auth_health(now_ts=now_s)
    assert rep_warn["status"] == "expiring_soon"
    assert rep_warn["severity"] == "warning"
    assert rep_warn["alert"] is True
    assert rep_warn["remaining_days"] == pytest.approx(10.0)

    # 4. Expiring in 2 days (<= 3d critical) -> critical alert
    _mock_agents([{
        "name": "mptrade",
        "address": "0x1ea400f6aebe6cc35544fde4b21ff8b99981e540",
        "validUntil": int((now_s + 2.0 * 86400.0) * 1000),
    }])
    rep_crit = hp.check_execution_auth_health(now_ts=now_s)
    assert rep_crit["status"] == "critical"
    assert rep_crit["alert"] is True

    # 5. Healthy (180 days) -> no alert
    _mock_agents([{
        "name": "mptrade",
        "address": "0x1ea400f6aebe6cc35544fde4b21ff8b99981e540",
        "validUntil": int((now_s + 180.0 * 86400.0) * 1000),
    }])
    rep_ok = hp.check_execution_auth_health(now_ts=now_s)
    assert rep_ok["status"] == "ok"
    assert rep_ok["alert"] is False

    # 6. OrderExecutorEngine is decoupled from auth probing; monitor_credentials_health owns scheduling + email=True
    auth_calls = 0

    def _counting_check(**kw):
        nonlocal auth_calls
        auth_calls += 1
        return hp.check_execution_auth_health(**kw)

    engine = OrderExecutorEngine(
        mkt_api=SimpleNamespace(stop=False, providers=lambda: [SimpleNamespace(name="Hyperliquid", check_execution_auth_health=_counting_check)]),
        retry_mod=SimpleNamespace(RETRY_ENABLED=False),
        retry_worker_mod=SimpleNamespace(WORKER_POLL_SEC=30.0),
        monitor_mod=SimpleNamespace(
            MONITOR_OPEN_ORDER_INTERVAL=3.0,
            TIME_SLEEP_ERROR=1.0,
            monitor_open_orders_by_type=lambda *a, **kw: None,
        ),
        symbols_fn=lambda: (),
        heartbeat_fn=lambda *a, **kw: None,
    )
    engine.run_cycle(now=now_s)
    assert auth_calls == 0

    dispatched: list[dict] = []
    _mock_agents([{
        "name": "mptrade",
        "address": "0x1ea400f6aebe6cc35544fde4b21ff8b99981e540",
        "validUntil": int((now_s + 10.0 * 86400.0) * 1000),
    }])
    cfg_map = {
        "CREDENTIALS_HEALTH_ENABLED": True,
        "CREDENTIALS_HEALTH_INTERVAL_SEC": 3600,
        "CREDENTIALS_EXPIRY_WARN_DAYS": 14,
        "CREDENTIALS_EXPIRY_CRITICAL_DAYS": 3,
        "PIA_API_BASE_URL": "https://www.privateinternetaccess.com/api/client/v2",
    }
    state_file = tmp_path / "statedb" / "system" / "credentials_health_state.json"
    probe = AllVenuesCredentialProbe(providers_fn=lambda: [hp])
    run_credentials_health_check(
        str(tmp_path), now_ts=now_s, cfg=cfg_map, probes=[probe],
        event_handler=dispatched.append, state_path=state_file,
    )
    run_credentials_health_check(
        str(tmp_path), now_ts=now_s + 7200.0, cfg=cfg_map, probes=[probe],
        event_handler=dispatched.append, state_path=state_file,
    )  # Re-checked after 2h, but warning cooldown is 4*interval = 4h -> throttled!
    assert len(dispatched) == 1
    run_credentials_health_check(
        str(tmp_path), now_ts=now_s + 20000.0, cfg=cfg_map, probes=[probe],
        event_handler=dispatched.append, state_path=state_file,
    )  # Past warning cooldown -> alerts again!
    assert len(dispatched) == 2

    with patch.object(mch.ntfyapi, "notify") as mock_notify:
        mch.dispatch_credential_health_alert(dispatched[0])
        mock_notify.assert_called_once()
        assert mock_notify.call_args.kwargs["email"] is True
        assert "HYPERLIQUID" in mock_notify.call_args.kwargs["title"]


def test_audit_wave_a_core_monitororder_retry_and_hl_fixes(tmp_path, monkeypatch) -> None:
    """Regression coverage for Wave A audit fixes across OrderedIdSet, monitororder, policy, submission, retry, and HL."""
    import order_lifecycle
    from botcore import OrderedIdSet
    from order_executor import (
        ExecutionState,
        OrderIntent,
        RefusalDisposition,
        build_intent_place_kwargs,
        classify_refusal_disposition,
        classify_submission_outcome,
        resolve_execution_policy,
        should_escalate_to_market,
    )
    from providers import order_id_context as rc
    from providers.hyperliquid_provider import HyperliquidProvider

    # 1. OrderedIdSet.discard() works cleanly without AttributeError
    s = OrderedIdSet()
    s.add("101")
    s.discard("101")
    s.discard("missing")
    assert "101" not in s

    # 2. vol_1h_pct = 0.0 clamps to 0.35% floor (not 1.0% fallback)
    assert order_lifecycle.resolve_near_market_band_pct("BTCUSDC", 50000.0, vol_1h_pct=0.0, tick_size=0.0) == pytest.approx(0.35)

    # 3. Post-submit timeout/502/503 is AMBIGUOUS (never RETRY_TRANSIENT); terminal venue statuses mapped
    assert classify_refusal_disposition("Read timed out", submit_attempted=True) == RefusalDisposition.AMBIGUOUS
    assert classify_refusal_disposition("502 Bad Gateway", submit_attempted=True) == RefusalDisposition.AMBIGUOUS
    assert classify_submission_outcome(None, {"state": "unknown", "reason": "Read timed out"}) == (
        ExecutionState.SUBMIT_AMBIGUOUS, "Read timed out"
    )
    assert classify_submission_outcome({"orderId": "1", "status": "REJECTED"}) == (
        ExecutionState.REJECTED_PERMANENT, "rejected"
    )
    assert classify_submission_outcome({"orderId": "1", "status": "PARTIALLY_FILLED"}) == (
        ExecutionState.PARTIAL, None
    )

    # 4. BUY MARKET escalation honors profit_guard_ok on tradeall; manual bypasses G_PROF; non-repriceable cannot escalate
    p_ta = resolve_execution_policy("tradeall", market_escalation_sec=180.0, market_escalation_max_drift_pct=1.5)
    assert should_escalate_to_market(
        p_ta, side="BUY", age_sec=200.0, initial_price=100.0, current_price=100.4, remaining_qty=1.0, profit_guard_ok=False
    ) == (False, "profit_guard_blocked")
    p_mn = resolve_execution_policy("manual", market_escalation_sec=180.0, market_escalation_max_drift_pct=1.5)
    assert p_mn.allow_terminal_resubmit is False
    assert should_escalate_to_market(
        p_mn, side="BUY", age_sec=200.0, initial_price=100.0, current_price=100.4, remaining_qty=1.0, profit_guard_ok=False
    ) == (True, "escalate_market_timeout")
    p_ag = resolve_execution_policy("assetguardian", market_escalation_sec=180.0, market_escalation_max_drift_pct=1.5)
    assert p_ag.market_escalation_enabled is False
    assert resolve_execution_policy("fallbuyer").profile_name == "vexecutor"
    assert resolve_execution_policy("fallbuyer").allow_terminal_resubmit is False

    # 5. Contradictory force overrides raise ValueError in build_intent_place_kwargs
    mkt_intent = OrderIntent(
        intent_id="mkt_1", owner="monitortrades", venue="binance", symbol="TAOUSDC",
        side="SELL", order_type="MARKET", policy=resolve_execution_policy("monitortrades", is_forced=True),
        qty=1.0, reference_price=150.0,
    )
    with pytest.raises(ValueError):
        build_intent_place_kwargs(mkt_intent, crossing_allowed=False, force=False)
    passive_intent = OrderIntent(
        intent_id="pass_1", owner="vexecutor", venue="binance", symbol="TAOUSDC",
        side="BUY", order_type="LIMIT", policy=resolve_execution_policy("vexecutor"),
        qty=1.0, limit_price=140.0,
    )
    with pytest.raises(ValueError):
        build_intent_place_kwargs(passive_intent, crossing_allowed=True, force=True)

    # 6. Hashed 128-bit HL/Kraken CID with resolved_owner="monitororder" stays repriceable
    assert rc.is_order_repriceable_by_monitororder("0x674480abcdef1234567890abcdef1234", resolved_owner="monitororder") is True

    # 7. order_retry: defer_wait consolidates with RETRY_DEDUP=False; fast-poll on 300s MARKET escalation; activate refreshes expires_at_ts
    _isolated_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(oq, "RETRY_DEDUP", False)
    r1 = oq.enqueue("TAOUSDC", "BUY", 1.0, {}, requested_price=100.0, failure_reason="defer_wait", provider_name="binance", kind="trend_signal", now=1000.0)
    r2 = oq.enqueue("TAOUSDC", "BUY", 1.1, {}, requested_price=101.0, failure_reason="defer_wait", provider_name="binance", kind="trend_signal", now=1010.0)
    assert r1 is not None and r2 is not None
    all_deferred = oq.load_all()
    assert len(all_deferred) == 1
    assert all_deferred[0]["id"] == r2
    assert all_deferred[0]["qty"] == pytest.approx(1.1)

    oq.rewrite([])
    esc_id = oq.enqueue(
        "TAOUSDC", "SELL", 1.0, {"force": True, "market": True}, requested_price=150.0,
        failure_reason="submit_pending", provider_name="binance", kind="monitor_order_replace_market",
        lifecycle="awaiting_cancel", replaces_order_id="555", replaces_original_qty=1.0,
        ttl_sec=300.0, now=1000.0,
    )
    rec_esc = oq.get(esc_id)
    assert oq.is_due(rec_esc, now=1035.0, poll_interval_sec=30.0) is True
    cl = oq.claim([esc_id], now=1290.0)[0]
    assert oq.activate_claimed_replacement(cl, 1.0, now=1290.0) == "activated"
    activated_rec = oq.get(esc_id)
    assert activated_rec["expires_at_ts"] == pytest.approx(1590.0)

    # 8. Hyperliquid replace_order fails closed (returns None) on 502/504/429/JSONDecodeError, and auth health treats network error as check_error
    hp = HyperliquidProvider(token="HYPE", live_enabled=True)
    hp._env_loaded = True
    hp._client_tried = True
    monkeypatch.setattr(hp, "_pair", lambda: "@107")
    monkeypatch.setattr(hp, "round_quantity", lambda _s, q: q)
    monkeypatch.setattr(hp, "round_price", lambda _s, p: p)
    for transient_msg in ("502 Bad Gateway", "504 Gateway Time-out", "429 Too Many Requests", "JSONDecodeError: Expecting value"):
        monkeypatch.setattr(
            hp, "_signer",
            lambda msg=transient_msg: SimpleNamespace(
                sz_decimals=lambda _t: 2,
                modify_spot_order=lambda *_a, **_kw: (False, None, msg),
            ),
        )
        assert hp.replace_order("HYPEUSDC", "88801", "SELL", 25.5, 2.0) is None

    monkeypatch.setattr(hp, "_signer", lambda: (_ for _ in ()).throw(ConnectionError("VPN blip")))
    net_rep = hp.check_execution_auth_health(now_ts=1_796_570_000.0)
    assert net_rep["status"] == "check_error"
    assert net_rep["alert"] is False


def test_adaptive_band_150_cap_and_unified_strictly_adverse_drift_cap(tmp_path, monkeypatch) -> None:
    """Adaptive band caps at 1.50% and unified strictly-adverse drift cap = band + 0.50% governs both LIMIT chase and MARKET escalation."""
    import order_lifecycle
    from order_executor.policy import compute_adverse_drift_pct

    # 1. Pure SSOT math: band cap = 1.50%, adverse cap = min(band + 0.50%, max_cap_pct)
    assert order_lifecycle.NEAR_MARKET_BAND_CAP_PCT == pytest.approx(1.50)
    assert order_lifecycle.NEAR_MARKET_ADVERSE_DRIFT_EXTRA_PCT == pytest.approx(0.50)
    assert order_lifecycle.resolve_near_market_band_pct("ARBUSDC", 0.12, vol_1h_pct=4.0, tick_size=0.0) == pytest.approx(1.50)
    assert order_lifecycle.resolve_adverse_drift_cap_pct(0.40, max_cap_pct=2.0) == pytest.approx(0.90)
    assert order_lifecycle.resolve_adverse_drift_cap_pct(1.00, max_cap_pct=2.0) == pytest.approx(1.50)
    assert order_lifecycle.resolve_adverse_drift_cap_pct(1.50, max_cap_pct=2.0) == pytest.approx(2.00)
    assert order_lifecycle.resolve_adverse_drift_cap_pct(1.50, max_cap_pct=1.5) == pytest.approx(1.50)
    assert compute_adverse_drift_pct("BUY", 100.0, 101.2) == pytest.approx(1.2)
    assert compute_adverse_drift_pct("BUY", 100.0, 98.0) == pytest.approx(-2.0)
    assert compute_adverse_drift_pct("SELL", 100.0, 98.5) == pytest.approx(1.5)
    assert compute_adverse_drift_pct("SELL", 95.0, 100.0) == pytest.approx(-5.26315789, rel=1e-5)

    # 2. Calm asset (vol_1h=0.80% -> band=0.40%, unified adverse drift cap=0.90%)
    _isolated_queue(tmp_path, monkeypatch)
    now_s = 1_796_580_000.0
    monkeypatch.setattr(monitororder.time, "time", lambda: now_s)
    monkeypatch.setattr(monitororder, "resolve_cached_volatility_1h_pct", lambda _sym: 0.80)

    # 2a. BUY resting @ 100.80 (initial=100.00), spot=101.00 (0.20% inside band, BUT +1.00% > 0.90% adverse cap)
    #     Even aged 250s (> 180s), BOTH MARKET escalation and LIMIT chase are blocked; order stays resting on book.
    monitororder.reset_monitororder_state_for_test()
    monitororder.initial_buy_prices["701"] = 100.0
    monitororder._near_market_since["701"] = now_s - 250.0
    buy_over_cap = {
        "701": {"orderId": "701", "clientOrderId": "TA_calm_1", "price": 100.80, "origQty": 1.0, "quantity": 1.0, "time": int((now_s - 250.0) * 1000)}
    }
    placed, canceled = _mock_monitor_place_env(
        monkeypatch, lambda side, _s: dict(buy_over_cap) if side == "BUY" else {}, lambda _s: 101.00,
    )
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 2.0)
    monitororder.monitor_open_orders_by_type("BTCUSDC", "BUY")
    assert placed == [] and canceled == []

    # 2b. BUY resting @ 100.55 (initial=100.00), spot=100.80 (+0.80% <= 0.90% adverse cap) -> allowed to chase/escalate
    monitororder.reset_monitororder_state_for_test()
    monitororder.initial_buy_prices["702"] = 100.0
    buy_within_cap = {
        "702": {"orderId": "702", "clientOrderId": "TA_calm_2", "price": 100.55, "origQty": 1.0, "quantity": 1.0, "time": int((now_s - 20.0) * 1000)}
    }
    placed, canceled = _mock_monitor_place_env(
        monkeypatch, lambda side, _s: dict(buy_within_cap) if side == "BUY" else {}, lambda _s: 100.80,
    )
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 2.0)
    monitororder.monitor_open_orders_by_type("BTCUSDC", "BUY")
    assert len(placed) == 1 and placed[0][1] == "BUY"

    # 2c. Favorable drift on SELL (initial=95.0, resting @ 100.30, spot=100.00 -> adverse drift -5.26%) -> NOT blocked
    monitororder.reset_monitororder_state_for_test()
    monitororder.initial_sell_prices["703"] = 95.0
    sell_favorable = {
        "703": {"orderId": "703", "clientOrderId": "TA_fav_1", "price": 100.30, "origQty": 1.0, "quantity": 1.0, "time": int((now_s - 20.0) * 1000)}
    }
    placed, canceled = _mock_monitor_place_env(
        monkeypatch, lambda side, _s: dict(sell_favorable) if side == "SELL" else {}, lambda _s: 100.00,
    )
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 2.0)
    monitororder.monitor_open_orders_by_type("BTCUSDC", "SELL")
    assert len(placed) == 1 and placed[0][1] == "SELL"

    # 3. Volatile asset (vol_1h=4.0% -> band=1.50%, unified adverse drift cap=2.00%)
    monkeypatch.setattr(monitororder, "resolve_cached_volatility_1h_pct", lambda _sym: 4.0)
    monitororder.reset_monitororder_state_for_test()
    monitororder.initial_buy_prices["704"] = 100.0
    buy_vol_ok = {
        "704": {"orderId": "704", "clientOrderId": "TA_vol_1", "price": 101.40, "origQty": 1.0, "quantity": 1.0, "time": int((now_s - 20.0) * 1000)}
    }
    placed, canceled = _mock_monitor_place_env(
        monkeypatch, lambda side, _s: dict(buy_vol_ok) if side == "BUY" else {}, lambda _s: 101.85,
    )
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 2.0)
    monitororder.monitor_open_orders_by_type("ARBUSDC", "BUY")
    assert len(placed) == 1

    # Exceeding volatile 2.00% cap (+2.15% adverse) -> stays resting on book without cancel
    monitororder.reset_monitororder_state_for_test()
    monitororder.initial_buy_prices["705"] = 100.0
    buy_vol_over = {
        "705": {"orderId": "705", "clientOrderId": "TA_vol_2", "price": 101.50, "origQty": 1.0, "quantity": 1.0, "time": int((now_s - 250.0) * 1000)}
    }
    placed, canceled = _mock_monitor_place_env(
        monkeypatch, lambda side, _s: dict(buy_vol_over) if side == "BUY" else {}, lambda _s: 102.15,
    )
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 2.0)
    monitororder.monitor_open_orders_by_type("ARBUSDC", "BUY")
    assert placed == [] and canceled == []
    monitororder.reset_monitororder_state_for_test()


def test_audit_coarse_tick_drift_cap_no_inversion_and_hashed_venue_cid_rotation_carryover(tmp_path, monkeypatch) -> None:
    """M1+L1: Coarse-tick band never inverts drift cap, and hashed-venue CID rotation preserves anchor/dwell."""
    import order_lifecycle

    # 1. M1: Coarse tick symbol (ARBUSDC @ 0.08, tick=0.0001 -> tick_pct=0.125%, vol_1h=3.0%)
    coarse_band = order_lifecycle.resolve_near_market_band_pct("ARBUSDC", 0.08, vol_1h_pct=3.0, tick_size=0.0001)
    assert coarse_band > 2.0
    # resolve_adverse_drift_cap_pct itself never returns < band_pct even with a smaller hard max_cap_pct
    assert order_lifecycle.resolve_adverse_drift_cap_pct(coarse_band, max_cap_pct=2.0) >= coarse_band

    # In monitororder, tick overflow scales max_cap_pct so full +0.50% headroom is preserved for coarse-tick symbols
    _isolated_queue(tmp_path, monkeypatch)
    now_s = 1_796_600_000.0
    monkeypatch.setattr(monitororder.time, "time", lambda: now_s)
    monkeypatch.setattr(monitororder, "resolve_cached_volatility_1h_pct", lambda _sym: 3.0)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 2.0)
    monitororder.reset_monitororder_state_for_test()
    monitororder.initial_buy_prices["801"] = 0.0782  # spot 0.0800 -> +2.30% adverse (< coarse_band + 0.50% ~= 2.54%)
    buy_coarse = {
        "801": {"orderId": "801", "clientOrderId": "TA_coarse", "price": 0.0790, "origQty": 100.0, "quantity": 100.0, "time": int((now_s - 20.0) * 1000)}
    }
    placed, _ = _mock_monitor_place_env(
        monkeypatch, lambda side, _s: dict(buy_coarse) if side == "BUY" else {}, lambda _s: 0.0800,
    )
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 2.0)
    monkeypatch.setattr(monitororder.mkt, "price_tick_size", lambda _s, **_kw: 0.0001, raising=False)
    monitororder.monitor_open_orders_by_type("ARBUSDC", "BUY")
    assert len(placed) == 1

    # 2. L1: Hyperliquid/Kraken 128-bit hashed venue CID after rev 1 -> rev 2 rotation still recovers anchor & dwell via accepted_cid_map
    monitororder.reset_monitororder_state_for_test()
    monitororder.order_retry.rewrite([])
    rid = monitororder.order_retry.enqueue(
        "HYPEUSDC", "BUY", 2.0,
        {"client_order_id": "MO_MN_OR_999_2", "module": "monitororder"},
        requested_price=60.0, ref_price=60.0, provider_name="hyperliquid", now=now_s - 10.0,
    )
    claim = monitororder.order_retry.claim([rid], now=now_s - 5.0)[0]
    assert monitororder.order_retry.complete_claim(
        claim, "accepted", now=now_s - 5.0, order={"orderId": "777001"}, provider_name="hyperliquid"
    ) is True
    monitororder.initial_buy_prices["MO_MN_OR_999"] = 58.0
    monitororder._near_market_since["MO_MN_OR_999"] = now_s - 120.0
    hl_rotated = {
        "777001": {
            "orderId": "777001",
            "clientOrderId": "0xdeadbeef000000000000000000000002",
            "price": 60.0,
            "origQty": 2.0,
            "quantity": 2.0,
            "time": int((now_s - 5.0) * 1000),
        }
    }
    monkeypatch.setattr(monitororder, "resolve_cached_volatility_1h_pct", lambda _sym: 1.0)
    monkeypatch.setattr(monitororder.mkt, "price_tick_size", lambda _s, **_kw: 0.01, raising=False)
    _mock_monitor_place_env(
        monkeypatch, lambda side, _s: dict(hl_rotated) if side == "BUY" else {}, lambda _s: 60.10,
    )
    monkeypatch.setattr(monitororder, "_resolve_provider_name", lambda _s: "hyperliquid")
    monitororder.monitor_open_orders_by_type("HYPEUSDC", "BUY")
    assert monitororder.initial_buy_prices.get("777001") == pytest.approx(58.0)
    assert monitororder._near_market_since.get("777001") == pytest.approx(now_s - 120.0)
    assert "777001" in monitororder._derived_replacement_order_ids
    monitororder.reset_monitororder_state_for_test()
