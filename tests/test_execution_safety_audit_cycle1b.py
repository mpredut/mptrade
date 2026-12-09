"""Regression tests for Deep Execution & Capital Safety Audit (Cycle #1 Sector B).

Covers all 12 verified fixes (4 P0, 6 P1, 2 P2):
- P0-1: T212 crash-resume reconciliation fails closed without order_by_client_id
- P0-2: monitororder cancel-replace distinguishes ambiguous cancel timeout from already-terminal cancels
- P0-3: rtrade legacy loop never misattributes another bot's fill while its own order_id is open
- P0-4: monitortrades defers to active order_retry_worker outbox record past 60s
- P1-1: tradeall, assetguardian, and HyperliquidProvider prune already-filled orders on cancel failure
- P1-2: awaiting_cancel records with None/refused submission_state retire after unconfirmed-open grace
- P1-3: is_fixed_limit_record modern passive LIMITs & monitor_order_replace G_PROF price clamp
- P1-4: activate_claimed_replacement clamps minor partial-fill lag instead of deadlocking
- P1-5: TrackedOrderLifecycle retries transient cancel errors after backoff (never 4h wedge)
- P1-6: OrderLedgerReconciler defers premature absent-cancel when fill cache trails & reconciles late fills
- P2-1: monitortrades below-cost TP emergency cancels resting orders + bypasses all; TP restore uses wait_for_trend=False
- P2-2: vexecutor persists bid_episode_ts atomically with pending before submit
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from providers.strategy_executor import OrderReconciliationCapabilities, OrderStatus, ProviderError


def test_p0_1_t212_resume_reconcile_fails_closed_without_cid_lookup() -> None:
    from providers.intent_execution import reconcile_open_intent_by_client_id

    class _NoCidInst:
        symbol = "NVDA_US_EQ"
        provider_name = "t212"
        _provider = SimpleNamespace(name="t212")

        def open_orders(self):
            return []

    intent = {
        "intent_id": "intent_1796600000_buy_nvda",
        "symbol": "NVDA_US_EQ",
        "side": "BUY",
        "status": "PENDING_EXECUTION",
        "_resume_reconcile_cid": True,
    }
    res = reconcile_open_intent_by_client_id(_NoCidInst(), intent, now_ts=1_796_600_100.0)
    assert res is True
    assert intent["history"][-1]["action"] == "RECONCILE_DEFERRED_LOOKUP_ERROR"
    assert intent["history"][-1]["reason"] == "client_order_id_lookup_unsupported"


def test_p0_2_monitororder_cancel_timeout_vs_already_terminal(tmp_path, monkeypatch) -> None:
    import monitororder as mo
    import order_retry as oq

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)

    def _run_case(*, cancel_fn):
        oq.rewrite([])
        rid = oq.enqueue(
            "TAOUSDC",
            "SELL",
            1.0,
            {"client_order_id": "MO_TA_OR_555_0", "smart": False, "post_only": False, "kind": "monitor_order_replace"},
            requested_price=155.0,
            ref_price=155.0,
            provider_name="binance",
            kind="monitor_order_replace",
            lifecycle="awaiting_cancel",
            replaces_order_id="555",
            replaces_original_qty=1.0,
            now=1000.0,
        )
        claim = oq.claim([rid], now=1001.0)[0]
        placed = []

        def _fake_place(sym, side, px, qty, **kw):
            placed.append((sym, side, px, qty, kw))
            return {"orderId": "new_777", "status": "NEW"}

        with (
            patch.object(mo.api, "cancel_order", side_effect=cancel_fn),
            patch.object(mo.mkt, "order_status", return_value=OrderStatus("canceled", 0.0, 0.0, 0.0, venue_status="CANCELED")),
            patch.object(mo.api, "place", side_effect=_fake_place),
            patch.object(mo.order_lifecycle, "complete_accepted_claim", return_value=True),
            patch.object(mo, "_resolve_provider", return_value=None),
        ):
            mo._dispatch_native_or_cancel_replace(
                symbol="TAOUSDC",
                order_type="SELL",
                order_id="555",
                oid_str="555",
                price=156.0,
                price_f=156.0,
                new_price=155.0,
                quantity=1.0,
                original_quantity=1.0,
                provider_name="binance",
                replacement_claim=claim,
                client_order_id="MO_TA_OR_555_0",
                cache_permit=object(),
                preflight_qty=1.0,
                replace_bypass_guards=["G_PROF"],
                replace_wait_for_trend=False,
                replace_post_only=False,
                escalate_to_market=False,
                orders={"555": {}},
                initial_prices={"555": 156.0},
            )
        return placed, oq.load_all()

    # Half A: transient cancel timeout after venue canceled MUST still place replacement
    placed_timeout, _ = _run_case(cancel_fn=RuntimeError("Read timed out"))
    assert len(placed_timeout) == 1
    assert placed_timeout[0][:4] == ("TAOUSDC", "SELL", 155.0, 1.0)

    # Half B1: Kraken/T212/HL idempotent already-terminal cancel payload {"remainingQty": 0.0} MUST NOT resurrect
    placed_idem, queue_idem = _run_case(cancel_fn=lambda *_a, **_kw: {"remainingQty": 0.0})
    assert placed_idem == []
    assert queue_idem == []

    # Half B2: explicit terminal cancel error MUST NOT resurrect
    placed_term, queue_term = _run_case(cancel_fn=ProviderError("Unknown order sent"))
    assert placed_term == []
    assert queue_term == []


def test_p0_3_rtrade_legacy_loop_ignores_other_bot_fill_when_order_id_open() -> None:
    import rtrade

    class _StopAfterCheck(Exception):
        pass

    bot = rtrade.TradingBot("TAOUSDC", 2.0, 0.0064)
    fill_price_calls = []
    followup_calls = []

    def _fake_latest_fill(*args, **kwargs):
        fill_price_calls.append((args, kwargs))
        return 150.25

    def _fake_place(sym, side, px, qty, **kw):
        if kw.get("kind") == "rtrade_followup":
            followup_calls.append((sym, side, px, qty, kw))
        return {"orderId": "oid_1", "price": "149.0", "status": "NEW"}

    price_calls = [0]

    def _price_then_stop(*_args, **_kwargs):
        price_calls[0] += 1
        if price_calls[0] >= 2:
            raise _StopAfterCheck()
        return 149.5

    with (
        patch.object(bot, "_place_legacy_side_order", return_value={"orderId": "oid_1", "price": "149.0"}),
        patch.object(bot, "_finish_side_precheck"),
        patch.object(rtrade, "_order_fully_filled", return_value=False),
        patch.object(rtrade.mkt, "latest_fill_price", side_effect=_fake_latest_fill),
        patch.object(rtrade.mkt, "place", side_effect=_fake_place),
        patch.object(rtrade.api, "get_current_price", side_effect=_price_then_stop),
        patch.object(rtrade.time, "sleep"),
        patch.object(rtrade, "WAIT_FOR_ORDER", 1),
    ):
        with pytest.raises(_StopAfterCheck):
            bot._repetitive_side_loop("BUY", 149.5, 152.0)

    assert price_calls[0] == 2
    assert fill_price_calls == []
    assert followup_calls == []


def test_p0_4_monitortrades_defers_to_active_outbox_record_past_60s(tmp_path, monkeypatch) -> None:
    import monitortrades as mt
    import order_retry as oq

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    oq.rewrite([])

    t0 = 1_800_000_000.0
    rid = oq.enqueue(
        "TAOUSDC",
        "SELL",
        2.0,
        {"client_order_id": "MT_OR_abc_0", "module": "monitortrades", "smart": False},
        requested_price=145.0,
        provider_name="t212",
        submission_state="unknown",
        now=t0,
    )
    assert rid

    fake_inst = SimpleNamespace(
        symbol="TAOUSDC",
        provider_name="t212",
        _provider=None,
        open_orders=lambda: [],
    )
    mt._PENDING_STOP_EXIT["TAOUSDC"] = {
        "time": t0,
        "kind": "STOP",
        "client_order_id": "MT_OR_abc_0",
        "intent_id": "mt_sl_TAOUSDC_1",
    }
    try:
        # Even 180s later (> 60s), active outbox record prevents monitortrades from firing duplicate order
        assert mt._is_pending_exit_active("TAOUSDC", fake_inst, 2.0, 0.01, t0 + 180.0, current_price=145.0) is True

        # Once outbox record is cleared, monitortrades may retry normally past 60s
        oq.rewrite([])
        assert mt._is_pending_exit_active("TAOUSDC", fake_inst, 2.0, 0.01, t0 + 180.0, current_price=145.0) is False
    finally:
        mt._PENDING_STOP_EXIT.clear()


def test_p1_1_hl_tradeall_and_assetguardian_prune_already_filled_orders() -> None:
    import assetguardian as ag
    from providers.hyperliquid_provider import HyperliquidProvider
    import tradeall as ta

    # 1. HyperliquidProvider.cancel_order returns {"remainingQty": 0.0} when cancel() is False and order is closed
    hp = HyperliquidProvider(token="HYPE", live_enabled=True)
    hp._pair = lambda: "@107"
    hp._signer = lambda: SimpleNamespace(cancel=lambda _pair, _oid: False)
    hp.order_status = lambda _sym, _oid: OrderStatus("closed", 1.0, 50.0, 0.02, venue_status="FILLED")
    assert hp.cancel_order("HYPEUSDC", "628244080071") == {"remainingQty": 0.0}

    # 2. tradeall prunes filled order ID instead of accumulating it forever on generic ProviderError
    resolved_ta = []
    existing = [1001]
    with (
        patch.object(ta.mkt, "cancel_order", side_effect=ProviderError("cancel_order(1001): the venue did not confirm the cancellation")),
        patch.object(ta.mkt, "order_status", return_value=OrderStatus("closed", 1.0, 100.0, 0.0, venue_status="FILLED")),
        patch.object(ta.order_retry, "resolve_accepted_order", side_effect=lambda *a, **kw: resolved_ta.append((a, kw)) or True),
        patch.object(ta.api, "cancel_expired_orders"),
        patch.object(ta, "_fire_order", return_value={"orderId": 1002}),
    ):
        out = ta.track_and_place_order("BUY", "BTCUSDC", 1, 50000.0, 50000.0, order_ids=existing)
    assert out == [1002]
    assert len(resolved_ta) == 1

    # 3. assetguardian._resolve_blocking_sell_orders drops already-filled order without adding to rollback list
    ag._rtrade_sell_block_since["TAOUSDC"] = 1.0
    canceled_out: list[dict] = []
    resolved_ag = []
    blocking = [{"orderId": "rt_99", "clientOrderId": "RT_99", "side": "SELL", "price": "155.0", "origQty": "1.0"}]
    with (
        patch.object(ag.mkt, "cancel_order", side_effect=ProviderError("cancel_order(rt_99): the venue did not confirm the cancellation")),
        patch.object(ag.mkt, "order_status", return_value=OrderStatus("closed", 1.0, 155.0, 0.0, venue_status="FILLED")),
        patch.object(ag, "resolve_accepted_order", side_effect=lambda *a, **kw: resolved_ag.append((a, kw)) or True),
    ):
        rem = ag._resolve_blocking_sell_orders("TAOUSDC", blocking, canceled_orders_out=canceled_out)
    assert rem == []
    assert canceled_out == []
    assert len(resolved_ag) == 1


def test_p1_2_awaiting_cancel_with_refused_sub_state_retires_after_grace(tmp_path, monkeypatch) -> None:
    import order_retry as oq
    import order_retry_worker as worker

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    oq.rewrite([])

    t0 = 1_800_000_000.0
    rid = oq.enqueue(
        "HYPEUSDC",
        "SELL",
        1.0,
        {"client_order_id": "MO_TA_OR_888_0", "smart": False},
        requested_price=60.0,
        provider_name="hyperliquid",
        lifecycle="awaiting_cancel",
        replaces_order_id="888",
        replaces_original_qty=1.0,
        submission_state="refused",
        now=t0,
    )
    mkt_open = SimpleNamespace(
        order_status=lambda *_a, **_kw: OrderStatus("open", 0.0, 0.0, 0.0, venue_status="OPEN"),
        reconciliation_capabilities=lambda *_a, **_kw: OrderReconciliationCapabilities(lookup_by_client_order_id=True),
    )
    stats = {"succeeded": 0, "reconciled": 0, "quarantined": 0}
    c1 = oq.claim([rid], now=t0 + 10.0)[0]
    worker._process_awaiting_cancel_claim(mkt_open, c1, "HYPEUSDC", "hyperliquid", t0 + 10.0, stats)
    rec1 = oq.get(rid)
    assert rec1 is not None
    assert rec1["cancel_unconfirmed_since_ts"] == pytest.approx(t0 + 10.0)

    c2 = oq.claim([rid], now=t0 + 75.0)[0]
    worker._process_awaiting_cancel_claim(mkt_open, c2, "HYPEUSDC", "hyperliquid", t0 + 75.0, stats)
    assert oq.load_all() == []


def test_p1_3_fixed_limit_detection_and_monitor_replace_gprof_clamp(tmp_path, monkeypatch) -> None:
    from order_executor import build_producer_place_kwargs
    import order_retry as oq
    import order_retry_worker as worker

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(worker, "alert", SimpleNamespace(notify=lambda *a, **kw: None))

    # Modern passive fixed-limit order (no explicit "market": False) is recognized as fixed-limit
    vx_kw = build_producer_place_kwargs(
        owner="vexecutor", venue="binance", symbol="BTCUSDC", side="BUY",
        qty=0.1, limit_price=55000.0, reference_price=55000.0, crossing_allowed=False, kind="VEXECUTOR_DEEP_BID",
    )
    assert "market" not in vx_kw
    assert oq.is_fixed_limit_record({"requested_price": 55000.0, "kind": "VEXECUTOR_DEEP_BID", "place_kwargs": vx_kw}) is True

    # tradeall and monitortrades spot-relative QUEUE orders stay dynamic (not fixed-limit)
    mt_tp_kw = build_producer_place_kwargs(
        owner="monitortrades", venue="kraken", symbol="TAOUSD", side="SELL",
        qty=1.0, limit_price=160.0, reference_price=160.0, crossing_allowed=False, kind="TP",
    )
    assert oq.is_fixed_limit_record({"requested_price": 160.0, "kind": "TP", "place_kwargs": mt_tp_kw}) is False
    ta_kw = build_producer_place_kwargs(
        owner="tradeall", venue="hyperliquid", symbol="HYPEUSDC", side="BUY",
        qty=1.0, limit_price=50.0, reference_price=50.0, crossing_allowed=False, kind="trend_signal",
    )
    assert oq.is_fixed_limit_record({"requested_price": 50.0, "kind": "trend_signal", "place_kwargs": ta_kw}) is False

    # monitor_order_replace SELL fallback NEVER sells below G_PROF-verified requested_price
    oq.rewrite([])
    t0 = 1_800_000_000.0
    oq.enqueue(
        "BTCUSDC",
        "SELL",
        0.05,
        {"smart": False, "post_only": False, "kind": "monitor_order_replace", "client_order_id": "MO_TA_OR_1_0"},
        requested_price=50000.0,
        ref_price=50000.0,
        kind="monitor_order_replace",
        provider_name="binance",
        submission_state="refused",
        now=t0,
    )
    placed_calls = []

    class _FakeMkt:
        def get_current_price(self, _sym, **_kw):
            return 49950.0

        def provider_by_name(self, _v):
            return SimpleNamespace(supports_post_only=lambda: False)

        def reconciliation_capabilities(self, *_a, **_kw):
            return OrderReconciliationCapabilities(lookup_by_client_order_id=True)

        def place(self, sym, side, px, qty, **kw):
            placed_calls.append((sym, side, px, qty, kw))
            return {"orderId": "88888", "status": "NEW"}

    stats = worker.process_once(_FakeMkt(), now=t0 + 400.0)
    assert stats["succeeded"] == 1
    assert len(placed_calls) == 1
    assert placed_calls[0][2] == pytest.approx(50000.0)


def test_p1_4_activate_claimed_replacement_clamps_partial_fill_lag(tmp_path, monkeypatch) -> None:
    import order_retry as oq

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    oq.rewrite([])

    t0 = 1_800_000_000.0
    rid = oq.enqueue(
        "BTCUSDC",
        "SELL",
        0.8,
        {"client_order_id": "MO_TA_OR_444_0", "smart": False},
        requested_price=60000.0,
        provider_name="binance",
        lifecycle="awaiting_cancel",
        replaces_order_id="444",
        replaces_original_qty=1.0,
        now=t0,
    )
    cl = oq.claim([rid], now=t0 + 5.0)[0]
    # Exceeding original order qty is still rejected
    assert oq.activate_claimed_replacement(cl, 1.05, now=t0 + 6.0) is None
    # Minor filled_qty lag (0.801 between current_qty=0.8 and orig_qty=1.0) clamps cleanly to 0.8
    assert oq.activate_claimed_replacement(cl, 0.801, now=t0 + 6.0) == "activated"
    rec = oq.get(rid)
    assert rec is not None
    assert rec["lifecycle"] == "submit_pending"
    assert rec["qty"] == pytest.approx(0.8)


def test_p1_5_tracked_order_lifecycle_retries_transient_cancel_error_after_backoff() -> None:
    from order_lifecycle import TrackedOrderLifecycle

    clock = [2000.0]
    cancel_calls = []
    statuses = [
        OrderStatus("open", 0.0, 0.0, 0.0),
        OrderStatus("open", 0.0, 0.0, 0.0),
        OrderStatus("open", 0.0, 0.0, 0.0),
        OrderStatus("canceled", 0.0, 0.0, 0.0),
    ]

    class _Api:
        def order_status(self, _sym, _oid, **_kw):
            return statuses.pop(0) if len(statuses) > 1 else statuses[0]

        def cancel_order(self, sym, oid, **_kw):
            cancel_calls.append((clock[0], sym, oid))
            if len(cancel_calls) == 1:
                raise ProviderError("transient HTTP 503")
            return {"status": "CANCELED"}

    stored = {}

    def _persist(val):
        stored["val"] = dict(val) if isinstance(val, dict) else None

    lc = TrackedOrderLifecycle(
        _Api(), provider_name="binance", max_age_seconds=900.0,
        cancel_retry_backoff_seconds=120.0, clock=lambda: clock[0],
    )
    pending = lc.new_intent(
        intent_id="ag_1", client_order_id="AG_1", symbol="TAOUSDC", side="SELL",
        requested_qty=1.0, requested_price=150.0,
    )
    pending["order_id"] = "701"
    pending["created_at"] = 1000.0

    # Tick 1 (t=2000): first cancel fails transiently -> active with cancel_error
    r1 = lc.reconcile(pending, persist=_persist)
    assert r1.outcome == "active"
    assert len(cancel_calls) == 1
    assert "cancel_error" in stored["val"]

    # Tick 2 (t=2030, within 120s backoff): does NOT spam cancel
    clock[0] = 2030.0
    r2 = lc.reconcile(stored["val"], persist=_persist)
    assert r2.outcome == "active"
    assert len(cancel_calls) == 1

    # Tick 3 (t=2125, past 120s backoff): retries cancel and reaches terminal cleanly!
    clock[0] = 2125.0
    r3 = lc.reconcile(stored["val"], persist=_persist)
    assert r3.outcome == "terminal"
    assert len(cancel_calls) == 2


def test_p1_6_order_ledger_defers_trailing_fill_cache_and_recovers_late_fill(tmp_path) -> None:
    from order_ledger_reconciler_worker import OrderLedgerReconciler
    from providers.order_ledger import OrderEventType, OrderLedgerWriter
    from state_io import read_jsonl_records, save_json_state

    cdir = tmp_path / "cachedb"
    cdir.mkdir()
    t0 = 1_800_000_000.0

    writer = OrderLedgerWriter(cachedb_dir=str(cdir))
    writer.record_event(
        OrderEventType.ACKED,
        venue="t212",
        symbol="NVDA_US_EQ",
        owner="ai_executor",
        side="SELL",
        qty=1.22,
        px=157.34,
        iid="iid-nvda-1",
        vid="61262759538",
        ts=t0,
        src="gateway",
    )

    open_path = str(cdir / "cache_order_open_t212.json")
    filled_path = str(cdir / "cache_order_filled_t212.json")

    # Open cache verifies NVDA_US_EQ absent at t0 + 30s while filled cache still lags at t0 + 5s
    save_json_state(open_path, {"items": {}, "verified_ts": t0 + 30.0, "symbol_verified_ts": {"NVDA_US_EQ": t0 + 30.0}})
    save_json_state(filled_path, {"items": {}, "fetchtime": {"NVDA_US_EQ": round((t0 + 5.0) * 1000.0)}})

    rec = OrderLedgerReconciler(cachedb_dir=str(cdir), use_singletons=False, reconcile_grace_sec=10.0)
    s1 = rec.reconcile_once(now_ts=t0 + 35.0)
    # Part A: deferred because filled cache lags open cache within fill_sync_grace_sec (180s)
    assert s1["active_count"] == 1
    assert s1["reconciled_closed"] == 0

    # Part B: if filled cache lags past 180s and Step 5 closes as absent_from_verified_open_book,
    # a late fill arriving in cache_order_filled STILL upgrades via absent_canceled_watch!
    save_json_state(open_path, {"items": {}, "verified_ts": t0 + 250.0, "symbol_verified_ts": {"NVDA_US_EQ": t0 + 250.0}})
    s2 = rec.reconcile_once(now_ts=t0 + 255.0)
    assert s2["active_count"] == 0
    assert s2["reconciled_closed"] == 1

    # Now filled cache catches up: first a partial 0.5 (watch must stay), then the real fill -> Step 4b emits RECONCILED_FILLED
    for fill_qty, fetch_ts in ((0.5, t0 + 280.0), (1.22, t0 + 300.0)):
        save_json_state(
            filled_path,
            {
                "items": {
                    "NVDA_US_EQ": [{
                        "orderId": "61262759538",
                        "symbol": "NVDA_US_EQ",
                        "side": "SELL",
                        "quantity": fill_qty,
                        "price": 157.34,
                        "status": "FILLED",
                        "time": round((t0 + 20.0) * 1000.0),
                    }]
                },
                "fetchtime": {"NVDA_US_EQ": round(fetch_ts * 1000.0)},
            },
        )
        s3 = rec.reconcile_once(now_ts=fetch_ts + 5.0)
    assert s3["reconciled_filled"] == 1
    closed_files = rec.list_closed_files()
    assert len(closed_files) == 1
    rows = read_jsonl_records(closed_files[0])
    assert any(r.get("vid") == "61262759538" and r.get("state") == "FILLED" for r in rows)


def test_p2_1_monitortrades_below_cost_tp_emergency_and_tp_restore() -> None:
    import monitortrades as mt
    from strategies import mt_position_accounting as mt_acc

    mt._TP_RIDE_STATE.clear()
    mt._PENDING_STOP_EXIT.clear()
    canceled_ids = []
    placed = []
    free_box = [0.0]

    def _cancel(oid):
        canceled_ids.append(oid)
        free_box[0] = 4.0
        return {"orderId": oid, "status": "CANCELED"}

    fake_inst = SimpleNamespace(
        symbol="TAOUSDC",
        provider_name="binance",
        isolation="shared",
        open_orders=lambda: [{"orderId": "tp_lock_1", "side": "SELL", "price": "115.0", "origQty": "4.0"}],
        cancel_order=_cancel,
        free=lambda: free_box[0],
        place=lambda side, px, qty, **kw: placed.append((side, px, qty, kw)) or {"orderId": "em_1"},
    )
    snap = mt.PositionSnapshot(
        symbol="TAOUSDC",
        current_price=94.5,
        avg_buy_price=100.0,
        sellable_qty=0.0,
        net_qty=4.0,
        current_time_s=1_800_000_000.0,
    )
    dec = mt.ExitDecision(should_exit=True, action=mt.ExitAction.SELL, reason="mdhtp_profit_floor_breached", forced=True)
    with patch.object(mt, "_save_mt_state"), patch.object(mt, "_resolve_exit", return_value=True):
        ok = mt._execute_take_profit(fake_inst, snap, dec, 3600.0, 0.01, {"peak_price": 110.0, "buy_price": 100.0}, 0.07)
    assert ok is True
    assert canceled_ids == ["tp_lock_1"]
    assert len(placed) == 1
    assert placed[0][2] == pytest.approx(4.0)
    assert placed[0][3]["bypass_guards"] == {"all"}

    # Restore resting TP orders uses wait_for_trend=False and bypasses GT_S/G_PROF/GO1
    restored = []
    fake_restore_inst = SimpleNamespace(
        provider_name="binance",
        place=lambda side, px, qty, **kw: restored.append((side, px, qty, kw)) or {"orderId": "r1"},
    )
    mt_acc._restore_resting_tp_orders(
        fake_restore_inst,
        "TAOUSDC",
        [{"orderId": "tp_orig_7", "side": "SELL", "price": "115.0", "origQty": "4.0", "executedQty": "0.0"}],
        4.0,
        "refused",
    )
    assert len(restored) == 1
    assert restored[0][3]["wait_for_trend"] is False
    assert restored[0][3]["bypass_guards"] == {"GT_S", "G_PROF", "GO1"}


def test_p2_2_vexecutor_persists_bid_episode_ts_atomically_before_submit_crash(tmp_path) -> None:
    import vexecutor as vx
    from state_stores.vexecutor_state import VexecutorStateStore

    path = str(tmp_path / "vexecutor_state.json")
    t0 = 1_800_000_000.0
    plan = {"fall_pct": 5.0, "window_min": 60, "bid_price": 45000.0, "validity_sec": 3600.0}
    root = {"BTCUSDC": {"last_trigger_ts": t0, "episode_ts": t0}}

    class _SimulatedProcessKill(BaseException):
        pass

    with (
        patch.object(vx.mkt, "provider_name_for", return_value="binance"),
        patch.object(vx.mkt, "provider_by_name", return_value=SimpleNamespace(free_balance=lambda _a: 10000.0)),
        patch.object(vx.mkt, "place", side_effect=_SimulatedProcessKill("process killed mid-submit")),
    ):
        with pytest.raises(_SimulatedProcessKill):
            vx._evaluate_order("BTCUSDC", vx.vsignal.FALL, 500.0, plan, root, path, t0)

    # Disk state saved BEFORE submit already contains BOTH pending AND bid_episode_ts
    disk_state = VexecutorStateStore.load_state(path)
    assert disk_state["BTCUSDC"]["bid_episode_ts"] == pytest.approx(t0)
    assert "pending" in disk_state["BTCUSDC"]

    # On restart: pending reconciles to terminal (cancelled, nothing filled) -> bid_episode_ts stays set
    # -> NO duplicate BUY, and no exit is owed.
    from providers.strategy_executor import OrderStatus

    unfilled = OrderStatus("canceled", 0.0, 0.0, 0.0)
    submits_after = []
    with (
        patch.object(vx, "_lifecycle", return_value=SimpleNamespace(
            reconcile=lambda pending, persist: SimpleNamespace(outcome="terminal", intent=pending, status=unfilled)
        )),
        patch.object(vx, "_SUBMITTERS", {vx.vsignal.FALL: lambda *a, **kw: submits_after.append(a) or True}),
    ):
        vx._evaluate_order("BTCUSDC", vx.vsignal.FALL, 500.0, plan, disk_state, path, t0 + 30.0)
        vx._evaluate_order("BTCUSDC", vx.vsignal.FALL, 500.0, plan, disk_state, path, t0 + 60.0)
    assert submits_after == [] and set(disk_state) == {"BTCUSDC"}
