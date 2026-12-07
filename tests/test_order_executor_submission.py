"""Unit and regression tests for Step 5: order_executor.submission and Turn-1 fragmentation fixes."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import vexecutor as fb
import order_lifecycle
import order_retry as oq
import tradeall as ta
from instrument import Instrument
from order_executor import (
    ExecutionState,
    OrderIntent,
    build_intent_place_kwargs,
    classify_submission_outcome,
    resolve_execution_policy,
)
from providers.hyperliquid_provider import HyperliquidProvider
from providers.intent_execution import execute_enforce_intent_order
from providers.order_ledger import OrderEventType, _AUDIT_EVENT_TO_LEDGER_EVENT
from providers.strategy_executor import OrderStatus


def _isolated_queue(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "order_retry_queue.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "order_retry_queue.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(oq, "RETRY_DEDUP", False)
    oq.rewrite([])


def test_build_intent_place_kwargs_crossing_modes_and_retry_modes() -> None:
    pol_ta = resolve_execution_policy("tradeall")
    intent_ta = OrderIntent(
        intent_id="ta_1",
        owner="tradeall",
        venue="binance",
        symbol="TAOUSDC",
        side="BUY",
        order_type="LIMIT",
        policy=pol_ta,
        limit_price=154.0,
        motivation="upward_trend",
    )
    kw_cross = build_intent_place_kwargs(intent_ta, crossing_allowed=True, wait_for_trend=False)
    assert kw_cross["smart"] is False
    assert kw_cross["post_only"] is False
    assert kw_cross["wait_for_trend"] is False
    assert kw_cross["module"] == "tradeall"
    assert kw_cross["motivation"] == "upward_trend"
    assert "caller_owns_retry" not in kw_cross
    assert "intent_id" not in kw_cross

    kw_maker = build_intent_place_kwargs(intent_ta, crossing_allowed=False, wait_for_trend=False)
    assert kw_maker["post_only"] is True

    # PASSIVE_ONLY policy forces post_only=True even if crossing_allowed=True
    pol_fb = resolve_execution_policy("vexecutor", ttl_sec=57600.0)
    intent_fb = OrderIntent(
        intent_id="VX_abc123",
        owner="vexecutor",
        venue="binance",
        symbol="BTCUSDC",
        side="BUY",
        order_type="LIMIT",
        policy=pol_fb,
        qty=0.05,
        limit_price=60000.0,
        client_order_id="VX_abc123",
        kind="VEXECUTOR_DEEP_BID",
        motivation="vexecutor_deep_bid",
        ttl_sec=57600.0,
        bypass_guards=frozenset({"G_QLIMIT1", "GI_WHALE"}),
    )
    kw_fb = build_intent_place_kwargs(intent_fb, crossing_allowed=True, wait_for_trend=True, force=False)
    assert kw_fb["smart"] is False
    assert kw_fb["force"] is False
    assert kw_fb["post_only"] is True
    assert kw_fb["caller_owns_retry"] is True
    assert kw_fb["wait_for_trend"] is True
    assert kw_fb["module"] == "vexecutor"
    assert kw_fb["client_order_id"] == "VX_abc123"
    assert kw_fb["kind"] == "VEXECUTOR_DEEP_BID"
    assert kw_fb["ttl_sec"] == pytest.approx(57600.0)
    assert kw_fb["bypass_guards"] == {"G_QLIMIT1", "GI_WHALE"}
    assert "intent_id" not in kw_fb

    # MARKET forced intent emits force=True, post_only=False, and optional intent_id
    pol_mkt = resolve_execution_policy("monitortrades", kind="STOP", is_forced=True)
    intent_mkt = OrderIntent(
        intent_id="mt_stop_1",
        owner="monitortrades",
        venue="binance",
        symbol="TAOUSDC",
        side="SELL",
        order_type="MARKET",
        policy=pol_mkt,
        qty=1.0,
        reference_price=150.0,
    )
    kw_mkt = build_intent_place_kwargs(intent_mkt, crossing_allowed=False, include_intent_id=True)
    assert kw_mkt["force"] is True
    assert kw_mkt["post_only"] is False
    assert kw_mkt["intent_id"] == "mt_stop_1"
    assert kw_mkt["smart"] is False


def test_classify_submission_outcome() -> None:
    assert classify_submission_outcome({"orderId": "10", "status": "FILLED"}) == (ExecutionState.FILLED, None)
    assert classify_submission_outcome({"orderId": "11", "status": "NEW"}) == (ExecutionState.OPEN, None)
    assert classify_submission_outcome(
        None, {"state": "refused", "reason": "defer_wait"}
    ) == (ExecutionState.DEFERRED, "defer_wait")
    assert classify_submission_outcome(
        None, {"category": "refused_pre_submit", "reason": "below_min_notional"}
    ) == (ExecutionState.REJECTED_PERMANENT, "below_min_notional")
    assert classify_submission_outcome(
        None, {"state": "refused", "reason": "profit_guard"}
    ) == (ExecutionState.FAILED, "profit_guard")
    assert classify_submission_outcome(
        None, {"state": "unknown", "reason": "submit_ambiguous"}
    ) == (ExecutionState.SUBMIT_AMBIGUOUS, "submit_ambiguous")
    assert classify_submission_outcome(None, {}) == (ExecutionState.SUBMIT_AMBIGUOUS, None)


def test_tradeall_and_vexecutor_emit_canonical_policy_kwargs(monkeypatch) -> None:
    with (
        patch.object(ta, "_kalman_gate_blocks", return_value=(False, "off", None)),
        patch.object(ta, "TRADEALL_FIRE_SYMBOLS", {"TAOUSDC"}),
        patch.object(ta, "_resolve_provider_name", return_value="binance"),
        patch.object(ta, "allows_near_market_crossing", return_value=True),
        patch.object(ta.mkt, "place", return_value={"orderId": "ta-1"}) as mock_place,
    ):
        assert ta._fire_order("TAOUSDC", "BUY", 155.0, "upward_trend") == {"orderId": "ta-1"}
        kw = mock_place.call_args.kwargs
        assert kw["module"] == "tradeall"
        assert kw["smart"] is False
        assert kw["post_only"] is False
        assert kw["wait_for_trend"] is False
        assert kw["motivation"] == "upward_trend"
        assert "caller_owns_retry" not in kw

    captured: list[dict] = []

    def _fake_fb_place(symbol, side, price, qty, **kw):
        captured.append({"symbol": symbol, "side": side, "price": price, "qty": qty, **kw})
        return {"orderId": "fb-1", "status": "NEW"}

    monkeypatch.setattr(fb.mkt, "place", _fake_fb_place)
    monkeypatch.setattr(fb.mkt, "provider_name_for", lambda _s: "binance")
    monkeypatch.setattr(fb.mkt, "provider_by_name", lambda _n: SimpleNamespace(free_balance=lambda _a: 500.0))
    monkeypatch.setattr(fb.VexecutorStateStore, "save_state", lambda _r, _p: None)
    fake_lc = SimpleNamespace(
        new_intent=lambda **kw: dict(kw),
        submit=lambda intent, persist, submit: (
            submit(),
            SimpleNamespace(outcome="accepted", intent=intent),
        )[1],
    )
    monkeypatch.setattr(fb, "_lifecycle", lambda _sym, _val: fake_lc)
    fall = {"fall_pct": 4.0, "window_min": 60.0, "bid_price": 60000.0, "validity_sec": 57600.0}
    assert fb._submit_bid("BTCUSDC", 200.0, fall, 1796560000.0, {}, "state.json") is True
    assert len(captured) == 1
    assert captured[0]["post_only"] is True
    assert captured[0]["smart"] is False
    assert captured[0]["force"] is False
    assert captured[0]["caller_owns_retry"] is True
    assert captured[0]["module"] == "vexecutor"
    assert captured[0]["ttl_sec"] == pytest.approx(57600.0)
    assert captured[0]["kind"] == "VEXECUTOR_DEEP_BID"


def test_bug1a_pre_stage4_refusal_tags_submission_state_and_discards_cleanly(tmp_path, monkeypatch) -> None:
    _isolated_queue(tmp_path, monkeypatch)
    rec_refused = oq.enqueue(
        "TAOUSDC",
        "BUY",
        1.0,
        {"client_order_id": "AI_ref_1"},
        requested_price=150.0,
        now=1000.0,
        failure_reason="account_cache_not_fresh",
        provider_name="binance",
        intent_id="AI_intent_1",
        submission_state="refused",
    )
    assert rec_refused is not None
    assert oq.get(rec_refused)["submission_state"] == "refused"

    # Legacy pre-Stage-4 record without submission_state (non-ambiguous refusal) is also discardable
    rec_legacy = oq.enqueue(
        "TAOUSDC",
        "BUY",
        1.0,
        {"client_order_id": "AI_leg_1"},
        requested_price=150.0,
        now=1001.0,
        failure_reason="account_cache_not_fresh",
        provider_name="binance",
        intent_id="AI_intent_legacy",
    )
    assert rec_legacy is not None

    # Ambiguous record (even without submission_state) MUST remain protected
    rec_ambig = oq.enqueue(
        "TAOUSDC",
        "BUY",
        1.0,
        {"client_order_id": "AI_amb_1"},
        requested_price=150.0,
        now=1002.0,
        failure_reason="submit_ambiguous",
        provider_name="binance",
        intent_id="AI_intent_ambig",
    )
    assert rec_ambig is not None

    assert oq.discard_refused_intent_records("AI_intent_1") == [rec_refused]
    assert oq.discard_refused_intent_records("AI_intent_legacy") == [rec_legacy]
    assert oq.discard_refused_intent_records("AI_intent_ambig") == []
    assert [r["id"] for r in oq.load_all()] == [rec_ambig]

    # Instrument.place pre-Stage-4 refusal passes submission_state="refused" into order_retry.enqueue
    prov = SimpleNamespace(
        name="Binance",
        execution_enabled=True,
        validate_symbol=lambda _s: None,
        requires_cache_permit=lambda: False,
        defers_smart_cancellation=lambda: False,
        supports_business_minimum=lambda: True,
        supports_post_only=lambda: False,
        supports_order_validity=lambda: False,
        guards_internally=lambda: False,
        get_current_price=lambda _s: 150.0,
    )
    inst = Instrument("TAOUSDC", "TAOUSDC", "Binance", api=SimpleNamespace(provider_by_name=lambda _n: prov))
    enq_calls: list[dict] = []
    monkeypatch.setattr(oq, "enqueue", lambda *a, **kw: (enq_calls.append(dict(kw)), "rec-enq-1")[1])
    import instrument as inst_mod
    ctx = inst_mod._PlaceContext(
        side_u="BUY",
        price=150.0,
        qty=1.0,
        orig_price=150.0,
        orig_qty=1.0,
        kwargs={"intent_id": "AI_pre4_test"},
        caller_owns_retry=False,
        caller_module="ai_executor",
        order_kind="LIMIT",
        quantity_price=150.0,
        submit_attempted=False,
        reason="account_cache_snapshot_changed",
    )
    monkeypatch.setattr(inst, "_apply_outbox_lineage_prefix", lambda *_a, **_kw: None)
    monkeypatch.setattr(order_lifecycle, "log_order_outcome", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        inst_mod,
        "get_default_ledger_writer",
        lambda: SimpleNamespace(record_event=lambda *_a, **_kw: None),
    )
    inst._finalize_place_outcome(ctx, caller="ai_executor")
    assert len(enq_calls) == 1
    assert enq_calls[0]["submission_state"] == "refused"


def test_bug1b_advance_claimed_status_blocks_ai_and_passive_84h_resurrection(tmp_path, monkeypatch) -> None:
    _isolated_queue(tmp_path, monkeypatch)

    # 1. AI executor order (including Hyperliquid 0x cloid with intent_id="intent_...") must NOT retry_terminal
    ai_rec = oq.enqueue(
        "HYPEUSDC",
        "BUY",
        2.0,
        {"client_order_id": "0x1234567890abcdef1234567890abcdef"},
        requested_price=60.0,
        now=1000.0,
        provider_name="hyperliquid",
        intent_id="intent_ai_short_horizon",
    )
    assert oq.complete_claim(
        oq.claim([ai_rec], now=1001.0)[0],
        "accepted",
        order={"orderId": "5001", "status": "NEW"},
        now=1001.0,
    )
    claimed_ai = oq.claim([ai_rec], now=2000.0)[0]
    trans_ai = oq.advance_claimed_status(
        claimed_ai,
        OrderStatus("expired", 0.0, 0.0, 0.0, venue_status="EXPIRED"),
        now=2000.0,
    )
    assert trans_ai.action == "terminal"
    assert oq.get(ai_rec) is None

    # 2. Vexecutor passive order must NOT retry_terminal either
    fb_rec = oq.enqueue(
        "BTCUSDC",
        "BUY",
        0.05,
        {"client_order_id": "VX_deep_1", "module": "vexecutor"},
        requested_price=58000.0,
        now=1000.0,
        provider_name="binance",
        kind="VEXECUTOR_DEEP_BID",
    )
    assert oq.complete_claim(
        oq.claim([fb_rec], now=1001.0)[0],
        "accepted",
        order={"orderId": "5002", "status": "NEW"},
        now=1001.0,
    )
    claimed_fb = oq.claim([fb_rec], now=2000.0)[0]
    trans_fb = oq.advance_claimed_status(
        claimed_fb,
        OrderStatus("canceled", 0.0, 0.0, 0.0, venue_status="REJECTED"),
        now=2000.0,
    )
    assert trans_fb.action == "terminal"
    assert oq.get(fb_rec) is None

    # 3. Active tradeall order STILL transitions to retry_terminal for remaining quantity
    ta_rec = oq.enqueue(
        "TAOUSDC",
        "BUY",
        2.0,
        {"client_order_id": "TA_OR_1", "module": "tradeall"},
        requested_price=150.0,
        now=1000.0,
        provider_name="binance",
        kind="trend_signal",
    )
    assert oq.complete_claim(
        oq.claim([ta_rec], now=1001.0)[0],
        "accepted",
        order={"orderId": "5003", "status": "NEW"},
        now=1001.0,
    )
    claimed_ta = oq.claim([ta_rec], now=2000.0)[0]
    trans_ta = oq.advance_claimed_status(
        claimed_ta,
        OrderStatus("expired", 0.5, 75.0, 0.05, venue_status="EXPIRED"),
        now=2000.0,
    )
    assert trans_ta.action == "retry_terminal"
    assert trans_ta.remaining_qty == pytest.approx(1.5)


def test_bug2a_awaiting_cancel_reuse_refreshes_price_qty_and_kwargs_preserving_cid(tmp_path, monkeypatch) -> None:
    _isolated_queue(tmp_path, monkeypatch)
    rec_id_1 = oq.enqueue(
        "TAOUSDC",
        "BUY",
        1.0,
        {"post_only": False, "force": False},
        requested_price=150.0,
        ref_price=150.0,
        now=1000.0,
        provider_name="binance",
        kind="monitor_order_replace",
        lifecycle="awaiting_cancel",
        replaces_order_id="777001",
        replaces_original_qty=1.0,
        ttl_sec=1200.0,
    )
    assert rec_id_1 is not None
    orig_rec = oq.get(rec_id_1)
    orig_cid = orig_rec["place_kwargs"]["client_order_id"]

    # Second enqueue for same replaces_order_id refreshes price, qty, kind, force=True, ttl_sec while keeping CID
    rec_id_2 = oq.enqueue(
        "TAOUSDC",
        "BUY",
        0.8,
        {"post_only": False, "force": True, "market": True},
        requested_price=152.5,
        ref_price=152.5,
        now=1050.0,
        provider_name="binance",
        kind="monitor_order_replace_market",
        lifecycle="awaiting_cancel",
        replaces_order_id="777001",
        replaces_original_qty=1.0,
        ttl_sec=600.0,
    )
    assert rec_id_2 == rec_id_1
    refreshed = oq.get(rec_id_1)
    assert refreshed["place_kwargs"]["client_order_id"] == orig_cid
    assert refreshed["place_kwargs"]["force"] is True
    assert refreshed["place_kwargs"]["market"] is True
    assert refreshed["requested_price"] == pytest.approx(152.5)
    assert refreshed["ref_price"] == pytest.approx(152.5)
    assert refreshed["qty"] == pytest.approx(0.8)
    assert refreshed["kind"] == "monitor_order_replace_market"
    assert refreshed["ttl_sec"] == pytest.approx(600.0)

    # Once claimed by worker, an overlapping enqueue MUST NOT mutate the actively claimed record
    claimed = oq.claim([rec_id_1], now=1060.0)
    assert len(claimed) == 1
    rec_id_3 = oq.enqueue(
        "TAOUSDC",
        "BUY",
        0.5,
        {"force": False},
        requested_price=160.0,
        now=1065.0,
        provider_name="binance",
        kind="monitor_order_replace",
        lifecycle="awaiting_cancel",
        replaces_order_id="777001",
        replaces_original_qty=1.0,
    )
    assert rec_id_3 == rec_id_1
    still_claimed = oq.get(rec_id_1)
    assert still_claimed["requested_price"] == pytest.approx(152.5)
    assert still_claimed["qty"] == pytest.approx(0.8)


def test_bug2c_restore_cancelled_instrument_orders_preserves_ttl_sec() -> None:
    params_1 = order_lifecycle.extract_order_restore_params(
        {"side": "SELL", "price": "160.0", "origQty": "1.5", "ttl_sec": 7200.0}
    )
    params_2 = order_lifecycle.extract_order_restore_params(
        {"side": "BUY", "price": "150.0", "origQty": "2.0", "order_ttl_sec": 3600.0}
    )
    assert params_1["ttl_sec"] == pytest.approx(7200.0)
    assert params_2["ttl_sec"] == pytest.approx(3600.0)

    placed: list[dict] = []
    inst = SimpleNamespace(place=lambda **kw: (placed.append(dict(kw)), {"orderId": "restored-1"})[1])
    restored = order_lifecycle.restore_cancelled_instrument_orders(
        inst,
        [
            {"side": "SELL", "price": "160.0", "origQty": "1.5", "clientOrderId": "TA_orig_1", "ttl_sec": 7200.0},
            {"side": "BUY", "price": "150.0", "origQty": "2.0", "clientOrderId": "AI_orig_2", "order_ttl_sec": 1800.0},
        ],
        log_fn=lambda _msg: None,
        reason="test_rollback",
    )
    assert restored == 2
    assert placed[0]["ttl_sec"] == pytest.approx(7200.0)
    assert placed[1]["ttl_sec"] == pytest.approx(1800.0)


def test_bug4a_and_4b_hyperliquid_post_only_and_not_found_horizon() -> None:
    caps = HyperliquidProvider(live_enabled=False).reconciliation_capabilities()
    assert caps.not_found_reliable_for_seconds == pytest.approx(86400.0)

    # Passive AI limit on a post_only-capable venue (Hyperliquid) passes post_only=True explicitly
    hl_place = MagicMock(return_value={"orderId": "hl-ord-1"})
    hl_inst = SimpleNamespace(
        symbol="HYPEUSDC",
        provider_name="hyperliquid",
        _provider=SimpleNamespace(supports_post_only=lambda: True),
        place=hl_place,
    )
    intent_passive = {"order_ttl_sec": 7200.0}
    execute_enforce_intent_order(
        hl_inst,
        intent_passive,
        intent_id="intent_hl_passive",
        decision="BUY",
        target_qty=2.0,
        price=55.0,
        effective_usd=110.0,
        guard_allowed=True,
        guard_reason="",
        thesis="deep_support",
        trade_tag="hl",
        now_ts=1796560000.0,
        bypass_guards=set(),
        is_limit=True,
    )
    assert hl_place.call_args.kwargs["post_only"] is True

    # Crossing AI limit (intent["post_only"] = False) still passes post_only=False
    hl_place.reset_mock()
    intent_cross = {"post_only": False, "order_ttl_sec": 3600.0}
    execute_enforce_intent_order(
        hl_inst,
        intent_cross,
        intent_id="intent_hl_cross",
        decision="BUY",
        target_qty=2.0,
        price=60.05,
        effective_usd=120.1,
        guard_allowed=True,
        guard_reason="",
        thesis="momentum",
        trade_tag="hl",
        now_ts=1796560000.0,
        bypass_guards=set(),
        is_limit=True,
    )
    assert hl_place.call_args.kwargs["post_only"] is False


def test_bug4c_order_ledger_submit_ambiguous_and_venue_scoped_superseded_discard(tmp_path, monkeypatch) -> None:
    assert _AUDIT_EVENT_TO_LEDGER_EVENT["submit_ambiguous"] == OrderEventType.SUBMIT_UNKNOWN.value

    _isolated_queue(tmp_path, monkeypatch)
    rec_bn = oq.enqueue(
        "BTCUSDC",
        "BUY",
        0.01,
        {"client_order_id": "TA_bn_1"},
        requested_price=60000.0,
        now=1000.0,
        failure_reason="trend_deferred",
        provider_name="binance",
        submission_state="refused",
    )
    rec_kr = oq.enqueue(
        "BTCUSDC",
        "BUY",
        0.01,
        {"client_order_id": "TA_kr_1"},
        requested_price=60000.0,
        now=1001.0,
        failure_reason="trend_deferred",
        provider_name="kraken",
        submission_state="refused",
    )
    assert rec_bn is not None and rec_kr is not None

    discarded = oq.discard_superseded_symbol_records(
        "BTCUSDC",
        "BUY",
        include_bot_orders=True,
        provider_name="binance",
    )
    assert discarded == [rec_bn]
    assert [r["id"] for r in oq.load_all()] == [rec_kr]
    assert oq.discard_superseded_symbol_records("BTCUSDC", "BUY", provider_name=True) == []


def test_step_5b2_assetguardian_and_monitortrades_emit_canonical_intent_kwargs() -> None:
    import assetguardian as ag
    import monitortrades as mt

    # 1. AssetGuardian SELL tier and BUY drawdown emit canonical CALLER_OWNED FEE_AWARE kwargs via _prepare_and_place_ag_order
    ag_placed: list[dict] = []
    with (
        patch.object(ag.mkt, "place", side_effect=lambda *_a, **kw: ag_placed.append(dict(kw)) or {"orderId": "ag1"}),
        patch.object(ag, "allows_near_market_crossing", return_value=True),
    ):
        ag._prepare_and_place_ag_order(
            "binance", SimpleNamespace(), "TAOUSDC", "SELL", 155.2, 1.5,
            wait_for_trend=False, bypass_guards={"G_QLIMIT1"},
            client_order_id="AGS_test_5b2", motivation="assetguardian_growth_exit_tier_9", refuse_return=None,
        )
    ag_sell = ag_placed[-1]
    assert ag_sell["module"] == "assetguardian"
    assert ag_sell["caller_owns_retry"] is True
    assert ag_sell["smart"] is False
    assert ag_sell["force"] is False
    assert ag_sell["post_only"] is False
    assert ag_sell["wait_for_trend"] is False
    assert ag_sell["bypass_guards"] == {"G_QLIMIT1"}
    assert ag_sell["client_order_id"] == "AGS_test_5b2"
    assert ag_sell["motivation"] == "assetguardian_growth_exit_tier_9"
    assert "intent_id" not in ag_sell

    with (
        patch.object(ag.mkt, "place", side_effect=lambda *_a, **kw: ag_placed.append(dict(kw)) or {"orderId": "ag2"}),
        patch.object(ag, "allows_near_market_crossing", return_value=False),
    ):
        ag._prepare_and_place_ag_order(
            "kraken", SimpleNamespace(), "TAOUSD", "BUY", 150.0, 2.0,
            wait_for_trend=True, bypass_guards={"G_QLIMIT1"},
            client_order_id="AGB_test_5b2", motivation="assetguardian_drawdown_buy", refuse_return=False,
        )
    ag_buy_maker = ag_placed[-1]
    assert ag_buy_maker["post_only"] is True
    assert ag_buy_maker["wait_for_trend"] is True

    # 2. MonitorTrades STOP -> P0_PROTECTIVE MARKET; TP -> FEE_AWARE or MARKET; REENTRY -> FEE_AWARE LIMIT
    fake_inst = SimpleNamespace(symbol="TAOUSDC", provider_name="binance")
    mt_stop = mt._build_mt_place_kwargs(
        inst=fake_inst,
        symbol="TAOUSDC",
        side="SELL",
        price=145.0,
        qty=2.0,
        kind="STOP",
        is_forced=True,
        crossing_allowed=False,
        wait_for_trend=False,
        bypass_guards={"all"},
        intent_id="mt_sl_TAOUSDC_100",
        client_order_id="MT_SL_1",
        safeback_seconds=3600.0,
        hours=1.0,
    )
    assert mt_stop["module"] == "monitortrades"
    assert mt_stop["force"] is True
    assert mt_stop["post_only"] is False
    assert mt_stop["kind"] == "STOP"
    assert mt_stop["intent_id"] == "mt_sl_TAOUSDC_100"
    assert mt_stop["bypass_guards"] == {"all"}
    assert "caller_owns_retry" not in mt_stop

    mt_tp = mt._build_mt_place_kwargs(
        inst=fake_inst,
        symbol="TAOUSDC",
        side="SELL",
        price=160.0,
        qty=2.0,
        kind="TP",
        is_forced=False,
        crossing_allowed=True,
        wait_for_trend=False,
        bypass_guards={"profit_guard"},
        intent_id="mt_tp_TAOUSDC_100",
    )
    assert mt_tp["module"] == "monitortrades"
    assert mt_tp["force"] is False
    assert mt_tp["smart"] is False
    assert mt_tp["post_only"] is False
    assert mt_tp["kind"] == "TP"

    mt_reentry = mt._build_mt_place_kwargs(
        inst=fake_inst,
        symbol="TAOUSDC",
        side="BUY",
        price=150.0,
        qty=1.0,
        kind="REENTRY",
        is_forced=False,
        crossing_allowed=False,
        safeback_seconds=3600.0,
        hours=1.0,
    )
    assert mt_reentry["module"] == "monitortrades"
    assert mt_reentry["smart"] is False
    assert mt_reentry["post_only"] is True
    assert mt_reentry["kind"] == "REENTRY"
    assert "intent_id" not in mt_reentry


def test_step_5b3_rtrade_and_trailing_stop_emit_canonical_intent_kwargs() -> None:
    import rtrade
    from binance_api import trailing_stop as binance_ts

    # 1. rtrade pair quote (LIMIT, CALLER_OWNED, FEE_AWARE) + forced MARKET followup
    rt_pair_cross = rtrade._build_rtrade_place_kwargs(
        venue="binance",
        symbol="TAOUSDC",
        side="BUY",
        price=150.0,
        qty=1.2,
        is_forced=False,
        crossing_allowed=True,
        bypass_guards={"G_PROF", "GLLM1"},
        intent_id="rtrade:pair-1:limit:buy",
        client_order_id="RT_test_pair_1",
        motivation="rtrade_pair_quote",
        hours=2.0,
        cancelorders=False,
        allow_math_reference_sell=False,
        include_cache_permit=True,
        outcome_context={},
    )
    assert rt_pair_cross["module"] == "rtrade"
    assert rt_pair_cross["caller_owns_retry"] is True
    assert rt_pair_cross["force"] is False
    assert rt_pair_cross["smart"] is False
    assert rt_pair_cross["post_only"] is True
    assert rt_pair_cross["wait_for_trend"] is False
    assert rt_pair_cross["cancelorders"] is False
    assert rt_pair_cross["bypass_guards"] == {"G_PROF", "GLLM1"}
    assert rt_pair_cross["client_order_id"] == "RT_test_pair_1"
    assert rt_pair_cross["motivation"] == "rtrade_pair_quote"
    assert rt_pair_cross["hours"] == 2.0
    assert rt_pair_cross["allow_math_reference_sell"] is False
    assert "cache_permit" in rt_pair_cross
    assert "intent_id" not in rt_pair_cross

    rt_pair_passive = rtrade._build_rtrade_place_kwargs(
        venue="kraken",
        symbol="TAOUSD",
        side="SELL",
        price=160.0,
        qty=1.0,
        is_forced=False,
        crossing_allowed=False,
        bypass_guards={"GLLM1"},
        kind="rtrade_legacy_quote",
        hours=1.5,
        cancelorders=True,
    )
    assert rt_pair_passive["module"] == "rtrade"
    assert rt_pair_passive["post_only"] is True
    assert rt_pair_passive["smart"] is False
    assert rt_pair_passive["cancelorders"] is True
    assert rt_pair_passive["kind"] == "rtrade_legacy_quote"

    rt_followup_market = rtrade._build_rtrade_place_kwargs(
        venue="binance",
        symbol="TAOUSDC",
        side="SELL",
        price=152.0,
        qty=1.2,
        is_forced=True,
        crossing_allowed=True,
        bypass_guards={"G_PROF", "GLLM1"},
        kind="rtrade_followup",
        hours=1.0,
        cancelorders=True,
        extra={"allow_math_reference_sell": True},
    )
    assert rt_followup_market["module"] == "rtrade"
    assert rt_followup_market["force"] is True
    assert rt_followup_market["post_only"] is False
    assert rt_followup_market["caller_owns_retry"] is True
    assert rt_followup_market["kind"] == "rtrade_followup"
    assert rt_followup_market["allow_math_reference_sell"] is True

    # 2. Binance TrailingStop SELL (MARKET P0_PROTECTIVE) + REBUY (LIMIT FEE_AWARE, wait_for_trend=True)
    ts_placed: list[dict] = []
    ts_stub = object.__new__(binance_ts.TrailingStop)
    ts_stub.po = SimpleNamespace(place=lambda *_a, **kw: ts_placed.append(dict(kw)) or {"orderId": "ts1"})
    ts_stub._submit_and_clear_if_refused = lambda _intent, _persist, fn: fn()

    with patch.object(binance_ts, "allows_near_market_crossing", return_value=False):
        ts_stub._submit_lifecycle_order(
            {"intent_id": "trail_sell_1", "client_order_id": "TS_SELL_1"},
            lambda _p: None, "TAOUSDC", "SELL", 2.0, 145.0,
            kind="TRAIL_SELL", bypass_guards={"all"}, market=True,
        )
    ts_sell_mkt = ts_placed[-1]
    assert ts_sell_mkt["module"] == "trailing_stop"
    assert ts_sell_mkt["force"] is True
    assert ts_sell_mkt["post_only"] is False
    assert ts_sell_mkt["caller_owns_retry"] is True
    assert ts_sell_mkt["wait_for_trend"] is False
    assert ts_sell_mkt["kind"] == "TRAIL_SELL"
    assert ts_sell_mkt["bypass_guards"] == {"all"}
    assert ts_sell_mkt["client_order_id"] == "TS_SELL_1"
    assert isinstance(ts_sell_mkt["_outcome_context"], dict)
    assert "intent_id" not in ts_sell_mkt

    with patch.object(binance_ts, "allows_near_market_crossing", return_value=True):
        ts_stub._submit_lifecycle_order(
            {"intent_id": "trail_rebuy_1", "client_order_id": "TS_BUY_1"},
            lambda _p: None, "TAOUSDC", "BUY", 2.0, 142.0,
            kind="TRAIL_REBUY", bypass_guards={"math_reference"}, market=False,
        )
    ts_rebuy_cross = ts_placed[-1]
    assert ts_rebuy_cross["module"] == "trailing_stop"
    assert ts_rebuy_cross["force"] is False
    assert ts_rebuy_cross["smart"] is False
    assert ts_rebuy_cross["post_only"] is False
    assert ts_rebuy_cross["caller_owns_retry"] is True
    assert ts_rebuy_cross["wait_for_trend"] is True
    assert ts_rebuy_cross["kind"] == "TRAIL_REBUY"
    assert ts_rebuy_cross["bypass_guards"] == {"math_reference"}

    with patch.object(binance_ts, "allows_near_market_crossing", return_value=False):
        ts_stub._submit_lifecycle_order(
            {"intent_id": "trail_rebuy_2", "client_order_id": "TS_BUY_2"},
            lambda _p: None, "TAOUSDC", "BUY", 2.0, 142.0,
            kind="TRAIL_REBUY", bypass_guards={"math_reference"}, market=False,
        )
    ts_rebuy_passive = ts_placed[-1]
    assert ts_rebuy_passive["post_only"] is True
    assert ts_rebuy_passive["smart"] is False
    assert ts_rebuy_passive["wait_for_trend"] is True


def test_audit_wave_b_producer_safety_guards(monkeypatch) -> None:
    import assetguardian as ag
    import monitortrades as mt
    import rtrade
    from binance_api import trailing_stop as binance_ts
    from providers.strategy_executor import SubmissionRefused

    # 1. String bypass_guards normalized cleanly (never split into single characters)
    ag_str_placed: list[dict] = []
    with (
        patch.object(ag.mkt, "place", side_effect=lambda *_a, **kw: ag_str_placed.append(dict(kw)) or {"orderId": "ag3"}),
        patch.object(ag, "allows_near_market_crossing", return_value=True),
    ):
        ag._prepare_and_place_ag_order(
            "binance", SimpleNamespace(), "TAOUSDC", "SELL", 150.0, 1.0,
            wait_for_trend=False, bypass_guards="G_QLIMIT1",
            client_order_id="AGS_str_1", motivation="tier_9", refuse_return=None,
        )
    assert ag_str_placed[-1]["bypass_guards"] == {"G_QLIMIT1"}

    rt_kw = rtrade._build_rtrade_place_kwargs(
        venue="binance", symbol="TAOUSDC", side="BUY", price=150.0, qty=1.0,
        bypass_guards="GLLM1",
    )
    assert rt_kw["bypass_guards"] == {"GLLM1"}
    assert rt_kw["post_only"] is True  # rtrade is PASSIVE_ONLY on LIMIT quotes

    ts_str_placed: list[dict] = []
    ts_stub = object.__new__(binance_ts.TrailingStop)
    ts_stub.po = SimpleNamespace(place=lambda *_a, **kw: ts_str_placed.append(dict(kw)) or {"orderId": "ts2"})
    ts_stub._submit_and_clear_if_refused = lambda _intent, _persist, fn: fn()
    with patch.object(binance_ts, "allows_near_market_crossing", return_value=False):
        ts_stub._submit_lifecycle_order(
            {"intent_id": "ts_1", "client_order_id": "TS_1"},
            lambda _p: None, "TAOUSDC", "SELL", 1.0, 150.0,
            kind="TRAIL_SELL", bypass_guards="all", market=True,
        )
    assert ts_str_placed[-1]["bypass_guards"] == {"all"}
    assert ts_str_placed[-1]["smart"] is False

    # 2. Non-positive LIMIT prices fail cleanly without uncaught OrderIntent ValueError
    assert mt._execute_reentry_buy(
        SimpleNamespace(
            symbol="TAOUSDC", provider_name="binance",
            param=lambda *_a, **_kw: -1000.0,
            place=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not place")),
        ),
        "TAOUSDC", 150.0, 1.0, 0.01, 60.0, "TP", {},
    ) is False

    # 3. AssetGuardian pre-submit prepare error records explicit refusal (never empty -> unknown)
    monkeypatch.setattr(ag, "allows_near_market_crossing", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fee_err")))
    monkeypatch.setattr(ag, "_provider_name_for", lambda _s: "binance")
    monkeypatch.setattr(ag.mkt, "provider_by_name", lambda _p: SimpleNamespace(free_balance=lambda _a: 10.0))
    assert ag.sell_asset("TAOUSDC", 1.0, 150.0, "AGS_prep_err", 9.0) is None
    assert ag._LAST_SUBMIT_OUTCOME.get("state") == "refused"
    assert ag._LAST_SUBMIT_OUTCOME.get("reason") == "prepare_error"

    # 4. Binance trailing_stop invalid LIMIT price propagates SubmissionRefused cleanly inside submit_once
    ts_inst = binance_ts.TrailingStop.__new__(binance_ts.TrailingStop)
    ts_inst.po = SimpleNamespace(place=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not place")))
    captured_exc = []
    monkeypatch.setattr(
        ts_inst,
        "_submit_and_clear_if_refused",
        lambda _intent, _persist, fn: captured_exc.append(fn()),
    )
    with pytest.raises(SubmissionRefused) as exc_ts:
        ts_inst._submit_lifecycle_order(
            {"intent_id": "t1", "client_order_id": "TS_BAD"}, lambda _x: None,
            "TAOUSDC", "BUY", 1.0, 0.0, kind="TRAIL_REBUY", market=False,
        )
    assert exc_ts.value.reason == "invalid_price"


def test_step_5b4_intent_execution_and_venue_fee_maintenance_canonical_intents(monkeypatch) -> None:
    import botcore
    from order_executor import (
        CrossingMode,
        ExecutionState,
        RetryMode,
        build_ai_enforce_place_kwargs,
        build_fee_reserve_order_intent_and_kwargs,
        classify_submission_outcome,
    )
    from providers import intent_execution as ie
    from providers import venue_fee_maintenance as vfm

    # 1. AI enforce LIMIT (deep passive on HL -> post_only=True, module='ai_executor', no force/caller_owns_retry)
    hl_inst = SimpleNamespace(
        symbol="HYPEUSDC",
        provider_name="hyperliquid",
        _provider=SimpleNamespace(supports_post_only=lambda: True),
    )
    ai_lim = build_ai_enforce_place_kwargs(
        inst=hl_inst,
        intent={"order_ttl_sec": 7200.0},
        intent_id="intent_hl_5b4_1",
        client_order_id="AI_intent_hl_5b4_1",
        decision="BUY",
        target_qty=2.0,
        price=59.5,
        is_limit=True,
        bypass_guards={"G_PROF"},
        outcome_ctx={},
        max_slippage_ratio=ie.AI_MARKET_MAX_SLIPPAGE_RATIO,
    )
    from providers.intent_state import build_ai_enforce_place_kwargs_base

    ai_lim_fallback = build_ai_enforce_place_kwargs_base(
        inst=hl_inst,
        intent={"order_ttl_sec": 7200.0},
        intent_id="intent_hl_5b4_1",
        client_order_id="AI_intent_hl_5b4_1",
        decision="BUY",
        target_qty=2.0,
        price=59.5,
        is_limit=True,
        bypass_guards={"G_PROF"},
        outcome_ctx={},
    )
    assert ai_lim == ai_lim_fallback
    assert ai_lim["module"] == "ai_executor"
    assert ai_lim["smart"] is False
    assert ai_lim["post_only"] is True
    assert ai_lim["market"] is False
    assert ai_lim["ttl_sec"] == pytest.approx(7200.0)
    assert ai_lim["intent_id"] == "intent_hl_5b4_1"
    assert "force" not in ai_lim
    assert "caller_owns_retry" not in ai_lim

    # 2. AI enforce LIMIT crossing + MARKET (slippage + smart=False) + parity with Layer-3 fallback
    ai_cross = build_ai_enforce_place_kwargs(
        inst=hl_inst,
        intent={"post_only": False, "order_ttl_sec": 1800.0},
        intent_id="intent_hl_5b4_2",
        client_order_id="AI_intent_hl_5b4_2",
        decision="BUY",
        target_qty=2.0,
        price=61.5,
        is_limit=True,
        bypass_guards=set(),
        outcome_ctx={},
        max_slippage_ratio=ie.AI_MARKET_MAX_SLIPPAGE_RATIO,
    )
    assert ai_cross == build_ai_enforce_place_kwargs_base(
        inst=hl_inst,
        intent={"post_only": False, "order_ttl_sec": 1800.0},
        intent_id="intent_hl_5b4_2",
        client_order_id="AI_intent_hl_5b4_2",
        decision="BUY",
        target_qty=2.0,
        price=61.5,
        is_limit=True,
        bypass_guards=set(),
        outcome_ctx={},
    )
    assert ai_cross["post_only"] is False
    assert ai_cross["module"] == "ai_executor"

    ai_mkt = build_ai_enforce_place_kwargs(
        inst=hl_inst,
        intent={},
        intent_id="intent_hl_5b4_3",
        client_order_id="AI_intent_hl_5b4_3",
        decision="SELL",
        target_qty=2.0,
        price=61.5,
        is_limit=False,
        bypass_guards={"all"},
        outcome_ctx={},
        max_slippage_ratio=ie.AI_MARKET_MAX_SLIPPAGE_RATIO,
    )
    assert ai_mkt == build_ai_enforce_place_kwargs_base(
        inst=hl_inst,
        intent={},
        intent_id="intent_hl_5b4_3",
        client_order_id="AI_intent_hl_5b4_3",
        decision="SELL",
        target_qty=2.0,
        price=61.5,
        is_limit=False,
        bypass_guards={"all"},
        outcome_ctx={},
    )
    assert ai_mkt["module"] == "ai_executor"
    assert ai_mkt["market"] is True
    assert ai_mkt["smart"] is False
    assert ai_mkt["slippage"] == pytest.approx(ie.AI_MARKET_MAX_SLIPPAGE_RATIO)
    assert "force" not in ai_mkt
    assert "caller_owns_retry" not in ai_mkt

    with pytest.raises(ValueError):
        build_ai_enforce_place_kwargs(
            inst=hl_inst,
            intent={},
            intent_id="intent_bad_px",
            client_order_id="AI_bad_px",
            decision="BUY",
            target_qty=1.0,
            price=0.0,
            is_limit=True,
            bypass_guards=set(),
            outcome_ctx={},
        )

    # 3. execute_enforce_intent_order with canonical builder rejects zero-fill terminal venue payload
    seen_place_kwargs: list[dict] = []
    alerts: list[dict] = []
    reject_inst = SimpleNamespace(
        symbol="HYPEUSDC",
        provider_name="hyperliquid",
        _provider=SimpleNamespace(supports_post_only=lambda: True),
        place=lambda **kw: (seen_place_kwargs.append(dict(kw)), {"orderId": "hl_rej_1", "status": "MINTRADENTLREJECTED", "executedQty": "0"})[1],
    )
    rej_intent = {"intent_id": "intent_hl_rej", "symbol": "HYPEUSDC", "decision": "BUY", "status": "PENDING"}
    out_rej = ie.execute_enforce_intent_order(
        reject_inst,
        rej_intent,
        intent_id="intent_hl_rej",
        decision="BUY",
        target_qty=0.1,
        price=60.0,
        effective_usd=6.0,
        guard_allowed=True,
        guard_reason="",
        thesis="Small probe",
        trade_tag="[AI]",
        now_ts=1796570000.0,
        bypass_guards={"all"},
        is_limit=False,
        dispatch_notify_fn=lambda **kw: alerts.append(kw),
        place_kwargs_builder=build_ai_enforce_place_kwargs,
    )
    assert out_rej["status"] == "FAILED"
    assert "execution_payload" not in out_rej
    assert seen_place_kwargs and seen_place_kwargs[0]["module"] == "ai_executor"
    assert seen_place_kwargs[0]["smart"] is False
    assert alerts and "REFUSED" in str(alerts[0].get("title") or "")

    # 4. Compound terminal venue statuses classified accurately by classify_submission_outcome
    assert classify_submission_outcome({"orderId": "1", "status": "MINTRADENTLREJECTED"}) == (
        ExecutionState.REJECTED_PERMANENT,
        "mintradentlrejected",
    )
    assert classify_submission_outcome({"orderId": "2", "status": "EXPIRED_IN_MATCH"}) == (
        ExecutionState.EXPIRED,
        "expired_in_match",
    )

    # 5. Venue fee maintenance -> P2_PASSIVE PASSIVE_ONLY OrderIntent + rejects REJECTED order dict
    fee_intent, fee_kw = build_fee_reserve_order_intent_and_kwargs(
        intent_id="fee_bn_1",
        venue="binance",
        symbol="BNBUSDC",
        qty=0.05,
        price=600.0,
        client_order_id="FEE_BNB_1796570000",
        ttl_sec=1800.0,
    )
    assert fee_intent.owner == "venue_fee_maintenance"
    assert fee_intent.policy.crossing_mode == CrossingMode.PASSIVE_ONLY
    assert fee_intent.policy.retry_mode == RetryMode.NONE
    assert fee_intent.policy.allow_terminal_resubmit is False
    assert fee_kw["module"] == "venue_fee_maintenance"
    assert fee_kw["post_only"] is True
    assert fee_kw["smart"] is False
    assert fee_kw["kind"] == "fee_reserve"
    assert fee_kw["client_order_id"] == "FEE_BNB_1796570000"
    assert fee_kw["ttl_sec"] == pytest.approx(1800.0)

    monkeypatch.setattr(botcore, "is_trade_enabled", lambda: True)
    builder_calls = []

    def _spy_fee_builder(**kw):
        builder_calls.append(kw)
        return build_fee_reserve_order_intent_and_kwargs(**kw)

    fake_cli = SimpleNamespace(
        get_bnb_burn_spot_margin=lambda: {"spotBNBBurn": True},
        get_account=lambda: {"balances": [{"asset": "BNB", "free": "0.01", "locked": "0"}, {"asset": "USDC", "free": "500.0"}]},
        get_orderbook_ticker=lambda symbol: {"symbol": symbol, "bidPrice": "600.0"},
        get_open_orders=lambda symbol: [],
        get_symbol_info=lambda symbol: {
            "symbol": symbol,
            "baseAsset": "BNB",
            "quoteAsset": "USDC",
            "filters": [
                {"filterType": "LOT_SIZE", "minQty": "0.001", "stepSize": "0.001"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                {"filterType": "NOTIONAL", "minNotional": "5.0"},
            ],
        },
        get_trade_fee=lambda **kw: [],
    )
    fake_place_mod = SimpleNamespace(
        _submit_binance_order=lambda *_a, **_kw: {"orderId": "bn_rej_99", "status": "REJECTED"}
    )
    audit_events: list[tuple] = []
    maintainer = vfm.BinanceFeeMaintainer(
        client=fake_cli,
        bapi_mod=SimpleNamespace(_cancel_and_resolve=lambda *_a, **_kw: True),
        placeorder_mod=fake_place_mod,
        audit=SimpleNamespace(record=lambda *a, **kw: audit_events.append((a, kw))),
        intent_kwargs_builder=_spy_fee_builder,
    )
    cfg = {
        "binance_bnb_reserve_min_usdc": 100.0,
        "binance_bnb_reserve_target_usdc": 200.0,
        "binance_bnb_min_free_usdc": 250.0,
        "binance_bnb_order_stale_sec": 1800.0,
        "kraken_idle_usdc_alert_cooldown_sec": 3600.0,
    }
    res_fee = maintainer.maintain(1796570000.0, {}, cfg, dry_run=False)
    assert len(builder_calls) == 1
    assert res_fee["topup_action"] == "submit_failed"
    assert res_fee["retry_soon"] is True
    assert res_fee["has_pending_bnb_order"] is False
    assert "placed_order_id" not in res_fee
    assert all(ev[0][0] != "submit_accepted" for ev in audit_events)


def test_post_5b4_adversarial_audit_fixes_and_final_live_producers(monkeypatch, tmp_path) -> None:
    import assetguardian as ag
    from binance_api import trailing_stop as binance_ts
    from instrument import Instrument, _accepted_order_payload, _zero_fill_terminal_non_fill_status
    import monitororder as mo
    import order_guard as og
    import order_retry as oq
    import order_retry_worker as oqw
    from providers.strategy_executor import OrderReconciliationCapabilities, OrderStatus, SubmissionRefused
    from strategies import mt_position_accounting as mt_acc
    from trailing_core import StrategyExecutorTrailingAdapter

    # 1. order_guard.conf resolves ai_executor, trailing_stop, venue_fee_maintenance without KeyError
    for mod_name in ("ai_executor", "trailing_stop", "venue_fee_maintenance"):
        for side_s in ("BUY", "SELL"):
            assert og.get_profit_guard_mode_cfg("binance", side_s, module=mod_name) in {
                "strict", "dynamic", "hybrid", "last", "average", "off"
            }

    # 2. order_retry: awaiting_cancel status_error cleared on open release, mark_claimed_submission_absent
    # works on awaiting_cancel, enqueue does not overwrite status_error, and worker fails closed without caps.
    q_file = tmp_path / "order_retry_queue.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_file))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "order_retry_queue.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)

    rec_id = oq.enqueue(
        "HYPEUSDC",
        "SELL",
        1.0,
        {"client_order_id": "MO_MN_OR_9001_0", "post_only": True},
        requested_price=60.0,
        ref_price=60.0,
        failure_reason="monitor_order_replace",
        provider_name="hyperliquid",
        lifecycle="awaiting_cancel",
        replaces_order_id="9001",
        replaces_original_qty=1.0,
        submission_state="unknown",
        ttl_sec=3600.0,
    )
    assert rec_id
    now_t = 1_800_000_000.0
    claimed = oq.claim([rec_id], now=now_t)[0]
    assert claimed is not None
    assert oq.complete_claim(claimed, "status_error", now_t, failure_reason="transient_502") is True
    # Enqueue must NOT overwrite/extend awaiting_cancel while status_error is set
    before_rec = oq.load_all()[0]
    assert before_rec.get("status_error") == "transient_502"
    oq.enqueue(
        "HYPEUSDC",
        "SELL",
        2.5,
        {"client_order_id": "MO_MN_OR_9001_0", "post_only": False},
        requested_price=61.0,
        ref_price=61.0,
        failure_reason="monitor_order_replace",
        provider_name="hyperliquid",
        lifecycle="awaiting_cancel",
        replaces_order_id="9001",
        replaces_original_qty=2.5,
        ttl_sec=7200.0,
    )
    after_rec = oq.load_all()[0]
    assert after_rec["qty"] == pytest.approx(1.0)
    assert after_rec.get("status_error") == "transient_502"

    # Worker fails closed when reconciliation_capabilities returns None (no duplicate activation!)
    claimed2 = oq.claim([rec_id], now=now_t + 5.0)[0]
    stats_none = {"succeeded": 0, "reconciled": 0, "quarantined": 0}
    fake_mkt_no_caps = SimpleNamespace(
        reconciliation_capabilities=lambda *_a, **_kw: None,
        order_status=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not skip reconciliation")),
    )
    oqw._process_awaiting_cancel_claim(fake_mkt_no_caps, claimed2, "HYPEUSDC", "hyperliquid", now_t + 5.0, stats_none)
    assert oq.load_all()[0]["lifecycle"] == "awaiting_cancel"
    assert oq.load_all()[0]["status_error"] == "reconciliation_capabilities_unavailable"

    # Worker reconciles child NOT_FOUND -> mark_claimed_submission_absent persists refused on awaiting_cancel
    # AND open order_status clears status_error on release!
    claimed3 = oq.claim([rec_id], now=now_t + 10.0)[0]
    stats_open = {"succeeded": 0, "reconciled": 0, "quarantined": 0}
    monkeypatch.setattr(oqw, "_reconcile_client_order", lambda *_a, **_kw: (oqw._RECONCILE_NOT_FOUND, None))
    monkeypatch.setattr(oqw, "_is_not_found_absence_reliable", lambda *_a, **_kw: (True, None))
    fake_mkt_open = SimpleNamespace(
        reconciliation_capabilities=lambda *_a, **_kw: OrderReconciliationCapabilities(
            lookup_by_client_order_id=True, not_found_reliable_for_seconds=86400.0
        ),
        order_status=lambda *_a, **_kw: OrderStatus(
            "open", 0.0, 0.0, 0.0, venue_status="OPEN"
        ),
    )
    oqw._process_awaiting_cancel_claim(fake_mkt_open, claimed3, "HYPEUSDC", "hyperliquid", now_t + 10.0, stats_open)
    cleared_rec = oq.load_all()[0]
    assert cleared_rec["lifecycle"] == "awaiting_cancel"
    assert cleared_rec["submission_state"] == "refused"
    assert "status_error" not in cleared_rec

    # 3. Instrument.place rejects compound zero-fill terminal status (MINTRADENTLREJECTED) as definitive refusal
    # (no submit_accepted, no ACKED, no stranded outbox record), while partial-fill EXPIRED stays accepted.
    assert _zero_fill_terminal_non_fill_status({"orderId": "1", "status": "MINTRADENTLREJECTED", "executedQty": "0"}) == "MINTRADENTLREJECTED"
    assert _accepted_order_payload({"orderId": "1", "status": "MINTRADENTLREJECTED", "executedQty": "0"}) is False
    assert _zero_fill_terminal_non_fill_status({"orderId": "2", "status": "EXPIRED_IN_MATCH", "executedQty": "0"}) == "EXPIRED_IN_MATCH"
    assert _accepted_order_payload({"orderId": "3", "status": "EXPIRED", "executedQty": "0.25"}) is True

    import botcore
    import instrument as inst_mod
    from tests.conftest import DummySpotExecutionProvider

    inst_audit_events: list[str] = []
    monkeypatch.setattr(inst_mod, "_EXECUTION_AUDIT", SimpleNamespace(record=lambda ev, **_kw: inst_audit_events.append(ev)))
    monkeypatch.setattr(botcore, "is_trade_enabled", lambda: True)
    # Clear retry queue for clean end-to-end verification
    q_file.write_text("", encoding="utf-8")

    class _RejectingHLProvider(DummySpotExecutionProvider):
        def place_order(self, symbol, side, price, qty, **kwargs):
            return {"orderId": "hl_e2e_1", "status": "MINTRADENTLREJECTED", "executedQty": "0"}

    fake_hl_prov = _RejectingHLProvider(name="hyperliquid", symbol="HYPEUSDC")
    e2e_inst = Instrument(
        "HYPE", "HYPEUSDC", "hyperliquid", base="HYPE", quote="USDC",
        api=SimpleNamespace(provider_by_name=lambda _p: fake_hl_prov, provider_for=lambda _s: fake_hl_prov),
    )
    e2e_ctx: dict = {}
    e2e_res = e2e_inst.place(
        "BUY", 60.0, 0.2, market=True, smart=False, module="ai_executor",
        bypass_guards={"all"}, intent_id="intent_hl_e2e", client_order_id="AI_intent_hl_e2e",
        _outcome_context=e2e_ctx,
    )
    assert e2e_res is None
    assert e2e_ctx["state"] == "refused"
    assert e2e_ctx["reason"] == "venue_status:MINTRADENTLREJECTED"
    assert "submit_accepted" not in inst_audit_events
    assert "submit_refused" in inst_audit_events
    assert oq.load_all() == []

    # 4. monitororder._carry_over_replacement_tracking persists cid, cid_base, and 128-bit venue_cid
    init_px_map: dict = {"9001": 60.0}
    monkeypatch.setattr(mo, "_near_market_since", {"9001": 1_800_000_000.0})
    monkeypatch.setattr(
        mo,
        "_resolve_provider",
        lambda *_a, **_kw: SimpleNamespace(derive_client_order_id=lambda _c: "0xdeadbeef1234"),
    )
    mo._carry_over_replacement_tracking(
        order_id="9001",
        oid_str="9001",
        price_f=60.0,
        client_order_id="MO_TA_OR_9001_0",
        symbol="HYPEUSDC",
        provider_name="hyperliquid",
        initial_prices=init_px_map,
    )
    for key in ("MO_TA_OR_9001_0", "MO_TA_OR_9001", "0xdeadbeef1234"):
        assert init_px_map[key] == pytest.approx(60.0)
        assert mo._near_market_since[key] == pytest.approx(1_800_000_000.0)

    # 5. AssetGuardian SELL preemption defer timer records without wiping on timeout and expires cleanly
    ag._PREEMPT_TREND_DEFER_SINCE.clear()
    monkeypatch.setattr(ag, "TREND_DEFER_MAX_SECONDS", 60.0)
    monkeypatch.setattr(ag._og, "gt_s_enforce_sell_enabled", lambda: True)
    saved_campaigns: list[dict] = []
    monkeypatch.setattr(ag, "_save_symbol_campaign", lambda _sym, _kind, st: saved_campaigns.append(dict(st)))
    st_exist = {"trough_price": 100.0, "initial_qty": 1.0}
    st_exist = ag._record_preempt_trend_defer("TAOUSDC", "sell", "SELL", 9.0, st_exist)
    assert "trend_defer" in st_exist
    st_exist["trend_defer"]["started_at"] -= 120.0
    # Calling _record_preempt_trend_defer again MUST NOT erase or reset expired trend_defer
    st_exist2 = ag._record_preempt_trend_defer("TAOUSDC", "sell", "SELL", 9.0, st_exist)
    assert ag._is_trend_defer_expired("TAOUSDC", "SELL", 9.0, st_exist2) is True
    # Brand-new campaign (empty state) tracks defer in _PREEMPT_TREND_DEFER_SINCE
    ag._record_preempt_trend_defer("TAOUSDC", "sell", "SELL", 9.0, {})
    ag._PREEMPT_TREND_DEFER_SINCE[("TAOUSDC", "SELL", 9.0)] -= 120.0
    assert ag._is_trend_defer_expired("TAOUSDC", "SELL", 9.0, {}) is True
    ag._clear_campaign_trend_defer("TAOUSDC", "sell", {})
    assert ("TAOUSDC", "SELL", 9.0) not in ag._PREEMPT_TREND_DEFER_SINCE

    # 6. Binance trailing_stop invalid_side raises SubmissionRefused cleanly before crossing helper
    ts_inst = binance_ts.TrailingStop.__new__(binance_ts.TrailingStop)
    ts_inst.po = SimpleNamespace(place=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not place")))
    monkeypatch.setattr(ts_inst, "_submit_and_clear_if_refused", lambda _i, _p, fn: fn())
    with pytest.raises(SubmissionRefused) as exc_side:
        ts_inst._submit_lifecycle_order(
            {"intent_id": "t_bad", "client_order_id": "TS_BAD"}, lambda _x: None,
            "TAOUSDC", "HOLD", 1.0, 150.0, kind="TRAIL_REBUY", market=False,
        )
    assert exc_side.value.reason == "invalid_side"

    # 7. Shared StrategyExecutorTrailingAdapter uses fee-aware post_only via OrderIntent (Kraken LIMIT -> post_only=True)
    submitted_trail: list[dict] = []

    class _DummyKrakenTrailing(StrategyExecutorTrailingAdapter):
        _VENUE_SLUG = "kraken"
        _LOG_TAG = "KR-TRAIL"
        _NOTIFY_SOURCE_SUFFIX = "-trail"

        def __init__(self):
            self.core = SimpleNamespace(min_notional=10.0)

        def _executor_for(self, _pair):
            return SimpleNamespace(
                submit_order_with_intent=lambda iid, pair, side, qty, price, **kw: (
                    submitted_trail.append({"iid": iid, "pair": pair, "side": side, "qty": qty, "price": price, **kw}),
                    "kr_oid_1",
                )[1]
            )

        def _submit_and_clear_if_refused(self, intent, persist, fn):
            return fn()

    kr_trail = _DummyKrakenTrailing()
    kr_trail._submit_lifecycle_order(
        {"intent_id": "kr_t_1", "client_order_id": "KR_TS_1"},
        lambda _x: None,
        "TAOUSD",
        "BUY",
        1.0,
        150.0,
        kind="TRAIL_REBUY",
        bypass_guards={"all"},
        market=False,
    )
    kr_trail._submit_lifecycle_order(
        {"intent_id": "kr_t_2", "client_order_id": "KR_TS_2"},
        lambda _x: None,
        "TAOUSD",
        "SELL",
        1.0,
        150.0,
        kind="TRAIL_SELL",
        bypass_guards={"all"},
        market=True,
    )
    assert submitted_trail[0]["post_only"] is False  # Default 1.005x aggressive cushion crosses -> never post_only
    assert submitted_trail[1]["post_only"] is False  # MARKET exit is never post_only

    class _PassiveKrakenTrailing(_DummyKrakenTrailing):
        _REBUY_LIMIT_CUSHION_FACTOR = 1.0
        _SELL_LIMIT_SLIPPAGE_FACTOR = 1.0

    kr_passive = _PassiveKrakenTrailing()
    kr_passive._submit_lifecycle_order(
        {"intent_id": "kr_t_3", "client_order_id": "KR_TS_3"},
        lambda _x: None,
        "TAOUSD",
        "BUY",
        1.0,
        150.0,
        kind="TRAIL_REBUY",
        bypass_guards={"all"},
        market=False,
    )
    assert submitted_trail[2]["post_only"] is True   # Passive 1.0x Kraken LIMIT rebuy stays maker post_only=True

    # 8. mt_position_accounting._restore_resting_tp_orders emits canonical OrderIntent kwargs
    restored_calls: list[tuple] = []
    fake_tp_inst = SimpleNamespace(
        provider_name="binance",
        place=lambda side, px, qty, **kw: (restored_calls.append((side, px, qty, kw)), {"orderId": "tp_r1"})[1],
    )
    mt_acc._restore_resting_tp_orders(
        fake_tp_inst,
        "TAOUSDC",
        [{"orderId": "old_tp_1", "price": "165.0", "origQty": "2.0", "executedQty": "0.0"}],
        2.0,
        "refused",
    )
    assert len(restored_calls) == 1
    assert restored_calls[0][3]["module"] == "monitortrades"
    assert restored_calls[0][3]["post_only"] is True
    assert restored_calls[0][3]["smart"] is False
    assert restored_calls[0][3]["wait_for_trend"] is False
    assert restored_calls[0][3]["bypass_guards"] == {"GT_S", "G_PROF", "GO1"}
    assert restored_calls[0][3]["caller_owns_retry"] is True
    assert restored_calls[0][3]["kind"] == "TP"


def test_full_flow_adversarial_audit_regressions(monkeypatch, tmp_path) -> None:
    from instrument import Instrument, _accepted_order_payload, _zero_fill_terminal_non_fill_status
    import monitororder as mo
    from order_executor import (
        ExecutionState,
        OrderIntent,
        RefusalDisposition,
        build_ai_enforce_place_kwargs,
        build_intent_place_kwargs,
        build_producer_place_kwargs,
        classify_refusal_disposition,
        classify_submission_outcome,
        resolve_execution_policy,
    )
    import order_retry as oq
    from providers.execution_audit import AuditedStrategyExecutor, ExecutionAudit
    from providers.order_id_context import QUANTITY_POLICY_EXEMPT_BUY_BOTS
    from providers.order_ohlc_utils import extract_executed_qty, extract_orig_qty
    from providers.order_status_ssot import (
        CanonicalOrderState,
        classify_order_evidence_state,
        classify_order_lifecycle_state,
        format_prompt_intent_status,
        is_non_fill_order_status,
    )
    from tests.conftest import DummySpotExecutionProvider

    # 1. Compound terminal non-fill without executedQty must NEVER fall back to origQty as filled
    comp_payload = {"orderId": "12345", "status": "MINTRADENTLREJECTED", "origQty": "1.0"}
    assert is_non_fill_order_status("MINTRADENTLREJECTED") is True
    assert extract_executed_qty(comp_payload) == 0.0
    assert _zero_fill_terminal_non_fill_status(comp_payload) == "MINTRADENTLREJECTED"
    assert _accepted_order_payload(comp_payload) is False

    # 2. format_prompt_intent_status, classify_order_lifecycle_state, classify_order_evidence_state
    assert format_prompt_intent_status(
        "EXECUTED", "EXPIRED", in_open_book=False, filled_qty=0.5, section="last_cycle_execution_status"
    ) == "PARTIALLY_FILLED"
    assert format_prompt_intent_status(
        "EXECUTED", "EXPIRED_IN_MATCH", in_open_book=False, filled_qty=0.0, section="last_cycle_execution_status"
    ) == "EXPIRED_IN_MATCH"
    assert classify_order_lifecycle_state("MINTRADENTLREJECTED", filled_qty=0.0) == CanonicalOrderState.REJECTED
    assert classify_order_lifecycle_state("EXPIRED_IN_MATCH", filled_qty=0.0) == CanonicalOrderState.EXPIRED
    assert classify_order_lifecycle_state("ARCHIVED_CANCELED", filled_qty=0.0) == CanonicalOrderState.CANCELED
    assert classify_order_evidence_state("REPLACED", collapse_cancel_variants=True, default_unqualified_state="PARTIAL") == "CANCELED"

    # 3. order_executor.submission factory fail-closed validations & AI enforce parity
    with pytest.raises(ValueError):
        build_producer_place_kwargs(owner="rtrade", venue="binance", symbol="BTCUSDC", side="", qty=1.0, limit_price=100.0)
    with pytest.raises(ValueError):
        build_producer_place_kwargs(owner="rtrade", venue="binance", symbol="BTCUSDC", side="BUY", qty=0.0, limit_price=100.0)
    with pytest.raises(ValueError):
        build_producer_place_kwargs(owner="rtrade", venue="binance", symbol="BTCUSDC", side="BUY", qty=1.0, limit_price=100.0, ttl_sec=0.0)

    lim_intent = OrderIntent(
        intent_id="lim_1", owner="tradeall", venue="binance", symbol="BTCUSDC", side="BUY",
        order_type="LIMIT", policy=resolve_execution_policy("tradeall"), qty=1.0, limit_price=100.0,
    )
    with pytest.raises(ValueError):
        build_intent_place_kwargs(lim_intent, crossing_allowed=False, force=True)

    # bool-is-int guard, iterator non-exhaustion, bypass_guards=True, and intent_id/client_order_id preservation
    non_po_inst = SimpleNamespace(
        symbol="NVDA", provider_name="t212",
        _provider=SimpleNamespace(supports_post_only=lambda: False),
    )
    ai_zero_po = build_ai_enforce_place_kwargs(
        inst=non_po_inst, intent={"post_only": 0}, intent_id="", client_order_id=" AI_1 ",
        decision="BUY", target_qty=1.0, price=100.0, is_limit=True,
        bypass_guards=(g for g in ("G_PROF", "GLLM1")), outcome_ctx={},
    )
    assert "post_only" not in ai_zero_po
    assert ai_zero_po["intent_id"] == ""
    assert ai_zero_po["client_order_id"] == " AI_1 "
    assert ai_zero_po["bypass_guards"] == {"G_PROF", "GLLM1"}

    ai_true_bg = build_ai_enforce_place_kwargs(
        inst=non_po_inst, intent={}, intent_id="i1", client_order_id="AI_1",
        decision="BUY", target_qty=1.0, price=100.0, is_limit=False,
        bypass_guards=True, outcome_ctx={},
    )
    assert ai_true_bg["bypass_guards"] is True

    # 4. classify_refusal_disposition & classify_submission_outcome on venue_status:*
    assert classify_refusal_disposition("venue_status:MINTRADENTLREJECTED", submit_attempted=False) == RefusalDisposition.REJECTED_PERMANENT
    assert classify_refusal_disposition("venue_status:EXPIRED", submit_attempted=False) == RefusalDisposition.RETRY_TRANSIENT
    assert classify_submission_outcome(None, {"state": "refused", "reason": "venue_status:EXPIRED"}) == (
        ExecutionState.EXPIRED, "venue_status:EXPIRED"
    )
    assert classify_submission_outcome(None, {"state": "refused", "reason": "venue_status:MINTRADENTLREJECTED"}) == (
        ExecutionState.REJECTED_PERMANENT, "venue_status:MINTRADENTLREJECTED"
    )

    # 5. venue_fee_maintenance policy stays 1:1 aligned with QUANTITY_POLICY_EXEMPT_BUY_BOTS SSOT
    assert resolve_execution_policy("venue_fee_maintenance").quantity_policy_exempt_buy == (
        "venue_fee_maintenance" in QUANTITY_POLICY_EXEMPT_BUY_BOTS
    )

    # 6. AuditedStrategyExecutor omits post_only when executor.submit_order does not accept it (T212 parity)
    no_po_calls: list[dict] = []

    class _NoPostOnlyExecutor:
        name = "t212"
        def submit_order(self, symbol, side, qty, price=None, *, market=False, kind=None, client_order_id=None):
            no_po_calls.append({"symbol": symbol, "side": side, "market": market})
            return "t212_oid_1"

    audited = AuditedStrategyExecutor(_NoPostOnlyExecutor(), audit=ExecutionAudit(directory=str(tmp_path)))
    assert audited.submit_order_with_intent(
        "iid_t212", "NVDA", "SELL", 1.0, None, market=True, kind="hard_stop", client_order_id="RT_1", post_only=False
    ) == "t212_oid_1"
    assert len(no_po_calls) == 1

    # 7. monitororder: extract_orig_qty avoids double-subtracting executedQty on partial fills;
    # _evaluate_near_market_state clears cid_base too; _clear_initial_order_price clears both int & str keys.
    norm_partial = {"origQty": "10.0", "qty": "4.0", "executedQty": "6.0", "remainingQty": "4.0"}
    assert extract_orig_qty(norm_partial) == pytest.approx(10.0)

    monkeypatch.setattr(mo, "_near_market_since", {"MO_TA_OR_abc_0": 1000.0, "MO_TA_OR_abc": 1000.0})
    monkeypatch.setattr(mo, "_seen_outside_band_order_ids", mo.OrderedIdSet())
    monkeypatch.setattr(mo, "_derived_replacement_order_ids", mo.OrderedIdSet())
    assert mo._evaluate_near_market_state(
        oid_str="2002", cid="MO_TA_OR_abc_0", is_manual_owner=False, is_close_now=False,
        order_ts=1000.0, age_sec=500.0, now_ts=1500.0,
    ) == 0.0
    assert "MO_TA_OR_abc" not in mo._near_market_since
    assert "MO_TA_OR_abc_0" not in mo._near_market_since

    mixed_px = {12345: 50.0, "12345": 50.0}
    mo._clear_initial_order_price(mixed_px, 12345, "12345")
    assert 12345 not in mixed_px and "12345" not in mixed_px

    # 8. order_retry: resolve_accepted_order cleans safe awaiting_cancel; rotate_client_order_id bumps revision
    q_file = tmp_path / "retry_q.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_file))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "retry_q.lock"))
    rid = oq.enqueue(
        "TAOUSDC", "SELL", 1.0, {"client_order_id": "MO_TA_OR_77_0", "post_only": True},
        requested_price=150.0, ref_price=150.0, failure_reason="monitor_order_replace",
        provider_name="binance", lifecycle="awaiting_cancel", replaces_order_id="77",
        replaces_original_qty=1.0, submission_state="refused", ttl_sec=600.0,
    )
    cl = oq.claim([rid], now=1_800_000_000.0)[0]
    assert oq.activate_claimed_replacement(cl, 1.0, now=1_800_000_005.0, rotate_client_order_id=True) == "activated"
    assert cl["revision"] == 1 and cl["claim_revision"] == 1
    assert cl["place_kwargs"]["client_order_id"].endswith("_1")
    # Re-seed safe awaiting_cancel and verify resolve_accepted_order purges it cleanly
    q_file.write_text("", encoding="utf-8")
    oq.enqueue(
        "TAOUSDC", "SELL", 1.0, {"client_order_id": "MO_TA_OR_88_0"},
        requested_price=150.0, ref_price=150.0, failure_reason="monitor_order_replace",
        provider_name="binance", lifecycle="awaiting_cancel", replaces_order_id="88",
        replaces_original_qty=1.0, submission_state="refused", ttl_sec=600.0,
    )
    assert oq.resolve_accepted_order("TAOUSDC", "88") is True
    assert oq.load_all() == []

    # 9. Instrument.place records fq & avg_px on immediate FILLED OrderEventType.ACKED
    import botcore
    import instrument as inst_mod

    ledger_events: list[tuple] = []
    monkeypatch.setattr(botcore, "is_trade_enabled", lambda: True)
    monkeypatch.setattr(
        inst_mod,
        "get_default_ledger_writer",
        lambda: SimpleNamespace(record_event=lambda ev, **kw: ledger_events.append((ev, kw)) or True),
    )

    class _ImmediateFillProv(DummySpotExecutionProvider):
        def place_order(self, symbol, side, price, qty, **kwargs):
            return {"orderId": "bn_fill_1", "status": "FILLED", "origQty": "2.0", "executedQty": "2.0", "cummulativeQuoteQty": "300.0"}

    fill_prov = _ImmediateFillProv(name="binance", symbol="TAOUSDC")
    fill_inst = Instrument(
        "TAO", "TAOUSDC", "binance", base="TAO", quote="USDC",
        api=SimpleNamespace(provider_by_name=lambda _p: fill_prov, provider_for=lambda _s: fill_prov),
    )
    res_fill = fill_inst.place(
        "SELL", 150.0, 2.0, force=True, smart=False, caller_owns_retry=True,
        module="assetguardian", bypass_guards={"all"}, client_order_id="AGS_fill_1",
    )
    assert res_fill is not None
    acked_ev = [kw for ev, kw in ledger_events if str(ev) == "ACKED"]
    assert acked_ev and acked_ev[-1]["fq"] == pytest.approx(2.0) and acked_ev[-1]["avg_px"] == pytest.approx(150.0)


def test_pass1_audit_compound_status_case_insensitive_filter_and_default_post_only_venue_retry(tmp_path, monkeypatch):
    """Compound *REJECTED/*EXPIRED evidence classification, case-insensitive filter check, and defaulted post_only retry."""
    import botcore
    import order_retry as oq
    import order_retry_worker as orw
    from instrument import Instrument
    from order_executor.policy import is_terminal_filter_refusal
    from providers.order_status_ssot import classify_order_evidence_state
    from tests.conftest import DummySpotExecutionProvider

    # 1. Compound *REJECTED / *EXPIRED evidence states match lifecycle classifier when collapse_cancel_variants=False
    for rej in ("MINTRADENTLREJECTED", "BADALOPXREJECTED", "POST_ONLY_REJECTED"):
        assert classify_order_evidence_state(rej, collapse_cancel_variants=False) == "REJECTED"
        assert classify_order_evidence_state(rej, collapse_cancel_variants=True) == "CANCELED"
    for exp in ("ORACLEEXPIRED", "SELF_TRADE_EXPIRED", "EXPIRED_IN_MATCH"):
        assert classify_order_evidence_state(exp, collapse_cancel_variants=False) == "EXPIRED"
        assert classify_order_evidence_state(exp, collapse_cancel_variants=True) == "EXPIRED"

    # 2. Case-insensitive terminal filter refusal lookup
    assert is_terminal_filter_refusal("BELOW_MIN_NOTIONAL") is True
    assert is_terminal_filter_refusal("FILTER_LOT_SIZE") is True
    assert is_terminal_filter_refusal("Binance_Filter_Refused:LOT_SIZE") is True

    # 3. Defaulted post_only (via supports_post_only=True) preserves venue_status retry + forwards vid/vst to retry worker audit
    monkeypatch.setattr(botcore, "is_trade_enabled", lambda: True)
    q_file = tmp_path / "order_retry_queue.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_file))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "order_retry_queue.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)

    class _DefaultPostOnlyBadAloProv(DummySpotExecutionProvider):
        def __init__(self, **kw):
            super().__init__(**kw)
            self._seq = 98

        def supports_post_only(self) -> bool:
            return True

        def place_order(self, symbol, side, price, qty, **kwargs):
            self._seq += 1
            return {"orderId": f"hl-rej-{self._seq}", "status": "BADALOPXREJECTED", "origQty": str(qty), "executedQty": "0"}

    hl_prov = _DefaultPostOnlyBadAloProv(name="hyperliquid", symbol="HYPEUSDC")
    hl_inst = Instrument(
        "HYPE", "HYPEUSDC", "hyperliquid", base="HYPE", quote="USDC",
        api=SimpleNamespace(provider_by_name=lambda _p: hl_prov, provider_for=lambda _s: hl_prov),
    )

    # 3a. Direct producer path (no explicit post_only kwarg) must keep outbox record for retry with rotated CID
    res_direct = hl_inst.place(
        "BUY", 30.0, 1.0, smart=False, module="tradeall", bypass_guards={"all"}, wait_for_trend=False,
    )
    assert res_direct is None
    queued = oq.load_all()
    assert len(queued) == 1
    assert queued[0]["last_failure_reason"] == "venue_status:BADALOPXREJECTED"
    assert queued[0]["revision"] == 1

    # 3b. Worker path (caller_owns_retry=True) retries (does not drop as terminal_failed), does NOT suppress
    #     a real second venue rejection under repeat_pre_submit_refusal, and forwards order_id + venue_status
    audits: list[tuple[str, dict]] = []
    monkeypatch.setattr(orw, "_audit_event", lambda _rec, ev, **kw: audits.append((ev, kw)))
    now_ts = float(queued[0]["created_ts"]) + 60.0
    claim = oq.claim([queued[0]["id"]], now=now_ts)[0]
    stats = {"succeeded": 0, "reconciled": 0, "quarantined": 0, "skipped_price": 0, "attempted": 0, "terminal_failed": 0}
    fake_mkt = SimpleNamespace(
        get_current_price=lambda _s, **_kw: 30.0,
        place=lambda _s, side, px, qty, **kw: hl_inst.place(side, px, qty, **kw),
    )
    orw._process_retry_claim(fake_mkt, claim, "HYPEUSDC", "hyperliquid", now_ts, stats)
    assert stats["terminal_failed"] == 0
    assert len(oq.load_all()) == 1 and oq.load_all()[0]["revision"] == 2
    refused_audits = [kw for ev, kw in audits if ev == "submit_refused"]
    assert refused_audits
    assert refused_audits[-1].get("order_id") == "hl-rej-100"
    assert refused_audits[-1].get("venue_status") == "BADALOPXREJECTED"


def test_classify_submission_outcome_recognizes_replaced_and_compound_statuses():
    from order_executor.models import ExecutionState
    from order_executor.submission import classify_submission_outcome

    assert classify_submission_outcome({"orderId": "1", "status": "REPLACED"}, {}) == (
        ExecutionState.REPLACED, "replaced"
    )
    assert classify_submission_outcome({"orderId": "2", "status": "BADALOPXREJECTED"}, {}) == (
        ExecutionState.REJECTED_PERMANENT, "badalopxrejected"
    )
    assert classify_submission_outcome({"orderId": "3", "status": "EXPIRED_IN_MATCH"}, {}) == (
        ExecutionState.EXPIRED, "expired_in_match"
    )
    assert classify_submission_outcome(
        None, {"state": "refused", "reason": "venue_status:BADALOPXREJECTED"}
    ) == (ExecutionState.REJECTED_PERMANENT, "venue_status:BADALOPXREJECTED")

