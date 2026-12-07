"""Regression tests for Deep Adversarial Audit Cycle #2 (Sector 2A + Sector 2B)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from providers.strategy_executor import OrderStatus, ProviderError


def test_p0_a_monitortrades_stop_loss_bypasses_price_gate_and_does_not_paralyze(tmp_path, monkeypatch) -> None:
    import monitortrades as mt
    import order_retry as oq

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    oq.rewrite([])

    t0 = 1_800_000_000.0
    sl_rec = {
        "side": "SELL",
        "kind": "STOP",
        "requested_price": 94.0,
        "place_kwargs": {"smart": False, "force": True, "module": "monitortrades", "kind": "STOP"},
    }
    # Forced STOP must pass price_gate_ok even during a -47% crash!
    assert oq.price_gate_ok(sl_rec, 93.70) is True
    assert oq.price_gate_ok(sl_rec, 50.00) is True

    # A stale queued non-STOP TP record whose spot crashed must NOT paralyze a STOP exit
    oq.enqueue(
        "BTCUSDC",
        "SELL",
        0.5,
        {"client_order_id": "MT_TP_OLD", "smart": False, "post_only": True, "module": "monitortrades", "kind": "TP"},
        requested_price=110.0,
        kind="TP",
        provider_name="binance",
        submission_state="refused",
        now=t0,
    )
    fake_inst = SimpleNamespace(symbol="BTCUSDC", provider_name="binance", _provider=None, open_orders=lambda: [])
    mt._PENDING_STOP_EXIT["BTCUSDC"] = {
        "time": t0,
        "kind": "STOP",
        "client_order_id": "MT_SL_NEW",
        "intent_id": "mt_sl_BTCUSDC_1",
    }
    try:
        assert mt._is_pending_exit_active("BTCUSDC", fake_inst, 0.5, 0.001, t0 + 120.0, current_price=90.0) is False
    finally:
        mt._PENDING_STOP_EXIT.clear()


def test_p0_b_binance_2011_unknown_order_returns_zero_rem_and_does_not_resurrect() -> None:
    from binance_api import bapi
    from providers.binance_provider import BinanceProvider

    class _FakeBinance2011(Exception):
        pass

    bp = BinanceProvider()
    with patch.object(bapi, "client", SimpleNamespace(
        cancel_order=lambda **_kw: (_ for _ in ()).throw(_FakeBinance2011("APIError(code=-2011): Unknown order sent."))
    )), patch("providers.binance_provider._get_bapi", return_value=bapi):
        res = bp.cancel_order("BTCUSDC", "123456")
    assert res == {"remainingQty": 0.0}

    # Meanwhile a real transport timeout MUST raise ambiguous ProviderError (NOT remainingQty==0.0)
    with patch.object(bapi, "client", SimpleNamespace(
        cancel_order=lambda **_kw: (_ for _ in ()).throw(TimeoutError("Read timed out"))
    )), patch("providers.binance_provider._get_bapi", return_value=bapi):
        with pytest.raises(ProviderError, match="Read timed out"):
            bp.cancel_order("BTCUSDC", "123456")


def test_p0_c_monitororder_passes_clamped_qty_to_place_after_partial_fill_lag(tmp_path, monkeypatch) -> None:
    import monitororder as mo
    import order_retry as oq

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    oq.rewrite([])

    rid = oq.enqueue(
        "TAOUSDC",
        "SELL",
        4.0,
        {"client_order_id": "MO_TA_OR_555_0", "smart": False, "post_only": False, "kind": "monitor_order_replace"},
        requested_price=155.0,
        ref_price=155.0,
        provider_name="binance",
        kind="monitor_order_replace",
        lifecycle="awaiting_cancel",
        replaces_order_id="555",
        replaces_original_qty=10.0,
        now=1000.0,
    )
    claim = oq.claim([rid], now=1001.0)[0]
    placed = []

    def _fake_place(sym, side, px, qty, **kw):
        placed.append((sym, side, px, qty))
        return {"orderId": "888", "status": "NEW"}

    # Venue status lags at filled_qty=5.0 -> compute_replacement_qty=5.0 > enqueued 4.0.
    # activate_claimed_replacement clamps to 4.0 and mkt.place MUST receive 4.0 (NOT 5.0!).
    with (
        patch.object(mo.api, "cancel_order", return_value={"status": "CANCELED", "origQty": "10.0", "executedQty": "6.0"}),
        patch.object(mo.mkt, "order_status", return_value=OrderStatus("canceled", 5.0, 775.0, 0.0, venue_status="CANCELED")),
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
            quantity=4.0,
            original_quantity=10.0,
            provider_name="binance",
            replacement_claim=claim,
            client_order_id="MO_TA_OR_555_0",
            cache_permit=object(),
            preflight_qty=4.0,
            replace_bypass_guards=["G_PROF"],
            replace_wait_for_trend=False,
            replace_post_only=False,
            escalate_to_market=False,
            orders={"555": {}},
            initial_prices={"555": 156.0},
        )
    assert len(placed) == 1
    assert placed[0][3] == pytest.approx(4.0)


def test_p1_a_order_ledger_reads_singleton_fetchtime_per_symbol_and_handles_invalidation_and_partial(tmp_path) -> None:
    import threading
    from order_ledger_reconciler_worker import OrderLedgerReconciler
    from providers.order_ledger import OrderEventType, OrderLedgerWriter
    from state_io import read_jsonl_records, save_json_state

    # 1. Singleton path reads mgr.fetchtime_per_symbol (NOT non-existent mgr.fetchtime)
    t0 = 1_800_000_000.0
    fake_mgr = SimpleNamespace(
        lock=threading.Lock(),
        filename=None,
        cache={"BTCUSDC": [{"orderId": "1"}]},
        fetchtime_per_symbol={"BTCUSDC": round(t0 * 1000.0)},
    )
    prod_rec = OrderLedgerReconciler(use_singletons=True)
    with patch("order_ledger_reconciler_worker.get_order_filled_manager", return_value=fake_mgr):
        items, ft_s, has_cache = prod_rec._read_venue_filled_snapshot("binance")
    assert has_cache is True
    assert "BTCUSDC" in items
    assert ft_s["btcusdc"] == pytest.approx(t0)

    # 2. Invalidated symbol fetchtime (popped from fetchtime map while another symbol is fresh) STILL defers!
    cdir = tmp_path / "cachedb"
    cdir.mkdir()
    writer = OrderLedgerWriter(cachedb_dir=str(cdir))
    writer.record_event(
        OrderEventType.ACKED,
        venue="binance",
        symbol="BTCUSDC",
        owner="tradeall",
        side="BUY",
        qty=0.1,
        px=50000.0,
        iid="iid-btc-inv",
        vid="777001",
        ts=t0,
        src="gateway",
    )
    open_path = str(cdir / "cache_order_open_binance.json")
    filled_path = str(cdir / "cache_order_filled_binance.json")
    save_json_state(open_path, {"items": {}, "verified_ts": t0 + 30.0, "symbol_verified_ts": {"BTCUSDC": t0 + 30.0}})
    # BTCUSDC fetchtime was popped by _invalidate_fills_cache, while ETHUSDC is fresh at t0 + 30s
    save_json_state(filled_path, {"items": {"ETHUSDC": []}, "fetchtime": {"ETHUSDC": round((t0 + 30.0) * 1000.0)}})

    rec = OrderLedgerReconciler(cachedb_dir=str(cdir), use_singletons=False, reconcile_grace_sec=10.0)
    s1 = rec.reconcile_once(now_ts=t0 + 35.0)
    assert s1["active_count"] == 1
    assert s1["reconciled_closed"] == 0

    # 3. After grace elapses -> closed as absent_from_verified_open_book; late PARTIAL fill still upgrades!
    save_json_state(open_path, {"items": {}, "verified_ts": t0 + 250.0, "symbol_verified_ts": {"BTCUSDC": t0 + 250.0}})
    s2 = rec.reconcile_once(now_ts=t0 + 255.0)
    assert s2["active_count"] == 0
    assert s2["reconciled_closed"] == 1

    save_json_state(
        filled_path,
        {
            "items": {
                "BTCUSDC": [{
                    "orderId": "777001",
                    "symbol": "BTCUSDC",
                    "side": "BUY",
                    "quantity": 0.04,
                    "price": 50000.0,
                    "status": "CANCELED",
                    "time": round((t0 + 20.0) * 1000.0),
                }]
            },
            "fetchtime": {"BTCUSDC": round((t0 + 300.0) * 1000.0)},
        },
    )
    rec.reconcile_once(now_ts=t0 + 305.0)
    rows = read_jsonl_records(rec.list_closed_files()[0])
    assert any(r.get("vid") == "777001" and r.get("fq") == pytest.approx(0.04) for r in rows)


def test_p1_b_hl_and_t212_cancel_transport_timeout_raises_ambiguous() -> None:
    from providers.hyperliquid_provider import HyperliquidProvider
    from providers.t212_provider import T212Provider
    from t212 import t212_client
    from tests.conftest import load_venue_modules

    hl_client_mod = load_venue_modules("hyperliquid", "hl_client")
    HLClient = hl_client_mod.HLClient

    # 1. Hyperliquid transport timeout raises ProviderError (NOT remainingQty==0.0)
    hl_cli = HLClient.__new__(HLClient)
    hl_cli.exchange = SimpleNamespace(cancel=lambda _c, _o: (_ for _ in ()).throw(TimeoutError("HL read timed out")))
    hp = HyperliquidProvider(token="HYPE", live_enabled=True)
    hp._pair = lambda: "@107"
    hp._signer = lambda: hl_cli
    hp.order_status = lambda _s, _o: OrderStatus("canceled", 0.0, 0.0, 0.0, venue_status="CANCELED")
    with pytest.raises(ProviderError, match="TimeoutError"):
        hp.cancel_order("HYPEUSDC", "555")

    # Venue rejection ("already canceled") STILL returns {"remainingQty": 0.0} when order_status is terminal
    hl_cli.exchange = SimpleNamespace(
        cancel=lambda _c, _o: {"status": "ok", "response": {"data": {"statuses": [{"error": "Order was never placed, already canceled, or filled."}]}}}
    )
    assert hp.cancel_order("HYPEUSDC", "555") == {"remainingQty": 0.0}

    # 2. T212 HTTP 0 transport timeout raises ProviderError (NOT remainingQty==0.0)
    t_cli = t212_client.T212Client.__new__(t212_client.T212Client)
    t_cli.base = "https://example.invalid"
    t_cli._headers = lambda: {}
    t_cli._pace_order = lambda: None
    t_cli._invalidate_order_caches = lambda: None
    t_cli._pf_ttl = 5.0
    tp = T212Provider(client=t_cli, live_enabled=True)
    tp.order_status = lambda _s, _o: OrderStatus("canceled", 0.0, 0.0, 0.0, venue_status="CANCELLED")
    with patch.object(t212_client, "http_request", return_value=(0, b"")):
        with pytest.raises(ProviderError, match="HTTP 0"):
            tp.cancel_order("NVDA_US_EQ", "712")

    # T212 HTTP 404 (order already gone) STILL returns {"remainingQty": 0.0}
    with patch.object(t212_client, "http_request", return_value=(404, b"")):
        assert tp.cancel_order("NVDA_US_EQ", "712") == {"remainingQty": 0.0}


def test_p1_c_yahoo_equity_trailing_partial_bar_does_not_corrupt_5m_open_span() -> None:
    from providers.intent_telemetry import evaluate_trade_plan_path_status

    # Standard 5m Yahoo US equity open-timestamped bars + trailing 67s live partial bar
    base = 1_796_679_900.0  # exact 15m boundary (1796679900 % 900 == 0)
    bars = [
        [round((base + 0.0) * 1000.0), 431.0, 432.0, 430.5],
        [round((base + 300.0) * 1000.0), 430.5, 431.0, 430.1],
        [round((base + 600.0) * 1000.0), 428.25, 430.2, 428.0],   # closes at base+900 (15m boundary) < inv 430.0
        [round((base + 900.0) * 1000.0), 429.0, 429.5, 428.5],
        [round((base + 967.0) * 1000.0), 429.2, 429.6, 429.0],    # live 67s partial tail bar!
    ]
    st = evaluate_trade_plan_path_status(
        side="BUY",
        invalidation_px=430.0,
        target_px=450.0,
        spot_px=429.2,
        price_bars=bars,
        start_ts=base - 60.0,
        end_ts=base + 967.0,
        invalidation_close_min=15.0,
        symbol="AMD_US_EQ",
        venue="t212",
    )
    assert st == "INVALIDATED"


def test_p1_d_monitortrades_passive_tp_not_dropped_on_favorable_spot_move(tmp_path, monkeypatch) -> None:
    from order_executor import build_producer_place_kwargs
    import order_retry as oq
    import order_retry_worker as worker

    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(worker, "alert", SimpleNamespace(notify=lambda *a, **kw: None))
    oq.rewrite([])

    t0 = 1_800_000_000.0
    tp_kw = build_producer_place_kwargs(
        owner="monitortrades", venue="hyperliquid", symbol="HYPEUSDC", side="SELL",
        qty=1.0, limit_price=107.0, reference_price=107.0, crossing_allowed=False, kind="TP",
    )
    oq.enqueue(
        "HYPEUSDC", "SELL", 1.0, tp_kw, requested_price=107.0, ref_price=107.0,
        kind="TP", provider_name="hyperliquid", submission_state="refused", now=t0,
    )
    submitted = []

    class _FakeMkt:
        def get_current_price(self, _sym, **_kw):
            return 108.0  # Favorable move up from 107.0

        def provider_by_name(self, _v):
            return SimpleNamespace(supports_post_only=lambda: True)

        def place(self, sym, side, px, qty, **kw):
            submitted.append(px)
            return {"orderId": "tp_new_1", "status": "NEW"}

    stats = worker.process_once(_FakeMkt(), now=t0 + 400.0)
    assert stats["succeeded"] == 1
    assert stats["terminal_failed"] == 0
    # Steps above spot (108.0) instead of freezing at crossing 107.0!
    assert submitted[0] > 108.0


def test_p2_a_cancel_resting_tp_orders_merges_zero_remaining_qty() -> None:
    from strategies import mt_position_accounting as mt_acc

    placed = []
    fake_inst = SimpleNamespace(
        provider_name="hyperliquid",
        open_orders=lambda: [{"orderId": "888", "side": "SELL", "price": "30.0", "origQty": "5.0", "remainingQty": "5.0"}],
        cancel_order=lambda _oid: {"remainingQty": 0.0},
        place=lambda side, px, qty, **kw: placed.append((side, px, qty)) or {"orderId": "dup"},
    )
    with patch.object(mt_acc.order_retry, "resolve_accepted_order", return_value=True):
        cancelled = mt_acc._cancel_resting_tp_orders(fake_inst, "HYPEUSDC")
    assert len(cancelled) == 1
    assert cancelled[0]["remainingQty"] == 0.0
    mt_acc._restore_resting_tp_orders(fake_inst, "HYPEUSDC", cancelled, 0.0, "no_sellable_qty")
    assert placed == []
