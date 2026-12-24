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


def test_2b_1_t212_invalidated_shared_cache_never_served_on_429(tmp_path, monkeypatch) -> None:
    from t212 import t212_client

    shared = str(tmp_path / "shared_t212_2b1.json")
    t = [1_800_000_000.0]
    monkeypatch.setattr(t212_client.time, "time", lambda: t[0])
    monkeypatch.setattr(t212_client.time, "sleep", lambda _s: None)

    c1 = t212_client.T212Client(
        "k", "s", "live", min_gap_sec=0.0, order_min_gap_sec=0.0,
        portfolio_ttl_sec=6.0, shared_cache_path=shared, enable_shared_disk_cache=True,
    )
    with patch.object(t212_client, "http_get", return_value=(200, b'[]')):
        assert c1.list_active_orders() == []

    # Post-order invalidation -> HTTP 429 MUST return None (not pre-order []) across both processes
    c1._invalidate_order_caches()
    with patch.object(t212_client, "http_get", return_value=(429, b"rate limit")):
        assert c1.list_active_orders() is None

    c2 = t212_client.T212Client(
        "k", "s", "live", min_gap_sec=0.0, order_min_gap_sec=0.0,
        portfolio_ttl_sec=6.0, shared_cache_path=shared, enable_shared_disk_cache=True,
    )
    with patch.object(t212_client, "http_get", return_value=(429, b"rate limit")):
        assert c2.list_active_orders() is None


def test_2b_2_t212_ron_fx_fee_converted_to_usd_and_mixed_taxes_supported() -> None:
    from providers.broker_history import aggregate_broker_history_fills, normalize_broker_history_items
    from providers.t212_provider import T212Provider

    raw_order = {
        "id": 61560666665,
        "ticker": "SPCX_US_EQ",
        "status": "FILLED",
        "currency": "RON",
        "instrument": {"ticker": "SPCX_US_EQ", "currency": "USD"},
        "filledQuantity": -2.28,
        "createdAt": "2026-12-07T15:55:22.000Z",
    }
    raw_fill = {
        "id": 9001,
        "quantity": -2.28,
        "price": 131.4,
        "filledAt": "2026-12-07T15:55:22.904Z",
        "walletImpact": {
            "currency": "RON",
            "fxRate": 0.20326894,
            "netValue": 1471.66,
            "taxes": [
                {"name": "CURRENCY_CONVERSION_FEE", "quantity": -2.21, "currency": "RON"},
                {"name": "REG_FEE", "quantity": -0.05, "currency": "USD"},
            ],
        },
    }
    agg = aggregate_broker_history_fills([(raw_order, raw_fill)])
    expected_usd_fee = 2.21 * 0.20326894 + 0.05
    assert agg["fee"] == pytest.approx(expected_usd_fee, rel=1e-6)
    assert agg["_feeCurrencies"] == ["USD"]

    norm = normalize_broker_history_items([{"order": raw_order, "fill": raw_fill}])
    row = norm["SPCX_US_EQ"][0]
    assert row["fee"] == pytest.approx(expected_usd_fee, abs=1e-5)

    # A fill without fxRate converts its wallet-currency fee at the rate its own netValue implies.
    no_rate_fill = {**raw_fill, "walletImpact": {k: v for k, v in raw_fill["walletImpact"].items() if k != "fxRate"}}
    agg_nr = aggregate_broker_history_fills([(raw_order, no_rate_fill)])
    assert agg_nr["fee"] == pytest.approx(2.21 * (2.28 * 131.4 / 1471.66) + 0.05, rel=1e-6)
    assert agg_nr["fee"] == pytest.approx(expected_usd_fee, rel=0.01)
    assert agg_nr["_feeCurrencies"] == ["USD"]
    assert row["feeAsset"] == "USD"

    tp = T212Provider(client=SimpleNamespace(get_order_status=lambda _oid: agg), live_enabled=True)
    st = tp.order_status("SPCX_US_EQ", "61560666665")
    assert st.status == "closed"
    assert st.cost == pytest.approx(2.28 * 131.4, rel=1e-6)
    assert st.fee == pytest.approx(expected_usd_fee, rel=1e-6)


def test_2b_3_t212_bot_respects_t212_live_orders_kill_switch(monkeypatch) -> None:
    from providers.t212_provider import T212Provider

    monkeypatch.setenv("T212_LIVE_ORDERS", "false")
    assert T212Provider.strategy_dry_run(False, True) is True
    monkeypatch.setenv("T212_LIVE_ORDERS", "true")
    assert T212Provider.strategy_dry_run(False, True) is False


def test_2b_4_t212_get_historical_order_returns_none_on_lag() -> None:
    from providers.t212_provider import T212Provider
    from providers.strategy_executor import OrderNotFound
    from t212 import t212_client

    cli = t212_client.T212Client("k", "s", "demo", min_gap_sec=0.0, portfolio_ttl_sec=6.0, enable_shared_disk_cache=False)
    with patch.object(t212_client, "http_get", side_effect=[(404, b""), (200, b'{"items": []}')]):
        assert cli.get_order_status("99999999") is None

    tp = T212Provider(client=cli, live_enabled=True)
    with patch.object(t212_client, "http_get", side_effect=[(404, b""), (200, b'{"items": []}')]):
        with pytest.raises(ProviderError) as exc_info:
            tp.order_status("NVDA_US_EQ", "99999999")
        assert not isinstance(exc_info.value, OrderNotFound)


def test_2b_5_pre_network_refusals_raise_submission_refused() -> None:
    from binance_api import bapi_placeorder as bpo
    from providers.hyperliquid_provider import HyperliquidProvider
    from providers.kraken_provider import KrakenProvider
    from providers.strategy_executor import SubmissionRefused

    # 1. Kraken local ValueError in add_order -> SubmissionRefused (not None)
    kp = KrakenProvider(client=SimpleNamespace(
        add_order=lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("invalid Kraken order volume")),
        round_volume=lambda _s, q: q,
    ), live_enabled=True)
    kp.round_quantity = lambda _s, q: q
    kp.round_price = lambda _s, p: p
    with pytest.raises(SubmissionRefused, match="invalid Kraken order volume"):
        kp.place_order("HYPEUSD", "BUY", 25.0, 1.0)

    # 2. Hyperliquid pair unavailable / rounded qty<=0 -> SubmissionRefused (not None)
    hp = HyperliquidProvider(token="HYPE", live_enabled=True)
    hp._pair = lambda: None
    hp._resolve_spot_order_price_and_tif = lambda *_a, **_kw: (50.0, "Gtc")
    with pytest.raises(SubmissionRefused, match="spot pair unavailable"):
        hp.place_order("HYPEUSDC", "BUY", 50.0, 1.0)

    hp._pair = lambda: "@107"
    hp.round_quantity = lambda _s, _q: 0.0
    with pytest.raises(SubmissionRefused, match="non-positive rounded qty"):
        hp.place_order("HYPEUSDC", "BUY", 50.0, 0.0001)

    # 3. Binance missing symbol info (BinanceFilterError) -> SubmissionRefused
    with (
        patch.object(bpo.api, "get_free_balance", return_value=1000.0),
        patch.object(bpo.api, "get_current_price", return_value=50000.0),
        patch.object(bpo.client, "get_symbol_info", return_value=None),
    ):
        with pytest.raises(SubmissionRefused):
            bpo.place_order_mechanics("BUY", "BTCUSDC", 50000.0, 0.01)


def test_2b_6_trailing_core_rebuy_clamps_quote_balance_and_disarms_on_external_reentry() -> None:
    import trailing_core as tc

    # Part A: StrategyExecutorTrailingAdapter clamps rebuy qty to free quote balance minus fee buffer
    submitted: list[tuple] = []

    class _ClampAdapter(tc.StrategyExecutorTrailingAdapter):
        _VENUE_SLUG = "hyperliquid"
        _LOG_TAG = "HL-TRAIL"
        _NOTIFY_SOURCE_SUFFIX = "-trail"
        _REBUY_LIMIT_CUSHION_FACTOR = 1.005

        def __init__(self):
            self.core = SimpleNamespace(min_notional=10.0)

        def _executor_for(self, _pair=""):
            return SimpleNamespace(
                free_balance=lambda asset: 499.65 if asset == "USDC" else 0.0,
                round_quantity=lambda _p, q: int(q * 100) / 100.0,
                min_order_qty=lambda _p: 0.01,
                submit_order_with_intent=lambda iid, pair, side, qty, px, **kw: (
                    submitted.append((pair, side, qty, px)), "hl_rb_1"
                )[1],
            )

        def _submit_and_clear_if_refused(self, intent, persist, fn):
            oid = fn()
            return tc.TrackedOrderResult(outcome="active", intent={**intent, "order_id": oid}, status=None)

    adapter = _ClampAdapter()
    res = adapter._submit_lifecycle_order(
        {"intent_id": "rb_1", "client_order_id": "HL_RB_1", "requested_qty": 10.0},
        lambda _v: None,
        "HYPEUSDC",
        "BUY",
        10.0,
        49.99875,
        kind="TRAIL_REBUY",
        bypass_guards={"all"},
        market=False,
    )
    assert res.outcome == "active"
    assert len(submitted) == 1
    assert submitted[0][2] < 10.0
    assert submitted[0][2] * 49.99875 <= 499.65 * 0.997

    # Part B: External re-entry while st["is_flat"]=True & st["rebuy"] armed disarms rebuy (no 2x double-buy)
    rebuy_calls = []
    fake_adapter = SimpleNamespace(
        free_qty=lambda _a: 10.0,
        price=lambda _p: 50.5,
        trend=lambda _p: 0.0,
        execute_rebuy=lambda *a, **kw: rebuy_calls.append(a),
        log_hold=lambda *_a, **_kw: None,
        log_dry_rebuy=lambda *_a, **_kw: rebuy_calls.append("dry"),
    )
    core = tc.TrailingCore(
        fake_adapter, state_file="/tmp/unused_2b6.json", enabled=True, min_notional=10.0,
        rebuy_enabled=True, rebuy_bounce_pct=1.0, rebuy_skip_if_trend_down=False, log=lambda *_a: None,
    )
    state = {"HYPE": {"is_flat": True, "peak": 50.0, "rebuy": {"qty": 10.0, "low": 48.0, "sell_price": 50.0}}}
    core._process("HYPE", "HYPE", "HYPEUSDC", 10.0, state)
    assert state["HYPE"]["is_flat"] is False
    assert "rebuy" not in state["HYPE"]
    assert rebuy_calls == []

    # Part C: an own partial rebuy fill (4 of 10) restores the position but the saved remaining 6 still resumes
    fake_adapter.free_qty = lambda _a: 4.0
    state = {"HYPE": {"is_flat": False, "peak": 50.0, "rebuy": {"qty": 6.0, "low": 48.0, "sell_price": 50.0}}}
    core._process("HYPE", "HYPE", "HYPEUSDC", 10.0, state)
    assert [call[3] for call in rebuy_calls] == [6.0]


def test_2b_7_t212_balances_fail_closed_when_open_orders_fail() -> None:
    from providers.t212_provider import T212Provider

    fake_cli = SimpleNamespace(
        get_portfolio=lambda: [{"ticker": "SPCX_US_EQ", "quantity": 5.47, "averagePrice": 140.0}],
        list_active_orders=lambda: None,
        get_cash=lambda: {"free": 500.0, "blocked": 0.0},
    )
    tp = T212Provider(client=fake_cli, live_enabled=True)
    with patch.object(tp, "free_and_locked_balance", wraps=tp.free_and_locked_balance):
        assert tp.free_and_locked_balance("SPCX_US_EQ") is None
        assert tp.free_balance("SPCX_US_EQ") is None
    with patch.object(tp, "free_and_locked_balance", return_value=(100.0, 0.0)):
        assert tp.all_free_and_locked_balances(["SPCX_US_EQ"]) is None


def test_2b_8_t212_lifecycle_floors_sell_qty_and_preserves_adopted_sl_tr_exit_kind(tmp_path) -> None:
    from t212 import strategy as t212_strat

    placed_sells = []
    fake_cli = SimpleNamespace(
        list_active_orders=lambda: [],
        get_portfolio=lambda: [],
        place_market_order=lambda tkr, q: (placed_sells.append((tkr, q)), (200, {"id": "M1"}))[1],
        place_limit_order=lambda tkr, q, p, validity="DAY": (placed_sells.append((tkr, q)), (200, {"id": "L1"}))[1],
        get_order_status=lambda oid: {
            "id": oid, "ticker": "SPCX_US_EQ", "status": "FILLED",
            "filledQuantity": 5.47, "filledValue": 601.7,
        },
        get_cash=lambda: {"free": 100.0},
    )
    params = t212_strat.StratParams(
        currency="USD", entry_amount=500.0, entry_discount_pct=1.0, dca_amount=200.0,
        dca_drop_pct=5.0, check_minutes=1.0, takeprofit_pct=10.0, max_budget=2000.0,
        max_dca_buys=2, validity="DAY", enable_takeprofit=True, order_ttl_min=60.0,
        stop_loss_pct=10.0, yahoo_sym="SPCX", ladder_min_free=6.0, sl_rebuy_enabled=True,
    )
    st = t212_strat.Strategy(fake_cli, "SPCX_US_EQ", params, dry_run=False, state_dir=str(tmp_path))
    st._permitted_sell_qty = lambda qty, _price: qty  # The lot rule has its own tests (test_t212_mhdsl.py).
    # 8A: _sellable_qty floors (5.4785 - 6/140 = 5.4356 -> 5.43, leaving $6.79 >= $6.00)
    assert st._sellable_qty(5.4785, ref_price=140.0) == pytest.approx(5.43)
    # 8B: _place_sell floors 5.476 -> 5.47 (never rounds UP to 5.48 > 5.476 owned!)
    st.s["qty"] = 5.476
    st._place_sell(5.476, 140.0, kind="TP", market=False)
    assert placed_sells[-1][1] == pytest.approx(-5.47)

    # 8C: Adopted SL market sell preserves exit_kind="SL" -> last_exit_kind="STOP" & arms sl_rebuy
    st.s["qty"] = 5.47
    st.s["cost_usd"] = 5.47 * 140.0
    st.s["orders"] = [{"id": "SL-99", "side": "SELL", "qty": 5.47, "kind": "SL", "market": True}]
    st._reconcile_real(110.0)
    assert st.s["last_exit_kind"] == "STOP"
    assert st.s["sl_rebuy"] is not None


def test_2b_9_binance_replace_order_skips_free_only_cap_when_known_balance_omitted() -> None:
    from binance_api import bapi_placeorder as bpo

    submitted = []
    sym_info = {
        "baseAsset": "BTC",
        "quoteAsset": "USDC",
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            {"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": "0.00001", "maxQty": "9000"},
            {"filterType": "NOTIONAL", "minNotional": "5.0", "maxNotional": "9000000"},
        ],
    }
    with (
        patch.object(bpo.api, "get_free_balance", return_value=0.01),
        patch.object(bpo.api, "get_current_price", return_value=51000.0),
        patch.object(bpo.client, "get_symbol_info", return_value=sym_info),
        patch.object(bpo, "_submit_binance_order", side_effect=lambda side, sym, qty, **kw: (submitted.append((side, sym, qty, kw)), {"orderId": 999})[1]),
    ):
        res = bpo.place_order_mechanics("SELL", "BTCUSDC", 51000.0, 0.05, replaces_order_id="12345")
    assert res == {"orderId": 999}
    assert submitted[0][2] == pytest.approx(0.05)


def test_2b_10_kraken_tokenized_limits_binance_market_max_qty_and_hl_floor_qty() -> None:
    from decimal import Decimal
    from providers.quantity import BinanceOrderRules
    from providers.venue_fee_maintenance import KrakenFeeMaintainer
    from tests.conftest import load_venue_modules

    # 10A: KrakenFeeMaintainer calls tokenized_asset_pairs() for SPCXxUSD
    tok_calls = []
    fake_cli = SimpleNamespace(
        trade_volume=lambda _p: {"fees": {"SPCXxUSD": {"fee": "0.25"}}, "fees_maker": {"SPCXxUSD": {"fee": "0.10"}}, "volume": "1000"},
        asset_pairs=lambda: {},
        tokenized_asset_pairs=lambda: tok_calls.append(1) or {},
    )
    fake_kp = SimpleNamespace(_client=lambda: fake_cli, free_balance=lambda _a: 0.0)
    maint = KrakenFeeMaintainer(provider=fake_kp)
    with (
        patch("providers.venue_fee_maintenance.symbols_for", return_value=["SPCXxUSD"]),
        patch("providers.venue_fee_maintenance.KrakenProvider.extract_cached_fee_and_limits", return_value={"min_qty": 0.01, "min_notional": 10.0}),
    ):
        out = maint.maintain(1_800_000_000.0, {}, {"kraken_idle_usdc_alert_min": 1000.0, "kraken_idle_usdc_alert_cooldown_sec": 3600.0})
    assert len(tok_calls) == 1
    assert out["symbol_limits"]["SPCXxUSD"]["min_qty"] == pytest.approx(0.01)

    # 10B: BinanceOrderRules preserves MARKET_LOT_SIZE.maxQty when stepSize == "0.00000000"
    rules = BinanceOrderRules.from_symbol_info({
        "baseAsset": "BTC",
        "quoteAsset": "USDC",
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            {"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": "0.00001", "maxQty": "9000.00000000"},
            {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.00000000", "minQty": "0.00000000", "maxQty": "120.50000000"},
        ],
    })
    assert rules.market_max == Decimal("120.50000000")
    assert rules.market_step == Decimal("0.00001")

    # 10C: hl_client._validate_and_round_order_params floors sz instead of rounding UP
    hl_client_mod = load_venue_modules("hyperliquid", "hl_client")
    sz_r, _, err = hl_client_mod._validate_and_round_order_params(50.6677, 25.0, 2, is_perp=False)
    assert err is None
    assert sz_r == pytest.approx(50.66)
