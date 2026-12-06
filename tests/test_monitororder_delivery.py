"""Delivery ownership, notification, and TTL regressions for monitororder."""

import contextlib
import math
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pytest

import order_guard as og
import order_lifecycle as accepted_order_persistence
import monitororder
import order_retry_worker
from providers.kraken_provider import KrakenProvider
from providers.strategy_executor import OrderStatus
import order_retry as oq
from tests.conftest import make_transient_complete_claim

_CANCELED_STATUS = OrderStatus(
    status="canceled",
    filled_qty=0.0,
    cost=0.0,
    fee=0.0,
    venue_status="CANCELED",
)


@contextlib.contextmanager
def _replacement_env(
    open_orders,
    current_price: float,
    *,
    order_id=_CANCELED_STATUS,
    place_side_effect=None,
    complete_claim: bool = False,
    silence_notify: bool = False,
):
    placed = []
    if place_side_effect is None and order_id is not _CANCELED_STATUS:
        def _record_place(symbol, side, price, qty, **kw):
            placed.append((symbol, side, price, qty, kw))
            return {"orderId": order_id} if order_id is not None else None
        place_kwargs = {"side_effect": _record_place}
    elif place_side_effect is not None:
        place_kwargs = {"side_effect": place_side_effect}
    else:
        place_kwargs = {"return_value": None}

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(monitororder.api, "get_open_orders", return_value=open_orders))
        stack.enter_context(patch.object(monitororder.api, "get_current_price", return_value=current_price))
        stack.enter_context(patch.object(monitororder.mkt, "preflight_order", return_value=object()))
        stack.enter_context(patch.object(monitororder.api, "cancel_order", return_value=True))
        stack.enter_context(patch.object(monitororder.mkt, "order_status", return_value=_CANCELED_STATUS))
        place_mock = stack.enter_context(patch.object(monitororder.mkt, "place", **place_kwargs))
        if complete_claim:
            stack.enter_context(patch.object(monitororder.order_lifecycle, "complete_accepted_claim", return_value=True))
        if silence_notify:
            stack.enter_context(patch("notify_engine.ntfyapi.notify"))
        yield place_mock, placed


_ORIG_REPRICE_CLEARS_PROFIT = monitororder._reprice_clears_profit_reference


@pytest.fixture(autouse=True)
def isolated_retry_queue(tmp_path, monkeypatch):
    """Prevent replacement tests from ever writing the runtime outbox."""
    monkeypatch.setattr(
        monitororder.order_retry, "QUEUE_FILE",
        str(tmp_path / "order_retry_queue.jsonl"))
    monkeypatch.setattr(
        monitororder.order_retry, "LOCK_FILE",
        str(tmp_path / "order_retry_queue.lock"))
    monkeypatch.setattr(monitororder.order_retry, "RETRY_ENABLED", True)
    monkeypatch.setattr(
        monitororder.mkt, "order_filter_refusal",
        lambda *_args, **_kwargs: None)
    # Delivery/TTL/notification mechanics are tested here; the SELL reprice profit gate
    # (which reads the venue order history) is covered in test_monitororder_preflight.py.
    monkeypatch.setattr(
        monitororder, "_reprice_clears_profit_reference",
        lambda *_args, **_kwargs: True)
    monitororder.reset_monitororder_state_for_test()
    yield
    monitororder.reset_monitororder_state_for_test()


def test_failed_replacement_is_submitted_once_and_left_to_shared_outbox():
    failed_legacy = [{
        "symbol": "TAOUSDC", "order_type": "SELL",
        "price": 999.0, "quantity": 7.0,
    }]
    monitororder.initial_sell_prices.clear()
    open_orders = {"old-1": {"price": 100.0, "quantity": 2.0}}

    with _replacement_env(open_orders, 99.9) as (place, _), \
         patch.object(monitororder, "_native_replace_enabled_for", return_value=False), \
         patch.object(monitororder.time, "sleep") as sleep:
        monitororder.monitor_open_orders_by_type(
            "TAOUSDC", "SELL", failed_legacy,
        )

    place.assert_called_once()
    assert place.call_args.args[:2] == ("TAOUSDC", "SELL")
    assert place.call_args.kwargs["smart"] is False
    assert place.call_args.kwargs["post_only"] is False
    assert failed_legacy == [{
        "symbol": "TAOUSDC", "order_type": "SELL",
        "price": 999.0, "quantity": 7.0,
    }]
    sleep.assert_not_called()


def test_accepted_replacement_transfers_original_anchor_to_new_order_id():
    monitororder.initial_buy_prices.clear()
    open_orders = {"old-2": {"price": 100.0, "quantity": 1.5}}

    with _replacement_env(open_orders, 100.5, order_id="new-2"):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")

    assert "old-2" not in monitororder.initial_buy_prices
    assert monitororder.initial_buy_prices["new-2"] == 100.0


def test_transient_accepted_replacement_tracking_failure_is_retried():
    open_orders = {"old-transient": {"price": 100.0, "quantity": 1.5}}
    attempts, transient_complete = make_transient_complete_claim(monitororder.order_retry)

    with (
        _replacement_env(open_orders, 100.5, order_id="new-transient"),
        patch.object(
            monitororder.order_retry, "complete_claim",
            side_effect=transient_complete),
        patch.object(
            accepted_order_persistence.time, "sleep") as retry_sleep,
        patch.object(
            accepted_order_persistence.alert, "notify") as critical_alert,
    ):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")

    assert len(attempts) == 2
    retry_sleep.assert_called_once_with(
        accepted_order_persistence.
        ACCEPTED_TRACKING_PERSIST_RETRY_DELAY_SEC)
    critical_alert.assert_not_called()
    tracked = monitororder.order_retry.load_all()
    assert len(tracked) == 1
    assert tracked[0]["lifecycle"] == "accepted"
    assert tracked[0]["order_id"] == "new-transient"


def test_crash_after_accepted_replacement_is_reconciled_without_resubmit():
    open_orders = {"old-crash": {"price": 100.0, "quantity": 1.5}}

    with (
        _replacement_env(open_orders, 100.5, order_id="new-crash") as (_, submitted),
        patch.object(
            monitororder.order_retry, "complete_claim",
            side_effect=SystemExit("simulated crash before acceptance persistence")),
    ):
        with pytest.raises(SystemExit, match="simulated crash"):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")

    pending = monitororder.order_retry.load_all()[0]
    assert len(submitted) == 1
    assert pending["submission_state"] == "producer_claimed"
    client_order_id = pending["place_kwargs"]["client_order_id"]

    recovery = SimpleNamespace(
        place_calls=[],
        lookup_calls=[],
        reconciliation_capabilities=lambda symbol, provider_name=None: SimpleNamespace(lookup_by_client_order_id=True),
    )

    def _order_by_client_id(symbol, wanted, provider_name=None):
        recovery.lookup_calls.append((symbol, wanted, provider_name))
        assert wanted == client_order_id
        return {"orderId": "new-crash", "status": "NEW"}

    recovery.order_by_client_id = _order_by_client_id
    recovery.place = lambda *args, **kwargs: (
        recovery.place_calls.append((args, kwargs))
        or (_ for _ in ()).throw(AssertionError("recovery must not submit the accepted replacement again"))
    )
    with patch.object(
            monitororder.order_retry, "producer_claim_owner_state",
            return_value="dead"):
        stats = order_retry_worker.process_once(
            recovery,
            now=max(
                float(pending["claim_until"]) + 1.0,
                float(pending["created_ts"])
                + monitororder.order_retry.RETRY_INTERVAL_SEC + 1.0,
            ))

    assert stats["reconciled"] == 1
    assert recovery.place_calls == []
    assert recovery.lookup_calls == [
        ("TAOUSDC", client_order_id, "Binance")]
    tracked = monitororder.order_retry.load_all()[0]
    assert tracked["lifecycle"] == "accepted"
    assert tracked["order_id"] == "new-crash"


def test_rtrade_order_placement_does_not_emit_launched_notification():
    with patch("notify_engine.ntfyapi.notify") as alert_mock:
        monitororder._notify_order_launched("TAOUSDC", "BUY", "rt-1", 255.5, 1.9, owner="rtrade")
    alert_mock.assert_not_called()


def test_tradeall_order_placement_emits_launched_notification():
    with patch("notify_engine.ntfyapi.notify") as alert_mock:
        monitororder._notify_order_launched("TAOUSDC", "BUY", "ta-1", 255.5, 1.9, owner="tradeall")
    alert_mock.assert_called_once()
    assert alert_mock.call_args.kwargs["source"] == "monitororder"
    assert "tradeall" in alert_mock.call_args.kwargs["title"]


class TestMonitororderNotifications(unittest.TestCase):
    def test_warmup_does_not_notify_historical_open_orders(self):
        open_orders = {
            1001: {"price": 80000.0, "quantity": 0.1, "remainingQty": 0.1},
            1002: {"price": 81000.0, "quantity": 0.2, "remainingQty": 0.2},
        }
        with patch.object(monitororder.api, "get_open_orders", return_value=open_orders), \
             patch("notify_engine.ntfyapi.notify") as mock_notify:
            monitororder.warmup_open_orders()
            mock_notify.assert_not_called()
            self.assertIn("1001", monitororder._notified_placed_order_ids)
            self.assertIn("1002", monitororder._notified_placed_order_ids)

    def test_newly_launched_order_triggers_notification_and_deduplicates(self):
        with patch.object(monitororder.api, "get_open_orders", return_value={}):
            monitororder.warmup_open_orders()

        open_orders = {
            2001: {"price": 283.92, "quantity": 0.5, "remainingQty": 0.5}
        }
        with patch.object(monitororder.api, "get_open_orders", return_value=open_orders), \
             patch.object(monitororder.api, "get_current_price", return_value=250.0), \
             patch("notify_engine.ntfyapi.notify") as mock_notify:
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
            mock_notify.assert_called_once_with(
                title="PLACED BUY TAO@283.92 ~142 $~ [binance]",
                body="~141.96 USDC (qty: 0.5, order: 2001)",
                source="monitororder",
                symbol="TAOUSDC",
                price=283.92,
            )

            mock_notify.reset_mock()
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
            mock_notify.assert_not_called()

        with patch("notify_engine.ntfyapi.notify") as mock_exp_notify:
            monitororder._notify_order_expired(
                "ARBUSDC", "BUY", 721818232, 0.131, 1500.0, owner="tradeall", age_str="15.1m", ttl_str="15.0m"
            )
            mock_exp_notify.assert_called_once_with(
                title="EXPIRED BUY ARB@0.131 ~197 $~ [binance:tradeall]",
                body="~196.50 USDC · TTL 15.0m (active 15.1m, canceled) (qty: 1500, order: 721818232)",
                source="monitororder",
                symbol="ARBUSDC",
                price=0.131,
            )

    def test_derived_replacement_order_does_not_trigger_notification(self):
        with patch.object(monitororder.api, "get_open_orders", return_value={}):
            monitororder.warmup_open_orders()

        initial_order = {
            3001: {"price": 100.0, "quantity": 1.0, "remainingQty": 1.0}
        }

        with _replacement_env(initial_order, 99.9, order_id=9999, complete_claim=True), \
             patch("notify_engine.ntfyapi.notify") as mock_notify:
            monitororder.monitor_open_orders_by_type("BTCUSDC", "SELL")
            self.assertEqual(mock_notify.call_count, 1)
            self.assertIn("3001", mock_notify.call_args[1]["body"])
            self.assertIn("9999", monitororder._derived_replacement_order_ids)

            mock_notify.reset_mock()
            open_after_replace = {
                9999: {"price": 101.2, "quantity": 1.0, "remainingQty": 1.0}
            }
            with patch.object(monitororder.api, "get_open_orders", return_value=open_after_replace), \
                 patch.object(monitororder.api, "get_current_price", return_value=90.0):
                monitororder.monitor_open_orders_by_type("BTCUSDC", "SELL")
                mock_notify.assert_not_called()

    def test_cross_process_mo_replacement_cid_does_not_trigger_notification(self):
        with patch.object(monitororder.api, "get_open_orders", return_value={}):
            monitororder.warmup_open_orders()

        worker_replacement_order = {
            722771030: {
                "price": 218.10,
                "quantity": 3.4837,
                "remainingQty": 3.4837,
                "clientOrderId": "MO_TA_OR_792991389d4643e492179ab8_0",
            }
        }
        with patch.object(monitororder.api, "get_open_orders", return_value=worker_replacement_order), \
             patch.object(monitororder.api, "get_current_price", return_value=210.0), \
             patch("notify_engine.ntfyapi.notify") as mock_notify:
            monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
            mock_notify.assert_not_called()
            self.assertIn("722771030", monitororder._derived_replacement_order_ids)

    def test_above_dollar_sell_and_buy_repricing_moves_toward_market_without_dollar_offset(self):
        with patch.object(monitororder.api, "get_open_orders", return_value={}):
            monitororder.warmup_open_orders()

        sell_orders = {
            722760714: {
                "price": 218.30,
                "quantity": 3.4837,
                "remainingQty": 3.4837,
                "clientOrderId": "TA_OR_22325fc5bb814a21b54cdca8b6_0",
            }
        }
        with _replacement_env(
            sell_orders, 217.90, order_id=722760715, complete_claim=True, silence_notify=True
        ) as (_, placed):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")

        self.assertEqual(len(placed), 1)
        self.assertAlmostEqual(placed[0][2], 217.90 * (1.0 - monitororder.REPRICE_OFFSET), places=6)
        self.assertFalse(placed[0][4]["post_only"])
        self.assertFalse(placed[0][4]["wait_for_trend"])
        self.assertIn("GT_S", placed[0][4]["bypass_guards"])

    def test_repricing_never_pushes_order_away_from_market(self):
        # Monotonic chase-only invariant: a SELL near/at market is NEVER pushed UP and a BUY
        # is NEVER pushed DOWN, even on a passive-maker venue (Kraken crypto, +10 bps taker premium).
        sell_orders = {
            9001: {
                "price": 217.95,
                "quantity": 2.0,
                "remainingQty": 2.0,
                "clientOrderId": "TA_OR_no_push_sell_0",
            }
        }
        with (
            patch.object(monitororder.mkt, "provider_name_for", return_value="Kraken"),
            patch.object(KrakenProvider, "pair_precision", return_value=None),
            patch.object(monitororder.api, "get_open_orders", return_value=sell_orders),
            patch.object(monitororder.api, "get_current_price", return_value=217.90),
            patch.object(monitororder.api, "cancel_order") as mock_cancel,
            patch.object(monitororder.mkt, "place") as mock_place,
            patch("notify_engine.ntfyapi.notify"),
        ):
            monitororder.monitor_open_orders_by_type("TAOUSD", "SELL")
            mock_cancel.assert_not_called()
            mock_place.assert_not_called()

        buy_orders = {
            9003: {
                "price": 199.95,
                "quantity": 2.0,
                "remainingQty": 2.0,
                "clientOrderId": "TA_OR_no_push_buy_0",
            }
        }
        with (
            patch.object(monitororder.mkt, "provider_name_for", return_value="Kraken"),
            patch.object(KrakenProvider, "pair_precision", return_value=None),
            patch.object(monitororder.api, "get_open_orders", return_value=buy_orders),
            patch.object(monitororder.api, "get_current_price", return_value=200.00),
            patch.object(monitororder.api, "cancel_order") as mock_cancel,
            patch.object(monitororder.mkt, "place") as mock_place,
            patch("notify_engine.ntfyapi.notify"),
        ):
            monitororder.monitor_open_orders_by_type("TAOUSD", "BUY")
            mock_cancel.assert_not_called()
            mock_place.assert_not_called()

    def test_crossing_reprice_clamps_to_spot_when_cross_offset_fails_profit_reference(self):
        # On a crossing venue (Binance), if crossing by -REPRICE_OFFSET misses G_PROF while
        # current_price still clears G_PROF and improves fill, tighten to current_price (post_only=False).
        sell_orders = {
            9005: {
                "price": 100.60,
                "quantity": 1.0,
                "remainingQty": 1.0,
                "clientOrderId": "TA_OR_clamp_spot_0",
            }
        }
        with _replacement_env(
            sell_orders, 100.00, order_id=9006, complete_claim=True, silence_notify=True
        ) as (_, placed), patch.object(
            monitororder,
            "_reprice_clears_profit_reference",
            side_effect=lambda _s, _side, px, _p, _o: px >= 100.00,
        ):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")

        self.assertEqual(len(placed), 1)
        self.assertAlmostEqual(placed[0][2], 100.00, places=6)
        self.assertFalse(placed[0][4]["post_only"])

    def test_dynamic_reprice_bounds_scale_with_venue_tick_size(self):
        # Derived anchor relationships from MIN_PROC
        self.assertAlmostEqual(
            monitororder.MAX_PROC,
            round(monitororder.MIN_PROC * monitororder.order_lifecycle.MONITOR_MAX_PROC_MULT, 4),
            places=6,
        )
        self.assertAlmostEqual(
            monitororder.INITIAL_MAX_PROC,
            round(monitororder.MIN_PROC * monitororder.order_lifecycle.MONITOR_INITIAL_MAX_PROC_MULT, 4),
            places=6,
        )

        # Fine-tick asset (BTC: px=73780, tick=0.01 -> tick_pct ~ 0.000014%)
        b_tick_pct = 0.01 / 73780.0 * 100.0
        b_min, b_mid, b_max, b_init = monitororder.order_lifecycle.resolve_dynamic_reprice_bounds(
            "BTCUSDC",
            73780.0,
            tick_size=0.01,
            min_proc=monitororder.MIN_PROC,
            tick_cushion=monitororder.TICK_CUSHION,
            max_proc=monitororder.MAX_PROC,
            initial_max_proc=monitororder.INITIAL_MAX_PROC,
        )
        self.assertAlmostEqual(b_min, monitororder.MIN_PROC + monitororder.TICK_CUSHION * b_tick_pct, places=6)
        self.assertAlmostEqual(
            b_max,
            monitororder.MAX_PROC + monitororder.TICK_CUSHION * math.sqrt(monitororder.MAX_PROC / monitororder.MIN_PROC) * b_tick_pct,
            places=6,
        )
        self.assertAlmostEqual(
            b_init,
            monitororder.INITIAL_MAX_PROC + monitororder.TICK_CUSHION * math.sqrt(monitororder.INITIAL_MAX_PROC / monitororder.MIN_PROC) * b_tick_pct,
            places=6,
        )
        self.assertAlmostEqual(b_mid, (b_min + b_max) / 2.0, places=6)

        # Coarse-tick asset (TAO: px=200.0, tick=0.10 -> tick_pct = 0.05%)
        t_tick_pct = 0.05
        t_min, t_mid, t_max, t_init = monitororder.order_lifecycle.resolve_dynamic_reprice_bounds(
            "TAOUSDC",
            200.0,
            tick_size=0.10,
            min_proc=monitororder.MIN_PROC,
            tick_cushion=monitororder.TICK_CUSHION,
            max_proc=monitororder.MAX_PROC,
            initial_max_proc=monitororder.INITIAL_MAX_PROC,
        )
        self.assertAlmostEqual(t_min, monitororder.MIN_PROC + monitororder.TICK_CUSHION * t_tick_pct, places=6)
        self.assertAlmostEqual(
            t_max,
            monitororder.MAX_PROC + monitororder.TICK_CUSHION * math.sqrt(monitororder.MAX_PROC / monitororder.MIN_PROC) * t_tick_pct,
            places=6,
        )
        self.assertAlmostEqual(
            t_init,
            monitororder.INITIAL_MAX_PROC + monitororder.TICK_CUSHION * math.sqrt(monitororder.INITIAL_MAX_PROC / monitororder.MIN_PROC) * t_tick_pct,
            places=6,
        )
        self.assertAlmostEqual(t_mid, (t_min + t_max) / 2.0, places=6)

        # Verify monitor_open_orders_by_type uses mkt.price_tick_size dynamically (crossing on Binance)
        sell_orders = {
            9010: {
                "price": 200.80,
                "quantity": 1.0,
                "remainingQty": 1.0,
                "clientOrderId": "TA_OR_tick_0",
            }
        }
        with _replacement_env(
            sell_orders, 200.00, order_id=9011, complete_claim=True, silence_notify=True
        ) as (_, placed), patch.object(monitororder.mkt, "price_tick_size", return_value=0.10):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")

        self.assertEqual(len(placed), 1)
        self.assertAlmostEqual(placed[0][2], 200.00 * (1.0 - t_min / 100.0), places=6)
        self.assertFalse(placed[0][4]["post_only"])

    def test_cumulative_initial_max_proc_allows_sequential_step_up_to_ceiling(self):
        # Initial anchor was 100.0; order was already stepped to 98.50.
        # Current price is 97.60 (0.92% from 98.50 <= MAX_PROC=2.0%, and 2.43% from
        # initial 100.0 <= INITIAL_MAX_PROC=3.0%) -> allowed!
        monitororder.initial_sell_prices[8001] = 100.0
        sell_orders = {
            8001: {
                "price": 98.50,
                "quantity": 1.0,
                "remainingQty": 1.0,
                "clientOrderId": "TA_OR_seq_0",
            }
        }
        with _replacement_env(
            sell_orders, 97.60, order_id=8002, complete_claim=True, silence_notify=True
        ) as (mock_place, _):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
            mock_place.assert_called_once()

        # Next step: current price drops to 96.50 (3.56% from initial 100.0 > INITIAL_MAX_PROC=3.0%) -> blocked!
        sell_orders_next = {
            8002: {
                "price": 97.60,
                "quantity": 1.0,
                "remainingQty": 1.0,
                "clientOrderId": "MO_TA_OR_seq_1",
            }
        }
        with patch.object(monitororder.api, "get_open_orders", return_value=sell_orders_next), \
             patch.object(monitororder.api, "get_current_price", return_value=96.50), \
             patch.object(monitororder.mkt, "place") as mock_place_blocked, \
             patch("notify_engine.ntfyapi.notify"):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
            mock_place_blocked.assert_not_called()


class TestMonitororderTTLResolution:
    def test_module_default_ttl(self):
        assert monitororder.resolve_effective_order_ttl("1", "RT_rtrade-TAOUSDC_1_abc", owner="rtrade") == 300.0
        assert monitororder.resolve_effective_order_ttl("2", "TA_OR_abc_0", owner="tradeall") == 7200.0
        assert monitororder.resolve_effective_order_ttl("3", "MN_abc_0", owner="manual") == 86400.0
        assert monitororder.resolve_effective_order_ttl("5", "VX_deadbeef", owner="vexecutor") == 57600.0
        assert monitororder.resolve_effective_order_ttl("4", "UNKNOWN_0", owner="unknown") == 14400.0

    def test_custom_ttl_from_map(self):
        custom_map = {
            "100": 600.0,
            "TA_OR_custom_0": 1800.0,
        }
        assert monitororder.resolve_effective_order_ttl("100", "TA_OR_abc_0", owner="tradeall", custom_ttl_map=custom_map) == 600.0
        assert monitororder.resolve_effective_order_ttl("101", "TA_OR_custom_0", owner="tradeall", custom_ttl_map=custom_map) == 1800.0

    def test_hard_cap_3_days_enforced_on_custom_ttl(self):
        ten_days = 10 * 86400.0
        custom_map = {"999": ten_days}
        effective = monitororder.resolve_effective_order_ttl("999", "MN_abc_0", owner="manual", custom_ttl_map=custom_map)
        assert effective == monitororder.MAX_GLOBAL_ORDER_TTL_SEC
        assert effective == 259200.0


class TestMonitororderTTLExpiration:
    def test_expired_order_is_canceled(self):
        now = time.time()
        open_orders = {
            "711457409": {
                "price": 277.4,
                "quantity": 1.8,
                "timestamp": now - 400.0,
                "clientOrderId": "RT_rtrade-TAOUSDC_1_abc",
            }
        }
        with (
            patch.object(monitororder.api, "get_open_orders", return_value=open_orders),
            patch.object(monitororder.api, "get_current_price", return_value=278.0),
            patch.object(monitororder.mkt, "cancel_order") as mock_cancel,
            patch.object(monitororder, "_notify_order_expired") as mock_notify,
        ):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
            mock_cancel.assert_called_once_with("TAOUSDC", "711457409")
            mock_notify.assert_called_once()

    def test_non_expired_order_is_not_canceled(self):
        now = time.time()
        open_orders = {
            "711457410": {
                "price": 277.4,
                "quantity": 1.8,
                "timestamp": now - 100.0,
                "clientOrderId": "RT_rtrade-TAOUSDC_1_abc",
            }
        }
        with (
            patch.object(monitororder.api, "get_open_orders", return_value=open_orders),
            patch.object(monitororder.api, "get_current_price", return_value=278.0),
            patch.object(monitororder.mkt, "cancel_order") as mock_cancel,
        ):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
            mock_cancel.assert_not_called()

    def test_hard_cap_cancels_even_if_custom_ttl_larger(self):
        now = time.time()
        open_orders = {
            "10544265098": {
                "price": 83000.0,
                "quantity": 0.01,
                "timestamp": now - (3.5 * 86400.0),
                "clientOrderId": "MN_OR_manual_0",
            }
        }
        with (
            patch.object(monitororder.api, "get_open_orders", return_value=open_orders),
            patch.object(monitororder.api, "get_current_price", return_value=83500.0),
            patch.object(monitororder.mkt, "cancel_order") as mock_cancel,
            patch.object(monitororder, "_notify_order_expired") as mock_notify,
        ):
            monitororder.monitor_open_orders_by_type("BTCUSDC", "BUY")
            mock_cancel.assert_called_once_with("BTCUSDC", "10544265098")
            mock_notify.assert_called_once()


class TestOrderRetryTTL:
    def test_enqueue_persists_ttl_sec(self):
        rec_id = oq.enqueue(
            "BTCUSDC", "BUY", 0.01,
            requested_price=80000.0, ref_price=80000.0,
            ttl_sec=1200.0,
        )
        records = oq.load_all()
        found = [r for r in records if r.get("id") == rec_id]
        assert len(found) == 1
        assert found[0].get("ttl_sec") == 1200.0
        assert found[0].get("expires_at_ts") is not None

    def test_get_accepted_order_ttl_map(self):
        oq.enqueue(
            "BTCUSDC", "BUY", 0.01,
            place_kwargs={"client_order_id": "TA_OR_test_1", "ttl_sec": 750.0},
            requested_price=80000.0, ref_price=80000.0,
        )
        ttl_map = oq.get_accepted_order_ttl_map()
        assert ttl_map.get("TA_OR_test_1") == 750.0

    def test_subdollar_buy_replacement_uses_positive_price(self):
        open_orders = {
            555001: {
                "price": 0.199,
                "quantity": 300.0,
                "remainingQty": 300.0,
            }
        }
        with _replacement_env(
            open_orders, 0.1999, order_id=555002, complete_claim=True, silence_notify=True
        ) as (_, placed):
            monitororder.monitor_open_orders_by_type("ARBUSDC", "BUY")
        assert len(placed) == 1
        assert abs(placed[0][2] - (0.1999 * (1.0 + monitororder.REPRICE_OFFSET))) < 1e-9
        assert placed[0][4]["post_only"] is False

    def test_subdollar_sell_replacement_avoids_plus_one_jump(self):
        open_orders = {
            555003: {
                "price": 0.20,
                "quantity": 300.0,
                "remainingQty": 300.0,
            }
        }
        with _replacement_env(
            open_orders, 0.1999, order_id=555004, complete_claim=True, silence_notify=True
        ) as (_, placed):
            monitororder.monitor_open_orders_by_type("ARBUSDC", "SELL")
        assert len(placed) == 1
        assert abs(placed[0][2] - (0.1999 * (1.0 - monitororder.REPRICE_OFFSET))) < 1e-9
        assert placed[0][4]["post_only"] is False

    def test_skips_redundant_replacement_when_price_unchanged(self):
        open_orders = {
            555005: {
                "price": 0.1823,
                "quantity": 300.0,
                "remainingQty": 300.0,
            }
        }
        with patch.object(monitororder.api, "get_open_orders", return_value=open_orders), \
             patch.object(monitororder.api, "get_current_price", return_value=0.1825), \
             patch.object(monitororder.mkt, "round_price", lambda _sym, _px: 0.1823), \
             patch.object(monitororder.api, "cancel_order") as mock_cancel, \
             patch.object(monitororder.mkt, "place") as mock_place:
            monitororder.monitor_open_orders_by_type("ARBUSDC", "BUY")
            mock_cancel.assert_not_called()
            mock_place.assert_not_called()

    def test_custom_ttl_and_expires_at_ts_enforced_in_is_expired(self):
        rid = oq.enqueue(
            "TAOUSDC", "BUY", 1.0,
            requested_price=250.0, ref_price=250.0,
            failure_reason="trend_deferred",
            now=1000.0, ttl_sec=300.0,
        )
        rec = oq.get(rid)
        assert oq.resolve_record_ttl(rec) == 300.0
        assert not oq.is_expired(rec, now=1250.0)
        assert oq.is_expired(rec, now=1301.0)

    def test_intentionally_canceled_claimed_accepted_order_does_not_alert_terminal(self):
        rid = oq.enqueue(
            "TAOUSDC", "BUY", 1.0,
            requested_price=250.0, ref_price=250.0, now=1000.0,
        )
        assert oq.complete_claim(
            oq.claim([rid], now=1001.0)[0],
            "accepted",
            order={"orderId": 888, "status": "NEW"},
            now=1001.0,
        )
        claimed = oq.claim([rid], now=1400.0)[0]
        assert oq.resolve_accepted_order("TAOUSDC", 888) is True
        transition = oq.advance_claimed_status(
            claimed,
            _CANCELED_STATUS,
            now=1401.0,
        )
        assert transition.action == "terminal"
        assert transition.status_changed is False

    def test_expired_order_cleans_initial_prices_and_replacement_propagates_remaining_ttl(self):
        now = time.time()
        monitororder.initial_buy_prices["711457499"] = 277.4
        expired_orders = {
            "711457499": {
                "price": 277.4,
                "quantity": 1.8,
                "timestamp": now - 400.0,
                "clientOrderId": "RT_rtrade-TAOUSDC_1_abc",
            }
        }
        with patch.object(monitororder.api, "get_open_orders", return_value=expired_orders), \
             patch.object(monitororder.api, "get_current_price", return_value=278.0), \
             patch.object(monitororder.mkt, "cancel_order", return_value=True), \
             patch.object(monitororder, "_notify_order_expired"):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
        assert "711457499" not in monitororder.initial_buy_prices

        active_orders = {
            "711457500": {
                "price": 100.0,
                "quantity": 2.0,
                "remainingQty": 2.0,
                "timestamp": now - 1200.0,
                "clientOrderId": "TA_OR_abc_0",
            }
        }
        with patch.object(monitororder, "MONITOR_MARKET_ESCALATION_ENABLED", False), \
             _replacement_env(dict(active_orders), 100.5, order_id="711457501", silence_notify=True):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
            tracked = oq.load_all()
            assert len(tracked) == 1
            assert 5900.0 <= tracked[0]["ttl_sec"] <= 6005.0

        # When MARKET escalation fires instead of LIMIT reprice, TTL is capped at MARKET_ESCALATION_RETRY_TTL_SEC (300s)
        monitororder.reset_monitororder_state_for_test()
        oq.rewrite([])
        with patch.object(monitororder, "MONITOR_MARKET_ESCALATION_ENABLED", True), \
             _replacement_env(dict(active_orders), 100.5, order_id="711457502", silence_notify=True):
            monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
            tracked_mkt = oq.load_all()
            assert len(tracked_mkt) == 1
            assert tracked_mkt[0]["kind"] == "monitor_order_replace_market"
            assert tracked_mkt[0]["ttl_sec"] == pytest.approx(monitororder.MARKET_ESCALATION_RETRY_TTL_SEC)

    def test_order_guard_timestamp_and_qty_normalization(self):
        now_s = time.time()
        provider = MagicMock()
        provider.name = "Kraken"
        provider.get_orders.return_value = [
            {"time": now_s - 30.0, "price": "100.0", "executedQty": "2.5"},
            {"time": now_s - 60.0, "price": "100.0", "executedQty": "1.0"},
        ]
        with patch.object(og, "_load_margins", return_value={
            "default_max_daily_trades": 1,
            "default_safeback_sec": 86400,
        }):
            ok, reason = og.daily_limit_guard(provider, "TAOUSD", "BUY")
            assert ok is False
            assert reason == "daily_limit"

        provider.get_orders.return_value = [
            {"time": now_s - 30.0, "price": "100.0", "executedQty": "2.5"}
        ]

        with patch.object(og, "resolve_trade_weight", return_value=0.5):
            capped = og.weight_limit(
                provider, "TAOUSD", "SELL", 100.0, 5.0, available_qty=10.0)
            assert capped > 0
            # traded_value = 2.5 * 100 = 250; total_ref = 1250; max_trade_value = 625; remaining = 375 -> 3.75 qty
            assert abs(capped - 3.75) < 1e-6

# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def test_monitororder_resolve_effective_order_ttl_monitor_open_orders_by_type_iter105_s2():
    """[ITER105 #2] monitororder: resolve_effective_order_ttl & monitor_open_orders_by_type."""
    # 2. monitororder: resolve_effective_order_ttl & monitor_open_orders_by_type
    ttl = monitororder.resolve_effective_order_ttl(True, True, owner=True, custom_ttl_map={"True": 10.0, "None": 10.0})
    assert ttl == monitororder.DEFAULT_ORDER_TTL_SEC
    # Invalid symbol/order_type exits cleanly without calling api
    monitororder.monitor_open_orders_by_type(True, "SELL")
    monitororder.monitor_open_orders_by_type("BTCUSDC", True)
    monitororder.monitor_open_orders_by_type("BTCUSDC", "INVALID_SIDE")

def test_resolve_effective_order_ttl_falls_back_to_client_order_id_ttl_when_order_id_iter124_s1():
    """[ITER124 #1] resolve_effective_order_ttl falls back to client_order_id TTL when order_id TTL is invalid/NaN, and normalizes integer float IDs."""
    # 1. resolve_effective_order_ttl falls back to client_order_id TTL when order_id TTL is invalid/NaN, and normalizes integer float IDs
    ttl = monitororder.resolve_effective_order_ttl(
        1001.0,
        "TA_main_123",
        custom_ttl_map={"1001": float("nan"), "TA_main_123": 1800.0},
    )
    assert ttl == 1800.0
    ttl_float_id = monitororder.resolve_effective_order_ttl(
        2002.0,
        "",
        custom_ttl_map={"2002": 900.0},
    )
    assert ttl_float_id == 900.0

def test_monitororder_resolve_effective_order_ttl_rejects_sentinel_ids_iter159_s2():
    """[ITER159 #2] monitororder: resolve_effective_order_ttl rejects '0' sentinel IDs."""
    # 2. monitororder: resolve_effective_order_ttl rejects "0" sentinel IDs
    assert monitororder.resolve_effective_order_ttl("0", "0", custom_ttl_map={"0": 99.0}) == min(
        monitororder.DEFAULT_ORDER_TTL_SEC, monitororder.MAX_GLOBAL_ORDER_TTL_SEC
    )
    assert monitororder.resolve_effective_order_ttl("123.0", "", custom_ttl_map={"123": 120.0}) == 120.0
    assert monitororder.safe_pos_float(float("nan")) == 0.0
    assert monitororder.safe_pos_float(True) == 0.0


def test_single_pass_ttl_and_owner_maps_reused_per_cycle_and_dynamic_provider_name():
    """Outbox TTL+owner maps load in a single pass per cycle and non-Binance provider_name routes dynamically."""
    rec_id = oq.enqueue(
        "HYPEUSD",
        "BUY",
        2.0,
        place_kwargs={"client_order_id": "TA_OR_hype_1", "ttl_sec": 900.0},
        requested_price=25.0,
        ref_price=25.0,
        provider_name="Kraken",
    )
    claimed = oq.claim([rec_id], lease_sec=30.0)
    assert len(claimed) == 1
    assert accepted_order_persistence.complete_accepted_claim(
        oq,
        claimed[0],
        order={"orderId": "KRK-OPEN-1", "clientOrderId": "TA_OR_hype_1"},
        provider_name="Kraken",
        symbol="HYPEUSD",
        side="BUY",
    )

    with patch.object(oq, "_safe_load_all", wraps=oq._safe_load_all) as spy_load:
        ttl_map, owner_map = oq.get_accepted_order_ttl_and_owner_maps()
        assert spy_load.call_count == 1
    assert ttl_map.get("KRK-OPEN-1") == 900.0
    assert owner_map.get("KRK-OPEN-1") == "tradeall"

    open_orders = {
        "KRK-OPEN-1": {
            "price": 24.90,
            "quantity": 2.0,
            "remainingQty": 2.0,
            "clientOrderId": "TA_OR_hype_1",
        }
    }
    cycle_maps = []
    completed_providers = []

    def _capture_complete(_mod, _claim, *, order=None, provider_name=None, **_kw):
        completed_providers.append(provider_name)
        return True

    with (
        patch.object(monitororder.mkt, "provider_name_for", return_value="Kraken"),
        # Kraken pair metadata is fetched over HTTP; without it round_price keeps the raw reprice target.
        patch.object(KrakenProvider, "pair_precision", return_value=None),
        patch.object(monitororder.mkt, "order_filter_refusal", return_value=None) as mock_filter,
        patch.object(oq, "_safe_load_all", wraps=oq._safe_load_all) as spy_cycle_load,
        _replacement_env(open_orders, 25.0, order_id="KRK-NEW-2", complete_claim=False, silence_notify=True),
        patch.object(monitororder.order_lifecycle, "complete_accepted_claim", side_effect=_capture_complete),
    ):
        # First call populates cycle_maps via a single initial map read (+ replacement enqueue/claim/activate writes)
        monitororder.monitor_open_orders_by_type("HYPEUSD", "BUY", _cycle_maps=cycle_maps)
        assert len(cycle_maps) == 1
        loads_after_first = spy_cycle_load.call_count
        # Subsequent call in the same cycle with an order already closer than passive target does 0 extra map loads
        close_orders = {
            "KRK-NEW-2": {
                "price": 24.99,
                "quantity": 2.0,
                "remainingQty": 2.0,
                "clientOrderId": "MO_TA_OR_hype_2",
            }
        }
        with patch.object(monitororder.api, "get_open_orders", return_value=close_orders):
            monitororder.monitor_open_orders_by_type("HYPEUSD", "BUY", _cycle_maps=cycle_maps)
        assert spy_cycle_load.call_count == loads_after_first

    assert mock_filter.call_args.kwargs["provider_name"] == "Kraken"
    assert completed_providers == ["Kraken"]


def test_warmup_failed_pair_seeds_without_spam_and_only_notifies_new_orders():
    """Invariant: a warmup failure on one (symbol, side) defers seeding for that pair instead of spamming historical orders."""
    def _warmup_open(side, symbol):
        if symbol == "ETHUSDC" and side == "SELL":
            raise monitororder.ProviderError("temporary warmup outage")
        if symbol == "BTCUSDC" and side == "SELL":
            return {101: {"price": 90000.0, "quantity": 0.1, "remainingQty": 0.1}}
        return {}

    with (
        patch.object(monitororder.sym, "monitored_order_symbols", return_value=["BTCUSDC", "ETHUSDC"]),
        patch.object(monitororder.api, "get_open_orders", side_effect=_warmup_open),
    ):
        monitororder.warmup_open_orders()

    assert ("ETHUSDC", "SELL") in monitororder._warmup_pending_pairs
    assert ("BTCUSDC", "SELL") not in monitororder._warmup_pending_pairs
    assert "101" in monitororder._notified_placed_order_ids

    # First successful read on ETHUSDC SELL seeds historical order 5001 silently (no PLACED spam).
    hist_orders = {5001: {"price": 3200.0, "quantity": 0.5, "remainingQty": 0.5}}
    with (
        patch.object(monitororder.api, "get_open_orders", return_value=hist_orders),
        patch.object(monitororder.api, "get_current_price", return_value=3000.0),
        patch("notify_engine.ntfyapi.notify") as mock_notify,
    ):
        monitororder.monitor_open_orders_by_type("ETHUSDC", "SELL")
        mock_notify.assert_not_called()
    assert ("ETHUSDC", "SELL") not in monitororder._warmup_pending_pairs
    assert "5001" in monitororder._notified_placed_order_ids

    # Subsequent tick with a genuinely new order 5002 notifies ONLY 5002.
    next_orders = {
        5001: {"price": 3200.0, "quantity": 0.5, "remainingQty": 0.5},
        5002: {"price": 3250.0, "quantity": 0.2, "remainingQty": 0.2},
    }
    with (
        patch.object(monitororder.api, "get_open_orders", return_value=next_orders),
        patch.object(monitororder.api, "get_current_price", return_value=3000.0),
        patch("notify_engine.ntfyapi.notify") as mock_notify,
    ):
        monitororder.monitor_open_orders_by_type("ETHUSDC", "SELL")
        mock_notify.assert_called_once()
        assert "5002" in mock_notify.call_args.kwargs["body"]


def test_monitor_orders_isolates_symbol_failure_and_reports_degraded_then_ok_heartbeat():
    """Cross-check: one failing symbol must not starve sibling symbols and heartbeat reflects degraded/error/ok transitions."""
    cycle_num = {"n": 0}
    visited: list[tuple[int, str, str]] = []
    heartbeats: list[dict] = []
    sleeps: list[float] = []

    def _fake_monitor_pair(symbol, side, **_kw):
        c = cycle_num["n"]
        visited.append((c, symbol, side))
        if c == 0 and symbol == "BTCUSDC" and side == "SELL":
            raise monitororder.ProviderError("binance timeout")
        if c == 1:
            raise monitororder.ProviderError("all venues down")

    def _fake_hb(name, **kw):
        heartbeats.append({"name": name, **kw})

    def _fake_sleep(sec):
        sleeps.append(sec)
        cycle_num["n"] += 1
        if cycle_num["n"] >= 3:
            raise SystemExit(0)

    with (
        patch.object(monitororder, "warmup_open_orders"),
        patch.object(monitororder.sym, "monitored_order_symbols", return_value=["BTCUSDC", "ETHUSDC"]),
        patch.object(monitororder, "monitor_open_orders_by_type", side_effect=_fake_monitor_pair),
        patch.object(monitororder, "touch_module_heartbeat", side_effect=_fake_hb),
        patch.object(monitororder.time, "sleep", side_effect=_fake_sleep),
        patch.object(monitororder.api, "stop", False, create=True),
    ):
        with pytest.raises(SystemExit):
            monitororder.monitor_orders()

    # Cycle 0: BTCUSDC SELL failed, but BTCUSDC BUY and both ETHUSDC sides still ran.
    c0_pairs = [(s, side) for c, s, side in visited if c == 0]
    assert c0_pairs == [("BTCUSDC", "SELL"), ("BTCUSDC", "BUY"), ("ETHUSDC", "SELL"), ("ETHUSDC", "BUY")]

    # Heartbeat sequence: startup, cycle 0 degraded, cycle 1 error (all 4 pairs failed), cycle 2 recovered ok.
    # Each label change is forced by touch_module_heartbeat itself; the loop only reports labels.
    loop_hbs = heartbeats[1:]
    assert loop_hbs[0]["status"]["status"] == "degraded"
    assert loop_hbs[0]["status"]["errors"] == 1
    assert loop_hbs[1]["status"]["status"] == "error"
    assert loop_hbs[1]["status"]["errors"] == 4
    assert loop_hbs[2]["status"] == {"status": "ok"}
    assert sleeps == [
        monitororder.TIME_SLEEP_ERROR,
        monitororder.TIME_SLEEP_ERROR,
        monitororder.MONITOR_OPEN_ORDER_INTERVAL,
    ]


def test_reprice_refusal_cooldown_clamps_clock_rollback_and_unblocks_reprice():
    """Pass #26 invariant + cross-check: wall-clock rollback clamps reprice refusal cooldown instead of locking repricing for hours."""
    monitororder.reset_monitororder_state_for_test()
    t0 = 1_750_000_000.0

    # 1. Pure invariant: transient 30s cooldown rolled back by 1h clamps to 30s and expires after 31s.
    monitororder._record_reprice_refusal_cooldown("555777", "account_cache_not_fresh", now_ts=t0)
    rollback_now = t0 - 3600.0
    cd_clamped = monitororder._active_reprice_refusal_cooldown("555777", now_ts=rollback_now)
    assert cd_clamped is not None
    assert cd_clamped[0] == pytest.approx(monitororder._TRANSIENT_REFUSAL_COOLDOWN_SEC)
    assert cd_clamped[2] == "transient"
    assert monitororder._active_reprice_refusal_cooldown(
        "555777", now_ts=rollback_now + monitororder._TRANSIENT_REFUSAL_COOLDOWN_SEC + 1.0
    ) is None

    # Corrupt non-finite until_ts is pruned cleanly.
    monitororder._reprice_refusal_cooldowns["555778"] = (float("nan"), "transient_err", "transient")
    assert monitororder._active_reprice_refusal_cooldown("555778", now_ts=t0) is None
    assert "555778" not in monitororder._reprice_refusal_cooldowns

    # 2. Dependent cross-check: monitor_open_orders_by_type reprices after bounded rollback cooldown expires.
    monitororder._record_reprice_refusal_cooldown("555779", "account_cache_not_fresh", now_ts=t0)
    open_orders = {
        "555779": {
            "price": 100.0,
            "quantity": 2.0,
            "remainingQty": 2.0,
        }
    }
    clock_now = [rollback_now]
    with (
        patch.object(monitororder.time, "time", side_effect=lambda: clock_now[0]),
        _replacement_env(open_orders, 100.5, order_id="555780", complete_claim=True, silence_notify=True) as (_, placed),
    ):
        # First pass at rollback_now sees clamped 30s cooldown -> skips placement.
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
        assert len(placed) == 0
        # Advancing 31s beyond rollback_now clears the bounded cooldown -> replacement submits cleanly.
        clock_now[0] = rollback_now + monitororder._TRANSIENT_REFUSAL_COOLDOWN_SEC + 1.0
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
        assert len(placed) == 1
    monitororder.reset_monitororder_state_for_test()


def test_monitororder_expires_ai_executor_orders_by_ttl_without_repricing():
    """Verify monitororder enforces AI_EXECUTOR_DEFAULT_ORDER_TTL_SEC (4m) & custom deep TTL without repricing AI orders."""
    monitororder.reset_monitororder_state_for_test()
    assert monitororder.MODULE_ORDER_TTLS["ai_executor"] == pytest.approx(240.0)
    assert monitororder.resolve_effective_order_ttl("1001", "AI_intent_1_buy_btcusdc") == pytest.approx(240.0)
    assert monitororder.resolve_effective_order_ttl(
        "900124", "0xabc123", owner="ai_executor", custom_ttl_map={"900124": 3600.0}
    ) == pytest.approx(3600.0)

    t0 = 1_796_000_000.0
    clock_now = [t0 + 120.0]  # 2 minutes old (< 4m near-spot TTL)
    hl_orders = [
        {
            "orderId": "900123",
            "clientOrderId": "0x00000000000000000000000000000001",
            "side": "BUY",
            "price": "39.95",
            "origQty": "10.0",
            "timestamp": int(t0 * 1000),
        },
        {
            "orderId": "900124",
            "clientOrderId": "0x00000000000000000000000000000002",
            "side": "BUY",
            "price": "38.00",
            "origQty": "10.0",
            "timestamp": int(t0 * 1000),
        },
    ]
    canceled = []
    placed = []
    notified = []

    with (
        patch.object(monitororder.time, "time", side_effect=lambda: clock_now[0]),
        patch.object(monitororder.mkt, "open_orders", side_effect=lambda _s, **_kw: list(hl_orders)),
        patch.object(monitororder.mkt, "get_current_price", return_value=40.50),
        patch.object(monitororder.mkt, "cancel_order", side_effect=lambda sym, oid: (canceled.append((sym, oid)), True)[1]),
        patch.object(monitororder.mkt, "place", side_effect=lambda *a, **kw: placed.append((a, kw))),
        patch.object(monitororder, "_resolve_provider_name", return_value="hyperliquid"),
        patch.object(monitororder, "_resolve_accepted_ttl_and_owner_maps", return_value=(
            {"900123": 240.0, "900124": 3600.0},
            {"900123": "ai_executor", "900124": "ai_executor"},
        )),
        patch.object(monitororder.order_retry, "resolve_accepted_order", return_value=None),
        patch.object(monitororder, "_notify_order_expired", side_effect=lambda *a, **kw: notified.append((a, kw))),
    ):
        # At 2m: neither order is expired and neither AI order is repriced despite price moving away
        monitororder.monitor_open_orders_by_type("HYPEUSDC", "BUY")
        assert canceled == []
        assert placed == []
        assert notified == []

        # At 4m 10s (250s): near-spot AI order (900123, TTL 240s) expires and cancels with venue="hyperliquid";
        # deep passive AI order (900124, TTL 3600s) stays resting untouched.
        clock_now[0] = t0 + 250.0
        monitororder.monitor_open_orders_by_type("HYPEUSDC", "BUY")
        assert canceled == [("HYPEUSDC", "900123")]
        assert placed == []
        assert len(notified) == 1
        assert notified[0][0][0] == "HYPEUSDC"
        assert notified[0][0][2] == "900123"
        assert notified[0][0][5] == "ai_executor"
        assert notified[0][1]["venue"] == "hyperliquid"
    monitororder.reset_monitororder_state_for_test()


def test_configurable_market_escalation_after_timeout_and_guardrails(monkeypatch):
    """Active repriceable orders unfilled >= MONITOR_MARKET_ESCALATION_SEC escalate to MARKET with full guardrails."""
    now_s = 1_796_560_000.0
    old_ts_ms = int((now_s - 200.0) * 1000)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_ENABLED", True)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_SEC", 180.0)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 1.5)
    monkeypatch.setattr(monitororder.time, "time", lambda: now_s)

    # 1. Partial-fill BUY unfilled after 200s within +1.0% drift -> cancels and submits MARKET strictly for remaining qty (1.4)
    monitororder.reset_monitororder_state_for_test()
    partial_cancel = OrderStatus("canceled", 0.6, 60.0, 0.0, venue_status="CANCELED", orig_qty=2.0)
    def _make_open_buy():
        return {
            "90001": {
                "orderId": "90001",
                "clientOrderId": "TA_esc_buy_1",
                "price": 100.0,
                "origQty": 2.0,
                "executedQty": 0.4,
                "quantity": 2.0,
                "time": old_ts_ms,
            }
        }

    with _replacement_env(_make_open_buy(), 101.0, order_id="90002", complete_claim=True, silence_notify=True) as (_, placed), \
         patch.object(monitororder.mkt, "order_status", return_value=partial_cancel), \
         patch.object(monitororder, "_native_replace_enabled_for", return_value=True):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert len(placed) == 1
    sym, side, px, qty, kw = placed[0]
    assert (sym, side) == ("TAOUSDC", "BUY")
    assert px == pytest.approx(101.0)
    assert qty == pytest.approx(1.4)
    assert kw["force"] is True
    assert kw["market"] is True
    assert kw["post_only"] is False
    assert kw["kind"] == "monitor_order_replace_market"
    assert {"G_PROF", "GT_S", "G_QLIMIT1", "G_QLIMIT2", "intelligence", "llm", "daily_limit"} <= set(kw["bypass_guards"])

    # 2. If resting order completely filled right before cancel -> ZERO MARKET order submitted (zero double-fill)
    monitororder.reset_monitororder_state_for_test()
    filled_status = OrderStatus("closed", 2.0, 200.0, 0.0, venue_status="FILLED", orig_qty=2.0)
    with _replacement_env(_make_open_buy(), 101.0, order_id="90003", complete_claim=True, silence_notify=True) as (_, placed), \
         patch.object(monitororder.mkt, "order_status", return_value=filled_status):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert placed == []

    # 3. Adverse BUY drift (+2.5% > 1.5% cap) -> skips MARKET escalation (and outside 2.0% MAX_PROC stays resting)
    monitororder.reset_monitororder_state_for_test()
    with _replacement_env(_make_open_buy(), 102.5, order_id="90004", complete_claim=True, silence_notify=True) as (_, placed):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert placed == []

    # 4. SELL blocked by G_PROF -> skips MARKET escalation
    monitororder.reset_monitororder_state_for_test()
    open_sell = {
        "90005": {
            "orderId": "90005",
            "clientOrderId": "TA_esc_sell_1",
            "price": 100.0,
            "origQty": 1.0,
            "quantity": 1.0,
            "time": old_ts_ms,
        }
    }
    with _replacement_env(open_sell, 99.5, order_id="90006", complete_claim=True, silence_notify=True) as (_, placed), \
         patch.object(monitororder, "_reprice_clears_profit_reference", return_value=False):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed == []

    # 5. Config kill-switch MONITOR_MARKET_ESCALATION_ENABLED=False falls back to normal LIMIT chase (no force/market)
    monitororder.reset_monitororder_state_for_test()
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_ENABLED", False)
    with _replacement_env(_make_open_buy(), 101.0, order_id="90007", complete_claim=True, silence_notify=True) as (_, placed):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert len(placed) == 1
    assert "force" not in placed[0][4]
    assert "market" not in placed[0][4]
    assert placed[0][4]["kind"] == "monitor_order_replace"

    # 6. Passive vexecutor order aged >= 180s is NEVER escalated even when enabled
    monitororder.reset_monitororder_state_for_test()
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_ENABLED", True)
    open_fb = {
        "90008": {
            "orderId": "90008",
            "clientOrderId": "VX_dip_1",
            "price": 100.0,
            "origQty": 1.0,
            "quantity": 1.0,
            "time": old_ts_ms,
        }
    }
    with _replacement_env(open_fb, 100.5, order_id="90009", complete_claim=True, silence_notify=True) as (_, placed):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert placed == []
    monitororder.reset_monitororder_state_for_test()


def test_manual_orders_use_symmetric_half_percent_band_and_bypass_g_prof(monkeypatch):
    """Manual BUY & SELL within 0.25x chase band (~0.5%) bypass G_PROF symmetrically; deeper manual orders stay passive; bot SELL keeps G_PROF."""
    now_s = 1_796_560_000.0
    old_ts_ms = int((now_s - 200.0) * 1000)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_ENABLED", True)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_SEC", 180.0)
    monkeypatch.setattr(monitororder, "MONITOR_MARKET_ESCALATION_MAX_DRIFT_PCT", 1.5)
    monkeypatch.setattr(monitororder.time, "time", lambda: now_s)

    # Use the real _reprice_clears_profit_reference (not the autouse True stub) to verify manual vs bot G_PROF handling
    monkeypatch.setattr(monitororder, "_reprice_clears_profit_reference", _ORIG_REPRICE_CLEARS_PROFIT)
    monkeypatch.setattr(monitororder, "_resolve_provider", lambda *_a, **_kw: SimpleNamespace(name="binance"))
    monkeypatch.setattr(monitororder.order_guard, "get_margin_cfg", lambda *_a, **_kw: 0.0115)

    # 1. Manual BUY at 153.0 vs spot 153.6 (0.39% <= 0.5%) -> skips G_PROF and reprices/chases
    monitororder.reset_monitororder_state_for_test()
    open_manual_near_buy = {
        "735100638": {
            "orderId": "735100638",
            "clientOrderId": "and_44c1ffaa86404e0ca8f810826a3f27b7",
            "price": 153.0,
            "origQty": 6.6269,
            "quantity": 6.6269,
            "time": int((now_s - 30.0) * 1000),
        }
    }
    with _replacement_env(open_manual_near_buy, 153.6, order_id="735100999", complete_claim=True, silence_notify=True) as (_, placed), \
         patch.object(monitororder.order_guard, "check_math_profit_reference", return_value=False):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert len(placed) == 1
    assert placed[0][1] == "BUY"
    assert placed[0][2] > 153.6
    assert placed[0][4]["post_only"] is False

    # 2. Manual SELL at 154.2 vs spot 153.6 (0.39% <= 0.5%) -> symmetrically skips G_PROF and reprices/chases
    monitororder.reset_monitororder_state_for_test()
    open_manual_near_sell = {
        "735097003": {
            "orderId": "735097003",
            "clientOrderId": "and_e4d50e4013814fd5b040c3b8f37802ae",
            "price": 154.2,
            "origQty": 6.6594,
            "quantity": 6.6594,
            "time": int((now_s - 30.0) * 1000),
        }
    }
    with _replacement_env(open_manual_near_sell, 153.6, order_id="735100997", complete_claim=True, silence_notify=True) as (_, placed), \
         patch.object(monitororder.order_guard, "check_math_profit_reference", return_value=False):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert len(placed) == 1
    assert placed[0][1] == "SELL"
    assert placed[0][2] < 153.6
    assert placed[0][4]["post_only"] is False

    # 3. Deeper manual dip-BUY (152.0 vs 153.6, 1.04% > 0.5%) and manual TP SELL (155.2 vs 153.6, 1.04% > 0.5%),
    #    even aged 200s -> stay completely passive (no reprice, no MARKET escalation)
    monitororder.reset_monitororder_state_for_test()
    open_manual_dip = {
        "735100093": {
            "orderId": "735100093",
            "clientOrderId": "and_308aa082acbe48d4a053f0d70a13d922",
            "price": 152.0,
            "origQty": 0.6626,
            "quantity": 0.6626,
            "time": old_ts_ms,
        }
    }
    with _replacement_env(open_manual_dip, 153.6, order_id="735100998", complete_claim=True, silence_notify=True) as (_, placed):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "BUY")
    assert placed == []

    monitororder.reset_monitororder_state_for_test()
    open_manual_tp = {
        "735097004": {
            "orderId": "735097004",
            "clientOrderId": "and_e4d50e4013814fd5b040c3b8f37802af",
            "price": 155.2,
            "origQty": 1.0,
            "quantity": 1.0,
            "time": old_ts_ms,
        }
    }
    with _replacement_env(open_manual_tp, 153.6, order_id="735100996", complete_claim=True, silence_notify=True) as (_, placed):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed == []

    # 4. Deterministic bot SELL (tradeall) within 0.5% STILL enforces G_PROF
    monitororder.reset_monitororder_state_for_test()
    open_bot_sell = {
        "735097005": {
            "orderId": "735097005",
            "clientOrderId": "TA_bot_sell_1",
            "price": 154.2,
            "origQty": 1.0,
            "quantity": 1.0,
            "time": old_ts_ms,
        }
    }
    with _replacement_env(open_bot_sell, 153.6, order_id="735100995", complete_claim=True, silence_notify=True) as (_, placed), \
         patch.object(monitororder.order_guard, "check_math_profit_reference", return_value=False):
        monitororder.monitor_open_orders_by_type("TAOUSDC", "SELL")
    assert placed == []
    monitororder.reset_monitororder_state_for_test()






