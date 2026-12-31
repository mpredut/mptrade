"""Tests for order_retry_worker.process_once -- the pure queue-draining logic, with a
FAKE `mkt` (no network). The queue is isolated in tmp."""

import cacheManager as cm
import order_retry as oq
import order_retry_worker as worker
import os
import pytest
import subprocess
import sys
from cachepaths import split_symbol_assets
from notify_engine.ntfydispatcher import _resolve_provider_label
from pathlib import Path
from providers.kraken_provider import KrakenProvider
from providers.market_api import MarketApi
from providers.strategy_executor import OrderReconciliationCapabilities, OrderStatus
from state_io import stage_previous_generation
from tests.conftest import DummySpotExecutionProvider, TempDirTestCase, patched_profit_gate
from tests.test_order_retry import _refused_signal, _signal_queue
from types import SimpleNamespace
from unittest.mock import patch


class FakeMkt:
    def __init__(
        self,
        price=100.0,
        succeed=True,
        *,
        refuse_reason=None,
        refuse_state="refused",
        lookup_result=None,
        lookup_error=None,
        status_error=None,
        order_id=1,
        place_fn=None,
        reconcile_caps=None,
        price_error=None,
    ):
        self.price = price
        self.succeed = succeed
        self.refuse_reason = refuse_reason
        self.refuse_state = refuse_state
        self.lookup_result = lookup_result
        self.lookup_error = lookup_error
        self.status_error = status_error
        self.order_id = order_id
        self.place_fn = place_fn
        self.reconcile_caps = reconcile_caps
        self.price_error = price_error
        self.calls = []
        self.status = OrderStatus("open", 0.0, 0.0, 0.0, "NEW")
        self.status_calls = []
        self.lookup_calls = []

    def get_current_price(self, symbol, provider_name=None):
        if self.price_error is not None:
            raise AssertionError(self.price_error)
        return self.price

    def place(self, symbol, side, price, qty, **kw):
        if self.place_fn is not None:
            return self.place_fn(self, symbol, side, price, qty, **kw)
        self.calls.append({"symbol": symbol, "side": side, "price": price, "qty": qty, "kw": kw})
        ctx = kw.get("_outcome_context")
        if self.refuse_reason is not None:
            if isinstance(ctx, dict):
                ctx.update(accepted=False, reason=self.refuse_reason)
                if self.refuse_state is not None:
                    ctx["state"] = self.refuse_state
            return None
        if self.succeed:
            if isinstance(ctx, dict):
                ctx.update(accepted=True, reason=None, state="accepted")
            return {"orderId": self.order_id}
        return None

    def order_status(self, symbol, order_id, provider_name=None):
        self.status_calls.append((symbol, str(order_id), provider_name))
        if self.status_error is not None:
            raise RuntimeError(self.status_error)
        return self.status

    def order_by_client_id(self, symbol, client_order_id, provider_name=None):
        self.lookup_calls.append((symbol, client_order_id, provider_name))
        if self.lookup_error is not None:
            raise RuntimeError(self.lookup_error)
        if callable(self.lookup_result):
            return self.lookup_result(client_order_id)
        return self.lookup_result

    def reconciliation_capabilities(self, symbol, provider_name=None):
        if self.reconcile_caps is not None:
            return self.reconcile_caps
        return OrderReconciliationCapabilities(
            True, True, True, True,
            not_found_reliable_for_seconds=90 * 24 * 60 * 60)


class ProcessOnceTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        for _attr in (
            "QUEUE_FILE", "LOCK_FILE", "RETRY_ENABLED", "RETRY_INTERVAL_SEC",
            "RETRY_TTL_SEC", "RETRY_MAX_ATTEMPTS", "RETRY_PRICE_TOL", "RETRY_DEDUP",
            "RETRY_MAX_QUEUE", "RETRY_CLAIM_LEASE_SEC", "RETRY_NOT_FOUND_MAX_AGE_SEC",
        ):
            self.addCleanup(setattr, oq, _attr, getattr(oq, _attr))
        oq.QUEUE_FILE = os.path.join(self.tmp, "q.jsonl")
        oq.LOCK_FILE = os.path.join(self.tmp, "q.lock")
        oq.RETRY_ENABLED = True
        oq.RETRY_INTERVAL_SEC = 300.0
        oq.RETRY_TTL_SEC = 86400.0
        oq.RETRY_MAX_ATTEMPTS = 0
        oq.RETRY_PRICE_TOL = 0.002
        oq.RETRY_DEDUP = True
        oq.RETRY_MAX_QUEUE = 500
        oq.RETRY_CLAIM_LEASE_SEC = 120.0
        oq.RETRY_NOT_FOUND_MAX_AGE_SEC = 30 * 24 * 60 * 60
        self.alerts = []
        original_notify = worker.alert.notify
        worker.alert.notify = lambda **kwargs: self.alerts.append(kwargs)
        self.addCleanup(
            lambda: setattr(worker.alert, "notify", original_notify))
        worker._ALERTED_QUEUE_CORRUPTIONS.clear()
        worker._ALERTED_PRODUCER_QUARANTINES.clear()
        worker._ALERTED_RECONCILIATION_QUARANTINES.clear()
        worker._ALERTED_TERMINALS.clear()
        fake_stm = SimpleNamespace(should_wait=lambda *a, **k: False)
        stm_patcher = patch.object(cm, "get_short_trend_manager", return_value=fake_stm)
        stm_patcher.start()
        self.addCleanup(stm_patcher.stop)

    def test_retry_execution_lifecycle_and_provider_routing(self):
        with self.subTest("acceptance_stays_tracked_until_fill"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {"safeback_seconds": 9, "smart": False},
                       requested_price=63000.0, now=1000.0)
            mkt = FakeMkt(price=63000.0, succeed=True)
            stats = worker.process_once(mkt, now=1000.0 + 400)
            self.assertEqual(stats["succeeded"], 1)
            tracked = oq.load_all()
            self.assertEqual(len(tracked), 1)
            self.assertEqual(tracked[0]["lifecycle"], "accepted")
            self.assertEqual(tracked[0]["order_id"], "1")
            self.assertEqual(len(mkt.calls), 1)
            self.assertTrue(mkt.calls[0]["kw"]["caller_owns_retry"])
            self.assertEqual(mkt.calls[0]["price"], 63000.0)
            self.assertEqual(mkt.calls[0]["kw"]["smart"], False)

            mkt.status = OrderStatus("closed", 1.0, 63000.0, 1.0, "FILLED")
            terminal = worker.process_once(mkt, now=1700.0)
            self.assertEqual(terminal["filled"], 1)
            self.assertEqual(oq.load_all(), [])

        with self.subTest("failure_keeps_and_increments_attempts"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            mkt = FakeMkt(succeed=False)
            worker.process_once(mkt, now=1000.0 + 400)
            q = oq.load_all()
            self.assertEqual(len(q), 1)
            self.assertEqual(q[0]["attempts"], 1)
            self.assertAlmostEqual(q[0]["last_attempt_ts"], 1000.0 + 400)

        with self.subTest("retry_passes_persisted_provider_name_to_market_facade"):
            oq.rewrite([])
            oq.enqueue(
                "ABCUSD", "BUY", 1.0, {}, requested_price=100.0,
                provider_name="Second", now=1000.0)
            mkt = FakeMkt(price=100.0)

            worker.process_once(mkt, now=1400.0)
            self.assertEqual(
                [call[2] for call in mkt.lookup_calls], ["Second"])

            self.assertEqual(mkt.calls[0]["kw"]["provider_name"], "Second")
            self.assertEqual(
                mkt.calls[0]["kw"]["_retry_requested_price"], 100.0)
            self.assertEqual(
                mkt.calls[0]["kw"]["_retry_price_tolerance"],
                oq.RETRY_PRICE_TOL)

            worker.process_once(mkt, now=1700.0)
            self.assertEqual(
                mkt.status_calls,
                [("ABCUSD", "1", "Second")])

    def test_market_retry_price_and_protective_minimum_policies(self):
        with self.subTest("market_retry_rechecks_price_after_worker_gate_before_submit"):
            oq.rewrite([])
            prices = iter((100.0, 100.0, 101.0))
            provider = DummySpotExecutionProvider("Moving", symbol="BTCUSDC")
            provider.submit_calls = []
            provider.get_current_price = lambda symbol: next(prices)
            provider.profit_guard_window_ref = lambda symbol, side, safeback_sec: None
            provider.quantity_decision = lambda symbol, side, price, qty, **kwargs: SimpleNamespace(
                final_qty=float(qty), refuse_reason=None, balance_asset="USDC"
            )
            provider.place_order = lambda symbol, side, price, qty, **kwargs: (
                provider.submit_calls.append((symbol, side, price, qty, kwargs))
                or {"orderId": "unexpected-duplicate"}
            )
            market = MarketApi([provider])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0,
                {"force": True, "smart": False, "wait_for_trend": False},
                requested_price=100.0, failure_reason="profit_guard",
                provider_name="Moving", now=1000.0)

            with (
                patch(
                    "instrument.order_guard.daily_limit_guard",
                    return_value=(True, None)),
                patch("instrument.order_guard.get_margin_cfg", return_value=0.01),
                patched_profit_gate(True),
            ):
                stats = worker.process_once(market, now=1400.0)

            self.assertEqual(stats["attempted"], 1)
            self.assertEqual(provider.submit_calls, [])
            record = oq.load_all()[0]
            self.assertEqual(record["attempts"], 0)
            self.assertEqual(
                record["last_failure_reason"], "retry_price_unfavorable")

        with self.subTest("protective_market_retry_reconstructs_venue_only_minimum_policy"):
            oq.rewrite([])
            provider = DummySpotExecutionProvider(
                "Protective",
                symbol="BTCUSDC",
                free_bal=1.0,
                use_real_quantity_decision=True,
            )
            provider.business_minimum_flags = []
            provider.submit_calls = []
            provider.policy_cap_quantity = lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("protective SELL must bypass quantity policy")
            )
            provider.order_filter_refusal = (
                lambda symbol, side, price, qty, *, market=False, enforce_business_minimum=True: (
                    provider.business_minimum_flags.append(enforce_business_minimum)
                )
            )
            provider.place_order = lambda symbol, side, price, qty, **kwargs: (
                provider.submit_calls.append((symbol, side, price, qty, kwargs))
                or {"orderId": "protective-retry"}
            )
            market = MarketApi([provider])
            oq.enqueue(
                "BTCUSDC", "SELL", 0.2,
                {"force": True, "smart": False, "wait_for_trend": False,
                 "bypass_guards": ["profit_guard"]},
                requested_price=100.0, failure_reason="profit_guard",
                provider_name="Protective", now=1000.0)

            with (
                patch(
                    "instrument.order_guard.daily_limit_guard",
                    return_value=(True, None)),
            ):
                stats = worker.process_once(market, now=1400.0)

            self.assertEqual(stats["attempted"], 1)
            self.assertEqual(stats["succeeded"], 1)
            self.assertEqual(provider.business_minimum_flags, [False])
            self.assertEqual(len(provider.submit_calls), 1)
            self.assertTrue(provider.submit_calls[0][4]["force"])

        with self.subTest("protective_stop_retry_submits_below_requested_price"):
            oq.rewrite([])
            provider = DummySpotExecutionProvider("Stop", symbol="BTCUSDC", free_bal=1.0)
            provider.submit_calls = []
            provider.get_current_price = lambda symbol: 90.0
            provider.place_order = lambda symbol, side, price, qty, **kwargs: (
                provider.submit_calls.append((symbol, side, price, qty, kwargs))
                or {"orderId": "stop-retry"}
            )
            oq.enqueue(
                "BTCUSDC", "SELL", 0.2,
                {"force": True, "smart": False, "wait_for_trend": False, "bypass_guards": ["all"]},
                requested_price=94.0, failure_reason="network_error", kind="STOP",
                provider_name="Stop", now=1000.0)

            with patch("instrument.order_guard.daily_limit_guard", return_value=(True, None)):
                stats = worker.process_once(MarketApi([provider]), now=1400.0)

            self.assertEqual(stats["succeeded"], 1)
            self.assertEqual([call[:3] for call in provider.submit_calls], [("BTCUSDC", "SELL", 90.0)])

        with self.subTest("market_buy_retry_above_requested_price_waits_at_worker_gate"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {"force": True, "smart": False},
                requested_price=100.0, now=1000.0)
            mkt = FakeMkt(price=105.0)

            stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["skipped_price"], 1)
            self.assertEqual(mkt.calls, [])

    def test_non_failure_deferral_behaviors(self):
        with self.subTest("trend_refusal"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)

            now = 1000.0 + 400
            stats = worker.process_once(
                FakeMkt(refuse_reason="trend_deferred"), now=now
            )
            rec = oq.load_all()[0]
            self.assertEqual(stats["attempted"], 1)
            self.assertEqual(stats["succeeded"], 0)
            self.assertEqual(rec["attempts"], 0)
            self.assertEqual(rec["last_failure_reason"], "trend_deferred")
            self.assertFalse(oq.is_expired(rec, now=now + 20 * 86400))

        with self.subTest("stale_account_cache_refusal"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)

            now = 1000.0 + 400
            stats = worker.process_once(
                FakeMkt(refuse_reason="account_cache_not_fresh"), now=now
            )
            rec = oq.load_all()[0]
            self.assertEqual(stats["attempted"], 1)
            self.assertEqual(stats["succeeded"], 0)
            self.assertEqual(rec["attempts"], 0)
            self.assertEqual(rec["last_failure_reason"], "account_cache_not_fresh")
            self.assertEqual(rec["submission_state"], "refused")
            self.assertEqual(rec["ttl_started_ts"], 1000.0)
            self.assertFalse(oq.is_expired(rec, now=now + 20 * 86400))

        with self.subTest("snapshot_change"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {},
                requested_price=100.0, now=1000.0)

            now = 1400.0
            worker.process_once(
                FakeMkt(refuse_reason="account_cache_snapshot_changed"), now=now
            )
            rec = oq.load_all()[0]
            self.assertEqual(rec["attempts"], 0)
            self.assertEqual(
                rec["last_failure_reason"], "account_cache_snapshot_changed")
            self.assertFalse(oq.is_expired(rec, now=now + 20 * 86400))

    def test_awaiting_cancel_behaviors(self):
        with self.subTest(msg="active_order_never_submits_or_expires"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "SELL", 1.25, {"smart": False},
                requested_price=101.0, now=1000.0,
                lifecycle="awaiting_cancel", replaces_order_id="old-1",
                replaces_original_qty=2.0)
            mkt = FakeMkt(price=101.0)
            mkt.status = OrderStatus("open", 0.75, 75.0, 0.01, "PARTIALLY_FILLED")

            worker.process_once(mkt, now=1400.0)

            rec = oq.load_all()[0]
            self.assertEqual(rec["lifecycle"], "awaiting_cancel")
            self.assertEqual(rec["replaces_order_id"], "old-1")
            self.assertEqual(mkt.calls, [])
            self.assertFalse(oq.is_expired(rec, now=1400.0 + 20 * 86400))

        with self.subTest(msg="activates_only_after_confirmed_cancellation"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "SELL", 1.25, {"smart": False},
                requested_price=101.0, now=1000.0,
                lifecycle="awaiting_cancel", replaces_order_id="old-2",
                replaces_original_qty=2.0)
            mkt = FakeMkt(price=101.0)
            mkt.status = OrderStatus("canceled", 0.75, 75.0, 0.01, "CANCELED")

            first = worker.process_once(mkt, now=1400.0)
            activated = oq.load_all()[0]
            self.assertEqual(first["attempted"], 0)
            self.assertEqual(activated["lifecycle"], "submit_pending")
            self.assertEqual(mkt.calls, [])

            second = worker.process_once(mkt, now=1401.0)
            self.assertEqual(second["attempted"], 1)
            self.assertEqual(len(mkt.calls), 1)
            self.assertEqual(mkt.calls[0]["qty"], 1.25)

        with self.subTest(msg="terminal_order_resolves_without_replacement"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "SELL", 1.25, {"smart": False},
                requested_price=101.0, now=1000.0,
                lifecycle="awaiting_cancel", replaces_order_id="old-3",
                replaces_original_qty=2.0)
            mkt = FakeMkt(price=101.0)
            mkt.status = OrderStatus("closed", 2.0, 200.0, 0.02, "FILLED")

            worker.process_once(mkt, now=1400.0)

            self.assertEqual(oq.load_all(), [])
            self.assertEqual(mkt.calls, [])

        with self.subTest(msg="rejected_order_never_activates_replacement"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "SELL", 2.0, {"smart": False},
                requested_price=101.0, now=1000.0,
                lifecycle="awaiting_cancel", replaces_order_id="old-rejected",
                replaces_original_qty=2.0)
            mkt = FakeMkt(price=101.0)
            mkt.status = OrderStatus("canceled", 0.0, 0.0, 0.0, "REJECTED")

            worker.process_once(mkt, now=1400.0)

            self.assertEqual(oq.load_all(), [])
            self.assertEqual(mkt.calls, [])

        with self.subTest(msg="lookup_error_stays_non_submittable"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "SELL", 1.25, {"smart": False},
                requested_price=101.0, now=1000.0,
                lifecycle="awaiting_cancel", replaces_order_id="old-4",
                replaces_original_qty=2.0)

            worker.process_once(FakeMkt(status_error="status unavailable"), now=1400.0)

            rec = oq.load_all()[0]
            self.assertEqual(rec["lifecycle"], "awaiting_cancel")
            self.assertIn("status unavailable", rec["status_error"])

    def test_due_and_expired_scheduling(self):
        with self.subTest("not_due_skipped"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, now=1000.0)
            mkt = FakeMkt(succeed=True)
            stats = worker.process_once(mkt, now=1000.0 + 100)
            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(len(oq.load_all()), 1)

        with self.subTest("expired_dropped_and_alerted"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, now=1000.0)
            queued = oq.load_all()
            queued[0]["submission_state"] = "refused"
            oq.rewrite(queued)
            mkt = FakeMkt(succeed=True)
            alerts = []
            orig = worker.alert.notify
            worker.alert.notify = lambda **kw: alerts.append(kw)
            try:
                stats = worker.process_once(mkt, now=1000.0 + 86400 + 10)
            finally:
                worker.alert.notify = orig
            self.assertEqual(stats["expired"], 1)
            self.assertEqual(oq.load_all(), [])
            self.assertEqual(len(mkt.calls), 0)
            self.assertEqual(len(alerts), 1)

    def test_giveup_behaviors(self):
        with self.subTest(msg="batch_audited_individually_and_summary_flushes_empty_queue"):
            self.alerts.clear()
            oq.rewrite([])
            Path(self.tmp, "order_retry_giveup_alerts.json").unlink(missing_ok=True)
            oq.RETRY_DEDUP = False
            mkt = FakeMkt()
            with patch.object(worker._AUDIT, "record") as audit:
                for created, count, now in ((1000, 3, 87401), (1030, 2, 87431)):
                    for _ in range(count):
                        oq.enqueue("TAOUSDC", "SELL", 1.0, {}, now=created,
                                   failure_reason="weight_policy_unavailable")
                    stats = worker.process_once(mkt, now=now)
                    self.assertEqual(stats["expired"], count)
                    self.assertEqual(oq.load_all(), [])
                self.assertEqual(len(self.alerts), 1)
                self.assertIn("3 intent(s) expired", self.alerts[0]["body"])
                self.assertIn("SELL TAOUSDC", self.alerts[0]["body"])
                self.assertIn("size ~1", self.alerts[0]["body"])
                self.assertIn("TTL: 1d (24h)", self.alerts[0]["body"])
                self.assertNotIn("sample=", self.alerts[0]["body"])
                self.assertEqual(audit.call_count, 5)
                self.assertTrue(all(c.args[0] == "retry_giveup" for c in audit.call_args_list))
                self.assertEqual(len({c.kwargs["intent_id"] for c in audit.call_args_list}), 5)
                worker.process_once(mkt, now=88301)
                self.assertEqual(len(self.alerts), 2)
                self.assertIn("summary", self.alerts[1]["title"])
                self.assertIn("2 intent(s) expired", self.alerts[1]["body"])
                self.assertEqual(audit.call_count, 5)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(mkt.lookup_calls, [])
            oq.RETRY_DEDUP = True

        with self.subTest(msg="digest_corruption_does_not_abort_financial_processing"):
            self.alerts.clear()
            oq.rewrite([])
            Path(self.tmp, "order_retry_giveup_alerts.json").write_text("broken")
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, now=1000,
                       requested_price=100.0)
            mkt = FakeMkt()
            self.assertEqual(worker.process_once(mkt, now=1400)["succeeded"], 1)
            self.assertEqual(len(mkt.calls), 1)
            self.assertEqual(self.alerts, [])

        with self.subTest(msg="delivery_error_does_not_hide_another_incident"):
            self.alerts.clear()
            oq.rewrite([])
            Path(self.tmp, "order_retry_giveup_alerts.json").unlink(missing_ok=True)
            for symbol in ("TAOUSDC", "BTCUSDC"):
                oq.enqueue(symbol, "BUY", 1.0, {}, now=1000,
                           failure_reason="weight_policy_unavailable")
            with patch.object(worker.alert, "notify", side_effect=[OSError("offline"), None]) as notify:
                stats = worker.process_once(FakeMkt(), now=87401)
            self.assertEqual(stats["expired"], 2)
            self.assertEqual(notify.call_count, 2)

        with self.subTest(msg="attempt_limit_is_not_mislabeled_as_ttl"):
            self.alerts.clear()
            oq.rewrite([])
            Path(self.tmp, "order_retry_giveup_alerts.json").unlink(missing_ok=True)
            oq.RETRY_MAX_ATTEMPTS = 1
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, now=1000,
                       failure_reason="weight_policy_unavailable")
            records = oq.load_all()
            records[0]["attempts"] = 1
            oq.rewrite(records)
            mkt = FakeMkt()
            self.assertEqual(worker.process_once(mkt, now=1001)["expired"], 1)
            self.assertIn("expiry=attempt_limit", self.alerts[0]["body"])
            self.assertEqual(mkt.calls, [])
            oq.RETRY_MAX_ATTEMPTS = 0

    def test_semantically_invalid_record_fails_closed_without_submit(self):
        oq.rewrite([{
            "id": "legacy", "symbol": "BTCUSDC", "side": "BUY", "qty": None,
            "place_kwargs": {}, "requested_price": 100.0, "created_ts": 1000.0,
            "attempts": 2, "last_attempt_ts": 0.0,
        }])
        with open(oq.QUEUE_FILE, "rb") as queue_file:
            before = queue_file.read()
        mkt = FakeMkt(price=100.0)
        with self.assertRaises(oq.RetryQueueCorruptionError):
            worker.process_once(mkt, now=1400.0)
        self.assertEqual(mkt.calls, [])
        self.assertEqual(mkt.lookup_calls, [])
        with open(oq.QUEUE_FILE, "rb") as queue_file:
            self.assertEqual(queue_file.read(), before)

    def test_price_gate_behaviors(self):
        with self.subTest(msg="none_leaves_in_queue"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, now=1000.0)
            mkt = FakeMkt(price=None, succeed=True)
            stats = worker.process_once(mkt, now=1000.0 + 400)
            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(len(oq.load_all()), 1)

        with self.subTest(msg="skips_unfavorable"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "SELL", 1.0, {}, requested_price=100.0, now=1000.0)
            mkt = FakeMkt(price=90.0, succeed=True)
            stats = worker.process_once(mkt, now=1000.0 + 400)
            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["skipped_price"], 1)
            self.assertEqual(len(mkt.calls), 0)
            q = oq.load_all()
            self.assertEqual(len(q), 1)
            self.assertEqual(q[0]["attempts"], 0)

        with self.subTest(msg="allows_favorable"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "SELL", 1.0, {}, requested_price=100.0, now=1000.0)
            mkt = FakeMkt(price=101.0, succeed=True)
            stats = worker.process_once(mkt, now=1000.0 + 400)
            self.assertEqual(stats["succeeded"], 1)
            self.assertEqual(len(mkt.calls), 1)
            self.assertEqual(mkt.calls[0]["price"], 101.0)
            self.assertEqual(oq.load_all()[0]["lifecycle"], "accepted")

    def test_leased_and_ambiguous_record_handling(self):
        with self.subTest("leased_in_queue_during_place_and_not_due"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            seen = {}

            def _check_place(m, symbol, side, price, qty, **kw):
                queued = oq.load_all()
                seen["in_queue_during_place"] = len(queued)
                seen["due_during_place"] = oq.is_due(queued[0], now=1400.0)
                m.place_fn = None
                return m.place(symbol, side, price, qty, **kw)

            mkt = FakeMkt(price=100.0, succeed=True, place_fn=_check_place)
            worker.process_once(mkt, now=1000.0 + 400)
            self.assertEqual(seen["in_queue_during_place"], 1)
            self.assertFalse(seen["due_during_place"])
            self.assertEqual(oq.load_all()[0]["lifecycle"], "accepted")

        with self.subTest("truthy_response_without_order_id_is_failure"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)

            stats = worker.process_once(
                FakeMkt(price=100.0, place_fn=lambda *_a, **_kw: {"status": "unknown"}),
                now=1400.0,
            )
            self.assertEqual(stats["succeeded"], 0)
            self.assertEqual(oq.load_all()[0]["attempts"], 1)

        with self.subTest("lookup_error_defers_ambiguous_record_without_submit"):
            oq.rewrite([])
            self.alerts.clear()
            record_id = oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="submit_ambiguous",
                provider_name="Second", now=1000.0)

            mkt = FakeMkt(price=100.0, lookup_error="lookup outage")
            stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["quarantined"], 1)
            self.assertEqual(len(self.alerts), 1)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(
                [call[2] for call in mkt.lookup_calls], ["Second"])
            record = oq.get(record_id)
            self.assertEqual(record["attempts"], 0)
            self.assertNotIn("claim_token", record)

        with self.subTest("unsupported_lookup_never_resubmits_ambiguous_record"):
            oq.rewrite([])
            self.alerts.clear()
            record_id = oq.enqueue(
                "AAPLUSD", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="response_without_order_id",
                provider_name="T212", now=1000.0, attempts=10)
            oq.RETRY_TTL_SEC = 1.0
            oq.RETRY_MAX_ATTEMPTS = 1

            mkt = FakeMkt(price=100.0)
            mkt.order_by_client_id = None
            stats = worker.process_once(mkt, now=100000.0)

            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(stats["expired"], 0)
            self.assertEqual(stats["quarantined"], 1)
            self.assertEqual(oq.get(record_id)["attempts"], 10)
            self.assertEqual(len(self.alerts), 1)

    def test_producer_claim_recovery_and_quarantine(self):
        with self.subTest("expired_kraken_producer_claim_quarantined"):
            oq.rewrite([])
            self.alerts.clear()
            worker._ALERTED_PRODUCER_QUARANTINES.clear()
            client = SimpleNamespace(
                calls=[],
                add_order=lambda *args, **kwargs: (_ for _ in ()).throw(
                    AssertionError("an expired Kraken producer claim must not submit")
                ),
            )
            provider = KrakenProvider(client=client)
            market = MarketApi([provider])
            claimed = oq.enqueue_claimed(
                "HYPEUSD", "BUY", 2.5, {}, requested_price=80.0, ref_price=79.5,
                provider_name="Kraken", now=1000.0, lease_sec=301.0)

            with patch.object(
                    oq, "producer_claim_owner_state", return_value="dead"):
                stats = worker.process_once(market, now=1400.0)

            self.assertIsNotNone(claimed)
            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["quarantined"], 1)
            self.assertEqual(client.calls, [])
            record = oq.get(claimed["id"])
            self.assertEqual(record["submission_state"], "producer_claimed")
            self.assertEqual(record["attempts"], 0)
            self.assertEqual(len(self.alerts), 1)
            alert_body = self.alerts[0]["body"]
            self.assertIn("Order: BUY 2.5 HYPE (HYPEUSD · KRAKEN) @ $80 (ref $79.5) | Value: ~$200.00 USD", alert_body)
            self.assertIn("Time: Created:", alert_body)
            self.assertIn("Lease expired:", alert_body)
            self.assertIn(claimed["place_kwargs"]["client_order_id"], alert_body)
            self.assertIn("The producer is no longer alive and this provider cannot", alert_body)

        with self.subTest("active_producer_lease_not_stolen"):
            oq.rewrite([])
            claimed = oq.enqueue_claimed(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                provider_name="Binance", now=1000.0, lease_sec=301.0)
            mkt = FakeMkt(price=100.0)

            stats = worker.process_once(mkt, now=1100.0)

            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["quarantined"], 0)
            self.assertEqual(mkt.lookup_calls, [])
            self.assertEqual(mkt.calls, [])
            durable = oq.get(claimed["id"])
            self.assertEqual(durable["claim_token"], claimed["claim_token"])
            self.assertEqual(durable["producer_pid"], os.getpid())

        with self.subTest("expired_live_producer_recovers_acceptance"):
            oq.rewrite([])
            claimed = oq.enqueue_claimed(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                provider_name="Binance", now=1000.0, lease_sec=301.0)
            accepted_order = {
                "orderId": 88,
                "status": "NEW",
                "clientOrderId": claimed["place_kwargs"]["client_order_id"],
            }
            with patch.object(
                    oq, "_write_nolock",
                    side_effect=OSError("accepted state write failed")):
                with self.assertRaisesRegex(
                        OSError, "accepted state write failed"):
                    oq.complete_claim(
                        claimed, "accepted", now=1001.0,
                        order=accepted_order, provider_name="Binance")

            mkt = FakeMkt(price=100.0, lookup_result=accepted_order)
            stats = worker.process_once(mkt, now=1302.0)

            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["succeeded"], 1)
            self.assertEqual(stats["reconciled"], 1)
            self.assertEqual(stats["quarantined"], 0)
            self.assertEqual(len(mkt.lookup_calls), 1)
            self.assertEqual(mkt.calls, [])
            durable = oq.get(claimed["id"])
            self.assertEqual(durable["lifecycle"], "accepted")
            self.assertEqual(durable["order_id"], "88")
            self.assertNotIn("claim_token", durable)

        with self.subTest("expired_live_producer_absence_or_outage"):
            for lookup_error in (False, True):
                with self.subTest(lookup_error=lookup_error):
                    oq.rewrite([])
                    self.alerts.clear()
                    worker._ALERTED_PRODUCER_QUARANTINES.clear()
                    claimed = oq.enqueue_claimed(
                        "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                        provider_name="Binance", now=1000.0, lease_sec=301.0)
                    mkt = FakeMkt(
                        price=100.0,
                        lookup_error="lookup outage" if lookup_error else None,
                    )

                    first = worker.process_once(mkt, now=1302.0)
                    second = worker.process_once(mkt, now=1303.0)

                    self.assertEqual(first["attempted"], 0)
                    self.assertEqual(first["quarantined"], 1)
                    self.assertEqual(second["attempted"], 0)
                    self.assertEqual(second["quarantined"], 1)
                    self.assertEqual(len(mkt.lookup_calls), 2)
                    self.assertEqual(mkt.calls, [])
                    self.assertEqual(len(self.alerts), 1)
                    durable = oq.get(claimed["id"])
                    self.assertEqual(
                        durable["claim_token"], claimed["claim_token"])
                    self.assertEqual(
                        durable["claim_revision"], claimed["claim_revision"])
                    self.assertEqual(
                        durable["submission_state"], "producer_claimed")
                    self.assertEqual(durable["attempts"], 0)

        with self.subTest("dead_or_reused_producer_identity"):
            existing_72 = lambda cid: {
                "orderId": 72,
                "status": "NEW",
                "clientOrderId": cid,
            }

            for owner_state in ("dead", "mismatched"):
                with self.subTest(owner_state=owner_state):
                    oq.rewrite([])
                    claimed = oq.enqueue_claimed(
                        "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                        provider_name="Binance", now=1000.0, lease_sec=301.0)
                    mkt = FakeMkt(price=100.0, lookup_result=existing_72)

                    with patch.object(
                            oq, "producer_claim_owner_state",
                            return_value=owner_state):
                        stats = worker.process_once(mkt, now=1400.0)

                    self.assertEqual(stats["attempted"], 0)
                    self.assertEqual(stats["reconciled"], 1)
                    self.assertEqual(len(mkt.lookup_calls), 1)
                    self.assertEqual(mkt.calls, [])
                    self.assertEqual(
                        oq.get(claimed["id"])["lifecycle"], "accepted")

        with self.subTest("unknown_producer_identity_quarantined"):
            oq.rewrite([])
            claimed = oq.enqueue_claimed(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                provider_name="Binance", now=1000.0, lease_sec=301.0)
            mkt = FakeMkt(price=100.0, lookup_result=existing_72)

            with patch.object(
                    oq, "producer_claim_owner_state",
                    return_value="unknown"):
                stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["quarantined"], 1)
            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["reconciled"], 0)
            self.assertEqual(len(mkt.lookup_calls), 0)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(
                oq.get(claimed["id"])["submission_state"], "producer_claimed")

        with self.subTest("crash_after_begin_submit"):
            oq.rewrite([])
            record_id = oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="profit_guard", now=1000.0)
            claimed = oq.claim([record_id], now=1400.0)[0]
            dispatched = oq.begin_claimed_submit(claimed, now=1400.0)

            mkt = FakeMkt(
                price=100.0,
                lookup_result=lambda cid: {
                    "orderId": 73,
                    "status": "NEW",
                    "clientOrderId": cid,
                },
            )
            with patch.object(
                    oq, "producer_claim_owner_state", return_value="dead"):
                stats = worker.process_once(mkt, now=1600.0)

            self.assertIsNotNone(dispatched)
            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["reconciled"], 1)
            self.assertEqual(len(mkt.lookup_calls), 1)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(oq.get(record_id)["order_id"], "73")

    def test_operator_horizon_quarantine_and_boundary_checks(self):
        with self.subTest("old_not_found_quarantined"):
            oq.rewrite([])
            record_id = oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="submit_ambiguous", provider_name="Binance",
                now=1000.0)
            mkt = FakeMkt(price=100.0)

            stats = worker.process_once(
                mkt, now=1000.0 + oq.RETRY_NOT_FOUND_MAX_AGE_SEC + 1.0)

            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["quarantined"], 1)
            self.assertEqual(len(mkt.lookup_calls), 1)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(oq.get(record_id)["attempts"], 0)

        with self.subTest("boundary_can_submit"):
            oq.rewrite([])
            prev_ttl = oq.RETRY_TTL_SEC
            oq.RETRY_TTL_SEC = oq.RETRY_NOT_FOUND_MAX_AGE_SEC + 60.0
            try:
                oq.enqueue(
                    "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                    failure_reason="submit_ambiguous", provider_name="Binance",
                    now=1000.0)
                mkt = FakeMkt(price=100.0)

                stats = worker.process_once(
                    mkt, now=1000.0 + oq.RETRY_NOT_FOUND_MAX_AGE_SEC)

                self.assertEqual(stats["attempted"], 1)
                self.assertEqual(stats["succeeded"], 1)
                self.assertEqual(len(mkt.lookup_calls), 1)
                self.assertEqual(len(mkt.calls), 1)
            finally:
                oq.RETRY_TTL_SEC = prev_ttl

        for horizon in (None, float("nan"), float("inf"), 0.0):
            with self.subTest(horizon=horizon):
                oq.rewrite([])
                record_id = oq.enqueue(
                    "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                    failure_reason="submit_ambiguous",
                    provider_name="Unbounded", now=1000.0)
                mkt = FakeMkt(
                    price=100.0,
                    reconcile_caps=SimpleNamespace(
                        lookup_by_client_order_id=True,
                        not_found_reliable_for_seconds=horizon,
                    ),
                )

                stats = worker.process_once(mkt, now=1400.0)

                self.assertEqual(stats["attempted"], 0)
                self.assertEqual(stats["quarantined"], 1)
                self.assertEqual(len(mkt.lookup_calls), 1)
                self.assertEqual(mkt.calls, [])
                self.assertEqual(oq.get(record_id)["attempts"], 0)

        with self.subTest("diagnostic_alert_differentiates_missing_horizon_from_expired_horizon"):
            worker._ALERTED_RECONCILIATION_QUARANTINES.clear()
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="submit_ambiguous",
                provider_name="Unbounded", now=1000.0)
            mkt_missing = FakeMkt(
                price=100.0,
                reconcile_caps=SimpleNamespace(
                    lookup_by_client_order_id=True,
                    not_found_reliable_for_seconds=None,
                ),
            )
            alerts_captured = []
            with patch("order_retry_worker.alert.notify", side_effect=lambda **kw: alerts_captured.append(kw)):
                worker.process_once(mkt_missing, now=1400.0)
            self.assertTrue(any("does not declare a reliable reconciliation interval" in a.get("body", "") for a in alerts_captured))
            self.assertFalse(any("older than the bounded interval" in a.get("body", "") for a in alerts_captured))

            worker._ALERTED_RECONCILIATION_QUARANTINES.clear()
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="submit_ambiguous",
                provider_name="Bounded", now=1000.0)
            mkt_bounded = FakeMkt(
                price=100.0,
                reconcile_caps=SimpleNamespace(
                    lookup_by_client_order_id=True,
                    not_found_reliable_for_seconds=100.0,
                ),
            )
            alerts_captured.clear()
            with patch("order_retry_worker.alert.notify", side_effect=lambda **kw: alerts_captured.append(kw)):
                worker.process_once(mkt_bounded, now=1400.0)  # 400 sec old > 100.0 sec horizon
            self.assertTrue(any("older than the bounded interval" in a.get("body", "") for a in alerts_captured))

    def test_terminal_refusals_and_expiry_cleanup(self):
        with self.subTest("expiry_cleanup_preserves_refreshed_revision"):
            oq.rewrite([])
            prev_ttl = oq.RETRY_TTL_SEC
            oq.RETRY_TTL_SEC = 1.0
            try:
                record_id = oq.enqueue(
                    "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                    failure_reason="profit_guard", now=1000.0)
                original_discard = oq.discard_expired

                def refresh_before_cleanup(snapshots, now):
                    oq.enqueue(
                        "BTCUSDC", "BUY", 2.0, {}, requested_price=99.0,
                        failure_reason="profit_guard", now=1400.0)
                    return original_discard(snapshots, now)

                with patch.object(
                        oq, "discard_expired", side_effect=refresh_before_cleanup):
                    stats = worker.process_once(FakeMkt(), now=1400.0)

                durable = oq.get(record_id)
                self.assertEqual(stats["expired"], 0)
                self.assertIsNotNone(durable)
                self.assertEqual(durable["revision"], 1)
                self.assertEqual(durable["qty"], 2.0)
            finally:
                oq.RETRY_TTL_SEC = prev_ttl

        with self.subTest("execution_disabled_is_terminal"):
            oq.rewrite([])
            oq.enqueue(
                "DRYUSD", "BUY", 1.0, {}, requested_price=100.0,
                provider_name="Dry", now=1000.0)

            market = FakeMkt(price=100.0, refuse_reason="execution_disabled")
            stats = worker.process_once(market, now=1400.0)

            self.assertEqual(stats["attempted"], 1)
            self.assertEqual(stats["terminal_failed"], 1)
            self.assertEqual(len(market.calls), 1)
            self.assertEqual(oq.load_all(), [])

        for refusal_reason in (
                "below_min_notional",
                "binance_filter_refused:quantity below lot size"):
            with self.subTest(refusal_reason=refusal_reason):
                oq.rewrite([])
                oq.enqueue(
                    "BTCUSDC", "BUY", 0.01, {}, requested_price=100.0,
                    failure_reason="profit_guard", now=1000.0)

                market = FakeMkt(price=100.0, refuse_reason=refusal_reason)
                stats = worker.process_once(market, now=1400.0)

                self.assertEqual(stats["attempted"], 1)
                self.assertEqual(stats["terminal_failed"], 1)
                self.assertEqual(len(market.calls), 1)
                self.assertEqual(oq.load_all(), [])

    def test_client_order_reconciliation_semantics(self):
        with self.subTest("confirmed_absence_allows_one_submit"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="submit_ambiguous", now=1000.0)
            mkt = FakeMkt(price=100.0)

            stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["attempted"], 1)
            self.assertEqual(len(mkt.lookup_calls), 1)
            self.assertEqual(len(mkt.calls), 1)
            self.assertEqual(oq.load_all()[0]["lifecycle"], "accepted")

        with self.subTest("known_refusal_can_retry_without_lookup"):
            oq.rewrite([])
            oq.enqueue(
                "AAPLUSD", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="profit_guard",
                provider_name="T212", now=1000.0)

            mkt = FakeMkt(price=100.0)
            mkt.order_by_client_id = None
            stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["attempted"], 1)
            self.assertEqual(len(mkt.calls), 1)
            self.assertEqual(
                mkt.calls[0]["kw"]["provider_name"], "T212")

        with self.subTest("existing_order_reconciled_without_resubmit"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)

            mkt = FakeMkt(
                price=100.0,
                lookup_result=lambda cid: {"orderId": 77, "status": "FILLED", "clientOrderId": cid},
            )
            stats = worker.process_once(mkt, now=1400.0)
            self.assertEqual(stats["reconciled"], 1)
            self.assertEqual(stats["succeeded"], 1)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(oq.load_all()[0]["order_id"], "77")

        with self.subTest("reconciliation_ignores_unfavorable_price"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                failure_reason="submit_ambiguous", now=1000.0)

            mkt = FakeMkt(
                price=1000.0,
                price_error="price must not gate reconciliation of an existing order",
                lookup_result=lambda client_order_id: {
                    "orderId": 77,
                    "status": "NEW",
                    "clientOrderId": client_order_id,
                },
            )
            stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(stats["reconciled"], 1)
            self.assertEqual(mkt.calls, [])
            self.assertEqual(oq.load_all()[0]["lifecycle"], "accepted")

        with self.subTest("ambiguous_submit_reconciled_after_loss"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            lookups = []
            mkt = FakeMkt(
                price=100.0,
                succeed=False,
                lookup_result=lambda client_order_id: (
                    lookups.append(1)
                    or (None if len(lookups) == 1 else {"orderId": 88, "status": "NEW", "clientOrderId": client_order_id})
                ),
            )
            stats = worker.process_once(mkt, now=1400.0)
            self.assertEqual(len(mkt.calls), 1)
            self.assertEqual(stats["reconciled"], 1)
            self.assertEqual(oq.load_all()[0]["order_id"], "88")

    def test_order_status_progression_and_error_handling(self):
        with self.subTest("open_partial_observed_without_resubmit"):
            oq.rewrite([])
            rid = oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            oq.complete_claim(
                oq.claim([rid], now=1100.0)[0], "accepted",
                order={"orderId": 41, "status": "NEW"}, now=1100.0)
            mkt = FakeMkt(price=100.0)
            mkt.status = OrderStatus(
                "open", 0.4, 39.5, 0.02, "PARTIALLY_FILLED")

            stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["observed"], 1)
            self.assertEqual(mkt.calls, [])
            rec = oq.load_all()[0]
            self.assertEqual(rec["lifecycle"], "accepted")
            self.assertEqual(rec["filled_qty"], 0.4)
            self.assertEqual(rec["last_status"], "open")

        with self.subTest("expired_partial_retries_remainder"):
            oq.rewrite([])
            rid = oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            first_cid = oq.get(rid)["place_kwargs"]["client_order_id"]
            oq.complete_claim(
                oq.claim([rid], now=1100.0)[0], "accepted",
                order={"orderId": 42, "status": "NEW"}, now=1100.0)
            mkt = FakeMkt(price=99.0)
            mkt.status = OrderStatus("expired", 0.4, 39.5, 0.02, "EXPIRED")

            stats = worker.process_once(mkt, now=1400.0)

            self.assertEqual(stats["terminal_retried"], 1)
            self.assertEqual(mkt.calls, [])
            rec = oq.load_all()[0]
            self.assertEqual(rec["lifecycle"], "submit_pending")
            self.assertAlmostEqual(rec["qty"], 0.6)
            self.assertEqual(rec["delivered_qty"], 0.4)
            self.assertEqual(rec["revision"], 1)
            self.assertNotEqual(rec["place_kwargs"]["client_order_id"], first_cid)
            self.assertEqual(rec["order_history"][-1]["venue_status"], "EXPIRED")

            retried = worker.process_once(mkt, now=1700.0)
            self.assertEqual(retried["attempted"], 1)
            self.assertEqual(mkt.calls[0]["qty"], 0.6)

        with self.subTest("rejected_retried_but_canceled_is_not"):
            oq.rewrite([])
            rejected_id = oq.enqueue(
                "BTCUSDC", "SELL", 2.0, {}, requested_price=100.0, now=1000.0)
            oq.complete_claim(
                oq.claim([rejected_id], now=1100.0)[0], "accepted",
                order={"orderId": 50, "status": "NEW"}, now=1100.0)
            mkt = FakeMkt(price=101.0)
            mkt.status = OrderStatus("canceled", 0.0, 0.0, 0.0, "REJECTED")

            stats = worker.process_once(mkt, now=1400.0)
            self.assertEqual(stats["terminal_retried"], 1)
            self.assertEqual(oq.load_all()[0]["lifecycle"], "submit_pending")

            # A separate intentional cancel is terminal and removed without submit.
            oq.rewrite([])
            canceled_id = oq.enqueue(
                "BTCUSDC", "SELL", 2.0, {}, requested_price=100.0, now=2000.0)
            oq.complete_claim(
                oq.claim([canceled_id], now=2100.0)[0], "accepted",
                order={"orderId": 51, "status": "NEW"}, now=2100.0)
            mkt.status = OrderStatus("canceled", 0.5, 50.0, 0.02, "CANCELED")
            alerts = []
            original_notify = worker.alert.notify
            worker.alert.notify = lambda **kwargs: alerts.append(kwargs)
            try:
                canceled = worker.process_once(mkt, now=2400.0)
            finally:
                worker.alert.notify = original_notify

            self.assertEqual(canceled["terminal_failed"], 1)
            self.assertEqual(oq.load_all(), [])
            self.assertEqual(len(mkt.calls), 0)
            self.assertEqual(len(alerts), 1)

        with self.subTest("status_error_rate_limited"):
            oq.rewrite([])
            rid = oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            oq.complete_claim(
                oq.claim([rid], now=1100.0)[0], "accepted",
                order={"orderId": 60}, now=1100.0)

            mkt = FakeMkt(status_error="venue unavailable")
            audit_events = []
            orig_audit = worker._audit_event
            worker._audit_event = lambda rec, ev, **kw: (audit_events.append((ev, kw)), orig_audit(rec, ev, **kw))[1]
            try:
                first = worker.process_once(mkt, now=1400.0)
                second = worker.process_once(mkt, now=1500.0)
                third = worker.process_once(mkt, now=1800.0)
            finally:
                worker._audit_event = orig_audit

            self.assertEqual(first["observed"], 1)
            self.assertEqual(second["observed"], 0)
            self.assertEqual(third["observed"], 1)
            self.assertEqual(len(mkt.status_calls), 2)
            self.assertEqual([ev for ev, _ in audit_events if ev == "status_error"], ["status_error"])
            self.assertIn("venue unavailable", oq.load_all()[0]["status_error"])

    def test_failure_reenqueue_and_corruption_handling(self):
        with self.subTest("failure_reenqueues_preserving_age"):
            oq.rewrite([])
            oq.enqueue("BTCUSDC", "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            mkt = FakeMkt(price=100.0, succeed=False)
            worker.process_once(mkt, now=1000.0 + 400)
            q = oq.load_all()
            self.assertEqual(len(q), 1)
            self.assertEqual(q[0]["created_ts"], 1000.0)
            self.assertEqual(q[0]["attempts"], 1)

        with self.subTest("corrupt_queue_aborts"):
            oq.rewrite([])
            oq.enqueue(
                "BTCUSDC", "BUY", 1.0, {}, requested_price=100.0,
                now=1000.0)
            with open(oq.QUEUE_FILE, "ab") as queue_file:
                queue_file.write(b"{broken json\n")
            with open(oq.QUEUE_FILE, "rb") as queue_file:
                before = queue_file.read()
            mkt = FakeMkt(price=100.0)

            with self.assertRaises(oq.RetryQueueCorruptionError):
                worker.process_once(mkt, now=1400.0)

            self.assertEqual(mkt.calls, [])
            self.assertEqual(mkt.lookup_calls, [])
            self.assertEqual(mkt.status_calls, [])
            with open(oq.QUEUE_FILE, "rb") as queue_file:
                self.assertEqual(queue_file.read(), before)

        with self.subTest("corruption_alerts_once"):
            worker._ALERTED_QUEUE_CORRUPTIONS.clear()
            alerts = []
            original_notify = worker.alert.notify
            worker.alert.notify = lambda **kwargs: alerts.append(kwargs)
            first = oq.RetryQueueCorruptionError(
                oq.QUEUE_FILE, 2, "{bad\n", "bad JSON")
            same = oq.RetryQueueCorruptionError(
                oq.QUEUE_FILE, 2, "{bad\n", "bad JSON")
            distinct = oq.RetryQueueCorruptionError(
                oq.QUEUE_FILE, 3, "{other\n", "bad JSON")
            try:
                self.assertTrue(worker._alert_queue_corruption(first))
                self.assertFalse(worker._alert_queue_corruption(same))
                self.assertTrue(worker._alert_queue_corruption(distinct))
            finally:
                worker.alert.notify = original_notify
                worker._ALERTED_QUEUE_CORRUPTIONS.clear()
            self.assertEqual(len(alerts), 2)

    def test_age_staged_retry_progression(self):
        # Total TTL is 302,400s (3.5 days / 84h).
        # Stage 1: progress < 0.50 (e.g. at 20h) -> standard profit margin, no math_reference bypass.
        # Stage 2: 0.50 <= progress < 0.75 (e.g. at 50h) -> a BUY gets profit_margin=0.15, wait_for_trend=True.
        # Stage 3: progress >= 0.75 (e.g. at 70h) -> the same for a BUY.
        # A SELL has no stages: it clears the full margin until it expires (owner's rule, 31 Dec 2026).
        prev_ttl = oq.RETRY_TTL_SEC
        oq.RETRY_TTL_SEC = 302400.0
        try:
            t0 = 10000.0

            # 1. Fresh (Stage 1): 20 hours in (progress ~ 0.238 < 0.50)
            oq.rewrite([])
            oq.enqueue("TAOUSDC", "SELL", 1.0, {"bypass_guards": ["GO1"]}, requested_price=500.0, now=t0)
            mkt1 = FakeMkt(price=500.0, succeed=True)
            t_stage1 = t0 + 20 * 3600.0
            stats1 = worker.process_once(mkt1, now=t_stage1)
            self.assertEqual(stats1["succeeded"], 1)
            self.assertEqual(len(mkt1.calls), 1)
            kw1 = mkt1.calls[0]["kw"]
            self.assertNotIn("profit_margin", kw1)
            self.assertEqual(kw1.get("bypass_guards"), ["GO1"])
            self.assertFalse(kw1.get("allow_math_reference_sell", False))
            self.assertTrue(kw1.get("wait_for_trend"))

            # 2. Breakeven (Stage 2): 50 hours in (progress ~ 0.595, in [0.50, 0.75))
            oq.rewrite([])
            oq.enqueue("TAOUSDC", "BUY", 1.0, {"bypass_guards": ["GO1"]}, requested_price=500.0, now=t0)
            mkt2 = FakeMkt(price=500.0, succeed=True)
            t_stage2 = t0 + 50 * 3600.0
            stats2 = worker.process_once(mkt2, now=t_stage2)
            self.assertEqual(stats2["succeeded"], 1)
            self.assertEqual(len(mkt2.calls), 1)
            kw2 = mkt2.calls[0]["kw"]
            self.assertEqual(kw2.get("profit_margin"), 0.15)
            self.assertEqual(kw2.get("bypass_guards"), ["GO1"])
            self.assertFalse(kw2.get("allow_math_reference_sell", False))
            self.assertTrue(kw2.get("wait_for_trend"))

            # 3. Salvage (Stage 3): 70 hours in (progress ~ 0.833 >= 0.75)
            # Lowers profit_margin to 0.15 WITHOUT silently bypassing G_PROF/math_reference.
            oq.rewrite([])
            oq.enqueue("TAOUSDC", "BUY", 1.0, {"bypass_guards": ["GO1"], "profit_margin": None}, requested_price=500.0, now=t0)
            mkt3 = FakeMkt(price=500.0, succeed=True)
            t_stage3 = t0 + 70 * 3600.0
            stats3 = worker.process_once(mkt3, now=t_stage3)
            self.assertEqual(stats3["succeeded"], 1)
            self.assertEqual(len(mkt3.calls), 1)
            kw3 = mkt3.calls[0]["kw"]
            self.assertNotIn("G_PROF", kw3.get("bypass_guards", []))
            self.assertNotIn("math_reference", kw3.get("bypass_guards", []))
            self.assertFalse(kw3.get("allow_math_reference_sell", False))
            self.assertEqual(kw3.get("profit_margin"), 0.15)
            # Crucial requirement: wait_for_trend MUST REMAIN TRUE!
            self.assertTrue(kw3.get("wait_for_trend"))

            # 3a. A SELL as old keeps the margin of its venue and symbol: no margin of its own reaches the gate.
            for age_h in (50, 70, 83):
                oq.rewrite([])
                oq.enqueue("TAOUSDC", "SELL", 1.0, {"bypass_guards": ["GO1"]}, requested_price=500.0, now=t0)
                mkt3a = FakeMkt(price=500.0, succeed=True)
                worker.process_once(mkt3a, now=t0 + age_h * 3600.0)
                self.assertEqual(len(mkt3a.calls), 1)
                self.assertNotIn("profit_margin", mkt3a.calls[0]["kw"])
                self.assertEqual(mkt3a.calls[0]["kw"].get("bypass_guards"), ["GO1"])

            # 3b. monitor_order_replace already preflighted G_PROF so it preserves G_PROF/math_reference bypass
            oq.rewrite([])
            oq.enqueue(
                "TAOUSDC", "SELL", 1.0,
                {"bypass_guards": ["GO1"], "kind": "monitor_order_replace"},
                requested_price=500.0, kind="monitor_order_replace", now=t0,
            )
            mkt3b = FakeMkt(price=500.0, succeed=True)
            stats3b = worker.process_once(mkt3b, now=t0 + 600.0)
            self.assertEqual(stats3b["succeeded"], 1)
            kw3b = mkt3b.calls[0]["kw"]
            self.assertIn("G_PROF", kw3b.get("bypass_guards", []))
            self.assertIn("math_reference", kw3b.get("bypass_guards", []))
            self.assertIn("intelligence", kw3b.get("bypass_guards", []))
            self.assertIn("llm", kw3b.get("bypass_guards", []))
            self.assertIn("daily_limit", kw3b.get("bypass_guards", []))
            self.assertTrue(kw3b.get("allow_math_reference_sell"))

            # 4. Non-failure deferral (e.g. trend_deferred / GT_S) must NOT consume age_progress
            # or prematurely trigger Stage 2 breakeven / Stage 3 salvage before active TTL starts.
            oq.rewrite([])
            oq.enqueue(
                "TAOUSDC", "SELL", 1.0,
                {"bypass_guards": ["GO1"], "profit_margin": None},
                requested_price=500.0, now=t0,
                failure_reason="trend_deferred",
            )
            mkt4 = FakeMkt(price=500.0, succeed=True)
            t_deferred = t0 + 70 * 3600.0
            stats4 = worker.process_once(mkt4, now=t_deferred)
            self.assertEqual(stats4["succeeded"], 1)
            self.assertEqual(len(mkt4.calls), 1)
            kw4 = mkt4.calls[0]["kw"]
            self.assertNotIn("math_reference", kw4.get("bypass_guards", []))
            self.assertFalse(kw4.get("allow_math_reference_sell", False))
            self.assertIsNone(kw4.get("profit_margin"))
            self.assertTrue(kw4.get("wait_for_trend"))
        finally:
            oq.RETRY_TTL_SEC = prev_ttl

    def test_import_rejects_unsafe_worker_poll_interval(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        base_env = os.environ.copy()
        base_env.update({
            "RETRY_ENABLED": "true",
            "RETRY_INTERVAL_SEC": "300",
            "RETRY_TTL_SEC": "86400",
            "RETRY_MAX_ATTEMPTS": "0",
            "RETRY_PRICE_TOL": "0.002",
            "RETRY_DEDUP": "false",
            "RETRY_MAX_QUEUE": "500",
            "RETRY_CLAIM_LEASE_SEC": "120",
            "RETRY_NOT_FOUND_MAX_AGE_SEC": "2592000",
        })
        for value in ("0", "nan", "inf"):
            with self.subTest(value=value):
                env = base_env.copy()
                env["RETRY_WORKER_POLL_SEC"] = value
                completed = subprocess.run(
                    [sys.executable, "-c", "import order_retry_worker"],
                    cwd=root, env=env, capture_output=True, text=True,
                    check=False)

                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(
                    "RETRY_WORKER_POLL_SEC",
                    completed.stdout + completed.stderr)

    def test_quarantine_alerts_persist_across_worker_restarts(self):
        """Quarantine alert fingerprints are persisted to disk so a worker restart
        does not re-send duplicate alerts for the same quarantined record."""
        rec = {
            "id": "quarantine-test-1",
            "revision": 2,
            "provider_name": "binance",
            "side": "SELL",
            "symbol": "BTCUSDC",
            "qty": 0.1,
            "requested_price": 75000.0,
            "created_ts": 1000.0,
            "last_failure_reason": "submit_ambiguous",
        }
        self.assertTrue(worker._alert_producer_quarantine(rec, reason="lookup_unavailable"))
        self.assertTrue(worker._alert_reconciliation_quarantine(rec, reason="lookup_unavailable"))
        self.assertEqual(len(self.alerts), 2)

        # Simulate process restart by replacing the in-memory sets with fresh instances
        worker._ALERTED_PRODUCER_QUARANTINES = worker._PersistentQuarantineSet("producer")
        worker._ALERTED_RECONCILIATION_QUARANTINES = worker._PersistentQuarantineSet("reconciliation")

        self.assertFalse(worker._alert_producer_quarantine(rec, reason="lookup_unavailable"))
        self.assertFalse(worker._alert_reconciliation_quarantine(rec, reason="lookup_unavailable"))
        self.assertEqual(len(self.alerts), 2, "Restarted worker must not re-alert on already persisted quarantine")

    def test_giveup_alert_formats_custom_record_ttl(self):
        rec = {
            "id": "custom-ttl-1",
            "provider_name": "binance",
            "side": "BUY",
            "symbol": "BTCUSDC",
            "qty": 0.01,
            "requested_price": 70000.0,
            "created_ts": 1000.0,
            "ttl_started_ts": 1000.0,
            "ttl_sec": 900.0,
            "attempts": 2,
            "last_failure_reason": "guard_blocked",
            "place_kwargs": {"client_order_id": "AI_intent_1793650000_buy_btcusdc"},
        }
        worker._alert_giveups([rec], now=2000.0)
        self.assertEqual(len(self.alerts), 1)
        self.assertIn("[ai_executor]", self.alerts[0]["title"])
        self.assertIn("(BINANCE · ai_executor)", self.alerts[0]["body"])
        self.assertIn("TTL: 15m", self.alerts[0]["body"])
        ctx = worker._format_record_context(rec)
        self.assertIn("(BTCUSDC · BINANCE · ai_executor)", ctx)

    def test_cross_venue_display_assets_and_provider_label_normalization(self):

        self.assertEqual(split_symbol_assets("SPCXx.T"), ("SPCX", "USD"))
        self.assertEqual(split_symbol_assets("SPCXx.T/EUR"), ("SPCX", "EUR"))
        self.assertEqual(worker._resolve_display_assets("BTCUSDC"), ("BTC", "USDC"))
        self.assertEqual(worker._resolve_display_assets("TAOUSDT"), ("TAO", "USDT"))
        self.assertEqual(worker._resolve_display_assets("XXBTZUSD"), ("XBT", "USD"))
        self.assertEqual(worker._resolve_display_assets("SPCXx.T"), ("SPCX", "USD"))
        self.assertEqual(worker._resolve_display_assets("SPCX_US_EQ"), ("SPCX", "USD"))
        self.assertEqual(worker._resolve_display_assets(True), ("?", "USD"))
        self.assertEqual(_resolve_provider_label(source="krk"), "Kraken")
        self.assertEqual(_resolve_provider_label(source="trading212"), "T212")
        self.assertEqual(_resolve_provider_label(source="hl"), "Hyperliquid")
        self.assertEqual(_resolve_provider_label(source="bin"), "Binance")

    def test_resolve_accepted_order_audits_terminal_cancel_and_reconciliation_deferred_dedupes(self):

        audit_events = []
        with patch.object(worker._AUDIT, "record", side_effect=lambda ev, **kw: audit_events.append((ev, kw))):
            rec = oq.enqueue_claimed(
                "BTCUSDC",
                "BUY",
                0.01,
                {"client_order_id": "AI_ttl_cancel_1"},
                requested_price=70000.0,
                provider_name="binance",
                intent_id="intent_test_ttl_cancel",
                kind="LIMIT",
                now=1000.0,
            )
            oq.complete_claim(
                rec,
                "accepted",
                order={"orderId": "10695093717", "status": "NEW", "origQty": "0.01"},
                provider_name="binance",
                now=1001.0,
            )
            with patch("providers.execution_audit.ExecutionAudit.record", side_effect=lambda ev, **kw: audit_events.append((ev, kw))):
                self.assertTrue(oq.resolve_accepted_order("BTCUSDC", "10695093717"))
            self.assertEqual(len(audit_events), 1)
            ev_name, ev_kw = audit_events[0]
            self.assertEqual(ev_name, "order_terminal")
            self.assertEqual(ev_kw["intent_id"], "intent_test_ttl_cancel")
            self.assertEqual(ev_kw["order_id"], "10695093717")
            self.assertEqual(ev_kw["status"], "canceled")
            self.assertEqual(ev_kw["venue_status"], "CANCELED")

            # Now verify reconciliation_deferred is audited only once across repeated worker passes
            audit_events.clear()
            ambig = oq.enqueue_claimed(
                "HYPEUSD",
                "SELL",
                1.0,
                {"client_order_id": "33f77eb2dc47451cbd1d08098796b329"},
                requested_price=29.5,
                provider_name="kraken",
                intent_id="intent_ambig_1",
                kind="LIMIT",
                now=1000.0,
            )
            oq.complete_claim(
                ambig,
                "failure",
                failure_reason="EOrder:Insufficient funds",
                submission_state="unknown",
                now=1001.0,
            )

            worker.process_once(SimpleNamespace(), now=2000.0)
            worker.process_once(SimpleNamespace(), now=2600.0)
            deferred_events = [e for e in audit_events if e[0] == "reconciliation_deferred"]
            self.assertEqual(len(deferred_events), 1)

    def test_repeated_pre_submit_refusals_do_not_duplicate_audit_events_and_retain_until_ttl(self):
        audit_events = []
        with patch.object(worker._AUDIT, "record", side_effect=lambda ev, **kw: audit_events.append((ev, kw))):
            rec_id = oq.enqueue(
                "HYPEUSD",
                "BUY",
                5.0,
                {"client_order_id": "22f77eb2dc47451cbd1d08098796b329"},
                requested_price=80.0,
                ref_price=80.0,
                failure_reason="insufficient_funds",
                provider_name="kraken",
                intent_id="intent_wait_funds_1",
                kind="LIMIT",
                now=1000.0,
                ttl_sec=3600.0,
            )

            mkt = FakeMkt(price=80.0, refuse_reason="insufficient_funds")
            # First retry transitions submission_state to "refused" with reason="insufficient_funds" -> audited once
            res1 = worker.process_once(mkt, now=1400.0)
            self.assertEqual(res1["remaining"], 1)
            self.assertEqual([e[0] for e in audit_events], ["submit_requested", "submit_refused"])

            # Subsequent retries with the same pre-submit refusal reason keep the record until TTL without audit spam
            audit_events.clear()
            res2 = worker.process_once(mkt, now=1800.0)
            res3 = worker.process_once(mkt, now=2200.0)
            self.assertEqual(res2["remaining"], 1)
            self.assertEqual(res3["remaining"], 1)
            self.assertEqual(audit_events, [])

            # Once funds appear before TTL, order is accepted and audited
            res4 = worker.process_once(
                FakeMkt(price=80.0, succeed=True, order_id="OOK-FUNDED-1"), now=2600.0
            )
            self.assertEqual(res4["succeeded"], 1)
            self.assertEqual([e[0] for e in audit_events], ["submit_requested", "submit_accepted"])
            self.assertIsNotNone(oq.get(rec_id))

# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def test_order_retry_worker_preserves_wait_for_trend_false_for_kind_stop_enforces_iter6_s1(tmp_path, monkeypatch):
    """[ITER6 #1] order_retry_worker preserves wait_for_trend=False for kind='STOP', enforces True otherwise."""
    # 1. order_retry_worker preserves wait_for_trend=False for kind="STOP", enforces True otherwise
    q_file = str(tmp_path / "q.jsonl")
    l_file = str(tmp_path / "q.lock")
    monkeypatch.setattr(oq, "QUEUE_FILE", q_file)
    monkeypatch.setattr(oq, "LOCK_FILE", l_file)
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(oq, "RETRY_INTERVAL_SEC", 300.0)
    monkeypatch.setattr(oq, "RETRY_TTL_SEC", 86400.0)
    monkeypatch.setattr(worker.alert, "notify", lambda **kw: None)

    oq.rewrite([])
    oq.enqueue("TAOUSDC", "SELL", 1.0, {"wait_for_trend": False}, requested_price=100.0, kind="STOP", now=1000.0)
    mkt_stop = FakeMkt()
    worker.process_once(mkt_stop, now=1500.0)
    assert len(mkt_stop.calls) == 1
    assert mkt_stop.calls[0]["kw"]["wait_for_trend"] is False

    oq.rewrite([])
    oq.enqueue("TAOUSDC", "SELL", 1.0, {"wait_for_trend": False}, requested_price=100.0, kind="TP", now=1000.0)
    mkt_tp = FakeMkt()
    worker.process_once(mkt_tp, now=1500.0)
    assert len(mkt_tp.calls) == 1
    assert mkt_tp.calls[0]["kw"]["wait_for_trend"] is False

    oq.rewrite([])
    oq.enqueue("TAOUSDC", "BUY", 1.0, {}, requested_price=100.0, kind="TP", now=1000.0)
    mkt_default = FakeMkt()
    worker.process_once(mkt_default, now=1500.0)
    assert len(mkt_default.calls) == 1
    assert mkt_default.calls[0]["kw"]["wait_for_trend"] is True

def test__persistentquarantineset___contains___syncs_from_disk_across_restart_maintains_iter20_s2(tmp_path, monkeypatch):
    """[ITER20 #2] _PersistentQuarantineSet.__contains__ syncs from disk across restart & maintains .previous."""
    # 2. _PersistentQuarantineSet.__contains__ syncs from disk across restart & maintains .previous
    q_file = tmp_path / "order_retry_queue.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_file))
    pset1 = worker._PersistentQuarantineSet("terminal")
    pset1.add(("rec1", 0, "ord1", "canceled"))
    alerts_path = tmp_path / "order_retry_quarantine_alerts.json"
    assert alerts_path.exists()

    # Fresh instance simulating worker process restart checks `in` before any `.add()`
    pset2 = worker._PersistentQuarantineSet("terminal")
    assert ("rec1", 0, "ord1", "canceled") in pset2

    # Simulate mid-write crash where only .previous exists on disk
    stage_previous_generation(str(alerts_path))
    alerts_path.unlink()
    pset3 = worker._PersistentQuarantineSet("terminal")
    assert ("rec1", 0, "ord1", "canceled") in pset3

    # IncidentDigest.collect uses save_json_state and recovers when only .previous exists
    digest_path = tmp_path / "digest.json"
    digest = worker.IncidentDigest(str(digest_path), 300.0)
    ev = {
        "labels": {"symbol": "BTCUSDC", "side": "BUY", "reason": "active_ttl"},
        "quantity": 0.5,
        "sample_id": "s1",
    }
    due1 = digest.collect([ev], now=1000.0)
    assert len(due1) == 1
    due2 = digest.collect([ev], now=1010.0)
    assert due2 == []
    # Stage .previous and remove primary file -> collect([], now=1400.0) still recovers from .previous!
    stage_previous_generation(str(digest_path))
    digest_path.unlink()
    due3 = digest.collect([], now=1400.0)
    assert len(due3) == 1
    assert due3[0]["count"] == 1

def test_order_retry_worker_awaiting_cancel_with_nan_filled_qty_must_not_resolve_iter45_s2(monkeypatch, tmp_path):
    """[ITER45 #2] order_retry_worker: awaiting_cancel with NaN filled_qty must NOT resolve/delete the replacement record."""
    # 2. order_retry_worker: awaiting_cancel with NaN filled_qty must NOT resolve/delete the replacement record
    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q45.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q45.lock"))
    rid = oq.enqueue(
        "BTCUSDC",
        "SELL",
        1.0,
        lifecycle="awaiting_cancel",
        replaces_order_id="ORD-999",
        replaces_original_qty=1.0,
        now=1000.0,
        created_ts=1000.0,
    )
    assert rid is not None
    fake_mkt = SimpleNamespace(
        order_status=lambda sym, oid, provider_name=None: SimpleNamespace(
            status="canceled",
            venue_status="CANCELED",
            filled_qty=float("nan"),
            terminal=True,
        ),
    )
    worker.process_once(fake_mkt, now=2000.0)
    rec_after = oq.get(rid)
    assert rec_after is not None
    assert rec_after["lifecycle"] == "awaiting_cancel"
    assert rec_after.get("status_error") == "cancel_activation_failed"
    assert worker._format_ts(True) == "N/A"
    with pytest.raises(ValueError):
        worker.IncidentDigest(tmp_path / "dig.json", True)

def test_order_retry_worker__normalize_bypass_set_and_incidentdigest_boolean_missing_key_rejection_iter89_s1(tmp_path):
    """[ITER89 #1] order_retry_worker._normalize_bypass_set and IncidentDigest boolean/missing key rejection."""
    # 1. order_retry_worker._normalize_bypass_set and IncidentDigest boolean/missing key rejection
    assert worker._normalize_bypass_set(True) == set()
    assert worker._normalize_bypass_set([" G_PROF ", None, False, ""]) == {"G_PROF"}
    digest = worker.IncidentDigest(tmp_path / "digest.json", 60.0)
    with pytest.raises(ValueError, match="invalid notification digest event"):
        digest.collect([{"labels": {"a": "b"}, "quantity": True, "sample_id": "1"}], now=1000.0)

def test_order_retry_worker__format_record_context_incidentdigest_collect_validation_iter97_s3(tmp_path):
    """[ITER97 #3] order_retry_worker._format_record_context & IncidentDigest.collect validation."""
    # 3. order_retry_worker._format_record_context & IncidentDigest.collect validation
    ctx_str = worker._format_record_context(
        {"side": "BUY", "symbol": "BTCUSDC", "qty": True, "requested_price": True, "attempts": True}
    )
    assert "@ market" in ctx_str
    assert "(0 attempts" in ctx_str

    digest = worker.IncidentDigest(tmp_path / "digest.json", 60.0)
    with pytest.raises(ValueError, match="invalid notification digest event"):
        digest.collect([{"labels": {"symbol": "BTCUSDC"}, "quantity": 1.0}], now=1000.0)
    with pytest.raises(ValueError, match="invalid notification digest event"):
        digest.collect([{"labels": {"symbol": "BTCUSDC"}, "quantity": 1.0, "sample_id": "s1", "attempts": True}], now=1000.0)
    reports = digest.collect(
        [{"labels": {"symbol": "BTCUSDC"}, "quantity": 2.0, "sample_id": " s1 ", "attempts": None, "price": True}],
        now=1000.0,
    )
    assert len(reports) == 1
    assert reports[0]["sample_id"] == "s1"
    assert reports[0]["attempts"] == 0
    assert reports[0].get("last_price") is None

def test_order_retry_order_retry_worker_non_dict_bool_safety_iter104_s4():
    """[ITER104 #4] order_retry & order_retry_worker non-dict / bool safety."""
    # 4. order_retry & order_retry_worker non-dict / bool safety
    assert oq.complete_claim(None, "release") is False
    assert oq.activate_claimed_replacement(None, 1.0) is None
    ctx = worker._format_record_context({"side": True, "symbol": True, "provider_name": True, "last_failure_reason": True})
    assert "Order: ? 0 ? (? · ROUTED)" in ctx
    assert "reason=none" in ctx

def test_order_retry_worker__provider_name_and_incidentdigest_iter114_s1(tmp_path):
    """[ITER114 #1] order_retry_worker._provider_name and IncidentDigest."""
    # 1. order_retry_worker._provider_name and IncidentDigest
    assert worker._provider_name(SimpleNamespace(provider_name_for=lambda _s: None), {"symbol": "BTCUSDC", "provider_name": True}) is None
    assert worker._provider_name(SimpleNamespace(provider_name_for=lambda _s: "Binance"), {"symbol": "BTCUSDC", "provider_name": "   "}) == "Binance"
    with pytest.raises(ValueError):
        worker.IncidentDigest(tmp_path / "digest.json", None)
    digest = worker.IncidentDigest(tmp_path / "digest.json", 60.0)
    with pytest.raises(ValueError):
        digest.collect([], now=None)
    with pytest.raises(ValueError):
        digest.collect([], now="bad")


def test_incident_digest_unlinks_expired_state_and_idle_process_once_skips_reload(monkeypatch, tmp_path):
    """Expired IncidentDigest cooldowns remove state files for zero idle lock/disk I/O, and idle process_once avoids double queue reads."""
    digest_path = tmp_path / "order_retry_giveup_alerts.json"
    digest = worker.IncidentDigest(digest_path, 60.0)
    ev = {
        "labels": {"symbol": "BTCUSDC", "side": "SELL", "reason": "active_ttl"},
        "quantity": 0.25,
        "sample_id": "id-1",
    }
    due = digest.collect([ev], now=1000.0)
    assert len(due) == 1
    assert digest_path.exists()

    # Cooldown still active at now=1030 -> file retained
    assert digest.collect([], now=1030.0) == []
    assert digest_path.exists()

    # Cooldown expired at now=1061 -> empty groups unlinked cleanly
    assert digest.collect([], now=1061.0) == []
    assert not digest_path.exists()

    # Subsequent idle polls must not touch load_json_state at all
    def _forbid_load(*_a, **_kw):
        raise AssertionError("idle IncidentDigest.collect must not read disk after cleanup")

    monkeypatch.setattr(worker, "load_json_state", _forbid_load)
    assert digest.collect([], now=1070.0) == []

    # Idle process_once with a not-yet-due record computes remaining from snapshot without calling oq.load_all()
    q_path = tmp_path / "queue.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_path))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "queue.lock"))
    rid = oq.enqueue(
        "BTCUSDC",
        "BUY",
        0.1,
        {"client_order_id": "MT_idle_1"},
        now=2000.0,
        created_ts=2000.0,
        failure_reason="temp_net",
    )
    assert rid is not None
    rec = oq.get(rid)
    rec["last_attempt_ts"] = 2000.0
    rec["attempts"] = 1
    oq.rewrite([rec])

    def _forbid_load_all():
        raise AssertionError("idle process_once must not call oq.load_all() when no queue mutations occurred")

    monkeypatch.setattr(oq, "load_all", _forbid_load_all)
    stats = worker.process_once(FakeMkt(), now=2000.1)
    assert stats["attempted"] == 0
    assert stats["remaining"] == 1

    # Shared record_outbox_audit formats identical canonical audit envelope
    recorded = []
    fake_audit = SimpleNamespace(record=lambda event, **kw: recorded.append((event, kw)))
    oq.record_outbox_audit(
        fake_audit,
        {
            "id": "r42",
            "symbol": "ETHUSDC",
            "side": "SELL",
            "place_kwargs": {"kind": "stop_loss", "client_order_id": "MT_eth_42"},
            "order_id": "9001",
            "revision": 2,
        },
        "order_terminal",
        status="canceled",
    )
    assert recorded == [
        (
            "order_terminal",
            {
                "intent_id": "outbox-r42",
                "venue": "routed",
                "symbol": "ETHUSDC",
                "side": "sell",
                "kind": "stop_loss",
                "client_order_id": "MT_eth_42",
                "order_id": "9001",
                "revision": 2,
                "status": "canceled",
            },
        )
    ]


def test_awaiting_cancel_reconciles_native_replace_by_client_id_and_evicts_superseded_accepted(monkeypatch, tmp_path):
    """When native replace crashed mid-flight, awaiting_cancel reconciles new_cid via order_by_client_id and evicts the old accepted tracker without re-submitting."""
    q_path = tmp_path / "queue.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_path))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "queue.lock"))
    monkeypatch.setattr(worker._AUDIT, "directory", str(tmp_path))

    # 1. Seed the existing accepted tracker for the old order (orderId=101) and the crashed awaiting_cancel replacement.
    old_id = oq.enqueue("BTCUSDC", "SELL", 2.0, {"client_order_id": "TA_OR_old_0"}, now=1000.0, created_ts=1000.0, provider_name="Binance")
    old_claim = oq.claim([old_id], now=1000.0, lease_sec=60.0)[0]
    assert oq.complete_claim(old_claim, "accepted", now=1000.0, order={"orderId": 101}, provider_name="Binance") is True

    rep_id = oq.enqueue(
        "BTCUSDC",
        "SELL",
        2.0,
        {"kind": "monitor_order_replace", "prefix": "MO_TA_OR", "parent_owner": "tradeall"},
        requested_price=105.0,
        ref_price=100.0,
        now=1000.0,
        created_ts=1000.0,
        provider_name="Binance",
        kind="monitor_order_replace",
        lifecycle="awaiting_cancel",
        replaces_order_id=101,
        replaces_original_qty=2.0,
    )
    rep_claim = oq.claim([rep_id], now=1000.0, lease_sec=60.0)[0]
    rep_claim = oq.begin_claimed_submit(rep_claim, now=1000.0, lease_sec=60.0)
    assert rep_claim is not None
    new_cid = oq.record_client_order_id(rep_claim)

    class _NativeReplaceRecoveryMkt(FakeMkt):
        def order_status(self, symbol, order_id, **kwargs):
            return OrderStatus("canceled", 0.0, 0.0, 0.0, venue_status="CANCELED", orig_qty=2.0)

        def order_by_client_id(self, symbol, client_order_id, **kwargs):
            assert client_order_id == new_cid
            return {"orderId": 202, "origQty": "2.0", "status": "NEW"}

    mkt = _NativeReplaceRecoveryMkt()
    stats = worker.process_once(mkt, now=1400.0)
    assert stats["reconciled"] == 1
    assert stats["succeeded"] == 1
    assert len(mkt.calls) == 0

    persisted = oq.load_all()
    assert len(persisted) == 1
    assert persisted[0]["id"] == rep_id
    assert persisted[0]["lifecycle"] == "accepted"
    assert persisted[0]["order_id"] == "202"

    # 2. On Kraken (lookup_by_client_order_id=False), an expired producer_claimed awaiting_cancel record
    # must not be quarantined; it reconciles via order_status(replaced_order_id) and activates when CANCELED.
    oq.rewrite([])
    kr_id = oq.enqueue(
        "NVDAxUSD",
        "SELL",
        1.0,
        {"kind": "monitor_order_replace", "prefix": "MO_TA_OR", "parent_owner": "tradeall"},
        requested_price=120.0,
        ref_price=119.0,
        now=1000.0,
        created_ts=1000.0,
        provider_name="Kraken",
        kind="monitor_order_replace",
        lifecycle="awaiting_cancel",
        replaces_order_id="OTXID-1",
        replaces_original_qty=1.0,
    )
    kr_claim = oq.claim([kr_id], now=1000.0, lease_sec=60.0)[0]
    kr_claim = oq.begin_claimed_submit(kr_claim, now=1000.0, lease_sec=60.0)
    assert kr_claim is not None

    class _KrakenCancelMkt(FakeMkt):
        def reconciliation_capabilities(self, symbol=None, provider_name=None):
            return OrderReconciliationCapabilities(
                lookup_by_client_order_id=False,
                status_by_order_id=True,
                cancel_by_order_id=True,
                list_open_orders=True,
                replace_by_order_id=True,
            )

        def order_status(self, symbol, order_id, **kwargs):
            return OrderStatus("canceled", 0.0, 0.0, 0.0, venue_status="CANCELED", orig_qty=1.0)

    stats_kr = worker.process_once(_KrakenCancelMkt(), now=1400.0)
    assert stats_kr["quarantined"] == 0
    kr_after = oq.load_all()
    assert len(kr_after) == 1
    assert kr_after[0]["lifecycle"] == "submit_pending"
    assert kr_after[0]["submission_state"] == "refused"


def test_fixed_limit_record_preserves_limit_price_and_fast_cache_deferral_retry(tmp_path, monkeypatch):
    """Explicit non-smart LIMIT orders submit at requested_price across spot distance and account_cache_not_fresh retries at poll cadence."""
    q_file = str(tmp_path / "q.jsonl")
    l_file = str(tmp_path / "q.lock")
    monkeypatch.setattr(oq, "QUEUE_FILE", q_file)
    monkeypatch.setattr(oq, "LOCK_FILE", l_file)
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(oq, "RETRY_INTERVAL_SEC", 300.0)
    monkeypatch.setattr(oq, "RETRY_TTL_SEC", 86400.0)
    monkeypatch.setattr(worker, "WORKER_POLL_SEC", 30.0)
    monkeypatch.setattr(worker.alert, "notify", lambda **kw: None)

    oq.rewrite([])
    rid = oq.enqueue(
        "BTCUSDC",
        "SELL",
        0.00493,
        {
            "market": False,
            "smart": False,
            "wait_for_trend": False,
            "intent_id": "intent_1795154105_sell_btcusdc",
            "client_order_id": "AI_intent_1795154105_sell_btcusdc",
        },
        requested_price=62027.48,
        failure_reason="account_cache_not_fresh",
        provider_name="binance",
        now=1000.0,
    )
    rec0 = oq.get(rid)
    assert oq.is_fixed_limit_record(rec0) is True
    assert oq.is_due(rec0, now=1029.0, poll_interval_sec=30.0) is False
    assert oq.is_due(rec0, now=1031.0, poll_interval_sec=30.0) is True

    # Even when spot ($61,873) is >0.20% below the passive maker SELL LIMIT ($62,027.48),
    # process_once submits at the exact requested_price ($62,027.48) with wait_for_trend=False.
    mkt_lim = FakeMkt(price=61873.0, succeed=True)
    stats_lim = worker.process_once(mkt_lim, now=1031.0)
    assert stats_lim["skipped_price"] == 0
    assert stats_lim["succeeded"] == 1
    assert len(mkt_lim.calls) == 1
    assert mkt_lim.calls[0]["price"] == 62027.48
    assert mkt_lim.calls[0]["kw"]["wait_for_trend"] is False
    assert "_retry_requested_price" not in mkt_lim.calls[0]["kw"]
    assert oq.get(rid)["lifecycle"] == "accepted"


def test_pass24_digest_heals_future_next_at(tmp_path):
    """[Pass 24] IncidentDigest heals far-future next_at (both pending alert & empty stale prune)."""
    from state_io import save_json_state

    digest_path = tmp_path / "future_digest.json"
    save_json_state(
        str(digest_path),
        {
            "version": 1,
            "groups": {
                '{"symbol":"BTCUSDC"}': {
                    "labels": {"symbol": "BTCUSDC"},
                    "next_at": 1000.0 + 60.0 + 3600.0,
                    "reported": True,
                    "count": 2,
                    "quantity": 0.5,
                    "attempts": 3,
                    "sample_id": "s-future",
                },
                '{"symbol":"ETHUSDC"}': {
                    "labels": {"symbol": "ETHUSDC"},
                    "next_at": 1000.0 + 60.0 + 7200.0,
                    "reported": True,
                    "count": 0,
                    "quantity": 0.0,
                    "attempts": 0,
                },
            },
        },
        separators=(",", ":"),
    )
    digest = worker.IncidentDigest(digest_path, 60.0)
    due = digest.collect([], now=1000.0)
    assert len(due) == 1
    assert due[0]["labels"] == {"symbol": "BTCUSDC"}
    assert due[0]["count"] == 2
    # After interval elapses, healed BTCUSDC group expires cleanly and file unlinks
    assert digest.collect([], now=1061.0) == []
    assert not digest_path.exists()


def test_order_retry_worker_priority_lanes_and_refusal_dispositions(tmp_path, monkeypatch):
    """P0_PROTECTIVE dispatches ahead of P1_ACTIVE/P2_PASSIVE; HARD_VETO drops permanently; DEFER_WAIT pauses TTL."""
    qfile = str(tmp_path / "queue.jsonl")
    lfile = str(tmp_path / "queue.lock")
    monkeypatch.setattr(oq, "QUEUE_FILE", qfile)
    monkeypatch.setattr(oq, "LOCK_FILE", lfile)
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(oq, "RETRY_DEDUP", False)
    monkeypatch.setattr(worker, "alert", type("_A", (), {"notify": staticmethod(lambda *a, **k: None)})())

    t0 = 10000.0
    # Enqueue P2_PASSIVE earliest, then P1_ACTIVE, then P0_PROTECTIVE latest
    oq.enqueue(
        "ETHUSDC", "BUY", 1.0,
        {"client_order_id": "VX_1", "module": "vexecutor"},
        requested_price=2000.0, kind="VEXECUTOR", now=t0,
    )
    oq.enqueue(
        "BTCUSDC", "BUY", 0.01,
        {"client_order_id": "TA_1", "module": "tradeall"},
        requested_price=70000.0, kind="trend_signal", now=t0 + 10.0,
    )
    oq.enqueue(
        "TAOUSDC", "SELL", 1.0,
        {"client_order_id": "MT_1", "module": "monitortrades", "force": True},
        requested_price=300.0, kind="STOP", now=t0 + 20.0,
    )
    mkt_prio = FakeMkt(price=300.0, succeed=True)
    # Return exact requested price per symbol so price_gate_ok passes for all 3
    prices_by_sym = {"ETHUSDC": 2000.0, "BTCUSDC": 70000.0, "TAOUSDC": 300.0}
    mkt_prio.get_current_price = lambda sym, provider_name=None: prices_by_sym[sym]
    res_prio = worker.process_once(mkt_prio, now=t0 + 400.0)
    assert res_prio["succeeded"] == 3
    assert [c["symbol"] for c in mkt_prio.calls] == ["TAOUSDC", "BTCUSDC", "ETHUSDC"]

    # HARD_VETO pre-submit refusal is REJECTED_PERMANENT -> dropped immediately (remaining=0)
    oq.rewrite([])
    oq.enqueue("TAOUSDC", "BUY", 1.0, {"client_order_id": "TA_VETO"}, requested_price=300.0, now=t0)
    mkt_veto = FakeMkt(price=300.0, refuse_reason="HARD_VETO: sentiment_shock")
    res_veto = worker.process_once(mkt_veto, now=t0 + 400.0)
    assert res_veto["terminal_failed"] == 1
    assert res_veto["remaining"] == 0

    # DEFER_WAIT pre-submit refusal is DEFERRED -> stays queued with attempts=0 (does not burn retry budget)
    oq.rewrite([])
    rid_def = oq.enqueue("TAOUSDC", "BUY", 1.0, {"client_order_id": "TA_DEFER"}, requested_price=300.0, now=t0)
    mkt_def = FakeMkt(price=300.0, refuse_reason="DEFER_WAIT: whale_imbalance")
    res_def = worker.process_once(mkt_def, now=t0 + 400.0)
    assert res_def["terminal_failed"] == 0
    assert res_def["remaining"] == 1
    rec_def = oq.get(rid_def)
    assert rec_def is not None
    assert rec_def["attempts"] == 0
    assert rec_def["last_failure_reason"] == "DEFER_WAIT: whale_imbalance"

    # Explicit wait_for_trend=False from caller (e.g. tradeall) MUST be preserved on retry (never clobbered back to True)
    oq.rewrite([])
    oq.enqueue(
        "HYPEUSDC", "BUY", 2.0,
        {"client_order_id": "TA_HYPE_1", "module": "tradeall", "wait_for_trend": False},
        requested_price=62.5, kind="trend_signal", now=t0,
    )
    mkt_wft = FakeMkt(price=62.5, succeed=True)
    res_wft = worker.process_once(mkt_wft, now=t0 + 400.0)
    assert res_wft["succeeded"] == 1
    assert mkt_wft.calls[0]["kw"]["wait_for_trend"] is False

    # Ambiguous submission (submission_state='unknown') is NEVER downgraded to 'deferred' even with a deferral reason
    oq.rewrite([])
    rid_unk = oq.enqueue("TAOUSDC", "BUY", 1.0, {"client_order_id": "TA_UNK"}, requested_price=300.0, now=t0)
    mkt_unk = FakeMkt(price=300.0, refuse_reason="trend_deferred", refuse_state="unknown")
    res_unk = worker.process_once(mkt_unk, now=t0 + 400.0)
    assert res_unk["terminal_failed"] == 0
    rec_unk = oq.get(rid_unk)
    assert rec_unk is not None
    assert rec_unk["submission_state"] == "unknown"
    assert rec_unk["attempts"] == 1
    assert rec_unk.get("deferred_since_ts") is None

    # Defaulted post_only venue (supports_post_only=True without explicit post_only kwarg) steps back passive retry price
    oq.rewrite([])
    oq.enqueue(
        "HYPEUSDC", "BUY", 2.0,
        {"client_order_id": "TA_HL_PO", "module": "tradeall", "smart": False},
        requested_price=50.0, kind="trend_signal", provider_name="hyperliquid", now=t0,
    )
    mkt_hl = FakeMkt(price=50.0, succeed=True)
    mkt_hl.provider_by_name = lambda _v: type("_P", (), {"supports_post_only": staticmethod(lambda: True)})()
    res_hl = worker.process_once(mkt_hl, now=t0 + 400.0)
    assert res_hl["succeeded"] == 1
    assert mkt_hl.calls[0]["price"] < 50.0


def test_audit_awaiting_cancel_release_backoff_and_unconfirmed_open_retirement(monkeypatch, tmp_path):
    """H4: awaiting_cancel release updates last_status_ts (no tight loop) and retires unconfirmed native-replace records after grace."""
    q_file = tmp_path / "q.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_file))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)

    t0 = 1_800_000_000.0
    rid = oq.enqueue(
        "HYPEUSDC", "SELL", 1.0,
        {"client_order_id": "MO_MN_OR_555_0", "post_only": True},
        requested_price=60.0, ref_price=60.0, failure_reason="native_replace_unknown",
        provider_name="hyperliquid", lifecycle="awaiting_cancel",
        replaces_order_id="555", replaces_original_qty=1.0,
        submission_state="unknown", now=t0,
    )
    monkeypatch.setattr(worker, "_reconcile_client_order", lambda *_a, **_kw: (worker._RECONCILE_NOT_FOUND, None))
    monkeypatch.setattr(worker, "_is_not_found_absence_reliable", lambda *_a, **_kw: (True, None))
    mkt_open = FakeMkt(price=60.0)
    mkt_open.status = OrderStatus("open", 0.0, 0.0, 0.0, venue_status="OPEN")
    mkt_open.reconciliation_capabilities = lambda *_a, **_kw: OrderReconciliationCapabilities(
        lookup_by_client_order_id=True, not_found_reliable_for_seconds=86400.0
    )

    # First poll at t0 + 10s: confirms child absent, stamps cancel_unconfirmed_since_ts & last_status_ts (throttled!)
    claimed1 = oq.claim([rid], now=t0 + 10.0)[0]
    worker._process_awaiting_cancel_claim(mkt_open, claimed1, "HYPEUSDC", "hyperliquid", t0 + 10.0, {"succeeded": 0, "reconciled": 0, "quarantined": 0})
    rec1 = oq.get(rid)
    assert rec1 is not None
    assert rec1["lifecycle"] == "awaiting_cancel"
    assert rec1["submission_state"] == "refused"
    assert rec1["last_status_ts"] == pytest.approx(t0 + 10.0)
    assert rec1["cancel_unconfirmed_since_ts"] == pytest.approx(t0 + 10.0)
    # H4b: Zero-backoff tight polling prevented immediately after release
    assert oq.is_due(rec1, now=t0 + 11.0, poll_interval_sec=30.0) is False

    # Pending cancel clears unconfirmed grace timer so real in-flight cancel is never retired prematurely
    mkt_pending = FakeMkt(price=60.0)
    mkt_pending.status = OrderStatus("open", 0.0, 0.0, 0.0, venue_status="PENDING_CANCEL")
    claimed_pc = oq.claim([rid], now=t0 + 45.0)[0]
    worker._process_awaiting_cancel_claim(mkt_pending, claimed_pc, "HYPEUSDC", "hyperliquid", t0 + 45.0, {"succeeded": 0, "reconciled": 0, "quarantined": 0})
    rec_pc = oq.get(rid)
    assert rec_pc is not None and "cancel_unconfirmed_since_ts" not in rec_pc

    # Re-seed unconfirmed open parent at t0 + 50s and verify retirement after 60s grace so manual cancel cannot resurrect
    oq.rewrite([])
    rid2 = oq.enqueue(
        "HYPEUSDC", "SELL", 1.0,
        {"client_order_id": "MO_MN_OR_556_0", "post_only": True},
        requested_price=60.0, ref_price=60.0, failure_reason="native_replace_unknown",
        provider_name="hyperliquid", lifecycle="awaiting_cancel",
        replaces_order_id="556", replaces_original_qty=1.0,
        submission_state="unknown", now=t0,
    )
    c1 = oq.claim([rid2], now=t0 + 50.0)[0]
    worker._process_awaiting_cancel_claim(mkt_open, c1, "HYPEUSDC", "hyperliquid", t0 + 50.0, {"succeeded": 0, "reconciled": 0, "quarantined": 0})
    assert len(oq.load_all()) == 1
    c2 = oq.claim([rid2], now=t0 + 115.0)[0]
    worker._process_awaiting_cancel_claim(mkt_open, c2, "HYPEUSDC", "hyperliquid", t0 + 115.0, {"succeeded": 0, "reconciled": 0, "quarantined": 0})
    assert oq.load_all() == []






def test_symbol_cap_record_waits_for_a_fill_or_the_nav_but_stays_queued(tmp_path, monkeypatch):
    """A BUY the per-symbol exposure cap refused is not re-placed while the cap still binds; it stays queued and
    is retried as soon as a fill changed the holding or the NAV leaves room, keeping the unlock of each refusal."""
    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(oq, "RETRY_DEDUP", False)
    monkeypatch.setattr(oq, "RETRY_INTERVAL_SEC", 300.0)
    monkeypatch.setattr(oq, "RETRY_TTL_SEC", 86400.0)
    monkeypatch.setattr(worker, "WORKER_POLL_SEC", 30.0)
    monkeypatch.setattr(worker.alert, "notify", lambda **kw: None)
    oq.rewrite([])
    unlock = {"held_qty": 60000.0, "nav_needed": 30000.0}
    rid = oq.enqueue("ARBUSDC", "BUY", 677.6, {"smart": False}, requested_price=100.0,
                     failure_reason="symbol_cap", provider_name="binance", now=1000.0,
                     submission_state="refused", unlock=unlock)

    cap_state = {"value": (60000.0, 17000.0)}
    monkeypatch.setattr(worker, "_cap_unlock_held", lambda mkt, symbol, provider_name: cap_state["value"][0])
    monkeypatch.setattr(worker, "_live_nav_usd", lambda: cap_state["value"][1])
    mkt = FakeMkt(price=100.0)
    seq_before = oq.outbox_mutation_seq()
    stats = worker.process_once(mkt, now=1400.0)
    assert stats["skipped_cap"] == 1 and mkt.calls == []
    # Skipping before claim performs zero queue mutations / disk rewrites while the cap binds.
    assert oq.outbox_mutation_seq() == seq_before
    rec = oq.get(rid)
    assert rec["lifecycle"] == "submit_pending" and rec["retry_unlock"] == unlock
    # Skipping counts no attempt, writes no dead deferred_since_ts, and keeps TTL running.
    assert rec["attempts"] == 0 and rec["last_attempt_ts"] == 0.0 and rec["last_failure_reason"] == "symbol_cap"
    assert "deferred_since_ts" not in rec
    assert rec["ttl_started_ts"] == 1000.0  # its TTL keeps running from the enqueue

    # A SELL filled 30 s later: because the skip avoided sleeping RETRY_INTERVAL_SEC,
    # the next worker poll places the BUY immediately; its new refusal keeps the new unlock.
    cap_state["value"] = (55000.0, 17000.0)
    moved = {"held_qty": 55000.0, "nav_needed": 27500.0}

    def refuse_again(self, symbol, side, price, qty, **kw):
        self.calls.append({"symbol": symbol, "side": side})
        kw["_outcome_context"].update(accepted=False, state="refused", reason="symbol_cap", retry_unlock=moved)
        return None

    mkt = FakeMkt(price=100.0, place_fn=refuse_again)
    stats = worker.process_once(mkt, now=1430.0)
    assert stats["skipped_cap"] == 0 and len(mkt.calls) == 1
    rec = oq.get(rid)
    assert rec["lifecycle"] == "submit_pending" and rec["retry_unlock"] == moved
    assert rec["attempts"] == 1 and rec["ttl_started_ts"] == 1000.0

    # The NAV grew past the level the lots need: placed again after the retry interval.
    cap_state["value"] = (55000.0, 28000.0)
    mkt = FakeMkt(price=100.0)
    stats = worker.process_once(mkt, now=1800.0)
    assert stats["skipped_cap"] == 0 and stats["succeeded"] == 1
    assert oq.get(rid)["lifecycle"] == "accepted"


def test_cap_skip_reads_the_live_nav_once_per_poll(tmp_path, monkeypatch):
    """Several cap-bound records in one poll share a single live NAV read instead of one read per symbol."""
    monkeypatch.setattr(oq, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(oq, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(oq, "RETRY_ENABLED", True)
    monkeypatch.setattr(oq, "RETRY_DEDUP", False)
    monkeypatch.setattr(oq, "RETRY_INTERVAL_SEC", 300.0)
    monkeypatch.setattr(oq, "RETRY_TTL_SEC", 86400.0)
    monkeypatch.setattr(worker, "WORKER_POLL_SEC", 30.0)
    monkeypatch.setattr(worker.alert, "notify", lambda **kw: None)
    oq.rewrite([])
    unlock = {"held_qty": 60000.0, "nav_needed": 30000.0}
    for symbol in ("ARBUSDC", "HYPEUSDC"):
        oq.enqueue(symbol, "BUY", 1.0, {"smart": False}, requested_price=100.0,
                   failure_reason="symbol_cap", provider_name="binance", now=1000.0,
                   submission_state="refused", unlock=unlock)
    nav_reads = []
    monkeypatch.setattr(worker, "_cap_unlock_held", lambda mkt, symbol, provider_name: 60000.0)
    monkeypatch.setattr(worker, "_live_nav_usd", lambda: nav_reads.append(1) or 17000.0)
    seq_before = oq.outbox_mutation_seq()
    stats = worker.process_once(FakeMkt(price=100.0), now=1400.0)
    assert stats["skipped_cap"] == 2 and len(nav_reads) == 1
    assert oq.outbox_mutation_seq() == seq_before


def test_two_entries_of_one_signal_stream_in_one_batch_send_one_order(tmp_path, monkeypatch):
    """The order the worker gets accepted for the first entry closes the second, which the same batch had claimed."""
    _signal_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(worker.alert, "notify", lambda **kw: pytest.fail(f"unexpected alert: {kw}"))
    held = oq.claim([_refused_signal("accel_surge_up", 1000.0, reason="defer_wait")], now=1030.0)[0]
    _refused_signal("trend_confirmed_up", 1032.0, reason="defer_wait")
    assert oq.complete_claim(held, "deferred", 1035.0, failure_reason="defer_wait", submission_state="refused")
    assert len(oq.load_all()) == 2

    mkt = FakeMkt(price=0.0985)
    stats = worker.process_once(mkt, now=1066.0)
    assert len(mkt.calls) == 1 and stats["succeeded"] == 1
    assert [r["lifecycle"] for r in oq.load_all()] == ["accepted"]
