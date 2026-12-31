"""Characterisation and regressions for worker management in rtrade."""
import contextlib
import json
import math
import os
from itertools import chain, repeat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cacheManager as cm
import instrument as inst_mod
import rtrade
from providers.strategy_executor import (
    OrderReconciliationCapabilities,
    OrderStatus,
    ProviderError,
    SubmissionRefused,
)
from rtrade_pair_store import RTradePairStore, rtrade_client_order_id
from tests.conftest import TempDirTestCase, patched_profit_gate

_UNSET = object()


@contextlib.contextmanager
def _binance_mkt_env(
    executor,
    *,
    root: str | None = None,
    place_return=_UNSET,
    place_side_effect=None,
    patch_place: bool = True,
):
    with contextlib.ExitStack() as stack:
        if root is not None:
            stack.enter_context(patch.dict(os.environ, {"EXECUTION_AUDIT_DIR": root}))
        stack.enter_context(patch.object(rtrade.mkt, "provider_name_for", return_value="Binance"))
        stack.enter_context(patch.object(rtrade.mkt, "provider_by_name", return_value=executor))
        if not patch_place:
            yield None
            return
        place_kwargs = {}
        if place_side_effect is not None:
            place_kwargs["side_effect"] = place_side_effect
        elif place_return is not _UNSET:
            place_kwargs["return_value"] = place_return
        yield stack.enter_context(patch.object(rtrade.mkt, "place", **place_kwargs))


def _bot():
    bot = object.__new__(rtrade.TradingBot)
    bot.symbol = "TAOUSDC"
    bot.qty = 100.0
    bot.DEFAULT_ADJUSTMENT_PERCENT = 0.0064
    bot.filled_buy_price = 99.0
    bot.filled_sell_price = 101.0
    bot.buy_filled = False
    bot.sell_filled = False
    bot.lock = threading.Lock()
    bot.pair_store = SimpleNamespace(
        active=lambda _symbol: [],
        begin=lambda *_args, **_kwargs: None,
        checkpoint=lambda *_args, **_kwargs: None,
        checkpoint_many=lambda *_args, **_kwargs: None,
    )
    return bot


def _hard_stop_venue(root, store, *, preflight_error=None, submit_error=None):
    submit = Mock(return_value="M10")
    if submit_error is not None:
        submit.side_effect = submit_error
    preflight = Mock(return_value=None)
    if preflight_error is not None:
        preflight.side_effect = preflight_error
    executor = SimpleNamespace(
        name="Binance",
        free_balance=lambda _asset: 1.0,
        fee_cap_quantity=lambda *_args: 1.0,
        pair_precision=lambda _symbol: None,
        preflight_order=preflight,
        submit_order=submit,
    )
    with _binance_mkt_env(executor, root=root, patch_place=False):
        venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
    venue.current_price = lambda: 90.0
    return venue, executor


class _ReconcilingBinanceExecutor:
    name = "Binance"

    def __init__(self, *, statuses=None, lookups=None, free_bal=1000.0):
        self._statuses = statuses
        self._lookups = lookups
        self._free_bal = free_bal
        self.status_calls = []
        self.lookup_calls = []

    def free_balance(self, _asset):
        return self._free_bal

    @staticmethod
    def fee_cap_quantity(*_args):
        return 1.0

    @staticmethod
    def pair_precision(_symbol):
        return None

    @staticmethod
    def reconciliation_capabilities():
        return OrderReconciliationCapabilities(
            lookup_by_client_order_id=True,
            status_by_order_id=True,
            cancel_by_order_id=True,
            list_open_orders=True,
        )

    def order_by_client_id(self, symbol, client_order_id):
        self.lookup_calls.append((symbol, client_order_id))
        if isinstance(self._lookups, Exception):
            raise self._lookups
        if callable(self._lookups):
            return self._lookups(symbol, client_order_id)
        if isinstance(self._lookups, list):
            return self._lookups.pop(0)
        return dict(self._lookups or {}).get(client_order_id)

    def order_status(self, symbol, order_id):
        self.status_calls.append((symbol, str(order_id)))
        if isinstance(self._statuses, dict):
            return self._statuses[str(order_id)]
        if isinstance(self._statuses, OrderStatus):
            return self._statuses
        return OrderStatus("open", 0.0, 0.0, 0.0)


class _StubPairCoordinator:
    def __init__(self, *_args, registry=None, starts=None, fail_start=False, **kwargs):
        self.pair_id = f"pair-{(len(registry) if registry is not None else 0) + 1}"
        self.start_side = kwargs.get("start_side")
        self.steps = []
        self._starts = starts
        self._fail_start = fail_start
        if registry is not None:
            registry.append(self)

    def start(self, _price, pair_id=None):
        self.pair_id = pair_id or self.pair_id
        if self._starts is not None:
            self._starts.append(self.start_side)
        if self._fail_start:
            idx = len(self._starts) if self._starts is not None else 1
            return SimpleNamespace(
                terminal=True,
                pair_id=f"pair-{idx}",
                phase="failed",
                reason=f"{self.start_side.lower()}_place_failed",
            )
        return SimpleNamespace(
            terminal=False, pair_id=self.pair_id, phase="quoting", reason=None
        )

    def step(self, now=None):
        self.steps.append(now)
        return SimpleNamespace(terminal=False)

    def export_state(self):
        return {
            "pair_id": self.pair_id,
            "qty": 1.0,
            "start_side": self.start_side,
            "phase": "quoting",
            "tickets": [],
        }


def _restart_merge_venue(root, store, statuses, lookups=None):
    executor = _ReconcilingBinanceExecutor(statuses=statuses, lookups=lookups)
    with _binance_mkt_env(executor, root=root, patch_place=False):
        venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
    return venue, executor


def _old_exposed_checkpoint(pair_id):
    return {
        "pair_id": pair_id,
        "qty": 1.0,
        "start_side": "BUY",
        "phase": "exposed",
        "reason": None,
        "shock": False,
        "elapsed_sec": 10.0,
        "first_fill_elapsed_sec": 1.0,
        "first_fill_side": "BUY",
        "stop_order_id": None,
        "limit_revisions": {"BUY": 0, "SELL": 0},
        "hard_stop_revision": 0,
        "hard_stop_reason": None,
        "tickets": [{
            "order_id": "entry", "side": "BUY", "price": 99.0,
            "qty": 1.0, "active": False, "pair_id": pair_id,
        }],
        "snapshots": {
            "entry": {
                "status": "closed", "filled_qty": 1.0,
                "cost": 99.0, "fee": 0.01,
            },
        },
    }


class RTradeThreadingTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        # The pair tests below drive two entry legs; the live profile (BUY-first only) has its own tests.
        directions = patch.object(rtrade, "RTRADE_PAIR_DIRECTIONS", ("BUY", "SELL"))
        directions.start()
        self.addCleanup(directions.stop)

    def _pair_store(self, subdir: str = "rtrade-store") -> tuple[str, RTradePairStore]:
        root = os.path.join(self.tmp, subdir)
        os.makedirs(root, exist_ok=True)
        return root, RTradePairStore(os.path.join(root, "pairs.json"))

    def test_intent_recovery_config_fails_closed_on_missing_or_invalid_values(self):
        invalid = [
            (None, 1.0, 300.0),
            (2, float("nan"), 300.0),
            (2, 1.0, float("nan")),
            (1, 1.0, 300.0),
            (2, 1.0, 1.0),
        ]
        for confirmations, poll_sec, horizon_sec in invalid:
            with self.subTest(
                    confirmations=confirmations,
                    poll_sec=poll_sec, horizon_sec=horizon_sec):
                with self.assertRaises(ValueError):
                    rtrade._validate_intent_recovery_config(
                        confirmations, poll_sec, horizon_sec)

    def test_startup_cancels_the_orphaned_rtrade_order_automatically(self):
        bot = _bot()
        canceled = []
        executor = SimpleNamespace(
            open_orders=Mock(side_effect=[[
                {"orderId": "91", "clientOrderId": "RT_orphan"}
            ], []]),
            cancel_order=lambda symbol, order_id: canceled.append(
                (symbol, order_id)),
        )
        venue = SimpleNamespace(current_price=lambda: None, executor=executor)
        with patch.object(rtrade, "_LivePairVenue", return_value=venue), \
             patch.object(rtrade.time, "sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                bot._run_coordinator_forever()

        self.assertEqual(canceled, [("TAOUSDC", "91")])
        self.assertEqual(executor.open_orders.call_count, 2)

    def test_feature_flag_routes_to_single_coordinator_path(self):
        bot = _bot()
        with patch.object(rtrade, "RTRADE_PAIR_COORDINATOR_ENABLED", True), \
             patch.object(bot, "_run_coordinator_forever", return_value="coordinated") as run:
            self.assertEqual(bot.run(), "coordinated")
        run.assert_called_once_with()

    def test_coordinator_starts_multiple_independent_rounds_on_same_symbol(self):
        bot = _bot()
        coordinators = []
        venue = SimpleNamespace(
            current_price=lambda: 100.0,
            executor=SimpleNamespace(open_orders=lambda _symbol: []))
        with patch.object(rtrade, "_LivePairVenue", return_value=venue), \
             patch.object(rtrade, "PairCoordinator", lambda *a, **kw: _StubPairCoordinator(*a, registry=coordinators, **kw)), \
             patch.object(rtrade, "RTRADE_PAIR_MAX_ACTIVE_ROUNDS", 2), \
             patch.object(rtrade, "RTRADE_PAIR_START_INTERVAL_SEC", 8), \
             patch.object(rtrade, "RTRADE_PAIR_DIRECTIONS", ("BUY", "SELL")), \
             patch.object(rtrade, "RTRADE_PAIR_POLL_SEC", 1), \
             patch.object(rtrade, "_trend_too_strong", return_value=False), \
             patch.object(rtrade, "_whale_flow_blocks_side", return_value=(False, "ok")), \
             patch.object(rtrade.time, "monotonic", side_effect=[0.0, 8.0, 16.0]), \
             patch.object(rtrade.time, "sleep",
                          side_effect=[None, None, KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                bot._run_coordinator_forever()

        self.assertEqual(len({c.pair_id for c in coordinators}), 2)
        self.assertTrue(all(len(c.pair_id) == 32 for c in coordinators))
        self.assertEqual([c.start_side for c in coordinators], ["BUY", "SELL"])
        self.assertEqual(coordinators[0].steps, [8.0, 16.0])
        self.assertEqual(coordinators[1].steps, [16.0])

    def test_checkpoint_failure_after_acceptance_retains_owner_and_blocks_rounds(self):
        bot = _bot()
        coordinators = []
        checkpoint_batches = []
        bot.pair_store = SimpleNamespace(
            active=lambda _symbol: [],
            checkpoint=lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("checkpoint fsync failed")),
            checkpoint_many=lambda checkpoints: checkpoint_batches.append(len(list(checkpoints))),
        )
        venue = SimpleNamespace(
            current_price=lambda: 100.0,
            recovery_blocked=False,
            executor=SimpleNamespace(open_orders=lambda _symbol: []))
        monotonic_vals = [0.0, 0.0, 0.0, 1.0]
        with patch.object(rtrade, "_LivePairVenue", return_value=venue), \
             patch.object(rtrade, "PairCoordinator", lambda *a, **kw: _StubPairCoordinator(*a, registry=coordinators, **kw)), \
             patch.object(rtrade, "_trend_too_strong", return_value=False), \
             patch.object(rtrade.time, "monotonic", side_effect=lambda: monotonic_vals.pop(0) if monotonic_vals else 1.0), \
             patch.object(
                 rtrade.time, "sleep",
                 side_effect=[None, KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                bot._run_coordinator_forever()

        self.assertEqual(len(coordinators), 1)
        self.assertEqual(len(coordinators[0].steps), 1)
        self.assertEqual(checkpoint_batches, [0, 1])

    def test_coordinator_backs_off_each_side_after_generic_place_failure(self):
        bot = _bot()
        starts = []
        venue = SimpleNamespace(
            current_price=lambda: 100.0,
            executor=SimpleNamespace(open_orders=lambda _symbol: []))
        with patch.object(rtrade, "_LivePairVenue", return_value=venue), \
             patch.object(rtrade, "PairCoordinator", lambda *a, **kw: _StubPairCoordinator(*a, starts=starts, fail_start=True, **kw)), \
             patch.object(rtrade, "RTRADE_PAIR_MAX_ACTIVE_ROUNDS", 2), \
             patch.object(rtrade, "RTRADE_PAIR_START_INTERVAL_SEC", 8), \
             patch.object(rtrade, "RTRADE_PAIR_DIRECTIONS", ("BUY", "SELL")), \
             patch.object(rtrade, "RTRADE_PAIR_POLL_SEC", 1), \
             patch.object(rtrade, "RTRADE_PLACE_FAILURE_BACKOFF_SEC", 180), \
             patch.object(rtrade, "_trend_too_strong", return_value=False), \
             patch.object(rtrade, "_whale_flow_blocks_side", return_value=(False, "ok")), \
             patch.object(rtrade.time, "monotonic", side_effect=[0.0, 8.0, 16.0]), \
             patch.object(rtrade.time, "sleep",
                          side_effect=[None, None, KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                bot._run_coordinator_forever()

        self.assertEqual(starts, ["BUY", "SELL"])

    def test_place_failure_backoff_preserves_funds_specific_duration(self):
        with patch.object(rtrade, "RTRADE_INSUFFICIENT_FUNDS_BACKOFF_SEC", 181), \
             patch.object(rtrade, "RTRADE_PLACE_FAILURE_BACKOFF_SEC", 37):
            self.assertEqual(
                rtrade._place_failure_backoff("buy_insufficient_funds:USDC"),
                ("BUY", 181),
            )
            self.assertEqual(
                rtrade._place_failure_backoff("sell_place_failed"),
                ("SELL", 37),
            )
            self.assertEqual(rtrade._place_failure_backoff("other"), (None, 0.0))

    def test_live_pair_adapter_passes_pair_id_and_owns_retry(self):
        executor = SimpleNamespace(free_balance=lambda _asset: 1000.0)
        order = {"orderId": 7, "price": "99.36", "origQty": "0.8"}
        with _binance_mkt_env(executor, place_return=order) as place:
            venue = rtrade._LivePairVenue("TAOUSDC")
            ticket = venue.place_limit("BUY", 99.36, 1.0, "pair-1")

        self.assertEqual((ticket.order_id, ticket.qty, ticket.pair_id),
                         ("7", 0.8, "pair-1"))
        kwargs = place.call_args.kwargs
        self.assertIn("GLLM1", kwargs["bypass_guards"])
        self.assertTrue(kwargs["caller_owns_retry"])
        self.assertFalse(kwargs["force"])
        self.assertFalse(kwargs["smart"])
        self.assertTrue(kwargs["client_order_id"].startswith("RT_"))
        self.assertEqual(len(kwargs["client_order_id"]), 35)

    def test_live_pair_limit_persists_canonical_intent_and_venue_values(self):
        executor = SimpleNamespace(free_balance=lambda _asset: 1000.0)
        order = {"orderId": 7, "price": "99.25", "origQty": "0.8"}
        root, store = self._pair_store("rtrade-store-")
        with _binance_mkt_env(executor, root=root, place_return=order):
            venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
            ticket = venue.place_limit("BUY", 99.36, 1.0, "pair-1")
            intent = store.active("TAOUSDC")[0]["intents"]["limit:BUY"]
        self.assertEqual(ticket.price, 99.25)
        self.assertEqual(ticket.qty, 0.8)
        self.assertEqual(intent["requested_price"], 99.36)
        self.assertEqual(intent["submitted_price"], 99.25)
        self.assertEqual(intent["submitted_qty"], 0.8)
        self.assertEqual(intent["order_id"], "7")

    def test_replacement_limit_uses_distinct_persisted_client_id(self):
        executor = SimpleNamespace(
            free_balance=lambda _asset: 1000.0,
            cancel_order=Mock(return_value=None),
        )
        responses = [
            {"orderId": 7, "price": "100.64", "origQty": "1.0"},
            {"orderId": 8, "price": "101.25", "origQty": "0.7"},
        ]
        root, store = self._pair_store("rtrade-revision-")
        with _binance_mkt_env(executor, root=root, place_side_effect=responses) as place:
            venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
            old = venue.place_limit(
                "SELL", 100.64, 1.0, "pair-reprice", revision=0)
            self.assertTrue(venue.cancel(old.order_id))
            new = venue.place_limit(
                "SELL", 101.25, 0.7, "pair-reprice", revision=1)
            restarted = rtrade._LivePairVenue(
                "TAOUSDC", pair_store=RTradePairStore(store.path))

        record = RTradePairStore(store.path).active("TAOUSDC")[0]
        initial = record["intents"]["limit:SELL"]
        replacement = record["intents"]["limit_1:SELL"]
        restored = restarted._canonical_intent(record, replacement)

        old_cid = place.call_args_list[0].kwargs["client_order_id"]
        new_cid = place.call_args_list[1].kwargs["client_order_id"]
        self.assertEqual(old_cid, rtrade_client_order_id(
            "pair-reprice", "SELL", "limit"))
        self.assertEqual(new_cid, rtrade_client_order_id(
            "pair-reprice", "SELL", "limit_1"))
        self.assertNotEqual(old_cid, new_cid)
        self.assertEqual((old.order_id, new.order_id), ("7", "8"))
        self.assertEqual(initial["client_order_id"], old_cid)
        self.assertEqual(replacement["client_order_id"], new_cid)
        self.assertEqual(restored["kind"], "limit_1")
        self.assertEqual(restored["client_order_id"], new_cid)

    def test_restart_merges_accepted_modifications_ahead_of_checkpoint(self):
        cases = [
            ("limit_replacement", "limit_1", 101.25, 0.7, "replacement-1", "open"),
            ("hard_stop", "hard_stop_1", 90.0, 1.0, "hard-stop-1", "open"),
        ]
        for kind, suffix, price, qty, order_id, expected_status in cases:
            with self.subTest(kind=kind):
                pair_id = f"pair-{kind}-crash"
                root, store = self._pair_store(f"rtrade-merge-{kind}-")
                state = _old_exposed_checkpoint(pair_id)
                client_id = rtrade_client_order_id(pair_id, "SELL", suffix)
                store.intent(
                    pair_id, "SELL", price, qty, client_id,
                    kind=suffix, symbol="TAOUSDC", start_side="BUY")
                store.checkpoint(pair_id, state, terminal=False)
                store.accepted(pair_id, "SELL", order_id, kind=suffix)
                venue, executor = _restart_merge_venue(
                    root, store, {
                        order_id: OrderStatus(expected_status, 0.0, 0.0, 0.0, "NEW")})
                record = store.active("TAOUSDC")[0]

                with patch.object(rtrade.mkt, "place") as submit:
                    merged = venue.merge_checkpoint_intents(record, state)

                if kind == "limit_replacement":
                    restored = rtrade.PairCoordinator.from_state(
                        venue, rtrade.PairPolicy(adjustment_fraction=0.0064), merged)

                submit.assert_not_called()
                self.assertEqual(executor.lookup_calls, [])
                
                if kind == "limit_replacement":
                    self.assertEqual(
                        executor.status_calls, [("TAOUSDC", order_id)])
                    self.assertEqual(merged["limit_revisions"]["SELL"], 1)
                    self.assertEqual(restored.limit_revisions["SELL"], 1)
                    self.assertIn(order_id, [ticket.order_id for ticket in restored.tickets])
                else:
                    self.assertEqual(merged["phase"], "stopping")
                    self.assertEqual(merged["hard_stop_revision"], 1)
                    self.assertEqual(merged["stop_order_id"], order_id)
                    self.assertIn(order_id, [ticket["order_id"] for ticket in merged["tickets"]])

    def test_restart_pending_intent_recovers_by_client_id_without_submit(self):
        pair_id = "pair-pending-crash"
        root, store = self._pair_store("rtrade-merge-pending-")
        state = _old_exposed_checkpoint(pair_id)
        client_id = rtrade_client_order_id(pair_id, "SELL", "limit_1")
        store.intent(
            pair_id, "SELL", 101.25, 0.7, client_id,
            kind="limit_1", symbol="TAOUSDC", start_side="BUY")
        store.checkpoint(pair_id, state, terminal=False)
        venue, executor = _restart_merge_venue(
            root, store, {
                "recovered-by-cid": OrderStatus(
                    "open", 0.0, 0.0, 0.0, "NEW")},
            lookups={
                client_id: {
                    "orderId": "recovered-by-cid", "status": "NEW",
                    "price": "101.25", "origQty": "0.7",
                },
            })
        record = store.active("TAOUSDC")[0]

        with patch.object(rtrade.mkt, "place") as submit:
            merged = venue.merge_checkpoint_intents(record, state)
        persisted = RTradePairStore(store.path).active(
            "TAOUSDC")[0]["intents"]["limit_1:SELL"]

        submit.assert_not_called()
        self.assertEqual(
            executor.lookup_calls, [("TAOUSDC", client_id)])
        self.assertEqual(persisted["order_id"], "recovered-by-cid")
        self.assertEqual(merged["limit_revisions"]["SELL"], 1)
        self.assertIn(
            "recovered-by-cid",
            [ticket["order_id"] for ticket in merged["tickets"]])

    def test_live_pair_guard_refusal_does_not_run_response_loss_recovery(self):
        executor = _ReconcilingBinanceExecutor(
            lookups=AssertionError("pre-submit refusal must not query venue")
        )

        def refuse(*_args, **kwargs):
            kwargs["_outcome_context"].update(
                accepted=False, reason="trend_deferred", state="refused")
            return None

        root, store = self._pair_store("rtrade-refusal-")
        with _binance_mkt_env(executor, root=root, place_side_effect=refuse) as place:
            venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
            ticket = venue.place_limit("SELL", 101.0, 1.0, "pair-1")
            intent = store.active("TAOUSDC")[0]["intents"]["limit:SELL"]

        self.assertIsNone(ticket)
        place.assert_called_once()
        self.assertEqual(intent["refusal_reason"], "trend_deferred")
        self.assertEqual(intent["submit_status"], "refused_before_submit")
        self.assertNotIn("order_id", intent)
        self.assertFalse(venue.recovery_blocked)

    @staticmethod
    def _recovered_open_executor():
        return _ReconcilingBinanceExecutor(
            lookups=lambda _symbol, _client_id: {
                "orderId": "88", "status": "NEW",
                "price": "99.25", "origQty": "0.8",
            }
        )

    def test_live_pair_recovers_lost_submit_response_without_resubmit(self):
        root, store = self._pair_store("rtrade-recover-")
        client_id = rtrade_client_order_id("pair-1", "BUY", "limit")
        store.intent(
            "pair-1", "BUY", 99.36, 1.0, client_id,
            kind="limit", symbol="TAOUSDC", start_side="BUY")
        record = store.active("TAOUSDC")[0]
        stored = record["intents"]["limit:BUY"]
        with _binance_mkt_env(self._recovered_open_executor(), root=root) as place:
            venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
            ticket, snapshot = venue.recover_intent(record, stored)

        canonical = store.active("TAOUSDC")[0]["intents"]["limit:BUY"]
        place.assert_not_called()
        self.assertEqual(ticket.order_id, "88")
        self.assertEqual(snapshot.status, "open")
        self.assertEqual(canonical["order_id"], "88")

    def test_place_limit_recovers_response_loss_on_later_call_without_resubmit(self):
        root, store = self._pair_store("rtrade-live-loss-")
        with _binance_mkt_env(
            self._recovered_open_executor(), root=root, place_return=None
        ) as place:
            venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
            ticket = venue.place_limit("BUY", 99.36, 1.0, "pair-1")
            self.assertIsNone(ticket)
            ticket = venue.place_limit("BUY", 99.36, 1.0, "pair-1")

        canonical = store.active("TAOUSDC")[0]["intents"]["limit:BUY"]
        place.assert_called_once()
        self.assertEqual(ticket.order_id, "88")
        self.assertEqual(canonical["order_id"], "88")
        self.assertFalse(venue.recovery_blocked)

    def test_place_limit_never_reuses_ambiguous_client_id_after_absence(self):
        executor = _ReconcilingBinanceExecutor()
        recovery_now = [100.0]
        root, store = self._pair_store("rtrade-live-retry-")
        with _binance_mkt_env(executor, root=root, place_return=None) as place:
            venue = rtrade._LivePairVenue(
                "TAOUSDC", pair_store=store,
                recovery_clock=lambda: recovery_now[0])
            self.assertIsNone(
                venue.place_limit("BUY", 99.36, 1.0, "pair-1"))
            self.assertIsNone(
                venue.place_limit("BUY", 99.36, 1.0, "pair-1"))
            # The same coordinator tick cannot count as another absence.
            self.assertIsNone(
                venue.place_limit("BUY", 99.36, 1.0, "pair-1"))
            self.assertEqual(len(executor.lookup_calls), 1)
            recovery_now[0] += rtrade.RTRADE_PAIR_POLL_SEC
            self.assertIsNone(
                venue.place_limit("BUY", 99.36, 1.0, "pair-1"))
            recovery_now[0] += rtrade.RTRADE_PAIR_POLL_SEC
            self.assertIsNone(
                venue.place_limit("BUY", 99.36, 1.0, "pair-1"))

        canonical = store.active("TAOUSDC")[0]["intents"]["limit:BUY"]
        place.assert_called_once()
        self.assertEqual(len(executor.lookup_calls), 2)
        self.assertEqual(
            canonical["recovery_state"], "absence_confirmed_no_reuse")
        self.assertEqual(canonical["lookup_misses"], 2)

    def test_live_pair_finds_late_fill_after_first_absence_without_resubmit(self):
        executor = _ReconcilingBinanceExecutor(
            statuses=OrderStatus("closed", 0.9, 89.37, 0.01),
            lookups=[
                None,
                {
                    "orderId": "89", "status": "FILLED",
                    "price": "99.3", "origQty": "0.9",
                },
            ],
        )
        recovery_now = [100.0]
        root, store = self._pair_store("rtrade-retry-")
        client_id = rtrade_client_order_id("pair-1", "BUY", "limit")
        store.intent(
            "pair-1", "BUY", 99.36, 1.0, client_id,
            kind="limit", symbol="TAOUSDC", start_side="BUY")
        record = store.active("TAOUSDC")[0]
        stored = record["intents"]["limit:BUY"]
        with _binance_mkt_env(executor, root=root) as place:
            venue = rtrade._LivePairVenue(
                "TAOUSDC", pair_store=store,
                recovery_clock=lambda: recovery_now[0])
            with self.assertRaisesRegex(
                    RuntimeError, "ambiguous"):
                venue.recover_intent(record, stored)
            recovery_now[0] += rtrade.RTRADE_PAIR_POLL_SEC
            record = store.active("TAOUSDC")[0]
            stored = record["intents"]["limit:BUY"]
            ticket, snapshot = venue.recover_intent(record, stored)

        canonical = store.active("TAOUSDC")[0]["intents"]["limit:BUY"]
        place.assert_not_called()
        self.assertEqual(ticket.order_id, "89")
        self.assertEqual(snapshot.status, "closed")
        self.assertEqual(canonical["attempt"], 1)
        self.assertEqual(canonical["client_order_id"], client_id)

    def test_lookup_error_blocks_progress_and_keeps_intent(self):
        cases = ["recovery", "new_round"]
        for case in cases:
            with self.subTest(case=case):
                executor = _ReconcilingBinanceExecutor(
                    lookups=TimeoutError("lookup unavailable")
                )

                root, store = self._pair_store(f"rtrade-ambiguous-{case}-")
                client_id = rtrade_client_order_id("pair-1", "BUY", "limit")
                
                if case == "recovery":
                    store.intent(
                        "pair-1", "BUY", 99.36, 1.0, client_id,
                        kind="limit", symbol="TAOUSDC", start_side="BUY")
                    
                with _binance_mkt_env(executor, root=root, place_return=None) as place:
                    venue = rtrade._LivePairVenue("TAOUSDC", pair_store=store)
                    if case == "recovery":
                        record = store.active("TAOUSDC")[0]
                        stored = record["intents"]["limit:BUY"]
                        with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                            venue.recover_intent(record, stored)
                    else:
                        ticket = venue.place_limit("BUY", 99.36, 1.0, "pair-1")
                        self.assertIsNone(ticket)
                        ticket = venue.place_limit("BUY", 99.36, 1.0, "pair-1")
                        self.assertIsNone(ticket)

                canonical = store.active("TAOUSDC")[0]["intents"]["limit:BUY"]

                if case == "recovery":
                    place.assert_not_called()
                else:
                    place.assert_called_once()
                    self.assertTrue(venue.recovery_blocked)
                    self.assertEqual(
                        venue.last_place_failure_reason("BUY"),
                        "buy_recovery_pending")
                self.assertIn("lookup_error", canonical)

    def test_live_pair_hard_stop_reconciles_and_uses_audited_market_exit(self):
        precision = SimpleNamespace(volume_decimals=3, order_min=0.001)
        executor = SimpleNamespace(
            name="Binance",
            free_balance=lambda _asset: 0.4,
            fee_cap_quantity=lambda *_args: 0.39,
            order_filter_refusal=Mock(return_value=None),
            pair_precision=lambda _symbol: precision,
            preflight_order=lambda *args, **kwargs: None,
            submit_order=lambda *args, **kwargs: "M9")
        with _binance_mkt_env(executor, root=self.tmp, patch_place=False), \
             patch.object(rtrade.mkt, "get_current_price", return_value=90.0), \
             patch.object(executor, "submit_order", wraps=executor.submit_order) as submit:
            venue = rtrade._LivePairVenue("TAOUSDC")
            ticket = venue.place_market_exit(
                "SELL", 0.4, "fast_fill_hard_stop", pair_id="pair-9")

        self.assertEqual((ticket.order_id, ticket.qty, ticket.pair_id),
                         ("M9", 0.39, "pair-9"))
        args, kwargs = submit.call_args
        self.assertEqual(args[:4], ("TAOUSDC", "SELL", 0.39, None))
        self.assertTrue(kwargs["market"])
        self.assertIn("rtrade:fast_fill_hard_stop:pair-9", kwargs["kind"])
        executor.order_filter_refusal.assert_called_once_with(
            "TAOUSDC", "SELL", 90.0, 0.39, market=True,
            enforce_business_minimum=False)

    def test_hard_stop_refusal_preserves_clean_state(self):
        cases = [
            ("preflight", {"preflight_error": SubmissionRefused("cache_stale")}),
            ("submit", {"submit_error": SubmissionRefused("cache_stale")}),
        ]
        for phase, kwargs in cases:
            with self.subTest(phase=phase):
                root, store = self._pair_store(f"rtrade-{phase}-refusal-")
                store.intent(f"pair-{phase}", "SELL", 100.0, 0.4, f"CID_{phase}", symbol="TAOUSDC", start_side="SELL")
                venue, executor = _hard_stop_venue(root, store, **kwargs)
                with self.assertRaisesRegex(SubmissionRefused, "cache_stale"):
                    venue.place_market_exit(
                        "SELL", 0.4, "hard_stop", pair_id=f"pair-{phase}")
                reopened = RTradePairStore(store.path).active("TAOUSDC")[0]

                self.assertNotIn("hard_stop:SELL", reopened["intents"])
                if phase == "preflight":
                    executor.submit_order.assert_not_called()
                else:
                    executor.submit_order.assert_called_once()

    def test_post_cancel_hard_stop_refusal_retains_recoverable_intent(self):
        permit = object()
        root, store = self._pair_store("rtrade-post-cancel-refusal-")
        store.intent("pair-11b", "SELL", 100.0, 0.4, "CID_11b", symbol="TAOUSDC", start_side="SELL")
        venue, executor = _hard_stop_venue(
            root, store,
            submit_error=SubmissionRefused("account_cache_not_fresh"))
        with self.assertRaisesRegex(
                SubmissionRefused, "account_cache_not_fresh"):
            venue.place_market_exit(
                "SELL", 0.4, "hard_stop", pair_id="pair-11b",
                cache_permit=permit)
        refused = store.active("TAOUSDC")[0]["intents"]["hard_stop:SELL"]
        self.assertEqual(
            refused["submit_status"], "refused_before_submit")
        self.assertEqual(
            refused["refusal_reason"], "account_cache_not_fresh")
        executor.submit_order.side_effect = None
        executor.submit_order.return_value = "M11b"
        ticket = venue.place_market_exit(
            "SELL", 0.4, "hard_stop", pair_id="pair-11b")
        reopened = RTradePairStore(store.path).active("TAOUSDC")[0]

        pending = reopened["intents"]["hard_stop:SELL"]
        self.assertEqual(ticket.order_id, "M11b")
        self.assertEqual(pending["order_id"], "M11b")
        self.assertEqual(
            pending["client_order_id"],
            rtrade_client_order_id("pair-11b", "SELL", "hard_stop"),
        )
        executor.preflight_order.assert_called_once()
        self.assertEqual(executor.submit_order.call_count, 2)
        self.assertIs(
            executor.submit_order.call_args_list[0].kwargs["cache_permit"],
            permit)

    def test_hard_stop_response_loss_reconciles_later_without_resubmit(self):
        recovery_now = [100.0]
        root, store = self._pair_store("rtrade-submit-unknown-")
        store.intent("pair-12", "SELL", 100.0, 0.4, "CID_12", symbol="TAOUSDC", start_side="SELL")
        executor = _ReconcilingBinanceExecutor(
            statuses=OrderStatus("closed", 0.4, 36.0, 0.01),
            lookups=[
                None,
                {
                    "orderId": "M12", "status": "FILLED",
                    "price": "90", "origQty": "0.4",
                },
            ],
            free_bal=1.0,
        )
        executor.preflight_order = Mock(return_value=None)
        executor.submit_order = Mock(side_effect=ProviderError("response lost"))
        with _binance_mkt_env(executor, root=root, patch_place=False):
            venue = rtrade._LivePairVenue(
                "TAOUSDC", pair_store=store,
                recovery_clock=lambda: recovery_now[0])
        venue.current_price = lambda: 90.0
        self.assertIsNone(venue.place_market_exit(
            "SELL", 0.4, "hard_stop", pair_id="pair-12"))
        self.assertIsNone(venue.place_market_exit(
            "SELL", 0.4, "hard_stop", pair_id="pair-12"))
        recovery_now[0] += rtrade.RTRADE_PAIR_POLL_SEC
        ticket = venue.place_market_exit(
            "SELL", 0.4, "hard_stop", pair_id="pair-12")
        reopened = RTradePairStore(store.path).active("TAOUSDC")[0]

        pending = reopened["intents"]["hard_stop:SELL"]
        self.assertEqual(ticket.order_id, "M12")
        self.assertEqual(pending["order_id"], "M12")
        self.assertEqual(
            pending["client_order_id"],
            rtrade_client_order_id("pair-12", "SELL", "hard_stop"),
        )
        executor.submit_order.assert_called_once()
        self.assertFalse(venue.recovery_blocked)

    def test_live_pair_adapter_rejects_insufficient_asset_before_submit(self):
        executor = SimpleNamespace(free_balance=lambda _asset: 0.0)
        with _binance_mkt_env(executor) as place:
            venue = rtrade._LivePairVenue("TAOUSDC")
            buy = venue.place_limit("BUY", 100.0, 1.0, "pair-buy")
            sell = venue.place_limit("SELL", 101.0, 1.0, "pair-sell")

        self.assertIsNone(buy)
        self.assertIsNone(sell)
        self.assertEqual(venue.last_place_failure_reason("BUY"),
                         "buy_insufficient_funds:USDC")
        self.assertEqual(venue.last_place_failure_reason("SELL"),
                         "sell_insufficient_funds:TAO")
        place.assert_not_called()

    def test_live_pair_adapter_leaves_partial_balance_clamp_to_provider(self):
        executor = SimpleNamespace(free_balance=lambda _asset: 10.0)
        adjusted = {"orderId": 8, "price": "100", "origQty": "0.099"}
        with _binance_mkt_env(executor, place_return=adjusted) as place:
            venue = rtrade._LivePairVenue("TAOUSDC")
            ticket = venue.place_limit("BUY", 100.0, 1.0, "pair-buy")

        self.assertEqual(ticket.qty, 0.099)
        place.assert_called_once()

    def test_pair_reuses_exactly_two_workers_between_rounds(self):
        bot = _bot()
        barrier = threading.Barrier(2)
        rounds = []

        def buy(_current, _filled):
            ident = threading.get_ident()
            barrier.wait(timeout=1.0)
            rounds[-1].append(ident)
            return 99.0

        def sell(_current, _filled):
            ident = threading.get_ident()
            barrier.wait(timeout=1.0)
            rounds[-1].append(ident)
            return 101.0

        bot.repetitive_buy = buy
        bot.repetitive_sell = sell
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rtrade-test") as executor:
            for _ in range(3):
                rounds.append([])
                self.assertEqual(bot._run_pair(executor, 100.0), (99.0, 101.0))

        worker_sets = [set(ids) for ids in rounds]
        self.assertTrue(all(len(ids) == 2 for ids in worker_sets))
        self.assertTrue(all(ids == worker_sets[0] for ids in worker_sets[1:]))

    def test_worker_exception_propagation_behavior(self):
        cases = ["immediate", "waits_for_other"]
        for case in cases:
            with self.subTest(case=case):
                bot = _bot()
                sell_started = threading.Event()
                release_sell = threading.Event()
                owner_finished = threading.Event()
                errors = []

                def fail(_current, _filled):
                    raise RuntimeError(f"buy worker failed in {case}")

                def slow_sell(_current, _filled):
                    sell_started.set()
                    release_sell.wait(timeout=1.0)
                    return 101.0

                bot.repetitive_buy = fail
                if case == "immediate":
                    bot.repetitive_sell = lambda _current, _filled: 101.0
                else:
                    bot.repetitive_sell = slow_sell

                if case == "immediate":
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        with self.assertRaisesRegex(RuntimeError, f"buy worker failed in {case}"):
                            bot._run_pair(executor, 100.0)
                else:
                    def run_owner(executor):
                        try:
                            bot._run_pair(executor, 100.0)
                        except Exception as exc:  # noqa: BLE001
                            errors.append(exc)
                        finally:
                            owner_finished.set()

                    with ThreadPoolExecutor(max_workers=2) as executor:
                        owner = threading.Thread(target=run_owner, args=(executor,))
                        owner.start()
                        self.assertTrue(sell_started.wait(timeout=1.0))
                        self.assertFalse(
                            owner_finished.wait(timeout=0.05),
                            "the owner must not start another round while the old SELL is running",
                        )
                        release_sell.set()
                        owner.join(timeout=1.0)

                    self.assertFalse(owner.is_alive())
                    self.assertEqual(len(errors), 1)
                    self.assertRegex(str(errors[0]), f"buy worker failed in {case}")

    def test_legacy_replacement_preflight_refusal_preserves_active_order(self):
        cases = (
            ("BUY", "repetitive_buy", 101.0, 99.36),
            ("SELL", "repetitive_sell", 99.0, 100.64),
        )
        for side, method_name, opposite_fill, expected_price in cases:
            with self.subTest(side=side):
                bot = _bot()
                preflight = Mock(
                    side_effect=SubmissionRefused("cache_stale"))
                executor = SimpleNamespace(preflight_order=preflight)
                first_order = {
                    "orderId": 7, "price": str(expected_price)}
                with patch.object(
                        rtrade.api, "get_current_price", side_effect=chain([100.0], repeat(100.5))), \
                     patch.object(
                         rtrade, "_order_fully_filled", return_value=False), \
                     patch.object(
                         rtrade.mkt, "latest_fill_price", return_value=None), \
                     patch.object(
                         rtrade, "_cancel_order_confirmed") as cancel, \
                     patch.object(
                         rtrade.mkt, "place", return_value=first_order) as place, \
                     patch.object(
                         rtrade.mkt, "provider_name_for", return_value="Binance"), \
                     patch.object(
                         rtrade.mkt, "provider_by_name", return_value=executor), \
                     patch.object(rtrade.time, "sleep", return_value=None):
                    with self.assertRaisesRegex(SubmissionRefused, "cache_stale"):
                        getattr(bot, method_name)(100.0, opposite_fill)

                cancel.assert_not_called()
                place.assert_called_once()
                preflight.assert_called_once_with(
                    "TAOUSDC", side, 100.0, round(expected_price * 1.005, 4),
                    market=False, kind="rtrade_legacy_quote")

    def test_legacy_replacement_uses_terminal_unfilled_remainder(self):
        cases = (
            ("BUY", "repetitive_buy", 101.0, 99.36),
            ("SELL", "repetitive_sell", 99.0, 100.64),
        )
        for side, method_name, opposite_fill, first_price in cases:
            with self.subTest(side=side):
                bot = _bot()
                permit = object()
                calls = []

                def place(*args, **kwargs):
                    calls.append((args, kwargs))
                    if len(calls) == 1:
                        return {"orderId": 7, "price": str(first_price)}
                    raise RuntimeError("stop after observing replacement")

                with patch.object(
                        rtrade.api, "get_current_price", side_effect=chain([100.0], repeat(100.5))), \
                     patch.object(
                         rtrade, "_order_fully_filled", return_value=False), \
                     patch.object(
                         rtrade.mkt, "latest_fill_price", return_value=None), \
                     patch.object(
                         rtrade.mkt, "cancel_order", return_value=None), \
                     patch.object(
                         rtrade.mkt, "order_status",
                         return_value=OrderStatus(
                             "canceled", 25.0, 2500.0, 0.1,
                             "CANCELED")), \
                     patch.object(
                         rtrade, "_preflight_routed_order",
                         return_value=permit), \
                     patch.object(
                         rtrade.mkt, "place", side_effect=place), \
                     patch.object(rtrade.time, "sleep", return_value=None):
                    with self.assertRaisesRegex(
                            RuntimeError, "stop after observing replacement"):
                        getattr(bot, method_name)(100.0, opposite_fill)

                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[1][0][1], side)
                self.assertEqual(calls[1][0][3], 75.0)
                self.assertIs(calls[1][1]["cache_permit"], permit)

    def test_legacy_cancel_full_fill_skips_same_side_replacement(self):
        cases = (
            ("BUY", "SELL", "repetitive_buy", 101.0, 99.36),
            ("SELL", "BUY", "repetitive_sell", 99.0, 100.64),
        )
        for side, followup_side, method_name, opposite_fill, first_price in cases:
            with self.subTest(side=side):
                bot = _bot()
                first_order = {"orderId": 7, "price": str(first_price)}
                with patch.object(
                        rtrade.api, "get_current_price", side_effect=chain([100.0], repeat(100.5))), \
                     patch.object(
                         rtrade, "_order_fully_filled", return_value=False), \
                     patch.object(
                         rtrade.mkt, "latest_fill_price", return_value=None), \
                     patch.object(
                         rtrade.mkt, "cancel_order", return_value=None), \
                     patch.object(
                         rtrade.mkt, "order_status",
                         return_value=OrderStatus(
                             "canceled", 100.0, 10_000.0, 0.1,
                             "CANCELED")), \
                     patch.object(
                         rtrade, "_preflight_routed_order",
                         return_value=object()), \
                     patch.object(
                         rtrade, "_followup_force", return_value=False), \
                     patch.object(
                         rtrade.mkt, "place",
                         side_effect=[first_order, {"orderId": 8}]) as place, \
                     patch.object(rtrade.time, "sleep", return_value=None):
                    result = getattr(bot, method_name)(100.0, opposite_fill)

                self.assertEqual(result, first_price)
                self.assertEqual(len(place.call_args_list), 2)
                self.assertEqual(place.call_args_list[1].args[1], followup_side)
                self.assertEqual(place.call_args_list[1].args[3], bot.qty)

    def test_cancel_fill_followup_uses_same_trend_policy(self):
        """The sixth follow-up must not bypass _followup_force."""
        bot = _bot()
        first_order = {"orderId": 7, "price": "101.0"}
        with patch.object(rtrade.api, "get_current_price", side_effect=chain([100.0], repeat(100.5))), \
             patch.object(rtrade, "_order_fully_filled", side_effect=[False, True]), \
             patch.object(rtrade.mkt, "latest_fill_price", return_value=None), \
             patch.object(rtrade, "_cancel_order_confirmed", return_value=False), \
             patch.object(rtrade, "_preflight_routed_order", return_value=None), \
             patch.object(rtrade.mkt, "place", side_effect=[first_order, {"orderId": 8}]) as place, \
             patch.object(rtrade, "_followup_force", return_value=False) as policy, \
             patch.object(rtrade.time, "sleep", return_value=None):
            result = bot.repetitive_sell(100.0, 100.0)

        self.assertEqual(result, 101.0)
        policy.assert_called_once_with("TAOUSDC", "BUY")
        self.assertFalse(place.call_args_list[1].kwargs["force"])

    def test_unchanged_quote_keeps_the_resting_order(self):
        """22 Dec 2026: half of the requotes cancelled an order and put it back at the same venue price."""
        cases = (
            # Around 162.60, 162.70 is 0.06% away and 162.75 is 0.09%: the order stays. 162.80 is 0.12% away.
            ("BUY", "repetitive_buy", 170.0, round(162.6 * 0.9936, 4), round(162.8 * 0.9936, 4)),
            ("SELL", "repetitive_sell", 150.0, round(162.6 * 1.0064, 4), round(162.8 * 1.0064, 4)),
        )
        for side, method_name, opposite_fill, first_price, moved_price in cases:
            with self.subTest(side=side):
                bot = _bot()
                placed = []

                def place(*args, **kwargs):
                    placed.append(args[2])
                    if len(placed) == 1:
                        return {"orderId": 7, "price": str(first_price)}
                    raise RuntimeError("stop after observing replacement")

                resting = OrderStatus("open", 0.0, 0.0, 0.0, "NEW")
                with patch.object(rtrade.api, "get_current_price", side_effect=chain([162.6, 162.7, 162.75], repeat(162.8))), \
                     patch.object(rtrade.mkt, "order_status", return_value=resting), \
                     patch.object(rtrade, "_preflight_routed_order", return_value=object()), \
                     patch.object(
                         rtrade, "_cancel_order_confirmed",
                         return_value=OrderStatus("canceled", 0.0, 0.0, 0.0, "CANCELED")) as cancel, \
                     patch.object(rtrade.mkt, "place", side_effect=place), \
                     patch.object(rtrade.time, "sleep", return_value=None):
                    with self.assertRaisesRegex(RuntimeError, "stop after observing replacement"):
                        getattr(bot, method_name)(162.6, opposite_fill)

                cancel.assert_called_once_with("TAOUSDC", 7)
                self.assertEqual(placed, [first_price, moved_price])

    def test_unchanged_quote_replaces_an_order_cancelled_from_outside(self):
        bot = _bot()
        gone = OrderStatus("canceled", 0.0, 0.0, 0.0, "CANCELED")
        with patch.object(rtrade.api, "get_current_price", return_value=162.6), \
             patch.object(rtrade.mkt, "order_status", return_value=gone), \
             patch.object(rtrade.mkt, "cancel_order", return_value=None), \
             patch.object(rtrade, "_preflight_routed_order", return_value=object()), \
             patch.object(
                 rtrade.mkt, "place",
                 side_effect=[{"orderId": 7, "price": "161.5594"}, RuntimeError("stop")]) as place, \
             patch.object(rtrade.time, "sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                bot.repetitive_buy(162.6, 170.0)
        self.assertEqual(place.call_count, 2)

    def test_run_exception_cancels_all_rtrade_open_orders(self):
        bot = _bot()
        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade, "_trend_too_strong", return_value=False), \
             patch.object(bot, "_run_pair", side_effect=[RuntimeError("boom"), SystemExit]), \
             patch.object(rtrade.api, "cancel_open_orders") as mock_cancel, \
             patch.object(rtrade.time, "sleep"):
            with self.assertRaises(SystemExit):
                bot.run()
            mock_cancel.assert_any_call("SELL", "TAOUSDC", allowed_owners={"rtrade"})
            mock_cancel.assert_any_call("BUY", "TAOUSDC", allowed_owners={"rtrade"})

    def test_run_standing_aside_cancels_all_rtrade_open_orders(self):
        bot = _bot()
        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade, "_trend_too_strong", side_effect=[True, SystemExit]), \
             patch.object(rtrade.api, "cancel_open_orders") as mock_cancel, \
             patch.object(rtrade.time, "sleep"):
            with self.assertRaises(SystemExit):
                bot.run()
            mock_cancel.assert_any_call("SELL", "TAOUSDC", allowed_owners={"rtrade"})
            mock_cancel.assert_any_call("BUY", "TAOUSDC", allowed_owners={"rtrade"})

    def test_run_skips_cancel_and_uses_wait_for_order_when_no_orders_placed(self):
        bot = _bot()

        def abort_pair(_executor, _price):
            bot._round_placed_order = False
            return None, None

        with patch.object(rtrade.api, "get_current_price", side_effect=[100.0, SystemExit]), \
             patch.object(rtrade, "_trend_too_strong", return_value=False), \
             patch.object(bot, "_run_pair", side_effect=abort_pair), \
             patch.object(rtrade.api, "cancel_open_orders") as mock_cancel, \
             patch.object(rtrade.time, "sleep") as mock_sleep:
            with self.assertRaises(SystemExit):
                bot.run()
            mock_cancel.assert_not_called()
            mock_sleep.assert_called_once_with(rtrade.WAIT_FOR_ORDER)

    def test_run_pair_aborts_surviving_worker_when_opposite_side_hits_24h_limit(self):
        bot = _bot()
        sell_places = []
        buy_attempted = threading.Event()
        wait_tick = threading.Event()

        def fake_place(symbol, side, price, qty, **kwargs):
            ctx = kwargs.get("_outcome_context")
            if side == "BUY":
                if isinstance(ctx, dict):
                    ctx["reason"] = "qty_zero_after_policy"
                buy_attempted.set()
                return None
            sell_places.append((price, qty))
            return {"orderId": 42, "price": str(price)}

        def fake_sleep(_sec):
            buy_attempted.wait(timeout=2.0)
            for _ in range(400):
                if getattr(bot, "_round_aborted", False):
                    break
                wait_tick.wait(timeout=0.005)

        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place), \
             patch.object(rtrade, "_order_fully_filled", return_value=False), \
             patch.object(rtrade.mkt, "latest_fill_price", return_value=None), \
             patch.object(rtrade, "_preflight_routed_order", return_value=object()) as preflight, \
             patch.object(
                 rtrade, "_cancel_order_confirmed",
                 return_value=OrderStatus("canceled", 0.0, 0.0, 0.0, "CANCELED"),
             ) as cancel_confirmed, \
             patch.object(rtrade.time, "sleep", side_effect=fake_sleep):
            with ThreadPoolExecutor(max_workers=2) as executor:
                buy_res, sell_res = bot._run_pair(executor, 100.0)

        self.assertIsNone(buy_res)
        self.assertIsNone(sell_res)
        self.assertLessEqual(len(sell_places), 1, "SELL worker must not loop after BUY worker aborts")
        if sell_places:
            cancel_confirmed.assert_called_once_with("TAOUSDC", 42)
            preflight.assert_not_called()

    @staticmethod
    def _make_abort_if_place_stub(refusal_reason: str):
        venue_dispatches = []
        sell_reached_abort_check = threading.Event()

        def fake_place(symbol, side, price, qty, **kwargs):
            ctx = kwargs.get("_outcome_context")
            abort_if = kwargs.get("abort_if")
            if side == "BUY":
                sell_reached_abort_check.wait(timeout=1.0)
                if isinstance(ctx, dict):
                    ctx["reason"] = refusal_reason
                return None
            sell_reached_abort_check.set()
            if callable(abort_if) and abort_if():
                if isinstance(ctx, dict):
                    ctx["reason"] = "aborted_by_caller"
                return None
            venue_dispatches.append((side, price, qty))
            return {"orderId": 42, "price": str(price)}

        return fake_place, venue_dispatches

    def test_run_pair_aborts_surviving_leg_before_venue_dispatch_via_abort_if(self):
        bot = _bot()
        fake_place, venue_dispatches = self._make_abort_if_place_stub("qty_zero_after_policy")

        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place):
            with ThreadPoolExecutor(max_workers=2) as executor:
                buy_res, sell_res = bot._run_pair(executor, 100.0)

        self.assertIsNone(buy_res)
        self.assertIsNone(sell_res)
        self.assertEqual(venue_dispatches, [], "Surviving leg must abort before dispatching to venue")
        self.assertFalse(bot._round_placed_order)

    def test_run_pair_aborts_surviving_leg_on_balance_or_filter_refusals(self):
        for refusal in (
            "balance_unavailable",
            "insufficient_funds",
            "binance_filter_refused:quantity 0.0001 violates [0.0010, 9000.0]",
            "daily_limit",
            "medium_trend_qty_zero",
        ):
            with self.subTest(refusal=refusal):
                bot = _bot()
                fake_place, venue_dispatches = self._make_abort_if_place_stub(refusal)

                with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
                     patch.object(rtrade.mkt, "place", side_effect=fake_place), \
                     patch.object(rtrade.time, "sleep") as mock_sleep:
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        buy_res, sell_res = bot._run_pair(executor, 100.0)

                self.assertIsNone(buy_res)
                self.assertIsNone(sell_res)
                self.assertEqual(venue_dispatches, [])
                mock_sleep.assert_not_called()

    def test_live_pair_adapter_marks_insufficient_funds_when_partial_balance_fails_min_filter(self):
        executor = SimpleNamespace(free_balance=lambda _asset: 0.05)

        def refuse_min(*_args, **kwargs):
            kwargs["_outcome_context"].update(
                accepted=False, reason="below_min_notional", state="refused"
            )
            return None

        with _binance_mkt_env(executor, place_side_effect=refuse_min):
            venue = rtrade._LivePairVenue("TAOUSDC")
            ticket = venue.place_limit("BUY", 100.0, 1.0, "pair-buy")

        self.assertIsNone(ticket)
        self.assertEqual(venue.last_place_failure_reason("BUY"), "buy_insufficient_funds:USDC")

    def test_run_pair_exits_unfilled_trend_deferred_without_retry(self):
        bot = _bot()
        calls = {"BUY": 0, "SELL": 0}

        def fake_place(symbol, side, price, qty, **kwargs):
            calls[side] += 1
            ctx = kwargs.get("_outcome_context")
            if side == "BUY":
                if isinstance(ctx, dict):
                    ctx["reason"] = "qty_zero_after_policy"
                return None
            if isinstance(ctx, dict):
                ctx["reason"] = "trend_deferred"
            return None

        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place), \
             patch.object(rtrade.time, "sleep") as mock_sleep:
            with ThreadPoolExecutor(max_workers=2) as executor:
                buy_res, sell_res = bot._run_pair(executor, 100.0)

        self.assertIsNone(buy_res)
        self.assertIsNone(sell_res)
        self.assertLessEqual(calls["BUY"], 1)
        self.assertLessEqual(calls["SELL"], 1)
        self.assertGreaterEqual(calls["BUY"] + calls["SELL"], 1)
        mock_sleep.assert_not_called()

    def test_run_pair_exits_unfilled_defer_wait_without_retry(self):
        bot = _bot()
        calls = {"BUY": 0, "SELL": 0}

        def fake_place(symbol, side, price, qty, **kwargs):
            calls[side] += 1
            ctx = kwargs.get("_outcome_context")
            if isinstance(ctx, dict):
                ctx["reason"] = "defer_wait" if side == "SELL" else "DEFER_WAIT:whale_bid_wall"
            return None

        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place), \
             patch.object(rtrade.time, "sleep") as mock_sleep:
            with ThreadPoolExecutor(max_workers=2) as executor:
                buy_res, sell_res = bot._run_pair(executor, 100.0)

        self.assertIsNone(buy_res)
        self.assertIsNone(sell_res)
        self.assertLessEqual(calls["BUY"], 1)
        self.assertLessEqual(calls["SELL"], 1)
        self.assertGreaterEqual(calls["BUY"] + calls["SELL"], 1)
        mock_sleep.assert_not_called()

    def test_partial_fill_followed_by_abort_hedges_filled_portion_and_weighted_price(self):
        bot = _bot()
        placed_orders = []

        def fake_place(symbol, side, price, qty, **kwargs):
            placed_orders.append((side, price, qty))
            if len(placed_orders) == 1:
                return {"orderId": 101, "price": "98.0"}
            if side == "BUY":
                ctx = kwargs.get("_outcome_context")
                if isinstance(ctx, dict):
                    ctx["reason"] = "qty_zero_after_weight"
                return None
            return {"orderId": 102, "price": str(price)}

        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade, "_order_fully_filled", return_value=False), \
             patch.object(rtrade.mkt, "latest_fill_price", return_value=None), \
             patch.object(
                 rtrade, "_cancel_order_confirmed",
                 return_value=OrderStatus("canceled", 40.0, 3920.0, 0.1, "CANCELED"),
             ), \
             patch.object(rtrade, "_preflight_routed_order", return_value=object()), \
             patch.object(rtrade, "_followup_force", return_value=False), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place), \
             patch.object(rtrade.time, "sleep", return_value=None):
            res = bot.repetitive_buy(100.0, 101.0)

        self.assertEqual(res, 98.0)
        self.assertTrue(bot.is_buy_filled)
        # 1st call: initial BUY 100, 2nd call: replacement BUY 60 (refused), 3rd call: follow-up SELL 40
        self.assertEqual(len(placed_orders), 3)
        self.assertEqual(placed_orders[2][0], "SELL")
        self.assertAlmostEqual(placed_orders[2][2], 40.0, places=6)

    def test_startup_reconcile_from_cache_resumes_one_sided_or_cancels_pair(self):
        # Case 1: Only SELL open on reboot -> BUY had filled; the resting exit is adopted, not cancelled
        bot = _bot()
        resting = {"price": 103.5, "origQty": 2.5, "timestamp": 1_000.0, "clientOrderId": "RT_sell"}
        with patch.object(
            rtrade.api,
            "get_open_orders",
            side_effect=lambda side, sym, allowed_owners=None: {} if side == "BUY" else {501: resting},
        ), patch.object(rtrade, "RTRADE_FOLLOWUP_OFFSET_PCT", 0.005), \
             patch.object(rtrade.api, "cancel_open_orders") as mock_cancel:
            bot._reconcile_startup_from_cache()
        self.assertTrue(bot.is_buy_filled)
        self.assertFalse(bot.is_sell_filled)
        self.assertEqual(bot.filled_buy_price, round(103.5 / 1.005, 4))
        self.assertEqual(bot._exit, {"order_id": 501, "qty": 2.5, "price": 103.5, "entry_ts": 1_000.0})
        mock_cancel.assert_not_called()

        # Case 1b: BUY-first only -> a lone open BUY cannot be an exit; it is a leftover entry quote
        bot1b = _bot()
        with patch.object(rtrade, "RTRADE_PAIR_DIRECTIONS", ("BUY",)), patch.object(
            rtrade.api,
            "get_open_orders",
            side_effect=lambda side, sym, allowed_owners=None: {502: dict(resting)} if side == "BUY" else {},
        ), patch.object(rtrade.api, "cancel_open_orders") as mock_cancel1b:
            bot1b._reconcile_startup_from_cache()
        self.assertFalse(bot1b.is_sell_filled)
        self.assertIsNone(getattr(bot1b, "_exit", None))
        self.assertEqual(mock_cancel1b.call_count, 2)

        # Case 2: Both BUY and SELL open on reboot -> cancel both, neither side marked filled
        bot2 = _bot()
        with patch.object(
            rtrade.api,
            "get_open_orders",
            side_effect=lambda side, sym, allowed_owners=None: {
                601: {"price": 99.0, "clientOrderId": f"RT_{side.lower()}"}
            },
        ), patch.object(rtrade.api, "cancel_open_orders") as mock_cancel2:
            bot2._reconcile_startup_from_cache()
        self.assertFalse(bot2.is_buy_filled)
        self.assertFalse(bot2.is_sell_filled)
        self.assertEqual(mock_cancel2.call_count, 2)

    def test_startup_finds_the_unsold_lot_in_the_fills_and_gives_it_an_exit(self):
        # Four of the five lots lost in December were bought before a restart that found no resting exit.
        now = 1_798_700_000.0
        fill = lambda age_h, side, px, cid: {
            "side": side, "price": px, "quantity": 1.5, "timestamp": (now - age_h * 3600.0) * 1000.0, "clientOrderId": cid,
        }
        rows = [fill(30.0, "BUY", 176.6, "RT_0001"), fill(4.0, "BUY", 150.0, "TA_OR_0001"), fill(3.0, "BUY", 152.3, "RT_0002")]
        provider = SimpleNamespace(
            name="binance", resolve_venue_instrument_spec=lambda name, symbol: None,
            get_trade_orders=lambda side, symbol, since_s: [row for row in rows if row["side"] == side],
        )

        def restart(resting):
            bot = _bot()
            with patch.object(rtrade.mkt, "provider_by_name", return_value=provider), \
                 patch.object(rtrade.time, "time", return_value=now), \
                 patch.object(rtrade.api, "get_current_price", return_value=151.0), \
                 patch.object(rtrade.api, "get_open_orders",
                              side_effect=lambda side, sym, allowed_owners=None: resting if side == "SELL" else {}):
                bot._reconcile_startup_from_cache()
            return bot

        # The latest lot, for the time it has left since its fill. The one bought 30 hours ago is the fleet's.
        bot = restart({})
        self.assertEqual(bot._exit, {"order_id": None, "qty": 1.5, "price": 153.0615, "entry_ts": now - 3 * 3600.0})
        self.assertTrue(bot.is_buy_filled)
        # A resting exit is adopted with the time of the fill, not of its last placement.
        resting = {9: {"price": 153.1, "origQty": 1.5, "timestamp": now - 60.0, "clientOrderId": "RT_sell"}}
        self.assertEqual(restart(resting)._exit, {"order_id": 9, "qty": 1.5, "price": 153.1, "entry_ts": now - 3 * 3600.0})
        # A guard had placed only part of the lot (30 Dec 2026: 1.5111 of 3.0238): the whole lot is followed.
        resting[9]["origQty"] = 0.75
        self.assertEqual(restart(resting)._exit["qty"], 1.5)
        # Once it is sold there is nothing to follow.
        rows.append(fill(1.0, "SELL", 153.1, "RT_0003"))
        self.assertIsNone(restart({})._exit)

    def test_early_abort_short_circuits_stage3_profit_guard_when_opposite_leg_already_aborted(self):
        bot = _bot()
        bot._pair_precheck_pending = {"BUY", "SELL"}
        bot._pair_precheck_cond = threading.Condition(bot.lock)
        bot._round_aborted = False

        def _qty_decision(*_a, **_kw):
            # Opposite leg (BUY) aborts while SELL is in Stage 2 quantity_decision
            bot._round_aborted = True
            return SimpleNamespace(
                final_qty=1.0, refuse_reason=None, balance_asset="TAO",
                scale_applied=False, applied_scale=1.0,
            )

        provider = SimpleNamespace(
            name="Binance",
            validate_symbol=lambda _s: None,
            guards_internally=lambda: False,
            get_orders=lambda *_a, **_kw: [],
            split_symbol=lambda _s: ("TAO", "USDC"),
            round_price=lambda _s, p: float(p),
            round_quantity=lambda _s, q: float(q),
            quantity_decision=_qty_decision,
        )
        instrument = inst_mod.Instrument(
            "TAOUSDC", "TAOUSDC", "Binance", base="TAO", quote="USDC",
            api=SimpleNamespace(provider_by_name=lambda _p: provider),
        )
        outcome_ctx = {}
        with patch.object(inst_mod.order_guard, "get_profit_guard_mode_cfg", return_value="off"), \
             patch.object(inst_mod.order_guard, "get_margin_cfg", return_value=0.01), \
             patched_profit_gate(side_effect=AssertionError("Stage 3 profit guard must not run after early abort")) as pg_mock, \
             patch.object(rtrade.mkt, "place", side_effect=lambda sym, side, px, qty, **kw: instrument.place(side, px, qty, **kw)):
            res = bot._place_legacy_side_order(
                "SELL", False, lambda: False, 250.0, 1.0, 5.0, None, outcome_ctx,
            )

        self.assertIsNone(res)
        self.assertEqual(outcome_ctx.get("reason"), "aborted_by_caller")
        pg_mock.assert_not_called()

    def test_buy_first_round_quotes_no_sell_and_follows_the_exit_until_it_fills(self):
        bot = _bot()
        places, bypasses = [], []
        price = [100.0]

        def fake_place(symbol, side, px, qty, **kwargs):
            places.append((side, px, qty, kwargs.get("kind"), kwargs.get("force")))
            bypasses.append(set(kwargs["bypass_guards"]))
            price[0] = 99.4  # The market is still under the fill when the exit is priced.
            return {"orderId": len(places), "price": str(px)}

        statuses = [
            OrderStatus("closed", 40.0, 3974.4, 0.1),  # The venue placed and filled 40 of the 100 asked for.
            OrderStatus("open", 0.0, 0.0, 0.0),
            OrderStatus("closed", 40.0, 3994.27, 0.1),
        ]
        with patch.object(rtrade, "RTRADE_PAIR_DIRECTIONS", ("BUY",)), \
             patch.object(rtrade, "RTRADE_FOLLOWUP_OFFSET_PCT", 0.005), \
             patch.object(rtrade, "RTRADE_BYPASS_PROFIT_GUARD", False), \
             patch.object(rtrade.api, "get_current_price", side_effect=lambda _sym: price[0]), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place), \
             patch.object(rtrade, "_order_fully_filled", return_value=True), \
             patch.object(rtrade, "_followup_force", return_value=False), \
             patch.object(rtrade.mkt, "order_status", side_effect=statuses), \
             patch.object(rtrade.time, "sleep", return_value=None):
            with ThreadPoolExecutor(max_workers=2) as executor:
                buy_res, sell_res = bot._run_pair(executor, 100.0)

        # One entry quote 0.64% under the price, then the exit 0.5% over the fill for what was filled; the
        # SELL leg quoted nothing of its own.
        self.assertEqual(places, [
            ("BUY", 99.36, 100.0, "rtrade_legacy_quote", False),
            ("SELL", 99.8568, 40.0, "rtrade_followup", False),
        ])
        self.assertEqual((buy_res, sell_res), (99.36, 99.8568))
        # The entry keeps the profit reference; neither order is sized by the 24h quantity budget.
        self.assertEqual(bypasses, [{"GLLM1", "G_QLIMIT1"}, {"G_PROF", "GLLM1", "G_QLIMIT1"}])
        self.assertIsNone(bot._exit)

    def test_follow_exit_puts_a_cancelled_exit_back_and_closes_at_market_after_the_time_limit(self):
        bot = _bot()
        bot._exit = {"order_id": 7, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        places = []

        def fake_place(symbol, side, price, qty, **kwargs):
            places.append((side, price, qty, kwargs.get("force")))
            return {"orderId": 7 + len(places)}

        now = [1_100.0]
        sleeps = []

        def fake_sleep(sec):
            sleeps.append(sec)
            now[0] += sec
            if len(sleeps) == 2:  # The second wait runs past the time limit.
                now[0] = 1_000.0 + 12 * 3600.0

        with patch.object(rtrade, "RTRADE_FOLLOWUP_HOURS", 12), \
             patch.object(rtrade.api, "get_open_orders", return_value={}), \
             patch.object(rtrade.time, "time", side_effect=lambda: now[0]), \
             patch.object(rtrade.time, "sleep", side_effect=fake_sleep), \
             patch.object(rtrade.api, "get_current_price", return_value=97.0), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place), \
             patch.object(rtrade.mkt, "order_status",
                          side_effect=[OrderStatus("canceled", 4.0, 402.0, 0.0), OrderStatus("open", 0.0, 0.0, 0.0)]), \
             patch.object(rtrade, "_cancel_order_confirmed",
                          return_value=OrderStatus("canceled", 1.0, 100.5, 0.0)) as cancel:
            result = bot._follow_exit("SELL", bot.mark_sell_filled)

        # Someone cancelled the exit after 4 of 10 filled: the other 6 go back at the same price. When the
        # 12 hours are over the order is cancelled (1 more had filled) and the last 5 are sold at market.
        self.assertEqual(places, [("SELL", 100.5, 6.0, False), ("SELL", 97.0, 5.0, True)])
        cancel.assert_called_once_with("TAOUSDC", "8")
        self.assertEqual(result, 97.0)
        self.assertTrue(bot.is_sell_filled)
        self.assertIsNone(bot._exit)

    def test_follow_exit_retries_a_refused_exit_and_leaves_a_lot_that_missed_its_close_to_the_fleet(self):
        bot = _bot()
        bot._exit = {"order_id": None, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        now = [1_100.0]
        sleeps = []

        def fake_sleep(sec):
            sleeps.append(sec)
            now[0] = max(now[0] + sec, 1_000.0 + 12 * 3600.0)

        with patch.object(rtrade, "RTRADE_FOLLOWUP_HOURS", 12), \
             patch.object(rtrade.api, "get_open_orders", return_value={}), \
             patch.object(rtrade.time, "time", side_effect=lambda: now[0]), \
             patch.object(rtrade.time, "sleep", side_effect=fake_sleep), \
             patch.object(rtrade.api, "get_current_price", return_value=97.0), \
             patch.object(rtrade.mkt, "place", return_value=None) as place:
            self.assertIsNone(bot._follow_exit("SELL", bot.mark_sell_filled))

        # Before the limit a refusal only waits and tries again; past it the market close is tried on every wait
        # for as long as the lot is rtrade's (5 minutes), and then never again: it would sell at a loss, late.
        attempts = [call.kwargs["force"] for call in place.call_args_list]
        close_window = rtrade.ISOLATED_LOT_HOLD_SEC["rtrade"] - 12 * 3600.0
        self.assertEqual(attempts, [False] + [True] * math.ceil(close_window / rtrade.WAIT_FOR_ORDER))
        self.assertEqual(set(place.call_args_list[0].kwargs["bypass_guards"]), {"G_PROF", "GLLM1", "G_QLIMIT1"})
        self.assertEqual(set(place.call_args_list[1].kwargs["bypass_guards"]), {"all"})
        self.assertEqual(set(sleeps), {rtrade.WAIT_FOR_ORDER})
        self.assertFalse(bot.is_sell_filled)
        self.assertIsNone(bot._exit)

    def test_a_lot_past_its_time_is_never_closed_at_market(self):
        # rtrade was down when the 12 hours ended: the resting exit goes and nothing is sold at a loss.
        bot = _bot()
        bot._exit = {"order_id": 7, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        with patch.object(rtrade.time, "time", return_value=1_000.0 + 14 * 3600.0), \
             patch.object(rtrade.time, "sleep"), \
             patch.object(rtrade, "_cancel_order_confirmed", return_value=OrderStatus("canceled", 0.0, 0.0, 0.0)) as cancel, \
             patch.object(rtrade.mkt, "place") as place:
            self.assertIsNone(bot._follow_exit("SELL", bot.mark_sell_filled))
        cancel.assert_called_once_with("TAOUSDC", 7)
        place.assert_not_called()
        self.assertIsNone(bot._exit)

    def _follow_exit_on_a_clock(self, bot, *, open_orders, statuses, places):
        """Run ``_follow_exit`` on a clock the sleeps move; return ``(result, placed, longest heartbeat gap)``."""
        now, beats, placed = [1_100.0], [1_100.0], []

        def fake_place(_symbol, side, price, qty, **_kwargs):
            placed.append((side, price, qty, now[0]))
            now[0] += 5.0  # The guards and the venue take seconds, on top of the wait that follows.
            return places.pop(0)

        with patch.object(rtrade, "RTRADE_FOLLOWUP_HOURS", 12), \
             patch.object(rtrade.time, "time", side_effect=lambda: now[0]), \
             patch.object(rtrade.time, "sleep", side_effect=lambda sec: now.__setitem__(0, now[0] + sec)), \
             patch.object(rtrade, "_touch_rtrade_heartbeat", side_effect=lambda: beats.append(now[0])), \
             patch.object(rtrade.api, "get_open_orders",
                          side_effect=lambda side, sym, strict=False, allowed_owners=None: open_orders(now[0])), \
             patch.object(rtrade.mkt, "place", side_effect=fake_place), \
             patch.object(rtrade.mkt, "order_status", side_effect=lambda _sym, oid: statuses[oid].pop(0)):
            result = bot._follow_exit("SELL", bot.mark_sell_filled)
        return result, placed, max(b - a for a, b in zip(beats, beats[1:] + [now[0]]))

    def test_follow_exit_keeps_the_heartbeat_alive_while_it_waits_out_a_refusal(self):
        # 30 Dec 2026: seven restarts in a day, each 180 s after a deferred exit, and the lot lost its exit.
        bot = _bot()
        bot._exit = {"order_id": None, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        result, placed, longest_gap = self._follow_exit_on_a_clock(
            bot, open_orders=lambda _now: {}, places=[None, {"orderId": 8}],
            statuses={"8": [OrderStatus("closed", 10.0, 1005.0, 0.0)]},
        )
        stale_after = next(
            float(line.split("|")[5]) for line in Path(rtrade.__file__).with_name("procs.conf").read_text().splitlines()
            if line.startswith("rtrade.py|")
        )
        self.assertLess(longest_gap, stale_after / 2)
        self.assertGreaterEqual(placed[1][3] - placed[0][3], rtrade.RTRADE_PLACE_FAILURE_BACKOFF_SEC)
        self.assertEqual(result, 100.5)

    def test_follow_exit_follows_an_exit_another_bot_put_back_under_a_new_id(self):
        # tradeall preempts the exit and restores it ~20 s later: a second exit would sell the lot twice.
        bot = _bot()
        bot._exit = {"order_id": 7, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        result, placed, _gap = self._follow_exit_on_a_clock(
            bot, open_orders=lambda now: {9: {"price": 100.5}} if now >= 1_120.0 else {}, places=[],
            statuses={"7": [OrderStatus("canceled", 0.0, 0.0, 0.0)],
                      "9": [OrderStatus("open", 0.0, 0.0, 0.0), OrderStatus("closed", 10.0, 1005.0, 0.0)]},
        )
        self.assertEqual(placed, [])
        self.assertEqual(result, 100.5)
        self.assertTrue(bot.is_sell_filled)

    def test_follow_exit_places_nothing_while_the_open_orders_cannot_be_read(self):
        # A failed read is not "no exit is resting": a second exit would sell another buyer's lot.
        bot = _bot()
        bot._exit = pending = {"order_id": None, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        with patch.object(rtrade.mkt, "open_orders", side_effect=RuntimeError("-2015")), \
             patch.object(rtrade.time, "time", return_value=1_100.0), \
             patch.object(rtrade.time, "sleep"), \
             patch.object(rtrade.mkt, "place", side_effect=AssertionError("a second exit")), \
             self.assertRaisesRegex(RuntimeError, "-2015"):
            bot._follow_exit("SELL", bot.mark_sell_filled)
        self.assertEqual(bot._exit, pending)  # The main loop follows it again.

    def test_follow_exit_sells_the_rest_of_a_lot_a_guard_scaled_down(self):
        # 30 Dec 2026 14:26: a guard halved the exit, its fill read as the whole lot and 1.51 TAO stayed behind.
        bot = _bot()
        bot._exit = {"order_id": 7, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        result, placed, _gap = self._follow_exit_on_a_clock(
            bot, open_orders=lambda _now: {}, places=[{"orderId": 8}],
            statuses={"7": [OrderStatus("closed", 5.0, 502.5, 0.0)], "8": [OrderStatus("closed", 4.99, 501.5, 0.0)]},
        )
        self.assertEqual([p[:3] for p in placed], [("SELL", 100.5, 5.0)])
        self.assertEqual(result, 100.5)

    def test_run_keeps_a_pending_exit_through_a_strong_trend_and_an_error(self):
        bot = _bot()
        bot._exit = {"order_id": 7, "qty": 10.0, "price": 100.5, "entry_ts": 1_000.0}
        bot.buy_filled = True
        with patch.object(rtrade.api, "get_current_price", return_value=100.0), \
             patch.object(rtrade, "_trend_too_strong", return_value=True) as trend, \
             patch.object(bot, "_run_pair", side_effect=[RuntimeError("boom"), SystemExit]) as run_pair, \
             patch.object(rtrade.api, "cancel_open_orders") as mock_cancel, \
             patch.object(rtrade.time, "sleep"):
            with self.assertRaises(SystemExit):
                bot.run()
        trend.assert_not_called()
        self.assertEqual(run_pair.call_count, 2)
        mock_cancel.assert_not_called()
        self.assertTrue(bot.is_buy_filled)


# ---------------------------------------------------------------------------
# Consolidated from tests/test_thread_behavior.py
# ---------------------------------------------------------------------------


_TB_SYMBOLS = ["BTCUSDC"]


def _saved_file(tmp_dir, price, ts_ms=None):
    ts_ms = ts_ms or int(time.time() * 1000)
    fname = os.path.join(tmp_dir, "cache_current_price.json")
    with open(fname, "w") as f:
        json.dump({
            "items": {"BTCUSDC": [[ts_ms, price]]},
            "fetchtime": {"BTCUSDC": ts_ms},
        }, f)
    return fname




class TestFallbackThreadBehavior(TempDirTestCase):
    def setUp(self):
        super().setUp()
        cm.CacheFactory.remove("CurrentPrice")
        self.managers = []

    def tearDown(self):
        for manager in self.managers:
            manager.shutdown()
        cm.CacheFactory.remove("CurrentPrice")
        super().tearDown()

    def _manager(self, filename, sync_ts, api_mock):
        manager = cm.CacheCurrentPriceManager(sync_ts=sync_ts, symbols=_TB_SYMBOLS, filename=filename, ws_manager=None, api_client=api_mock, market_api=api_mock)
        manager.WS_TIMEOUT_SEC = max(manager.WS_TIMEOUT_SEC, float(sync_ts) * 3.0)
        self.managers.append(manager)
        manager.periodic_sync(save_state=False)
        return manager

    def test_loaded_cache_not_overwritten_immediately(self):
        fname = _saved_file(self.tmp, price=99000.0)
        api_mock = MagicMock()
        api_mock.get_current_price.return_value = 50000.0

        mgr = self._manager(fname, sync_ts=9999, api_mock=api_mock)

        with mgr.lock:
            entries = mgr.cache.get("BTCUSDC", [])

        self.assertTrue(entries, "empty cache after loading from file")
        self.assertEqual(entries[0][1], 99000.0)
        api_mock.get_current_price.assert_not_called()

    def test_ws_healthy_skips_http_poll(self):
        fname = _saved_file(self.tmp, price=55000.0)
        api_mock = MagicMock()
        api_mock.get_current_price.return_value = 55000.0

        mgr = self._manager(fname, sync_ts=1, api_mock=api_mock)
        mgr._ws_last_event_ts = time.time()

        time.sleep(2.5)
        api_mock.get_current_price.assert_not_called()

    def test_ws_dead_triggers_http_poll(self):
        fname = _saved_file(self.tmp, price=55000.0)
        api_mock = MagicMock()
        api_mock.get_current_price.return_value = 55000.0

        mgr = self._manager(fname, sync_ts=1, api_mock=api_mock)
        mgr._ws_last_event_ts = 0.0

        time.sleep(2.5)
        api_mock.get_current_price.assert_called()

    def test_ws_recovery_stops_polling(self):
        fname = _saved_file(self.tmp, price=55000.0)
        api_mock = MagicMock()
        api_mock.get_current_price.return_value = 55000.0

        mgr = self._manager(fname, sync_ts=1, api_mock=api_mock)
        mgr._ws_last_event_ts = 0.0

        time.sleep(1.5)
        self.assertGreater(api_mock.get_current_price.call_count, 0)

        api_mock.get_current_price.reset_mock()
        mgr._ws_last_event_ts = time.time()

        time.sleep(2.5)
        self.assertEqual(api_mock.get_current_price.call_count, 0)

    def test_shutdown_stops_waiting_thread(self):
        fname = _saved_file(self.tmp, price=55000.0)
        manager = self._manager(fname, sync_ts=9999, api_mock=MagicMock())
        self.assertTrue(manager.thread.is_alive())
        self.assertTrue(manager.shutdown(timeout=1.0))
        self.assertIsNone(manager.thread)
