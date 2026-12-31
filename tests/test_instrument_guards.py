"""Tests for the provider-agnostic safeguards in Instrument.place.

Coverage includes the daily cap and anti-spam guard, rapid-fire cooldown,
instantaneous trend gate, and fleet-wide outcome journal. These checks apply to
providers whose guards_internally() returns False. Providers that explicitly own
their guard chain bypass this shared layer.

The minimal in-memory fake provider is fully isolated from the network and uses
the default guards_internally() == False contract.
"""

import contextlib
import glob
import instrument as _inst_mod
import io
import json
import order_guard
import order_lifecycle as outcomes_log
import order_retry as oq
import order_retry_worker as worker
import os
import pytest
import threading
import time
import unittest
from active_intents import build_active_intent_index, format_summary
from guard_hierarchy import (
    BaseGuard,
    GUARD_CATEGORIES,
    GUARD_REGISTRY,
    IntelligenceGuard,
    LLMGuard,
    OperationalGuard,
    ProfitGuard,
    QuantLimitGuard,
    TrendGuard,
    normalize_bypassed_guards,
)
from instrument import Instrument, _parse_bool_flag
from market_regime import MarketRegimeContext, MarketRegimeDecision
from order_lifecycle import extract_order_restore_params, restore_cancelled_orders
from providers.market_api import MarketApi, MarketDataProvider
from providers.quantity import decide_quantity
from providers.strategy_executor import OrderReconciliationCapabilities, SubmissionRefused
from strategies.position_exit_manager import (
    ExitAction,
    PositionExitConfig,
    PositionExitManager,
    PositionSnapshot,
)
from tests.conftest import (
    DummySpotExecutionProvider,
    TempDirTestCase,
    make_test_regime_context as _build_test_context,
    patched_profit_gate,
    set_profit_gate,
)
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch




SYMBOL = "ZZZFAKEUSD"


class _FakeProvider(MarketDataProvider):
    """Minimal in-memory provider whose guards are handled by Instrument."""

    def __init__(
        self,
        name="FakeVenue",
        price=100.0,
        *,
        live=True,
        policy_cap=None,
        window_ref=None,
        supports=False,
        free_bal=1_000_000.0,
        fee_cap=None,
        place_fn=None,
        filter_refusal_fn=None,
        adjust_price_fn=None,
        defers_cancel=False,
        reconcile_caps=None,
        requires_permit=False,
        supports_biz_min=False,
    ):
        self._name = name
        self._price = price
        self.live = live
        self._policy_cap = policy_cap
        self._window_ref = window_ref
        self._supports = supports
        self._free_bal = free_bal
        self._fee_cap = fee_cap
        self._place_fn = place_fn
        self._filter_refusal_fn = filter_refusal_fn
        self._adjust_price_fn = adjust_price_fn
        self._defers_cancel = defers_cancel
        self._reconcile_caps = reconcile_caps
        self._requires_permit = requires_permit
        self._supports_biz_min = supports_biz_min
        self.state_prepared = 0
        self.state_validated = 0
        self.preflight_calls = []
        self._orders = []   # [{"side","price","qty","timestamp"(ms)}]
        self.placed = []    # REAL calls to place_order (after every gate)
        self.status_calls = []

    @property
    def name(self):
        return self._name

    def requires_cache_permit(self):
        return self._requires_permit

    def supports_business_minimum(self):
        return self._supports_biz_min

    def prepare_order_state(self):
        self.state_prepared += 1
        return {"snap": self.state_prepared}

    def validate_order_state(self, state):
        self.state_validated += 1
        assert state == {"snap": 1}

    def preflight_order(self, symbol, side, qty, price=None, **kwargs):
        if self._requires_permit:
            self.preflight_calls.append((symbol, side, qty, price, kwargs))
            return {"permit_qty": qty, "seq": len(self.preflight_calls)}
        return super().preflight_order(symbol, side, qty, price=price, **kwargs)

    def execution_enabled(self):
        if callable(self.live):
            return self.live()
        return self.live

    def get_current_price(self, symbol):
        return self._price

    def supports_symbol(self, symbol):
        return self._supports

    def free_balance(self, asset):
        return self._free_bal

    def defers_smart_cancellation(self):
        return self._defers_cancel

    def reconciliation_capabilities(self):
        if self._reconcile_caps is not None:
            return self._reconcile_caps
        return super().reconciliation_capabilities()

    def policy_cap_quantity(self, symbol, side, price, qty, available_qty, **kwargs):
        if self._policy_cap is not None:
            return self._policy_cap(symbol, side, price, qty, available_qty, **kwargs) if callable(self._policy_cap) else self._policy_cap
        return super().policy_cap_quantity(symbol, side, price, qty, available_qty, **kwargs)

    def fee_cap_quantity(self, symbol, side, price, available_qty):
        if self._fee_cap is not None:
            return self._fee_cap
        return super().fee_cap_quantity(symbol, side, price, available_qty)

    def order_filter_refusal(self, *args, **kwargs):
        if self._filter_refusal_fn is not None:
            return self._filter_refusal_fn(*args, **kwargs)
        return super().order_filter_refusal(*args, **kwargs)

    def adjust_order_price(self, symbol, side, price, cancel_opposite=True):
        if self._adjust_price_fn is not None:
            return self._adjust_price_fn(self, symbol, side, price, cancel_opposite=cancel_opposite)
        return super().adjust_order_price(symbol, side, price, cancel_opposite=cancel_opposite)

    def profit_guard_window_ref(self, symbol, side, safeback_sec, **kwargs):
        if self._window_ref is not None:
            return self._window_ref
        return super().profit_guard_window_ref(symbol, side, safeback_sec, **kwargs)

    def get_orders(self, symbol, side, since_s, *, authoritative=False, publish_cache=False):
        cutoff_ms = time.time() * 1000 - since_s * 1000
        out = [o for o in self._orders
              if o["symbol"] == symbol and o["timestamp"] >= cutoff_ms]
        if side:
            out = [o for o in out if o["side"] == side.upper()]
        return out

    def place_order(self, symbol, side, price, qty, **kwargs):
        if self._place_fn is not None:
            return self._place_fn(self, symbol, side, price, qty, **kwargs)
        self.placed.append((symbol, side, price, qty, kwargs))
        return {"orderId": len(self.placed)}

    def order_status(self, symbol, order_id):
        self.status_calls.append((symbol, order_id))
        raise AssertionError("Instrument.place must not poll terminal status")

    def guards_internally(self):
        return False

    def seed_trade(self, side, age_sec=0.0, price=100.0, qty=1.0, symbol=SYMBOL):
        self._orders.append({"symbol": symbol, "side": side.upper(), "price": price,
                             "qty": qty, "timestamp": (time.time() - age_sec) * 1000})


class _GuardsInternallyProvider(_FakeProvider):
    """Provider with its own guard chain; Instrument must skip shared guards."""
    def guards_internally(self):
        return True


class _ZeroPolicyProvider(_FakeProvider):
    def policy_cap_quantity(self, *args, **kwargs):
        return 0.0


class InstrumentGuardsTestCase(TempDirTestCase):
    def setUp(self):
        super().setUp()
        # Isolate the outcome journal and execution audit from the production logger directory.
        self._log_tmp = os.path.join(self.tmp, "logs")
        os.makedirs(self._log_tmp, exist_ok=True)
        self._orig_log_dir = outcomes_log.ORDER_OUTCOMES_LOG_DIR
        outcomes_log.ORDER_OUTCOMES_LOG_DIR = self._log_tmp
        self._orig_exec_audit_dir = _inst_mod._EXECUTION_AUDIT.directory
        _inst_mod._EXECUTION_AUDIT.directory = self._log_tmp
        # The re-placement queue: isolated -- Instrument.place() enqueues on failure, and
        # these tests trigger many expected failures (cooldown/daily-limit) -> they must NOT
        # pollute the real cachedb/order_retry_queue.jsonl.
        for _attr in ("QUEUE_FILE", "LOCK_FILE", "RETRY_ENABLED", "RETRY_DEDUP"):
            self.addCleanup(setattr, oq, _attr, getattr(oq, _attr))
        oq.QUEUE_FILE = os.path.join(self.tmp, "order_retry_queue.jsonl")
        oq.LOCK_FILE = os.path.join(self.tmp, "order_retry_queue.lock")
        # Explicit pin -- the tests must not depend on the kill switch in the live config
        oq.RETRY_ENABLED = True
        oq.RETRY_DEDUP = True
        self._clear_state()

    def _clear_state(self):
        open(oq.QUEUE_FILE, 'w').close()
        for f in glob.glob(os.path.join(self._log_tmp, "order_outcomes_*.log")):
            os.remove(f)

    def tearDown(self):
        outcomes_log.ORDER_OUTCOMES_LOG_DIR = self._orig_log_dir
        _inst_mod._EXECUTION_AUDIT.directory = self._orig_exec_audit_dir
        super().tearDown()

    def _inst(self, provider, params=None):
        api = MarketApi([provider])
        return Instrument(name="ZZZFAKE", symbol=SYMBOL, provider=provider.name.lower(),
                          base="ZZZFAKE", quote="USD", params=params, api=api)

    def _log_lines(self):
        files = glob.glob(os.path.join(self._log_tmp, "order_outcomes_*.log"))
        lines = []
        for f in files:
            with open(f) as fh:
                lines.extend(fh.read().splitlines())
        return lines

    def test_provider_balance_routing_and_disabled_execution(self):
        with self.subTest("disabled_execution_never_creates_a_later_live_retry"):
            provider = _FakeProvider(live=False)
            instrument = self._inst(provider)

            self.assertIsNone(instrument.place("BUY", 100.0, 1.0))
            self.assertEqual(provider.placed, [])
            self.assertEqual(oq.load_all(), [])

            provider.live = True
            stats = worker.process_once(MarketApi([provider]), now=time.time() + 1000.0)
            self.assertEqual(stats["attempted"], 0)
            self.assertEqual(provider.placed, [])
            self.assertEqual(oq.load_all(), [])

    def test_live_producer_retains_sole_submit_after_lease_expiry(self):

        entered_provider = threading.Event()
        release_provider = threading.Event()

        def _blocking_place(prov, symbol, side, price, qty, **kwargs):
            entered_provider.set()
            if not release_provider.wait(timeout=5.0):
                raise TimeoutError("test did not release the provider")
            prov.placed.append((symbol, side, price, qty, kwargs))
            return {"orderId": "producer-only"}

        provider = _FakeProvider(
            name="Recoverable",
            reconcile_caps=OrderReconciliationCapabilities(
                lookup_by_client_order_id=True,
                status_by_order_id=True,
                cancel_by_order_id=True,
                list_open_orders=True,
            ),
            place_fn=_blocking_place,
        )
        instrument = self._inst(provider)
        result = {}
        errors = []

        def produce():
            try:
                result["order"] = instrument.place(
                    "BUY", 100.0, 1.0, smart=False,
                    wait_for_trend=False, bypass_guards={"profit_guard"})
            except BaseException as exc:  # noqa: BLE001 - Captured for the assertion.
                errors.append(exc)

        producer = threading.Thread(target=produce, name="instrument-producer")
        producer.start()
        self.assertTrue(entered_provider.wait(timeout=5.0))
        pending = oq.load_all()[0]

        # Advance beyond the complete producer lease without sleeping. The PID and
        # process-start identity still prove that the original producer is alive,
        # so the worker must not perform a second external submission.
        stats = worker.process_once(
            MarketApi([provider]),
            now=max(
                float(pending["claim_until"]) + 1.0,
                float(pending["created_ts"]) + oq.RETRY_INTERVAL_SEC + 1.0,
            ))
        self.assertEqual(stats["attempted"], 0)
        self.assertEqual(provider.placed, [])

        release_provider.set()
        producer.join(timeout=2.0)
        self.assertFalse(producer.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result["order"]["orderId"], "producer-only")
        self.assertEqual(len(provider.placed), 1)
        tracked = oq.load_all()
        self.assertEqual(len(tracked), 1)
        self.assertEqual(tracked[0]["lifecycle"], "accepted")
        self.assertEqual(tracked[0]["order_id"], "producer-only")

    # -- Daily cap and safeback. ----------------------------------------------
    def test_daily_cap_and_safeback_behaviors(self):
        with self.subTest("daily_limit_blocks_after_30_orders_in_24h"):
            p = _FakeProvider()
            inst = self._inst(p)
            for _ in range(30):
                p.seed_trade("BUY", age_sec=4000.0)
            order = inst.place("BUY", 100.0, 1.0)
            self.assertIsNone(order)
            self.assertEqual(p.placed, [])
            lines = self._log_lines()
            self.assertTrue(any("|refused|daily_limit|" in l for l in lines), lines)

        with self.subTest("daily_limit_24h_window_ignores_older_trades_even_with_safeback_seconds"):
            p = _FakeProvider()
            inst = self._inst(p)
            for _ in range(60):
                p.seed_trade("BUY", age_sec=5 * 24 * 3600)   # 5 days ago -> OUTSIDE 24h GO1 window.
            order = inst.place("BUY", 100.0, 1.0, safeback_seconds=14 * 24 * 3600 + 60)
            self.assertIsNotNone(order)

        with self.subTest("recent_trade_below_daily_limit_does_not_block_buy_or_sell"):
            self._clear_state()
            for side in ("BUY", "SELL"):
                p_ok = _FakeProvider()
                p_ok.seed_trade(side, age_sec=2.0)
                inst_ok = self._inst(p_ok)
                order = inst_ok.place(side, 100.0, 1.0, bypass_guards={"profit_guard"})
                self.assertIsNotNone(order)
                self.assertEqual(len(p_ok.placed), 1)

        with self.subTest("bypass_profit_guard_does_not_skip_daily_limit"):
            p = _FakeProvider()
            for _ in range(30):
                p.seed_trade("BUY", age_sec=4000.0)
            inst = self._inst(p)
            order = inst.place("BUY", 100.0, 1.0, bypass_guards={"profit_guard"})
            self.assertIsNone(order)   # The daily cap stays active even with profit_guard bypass.

    def test_reference_only_bypass_behaviors(self):
        with self.subTest("keeps_quantity_policy_active"):
            quantity_calls = []
            p = _FakeProvider(
                policy_cap=lambda sym, side, px, q, avail, **_kw: quantity_calls.append((sym, side, px, q, avail)) or 0.25
            )
            p.seed_trade("SELL", age_sec=400.0, price=100.0)
            inst = self._inst(p)

            blocked = inst.place(
                "BUY", 101.0, 1.0, smart=False, caller_owns_retry=True)
            allowed = inst.place(
                "BUY", 101.0, 1.0, smart=False, caller_owns_retry=True,
                bypass_guards={"G_PROF"})

            self.assertIsNone(blocked, "the normal guard must block a BUY above a SELL")
            self.assertIsNotNone(allowed)
            self.assertEqual(len(quantity_calls), 1)
            self.assertEqual(p.placed[0][3], 0.25)

        with self.subTest("does_not_skip_daily_limit"):
            p = _FakeProvider()
            for _ in range(30):
                p.seed_trade("BUY", age_sec=4000.0)
            order = self._inst(p).place(
                "BUY", 100.0, 1.0,
                bypass_guards={"G_PROF"},
                caller_owns_retry=True)
            self.assertIsNone(order)
            self.assertEqual(p.placed, [])

        with self.subTest("is_ignored_for_sell"):
            p = _FakeProvider()
            p.seed_trade("BUY", age_sec=400.0, price=100.0)

            order = self._inst(p).place(
                "SELL", 99.0, 1.0,
                smart=False,
                bypass_guards={"G_PROF"},
                caller_owns_retry=True)

            self.assertIsNone(order, "a SELL below the BUY reference must be blocked")
            self.assertEqual(p.placed, [])
            lines = self._log_lines()
            self.assertTrue(any("|refused|profit_guard|" in line for line in lines), lines)

    def test_quantity_policy_bypass_behaviors(self):
        with self.subTest("is_sell_only_and_keeps_profit_guard"):
            self._clear_state()
            policy_calls = []
            p = _FakeProvider(policy_cap=lambda *args, **kwargs: policy_calls.append((args, kwargs)) or 0.0)
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            inst = self._inst(p)

            loss = inst.place(
                "SELL", 99.0, 1.0, smart=False, caller_owns_retry=True,
                bypass_guards={"G_QLIMIT1"})
            profit = inst.place(
                "SELL", 102.0, 1.0, smart=False, caller_owns_retry=True,
                bypass_guards={"G_QLIMIT1"})

            self.assertIsNone(loss, "the quantity bypass must not skip the profit guard")
            self.assertIsNotNone(profit)
            self.assertEqual(policy_calls, [], "the weight policy must be skipped only on a SELL")
            self.assertEqual(p.placed[0][3], 1.0)

        with self.subTest("is_ignored_for_buy"):
            self._clear_state()
            p = _ZeroPolicyProvider()
            p.seed_trade("SELL", age_sec=400.0, price=100.0)
            order = self._inst(p).place(
                "BUY", 98.0, 1.0, smart=False, caller_owns_retry=True,
                bypass_guards={"G_QLIMIT1"})

            self.assertIsNone(order)
            self.assertEqual(p.placed, [])

        with self.subTest("is_allowed_for_assetguardian_buy"):
            self._clear_state()
            p = _ZeroPolicyProvider()
            p.seed_trade("SELL", age_sec=400.0, price=100.0)
            order = self._inst(p).place(
                "BUY", 98.0, 1.0, smart=False, caller_owns_retry=True,
                bypass_guards={"G_QLIMIT1"}, module="assetguardian")

            self.assertIsNotNone(order)
            self.assertEqual(len(p.placed), 1)
            self.assertEqual(p.placed[0][3], 1.0)

        with self.subTest("keeps_balance_and_fee_caps"):
            self._clear_state()
            p = _FakeProvider(
                free_bal=1.0,
                policy_cap=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("policy must be bypassed")),
                fee_cap=0.9,
            )
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            order = self._inst(p).place(
                "SELL", 102.0, 2.0, smart=False, caller_owns_retry=True,
                bypass_guards={"G_QLIMIT1"})

            self.assertIsNotNone(order)
            self.assertEqual(p.placed[0][3], 0.9)

    def test_intent_lifecycle_persistence_and_response_loss(self):
        with self.subTest("first_order_allowed_and_logged"):
            self._clear_state()
            p = _FakeProvider()
            inst = self._inst(p)
            order = inst.place("BUY", 100.0, 1.0)
            self.assertIsNotNone(order)
            self.assertEqual(len(p.placed), 1)
            lines = self._log_lines()
            self.assertTrue(any("|accepted|" in l and SYMBOL in l for l in lines), lines)

        with self.subTest("intent_persisted_with_same_client_id_before_submit"):
            self._clear_state()

            def _inspect_place(prov, symbol, side, price, qty, **kwargs):
                queued = oq.load_all()
                prov.persisted_during_submit = dict(queued[0])
                prov.submitted_client_id = kwargs.get("client_order_id")
                return {"orderId": "persisted-1"}

            p = _FakeProvider(place_fn=_inspect_place)
            order = self._inst(p).place("BUY", 100.0, 1.0)

            self.assertEqual(order["orderId"], "persisted-1")
            self.assertEqual(
                p.persisted_during_submit["place_kwargs"]["client_order_id"],
                p.submitted_client_id)
            tracked = oq.load_all()
            self.assertEqual(len(tracked), 1)
            self.assertEqual(tracked[0]["lifecycle"], "accepted")
            self.assertEqual(tracked[0]["order_id"], "persisted-1")

        with self.subTest("truthy_payload_without_order_id_is_unknown"):
            self._clear_state()
            p = _FakeProvider(
                place_fn=lambda prov, symbol, side, price, qty, **kwargs: (
                    prov.placed.append((symbol, side, price, qty, kwargs)) or {"status": "UNKNOWN"}
                )
            )
            order = self._inst(p).place("BUY", 100.0, 1.0)

            self.assertIsNone(order)
            queued = oq.load_all()
            self.assertEqual(len(queued), 1)
            self.assertEqual(queued[0]["last_failure_reason"],
                             "response_without_order_id")
            self.assertTrue(any("|unknown|response_without_order_id|" in line
                                for line in self._log_lines()))

        with self.subTest("submit_response_loss_keeps_pre_submit_intent"):
            self._clear_state()

            def _lost_place(prov, symbol, side, price, qty, **kwargs):
                prov.submitted_client_id = kwargs.get("client_order_id")
                raise TimeoutError("response lost after possible venue acceptance")

            p = _FakeProvider(place_fn=_lost_place)
            order = self._inst(p).place("BUY", 100.0, 1.0)

            self.assertIsNone(order)
            queued = oq.load_all()
            self.assertEqual(len(queued), 1)
            self.assertEqual(
                queued[0]["place_kwargs"]["client_order_id"],
                p.submitted_client_id)
            self.assertEqual(queued[0]["last_failure_reason"], "submit_ambiguous")

    # -- rapid-fire order placement without trade_cooldown lock ------------------
    def test_cooldown_behaviors(self):
        with self.subTest("orders_not_blocked_by_cooldown_lock"):
            self._clear_state()
            p = _FakeProvider()
            inst = self._inst(p)
            first = inst.place("BUY", 100.0, 1.0)
            self.assertIsNotNone(first)
            second = inst.place("BUY", 101.0, 1.0)
            self.assertIsNotNone(second)
            self.assertEqual(len(p.placed), 2)

        with self.subTest("orders_independent_per_symbol"):
            self._clear_state()
            p = _FakeProvider()
            inst_a = Instrument(name="A", symbol="ZZZFAKEUSD_A", provider=p.name.lower(),
                                base="A", quote="USD", api=MarketApi([p]))
            inst_b = Instrument(name="B", symbol="ZZZFAKEUSD_B", provider=p.name.lower(),
                                base="B", quote="USD", api=MarketApi([p]))
            self.assertIsNotNone(inst_a.place("BUY", 100.0, 1.0))
            self.assertIsNotNone(
                inst_b.place("BUY", 100.0, 1.0))

        with self.subTest("pair_id_orders_allowed"):
            self._clear_state()
            p = _FakeProvider()
            inst = self._inst(p)

            buy = inst.place(
                "BUY", 99.0, 1.0, smart=False, wait_for_trend=False,
                bypass_guards={"profit_guard"},
                caller_owns_retry=True)
            sell = inst.place(
                "SELL", 101.0, 1.0, smart=False, wait_for_trend=False,
                bypass_guards={"profit_guard"},
                caller_owns_retry=True)
            buy2 = inst.place(
                "BUY", 98.0, 1.0, smart=False, wait_for_trend=False,
                bypass_guards={"profit_guard"},
                caller_owns_retry=True)

            self.assertIsNotNone(buy)
            self.assertIsNotNone(sell)
            self.assertIsNotNone(buy2)
            self.assertEqual(len(p.placed), 3)

    def test_facade_and_placement_flags_routing(self):
        with self.subTest("facade_place_routes_through_pipeline"):
            self._clear_state()
            p = _FakeProvider()
            p.seed_trade("SELL", age_sec=5.0, price=90.0)  # Profit guard trips on BUY above recent SELL
            mkt = MarketApi([p])
            order = mkt.place(SYMBOL, "BUY", 100.0, 1.0)
            self.assertIsNone(order)
            self.assertEqual(len(p.placed), 0)

        with self.subTest("smart_flag_gates_price_adjust"):
            self._clear_state()
            calls = []
            p = _FakeProvider(
                adjust_price_fn=lambda _prov, symbol, side, price, cancel_opposite=True: (
                    calls.append((symbol, side, cancel_opposite)) or price
                )
            )
            inst = Instrument(name="ZZZFAKE", symbol=SYMBOL, provider=p.name.lower(),
                              base="ZZZFAKE", quote="USD", api=MarketApi([p]))
            inst.place("BUY", 100.0, 1.0, smart=True)
            self.assertEqual(len(calls), 1, "smart=True must call adjust_order_price")
            calls.clear()
            inst2 = Instrument(name="ZZZFAKE2", symbol="ZZZFAKEUSD2", provider=p.name.lower(),
                               base="ZZZFAKE2", quote="USD", api=MarketApi([p]))
            inst2.place("BUY", 100.0, 1.0, smart=False)
            self.assertEqual(calls, [], "smart=False must NOT call adjust_order_price")

        with self.subTest("cancelorders_and_hours_reach_quantity_hook"):
            self._clear_state()
            calls = []
            p = _FakeProvider(
                policy_cap=lambda symbol, side, price, qty, available_qty, base=None, quote=None, cancelorders=False, hours=5, **_kw: (
                    calls.append((cancelorders, hours)) or qty
                )
            )
            order = self._inst(p).place(
                "BUY", 100.0, 1.0, smart=False, cancelorders=True, hours=2.7)

            self.assertIsNotNone(order)
            self.assertEqual(calls, [(True, 2.7)])

    def test_retry_enqueue_and_tracking_lifecycle(self):
        with self.subTest("failed_order_enqueued_for_retry"):
            self._clear_state()
            p = _FakeProvider()
            p.seed_trade("SELL", age_sec=5.0, price=90.0)
            inst = self._inst(p)
            order = inst.place("BUY", 100.0, 1.0)
            self.assertIsNone(order)
            q = oq.load_all()
            self.assertEqual(len(q), 1)
            self.assertEqual(q[0]["symbol"], SYMBOL)
            self.assertEqual(q[0]["side"], "BUY")

        with self.subTest("retry_flag_prevents_reenqueue"):
            self._clear_state()
            p = _FakeProvider()
            p.seed_trade("SELL", age_sec=5.0, price=90.0)
            inst = self._inst(p)
            order = inst.place("BUY", 100.0, 1.0, caller_owns_retry=True)
            self.assertIsNone(order)
            self.assertEqual(oq.load_all(), [])

        with self.subTest("success_remains_tracked_until_terminal"):
            self._clear_state()
            p = _FakeProvider()
            inst = self._inst(p)
            order = inst.place("BUY", 100.0, 1.0)
            self.assertIsNotNone(order)
            tracked = oq.load_all()
            self.assertEqual(len(tracked), 1)
            self.assertEqual(tracked[0]["lifecycle"], "accepted")
            self.assertEqual(tracked[0]["order_id"], "1")
            self.assertEqual(p.status_calls, [])

        with self.subTest("success_does_not_remove_independent_same_side_intent"):
            self._clear_state()
            oq.RETRY_DEDUP = False
            oq.enqueue(SYMBOL, "BUY", 1.0, {}, requested_price=100.0, now=1000.0)
            oq.enqueue(SYMBOL, "SELL", 1.0, {}, requested_price=101.0, now=1001.0)

            p = _FakeProvider()
            order = self._inst(p).place("BUY", 100.0, 1.0)

            self.assertIsNotNone(order)
            remaining = oq.load_all()
            self.assertEqual(len(remaining), 3)
            buys = [row for row in remaining if row["side"] == "BUY"]
            sells = [row for row in remaining if row["side"] == "SELL"]
            self.assertEqual(len(buys), 2)
            self.assertEqual(len(sells), 1)
            self.assertEqual(
                sorted(row["lifecycle"] for row in buys),
                ["accepted", "submit_pending"],
            )

    # -- Financial fidelity for market orders. -------------------------------
    def test_financial_fidelity_and_profit_guard_behaviors(self):
        with self.subTest("market_order_profit_guard_uses_current_price_not_ignored_target"):
            self._clear_state()
            p = _FakeProvider(price=100.0)
            # The last BUY is the SELL reference. The declared target of 102 passes the margin of
            # 1.15%, but MARKET would fill at 100 and only produce costs.
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            order = self._inst(p).place("SELL", 102.0, 1.0, force=True, smart=False)
            self.assertIsNone(order)
            self.assertEqual(p.placed, [])
            self.assertTrue(any("|refused|profit_guard|" in line for line in self._log_lines()))

        with self.subTest("limit_order_keeps_profitable_target_price"):
            self._clear_state()
            p = _FakeProvider(price=100.0)
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            order = self._inst(p).place("SELL", 102.0, 1.0, force=False, smart=False)
            self.assertIsNotNone(order)
            self.assertEqual(p.placed[0][2], 102.0)

        with self.subTest("protective_market_bypass_remains_explicitly_allowed"):
            self._clear_state()
            p = _FakeProvider(price=90.0)
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            order = self._inst(p).place(
                "SELL", 102.0, 1.0, force=True, smart=False,
                bypass_guards={"profit_guard"})
            self.assertIsNotNone(order)
            self.assertTrue(p.placed[0][4]["force"])

        with self.subTest("protective_bypass_still_applies_terminal_venue_filter"):
            self._clear_state()

            business_minimum_flags = []
            p = _FakeProvider(
                price=90.0,
                filter_refusal_fn=lambda *_args, **kwargs: (
                    business_minimum_flags.append(kwargs["enforce_business_minimum"]) or "below_min_notional"
                ),
            )
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            outcome = {}
            order = self._inst(p).place(
                "SELL", 102.0, 0.01, force=True, smart=False,
                bypass_guards={"profit_guard"}, _outcome_context=outcome)

            self.assertIsNone(order)
            self.assertEqual(p.placed, [])
            self.assertEqual(oq.load_all(), [])
            self.assertEqual(outcome["reason"], "below_min_notional")
            self.assertEqual(business_minimum_flags, [False])

        with self.subTest("a_guard_cut_under_the_minimum_keeps_the_uncut_order_queued"):
            # TAOUSDC, 22 Dec 2026: the whale guard halved a BUY to under the 50 USDC minimum, and the filter
            # refusal dropped it for good. The guard can cut less later; the order alone passes the filters.
            for side in ("BUY", "SELL"):
                self._clear_state()
                p = _FakeProvider(
                    price=100.0,
                    filter_refusal_fn=lambda _sym, _side, price, qty, **_kw: (
                        "below_min_notional" if price * qty < 50.0 else None
                    ),
                )
                outcome = {}
                halved = order_guard.ProfitGuardVerdict(True, suggested_scale=0.5)
                with patch.object(order_guard, "evaluate_profit_guard", return_value=halved):
                    order = self._inst(p).place(
                        side, 100.0, 0.9, smart=False, wait_for_trend=False, _outcome_context=outcome)
                self.assertIsNone(order)
                self.assertEqual(p.placed, [])
                self.assertEqual(outcome["reason"], "qty_zero_after_policy")
                self.assertEqual(
                    [(r["side"], r["qty"], r["last_failure_reason"]) for r in oq.load_all()],
                    [(side, 0.9, "qty_zero_after_policy")],
                )

        with self.subTest("profit_bypass_buy_keeps_the_business_minimum"):
            self._clear_state()
            business_minimum_flags = []
            p = _FakeProvider(
                price=90.0,
                filter_refusal_fn=lambda *_args, **kwargs: (
                    business_minimum_flags.append(kwargs["enforce_business_minimum"]) and None
                ),
            )
            order = self._inst(p).place(
                "BUY", 90.0, 0.5, force=True, smart=False,
                bypass_guards={"profit_guard"}, wait_for_trend=False,
                caller_owns_retry=True)

            self.assertIsNotNone(order)
            self.assertEqual(business_minimum_flags, [True])

        with self.subTest("terminal_filter_refusal_after_prequeue_removes_claim"):
            self._clear_state()
            p = _FakeProvider(
                place_fn=lambda *_a, **_kw: (_ for _ in ()).throw(
                    SubmissionRefused("binance_filter_refused:quantity below lot size")
                )
            )
            order = self._inst(p).place(
                "BUY", 100.0, 0.01, smart=False, wait_for_trend=False)

            self.assertIsNone(order)
            self.assertEqual(oq.load_all(), [])

        with self.subTest("market_order_allowed_only_when_current_price_meets_margin"):
            self._clear_state()
            p = _FakeProvider(price=102.0)
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            order = self._inst(p).place("SELL", 102.0, 1.0, force=True, smart=False)
            self.assertIsNotNone(order)
            self.assertTrue(p.placed[0][4]["force"])

    def test_trend_deferral_behaviors(self):
        deferred = SimpleNamespace(
            should_wait=lambda _side, _symbol, **_kw: True,
            wait_for_favorable_entry=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Instrument.place must not enter a wait loop")
            ),
        )

        with self.subTest("returns_immediately_without_wait_loop"):
            p = _FakeProvider(price=100.0)
            p.seed_trade("SELL", age_sec=400.0, price=105.0)
            with patch("cacheManager.get_short_trend_manager", return_value=deferred):
                order = self._inst(p).place("BUY", 100.0, 1.0, force=False, smart=False)

            self.assertIsNone(order)
            self.assertEqual(p.placed, [])
            self.assertTrue(any("|refused|trend_deferred|" in line
                                for line in self._log_lines()))
            # With GT_S_ENFORCE_SELL=False, SELL is not blocked by GT_S.
            p_sell = _FakeProvider(price=100.0)
            p_sell.seed_trade("BUY", age_sec=400.0, price=100.0)
            with patch("cacheManager.get_short_trend_manager", return_value=deferred):
                sell_order = self._inst(p_sell).place("SELL", 102.0, 1.0, force=False, smart=False)
            self.assertIsNotNone(sell_order)

        with self.subTest("auto_quantity_enters_outbox_with_numeric_qty"):
            open(oq.QUEUE_FILE, 'w').close()
            p = _FakeProvider(price=100.0)
            with patch("cacheManager.get_short_trend_manager", return_value=deferred):
                order = self._inst(p).place("BUY", 100.0, None, smart=False)

            self.assertIsNone(order)
            queued = oq.load_all()
            self.assertEqual(len(queued), 1)
            self.assertGreater(float(queued[0]["qty"]), 0.0)
            self.assertEqual(queued[0]["last_failure_reason"], "trend_deferred")

        with self.subTest("tracked_caller_can_disable_instantaneous_trend_gate"):
            p = _FakeProvider(price=102.0)
            p.seed_trade("BUY", age_sec=400.0, price=100.0)
            with patch("cacheManager.get_short_trend_manager") as manager:
                order = self._inst(p).place(
                    "SELL", 102.0, 1.0, force=False, smart=False,
                    wait_for_trend=False)

            self.assertIsNotNone(order)
            manager.assert_not_called()

    # -- guards_internally skips the complete provider-agnostic layer. --------
    def test_guards_internally_provider_bypasses_new_gates(self):
        p = _GuardsInternallyProvider()
        inst = self._inst(p)
        # A seed that WOULD trip the daily limit if it applied -> it must not block
        for _ in range(60):
            p.seed_trade("BUY", age_sec=4000.0)
        order = inst.place("BUY", 100.0, 1.0)
        self.assertIsNotNone(order)
        self.assertEqual(len(p.placed), 1)
        # No new FLEET-WIDE log (Binance logged for itself, so as not to duplicate).
        self.assertEqual(self._log_lines(), [])
        # The second immediate placement is NOT blocked by the cooldown (guards_internally skips it)
        order2 = inst.place("SELL", 101.0, 1.0)
        self.assertIsNotNone(order2)

    def test_instrument_place_reuses_single_regime_context_and_logs_telemetry(self):
        p = _FakeProvider(price=100.0)
        p.seed_trade("BUY", age_sec=400.0, price=100.0)
        inst = self._inst(p)

        mock_decision = order_guard.MarketRegimeDecision(
            regime="bull", gradient=0.75, epsilon=0.15, strength=5.0,
            fresh=True, reason="directional_signal", source="mock_src",
        )
        ctx = order_guard.MarketRegimeContext.from_decision(mock_decision, evaluated_at=time.time())

        with patch.object(inst._api, "market_regime_context", return_value=ctx) as mock_ctx, \
                patch.object(p, "profit_guard_window_ref", return_value=None) as mock_window_ref, \
                patched_profit_gate(True) as mock_profit_guard:
            order = inst.place("BUY", 100.0, 1.0, smart=False, wait_for_trend=False)

        self.assertIsNotNone(order)
        mock_ctx.assert_called_once_with(inst.symbol, provider_name=inst.provider_name)
        mock_window_ref.assert_called_once_with(inst.symbol, "BUY", None, regime_context=ctx)
        mock_profit_guard.assert_called_once_with(
            p, inst.symbol, "BUY", 100.0, ANY, window_ref=None, regime_context=ctx, qty=1.0
        )
        queued = oq.load_all()
        self.assertEqual(len(queued), 1)
        self.assertNotIn("regime_context", queued[0]["place_kwargs"])
        self.assertNotIn("regime_context", p.placed[0][4])
        json.dumps(queued[0], allow_nan=False)
        lines = self._log_lines()
        self.assertTrue(any("|bull|5.0000|mock_src|True|False|directional_signal" in l for l in lines), lines)

    def test_market_dispatch_reuses_context_even_when_final_guard_refuses(self):
        ctx = order_guard.MarketRegimeContext.from_decision(
            order_guard.MarketRegimeDecision(
                regime="bull", gradient=0.75, epsilon=0.15, strength=5.0,
                fresh=True, reason="directional_signal"))
        for final_allowed in (True, False):
            with self.subTest(final_allowed=final_allowed):
                self._clear_state()
                provider = _FakeProvider(price=100.0)
                inst = self._inst(provider)
                verdicts = iter((True, final_allowed))
                with patch.object(
                        inst._api, "market_regime_context", return_value=ctx) as resolve, \
                        patch.object(
                            provider, "profit_guard_window_ref", return_value=None) as window, \
                        patched_profit_gate(side_effect=lambda *a, **k: next(verdicts)) as guard:
                    result = inst.place(
                        "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                        force=True, caller_owns_retry=True)
                resolve.assert_called_once_with(
                    SYMBOL, provider_name=inst.provider_name)
                window.assert_called_once_with(
                    SYMBOL, "BUY", None, regime_context=ctx)
                self.assertEqual(guard.call_count, 2)
                for call in guard.call_args_list:
                    self.assertIs(call.kwargs["regime_context"], ctx)
                self.assertEqual(result is not None, final_allowed)
                self.assertEqual(len(provider.placed), int(final_allowed))

    def test_profit_guard_not_called_when_quantity_refused(self):
        """Ensure post-sizing profit_guard (and LLM HighStakeGuard) never runs when 24h weight policy refuses qty."""
        self._clear_state()
        provider = _ZeroPolicyProvider(price=100.0)
        inst = self._inst(provider)
        with patched_profit_gate(True) as guard:
            result = inst.place("BUY", 100.0, 10.0, smart=False, wait_for_trend=False, caller_owns_retry=True)
        self.assertIsNone(result)
        guard.assert_not_called()

    def test_window_reference_hook_compatibility_and_internal_type_error(self):
        provider = _FakeProvider()
        inst = self._inst(provider)
        context = object()
        calls = []

        def legacy(symbol, side, seconds):
            calls.append((symbol, side, seconds, None))
            return 42.0

        def keyword_only(symbol, side, seconds, *, regime_context=None):
            calls.append((symbol, side, seconds, regime_context))
            return 42.0

        def keywords(symbol, side, seconds, **kwargs):
            calls.append((symbol, side, seconds, kwargs["regime_context"]))
            return 42.0

        def positional_only(symbol, side, seconds, regime_context=None, /):
            calls.append((symbol, side, seconds, regime_context))
            return 42.0

        def broken(symbol, side, seconds, *, regime_context=None):
            calls.append((symbol, side, seconds, regime_context))
            raise TypeError("provider hook failed internally")

        class OpaqueLegacyHook:
            __signature__ = object()

            def __call__(self, symbol, side, seconds):
                return legacy(symbol, side, seconds)

        cases = (
            ("legacy", legacy, None),
            ("keyword_only", keyword_only, context),
            ("kwargs", keywords, context),
            ("positional_only", positional_only, None),
            ("opaque_legacy", OpaqueLegacyHook(), None),
            ("internal_error", broken, context),
        )
        for name, hook, expected in cases:
            with self.subTest(name):
                calls.clear()
                with patch.object(provider, "profit_guard_window_ref", hook):
                    if name == "internal_error":
                        with self.assertRaisesRegex(TypeError, "failed internally"):
                            inst._call_profit_guard_window_ref(
                                SYMBOL, "BUY", 300, regime_context=context)
                    else:
                        self.assertEqual(inst._call_profit_guard_window_ref(
                            SYMBOL, "BUY", 300, regime_context=context), 42.0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][:3], (SYMBOL, "BUY", 300))
                self.assertIs(calls[0][3], expected)

    def test_supplied_context_stays_ephemeral_and_retry_recomputes_it(self):

        old = order_guard.MarketRegimeContext.from_decision(
            order_guard.MarketRegimeDecision(
                regime="bull", gradient=0.5, epsilon=0.1, strength=5.0,
                fresh=True, reason="original_decision"))
        new = order_guard.MarketRegimeContext.from_decision(
            order_guard.MarketRegimeDecision(
                regime="bear", gradient=-0.5, epsilon=0.1, strength=5.0,
                fresh=True, reason="retry_decision"))
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                self._clear_state()
                provider = _FakeProvider()
                inst = self._inst(provider)
                with patch.object(inst._api, "market_regime_context") as resolve, \
                        patched_profit_gate(accepted) as guard:
                    result = inst.place(
                        "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                        regime_context=old)
                resolve.assert_not_called()
                self.assertIs(guard.call_args.kwargs["regime_context"], old)
                self.assertEqual(result is not None, accepted)
                queued = oq.load_all()
                self.assertEqual(len(queued), 1)
                self.assertNotIn("regime_context", queued[0]["place_kwargs"])
                json.dumps(queued[0], allow_nan=False)
                if not accepted:
                    with patch.object(
                            inst._api, "market_regime_context", return_value=new) as resolve, \
                            patch.object(provider, "profit_guard_window_ref") as window, \
                            patched_profit_gate(True) as guard:
                        stats = worker.process_once(inst._api, now=time.time() + 1000.0)
                    self.assertEqual(stats["attempted"], 1)
                    self.assertEqual(stats["succeeded"], 1)
                    resolve.assert_called_once_with(
                        SYMBOL, provider_name=provider.name)
                    self.assertIs(window.call_args.kwargs["regime_context"], new)
                    self.assertIs(guard.call_args.kwargs["regime_context"], new)
                    self.assertEqual(len(oq.load_all()), 1)
                    self.assertEqual(oq.load_all()[0]["lifecycle"], "accepted")


    def test_bypass_guards_hierarchical_resolution(self):
        """Verify bypass_guards resolves from call kwargs, instrument params, and order_guard.conf."""
        self._clear_state()
        provider = _FakeProvider(name="FakeVenue")

        # 1. Kwargs priority
        inst = self._inst(provider, params={"bypass_guards": "math_reference"})
        with patched_profit_gate(True) as guard:
            inst.place("BUY", 100.0, 1.0, smart=False, wait_for_trend=False, bypass_guards="GO1")
            self.assertIn("bypass_guards", guard.call_args.kwargs)
            self.assertIn("daily_limit", guard.call_args.kwargs["bypass_guards"])

        # 2. Instrument params fallback
        inst_params = self._inst(provider, params={"bypass_guards": "G_QLIMIT2,GI_OBOOK"})
        with patched_profit_gate(True) as guard:
            inst_params.place("BUY", 100.0, 1.0, smart=False, wait_for_trend=False)
            self.assertIn("bypass_guards", guard.call_args.kwargs)
            self.assertIn("g_qlimit2", guard.call_args.kwargs["bypass_guards"])
            self.assertIn("gi_obook", guard.call_args.kwargs["bypass_guards"])

        # 3. order_guard.conf venue fallback
        inst_conf = self._inst(provider, params={})
        with patch.dict(order_guard._load_margins(), {"fakevenue_bypass_guards": "GLLM1"}):
            with patched_profit_gate(True) as guard:
                inst_conf.place("BUY", 100.0, 1.0, smart=False, wait_for_trend=False)
                self.assertIn("bypass_guards", guard.call_args.kwargs)
                self.assertIn("gllm1", guard.call_args.kwargs["bypass_guards"])

    def test_instrument_profit_margin_override_and_allow_math_reference_sell(self):
        """Verify custom profit_margin and allow_math_reference_sell on SELL."""
        self._clear_state()
        provider = _FakeProvider(name="FakeVenue")
        inst = self._inst(provider)

        # 1. Custom profit_margin passed to place()
        with patched_profit_gate(True) as guard:
            inst.place("SELL", 100.0, 1.0, smart=False, wait_for_trend=False, profit_margin=0.15)
            # The 5th positional argument to profit_guard is profit_margin
            self.assertEqual(guard.call_args[0][4], 0.15)

        # 2. Standard SELL with math_reference bypass is discarded without permission
        with patched_profit_gate(True) as guard:
            inst.place("SELL", 100.0, 1.0, smart=False, wait_for_trend=False, bypass_guards=["math_reference"])
            self.assertNotIn("math_reference", guard.call_args.kwargs.get("bypass_guards", set()))

        # 3. SELL with allow_math_reference_sell=True retains math_reference in bypass_guards
        with patched_profit_gate(True) as guard:
            inst.place(
                "SELL", 100.0, 1.0, smart=False, wait_for_trend=False,
                bypass_guards=["math_reference"], allow_math_reference_sell=True,
            )
            self.assertIn("math_reference", guard.call_args.kwargs["bypass_guards"])

    def test_panic_exit_bypasses_weight_limit_but_keeps_profit_cap(self):
        """G_QLIMIT1 bypass skips the 24h weight limit while the negative profit_margin cap stays enforced."""
        self._clear_state()
        provider = _FakeProvider(name="FakeVenue")
        inst = self._inst(provider)
        with patched_profit_gate(True) as guard:
            inst.place(
                "SELL", 100.0, 1.0, smart=False, wait_for_trend=False,
                profit_margin=-5.0, bypass_guards=["G_QLIMIT1"],
            )
            # Loss cap still enforced: profit_guard receives the negative margin (G_PROF not bypassed).
            self.assertEqual(guard.call_args[0][4], -5.0)
            bg = guard.call_args.kwargs.get("bypass_guards", set())
            self.assertIn("g_qlimit1", bg)
            self.assertNotIn("math_reference", bg)
            self.assertNotIn("profit_margin", bg)

    def test_composite_profit_guard_bypass_does_not_bypass_intelligence(self):
        """Verify bypass_guards={'profit_guard'} bypasses only G_PROF & G_QLIMIT1, not intelligence."""
        bypassed = normalize_bypassed_guards("profit_guard")
        self.assertIn("math_reference", bypassed)
        self.assertIn("math_profit", bypassed)
        self.assertIn("profit_margin", bypassed)
        self.assertIn("quantity_policy", bypassed)
        self.assertNotIn("all", bypassed)

    def test_emergency_stop_loss_bypasses_cooldown(self):
        """Instrument.place no longer blocks on trade_cooldown for BUY or SELL."""
        prov = _FakeProvider()
        inst = self._inst(prov)

        with patch("order_guard.daily_limit_guard", return_value=(True, "ok")), \
             patched_profit_gate(True):
            res_buy = inst.place("BUY", 100.0, 1.0, smart=False, wait_for_trend=False)
            self.assertIsNotNone(res_buy)

            res_normal = inst.place("SELL", 100.0, 1.0, smart=False, wait_for_trend=False)
            self.assertIsNotNone(res_normal)

            res_stop = inst.place("SELL", 100.0, 1.0, smart=False, wait_for_trend=False, kind="STOP")
            self.assertIsNotNone(res_stop)

            res_all = inst.place("SELL", 100.0, 1.0, smart=False, wait_for_trend=False, bypass_guards={"all"})
            self.assertIsNotNone(res_all)

    def test_fine_grained_bypass_guards_granularity(self):
        """Verify fine-grained bypass combinations and ensure non-bypassed guards apply by default."""

        # 0. GUARD_REGISTRY completeness (new canonical codes exist, legacy G1..G10 removed)
        canonical_codes = {
            "GO1", "GT_S", "GT_M", "GT_L",
            "G_PROF", "G_QLIMIT1", "G_QLIMIT2",
            "GI_OBOOK", "GI_WHALE", "GI_FUNDING",
            "GLLM1", "GLLM2", "GLLM3",
        }
        legacy_codes = {"G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"}
        self.assertTrue(canonical_codes.issubset(set(GUARD_REGISTRY.keys())))
        self.assertTrue(legacy_codes.isdisjoint(set(GUARD_REGISTRY.keys())))

        # 1. Default (None) bypasses nothing
        none_bypassed = normalize_bypassed_guards(None)
        self.assertEqual(none_bypassed, set())

        # 2. Canonical code resolution (e.g. GO1 + GT_S + G_PROF)
        g_bypassed = normalize_bypassed_guards(["GO1", "GT_S", "G_PROF"])
        self.assertIn("go1", g_bypassed)
        self.assertIn("daily_limit", g_bypassed)
        self.assertIn("gt_s", g_bypassed)
        self.assertIn("short_trend", g_bypassed)
        self.assertIn("g_prof", g_bypassed)
        self.assertIn("math_profit", g_bypassed)
        self.assertIn("math_reference", g_bypassed)
        self.assertNotIn("quantity_policy", g_bypassed)
        self.assertNotIn("g_qlimit1", g_bypassed)
        self.assertNotIn("medium_trend", g_bypassed)
        self.assertNotIn("gt_m", g_bypassed)
        self.assertNotIn("g_qlimit2", g_bypassed)

        # 3. Specific opt-out: only daily_limit and short_trend
        dt_bypassed = normalize_bypassed_guards("daily_limit, short_trend")
        self.assertIn("daily_limit", dt_bypassed)
        self.assertIn("go1", dt_bypassed)
        self.assertIn("short_trend", dt_bypassed)
        self.assertNotIn("medium_trend", dt_bypassed)
        self.assertNotIn("math_reference", dt_bypassed)
        self.assertNotIn("quantity_policy", dt_bypassed)
        self.assertNotIn("g_qlimit2", dt_bypassed)
        self.assertNotIn("gi_obook", dt_bypassed)
        self.assertNotIn("gllm1", dt_bypassed)
        self.assertNotIn("gllm3", dt_bypassed)

        # 4. Unrecognized tokens are ignored without crashing or breaking valid guards
        mixed_bypassed = normalize_bypassed_guards(["GO1", "invalid_foobar_token", "short_trend"])
        self.assertIn("daily_limit", mixed_bypassed)
        self.assertIn("short_trend", mixed_bypassed)
        self.assertNotIn("invalid_foobar_token", mixed_bypassed)
        self.assertNotIn("math_profit", mixed_bypassed)

        # 5. Specific opt-out: only G_QLIMIT2 and GLLM1
        p_bypassed = normalize_bypassed_guards(["G_QLIMIT2", "GLLM1"])
        self.assertIn("g_qlimit2", p_bypassed)
        self.assertIn("internal_quant_limit", p_bypassed)
        self.assertIn("quantitative", p_bypassed)
        self.assertIn("gllm1", p_bypassed)
        self.assertIn("llm_high_stake", p_bypassed)
        self.assertIn("llm", p_bypassed)
        self.assertNotIn("gi_obook", p_bypassed)
        self.assertNotIn("gllm3", p_bypassed)
        self.assertNotIn("daily_limit", p_bypassed)
        self.assertNotIn("math_reference", p_bypassed)

        # 6. 'all' or '*' bypasses every gate
        all_bypassed = normalize_bypassed_guards("all")
        self.assertIn("all", all_bypassed)
        self.assertIn("daily_limit", all_bypassed)
        self.assertIn("short_trend", all_bypassed)
        self.assertIn("medium_trend", all_bypassed)
        self.assertIn("long_trend", all_bypassed)
        self.assertIn("math_profit", all_bypassed)
        self.assertIn("math_reference", all_bypassed)
        self.assertIn("quantity_policy", all_bypassed)
        self.assertIn("g_qlimit2", all_bypassed)
        self.assertIn("gi_obook", all_bypassed)
        self.assertIn("gi_whale", all_bypassed)
        self.assertIn("gi_funding", all_bypassed)
        self.assertIn("gllm1", all_bypassed)
        self.assertIn("gllm2", all_bypassed)
        self.assertIn("gllm3", all_bypassed)

        # 7. Runtime execution: non-bypassed guards apply by default in Instrument.place
        prov = _FakeProvider()
        inst = self._inst(prov)

        with patch("order_guard.daily_limit_guard", return_value=(True, None)) as mock_daily, \
             patched_profit_gate(True) as mock_profit:

            # 7a. Default: both daily_limit and profit_guard are called
            inst.place("BUY", 100.0, 1.0, smart=False, wait_for_trend=False)
            mock_daily.assert_called_once()
            mock_profit.assert_called()

        with patch("order_guard.daily_limit_guard", return_value=(True, None)) as mock_daily, \
             patched_profit_gate(True) as mock_profit:

            # 7b. Bypassing only GO1 (daily_limit): daily_limit is NOT called, profit_guard IS called
            inst.place("BUY", 100.0, 1.0, smart=False, wait_for_trend=False, bypass_guards={"GO1"})
            mock_daily.assert_not_called()
            mock_profit.assert_called()

    def test_guard_hierarchy_and_categories(self):
        """Verify object-oriented guard hierarchy, category grouping, and is_bypassed behavior."""

        # Hierarchy validation
        self.assertIsInstance(GUARD_REGISTRY["GO1"], OperationalGuard)
        self.assertIsInstance(GUARD_REGISTRY["GT_S"], TrendGuard)
        self.assertIsInstance(GUARD_REGISTRY["GT_M"], TrendGuard)
        self.assertIsInstance(GUARD_REGISTRY["GT_L"], TrendGuard)
        self.assertIsInstance(GUARD_REGISTRY["G_PROF"], ProfitGuard)
        self.assertIsInstance(GUARD_REGISTRY["G_QLIMIT1"], QuantLimitGuard)
        self.assertIsInstance(GUARD_REGISTRY["G_QLIMIT2"], QuantLimitGuard)
        self.assertIsInstance(GUARD_REGISTRY["GI_OBOOK"], IntelligenceGuard)
        self.assertIsInstance(GUARD_REGISTRY["GI_WHALE"], IntelligenceGuard)
        self.assertIsInstance(GUARD_REGISTRY["GI_FUNDING"], IntelligenceGuard)
        self.assertIs(GUARD_REGISTRY["GI_CROWD"], GUARD_REGISTRY["GI_FUNDING"])
        self.assertIsInstance(GUARD_REGISTRY["GI_ONCHAIN"], IntelligenceGuard)
        self.assertIsInstance(GUARD_REGISTRY["GLLM1"], LLMGuard)
        self.assertIsInstance(GUARD_REGISTRY["GLLM2"], LLMGuard)
        self.assertIsInstance(GUARD_REGISTRY["GLLM3"], LLMGuard)

        for g in GUARD_REGISTRY.values():
            self.assertIsInstance(g, BaseGuard)
            self.assertTrue(g.code.startswith("G"))
            self.assertTrue(bool(g.description))
            self.assertTrue(bool(g.canonical))

        # Categories mapping
        self.assertEqual(len(GUARD_CATEGORIES["trend"]), 3)
        self.assertEqual(len(GUARD_CATEGORIES["profit"]), 1)
        self.assertEqual(len(GUARD_CATEGORIES["qlimit"]), 2)
        self.assertEqual(len(GUARD_CATEGORIES["intelligence"]), 4)
        self.assertEqual(len(GUARD_CATEGORIES["llm"]), 3)

        # Category bypass: 'trend' bypasses GT_S, GT_M & GT_L, but not G_PROF or G_QLIMIT2
        trend_bypassed = normalize_bypassed_guards("trend")
        self.assertTrue(GUARD_REGISTRY["GT_S"].is_bypassed(trend_bypassed))
        self.assertTrue(GUARD_REGISTRY["GT_M"].is_bypassed(trend_bypassed))
        self.assertTrue(GUARD_REGISTRY["GT_L"].is_bypassed(trend_bypassed))
        self.assertFalse(GUARD_REGISTRY["G_PROF"].is_bypassed(trend_bypassed))
        self.assertFalse(GUARD_REGISTRY["G_QLIMIT2"].is_bypassed(trend_bypassed))

        # Category bypass: 'qlimit' (or 'g_qlimit') bypasses G_QLIMIT1 & G_QLIMIT2
        qlim_bypassed = normalize_bypassed_guards("g_qlimit")
        self.assertFalse(GUARD_REGISTRY["GO1"].is_bypassed(qlim_bypassed))
        self.assertFalse(GUARD_REGISTRY["G_PROF"].is_bypassed(qlim_bypassed))
        self.assertTrue(GUARD_REGISTRY["G_QLIMIT1"].is_bypassed(qlim_bypassed))
        self.assertTrue(GUARD_REGISTRY["G_QLIMIT2"].is_bypassed(qlim_bypassed))

        # Category bypass: 'intelligence' (or 'gi') bypasses GI_OBOOK, GI_WHALE, GI_FUNDING
        intel_bypassed = normalize_bypassed_guards("gi")
        self.assertFalse(GUARD_REGISTRY["GO1"].is_bypassed(intel_bypassed))
        self.assertFalse(GUARD_REGISTRY["G_PROF"].is_bypassed(intel_bypassed))
        self.assertTrue(GUARD_REGISTRY["GI_OBOOK"].is_bypassed(intel_bypassed))
        self.assertTrue(GUARD_REGISTRY["GI_WHALE"].is_bypassed(intel_bypassed))
        self.assertTrue(GUARD_REGISTRY["GI_FUNDING"].is_bypassed(intel_bypassed))
        self.assertFalse(GUARD_REGISTRY["GLLM1"].is_bypassed(intel_bypassed))

        # Category bypass: 'llm' (or 'gllm') bypasses GLLM1, GLLM2, GLLM3
        llm_bypassed = normalize_bypassed_guards("gllm")
        self.assertTrue(GUARD_REGISTRY["GLLM1"].is_bypassed(llm_bypassed))
        self.assertTrue(GUARD_REGISTRY["GLLM2"].is_bypassed(llm_bypassed))
        self.assertTrue(GUARD_REGISTRY["GLLM3"].is_bypassed(llm_bypassed))

    def test_medium_trend_guard_runtime(self):
        """Verify GT_M (medium_trend) gate runtime actions (defer, scale, bypass)."""

        bear_ctx = MarketRegimeContext.from_decision(
            MarketRegimeDecision(
                regime="bear", gradient=-0.8, epsilon=0.1, strength=5.0,
                fresh=True, reason="directional_bear",
            )
        )
        bull_ctx = MarketRegimeContext.from_decision(
            MarketRegimeDecision(
                regime="bull", gradient=0.8, epsilon=0.1, strength=5.0,
                fresh=True, reason="directional_bull",
            )
        )

        prov = _FakeProvider()
        inst = self._inst(prov)

        with patch("order_guard.daily_limit_guard", return_value=(True, None)), \
             patched_profit_gate(True):

            # 1. Action = 'defer' on BUY during bear: returns None with reason 'medium_trend_deferred'
            res = inst.place(
                "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                regime_context=bear_ctx, medium_trend_action="defer",
            )
            self.assertIsNone(res)

            # 2. Action = 'defer' on BUY during bear but bypassed with GT_M: passes through!
            res_bypassed = inst.place(
                "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                regime_context=bear_ctx, medium_trend_action="defer",
                bypass_guards={"GT_M"},
            )
            self.assertIsNotNone(res_bypassed)

            # 3. Action = 'defer' on BUY during bull: passes through
            res_bull = inst.place(
                "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                regime_context=bull_ctx, medium_trend_action="defer",
            )
            self.assertIsNotNone(res_bull)

            # 4. Action = 'scale' on BUY during bear: scales quantity down by medium_trend_scale (0.5)
            res_scaled = inst.place(
                "BUY", 100.0, 2.0, smart=False, wait_for_trend=False,
                regime_context=bear_ctx, medium_trend_action="scale",
                medium_trend_scale=0.5,
            )
            self.assertIsNotNone(res_scaled)
            self.assertEqual(prov.placed[-1][3], 1.0)

            # 5. Action = 'defer' on SELL without explicit regime_context resolves context lazily
            self.assertTrue(oq.is_non_failure_deferral("medium_trend_deferred"))
            outcome = {}
            with patch.object(inst._api, "market_regime_context", return_value=bull_ctx) as mock_ctx:
                res_sell_defer = inst.place(
                    "SELL", 105.0, 1.0, smart=False, wait_for_trend=False,
                    medium_trend_action="defer", _outcome_context=outcome,
                )
            self.assertIsNone(res_sell_defer)
            self.assertEqual(outcome.get("reason"), "medium_trend_deferred")
            mock_ctx.assert_called_once_with(inst.symbol, provider_name=inst.provider_name)

    def test_aborted_by_caller_and_invalid_price_never_enqueued_and_ttl_sec_forwarded(self):
        prov = _FakeProvider()
        inst = self._inst(prov)

        with patch("order_guard.daily_limit_guard", return_value=(True, None)), \
             patched_profit_gate(True):
            # 1. abort_if triggers on first check (before prequeued_claim) -> never enqueued
            oq.rewrite([])
            out1 = {}
            res1 = inst.place(
                "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                abort_if=lambda: True, _outcome_context=out1,
            )
            self.assertIsNone(res1)
            self.assertEqual(out1.get("reason"), "aborted_by_caller")
            self.assertEqual(oq.load_all(), [])

            # 2. abort_if triggers on second check (after prequeued_claim) -> claim completed as terminal success, removed from queue
            calls = {"n": 0}
            def abort_on_second():
                calls["n"] += 1
                return calls["n"] >= 2

            out2 = {}
            res2 = inst.place(
                "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                abort_if=abort_on_second, _outcome_context=out2,
            )
            self.assertIsNone(res2)
            self.assertEqual(out2.get("reason"), "aborted_by_caller")
            self.assertEqual(oq.load_all(), [])

            # 3. invalid_price on BUY -> never enqueued
            out3 = {}
            res3 = inst.place(
                "BUY", -5.0, 1.0, smart=False, wait_for_trend=False,
                _outcome_context=out3,
            )
            self.assertIsNone(res3)
            self.assertEqual(out3.get("reason"), "invalid_price")
            self.assertEqual(oq.load_all(), [])

        # 4. Pre-claim fallback enqueue forwards ttl_sec
        with patch("order_guard.daily_limit_guard", return_value=(True, None)), \
             patched_profit_gate(False):
            oq.rewrite([])
            res4 = inst.place(
                "BUY", 100.0, 1.0, smart=False, wait_for_trend=False,
                ttl_sec=1234.0,
            )
            self.assertIsNone(res4)
            queued = oq.load_all()
            self.assertEqual(len(queued), 1)
            self.assertEqual(queued[0].get("ttl_sec"), 1234.0)

        # 5. Pre-sizing refusal (Stage 1 G_PROF or GO1 daily_limit) with auto-qty (qty=None)
        # symmetrically on BUY and SELL must not raise UnboundLocalError on applied_scale.
        for side, blocked_px, seed_side, seed_px in (
            ("SELL", 98.0, "BUY", 100.0),
            ("BUY", 102.0, "SELL", 100.0),
        ):
            self._clear_state()
            p_sym = _FakeProvider(price=blocked_px)
            p_sym.seed_trade(seed_side, age_sec=400.0, price=seed_px)
            inst_sym = self._inst(p_sym)
            buf = io.StringIO()
            out_sym = {}
            with contextlib.redirect_stdout(buf):
                res_sym = inst_sym.place(
                    side, blocked_px, None, smart=False, wait_for_trend=False,
                    applied_scale=0.5, _outcome_context=out_sym,
                )
            stdout_text = buf.getvalue()
            self.assertIsNone(res_sym)
            self.assertEqual(out_sym.get("reason"), "profit_guard")
            self.assertNotIn("enqueue retry failed", stdout_text)
            self.assertNotIn("applied_scale", stdout_text)
            self.assertEqual(oq.load_all(), [])

    def test_gt_s_exempts_a_resting_limit_bid_inside_place(self):
        """A limit BUY at least the profit margin under the live price fills only on a further drop, so
        Instrument.place() does not defer it on the short trend: the rule probe_entry_gates applies too."""
        self._clear_state()
        p = _FakeProvider(price=100.0)
        inst = self._inst(p)
        margin_pct = order_guard.get_margin_cfg(p.name)
        deep = 100.0 * (1.0 - (margin_pct + 0.5) / 100.0)
        shallow = 100.0 * (1.0 - (margin_pct - 0.5) / 100.0)
        fake_stm = MagicMock()
        fake_stm.should_wait.return_value = True

        def _reason(side, price, **kwargs):
            out = {}
            inst.place(side, price, 1.0, smart=False, caller_owns_retry=True, _outcome_context=out, **kwargs)
            return out.get("reason")

        with patch("cacheManager.get_short_trend_manager", return_value=fake_stm), \
             patch("order_guard.daily_limit_guard", return_value=(True, None)), \
             patched_profit_gate(True):
            self.assertEqual(_reason("BUY", shallow), "trend_deferred")
            self.assertNotEqual(_reason("BUY", deep), "trend_deferred")
            # SELL bypasses GT_S by default (GT_S_ENFORCE_SELL=false), and defers when enabled.
            self.assertNotEqual(_reason("SELL", 100.0 * (1.0 + (margin_pct + 0.5) / 100.0)), "trend_deferred")
            with patch.object(order_guard, "GT_S_ENFORCE_SELL", True):
                self.assertEqual(_reason("SELL", 100.0 * (1.0 + (margin_pct + 0.5) / 100.0)), "trend_deferred")
            self.assertEqual(_reason("BUY", deep, market=True), "trend_deferred")
            self.assertNotEqual(_reason("BUY", shallow, wait_for_trend=False), "trend_deferred")
            # An unread live price never lifts the gate.
            with patch.object(inst, "price", side_effect=RuntimeError("price feed down")):
                self.assertEqual(_reason("BUY", deep), "trend_deferred")
            with patch.object(inst, "price", return_value=None):
                self.assertEqual(_reason("BUY", deep), "trend_deferred")

    def test_vexecutor_orders_pass_place_with_their_own_gates(self):
        """The VExecutor orders through the real place(). The rise entry is near the market, so the short-trend
        gate applies and nothing is queued when it defers (the caller owns the retry), while its profit gate is
        off by config. The deep bid keeps the venue profit gate and, resting under the price, is exempt from
        that trend gate."""
        import vexecutor as vx
        from order_executor import build_producer_place_kwargs

        self._clear_state()
        p = _FakeProvider(price=100.0)
        p.seed_trade("SELL", age_sec=400.0, price=99.5)  # A fleet sale just under the price.
        inst = self._inst(p)
        stm = MagicMock()

        def _refusal(owner, price, crossing):
            out = {}
            cid = ("VR_" if owner == vx.RISE_OWNER else "VX_") + "0" * 28
            inst.place("BUY", price, 1.0, _outcome_context=out, **build_producer_place_kwargs(
                owner=owner, venue=p.name, symbol=SYMBOL, side="BUY", qty=1.0, limit_price=price,
                reference_price=price, crossing_allowed=crossing, wait_for_trend=True, force=False,
                kind="VEXECUTOR_TEST", motivation="vexecutor_test", intent_id=cid, client_order_id=cid,
                ttl_sec=vx.RISE_VALIDITY_SECONDS, created_ts=time.time(), bypass_guards=vx.BYPASS_GUARDS,
            ))
            return out.get("reason")

        with patch("cacheManager.get_short_trend_manager", return_value=stm), \
             patch("order_guard.daily_limit_guard", return_value=(True, None)):
            stm.should_wait.return_value = True  # The short trend falls.
            self.assertEqual(_refusal(vx.RISE_OWNER, 100.1, True), "trend_deferred")
            self.assertEqual((p.placed, oq.load_all()), ([], []))
            self.assertIsNone(_refusal(vx.MODULE, 97.0, False))
            stm.should_wait.return_value = False
            self.assertIsNone(_refusal(vx.RISE_OWNER, 100.1, True))
            self.assertEqual(_refusal(vx.MODULE, 100.1, False), "profit_guard")
        self.assertEqual(
            [(o[2], o[4]["post_only"], o[4]["client_order_id"][:3]) for o in p.placed],
            [(97.0, True, "VX_"), (100.1, False, "VR_")],
        )

    def test_the_vexecutor_exit_passes_place_past_the_guards_for_what_the_wallet_holds(self):
        """The exit of a filled deep bid through the real place(): a passive SELL at the exit price, then the
        market close. The daily cap, the profit reference of another lot and the short trend refuse neither,
        and the quantity is what the wallet holds (the venue kept its fee in the base asset)."""
        import vexecutor as vx
        from order_lifecycle import TrackedOrderLifecycle

        self._clear_state()
        p = _FakeProvider(price=100.0, free_bal=0.999)
        p.seed_trade("BUY", age_sec=400.0, price=120.0)  # Another lot, bought far above the exit price.
        inst = self._inst(p)
        stm = MagicMock()
        stm.should_wait.return_value = True
        now = time.time()

        def _record(episode_ts, deadline_ts, seq):
            return {
                "episode_ts": episode_ts, "qty": 1.0, "price": 105.0, "deadline_ts": deadline_ts, "seq": seq,
                "missing": 0,
            }

        # Two filled bids of the instrument: one exit still rests, the other is past its validity.
        resting_key, close_key = vx._exit_key(SYMBOL, now - 3600.0), vx._exit_key(SYMBOL, now - 7200.0)
        root = {
            resting_key: _record(now - 3600.0, now + 3600.0, 0),
            close_key: _record(now - 7200.0, now - 1.0, 1),
        }
        with patch("cacheManager.get_short_trend_manager", return_value=stm), \
             patch.object(order_guard, "GT_S_ENFORCE_SELL", True), \
             patch("order_guard.daily_limit_guard", return_value=(False, "daily_limit")), \
             patch.object(vx.mkt, "place", side_effect=lambda symbol, side, price, qty, **kw: inst.place(side, price, qty, **kw)), \
             patch.object(vx.mkt, "provider_name_for", return_value=p.name.lower()), \
             patch.object(vx.mkt, "provider_by_name", return_value=p), \
             patch.object(vx.VexecutorStateStore, "save_state"), \
             patch.object(vx, "_lifecycle", side_effect=lambda symbol, validity_sec: TrackedOrderLifecycle(
                 SimpleNamespace(), provider_name=p.name.lower(), max_age_seconds=validity_sec)):
            vx._evaluate_exits(SYMBOL, root, "state.json", now)
        self.assertEqual(
            [(o[1], o[3], o[4]["post_only"], bool(o[4].get("force")), o[4]["kind"]) for o in p.placed],
            [("SELL", 0.999, True, False, "VEXECUTOR_EXIT"), ("SELL", 0.999, False, True, "VEXECUTOR_EXIT_CLOSE")],
        )
        self.assertEqual(p.placed[0][2], 105.0)
        self.assertEqual([root[k]["pending"]["order_id"] for k in (resting_key, close_key)], ["1", "2"])
        self.assertEqual(oq.load_all(), [])  # The caller owns the retry: nothing is queued.

    def test_entry_gate_pass_price_names_the_line_of_each_gate(self):
        """A BUY the profit gate refuses passes the venue margin under the reference it was judged against;
        one the short-trend gate defers passes as a resting bid that margin under the spot."""
        self._clear_state()
        p = _FakeProvider(price=100.0)
        p.seed_trade("SELL", age_sec=400.0, price=99.5)
        inst = self._inst(p)
        margin = order_guard.get_margin_cfg(p.name) / 100.0
        calm = MagicMock()
        calm.should_wait.return_value = False
        with patch("cacheManager.get_short_trend_manager", return_value=calm):
            self.assertEqual(inst.probe_entry_gates("BUY", 99.0, spot_price=100.0), "profit_guard")
            pass_px = inst.entry_gate_pass_price("BUY", 99.0, "profit_guard", spot_price=100.0)
            self.assertAlmostEqual(pass_px, 99.5 * (1.0 - margin))
            self.assertIsNone(inst.probe_entry_gates("BUY", pass_px * 0.9999, spot_price=100.0))
            self.assertEqual(inst.probe_entry_gates("BUY", pass_px * 1.0001, spot_price=100.0), "profit_guard")
            # A resting bid the trend gate exempts still faces the profit gate: the line named clears both.
            self.assertAlmostEqual(
                inst.entry_gate_pass_price("BUY", 99.9, "trend_deferred", spot_price=100.0), 99.5 * (1.0 - margin)
            )
            no_sales = self._inst(_FakeProvider(price=100.0))
            self.assertAlmostEqual(
                no_sales.entry_gate_pass_price("BUY", 99.9, "trend_deferred", spot_price=100.0), 100.0 * (1.0 - margin)
            )
        self.assertIsNone(inst.entry_gate_pass_price("BUY", 99.9, "trend_deferred"))
        self.assertIsNone(inst.entry_gate_pass_price("SELL", 101.0, "profit_guard", spot_price=100.0))
        self.assertIsNone(inst.entry_gate_pass_price("BUY", 99.0, "gate_unavailable", spot_price=100.0))
        # A SELL the profit gate refuses is a loss exit only under its reference. At or over it (by its limit
        # or by the spot it would execute at) it is a profit thinner than the margin, with its own passing line.
        bought = self._inst(_FakeProvider(price=100.4))
        bought._provider.seed_trade("BUY", age_sec=400.0, price=100.0)
        self.assertEqual(bought.probe_entry_gates("SELL", 99.0, spot_price=98.9), "profit_guard")
        self.assertEqual(bought.probe_entry_gates("SELL", 100.5, spot_price=100.4), "profit_below_margin")
        self.assertEqual(bought.probe_entry_gates("SELL", 99.0, spot_price=100.4), "profit_below_margin")
        self.assertIsNone(bought.probe_entry_gates("SELL", 100.0 * (1.0 + margin) * 1.0001, spot_price=100.4))
        self.assertAlmostEqual(
            bought.entry_gate_pass_price("SELL", 100.5, "profit_below_margin", spot_price=100.4), 100.0 * (1.0 + margin)
        )
        # The reference itself, whether the gate passes the order or not; None when it compares none.
        self.assertAlmostEqual(bought.profit_reference_px("SELL", 100.5), 100.0)
        self.assertAlmostEqual(bought.profit_reference_px("SELL", 104.0), 100.0)
        self.assertIsNone(self._inst(_FakeProvider(price=100.4)).profit_reference_px("SELL", 100.5))
        self.assertIsNone(order_guard.profit_reference_price("SELL", 100.5, order_guard.ProfitRefVerdict(True)))
        # The pure rule behind it, symmetric for a SELL and silent for a verdict that carries no reference.
        refused = order_guard.ProfitRefVerdict(False, diff_pct=(46300.0 - 45950.0) / 46300.0 * 100.0, threshold_pct=1.15)
        self.assertAlmostEqual(order_guard.profit_gate_pass_price("BUY", 45950.0, refused), 46300.0 * (1.0 - 0.0115))
        sell = order_guard.ProfitRefVerdict(False, diff_pct=(100.5 - 100.0) / 100.0 * 100.0, threshold_pct=1.15)
        self.assertAlmostEqual(order_guard.profit_gate_pass_price("SELL", 100.5, sell), 101.15)
        self.assertIsNone(order_guard.profit_gate_pass_price("BUY", 45950.0, order_guard.ProfitRefVerdict(False)))
        self.assertIsNone(order_guard.profit_gate_pass_price("BUY", 45000.0, order_guard.ProfitRefVerdict(True, 2.8, 1.15)))

    def test_floor_price_to_tick_never_lands_above_the_price(self):
        """Venue rounding is to nearest; a price computed to stay under a gate line must not be lifted over it."""
        self._clear_state()
        p = _FakeProvider(price=100.0)
        inst = self._inst(p)
        with patch.object(p, "round_price", side_effect=lambda _s, px: round(px, 2)), \
                patch.object(p, "price_tick_size", return_value=0.01):
            self.assertAlmostEqual(inst.floor_price_to_tick(45767.554), 45767.55)
            self.assertAlmostEqual(inst.floor_price_to_tick(45767.556), 45767.55)
            self.assertAlmostEqual(inst.floor_price_to_tick(45767.55), 45767.55)
        with patch.object(p, "round_price", side_effect=lambda _s, px: round(px, 2)), \
                patch.object(p, "price_tick_size", return_value=0.0):
            self.assertIsNone(inst.floor_price_to_tick(45767.556))
        self.assertIsNone(inst.floor_price_to_tick(0.0))

    def test_gt_s_respects_bypass_guards_and_sell_enforcement_policy(self):
        """GT_S honors bypass_guards ('GT_S' or 'all') and GT_S_ENFORCE_SELL policy in Instrument.place."""
        self._clear_state()
        p = _FakeProvider(price=100.0)
        inst = self._inst(p)

        fake_stm = MagicMock()
        fake_stm.should_wait.return_value = True

        with patch("cacheManager.get_short_trend_manager", return_value=fake_stm), \
             patch("order_guard.daily_limit_guard", return_value=(True, None)), \
             patched_profit_gate(True):
            # 1. Caller requests bypass_guards={"GT_S"} or {"all"} -> bypasses GT_S cleanly.
            out_buy = {}
            res_buy = inst.place(
                "BUY", 100.0, 1.0, smart=False,
                bypass_guards={"GT_S"}, caller_owns_retry=True,
                _outcome_context=out_buy,
            )
            self.assertIsNotNone(res_buy)
            self.assertNotEqual(out_buy.get("reason"), "trend_deferred")

            # 2. Without bypass, BUY still defers while SELL executes when GT_S_ENFORCE_SELL=False.
            out_buy_def = {}
            res_buy_def = inst.place(
                "BUY", 100.0, 1.0, smart=False,
                caller_owns_retry=True, _outcome_context=out_buy_def,
            )
            self.assertIsNone(res_buy_def)
            self.assertEqual(out_buy_def.get("reason"), "trend_deferred")

            out_sell = {}
            res_sell = inst.place(
                "SELL", 100.0, 1.0, smart=False,
                caller_owns_retry=True, _outcome_context=out_sell,
            )
            self.assertIsNotNone(res_sell)
            self.assertNotEqual(out_sell.get("reason"), "trend_deferred")

            # 3. Emergency Stop-Loss with bypass_guards={"all"} is NEVER blocked by GT_S even if GT_S_ENFORCE_SELL=True.
            with patch.object(order_guard, "GT_S_ENFORCE_SELL", True):
                out_mt_sl = {}
                res_mt_sl = inst.place(
                    "SELL", 94.2, 1.0, smart=False,
                    bypass_guards={"all"}, wait_for_trend=True,
                    caller_owns_retry=True, _outcome_context=out_mt_sl,
                )
                self.assertIsNotNone(res_mt_sl)
                self.assertNotEqual(out_mt_sl.get("reason"), "trend_deferred")

    def test_place_golden_characterization_matrix(self):
        """Step 0 Golden Characterization Matrix for Instrument.place().

        Freezes exact return values, _outcome_context fields, order_outcomes_*.log
        columns (including sys._getframe(1) caller filename and regime telemetry),
        order_retry outbox state transitions, _EXECUTION_AUDIT events, and provider
        place_order kwargs across all placement stages.
        """

        def read_audit_events():
            audit_files = glob.glob(os.path.join(self._log_tmp, "execution_audit_*.jsonl"))
            events = []
            for af in sorted(audit_files):
                with open(af, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            events.append(json.loads(line))
            return events

        def clear_all():
            self._clear_state()
            for af in glob.glob(os.path.join(self._log_tmp, "execution_audit_*.jsonl")):
                os.remove(af)

        # ------------------------------------------------------------------
        # 1. Pre-pipeline early refusals: update _outcome_context, NO log, NO outbox
        # ------------------------------------------------------------------
        with self.subTest("pre_pipeline_early_refusals"):
            clear_all()
            p = _FakeProvider(price=100.0)
            inst = self._inst(p)

            # 1a. invalid_side
            ctx_side = {}
            self.assertIsNone(inst.place("INVALID_SIDE", 100.0, 1.0, _outcome_context=ctx_side))
            self.assertEqual(ctx_side, {"accepted": False, "reason": "invalid_side", "state": "refused"})
            self.assertEqual(self._log_lines(), [])
            self.assertEqual(oq.load_all(), [])

            # 1b. invalid_cache_permit_provider
            ctx_permit = {}
            self.assertIsNone(inst.place("BUY", 100.0, 1.0, cache_permit={"tok": 1}, _outcome_context=ctx_permit))
            self.assertEqual(ctx_permit, {"accepted": False, "reason": "invalid_cache_permit_provider", "state": "refused"})
            self.assertEqual(self._log_lines(), [])

            # 1c. execution_gate_unavailable
            ctx_gate = {}
            inst_broken = self._inst(_FakeProvider(live=lambda: (_ for _ in ()).throw(RuntimeError("gate crash"))))
            self.assertIsNone(inst_broken.place("BUY", 100.0, 1.0, _outcome_context=ctx_gate))
            self.assertEqual(ctx_gate, {"accepted": False, "reason": "execution_gate_unavailable", "state": "refused"})
            self.assertEqual(self._log_lines(), [])

            # 1d. retry_price_constraint_unsupported on guards_internally() provider
            ctx_internal = {}
            inst_internal = self._inst(_GuardsInternallyProvider())
            self.assertIsNone(
                inst_internal.place("BUY", 100.0, 1.0, _retry_requested_price=100.0, _outcome_context=ctx_internal)
            )
            self.assertEqual(
                ctx_internal,
                {"accepted": False, "reason": "retry_price_constraint_unsupported", "state": "refused"},
            )
            self.assertEqual(self._log_lines(), [])

            # 1e. T212 order_validity injection + motivation->kind normalization on guards_internally()
            p_t212 = _GuardsInternallyProvider(name="t212")
            inst_t212 = Instrument(
                name="NVDA", symbol=SYMBOL, provider="t212", base="NVDA", quote="USD",
                params={"execution.order_validity": " day "}, api=MarketApi([p_t212]),
            )
            res_t212 = inst_t212.place("buy", 100.0, 2.0, motivation="dip_entry")
            self.assertEqual(res_t212, {"orderId": 1})
            self.assertEqual(len(p_t212.placed), 1)
            self.assertEqual(p_t212.placed[0][1], "BUY")
            self.assertEqual(p_t212.placed[0][4]["kind"], "dip_entry")
            self.assertEqual(p_t212.placed[0][4]["order_validity"], "DAY")

        # ------------------------------------------------------------------
        # 2. Guard bypass revocations, GT_M scaling, caller frame & regime log
        # ------------------------------------------------------------------
        with self.subTest("gt_m_scaling_and_caller_frame_and_regime_telemetry"):
            clear_all()
            p = _FakeProvider(price=100.0)
            inst = self._inst(
                p,
                params={
                    "medium_trend_action": "scale",
                    "medium_trend_scale": "0.4",
                },
            )
            regime = {
                "regime": "bear",
                "strength": 0.81234,
                "source": "intelligence_bus",
                "fresh": True,
                "fallback_used": False,
                "reason": "macro_bear",
            }
            ctx_scale = {}
            res = inst.place(
                "BUY", 100.0, 10.0,
                smart=False,
                wait_for_trend=False,
                bypass_guards={"profit_guard"},
                regime_context=regime,
                intent_id="intent-gtm-1",
                kind="gtm_test",
                _outcome_context=ctx_scale,
            )
            self.assertIsNotNone(res)
            self.assertTrue(ctx_scale["accepted"])
            self.assertEqual(ctx_scale["state"], "accepted")
            self.assertIsNone(ctx_scale["reason"])
            self.assertAlmostEqual(ctx_scale["submitted_qty"], 4.0)
            self.assertAlmostEqual(ctx_scale["submitted_price"], 100.0)
            self.assertEqual(ctx_scale["intent_id"], "intent-gtm-1")
            self.assertTrue(ctx_scale.get("client_order_id"))

            # Verify log_order_outcome columns including caller filename and regime fields
            lines = self._log_lines()
            self.assertEqual(len(lines), 1)
            cols = lines[0].split("|")
            self.assertEqual(cols[1], SYMBOL)
            self.assertEqual(cols[2], "BUY")
            self.assertEqual(float(cols[3]), 100.0)
            self.assertAlmostEqual(float(cols[4]), 4.0)
            self.assertEqual(cols[5], "accepted")
            self.assertEqual(cols[6], "")
            self.assertEqual(cols[7], "test_instrument_guards.py")
            self.assertEqual(cols[8], "gtm_test")
            self.assertEqual(cols[9], "bear")
            self.assertEqual(cols[10], "0.8123")
            self.assertEqual(cols[11], "intelligence_bus")
            self.assertEqual(cols[12], "True")
            self.assertEqual(cols[13], "False")
            self.assertEqual(cols[14], "macro_bear")

            # Verify outbox persisted applied_scale and completed as accepted
            tracked = oq.load_all()
            self.assertEqual(len(tracked), 1)
            self.assertEqual(tracked[0]["lifecycle"], "accepted")
            self.assertAlmostEqual(tracked[0]["qty"], 4.0)
            self.assertAlmostEqual(tracked[0]["place_kwargs"]["applied_scale"], 0.4)

            # Verify execution audit events: a scaled order journals its scale (no guard reason for a trend scale)
            audits = read_audit_events()
            self.assertEqual([a["event"] for a in audits], ["submit_requested", "submit_scaled", "submit_accepted"])
            self.assertEqual(audits[0]["intent_id"], "intent-gtm-1")
            self.assertAlmostEqual(audits[1]["qty"], 4.0)
            self.assertAlmostEqual(audits[1]["scale"], 0.4)
            self.assertNotIn("scale_reason", audits[1])
            self.assertEqual(audits[2]["order_id"], "1")

        # ------------------------------------------------------------------
        # 3. Permit-gated market dispatch re-check with late intelligence scaling
        # ------------------------------------------------------------------
        with self.subTest("permit_market_dispatch_late_scale_and_claim_sync"):
            clear_all()
            p_perm = _FakeProvider(
                name="Binance",
                price=100.0,
                requires_permit=True,
                supports_biz_min=True,
                window_ref=100.0,
                policy_cap=lambda symbol, side, price, qty, available_qty, **kwargs: qty,
            )
            inst_perm = self._inst(p_perm)
            # Late intelligence scale triggered only during final market profit_guard
            late_regime = {"regime": "bear", "suggested_scale": 1.0}

            def _profit_guard_mutating_regime(prov, sym, side, px, margin, **kw):
                # At Stage 3 (pre-persist), keep scale=1.0; at dispatch final_profit_check, recommend 0.5 scale
                if len(p_perm.preflight_calls) >= 1:
                    late_regime["suggested_scale"] = 0.5
                    late_regime["intelligence_reason"] = "stablecoin_supply_shrinking (7d=-0.04%)"
                return True

            ctx_perm = {}
            with patched_profit_gate(side_effect=_profit_guard_mutating_regime):
                res_perm = inst_perm.place(
                    "BUY", 100.0, 10.0,
                    market=True,
                    smart=False,
                    wait_for_trend=False,
                    regime_context=late_regime,
                    intent_id="intent-perm-mkt",
                    _outcome_context=ctx_perm,
                )

            self.assertIsNotNone(res_perm, ctx_perm)
            self.assertEqual(p_perm.state_prepared, 1)
            self.assertEqual(p_perm.state_validated, 1)
            # Preflight called twice: once for qty=10.0, then re-acquired after late dispatch scaling to 5.0
            self.assertEqual([c[2] for c in p_perm.preflight_calls], [10.0, 5.0])
            self.assertAlmostEqual(ctx_perm["submitted_qty"], 5.0)
            placed_kw = p_perm.placed[0][4]
            self.assertEqual(placed_kw["cache_permit"], {"permit_qty": 5.0, "seq": 2})
            self.assertTrue(placed_kw["market"])
            self.assertTrue(placed_kw["force"])
            self.assertTrue(placed_kw["_balance_verified"])
            self.assertEqual(placed_kw["known_balance"], 1_000_000.0)
            self.assertTrue(placed_kw["enforce_business_minimum"])

            audits = read_audit_events()
            self.assertEqual(
                [a["event"] for a in audits],
                ["submit_requested", "submit_scaled", "submit_accepted"],
            )
            self.assertAlmostEqual(audits[1]["qty"], 5.0)
            self.assertAlmostEqual(audits[1]["scale"], 0.5)
            self.assertEqual(audits[1]["scale_reason"], "stablecoin_supply_shrinking (7d=-0.04%)")

        # ------------------------------------------------------------------
        # 4. Post-persist SubmissionRefused vs mid-flight abort vs unknown
        # ------------------------------------------------------------------
        with self.subTest("post_persist_abort_completes_claim_as_success_not_retry"):
            clear_all()
            p_abort = _FakeProvider(price=100.0)
            inst_abort = self._inst(p_abort)

            # Abort triggers only after enqueue_claimed (on the second check of abort_if)
            abort_calls = []

            def _late_abort():
                abort_calls.append(1)
                return len(abort_calls) >= 2

            ctx_abort = {}
            res_abort = inst_abort.place(
                "BUY", 100.0, 2.0,
                smart=False,
                wait_for_trend=False,
                bypass_guards={"profit_guard"},
                abort_if=_late_abort,
                intent_id="intent-late-abort",
                _outcome_context=ctx_abort,
            )
            self.assertIsNone(res_abort)
            self.assertEqual(ctx_abort["state"], "refused")
            self.assertEqual(ctx_abort["reason"], "aborted_by_caller")
            self.assertEqual(ctx_abort["intent_id"], "intent-late-abort")
            # Because prequeued_claim was already created, complete_claim("success") removes it from active retry
            self.assertEqual(oq.load_all(), [])
            audits = read_audit_events()
            self.assertEqual([a["event"] for a in audits], ["submit_requested", "submit_refused"])
            self.assertEqual(audits[1]["failure_reason"], "aborted_by_caller")

        # ------------------------------------------------------------------
        # 5. Pre-submit refusal enqueue: orig_qty=None vs explicit orig_qty
        # ------------------------------------------------------------------
        with self.subTest("pre_submit_refusal_enqueues_scaled_qty_only_when_orig_qty_is_none"):
            clear_all()
            p_cap = _FakeProvider(price=100.0, policy_cap=20.0, window_ref=100.0)
            inst_cap = self._inst(
                p_cap,
                params={"medium_trend_action": "scale", "medium_trend_scale": "0.5"},
            )
            bear_regime = {"regime": "bear"}

            # 5a. orig_qty=None -> sized to 20.0, GT_M scales to 10.0 (scale=0.5), then profit_guard refuses
            with patch("order_guard.check_math_profit_reference", return_value=True), \
                 patched_profit_gate(False):
                res_none_qty = inst_cap.place(
                    "BUY", 100.0, None,
                    smart=False, wait_for_trend=False, regime_context=bear_regime,
                )
            self.assertIsNone(res_none_qty)
            q_records = oq.load_all()
            self.assertEqual(len(q_records), 1)
            self.assertAlmostEqual(q_records[0]["qty"], 10.0)
            self.assertAlmostEqual(q_records[0]["place_kwargs"].get("applied_scale"), 0.5)

            # 5b. orig_qty=20.0 -> GT_M scales to 10.0, then profit_guard refuses -> enqueues original 20.0 without applied_scale
            clear_all()
            with patch("order_guard.check_math_profit_reference", return_value=True), \
                 patched_profit_gate(False):
                res_expl_qty = inst_cap.place(
                    "BUY", 100.0, 20.0,
                    smart=False, wait_for_trend=False, regime_context=bear_regime,
                )
            self.assertIsNone(res_expl_qty)
            q_records_2 = oq.load_all()
            self.assertEqual(len(q_records_2), 1)
            self.assertAlmostEqual(q_records_2[0]["qty"], 20.0)
            self.assertNotIn("applied_scale", q_records_2[0]["place_kwargs"])

        # ------------------------------------------------------------------
        # 6. Pre-submit outbox persistence failure blocks submit
        # ------------------------------------------------------------------
        with self.subTest("pre_submit_persist_failed_blocks_venue_call"):
            clear_all()
            p_pers = _FakeProvider(price=100.0)
            inst_pers = self._inst(p_pers)
            ctx_pers = {}
            with patch("order_retry.enqueue_claimed", return_value=None):
                res_pers = inst_pers.place(
                    "BUY", 100.0, 1.0,
                    smart=False, wait_for_trend=False,
                    bypass_guards={"profit_guard"},
                    _outcome_context=ctx_pers,
                )
            self.assertIsNone(res_pers)
            self.assertEqual(p_pers.placed, [])
            self.assertEqual(ctx_pers["state"], "refused")
            self.assertEqual(ctx_pers["reason"], "pre_submit_persist_failed")
            self.assertTrue(any("|refused|pre_submit_persist_failed|test_instrument_guards.py|" in l for l in self._log_lines()))

        # ------------------------------------------------------------------
        # 7. Smart pricing with defers_smart_cancellation forwards orig_price
        # ------------------------------------------------------------------
        with self.subTest("smart_pricing_defers_cancel_and_forwards_orig_price"):
            clear_all()
            p_def = _FakeProvider(
                price=100.0,
                defers_cancel=True,
                adjust_price_fn=lambda prov, symbol, side, price, cancel_opposite=True: (
                    setattr(prov, "last_cancel_opposite", cancel_opposite) or (price - 0.5)
                ),
            )
            p_def.round_price = lambda symbol, price: round(price, 2)
            inst_def = self._inst(p_def)
            ctx_def = {}
            res_def = inst_def.place(
                "BUY", 100.0, 1.0,
                smart=True, wait_for_trend=False,
                bypass_guards={"profit_guard"},
                _outcome_context=ctx_def,
            )
            self.assertIsNotNone(res_def)
            self.assertFalse(p_def.last_cancel_opposite)
            self.assertAlmostEqual(ctx_def["submitted_price"], 99.5)
            self.assertAlmostEqual(p_def.placed[0][2], 99.5)
            self.assertAlmostEqual(p_def.placed[0][4]["_cancel_opposite_requested_price"], 100.0)


class TestOrderRollback(unittest.TestCase):
    def test_extract_order_restore_params_binance_and_kraken(self):
        b_ord = {"orderId": "12345", "side": "SELL", "price": "150.25", "origQty": "2.5"}
        params = extract_order_restore_params(b_ord)
        self.assertEqual(params["side"], "SELL")
        self.assertEqual(params["limit"], 150.25)
        self.assertEqual(params["qty"], 2.5)
        self.assertEqual(params["kind"], "TP")

        k_ord = {"id": "OG-KRAKEN", "side": "sell", "price": 105.0, "vol": 10.0}
        params_k = extract_order_restore_params(k_ord)
        self.assertEqual(params_k["side"], "SELL")
        self.assertEqual(params_k["limit"], 105.0)
        self.assertEqual(params_k["qty"], 10.0)

    def test_extract_order_restore_params_t212(self):
        t_ord = {"id": "58805932163", "side": "SELL", "qty": 0.19, "limit": 176.31, "level": 11.0, "kind": "TP"}
        params = extract_order_restore_params(t_ord)
        self.assertEqual(params["side"], "SELL")
        self.assertEqual(params["limit"], 176.31)
        self.assertEqual(params["qty"], 0.19)
        self.assertEqual(params["level"], 11.0)
        self.assertEqual(params["kind"], "TP")

    def test_restore_cancelled_orders_skips_invalid_and_calls_restore(self):
        cancelled = [
            {"side": "SELL", "limit": 100.0, "qty": 1.0},
            {"side": "SELL", "limit": 0.0, "qty": 1.0},
            {"side": "SELL", "limit": 120.0, "qty": 0.0},
            {"side": "BUY", "limit": 90.0, "qty": 2.0, "kind": "ENTRY"},
        ]
        restored_calls = []

        def mock_restore(p):
            restored_calls.append(p)
            return True

        logs = []
        count = restore_cancelled_orders(cancelled, restore_fn=mock_restore, log_fn=logs.append, reason="test run")
        self.assertEqual(count, 2)
        self.assertEqual(len(restored_calls), 2)
        self.assertEqual(restored_calls[0]["side"], "SELL")
        self.assertEqual(restored_calls[0]["limit"], 100.0)
        self.assertEqual(restored_calls[1]["side"], "BUY")
        self.assertEqual(restored_calls[1]["limit"], 90.0)

    def test_restore_handles_callback_exceptions_gracefully(self):
        cancelled = [
            {"side": "SELL", "limit": 100.0, "qty": 1.0},
            {"side": "SELL", "limit": 110.0, "qty": 1.0},
        ]
        calls = []

        def failing_restore(p):
            calls.append(p)
            if len(calls) == 1:
                raise RuntimeError("venue connection dropped")
            return True

        logs = []
        count = restore_cancelled_orders(cancelled, restore_fn=failing_restore, log_fn=logs.append, reason="test failure")
        self.assertEqual(count, 1)
        self.assertEqual(len(calls), 2)
        self.assertTrue(any("failed restoring order" in l for l in logs))

    def test_extract_order_restore_params_prefers_remaining_qty(self):
        b_ord = {"orderId": "999", "side": "SELL", "price": "100.0", "origQty": "10.0", "remainingQty": "3.5"}
        params = extract_order_restore_params(b_ord)
        self.assertEqual(params["qty"], 3.5)

    def test_bot_priority_hierarchy_and_preempt_lower_priority_open_orders(self):
        from order_lifecycle import preempt_lower_priority_open_orders
        from providers.order_id_context import (
            bot_priority_rank,
            can_bot_preempt_order,
            is_order_repriceable_by_monitororder,
            preemptible_owners_for,
            resolve_monitororder_replace_prefix,
            resolve_priority_bot_owner,
        )

        # 1. Hierarchy: rtrade (10) < tradeall (20) < assetguardian (30) < monitortrades (40)
        #    monitororder has no standalone rank and preserves the modified order's owner rank
        self.assertEqual(bot_priority_rank("monitororder"), 0)
        self.assertEqual(preemptible_owners_for("rtrade"), frozenset())
        self.assertEqual(preemptible_owners_for("tradeall"), frozenset({"rtrade"}))
        self.assertEqual(
            preemptible_owners_for("assetguardian"),
            frozenset({"rtrade", "tradeall"}),
        )
        self.assertEqual(resolve_monitororder_replace_prefix("tradeall"), "MO_TA_OR")
        self.assertEqual(resolve_monitororder_replace_prefix("manual"), "MO_MN_OR")
        self.assertEqual(resolve_monitororder_replace_prefix("monitortrades"), "MO_MT_OR")
        self.assertEqual(resolve_priority_bot_owner("MO_TA_OR_123"), "tradeall")
        self.assertEqual(resolve_priority_bot_owner("MO_MN_OR_123"), "manual")
        self.assertEqual(resolve_priority_bot_owner("MO_AG_OR_123"), "assetguardian")
        self.assertEqual(resolve_priority_bot_owner("MO_AI_OR_123"), "ai_executor")
        self.assertTrue(is_order_repriceable_by_monitororder("", resolved_owner="unspecified"))
        self.assertTrue(is_order_repriceable_by_monitororder("MO_OR_123", resolved_owner="tradeall"))
        self.assertFalse(is_order_repriceable_by_monitororder("", resolved_owner="rtrade"))
        self.assertFalse(is_order_repriceable_by_monitororder("MO_OR_123", resolved_owner="monitortrades"))
        from providers.order_id_context import derive_venue_128bit_client_order_id, resolve_order_actor
        import order_retry as oq_mod
        self.assertEqual(resolve_order_actor({"clientOrderId": "MO_AI_OR_123"}), "AI")
        self.assertEqual(
            oq_mod.infer_record_owner(
                {"client_order_id": "MO_OR_2", "place_kwargs": {"parent_owner": "monitororder", "parent_client_order_id": "MO_TA_OR_1"}}
            ),
            "tradeall",
        )
        self.assertEqual(
            oq_mod.infer_record_owner({"order_id": "T212_99", "place_kwargs": {"module": "rtrade"}}),
            "rtrade",
        )
        krk_cid = derive_venue_128bit_client_order_id("kraken", "RT_OR_krk1_0")
        hl_cid = derive_venue_128bit_client_order_id("hyperliquid", "RT_OR_hl1_0")
        krk_keys = oq_mod._active_order_keys(
            {"lifecycle": "accepted", "provider_name": "kraken", "order_id": "O_KRK_1", "place_kwargs": {"client_order_id": "RT_OR_krk1_0"}}
        )
        hl_keys = oq_mod._active_order_keys(
            {"lifecycle": "accepted", "provider_name": "hyperliquid", "order_id": "O_HL_1", "place_kwargs": {"client_order_id": "RT_OR_hl1_0"}}
        )
        self.assertIn(krk_cid, krk_keys)
        self.assertIn(hl_cid, hl_keys)
        self.assertTrue(can_bot_preempt_order("tradeall", {"clientOrderId": "RT_100"}))
        self.assertFalse(can_bot_preempt_order("tradeall", {"clientOrderId": "AG_100"}))
        self.assertTrue(can_bot_preempt_order("assetguardian", {"clientOrderId": "TO_200"}))
        self.assertTrue(can_bot_preempt_order("assetguardian", {"clientOrderId": "RT_100"}))
        self.assertFalse(can_bot_preempt_order("rtrade", {"clientOrderId": "RT_100"}))

        # 2. Preemption cancels lowest-priority first (rtrade before tradeall) and preserves higher-priority orders
        open_list = [
            {"orderId": "ta_1", "clientOrderId": "TO_1", "side": "BUY", "price": "99.0", "origQty": "1.0"},
            {"orderId": "rt_1", "clientOrderId": "RT_1", "side": "BUY", "price": "98.0", "origQty": "2.0"},
            {"orderId": "mt_1", "clientOrderId": "MT_1", "side": "BUY", "price": "97.0", "origQty": "3.0"},
        ]
        cancelled_ids = []
        snapshots = []
        dummy_inst = SimpleNamespace(
            open_orders=lambda: open_list,
            cancel_order=lambda oid: cancelled_ids.append(oid) or True,
        )
        # tradeall only cancels rtrade (rt_1)
        res_ta = preempt_lower_priority_open_orders(
            dummy_inst, "BTCUSDC", "BUY", "tradeall", canceled_orders_out=snapshots
        )
        self.assertEqual(res_ta, ["rt_1"])
        self.assertEqual(len(snapshots), 1)

        # assetguardian cancels both rtrade and tradeall, in priority order (rt_1 then ta_1), keeping mt_1 untouched
        cancelled_ids.clear()
        res_ag = preempt_lower_priority_open_orders(
            dummy_inst, "BTCUSDC", "BUY", "assetguardian"
        )
        self.assertEqual(res_ag, ["rt_1", "ta_1"])

        # 3. QuantityDecision.wallet_constrained is True when balance_cap clamps explicit requested_qty or insufficient_funds,
        #    and False when policy_cap==0 (qty_zero_after_policy) or balance_cap >= requested_qty
        from providers.quantity import QuantityDecision
        dec_clamped = QuantityDecision(
            requested_qty=0.01, balance_cap=0.002, policy_cap=0.01, fee_cap=0.002, final_qty=0.002
        )
        self.assertTrue(dec_clamped.wallet_constrained)
        dec_sell_policy_clamped = QuantityDecision(
            requested_qty=0.01, balance_cap=0.002, policy_cap=0.002, fee_cap=0.002, final_qty=0.002
        )
        self.assertTrue(dec_sell_policy_clamped.wallet_constrained)
        dec_weighted_auto = QuantityDecision(
            requested_qty=float("inf"), balance_cap=0.06, policy_cap=0.03, fee_cap=0.0599, final_qty=0.0, refuse_reason="below_min_notional"
        )
        self.assertTrue(dec_weighted_auto.wallet_constrained)
        dec_policy_zero = QuantityDecision(
            requested_qty=float("inf"), balance_cap=10.0, policy_cap=0.0, fee_cap=10.0, final_qty=0.0, refuse_reason="qty_zero_after_policy"
        )
        self.assertFalse(dec_policy_zero.wallet_constrained)
        dec_plenty = QuantityDecision(
            requested_qty=0.00001, balance_cap=10.0, policy_cap=10.0, fee_cap=10.0, final_qty=0.0, refuse_reason="below_min_notional"
        )
        self.assertFalse(dec_plenty.wallet_constrained)

        # 4. Dust/zero balance preemption prechecks:
        #    - Empty wallet with NO preemptible open orders reports balance_unavailable even if short-trend waits.
        #    - Dust wallet ($4 < min_notional) WITH a preemptible rtrade open order reports trend_deferred (not below_min_notional)
        #      when short-trend waits, and skips rollback when retry_enqueued=True while restoring once on terminal refusal.
        from order_lifecycle import has_preemptible_open_orders
        from tests.conftest import DummySpotExecutionProvider, SingleProviderApi
        import instrument as inst_mod

        self.assertFalse(has_preemptible_open_orders(SimpleNamespace(open_orders=lambda: []), "BTCUSDC", "BUY", "tradeall"))
        self.assertTrue(has_preemptible_open_orders(dummy_inst, "BTCUSDC", "BUY", "tradeall"))

        prov_preempt = DummySpotExecutionProvider(name="kraken")
        prov_preempt.open_orders_list = []
        prov_preempt.free_bal = 0.0
        prov_preempt.open_orders = lambda _sym=None: list(prov_preempt.open_orders_list)
        prov_preempt.cancel_order = lambda _sym, oid=None: cancelled_ids.append(oid or _sym) or True
        prov_preempt.free_balance = lambda _asset: prov_preempt.free_bal

        def _qty_dec(_sym, _side, px, req_qty, **kw):
            kb = kw.get("known_balance")
            cap = (kb / px) if (kb is not None and px > 0) else 0.0
            if cap * px < 10.0:
                return QuantityDecision(
                    requested_qty=req_qty, balance_cap=cap, policy_cap=req_qty, fee_cap=cap,
                    final_qty=0.0, refuse_reason="below_min_notional", balance_asset="USDC",
                )
            return QuantityDecision(
                requested_qty=req_qty, balance_cap=cap, policy_cap=req_qty, fee_cap=cap,
                final_qty=min(req_qty, cap), balance_asset="USDC",
            )

        prov_preempt.quantity_decision = _qty_dec
        inst_p = Instrument(
            "BTCUSDC", "BTCUSDC", "kraken", base="BTC", quote="USDC",
            api=SingleProviderApi(prov_preempt),
        )
        with patch.object(inst_mod.pw, "should_wait_short_trend", return_value=True):
            out_empty = {}
            self.assertIsNone(
                inst_p.place(
                    "BUY", 100.0, 1.0, module="tradeall", cancelorders=True,
                    wait_for_trend=True, smart=False, caller_owns_retry=True,
                    bypass_guards={"all"}, _outcome_context=out_empty,
                )
            )
            self.assertEqual(out_empty.get("reason"), "balance_unavailable")

            # Dust balance ($4) + preemptible RT_1 open order + short-trend waiting -> trend_deferred (not below_min_notional)
            prov_preempt.free_bal = 4.0
            prov_preempt.open_orders_list = [
                {"orderId": "rt_dust_1", "clientOrderId": "RT_1", "side": "BUY", "price": "98.0", "origQty": "5.0"}
            ]
            cancelled_ids.clear()
            out_dust_defer = {}
            non_gts_bypass = {"GO1", "G_PROF", "G_QLIMIT1", "G_QLIMIT2", "GI_WHALE", "GI_OBOOK", "GI_FUNDING", "GLLM1", "GLLM2", "GLLM3"}
            self.assertIsNone(
                inst_p.place(
                    "BUY", 100.0, 1.0, module="tradeall", cancelorders=True,
                    wait_for_trend=True, smart=False, caller_owns_retry=True,
                    bypass_guards=non_gts_bypass, _outcome_context=out_dust_defer,
                )
            )
            self.assertEqual(out_dust_defer.get("reason"), "trend_deferred")
            self.assertEqual(cancelled_ids, [])

        # When preempted order is unlocked ($500) and a later deferral enqueues retry (retry_enqueued=True),
        # preempted order is NOT restored on top of the active retry; on terminal refusal it IS restored once.
        prov_preempt.open_orders_list = [
            {"orderId": "rt_unlock_1", "clientOrderId": "RT_1", "side": "BUY", "price": "98.0", "origQty": "5.0"}
        ]
        prov_preempt.free_bal = 4.0

        def _cancel_and_credit(_sym, oid=None):
            cancelled_ids.append(oid or _sym)
            prov_preempt.free_bal = 500.0
            return True

        prov_preempt.cancel_order = _cancel_and_credit
        restored_Rollbacks = []
        with patch.object(
            inst_mod.order_lifecycle, "restore_cancelled_instrument_orders",
            side_effect=lambda *a, **kw: restored_Rollbacks.append((a, kw)) or 1,
        ), patch.object(inst_mod.order_retry, "enqueue", return_value="rec_1"):
            # Flip short-trend False on precheck, True on Stage 2 gate -> retry_enqueued=True -> 0 rollbacks
            trend_seq = iter([False, True])
            with patch.object(inst_mod.pw, "should_wait_short_trend", side_effect=lambda *a, **k: next(trend_seq)):
                self.assertIsNone(
                    inst_p.place(
                        "BUY", 100.0, 1.0, module="tradeall", cancelorders=True,
                        wait_for_trend=True, smart=False, caller_owns_retry=False,
                        bypass_guards=non_gts_bypass,
                    )
                )
            self.assertEqual(len(restored_Rollbacks), 0)

            # Terminal pre-submit abort (aborted_by_caller, retry_enqueued=False) -> restores preempted order once
            prov_preempt.free_bal = 4.0
            with patch.object(inst_mod.pw, "should_wait_short_trend", return_value=False):
                self.assertIsNone(
                    inst_p.place(
                        "BUY", 100.0, 1.0, module="tradeall", cancelorders=True,
                        wait_for_trend=False, smart=False, early_abort_if=lambda: True,
                        bypass_guards={"all"},
                    )
                )
            self.assertEqual(len(restored_Rollbacks), 1)


# ---------------------------------------------------------------------------
# Consolidated from tests/test_trade_cooldown.py & tests/test_active_intents.py
# ---------------------------------------------------------------------------


def _write_intent_file(path, payload, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ("\n".join(json.dumps(row) for row in payload) + "\n"
            if lines else json.dumps(payload))
    path.write_text(text, encoding="utf-8")


def test_normalizes_multiple_owners_without_writing(tmp_path):
    outbox = tmp_path / "cachedb/order_retry_queue.jsonl"
    t212 = tmp_path / "statedb/bots/t212/.state_NVDA_US_EQ.json"
    rtrade = tmp_path / "cachedb/rtrade_pairs_state.json"
    _write_intent_file(outbox, [{
        "intent_id": "out-1", "provider_name": "Binance", "symbol": "TAOUSDC",
        "side": "BUY", "qty": 2, "lifecycle": "submit_pending",
    }], lines=True)
    _write_intent_file(t212, {
        "pending_submit": {"intent_id": "t-1", "side": "SELL", "qty": 1,
                           "limit": 150, "submission_outcome": "unknown"},
    })
    _write_intent_file(rtrade, {"pairs": {"pair-1": {
        "symbol": "BTCUSDC", "terminal": False,
        "intents": {"limit:BUY": {
            "intent_id": "r-1", "side": "BUY", "requested_qty": 0.1,
            "client_order_id": "CID-R", "order_id": "77",
        }},
    }}})
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
              for path in (outbox, t212, rtrade)}

    result = build_active_intent_index(str(tmp_path))

    assert result["read_only"] is True
    assert {row["intent_id"] for row in result["intents"]} == {"out-1", "t-1", "r-1"}
    assert next(row for row in result["intents"] if row["intent_id"] == "t-1")["status"] == "unknown"
    assert next(row for row in result["intents"] if row["intent_id"] == "r-1")["symbol"] == "BTCUSDC"
    for path, snapshot in before.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns) == snapshot


def test_excludes_terminal_intents_and_reports_corrupt_sources(tmp_path):
    _write_intent_file(tmp_path / "cachedb/rtrade_pairs_state.json", {"pairs": {
        "done": {"terminal": True, "intents": {"x": {
            "intent_id": "done", "side": "SELL", "qty": 1,
        }}},
    }})
    corrupt = tmp_path / "cachedb/assetguardian_state.json"
    corrupt.write_text("{broken", encoding="utf-8")

    result = build_active_intent_index(str(tmp_path))

    assert result["intents"] == []
    assert result["errors"][0]["source"] == "cachedb/assetguardian_state.json"


def test_summary_calculates_pending_notional_and_net_exposures(tmp_path):
    outbox = tmp_path / "cachedb/order_retry_queue.jsonl"
    _write_intent_file(outbox, [
        {"intent_id": "buy-1", "symbol": "BTCUSDC", "side": "BUY", "qty": 0.5, "requested_price": 60000.0, "lifecycle": "pending"},
        {"intent_id": "sell-1", "symbol": "ETHUSDC", "side": "SELL", "qty": 2.0, "executed_qty": 0.5, "requested_price": 3000.0, "lifecycle": "pending"},
    ], lines=True)

    kraken = tmp_path / "statedb/bots/kraken/.state_BTCUSDC.json"
    _write_intent_file(kraken, {
        "qty": 1.5, "cost": 90000.0, "entry_price": 60000.0, "entry_ts": 1700000000.0,
    })

    result = build_active_intent_index(str(tmp_path))

    summary = result["summary"]
    notional = summary["pending_notional"]
    assert notional["total_buy"] == 30000.0
    assert notional["total_sell"] == 4500.0
    assert notional["by_symbol"]["BTCUSDC"]["buy"] == 30000.0
    assert notional["by_symbol"]["ETHUSDC"]["sell"] == 4500.0

    exposures = summary["net_exposures"]
    assert exposures["total_cost"] == 90000.0
    assert len(exposures["positions"]) == 1
    assert exposures["positions"][0]["symbol"] == "BTCUSDC"
    assert exposures["positions"][0]["qty"] == 1.5

    formatted = format_summary(result)
    assert "Pending BUY notional:  $30000.00" in formatted
    assert "Pending SELL notional: $4500.00" in formatted
    assert "Total cost basis:      $90000.00" in formatted
    assert "BTCUSDC: 1.5 ($90000.00) [kraken]" in formatted


def test_filters_backup_files_and_recognizes_id_fallback(tmp_path):
    bak = tmp_path / "statedb/bots/hyperliquid/.state_HYPE.pre_fee_reconcile.json"
    _write_intent_file(bak, {"qty": 999.0, "cost": 999.0})

    t212 = tmp_path / "statedb/bots/t212/.state_TEST_US_EQ.json"
    _write_intent_file(t212, {
        "qty": 10.0,
        "cost_usd": 500.0,
        "entry_price": 50.0,
        "orders": [
            {"id": "t212-order-99", "side": "SELL", "qty": 10.0, "limit": 60.0}
        ]
    })

    result = build_active_intent_index(str(tmp_path))
    assert not any(exp["symbol"] == "HYPE.pre_fee_reconcile" for exp in result["exposures"])
    assert any(it["intent_id"] == "t212-order-99" and it["requested_price"] == 60.0 for it in result["intents"])
    assert any(exp["symbol"] == "TEST_US_EQ" and exp["qty"] == 10.0 for exp in result["exposures"])


def test_normalizes_kraken_vol_t212_limit_price_and_nested_outbox_client_order_id(tmp_path):
    kraken = tmp_path / "statedb/bots/kraken/.state_BTCUSDC.json"
    t212_one_shot = tmp_path / "statedb/bots/t212/.t212_order.NVDA_US_EQ.json"
    outbox = tmp_path / "cachedb/order_retry_queue.jsonl"
    _write_intent_file(kraken, {
        "orders": [{
            "txid": "O-KRK-1",
            "intent_id": "krk-intent-1",
            "side": "buy",
            "vol": 0.25,
            "exec_vol": 0.10,
            "price": 60000.0,
        }],
    })
    _write_intent_file(t212_one_shot, {
        "intent_id": "t212-one-shot-NVDA_US_EQ-1",
        "ticker": "NVDA_US_EQ",
        "side": "BUY",
        "qty": 2.5,
        "limit_price": 120.0,
        "applied_fill_qty": 0.5,
        "lifecycle": "accepted",
        "order_id": "777",
    })
    _write_intent_file(outbox, [{
        "symbol": "SOLUSDC",
        "side": "BUY",
        "qty": 3.0,
        "ref_price": 150.0,
        "place_kwargs": {"client_order_id": "CID-NESTED-1"},
    }], lines=True)

    result = build_active_intent_index(str(tmp_path))
    by_id = {row["intent_id"]: row for row in result["intents"]}
    assert by_id["krk-intent-1"]["requested_qty"] == 0.25
    assert by_id["krk-intent-1"]["executed_qty"] == 0.10
    assert by_id["t212-one-shot-NVDA_US_EQ-1"]["requested_price"] == 120.0
    assert by_id["t212-one-shot-NVDA_US_EQ-1"]["executed_qty"] == 0.5
    assert by_id["CID-NESTED-1"]["client_order_id"] == "CID-NESTED-1"
    assert by_id["CID-NESTED-1"]["requested_price"] == 150.0


def test_excludes_inactive_tickets_in_rtrade_pairs(tmp_path):
    rtrade = tmp_path / "cachedb/rtrade_pairs_state.json"
    _write_intent_file(rtrade, {
        "pairs": {
            "round-1": {
                "symbol": "ETHUSDC",
                "terminal": False,
                "tickets": [
                    {"order_id": "101", "side": "BUY", "price": 3000.0, "qty": 0.1, "active": False},
                    {"order_id": "102", "side": "SELL", "price": 3100.0, "qty": 0.1, "active": True},
                ],
            }
        }
    })
    result = build_active_intent_index(str(tmp_path))
    ids = {row["intent_id"] for row in result["intents"]}
    assert ids == {"102"}


def test_normalizes_px_sz_filled_sz_side_and_venue_aliases(tmp_path):
    hl_state = tmp_path / "statedb/bots/hyperliquid/.state_HYPE.json"
    _write_intent_file(hl_state, {
        "venue": "HL",
        "orders": [{
            "id": 9001.0,
            "side": "OPEN LONG",
            "sz": 10.0,
            "filled_sz": 2.0,
            "px": 25.0,
        }],
    })
    result = build_active_intent_index(str(tmp_path))
    assert len(result["intents"]) == 1
    it = result["intents"][0]
    assert it["intent_id"] == "9001"
    assert it["venue"] == "hyperliquid"
    assert it["side"] == "BUY"
    assert it["requested_qty"] == 10.0
    assert it["executed_qty"] == 2.0
    assert it["requested_price"] == 25.0
    assert result["summary"]["pending_notional"]["total_buy"] == 200.0


def test_iter67_terminal_shadowing_refused_status_negative_exec_qty_and_zero_notional_summary(tmp_path):
    outbox = tmp_path / "cachedb/order_retry_queue.jsonl"
    _write_intent_file(
        outbox,
        [
            {
                "intent_id": "term-shadow-1",
                "symbol": "BTCUSDC",
                "side": "BUY",
                "qty": 1.0,
                "requested_price": 60000.0,
                "submission_outcome": "accepted",
                "last_status": "canceled",
            },
            {
                "intent_id": "refused-1",
                "symbol": "BTCUSDC",
                "side": "BUY",
                "qty": 1.0,
                "requested_price": 60000.0,
                "submission_outcome": "refused",
                "submit_status": "refused_before_submit",
            },
            {
                "intent_id": "active-partial-1",
                "symbol": "ETHUSDC",
                "side": "BUY",
                "qty": 2.0,
                "executed_qty": -1.0,
                "requested_price": 3000.0,
                "submission_outcome": "accepted",
                "last_status": "partial",
            },
            {
                "intent_id": "active-noprice-1",
                "symbol": "SOLUSDC",
                "side": "SELL",
                "qty": 5.0,
                "lifecycle": "pending",
            },
        ],
        lines=True,
    )
    result = build_active_intent_index(str(tmp_path))
    by_id = {row["intent_id"]: row for row in result["intents"]}
    assert set(by_id.keys()) == {"active-partial-1", "active-noprice-1"}
    assert by_id["active-partial-1"]["status"] == "partial"
    assert result["summary"]["pending_notional"]["by_symbol"]["ETHUSDC"]["buy"] == 6000.0
    formatted = format_summary(result)
    assert "SOLUSDC: $0.00" in formatted


# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def _make_mock_binance_provider():
    provider = MagicMock()
    provider.name = "binance"
    provider.get_current_price.return_value = 100.0
    provider.round_amount = lambda s, a: round(float(a), 4)
    provider.min_order_qty.return_value = 0.001
    provider.min_order_notional.return_value = 5.0
    provider.order_filter_refusal.return_value = None
    provider.free_balance.return_value = 10000.0
    provider.policy_cap_quantity.return_value = 10.0
    provider.fee_cap_quantity.return_value = 100.0
    provider.guards_internally.return_value = False
    provider.requires_cache_permit.return_value = False
    provider.defers_smart_cancellation.return_value = False
    provider.supports_business_minimum.return_value = False
    provider.execution_enabled.return_value = True
    provider.get_orders.return_value = []
    provider.get_trades.return_value = []
    provider.adjust_order_price.side_effect = lambda s, sd, p, **k: p
    provider.quantity_decision.side_effect = lambda *a, **k: decide_quantity(provider, *a, **k)
    return provider


def test_category_token_revocation_on_sell_g_prof_and_buy_iter5_s1(monkeypatch):
    """[ITER5 #1] Category token revocation on SELL (G_PROF) and BUY (G_QLIMIT1)."""
    # 1. Category token revocation on SELL (G_PROF) and BUY (G_QLIMIT1)
    provider = _make_mock_binance_provider()

    captured_bypasses = []
    def fake_profit_guard(prov, sym, side, px, margin, window_ref=None, regime_context=None, qty=None, **kw):
        captured_bypasses.append((side, normalize_bypassed_guards(bypass_guards=kw.get("bypass_guards"))))
        return False

    set_profit_gate(monkeypatch, fake_profit_guard)
    monkeypatch.setattr(order_guard, "daily_limit_guard", lambda *a, **k: (True, None))

    mock_api = MagicMock()
    mock_api.provider_by_name.return_value = provider
    inst = Instrument("test_inst", "BTCUSDC", "binance", api=mock_api)

    # SELL with bypass_guards={"financial"} must revoke G_PROF while keeping G_QLIMIT1 & G_QLIMIT2
    inst.place("SELL", 100.0, 1.0, bypass_guards={"financial"}, wait_for_trend=False, caller_owns_retry=True)
    assert len(captured_bypasses) == 1
    sell_side, sell_byp = captured_bypasses[-1]
    assert sell_side == "SELL"
    assert GUARD_REGISTRY["G_PROF"].is_bypassed(sell_byp) is False
    assert GUARD_REGISTRY["G_QLIMIT1"].is_bypassed(sell_byp) is True
    assert GUARD_REGISTRY["G_QLIMIT2"].is_bypassed(sell_byp) is True

    # BUY with bypass_guards={"qlimit"} must revoke G_QLIMIT1 while keeping G_QLIMIT2
    inst.place("BUY", 100.0, 1.0, bypass_guards={"qlimit"}, wait_for_trend=False, caller_owns_retry=True)
    assert len(captured_bypasses) == 2
    buy_side, buy_byp = captured_bypasses[-1]
    assert buy_side == "BUY"
    assert GUARD_REGISTRY["G_QLIMIT1"].is_bypassed(buy_byp) is False
    assert GUARD_REGISTRY["G_QLIMIT2"].is_bypassed(buy_byp) is True

def test_place_judges_a_sell_of_a_hold_bias_symbol_by_the_sellers_floor(monkeypatch):
    """Instrument.place hands the profit gate the sellers' floor for a SELL of a hold-bias symbol: half its daily
    range instead of the venue margin. A BUY, another symbol and a caller's own margin are not touched."""
    provider = _make_mock_binance_provider()
    seen = []

    def fake_profit_guard(prov, sym, side, px, margin, window_ref=None, regime_context=None, qty=None, **kw):
        seen.append((sym, side, margin))
        return False

    set_profit_gate(monkeypatch, fake_profit_guard)
    monkeypatch.setattr(order_guard, "daily_limit_guard", lambda *a, **k: (True, None))
    monkeypatch.setattr(order_guard, "load_long_horizon_record", lambda symbol, path=None: {"adr_7d_pct": 6.2, "high_2d": 110.0})
    mock_api = MagicMock()
    mock_api.provider_by_name.return_value = provider
    hype = Instrument("test_hype", "HYPEUSDC", "binance", api=mock_api)
    btc = Instrument("test_btc", "BTCUSDC", "binance", api=mock_api)
    venue_margin = order_guard.get_margin_cfg("binance")
    opts = dict(wait_for_trend=False, caller_owns_retry=True)

    hype.place("SELL", 105.0, 1.0, **opts)
    assert seen[-1] == ("HYPEUSDC", "SELL", pytest.approx(0.5 * 6.2))
    hype.place("BUY", 105.0, 1.0, **opts)
    assert seen[-1] == ("HYPEUSDC", "BUY", pytest.approx(venue_margin))
    # More than one daily range under the two-day high (110 x (1 - 6.2%) = 103.18): the floor is lifted
    hype.place("SELL", 103.0, 1.0, **opts)
    assert seen[-1] == ("HYPEUSDC", "SELL", pytest.approx(venue_margin))
    # A margin the caller sets itself (the retry worker's salvage stage) is kept
    hype.place("SELL", 105.0, 1.0, profit_margin=0.15, **opts)
    assert seen[-1] == ("HYPEUSDC", "SELL", pytest.approx(0.15))
    btc.place("SELL", 105.0, 1.0, **opts)
    assert seen[-1] == ("BTCUSDC", "SELL", pytest.approx(venue_margin))
    assert len(seen) == 5
    # The read-only probes answer by the same floor
    assert hype._profit_margin_pct("SELL", 105.0) == pytest.approx(3.1)
    assert hype._profit_margin_pct("BUY", 105.0) == pytest.approx(venue_margin)


def test_gt_m_medium_trend_action_scale_idempotency_when_applied_scale_is_already_iter10_s1(monkeypatch):
    """[ITER10 #1] GT_M medium_trend_action='scale' idempotency when applied_scale=0.5 is already present on retry."""
    # 1. GT_M medium_trend_action='scale' idempotency when applied_scale=0.5 is already present on retry
    submitted_qtys = []
    provider = _make_mock_binance_provider()

    def _fake_place_order(_sym, side, price, qty, **_kw):
        submitted_qtys.append(float(qty))
        return {"orderId": "gtm-1", "symbol": _sym, "side": side, "price": price, "origQty": qty}

    provider.place_order.side_effect = _fake_place_order
    provider.submit_order.side_effect = _fake_place_order

    bear_ctx = SimpleNamespace(
        symbol="BTCUSDC",
        regime="bear",
        resolved_trend="bear",
        adverse_regime_for_buy=True,
        adverse_regime_for_sell=False,
        allowed_buy=True,
        allowed_sell=True,
        suggested_scale=1.0,
        computed_at=time.time(),
        decisions={},
    )
    set_profit_gate(monkeypatch, True)
    monkeypatch.setattr(order_guard, "daily_limit_guard", lambda *a, **k: (True, None))

    mock_api = MagicMock()
    mock_api.provider_by_name.return_value = provider
    inst = Instrument(
        "BTCUSDC",
        "BTCUSDC",
        "binance",
        base="BTC",
        quote="USDC",
        params={"check_medium_trend": True, "medium_trend_action": "scale"},
        api=mock_api,
    )
    # First pass with qty=1.0, applied_scale=1.0 -> scaled to 0.5
    res1 = inst.place(
        "BUY", 100.0, 1.0,
        wait_for_trend=False,
        caller_owns_retry=True,
        regime_context=bear_ctx,
        medium_trend_scale=0.5,
    )
    assert res1 is not None
    assert submitted_qtys[-1] == pytest.approx(0.5)

    # Retry pass where qty=0.5 was already scaled and applied_scale=0.5 is carried -> must stay 0.5 (not 0.25!)
    res2 = inst.place(
        "BUY", 100.0, 0.5,
        wait_for_trend=False,
        caller_owns_retry=True,
        regime_context=bear_ctx,
        medium_trend_scale=0.5,
        applied_scale=0.5,
    )
    assert res2 is not None
    assert submitted_qtys[-1] == pytest.approx(0.5)

def test_instrument_place_preserves_g_qlimit2_when_revoking_g_qlimit1_from_iter21_s2(monkeypatch):
    """[ITER21 #2] Instrument.place preserves G_QLIMIT2 when revoking G_QLIMIT1 from 'qlimit' on BUY,."""
    # 2. Instrument.place preserves G_QLIMIT2 when revoking G_QLIMIT1 from 'qlimit' on BUY,
    #    skips profit_guard_window_ref when G_PROF is bypassed, and ignores suggested_scale on bypass_guards={'all'}
    window_ref_calls = []
    pg_bypasses = []

    monkeypatch.setattr(order_guard, "daily_limit_guard", lambda *a, **k: (True, None))
    set_profit_gate(monkeypatch, lambda *a, **k: (pg_bypasses.append(set(k.get("bypass_guards") or set())) or True))

    fake_prov = DummySpotExecutionProvider(order_id="ord-21")
    fake_prov.profit_guard_window_ref = lambda *a, **k: (
        window_ref_calls.append(1) or (_ for _ in ()).throw(RuntimeError("should not be called when G_PROF is bypassed"))
    )
    fake_api = MagicMock()
    fake_api.provider_by_name.return_value = fake_prov
    fake_api.market_regime_context.return_value = None
    inst = Instrument(
        name="TAO",
        provider="kraken",
        symbol="TAOUSD",
        base="TAO",
        quote="USD",
        enabled=True,
        api=fake_api,
    )
    # Pass bypass_guards={"financial"} on BUY -> G_QLIMIT1 is revoked, but G_PROF & G_QLIMIT2 stay bypassed!
    res_buy = inst.place(
        "BUY", 100.0, 2.0,
        smart=False, wait_for_trend=False, caller_owns_retry=True,
        bypass_guards={"financial"},
    )
    assert res_buy is not None
    assert window_ref_calls == []  # G_PROF was bypassed, so profit_guard_window_ref was NOT called
    assert len(pg_bypasses) == 1
    assert "g_prof" in pg_bypasses[0]
    assert "g_qlimit2" in pg_bypasses[0]
    assert "g_qlimit1" not in pg_bypasses[0]

    # Pass bypass_guards={"all"} on BUY with a regime_context that has suggested_scale=0.25 -> must NOT downscale qty!
    ctx_scaled = _build_test_context()
    object.__setattr__(ctx_scaled, "suggested_scale", 0.25)
    res_all = inst.place(
        "BUY", 100.0, 2.0,
        smart=False, wait_for_trend=False, caller_owns_retry=True,
        bypass_guards={"all"},
        regime_context=ctx_scaled,
    )
    assert res_all is not None
    assert res_all["qty"] == pytest.approx(2.0)

def test_instrument__apply_late_intelligence_scale_nan_bool_safety_instrument_place_rejects_iter35_s3():
    """[ITER35 #3] Instrument._apply_late_intelligence_scale NaN/bool safety & Instrument.place rejects boolean/NaN/negative limit prices on both BUY and SELL with 'invalid_price'."""
    # 3. Instrument._apply_late_intelligence_scale NaN/bool safety
    dummy_prov = DummySpotExecutionProvider(free_bal=1000.0)
    inst = Instrument(
        name="BTCUSDC",
        provider="kraken",
        symbol="BTCUSDC",
        base="BTC",
        quote="USDC",
        enabled=True,
        api=SimpleNamespace(provider_by_name=lambda _n: dummy_prov),
    )
    q_bool, sc_bool, ref_bool = inst._apply_late_intelligence_scale(
        1.0, 100.0, False, True, SimpleNamespace(suggested_scale=True), 1.0, side_u="BUY"
    )
    assert q_bool == 1.0 and sc_bool == 1.0 and ref_bool is None

    q_nan, sc_nan, ref_nan = inst._apply_late_intelligence_scale(
        1.0, 100.0, False, True, SimpleNamespace(suggested_scale=float("nan")), 1.0, side_u="BUY"
    )
    assert q_nan == 1.0 and sc_nan == 1.0 and ref_nan is None

    for bad_app in (0.0, -0.5, float("nan"), "invalid"):
        q_bad_app, sc_bad_app, ref_bad_app = inst._apply_late_intelligence_scale(
            1.0, 100.0, False, True, SimpleNamespace(suggested_scale=0.5), bad_app, side_u="BUY"
        )
        assert q_bad_app == 1.0 and ref_bad_app is None


    # 4. Instrument.place rejects boolean/NaN/negative limit prices on both BUY and SELL with 'invalid_price'
    for side in ("BUY", "SELL"):
        for bad_px in (True, False, float("nan"), -5.0, 0.0):
            out = {}
            res = inst.place(
                side, bad_px, 1.0, smart=False, wait_for_trend=False,
                bypass_guards={"all"}, _outcome_context=out, caller_owns_retry=True,
            )
            assert res is None
            assert out.get("reason") == "invalid_price"

def test_instrument_place_side_normalization_invalid_side_handling_and_iter98_s2():
    """[ITER98 #2] Instrument.place side normalization & invalid side handling, and Instrument.param safety."""
    # 2. Instrument.place side normalization & invalid side handling, and Instrument.param safety
    gip = _GuardsInternallyProvider(name="guard_internal", supports=True)
    api = MarketApi([gip])
    inst = Instrument(
        name="BTC",
        symbol="BTCUSDC",
        provider="guard_internal",
        base="BTC",
        quote="USDC",
        params={"MT.GAIN": "9.5", "mt.nan_val": "nan", "mt.bool_val": True},
        api=api,
    )
    out_ctx = {}
    assert inst.place(True, 100.0, 1.0, _outcome_context=out_ctx) is None
    assert out_ctx["reason"] == "invalid_side"
    assert out_ctx["state"] == "refused"

    out_ctx2 = {}
    assert inst.place("INVALID", 100.0, 1.0, _outcome_context=out_ctx2) is None
    assert out_ctx2["reason"] == "invalid_side"

    res = inst.place(" b ", 100.0, 1.0)
    assert res == {"orderId": 1}
    assert gip.placed[-1][1] == "BUY"

    assert inst.param("mt", "gain", default=1.0, cast=float) == pytest.approx(9.5)
    assert inst.param("mt", "nan_val", default=2.5, cast=float) == pytest.approx(2.5)
    assert inst.param("mt", "bool_val", default=3.5, cast=float) == pytest.approx(3.5)
    assert inst.param(True, "gain", default=4.5, cast=float) == pytest.approx(4.5)

def test_instrument_param_with_cast_bool_and_instrument_enabled_iter156_s1():
    """[ITER156 #1] Instrument.param with cast=bool and Instrument.enabled boolean parsing."""
    # 1. Instrument.param with cast=bool and Instrument.enabled boolean parsing
    dummy_prov = SimpleNamespace(name="dummy", validate_symbol=lambda s: None)
    dummy_api = SimpleNamespace(provider_by_name=lambda p: dummy_prov)
    inst = Instrument(
        "BTCUSDC",
        "BTCUSDC",
        "dummy",
        enabled="false",  # type: ignore[arg-type]
        params={"mt.smart_sl": "false", "mt.enabled": "1", "mt.bad": "nan"},
        api=dummy_api,
    )
    assert inst.enabled is False
    assert inst.param("mt", "smart_sl", True, cast=bool) is False
    assert inst.param("mt", "enabled", False, cast=bool) is True
    assert inst.param("mt", "bad", True, cast=bool) is False
    assert _parse_bool_flag("false", True) is False
    assert _parse_bool_flag(float("nan"), True) is True


def test_native_replace_contract_defaults_and_config_gate(monkeypatch):
    """[NATIVE_REPLACE step 1] Capability flag defaults to False, base replace_order never touches venue, and gate requires capability + config."""
    from providers.binance_provider import BinanceProvider
    from providers.hyperliquid_provider import HyperliquidProvider
    from providers.kraken_provider import KrakenProvider
    from providers.t212_provider import T212Provider

    # 1. Default capability is False on the dataclass and T212; Kraken, Binance, and Hyperliquid declare native replace.
    for prov_cls in (BinanceProvider, KrakenProvider, HyperliquidProvider):
        assert prov_cls._RECONCILIATION_CAPABILITIES.replace_by_order_id is True
    assert T212Provider._RECONCILIATION_CAPABILITIES.replace_by_order_id is False
    assert OrderReconciliationCapabilities().replace_by_order_id is False
    with pytest.raises(TypeError, match="replace_by_order_id"):
        OrderReconciliationCapabilities(replace_by_order_id="yes")

    # 2. Base contract refuses before touching the old order.
    with pytest.raises(SubmissionRefused) as exc_info:
        MarketDataProvider.replace_order(SimpleNamespace(), "BTCUSDC", "1", "SELL", 100.0, 1.0)
    assert exc_info.value.reason == "replace_not_attempted"

    # 3. Gate requires both the declared capability and the venue in NATIVE_ORDER_REPLACE_VENUES.
    capable = SimpleNamespace(
        name="Kraken",
        reconciliation_capabilities=lambda: OrderReconciliationCapabilities(replace_by_order_id=True),
    )
    incapable = SimpleNamespace(name="Kraken", reconciliation_capabilities=lambda: OrderReconciliationCapabilities())
    assert outcomes_log.NATIVE_ORDER_REPLACE_VENUES == frozenset({"kraken", "binance", "hyperliquid"})
    assert outcomes_log.native_replace_enabled(capable) is True
    monkeypatch.setattr(outcomes_log, "NATIVE_ORDER_REPLACE_VENUES", frozenset())
    assert outcomes_log.native_replace_enabled(capable) is False
    monkeypatch.setattr(outcomes_log, "NATIVE_ORDER_REPLACE_VENUES", frozenset({"kraken"}))
    assert outcomes_log.native_replace_enabled(capable) is True
    assert outcomes_log.native_replace_enabled(incapable) is False
    assert outcomes_log.native_replace_enabled(SimpleNamespace(name="Kraken")) is False
    assert outcomes_log.native_replace_enabled(None) is False


def test_instrument_place_native_replace_dispatch_and_locked_balance(monkeypatch, tmp_path):
    """[NATIVE_REPLACE step 2] Instrument.place dispatches to replace_order when enabled, adds locked balance, strips replace kwargs, and propagates replace_not_attempted."""
    monkeypatch.setattr(outcomes_log, "ORDER_OUTCOMES_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(_inst_mod._EXECUTION_AUDIT, "directory", str(tmp_path))

    replaced_calls = []

    class _ReplaceFakeProvider(_FakeProvider):
        def replace_order(self, symbol, order_id, side, price, qty, **kwargs):
            replaced_calls.append((symbol, order_id, side, price, qty, kwargs))
            return {"orderId": order_id, "amended_in_place": True}

    prov = _ReplaceFakeProvider(
        name="Kraken",
        free_bal=0.0,  # Entire balance is locked in the resting order being replaced.
        reconcile_caps=OrderReconciliationCapabilities(
            status_by_order_id=True,
            cancel_by_order_id=True,
            list_open_orders=True,
            replace_by_order_id=True,
        ),
    )
    api = SimpleNamespace(provider_by_name=lambda p: prov)
    inst = Instrument(SYMBOL, SYMBOL, "Kraken", base="ZZZFAKE", quote="USD", api=api)

    # 1. With venue enabled in NATIVE_ORDER_REPLACE_VENUES: dispatches to replace_order and adds locked balance.
    monkeypatch.setattr(outcomes_log, "NATIVE_ORDER_REPLACE_VENUES", frozenset({"kraken"}))
    out_ok = {}
    res = inst.place(
        "SELL",
        105.0,
        2.5,
        smart=False,
        bypass_guards={"all"},
        caller_owns_retry=True,
        replaces_order_id="OLD-TXID-1",
        replaces_locked_balance=2.5,
        _outcome_context=out_ok,
    )
    assert res == {"orderId": "OLD-TXID-1", "amended_in_place": True}
    assert out_ok["accepted"] is True
    assert len(replaced_calls) == 1
    assert len(prov.placed) == 0
    sym, oid, side, px, qty, kw = replaced_calls[0]
    assert (sym, oid, side, px, qty) == (SYMBOL, "OLD-TXID-1", "SELL", 105.0, 2.5)
    assert kw["known_balance"] == pytest.approx(2.5)
    assert "replaces_order_id" not in kw
    assert "replaces_locked_balance" not in kw

    # 2. With venue absent from NATIVE_ORDER_REPLACE_VENUES: dispatches to place_order and strips replace kwargs.
    monkeypatch.setattr(outcomes_log, "NATIVE_ORDER_REPLACE_VENUES", frozenset())
    prov._free_bal = 10.0
    res_place = inst.place(
        "SELL",
        105.0,
        2.5,
        smart=False,
        bypass_guards={"all"},
        caller_owns_retry=True,
        replaces_order_id="OLD-TXID-2",
        replaces_locked_balance=2.5,
    )
    assert res_place == {"orderId": 1}
    assert len(replaced_calls) == 1
    assert len(prov.placed) == 1
    assert "replaces_order_id" not in prov.placed[0][4]
    assert "replaces_locked_balance" not in prov.placed[0][4]

    # 3. Base replace_order refusal propagates reason="replace_not_attempted" and state="refused".
    base_prov = _FakeProvider(
        name="Kraken",
        free_bal=10.0,
        reconcile_caps=OrderReconciliationCapabilities(replace_by_order_id=True),
    )
    inst_base = Instrument(
        SYMBOL,
        SYMBOL,
        "Kraken",
        base="ZZZFAKE",
        quote="USD",
        api=SimpleNamespace(provider_by_name=lambda p: base_prov),
    )
    monkeypatch.setattr(outcomes_log, "NATIVE_ORDER_REPLACE_VENUES", frozenset({"kraken"}))
    out_refused = {}
    assert (
        inst_base.place(
            "SELL",
            105.0,
            2.5,
            smart=False,
            bypass_guards={"all"},
            caller_owns_retry=True,
            replaces_order_id="OLD-TXID-3",
            replaces_locked_balance=2.5,
            _outcome_context=out_refused,
        )
        is None
    )
    assert out_refused["accepted"] is False
    assert out_refused["state"] == "refused"
    assert out_refused["reason"] == "replace_not_attempted"


def test_active_intents_excludes_shadow_paper_state_files_and_orders(tmp_path):
    # Paper/replay state filenames and PAPER-* payload states (e.g. hyperliquid/.state_HYPE_long.json) must never
    # inflate live open positions or pending notional in active_intents.py.
    _write_intent_file(
        tmp_path / "statedb/bots/hyperliquid/.state_HYPE_long.json",
        {
            "cycle": 1,
            "qty": 0.85,
            "cost": 50.19,
            "orders": [{"oid": "PAPER-2", "side": "sell", "sz": 0.85, "px": 59.35, "kind": "TP"}],
        },
    )
    _write_intent_file(
        tmp_path / "statedb/bots/kraken/.state_REPLAY.json",
        {
            "cycle": 1,
            "qty": 4.0,
            "cost": 240.0,
            "orders": [{"id": "O-REPLAY-LIVE-LIKE", "side": "SELL", "vol": 4.0, "price": 62.0}],
        },
    )
    _write_intent_file(
        tmp_path / "statedb/bots/t212/.state_SPCX_US_EQ.json",
        {
            "cycle": 3,
            "qty": 4.44,
            "cost_usd": 635.94,
            "orders": [
                {"id": "PAPER-99", "side": "SELL", "qty": 1.0, "limit": 150.0},
                {"id": "60716106248", "side": "SELL", "qty": 2.0, "limit": 145.0},
            ],
        },
    )

    result = build_active_intent_index(str(tmp_path))
    exp_syms = [e["symbol"] for e in result["exposures"]]
    assert exp_syms == ["SPCX_US_EQ"]
    assert result["summary"]["net_exposures"]["total_cost"] == 635.94
    intent_ids = [it["intent_id"] for it in result["intents"]]
    assert intent_ids == ["60716106248"]


def test_active_intents_prunes_freshly_filled_ai_order_despite_stale_venue_balances(tmp_path):
    # Even when created < 300s ago and cache_order_open_<venue>.json still lists an order as NEW,
    # an explicit FILLED record in cache_order_filled_<venue>.json or order_retry_queue.jsonl prunes it immediately.
    now_s = time.time()
    _write_intent_file(
        tmp_path / "cachedb/orders/cache_order_open_binance.json",
        {
            "items": {
                "ARBUSDC": [
                    {"orderId": "567351718", "symbol": "ARBUSDC", "side": "SELL", "price": 0.1138, "origQty": 5096.6, "executedQty": 0.0, "status": "NEW"},
                    {"orderId": "567395125", "symbol": "ARBUSDC", "side": "SELL", "price": 0.1153, "origQty": 2601.9, "executedQty": 0.0, "status": "NEW"},
                ]
            },
            "fetchtime": {"ARBUSDC": int(now_s * 1000)},
            "verified_ts": now_s,
        },
    )
    _write_intent_file(
        tmp_path / "cachedb/orders/cache_order_filled_binance.json",
        {
            "items": {
                "ARBUSDC": [
                    {"orderId": 567351718, "price": 0.1138, "quantity": 5096.6, "side": "SELL", "status": "FILLED"},
                    {"orderId": 567395125, "price": 0.1153, "quantity": 2601.9, "side": "SELL", "status": "NEW"},
                ]
            }
        },
    )
    _write_intent_file(
        tmp_path / "cachedb/state/autonomous_trade_intents_state.json",
        [
            {
                "intent_id": "intent_filled_arb",
                "venue": "binance",
                "symbol": "ARBUSDC",
                "side": "SELL",
                "order_type": "LIMIT",
                "requested_qty": 5096.6,
                "requested_price": 0.1138,
                "timestamp": now_s - 60.0,
                "status": "EXECUTED",
                "execution_payload": {"orderId": "567351718", "status": "NEW"},
            },
            {
                "intent_id": "intent_resting_arb",
                "venue": "binance",
                "symbol": "ARBUSDC",
                "side": "SELL",
                "order_type": "LIMIT",
                "requested_qty": 2601.9,
                "requested_price": 0.1153,
                "timestamp": now_s - 30.0,
                "status": "EXECUTED",
                "execution_payload": {"orderId": "567395125", "status": "NEW"},
            },
        ],
    )
    result = build_active_intent_index(str(tmp_path))
    assert [it["intent_id"] for it in result["intents"]] == ["intent_resting_arb"]


def test_pass35_ledger_dedup_lru_threadsafe_and_pricewindow_vol_memo_lock():
    """Pass #35 pure invariants + dependent cross-checks:
    1. Instrument._ledger_guard_block_dedup uses lock-protected LRU eviction (capacity 512) instead of
       clearing all 512 active dedup keys in a single cliff, and prevents duplicate GUARD_BLOCKED events.
    2. pricewindow.calculate_volatility_1h memo cache is thread-safe under concurrent multi-thread eviction.
    """
    import threading
    import pricewindow as pw
    from providers.order_ledger import OrderEventType

    orig_map = getattr(Instrument, "_ledger_guard_block_dedup", None)
    try:
        # 1. Pre-fill dedup map to capacity 512 with recent monotonic timestamps
        now_m = time.monotonic()
        pre = {("binance", "BTCUSDC", f"old_{i}", "profit_guard"): now_m - 10.0 for i in range(512)}
        Instrument._ledger_guard_block_dedup = pre

        recorded = []
        fake_writer = SimpleNamespace(record_event=lambda et, **kw: recorded.append((et, kw)))
        p = _FakeProvider(name="binance", price=100.0)
        inst = Instrument(
            name="BTC", symbol="BTCUSDC", provider="binance", base="BTC", quote="USDC",
            api=MarketApi([p]),
        )

        with patch("instrument.get_default_ledger_writer", return_value=fake_writer), \
             patch("order_guard.check_math_profit_reference", return_value=False), \
             patched_profit_gate(False):
            # First blocked call inserts key #513 -> evicts only oldest ('old_0'), preserves 'old_511'
            assert inst.place(
                "BUY", 100.0, 1.0,
                smart=False, wait_for_trend=False, caller_owns_retry=True, intent_id="intent-p35-lru",
            ) is None
            # Immediate duplicate call with same key must be deduped (still 1 ledger event)
            assert inst.place(
                "BUY", 100.0, 1.0,
                smart=False, wait_for_trend=False, caller_owns_retry=True, intent_id="intent-p35-lru",
            ) is None

        dedup_after = Instrument._ledger_guard_block_dedup
        assert len(dedup_after) == 512
        assert ("binance", "BTCUSDC", "old_0", "profit_guard") not in dedup_after
        assert ("binance", "BTCUSDC", "old_511", "profit_guard") in dedup_after
        guard_events = [ev for ev in recorded if ev[0] == OrderEventType.GUARD_BLOCKED]
        assert len(guard_events) == 1
        assert guard_events[0][1]["iid"] == "intent-p35-lru"
    finally:
        Instrument._ledger_guard_block_dedup = orig_map

    # 2. Pure invariant + concurrent cross-check on pricewindow._vol_memo_cache under lock
    series_list = [
        [100.0 + ((i + j) % 7) * 0.35 + j * 0.01 for j in range(30)]
        for i in range(200)
    ]
    expected = [pw.calculate_volatility_1h(s, 60.0) for s in series_list]
    with pw._vol_memo_lock:
        pw._vol_memo_cache.clear()

    errors = []
    results = [None] * len(series_list)

    def _worker(start_idx):
        try:
            for idx in range(start_idx, len(series_list), 8):
                results[idx] = pw.calculate_volatility_1h(series_list[idx], 60.0)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert results == expected
    assert len(pw._vol_memo_cache) <= pw._VOL_MEMO_MAX_ENTRIES


def test_active_intents_surfaces_portfolio_cache_holdings_and_skips_dust_and_duplicates(tmp_path):
    """Non-bot holdings (Kraken xStocks, Binance spot) surface in Net Exposures with fill-derived cost while dust/duplicates are skipped."""
    from state_stores.portfolio_positions_state import PortfolioPositionsStateStore

    cdb = tmp_path / "cachedb"
    pos_path = PortfolioPositionsStateStore.resolve_path(str(cdb))
    PortfolioPositionsStateStore.upsert_locked(
        pos_path,
        {
            "pos:kraken:SPCXxUSD": {
                "venue": "kraken",
                "symbol": "SPCXxUSD",
                "base": "SPCXx",
                "quote": "USD",
                "price": 132.35,
                "free_base": 12.135889,
                "value_usd": 1606.18,
                "exchange_min_notional_usd": 1.0,
                "min_qty": 0.001,
                "effective_max_sell_usd": 1606.18,
                "ts": 1_795_819_000.0,
            },
            "pos:binance:TAOUSDC": {
                "venue": "binance",
                "symbol": "TAOUSDC",
                "base": "TAO",
                "quote": "USDC",
                "price": 186.0,
                "free_base": 3.5,
                "value_usd": 651.0,
                "exchange_min_notional_usd": 5.0,
                "min_qty": 0.0001,
                "effective_max_sell_usd": 651.0,
                "ts": 1_795_819_000.0,
            },
            "pos:binance:BTCUSDC": {
                "venue": "binance",
                "symbol": "BTCUSDC",
                "base": "BTC",
                "quote": "USDC",
                "price": 60000.0,
                "free_base": 0.000027,
                "value_usd": 1.62,
                "exchange_min_notional_usd": 5.0,
                "min_qty": 0.00001,
                "effective_max_sell_usd": 0.0,
                "ts": 1_795_819_000.0,
            },
            "pos:t212:RGNT_US_EQ": {
                "venue": "t212",
                "symbol": "RGNT_US_EQ",
                "base": "RGNT_US_EQ",
                "quote": "USD",
                "price": 0.9518,
                "free_base": 3.93,
                "value_usd": 3.74,
                "exchange_min_notional_usd": 1.0,
                "min_qty": 0.01,
                "effective_max_sell_usd": 3.74,
                "ts": 1_795_819_000.0,
            },
            "pos:hyperliquid:HYPEUSDC": {
                "venue": "hyperliquid",
                "symbol": "HYPEUSDC",
                "base": "HYPE",
                "quote": "USDC",
                "price": 63.6,
                "free_base": 18.7348674,
                "value_usd": 1191.54,
                "exchange_min_notional_usd": 10.0,
                "min_qty": 0.01,
                "effective_max_sell_usd": 1191.54,
                "ts": 1_795_819_000.0,
            },
        },
    )
    _write_intent_file(
        cdb / "account/cache_order_filled_kraken.json",
        {
            "items": {
                "SPCXxUSD": [
                    {"id": "K-1", "symbol": "SPCXxUSD", "side": "BUY", "price": 134.844006, "executedQty": 12.135889, "status": "CLOSED", "time": 1_795_530_909_957},
                ]
            }
        },
    )
    _write_intent_file(
        cdb / "account/cache_order_filled_binance.json",
        {
            "items": {
                "TAOUSDC": [
                    {"orderId": "B-1", "symbol": "TAOUSDC", "side": "BUY", "price": 180.0, "executedQty": 3.5, "status": "FILLED", "time": 1_795_814_016_000},
                ]
            }
        },
    )
    _write_intent_file(
        tmp_path / "statedb/bots/hyperliquid/.state_HYPE.json",
        {"qty": 18.7348674, "cost": 1199.31, "entry_price": 64.01},
    )
    _write_intent_file(
        tmp_path / "statedb/bots/t212/.state_RGNT_US_EQ.json",
        {"qty": 0.0, "cost_usd": 0.0},
    )

    result = build_active_intent_index(str(tmp_path))
    by_sym = {e["symbol"]: e for e in result["exposures"]}
    assert set(by_sym) == {"HYPE", "SPCXxUSD", "TAOUSDC"}
    assert by_sym["SPCXxUSD"]["venue"] == "kraken"
    assert by_sym["SPCXxUSD"]["qty"] == pytest.approx(12.135889)
    assert by_sym["SPCXxUSD"]["cost"] == pytest.approx(1636.45, abs=0.02)
    assert by_sym["TAOUSDC"]["venue"] == "binance"
    assert by_sym["TAOUSDC"]["cost"] == pytest.approx(630.0, abs=0.02)
    assert result["summary"]["net_exposures"]["total_cost"] == pytest.approx(1199.31 + 1636.45 + 630.0, abs=0.05)
    formatted = format_summary(result)
    assert "SPCXxUSD: 12.135889 ($1636.45) [kraken]" in formatted
    assert "TAOUSDC: 3.5 ($630.00) [binance]" in formatted



def test_probe_entry_gates_reports_profit_and_trend_refusals_without_placing(monkeypatch):
    """Instrument.probe_entry_gates is a read-only verdict of G_PROF and GT_S for a candidate order."""
    provider = _make_mock_binance_provider()
    mock_api = MagicMock()
    mock_api.provider_by_name.return_value = provider
    inst = Instrument("test_inst", "BTCUSDC", "binance", api=mock_api)

    profit_calls = []
    profit_ok = {"val": False}

    def fake_math_ref(prov, sym, side, px, margin, **kw):
        profit_calls.append((sym, side, px, margin))
        return profit_ok["val"]

    wait = {"val": False}
    monkeypatch.setattr(order_guard, "check_math_profit_reference", fake_math_ref)
    monkeypatch.setattr(_inst_mod.ct, "get_short_trend_manager", lambda: object())
    monkeypatch.setattr(_inst_mod.pw, "should_wait_short_trend", lambda *a, **k: wait["val"])

    # Short trend fine, profit gate refuses
    assert inst.probe_entry_gates("BUY", 100.0) == "profit_guard"
    assert profit_calls[-1][:3] == ("BTCUSDC", "BUY", 100.0)
    margin_pct = order_guard.get_margin_cfg("binance")
    assert profit_calls[-1][3] == pytest.approx(margin_pct)

    # Both gates refuse: the trend verdict comes first because callers treat it as final
    wait["val"] = True
    assert inst.probe_entry_gates("BUY", 100.0) == "trend_deferred"

    # Profit passes, short trend still adverse: a BUY that can execute now is deferred, while a resting bid
    # at least the venue profit margin below spot skips the trend gate
    profit_ok["val"] = True
    assert inst.probe_entry_gates("BUY", 100.0) == "trend_deferred"
    near_spot = 100.0 / (1.0 - (margin_pct - 0.5) / 100.0)
    deep_spot = 100.0 / (1.0 - (margin_pct + 0.5) / 100.0)
    assert inst.probe_entry_gates("BUY", 100.0, spot_price=near_spot) == "trend_deferred"
    assert inst.probe_entry_gates("BUY", 100.0, spot_price=deep_spot) is None

    # The trend gate never judges a SELL; invalid input is refused; nothing is ever sent to the venue
    assert inst.probe_entry_gates("SELL", 100.0, spot_price=100.0) is None
    wait["val"] = False
    assert inst.probe_entry_gates("BUY", 100.0) is None
    assert inst.probe_entry_gates("BUY", 0.0) == "invalid_order"
    provider.place_order.assert_not_called()
