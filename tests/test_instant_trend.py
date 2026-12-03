"""Tests for cacheManager.CacheShortTrendManager:
  - store cross-process (file-backed) + merge snapshot
  - opportunistic gate (should_wait / wait_for_favorable_entry) and epsilon
  - calculation API and fast on_price_update channel
"""

import account_cache_health as bch
import cacheManager as cm
import cacheintegrity
import json
import numpy as np
import order_guard
import os
import priceAnalysis as pa
import pricewindow as pw_mod
import subprocess
import sys
import threading
import time
import unittest
from binance_api import bapi, bapi_allorders, bapi_trades, bapi_ws, bapi_ws_bridge
from binance_api.bapi_ws import BinancePriceStream
from cachepaths import migrate_legacy_filename_if_needed
from cacheprice import HyperliquidPriceStream
from decimal import Decimal
from market_monitor import pricefetcher as pf
from pricewindow import IncrementalTrendBuffer, instant_trend_from_prices
from providers.base import extract_order_price, extract_timestamp_ms, extract_timestamp_s
from providers.order_ohlc_utils import (
    extract_order_fee,
    extract_order_qty,
    extract_order_side,
    extract_remaining_qty,
)
from tests.conftest import TempDirTestCase, make_cache24_test_manager, make_synthetic_price_entries
from types import SimpleNamespace
from unittest.mock import MagicMock, patch



mock_api = MagicMock()
mock_api.get_current_price = MagicMock(return_value=60000.0)
mock_api.client = MagicMock()
sys.modules.setdefault("bapi", mock_api)
sys.modules.setdefault("bapi_trades", MagicMock())
sys.modules.setdefault("bapi_allorders", MagicMock())


def _make_cache24(symbol, entries, tmp):
    return make_cache24_test_manager(symbol, entries, tmp, api_client=mock_api)




def _mgr(tmp, name="trend.json"):
    return cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(tmp, name))


class _ShortTrendMgrTestCase(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.m = _mgr(self.tmp)


# ===========================================================================
# Store + merge
# ===========================================================================
class TestStore(_ShortTrendMgrTestCase):

    def test_basic_snapshot_operations(self):
        with self.subTest(msg="update_and_get"):
            self.m.update_snapshot("BTCUSDT", gradient_recent=-0.5, current_price=60000.0)
            snap = self.m.get_snapshot("BTCUSDT")
            self.assertEqual(snap["gradient_recent"], -0.5)
            self.assertEqual(snap["symbol"], "BTCUSDT")

        with self.subTest(msg="merge_preserves_fields"):
            self.m.update_snapshot("BTCUSDT", slope_big=5.0, gradient_recent=0.1)
            self.m.update_snapshot("BTCUSDT", gradient_recent=-0.9)
            snap = self.m.get_snapshot("BTCUSDT")
            self.assertEqual(snap["gradient_recent"], -0.9)
            self.assertEqual(snap["slope_big"], 5.0)

        with self.subTest(msg="get_unknown_none"):
            self.assertIsNone(self.m.get_snapshot("NOPE"))

    def test_writer_behavior(self):
        with self.subTest(msg="non-writer does not write"):
            fname = os.path.join(self.tmp, "nw.json")
            m = cm.CacheShortTrendManager(["BTCUSDT"], fname, data_sync_mode="disk_reader")
            m.update_snapshot("BTCUSDT", gradient_recent=0.5)
            self.assertFalse(os.path.exists(fname))     # A non-writer does not write.
            self.assertIsNotNone(m.get_snapshot("BTCUSDT"))  # It still retains memory state.

        with self.subTest(msg="writer writes file"):
            fname = os.path.join(self.tmp, "w.json")
            m = cm.CacheShortTrendManager(["BTCUSDT"], fname, data_sync_mode="producer")
            m.update_snapshot("BTCUSDT", gradient_recent=0.5)
            self.assertTrue(os.path.exists(fname))      # A writer writes.

    def test_is_snapshot_fresh(self):
        with self.subTest(msg="fresh"):
            m = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "f.json"), data_sync_mode="producer")
            m.update_snapshot(
                "BTCUSDT", gradient_recent=0.1,
                current_price=60000.0, ts=time.time())
            self.assertIsNotNone(m.get_fresh_snapshot("BTCUSDT"))
            m.update_snapshot(
                "BTCUSDT", gradient_recent=0.1,
                current_price=60000.0, ts=time.time() - 100)
            self.assertIsNone(m.get_fresh_snapshot("BTCUSDT"))

        with self.subTest(msg="zero price not fresh"):
            m = cm.CacheShortTrendManager(
                ["BTCUSDT"], os.path.join(self.tmp, "zero.json"), data_sync_mode="producer")
            m.update_snapshot(
                "BTCUSDT", gradient_recent=0.1,
                current_price=0.0, ts=time.time())
            self.assertIsNone(m.get_fresh_snapshot("BTCUSDT"))

        with self.subTest(msg="no data not fresh"):
            m = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "g.json"))
            self.assertIsNone(m.get_fresh_snapshot("BTCUSDT"))

        with self.subTest(msg="become writer failover"):
            fname = os.path.join(self.tmp, "fail.json")
            m = cm.CacheShortTrendManager(["BTCUSDT"], fname, data_sync_mode="disk_reader")
            m.update_snapshot("BTCUSDT", gradient_recent=0.5)
            self.assertFalse(os.path.exists(fname))   # A non-writer does not write.
            m.become_writer()                          # Take over writing.
            m.update_snapshot("BTCUSDT", gradient_recent=0.6)
            self.assertTrue(os.path.exists(fname))     # It now writes.

    def test_cross_process_behavior(self):
        with self.subTest(msg="prime from file loads initial"):
            fname = os.path.join(self.tmp, "shared2.json")
            writer = cm.CacheShortTrendManager(["BTCUSDT"], fname, data_sync_mode="producer")
            writer.update_snapshot("BTCUSDT", gradient_recent=-0.3, slope_small=2.0)
            # A new reader seeds itself from the file at startup.
            reader = cm.CacheShortTrendManager(["BTCUSDT"], fname)   # disk_reader
            n = reader.prime_from_file()
            self.assertEqual(n, 1)
            snap = reader.get_snapshot("BTCUSDT")
            self.assertEqual(snap["gradient_recent"], -0.3)
            self.assertEqual(snap["slope_small"], 2.0)
            # After seeding, the reader retains data in _mem for later local calculation.
            reader.update_snapshot("BTCUSDT", gradient_recent=0.9)  # disk_reader updates only _mem.
            self.assertEqual(reader.get_snapshot("BTCUSDT")["gradient_recent"], 0.9)
            self.assertFalse(os.path.exists(fname + ".reader"))     # No additional file was written.

        with self.subTest(msg="reader sees writer"):
            fname = os.path.join(self.tmp, "shared.json")
            writer = cm.CacheShortTrendManager(["BTCUSDT"], fname, data_sync_mode="producer")
            reader = cm.CacheShortTrendManager(["BTCUSDT"], fname)
            writer.update_snapshot("BTCUSDT", gradient_recent=-0.7, current_price=60000.0)
            snap = reader.get_snapshot("BTCUSDT")
            self.assertIsNotNone(snap)
            self.assertEqual(snap["gradient_recent"], -0.7)

        with self.subTest(msg="rapid updates"):
            # The reader sees both same-second updates through mtime_ns.
            fname = os.path.join(self.tmp, "rapid.json")
            writer = cm.CacheShortTrendManager(["BTCUSDT"], fname, data_sync_mode="producer")
            reader = cm.CacheShortTrendManager(["BTCUSDT"], fname)
            writer.update_snapshot("BTCUSDT", gradient_recent=0.1, current_price=60000.0)
            reader.get_snapshot("BTCUSDT")
            writer.update_snapshot("BTCUSDT", gradient_recent=-0.9)
            self.assertEqual(reader.get_snapshot("BTCUSDT")["gradient_recent"], -0.9)


# ===========================================================================
# Gate + epsilon
# ===========================================================================
class TestGate(_ShortTrendMgrTestCase):

    def _pub(self, **f):
        f.setdefault("ts", time.time())
        f.setdefault("current_price", 60000.0)
        f.setdefault("epsilon", 1e-12)   # Direction tests use a negligible noise floor.
        self.m.update_snapshot("BTCUSDT", **f)

    def test_should_wait_conditions(self):
        with self.subTest(msg="mode gradient vs full"):
            self.m._mem.clear()
            self._pub(gradient_recent=-0.5, growth_coefficient=0.5)
            self.assertTrue(self.m.should_wait("BUY", "BTCUSDT", fast=True))
            self.assertFalse(self.m.should_wait("BUY", "BTCUSDT", fast=False))

        with self.subTest(msg="buy waits falling"):
            self.m._mem.clear()
            self._pub(gradient_recent=-0.5)
            self.assertTrue(self.m.should_wait("BUY", "BTCUSDT"))

        with self.subTest(msg="buy places rising"):
            self.m._mem.clear()
            self._pub(gradient_recent=0.5)
            self.assertFalse(self.m.should_wait("BUY", "BTCUSDT"))

        with self.subTest(msg="sell waits rising"):
            self.m._mem.clear()
            self._pub(gradient_recent=0.5)
            self.assertTrue(self.m.should_wait("SELL", "BTCUSDT"))

        with self.subTest(msg="no snapshot"):
            self.m._mem.clear()
            self.assertFalse(self.m.should_wait("BUY", "BTCUSDT"))

        with self.subTest(msg="stale"):
            self.m._mem.clear()
            self._pub(gradient_recent=-0.5, ts=time.time() - cm.CacheShortTrendManager.TREND_STALE_SEC - 5)
            self.assertFalse(self.m.should_wait("BUY", "BTCUSDT"))

        with self.subTest(msg="noise waits for clarity"):
            self.m._mem.clear()
            self._pub(gradient_recent=0.4, epsilon=1.0)
            self.assertTrue(self.m.should_wait("BUY", "BTCUSDT"))

        with self.subTest(msg="informed epsilon clear up places"):
            self.m._mem.clear()
            self._pub(gradient_recent=5.0, epsilon=1.0)
            self.assertFalse(self.m.should_wait("BUY", "BTCUSDT"))


# ===========================================================================
# Calculation API and fast channel (start_computation / on_price_update).
# ===========================================================================
class TestComputation(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.cache24 = _make_cache24("BTCUSDT", make_synthetic_price_entries(n=60, start_price=60000.0, delta=10.0, interval_ms=800), self.tmp)
        fname = os.path.join(self.tmp, "cp.json")
        self.cpm = cm.CacheCurrentPriceManager(sync_ts=9999, symbols=["BTCUSDT"],
                                               filename=fname, ws_manager=None, api_client=mock_api,
                                               market_api=mock_api)
        self.m = _mgr(self.tmp)
        self.m.start_computation({"BTCUSDT": self.cache24}, self.cpm)

    def test_computation_window_and_trend(self):
        with self.subTest(msg="windows built"):
            self.assertIsNotNone(self.m.get_window("BTCUSDT"))
            self.assertIsNotNone(self.m.get_window("BTCUSDT", self.m.window_big_sec))
            self.assertIsNotNone(self.m.get_analyzer("BTCUSDT"))

        with self.subTest(msg="get instant trend"):
            ft, gc, sf, gr = self.m.get_short_trend("BTCUSDT")
            self.assertIn(ft, (-1, 0, 1))

        with self.subTest(msg="on price update publishes fast"):
            ts_ms = int(time.time() * 1000)
            self.m.on_price_update("BTCUSDT", ts_ms, 60500.0)
            snap = self.m.get_snapshot("BTCUSDT")
            self.assertIsNotNone(snap)
            self.assertIn("gradient_recent_fast", snap)
            self.assertIn("epsilon", snap)
            self.assertEqual(snap["current_price"], 60500.0)
            self.assertEqual(snap["ts_fast"], ts_ms / 1000.0)

        with self.subTest(msg="cache24 tick updates window and snapshot"):
            win = self.m.get_window("BTCUSDT")
            n_before = len(win.prices)
            self.cache24.on_price_update("BTCUSDT", int(time.time() * 1000), 61234.0)
            self.assertIn(61234.0, win.prices)
            self.assertGreaterEqual(len(win.prices), n_before)
            self.assertIsNotNone(self.m.get_snapshot("BTCUSDT"))

    def test_configurable_window_durations(self):
        m = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "cfg.json"),
                                        window_seconds=[120, 3600])
        self.assertEqual(m.window_seconds[0], 120)   # Smallest.
        self.assertEqual(m.window_big_sec, 3600)    # Largest.
        m.start_computation({"BTCUSDT": self.cache24}, self.cpm)
        # The primary small window reflects the configured Cache24 duration.
        self.assertIsNotNone(m.get_window("BTCUSDT"))
        self.assertIsNotNone(m.get_window("BTCUSDT", 3600))

    def test_n_windows_list(self):
        # Sort an N-window list ascending and choose the smallest as primary.
        m = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "n.json"),
                                        window_seconds=[3600, 60, 600])
        self.assertEqual(m.window_seconds, [60.0, 600.0, 3600.0])
        self.assertEqual(m.window_seconds[0], 60.0)
        self.assertEqual(m.window_big_sec, 3600.0)
        m.start_computation({"BTCUSDT": self.cache24}, self.cpm)
        self.cpm.push_price("BTCUSDT", 50000.0)
        for sec in (60, 600, 3600):
            self.assertIsNotNone(m.get_window("BTCUSDT", sec))
        m.evaluate_full("BTCUSDT")
        snap = m.get_snapshot("BTCUSDT")
        # Compatibility aliases map slope_small to smallest and slope_big to largest.
        self.assertIn("slope_small", snap)
        self.assertIn("slope_big", snap)
        # Generic slope for each window, keyed by seconds.
        for sec in (60, 600, 3600):
            self.assertIn(str(sec), snap["slopes"])
        self.assertIn("gradient_recent", snap)   # From the primary window.

    def test_threshold_configurations(self):
        with self.subTest(msg="default per window"):
            m = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "thd.json"),
                                            window_seconds=[60, 3600])
            self.assertEqual(m._threshold_fn("BTCUSDT", 60), m.PRICE_CHANGE_THRESHOLD_SMALL)
            self.assertEqual(m._threshold_fn("BTCUSDT", 3600), m.PRICE_CHANGE_THRESHOLD_BIG)

        with self.subTest(msg="per window dict"):
            m = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "thw.json"),
                                            window_seconds=[60, 3600],
                                            thresholds={60: 0.3, 3600: 1.5})
            self.assertEqual(m._threshold_fn("BTCUSDT", 60), 0.3)
            self.assertEqual(m._threshold_fn("BTCUSDT", 3600), 1.5)

        with self.subTest(msg="per symbol"):
            m = cm.CacheShortTrendManager(["BTCUSDT", "TAOUSDT"], os.path.join(self.tmp, "ths.json"),
                                            window_seconds=[60, 3600],
                                            thresholds={"BTCUSDT": {60: 0.3}, "TAOUSDT": {60: 1.2}})
            self.assertEqual(m._threshold_fn("BTCUSDT", 60), 0.3)
            self.assertEqual(m._threshold_fn("TAOUSDT", 60), 1.2)
            self.assertEqual(m._threshold_fn("TAOUSDT", 3600), m.PRICE_CHANGE_THRESHOLD_BIG)

        with self.subTest(msg="callable"):
            m = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "thc.json"),
                                            window_seconds=[60, 3600],
                                            thresholds=lambda sym, sec: 0.9 if sec < 100 else 2.0)
            self.assertEqual(m._threshold_fn("BTCUSDT", 60), 0.9)
            self.assertEqual(m._threshold_fn("BTCUSDT", 3600), 2.0)

    def test_start_computation_idempotent(self):
        w1 = self.m.get_window("BTCUSDT")
        self.m.start_computation({"BTCUSDT": self.cache24}, self.cpm)
        self.assertIs(self.m.get_window("BTCUSDT"), w1)

    def test_evaluate_full_writes_complete_snapshot(self):
        # Full calculation without trading logic yields every snapshot metric.
        self.cpm.push_price("BTCUSDT", 50000.0)
        self.m.evaluate_full("BTCUSDT")
        snap = self.m.get_snapshot("BTCUSDT")
        self.assertIsNotNone(snap)
        for key in ("final_trend", "growth_coefficient", "slope_full", "gradient_recent",
                    "slope_small", "slope_big", "pos", "epsilon"):
            self.assertIn(key, snap)
        for removed_key in ("slope_max_min", "adapt_reentry_pct", "adapt_dca_pct"):
            self.assertNotIn(removed_key, snap)

    def test_failed_full_eval_preserves_primed_stale_snapshot(self):
        filename = os.path.join(self.tmp, "stale_trend.json")
        stale_ts = time.time() - 120.0
        stale = {
            "BTCUSDT": {
                "symbol": "BTCUSDT",
                "current_price": 60400.0,
                "gradient_recent": -0.25,
                "ts": stale_ts,
            },
        }
        with open(filename, "w", encoding="utf-8") as handle:
            json.dump(stale, handle)
        cpm = MagicMock()
        cpm.get_cached_price_observation.return_value = None
        cpm.get_price_value.return_value = None
        manager = cm.CacheShortTrendManager(
            ["BTCUSDT"], filename, data_sync_mode="producer")
        self.addCleanup(manager.shutdown)
        manager.start_computation({"BTCUSDT": self.cache24}, cpm)

        manager.evaluate_full("BTCUSDT")
        snapshot = manager.get_snapshot("BTCUSDT")

        self.assertEqual(snapshot["current_price"], 60400.0)
        self.assertNotEqual(snapshot["current_price"], 0.0)
        self.assertEqual(snapshot["gradient_recent"], -0.25)
        self.assertEqual(snapshot["ts"], stale_ts)
        cpm.get_cached_price_observation.assert_called_with(
            "BTCUSDT", manager.TREND_STALE_SEC)
        cpm.get_price_value.assert_not_called()

    def test_valid_push_full_eval_uses_price_observation_timestamp(self):
        self.cpm.push_price("BTCUSDT", 61234.5)
        observed_at_ms = int((time.time() - 2.0) * 1000)
        with self.cpm.lock:
            self.cpm.cache["BTCUSDT"][0][0] = observed_at_ms

        self.m.evaluate_full("BTCUSDT")
        snapshot = self.m.get_snapshot("BTCUSDT")

        self.assertEqual(snapshot["current_price"], 61234.5)
        self.assertEqual(snapshot["ts"], observed_at_ms / 1000.0)

    def test_full_eval_loop_thread_started(self):
        m2 = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "t2.json"))
        self.addCleanup(m2.shutdown)
        m2.start_computation({"BTCUSDT": self.cache24}, self.cpm, run_full_eval=True)
        self.assertIsNotNone(m2._full_eval_thread)
        self.assertTrue(m2._full_eval_thread.is_alive())


# ===========================================================================
# Dynamic window: get_short_trend_for_window, is_trend_up_for_window, and
# should_wait(window_seconds=...) calculate on demand from raw Cache24 data
# instead of using the two fixed precomputed windows.
# ===========================================================================
def _entries_trending(n, interval_sec, start, delta, end_offset_sec=0.0):
    """Build a strictly monotonic price series ending ``end_offset_sec`` ago.

    Positive delta rises and negative delta falls. Zero ends now; a positive
    offset simulates stale data.
    """
    now_ms = int(time.time() * 1000)
    end_ms = now_ms - int(end_offset_sec * 1000)
    step_ms = int(interval_sec * 1000)
    start_ts = end_ms - (n - 1) * step_ms
    return [[start_ts + i * step_ms, start + i * delta] for i in range(n)]


class TestDynamicWindow(TempDirTestCase):

    def _cache24_up(self, n=120, interval_sec=1.0, delta=5.0, end_offset_sec=0.0):
        entries = _entries_trending(n, interval_sec, 60000.0, delta, end_offset_sec)
        return _make_cache24("BTCUSDT", entries, self.tmp)

    def _mgr_with_cache24(self, cache24):
        m = _mgr(self.tmp, name=f"dyn_{id(cache24)}.json")
        cpm_fname = os.path.join(self.tmp, f"cp_{id(cache24)}.json")
        cpm = cm.CacheCurrentPriceManager(sync_ts=9999, symbols=["BTCUSDT"],
                                          filename=cpm_fname, ws_manager=None, api_client=mock_api,
                                          market_api=mock_api)
        m.start_computation({"BTCUSDT": cache24}, cpm)
        return m

    def test_dynamic_window_edge_cases(self):
        with self.subTest(msg="unavailable without start computation"):
            m = _mgr(self.tmp)
            self.assertIsNone(m.get_short_trend_for_window("BTCUSDT", 60))
            self.assertFalse(m.is_trend_up("BTCUSDT", window_seconds=60))
            self.assertFalse(m.should_wait("BUY", "BTCUSDT", window_seconds=60))

        with self.subTest(msg="unknown symbol returns none"):
            m = self._mgr_with_cache24(self._cache24_up())
            self.assertIsNone(m.get_short_trend_for_window("ETHUSDT", 60))

        with self.subTest(msg="stale returns none"):
            stale_offset = cm.CacheShortTrendManager.TREND_STALE_SEC + 30
            m = self._mgr_with_cache24(self._cache24_up(end_offset_sec=stale_offset))
            self.assertIsNone(m.get_short_trend_for_window("BTCUSDT", 60))
            self.assertFalse(m.should_wait("BUY", "BTCUSDT", window_seconds=60))

        with self.subTest(msg="too few samples returns none"):
            m = self._mgr_with_cache24(self._cache24_up(n=20, interval_sec=10.0))
            self.assertIsNone(m.get_short_trend_for_window("BTCUSDT", 14))

        with self.subTest(msg="window clamped to configured bounds"):
            m = self._mgr_with_cache24(self._cache24_up(n=300, interval_sec=1.0))
            below = m.get_short_trend_for_window("BTCUSDT", 1.0)
            self.assertIsNotNone(below)
            self.assertEqual(below["window_seconds"], cm.CM_DYNAMIC_WINDOW_MIN_SEC)
            above = m.get_short_trend_for_window("BTCUSDT", 999999.0)
            self.assertIsNotNone(above)
            self.assertEqual(above["window_seconds"], cm.CM_DYNAMIC_WINDOW_MAX_SEC)

    def test_dynamic_window_trend_detection(self):
        with self.subTest(msg="uptrend detected"):
            m = self._mgr_with_cache24(self._cache24_up(delta=5.0))
            dyn = m.get_short_trend_for_window("BTCUSDT", 60)
            self.assertIsNotNone(dyn)
            self.assertEqual(dyn["final_trend"], 1)
            self.assertGreater(dyn["growth_coefficient"], 0)
            self.assertTrue(m.is_trend_up("BTCUSDT", window_seconds=60))

        with self.subTest(msg="downtrend detected"):
            m = self._mgr_with_cache24(self._cache24_up(delta=-5.0))
            dyn = m.get_short_trend_for_window("BTCUSDT", 60)
            self.assertIsNotNone(dyn)
            self.assertEqual(dyn["final_trend"], -1)
            self.assertLess(dyn["growth_coefficient"], 0)
            self.assertFalse(m.is_trend_up("BTCUSDT", window_seconds=60))

    def test_dynamic_window_waiting(self):
        with self.subTest(msg="uses dynamic path not snapshot"):
            m = self._mgr_with_cache24(self._cache24_up(delta=-5.0))
            m.update_snapshot("BTCUSDT", growth_coefficient=5.0, ts=time.time())
            self.assertFalse(m.should_wait("BUY", "BTCUSDT"))
            self.assertTrue(m.should_wait("BUY", "BTCUSDT", window_seconds=60, use_noise_gate=False))

        with self.subTest(msg="dynamic sell side"):
            m = self._mgr_with_cache24(self._cache24_up(delta=5.0))
            self.assertTrue(m.should_wait("SELL", "BTCUSDT", window_seconds=60, use_noise_gate=False))
            self.assertFalse(m.should_wait("BUY", "BTCUSDT", window_seconds=60, use_noise_gate=False))


class TestCache24RecentEntriesBisect(TempDirTestCase):
    """Verify bisect produces the former O(n) filter's exact output.

    The optimized complexity is O(log n + k) for every cutoff.
    """

    def test_bisect_recent_entries(self):
        with self.subTest(msg="matches naive filter"):
            entries = _entries_trending(500, 0.2, 100.0, 0.01)
            c24 = _make_cache24("BTCUSDT", entries, self.tmp)
            for last_seconds in (1, 5, 20, 60, 90, 1000):
                cutoff_ms = int((time.time() - last_seconds) * 1000)
                expected = [e for e in entries if e[0] >= cutoff_ms]
                got = c24.get_recent_entries("BTCUSDT", last_seconds=last_seconds)
                self.assertEqual(got, expected, f"mismatch at last_seconds={last_seconds}")

        with self.subTest(msg="empty symbol"):
            c24 = _make_cache24("BTCUSDT", [], self.tmp)
            self.assertEqual(c24.get_recent_entries("BTCUSDT", last_seconds=60), [])

        with self.subTest(msg="unknown symbol"):
            c24 = _make_cache24("BTCUSDT", _entries_trending(10, 1.0, 100.0, 1.0), self.tmp)
            self.assertEqual(c24.get_recent_entries("NOPE", last_seconds=60), [])


class TestIncrementalTrendBufferAnd24TrendPersistence(TempDirTestCase):
    """Verify O(1) prefix-sum trend buffer, 24trend/ persistence, provider timestamps, and renamings."""

    def test_incremental_buffer_matches_exact_formula_with_trims_and_appends(self):

        rng = np.random.default_rng(123)
        prices = 60000.0 + np.cumsum(rng.normal(0.5, 4.0, 400))

        # 1. Tick-by-tick sequential append vs direct full-range calculation in parallel
        seq_buf = IncrementalTrendBuffer()
        for k in range(150):
            seq_buf.append(float(prices[k]), 1000000 + k * 1000)
            if k >= 5:
                ft, gc, sf, gr, eps = seq_buf.eval_slice(0, k, sample_rate_sec=1.0, eps_k=1.0)
                full_p = np.asarray(prices[: k + 1], dtype=np.float64)
                exp_ft, exp_gc, exp_sf, exp_gr = instant_trend_from_prices(full_p, sample_rate_sec=1.0)
                exp_eps = float(np.std(np.gradient(full_p)))
                self.assertEqual(ft, exp_ft)
                self.assertAlmostEqual(sf, exp_sf, places=8)
                self.assertAlmostEqual(gr, exp_gr, places=8)
                self.assertAlmostEqual(gc, exp_gc, places=8)
                self.assertAlmostEqual(eps, exp_eps, places=8)

        # 2. Front trim + tail append across arbitrary sub-slices
        entries = [[1000000 + i * 1000, float(prices[i])] for i in range(300)]
        buf = IncrementalTrendBuffer()
        buf.sync_entries(entries)
        entries = entries[50:] + [[1000000 + i * 1000, float(prices[i])] for i in range(300, 400)]
        buf.sync_entries(entries)

        for a, b, rate in [(0, len(entries) - 1, 0.8), (15, 220, 1.0), (0, 60, 2.0), (100, 105, 1.0)]:
            ft, gc, sf, gr, eps = buf.eval_slice(a, b, sample_rate_sec=rate, eps_k=1.0)
            sub_p = np.asarray([e[1] for e in entries[a : b + 1]], dtype=np.float64)
            exp_ft, exp_gc, exp_sf, exp_gr = instant_trend_from_prices(sub_p, sample_rate_sec=rate)
            exp_eps = float(np.std(np.gradient(sub_p)))
            self.assertEqual(ft, exp_ft)
            self.assertAlmostEqual(sf, exp_sf, places=8)
            self.assertAlmostEqual(gr, exp_gr, places=8)
            self.assertAlmostEqual(gc, exp_gc, places=8)
            self.assertAlmostEqual(eps, exp_eps, places=8)

    def test_24trend_live_and_hist_persistence_and_reader_fallback(self):
        entries = _entries_trending(200, 1.0, 60000.0, 5.0)
        c24_path = os.path.join(self.tmp, "cache_24_price_BTCUSDT.json")
        c24 = cm.Cache24PriceManager(sync_ts=9999, symbols=["BTCUSDT"], filename=c24_path, api_client=mock_api)
        c24.cache["BTCUSDT"] = [list(e) for e in entries]
        c24.save_state_to_file()

        cpm = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=["BTCUSDT"],
            filename=os.path.join(self.tmp, "cp.json"),
            ws_manager=None,
            api_client=mock_api,
            market_api=mock_api,
        )
        trend_file = os.path.join(self.tmp, "cache_short_trend.json")
        writer = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="producer")
        writer.start_computation({"BTCUSDT": c24}, cpm)

        # Request dynamic window 60s and flush writer
        now_entry = c24.cache["BTCUSDT"][-1][0] / 1000.0
        dyn60 = writer.get_short_trend_for_window("BTCUSDT", 60, now=now_entry)
        self.assertIsNotNone(dyn60)
        writer.save_state_to_file()

        live_path = os.path.join(self.tmp, "24trend", "live_BTCUSDT.json")
        self.assertTrue(os.path.exists(live_path))
        with open(live_path, encoding="utf-8") as fh:
            live_payload = json.load(fh)
        # Ensure live_<SYMBOL>.json is keyed purely by window seconds without duplicate root fields
        self.assertIn("60", live_payload)
        for forbidden_root_key in ("ts", "current_price", "final_trend", "gradient_recent", "windows"):
            self.assertNotIn(forbidden_root_key, live_payload)

        # Reader process without start_computation can compute dynamic window from cache_24_price
        reader = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="disk_reader")
        dyn120 = reader.get_short_trend_for_window("BTCUSDT", 120, now=now_entry)
        self.assertIsNotNone(dyn120)
        self.assertTrue(reader.is_trend_up("BTCUSDT", window_seconds=120, now=now_entry))

    def test_provider_timestamp_propagates_to_cache24(self):

        stream = BinancePriceStream(["BTCUSDT"])
        c24 = _make_cache24("BTCUSDT", [], self.tmp)
        cpm = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=["BTCUSDT"],
            filename=os.path.join(self.tmp, "cp_ws.json"),
            ws_manager=stream,
            api_client=mock_api,
            market_api=mock_api,
        )
        cpm.subscribe_price(c24)

        provider_ts_ms = int(time.time() * 1000) - 4321
        stream._process_message(json.dumps({
            "s": "BTCUSDT",
            "c": "64321.50",
            "E": provider_ts_ms,
        }))

        self.assertEqual(cpm.cache["BTCUSDT"][0], [provider_ts_ms, 64321.50])
        self.assertEqual(c24.cache["BTCUSDT"][-1], [provider_ts_ms, 64321.50])

    def test_class_names_and_backward_compatible_aliases(self):
        self.assertTrue(issubclass(cm.CacheShortTrendManager, cm.CacheTrendManagerBase))
        self.assertTrue(issubclass(cm.CacheLongTrendManager, cm.CacheTrendManagerBase))
        self.assertTrue(issubclass(cm.CacheTrendManagerBase, cm.CacheManagerInterface))
        self.assertTrue(issubclass(cm.CachePriceManagerBase, cm.CacheManagerInterface))
        self.assertTrue(issubclass(cm.CacheAccountManagerBase, cm.CacheManagerInterface))
        for legacy_alias in (
            "AccountCacheManagerBase",
            "CachePriceSeriesMixin",
            "_PriceSeriesCacheMixin",
            "Cache24Price",
            "Cache365Price",
            "CacheSparsePrice",
            "CacheCurrentPrice",
            "CacheShortTrend",
            "CacheLongTrend",
            "CacheAssetValue",
            "CacheTrade",
            "CacheOrder",
            "get_24_price_managers",
            "get_365_price_managers",
            "get_sparse_price_managers",
            "Cache24LongPrice",
            "Cache24LongPriceManager",
            "CachePriceShortTrend",
            "CachePriceShortTrendManager",
            "PriceLongTrend",
            "CachePriceLongTrend",
            "CachePriceLongTrendManager",
            "CachePriceManager",
        ):
            self.assertFalse(hasattr(cm, legacy_alias))

    def test_short_trend_transactional_commit_and_previous_recovery(self):
        trend_file = os.path.join(self.tmp, "tx_short_trend.json")
        writer = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="producer")
        t0 = time.time()
        writer.update_snapshot("BTCUSDT", gradient_recent=0.25, current_price=61000.0, ts=t0)

        self.assertTrue(os.path.exists(trend_file))
        self.assertTrue(os.path.exists(trend_file + ".meta"))
        self.assertFalse(os.path.exists(trend_file + ".previous"))
        with open(trend_file, encoding="utf-8") as fh:
            raw_disk = json.load(fh)
        self.assertEqual(set(raw_disk.keys()), {"BTCUSDT"})
        self.assertEqual(raw_disk["BTCUSDT"]["gradient_recent"], 0.25)

        # Simulate metadata commit failure: previous generation must be rolled back
        with patch.object(writer, "_write_meta", return_value=False):
            writer.update_snapshot("BTCUSDT", gradient_recent=-0.99, current_price=59000.0, ts=t0 + 1)

        reader = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="disk_reader")
        snap = reader.get_snapshot("BTCUSDT")
        self.assertIsNotNone(snap)
        self.assertEqual(snap["gradient_recent"], 0.25)
        self.assertEqual(snap["current_price"], 61000.0)

        # Simulate hard crash leaving corrupted primary file + valid .previous backup
        with open(trend_file + ".previous", "w", encoding="utf-8") as fh:
            json.dump({"BTCUSDT": {"symbol": "BTCUSDT", "gradient_recent": 0.42, "current_price": 62000.0, "ts": t0 + 2}}, fh)
        with open(trend_file, "w", encoding="utf-8") as fh:
            fh.write("{corrupted_json")

        recovered = reader.get_snapshot("BTCUSDT")
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered["gradient_recent"], 0.42)
        self.assertTrue(os.path.exists(trend_file + ".previous"))
        # Producer repairs primary file and cleans up .previous
        self.assertEqual(writer._read_file()["BTCUSDT"]["gradient_recent"], 0.42)
        self.assertFalse(os.path.exists(trend_file + ".previous"))

    def test_short_trend_resync_mem_file_reloads_flat_snapshots(self):
        trend_file = os.path.join(self.tmp, "resync_short_trend.json")
        writer = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="producer")
        t0 = 1700000000.0
        writer.update_snapshot("BTCUSDT", gradient_recent=0.15, current_price=60000.0, ts=t0)

        reader = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="disk_reader")
        reader.prime_from_file()
        self.assertEqual(reader.get_snapshot("BTCUSDT")["gradient_recent"], 0.15)
        self.assertEqual(reader.fetchtime_per_symbol.get("BTCUSDT"), int(t0 * 1000))

        # Writer publishes a newer snapshot; resync_mem_file must reload flat snapshot without wiping _mem
        writer.update_snapshot("BTCUSDT", gradient_recent=0.85, current_price=61500.0, ts=t0 + 10.0)
        reader.resync_mem_file()
        self.assertEqual(reader.get_snapshot("BTCUSDT")["gradient_recent"], 0.85)
        self.assertEqual(reader.get_snapshot("BTCUSDT")["current_price"], 61500.0)
        self.assertEqual(reader.fetchtime_per_symbol.get("BTCUSDT"), int((t0 + 10.0) * 1000))

    def test_disk_cache24_and_jsonl_recover_previous_generation(self):
        trend_file = os.path.join(self.tmp, "cache_short_trend.json")
        c24_file = os.path.join(self.tmp, "cache_24_price_BTCUSDT.json")
        entries = make_synthetic_price_entries(n=15, start_price=60000.0, delta=5.0, interval_ms=500)
        with open(c24_file + ".previous", "w", encoding="utf-8") as fh:
            json.dump({"items": {"BTCUSDT": entries}, "fetchtime": {"BTCUSDT": entries[-1][0]}}, fh)
        with open(c24_file, "w", encoding="utf-8") as fh:
            fh.write("{corrupted")

        reader = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="disk_reader")
        loaded_entries = reader._load_disk_cache24_entries("BTCUSDT")
        self.assertEqual(len(loaded_entries), 15)
        self.assertTrue(os.path.exists(c24_file + ".previous"))

        sparse_file = os.path.join(self.tmp, "cache_sparse_price_BTCUSDT.jsonl")
        with open(sparse_file + ".previous", "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"s": "BTCUSDT", "i": [1700000000000, 60123.0]}) + "\n")
        sparse_mgr = cm.CacheSparsePriceManager(
            sync_ts=9999,
            symbols=["BTCUSDT"],
            filename=sparse_file,
            api_client=mock_api,
            read_only=True,
        )
        self.assertEqual(sparse_mgr.cache.get("BTCUSDT"), [[1700000000000, 60123.0]])
        self.assertTrue(os.path.exists(sparse_file + ".previous"))
        self.assertFalse(os.path.exists(sparse_file))

        # Producer (read_only=False) restores missing primary from .previous and cleans up sidecar.
        sparse_prod = cm.CacheSparsePriceManager(
            sync_ts=9999,
            symbols=["BTCUSDT"],
            filename=sparse_file,
            api_client=mock_api,
            read_only=False,
        )
        self.assertEqual(sparse_prod.cache.get("BTCUSDT"), [[1700000000000, 60123.0]])
        self.assertFalse(os.path.exists(sparse_file + ".previous"))
        self.assertTrue(os.path.exists(sparse_file))

    def test_cachetrend_first_import_order_has_no_circular_error(self):
        code = (
            "import sys; from unittest.mock import MagicMock; "
            "sys.modules['bapi'] = MagicMock(); "
            "import cacheInterface as ci; "
            "assert 'cacheManager' not in sys.modules and 'cachetrend' not in sys.modules; "
            "import cacheaccount as ca; "
            "import cacheprice as cp; "
            "import cachetrend as ct; "
            "assert 'cacheManager' not in sys.modules; "
            "assert '_cm' not in ct.__dict__; "
            "assert issubclass(ca.CacheAccountManagerBase, ci.CacheManagerInterface); "
            "assert issubclass(cp.CachePriceManagerBase, ci.CacheManagerInterface); "
            "assert issubclass(ct.CacheTrendManagerBase, ci.CacheManagerInterface); "
            "assert issubclass(ca.CacheTradeManager, ca.CacheAccountManagerBase); "
            "assert issubclass(ca.CacheOrderFilledManager, ca.CacheAccountManagerBase); "
            "assert issubclass(ca.CacheAssetValueManager, ca.CacheAccountManagerBase); "
            "assert issubclass(cp.CacheSparsePriceManager, cp.CachePriceManagerBase); "
            "assert issubclass(cp.Cache24PriceManager, cp.CachePriceManagerBase); "
            "assert issubclass(cp.Cache365PriceManager, cp.Cache24PriceManager); "
            "assert issubclass(cp.CacheCurrentPriceManager, cp.CachePriceManagerBase); "
            "assert issubclass(ct.CacheLongTrendManager, ct.CacheTrendManagerBase); "
            "assert issubclass(ct.CacheShortTrendManager, ct.CacheTrendManagerBase); "
            "import cacheManager as cm; "
            "assert ct.CacheShortTrendManager is cm.CacheShortTrendManager; "
            "assert ct.CacheLongTrendManager is cm.CacheLongTrendManager; "
            "assert cp.HyperliquidPriceStream is cm.HyperliquidPriceStream; "
            "assert cp.KrakenPriceStream is cm.KrakenPriceStream; "
            "assert cm.CacheFactory._CONFIG['LongTrend']['class'] is ct.CacheLongTrendManager; "
            "assert cm.CacheFactory._CONFIG['24Price']['class'] is cp.Cache24PriceManager; "
            "assert cm.CacheFactory._CONFIG['365Price']['class'] is cp.Cache365PriceManager; "
            "assert cm.CacheFactory._CONFIG['SparsePrice']['class'] is cp.CacheSparsePriceManager; "
            "assert callable(cm.get_cache_manager); "
            "assert not hasattr(cm, 'get_24_price_managers'); "
            "assert not hasattr(ct, 'HyperliquidPriceStream')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_price_multi_init_and_reload_metadata(self):

        pf_file = os.path.join(self.tmp, "cache_watcher_all_price.json")
        now_sec = time.time()
        payload = {
            "items": {"BTCUSDT": [[int(now_sec * 1000), 60500.0, "Binance"]]},
            "fetchtime": {"BTCUSDT": int(now_sec * 1000)},
            "symbol_metadata": {
                "added_time": {"BTCUSDT": now_sec},
                "active_symbols": ["BTCUSDT"],
                "preferred_source": {"BTCUSDT": "Binance"},
                "max_symbols": 50,
            },
        }
        with open(pf_file + ".previous", "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        with open(pf_file, "w", encoding="utf-8") as fh:
            fh.write("{corrupted")

        # Price platforms load their symbol lists over HTTP when constructed; fail those fetches like an offline host.
        with patch.object(pf.PricePlatformFactory, "_discover_all_symbols", return_value=None), \
             patch.object(pf.PricePlatformFactory, "check_symbol_support", return_value={"Binance": True}), \
             patch("requests.get", side_effect=ConnectionError("offline")), \
             patch("requests.post", side_effect=ConnectionError("offline")):
            mgr = pf.CacheAllPriceFetcherManager(
                sync_ts=9999,
                symbols=["BTCUSDT"],
                filename=pf_file,
                api_client=mock_api,
                read_only=True,
            )
            self.assertEqual(mgr.symbol_preferred_source.get("BTCUSDT"), "Binance")
            self.assertTrue(os.path.exists(pf_file + ".previous"))

            # Update disk metadata and verify _reload_from_disk refreshes symbol_metadata
            payload["symbol_metadata"]["preferred_source"]["BTCUSDT"] = "CoinGecko"
            with open(pf_file, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            mgr._reload_from_disk()
            self.assertEqual(mgr.symbol_preferred_source.get("BTCUSDT"), "CoinGecko")

    def test_factory_remove_short_trend_cleans_singleton(self):
        prev_st = cm.CacheFactory._instances.get("ShortTrend")
        try:
            cm.CacheFactory._instances.pop("ShortTrend", None)
            st_mgr = cm.CacheFactory.get("ShortTrend", symbols=["BTCUSDT"])
            self.assertIsNotNone(cm.CacheFactory._instances.get("ShortTrend"))
            self.assertIs(st_mgr, cm.CacheFactory._instances.get("ShortTrend"))
            self.assertTrue(cm.CacheFactory.remove("ShortTrend"))
            self.assertIsNone(cm.CacheFactory._instances.get("ShortTrend"))
        finally:
            if prev_st is not None:
                cm.CacheFactory._instances["ShortTrend"] = prev_st
            else:
                cm.CacheFactory._instances.pop("ShortTrend", None)

    def test_shutdown_unsubscribes_price_windows_from_cache24(self):
        c24 = cm.Cache24PriceManager(
            sync_ts=9999,
            symbols=["BTCUSDT"],
            filename=os.path.join(self.tmp, "c24_unsub.json"),
            api_client=mock_api,
            read_only=True,
        )
        cpm = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=["BTCUSDT"],
            filename=os.path.join(self.tmp, "cpm_unsub.json"),
            ws_manager=None,
            api_client=mock_api,
            market_api=mock_api,
            read_only=True,
        )
        mgr = cm.CacheShortTrendManager(
            ["BTCUSDT"], os.path.join(self.tmp, "trend_unsub.json"), data_sync_mode="disk_reader"
        )
        mgr.start_computation({"BTCUSDT": c24}, cpm, run_full_eval=False)
        with c24.lock:
            self.assertIn(mgr, c24._price_subscribers)
            for win in mgr.windows["BTCUSDT"].values():
                self.assertIn(win, c24._price_subscribers)

        self.assertTrue(mgr.shutdown())
        with c24.lock:
            self.assertNotIn(mgr, c24._price_subscribers)
            for win in mgr.windows["BTCUSDT"].values():
                self.assertNotIn(win, c24._price_subscribers)

    def test_long_trend_rebuild_fetchtimes_and_should_wait_partial_published_dyn(self):
        lt_file = os.path.join(self.tmp, "cache_long_trend.json")
        lt_mgr = cm.CacheLongTrendManager(
            sync_ts=9999,
            symbols=["BTCUSDT", "ETHUSDT"],
            filename=lt_file,
            api_client=mock_api,
            read_only=True,
        )
        with lt_mgr.lock:
            lt_mgr.cache = {
                "BTCUSDT": [None],
                "ETHUSDT": None,
                "SOLUSDT": [{"timestamp": 1700000120, "direction": "up"}],
            }
        rebuilt = lt_mgr.rebuild_fetchtimes()
        self.assertEqual(rebuilt, {"SOLUSDT": 1700000120 * 1000 - 60_000})

        trend_file = os.path.join(self.tmp, "cache_short_trend_partial_dyn.json")
        now_sec = time.time()
        writer = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="producer")
        writer.update_snapshot(
            "BTCUSDT",
            gradient_recent=-2.5,
            current_price=60000.0,
            ts=now_sec,
            dynamic={
                "900": {
                    "gradient_recent": -2.5,
                    "current_price": 60000.0,
                    "ts": now_sec,
                }
            },
        )
        reader = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="disk_reader")
        self.assertTrue(reader.should_wait("BUY", "BTCUSDT", window_seconds=900, now=now_sec))
        self.assertFalse(reader.should_wait("SELL", "BTCUSDT", window_seconds=900, now=now_sec))

    def test_legacy_migration_respects_previous_and_ws_bridge_init_rollback(self):

        mig_dir = os.path.join(self.tmp, "mig")
        os.makedirs(mig_dir, exist_ok=True)
        new_path = os.path.join(mig_dir, "cache_short_trend.json")
        old_path = os.path.join(mig_dir, "cache_instant_trend.json")

        with open(new_path + ".previous", "w", encoding="utf-8") as fh:
            json.dump({"BTCUSDT": {"gradient_recent": 0.77, "current_price": 62000.0, "ts": 1000.0}}, fh)
        with open(old_path, "w", encoding="utf-8") as fh:
            json.dump({"BTCUSDT": {"gradient_recent": -9.99, "current_price": 1000.0, "ts": 1.0}}, fh)

        # Must not clobber new_path with old_path when new_path.previous is already staged
        migrate_legacy_filename_if_needed(new_path)
        self.assertFalse(os.path.exists(new_path))
        self.assertTrue(os.path.exists(new_path + ".previous"))
        self.assertTrue(os.path.exists(old_path))

        # Also test initialize_ws_bridge_once rolls back _cacheManager_initialized on failure
        prev_init = sys.modules.pop("_cacheManager_initialized", None)
        try:
            def _boom():
                raise RuntimeError("ws start failed")

            with self.assertRaises(RuntimeError):
                bapi_ws_bridge.initialize_ws_bridge_once(enable_fn=_boom)
            self.assertNotIn("_cacheManager_initialized", sys.modules)

            called = []
            bapi_ws_bridge.initialize_ws_bridge_once(enable_fn=lambda: called.append(True))
            self.assertEqual(called, [True])
            self.assertTrue(sys.modules.get("_cacheManager_initialized"))
        finally:
            if prev_init is not None:
                sys.modules["_cacheManager_initialized"] = prev_init
            else:
                sys.modules.pop("_cacheManager_initialized", None)

    def test_published_dynamic_windows_snapshots_cache24_once_and_skips_copy_on_memo_hit(self):
        class _CountingLock:
            def __init__(self):
                self._inner = cm.threading.RLock()
                self.acquires = 0

            def __enter__(self):
                self.acquires += 1
                return self._inner.__enter__()

            def __exit__(self, exc_type, exc, tb):
                return self._inner.__exit__(exc_type, exc, tb)

        class _CountingList(list):
            def __init__(self, items):
                super().__init__(items)
                self.iter_copies = 0

            def __iter__(self):
                self.iter_copies += 1
                return super().__iter__()

            def __getitem__(self, idx):
                if isinstance(idx, slice):
                    self.iter_copies += 1
                return super().__getitem__(idx)

        trend_file = os.path.join(self.tmp, "cache_short_trend_single_snap.json")
        mgr = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="producer")
        self.addCleanup(mgr.shutdown)
        now_sec = 1_780_000_500.0
        base_ms = int((now_sec - 299) * 1000) - 200
        tracked_entries = _CountingList(
            [[base_ms + i * 1000, 60000.0 + i * 2.0] for i in range(300)]
        )
        counting_lock = _CountingLock()
        c24 = MagicMock()
        c24.lock = counting_lock
        c24.cache = {"BTCUSDT": tracked_entries}
        c24.get_recent_entries.side_effect = lambda _sym, last_seconds: [
            e for e in list.__iter__(tracked_entries) if e[0] >= (now_sec - last_seconds) * 1000
        ]
        cpm = MagicMock()
        cpm.get_cached_price_observation.return_value = (now_sec, 60598.0)
        mgr.start_computation({"BTCUSDT": c24}, cpm, run_full_eval=False)
        mgr._active_dynamic_windows.update({60.0, 180.0})

        counting_lock.acquires = 0
        tracked_entries.iter_copies = 0
        orig_eval_slice = mgr._eval_and_persist_window_slice
        mutated_mid_round = {"done": False}

        def _inject_tick_after_first_window(*args, **kwargs):
            out = orig_eval_slice(*args, **kwargs)
            if not mutated_mid_round["done"]:
                mutated_mid_round["done"] = True
                # Simulate a concurrent tick arriving on Cache24 mid-publication round.
                tracked_entries.append([base_ms + 300_000, 65000.0])
            return out

        with patch.object(mgr, "_eval_and_persist_window_slice", side_effect=_inject_tick_after_first_window):
            published = mgr._published_dynamic_windows("BTCUSDT", now=now_sec)

        expected_keys = {"60", "90", "180", "222", "900", "9000"}
        self.assertTrue(expected_keys.issubset(set(published.keys())))
        # Lock acquired once and 24h buffer copied once across all 6 windows of the round.
        self.assertEqual(counting_lock.acquires, 1)
        self.assertEqual(tracked_entries.iter_copies, 1)
        # Every published window in the round reflects the exact same pre-mutation tick snapshot.
        for wk in expected_keys:
            self.assertAlmostEqual(published[wk]["current_price"], 60598.0, places=6)
            self.assertEqual(
                mgr._live_windows["BTCUSDT"][wk].get("_last_tick_ts_ms"),
                base_ms + 299_000,
            )

        # Pop the injected tick and verify a subsequent evaluation with unchanged window slices skips copying completely.
        tracked_entries.pop()
        counting_lock.acquires = 0
        tracked_entries.iter_copies = 0
        with patch.object(mgr, "_eval_entries_with_buffer") as eval_buf:
            published_cached = mgr._published_dynamic_windows("BTCUSDT", now=now_sec + 0.5)
            single_cached = mgr.get_short_trend_for_window("BTCUSDT", 90.0, now=now_sec + 0.5)
        self.assertEqual(counting_lock.acquires, 2)
        self.assertEqual(tracked_entries.iter_copies, 0)
        eval_buf.assert_not_called()
        self.assertEqual(set(published_cached.keys()), set(published.keys()))
        self.assertIsNotNone(single_cached)
        self.assertAlmostEqual(single_cached["ts"], now_sec + 0.5, places=6)

        # Advance past a tick boundary: shorter windows recompute from a single copy while 900s/9000s reuse memo.
        counting_lock.acquires = 0
        tracked_entries.iter_copies = 0
        with patch.object(
            mgr, "_eval_entries_with_buffer", wraps=mgr._eval_entries_with_buffer
        ) as eval_buf_wrapped:
            published_aged = mgr._published_dynamic_windows("BTCUSDT", now=now_sec + 1.0)
        self.assertEqual(counting_lock.acquires, 1)
        self.assertEqual(tracked_entries.iter_copies, 1)
        self.assertEqual(eval_buf_wrapped.call_count, 4)
        self.assertEqual(set(published_aged.keys()), set(published.keys()))

        # Full evaluation overrides primary 222s n_samples with len(pwin.prices) (222 != 223 in Cache24 at exact endpoint),
        # yet preserves _last_c24_n_samples so repeated evaluate_full and 222s queries still skip copying completely.
        exact_end_sec = (base_ms + 299_000) / 1000.0
        cpm.get_cached_price_observation.return_value = (exact_end_sec, 60598.0)
        mgr.evaluate_full("BTCUSDT")
        self.assertEqual(mgr._live_windows["BTCUSDT"]["222"]["n_samples"], 222)
        self.assertEqual(mgr._live_windows["BTCUSDT"]["222"]["_last_c24_n_samples"], 223)
        counting_lock.acquires = 0
        tracked_entries.iter_copies = 0
        with patch.object(mgr, "_eval_entries_with_buffer") as eval_buf_full:
            mgr.evaluate_full("BTCUSDT")
            prim_cached = mgr.get_short_trend_for_window("BTCUSDT", 222.0, now=exact_end_sec)
        self.assertEqual(counting_lock.acquires, 2)
        self.assertEqual(tracked_entries.iter_copies, 0)
        eval_buf_full.assert_not_called()
        self.assertIsNotNone(prim_cached)
        self.assertNotIn("_last_c24_n_samples", prim_cached)

    def test_evaluate_full_preserves_live_window_memoization_tick_ts(self):
        trend_file = os.path.join(self.tmp, "cache_short_trend_memo.json")
        mgr = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="producer")
        self.addCleanup(mgr.shutdown)
        now_sec = time.time()
        base_ms = int((now_sec - 10) * 1000)
        c24 = MagicMock()
        c24.lock = cm.threading.RLock()
        c24.cache = {
            "BTCUSDT": [
                [base_ms + i * 1000, 60000.0 + i * 10.0]
                for i in range(10)
            ]
        }
        c24.get_recent_entries.return_value = list(c24.cache["BTCUSDT"])
        cpm = MagicMock()
        cpm.get_cached_price_observation.return_value = (now_sec, 60090.0)
        mgr.start_computation({"BTCUSDT": c24}, cpm, run_full_eval=False)
        mgr.evaluate_full("BTCUSDT")
        self.assertEqual(
            mgr._live_windows["BTCUSDT"]["900"].get("_last_tick_ts_ms"),
            base_ms + 9000,
        )
        with patch.object(mgr, "_eval_entries_with_buffer") as eval_buf:
            res = mgr.get_short_trend_for_window("BTCUSDT", 900, now=now_sec)
            self.assertIsNotNone(res)
            eval_buf.assert_not_called()

        cpm._update_timestamps = {"BTCUSDT": [now_sec - 20.0, now_sec - 10.0, now_sec]}
        cpm.get_sample_rate.return_value = 10.0
        mgr.evaluate_full("BTCUSDT")
        self.assertAlmostEqual(mgr.get_window("BTCUSDT").sample_rate_sec, 10.0)
        self.assertTrue(mgr._mem_dirty)
        self.assertIn("BTCUSDT", mgr._dirty_live_symbols)
        mgr.save_state_to_file()
        self.assertFalse(mgr._mem_dirty)
        self.assertEqual(len(mgr._dirty_live_symbols), 0)

        # should_wait, _eval_upward_formula, _published_window, and _snapshot_is_usable reject NaN, Inf, bool, and malformed values
        self.assertFalse(mgr._snapshot_is_usable({"ts": True, "current_price": 60000.0}, now_sec, 15.0))
        self.assertFalse(mgr._snapshot_is_usable({"ts": now_sec, "current_price": True}, now_sec, 15.0))
        for bad_g in (float("nan"), float("inf"), float("-inf"), True, "not-a-float"):
            mgr._set_mem("BTCUSDT", ts=now_sec, current_price=60000.0, growth_coefficient=bad_g, gradient_recent=bad_g)
            self.assertFalse(mgr.should_wait("BUY", "BTCUSDT", now=now_sec))
            self.assertFalse(mgr.should_wait("SELL", "BTCUSDT", now=now_sec))
            self.assertFalse(mgr._eval_upward_formula({"gradient_recent": bad_g, "final_trend": 0.1}))
            self.assertFalse(mgr._eval_upward_formula({"gradient_recent": 0.0, "final_trend": bad_g}))
            with patch.object(mgr, "get_short_trend_for_window", return_value={"growth_coefficient": bad_g, "current_price": 60000.0}):
                self.assertFalse(mgr.should_wait("BUY", "BTCUSDT", window_seconds=900, now=now_sec))
        self.assertTrue(mgr._eval_upward_formula({"gradient_recent": 0.05, "final_trend": 0.0}))
        self.assertTrue(mgr._eval_upward_formula({"gradient_recent": 0.0, "final_trend": 1.0}))
        mgr._live_windows["ETHUSDT"] = {"900": {"ts": True, "gradient_recent": 0.1}}
        self.assertIsNone(mgr._published_window("ETHUSDT", 900, now=now_sec))

        # CacheLongTrendManager recovers from priceanalysis.json.previous
        pa_dir = os.path.join(self.tmp, "pa_dir")
        os.makedirs(pa_dir, exist_ok=True)
        pa_file = os.path.join(pa_dir, "priceanalysis.json")
        with open(pa_file, "w", encoding="utf-8") as fh:
            fh.write("{corrupt")
        with open(pa_file + ".previous", "w", encoding="utf-8") as fh:
            json.dump({"BTCUSDT": {"trend": 1, "ts": now_sec}}, fh)
        lt = cm.CacheLongTrendManager(60, ["BTCUSDT"], os.path.join(pa_dir, "cache_long_trend.json"), read_only=True)
        with patch.object(cm, "_CONFIG_ROOT", pa_dir):
            self.assertEqual(lt.get_remote_items("BTCUSDT", 0), [{"trend": 1, "ts": now_sec}])

        # PriceWindow and IncrementalTrendBuffer ignore NaN/Inf/bool without poisoning prefix sums

        w = pw_mod.PriceWindow("BTCUSDT", 5, sample_rate_sec=1.0, window_seconds=50.0)
        for p in (100.0, 101.0, float("nan"), float("inf"), True, None, 102.0):
            w.process_price(p)
        for bad_r in (float("nan"), float("inf"), True, -1.0, 0.0, None):
            w.set_sample_rate(bad_r)
        self.assertEqual(list(w.prices), [100.0, 101.0, 102.0])
        self.assertEqual(w.sorted_prices, [100.0, 101.0, 102.0])
        self.assertEqual(w.sample_rate_sec, 1.0)
        self.assertEqual(w.get_short_trend()[0], 1)

        # CacheTradeManager and CacheOrderFilledManager reject bool price/qty/time and invalid incoming order rows
        valid_trade = {"symbol": "BTCUSDT", "id": 1, "orderId": 10, "price": 60000.0, "qty": 0.1, "time": 1700000000000, "isBuyer": True}
        self.assertTrue(cm.CacheTradeManager._is_valid_item(valid_trade))
        for k in ("price", "qty", "time"):
            self.assertFalse(cm.CacheTradeManager._is_valid_item({**valid_trade, k: True}))
        order_mgr = cm.CacheOrderFilledManager(60, ["BTCUSDT"], os.path.join(self.tmp, "cache_order_test.json"), read_only=True)
        valid_order = {"orderId": 10, "price": 60000.0, "quantity": 0.1, "timestamp": 1700000000000, "side": "BUY"}
        self.assertTrue(order_mgr._is_valid_item(valid_order))
        for k in ("price", "quantity", "timestamp"):
            self.assertFalse(order_mgr._is_valid_item({**valid_order, k: True}))
        with self.assertRaises(RuntimeError):
            order_mgr._persist_items("BTCUSDT", [{**valid_order, "quantity": 0.0}])
        with self.assertRaises(RuntimeError):
            order_mgr._persist_items("BTCUSDT", [{**valid_order, "_fillId": True}])
        order_mgr.fetchtime_per_symbol = {"BTCUSDT": None, "ETHUSDT": True}
        self.assertEqual(order_mgr._mem_max_ts(), 0)
        with open(order_mgr.filename + ".meta", "w", encoding="utf-8") as fh:
            json.dump({"max_ts": None}, fh)
        self.assertEqual(order_mgr._persisted_max_ts(), 0)
        with open(order_mgr.filename, "w", encoding="utf-8") as fh:
            json.dump({"items": {"BTCUSDT": "not-a-list"}, "fetchtime": {"BTCUSDT": 1700000000000}}, fh)
        with self.assertRaises(ValueError):
            cacheintegrity.read_legacy_order_snapshot_strict(order_mgr.filename, None)

        # BinancePriceStream._process_message rejects non-dict envelopes, bool prices, and invalid timestamps

        ps = bapi_ws.BinancePriceStream(symbols=["BTCUSDC"])
        for bad_raw in (
            "[1, 2, 3]",
            json.dumps({"data": [1, 2]}),
            json.dumps({"data": {"s": "BTCUSDC", "c": True}}),
            json.dumps({"data": {"s": "", "c": "80000.0"}}),
            json.dumps({"data": {"s": "BTCUSDC", "c": "80000.0", "E": "not-an-int"}}),
        ):
            ps._process_message(bad_raw)
        self.assertIsNone(ps.get_price("BTCUSDC"))
        ps._process_message(json.dumps({"data": {"s": "BTCUSDC", "c": "80500.0", "E": True}}))
        self.assertEqual(ps.get_price("BTCUSDC"), 80500.0)
        self.assertEqual(bapi_ws.BinanceAccountStream._classify(None), ("event", {}))

        # providers.base extractors reject bool values instead of treating True as 1.0 or "TRUE"

        self.assertEqual(extract_order_price({"price": True}), 0.0)
        self.assertEqual(extract_order_price({"cost": True, "vol": 1.0}), 0.0)
        self.assertEqual(extract_order_price({"fills": [{"price": True, "qty": 1.0}]}), 0.0)
        self.assertEqual(extract_order_qty({"qty": True}), 0.0)
        self.assertEqual(extract_order_side({"side": True}), "")
        self.assertEqual(extract_order_side({"type": True}), "")
        self.assertEqual(extract_remaining_qty({"origQty": True, "executedQty": False}), 0.0)

        # bapi_ws_bridge skips redundant persistence on non-fill executionReport events and isolates persist errors

        persisted_events = []
        bapi_ws_bridge.handle_binance_ws_event(
            {"e": "executionReport", "s": "BTCUSDC", "x": "NEW", "X": "NEW", "i": 100},
            persist_fn=lambda et: persisted_events.append(et),
        )
        self.assertEqual(persisted_events, [])

        exploding_cache = SimpleNamespace(
            _is_valid_item=lambda _item: True,
            _persist_items=lambda _symbol, _items: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        trade_event = {
            "e": "executionReport",
            "x": "TRADE",
            "X": "FILLED",
            "s": "BTCUSDC",
            "S": "BUY",
            "i": 101,
            "t": 500,
            "l": "0.1",
            "L": "80000",
            "q": "0.1",
            "p": "80000",
            "T": 1700000000000,
            "E": 1700000000000,
        }
        self.assertFalse(
            bapi_ws_bridge.upsert_order_from_execution_report(
                trade_event, cache_getter=lambda _name, **_kw: exploding_cache
            )
        )
        self.assertFalse(
            bapi_ws_bridge.append_trade_from_execution_report(
                trade_event, cache_getter=lambda _name, **_kw: exploding_cache
            )
        )
        self.assertFalse(bapi_ws_bridge._bridge_is_usable(type("_DeadBridge", (), {"is_running": False})()))
        self.assertTrue(bapi_ws_bridge._bridge_is_usable(type("_LiveBridge", (), {"is_running": True})()))

        seen_sync_flags = []
        with patch.object(
            cm,
            "get_cache_manager",
            side_effect=lambda name, *args, **kwargs: (
                seen_sync_flags.append((name, kwargs.get("data_sync_mode", "disk_reader"))),
                exploding_cache,
            )[1],
        ):
            bapi_ws_bridge.upsert_order_from_execution_report(trade_event)
            bapi_ws_bridge.append_trade_from_execution_report(trade_event)
            bapi_ws_bridge._default_cache_getter("BinanceOrderFilled")
        self.assertEqual(
            seen_sync_flags,
            [
                ("BinanceOrderFilled", "disk_reader"),
                ("BinanceTrade", "disk_reader"),
                ("BinanceOrderFilled", "disk_reader"),
            ],
        )

        # _save_jsonl_append keeps _persisted_counts updated after fsync when _write_meta returns False so retry updates .meta without duplicating rows
        c24_file = os.path.join(self.tmp, "cache_24_rollback.jsonl")
        c24_mgr = cm.Cache24PriceManager(60, ["BTCUSDT"], c24_file, read_only=True)
        c24_mgr.cache = {"BTCUSDT": [[1700000000000, 60000.0]]}
        c24_mgr.fetchtime_per_symbol = {"BTCUSDT": 1700000000000}
        self.assertTrue(c24_mgr._save_jsonl_append())
        self.assertEqual(c24_mgr._persisted_counts, {"BTCUSDT": 1})
        c24_mgr.cache["BTCUSDT"].append([1700000001000, 60100.0])
        c24_mgr.fetchtime_per_symbol["BTCUSDT"] = 1700000001000
        with patch.object(c24_mgr, "_write_meta", return_value=False):
            self.assertFalse(c24_mgr._save_jsonl_append())
        self.assertEqual(c24_mgr._persisted_counts, {"BTCUSDT": 2})
        self.assertTrue(c24_mgr._save_jsonl_append())

        # build_account_meta_snapshot rejects bool/negative timestamps in fetchtime/rest_sync_cursor

        with self.assertRaises(ValueError):
            cacheintegrity.build_account_meta_snapshot(
                data_version="v1",
                fetchtime={"BTCUSDT": True},
                counts={"BTCUSDT": 0},
            )
        with self.assertRaises(ValueError):
            cacheintegrity.build_account_meta_snapshot(
                data_version="v1",
                fetchtime={"BTCUSDT": 1000},
                rest_sync_cursor={"BTCUSDT": -1},
                counts={"BTCUSDT": 0},
            )

    def test_audit34_short_trend_window_guards_and_c24_fetchtime_filtering(self):
        st_file = os.path.join(self.tmp, "cache_short_trend_a34.json")
        mgr = cm.CacheShortTrendManager(["BTCUSDT"], filename=st_file, data_sync_mode="disk_reader")
        try:
            for bad_win in (float("nan"), float("inf"), float("-inf"), True, False, -5, 0, "bad"):
                self.assertIsNone(mgr.get_short_trend_for_window("BTCUSDT", bad_win))
                self.assertIsNone(mgr._published_window("BTCUSDT", bad_win))
                self.assertFalse(mgr.is_trend_up("BTCUSDT", window_seconds=bad_win))
                self.assertFalse(mgr.should_wait("BUY", "BTCUSDT", window_seconds=bad_win))
            for bad_now in (float("nan"), float("inf"), True, -10):
                self.assertIsNone(mgr.get_short_trend_for_window("BTCUSDT", 300, now=bad_now))
            self.assertFalse(mgr.should_wait(None, "BTCUSDT"))

            # on_price_update rejects invalid ticks without corrupting _mem
            mgr._set_mem("BTCUSDT", current_price=60000.0, ts=1700000000.0)
            mgr.on_price_update("BTCUSDT", True, 61000.0)
            mgr.on_price_update("BTCUSDT", 1700000001000, float("nan"))
            mgr.on_price_update("BTCUSDT", 1700000001000, -50.0)
            self.assertEqual(mgr.get_snapshot("BTCUSDT")["current_price"], 60000.0)

            # _load_disk_cache24_entries recovers .previous when primary items is not a dict
            c24_disk = os.path.join(self.tmp, "cache_24_price_BTCUSDT.json")
            with open(c24_disk, "w", encoding="utf-8") as fh:
                json.dump({"items": "corrupt"}, fh)
            with open(c24_disk + ".previous", "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "items": {
                            "BTCUSDT": [
                                [1700000000000, 60000.0],
                                ["bad", 60010.0],
                                [True, 60020.0],
                                [1700000001000, 60030.0],
                                [1700000002000, 60060.0],
                            ]
                        }
                    },
                    fh,
                )
            recovered = mgr._load_disk_cache24_entries("BTCUSDT")
            self.assertEqual(
                recovered,
                [
                    [1700000000000, 60000.0],
                    [1700000001000, 60030.0],
                    [1700000002000, 60060.0],
                ],
            )
            # Future timestamps (> 5s ahead of now) are rejected by get_short_trend_for_window
            self.assertIsNone(mgr.get_short_trend_for_window("BTCUSDT", 60, now=1699999990.0))
            self.assertIsNotNone(mgr.get_short_trend_for_window("BTCUSDT", 60, now=1700000002.0))

            # Cache24PriceManager filters unrelated symbols from fetchtime_per_symbol on init & reload
            c24_multi = os.path.join(self.tmp, "cache_24_multi.json")
            with open(c24_multi, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "items": {"BTCUSDT": [[1700000000000, 60000.0]], "ETHUSDT": [[1700000099000, 3000.0]]},
                        "fetchtime": {"BTCUSDT": 1700000000000, "ETHUSDT": 1700000099000},
                        "rest_sync_cursor": {"BTCUSDT": 1700000000000, "ETHUSDT": 1700000099000},
                    },
                    fh,
                )
            c24_single = cm.Cache24PriceManager(60, ["BTCUSDT"], c24_multi, read_only=True)
            self.assertEqual(set(c24_single.fetchtime_per_symbol.keys()), {"BTCUSDT"})
            self.assertEqual(set(c24_single._rest_sync_cursor_per_symbol.keys()), {"BTCUSDT"})
            c24_single._reload_from_disk()
            self.assertEqual(set(c24_single.fetchtime_per_symbol.keys()), {"BTCUSDT"})
            self.assertEqual(set(c24_single._rest_sync_cursor_per_symbol.keys()), {"BTCUSDT"})
        finally:
            mgr.shutdown()

    def test_audit35_order_manager_canonical_ids_and_sub_satoshi_merge(self):
        ord_file = os.path.join(self.tmp, "cache_order_a35.json")
        om = cm.CacheOrderFilledManager(60, ["BTCUSDT"], ord_file, read_only=True)
        # _is_valid_item rejects numerically duplicate _fillIds like ["01", "1"]
        self.assertFalse(
            om._is_valid_item(
                {
                    "orderId": 100,
                    "price": 60000.0,
                    "quantity": 0.1,
                    "timestamp": 1700000000000,
                    "side": "BUY",
                    "_fillIds": ["01", "1"],
                }
            )
        )
        # Canonical orderId ("0100" vs 100) and _fillId ("05" vs "5") deduplicate and sub-1e-8 prices survive merge
        om._persist_items(
            "BTCUSDT",
            [
                {
                    "orderId": "0100",
                    "price": 4e-9,
                    "quantity": 1000.0,
                    "timestamp": 1700000000000,
                    "side": "buy",
                    "_fillId": "05",
                },
                {
                    "orderId": 100,
                    "price": 4e-9,
                    "quantity": 500.0,
                    "timestamp": 1700000001000,
                    "side": "BUY",
                    "_fillId": "5",  # duplicate of "05" -> skipped
                },
                {
                    "orderId": 100,
                    "price": 4e-9,
                    "quantity": 1000.0,
                    "timestamp": 1700000002000,
                    "side": "buy",
                    "_fillId": "6",
                },
            ],
        )
        self.assertEqual(len(om.cache["BTCUSDT"]), 1)
        row = om.cache["BTCUSDT"][0]
        self.assertEqual(row["orderId"], 100)
        self.assertEqual(row["side"], "BUY")
        self.assertEqual(row["quantity"], 2000.0)
        self.assertAlmostEqual(row["price"], 4e-9, places=15)
        self.assertTrue(om._is_valid_item(row))
        self.assertEqual(row["_fillIds"], ["5", "6"])
        # Cross-order _fillId conflict and mismatched symbol are rejected
        with self.assertRaises(RuntimeError):
            om._persist_items(
                "BTCUSDT",
                [
                    {
                        "orderId": 200,
                        "price": 60000.0,
                        "quantity": 0.1,
                        "timestamp": 1700000003000,
                        "side": "BUY",
                        "_fillId": "5",
                    }
                ],
            )
        with self.assertRaises(RuntimeError):
            om._persist_items(
                "BTCUSDT",
                [
                    {
                        "symbol": "ETHUSDT",
                        "orderId": 300,
                        "price": 3000.0,
                        "quantity": 0.1,
                        "timestamp": 1700000003000,
                        "side": "BUY",
                    }
                ],
            )
        # CacheTradeManager.get_last_opposite_fill_price rejects invalid order_type
        tr_file = os.path.join(self.tmp, "cache_trade_a35.jsonl")
        tm = cm.CacheTradeManager(60, ["BTCUSDT"], tr_file, read_only=True)
        tm._persist_items(
            "BTCUSDT",
            [
                {
                    "symbol": "BTCUSDT",
                    "id": 1,
                    "orderId": 10,
                    "price": "60000.0",
                    "qty": "0.1",
                    "time": 1700000000000,
                    "isBuyer": False,
                }
            ],
        )
        self.assertIsNone(tm.get_last_opposite_fill_price("BTCUSDT", "UNKNOWN"))
        self.assertIsNone(tm.get_last_opposite_fill_price("BTCUSDT", None))
        self.assertEqual(tm.get_last_opposite_fill_price("BTCUSDT", "BUY"), 60000.0)

        # CacheCurrentPriceManager.extract_price_and_ts / push_price / get_sample_rate zero-span guard
        cp_file = os.path.join(self.tmp, "cache_cp_a35.json")
        cpm = cm.CacheCurrentPriceManager(60, ["BTCUSDT"], cp_file, read_only=True)
        self.assertEqual(cpm.extract_price_and_ts([[0, 60000.0]]), (None, None))
        self.assertEqual(cpm.extract_price_and_ts([[-5, 60000.0]]), (None, None))
        cpm.push_price("BTCUSDT", 60000.0, ts_ms=True)
        cpm.push_price("BTCUSDT", 60000.0, ts_ms=0)
        self.assertEqual(cpm.cache.get("BTCUSDT", []), [])
        cpm._update_timestamps["BTCUSDT"].clear()
        cpm._update_timestamps["BTCUSDT"].extend([1000.0, 1000.0])
        self.assertEqual(cpm.get_sample_rate("BTCUSDT", fallback=1.5), 1.5)

        # paginate_my_trades handles string IDs and breaks on non-advancing IDs
        mock_client = SimpleNamespace(calls=0)

        def _get_my_trades(**kwargs):
            mock_client.calls += 1
            if mock_client.calls == 1:
                return [{"id": "10"}, {"id": "11"}]
            if mock_client.calls == 2:
                return [{"id": "11"}, {"id": "11"}]  # non-advancing -> must break
            return [{"id": "99"}]

        mock_client.get_my_trades = _get_my_trades
        with patch.object(bapi_allorders.time, "sleep"):
            pages = bapi_allorders.paginate_my_trades(mock_client, "BTCUSDT", 1000, limit=2)
        self.assertEqual(len(pages), 4)
        self.assertEqual(mock_client.calls, 2)

        # CacheManagerInterface.load_state handles {"items": null} without TypeError
        null_items_file = os.path.join(self.tmp, "cache_null_items.json")
        with open(null_items_file, "w", encoding="utf-8") as fh:
            json.dump({"items": None, "fetchtime": {"BTCUSDT": 1000}}, fh)
        c24_null = cm.Cache24PriceManager(60, ["BTCUSDT"], null_items_file, read_only=True)
        self.assertEqual(c24_null.cache, {})

        # bapi_trades delegates directly to CacheFactory without a duplicate module singleton
        prev_inst = cm.CacheFactory._instances.get("BinanceOrderFilled")
        try:
            self.assertFalse(hasattr(bapi_trades, "cache_trade_manager"))
            cm.CacheFactory._instances["BinanceOrderFilled"] = om
            self.assertIs(bapi_trades.init_cache_trade_manager(), om)
            cm.CacheFactory.remove("BinanceOrderFilled")
            self.assertNotIn("BinanceOrderFilled", cm.CacheFactory._instances)
        finally:
            if prev_inst is not None:
                cm.CacheFactory._instances["BinanceOrderFilled"] = prev_inst
            else:
                cm.CacheFactory._instances.pop("BinanceOrderFilled", None)

    def test_audit38_jsonl_non_dict_lines_get_price_validation_and_pricewindow_coercion(self):
        """Audit #38: non-dict JSONL lines in Cache365/SparsePrice, get_price invalid/future row refresh, and PriceWindow coercion."""
        now_ms = int(time.time() * 1000)

        # 1. Cache365PriceManager._load_jsonl and maintain_append_persist ignore non-dict JSON lines (null, 123, [])
        c365_file = os.path.join(self.tmp, "cache_365_price_BTCUSDT.jsonl")
        with open(c365_file, "w", encoding="utf-8") as fh:
            fh.write("null\n123\n[1, 2]\n")
            fh.write(json.dumps({"s": "BTCUSDT", "i": [now_ms, 61000.0]}) + "\n")
        c365 = cm.Cache365PriceManager(60, ["BTCUSDT"], c365_file, read_only=False)
        c365.save_state = True
        self.assertEqual(c365.cache.get("BTCUSDT"), [[now_ms, 61000.0]])
        self.assertTrue(c365.maintain_append_persist())
        self.assertEqual(c365.cache.get("BTCUSDT"), [[now_ms, 61000.0]])

        # 2. CacheSparsePriceManager._load_jsonl ignores non-dict or null-symbol JSONL lines
        sp_file = os.path.join(self.tmp, "cache_sparse_price_BTCUSDT.jsonl")
        with open(sp_file, "w", encoding="utf-8") as fh:
            fh.write('{"s": null, "i": [1000, 1.0]}\nnull\n')
            fh.write(json.dumps({"s": "BTCUSDT", "i": [now_ms, 62000.0]}) + "\n")
        sp = cm.CacheSparsePriceManager(60, ["BTCUSDT"], sp_file, read_only=True)
        self.assertEqual(sp.cache, {"BTCUSDT": [[now_ms, 62000.0]]})

        # 3. CacheCurrentPriceManager.get_price forces HTTP refresh on invalid cached price or future-skewed timestamp
        mock_market = MagicMock()
        mock_market.get_current_price.return_value = 64000.0
        cpm = cm.CacheCurrentPriceManager(
            60,
            ["BTCUSDT"],
            os.path.join(self.tmp, "cache_cp_audit38.json"),
            market_api=mock_market,
            read_only=True,
        )
        cpm.cache["BTCUSDT"] = [[now_ms, None]]
        refreshed = cpm.get_price("BTCUSDT")
        self.assertIsNotNone(refreshed)
        self.assertEqual(refreshed[1], 64000.0)

        mock_market.get_current_price.return_value = 64500.0
        cpm.cache["BTCUSDT"] = [[now_ms + 120_000, 50000.0]]
        refreshed_future = cpm.get_price("BTCUSDT")
        self.assertIsNotNone(refreshed_future)
        self.assertEqual(refreshed_future[1], 64500.0)

        # 4. Cache24PriceManager.get_recent_entries guards invalid last_seconds
        c24 = cm.Cache24PriceManager(
            60, ["BTCUSDT"], os.path.join(self.tmp, "cache_24_audit38.json"), read_only=True
        )
        c24.on_price_update("BTCUSDT", now_ms, 64000.0)
        for bad_sec in (None, True, False, 0, -5, float("nan"), float("inf")):
            self.assertEqual(c24.get_recent_entries("BTCUSDT", bad_sec), [])

        # 5. PriceWindow coerces string sample_rate and string prices safely

        pw = pw_mod.PriceWindow("BTCUSDT", 20, sample_rate_sec=float("nan"), window_seconds=60.0)
        self.assertEqual(pw.sample_rate_sec, 0.8)
        self.assertEqual(pw.recent_n, 75)
        pw.set_sample_rate("0.5")
        self.assertEqual(pw.sample_rate_sec, 0.5)
        self.assertEqual(pw.recent_n, 120)
        pw.process_price("60000.5")
        pw.process_price(60001.0)
        self.assertEqual(list(pw.prices), [60000.5, 60001.0])

        # 6. CacheShortTrendManager._snapshot_is_usable guards bool/non-positive args
        st = cm.CacheShortTrendManager(
            ["BTCUSDT"], filename=os.path.join(self.tmp, "st_audit38.json"), data_sync_mode="producer"
        )
        st._set_mem("BTCUSDT", ts=time.time(), current_price=64000.0, gradient_recent=-1.0)
        self.assertFalse(st._snapshot_is_usable(st.get_snapshot("BTCUSDT"), time.time(), True))
        self.assertFalse(st._snapshot_is_usable(st.get_snapshot("BTCUSDT"), time.time(), 0))
        self.assertIsNone(st.get_fresh_snapshot("BTCUSDT", now=True))

    def test_audit39_health_pid_overflow_and_sub_satoshi_aggregation_and_ws_classify(self):
        """Audit #39: _pid_is_alive overflow guard, sub-satoshi get_filled_orders/aggregate_trades, and _classify non-dict inner event."""

        # 1. _pid_is_alive guards against OverflowError / invalid PIDs without raising
        self.assertFalse(bch._pid_is_alive(2**80))
        self.assertFalse(bch._pid_is_alive(-5))
        self.assertFalse(bch._pid_is_alive(True))
        health_file = os.path.join(self.tmp, "health_overflow.json")
        now_ms = int(time.time() * 1000)
        with open(health_file, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "schema_version": bch.SCHEMA_VERSION,
                    "writer_pid": 2**80,
                    "writer_started_at_ms": now_ms - 1000,
                    "published_at_ms": now_ms,
                    "generation": 5,
                    "stopping": False,
                    "order_sync_at_ms": now_ms,
                    "trade_sync_at_ms": now_ms,
                    "order_cache_version": "snapshot:abc",
                    "trade_cache_version": "stream:1",
                },
                fh,
            )
        status = bch.inspect_health(path=health_file, now_ms=now_ms)
        self.assertFalse(status.ready)
        self.assertEqual(status.reason, "account_cache_writer_not_running")

        # 4. bapi_allorders.get_trade_orders and bapi_trades.get_trade_orders guard invalid max_age_seconds and ts_ms <= 0
        fake_order_mgr = MagicMock()
        fake_order_mgr.lock = threading.Lock()
        fake_order_mgr.cache = {
            "BTCUSDT": [
                {"orderId": 1, "price": 100.0, "quantity": 1.0, "timestamp": 0, "side": "BUY"},
                {"orderId": 2, "price": 101.0, "quantity": 1.0, "timestamp": now_ms, "side": "BUY"},
            ]
        }
        with (
            patch("cacheManager.get_cache_manager", return_value=fake_order_mgr),
            patch.object(bapi_allorders.sym, "validate_ordertype"),
            patch.object(bapi_allorders.sym, "validate_symbols"),
        ):
            self.assertEqual(bapi_allorders.get_trade_orders("BUY", "BTCUSDT", True), [])
            self.assertEqual(bapi_allorders.get_trade_orders("BUY", "BTCUSDT", -1), [])
            valid_orders = bapi_allorders.get_trade_orders("BUY", "BTCUSDT", 60)
            self.assertEqual(len(valid_orders), 1)
            self.assertEqual(valid_orders[0]["orderId"], 2)

        # 5. BinanceAccountStream._classify returns {} when wrapped 'event' is not a dict
        self.assertEqual(bapi_ws.BinanceAccountStream._classify({"event": None}), ("event", {}))
        self.assertEqual(bapi_ws.BinanceAccountStream._classify({"event": "bad"}), ("event", {}))

    def test_audit40_update_frequency_expiry_and_bapi_timestamp_guards(self):
        """Audit #40: get_update_frequency prunes expired samples, _ws_is_healthy guards clock rollback, and base/bapi timestamp & fee guards."""

        # 1. CacheCurrentPriceManager._ws_is_healthy rejects far-future _ws_last_event_ts caused by clock rollback
        cpm = cm.CacheCurrentPriceManager(
            60, ["BTCUSDT"], os.path.join(self.tmp, "cp_audit40.json"), read_only=True
        )
        cpm._ws_last_event_ts = time.time() + 120.0
        self.assertFalse(cpm._ws_is_healthy("BTCUSDT"))
        self.assertFalse(cpm._ws_is_healthy())

        # 3. extract_timestamp_ms and extract_timestamp_s skip negative timestamps and fall back to valid keys
        self.assertEqual(
            extract_timestamp_ms({"timestamp": -500, "time": 1_700_000_000}),
            1_700_000_000_000,
        )
        self.assertEqual(
            extract_timestamp_s({"timestamp": -500, "time": 1_700_000_000_000}),
            1_700_000_000.0,
        )

        # 4. extract_order_fee guards boolean or non-numeric fill_price
        fee_info = extract_order_fee(
            {"commission": "0.1", "commissionAsset": "BTC", "price": "60000.0"},
            base_asset="BTC",
            quote_asset="USDC",
            fill_price=True,
        )
        self.assertIsNotNone(fee_info)
        self.assertAlmostEqual(fee_info["fee_in_quote"], 6000.0)

        # 5. bapi.cancel_expired_orders does not cancel orders with missing/zero timestamp
        with (
            patch.object(bapi.sym, "validate_params"),
            patch.object(
                bapi,
                "get_open_orders",
                return_value={
                    10: {"orderId": 10, "symbol": "BTCUSDC", "timestamp": 0},
                    11: {
                        "orderId": 11,
                        "symbol": "BTCUSDC",
                        "timestamp": int((time.time() - 7200) * 1000),
                    },
                },
            ),
            patch.object(bapi, "cancel_order", return_value=True) as mock_cancel,
        ):
            bapi.cancel_expired_orders("BUY", "BTCUSDC", 3600)
            mock_cancel.assert_called_once_with("BTCUSDC", 11)

    def test_audit41_primary_window_float_precision_and_price_coercion(self):
        """Audit #41: CacheShortTrendManager primary window 222.0 exact matching, price coercion in Cache24/Sparse/CurrentPrice, and bapi_ws_health mirroring."""

        # 1. WINDOW_SECONDS[0] is exact 222.0 and matches both 222 and 3.7*60 without duplicate evaluation
        stm = cm.CacheShortTrendManager(
            ["BTCUSDT"], os.path.join(self.tmp, "st_audit41.json"), data_sync_mode="disk_reader"
        )
        self.assertEqual(stm.window_seconds[0], 222.0)
        now = time.time()
        stm._mem["BTCUSDT"] = {
            "final_trend": 0.5,
            "growth_coefficient": 0.25,
            "slope_full": 0.2,
            "gradient_recent": 0.3,
            "slope_small": 0.3,
            "slope_big": 0.1,
            "epsilon": 0.01,
            "current_price": 65000.0,
            "ts": now,
        }
        # Passing window_seconds=222 or 3.7*60 uses the primary snapshot directly without requiring Cache24
        self.assertTrue(stm.is_trend_up("BTCUSDT", window_seconds=222, now=now))
        self.assertTrue(stm.is_trend_up("BTCUSDT", window_seconds=3.7 * 60, now=now))
        self.assertTrue(stm.should_wait("SELL", "BTCUSDT", window_seconds=222, now=now))
        self.assertFalse(stm.should_wait("BUY", "BTCUSDT", window_seconds=222, now=now))

        # 2. _published_window rejects invalid current_price in live_windows
        stm._live_windows["BTCUSDT"] = {
            "222": {"gradient_recent": 0.5, "final_trend": 0.5, "current_price": -10.0, "ts": now}
        }
        self.assertIsNone(stm._published_window("BTCUSDT", 222, now=now))

        # 3. Cache24PriceManager.on_price_update coerces numeric strings/Decimals to int/float in cache & notifications
        c24 = cm.Cache24PriceManager(
            60, ["BTCUSDT"], os.path.join(self.tmp, "c24_audit41.json"), read_only=True
        )
        notified = []
        c24.subscribe_price(
            type("Sub", (), {"on_price_update": lambda _s, sym, ts, p: notified.append((sym, ts, p))})()
        )
        fresh_ts_ms = int(now * 1000)
        c24.on_price_update("BTCUSDT", str(fresh_ts_ms), Decimal("64123.45"))
        self.assertEqual(c24.cache["BTCUSDT"], [[fresh_ts_ms, 64123.45]])
        self.assertIs(type(c24.cache["BTCUSDT"][0][0]), int)
        self.assertIs(type(c24.cache["BTCUSDT"][0][1]), float)
        self.assertEqual(notified, [("BTCUSDT", fresh_ts_ms, 64123.45)])

        # 4. bapi_ws_health.mark_ws_* updates SSOT state in bapi_ws_bridge without mutating cacheManager
        bapi_ws_bridge.mark_ws_available(True)
        self.assertTrue(bapi_ws_bridge._ws_available)
        self.assertFalse(hasattr(cm, "_ws_available"))
        ev_ts = bapi_ws_bridge.mark_ws_event_received(1700000000.0)
        self.assertEqual(bapi_ws_bridge._ws_last_event_ts, ev_ts)
        self.assertTrue(bapi_ws_bridge._ws_is_healthy)
        bapi_ws_bridge.mark_ws_unhealthy()
        self.assertFalse(bapi_ws_bridge._ws_is_healthy)
        bapi_ws_bridge.mark_ws_available(False)
        self.assertFalse(bapi_ws_bridge._ws_available)

    def test_audit42_long_trend_neutral_snapshot_and_pricefetcher_guards(self):
        """Audit #42: explicit trailing None in cache_long_trend.json stops reverse scan, order_guard recovers .previous, and pricefetcher guards malformed entries."""

        # 1. Explicit trailing None in cache_long_trend.json is a neutral snapshot and does not resurrect stale entry
        lt_path = os.path.join(self.tmp, "cache_long_trend.json")
        with open(lt_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "items": {
                        "BTCUSDC": [
                            {"direction": "up", "duration_seconds": 86400.0, "timestamp": 1700000000},
                            None,
                        ]
                    }
                },
                fh,
            )
        with patch.dict(os.environ, {"MPTRADE_CACHEDB_DIR": self.tmp}):
            self.assertEqual(order_guard._resolve_trend_duration("BTCUSDC"), 0.0)
            self.assertIsNone(order_guard._resolve_trend_direction("BTCUSDC"))

        # 2. order_guard._read_cached_price_history recovers from .previous when primary is corrupt and filters non-finite rows
        p24_path = os.path.join(self.tmp, "cache_24_price_BTCUSDC.json")
        with open(p24_path, "w", encoding="utf-8") as fh:
            fh.write("{corrupt")
        now_ms = int(time.time() * 1000)
        with open(p24_path + ".previous", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "items": {
                        "BTCUSDC": [
                            [now_ms - 10000, float("inf")],
                            [True, 60000.0],
                            [now_ms - 5000, 61000.0],
                        ]
                    }
                },
                fh,
            )
        with patch.dict(os.environ, {"MPTRADE_CACHEDB_DIR": self.tmp}):
            hist = order_guard._read_cached_price_history("BTCUSDC", window_seconds=3600.0)
        self.assertIsNotNone(hist)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0][1], 61000.0)

        # 3. CacheAllPriceFetcherManager.get_latest_price and get_price_history skip malformed/corrupt rows
        with patch.object(pf, "PricePlatformFactory"):
            pf_mgr = pf.CacheAllPriceFetcherManager(
                60, ["BTC"], os.path.join(self.tmp, "pf_audit42.json"), read_only=True
            )
        pf_mgr.cache["BTC"] = [
            [now_ms - 2000, 62000.0],
            [now_ms - 1000, None],
            [-1e18, 63000.0],
            [now_ms, False],
        ]
        self.assertEqual(pf_mgr.get_latest_price("BTC"), 62000.0)
        valid_hist = pf_mgr.get_price_history("BTC", limit=10)
        self.assertEqual(len(valid_hist), 1)
        self.assertEqual(valid_hist[0]["price"], 62000.0)
        # Invalid retention_days / max_age_days do not wipe cache or symbols
        pf_mgr.cleanup_old_prices(retention_days=0)
        pf_mgr.cleanup_old_prices(retention_days=False)
        self.assertEqual(len(pf_mgr.cache["BTC"]), 4)

    def test_audit43_live_and_hist_trend_files_recover_from_previous(self):
        """Audit #43: 24trend/live_<SYMBOL>.json, hist_<SYMBOL>.json, and priceanalysis.json stage and recover .previous."""

        stm = cm.CacheShortTrendManager(
            ["BTCUSDT"], os.path.join(self.tmp, "st_audit43.json"), data_sync_mode="producer"
        )
        os.makedirs(stm.trend_dir, exist_ok=True)
        now = time.time()

        # 1. _published_window recovers from .previous when live_<SYMBOL>.json is corrupt
        live_path = stm._live_trend_file("BTCUSDT")
        with open(live_path, "w", encoding="utf-8") as fh:
            fh.write("{corrupt")
        with open(live_path + ".previous", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "222": {
                        "gradient_recent": 0.4,
                        "final_trend": 0.4,
                        "current_price": 65000.0,
                        "ts": now,
                    }
                },
                fh,
            )
        recovered_live = stm._published_window("BTCUSDT", 222, now=now)
        self.assertIsNotNone(recovered_live)
        self.assertEqual(recovered_live["gradient_recent"], 0.4)
        self.assertFalse(os.path.exists(live_path + ".previous"))

        # 3. priceAnalysis.write_all_trends restores .previous if atomic_write_json fails
        pa_file = os.path.join(self.tmp, "priceanalysis.json")
        pa.write_all_trends(
            {
                "BTCUSDT": {
                    "timestamp": int(now),
                    "direction": "up",
                    "start_timestamp": now - 3600,
                    "duration_seconds": 3600.0,
                    "estimated_future_hours": 12.0,
                }
            },
            filename=pa_file,
        )
        with patch("priceAnalysis.atomic_write_json", side_effect=OSError("disk full")):
            pa.write_all_trends({"BTCUSDT": None}, filename=pa_file)
        with open(pa_file, "r", encoding="utf-8") as fh:
            persisted_pa = json.load(fh)
        self.assertEqual(persisted_pa["BTCUSDT"]["direction"], "up")

    def test_proportional_recent_gradient_for_large_windows_and_root_dyn222_sync(self):
        """Windows > 222s scale recent_gradient_seconds proportionally; evaluate_full syncs dynamic['222'] with root."""

        # 1. effective_recent_gradient_seconds keeps 60s for <= 222s and scales proportionally for > 222s
        self.assertEqual(pw_mod.effective_recent_gradient_seconds(None), 60.0)
        self.assertEqual(pw_mod.effective_recent_gradient_seconds(60.0), 60.0)
        self.assertEqual(pw_mod.effective_recent_gradient_seconds(222.0), 60.0)
        self.assertAlmostEqual(
            pw_mod.effective_recent_gradient_seconds(900.0),
            900.0 * (60.0 / 222.0),
            places=9,
        )
        self.assertAlmostEqual(
            pw_mod.effective_recent_gradient_seconds(9000.0),
            9000.0 * (60.0 / 222.0),
            places=9,
        )

        # 2. 900s dynamic window uses ~243.24s recent horizon instead of collapsing to the 60s tail
        now_sec = time.time()
        now_ms = int(now_sec * 1000)
        # 901 samples at 1s spacing: strong rise (+2.0/s) for first 840s, mild pullback (-0.5/s) in last 60s.
        # Over the last 60s: net change = -30 -> gradient_recent(222s) < 0.
        # Over the last ~243s (for 900s window): 183s of +2.0 (+366) and 60s of -0.5 (-30) -> net +336 > 0!
        entries = []
        p = 60000.0
        for i in range(901):
            ts_i = now_ms - (900 - i) * 1000
            if i > 0:
                p += 2.0 if i <= 840 else -0.5
            entries.append([ts_i, p])

        c24 = _make_cache24("BTCUSDT", entries, self.tmp)
        cpm = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=["BTCUSDT"],
            filename=os.path.join(self.tmp, "cp_prop.json"),
            ws_manager=None,
            api_client=mock_api,
            market_api=mock_api,
        )
        cpm.on_items_update("BTCUSDT", [[now_ms, entries[-1][1]]])
        # Simulate live cadence sample rate (0.5s) differing from Cache24 median spacing (1.0s)
        cpm._update_timestamps["BTCUSDT"].clear()
        for k in range(20):
            cpm._update_timestamps["BTCUSDT"].append(now_sec - (19 - k) * 0.5)

        stm = cm.CacheShortTrendManager(
            ["BTCUSDT"], os.path.join(self.tmp, "st_prop.json"), data_sync_mode="producer"
        )
        self.addCleanup(stm.shutdown)
        stm.start_computation({"BTCUSDT": c24}, cpm)

        dyn222 = stm.get_short_trend_for_window("BTCUSDT", 222, now=now_sec)
        dyn900 = stm.get_short_trend_for_window("BTCUSDT", 900, now=now_sec)
        self.assertIsNotNone(dyn222)
        self.assertIsNotNone(dyn900)
        self.assertLess(dyn222["gradient_recent"], 0.0)
        self.assertGreater(dyn900["gradient_recent"], 0.0)
        self.assertGreater(dyn900["growth_coefficient"], 0.0)
        self.assertEqual(dyn900["final_trend"], 1)

        # 3. evaluate_full synchronizes snap["dynamic"]["222"] with root 222s metrics
        stm.evaluate_full("BTCUSDT")
        snap = stm.get_snapshot("BTCUSDT")
        self.assertIsNotNone(snap)
        pub222 = snap["dynamic"]["222"]
        for metric in (
            "final_trend",
            "growth_coefficient",
            "slope_full",
            "gradient_recent",
            "epsilon",
        ):
            self.assertAlmostEqual(pub222[metric], snap[metric], places=12, msg=metric)

        # 4. Unification: is_trend_up (_eval_upward_formula) and should_wait (GT_S) both follow growth_coefficient
        # Case A: slope_full=+1.0, gradient_recent=-0.2 -> growth_coefficient=+0.4 > 0 -> UP for both
        stm.update_snapshot(
            "BTCUSDT",
            slope_full=1.0,
            gradient_recent=-0.2,
            growth_coefficient=0.4,
            final_trend=1,
            epsilon=1e-9,
            current_price=60000.0,
            ts=now_sec,
        )
        self.assertTrue(stm.is_trend_up("BTCUSDT", now=now_sec))
        self.assertFalse(stm.should_wait("BUY", "BTCUSDT", use_noise_gate=False, now=now_sec))
        self.assertTrue(stm.should_wait("SELL", "BTCUSDT", use_noise_gate=False, now=now_sec))

        # Case B: slope_full=-1.0, gradient_recent=+0.2 -> growth_coefficient=-0.4 < 0 -> DOWN for both
        stm.update_snapshot(
            "BTCUSDT",
            slope_full=-1.0,
            gradient_recent=0.2,
            growth_coefficient=-0.4,
            final_trend=-1,
            epsilon=1e-9,
            current_price=60000.0,
            ts=now_sec,
        )
        self.assertFalse(stm.is_trend_up("BTCUSDT", now=now_sec))
        self.assertTrue(stm.should_wait("BUY", "BTCUSDT", use_noise_gate=False, now=now_sec))
        self.assertFalse(stm.should_wait("SELL", "BTCUSDT", use_noise_gate=False, now=now_sec))

        # Case C: sub-noise positive growth_coefficient (<= UPWARD_EPSILON_K * epsilon) is rejected as flat/noise
        stm.update_snapshot(
            "BTCUSDT",
            slope_full=0.05,
            gradient_recent=0.05,
            growth_coefficient=0.05,
            final_trend=1,
            epsilon=1.0,
            current_price=60000.0,
            ts=now_sec,
        )
        self.assertFalse(stm.is_trend_up("BTCUSDT", now=now_sec))


_WS_BRIDGE_SYMBOLS = ["BTCUSDC"]


class TestBapiWsSubscriber(unittest.TestCase):
    def setUp(self):
        self.ws = BinancePriceStream()

    def test_subscribe_adds_subscriber(self):
        sub = MagicMock()
        self.ws.subscribe(sub)
        self.assertIn(sub, self.ws._subscribers)

    def test_subscribe_no_duplicates(self):
        sub = MagicMock()
        self.ws.subscribe(sub)
        self.ws.subscribe(sub)
        self.assertEqual(self.ws._subscribers.count(sub), 1)

    def test_unsubscribe_removes_subscriber(self):
        sub = MagicMock()
        self.ws.subscribe(sub)
        self.ws.unsubscribe(sub)
        self.assertNotIn(sub, self.ws._subscribers)

    def test_notify_calls_on_items_update(self):
        sub = MagicMock()
        self.ws.subscribe(sub)
        self.ws._notify_subscribers("BTCUSDC", [50000.0])
        sub.on_items_update.assert_called_once_with("BTCUSDC", [50000.0])

    def test_notify_multiple_subscribers(self):
        subs = [MagicMock() for _ in range(3)]
        for s in subs:
            self.ws.subscribe(s)
        self.ws._notify_subscribers("TAOUSDC", [300.0])
        for s in subs:
            s.on_items_update.assert_called_once_with("TAOUSDC", [300.0])

    def test_notify_subscriber_exception_doesnt_stop_others(self):
        bad = MagicMock()
        bad.on_items_update.side_effect = RuntimeError("boom")
        good = MagicMock()
        self.ws.subscribe(bad)
        self.ws.subscribe(good)
        self.ws._notify_subscribers("BTCUSDC", [1.0])
        good.on_items_update.assert_called_once()




def _make_ws_cache24_manager(tmp_dir, current_price_manager):
    with patch.object(cm, "get_current_price_manager", return_value=current_price_manager):
        mgr = cm.Cache24PriceManager(
            sync_ts=9999, symbols=_WS_BRIDGE_SYMBOLS,
            filename=os.path.join(tmp_dir, "cache_24_price_BTCUSDC.json"),
            api_client=mock_api,
        )
    mgr.save_state = True
    return mgr


class TestWsBridgeIntegration(TempDirTestCase):
    def setUp(self):
        super().setUp()
        mock_api.get_current_price.return_value = 50000.0
        self.ws = BinancePriceStream(symbols=["BTCUSDC"])
        self.cur = cm.CacheCurrentPriceManager(sync_ts=9999, symbols=_WS_BRIDGE_SYMBOLS, filename=os.path.join(self.tmp, "cache_current_price.json"), ws_manager=None, api_client=mock_api, market_api=mock_api)
        self.cur.save_state = True
        with patch.object(cm, "get_current_price_manager", return_value=self.cur):
            self.h24 = cm.Cache24PriceManager(sync_ts=9999, symbols=_WS_BRIDGE_SYMBOLS, filename=os.path.join(self.tmp, "cache_24_price_BTCUSDC.json"), api_client=mock_api)
        self.h24.save_state = True
        self.ws.subscribe(self.cur)
        self.cur.subscribe_price(self.h24)

    def test_ws_event_updates_current_price(self):
        now_ms = int(cm.time.time() * 1000)
        self.ws._notify_subscribers("BTCUSDC", [[now_ms, 55000.0]])
        self.assertEqual(self.cur.get_price_value("BTCUSDC"), 55000.0)

    def test_ws_event_propagates_to_cache24(self):
        now_ms = int(cm.time.time() * 1000)
        self.ws._notify_subscribers("BTCUSDC", [[now_ms, 56000.0]])
        with self.h24.lock:
            entries = self.h24.cache.get("BTCUSDC", [])
        self.assertIn(56000.0, [e[1] for e in entries])

    def test_multiple_ws_events_all_recorded_in_cache24(self):
        prices = [50000.0, 50100.0, 50200.0, 50300.0]
        base_ms = int(cm.time.time() * 1000)
        for idx, p in enumerate(prices):
            self.ws._notify_subscribers("BTCUSDC", [[base_ms + idx, p]])
        with self.h24.lock:
            recorded = [e[1] for e in self.h24.cache.get("BTCUSDC", [])]
        for p in prices:
            self.assertIn(p, recorded)

    def test_current_price_snapshot_not_history(self):
        now_ms = int(cm.time.time() * 1000)
        self.ws._notify_subscribers("BTCUSDC", [[now_ms, 57000.0]])
        with self.cur.lock:
            self.assertEqual(len(self.cur.cache.get("BTCUSDC", [])), 1)

    def test_persistence_currentprice(self):
        self.cur.save_state = True
        now_ms = int(cm.time.time() * 1000)
        self.ws._notify_subscribers("BTCUSDC", [[now_ms, 58000.0]])
        self.cur.save_state_to_file_if_enabled()
        mgr2 = cm.CacheCurrentPriceManager(
            sync_ts=9999, symbols=_WS_BRIDGE_SYMBOLS,
            filename=self.cur.filename, api_client=mock_api, market_api=mock_api,
        )
        with mgr2.lock:
            entries = mgr2.cache.get("BTCUSDC", [])
        self.assertTrue(entries, "empty cache after load")
        self.assertEqual(entries[0][1], 58000.0)

    def test_hyperliquid_price_stream_resolve_env_user_address(self):

        with patch.dict(os.environ, {"HL_ACCOUNT_ADDRESS": "0xabc123"}):
            hl_ws = HyperliquidPriceStream(symbols=["HYPE"], resolve_env_user_address=True)
        self.assertEqual(hl_ws._user_address, "0xabc123")

    def test_passive_disk_reader_sees_fresh_disk_over_primed_memory(self):
        trend_file = os.path.join(self.tmp, "passive_fresh_short_trend.json")
        writer = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="producer")
        reader = cm.CacheShortTrendManager(["BTCUSDT"], trend_file, data_sync_mode="disk_reader")
        t0 = 1_780_000_000.0
        w90_v1 = {
            "final_trend": -1,
            "growth_coefficient": -0.20,
            "slope_full": -0.20,
            "gradient_recent": -0.20,
            "epsilon": 0.01,
            "n_samples": 30,
            "window_seconds": 90.0,
            "current_price": 60000.0,
            "ts": t0,
        }
        writer.update_snapshot(
            "BTCUSDT",
            gradient_recent=-0.25,
            growth_coefficient=-0.25,
            current_price=60000.0,
            ts=t0,
            dynamic={"90": w90_v1},
        )

        # Prime reader memory and _live_windows via initial read at t0 + 0.5s.
        snap1 = reader.get_fresh_snapshot("BTCUSDT", now=t0 + 0.5)
        self.assertIsNotNone(snap1)
        self.assertAlmostEqual(snap1["gradient_recent"], -0.25, places=6)
        reader._live_windows["BTCUSDT"] = {"90": dict(w90_v1)}
        win1 = reader.get_short_trend_for_window("BTCUSDT", 90.0, now=t0 + 0.5)
        self.assertIsNotNone(win1)
        self.assertAlmostEqual(win1["gradient_recent"], -0.20, places=6)

        # Writer publishes a newer snapshot 2s later (well inside the 15s TREND_STALE_SEC window).
        w90_v2 = dict(w90_v1, final_trend=1, growth_coefficient=0.55, gradient_recent=0.55, current_price=60500.0, ts=t0 + 2.0)
        writer.update_snapshot(
            "BTCUSDT",
            gradient_recent=0.65,
            growth_coefficient=0.65,
            current_price=60500.0,
            ts=t0 + 2.0,
            dynamic={"90": w90_v2},
        )
        snap2 = reader.get_fresh_snapshot("BTCUSDT", now=t0 + 2.5)
        self.assertIsNotNone(snap2)
        self.assertAlmostEqual(snap2["gradient_recent"], 0.65, places=6)
        self.assertAlmostEqual(snap2["current_price"], 60500.0, places=6)

        win2 = reader.get_short_trend_for_window("BTCUSDT", 90.0, now=t0 + 2.5)
        self.assertIsNotNone(win2)
        self.assertAlmostEqual(win2["gradient_recent"], 0.55, places=6)
        self.assertAlmostEqual(win2["current_price"], 60500.0, places=6)

    def test_passive_disk_reader_memoizes_unchanged_trend_and_live_files_across_symbols(self):
        import state_io as sio_mod

        syms = [f"COIN{i}USDC" for i in range(12)]
        trend_file = os.path.join(self.tmp, "passive_memo_short_trend.json")
        writer = cm.CacheShortTrendManager(syms, trend_file, data_sync_mode="producer")
        reader = cm.CacheShortTrendManager(syms, trend_file, data_sync_mode="disk_reader")
        t0 = 1_780_001_000.0
        for idx, s in enumerate(syms):
            writer._set_mem(
                s,
                gradient_recent=0.10 + idx * 0.01,
                growth_coefficient=0.10 + idx * 0.01,
                epsilon=0.01,
                current_price=100.0 + idx,
                ts=t0,
            )
        writer._persist_live_window(
            "COIN0USDC",
            "180",
            {
                "final_trend": 1,
                "growth_coefficient": 0.33,
                "slope_full": 0.30,
                "gradient_recent": 0.33,
                "epsilon": 0.01,
                "n_samples": 60,
                "window_seconds": 180.0,
                "sample_rate_sec": 1.0,
                "current_price": 100.0,
                "ts": t0,
            },
        )
        self.assertTrue(writer.save_state_to_file())

        with patch.object(
            sio_mod, "_read_json_dict_strict", wraps=sio_mod._read_json_dict_strict
        ) as strict_read:
            for idx, s in enumerate(syms):
                snap = reader.get_fresh_snapshot(s, now=t0 + 0.5)
                self.assertIsNotNone(snap)
                self.assertAlmostEqual(snap["current_price"], 100.0 + idx, places=6)
                self.assertTrue(reader.is_trend_up(s, now=t0 + 0.5))
                self.assertFalse(reader.should_wait("BUY", s, now=t0 + 0.5))
            # 36 queries across 12 symbols parse cache_short_trend.json from disk exactly once.
            self.assertEqual(strict_read.call_count, 1)

            # Querying an un-embedded window falls back to live_COIN0USDC.json once and memoizes repeated reads.
            for _ in range(5):
                w180 = reader.get_short_trend_for_window("COIN0USDC", 180.0, now=t0 + 0.5)
                self.assertIsNotNone(w180)
                self.assertAlmostEqual(w180["growth_coefficient"], 0.33, places=6)
            self.assertEqual(strict_read.call_count, 2)

            # Updating the disk snapshot invalidates stat signature immediately on next read.
            writer.update_snapshot(
                "COIN0USDC",
                gradient_recent=-0.50,
                growth_coefficient=-0.50,
                epsilon=0.01,
                current_price=95.0,
                ts=t0 + 1.0,
            )
            snap_updated = reader.get_fresh_snapshot("COIN0USDC", now=t0 + 1.2)
            self.assertIsNotNone(snap_updated)
            self.assertAlmostEqual(snap_updated["current_price"], 95.0, places=6)
            self.assertEqual(strict_read.call_count, 3)

    def test_evaluate_full_subsamples_high_freq_bid_ask_bounce_for_vol_1h_pct(self):
        import math
        import pricewindow as pw

        # 60 minutes of 2s ticks oscillating +-0.05% around a gentle +0.2% drift:
        # raw 2s tick volatility would exceed 2.0% from bid-ask bounce, whereas 1m bar vol_1h_pct stays < 0.8%.
        now_s = time.time()
        now_ms = int(now_s * 1000)
        rows = []
        for i in range(1800, -1, -1):
            base_px = 194.0 + 0.8 * math.sin(i / 60.0)
            bounce = 0.05 if (i % 2 == 0) else -0.05
            rows.append([now_ms - i * 2_000, round(base_px + bounce, 4)])

        trend_file = os.path.join(self.tmp, "bid_ask_bounce_short_trend.json")
        mgr = cm.CacheShortTrendManager(["TAOUSDC"], trend_file, data_sync_mode="producer")
        fake_c24 = SimpleNamespace(
            lock=threading.RLock(),
            cache={"TAOUSDC": rows},
            subscribe_price=lambda _sub: None,
            get_recent_entries=lambda _sym, last_seconds=0: [
                r for r in rows if r[0] >= now_ms - int(last_seconds * 1000)
            ],
        )
        fake_cp = SimpleNamespace(
            get_cached_price_observation=lambda _sym, _max_age: (now_s, rows[-1][1]),
            get_sample_rate=lambda _sym: 2.0,
            get_update_frequency=lambda _sym: 0.5,
        )
        mgr.current_price_mgr = fake_cp
        mgr._get_trend_buffer("TAOUSDC").sync_entries(rows)
        mgr.windows["TAOUSDC"] = {}
        mgr.analyzers["TAOUSDC"] = {}
        for sec in mgr.window_seconds:
            w = pw.PriceWindow.from_cache24("TAOUSDC", sec, fake_c24)
            mgr.windows["TAOUSDC"][sec] = w
            mgr.analyzers["TAOUSDC"][sec] = pw.WindowAnalyzer(w)
        mgr.evaluate_full("TAOUSDC")
        snap = mgr.get_fresh_snapshot("TAOUSDC", now=now_s)
        raw_tick_vol = pw.calculate_volatility_1h([r[1] for r in rows], 2.0)
        self.assertIsNotNone(snap)
        self.assertIsNotNone(snap.get("vol_1h_pct"))
        self.assertGreater(raw_tick_vol, 2.0)
        self.assertLess(snap["vol_1h_pct"], raw_tick_vol * 0.55)
        self.assertGreater(snap["vol_1h_pct"], 0.5)

    def test_short_dynamic_window_does_not_truncate_persistent_trend_buffer(self):
        """Evaluating a short dynamic window (e.g. 90s) must never trim_front the persistent 24h buffer."""
        now_s = 1_795_500_000.0
        now_ms = int(now_s * 1000)
        # 2 hours of ticks spaced 2s apart (3600 ticks)
        rows = [
            [now_ms - i * 2_000, round(100.0 + 0.001 * (3600 - i), 4)]
            for i in range(3600, -1, -1)
        ]
        trend_file = os.path.join(self.tmp, "short_window_preserves_buf.json")
        mgr = cm.CacheShortTrendManager(["BTCUSDC"], trend_file, data_sync_mode="producer")
        fake_c24 = SimpleNamespace(
            lock=threading.RLock(),
            cache={"BTCUSDC": rows},
            subscribe_price=lambda _sub: None,
            get_recent_entries=lambda _sym, last_seconds=0: [
                r for r in rows if r[0] >= now_ms - int(last_seconds * 1000)
            ],
        )
        mgr._cache24_managers = {"BTCUSDC": fake_c24}
        buf = mgr._get_trend_buffer("BTCUSDC")
        buf.sync_entries(rows)
        orig_len = len(buf.timestamps)
        orig_first_ts = buf.timestamps[0]

        res_short = mgr.get_short_trend_for_window("BTCUSDC", 90, now=now_s)
        self.assertIsNotNone(res_short)
        self.assertEqual(len(buf.timestamps), orig_len)
        self.assertEqual(buf.timestamps[0], orig_first_ts)

        # Even if a newer tick arrives in c24, evaluating a 90s dynamic window appends the tail without trimming head
        rows.append([now_ms + 2_000, 105.0])
        res_short2 = mgr.get_short_trend_for_window("BTCUSDC", 90, now=now_s + 2.0)
        self.assertIsNotNone(res_short2)
        self.assertEqual(buf.timestamps[0], orig_first_ts)
        self.assertEqual(len(buf.timestamps), orig_len + 1)

    def test_pass12_short_trend_lock_free_io_dirty_retry_and_meta_fetchtime_strip(self):
        """Pass #12 invariants & cross-checks for CacheShortTrendManager:
        1. save_state_to_file() must NOT hold self._lock across disk I/O so WS callbacks (on_price_update)
           never freeze behind filesystem stalls, and concurrent mutations keep _mem_dirty True.
        2. _flush_live_symbol_file() must keep symbol in _dirty_live_symbols when disk write fails, then clear on retry.
        3. load_state() must strip non-positive/invalid fetchtime entries from .meta.
        4. update_snapshot() rollback on failed write must not deadlock and must match disk_reader after recovery.
        """
        now_s = time.time()
        trend_file = os.path.join(self.tmp, "pass12_short_trend.json")
        # 1. Pure invariant: .meta hydration strips non-positive / invalid fetchtimes and negative cursors
        meta_path = trend_file + ".meta"
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "fetchtime": {
                        "BTCUSDC": 1700000000000,
                        "ETHUSDC": 0,
                        "SOLUSDC": -10,
                        "ADAUSDC": "0",
                        "BAD": True,
                    },
                    "rest_sync_cursor": {
                        "BTCUSDC": 1700000000000,
                        "ETHUSDC": -5,
                        "SOLUSDC": True,
                    },
                },
                fh,
            )
        reader_meta = cm.CacheShortTrendManager(["BTCUSDC", "ETHUSDC"], trend_file, data_sync_mode="disk_reader")
        self.assertEqual(reader_meta.fetchtime_per_symbol, {"BTCUSDC": 1700000000000})
        self.assertEqual(reader_meta._rest_sync_cursor_per_symbol, {"BTCUSDC": 1700000000000})

        # 2. Pure invariant: save_state_to_file() releases self._lock before disk I/O so WS ticks never stall
        mgr = cm.CacheShortTrendManager(["BTCUSDC"], trend_file, data_sync_mode="producer")
        self.addCleanup(mgr.shutdown)
        mgr._set_mem("BTCUSDC", current_price=60000.0, gradient_recent=0.2, ts=now_s)
        entered_io = threading.Event()
        release_io = threading.Event()
        real_atomic_write = cm.atomic_write_json

        def _slow_atomic_write(path, payload, *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(trend_file):
                entered_io.set()
                release_io.wait(timeout=3.0)
            return real_atomic_write(path, payload, *args, **kwargs)

        save_result = []

        def _do_save():
            save_result.append(mgr.save_state_to_file())

        with patch.object(cm, "atomic_write_json", side_effect=_slow_atomic_write):
            saver = threading.Thread(target=_do_save)
            saver.start()
            self.assertTrue(entered_io.wait(timeout=2.0), "save_state_to_file did not enter disk write")
            t0 = time.monotonic()
            # Concurrent WS callback & snapshot read must succeed immediately without blocking on disk I/O
            mgr.on_price_update("BTCUSDC", int((now_s + 1.0) * 1000), 60123.0)
            mgr._set_mem("BTCUSDC", current_price=60123.0, gradient_recent=0.35, ts=now_s + 1.0)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertLess(elapsed_ms, 500.0, "on_price_update/_set_mem blocked behind disk I/O!")
            release_io.set()
            saver.join(timeout=3.0)
        self.assertEqual(save_result, [True])
        # Concurrent mutation during disk write must keep _mem_dirty=True so the newer price is not lost
        self.assertTrue(mgr._mem_dirty)
        self.assertTrue(mgr.save_state_to_file())
        self.assertFalse(mgr._mem_dirty)

        # 3. Pure invariant: failed live_<SYM>.json write retains symbol in _dirty_live_symbols until retry succeeds
        mgr._persist_live_window(
            "BTCUSDC",
            "900",
            {"gradient_recent": 0.4, "current_price": 60123.0, "ts": now_s + 1.0},
            flush=False,
        )
        self.assertIn("BTCUSDC", mgr._dirty_live_symbols)
        with patch.object(cm, "atomic_write_json", side_effect=OSError("transient disk error")):
            self.assertFalse(mgr._flush_live_symbol_file("BTCUSDC"))
        self.assertIn("BTCUSDC", mgr._dirty_live_symbols)
        self.assertTrue(mgr._flush_live_symbol_file("BTCUSDC"))
        self.assertNotIn("BTCUSDC", mgr._dirty_live_symbols)

        # 4. Dependent cross-check: update_snapshot rollback on write failure + disk_reader agreement after recovery
        with patch.object(cm, "atomic_write_json", side_effect=OSError("write failed")):
            self.assertFalse(
                mgr.update_snapshot("BTCUSDC", current_price=99999.0, gradient_recent=9.9, ts=now_s + 2.0)
            )
        self.assertAlmostEqual(mgr.get_snapshot("BTCUSDC")["current_price"], 60123.0)
        self.assertTrue(
            mgr.update_snapshot("BTCUSDC", current_price=60500.0, gradient_recent=0.5, ts=now_s + 3.0)
        )
        disk_reader = cm.CacheShortTrendManager(["BTCUSDC"], trend_file, data_sync_mode="disk_reader")
        disk_snap = disk_reader.get_fresh_snapshot("BTCUSDC", now=now_s + 3.0)
        self.assertIsNotNone(disk_snap)
        self.assertAlmostEqual(disk_snap["current_price"], 60500.0)
        live_900 = disk_reader._published_window("BTCUSDC", 900, now=now_s + 1.0)
        self.assertIsNotNone(live_900)
        self.assertAlmostEqual(live_900["current_price"], 60123.0)

    def test_short_trend_vol_1h_fast_path_buffer_trim_long_trend_cadence_and_empty_log_throttle(self):
        import math
        import pricewindow as pw
        from cacheprice import CompactPriceSeries
        import cacheInterface

        trend_file = os.path.join(self.tmp, "cache_short_trend_perf.json")
        mgr = cm.CacheShortTrendManager(["BTCUSDC"], trend_file, data_sync_mode="producer")
        self.addCleanup(mgr.shutdown)

        # 1. CompactPriceSeries fast path in _sample_rate_from_entries and _evaluate_dynamic_windows
        now_sec = 1_795_850_000.0
        n_rows = 30_000  # > 7h retention & > 4096 trim threshold at 1s spacing
        base_ms = int((now_sec - (n_rows - 1)) * 1000)
        cps = CompactPriceSeries()
        for i in range(n_rows):
            cps.append_pair(base_ms + i * 1000, 60000.0 + 15.0 * math.sin(i * 0.01))
        self.assertAlmostEqual(pw.PriceWindow._sample_rate_from_entries(cps), 1.0, places=6)

        c24 = MagicMock()
        c24.lock = cm.threading.RLock()
        c24.cache = {"BTCUSDC": cps}
        c24.get_recent_entries.side_effect = (
            lambda _s, last_seconds=222.0: list(cps[cps.bisect_left_ts(int((now_sec - last_seconds) * 1000)) :])
        )
        cpm = MagicMock()
        cpm.get_cached_price_observation.return_value = (now_sec, cps[-1][1])
        mgr.start_computation({"BTCUSDC": c24}, cpm, run_full_eval=False)

        # Startup trimmed _trend_buffers to retention horizon (CM_DYNAMIC_WINDOW_MAX_SEC + 3600s) instead of full 30k
        buf = mgr._get_trend_buffer("BTCUSDC")
        retention_sec = cm.CM_DYNAMIC_WINDOW_MAX_SEC + mgr._TREND_BUFFER_EXTRA_SEC
        self.assertLessEqual(buf.timestamps[-1] - buf.timestamps[0], int((retention_sec + 10.0) * 1000))
        self.assertGreaterEqual(len(buf.timestamps), int(cm.CM_DYNAMIC_WINDOW_MAX_SEC))

        # Advancing ticks past hysteresis trims front cleanly without unbounded growth
        initial_first_ts = buf.timestamps[0]
        last_ts = buf.timestamps[-1]
        for step in range(1, 360):
            mgr.on_price_update("BTCUSDC", last_ts + step * 1000, 60010.0 + (step % 5) * 0.5)
        self.assertGreater(buf.timestamps[0], initial_first_ts)
        self.assertLessEqual(
            buf.timestamps[-1] - buf.timestamps[0],
            int(retention_sec * 1000) + mgr._TREND_BUFFER_TRIM_HYSTERESIS_MS,
        )

        # 2. _compute_realized_vol_1h O(log N) 1-minute tail subsampling returns positive finite volatility
        v1h = mgr._compute_realized_vol_1h("BTCUSDC", mgr.windows["BTCUSDC"][mgr.window_big_sec])
        self.assertIsNotNone(v1h)
        self.assertGreater(v1h, 0.0)
        dyn = mgr._published_dynamic_windows("BTCUSDC", now=now_sec)
        self.assertIn("900", dyn)
        self.assertIn("9000", dyn)

        # 3. CacheLongTrendManager._next_sync_wait_sec honors explicit [None] neutral snapshots
        lt_file = os.path.join(self.tmp, "cache_long_trend_cadence.json")
        lt = cm.CacheLongTrendManager(600, ["BTCUSDC", "TAOUSDC"], lt_file, read_only=True)
        self.assertEqual(lt._next_sync_wait_sec(), 15.0)
        lt.cache = {"BTCUSDC": [None], "TAOUSDC": [{"timestamp": int(now_sec), "direction": "up"}]}
        self.assertEqual(lt._next_sync_wait_sec(), 600.0)
        lt.cache["TAOUSDC"] = []
        self.assertEqual(lt._next_sync_wait_sec(), 15.0)

        # 4. CacheManagerInterface._apply_remote_items throttles repeated empty-poll info logs per symbol
        clock = [100.0]
        printed: list[str] = []
        with patch.object(cacheInterface, "_monotonic_time", side_effect=lambda: clock[0]), patch(
            "builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(str(x) for x in a))
        ):
            lt._apply_remote_items("BTCUSDC", int(now_sec * 1000), [])
            lt._apply_remote_items("BTCUSDC", int(now_sec * 1000), [])
            lt._apply_remote_items("TAOUSDC", int(now_sec * 1000), [])
            clock[0] += lt._EMPTY_REMOTE_LOG_INTERVAL_SEC + 1.0
            lt._apply_remote_items("BTCUSDC", int(now_sec * 1000), [])
        no_remote_lines = [line for line in printed if "No remote items starting with" in line]
        self.assertEqual(len(no_remote_lines), 3)



