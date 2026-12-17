"""
Tests for tradeall.py -- PriceWindow, PriceTrendAnalyzer, TrendState
and the integration with Cache24PriceManager.

Coverage:
  - PriceTrendAnalyzer: linreg, gradient, insufficient data
  - PriceWindow: sample_rate_sec, recent_n, process_price, get_trend (4 values)
  - PriceWindow.from_cache24: the factory from Cache24PriceManager with real data
  - PriceWindow._sample_rate_from_entries: rate computed from timestamps
  - TrendState: complete lifecycle
  - TrendState: cooldown per trend instance (fire_limit_reached/mark_confirmed
    with FIRE_MAX_PER_TREND executions, can_retry_fire/mark_fire_attempt with
    FIRE_MIN_RETRY_INTERVAL_SEC, reset on new start_trend) -- Jul 22
  - CacheCurrentPriceManager: get_sample_rate / get_update_frequency
"""

import json
import order_retry
import os
import pricewindow as pw_mod
import pytest
import random
import cachetrend
import sys
import tempfile
import threading
import time
import unittest
from offline.backtests.tradeall import BacktestBroker
from offline.simulations.sim import PriceWindow as SimPriceWindow
from orchestratorOS.lib.technical_repair_ssot import parse_procs_manifest
from orchestratorOS.livecheck import os_resources_watchdog
from orchestratorOS.livecheck.fleet_health_monitor import FleetHealthMonitor
from pricewindow import PriceTrendAnalyzer, PriceWindow, WindowAnalyzer, instant_trend_from_prices
from tests.conftest import TempDirTestCase, make_cache24_test_manager, make_synthetic_price_entries, write_empty_price_snapshot
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from visuals import tradeall_observe
from visuals.tradeall_observe import (
    _parse_shadow_rows,
    format_state_text,
    load_backtest_order_events,
    load_backtest_price_samples,
    load_backtest_trend_starts,
)


# -- mocks for the external dependencies (before any local import) ---------
mock_bapi = MagicMock()
mock_bapi.get_current_price = MagicMock(return_value=60000.0)
mock_bapi.cancel_order      = MagicMock(return_value=True)
mock_bapi.cancel_expired_orders = MagicMock()
mock_bapi.client            = MagicMock()

_mock_market_api = MagicMock()
_mock_market_api.api = mock_bapi

_IMPORT_MOCKS = dict([
    ("bapi",            mock_bapi),
    ("binance_api.bapi", mock_bapi),
    ("bapi_trades",     MagicMock(**{"get_my_trades_24.return_value": []})),
    ("binance_api.bapi_trades", MagicMock(**{"get_my_trades_24.return_value": []})),
    ("bapi_allorders",  MagicMock()),
    ("binance_api.bapi_allorders", MagicMock()),
    ("bapi_placeorder", MagicMock()),
    ("binance_api.bapi_placeorder", MagicMock()),
    ("providers.market_api", _mock_market_api),
    ("notify_engine.ntfyapi", MagicMock()),
    ("log",             MagicMock()),
    ("credentials",     MagicMock(**{"api_key_ws": "fake"})),
])
_PRELOADED_IMPORTS = {
    name: sys.modules[name] for name in _IMPORT_MOCKS if name in sys.modules
}
_BINANCE_CHILDREN = ("bapi", "bapi_trades", "bapi_allorders", "bapi_placeorder")
sys.modules.update(_IMPORT_MOCKS)

try:
    import cacheManager as cm
    import tradeall as ta
finally:
    # pytest collection imports every file before running the tests. Without
    # restoring, the venue mocks would change the Binance tests collected earlier.
    for _name in _IMPORT_MOCKS:
        sys.modules.pop(_name, None)
    sys.modules.update(_PRELOADED_IMPORTS)
    _binance_package = sys.modules.get("binance_api")
    if _binance_package is not None:
        for _child in _BINANCE_CHILDREN:
            _full_name = f"binance_api.{_child}"
            if _full_name in _PRELOADED_IMPORTS:
                setattr(_binance_package, _child, _PRELOADED_IMPORTS[_full_name])
            elif getattr(_binance_package, _child, None) is _IMPORT_MOCKS[_full_name]:
                delattr(_binance_package, _child)
    import cacheaccount as _ca_mod
    if getattr(_ca_mod, "apiorders", None) is _IMPORT_MOCKS["binance_api.bapi_allorders"]:
        from binance_api import bapi_allorders as _real_bapi_allorders
        _ca_mod.apiorders = _real_bapi_allorders


# ===========================================================================
# Tradeall order boundary
# ===========================================================================

class TestTradeallOrderBoundary(unittest.TestCase):

    def test_unsafe_runtime_configuration_fails_closed(self):
        fields = (
            "TREND_TO_BE_OLD_SECONDS", "PRICE_CHANGE_THRESHOLD_EUR",
            "PRICE_CHANGE_THRESHOLD_BIG_EUR", "TREND_UNIFORM_RATE_THRESHOLD",
            "SLOPE_EXTREME_THRESHOLD", "FIRE_MIN_RETRY_INTERVAL_SEC",
            "FIRE_SAFEBACK_SEC", "FIRE_MAX_PER_TREND",
            "MIN_EVAL_INTERVAL_SEC",
            "TREND_MIN_VALIDATED_SECONDS", "TREND_MIN_VALIDATED_CONFIRMS",
            "TREND_CONSISTENT_CONFIRMS",
        )
        for field in fields:
            with self.subTest(field=field), patch.object(ta, field, -1):
                with self.assertRaises(ValueError):
                    ta._validate_tradeall_config()

    def test_fire_order_allowlist_and_retry_policy(self):
        with (patch.object(ta, "_kalman_gate_blocks", return_value=(False, "off", None)),
              patch.object(ta, "TRADEALL_FIRE_SYMBOLS", {"BTCUSDT"}),
              patch.object(ta.mkt, "place", return_value={"orderId": "accepted"}) as place):
            result = ta._fire_order("BTCUSDT", "BUY", 100.0, "test")
            self.assertIsNotNone(result)
            self.assertNotIn("caller_owns_retry", place.call_args.kwargs)

            place.reset_mock()
            blocked = ta._fire_order("ARBUSDC", "SELL", 0.17, "test")
            allowed = ta._fire_order("BTCUSDT", "SELL", 100.0, "test")
            self.assertIsNone(blocked)
            self.assertIsNotNone(allowed)
            self.assertEqual(place.call_count, 1)
            self.assertEqual(place.call_args.args[0], "BTCUSDT")

    def test_invalid_side_or_price_never_reaches_executor(self):
        invalid = (("HOLD", 100.0), ("BUY", None), ("SELL", float("nan")),
                   ("BUY", float("inf")), ("SELL", 0), ("BUY", -1))
        with patch.object(ta.mkt, "place") as place:
            for side, price in invalid:
                with self.subTest(side=side, price=price):
                    self.assertIsNone(ta._fire_order("BTCUSDT", side, price, "test"))
        place.assert_not_called()

    def test_disabled_logic_does_not_consume_retry_slot(self):
        state = MagicMock()
        state.is_trend_up.return_value = 1
        state.is_trend_down.return_value = 0
        state.is_trend_uniform_confirmed.return_value = True
        state.is_trend_fresh.return_value = True
        state.is_trend_consistent_validated.return_value = False
        state.is_started_trend_older_than.return_value = False
        state.fire_limit_reached.return_value = False
        state.can_retry_fire.return_value = True

        with patch.object(ta, "_fire_order") as fire:
            ta.logic("BIG", False, "BTCUSDT", 1.0, -1.0, state, 100.0)

        state.mark_fire_attempt.assert_not_called()
        fire.assert_not_called()

    def test_kalman_gate_behaviors(self):
        with self.subTest("fails closed for blind buy but allows sell"):
            shadows = (
                SimpleNamespace(current_trend=lambda _sym: (None, 0.0)),
                SimpleNamespace(current_trend=lambda _sym: (1, ta.GATE_STALE_SEC + 1.0)),
            )
            for shadow in shadows:
                with (patch.object(ta, "_kalman_ref", shadow),
                      patch.dict(ta.KALMAN_MODES, {"TAOUSDC": "strict"})):
                    self.assertTrue(ta._kalman_gate_blocks("TAOUSDC", "BUY")[0])
                    self.assertFalse(ta._kalman_gate_blocks("TAOUSDC", "SELL")[0])

        with self.subTest("ages signal on replay clock"):
            sim_now = [1_780_000_000.0]
            shadow = cachetrend.KalmanStateTracker(
                journal=cachetrend.KalmanJournal(fixed_path=os.devnull),
                now_fn=lambda: sim_now[0])
            shadow._state["TAOUSDC"] = {"kalman_trend": 1, "ts": sim_now[0] - 10.0}
            with (patch.object(ta, "_kalman_ref", shadow),
                  patch.dict(ta.KALMAN_MODES, {"TAOUSDC": "strict"})):
                self.assertFalse(ta._kalman_gate_blocks("TAOUSDC", "BUY")[0])
                # Ordinary SELL is blocked in strict mode while Kalman trend is +1 (UP)
                self.assertTrue(ta._kalman_gate_blocks("TAOUSDC", "SELL", reason="trend_confirmed_down")[0])
                # Kinematic plunge SELLs bypass Kalman lag even when trend is +1
                self.assertFalse(ta._kalman_gate_blocks("TAOUSDC", "SELL", reason="accel_plunge_down")[0])
                self.assertFalse(ta._kalman_gate_blocks("TAOUSDC", "SELL", reason="small_window_plunge_down")[0])
                sim_now[0] += ta.GATE_STALE_SEC + 1.0
                self.assertTrue(ta._kalman_gate_blocks("TAOUSDC", "BUY")[0])

        with self.subTest("gap reset does not refresh a stale signal"):
            sim_now = [1_780_000_000.0]
            shadow = cachetrend.KalmanStateTracker(
                journal=cachetrend.KalmanJournal(fixed_path=os.devnull),
                now_fn=lambda: sim_now[0], compute_vol=False)
            price = 100.0
            for _ in range(30):
                sim_now[0] += pw_mod.KALMAN_SAMPLE_SEC
                price *= 1.003
                shadow.update("TAOUSDC", sim_now[0], price, epsilon=0.01)
            with (patch.object(ta, "_kalman_ref", shadow),
                  patch.dict(ta.KALMAN_MODES, {"TAOUSDC": "strict"})):
                self.assertFalse(ta._kalman_gate_blocks("TAOUSDC", "BUY")[0])
                sim_now[0] += 3600.0
                self.assertTrue(ta._kalman_gate_blocks("TAOUSDC", "BUY")[0])
                # The post-gap reset must not re-stamp the old UP signal as fresh.
                shadow.update("TAOUSDC", sim_now[0], price, epsilon=0.01)
                self.assertTrue(ta._kalman_gate_blocks("TAOUSDC", "BUY")[0])

        with self.subTest("shortest reset gap already ages the kept signal past the gate"):
            sim_now = [1_780_000_000.0]
            shadow = cachetrend.KalmanStateTracker(
                journal=cachetrend.KalmanJournal(fixed_path=os.devnull),
                now_fn=lambda: sim_now[0], compute_vol=False)
            price = 100.0
            for _ in range(30):
                sim_now[0] += pw_mod.KALMAN_SAMPLE_SEC
                price *= 1.003
                shadow.update("TAOUSDC", sim_now[0], price, epsilon=0.01)
            with (patch.object(ta, "_kalman_ref", shadow),
                  patch.dict(ta.KALMAN_MODES, {"TAOUSDC": "strict"})):
                sim_now[0] += pw_mod.GAP_RESET_SEC + 1.0
                shadow.update("TAOUSDC", sim_now[0], price, epsilon=0.01)
                self.assertTrue(ta._kalman_gate_blocks("TAOUSDC", "BUY")[0])
                self.assertFalse(ta._kalman_gate_blocks("TAOUSDC", "SELL")[0])


# ===========================================================================
# Helpers
# ===========================================================================

def _window(prices, sample_rate=0.8, symbol="BTCUSDT"):
    pw = ta.PriceWindow(symbol, len(prices), sample_rate_sec=sample_rate)
    for p in prices:
        pw.process_price(p)
    return pw


def _make_cache24_manager(symbol, entries, tmp_dir):
    return make_cache24_test_manager(symbol, entries, tmp_dir, api_client=mock_bapi)



# ===========================================================================
# PriceTrendAnalyzer
# ===========================================================================

class TestPriceTrendAnalyzer(unittest.TestCase):

    def test_linear_regression_cases(self):
        cases = (
            ("up", [100 + i for i in range(10)], 1),
            ("down", [100 - i for i in range(10)], -1),
            ("single", [42.0], 0),
            ("constant", [100.0] * 10, 0),
        )
        for label, prices, expected_sign in cases:
            with self.subTest(case=label):
                _, slope, correlation = ta.PriceTrendAnalyzer(prices).linear_regression_trend()
                if expected_sign == 0:
                    self.assertIsNone(slope)
                else:
                    self.assertGreater(slope * expected_sign, 0)
                    self.assertAlmostEqual(abs(correlation), 1.0, places=6)

    def test_gradient_cases(self):
        cases = (
            ("up", list(range(10)), 1),
            ("down", [10 - i for i in range(10)], -1),
            ("single", [5.0], 0),
        )
        for label, prices, expected_sign in cases:
            with self.subTest(case=label):
                gradients, average = ta.PriceTrendAnalyzer(prices).calculate_gradient()
                if expected_sign == 0:
                    self.assertEqual(gradients, [])
                    self.assertEqual(average, 0)
                else:
                    self.assertGreater(average * expected_sign, 0)


# ===========================================================================
# PriceWindow -- sample_rate_sec + recent_n
# ===========================================================================

class TestPriceWindowSampleRate(TempDirTestCase):

    def test_sample_rate_initialization_and_update(self):
        with self.subTest(msg="default_sample_rate"):
            pw = ta.PriceWindow("BTCUSDT", 50)
            self.assertAlmostEqual(pw.sample_rate_sec, ta.TIME_SLEEP_GET_PRICE)
        with self.subTest(msg="custom_sample_rate"):
            pw = ta.PriceWindow("BTCUSDT", 50, sample_rate_sec=2.0)
            self.assertAlmostEqual(pw.sample_rate_sec, 2.0)
        with self.subTest(msg="sample_rate_updatable"):
            pw = ta.PriceWindow("BTCUSDT", 50)
            pw.sample_rate_sec = 1.5
            self.assertAlmostEqual(pw.sample_rate_sec, 1.5)

    def test_recent_n_calculation(self):
        with self.subTest(msg="recent_n_formula"):
            pw = ta.PriceWindow("BTCUSDT", 50, sample_rate_sec=1.0)
            expected = max(2, int(ta.RECENT_GRADIENT_SECONDS / 1.0))
            self.assertEqual(pw.recent_n, expected)
        with self.subTest(msg="recent_n_minimum_two"):
            pw = ta.PriceWindow("BTCUSDT", 50, sample_rate_sec=9999.0)
            self.assertEqual(pw.recent_n, 2)
        with self.subTest(msg="recent_n_larger_for_faster_rate"):
            pw = ta.PriceWindow("BTCUSDT", 50, sample_rate_sec=0.5)
            n_fast = pw.recent_n
            pw.sample_rate_sec = 2.0
            n_slow = pw.recent_n
            self.assertGreater(n_fast, n_slow)

    def test_set_sample_rate_resizing(self):
        with self.subTest(msg="no_resize_without_window_seconds"):
            pw = ta.PriceWindow("BTCUSDT", 50)
            pw.set_sample_rate(2.0)
            self.assertAlmostEqual(pw.sample_rate_sec, 2.0)
            self.assertEqual(pw.window_size, 50)
        with self.subTest(msg="resizes_to_target_duration"):
            pw = ta.PriceWindow("BTCUSDT", 60, sample_rate_sec=1.0, window_seconds=60.0)
            pw.set_sample_rate(2.0)
            self.assertEqual(pw.window_size, 30)
            self.assertEqual(pw.prices.maxlen, 30)
        with self.subTest(msg="resize_keeps_recent_prices"):
            pw = ta.PriceWindow("BTCUSDT", 100, sample_rate_sec=1.0, window_seconds=100.0)
            for p in range(100):
                pw.process_price(float(p))
            pw.set_sample_rate(4.0)
            self.assertEqual(pw.window_size, 25)
            self.assertEqual(len(pw.prices), 25)
            self.assertIn(99.0, pw.prices)
            self.assertEqual(len(pw.sorted_prices), len(pw.prices))
        with self.subTest(msg="ignores_invalid"):
            pw = ta.PriceWindow("BTCUSDT", 50, window_seconds=60.0)
            pw.set_sample_rate(0)
            pw.set_sample_rate(None)
            self.assertEqual(pw.window_size, 50)

    def test_from_cache24_stores_window_seconds(self):
        mgr = _make_cache24_manager("BTCUSDT", make_synthetic_price_entries(30), self.tmp)
        pw = ta.PriceWindow.from_cache24("BTCUSDT", 24.0, mgr)
        self.assertAlmostEqual(pw.window_seconds, 24.0)


# ===========================================================================
# PriceWindow._sample_rate_from_entries
# ===========================================================================

class TestSampleRateFromEntries(unittest.TestCase):

    def test_regular_and_outlier_intervals(self):
        regular = [[i * 800, 100.0] for i in range(10)]
        with_outlier = [[i * 800, 100.0] for i in range(9)]
        with_outlier.append([with_outlier[-1][0] + 60_000, 100.0])
        for label, entries, places in (("regular", regular, 3), ("outlier", with_outlier, 1)):
            with self.subTest(case=label):
                rate = ta.PriceWindow._sample_rate_from_entries(entries)
                self.assertAlmostEqual(rate, 0.8, places=places)

    def test_insufficient_entries_return_default(self):
        for label, entries in (("empty", []), ("single", [[0, 100.0]])):
            with self.subTest(case=label):
                rate = ta.PriceWindow._sample_rate_from_entries(entries)
                self.assertAlmostEqual(rate, ta.TIME_SLEEP_GET_PRICE)

# ===========================================================================
# PriceWindow.from_cache24 -- the factory with Cache24PriceManager
# ===========================================================================

class TestPriceWindowFromCache24(TempDirTestCase):

    def _make(self, entries, symbol="BTCUSDT", window_seconds=None):
        mgr = _make_cache24_manager(symbol, entries, self.tmp)
        if window_seconds is None:
            window_seconds = len(entries) * 0.8
        return ta.PriceWindow.from_cache24(symbol, window_seconds, mgr)

    # -- synthetic data ------------------------------------------------------

    def test_window_properties_initialization(self):
        with self.subTest(msg="prices_loaded"):
            entries = make_synthetic_price_entries(50)
            pw = self._make(entries, window_seconds=50 * 0.8)
            self.assertGreater(len(pw.prices), 0)

        with self.subTest(msg="size_bounded_by_window_seconds"):
            entries = make_synthetic_price_entries(200, interval_ms=800)
            pw = self._make(entries, window_seconds=60.0)  # 60s / 0.8s = 75 samples
            self.assertLessEqual(pw.window_size, 100)

        with self.subTest(msg="sample_rate_computed_from_intervals"):
            entries = make_synthetic_price_entries(50, interval_ms=2000)  # 2s per sample
            pw = self._make(entries, window_seconds=100.0)
            self.assertAlmostEqual(pw.sample_rate_sec, 2.0, delta=0.1)

        with self.subTest(msg="window_within_24h_only"):
            entries = make_synthetic_price_entries(100, interval_ms=800)
            max_seconds = cm.Cache24PriceManager.KEEP_HOURS * 3600
            pw = self._make(entries, window_seconds=max_seconds)
            self.assertLessEqual(pw.window_size, max_seconds / pw.sample_rate_sec + 1)

        with self.subTest(msg="minimum_window_size_ten"):
            entries = make_synthetic_price_entries(2)
            pw = self._make(entries, window_seconds=1.0)
            self.assertGreaterEqual(pw.window_size, 10)

    def test_trend_detection(self):
        with self.subTest(msg="uptrend"):
            entries = make_synthetic_price_entries(60, delta=10.0, interval_ms=800)
            pw = self._make(entries, window_seconds=60 * 0.8)
            final_trend, gc, sf, gr = pw.get_short_trend()
            self.assertEqual(final_trend, 1)
            self.assertGreater(gc, 0)

        with self.subTest(msg="downtrend"):
            entries = make_synthetic_price_entries(60, delta=-10.0, interval_ms=800)
            pw = self._make(entries, window_seconds=60 * 0.8)
            final_trend, gc, sf, gr = pw.get_short_trend()
            self.assertEqual(final_trend, -1)
            self.assertLess(gc, 0)

        with self.subTest(msg="small_window_detects_reversal"):
            now_ms = int(time.time() * 1000)
            prices = [100.0 + i for i in range(100)]
            prices.extend(prices[-1] - i for i in range(1, 21))
            entries = [[now_ms - (len(prices) - 1 - i) * 1000, price]
                       for i, price in enumerate(prices)]
            manager = _make_cache24_manager("BTCUSDC", entries, self.tmp)

            large = ta.PriceWindow.from_cache24("BTCUSDC", 119.0, manager)
            small = ta.PriceWindow.from_cache24("BTCUSDC", 15.0, manager)
            _, _, large_slope, _ = large.get_short_trend()
            _, _, small_slope, _ = small.get_short_trend()

            self.assertGreater(large_slope, 0)
            self.assertLess(small_slope, 0)
            self.assertLess(len(small.prices), len(large.prices))


# ===========================================================================
# PriceWindow -- get_short_trend()'s 4 values
# ===========================================================================

class TestPriceWindowGetTrend(unittest.TestCase):

    def test_price_window_trend_calculations(self):
        with self.subTest("returns four values"):
            pw = _window([100 + i for i in range(20)])
            self.assertEqual(len(pw.get_short_trend()), 4)

        with self.subTest("directional trends"):
            cases = (
                ("up", [100 + i * 2 for i in range(30)], 1),
                ("down", [200 - i * 2 for i in range(30)], -1),
            )
            for label, prices, expected in cases:
                with self.subTest(direction=label):
                    final_trend, growth, slope, gradient = _window(prices).get_short_trend()
                    self.assertEqual(final_trend, expected)
                    self.assertGreater(growth * expected, 0)
                    self.assertGreater(slope * expected, 0)
                    self.assertGreater(gradient * expected, 0)
                    self.assertEqual(final_trend, 1 if growth > 0 else -1)

        with self.subTest("gc is Step-WOLS on the median-filtered window (default SSOT)"):
            prices = [100 + i for i in range(20)]
            pw = _window(prices)
            _, gc, sf, gr = pw.get_short_trend()
            self.assertIn(pw_mod.SHORT_TREND_ESTIMATOR, (pw_mod.SHORT_TREND_ESTIMATOR_STEP_WOLS, pw_mod.SHORT_TREND_ESTIMATOR_STEP_WOLS_CUBIC))
            self.assertAlmostEqual(gc, pw_mod.step_wols_slope(prices, pw.sample_rate_sec), places=10)

        with self.subTest("power parameterization in PriceWindow"):
            prices = [100 + i for i in range(20)]
            pw = _window(prices)
            with patch.object(pw_mod, "STEP_WOLS_POWER", 3.0):
                pw._short_trend_cache = None
                _, gc, sf, gr = pw.get_short_trend()
                self.assertAlmostEqual(gc, pw_mod.step_wols_slope(prices, pw.sample_rate_sec, power=3.0), places=10)

        with self.subTest("neutral series return zero trend"):
            for label, prices in (("single", [100.0]), ("constant", [100.0] * 20)):
                with self.subTest(case=label):
                    final_trend, growth, slope, gradient = _window(prices).get_short_trend()
                    self.assertEqual(final_trend, 0)
                    self.assertAlmostEqual(growth, 0.0, places=6)
                    self.assertAlmostEqual(slope, 0.0, places=6)
                    self.assertAlmostEqual(gradient, 0.0, places=6)

        with self.subTest("recent gradient captures late reversal"):
            prices = [100 + i for i in range(30)] + [129 - i * 8 for i in range(1, 6)]
            pw = _window(prices, sample_rate=0.8)
            _, _, _, gr = pw.get_short_trend()
            self.assertLess(gr, 0)

        with self.subTest("slope full sees whole window"):
            prices = [100 + i for i in range(30)] + [129, 128]
            pw = _window(prices)
            _, _, sf, _ = pw.get_short_trend()
            self.assertGreater(sf, 0)


# ===========================================================================
# PriceWindow -- min/max/slope/proximities
# ===========================================================================

class TestPriceWindowMinMax(unittest.TestCase):

    def test_min_max_and_proximity_behaviors(self):
        with self.subTest("get min max"):
            pw = _window([100, 105, 95, 110, 90])
            self.assertAlmostEqual(pw.get_min(), 90.0, delta=1.0)
            self.assertAlmostEqual(pw.get_max(), 110.0, delta=1.0)

        with self.subTest("sorted consistency"):
            pw = _window([50, 80, 60, 70, 90])
            self.assertEqual(len(pw.prices), len(pw.sorted_prices))

        with self.subTest("eviction"):
            pw = ta.PriceWindow("BTCUSDT", 3)
            for p in [10, 20, 30, 40]:
                pw.process_price(p)
            self.assertEqual(len(pw.prices), 3)
            self.assertNotIn(10, pw.prices)


# ===========================================================================
# TrendState
# ===========================================================================

class TestTrendState(unittest.TestCase):

    def setUp(self):
        self.now = 1000.0

    def _ts(self, exp_time=9999, fresh_time=60):
        return ta.TrendState(exp_time, fresh_time, now_fn=lambda: self.now)

    def test_trend_lifecycle(self):
        with self.subTest(msg="initial_state"):
            ts = self._ts()
            self.assertEqual(ts.state, "HOLD")
            self.assertEqual(ts.confirm_count, 0)

        with self.subTest(msg="start_confirm_and_direction"):
            ts = self._ts()
            ts.start_trend("UP")
            self.assertEqual(ts.state, "UP")
            self.assertEqual(ts.confirm_count, 1)
            self.assertGreater(ts.is_trend_up(), 0)
            self.assertEqual(ts.is_trend_down(), 0)
            self.assertFalse(ts.is_trend_a_minim_validated())
            ts.confirm_trend()
            self.assertEqual(ts.confirm_count, 2)

        with self.subTest(msg="start_invalid_raises"):
            with self.assertRaises(AssertionError):
                self._ts().start_trend("INVALID")

    def test_trend_timing(self):
        with self.subTest(msg="trend_expiration"):
            ts = self._ts(exp_time=1)
            ts.start_trend("UP")
            self.now += 1.1
            self.assertTrue(ts.check_trend_expiration())

        with self.subTest(msg="freshness_window"):
            fresh = self._ts(fresh_time=60)
            stale = self._ts(fresh_time=1)
            fresh.start_trend("UP")
            stale.start_trend("UP")
            self.assertTrue(fresh.is_trend_fresh())
            self.now += 1.1
            self.assertFalse(stale.is_trend_fresh())

        with self.subTest(msg="older_than"):
            ts = self._ts()
            ts.start_trend("UP")
            self.now += 0.1
            self.assertTrue(ts.is_started_trend_older_than(0.05))
            self.assertFalse(ts.is_started_trend_older_than(9999))

class TestTrendStateCooldown(unittest.TestCase):
    """Cooldown per trend instance (Jul 22) -- see FIRE_MIN_RETRY_INTERVAL_SEC.
    A fake clock (a mutable counter) so we do not depend on real 30-minute sleeps."""

    def _ts_with_clock(self):
        clock = {"t": 1000.0}
        ts = ta.TrendState(9999, 60, now_fn=lambda: clock["t"])
        return ts, clock

    def test_confirmation_limit_and_reset(self):
        ts, _ = self._ts_with_clock()
        ts.start_trend("UP")
        self.assertFalse(ts.fire_limit_reached("UP"))
        self.assertFalse(ts.fire_limit_reached("DOWN"))
        ts.mark_confirmed("UP")
        self.assertFalse(ts.fire_limit_reached("UP"))
        self.assertFalse(ts.fire_limit_reached("DOWN"))
        for _ in range(ta.FIRE_MAX_PER_TREND - 1):
            ts.mark_confirmed("UP")
        self.assertTrue(ts.fire_limit_reached("UP"))
        self.assertFalse(ts.fire_limit_reached("DOWN"))
        ts.start_trend("DOWN")
        self.assertFalse(ts.fire_limit_reached("UP"))
        self.assertFalse(ts.fire_limit_reached("DOWN"))

    def test_retry_interval_and_reset(self):
        ts, clock = self._ts_with_clock()
        ts.start_trend("UP")
        self.assertTrue(ts.can_retry_fire("UP"))
        ts.mark_fire_attempt("UP")
        self.assertFalse(ts.can_retry_fire("UP"))
        self.assertTrue(ts.can_retry_fire("DOWN"))
        clock["t"] += ta.FIRE_MIN_RETRY_INTERVAL_SEC - 1
        self.assertFalse(ts.can_retry_fire("UP"))
        clock["t"] += 2
        self.assertTrue(ts.can_retry_fire("UP"))
        ts.start_trend("UP")
        self.assertTrue(ts.can_retry_fire("UP"))

# ===========================================================================
# CacheCurrentPriceManager -- get_sample_rate / get_update_frequency
# ===========================================================================

class TestCacheCurrentPriceFrequency(TempDirTestCase):

    def setUp(self):
        super().setUp()
        fname = os.path.join(self.tmp, "cp.json")
        self.mgr = cm.CacheCurrentPriceManager(
            sync_ts=9999, symbols=["BTCUSDT"],
            filename=fname, ws_manager=None, api_client=mock_bapi,
        )
        # Construction (missing file -> init fetch) can record a timestamp.
        # We start the frequency measurement clean to test the mechanism in isolation.
        self.mgr._update_timestamps.clear()

    def test_current_price_frequency_and_sample_rate(self):
        with self.subTest("empty state uses fallback"):
            self.assertAlmostEqual(self.mgr.get_sample_rate("BTCUSDT", fallback=0.8), 0.8)

        with self.subTest("updates produce sample rate"):
            t0 = time.time()
            self.mgr.on_items_update("BTCUSDT", [[int(t0 * 1000), 60000.0]])
            time.sleep(0.15)
            self.mgr.on_items_update("BTCUSDT", [[int(time.time() * 1000), 60001.0]])
            elapsed = time.time() - t0
            rate = self.mgr.get_sample_rate("BTCUSDT", fallback=9.9)
            self.assertGreater(rate, 0.0)
            self.assertLess(rate, 9.9)
            self.assertLessEqual(rate, elapsed + 0.5)

        with self.subTest("old timestamps trimmed"):
            self.mgr._update_timestamps.clear()
            old_ts = time.time() - cm.CacheCurrentPriceManager.FREQ_WINDOW_SEC - 10
            self.mgr._update_timestamps["BTCUSDT"].append(old_ts)
            self.mgr.on_items_update("BTCUSDT", [[int(time.time() * 1000), 60000.0]])
            dq = self.mgr._update_timestamps["BTCUSDT"]
            cutoff = time.time() - cm.CacheCurrentPriceManager.FREQ_WINDOW_SEC - 1
            self.assertTrue(all(t > cutoff for t in dq))

        with self.subTest("single update returns fallback"):
            self.mgr._update_timestamps.clear()
            self.mgr.on_items_update("BTCUSDT", [[int(time.time() * 1000), 60000.0]])
            self.assertAlmostEqual(self.mgr.get_sample_rate("BTCUSDT", fallback=1.23), 1.23)


# ===========================================================================
# Subscriber pattern inherited from CacheManagerInterface + WS attachment
# ===========================================================================

class _FakeWSManager:
    """Mimics BinanceWebSocketManager: subscribe(sub) + push() -> on_items_update."""
    _VENUE_NAME = "binance"

    def __init__(self):
        self._subs = []
    def subscribe(self, sub):
        if sub not in self._subs:
            self._subs.append(sub)
    def push(self, symbol, price):
        now_ms = int(time.time() * 1000)
        for s in list(self._subs):
            s.on_items_update(symbol, [[now_ms, price]])


class _RecordingSubscriber:
    def __init__(self):
        self.events = []
    def on_price_update(self, symbol, ts_ms, price):
        self.events.append((symbol, price))


class TestSubscriberPatternInheritance(TempDirTestCase):

    def test_subscriber_pattern_and_ws_attachment(self):
        with self.subTest("managers inherit subscribe_price"):
            cases = (
                ("cache24", cm.Cache24PriceManager.subscribe_price),
                ("current-price", cm.CacheCurrentPriceManager.subscribe_price),
            )
            for label, method in cases:
                with self.subTest(manager=label):
                    self.assertIs(method, cm.CachePriceManagerBase.subscribe_price)

        with self.subTest("inherited notify reaches subscriber"):
            mgr = _make_cache24_manager("BTCUSDT", make_synthetic_price_entries(5), self.tmp)
            rec = _RecordingSubscriber()
            mgr.subscribe_price(rec)
            mgr.on_price_update("BTCUSDT", int(time.time() * 1000), 123.0)
            self.assertIn(("BTCUSDT", 123.0), rec.events)

        with self.subTest("attach ws manager wires chain"):
            fname = os.path.join(self.tmp, "cp_ws.json")
            mgr = cm.CacheCurrentPriceManager(
                sync_ts=9999, symbols=["BTCUSDT"],
                filename=fname, ws_manager=None, api_client=mock_bapi,
            )
            ws = _FakeWSManager()
            mgr.attach_ws_manager(ws)

            rec = _RecordingSubscriber()
            mgr.subscribe_price(rec)

            ws.push("BTCUSDT", 67000.0)
            self.assertIn(("BTCUSDT", 67000.0), rec.events)

        with self.subTest("attach ws manager idempotent"):
            fname = os.path.join(self.tmp, "cp_ws2.json")
            mgr = cm.CacheCurrentPriceManager(
                sync_ts=9999, symbols=["BTCUSDT"],
                filename=fname, ws_manager=None, api_client=mock_bapi,
            )
            ws = _FakeWSManager()
            mgr.attach_ws_manager(ws)
            mgr.attach_ws_manager(ws)
            self.assertEqual(ws._subs.count(mgr), 1)

        with self.subTest("ws tick marks ws healthy"):
            fname = os.path.join(self.tmp, "cp_ws3.json")
            mgr = cm.CacheCurrentPriceManager(
                sync_ts=9999, symbols=["BTCUSDT"],
                filename=fname, ws_manager=None, api_client=mock_bapi,
            )
            self.assertFalse(mgr._ws_is_healthy())
            mgr.on_items_update("BTCUSDT", [[int(time.time() * 1000), 50000.0]])
            self.assertTrue(mgr._ws_is_healthy())


# ===========================================================================
# PriceWindow -- complete Cache24PriceManager -> PriceWindow wiring
# ===========================================================================

class TestPriceWindowCache24Wiring(TempDirTestCase):

    def _make_wired(self, entries, symbol="BTCUSDT", window_seconds=None):
        """Create a Cache24PriceManager plus a PriceWindow subscribed to it."""
        mgr = _make_cache24_manager(symbol, entries, self.tmp)
        if window_seconds is None:
            window_seconds = len(entries) * 0.8
        pw = ta.PriceWindow.from_cache24(symbol, window_seconds, mgr)
        return pw, mgr

    def test_subscription_lifecycle_and_flags(self):
        with self.subTest(msg="subscription_flags"):
            entries = make_synthetic_price_entries(20)
            wired, _ = self._make_wired(entries)
            plain = ta.PriceWindow("BTCUSDT", 50)
            self.assertTrue(wired._subscribed_to_cache24)
            self.assertFalse(plain._subscribed_to_cache24)

        with self.subTest(msg="subscribe_method_directly"):
            entries = make_synthetic_price_entries(10)
            mgr = _make_cache24_manager("BTCUSDT", entries, self.tmp)
            pw = ta.PriceWindow("BTCUSDT", 20)
            self.assertFalse(pw._subscribed_to_cache24)
            pw.subscribe_to_cache24(mgr)
            self.assertTrue(pw._subscribed_to_cache24)
            mgr.on_price_update("BTCUSDT", int(time.time() * 1000), 88888.0)
            self.assertIn(88888.0, pw.prices)

        with self.subTest(msg="unsubscribe_stops_updates"):
            entries = make_synthetic_price_entries(10)
            pw, mgr = self._make_wired(entries, symbol="BTCUSDT")
            mgr.unsubscribe_price(pw)
            n_before = len(pw.prices)
            mgr.on_price_update("BTCUSDT", int(time.time() * 1000), 55555.0)
            self.assertEqual(len(pw.prices), n_before)

    def test_price_update_routing(self):
        with self.subTest(msg="direct_price_updates_filter_symbol"):
            entries = make_synthetic_price_entries(10)
            pw, _ = self._make_wired(entries, symbol="BTCUSDT")
            n_before = len(pw.prices)
            pw.on_price_update("ETHUSDT", int(time.time() * 1000), 3000.0)
            self.assertEqual(len(pw.prices), n_before)
            pw.on_price_update("BTCUSDT", int(time.time() * 1000), 99999.0)
            self.assertEqual(len(pw.prices), min(n_before + 1, pw.window_size))

        with self.subTest(msg="cache24_notifies_pricewindow"):
            entries = make_synthetic_price_entries(10)
            pw, mgr = self._make_wired(entries, symbol="BTCUSDT")
            n_before = len(pw.prices)
            ts_ms = int(time.time() * 1000)
            mgr.on_price_update("BTCUSDT", ts_ms, 77777.0)
            self.assertEqual(len(pw.prices), min(n_before + 1, pw.window_size))
            self.assertIn(77777.0, pw.prices)

        with self.subTest(msg="multiple_windows_same_cache24"):
            entries = make_synthetic_price_entries(50)
            mgr = _make_cache24_manager("BTCUSDT", entries, self.tmp)
            pw_small = ta.PriceWindow.from_cache24("BTCUSDT", 20 * 0.8, mgr)
            pw_big   = ta.PriceWindow.from_cache24("BTCUSDT", 50 * 0.8, mgr)

            ts_ms = int(time.time() * 1000)
            mgr.on_price_update("BTCUSDT", ts_ms, 12345.0)

            self.assertIn(12345.0, pw_small.prices)
            self.assertIn(12345.0, pw_big.prices)


# ===========================================================================
# WindowAnalyzer -- the metrics moved out of PriceWindow
# ===========================================================================

class TestWindowAnalyzer(unittest.TestCase):

    def test_window_analyzer_integration_and_api_surface(self):
        with self.subTest("api surface is lean"):
            pw = _window([100, 110, 105])
            an = ta.WindowAnalyzer(pw)
            for method in ("calculate_proximities", "calculate_slope_max_min",
                           "calculate_positions", "_analyze_price_movement",
                           "evaluate_buy_sell_opportunity",
                           "get_trend", "get_instant_trend"):
                with self.subTest(absent=method):
                    self.assertFalse(hasattr(pw, method))
                    self.assertFalse(hasattr(an, method))
            for method in ("get_min", "get_max", "get_short_trend"):
                with self.subTest(present=method):
                    self.assertTrue(hasattr(pw, method))
            for method in ("check_price_change", "calculate_acceleration"):
                with self.subTest(analyzer_present=method):
                    self.assertTrue(hasattr(an, method))

    def test_analyzer_gradients_and_noise(self):
        with self.subTest("recent gradient cases"):
            cases = (
                ("up", [100 + i for i in range(20)], 1),
                ("down", [200 - i for i in range(20)], -1),
                ("insufficient", [100.0], 0),
            )
            for label, prices, expected_sign in cases:
                with self.subTest(case=label):
                    gradient = _window(prices).get_recent_gradient()
                    if expected_sign == 0:
                        self.assertEqual(gradient, 0.0)
                    else:
                        self.assertGreater(gradient * expected_sign, 0)

        with self.subTest("noise epsilon cases"):
            random.seed(1)
            constant = _window([100.0] * 20).get_noise_epsilon()
            volatile = _window([100 + random.uniform(-5, 5) for _ in range(30)]).get_noise_epsilon()
            calm = _window([100 + (i % 2) * 0.1 for i in range(30)])
            wild = _window([100 + (i % 2) * 10 for i in range(30)])
            insufficient = _window([100.0, 101.0]).get_noise_epsilon()
            self.assertAlmostEqual(constant, 0.0, places=6)
            self.assertGreater(volatile, 0.0)
            self.assertLess(calm.get_noise_epsilon(), wild.get_noise_epsilon())
            self.assertEqual(insufficient, 0.0)

    def test_analyzer_price_movement_and_evaluations(self):
        with self.subTest("check price change cases"):
            cases = (
                ("below", [100.0, 100.05, 100.02], 5.0, True, None),
                ("above", [100.0, 100.0, 110.0], 1.0, False, None),
                ("insufficient", [100.0], 1.0, True, 1),
            )
            for label, prices, threshold, expect_zero, expected_pos in cases:
                with self.subTest(case=label):
                    slope, position = ta.WindowAnalyzer(_window(prices)).check_price_change(threshold)
                    self.assertEqual(slope, 0) if expect_zero else self.assertNotEqual(slope, 0)
                    if expected_pos is not None:
                        self.assertEqual(position, expected_pos)

        with self.subTest("analyzer shares window mutation"):
            pw = _window([100, 101, 102])
            an = ta.WindowAnalyzer(pw)
            before = pw.get_max()
            pw.process_price(200.0)
            self.assertGreater(pw.get_max(), before)
            self.assertIs(an.window, pw)


# ===========================================================================
# TrendCoordinator -- event-driven + heartbeat + cache
# ===========================================================================

class TestTrendCoordinator(TempDirTestCase):

    def setUp(self):
        super().setUp()
        entries = make_synthetic_price_entries(60, interval_ms=800)
        self.cache24 = _make_cache24_manager("BTCUSDT", entries, self.tmp)

        fname = os.path.join(self.tmp, "cp.json")
        self.cpm = cm.CacheCurrentPriceManager(
            sync_ts=9999, symbols=["BTCUSDT"],
            filename=fname, ws_manager=None, api_client=mock_bapi,
        )
        self.cpm.on_items_update("BTCUSDT", [[int(time.time() * 1000), 60000.0]])

        # The manager owns the windows + calc + cross-process cache
        self.mgr = cm.CacheShortTrendManager(["BTCUSDT"], os.path.join(self.tmp, "trend.json"))
        self.mgr.start_computation({"BTCUSDT": self.cache24}, self.cpm)
        self._regime_patcher = patch.object(ta.mkt, "market_regime_context", return_value=None)
        self._regime_patcher.start()
        self.addCleanup(self._regime_patcher.stop)

    def _make_coord(self):
        return ta.TrendCoordinator(
            symbols=["BTCUSDT"],
            instant_mgr=self.mgr,
            current_price_mgr=self.cpm,
            cache24_managers={"BTCUSDT": self.cache24},
            min_interval=2.0, max_interval=30.0,
        )

    def test_coordinator_and_manager_lifecycle_and_snapshots(self):
        with self.subTest("manager owns windows"):
            self.assertIsNotNone(self.mgr.get_window("BTCUSDT"))
            self.assertIsNotNone(self.mgr.get_analyzer("BTCUSDT"))
            self.assertGreater(len(self.mgr.get_window("BTCUSDT").prices), 0)

        with self.subTest("coordinator and windows subscribed to cache24"):
            coord = self._make_coord()
            self.assertIn(coord, self.cache24._price_subscribers)
            self.assertTrue(self.mgr.get_window("BTCUSDT")._subscribed_to_cache24)
            self.assertTrue(self.mgr.get_window("BTCUSDT", self.mgr.window_big_sec)._subscribed_to_cache24)

        with self.subTest("evaluation cache lifecycle"):
            coord = self._make_coord()
            self.assertIsNone(coord.instant_mgr.get_snapshot("BTCUSDT"))
            snap = coord.evaluate("BTCUSDT")
            self.assertIsNotNone(snap)
            cached = coord.instant_mgr.get_snapshot("BTCUSDT")
            for key in ("final_trend", "growth_coefficient", "slope_full",
                        "gradient_recent", "slope_small", "slope_big",
                        "pos", "current_price", "ts"):
                with self.subTest(field=key):
                    self.assertIn(key, cached)
            self.assertNotIn("slope_max_min", cached)
            self.assertFalse(coord._dirty["BTCUSDT"])
            manager_snapshot = self.mgr.get_snapshot("BTCUSDT")
            self.assertIsNotNone(manager_snapshot)
            self.assertIn("slope_big", manager_snapshot)

        with self.subTest("manager tick publishes instant gradient"):
            self.mgr.on_price_update("BTCUSDT", int(time.time() * 1000), 60500.0)
            snap = self.mgr.get_snapshot("BTCUSDT")
            self.assertIsNotNone(snap)
            self.assertIn("gradient_recent_fast", snap)
            self.assertIn("epsilon", snap)
            self.assertEqual(snap["current_price"], 60500.0)

    def test_coordinator_due_dirty_and_run_loop(self):
        with self.subTest("dirty set on price update"):
            coord = self._make_coord()
            coord._dirty["BTCUSDT"] = False
            coord.on_price_update("BTCUSDT", int(time.time() * 1000), 60001.0)
            self.assertTrue(coord._dirty["BTCUSDT"])
            self.assertTrue(coord._event.is_set())

        with self.subTest("due policy for dirty and heartbeat"):
            coord = self._make_coord()
            now = time.time()
            coord._last_eval["BTCUSDT"] = now
            coord._dirty["BTCUSDT"] = True
            self.assertFalse(coord._is_due("BTCUSDT", now + 0.5))
            self.assertTrue(coord._is_due("BTCUSDT", now + 2.5))
            coord._dirty["BTCUSDT"] = False
            self.assertTrue(coord._is_due("BTCUSDT", now + 31.0))
            self.assertFalse(coord._is_due("BTCUSDT", now + 5.0))

        with self.subTest("tick updates window and marks dirty"):
            coord = self._make_coord()
            coord._dirty["BTCUSDT"] = False
            win = self.mgr.get_window("BTCUSDT")
            self.cache24.on_price_update("BTCUSDT", int(time.time() * 1000), 61234.0)
            self.assertTrue(coord._dirty["BTCUSDT"])
            self.assertIn(61234.0, win.prices)

        with self.subTest("stop wakes run loop"):
            coord = self._make_coord()
            coord._last_eval["BTCUSDT"] = time.time()
            coord._dirty["BTCUSDT"] = False
            thread = threading.Thread(target=coord.run)
            thread.start()
            time.sleep(0.02)
            coord.stop()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())

            coord_cold = self._make_coord()
            thread_cold = threading.Thread(target=coord_cold.run)
            thread_cold.start()
            coord_cold.stop()
            thread_cold.join(timeout=2)
            self.assertFalse(thread_cold.is_alive())

        with self.subTest("an evaluation error prints its stack once per retry interval"):
            coord = self._make_coord()
            failures = []

            def _boom(_symbol):
                failures.append(1)
                if len(failures) >= 3:
                    coord._stop.set()
                raise RuntimeError("guard exploded")

            coord.evaluate = _boom
            with patch.object(ta, "_BOUNDED_TRACE_TS", {}), patch.object(ta.traceback, "print_exc") as mock_stack:
                coord.run()
            self.assertEqual(len(failures), 3)
            mock_stack.assert_called_once()

    def test_coordinator_validation_and_rejection_rules(self):
        with self.subTest("invalid intervals fail fast and symbols deduplicated"):
            for minimum, maximum in ((0, 30), (-1, 30), (31, 30), (1, float("nan"))):
                with self.subTest(minimum=minimum, maximum=maximum):
                    with self.assertRaises(ValueError):
                        ta.TrendCoordinator(
                            ["BTCUSDT"], self.mgr, self.cpm,
                            min_interval=minimum, max_interval=maximum,
                        )
            coord = ta.TrendCoordinator(
                ["BTCUSDT", "BTCUSDT"], self.mgr, self.cpm,
                min_interval=1, max_interval=2,
            )
            self.assertEqual(coord.symbols, ["BTCUSDT"])

        with self.subTest("invalid price is not evaluated"):
            coord = self._make_coord()
            with (patch.object(self.cpm, "get_price", return_value=[time.time() * 1000, float("nan")]),
                  patch.object(ta, "handle_symbol") as handle):
                self.assertIsNone(coord.evaluate("BTCUSDT"))
            handle.assert_not_called()

        with self.subTest("stale or future price is not evaluated"):
            coord = self._make_coord()
            now_ms = time.time() * 1000
            with patch.object(ta, "handle_symbol") as handle:
                for timestamp in (now_ms - self.cpm.STALE_THRESHOLD_MS - 1, now_ms + 5_000):
                    with self.subTest(timestamp=timestamp):
                        with patch.object(self.cpm, "get_price", return_value=[timestamp, 60_000.0]):
                            self.assertIsNone(coord.evaluate("BTCUSDT"))
            handle.assert_not_called()

    def test_concurrent_update_and_read_no_crash(self):
        """A WS thread updates the window while the evaluation reads it."""
        coord = self._make_coord()
        stop = threading.Event()
        errors = []

        def writer():
            i = 0
            while not stop.is_set():
                try:
                    self.cache24.on_price_update("BTCUSDT", int(time.time() * 1000), 60000.0 + (i % 50))
                except Exception as e:
                    errors.append(("writer", e))
                i += 1

        def reader():
            while not stop.is_set():
                try:
                    coord.evaluate("BTCUSDT")
                    self.mgr.get_short_trend("BTCUSDT")
                    self.mgr.get_analyzer("BTCUSDT").check_price_change(0.7)
                except Exception as e:
                    errors.append(("reader", e))

        threads = [
            threading.Thread(target=writer, name="writer"),
            threading.Thread(target=reader, name="reader_1"),
            threading.Thread(target=reader, name="reader_2"),
        ]
        for th in threads:
            th.start()
        time.sleep(1.0)
        stop.set()
        for th in threads:
            th.join(timeout=5)
        self.assertEqual(errors, [], f"concurrency errors: {errors[:3]}")


class TestTrackAndPlaceOrder(unittest.TestCase):
    def setUp(self):
        ta._symbol_order_ids.clear()
        ta._SYMBOL_TICK_SIZE_CACHE.clear()
        self.addCleanup(ta._SYMBOL_TICK_SIZE_CACHE.clear)
        # A signal is placed only for a fire symbol the Kalman gate lets through, at an offset scaled by the
        # venue tick (a network read): the tests stand on that path with a known gate and a zero tick.
        for target, name, value in (
            (ta, "TRADEALL_FIRE_SYMBOLS", {"BTCUSDT", "TAOUSDC", "HYPEUSD", "ARBUSDC"}),
            (ta, "_kalman_gate_blocks", MagicMock(return_value=(False, "off", None))),
            (ta.mkt, "price_tick_size", MagicMock(return_value=0.0)),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_buy_cancels_expired_applies_discount_and_tracks_order(self):
        with patch.object(ta.api, "cancel_expired_orders") as mock_exp, \
             patch.object(ta.alert, "notify") as mock_notify, \
             patch.object(ta, "_fire_order", return_value={"orderId": 1001}) as mock_fire:
            order_ids = ta.track_and_place_order("BUY", "BTCUSDT", 1, 100.0, 100.0)
            mock_exp.assert_called_once_with("BUY", "BTCUSDT", ta.EXP_TIME_BUY_ORDER, allowed_owners={"tradeall"})
            mock_fire.assert_called_once_with(
                "BTCUSDT", "BUY", 100.0 * (1.0 + ta.order_lifecycle.MONITOR_MIN_PROC / 100.0), "trend_signal"
            )
            # Placement alerts are centralized in monitororder, not emitted from tradeall
            mock_notify.assert_not_called()
            self.assertEqual(order_ids, [1001])
            self.assertEqual(ta._symbol_order_ids["BTCUSDT"], [1001])

    def test_sell_cancels_expired_applies_premium_and_tracks_order(self):
        with patch.object(ta.api, "cancel_expired_orders") as mock_exp, \
             patch.object(ta.alert, "notify") as mock_notify, \
             patch.object(ta, "_fire_order", return_value={"orderId": 2002}) as mock_fire:
            order_ids = ta.track_and_place_order("SELL", "BTCUSDT", 1, 100.0, 100.0)
            mock_exp.assert_called_once_with("SELL", "BTCUSDT", ta.EXP_TIME_SELL_ORDER, allowed_owners={"tradeall"})
            mock_fire.assert_called_once_with(
                "BTCUSDT", "SELL", 100.0 * (1.0 - ta.order_lifecycle.MONITOR_MIN_PROC / 100.0), "trend_signal"
            )
            # Placement alerts are centralized in monitororder, not emitted from tradeall
            mock_notify.assert_not_called()
            self.assertEqual(order_ids, [2002])

    def test_track_and_place_order_scales_entry_offset_by_tick_size(self):
        ta._SYMBOL_TICK_SIZE_CACHE.clear()
        with patch.object(ta.api, "cancel_expired_orders"), \
             patch.object(ta.mkt, "price_tick_size", return_value=0.10), \
             patch.object(ta, "_fire_order", return_value={"orderId": 2003}) as mock_fire:
            ta.track_and_place_order("BUY", "TAOUSDC", 1, 200.0, 200.0)
            eff_min, _, _, _ = ta.order_lifecycle.resolve_dynamic_reprice_bounds("TAOUSDC", 200.0, tick_size=0.10)
            mock_fire.assert_called_once_with(
                "TAOUSDC", "BUY", 200.0 * (1.0 + eff_min / 100.0), "trend_signal"
            )

    def test_kraken_crypto_stays_passive_and_fire_order_sets_smart_false_and_fee_aware_post_only(self):
        with patch.object(ta.api, "cancel_expired_orders"), \
             patch.dict(ta.PROVIDER_BY_SYMBOL, {"HYPEUSD": "kraken"}, clear=False), \
             patch.object(ta, "_fire_order", return_value={"orderId": 3003}) as mock_fire:
            ta.track_and_place_order("BUY", "HYPEUSD", 1, 100.0, 100.0)
            mock_fire.assert_called_once_with(
                "HYPEUSD", "BUY", 100.0 * (1.0 - ta.order_lifecycle.MONITOR_MIN_PROC / 100.0), "trend_signal"
            )

        with patch.object(ta, "TRADEALL_FIRE_SYMBOLS", {"TAOUSDC", "HYPEUSD"}), \
             patch.dict(ta.PROVIDER_BY_SYMBOL, {"TAOUSDC": "binance", "HYPEUSD": "kraken"}, clear=False), \
             patch.object(ta, "_kalman_gate_blocks", return_value=(False, "off", None)), \
             patch.object(ta.mkt, "place", return_value={"orderId": 4004}) as mock_place:
            ta._fire_order("TAOUSDC", "BUY", 100.08, "trend_signal")
            self.assertIs(mock_place.call_args.kwargs["smart"], False)
            self.assertIs(mock_place.call_args.kwargs["post_only"], False)
            self.assertIs(mock_place.call_args.kwargs["wait_for_trend"], False)

            ta._fire_order("HYPEUSD", "BUY", 99.92, "trend_signal")
            self.assertIs(mock_place.call_args.kwargs["smart"], False)
            self.assertIs(mock_place.call_args.kwargs["post_only"], True)

    def test_order_skipped_or_refused_does_not_alert(self):
        with patch.object(ta.api, "cancel_expired_orders"), \
             patch.object(ta.alert, "notify") as mock_notify, \
             patch.object(ta, "_fire_order", return_value=None):
            order_ids = ta.track_and_place_order("SELL", "ARBUSDC", 1, 0.21, 0.21, reason="trend_confirmed_down")
            mock_notify.assert_not_called()
            self.assertEqual(order_ids, [])

    def test_cancels_previous_order_without_duplicate_alert_when_filled(self):
        with patch.object(ta.mkt, "cancel_order", side_effect=RuntimeError("filled")) as mock_cancel, \
             patch.object(ta.alert, "notify") as mock_notify, \
             patch.object(ta, "_fire_order", return_value={"orderId": 3003}):
            existing = [9999]
            order_ids = ta.track_and_place_order("BUY", "BTCUSDT", 2, 100.0, 100.0, order_ids=existing)
            mock_cancel.assert_called_once_with("BTCUSDT", "9999")
            # Redundant placement and execution alerts are centralized in monitororder and monitortrades
            mock_notify.assert_not_called()
            self.assertEqual(order_ids, [3003])

    def test_hold_does_not_fire_or_cancel(self):
        with patch.object(ta.mkt, "cancel_order") as mock_cancel, \
             patch.object(ta.alert, "notify") as mock_notify, \
             patch.object(ta, "_fire_order") as mock_fire:
            existing = [777]
            order_ids = ta.track_and_place_order("HOLD", "BTCUSDT", 1, 100.0, 100.0, order_ids=existing)
            mock_cancel.assert_not_called()
            mock_fire.assert_not_called()
            mock_notify.assert_not_called()
            self.assertEqual(order_ids, [777])

    def test_kalman_blocked_or_disallowed_signal_preserves_existing_venue_orders(self):
        existing = [8888]
        with patch.object(ta, "TRADEALL_FIRE_SYMBOLS", {"BTCUSDT"}), \
             patch.object(ta, "_kalman_gate_blocks", return_value=(True, "strict", -1)), \
             patch.object(ta, "GATE_OUTCOME_LOG", MagicMock()), \
             patch.object(ta.mkt, "cancel_order") as mock_cancel, \
             patch.object(ta.api, "cancel_expired_orders") as mock_exp, \
             patch.object(ta.mkt, "place") as mock_place:
            res = ta.track_and_place_order("BUY", "BTCUSDT", 1, 100.0, 100.0, order_ids=existing)
            self.assertEqual(res, [])
            self.assertEqual(existing, [8888])
            mock_cancel.assert_not_called()
            mock_exp.assert_not_called()
            mock_place.assert_not_called()


class TestLogicSmall(unittest.TestCase):
    def setUp(self):
        # Panic-exit logic is tested in isolation; production disables it (deterministic
        # bots are profit-only), so the flag is patch-enabled here independent of config.env.
        self._panic_flag = patch.object(ta, "ACCEL_LOSS_SELL_ENABLED", True)
        self._panic_flag.start()

    def tearDown(self):
        self._panic_flag.stop()

    def test_logic_small_fires_buy_on_positive_surge(self):
        trend_state = ta.TrendState(300, 300)
        with patch.object(ta, "track_and_place_order", return_value=[123]) as mock_order:
            ta.logic_small("SMALL", True, "BTCUSDT", 1, 4.0, trend_state, 60000.0)
            mock_order.assert_called_once_with(
                "BUY", "BTCUSDT", 1, 60000.0, 60000.0,
                reason="small_window_surge_up",
                safeback_seconds=ta.FIRE_SAFEBACK_SEC, force=False,
                cancelorders=True, hours=0.3, regime_context=None
            )
            self.assertEqual(trend_state.state, "UP")
            self.assertEqual(trend_state._confirmed_count_up, 1)

    def test_logic_small_fires_sell_on_negative_plunge(self):
        trend_state = ta.TrendState(300, 300)
        with patch.object(ta, "track_and_place_order", return_value=[456]) as mock_order:
            ta.logic_small("SMALL", True, "BTCUSDT", -1, -4.0, trend_state, 60000.0)
            mock_order.assert_called_once_with(
                "SELL", "BTCUSDT", 1, 60000.0, 60000.0,
                reason="small_window_plunge_down",
                safeback_seconds=ta.FIRE_SAFEBACK_SEC, force=False,
                cancelorders=True, hours=0.3, regime_context=None
            )
            self.assertEqual(trend_state.state, "DOWN")
            self.assertEqual(trend_state._confirmed_count_down, 1)

    def test_logic_small_respects_enable_and_threshold(self):
        trend_state = ta.TrendState(300, 300)
        with patch.object(ta, "track_and_place_order") as mock_order:
            # Below threshold
            ta.logic_small("SMALL", True, "BTCUSDT", 1, ta.SMALL_SLOPE_THRESHOLD - 0.5, trend_state, 60000.0)
            mock_order.assert_not_called()
            # Disabled
            ta.logic_small("SMALL", False, "BTCUSDT", 1, 4.0, trend_state, 60000.0)
            mock_order.assert_not_called()

    def test_logic_small_fires_sell_on_acceleration_plunge(self):
        trend_state = ta.TrendState(300, 300)
        pw = MagicMock()
        pw.calculate_acceleration.side_effect = [(-0.45, -0.35), (-0.30, -0.10)]
        with patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            mock_order.assert_called_once_with(
                "SELL", "TAOUSDC", 1, 275.0, 275.0,
                reason="accel_plunge_down",
                safeback_seconds=ta.FIRE_SAFEBACK_SEC, force=False,
                cancelorders=True, hours=0.3, regime_context=None
            )
            self.assertEqual(trend_state.state, "DOWN")
            self.assertEqual(trend_state._confirmed_count_down, 1)

    def test_logic_small_extreme_accel_plunge_passes_atr_scaled_loss_cap(self):
        trend_state = ta.TrendState(300, 300)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()
        pw = MagicMock()
        pw.calculate_acceleration.return_value = (-1.0, -0.8)
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            # Persistence filter: the cap needs MIN_TICKS consecutive extreme observations.
            # Earlier ticks fire the normal (uncapped) signal or are retry-throttled.
            for _ in range(ta.ACCEL_LOSS_SELL_MIN_TICKS):
                ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 2)
            self.assertNotIn("profit_margin", mock_order.call_args_list[0].kwargs)
            self.assertNotIn("bypass_guards", mock_order.call_args_list[0].kwargs)
            self.assertNotIn("ttl_sec", mock_order.call_args_list[0].kwargs)
            kwargs = mock_order.call_args.kwargs
            self.assertEqual(kwargs.get("reason"), "accel_plunge_down")
            # X_sym = clamp(8 x (1.48 x 0.5), 3, 8) = 5.92
            self.assertAlmostEqual(kwargs.get("profit_margin"), -5.92, places=6)
            # Risk-reducing panic SELL bypasses the exhausted 24h weight limit (G_QLIMIT1 only).
            self.assertEqual(kwargs.get("bypass_guards"), ["G_QLIMIT1"])
            # Panic exit expires quickly so a deferred order cannot fill days after the crash.
            self.assertEqual(kwargs.get("ttl_sec"), ta.ACCEL_LOSS_SELL_RETRY_TTL_SEC)
            # Its own kind keeps it out of the queue entry the normal signals share.
            self.assertEqual(kwargs.get("kind"), "accel_loss_exit")
            self.assertNotIn("kind", mock_order.call_args_list[0].kwargs)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()

    def test_logic_small_panic_exit_bypasses_normal_retry_throttle(self):
        """Bug regression: a prior normal-signal attempt must not discard the matured panic exit."""
        clock = [1000.0]
        trend_state = ta.TrendState(300, 300, now_fn=lambda: clock[0])
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()
        pw = MagicMock()
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            # Normal accel signal fires first (G_PROF would block the loss) and starts the 6m throttle.
            pw.calculate_acceleration.return_value = (-0.45, -0.35)
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 1)
            self.assertNotIn("profit_margin", mock_order.call_args.kwargs)
            # Extreme tier matures 3s later, well inside the 6m throttle: the capped panic
            # exit bypasses the per-trend limits and reaches the pipeline.
            pw.calculate_acceleration.return_value = (-1.0, -0.8)
            for t in (1001.0, 1002.0, 1003.0):
                clock[0] = t
                ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 2)
            self.assertAlmostEqual(mock_order.call_args.kwargs.get("profit_margin"), -5.92, places=6)
            self.assertEqual(mock_order.call_args.kwargs.get("bypass_guards"), ["G_QLIMIT1"])
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()

    def test_logic_small_momentum_plunge_gets_panic_cap(self):
        """Bug regression: slope < -SMALL_SLOPE_THRESHOLD must not escape the extreme-tier cap."""
        clock = [1000.0]
        trend_state = ta.TrendState(300, 300, now_fn=lambda: clock[0])
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()
        pw = MagicMock()
        pw.calculate_acceleration.return_value = (-1.0, -0.8)
        steep_slope = -(ta.SMALL_SLOPE_THRESHOLD + 0.75)
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            for t in (1000.0, 1001.0, 1002.0):
                clock[0] = t
                ta.logic_small("SMALL", True, "TAOUSDC", -1, steep_slope, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 2)
            kwargs = mock_order.call_args.kwargs
            self.assertEqual(kwargs.get("reason"), "small_window_plunge_down")
            self.assertAlmostEqual(kwargs.get("profit_margin"), -5.92, places=6)
            self.assertEqual(kwargs.get("bypass_guards"), ["G_QLIMIT1"])
            self.assertEqual(kwargs.get("ttl_sec"), ta.ACCEL_LOSS_SELL_RETRY_TTL_SEC)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()

    def test_logic_small_panic_cooldown_not_burned_without_fire(self):
        """Bug regression: extreme observations that never reach a fire branch must not burn the cooldown."""
        clock = [1000.0]
        trend_state = ta.TrendState(300, 300, now_fn=lambda: clock[0])
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()
        pw = MagicMock()
        pw.calculate_acceleration.return_value = (-1.0, -0.8)
        tiny_slope = -(ta.PRICE_CHANGE_THRESHOLD_EUR / 2.0)
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            # Extreme kinematics persist 3 ticks, but the slope is below both fire thresholds.
            for t in (1000.0, 1001.0, 1002.0):
                clock[0] = t
                ta.logic_small("SMALL", True, "TAOUSDC", -1, tiny_slope, trend_state, 275.0, price_window=pw)
            mock_order.assert_not_called()
            self.assertIsNone(ta._ACCEL_LOSS_SELL_LAST_TS.get("TAOUSDC"))
            # A real plunge signal now fires with the cap: streak matured, cooldown still intact.
            clock[0] = 1003.0
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 1)
            self.assertAlmostEqual(mock_order.call_args.kwargs.get("profit_margin"), -5.92, places=6)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()

    def test_logic_small_panic_cooldown_refunded_on_guard_refusal(self):
        """Bug regression: a refused panic SELL (loss cap / stale price) must not burn the
        30-min cooldown with no exit order placed; a later accepted exit records it normally."""
        clock = [1000.0]
        trend_state = ta.TrendState(300, 300, now_fn=lambda: clock[0])
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()
        pw = MagicMock()
        pw.calculate_acceleration.return_value = (-1.0, -0.8)
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=None) as mock_order:
            for t in (1000.0, 1001.0, 1002.0):
                clock[0] = t
                ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            # The matured panic SELL was attempted (cap kwargs) but the provider refused it.
            self.assertTrue(any("profit_margin" in c.kwargs for c in mock_order.call_args_list))
            # Cooldown refunded: no 30-min lockout recorded for the refused exit.
            self.assertIsNone(ta._ACCEL_LOSS_SELL_LAST_TS.get("TAOUSDC"))
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=[789]):
            clock[0] = 1003.0
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(ta._ACCEL_LOSS_SELL_LAST_TS.get("TAOUSDC"), 1003.0)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()

    def test_logic_small_extreme_accel_cooldown_blocks_repeat_cap(self):
        clock = [1000.0]
        trend_state = ta.TrendState(300, 300, now_fn=lambda: clock[0])
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()
        pw = MagicMock()
        pw.calculate_acceleration.return_value = (-1.0, -0.8)

        def extreme_ticks(n):
            for _ in range(n):
                ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
                clock[0] += 1.0

        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            extreme_ticks(ta.ACCEL_LOSS_SELL_MIN_TICKS)
            # t=1000 normal fire, t=1002 capped panic fire (cooldown recorded).
            self.assertEqual(mock_order.call_count, 2)
            self.assertIn("profit_margin", mock_order.call_args.kwargs)
            # Past FIRE_MIN_RETRY_INTERVAL (360s): fires again, but the panic cooldown
            # (1800s) keeps the normal G_PROF margin.
            clock[0] = 1400.0
            extreme_ticks(ta.ACCEL_LOSS_SELL_MIN_TICKS)
            self.assertEqual(mock_order.call_count, 3)
            self.assertNotIn("profit_margin", mock_order.call_args.kwargs)
            # Panic cooldown elapsed: the cap applies again.
            clock[0] = 2900.0
            extreme_ticks(ta.ACCEL_LOSS_SELL_MIN_TICKS)
            self.assertEqual(mock_order.call_count, 4)
            self.assertIn("profit_margin", mock_order.call_args.kwargs)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()

    def test_logic_small_extreme_wick_resets_streak(self):
        clock = [1000.0]
        trend_state = ta.TrendState(300, 300, now_fn=lambda: clock[0])
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()
        pw = MagicMock()
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48), \
             patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            pw.calculate_acceleration.return_value = (-1.0, -0.8)
            # Two extreme ticks: normal fire at t=1000, streak=2 at t=1001 (throttled).
            for t in (1000.0, 1001.0):
                clock[0] = t
                ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 1)
            # A non-extreme evaluation breaks the streak.
            pw.calculate_acceleration.return_value = (-0.45, -0.35)
            clock[0] = 1002.0
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(ta._ACCEL_LOSS_SELL_STREAK.get("TAOUSDC"), 0)
            # The wick restarted: at t=1400 the first fresh extreme tick fires NORMAL
            # (no cap), proving the streak did not survive the reset.
            pw.calculate_acceleration.return_value = (-1.0, -0.8)
            for t in (1400.0, 1401.0):
                clock[0] = t
                ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 2)
            self.assertNotIn("profit_margin", mock_order.call_args.kwargs)
            # Third fresh extreme observation earns the cap.
            clock[0] = 1402.0
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 3)
            self.assertIn("profit_margin", mock_order.call_args.kwargs)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        ta._ACCEL_LOSS_SELL_STREAK.clear()

    def test_resolve_accel_loss_cap_pct_atr_clamp_and_fallback(self):
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=1.48):
            self.assertAlmostEqual(ta._resolve_accel_loss_cap_pct("TAOUSDC"), 5.92, places=6)
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=0.2):
            self.assertEqual(ta._resolve_accel_loss_cap_pct("TAOUSDC"), ta.ACCEL_LOSS_SELL_MIN_LOSS_PCT)
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=4.0):
            self.assertEqual(ta._resolve_accel_loss_cap_pct("TAOUSDC"), ta.ACCEL_LOSS_SELL_MAX_LOSS_PCT)
        with patch.object(ta, "resolve_cached_volatility_1h_pct", return_value=None):
            self.assertEqual(ta._resolve_accel_loss_cap_pct("TAOUSDC"), ta.ACCEL_LOSS_SELL_MIN_LOSS_PCT)

    def test_logic_small_extreme_surge_buy_never_gets_loss_cap(self):
        trend_state = ta.TrendState(300, 300)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        pw = MagicMock()
        pw.calculate_acceleration.side_effect = [(1.0, 0.8), (0.5, 0.2)]
        with patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            ta.logic_small("SMALL", True, "TAOUSDC", 1, 1.25, trend_state, 275.0, price_window=pw)
            kwargs = mock_order.call_args.kwargs
            self.assertEqual(kwargs.get("reason"), "accel_surge_up")
            self.assertNotIn("profit_margin", kwargs)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()

    def test_logic_small_loss_sell_disabled_keeps_normal_margin(self):
        trend_state = ta.TrendState(300, 300)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()
        pw = MagicMock()
        pw.calculate_acceleration.side_effect = [(-1.0, -0.8), (-0.5, -0.2)]
        with patch.object(ta, "ACCEL_LOSS_SELL_ENABLED", False), \
             patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 275.0, price_window=pw)
            self.assertNotIn("profit_margin", mock_order.call_args.kwargs)
        ta._ACCEL_LOSS_SELL_LAST_TS.clear()

    def test_logic_small_resets_fire_limit_after_trend_expiration_or_direction_flip(self):
        clock = [1000.0]
        trend_state = ta.TrendState(21.0, 222.0, now_fn=lambda: clock[0])
        pw = MagicMock()
        pw.calculate_acceleration.return_value = (-0.45, -0.35)
        with patch.object(ta, "track_and_place_order", return_value=[789]) as mock_order:
            # First DOWN acceleration impulse fires
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 218.0, price_window=pw)
            self.assertEqual(mock_order.call_count, 1)
            self.assertEqual(trend_state._confirmed_count_down, 1)

            # Same impulse 5s later (< 21s expiration) is throttled by FIRE_MAX_PER_TREND
            clock[0] = 1005.0
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 217.9, price_window=pw)
            self.assertEqual(mock_order.call_count, 1)
            self.assertEqual(trend_state.confirm_count, 2)

            # New impulse 30s later (> 21s expiration) starts a fresh DOWN trend and fires again
            clock[0] = 1036.0
            ta.logic_small("SMALL", True, "TAOUSDC", -1, -1.25, trend_state, 218.3, price_window=pw)
            self.assertEqual(mock_order.call_count, 2)
            self.assertEqual(trend_state.confirm_count, 1)
            self.assertEqual(trend_state._confirmed_count_down, 1)

            # Immediate direction flip to UP starts a fresh UP trend and fires
            clock[0] = 1040.0
            ta.logic_small("SMALL", True, "TAOUSDC", 1, 4.0, trend_state, 219.0)
            self.assertEqual(mock_order.call_count, 3)
            self.assertEqual(trend_state.state, "UP")
            self.assertEqual(trend_state._confirmed_count_up, 1)


# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def test_order_retry_enqueue_sanitizes_nan_bool_requested_price_ref_price_and_iter44_s3(monkeypatch, tmp_path):
    """[ITER44 #3] order_retry: enqueue sanitizes NaN/bool requested_price & ref_price, and is_expired/is_due reject bool now."""
    # 3. order_retry: enqueue sanitizes NaN/bool requested_price & ref_price, and is_expired/is_due reject bool now
    monkeypatch.setattr(order_retry, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(order_retry, "LOCK_FILE", str(tmp_path / "q.lock"))
    rid = order_retry.enqueue(
        "BTCUSDC",
        "BUY",
        0.25,
        requested_price=float("nan"),
        ref_price=True,
        failure_reason="profit_guard",
        now=1700000000.0,
    )
    assert rid is not None
    loaded = order_retry.get(rid)
    assert loaded["requested_price"] is None
    assert loaded["ref_price"] is None
    assert order_retry.is_expired(loaded, now=True) is True
    assert order_retry.is_due(loaded, now=True) is False
    assert order_retry.resolve_accepted_order("BTCUSDC", True) is False
    assert order_retry.get_accepted_order_ids_for_owner(True, "tradeall") == []

def test_pricewindow_windowanalyzer_iter54_s4():
    """[ITER54 #4] PriceWindow & WindowAnalyzer."""
    # 4. PriceWindow & WindowAnalyzer
    pw = PriceWindow("BTCUSDC", window_size=True, sample_rate_sec=float("nan"), window_seconds=True)
    assert pw.window_size == 10
    assert pw.window_seconds is None
    for p in (100.0, 101.0, 102.0, 103.0):
        pw.process_price(p)
    eps_default = pw.get_noise_epsilon(1.0)
    assert pw.get_noise_epsilon(float("nan")) == eps_default
    assert pw.get_noise_epsilon(True) == eps_default

    wa = WindowAnalyzer(pw)
    assert wa.check_price_change(float("nan")) == (0, 0)
    assert wa.check_price_change(True) == (0, 0)

def test_pricewindow_symbol_clamps_to_while_bool_nan_inf_iter55_s1():
    """[ITER55 #1] PriceWindow(symbol, 0) clamps to 1, while bool/NaN/Inf fall back to 10."""
    # 1. PriceWindow(symbol, 0) clamps to 1, while bool/NaN/Inf fall back to 10
    assert PriceWindow("BTCUSDC", 0).window_size == 1
    assert PriceWindow("BTCUSDC", -5).window_size == 1
    assert PriceWindow("BTCUSDC", True).window_size == 10
    assert PriceWindow("BTCUSDC", float("nan")).window_size == 10

def test_tradeall_observe_format_state_text_does_not_treat_bool_as_trend_iter55_s2(tmp_path):
    """[ITER55 #2] tradeall_observe: format_state_text does not treat bool as 1/0 trend, and backtest loaders reject NaN/Inf."""
    # 2. tradeall_observe: format_state_text does not treat bool as 1/0 trend, and backtest loaders reject NaN/Inf
    txt = format_state_text({"final_trend": True, "trend_fast": False, "kalman_trend": True}, "HDR")
    assert "trend:     ?" in txt
    assert "fast:      ?" in txt
    assert "kalman:    ?" in txt

    shadow_rows = [
        ["nan", "BTCUSDC", "kalman", "trend_start", "1", "0", "95000.0", "0.1", "0.02"],
        ["1700000000", "BTCUSDC", "kalman", "trend_start", "1", "0", "nan", "0.1", "0.02"],
        ["1700000000", "BTCUSDC", "kalman", "trend_start", "1", "0", "95000.0", "0.1", "0.02"],
    ]
    parsed_sh = _parse_shadow_rows(shadow_rows, "BTCUSDC")
    assert len(parsed_sh) == 1
    assert parsed_sh[0]["ts"] == 1700000000.0

    (tmp_path / "tradeall_price_samples.log").write_text("nan|BTCUSDC|95000\n1700000000|BTCUSDC|nan\n1700000000|BTCUSDC|95000\n")
    assert load_backtest_price_samples(str(tmp_path), "BTCUSDC") == ([1700000000.0], [95000.0])

    (tmp_path / "tradeall_decisions.log").write_text("nan|BTCUSDC|trend_start|UP|HOLD|95000|1\n1700000000|BTCUSDC|trend_start|UP|HOLD|95000|1\n")
    assert len(load_backtest_trend_starts(str(tmp_path), "BTCUSDC")) == 1

    (tmp_path / "order_outcomes.log").write_text("nan|BTCUSDC|BUY|95000|0.1|accepted||tradeall.py|trend_buy\n1700000000|BTCUSDC|BUY|95000|0.1|accepted||tradeall.py|trend_buy\n")
    assert len(load_backtest_order_events(str(tmp_path), "BTCUSDC")) == 1

def test_pricetrendanalyzer_calculate_gradient_handles_empty_prices_iter63_s3():
    """[ITER63 #3] PriceTrendAnalyzer.calculate_gradient handles empty prices;."""
    # 3. PriceTrendAnalyzer.calculate_gradient handles empty prices;
    #    instant_trend_from_prices handles bool/inf/tiny sample_rate_sec
    assert PriceTrendAnalyzer([]).calculate_gradient() == ([], 0)
    assert len(PriceTrendAnalyzer([10.0, 12.0, 14.0]).calculate_gradient()[0]) == 3
    for bad_sr in (True, float("inf"), float("nan"), 1e-309, -1.0):
        t, gc, sf, gr = instant_trend_from_prices([10.0, 11.0, 12.0], bad_sr)
        assert t == 1 and sf > 0

def test_visuals_tradeall_observe__log_dates_and_build_backtest_state_text_iter77_s2(tmp_path):
    """[ITER77 #2] visuals.tradeall_observe _log_dates and build_backtest_state_text."""
    # 2. visuals.tradeall_observe _log_dates and build_backtest_state_text
    assert tradeall_observe._log_dates(False) == []
    assert tradeall_observe._log_dates(-3) == []
    assert tradeall_observe._log_dates(float("nan")) == []
    assert len(tradeall_observe._log_dates(2)) == 2

    state_file = tmp_path / "analysis_state.json"
    state_file.write_text(json.dumps({"BTCUSDC": {"ts": 1e20, "price": 50000.0}}), encoding="utf-8")
    state_txt = tradeall_observe.build_backtest_state_text(str(tmp_path), "BTCUSDC")
    assert state_txt is not None and "SIMULATED ANALYSIS (unknown)" in state_txt

def test_pricewindow_input_validation_and_synchronized_normalization_when_window_size_iter78_s3():
    """[ITER78 #3] PriceWindow input validation and synchronized normalization when window_size >= max_index."""
    # 3. PriceWindow input validation and synchronized normalization when window_size >= max_index
    with pytest.raises(ValueError):
        SimPriceWindow(True)
    with pytest.raises(ValueError):
        SimPriceWindow(5, max_index=0)
    with pytest.raises(ValueError):
        SimPriceWindow(5, epsilon=-0.1)

    pw = SimPriceWindow(window_size=5, max_index=3)
    for px in [10.0, 20.0, 5.0, 30.0, 15.0, 25.0]:
        pw.process_price(px)
    min_px, min_pos = pw.get_min()
    max_px, max_pos = pw.get_max()
    assert min_px == 5.0 and min_pos == 1
    assert max_px == 30.0 and max_pos == 2

def test_fleethealthmonitor_parses_float_hb_stale_s_and_rejects_invalid_loop_iter80_s3(tmp_path):
    """[ITER80 #3] FleetHealthMonitor parses float hb_stale_s and rejects invalid loop intervals."""
    # 3. FleetHealthMonitor parses float hb_stale_s and rejects invalid loop intervals
    procs_file = tmp_path / "procs.conf"
    procs_file.write_text(
        "tradeall.py|$ROOT|python tradeall.py|tradeall|logs/tradeall.log|180.5|bot\n",
        encoding="utf-8",
    )
    mon = FleetHealthMonitor(workspace_dir=str(tmp_path))
    parsed = parse_procs_manifest(mon.workspace_dir)
    assert len(parsed) == 1
    assert parsed[0]["hb_stale_s"] == 180.5

    with pytest.raises(ValueError):
        mon.loop(interval_seconds=False)
    with pytest.raises(ValueError):
        mon.loop(interval_seconds=0)
    with pytest.raises(ValueError):
        mon.loop(interval_seconds=float("nan"))

def test_os_resources_watchdog__parse_proc_stat_raises_valueerror_on_truncated_stat_lines_iter82_s3():
    """[ITER82 #3] os_resources_watchdog._parse_proc_stat raises ValueError on truncated stat lines and _managed_script handles malformed proc dicts."""
    # 3. os_resources_watchdog._parse_proc_stat raises ValueError on truncated stat lines and _managed_script handles malformed proc dicts
    with pytest.raises(ValueError, match="malformed /proc/stat line"):
        os_resources_watchdog._parse_proc_stat("123 (python) S 1 2 3")
    assert os_resources_watchdog._managed_script(None) is None
    assert os_resources_watchdog._managed_script({"command": "python tradeall.py", "pid": False}) is None

def test_backtestbroker_normalizes_lowercase_whitespace_order_type_and_sanitizes_nan_iter134_s2(tmp_path):
    """[ITER134 #2] BacktestBroker normalizes lowercase/whitespace order_type."""
    broker = BacktestBroker(str(tmp_path), clock=lambda: 1000.0)
    assert broker.place_order_smart("invalid_side", "BTCUSDC", 50000.0, 0.1) is None
    res_buy = broker.place_order_smart(" buy ", "BTCUSDC", 50000.0, 0.1)
    assert res_buy is not None
    assert broker.n_buy == 1
    assert broker.n_sell == 0


def test_backtestbroker_trend_deferral_waits_indefinitely_like_live(tmp_path):
    """Live trend_deferred retry records never TTL-expire (NON_FAILURE_DEFERRAL_REASONS):
    a pending backtest order must NOT be force-placed while the trend stays adverse, and
    must execute on the first favourable tick."""

    class _FlipGate:
        def __init__(self):
            self.adverse = True

        def should_wait(self, symbol, side, timeout):
            return self.adverse

    gate = _FlipGate()
    broker = BacktestBroker(str(tmp_path), clock=lambda: 1000.0, trend_gate=gate)
    res = broker.place_order_smart("BUY", "BTCUSDC", 50000.0, 0.1)
    assert res is not None and res.get("pending") is True
    assert broker.n_buy == 0
    # Far beyond the old 3600s max_wait: still adverse -> still waiting, never force-placed.
    broker.process_pending("BTCUSDC", 50000.0)
    broker.process_pending("BTCUSDC", 51000.0)
    assert broker.n_buy == 0
    assert len(broker.pending) == 1
    gate.adverse = False
    broker.process_pending("BTCUSDC", 52000.0)
    assert broker.n_buy == 1
    assert broker.pending == []


def test_replay_trend_source_insufficient_data_executes_like_live():
    """Live cachetrend builds no snapshot below 3 samples and should_wait_short_trend returns
    False (execute) so missing data never blocks orders; the replay gate must match."""
    from offline.research.monitortrades_backtest.replay_trend_source import DynamicReplayTrendSource

    src = DynamicReplayTrendSource(["BTCUSDC"])
    assert src.should_wait("BTCUSDC", "BUY", 60.0) is False
    src.advance("BTCUSDC", 1000.0, 100.0)
    src.advance("BTCUSDC", 1010.0, 101.0)
    assert src.should_wait("BTCUSDC", "BUY", 60.0) is False
    assert src.should_wait("BTCUSDC", "SELL", 60.0) is False

def test_tradeall_track_and_place_order_deduplicates_ids_ignores_and_stores_clean_iter158_s4(monkeypatch):
    """[ITER158 #4] tradeall.track_and_place_order deduplicates .0 IDs, ignores '0', and stores clean orderId."""
    # 4. tradeall.track_and_place_order deduplicates .0 IDs, ignores "0", and stores clean orderId
    cancelled_oids = []
    monkeypatch.setattr(ta, "TRADEALL_FIRE_SYMBOLS", {"BTCUSDC"})
    monkeypatch.setitem(ta.KALMAN_MODES, "BTCUSDC", "off")
    cancel_kwargs = []
    monkeypatch.setattr(
        ta.mkt,
        "cancel_order",
        lambda sym, oid, **kw: (cancelled_oids.append((sym, oid)), cancel_kwargs.append(kw)),
    )
    monkeypatch.setattr(ta.api, "cancel_expired_orders", lambda *a, **kw: None)
    monkeypatch.setattr(ta, "_fire_order", lambda sym, act, px, reason, **kw: {"orderId": 444.0})
    monkeypatch.setattr(order_retry, "get_accepted_order_ids_for_owner", lambda sym, owner: ["333", "0"])
    monkeypatch.setattr(order_retry, "resolve_accepted_order", lambda sym, oid: None)
    tracked = ["333.0", "0", "nan"]
    out_ids = ta.track_and_place_order("BUY", "BTCUSDC", 1, 60000.0, 60100.0, order_ids=tracked)
    assert cancelled_oids == [("BTCUSDC", "333")]
    assert cancel_kwargs == [{"provider_name": "binance"}]
    assert out_ids == ["444"]

def test_pricetrendanalyzer_linear_regression_trend_and_instant_trend_from_prices_edge_cases_iter166_s1():
    """[ITER166 #1] PriceTrendAnalyzer.linear_regression_trend and instant_trend_from_prices edge cases."""
    # 1. PriceTrendAnalyzer.linear_regression_trend and instant_trend_from_prices edge cases
    empty_pta = pw_mod.PriceTrendAnalyzer([])
    assert empty_pta.linear_regression_trend() == (None, None, None)
    pta = pw_mod.PriceTrendAnalyzer([100.0, 101.0, 103.0])
    trend_line, slp, rv = pta.linear_regression_trend()
    assert len(trend_line) == 3 and slp > 0
    assert pw_mod.instant_trend_from_prices([100.0, None], 0.8) == (0, 0.0, 0.0, 0.0)
    assert pw_mod.instant_trend_from_prices((x for x in [100.0, 102.0, 104.0]), 0.8)[0] == 1

def test_incrementaltrendbuffer_trim_front_true_eval_slice_eps_k_validation_and_log_return_std_iter166_s2():
    """[ITER166 #2] IncrementalTrendBuffer: trim_front(True), eval_slice eps_k validation, and log_return_std bounds check."""
    # 2. IncrementalTrendBuffer: trim_front(True), eval_slice eps_k validation, and log_return_std bounds check
    buf = pw_mod.IncrementalTrendBuffer()
    for idx in range(25):
        buf.append(100.0 + idx, 1700000000000 + idx * 1000)
    buf.trim_front(True)
    assert len(buf.prices) == 25
    ft, gc, sf, gr, eps = buf.eval_slice(0, 24, eps_k=-5.0)
    assert ft == 1 and eps >= 0.0
    assert buf.log_return_std(-5, 20) is None
    assert buf.log_return_std(0, 100) is None
    assert buf.log_return_std(0, 24) is not None

def test_pricewindow_from_cache24_with_string_window_seconds_and_windowanalyzer_check_price_change_iter166_s3():
    """[ITER166 #3] PriceWindow.from_cache24 with string window_seconds and WindowAnalyzer.check_price_change with string threshold."""
    # 3. PriceWindow.from_cache24 with string window_seconds and WindowAnalyzer.check_price_change with string threshold
    fake_c24 = SimpleNamespace(
        get_recent_entries=lambda sym, last_seconds: [[1700000000000 + i * 1000, 100.0 + i * 0.5] for i in range(15)],
        subscribe_price=lambda sub: None,
    )
    win = pw_mod.PriceWindow.from_cache24("BTCUSDC", "60.0", fake_c24)
    assert win.window_seconds == pytest.approx(60.0)
    wa = pw_mod.WindowAnalyzer(win)
    slope, pos = wa.check_price_change("1.0")
    assert slope != 0 and pos == 0


def test_af_unix_tick_fanout_delivers_multivenue_ticks_sub_100ms(tmp_path):
    """Producer AF_UNIX fanout streams multi-venue ticks to live_reader TradeAll in < 100ms without duplicate WS."""
    syms = ["BTCUSDC", "HYPEUSD", "HYPEUSDC"]
    provs = {"HYPEUSD": "kraken", "HYPEUSDC": "hyperliquid"}
    # An existing empty snapshot skips the producer's first-run seeding over Kraken/Hyperliquid HTTP.
    prod_file = write_empty_price_snapshot(tmp_path, "prod_cp.json")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mptr_tk_") as sock_dir:
        sock_path = os.path.join(sock_dir, "current_price_ticks.sock")
        producer = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=syms,
            filename=str(prod_file),
            ws_manager=None,
            provider_names=provs,
            read_only=False,
            data_sync_mode=cm.CacheManagerInterface.MODE_PRODUCER,
        )
        consumer = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=syms,
            filename=str(tmp_path / "cons_cp.json"),
            ws_manager=None,
            provider_names=provs,
            read_only=True,
            data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
        )
        try:
            now_ms = int(time.time() * 1000)
            producer.push_price("BTCUSDC", 94500.0, ts_ms=now_ms)
            bound = producer.start_tick_fanout_server(sock_path)
            assert bound == sock_path

            rec = _RecordingSubscriber()
            consumer.subscribe_price(rec)
            consumer.start_local_tick_stream(sock_path)

            deadline = time.monotonic() + 1.0
            while ("BTCUSDC", 94500.0) not in rec.events and time.monotonic() < deadline:
                time.sleep(0.005)
            assert ("BTCUSDC", 94500.0) in rec.events
            assert consumer._ws_is_healthy("BTCUSDC") is True

            t0 = time.monotonic()
            ts_live = int(time.time() * 1000)
            producer.push_price("HYPEUSD", 42.25, ts_ms=ts_live)
            producer.push_price("HYPEUSDC", 42.30, ts_ms=ts_live)
            while (
                (("HYPEUSD", 42.25) not in rec.events or ("HYPEUSDC", 42.30) not in rec.events)
                and (time.monotonic() - t0) < 0.5
            ):
                time.sleep(0.002)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            assert ("HYPEUSD", 42.25) in rec.events
            assert ("HYPEUSDC", 42.30) in rec.events
            assert elapsed_ms < 100.0, f"expected < 100ms AF_UNIX fanout latency, got {elapsed_ms:.1f}ms"
            assert consumer._ws_is_healthy("HYPEUSD") is True
            assert consumer._ws_is_healthy("HYPEUSDC") is True
        finally:
            consumer.shutdown(timeout=1.0)
            producer.shutdown(timeout=1.0)
        assert not os.path.exists(sock_path)


def test_coordinator_sub_100ms_tick_wakeup_and_confirm_calibration(tmp_path, monkeypatch):
    """Dirty tick inside the 50ms floor evaluates right at ~50ms (no 30s lost wakeup) while confirm_count stays calibrated."""
    monkeypatch.setattr(ta, "mkt", MagicMock(market_regime_context=lambda *_a, **_kw: None))
    monkeypatch.setattr(ta, "resolve_runtime_market_regime_snapshot", lambda *_a, **_kw: None)
    entries = make_synthetic_price_entries(40, interval_ms=800)
    c24 = _make_cache24_manager("BTCUSDT", entries, str(tmp_path))
    cpm = cm.CacheCurrentPriceManager(
        sync_ts=9999,
        symbols=["BTCUSDT"],
        filename=str(tmp_path / "cp_sub100.json"),
        ws_manager=None,
        api_client=mock_bapi,
    )
    cpm.on_items_update("BTCUSDT", [[int(time.time() * 1000), 60000.0]])
    mgr = cm.CacheShortTrendManager(["BTCUSDT"], str(tmp_path / "st_sub100.json"))
    mgr.start_computation({"BTCUSDT": c24}, cpm)

    eval_times = []
    coord = ta.TrendCoordinator(
        symbols=["BTCUSDT"],
        instant_mgr=mgr,
        current_price_mgr=cpm,
        cache24_managers={"BTCUSDT": c24},
        min_interval=0.05,
        max_interval=30.0,
    )
    assert coord.trend_states["BTCUSDT"]._min_confirm_interval == pytest.approx(ta.TIME_SLEEP_GET_PRICE)

    orig_eval = coord.evaluate

    def _tracked_eval(sym):
        res = orig_eval(sym)
        eval_times.append(time.monotonic())
        return res

    coord.evaluate = _tracked_eval
    th = threading.Thread(target=coord.run, daemon=True)
    try:
        th.start()
        deadline = time.monotonic() + 1.0
        while not eval_times and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(eval_times) == 1

        # Push a tick 10ms after initial evaluation (inside the 50ms min_interval floor).
        time.sleep(0.010)
        t_tick = time.monotonic()
        now_ms = int(time.time() * 1000)
        cpm.on_items_update("BTCUSDT", [[now_ms, 60100.0]])
        c24.on_price_update("BTCUSDT", now_ms, 60100.0)

        deadline = time.monotonic() + 0.5
        while len(eval_times) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(eval_times) >= 2
        wakeup_ms = (eval_times[1] - t_tick) * 1000.0
        assert wakeup_ms < 150.0, f"lost wakeup regression: took {wakeup_ms:.1f}ms instead of ~40ms"
    finally:
        coord.stop()
        th.join(timeout=1.0)
        mgr.shutdown(timeout=0.5)
        cpm.shutdown(timeout=0.5)

    # Verify confirm_count calibration under 50ms tick bursts vs 0.8s cadence:
    clock = [1000.0]
    ts = ta.TrendState(180.0, 220.0, now_fn=lambda: clock[0], min_confirm_interval_sec=0.8)
    ts.start_trend("UP")
    assert ts.confirm_count == 1
    for step in range(1, 10):
        clock[0] = 1000.0 + step * 0.05
        ts.confirm_trend()
    assert ts.confirm_count == 1
    assert ts.last_confirmation_time == pytest.approx(1000.45)
    clock[0] = 1000.85
    ts.confirm_trend()
    assert ts.confirm_count == 2


def test_multivenue_provider_routing_and_closed_rth_skip(monkeypatch, tmp_path, no_kraken_pair_precision):
    """TradeAll routes non-Binance venues explicitly via provider_name and skips closed RTH equities."""
    monkeypatch.setitem(ta.PROVIDER_BY_SYMBOL, "HYPEUSD", "kraken")
    monkeypatch.setitem(ta.PROVIDER_BY_SYMBOL, "NVDA_US_EQ", "t212")
    monkeypatch.setattr(ta, "TRADEALL_FIRE_SYMBOLS", {"HYPEUSD", "BTCUSDC"})
    monkeypatch.setitem(ta.KALMAN_MODES, "HYPEUSD", "off")
    monkeypatch.setitem(ta.KALMAN_MODES, "BTCUSDC", "off")

    placed_calls = []
    cancelled_calls = []
    expired_calls = []
    monkeypatch.setattr(ta.mkt, "place", lambda *a, **kw: (placed_calls.append((a, kw)) or {"orderId": "K1"}))
    monkeypatch.setattr(ta.mkt, "cancel_order", lambda *a, **kw: cancelled_calls.append((a, kw)))
    monkeypatch.setattr(ta.api, "cancel_expired_orders", lambda *a, **kw: expired_calls.append((a, kw)))
    monkeypatch.setattr(order_retry, "get_accepted_order_ids_for_owner", lambda sym, owner: [])
    monkeypatch.setattr(order_retry, "resolve_accepted_order", lambda sym, oid: None)

    ids = ta.track_and_place_order("BUY", "HYPEUSD", 1, 40.0, 40.0, order_ids=["OLD1"])
    assert ids == ["K1"]
    assert cancelled_calls[0][1].get("provider_name") == "kraken"
    assert expired_calls[0][1].get("provider_name") == "kraken"
    assert placed_calls[0][1].get("provider_name") == "kraken"

    # Closed RTH equity symbol skips evaluation cleanly without calling get_price or logging stale warnings.
    get_price_mock = MagicMock(side_effect=AssertionError("should not fetch price when RTH closed"))
    coord = ta.TrendCoordinator(
        symbols=["NVDA_US_EQ"],
        instant_mgr=SimpleNamespace(),
        current_price_mgr=SimpleNamespace(get_price=get_price_mock),
        min_interval=0.05,
        max_interval=30.0,
    )
    monkeypatch.setattr(ta, "is_symbol_market_open", lambda sym: False)
    assert coord.evaluate("NVDA_US_EQ") is None
    assert coord._dirty["NVDA_US_EQ"] is False
    get_price_mock.assert_not_called()


def test_trend_coordinator_memoizes_market_regime_context_within_1s(monkeypatch):
    """TrendCoordinator memoizes non-None market_regime_context for 1.0s across sub-second tick bursts."""
    fake_mono = [100.0]
    monkeypatch.setattr(ta.time, "monotonic", lambda: fake_mono[0])

    calls = []
    ctx_v1 = SimpleNamespace(regime="bull", fresh=True, version=1)
    ctx_v2 = SimpleNamespace(regime="bear", fresh=True, version=2)
    responses = [None, ctx_v1, ctx_v2]

    def _fake_regime(symbol, **kw):
        calls.append((symbol, kw, fake_mono[0]))
        return responses[min(len(calls) - 1, len(responses) - 1)]

    monkeypatch.setattr(ta.mkt, "market_regime_context", _fake_regime)

    bare_coord = object.__new__(ta.TrendCoordinator)
    # None responses are not cached, so immediate retry resolves ctx_v1.
    assert bare_coord._resolve_regime_context("TAOUSDC") is None
    assert len(calls) == 1
    assert bare_coord._resolve_regime_context("TAOUSDC") is ctx_v1
    assert len(calls) == 2

    # 10 rapid sub-second ticks (< 1.0s) reuse ctx_v1 without re-calling market_regime_context.
    for step in range(1, 11):
        fake_mono[0] = 100.0 + step * 0.08
        assert bare_coord._resolve_regime_context("TAOUSDC") is ctx_v1
    assert len(calls) == 2

    # Advancing >= 1.0s refreshes the memoized regime context.
    fake_mono[0] = 101.05
    assert bare_coord._resolve_regime_context("TAOUSDC") is ctx_v2
    assert len(calls) == 3

    # Unfresh MarketRegimeContext(fresh=False) is NOT memoized, so immediate retry resolves fresh data.
    unfresh_ctx = SimpleNamespace(regime="unknown", fresh=False)
    fresh_ctx = SimpleNamespace(regime="bull", fresh=True)
    retry_seq = [unfresh_ctx, fresh_ctx]
    retry_calls = []
    monkeypatch.setattr(
        ta.mkt,
        "market_regime_context",
        lambda sym, **kw: (retry_calls.append(sym) or retry_seq[min(len(retry_calls) - 1, 1)]),
    )
    fake_mono[0] = 200.0
    assert bare_coord._resolve_regime_context("ARBUSDC") is unfresh_ctx
    fake_mono[0] = 200.05
    assert bare_coord._resolve_regime_context("ARBUSDC") is fresh_ctx
    assert len(retry_calls) == 2

    # TrendCoordinator.evaluate uses stale_threshold_ms_for(symbol) so 5.6s-old NVDA_US_EQ ticks evaluate cleanly.
    now_ms = int(time.time() * 1000)
    monkeypatch.setattr(ta, "is_symbol_market_open", lambda _sym: True)
    eq_coord = ta.TrendCoordinator.__new__(ta.TrendCoordinator)
    eq_coord._lock = threading.Lock()
    eq_coord._dirty = {"NVDA_US_EQ": True, "BTCUSDC": True}
    eq_coord._last_eval = {}
    eq_coord._canonical_symbols = {"NVDA_US_EQ": "NVDA_US_EQ", "BTCUSDC": "BTCUSDC"}
    eq_coord.symbol_aliases = {}
    eq_coord.trend_states = {}
    eq_coord.trend_states_big = {}
    eq_coord._kalman_state = None
    eq_coord._regime_ctx_memo = {"NVDA_US_EQ": (time.monotonic(), fresh_ctx)}
    eq_coord.current_price_mgr = SimpleNamespace(
        STALE_THRESHOLD_MS=3000,
        stale_threshold_ms_for=lambda sym: 15000 if sym == "NVDA_US_EQ" else 3000,
        get_price=lambda _sym: [now_ms - 5600, 178.5],
    )
    regime_seen = []
    eq_coord._resolve_regime_context = lambda sym: (regime_seen.append(sym) or fresh_ctx)
    eq_coord.instant_mgr = SimpleNamespace(
        window_big_sec=900,
        get_window=lambda *_a: None,
        get_analyzer=lambda *_a: None,
    )
    eq_coord.evaluate("BTCUSDC")
    assert regime_seen == []
    eq_coord.evaluate("NVDA_US_EQ")
    assert regime_seen == ["NVDA_US_EQ"]


def test_af_unix_price_tick_subscriber_o1_lookup_and_dynamic_symbols_refresh(tmp_path):
    """PriceTickSubscriber O(1) lookup resolves exact and cleaned keys, drops unconfigured symbols, and refreshes on symbol mutation."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mptr_o1_") as sock_dir:
        sock_path = os.path.join(sock_dir, "current_price_ticks.sock")
        producer = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=["BTCUSDC", "BTC/USDC", "DOGEUSDC", "TAOUSDC"],
            filename=str(tmp_path / "prod_o1.json"),
            ws_manager=None,
            read_only=False,
            data_sync_mode=cm.CacheManagerInterface.MODE_PRODUCER,
        )
        consumer = cm.CacheCurrentPriceManager(
            sync_ts=9999,
            symbols=["BTCUSDC", "NVDA_US_EQ"],
            filename=str(tmp_path / "cons_o1.json"),
            ws_manager=None,
            read_only=True,
            data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
        )
        try:
            assert producer.start_tick_fanout_server(sock_path) == sock_path
            rec = _RecordingSubscriber()
            consumer.subscribe_price(rec)
            consumer.start_local_tick_stream(sock_path)

            # Wait for AF_UNIX client registration on producer.
            deadline = time.monotonic() + 1.0
            while not producer._tick_ipc_clients and time.monotonic() < deadline:
                time.sleep(0.005)
            assert producer._tick_ipc_clients

            now_ms = int(time.time() * 1000)
            producer._broadcast_tick_ipc("BTC/USDC", now_ms, 95123.0)
            producer._broadcast_tick_ipc("DOGEUSDC", now_ms, 0.19)

            deadline = time.monotonic() + 0.5
            while ("BTCUSDC", 95123.0) not in rec.events and time.monotonic() < deadline:
                time.sleep(0.005)
            assert ("BTCUSDC", 95123.0) in rec.events
            assert all(sym != "DOGEUSDC" for sym, _ in rec.events)

            # Mutating consumer.symbols invalidates sym_lookup_key and accepts TAOUSDC immediately.
            consumer.symbols = [*consumer.symbols, "TAOUSDC"]
            producer._broadcast_tick_ipc("TAOUSDC", int(time.time() * 1000), 289.5)
            deadline = time.monotonic() + 0.5
            while ("TAOUSDC", 289.5) not in rec.events and time.monotonic() < deadline:
                time.sleep(0.005)
            assert ("TAOUSDC", 289.5) in rec.events
        finally:
            consumer.shutdown(timeout=1.0)
            producer.shutdown(timeout=1.0)


def test_trend_coordinator_evaluate_resolves_ssot_vol_1h_pct_from_mem_and_disk(tmp_path, monkeypatch):
    """TrendCoordinator.evaluate passes SSOT vol_1h_pct from instant_mgr._mem and disk filename to Kalman update."""
    now_ms = int(time.time() * 1000)
    monkeypatch.setattr(ta, "is_symbol_market_open", lambda _sym: True)
    seen_vols = []

    def _fake_kalman_update(sym, ts, px, **kw):
        seen_vols.append(kw.get("precomputed_vol_1h_pct"))
        return {"kalman_trend": "NEUTRAL"}

    win_stub = SimpleNamespace(get_noise_epsilon=lambda: 1e-4, prices=[80000.0, 80010.0], sample_rate_sec=1.0)
    inst_file = tmp_path / "cache_instant_trend.json"
    inst_file.write_text(json.dumps({"BTCUSDC": {"vol_1h_pct": 2.75}}), encoding="utf-8")

    coord = ta.TrendCoordinator.__new__(ta.TrendCoordinator)
    coord._lock = threading.Lock()
    coord._dirty = {"BTCUSDC": True}
    coord._last_eval = {}
    coord._canonical_symbols = {"BTCUSDC": "BTCUSDC"}
    coord.symbol_aliases = {}
    coord.trend_states = {"BTCUSDC": SimpleNamespace()}
    coord.trend_states_big = {"BTCUSDC": SimpleNamespace()}
    coord._kalman_state = SimpleNamespace(_state={}, update=_fake_kalman_update)
    coord._regime_ctx_memo = {"BTCUSDC": (time.monotonic(), SimpleNamespace(regime="bull", fresh=True))}
    coord.current_price_mgr = SimpleNamespace(
        STALE_THRESHOLD_MS=5000,
        stale_threshold_ms_for=lambda _sym: 5000,
        get_price=lambda _sym: [now_ms - 100, 80010.0],
    )
    coord.instant_mgr = SimpleNamespace(
        _lock=threading.Lock(),
        _mem={"BTCUSDC": {"vol_1h_pct": 1.85}},
        filename=str(inst_file),
        window_big_sec=900,
        get_window=lambda *_a: win_stub,
        get_analyzer=lambda *_a: SimpleNamespace(),
        update_snapshot=lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(ta, "handle_symbol", lambda *_a, **_kw: {"symbol": "BTCUSDC"})

    # 1. In-memory _mem takes precedence with zero disk parse errors
    assert coord.evaluate("BTCUSDC") == {"symbol": "BTCUSDC"}
    assert seen_vols == [pytest.approx(1.85)]

    # 2. When _mem has no vol_1h_pct, disk state_path resolves cleanly via resolve_cached_volatility_1h_pct
    coord.instant_mgr._mem = {}
    assert coord.evaluate("BTCUSDC") == {"symbol": "BTCUSDC"}
    assert seen_vols[-1] == pytest.approx(2.75)


def test_unlisted_symbol_missing_price_no_busy_spin_and_live_http_backoff(tmp_path, monkeypatch):
    """Unlisted/missing-price symbols stamp _last_eval on early return (no 0-sleep spin) and back off live forced HTTP fetches."""
    import cacheprice as cp_mod

    monkeypatch.setattr(ta, "is_symbol_market_open", lambda _sym: True)
    monkeypatch.setattr(ta, "touch_module_heartbeat", lambda *_a, **_kw: None)
    price_calls = []
    first_eval_done = threading.Event()

    def _get_price_stub(sym):
        price_calls.append(sym)
        first_eval_done.set()
        return None

    cpm_stub = SimpleNamespace(
        STALE_THRESHOLD_MS=3000,
        stale_threshold_ms_for=lambda _sym: 3000,
        get_price=_get_price_stub,
    )
    inst_stub = SimpleNamespace(
        window_big_sec=900,
        get_window=lambda *_a: None,
        get_analyzer=lambda *_a: None,
        update_snapshot=lambda *_a, **_kw: None,
    )
    coord = ta.TrendCoordinator(
        symbols=["ANTxUSD"],
        instant_mgr=inst_stub,
        current_price_mgr=cpm_stub,
        min_interval=0.05,
        max_interval=30.0,
    )
    coord._kalman_state = None

    th = threading.Thread(target=coord.run, daemon=True)
    th.start()
    try:
        assert first_eval_done.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while coord._dirty["ANTxUSD"] and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.08)
        coord.stop()
    finally:
        th.join(timeout=2.0)
    assert not th.is_alive()
    assert len(price_calls) == 1
    assert coord._dirty["ANTxUSD"] is False
    assert coord._last_eval["ANTxUSD"] > 0.0

    # When a real tick arrives later, on_price_update marks dirty again cleanly.
    coord.on_price_update("ANTxUSD", int(time.time() * 1000), 100.0)
    assert coord._dirty["ANTxUSD"] is True

    # Live forced HTTP fetch in CacheCurrentPriceManager backs off repeated None responses,
    # while immediately serving any fresh tick pushed via push_price/on_items_update.
    # An existing empty snapshot skips the constructor's first-run seeding over Kraken HTTP.
    cp_file = write_empty_price_snapshot(tmp_path, "cp_backoff.json")
    cpm = cm.CacheCurrentPriceManager(
        sync_ts=0.8,
        symbols=["ANTxUSD"],
        filename=str(cp_file),
        ws_manager=None,
        provider_names={"ANTxUSD": "kraken"},
        data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
    )
    cpm.market_api = cp_mod._market_api.api
    now_box = [1_795_028_500.0]
    remote_fetches = []
    monkeypatch.setattr(cp_mod, "_now_time", lambda: now_box[0])
    monkeypatch.setattr(cp_mod, "is_live_network_backfill_enabled", lambda *_a, **_kw: True)
    monkeypatch.setattr(cpm, "get_remote_items", lambda sym, _st: (remote_fetches.append(sym) and []))

    assert cpm.get_price("ANTxUSD") is None
    assert cpm.get_price("ANTxUSD") is None
    assert cpm.query_remote_and_update_cache() is True
    assert remote_fetches == ["ANTxUSD"]

    # Fresh pushed tick bypasses empty-fetch backoff immediately.
    cpm.push_price("ANTxUSD", 42.5, ts_ms=int(now_box[0] * 1000))
    assert cpm.get_price("ANTxUSD") == [int(now_box[0] * 1000), 42.5]


def test_pass24_trendstate_clock_rollback_and_coordinator_wait_and_idle_hb(monkeypatch):
    """[Pass 24] TrendState expires/unfresh on >60s clock rollback; TrendCoordinator resets wait on rollback and forces idle HB transitions."""
    # 1. Pure invariant: TrendState clock rollback >60s marks trend not fresh and expired
    clock = [2000.0]
    ts = ta.TrendState(expiration_trend_time=120.0, fresh_trend_time=180.0, now_fn=lambda: clock[0])
    ts.start_trend("UP")
    assert ts.is_trend_fresh() is True
    assert ts.check_trend_expiration() is False

    clock[0] = 1900.0  # rolled back 100s (> 60s skew tolerance)
    assert ts.is_trend_fresh() is False
    assert ts.check_trend_expiration() is True
    assert ts.state == "HOLD"

    # 2. Dependent cross-check: TrendCoordinator.run() heals backward clock in wait_timeout (0.0 instead of full max_interval)
    coord = ta.TrendCoordinator(
        symbols=["BTCUSDC"],
        instant_mgr=SimpleNamespace(),
        current_price_mgr=SimpleNamespace(),
        min_interval=5.0,
        max_interval=60.0,
    )
    coord._dirty["BTCUSDC"] = False
    # Pretend clock rolled back between _is_due (at t=2000) and wait (at t=1900)
    coord._last_eval["BTCUSDC"] = 1995.0
    times = iter([2000.0, 1900.0])
    monkeypatch.setattr(ta.time, "time", lambda: next(times, 1900.0))

    waits: list[float | None] = []
    hb_calls: list[tuple[dict, bool]] = []

    def _fake_wait(timeout=None):
        waits.append(timeout)
        coord._stop.set()
        return True

    monkeypatch.setattr(coord._event, "wait", _fake_wait)
    monkeypatch.setattr(
        ta,
        "touch_module_heartbeat",
        lambda _name, **kw: hb_calls.append((dict(kw.get("status") or {}), bool(kw.get("force", False)))),
    )

    coord.run()
    assert waits == [0.0]
    assert coord._last_eval["BTCUSDC"] == 0.0
    assert hb_calls[0][1] is True


# ===========================================================================
# Eval-trace log compaction (TREND_EVAL_DEBUG)
# ===========================================================================

def test_eval_debug_gates_per_tick_trace(capsys, monkeypatch):
    state = MagicMock()
    state.is_trend_up.return_value = 0
    state.is_trend_down.return_value = 0
    monkeypatch.setattr(ta, "_EVAL_DEBUG", False)
    ta.logic("BIG", False, "BTCUSDT", 0.0, 0.0, state, 100.0)
    assert "LOGIC gradient" not in capsys.readouterr().out
    monkeypatch.setattr(ta, "_EVAL_DEBUG", True)
    ta.logic("BIG", False, "BTCUSDT", 0.0, 0.0, state, 100.0)
    assert "LOGIC gradient" in capsys.readouterr().out

    # A real big-window trend. The repeats of every evaluation are debug-only; the transitions and the
    # reason a fire placed no order are always logged with the symbol, the reason once per retry interval.
    for name, value in (("_BOUNDED_TRACE_TS", {}), ("TRADEALL_FIRE_SYMBOLS", {"TAOUSDC"}), ("log_decision", MagicMock()),
                        ("TREND_MIN_VALIDATED_SECONDS", 3600.0), ("TREND_CONSISTENT_CONFIRMS", 10**6),
                        ("TREND_TO_BE_OLD_SECONDS", 10.0**9),
                        ("track_and_place_order", MagicMock(side_effect=AssertionError("no fire expected")))):
        monkeypatch.setattr(ta, name, value)
    clock = [1_797_000_000.0]
    big = ta.TrendState(162.0, 222.0, now_fn=lambda: clock[0], label="TAOUSDC BIG")

    def _evaluations(count, debug):
        monkeypatch.setattr(ta, "_EVAL_DEBUG", debug)
        capsys.readouterr()
        for _ in range(count):
            clock[0] += 1.0
            ta.logic("BIG", True, "TAOUSDC", 1.0, -3.0, big, 100.0)
        return capsys.readouterr().out

    quiet = _evaluations(5, False)
    assert quiet.count("[TAOUSDC BIG] Start of UP trend at ") == 1
    assert quiet.count("[FIRE-GATE] TAOUSDC UP not_uniform reason=trend_confirmed_up confirms=2 age=1s") == 1
    assert quiet.count("[FIRE-GATE] TAOUSDC UP not_consistent reason=consistent_or_old_up confirms=1 age=0s") == 1
    assert quiet.count("[FIRE-GATE]") == 2
    assert not any(repeat in quiet for repeat in ("LARGE DIFFERENCE", "times trend confirmed", "ATTENTION", "LOGIC gradient"))
    verbose = _evaluations(2, True)
    assert "LARGE DIFFERENCE BIG DOWN!" in verbose and "[TAOUSDC BIG] 7 times trend confirmed: UP" in verbose
    assert "[FIRE-GATE]" not in verbose
    # Validated but older than the freshness window: its own gate line, with the age that failed the test.
    for name, value in (("TREND_MIN_VALIDATED_SECONDS", 0.0), ("TREND_MIN_VALIDATED_CONFIRMS", 0), ("TREND_UNIFORM_RATE_THRESHOLD", 0.0)):
        monkeypatch.setattr(ta, name, value)
    big.start_time = clock[0] - 2 * big.fresh_trend_time
    assert "[FIRE-GATE] TAOUSDC UP not_fresh reason=trend_confirmed_up confirms=8 age=445s" in _evaluations(1, False)
    clock[0] += 10 * big.expiration_trend_time
    ended = _evaluations(1, False)
    assert "[TAOUSDC BIG] Trend expired: UP." in ended and "[TAOUSDC BIG] Trend ended: UP at " in ended
    assert "after 8 confirmations." in ended and "[TAOUSDC BIG] Start of UP trend at " in ended


def test_pricewindow_eval_trace_toggle(capsys, monkeypatch):
    pw = _window([100.0 + i for i in range(30)], sample_rate=1.0)
    monkeypatch.setattr(pw_mod, "_EVAL_TRACE_ENABLED", False)
    pw.get_short_trend()
    assert "slope_full=" not in capsys.readouterr().out
    monkeypatch.setattr(pw_mod, "_EVAL_TRACE_ENABLED", True)
    pw.get_short_trend()
    assert "slope_full=" in capsys.readouterr().out
    pw_mod.WindowAnalyzer(pw).check_price_change(0.01)
    assert "price_diff_minmax" in capsys.readouterr().out


def test_resolved_trend_line_throttled_to_change_and_beat(capsys, monkeypatch):
    regime = SimpleNamespace(resolved_trend="flat")
    analyzer = MagicMock()
    analyzer.check_price_change.return_value = (0, 0)
    pw = MagicMock()
    pw.get_short_trend.return_value = (0, 0.0, 0.0, 0.0)
    pw.get_noise_epsilon.return_value = 0.0
    pw.prices = []
    pw.window_seconds = 222.0
    pw.sample_rate_sec = 1.0
    state = MagicMock()
    state.is_trend_up.return_value = 0
    state.is_trend_down.return_value = 0
    monkeypatch.setattr(ta, "_REGIME_LOG_MEMO", {})
    monkeypatch.setattr(ta, "_EVAL_DEBUG", False)
    monkeypatch.setattr(ta.cm, "get_current_price_manager", MagicMock(side_effect=RuntimeError("no manager in test")))

    def _evaluate():
        ta.handle_symbol("BTCUSDT", 100.0, pw, pw, analyzer, analyzer, state, state, regime_ctx=regime)
        return capsys.readouterr().out

    assert "resolved trend: flat" in _evaluate()
    assert "resolved trend" not in _evaluate()
    regime.resolved_trend = "up"
    assert "resolved trend: up" in _evaluate()
    assert "resolved trend" not in _evaluate()
    ta._REGIME_LOG_MEMO["BTCUSDT"] = ("up", time.time() - ta._REGIME_LOG_INTERVAL_SEC - 1.0)
    assert "resolved trend: up" in _evaluate()


def test_throttled_fire_names_its_symbol_and_is_traced_once_per_retry_interval(monkeypatch, capsys):
    monkeypatch.setattr(ta, "_BOUNDED_TRACE_TS", {})
    monkeypatch.setattr(ta, "TRADEALL_FIRE_SYMBOLS", {"TAOUSDC"})
    monkeypatch.setattr(ta, "track_and_place_order", MagicMock(side_effect=AssertionError("throttle let a fire through")))
    ts = ta.TrendState(162.0, 222.0)
    ts.start_trend("UP")
    ts.mark_fire_attempt("UP")
    surge = ta.SMALL_SLOPE_THRESHOLD + 1.0

    def _throttled_surges(count, symbol="TAOUSDC"):
        capsys.readouterr()
        for _ in range(count):
            assert ta.logic_small("SMALL", True, symbol, 1, surge, ts, 100.0) is None
        return capsys.readouterr().out

    out = _throttled_surges(3)
    assert out.count("[SMALL-WINDOW] TAOUSDC Momentum BUY surge") == 3
    assert out.count("[FIRE-GATE] TAOUSDC UP retry_cooldown reason=small_window_surge_up confirms=") == 1
    # A symbol tradeall only tracks gets no gate line: its attempts already log "skipped".
    assert "[FIRE-GATE]" not in _throttled_surges(2, symbol="ETHUSDC")
    ts._confirmed_count_up = ta.FIRE_MAX_PER_TREND
    assert _throttled_surges(3).count("[FIRE-GATE] TAOUSDC UP throttle_limit") == 1
    ta._BOUNDED_TRACE_TS[("TAOUSDC", "UP", "throttle_limit", "small_window_surge_up", ts.start_time)] -= ta.FIRE_MIN_RETRY_INTERVAL_SEC
    assert _throttled_surges(2).count("[FIRE-GATE] TAOUSDC UP throttle_limit") == 1



