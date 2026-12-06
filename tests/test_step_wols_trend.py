"""Step-WOLS short-trend estimator test suite (pricewindow SSOT).

Pipeline: raw price -> growth_coefficient = sum(k^p * dy_k) / sum(k^p) over the window's steps.
Per-symbol power from instruments.conf (trend.step_wols_power):
  - BTC (BTCUSDC): p=3.0 (Cubic Step-WOLS)
  - Altcoins / Equities (TAOUSDC, HYPEUSD, ARBUSDC, ...): p=2.0 (Quadratic Step-WOLS)
Supports p=1 (Linear), p=2 (Quadratic), p=3 (Cubic), and arbitrary powers p >= 0.
"""

import assetguardian as ag
import cacheManager as cm
import cachetrend
import math
import monitortrades as mt
import numpy as np
import os
import pricewindow as pw
import rtrade
import time
import unittest
from binance_api.trailing_stop import TrailingStop
from cachetrend import CacheShortTrendManager
from intelligence.internal.state.persistence import calculate_hurst_exponent
from intelligence.internal.state.survival import block_slopes, episodes
from intelligence.internal.state.volatility import calculate_volatility_1h
from intelligence.sentiment.evaluators.price_series_evaluator import apply_short_trend_item
from kraken import trailing_stop as kt_mod
from offline.research.monitortrades_backtest.replay_trend_source import (
    DynamicReplayTrendSource,
    ReplayTrendSource,
)
from providers.market_api import MarketApi, _runtime_market_regime_snapshot
from cachetrend import KalmanStateTracker
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from visuals.drawprices import forecast_linear




class TestSymbolPowerResolution(unittest.TestCase):
    def test_per_symbol_power_from_instruments_conf(self):
        self.assertEqual(pw.step_wols_power_for_symbol("BTCUSDC"), 3.0)
        self.assertEqual(pw.step_wols_power_for_symbol("BTCUSDT"), 3.0)
        self.assertEqual(pw.step_wols_power_for_symbol("BTC"), 3.0)
        self.assertEqual(pw.step_wols_power_for_symbol("TAOUSDC"), 2.0)
        self.assertEqual(pw.step_wols_power_for_symbol("HYPEUSD"), 2.0)
        self.assertEqual(pw.step_wols_power_for_symbol("HYPEUSDC"), 2.0)
        self.assertEqual(pw.step_wols_power_for_symbol("ARBUSDC"), 2.0)
        self.assertEqual(pw.step_wols_power_for_symbol(None), pw.DEFAULT_STEP_WOLS_POWER)
        self.assertEqual(pw.step_wols_power_for_symbol("UNKNOWN_COIN"), pw.DEFAULT_STEP_WOLS_POWER)

    def test_env_and_patch_overrides_take_precedence(self):
        with patch.dict(os.environ, {"MPTRADE_STEP_WOLS_POWER": "1.5"}):
            self.assertEqual(pw.step_wols_power_for_symbol("BTCUSDC"), 1.5)
            self.assertEqual(pw.step_wols_power_for_symbol("TAOUSDC"), 1.5)
        with patch.object(pw, "STEP_WOLS_POWER", 3.0):
            self.assertEqual(pw.step_wols_power_for_symbol("TAOUSDC"), 3.0)


class TestStepWolsGeneralization(unittest.TestCase):
    def test_reference_matches_naive_definition_across_powers(self):
        rng = np.random.default_rng(1)
        prices = 60000 + np.cumsum(rng.normal(0, 5, 300))
        for pwr in (1.0, 2.0, 3.0):
            for sr in (1.0, 1.5, 17.0):
                got = pw.step_wols_slope(prices, sr, power=pwr)
                k = np.arange(1, len(prices), dtype=float) ** pwr
                expected = float(np.dot(k, np.diff(prices)) / k.sum())
                self.assertAlmostEqual(got, expected, places=9)

    def test_buffer_matches_reference_on_subslices_after_trim_and_long_windows(self):
        rng = np.random.default_rng(2)
        buf = pw.IncrementalTrendBuffer()
        hist = 300.0 + np.cumsum(rng.normal(0, 0.05, 3000))
        for px in hist:
            buf.append(float(px))
        buf.trim_front(700)
        n = len(buf.prices)
        for pwr in (1.0, 2.0, 3.0):
            with patch.object(pw, "STEP_WOLS_POWER", pwr):
                for a, b, sr in ((0, n - 1, 0.8), (n - 222, n - 1, 1.0), (n - 1500, n - 1, 1.0),
                                 (5, 9, 1.0), (100, 101, 1.5), (40, 1300, 17.0)):
                    got = buf.step_wols_slope(a, b, sr, power=pwr)
                    ref = pw.step_wols_slope(buf.prices[a:b + 1], sr, power=pwr)
                    self.assertAlmostEqual(got, ref, delta=1e-9 * max(1.0, abs(ref)))
                    res = buf.eval_slice(a, b, sample_rate_sec=sr, power=pwr)
                    self.assertAlmostEqual(res[1], got, places=12)
                    self.assertEqual(res[0], 1 if got > 0 else (-1 if got < 0 else 0))

    def test_eval_slice_matches_instant_trend_from_prices(self):
        rng = np.random.default_rng(3)
        prices = list(111000 + np.cumsum(rng.normal(0, 20, 600)))
        buf = pw.IncrementalTrendBuffer()
        for px in prices:
            buf.append(px)
        for sym in (None, "BTCUSDC", "TAOUSDC"):
            for a, b in ((0, 599), (378, 599), (590, 599)):
                ft, gc, sf, gr, _ = buf.eval_slice(a, b, sample_rate_sec=1.0, symbol=sym)
                eft, egc, esf, egr = pw.instant_trend_from_prices(prices[a:b + 1], 1.0, symbol=sym)
                self.assertEqual(ft, eft)
                self.assertAlmostEqual(gc, egc, delta=1e-9 * max(1.0, abs(egc)))
                self.assertAlmostEqual(sf, esf, places=8)
                self.assertAlmostEqual(gr, egr, places=8)

    def test_single_tick_spike_does_not_flip_a_downtrend(self):
        prices = [60000.0 - 2.0 * i for i in range(222)]
        prices[-1] = prices[-2] + 30.0   # isolated 15x step bounce on the newest tick
        ft, gc, _, _ = pw.instant_trend_from_prices(prices, 1.0)
        self.assertEqual(ft, -1)
        self.assertLess(gc, 0.0)

    def test_constant_and_short_series_are_neutral(self):
        self.assertEqual(pw.step_wols_slope([100.0] * 50, 1.0), 0.0)
        self.assertEqual(pw.step_wols_slope([100.0], 1.0), 0.0)
        buf = pw.IncrementalTrendBuffer()
        for _ in range(50):
            buf.append(100.0)
        self.assertEqual(buf.eval_slice(0, 49, sample_rate_sec=1.0)[:2], (0, 0.0))

    def test_price_window_uses_symbol_power_and_respects_patch(self):
        rng = np.random.default_rng(4)
        sample_px = [float(x) for x in (60000 + np.cumsum(rng.normal(0, 5, 222)))]

        win_btc = pw.PriceWindow("BTCUSDC", 300, sample_rate_sec=1.0, window_seconds=222.0)
        win_tao = pw.PriceWindow("TAOUSDC", 300, sample_rate_sec=1.0, window_seconds=222.0)
        for px in sample_px:
            win_btc.process_price(px)
            win_tao.process_price(px)

        _, gc_btc, _, _ = win_btc.get_short_trend()
        _, gc_tao, _, _ = win_tao.get_short_trend()
        self.assertAlmostEqual(gc_btc, pw.step_wols_slope(sample_px, 1.0, power=3.0), places=9)
        self.assertAlmostEqual(gc_tao, pw.step_wols_slope(sample_px, 1.0, power=2.0), places=9)

        with patch.object(pw, "STEP_WOLS_POWER", 1.0):
            _, gc_lin, _, _ = win_tao.get_short_trend()
            self.assertAlmostEqual(gc_lin, pw.step_wols_slope(sample_px, 1.0, power=1.0), places=9)

    def test_env_resolution_defaults_to_step_wols_and_accepts_aliases(self):
        with patch.dict(os.environ, {"MPTRADE_SHORT_TREND_ESTIMATOR": "step_wols_cubic"}):
            self.assertEqual(pw._resolve_short_trend_estimator(), "step_wols_cubic")
            self.assertEqual(pw._resolve_step_wols_power("step_wols_cubic"), 3.0)
        with patch.dict(os.environ, {"MPTRADE_SHORT_TREND_ESTIMATOR": "step_wols_linear"}):
            self.assertEqual(pw._resolve_short_trend_estimator(), "step_wols_linear")
            self.assertEqual(pw._resolve_step_wols_power("step_wols_linear"), 1.0)
        with patch.dict(os.environ, {"MPTRADE_SHORT_TREND_ESTIMATOR": "step_wols"}):
            self.assertEqual(pw._resolve_short_trend_estimator(), "step_wols")
            self.assertEqual(pw._resolve_step_wols_power("step_wols"), 2.0)
        with patch.dict(os.environ, {"MPTRADE_SHORT_TREND_ESTIMATOR": "bogus"}):
            with self.assertRaises(ValueError):
                pw._resolve_short_trend_estimator()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MPTRADE_SHORT_TREND_ESTIMATOR", None)
            self.assertEqual(pw._resolve_short_trend_estimator(), "step_wols")
        with patch.dict(os.environ, {"MPTRADE_STEP_WOLS_POWER": "3.5"}):
            self.assertEqual(pw._resolve_step_wols_power(), 3.5)

    def test_noise_gating_neutralizes_sub_epsilon_slopes(self):
        prices = [100.0 + 0.001 * (i % 2) for i in range(222)]
        ft_raw, gc, _, _ = pw.instant_trend_from_prices(prices, 1.0)
        with patch.dict(os.environ, {"MPTRADE_TREND_NOISE_GATE_K": "0.5"}):
            ft_gated, _, _, _ = pw.instant_trend_from_prices(prices, 1.0)
            self.assertEqual(ft_gated, 0)

    def test_scale_invariant_upward_formula(self):
        # Sparse window (n_samples=11 -> m=10): threshold is 0.25 * eps = 0.25
        self.assertFalse(CacheShortTrendManager._eval_upward_formula(
            {"growth_coefficient": 0.10, "epsilon": 1.0, "n_samples": 11}
        ))
        self.assertTrue(CacheShortTrendManager._eval_upward_formula(
            {"growth_coefficient": 0.30, "epsilon": 1.0, "n_samples": 11}
        ))
        # Dense 1-second window (n_samples=222 -> m=221): threshold scales by sqrt(10/221) ~ 0.2127 -> ~0.0532
        self.assertTrue(CacheShortTrendManager._eval_upward_formula(
            {"growth_coefficient": 0.10, "epsilon": 1.0, "n_samples": 222}
        ))
        self.assertFalse(CacheShortTrendManager._eval_upward_formula(
            {"growth_coefficient": 0.04, "epsilon": 1.0, "n_samples": 222}
        ))

    def test_get_recent_gradient_o1_telescoped_parity(self):
        rng = np.random.default_rng(7)
        for n_pts in (2, 15, 60, 222):
            sample_px = [float(x) for x in (300.0 + np.cumsum(rng.normal(0, 0.4, n_pts)))]
            win = pw.PriceWindow("TAOUSDC", 300, sample_rate_sec=1.0, window_seconds=222.0)
            for px in sample_px:
                win.process_price(px)
            grad_ref = np.gradient(np.array(sample_px))
            r = win.recent_n
            expected = float(np.mean(grad_ref[-r:])) if len(grad_ref) >= r else float(np.mean(grad_ref))
            self.assertAlmostEqual(win.get_recent_gradient(), expected, places=11)
            # Also verify fallback when prices deque is replaced directly
            win.prices.append(sample_px[-1] + 1.25)
            grad_ref2 = np.gradient(np.array(list(win.prices)))
            expected2 = float(np.mean(grad_ref2[-r:])) if len(grad_ref2) >= r else float(np.mean(grad_ref2))
            self.assertAlmostEqual(win.get_recent_gradient(), expected2, places=11)

    def test_volatility_1h_uses_o1_trend_buf_via_price_deque(self):
        rng = np.random.default_rng(11)
        sample_px = [float(x) for x in (60000.0 + np.cumsum(rng.normal(0, 15.0, 400)))]
        win = pw.PriceWindow("BTCUSDC", 500, sample_rate_sec=1.0, window_seconds=9000.0)
        for px in sample_px:
            win.process_price(px)
        self.assertIs(getattr(win.prices, "_trend_buf", None), win._trend_buf)
        v_fast = calculate_volatility_1h(win.prices, win.sample_rate_sec)
        v_list = calculate_volatility_1h(list(win.prices), win.sample_rate_sec)
        self.assertIsNotNone(v_fast)
        self.assertAlmostEqual(v_fast, v_list, places=4)

    def test_rtrade_effective_trend_filter_k_scale_invariance(self):
        with patch.object(rtrade, "RTRADE_TREND_FILTER_K", 2.0):
            self.assertEqual(rtrade._effective_trend_filter_k(None), 2.0)
            self.assertEqual(rtrade._effective_trend_filter_k({}), 2.0)
            self.assertEqual(rtrade._effective_trend_filter_k({"n_samples": 11}), 2.0)
            self.assertAlmostEqual(
                rtrade._effective_trend_filter_k({"n_samples": 901}),
                2.0 * math.sqrt(10.0 / 900.0),
                places=9,
            )

    def test_per_symbol_fast_trend_window_tao_90s(self):
        self.assertEqual(pw.fast_trend_window_for_symbol("TAOUSDC"), 90.0)
        self.assertEqual(pw.fast_trend_window_for_symbol("TAO"), 90.0)
        self.assertIsNone(pw.fast_trend_window_for_symbol("BTCUSDC"))
        self.assertIsNone(pw.fast_trend_window_for_symbol("HYPEUSD"))
        self.assertIn(90.0, cachetrend.CM_PUBLISHED_TREND_WINDOWS_SEC)

        queried = []
        fake_mgr = SimpleNamespace(
            get_short_trend_for_window=lambda sym, win_sec, now=None: (
                queried.append((sym, win_sec))
                or {"growth_coefficient": 0.5, "epsilon": 0.1, "n_samples": 11}
            ),
            is_trend_up=lambda sym, window_seconds=None, now=None: (
                queried.append(("fallback", sym, window_seconds)) or False
            ),
        )

        with patch.object(cm, "get_short_trend_manager", return_value=fake_mgr):
            self.assertTrue(mt.is_trend_up("TAOUSDC"))
            self.assertEqual(queried, [("TAOUSDC", 90.0)])
            queried.clear()
            self.assertFalse(mt.is_trend_up("BTCUSDC"))
            self.assertEqual(queried, [("fallback", "BTCUSDC", None)])

    def test_replay_trend_source_fast_window_and_dynamic_noise_gate(self):
        rts = ReplayTrendSource(["TAOUSDC", "BTCUSDC"])
        self.assertEqual(rts._windows["TAOUSDC"].window_seconds, 90.0)
        self.assertAlmostEqual(rts._windows["BTCUSDC"].window_seconds, 222.0, places=6)
        for i in range(10):
            rts.advance("TAOUSDC", 1000.0 + i, 300.0 + i * 2.0)
        self.assertTrue(rts.is_trend_up("TAOUSDC", window_seconds=90.0))
        self.assertEqual(rts._cached_trend_up["TAOUSDC"], True)
        self.assertFalse(rts.should_wait("BUY", "TAOUSDC", window_seconds=90.0, use_noise_gate=False))
        self.assertTrue(rts.should_wait("SELL", "TAOUSDC", window_seconds=90.0, use_noise_gate=False))

        sample_grad_px = [100.0, 102.0, 98.0, 102.0, 98.0, 100.01]
        self.assertAlmostEqual(
            pw.std_of_gradient(sample_grad_px),
            float(np.std(np.gradient(np.asarray(sample_grad_px, dtype=np.float64)))),
            places=12,
        )

        drts = DynamicReplayTrendSource(["TAOUSDC"])
        # Oscillating noisy prices with tiny positive final step: gc is tiny (< 0.25 * eps) -> False
        for i, p in enumerate([100.0, 102.0, 98.0, 102.0, 98.0, 100.01]):
            drts.advance("TAOUSDC", 1000.0 + i * 10.0, p)
        self.assertFalse(drts.is_trend_up_at("TAOUSDC", 60.0))
        self.assertTrue(drts.should_wait("TAOUSDC", "B", 60.0, use_noise_gate=True))

    def test_calculate_acceleration_o1_orthogonal_polynomial_parity(self):
        rng = np.random.default_rng(19)
        sample_px = [float(x) for x in (280.0 + np.cumsum(rng.normal(0.05, 0.2, 200)))]
        win = pw.PriceWindow("TAOUSDC", 150, sample_rate_sec=1.0, window_seconds=150.0)
        for px in sample_px:
            win.process_price(px)
        for w_sec in (10.0, 90.0, 180.0, None):
            vel_fast, acc_fast = win.calculate_acceleration(window_sec=w_sec)
            prices = list(win.prices)
            if w_sec is not None:
                n_s = max(int(round(float(w_sec) / 1.0)), 3)
                prices = prices[-n_s:]
            t_min = np.arange(len(prices)) * (1.0 / 60.0)
            y_pct = ((np.array(prices) - prices[0]) / prices[0]) * 100.0
            a, b, _ = np.polyfit(t_min, y_pct, 2)
            vel_ref = float(2.0 * a * t_min[-1] + b)
            acc_ref = float(2.0 * a)
            self.assertAlmostEqual(vel_fast, vel_ref, places=11)
            self.assertAlmostEqual(acc_fast, acc_ref, places=11)

    def test_trend_gate_deferred_uses_fast_window_for_taousdc(self):
        mgr = cm.CacheShortTrendManager(["TAOUSDC"])
        queried = []

        def fake_get_for_win(symbol, window_sec=None):
            if symbol == "TAOUSDC" and window_sec == 90.0:
                return {"growth_coefficient": -0.05, "epsilon": 0.01}
            return None

        def fake_should_wait(side, symbol, window_seconds=None, use_noise_gate=False, **_kw):
            queried.append((side, symbol, window_seconds, use_noise_gate))
            return False

        with patch.object(cm, "get_short_trend_manager", return_value=mgr), \
             patch.object(mgr, "get_short_trend_for_window", side_effect=fake_get_for_win), \
             patch.object(mgr, "should_wait", side_effect=fake_should_wait):
            self.assertFalse(mt._is_trend_gate_deferred("TAOUSDC", side="SELL"))
            self.assertEqual(queried, [("SELL", "TAOUSDC", 90.0, False)])

        # Unpatched CacheShortTrendManager.should_wait reuses preloaded fast-window dict without querying twice.
        win_calls = []

        def count_get_for_win(symbol, window_sec=None, now=None):
            win_calls.append((symbol, window_sec))
            return {"growth_coefficient": -0.05, "epsilon": 0.01} if window_sec == 90.0 else None

        with patch.object(mgr, "get_short_trend_for_window", side_effect=count_get_for_win):
            self.assertTrue(pw.should_wait_short_trend(mgr, "BUY", "TAOUSDC", short_trend_cls=cm.CacheShortTrendManager))
            self.assertEqual(len(win_calls), 1)
            win_calls.clear()
            self.assertFalse(pw.should_wait_short_trend(mgr, "SELL", "TAOUSDC", short_trend_cls=cm.CacheShortTrendManager))
            self.assertEqual(len(win_calls), 1)

    def test_market_api_regime_service_for_reuses_and_caches_services(self):

        api_inst = MarketApi([SimpleNamespace(name="dummy", supports_symbol=lambda s: True)])
        s_default = api_inst._regime_service_for(None)
        s_same = api_inst._regime_service_for(s_default.evaluator.strength_threshold)
        self.assertIs(s_same, s_default)

        s_custom1 = api_inst._regime_service_for(1.5)
        s_custom2 = api_inst._regime_service_for(1.5)
        self.assertIsNot(s_custom1, s_default)
        self.assertIs(s_custom1, s_custom2)

    def test_survival_flat_window_slopes_and_episodes(self):
        ts = np.arange(0.0, 200.0 * 3600.0, 3600.0)
        px_flat = np.full_like(ts, 100.0)
        bt, bs = block_slopes(ts, px_flat, window_h=24, step_h=8)
        self.assertTrue(len(bs) > 0)
        self.assertTrue(np.all(bs == 0.0))
        eps = episodes(bt, bs, window_h=24)
        self.assertEqual(eps, [])

    def test_hurst_and_forecast_linear_closed_form_ols_parity(self):
        rng = np.random.default_rng(42)
        prices = [float(x) for x in (1000.0 + np.cumsum(rng.normal(0.1, 1.5, 500)))]
        h = calculate_hurst_exponent(prices)
        self.assertIsNotNone(h)
        self.assertTrue(0.0 <= h <= 1.0)

        t_in = np.linspace(1000.0, 2000.0, 50)
        p_in = 50.0 + 0.025 * (t_in - t_in[0]) + rng.normal(0.0, 0.2, 50)
        fp = forecast_linear(t_in, p_in, horizon=10)
        x_in = np.arange(len(p_in))
        m_ref, b_ref = np.polyfit(x_in, p_in, 1)
        x_future = np.arange(len(p_in), len(p_in) + 10)
        np.testing.assert_allclose(fp, m_ref * x_future + b_ref, rtol=1e-11, atol=1e-11)

    def test_kalman_state_tracker_current_trend_normalized_lookup(self):
        tracker = KalmanStateTracker(["TAOUSDC"])
        tracker._now = lambda: 1010.0
        tracker._state["TAOUSDC"] = {"ts": 1000.0, "kalman_trend": 1.0}
        self.assertEqual(tracker.current_trend(" taousdc "), (1, 10.0))
        self.assertEqual(tracker.current_trend("TAOUSDC"), (1, 10.0))

    def test_assetguardian_trend_defer_uses_fast_window_and_mem_published_window(self):

        now_ts = time.time()
        mgr = cm.CacheShortTrendManager(["TAOUSDC"])
        mgr._set_mem(
            "TAOUSDC",
            growth_coefficient=0.05,
            gradient_recent=0.05,
            epsilon=0.01,
            current_price=350.0,
            ts=now_ts,
            dynamic={
                "90": {
                    "growth_coefficient": -0.08,
                    "gradient_recent": -0.08,
                    "epsilon": 0.01,
                    "n_samples": 90,
                    "window_seconds": 90.0,
                    "current_price": 350.0,
                    "ts": now_ts,
                }
            },
        )
        # In-memory _mem dynamic["90"] is negative -> BUY should defer on 90s window even though 222s top-level is positive
        with patch.object(cm, "get_short_trend_manager", return_value=mgr), \
             patch.object(ag, "_save_symbol_campaign"):
            ready, new_state = ag._trend_defer_ready("TAOUSDC", "buy", "BUY", 5.0, {})
            self.assertFalse(ready)
            self.assertIn("trend_defer", new_state)

    def test_trailing_stop_trend_value_prefers_symbol_fast_window_when_available(self):

        now_ts = time.time()
        snap_tao = {
            "growth_coefficient": 0.04,
            "gradient_recent": 0.04,
            "ts": now_ts,
            "dynamic": {
                "90": {
                    "growth_coefficient": -0.11,
                    "gradient_recent": -0.09,
                    "ts": now_ts,
                }
            },
        }
        snap_btc = {
            "growth_coefficient": 0.04,
            "gradient_recent": 0.04,
            "ts": now_ts,
            "dynamic": {
                "90": {
                    "growth_coefficient": -0.11,
                    "gradient_recent": -0.09,
                    "ts": now_ts,
                }
            },
        }
        ts_obj = TrailingStop.__new__(TrailingStop)
        fake_mgr = MagicMock()
        fake_mgr.get_fresh_snapshot.side_effect = lambda s: snap_tao if "TAO" in s else snap_btc
        with patch.object(cm, "get_short_trend_manager", return_value=fake_mgr):
            self.assertAlmostEqual(ts_obj.trend("TAOUSDC"), -0.11, places=6)
            self.assertAlmostEqual(ts_obj.trend("BTCUSDC"), 0.04, places=6)

        kt_obj = kt_mod.KrakenTrailing.__new__(kt_mod.KrakenTrailing)
        with patch("state_io.read_recovering_previous", return_value={"TAOUSD": snap_tao, "XBTUSD": snap_btc}):
            self.assertAlmostEqual(kt_obj.trend("TAOUSD"), -0.11, places=6)
            self.assertAlmostEqual(kt_obj.trend("XBTUSD"), 0.04, places=6)

    def test_apply_short_trend_item_populates_growth_horizons(self):

        entry = {}
        tinfo = {
            "current_price": 350.0,
            "final_trend": -1,
            "growth_coefficient": -0.09,
            "slope_full": -0.5,
            "gradient_recent": -0.07,
            "dynamic": {
                "90": {"slope_full": -0.4, "final_trend": -1, "growth_coefficient": -0.09},
                "900": {"slope_full": 1.2, "final_trend": 1, "growth_coefficient": 0.03},
                "9000": {"slope_full": 4.5, "final_trend": 1, "growth_coefficient": 0.08},
            },
        }
        self.assertTrue(apply_short_trend_item(entry, tinfo))
        self.assertAlmostEqual(entry["growth_3_7m"], -0.09, places=6)
        self.assertAlmostEqual(entry["growth_15m"], 0.03, places=6)
        self.assertAlmostEqual(entry["growth_2_5h"], 0.08, places=6)

    def test_runtime_market_regime_snapshot_uses_symbol_fast_window(self):

        w90 = {"growth_coefficient": -0.15, "gradient_recent": -0.15, "epsilon": 0.02, "window_seconds": 90.0, "ts": 1000.0}
        snap = {
            "growth_coefficient": 0.05,
            "gradient_recent": 0.05,
            "epsilon": 0.02,
            "window_seconds": 222.0,
            "ts": 1000.0,
            "dynamic": {"90": w90},
        }
        fake_mgr = MagicMock()
        fake_mgr.get_fresh_snapshot.return_value = snap
        with patch.object(cm, "get_short_trend_manager", return_value=fake_mgr):
            self.assertIs(_runtime_market_regime_snapshot("TAOUSDC", now=1001.0), w90)
            self.assertIs(_runtime_market_regime_snapshot("BTCUSDC", now=1001.0), snap)

    def test_live_reader_fast_window_stays_fresh_past_120s_without_ohlc_fallback(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            now_s = 1_780_000_500.0
            now_ms = int(now_s * 1000)
            trend_file = os.path.join(tmp_dir, "cache_short_trend.json")
            # Seed disk with a startup dynamic 90s snapshot that is 250s old (> 120s max age) and bearish.
            with open(trend_file, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "TAOUSDC": {
                            "growth_coefficient": -0.40,
                            "gradient_recent": -0.40,
                            "epsilon": 0.02,
                            "window_seconds": 222.0,
                            "ts": now_s - 250.0,
                            "dynamic": {
                                "90": {
                                    "growth_coefficient": -0.40,
                                    "gradient_recent": -0.40,
                                    "epsilon": 0.02,
                                    "window_seconds": 90.0,
                                    "ts": now_s - 250.0,
                                }
                            },
                        }
                    },
                    fh,
                )

            # Live Cache24 ticks in the last 90s show a clear bullish climb.
            entries = [
                [now_ms - (109 - i) * 1000, 250.0 + 0.30 * i + (0.01 if i % 2 else -0.01)]
                for i in range(110)
            ]
            c24 = cm.Cache24PriceManager(
                sync_ts=9999,
                filename=os.path.join(tmp_dir, "cache_24_price_TAOUSDC.json"),
                symbols=["TAOUSDC"],
                read_only=True,
                data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
            )
            c24.cache["TAOUSDC"] = entries
            cpm = cm.CacheCurrentPriceManager(
                sync_ts=9999,
                symbols=["TAOUSDC"],
                filename=os.path.join(tmp_dir, "cp.json"),
                ws_manager=None,
                read_only=True,
                data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
            )
            cpm.on_items_update("TAOUSDC", [[now_ms, entries[-1][1]]])

            instant_mgr = CacheShortTrendManager(
                ["TAOUSDC"],
                trend_file,
                data_sync_mode=cm.CacheManagerInterface.MODE_LIVE_READER,
            )
            instant_mgr.start_computation({"TAOUSDC": c24}, cpm, run_full_eval=False)
            # Simulate TrendCoordinator.evaluate() updating only top-level 222s fields at now_s.
            instant_mgr.update_snapshot(
                "TAOUSDC",
                final_trend=1,
                growth_coefficient=0.30,
                gradient_recent=0.30,
                epsilon=0.02,
                current_price=entries[-1][1],
                ts=now_s,
            )

            def _fail_ohlc(symbol: str, interval_min: int):
                raise AssertionError("live_reader fast window must not fall back to OHLC REST")

            prov = SimpleNamespace(
                name="FakeBinance",
                supports_symbol=lambda _sym: True,
                ohlc_series=_fail_ohlc,
            )
            facade = MarketApi([prov], regime_snapshot_resolver=_runtime_market_regime_snapshot)
            try:
                with patch.object(cm, "get_short_trend_manager", return_value=instant_mgr):
                    ctx = facade.market_regime_context("TAOUSDC", now=now_s)
                self.assertTrue(ctx.fresh)
                self.assertEqual(ctx.source, "snapshot")
                self.assertEqual(ctx.regime, "bull")
            finally:
                instant_mgr.shutdown(timeout=0.5)
                cpm.shutdown(timeout=0.5)

    def test_runtime_market_regime_snapshot_rejects_stale_dynamic_subsnapshot_without_double_call(self):
        stale_w90 = {
            "growth_coefficient": -0.35,
            "gradient_recent": -0.35,
            "epsilon": 0.02,
            "window_seconds": 90.0,
            "ts": 900.0,
        }
        snap = {
            "growth_coefficient": 0.15,
            "gradient_recent": 0.15,
            "epsilon": 0.02,
            "window_seconds": 222.0,
            "ts": 1000.0,
            "dynamic": {"90": stale_w90},
        }
        live_calls = []

        def _cold_live_window(symbol, window_seconds, now=None):
            live_calls.append((symbol, window_seconds, now))
            return None

        fake_mgr = SimpleNamespace(
            writer=False,
            _cache24_managers={"TAOUSDC": object()},
            TREND_STALE_SEC=15.0,
            get_short_trend_for_window=_cold_live_window,
            get_fresh_snapshot=lambda _sym, now=None: snap,
        )
        with patch.object(cm, "get_short_trend_manager", return_value=fake_mgr):
            res = _runtime_market_regime_snapshot("TAOUSDC", now=1001.0)
        self.assertIsNone(res)
        self.assertEqual(len(live_calls), 1)

    def test_kalman_grad_std_and_adaptive_thresholds_in_update(self):

        fed = [100.0, 101.2, 100.8, 102.5, 103.1, 102.9, 104.0]
        ref_std = float(np.std(np.gradient(np.asarray(fed, dtype=float))))
        self.assertAlmostEqual(pw.std_of_gradient(fed), ref_std, places=11)

        tracker = cachetrend.KalmanStateTracker(journal=cachetrend.KalmanJournal(fixed_path=os.devnull), state_path=None)
        big_prices = [100.0 + 0.05 * math.sin(i * 0.2) for i in range(60)]
        res = tracker.update("TAOUSDC", 1000.0, 100.5, 0.01, big_prices, 1.0)
        self.assertIsNotNone(res.get("vol_1h_pct"))
        self.assertIsNotNone(res.get("adapt_reentry_pct"))
        self.assertIsNotNone(res.get("adapt_dca_pct"))

    def test_gt_s_short_trend_noise_deadband_ignores_microstructure_noise(self):
        mgr = cachetrend.CacheShortTrendManager(["BTCUSDC"])
        now_ts = time.time()
        # Tiny negative slope well below noise_floor = 0.25 * 0.10 * sqrt(10 / 99) ~= 0.00794
        noisy_snap = {
            "growth_coefficient": -0.001,
            "gradient_recent": -0.001,
            "epsilon": 0.10,
            "n_samples": 100,
            "window_seconds": 222.0,
            "ts": now_ts,
        }
        strong_drop_snap = {**noisy_snap, "growth_coefficient": -0.02, "gradient_recent": -0.02}
        with patch.object(mgr, "get_fresh_snapshot", return_value=noisy_snap):
            self.assertFalse(
                pw.should_wait_short_trend(mgr, "BUY", "BTCUSDC", short_trend_cls=cachetrend.CacheShortTrendManager)
            )
        with patch.object(mgr, "get_fresh_snapshot", return_value=strong_drop_snap):
            self.assertTrue(
                pw.should_wait_short_trend(mgr, "BUY", "BTCUSDC", short_trend_cls=cachetrend.CacheShortTrendManager)
            )
