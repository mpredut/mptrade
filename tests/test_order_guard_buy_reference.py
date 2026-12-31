import pytest
"""The per-venue switch for the historical BUY reference in order_guard.profit_guard.

With the reference on, a BUY must sit below the lowest sell of the window (minus the
margin); after a rise that anchor blocked every automated Binance buy for two weeks.
Switching it off for a venue must leave the SELL reference untouched."""

import order_guard
import math
import unittest
from external_order_guard import check_external_order_guards
from instrument import Instrument
from llm_order_guard import check_geopolitical_order_guards, check_llm_order_guards
from providers import order_id_context as oic
from providers.market_api import BinanceProvider, MarketApi
from qlimit_order_guard import check_qlimit2_order_guards
from tests.conftest import DummySpotExecutionProvider, make_test_margins
from types import SimpleNamespace
from unittest.mock import patch


def _Provider(name, last_fill=216.28, *, free_bal=10000.0):
    return SimpleNamespace(
        name=name,
        last_opposite_fill=lambda _symbol, _order_type: last_fill,
        free_balance=lambda _asset: free_bal,
        validate_symbol=lambda _symbol: None,
        guards_internally=lambda: False,
    )


def _OrdersProvider(orders=(), *, last_fill=None, side_filter=None, name="binance", orders_by_side=None):
    return DummySpotExecutionProvider(
        name, orders=orders, last_fill=last_fill, side_filter=side_filter, orders_by_side=orders_by_side, free_bal=10000.0
    )


_margins = lambda **overrides: make_test_margins(strip_venue_refs=True, **overrides)


class BuyReferenceSwitchTest(unittest.TestCase):
    def test_buy_reference_off_lets_a_buy_above_old_sells_through(self):
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="off")):
            provider = _Provider("binance")
            # TAO on 24 Sep: lowest sell of the window 216.28, price ~293.
            self.assertTrue(order_guard.profit_guard(
                provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))

    def test_sell_reference_stays_active_when_buy_reference_is_off(self):
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="off")):
            provider = _Provider("binance")
            # Highest buy 276.0: a SELL below it (plus margin) is still refused.
            self.assertFalse(order_guard.profit_guard(
                provider, "TAOUSDC", "SELL", 270.0, 1.15, window_ref=276.0))
            self.assertTrue(order_guard.profit_guard(
                provider, "TAOUSDC", "SELL", 290.0, 1.15, window_ref=276.0))

    def test_profit_guard_passes_profit_depth_to_intelligence(self):
        """Stage 1 reuses its resolved profit diff to hand Stage 2 a profit_depth (diff / margin)."""
        captured = {}

        def spy(provider, symbol, order_type, price, **kw):
            captured["depth"] = kw.get("profit_depth")
            return True, "ok", 1.0

        with patch.object(order_guard, "_MARGINS", _margins()), \
             patch.object(order_guard, "check_intelligence_guards", spy):
            provider = _Provider("binance")
            # Deep profit: (66.0 - 62.1) / 62.1 = 6.28% -> 5.46x the 1.15% margin.
            self.assertTrue(order_guard.profit_guard(
                provider, "HYPEUSDC", "SELL", 66.0, 1.15, window_ref=62.1, qty=1.0))
            self.assertIsNotNone(captured["depth"])
            self.assertGreaterEqual(captured["depth"], 3.0)
            # Shallow profit still clears Stage 1 but carries a sub-release depth.
            captured.clear()
            self.assertTrue(order_guard.profit_guard(
                provider, "HYPEUSDC", "SELL", 63.0, 1.15, window_ref=62.1, qty=1.0))
            self.assertIsNotNone(captured["depth"])
            self.assertLess(captured["depth"], 3.0)
            # Below the margin: Stage 1 blocks, Stage 2 (and the depth) is never reached.
            captured.clear()
            self.assertFalse(order_guard.profit_guard(
                provider, "HYPEUSDC", "SELL", 62.5, 1.15, window_ref=62.1, qty=1.0))
            self.assertNotIn("depth", captured)

    def test_other_venues_keep_the_buy_reference(self):
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="off")):
            self.assertFalse(order_guard.profit_guard(
                _Provider("kraken"), "HYPEUSD", "BUY", 93.0, 1.15, window_ref=56.66))
            self.assertNotEqual(order_guard.get_profit_guard_mode_cfg("kraken", "BUY"), "off")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "BUY"), "off")

    def test_unreadable_value_raises_value_error(self):
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="maybe")):
            with self.assertRaises(ValueError):
                order_guard.get_profit_guard_mode_cfg("binance", "BUY")

    def test_repository_config_sets_binance_buy_reference_dynamic(self):
        with patch.object(order_guard, "_MARGINS", None):
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "BUY"), "dynamic")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("kraken", "BUY"), "strict")

    def test_dynamic_mode_bypasses_in_bull_trend_and_enforces_in_bear_or_flat(self):
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic")):
            provider = _Provider("binance")
            # In confirmed BULL trend: BUY above old sell reference is permitted
            with patch.object(order_guard, "_symbol_trend", return_value="bull"):
                self.assertTrue(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))
            # In BEAR trend: BUY above old sell reference is blocked for defense
            with patch.object(order_guard, "_symbol_trend", return_value="bear"):
                self.assertFalse(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))
            # In FLAT/UNKNOWN trend: defensive guard is maintained
            with patch.object(order_guard, "_symbol_trend", return_value="unknown"):
                self.assertFalse(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))

    def test_provider_as_string_and_case_insensitivity(self):
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="off")):
            # Both string name and Provider object with various casings must work
            self.assertTrue(order_guard.profit_guard("binance", "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))
            self.assertTrue(order_guard.profit_guard("Binance", "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))
            self.assertTrue(order_guard.profit_guard(_Provider("Binance"), "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("Binance", "BUY"), "off")

    def test_missing_default_buy_reference_in_margins_raises_key_error(self):
        with patch.object(order_guard, "_MARGINS", {"binance": 1.15}):
            with self.assertRaises(KeyError):
                order_guard.get_profit_guard_mode_cfg("binance", "BUY")
            with self.assertRaises(KeyError):
                order_guard.get_profit_guard_mode_cfg("kraken", "BUY")

    def test_real_binance_provider_integration(self):
        with patch.object(order_guard, "_MARGINS", None):
            provider = BinanceProvider()
            self.assertEqual(order_guard.get_profit_guard_mode_cfg(provider.name, "BUY"), "dynamic")
            # Keep the real provider/config routing, but isolate its history I/O.
            with patch.object(provider, "get_orders", return_value=[]) as history, \
                    patch.object(order_guard, "_symbol_trend", return_value="bull"):
                self.assertTrue(order_guard.profit_guard(provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))
                history.assert_called_with(
                    "TAOUSDC", "SELL", order_guard.get_dynamic_window_sec_cfg("TAOUSDC"))
                history.return_value = [{"price": 216.28}]
                self.assertFalse(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))
            # SELL is judged lot by lot on the venue: under an open buy plus the margin it is still blocked
            self.assertEqual(order_guard.get_profit_guard_mode_cfg(provider.name, "SELL"), "lots")
            bought = lambda side, _sym, _win: [{"price": 276.0, "qty": 1.0, "timestamp": 1.7e12}] if side == "BUY" else []
            with patch.object(provider, "get_trade_orders", side_effect=bought):
                self.assertFalse(order_guard.profit_guard(provider, "TAOUSDC", "SELL", 270.0, 1.15))
                self.assertTrue(order_guard.profit_guard(provider, "TAOUSDC", "SELL", 290.0, 1.15))

    def test_instrument_pipeline_respects_buy_reference_switch(self):
        p = DummySpotExecutionProvider("binance", free_bal=10000.0, requires_permit=True)
        p.placed = []
        p.get_current_price = lambda symbol: 293.0
        p.profit_guard_window_ref = lambda symbol, side, safeback_override=None: 216.28 if side == "BUY" else 276.0
        p.order_status = lambda symbol, order_id: {"orderId": order_id, "status": "FILLED"}
        p.place_order = lambda symbol, side, price, qty, **kwargs: (
            p.placed.append({"side": side, "qty": qty, "price": price}) or {"orderId": "123", "status": "FILLED"}
        )
        inst = Instrument(name="TAO", symbol="TAOUSDC", provider="binance", base="TAO", quote="USDC", api=MarketApi([p]))

        # Exercise reference routing without live trend discovery on a cold cache.
        with patch.object(order_guard, "_symbol_trend", return_value="unknown"):
            # With binance_buy_reference = off: BUY at 293 (above past sell 216.28) is accepted
            with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="off")):
                res = inst.place("BUY", 293.0, 1.0, motivation="test_buy", cache_permit=object(), smart=False, wait_for_trend=False, caller_owns_retry=True)
                self.assertIsNotNone(res)
                self.assertEqual(len(p.placed), 1)

            # With binance_buy_reference = strict: BUY at 293 (above past sell 216.28) is refused by profit_guard
            p.placed.clear()
            with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="strict")):
                res = inst.place("BUY", 293.0, 1.0, motivation="test_buy", cache_permit=object(), smart=False, wait_for_trend=False, caller_owns_retry=True)
                self.assertIsNone(res)
                self.assertEqual(len(p.placed), 0)

    def test_dynamic_window_scaling_by_trend(self):
        # Favorable: 8h (BUY in bull / SELL in bear), Flat: 48h, Adverse: 72h (BUY in bear / SELL in bull)
        with patch.object(order_guard, "_symbol_trend", return_value="bull"):
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="BUY"), 8.0 * 3600.0)
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="SELL"), 72.0 * 3600.0)
            self.assertEqual(order_guard.get_window_cfg("binance", "TAOUSDC", "BUY"), 8.0 * 3600.0)

        with patch.object(order_guard, "_symbol_trend", return_value="bear"):
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="BUY"), 72.0 * 3600.0)
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="SELL"), 8.0 * 3600.0)
            self.assertEqual(order_guard.get_window_cfg("binance", "TAOUSDC", "BUY"), 72.0 * 3600.0)

        with patch.object(order_guard, "_symbol_trend", return_value="flat"):
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="BUY"), 48.0 * 3600.0)
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="SELL"), 48.0 * 3600.0)
            self.assertEqual(order_guard.get_window_cfg("binance", "TAOUSDC", "BUY"), 48.0 * 3600.0)

        with patch.object(order_guard, "_symbol_trend", return_value="unknown"):
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="BUY"), 48.0 * 3600.0)
            self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="SELL"), 48.0 * 3600.0)

    def test_dynamic_window_bounds_clamping(self):
        # Configured extreme values are safely clamped into user-defined bands
        with patch.object(order_guard, "_MARGINS", _margins(dynamic_window_favorable_h=1.0, dynamic_window_adverse_h=500.0)):
            with patch.object(order_guard, "_symbol_trend", return_value="bull"):
                self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="BUY"), 4.0 * 3600.0)  # clamped to min 4h
                self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="SELL"), 168.0 * 3600.0)  # clamped to max 168h
            with patch.object(order_guard, "_symbol_trend", return_value="bear"):
                self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="BUY"), 168.0 * 3600.0)  # clamped to max 168h (7d)
                self.assertEqual(order_guard.get_dynamic_window_sec_cfg("TAOUSDC", order_type="SELL"), 4.0 * 3600.0)  # clamped to min 4h

    def test_dynamic_window_protects_against_recent_top_and_permits_pullback(self):
        # Recent sell at 290.0 within 8h bull window
        provider = _OrdersProvider([{"price": 290.0, "qty": 1.0, "timestamp": 1000.0}])
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic")):
            with patch.object(order_guard, "_symbol_trend", return_value="bull"):
                # BUY at 293.0 is higher than recent sell 290.0 -> BLOCKED (protects from buying top)
                self.assertFalse(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=290.0))
                # BUY at 285.0 is below recent sell 290.0 (+1.72% diff) -> ALLOWED (pullback re-entry)
                self.assertTrue(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 285.0, 1.15, window_ref=290.0))

    def test_dynamic_window_ancient_sell_expires_in_bull_trend(self):
        provider = _OrdersProvider(last_fill=216.28)
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic")):
            with patch.object(order_guard, "_symbol_trend", return_value="bull"):
                # window_ref is None because no orders in 8h -> permitted without 14-day lockup
                self.assertTrue(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=None))
                # Even if legacy caller passed ancient window_ref 216.28, get_orders shows 0 recent fills in 8h
                self.assertTrue(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28))

    def test_dynamic_window_bear_market_holds_long_defensive_memory(self):
        provider = _OrdersProvider([{"price": 300.0, "qty": 1.0, "timestamp": 1000.0}])
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic")):
            with patch.object(order_guard, "_symbol_trend", return_value="bear"):
                # BUY at 298.0 against 300.0 sell is only 0.67% diff < 1.15% -> BLOCKED
                self.assertFalse(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 298.0, 1.15, window_ref=300.0))

    def test_dynamic_window_ancient_sell_expires_in_flat_trend(self):
        provider = _OrdersProvider(last_fill=216.28)
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic")):
            with patch.object(order_guard, "_symbol_trend", return_value="flat"):
                # In flat trend (48h window), 10-day-old anchor 216.28 is outside 48h -> BUY at 298 is permitted!
                self.assertTrue(order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 298.0, 1.15, window_ref=216.28))

    def _ai_window_case(self, mode, verdict, side="BUY", price_trend="flat"):
        """Run one dynamic-mode check under an advisor verdict; return (allowed, window hours asked of the venue)."""
        provider = _OrdersProvider(last_fill=216.28)
        asked = []
        inner = provider.get_orders
        provider.get_orders = lambda symbol, opp_side, window_s: (asked.append(window_s / 3600.0), inner(symbol, opp_side, window_s))[1]
        refs = dict(binance_buy_reference="dynamic", binance_sell_reference="dynamic", dynamic_window_ai_bias_mode=mode)
        order_guard._AI_BIAS_MEMO.clear()
        with patch.object(order_guard, "_MARGINS", _margins(**refs)), \
                patch.object(order_guard, "_symbol_trend", return_value=price_trend), \
                patch.object(order_guard, "load_cached_sentiment_advisor_eval", return_value=verdict):
            allowed = order_guard.profit_guard(provider, "TAOUSDC", side, 293.0, 1.15, window_ref=None)
            asked[:] = [max(asked)]  # The regime's window is the widest one read; the shorter ones are nested in it.
            # The window the venue reference is built with (Instrument.place) is the same one.
            asked.append(order_guard.get_window_cfg("binance", "TAOUSDC", side) / 3600.0)
        order_guard._AI_BIAS_MEMO.clear()
        return allowed, asked

    def test_the_sentiment_advisor_picks_the_buy_window_only_when_enforced_and_fresh(self):
        import time
        bullish = {"recommended_action": "ACCUMULATE", "market_bias": "BULLISH", "risk_level": "MODERATE", "ts": time.time()}
        defensive = {"recommended_action": "DEFENSIVE", "market_bias": "BEARISH", "risk_level": "HIGH", "ts": time.time()}
        cautious = {"recommended_action": "HOLD", "market_bias": "CAUTION", "risk_level": "HIGH", "ts": time.time()}
        stale = {**bullish, "ts": time.time() - order_guard._AI_BIAS_MAX_AGE_SEC - 60.0}
        # Shadow and off leave the price-trend window (flat, 48h) in force; enforce applies the advisor's.
        self.assertEqual(self._ai_window_case("off", bullish)[1], [48.0, 48.0])
        self.assertEqual(self._ai_window_case("shadow", bullish)[1], [48.0, 48.0])
        self.assertEqual(self._ai_window_case("enforce", bullish)[1], [8.0, 8.0])
        self.assertEqual(self._ai_window_case("enforce", defensive)[1], [72.0, 72.0])
        # A cautious, stale or missing verdict never moves the window, whatever the price trend reads;
        # a SELL never reads the advisor.
        for verdict in (cautious, stale, None):
            self.assertEqual(self._ai_window_case("enforce", verdict)[1], [48.0, 48.0])
            self.assertEqual(self._ai_window_case("enforce", verdict, price_trend="bear")[1], [72.0, 72.0])
            self.assertEqual(self._ai_window_case("enforce", verdict, price_trend="bull")[1], [8.0, 8.0])
        # A directional verdict replaces the price trend in both directions.
        self.assertEqual(self._ai_window_case("enforce", bullish, price_trend="bear")[1], [8.0, 8.0])
        self.assertEqual(self._ai_window_case("enforce", defensive, price_trend="bull")[1], [72.0, 72.0])
        self.assertEqual(self._ai_window_case("enforce", defensive, side="SELL")[1], [48.0, 48.0])
        self.assertEqual(order_guard.ai_bias_buy_trend(margins=_margins(dynamic_window_ai_bias_mode="off")), (None, "off"))

    def test_the_fills_of_an_isolated_owner_are_no_profit_reference_for_the_other_bots(self):
        import time
        now_ms = int(time.time() * 1000.0)
        # tradeall sold at 120; rtrade then ran one round trip of the same size: bought at 99.4, sold at 99.9.
        rows = [
            {"side": side, "price": px, "quantity": 5.0, "qty": 5.0, "timestamp": now_ms - int(age_h * 3600e3),
             "time": now_ms - int(age_h * 3600e3), "clientOrderId": cid}
            for age_h, side, px, cid in (
                (2.0, "SELL", 120.0, "TA_OR_abfb8031ae8c436d9259"),
                (1.0, "BUY", 99.4, "RT_rtrade-TAOUSDC_0_MXGJQ22M0V"),
                (0.5, "SELL", 99.9, "RT_rtrade-TAOUSDC_0_MXGJQZL70W"),
            )
        ]
        win = 48.0 * 3600.0
        tiers = dict(dynamic_window_favorable_h=8, dynamic_window_flat_h=48, dynamic_window_adverse_h=72)
        with patch("providers.market_api._get_allorders") as allorders, \
                patch.object(order_guard, "_MARGINS", _margins(**tiers)):
            allorders.return_value.get_trade_orders.side_effect = (
                lambda side, _symbol, _since_s: [dict(row) for row in rows if row["side"] == side]
            )
            provider = BinanceProvider()
            self.assertEqual([o["owner"] for o in provider.get_orders("TAOUSDC", "SELL", win)], ["tradeall", "rtrade"])
            # Another bot: rtrade's sale at 99.9 is no sale to buy back under and its buy did not buy back the
            # sale at 120; its buy at 99.4 is no cost a SELL has to clear either.
            self.assertEqual(order_guard._nested_dynamic_window_ref(provider, "TAOUSDC", "BUY", win, "tradeall"), 120.0)
            self.assertEqual(order_guard._reference_fills(provider, "TAOUSDC", "BUY", win, "assetguardian"), [])
            # rtrade itself still reads every fill: its buy closed the sale at 120, its own sale at 99.9 is open.
            self.assertEqual(order_guard._nested_dynamic_window_ref(provider, "TAOUSDC", "BUY", win, "rtrade"), 99.9)

    def test_a_dynamic_buy_of_a_known_size_answers_to_the_dearest_open_sales_it_buys_back(self):
        import time
        now_ms = time.time() * 1000.0
        # Three sales still open in the 48h window, none in the 8h tier: 0.5 at 120, 1.0 at 110, 0.2 at 95.
        fills = [(30.0, "SELL", 120.0, 0.5), (20.0, "SELL", 110.0, 1.0), (9.0, "SELL", 95.0, 0.2)]

        class _Fills:
            name = "binance"

            def get_orders(self, symbol, side, window_s):
                return [
                    {"side": s, "price": px, "quantity": qty, "timestamp": now_ms - age_h * 3600e3}
                    for age_h, s, px, qty in fills if s == side and age_h * 3600.0 <= window_s
                ]

        provider = _Fills()
        flat_s = 48.0 * 3600.0
        tiers = dict(dynamic_window_favorable_h=8, dynamic_window_flat_h=48, dynamic_window_adverse_h=72)
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic", **tiers)), \
                patch.object(order_guard, "_symbol_trend", return_value="flat"):
            ref = lambda qty: order_guard._nested_dynamic_window_ref(provider, "X", "BUY", flat_s, None, qty)
            # No quantity, or more than is open: the lowest open sale, as before.
            self.assertEqual([ref(None), ref(2.0)], [95.0, 95.0])
            # A known quantity buys back the dearest units first and answers to the last lot it reaches.
            self.assertEqual([ref(0.5), ref(0.6), ref(1.5), ref(1.6)], [120.0, 110.0, 110.0, 95.0])
            # 0.4 at 115 buys back part of the sale at 120; 1.0 at 115 would reach the one at 110.
            small = order_guard.evaluate_math_profit_reference(provider, "X", "BUY", 115.0, 1.15, qty=0.4)
            large = order_guard.evaluate_math_profit_reference(provider, "X", "BUY", 115.0, 1.15, qty=1.0)
            unsized = order_guard.evaluate_math_profit_reference(provider, "X", "BUY", 115.0, 1.15)
            self.assertEqual([small.allowed, large.allowed, unsized.allowed], [True, False, False])
            self.assertAlmostEqual(order_guard.profit_gate_pass_price("BUY", 115.0, large), 110.0 * (1.0 - 0.0115))
            # A sale inside a shorter tier keeps its strict hold on a buy larger than itself: the strictest
            # window still wins, so a defensive regime is never looser than a less defensive one.
            fills.append((2.0, "SELL", 100.0, 0.1))
            self.assertEqual([ref(0.1), ref(0.4), ref(None)], [100.0, 100.0, 95.0])
        # The pairing is symmetric (a SELL closes the cheapest buys first) and belongs to the dynamic mode only.
        buys = [(0.5, 90.0), (1.0, 100.0), (0.2, 105.0)]
        paired = lambda qty, mode="dynamic": order_guard._aggregate_reference_prices(buys, [], "SELL", mode, qty)
        self.assertEqual([paired(0.5), paired(1.6), paired(9.0), paired(0.5, "strict")], [90.0, 105.0, 105.0, 105.0])

    def test_a_wider_dynamic_window_is_never_more_permissive_than_a_narrower_one(self):
        import time
        now_ms = time.time() * 1000.0
        # The low sale 30h ago was bought back 10h ago by its own seller, above it (a buy closes the sales it
        # bought back under first, then its owner's own); the operator's high sale 60h ago was not.
        fills = [
            (60.0, "SELL", 120.0, 10.0, "and_op1"), (30.0, "SELL", 95.0, 5.0, "TA_OR_1"),
            (10.0, "BUY", 119.5, 5.0, "TA_OR_2"),
        ]

        class _Fills:
            name = "binance"

            def get_orders(self, symbol, side, window_s):
                return [
                    {"side": s, "price": px, "quantity": qty, "timestamp": now_ms - age_h * 3600e3, "clientOrderId": cid}
                    for age_h, s, px, qty, cid in fills if s == side and age_h * 3600.0 <= window_s
                ]

        provider = _Fills()
        wide_s = 72.0 * 3600.0
        # Alone, the 72h window sees only the lot still open at 120 and would pass a BUY the 48h window refuses.
        alone = order_guard._resolve_window_ref_from_orders(
            provider, "X", "BUY", wide_s, provider.get_orders("X", "SELL", wide_s), eff_mode="strict"
        )
        self.assertEqual(alone, 120.0)
        tiers = dict(dynamic_window_favorable_h=8, dynamic_window_flat_h=48, dynamic_window_adverse_h=72)
        with patch.object(order_guard, "_MARGINS", _margins(**tiers)):
            self.assertEqual(order_guard._nested_dynamic_window_ref(provider, "X", "BUY", 48.0 * 3600.0), 95.0)
            self.assertEqual(order_guard._nested_dynamic_window_ref(provider, "X", "BUY", wide_s), 95.0)
            self.assertIsNone(order_guard._nested_dynamic_window_ref(provider, "X", "BUY", 8.0 * 3600.0))

        # Even if a caller passes a looser passing window_ref (120.0 -> BUY @ 110.0 is +8.33% >= 1.15%),
        # evaluate_math_profit_reference in dynamic mode MUST still enforce the stricter nested 48h ref (95.0 -> BLOCKED).
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic", **tiers)), \
                patch.object(order_guard, "_symbol_trend", return_value="bear"):
            v_none = order_guard.evaluate_math_profit_reference(provider, "X", "BUY", 110.0, 1.15, window_ref=None)
            v_looser = order_guard.evaluate_math_profit_reference(provider, "X", "BUY", 110.0, 1.15, window_ref=120.0)
            self.assertFalse(v_none.allowed)
            self.assertFalse(v_looser.allowed)
            self.assertEqual(v_looser.reason, "profit_guard")
            self.assertLess(v_looser.diff_pct, 0.0)

        # A5: Monotonic profit_depth + no stale expired out-of-window anchor leak in dynamic mode
        prov_recent = _OrdersProvider([{"price": 110.0, "qty": 1.0, "timestamp": now_ms - 3600e3}])
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic", **tiers)), \
                patch.object(order_guard, "_symbol_trend", return_value="bull"):
            v_hi = order_guard.evaluate_math_profit_reference(prov_recent, "X", "BUY", 98.5, 2.0, window_ref=100.0)
            v_lo = order_guard.evaluate_math_profit_reference(prov_recent, "X", "BUY", 97.5, 2.0, window_ref=100.0)
            self.assertTrue(v_hi.allowed and v_lo.allowed)
            self.assertGreater(v_lo.profit_depth, v_hi.profit_depth)
        prov_empty = _OrdersProvider([])
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic", **tiers)), \
                patch.object(order_guard, "_symbol_trend", return_value="bull"):
            v_empty = order_guard.evaluate_math_profit_reference(prov_empty, "X", "BUY", 90.0, 2.0, window_ref=100.0)
            self.assertTrue(v_empty.allowed)
            self.assertIsNone(v_empty.profit_depth)

    def test_the_repository_enforces_the_advisor_window(self):
        self.assertEqual(order_guard._load_margins()["dynamic_window_ai_bias_mode"], "enforce")

    def test_sell_orders_never_use_short_dynamic_window(self):
        # On SELL with a static mode, get_window_cfg returns the full venue window (4320h=180d on Binance/HL/Kraken
        # since 14 Dec 2026, lot-rule audit #3; default_window_h=336 still applies to T212), never the short dynamic one.
        with patch.object(order_guard, "_symbol_trend", return_value="bull"):
            self.assertEqual(order_guard.get_window_cfg("binance", "TAOUSDC", "SELL"), 4320.0 * 3600.0)
            self.assertEqual(order_guard.get_window_cfg("kraken", "HYPEUSD", "SELL"), 4320.0 * 3600.0)

        # On SELL, profit guard NEVER allows selling below buy price + margin
        provider = _Provider("binance")
        self.assertFalse(order_guard.profit_guard(
            provider, "TAOUSDC", "SELL", 270.0, 1.15, window_ref=276.0))

    def test_math_rejection_short_circuits_intelligence_guards(self):
        """Mathematical failure must return False without executing intelligence or macro shadow checks."""
        provider = _Provider("binance", last_fill=216.28)

        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="strict")):
            with patch.object(order_guard, "check_intelligence_guards", return_value=(True, "ok", 1.0)) as mock_intel:
                # BUY at 293 with sell anchor 216.28 -> mathematically unprofitable (diff = -35% < 1.15%)
                allowed = order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 293.0, 1.15, window_ref=216.28
                )
                self.assertFalse(allowed)
                self.assertFalse(mock_intel.called, "Intelligence guards should not be evaluated on mathematically rejected orders")

    def test_profit_guard_skips_intelligence_when_qty_none_or_non_positive(self):
        """Mathematically valid orders must skip heavy intelligence evaluation when qty is None or <= 0."""
        provider = _Provider("binance", last_fill=300.0)

        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="strict")):
            with patch.object(order_guard, "check_intelligence_guards", return_value=(True, "ok", 1.0)) as mock_intel:
                # Mathematically profitable: BUY 280 vs sell anchor 300 (diff 6.67% >= 1.15%)
                allowed_none = order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 280.0, 1.15, window_ref=300.0, qty=None
                )
                self.assertTrue(allowed_none)
                self.assertFalse(mock_intel.called, "Intelligence guards must be skipped when qty is None")

                mock_intel.reset_mock()
                allowed_zero = order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 280.0, 1.15, window_ref=300.0, qty=0.0
                )
                self.assertTrue(allowed_zero)
                self.assertFalse(mock_intel.called, "Intelligence guards must be skipped when qty is 0.0")

                mock_intel.reset_mock()
                allowed_positive = order_guard.profit_guard(
                    provider, "TAOUSDC", "BUY", 280.0, 1.15, window_ref=300.0, qty=1.5
                )
                self.assertTrue(allowed_positive)
                self.assertTrue(mock_intel.called, "Intelligence guards must be evaluated when qty is positive")

    def test_instrument_preflight_refuses_zero_balance(self):
        """Instrument.place must refuse BUY orders at Stage 0 if provider free balance is zero or empty."""
        provider = _Provider("binance", last_fill=300.0, free_bal=0.0)
        api = MarketApi([provider])
        inst = Instrument("TAO", "TAOUSDC", provider="binance", quote="USDC", api=api)
        order = inst.place("BUY", 280.0, 1.0, caller_owns_retry=True)
        self.assertIsNone(order)

    def test_active_cycle_window_ref_ignores_closed_cycles(self):
        """Closed higher-price BUY cycles (including <=2% spot fee dust) must not poison
        the active cycle's SELL reference price."""
        provider = _OrdersProvider(
            name="kraken",
            orders_by_side={
                "BUY": [
                    {"price": 90.0, "qty": 10.0, "timestamp": 3000.0},
                    {"price": 120.0, "qty": 10.0, "timestamp": 1000.0},
                ],
                "SELL": [
                    # Sold 99.9% of the 120.0 lot (0.1% spot fee dust remaining)
                    {"price": 130.0, "qty": 9.99, "timestamp": 2000.0},
                ],
            },
        )
        ref = order_guard.window_reference(provider, "HYPEUSD", "SELL", 14 * 86400, reference_mode="strict")
        self.assertEqual(ref, 90.0)
        with patch.object(order_guard, "_MARGINS", _margins()):
            # Selling at 100.0 (+11.1% above active 90.0 BUY) is permitted
            self.assertTrue(
                order_guard.profit_guard(provider, "HYPEUSD", "SELL", 100.0, 1.15, window_ref=ref)
            )

    def test_the_lot_audit_names_the_sales_that_closed_another_owners_lot_under_the_margin(self):
        """The lot book records what each sale closed and the daily audit reads it back. On 9 Dec 2026 the AI's
        first sale closed tradeall's 147.9 lot under the margin and 3.62 TAO of the operator's 153.9 lot at a
        loss; the two later sales closed only lots they had paid for."""
        from orchestratorOS.lib.lot_book_audit import audit_lot_books, format_lot_audit

        provider = self._tao_provider()
        buys, sells = provider.get_orders("TAOUSDC", "BUY", 0), provider.get_orders("TAOUSDC", "SELL", 0)
        closings = []
        order_guard.open_lots(buys, sells, "SELL", 1.15, closings=closings)
        self.assertEqual(
            [(oic.fill_owner(sale), lot[1], lot[2], round(qty, 4)) for sale, lot, qty in closings],
            [
                ("ai_executor", 147.9, "tradeall", 1.0753), ("ai_executor", 153.9, "manual", 3.6195),
                ("ai_executor", 147.0, "tradeall", 5.1106), ("ai_executor", 147.1, "tradeall", 2.4631),
                ("tradeall", 147.1, "tradeall", 0.0924), ("tradeall", 147.3, "tradeall", 0.6381),
            ],
        )

        class _Inst:
            def __init__(self, held, rows=(buys, sells), venue="binance", symbol="TAOUSDC"):
                self.held, self.rows, self.provider_name, self.symbol = held, rows, venue, symbol

            def open_lots(self, side, closings=None):
                if self.held is None:
                    raise RuntimeError("history unavailable")
                return order_guard.open_lots(*self.rows, side, 1.15, self.held, closings=closings)

            def held_base_qty(self):
                return self.held

        first_sale = min(r["timestamp"] for r in sells) / 1000.0
        # A venue that hides the client id: neither the seller nor the lot can be attributed, so it is not judged.
        hashed = (
            [{"side": "BUY", "price": 100.0, "quantity": 1.0, "timestamp": 1000.0 * first_sale, "clientOrderId": "0x34cd5678"}],
            [{"side": "SELL", "price": 90.0, "quantity": 1.0, "timestamp": 1000.0 * first_sale + 1.0, "clientOrderId": "0x12ab5678"}],
        )
        lots_everywhere = _margins(binance_sell_reference="lots", hyperliquid_sell_reference="lots")
        with patch.object(order_guard, "_MARGINS", lots_everywhere):
            audit = audit_lot_books(
                [_Inst((17.0, 0.5)), _Inst(None), _Inst((0.0, 0.0), hashed, "hyperliquid", "HYPEUSDC"),
                 _Inst((1.0, 0.0), venue="kraken")],  # kraken: not judged lot by lot in this config
                first_sale - 1.0,
            )
            later = audit_lot_books([_Inst((16.5291, 0.0))], first_sale + 1.0)
        self.assertEqual(
            [(b["seller"], round(b["qty"], 4), b["price"], b["lot_price"], b["lot_owner"]) for b in audit["breaches"]],
            [("ai_executor", 1.0753, 149.1, 147.9, "tradeall"), ("ai_executor", 3.6195, 149.1, 153.9, "manual")],
        )
        self.assertEqual([b["symbol"] for b in audit["books"]], ["TAOUSDC", "TAOUSDC", "HYPEUSDC"])
        line = format_lot_audit(audit)
        self.assertTrue(line.startswith(
            "2 sale(s) closed another owner's lot under the margin: ai_executor sold 1.0753 TAOUSDC at 149.1 from "
            "the tradeall lot at 147.9 ("
        ))
        self.assertIn("; ai_executor sold 3.6195 TAOUSDC at 149.1 from the manual lot at 153.9 (", line)
        self.assertTrue(line.endswith("; held without a lot: TAOUSDC 0.9709; unreadable: TAOUSDC@binance"))
        self.assertEqual(format_lot_audit(later), "OK, no sale closed another owner's lot under the margin (books read: 1)")

    def test_the_buy_reference_reads_the_lot_book(self):
        """Which sales are still to be bought back is the lot book's account, as it is for a SELL: a buy closes
        the sales it bought back under, dearest first, so the sale it did not buy back under stays the
        reference. Until 14 Dec 2026 a buy closed the most recent sale whatever its price, and the dear one
        left open let the next buy through (BTC on 3 Dec 2026: three AI buys at 51,810-53,100, -11% to -13%
        three days later)."""
        sells = [{"price": 120.0, "qty": 1.0, "timestamp": 1000.0}, {"price": 95.0, "qty": 1.0, "timestamp": 2000.0}]
        buys = [{"price": 105.0, "qty": 1.0, "timestamp": 3000.0}]
        ref = lambda mode, qty=None: order_guard.active_cycle_window_ref(
            sells, buys, "BUY", margin_pct=1.15, reference_mode=mode, order_qty=qty
        )
        self.assertEqual([ref("strict"), ref("dynamic"), ref("dynamic", 0.5)], [95.0, 95.0, 95.0])
        # Every sale bought back: all of them count again, so a BUY inside the window always answers to a sale,
        # and a sized one to the dearest it can pair with.
        buys.append({"price": 90.0, "qty": 1.0, "timestamp": 4000.0})
        self.assertEqual([ref("strict"), ref("dynamic", 0.5), ref("dynamic", 1.5)], [95.0, 120.0, 95.0])
        # A fill that names only its price is no lot but still binds.
        self.assertEqual(
            order_guard.active_cycle_window_ref([{"price": 216.28}], None, "BUY", margin_pct=1.15), 216.28
        )

    def test_active_cycle_window_ref_consumes_the_harvested_dip_lot(self):
        """When a recent lower DCA tranche is harvested by a SELL while older higher BUY tranches remain open,
        the lot book closes the dip lot the sale paid for, then the cheapest of the rest, so subsequent SELLs
        do not reference the already-sold dip price."""
        opp_orders = [
            {"price": 240.5, "qty": 1.2515, "timestamp": 1000.0},
            {"price": 237.1, "qty": 2.1056, "timestamp": 2000.0},
            {"price": 213.2, "qty": 1.7715, "timestamp": 3000.0},
        ]
        same_orders = [
            # Harvested the 213.2 dip lot (1.7715) plus 0.6788 of the 237.1 lot
            {"price": 224.7, "qty": 2.4503, "timestamp": 4000.0},
        ]
        ref_hybrid = order_guard.active_cycle_window_ref(
            opp_orders, same_orders, "SELL", margin_pct=1.15, reference_mode="hybrid"
        )
        ref_last = order_guard.active_cycle_window_ref(
            opp_orders, same_orders, "SELL", margin_pct=1.15, reference_mode="last"
        )
        self.assertEqual(ref_hybrid, 237.1)
        self.assertEqual(ref_last, 237.1)
        provider = _Provider("binance", last_fill=213.2)
        with patch.object(order_guard, "_MARGINS", _margins()):
            # Selling at 226.2 (above harvested 213.2, but below remaining 237.1 lot) must be blocked
            self.assertFalse(
                order_guard.profit_guard(
                    provider, "TAOUSDC", "SELL", 226.2, 1.15, window_ref=ref_hybrid, reference_mode="hybrid"
                )
            )
            self.assertTrue(
                order_guard.profit_guard(
                    provider, "TAOUSDC", "SELL", 240.0, 1.15, window_ref=ref_hybrid, reference_mode="hybrid"
                )
            )

    def test_sell_falls_back_to_last_opposite_fill_when_window_empty(self):
        """Even on venues with window_h > 0, both BUY and SELL orders in static modes
        with no opposite fill inside the window fall back symmetrically to last_opposite_fill."""
        provider = _Provider("kraken", last_fill=200.0)
        with patch.object(order_guard, "_MARGINS", _margins(kraken_window_h=336.0)):
            # Selling at 190.0 below last_fill 200.0 must be blocked even when window_ref is None
            self.assertFalse(
                order_guard.profit_guard(provider, "HYPEUSD", "SELL", 190.0, 1.15, window_ref=None)
            )
            self.assertTrue(
                order_guard.profit_guard(provider, "HYPEUSD", "SELL", 210.0, 1.15, window_ref=None)
            )
            # Symmetrically, buying at 210.0 above last_fill 200.0 in 'strict' mode is blocked when window_ref is None
            self.assertFalse(
                order_guard.profit_guard(provider, "HYPEUSD", "BUY", 210.0, 1.15, window_ref=None)
            )
            self.assertTrue(
                order_guard.profit_guard(provider, "HYPEUSD", "BUY", 190.0, 1.15, window_ref=None)
            )

    def test_dynamic_window_recomputes_ref_from_recent_fills_ignoring_older_14d_anchor(self):
        """When caller passes a 14d static window_ref (e.g. 216.28) that is older than dyn_window_s,
        and a newer SELL at 300.0 exists inside dyn_window_s, dynamic mode must use min(recent_prices)=300.0."""
        # Inside the 8h/48h dynamic window, only the 300.0 sell exists
        provider = _OrdersProvider([{"price": 300.0, "qty": 1.0, "timestamp": 5000.0}])
        with patch.object(order_guard, "_MARGINS", _margins(binance_buy_reference="dynamic")):
            with patch.object(order_guard, "_symbol_trend", return_value="flat"):
                # Caller passes 14-day min sell window_ref=216.28, but inside dynamic window min sell is 300.0.
                # Buying at 280.0 (+6.67% below 300.0 >= 1.15%) must be PERMITTED!
                self.assertTrue(
                    order_guard.profit_guard(provider, "TAOUSDC", "BUY", 280.0, 1.15, window_ref=216.28)
                )
                # Buying at 299.0 (+0.33% below 300.0 < 1.15%) must still be BLOCKED!
                self.assertFalse(
                    order_guard.profit_guard(provider, "TAOUSDC", "BUY", 299.0, 1.15, window_ref=216.28)
                )

    def test_sell_reference_difficulty_tiers_hierarchy(self):
        """Verify all 4 SELL difficulty levels (strict, average, last, hybrid) and off."""
        _MultiBuyProvider = lambda orders: _OrdersProvider(orders, side_filter="BUY")

        # Scenario 1: DCA down (bought 2 TAO @ 300.0 ten days ago, then 2 TAO @ 270.0 recently)
        # - strict (max)   = 300.0 -> requires >= 303.49
        # - average (VWAP) = 285.0 -> requires >= 288.32
        # - last           = 270.0 -> requires >= 273.15
        # - hybrid         = min(285.0, 270.0) = 270.0 -> requires >= 273.15
        dca_down_orders = [
            {"price": 300.0, "qty": 2.0, "timestamp": 1000.0},
            {"price": 270.0, "qty": 2.0, "timestamp": 2000.0},
        ]
        p_down = _MultiBuyProvider(dca_down_orders)

        self.assertAlmostEqual(
            order_guard.window_reference(p_down, "TAOUSDC", "SELL", 14 * 86400, reference_mode="strict"),
            300.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_down, "TAOUSDC", "SELL", 14 * 86400, reference_mode="average"),
            285.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_down, "TAOUSDC", "SELL", 14 * 86400, reference_mode="last"),
            270.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_down, "TAOUSDC", "SELL", 14 * 86400, reference_mode="hybrid"),
            270.0,
        )
        self.assertIsNone(
            order_guard.window_reference(p_down, "TAOUSDC", "SELL", 14 * 86400, reference_mode="off")
        )

        # Selling at 281.1 (yesterday's TAO peak):
        # - Blocked under 'strict' (300.0) and 'average' (285.0)
        # - Permitted under 'last' (270.0) and 'hybrid' (270.0)
        # - Selling at 268.0 (in loss vs both average and last) is still BLOCKED even under 'hybrid'!
        with patch.object(order_guard, "_MARGINS", _margins()):
            self.assertFalse(
                order_guard.profit_guard(p_down, "TAOUSDC", "SELL", 281.1, 1.15, reference_mode="strict")
            )
            self.assertFalse(
                order_guard.profit_guard(p_down, "TAOUSDC", "SELL", 281.1, 1.15, reference_mode="average")
            )
            self.assertTrue(
                order_guard.profit_guard(p_down, "TAOUSDC", "SELL", 281.1, 1.15, reference_mode="last")
            )
            self.assertTrue(
                order_guard.profit_guard(p_down, "TAOUSDC", "SELL", 281.1, 1.15, reference_mode="hybrid")
            )
            self.assertFalse(
                order_guard.profit_guard(p_down, "TAOUSDC", "SELL", 268.0, 1.15, reference_mode="hybrid")
            )

        # Scenario 2: Bought main position low (3 TAO @ 260.0) and added a small top-up (1 TAO @ 280.0)
        # - average (VWAP) = (3*260 + 1*280)/4 = 265.0
        # - last           = 280.0
        # - hybrid         = min(265.0, 280.0) = 265.0
        dca_up_orders = [
            {"price": 260.0, "qty": 3.0, "timestamp": 1000.0},
            {"price": 280.0, "qty": 1.0, "timestamp": 2000.0},
        ]
        p_up = _MultiBuyProvider(dca_up_orders)
        self.assertAlmostEqual(
            order_guard.window_reference(p_up, "TAOUSDC", "SELL", 14 * 86400, reference_mode="average"),
            265.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_up, "TAOUSDC", "SELL", 14 * 86400, reference_mode="last"),
            280.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_up, "TAOUSDC", "SELL", 14 * 86400, reference_mode="hybrid"),
            265.0,
        )

    def test_buy_reference_difficulty_tiers_symmetry(self):
        """Verify BUY difficulty levels (strict, average, last, hybrid, off) are 100% symmetric with SELL."""
        _MultiSellProvider = lambda orders: _OrdersProvider(orders, side_filter="SELL")

        # Scenario 1: Scaled out on the way up (sold 2 TAO @ 270.0 earlier, then 2 TAO @ 300.0 recently)
        # - strict (min)   = 270.0 -> requires BUY <= ~266.89
        # - average (VWAP) = 285.0 -> requires BUY <= ~281.72
        # - last           = 300.0 -> requires BUY <= ~296.55
        # - hybrid         = max(285.0, 300.0) = 300.0 -> requires BUY <= ~296.55
        scale_up_sells = [
            {"price": 270.0, "qty": 2.0, "timestamp": 1000.0},
            {"price": 300.0, "qty": 2.0, "timestamp": 2000.0},
        ]
        p_up = _MultiSellProvider(scale_up_sells)

        self.assertAlmostEqual(
            order_guard.window_reference(p_up, "TAOUSDC", "BUY", 14 * 86400, reference_mode="strict"),
            270.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_up, "TAOUSDC", "BUY", 14 * 86400, reference_mode="average"),
            285.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_up, "TAOUSDC", "BUY", 14 * 86400, reference_mode="last"),
            300.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_up, "TAOUSDC", "BUY", 14 * 86400, reference_mode="hybrid"),
            300.0,
        )
        self.assertIsNone(
            order_guard.window_reference(p_up, "TAOUSDC", "BUY", 14 * 86400, reference_mode="off")
        )

        # Rebuying at 290.0 (-3.33% below last SELL 300.0, > 1.15% profit margin):
        # - Blocked under 'strict' (270.0) and 'average' (285.0)
        # - Permitted under 'last' (300.0) and 'hybrid' (300.0)
        # - Rebuying at 302.0 (in loss vs both average and last) is still BLOCKED even under 'hybrid'!
        with patch.object(order_guard, "_MARGINS", _margins()):
            self.assertFalse(
                order_guard.profit_guard(p_up, "TAOUSDC", "BUY", 290.0, 1.15, reference_mode="strict")
            )
            self.assertFalse(
                order_guard.profit_guard(p_up, "TAOUSDC", "BUY", 290.0, 1.15, reference_mode="average")
            )
            self.assertTrue(
                order_guard.profit_guard(p_up, "TAOUSDC", "BUY", 290.0, 1.15, reference_mode="last")
            )
            self.assertTrue(
                order_guard.profit_guard(p_up, "TAOUSDC", "BUY", 290.0, 1.15, reference_mode="hybrid")
            )
            self.assertFalse(
                order_guard.profit_guard(p_up, "TAOUSDC", "BUY", 302.0, 1.15, reference_mode="hybrid")
            )

        # Scenario 2: Sold main position high (3 TAO @ 310.0) and a small tranche lower (1 TAO @ 290.0)
        # - average (VWAP) = (3*310 + 1*290)/4 = 305.0
        # - last           = 290.0
        # - hybrid         = max(305.0, 290.0) = 305.0
        scale_down_sells = [
            {"price": 310.0, "qty": 3.0, "timestamp": 1000.0},
            {"price": 290.0, "qty": 1.0, "timestamp": 2000.0},
        ]
        p_down = _MultiSellProvider(scale_down_sells)
        self.assertAlmostEqual(
            order_guard.window_reference(p_down, "TAOUSDC", "BUY", 14 * 86400, reference_mode="average"),
            305.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_down, "TAOUSDC", "BUY", 14 * 86400, reference_mode="last"),
            290.0,
        )
        self.assertAlmostEqual(
            order_guard.window_reference(p_down, "TAOUSDC", "BUY", 14 * 86400, reference_mode="hybrid"),
            305.0,
        )

    def test_per_module_and_per_provider_reference_mode_resolution(self):
        """Verify per-module (assetguardian, monitortrades, tradeall, rtrade) and per-provider strict hierarchy."""
        custom_margins = _margins(
            default_buy_reference="strict",
            default_sell_reference="strict",
            binance_buy_reference="dynamic",
            binance_sell_reference="average",
            kraken_buy_reference="strict",
            kraken_sell_reference="strict",
            assetguardian_buy_reference="venue",
            assetguardian_sell_reference="hybrid",
            monitortrades_sell_reference="last",
            tradeall_buy_reference="average",
            rtrade_sell_reference="off",
        )
        with patch.object(order_guard, "_MARGINS", custom_margins):
            # Provider-level resolution
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "BUY"), "dynamic")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "SELL"), "average")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("kraken", "BUY"), "strict")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("kraken", "SELL"), "strict")

            # Module-level override vs 'venue' inheritance
            self.assertEqual(
                order_guard.get_profit_guard_mode_cfg("binance", "BUY", module="assetguardian"),
                "dynamic",  # inherits binance_buy_reference via 'venue'
            )
            self.assertEqual(
                order_guard.get_profit_guard_mode_cfg("kraken", "BUY", module="assetguardian"),
                "strict",   # inherits kraken_buy_reference via 'venue'
            )
            self.assertEqual(
                order_guard.get_profit_guard_mode_cfg("binance", "SELL", module="assetguardian"),
                "hybrid",   # overrides binance_sell_reference ('average') with 'hybrid'
            )
            self.assertEqual(
                order_guard.get_profit_guard_mode_cfg("binance", "SELL", module="monitortrades"),
                "last",
            )
            self.assertEqual(
                order_guard.get_profit_guard_mode_cfg("binance", "BUY", module="tradeall"),
                "average",
            )
            self.assertEqual(
                order_guard.get_profit_guard_mode_cfg("binance", "SELL", module="rtrade"),
                "off",
            )

            # Missing module key raises KeyError (fail fast)
            with self.assertRaises(KeyError):
                order_guard.get_profit_guard_mode_cfg("binance", "BUY", module="rtrade")

            # Explicit reference_mode argument must be a valid mode
            self.assertEqual(
                order_guard.get_profit_guard_mode_cfg(
                    "binance", "SELL", module="assetguardian", reference_mode="strict"
                ),
                "strict",
            )
            with self.assertRaises(ValueError):
                order_guard.get_profit_guard_mode_cfg(
                    "binance", "SELL", module="assetguardian", reference_mode="invalid_mode"
                )

    def test_validate_guard_mode_cfg_and_margins_validation_fail_fast(self):
        """Verify invalid Pillar 1-4 guard modes or discrete policies fail fast instead of silently passing."""
        for valid_mode in ("off", "shadow", "enforce"):
            self.assertEqual(order_guard.validate_guard_mode_cfg(valid_mode, "llm_guard_mode"), valid_mode)

        for bad_mode in ("on", "strict", "true", "1", "enforec", 1, 0):
            with self.assertRaises(ValueError):
                order_guard.validate_guard_mode_cfg(bad_mode, "llm_guard_mode")

        base_full = dict(order_guard._load_margins())
        order_guard._validate_margins_cfg(base_full, "order_guard.conf")

        bad_guard_cfg = dict(base_full, llm_guard_mode="on")
        with self.assertRaises(ValueError):
            order_guard._validate_margins_cfg(bad_guard_cfg, "order_guard.conf")

        bad_policy_cfg = dict(base_full, weibull_exhaustion_policy="ignore")
        with self.assertRaises(ValueError):
            order_guard._validate_margins_cfg(bad_policy_cfg, "order_guard.conf")

        bad_ref_cfg = dict(base_full, binance_sell_reference="1")
        with self.assertRaises(ValueError):
            order_guard._validate_margins_cfg(bad_ref_cfg, "order_guard.conf")

        with self.assertRaises(ValueError):
            check_qlimit2_order_guards("BTCUSDC", "BUY", 80000.0, margins=dict(base_full, internal_guard_mode="on"))
        with self.assertRaises(ValueError):
            check_external_order_guards("BTCUSDC", "BUY", 80000.0, margins=dict(base_full, whale_guard_mode="strict"))
        with self.assertRaises(ValueError):
            check_llm_order_guards("binance", "BTCUSDC", "BUY", 80000.0, qty=1.0, margins=dict(base_full, llm_guard_mode="true"))
        with self.assertRaises(ValueError):
            check_geopolitical_order_guards("BTCUSDC", "BUY", margins=dict(base_full, geopolitical_guard_mode="1"))

    # TAOUSDC, 9-10 Dec 2026 (age in hours, side, price, quantity, client order id): the operator bought 19.5 TAO
    # at about 154, tradeall added small lots at 147-148, and sales at 149 kept passing against the last cheap buy.
    _TAO_FILLS = (
        (30.0, "BUY", 154.1, 6.4977, "and_a22ac291a00041fbaad767fc25ff927d"),
        (29.9, "BUY", 154.1, 6.5146, "and_eb55cdb8b3384ac5be44820d70a632dd"),
        (29.8, "BUY", 153.9, 6.5019, "and_4de30f8374d04e58b4b51a336ca5e7b6"),
        (25.0, "BUY", 147.9, 1.0753, "TA_OR_0001"),
        (24.9, "SELL", 149.1, 4.6948, "AI_intent_1796843444_sell_taousdc"),
        (24.0, "BUY", 147.0, 5.1106, "TA_OR_0002"),
        (23.9, "BUY", 147.1, 2.5555, "TA_OR_0003"),
        (23.8, "BUY", 147.3, 1.2725, "TA_OR_0004"),
        (23.5, "SELL", 149.2, 7.5737, "AI_intent_1796848617_sell_taousdc"),
        (23.4, "SELL", 149.2, 0.7305, "TA_OR_0005"),
    )

    def _tao_provider(self):
        import time
        now_ms = time.time() * 1000.0
        rows = [
            {"side": side, "price": px, "quantity": qty, "timestamp": now_ms - age_h * 3600e3, "clientOrderId": cid}
            for age_h, side, px, qty, cid in self._TAO_FILLS
        ]
        return _OrdersProvider(orders_by_side={sd: [r for r in rows if r["side"] == sd] for sd in ("BUY", "SELL")})

    def test_a_lots_sell_answers_to_the_buys_it_would_close_and_is_cut_to_those_in_profit(self):
        provider = self._tao_provider()
        buys, sells = provider.get_orders("TAOUSDC", "BUY", 0), provider.get_orders("TAOUSDC", "SELL", 0)
        lots = order_guard.open_lots(buys, sells, "SELL", 1.15)
        # Each sale closed the lots it had paid for, so the operator's dear lots are still open, cheapest first.
        self.assertEqual(
            [(round(qty, 4), px, owner) for qty, px, owner, _ in lots],
            [(0.6344, 147.3, "tradeall"), (2.8824, 153.9, "manual"), (6.4977, 154.1, "manual"), (6.5146, 154.1, "manual")],
        )
        self.assertEqual(lots[0][3]["clientOrderId"], "TA_OR_0004")
        ref = lambda px, qty: order_guard.lot_reference(lots, "SELL", px, 1.15, qty)
        # No quantity, or one the cheap remnant covers: the cheap lot. More than it: capped at that remnant.
        self.assertEqual([ref(149.1, None), ref(149.1, 0.5)], [(147.3, None), (147.3, None)])
        ref_px, cap = ref(149.1, 11.2001)
        self.assertEqual(ref_px, 147.3)
        self.assertAlmostEqual(cap, 0.6344, places=4)
        # Over every lot plus the margin nothing is capped, more than is open included; under the cheapest, refused.
        self.assertEqual([ref(156.0, 3.0), ref(156.0, 30.0), ref(148.0, 0.5)], [(153.9, None), (154.1, None), (147.3, None)])
        self.assertEqual(order_guard.lot_reference([], "SELL", 149.1, 1.15, 1.0), (None, None))
        # The book is clipped to what the wallet holds: lots that left the account some other way (a transfer, a
        # fee paid in the asset) are dropped oldest first, so the newest lots are the ones still judged.
        clipped = lambda held: [
            (round(qty, 4), px) for qty, px, _, _ in order_guard.open_lots(buys, sells, "SELL", 1.15, (held, 0.0))
        ]
        self.assertEqual(clipped(3.0), [(0.6344, 147.3), (2.3656, 153.9)])
        self.assertEqual(clipped(0.2), [(0.2, 147.3)])
        self.assertEqual(len(clipped(99.0)), 4)
        self.assertEqual(clipped(0.0), [])
        # An isolated owner keeps its own book: what rtrade bought and has not sold is in the wallet and not in
        # these lots, so the wallet is counted without it. Left in, it lets as much of the gone lots back.
        rt_buy = {**buys[-1], "price": 150.6, "quantity": 1.6404, "clientOrderId": "RT_rtrade-TAOUSDC_0_MXGJQ22M0V"}
        rt_buy["timestamp"] += 23.0 * 3600e3  # Within the time an rtrade lot is rtrade's alone.
        rt_buy.pop("owner", None)
        rt_sell = {**rt_buy, "side": "SELL", "price": 151.4, "timestamp": rt_buy["timestamp"] + 1000.0}
        others = lambda held, rt_sells=(): [
            (round(qty, 4), px)
            for qty, px, _, _ in order_guard.open_lots(
                [*buys, rt_buy], [*sells, *rt_sells], "SELL", 1.15, held, order_guard.ISOLATED_LOT_HOLD_SEC,
                now_ts=rt_buy["timestamp"] / 1000.0 + 60.0,
            )
        ]
        self.assertEqual(others((3.0, 1.6404)), clipped(3.0))  # rtrade holds its lot, locked in its exit order
        self.assertEqual(others((2.0, 2.6404)), clipped(3.0))  # beside 1.0 the others have resting
        self.assertEqual(others((3.0, 0.0), [rt_sell]), clipped(3.0))  # rtrade sold it: nothing to take off
        self.assertEqual(others((3.0, 0.0), [rt_sell, rt_sell]), clipped(3.0))  # never a negative inventory
        # Its exit filled and the wallet shows it before the history does: the free part stays in the book.
        self.assertEqual(others((3.0, 0.0)), clipped(3.0))
        self.assertEqual(round(sum(qty for qty, _ in clipped(3.0 + 1.6404)), 4), 4.6404)
        self.assertEqual(order_guard.held_base_qty(provider, "TAOUSDC"), (10000.0, 0.0))  # the venue reports no lock
        self.assertIsNone(order_guard.held_base_qty(provider, "NOSUCHUSDC"))
        with patch.object(provider, "free_and_locked_balance", return_value=(0.19, 0.31)):
            self.assertEqual(order_guard.held_base_qty(provider, "TAOUSDC"), (0.19, 0.31))
            with patch.object(order_guard, "_MARGINS", _margins(tradeall_sell_reference="lots")):
                small = order_guard.evaluate_math_profit_reference(
                    provider, "TAOUSDC", "SELL", 149.1, 1.15, module="tradeall", qty=0.5
                )
                self.assertTrue(small.allowed)  # 0.5 TAO in the wallet: the newest lot, bought at 147.3
                self.assertIsNone(small.qty_cap)
        # The gate takes rtrade's open buy off the wallet: 0.5 TAO of the others plus 1.6404 locked in its exit
        # is the same book, so no older lot comes back to cap or refuse the sale.
        rt_provider = _OrdersProvider(orders_by_side={"BUY": [*buys, rt_buy], "SELL": sells})
        with patch.object(rt_provider, "free_and_locked_balance", return_value=(0.5, 1.6404)), patch.object(
            order_guard, "_MARGINS", _margins(tradeall_sell_reference="lots")
        ):
            beside_rtrade = order_guard.evaluate_math_profit_reference(
                rt_provider, "TAOUSDC", "SELL", 149.1, 1.15, module="tradeall", qty=1.0
            )
            self.assertTrue(beside_rtrade.allowed)
            self.assertIsNone(beside_rtrade.qty_cap)
        with patch.object(provider, "free_and_locked_balance", return_value=None):
            self.assertIsNone(order_guard.held_base_qty(provider, "TAOUSDC"))  # unreadable: the book stays whole

        with patch.object(order_guard, "_MARGINS", _margins(tradeall_sell_reference="lots")):
            judge = lambda px, qty: order_guard.evaluate_math_profit_reference(
                provider, "TAOUSDC", "SELL", px, 1.15, module="tradeall", qty=qty
            )
            capped = judge(149.1, 11.2001)  # tradeall, 10 Dec 04:38: 11.2 TAO sold at 149.1 out of the 154 lots
            self.assertTrue(capped.allowed)
            self.assertAlmostEqual(capped.qty_cap, 0.6344, places=4)
            self.assertIsNone(judge(149.1, None).qty_cap)
            self.assertIsNone(judge(156.0, 30.0).qty_cap)
            refused = judge(148.0, 0.5)
            self.assertEqual((refused.allowed, refused.reason), (False, "profit_guard"))
            self.assertAlmostEqual(order_guard.profit_gate_pass_price("SELL", 148.0, refused), 147.3 * 1.0115, places=6)
            self.assertIsNone(order_guard.window_reference(provider, "TAOUSDC", "SELL", 3600.0, module="tradeall"))
            # The composite verdict hands the cap on, and the placement cuts the order to it through the late scale.
            self.assertAlmostEqual(
                order_guard.evaluate_profit_guard(
                    provider, "TAOUSDC", "SELL", 149.1, 1.15, qty=11.2001, module="tradeall", evaluate_intelligence=False
                ).qty_cap,
                0.6344,
                places=4,
            )
            inst = Instrument(
                name="TAOUSDC", provider="binance", symbol="TAOUSDC", base="TAO", quote="USDC", enabled=True,
                api=SimpleNamespace(provider_by_name=lambda _n: provider),
            )
            outcome: dict = {}
            ctx = SimpleNamespace(
                side_u="SELL", profit_margin=1.15, qty=11.2001, applied_scale=1.0, is_monitor_replace=False,
                outcome_context=outcome,
            )
            kwargs = {"qty": 11.2001, "module": "tradeall", "evaluate_intelligence": False}
            ok, reason, scale = inst._evaluate_stage_profit_guard(ctx, 149.1, kwargs)
            self.assertEqual((ok, reason), (True, None))
            self.assertAlmostEqual(11.2001 * scale, 0.6344, places=4)
            # The lot cap is not a guard cut: only a partial verdict of the guards is reported to the producer.
            self.assertNotIn("guard_scale", outcome)
            with patch.object(
                order_guard, "evaluate_profit_guard", return_value=order_guard.ProfitGuardVerdict(True, suggested_scale=0.5)
            ):
                self.assertEqual(inst._evaluate_stage_profit_guard(ctx, 149.1, kwargs), (True, None, 0.5))
            self.assertEqual(outcome.pop("guard_scale"), 0.5)
            with patch.object(
                order_guard, "evaluate_profit_guard",
                return_value=order_guard.ProfitGuardVerdict(False, reason="defer_wait", suggested_scale=0.0),
            ):
                self.assertEqual(inst._evaluate_stage_profit_guard(ctx, 149.1, kwargs), (False, "defer_wait", 0.0))
            self.assertNotIn("guard_scale", outcome)
            # An order a guard already halved is cut to the same quantity, not to half of it.
            ctx.applied_scale = 0.5
            self.assertAlmostEqual(11.2001 * inst._evaluate_stage_profit_guard(ctx, 149.1, kwargs)[2] / 0.5, 0.6344, places=4)
            # A monitor replacement keeps its quantity, so it is refused rather than left over the cap.
            ctx.is_monitor_replace = True
            self.assertEqual(inst._evaluate_stage_profit_guard(ctx, 149.1, kwargs), (False, "profit_guard", None))
            # A read error fails closed.
            with patch.object(provider, "get_orders", side_effect=RuntimeError("down")):
                self.assertEqual(judge(149.1, 1.0).reason, "history_unavailable")

    def test_dust_the_wallet_clip_leaves_of_a_lot_is_no_lot_beside_another(self):
        """TAOUSDC, 19 Dec 2026: 0.0021 TAO left of an 18.14 TAO lot was the only lot in profit, so each sale of
        assetguardian passed the gate, was cut to that dust and refused by the venue minimum, 249 times in a row."""
        row = lambda ts, px, qty: {"price": px, "quantity": qty, "timestamp": ts * 1000.0, "clientOrderId": "TA_OR_0001"}
        buys = [row(1.7e9, 158.697, 18.14), row(1.7e9 + 60, 177.1, 5.0)]
        clipped = lambda held: [
            (round(qty, 6), px) for qty, px, _, _ in order_guard.open_lots(buys, [], "SELL", 1.15, (held, 0.0))
        ]
        self.assertEqual(clipped(5.002159), [(5.0, 177.1)])
        self.assertEqual(clipped(5.4), [(0.4, 158.697), (5.0, 177.1)])  # over the dust share it is a lot still
        self.assertEqual(clipped(0.05), [(0.05, 177.1)])  # all that is held: a sale still answers to its cost
        provider = _OrdersProvider(orders_by_side={"BUY": buys, "SELL": []})
        with patch.object(provider, "free_and_locked_balance", return_value=(5.002159, 0.0)), patch.object(
            order_guard, "_MARGINS", _margins(assetguardian_sell_reference="lots")
        ):
            verdict = order_guard.evaluate_math_profit_reference(
                provider, "TAOUSDC", "SELL", 178.0, 1.15, module="assetguardian", qty=2.0
            )
        # Refused with the price of the next lot, the line assetguardian waits for instead of trying again.
        self.assertEqual((verdict.allowed, verdict.reason), (False, "profit_guard"))
        self.assertAlmostEqual(order_guard.profit_gate_pass_price("SELL", 178.0, verdict), 177.1 * 1.0115, places=6)

    def test_a_loss_sale_closes_its_owners_lots_before_anyone_elses(self):
        row = lambda ts, px, qty, cid: {"price": px, "quantity": qty, "timestamp": ts * 1000.0, "clientOrderId": cid}
        buys = [row(1.7e9, 147.0, 5.0, "TA_OR_0001"), row(1.7e9 + 60, 150.0, 5.0, "AI_intent_1_buy_taousdc")]
        open_after = lambda sell_cid: [
            (qty, px, owner)
            for qty, px, owner, _ in order_guard.open_lots(buys, [row(1.7e9 + 120, 146.0, 5.0, sell_cid)], "SELL", 1.15)
        ]
        # The AI's stop-loss at 146 closes the lot the AI bought, not the cheaper bot lot it has no right to sell.
        self.assertEqual(open_after("AI_intent_2_sell_taousdc"), [(5.0, 147.0, "tradeall")])
        # Another seller's loss sale (the operator's own, or one made before this rule) closes the cheapest lot.
        self.assertEqual(open_after("and_0877f241ce014e25b389f7f878eb5e7b"), [(5.0, 150.0, "ai_executor")])
        # In profit, a sale closes the lots it paid for whoever sells: at 149 the AI closes the bot's 147 lot.
        in_profit = order_guard.open_lots(buys, [row(1.7e9 + 120, 149.0, 5.0, "AI_intent_2_sell_taousdc")], "SELL", 1.15)
        self.assertEqual([(qty, px, owner) for qty, px, owner, _ in in_profit], [(5.0, 150.0, "ai_executor")])
        # The BUY side mirrors it: a buy-back closes the dearest sales it is in profit against.
        sells = [row(1.7e9, 100.0, 5.0, "TA_OR_0001"), row(1.7e9 + 60, 110.0, 5.0, "TA_OR_0002")]
        bought_back = order_guard.open_lots(sells, [row(1.7e9 + 120, 105.0, 2.0, "TA_OR_0003")], "BUY", 1.15)
        self.assertEqual([(qty, px) for qty, px, _, _ in bought_back], [(3.0, 110.0), (5.0, 100.0)])
        self.assertEqual(order_guard.lot_reference(bought_back, "BUY", 98.0, 1.15, 4.0), (100.0, None))

    def test_repository_config_sets_tradeall_dynamic_buy_and_lots_sell_reference(self):
        """Verify live order_guard.conf: tradeall buys below the lowest recent sell (dynamic), sells lot by lot."""
        with patch.object(order_guard, "_MARGINS", None):
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "BUY", module="tradeall"), "dynamic")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "SELL", module="tradeall"), "lots")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "BUY", module="monitortrades"), "dynamic")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "SELL", module="monitortrades"), "lots")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "SELL", module="assetguardian"), "lots")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("hyperliquid", "SELL"), "lots")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("binance", "SELL", module="rtrade"), "last")
            # Kraken: the operator's tokenized shares, remembered for 180 days instead of 14
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("kraken", "SELL"), "lots")
            self.assertEqual(order_guard.get_profit_guard_mode_cfg("kraken", "BUY"), "strict")
            self.assertEqual(order_guard.get_window_cfg("kraken", "SPCXxUSD", "SELL"), 4320 * 3600.0)
            # Binance/HL SELL lot memory extended 14d -> 180d (14 Dec 2026, lot-rule audit #3, owner decision)
            self.assertEqual(order_guard.get_window_cfg("binance", "TAOUSDC", "SELL"), 4320 * 3600.0)
            self.assertEqual(order_guard.get_window_cfg("hyperliquid", "HYPEUSDC", "SELL"), 4320 * 3600.0)

    def test_resolve_caller_module_preserves_lineage_across_outbox_and_repricer(self):
        """Ensure outbox retries (TA_OR) and monitororder repricing (MO_TA_) retain module identity."""
        with patch.object(oic, "get_process_name", return_value="ORW"):
            self.assertIsNone(order_guard.resolve_caller_module(None))
            self.assertEqual(order_guard.resolve_caller_module(None, prefix="TA_OR"), "tradeall")
            self.assertEqual(order_guard.resolve_caller_module(None, client_order_id="TA_OR_abc123"), "tradeall")
            self.assertEqual(order_guard.resolve_caller_module(None, client_order_id="MO_TA_abc123"), "tradeall")
            self.assertEqual(order_guard.resolve_caller_module(None, prefix="AG_OR"), "assetguardian")
            self.assertEqual(order_guard.resolve_caller_module(None, prefix="MT_OR"), "monitortrades")
            self.assertEqual(order_guard.resolve_caller_module(None, prefix="RT_OR"), "rtrade")


def test_sell_margin_of_a_hold_bias_symbol_follows_its_daily_range():
    """Every seller of a hold-bias symbol waits for a share of its daily range; a BUY and other symbols do not."""
    from unittest.mock import patch

    import order_guard as og

    venue_margin = og.get_margin_cfg("hyperliquid")
    rng = {"adr_7d_pct": 6.2, "high_2d": 63.4}
    with patch.object(og, "load_long_horizon_record", return_value=rng):
        assert og.sell_margin_cfg("hyperliquid", "HYPEUSDC", 61.0) == pytest.approx(3.1)  # 0.5 x 6.2%
        assert og.sell_margin_cfg("binance", "BTCUSDC", 46000.0) == og.get_margin_cfg("binance")
        # More than one daily range under the two-day high: the explosive fall lifts the raise.
        assert og.sell_margin_cfg("hyperliquid", "HYPEUSDC", 59.4) == venue_margin
    with patch.object(og, "load_long_horizon_record", return_value={"adr_7d_pct": 1.0, "high_2d": 63.4}):
        assert og.sell_margin_cfg("hyperliquid", "HYPEUSDC", 63.0) == venue_margin  # never under the venue margin
    with patch.object(og, "load_long_horizon_record", return_value=None):
        assert og.sell_margin_cfg("hyperliquid", "HYPEUSDC", 61.0) == venue_margin  # unknown range


def test_lots_book_history_is_invariant_to_the_candidates_dynamic_margin():
    """The hold-bias sellers' floor judges the candidate SELL only, never the historical lot book.

    BUY tradeall 1@100, BUY manual 1@110, SELL manual 1@102: the historical sale paid for the 100 lot
    (2% over the venue margin), so the manual 110 lot stays open. Reconstructing the book with the
    candidate's 5% floor instead let the 102 sale close the owner's own 110 lot and authorized a SELL
    at 106 against a 100 lot the common book no longer holds (22 Dec 2026 audit, P1).
    """
    from unittest.mock import patch

    t0 = 1.7e9
    row = lambda ts, px, cid, side: {
        "side": side, "price": px, "quantity": 1.0, "timestamp": ts * 1000.0, "clientOrderId": cid,
    }
    buys = [
        row(t0, 100.0, "TA_OR_0001", "BUY"),
        row(t0 + 60, 110.0, "and_0877f241ce014e25b389f7f878eb5e7b", "BUY"),
    ]
    sells = [row(t0 + 120, 102.0, "and_0877f241ce014e25b389f7f878eb5e7c", "SELL")]
    provider = _OrdersProvider(name="hyperliquid", orders_by_side={"BUY": buys, "SELL": sells})
    margins = _margins(
        hyperliquid_sell_reference="lots",
        autonomous_trading_hold_bias_symbols="HYPEUSDC",
        hold_bias_seller_profit_adr_mult=0.5,
        autonomous_trading_hold_bias_fall_adr_mult=1.0,
    )
    with patch.object(order_guard, "_MARGINS", margins), patch.object(
        order_guard, "load_long_horizon_record", return_value={"adr_7d_pct": 10.0, "high_2d": 110.0}
    ):
        book = order_guard.open_lots(buys, sells, "SELL", order_guard.get_margin_cfg("hyperliquid"))
        assert [(qty, px, owner) for qty, px, owner, _ in book] == [(1.0, 110.0, "manual")]
        judge = lambda px, margin: order_guard.evaluate_math_profit_reference(
            provider, "HYPEUSDC", "SELL", px, margin, qty=1.0
        )
        # The dynamic floor (0.5 x 10% ADR = 5%) refuses the sale under the remaining 110 lot...
        refused = judge(106.0, 5.0)
        assert (refused.allowed, refused.reason) == (False, "profit_guard")
        assert order_guard.profit_reference_price("SELL", 106.0, refused) == pytest.approx(110.0)
        # ...and the same book answers a venue-margin candidate: history does not follow the threshold.
        refused_venue = judge(106.0, 1.15)
        assert not refused_venue.allowed
        assert order_guard.profit_reference_price("SELL", 106.0, refused_venue) == pytest.approx(110.0)
        # The candidate's dynamic threshold still binds: 112 clears the venue margin but not the 5% floor.
        assert not judge(112.0, 5.0).allowed
        assert judge(116.0, 5.0).allowed  # 5.45% over the 110 lot


def test_the_gate_the_instrument_and_the_audit_read_one_book_that_knows_the_ai_orders():
    """Hyperliquid hides the client id: only the durable intents tell which orders are the AI's.

    The AI's stop at 99 closed the lot the AI had bought at 110, so tradeall's 100 lot is still open and a sale
    at 102 is in profit. The gate used to miss those ids: it took the 100 lot for sold and refused the sale
    against 110, while the lot audit read the other book. An order of the same id on another venue names
    nobody, and a saved intent is seen without a restart.
    """
    import time

    from cachepaths import get_cachedb_dir
    from orchestratorOS.lib.lot_book_audit import audit_lot_books
    from providers.intent_state_store import save_durable_intents_state
    from state_stores.auto_order_intents_state import AutoOrderIntentsStateStore

    t0 = time.time() - 3600.0
    row = lambda age, side, px, oid, cid: {
        "side": side, "price": px, "quantity": 1.0, "timestamp": (t0 + age) * 1000.0,
        "orderId": oid, "clientOrderId": cid,
    }
    inst = Instrument.__new__(Instrument)
    inst.symbol, inst.provider_name = "HYPEUSDC", "hyperliquid"
    inst._provider = _OrdersProvider(name="hyperliquid", orders_by_side={
        "BUY": [row(0, "BUY", 100.0, "501", "TA_OR_0001"), row(60, "BUY", 110.0, "731", "0x34cd5678")],
        "SELL": [row(120, "SELL", 99.0, "732", "0x12ab5678")],
    })
    intents_file = AutoOrderIntentsStateStore.resolve_path(get_cachedb_dir())
    with patch.object(order_guard, "_MARGINS", _margins(hyperliquid_sell_reference="lots")):
        for venue, open_lot, allowed, breaches in (
            ("binance", [1.0, 110.0, "alt:0x34"], False, 1),
            ("hyperliquid", [1.0, 100.0, "tradeall"], True, 0),
        ):
            assert save_durable_intents_state(intents_file, [
                {"intent_id": f"intent_{oid}", "venue": venue, "symbol": "HYPEUSDC", "execution_payload": {"orderId": oid}}
                for oid in ("731", "732")
            ])
            assert [lot[:3] for lot in inst.open_lots("SELL")] == [open_lot]
            verdict = order_guard.evaluate_math_profit_reference(inst._provider, "HYPEUSDC", "SELL", 102.0, 1.15, qty=1.0)
            assert verdict.allowed is allowed
            assert len(audit_lot_books([inst], t0)["breaches"]) == breaches


def _rtrade_fills(t0):
    """A round trip begun with the SELL, one round trip, then the lots of 26 and 30 Dec 2026 that lost their exit."""
    row = lambda age_h, side, px, qty, cid: {
        "side": side, "price": px, "quantity": qty, "timestamp": (t0 + age_h * 3600.0) * 1000.0, "clientOrderId": cid,
        "orderId": f"{side}{age_h}",
    }
    return {
        "BUY": [
            row(1.0, "BUY", 170.0, 1.4, "RT_0002"), row(20.0, "BUY", 175.0, 1.4, "RT_0003"),
            row(30.0, "BUY", 176.6, 1.4943, "RT_0005"), row(40.0, "BUY", 157.28, 7.0, "TA_OR_0001"),
            row(70.0, "BUY", 155.9, 1.5127, "RT_0006"), row(71.0, "BUY", 152.3, 1.5119, "RT_0007"),
        ],
        "SELL": [
            row(0.0, "SELL", 171.0, 1.4, "RT_0001"), row(21.0, "SELL", 175.9, 1.4, "RT_0004"),
            row(72.0, "SELL", 156.7, 1.5, "RT_0008"),
        ],
    }


def test_an_rtrade_lot_that_missed_its_exit_joins_the_lots_the_fleet_sells_in_profit(monkeypatch):
    """rtrade's fills are its own while its exit has time; a lot still unsold after that is a lot like any other. On
    31 Dec 2026 five of them, 7.2969 TAO, were in the wallet and in no lot book: nobody could sell them."""
    hold = order_guard.ISOLATED_LOT_HOLD_SEC
    assert set(hold) == oic.ISOLATED_FILL_OWNERS
    t0 = 1.79e9
    monkeypatch.setattr(order_guard, "ISOLATED_LOTS_SHARED_SINCE_TS", t0)
    fills = _rtrade_fills(t0)
    book = lambda age_h, **kw: [
        (round(qty, 4), px, owner) for qty, px, owner, _ in order_guard.open_lots(
            fills["BUY"], fills["SELL"], "SELL", 1.15, None, hold, now_ts=t0 + age_h * 3600.0, **kw)
    ]
    ta, old, mid = (7.0, 157.28, "tradeall"), (1.4943, 176.6, "rtrade"), (1.5127, 155.9, "rtrade")
    # The sale at 156.7 closed the latest buy (152.3), not tradeall's lot; what it left of it is dust.
    assert book(41.0) == [ta]
    assert book(73.0) == [ta, old]
    assert book(70.0 + hold["rtrade"] / 3600.0 + 0.01) == [mid, ta, old]
    # rtrade itself sees its lot from the fill, whatever the others sell meanwhile, and a BUY book never holds one.
    assert book(73.0, seller="rtrade") == [mid, ta, old]
    fills["SELL"].append({**fills["SELL"][0], "price": 165.0, "quantity": 7.0, "clientOrderId": "TA_OR_0002",
                          "timestamp": (t0 + 72.5 * 3600.0) * 1000.0})
    assert book(73.0, seller="rtrade") == [mid, old] and book(73.0) == [old]
    assert [lot[2] for lot in order_guard.open_lots(fills["SELL"], (), "BUY", 1.15, None, hold)] == ["tradeall"]
    # From then on it is closed like any other lot. A sale from before the rule closed the lot it closed: matched
    # again it would hand the rtrade lot to the past and bring a lot of the AI back, for the AI to sell at a loss.
    ai_buy = {**fills["BUY"][3], "price": 177.0, "quantity": 1.4943, "clientOrderId": "AI_intent_1"}
    ta_sell = {**ai_buy, "side": "SELL", "price": 180.0, "timestamp": ai_buy["timestamp"] + 36e6,  # 10 h later
               "clientOrderId": "TA_OR_0003"}
    fills = {"BUY": [fills["BUY"][2], ai_buy], "SELL": [ta_sell]}
    assert book(80.0) == [(1.4943, 177.0, "ai_executor")]
    monkeypatch.setattr(order_guard, "ISOLATED_LOTS_SHARED_SINCE_TS", t0 + 60.0 * 3600.0)
    assert book(80.0) == [old] and book(59.0) == []


@pytest.mark.parametrize("venue", ("binance", "hyperliquid"))
def test_only_the_buyer_of_a_lot_sells_it_at_a_loss_past_the_profit_gate(venue, monkeypatch):
    """A market SELL that skips the profit gate closes its seller's own lots and the lots in profit, nothing else.
    Hyperliquid hides the client order id of a fill: there the Order Ledger names the buyer."""
    import time

    from providers.order_ledger import get_default_ledger_writer

    now = time.time()
    native = lambda cid: oic.derive_venue_128bit_client_order_id("hyperliquid", cid) if venue == "hyperliquid" else cid
    row = lambda age_s, side, px, qty, cid, oid: {
        "side": side, "price": px, "quantity": qty, "timestamp": (now - age_s) * 1000.0, "clientOrderId": native(cid),
        "orderId": oid,
    }
    buys = [
        row(9000.0, "BUY", 161.2, 7.75, "VX_deadbeef", "901"), row(8000.0, "BUY", 157.28, 7.0, "TA_OR_0001", "902"),
        row(7000.0, "BUY", 150.0, 1.0, "TA_OR_0002", "903"),
    ]
    provider = _OrdersProvider(name=venue, orders_by_side={"BUY": buys, "SELL": []})
    for owner, cid, oid in (("vexecutor", "VX_deadbeef", "901"), ("tradeall", "TA_OR_0001", "902")):
        assert get_default_ledger_writer().record_event(
            "ACKED", venue=venue, symbol="TAOUSDC", owner=owner, side="BUY", cid=cid, vid=oid, qty=7.0, px=160.0)
    with patch.object(order_guard, "_MARGINS", _margins(**{f"{venue}_sell_reference": "lots"})):
        may_close = lambda seller: order_guard.loss_exit_qty(provider, "TAOUSDC", 155.5, 1.15, seller)
        assert may_close("vexecutor") == pytest.approx(8.75)  # its own lot and the one bought at 150
        assert may_close("tradeall") == pytest.approx(8.0)
        assert may_close("trailing_stop") == may_close(None) == pytest.approx(1.0)
        # The lot is found by the order that bought it, and is gone once others sold it in profit.
        assert order_guard.unsold_lot_qty(provider, "TAOUSDC", "VX_deadbeef") == pytest.approx(7.75)
        assert order_guard.unsold_lot_qty(provider, "TAOUSDC", "VX_not_in_the_history") is None
        sells = [row(60.0, "SELL", 165.0, 15.75, "AI_intent_1", "904")]
        provider.get_trade_orders = lambda side, symbol, since_s: buys if side == "BUY" else sells
        assert order_guard.unsold_lot_qty(provider, "TAOUSDC", "VX_deadbeef") == 0.0
        assert may_close("vexecutor") == math.inf  # No lot is left to keep from it: the wallet is the limit.
        buys.append(row(30.0, "BUY", 160.0, 7.0, "TA_OR_0003", "905"))
        assert may_close("vexecutor") == 0.0


def test_the_common_door_cuts_or_refuses_a_loss_sale_of_another_buyers_lot(monkeypatch):
    import instrument as instrument_mod

    monkeypatch.setattr(instrument_mod, "round_provider_qty", lambda provider, symbol, qty: round(qty, 4))
    monkeypatch.setattr(
        instrument_mod, "check_order_filter_refusal",
        lambda provider, symbol, side, price, qty, **kw: "below_min_notional" if qty * price < 10.0 else None,
    )
    inst = Instrument.__new__(Instrument)
    inst.symbol, inst._provider = "TAOUSDC", SimpleNamespace(name="binance")
    inst._profit_margin_pct = lambda side, price: 1.15

    def door(allowed, **over):
        ctx = SimpleNamespace(**{
            "side_u": "SELL", "is_market": True, "bypass_profit_guard": True, "caller_module": "vexecutor",
            "quantity_price": 155.5, "qty": 7.7546, "enforce_business_minimum": False, "reason": None, **over,
        })
        monkeypatch.setattr(order_guard, "loss_exit_qty", lambda *args: allowed)
        return inst._apply_loss_exit_scope(ctx), ctx.qty, ctx.reason

    with patch.object(order_guard, "_MARGINS", _margins(binance_sell_reference="lots")):
        assert door(7.7546) == (True, 7.7546, None)
        assert door(3.0) == (True, 3.0, None)
        assert door(0.0) == (False, 7.7546, "profit_guard")
        assert door(0.05) == (False, 7.7546, "profit_guard")  # Under the venue minimum: nothing tradable is left.
        # A resting limit, a sale the profit gate judges and the AI's own judged stop are not this check's.
        for over in ({"is_market": False}, {"bypass_profit_guard": False}, {"caller_module": "ai_executor"}, {"side_u": "BUY"}):
            assert door(0.0, **over) == (True, 7.7546, None)


def test_resting_sells_of_one_seller_share_the_lots_they_close():
    """TAOUSDC, 31 Dec 2026: two AI limits, 7.0628 at 160.7 and 6.2034 at 161.2, over 11.4963 in profit. The second
    would have closed 1.77 of the guardian's lot of 161.5 at a loss."""
    lots = [
        [4.4087, 157.2778, "tradeall", {}], [7.0876, 157.6, "tradeall", {}],
        [2.139, 161.5, "assetguardian", {}], [7.0905, 166.6, "assetguardian", {}],
    ]
    cover = lambda lots, *sells: order_guard.resting_sell_cover(lots, sells, 1.15, oic.AI_OWNER)
    dear, cheap = ("dear", 161.2, 6.2034), ("cheap", 160.7, 7.0628)
    assert cover(lots, dear, cheap) == pytest.approx({"cheap": 7.0628, "dear": 4.4335})
    # A bot sells the lot of 157.28 meanwhile: what is left goes to the order that fills first.
    assert cover(lots[1:], dear, cheap) == pytest.approx({"cheap": 7.0628, "dear": 0.0248})
    assert cover(lots[2:], dear, cheap) == {"cheap": 0.0, "dear": 0.0}
    # A dearer order reaches more lots, and only what the cheaper one leaves of them.
    assert cover(lots, cheap, ("top", 163.4, 9.0)) == pytest.approx({"cheap": 7.0628, "top": 6.5725})
    # The AI may sell its own lot under its price; where nobody else's lot is under the margin there is no limit.
    own = [[1.0, 100.0, "tradeall", {}], [2.0, 110.0, oic.AI_OWNER, {}], [3.0, 112.0, "manual", {}]]
    assert cover(own, ("1", 102.0, 5.0)) == {"1": 3.0}
    assert cover(own[:2], ("1", 102.0, 5.0)) == cover([], ("1", 102.0, 5.0)) == {"1": 5.0}
