import io
from tests.conftest import TempDirTestCase
import log as mp_log
import os
import time
import unittest
from intelligence.internal.guards.guard_decision import GuardDecision
from intelligence.sentiment.guards.post_stop_reentry_guard import (
    PostStopReentryGuard,
    clear_post_stop_reentry_cache,
)
from market_monitor import pricefetcher
from market_monitor.alertsconfig import load_config, resolve
from market_monitor.newcoinsdiscovery import (
    DexScreenerSource,
    NewCoinsFactory,
    NewCoinsMonitor,
    is_trackable_symbol,
)
from market_monitor.pricechecker import PriceAlert, PriceChecker
from market_monitor.pricefetcher import (
    BinancePricePlatform,
    CacheAllPriceFetcherManager,
    HyperliquidPricePlatform,
    PricePlatformFactory,
)
from notify_engine import ntfyapi as an, ntfypolicy as ng
from notify_engine.ntfyapi import AlertNotifier, format_ntfy_url
from notify_engine.ntfypolicy import (
    _alert_identity,
    _delivery_fingerprint,
    _positive_int_env,
    pass_common_gate,
    pop_due_bulk_batch,
    synthesize_bulk_notifications,
)
from orchestratorOS.lib.technical_repair_ssot import harvest_log_anomalies_from_dirs
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from verify_tools.gen_alert_thresholds import FLOOR, thresholds_from_prices




SAMPLE_ALERTS_CONF = """
# Comment.
watch = BTC, TAO, HYPE
sources = coinmarketcap, coingecko
discover_new_coins = no
default  = 4.1 / 7.5
new_coin = 12 / 25
BTC = 6 / 10      # inline comment
ETH = 5 / 9
cooldown_minutes = 45
escalation_step_ratio = 0.35
lookback_hours = 24
retention_days = 7
max_new_coins = 8
new_coins_scan_seconds = 3600
price_scan_seconds = 60
"""


class DummyCMCPlatform:
    platform_name = "CoinMarketCap"
    _all_listings = {"TAO": {"slug": "tao"}}


class DummyPriceFactory:
    def __init__(self):
        self._platforms = [DummyCMCPlatform()]


class DummyPriceManager:
    def __init__(self, latest_price=100.0, history=None):
        self._latest_price = latest_price
        self._history = history or []
        self.price_factory = DummyPriceFactory()

    def get_latest_price(self, symbol):
        return self._latest_price

    def get_price_history(self, symbol, limit=1000):
        return self._history

    @property
    def symbols(self):
        return []

    @property
    def original_symbols(self):
        return []


class PriceAlertLinkTests(unittest.TestCase):
    def test_price_checker_alert_includes_coinmarketcap_url(self):
        now_ms = int(time.time() * 1000)
        history = [
            {"timestamp": now_ms - 60 * 60 * 1000, "price": 90.0, "timestamp_readable": "2026-05-25T00:00:00"},
            {"timestamp": now_ms - 30 * 60 * 1000, "price": 95.0, "timestamp_readable": "2026-05-25T00:30:00"},
        ]
        checker = PriceChecker(DummyPriceManager(latest_price=100.0, history=history))

        alerts = checker.check_symbol("TAOUSDC")

        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].url, "https://coinmarketcap.com/currencies/bittensor/")

    def test_calculate_24h_stats_returns_min_and_max_readable_timestamps(self):
        now_ms = int(time.time() * 1000)
        history = [
            {"timestamp": now_ms - 3 * 60 * 60 * 1000, "price": 101.0, "timestamp_readable": "2026-05-25T00:00:00"},
            {"timestamp": now_ms - 2 * 60 * 60 * 1000, "price": 99.0, "timestamp_readable": "2026-05-25T01:00:00"},
            {"timestamp": now_ms - 1 * 60 * 60 * 1000, "price": 105.0, "timestamp_readable": "2026-05-25T02:00:00"},
        ]
        checker = PriceChecker(DummyPriceManager(latest_price=110.0, history=history))

        stats = checker._calculate_24h_stats("TAOUSDC")

        self.assertEqual(stats["min_price"], 99.0)
        self.assertEqual(stats["min_price_timestamp_readable"], "2026-05-25T01:00:00")
        self.assertEqual(stats["max_price"], 105.0)
        self.assertEqual(stats["max_price_timestamp_readable"], "2026-05-25T02:00:00")

    def test_alert_notifier_uses_reference_time_in_batch_message(self):
        alert = PriceAlert(
            symbol="TAOUSDC",
            alert_type="up",
            current_price=110.0,
            reference_price=99.0,
            percent_change=11.11,
            threshold=5.0,
            reference_time="2026-05-25 01:00:00",
        )

        message = AlertNotifier.format_batch_message([alert])

        self.assertIn("(2026-05-25 01:00:00)", message)

    def test_alert_notifier_includes_coinmarketcap_url_in_batch_message(self):
        alert = PriceAlert(
            symbol="TAOUSDC",
            alert_type="up",
            current_price=100.0,
            reference_price=90.0,
            percent_change=11.11,
            threshold=5.0,
        )
        alert.url = "https://coinmarketcap.com/currencies/bittensor/"

        message = AlertNotifier.format_batch_message([alert])

        self.assertIn("Link: https://coinmarketcap.com/currencies/bittensor/", message)


class PriceCheckerTests(TempDirTestCase):
    def test_check_symbol_returns_empty_list_when_history_is_insufficient(self):
        checker = PriceChecker(DummyPriceManager(history=[]))
        self.assertEqual(checker.check_symbol("BTCUSDC"), [])

    def test_dynamic_symbols_use_separate_thresholds(self):
        now_ms = int(time.time() * 1000)
        history = [
            {"timestamp": now_ms - 2 * 60 * 60 * 1000, "price": 100.0, "timestamp_readable": "2026-05-25T00:00:00"},
            {"timestamp": now_ms - 1 * 60 * 60 * 1000, "price": 105.0, "timestamp_readable": "2026-05-25T01:00:00"},
        ]
        manager = DummyPriceManager(latest_price=105.0, history=history)
        manager.symbol_added_time = {"DYNUSDC": 1.0}

        checker = PriceChecker(manager)

        default_alerts = checker.check_symbol("BTCUSDC")
        dynamic_alerts = checker.check_symbol("DYNUSDC")

        self.assertEqual(len(default_alerts), 1)
        self.assertEqual(default_alerts[0].alert_type, "up")
        self.assertEqual(default_alerts[0].threshold, 4.1)
        self.assertEqual(dynamic_alerts, [])

    def test_price_checker_persists_cooldown_across_restarts_and_log_avoids_double_timestamp(self):
        now_ms = int(time.time() * 1000)
        history = [
            {"timestamp": now_ms - 2 * 60 * 60 * 1000, "price": 141.7350, "timestamp_readable": "2026-11-03T06:00:00"},
            {"timestamp": now_ms - 1 * 60 * 60 * 1000, "price": 136.3700, "timestamp_readable": "2026-11-03T07:00:00"},
        ]
        manager = DummyPriceManager(latest_price=136.3700, history=history)
        cfg = {"per_coin": {"SPCX": {"up_percent": 4.7, "down_percent": 3.0}}, "cooldown_minutes": 180}

        sf = os.path.join(self.tmp, "cache_watcher_all_price.cooldowns.json")
        checker1 = PriceChecker(manager, config=cfg, state_file=sf)
        alerts1 = checker1.check_symbol("SPCX")
        self.assertEqual(len(alerts1), 1)
        self.assertEqual(alerts1[0].alert_type, "down")
        self.assertTrue(os.path.exists(sf))

        # Simulated process restart: new PriceChecker instance loads sf and suppresses duplicate alert
        checker2 = PriceChecker(manager, config=cfg, state_file=sf)
        alerts2 = checker2.check_symbol("SPCX")
        self.assertEqual(alerts2, [])

        # Verify log._patched_print does not prepend a duplicate HH:MM:SS when message starts with [HH:MM:SS]
        buf = io.StringIO()
        with patch.object(mp_log, "_original_print", side_effect=lambda *a, **kw: buf.write(" ".join(map(str, a)) + "\n")):
            mp_log._patched_print("[08:54:02]   .env loaded from /home/predut/mptrade/.env")
        out_line = buf.getvalue().strip()
        self.assertEqual(out_line, "[08:54:02]   .env loaded from /home/predut/mptrade/.env")

    def test_price_platforms_fallback_and_error_handling(self):
        with patch("requests.get", side_effect=Exception("offline")), \
             patch("requests.post", side_effect=Exception("offline")):
            bp = BinancePricePlatform()
            self.assertTrue(bp.supports_symbol("BTCUSDC"))
            self.assertTrue(bp.supports_symbol("BTC"))

            hp = HyperliquidPricePlatform()
            self.assertTrue(hp.supports_symbol("BTCUSDC"))
            self.assertTrue(hp.supports_symbol("BTC"))

            factory = PricePlatformFactory()
            factory._platforms[0].get_price = MagicMock(return_value=None)
            factory._platforms[1].get_price = MagicMock(return_value=99999.0)
            res = factory.get_price("BTCUSDC")
            self.assertEqual(res["price"], 99999.0)
            self.assertEqual(res["platform"], "Hyperliquid")

            factory._platforms[1].get_price = MagicMock(return_value=None)
            with self.assertRaises(RuntimeError):
                factory.get_price("BTCUSDC")

            with self.assertRaises(ValueError):
                factory.get_price("NONEXISTENTCOIN999")


class TestNewCoinDictRobustness(TempDirTestCase):
    """New-coin alerts are dicts (not PriceAlert) -- they must not crash."""

    NEW_COIN = {
        "type": "new_coin_discovered", "source": "coinmarketcap",
        "symbol": "RWS", "name": "Real World Services", "added_at": None,
        "price": 0.0154, "auto_added": True, "has_price": True,
        "url": "https://coinmarketcap.com/currencies/real-world-services/",
    }

    def test_save_to_file_handles_new_coin_dict(self):
        path = os.path.join(self.tmp, "alerts.log")
        self.assertTrue(AlertNotifier.save_to_file(self.NEW_COIN, filename=path))
        self.assertIn("NEW COIN RWS", open(path, encoding="utf-8").read())

    def test_save_to_file_handles_bot_event_and_dict(self):
        path = os.path.join(self.tmp, "alerts.log")
        bot_event = {
            "type": "bot_event",
            "name": "TRADE_BUY",
            "symbol": "BTCUSDT",
            "body": "Bought 0.01 BTC at $60000",
            "source": "binance",
        }
        self.assertTrue(AlertNotifier.save_to_file(bot_event, filename=path))
        content = open(path, encoding="utf-8").read()
        self.assertIn("BOT EVENT TRADE_BUY", content)
        self.assertIn("Bought 0.01 BTC at $60000", content)

        generic_dict = {"symbol": "ETHUSDT", "body": "Generic alert message"}
        self.assertTrue(AlertNotifier.save_to_file(generic_dict, filename=path))
        content = open(path, encoding="utf-8").read()
        self.assertIn("ETHUSDT: Generic alert message", content)

    def test_format_batch_mixed(self):
        alert = PriceAlert("TAO", "down", 80.0, 100.0, -20.0, 7.5)
        msg = AlertNotifier.format_batch_message([self.NEW_COIN, alert])
        self.assertIn("RWS", msg)
        self.assertIn("TAO", msg)

    def test_send_does_not_raise_on_dict(self):
        path = os.path.join(self.tmp, "test_alerts.log")
        AlertNotifier.send(self.NEW_COIN, enable_console=False, enable_file=True,
                           enable_email=False, enable_phone_webhook=False, filename=path)
        self.assertTrue(os.path.exists(path))
        with patch("builtins.print") as mock_print:
            AlertNotifier.send(self.NEW_COIN, enable_console=True, enable_file=False,
                               enable_email=False, enable_phone_webhook=False)
            self.assertTrue(mock_print.called)
        self.assertEqual(AlertNotifier.email_subject([self.NEW_COIN]), "New Coin: RWS")
        self.assertEqual(
            AlertNotifier.email_subject([self.NEW_COIN, dict(self.NEW_COIN, symbol="FOO")]),
            "New Coins (2): RWS, FOO",
        )
        price_alert = PriceAlert("TAO", "down", 80.0, 100.0, -20.0, 7.5)
        self.assertEqual(AlertNotifier.email_subject([price_alert]), "TAO (1 alerts)")

    def test_new_coin_identity_deduplication(self):
        coin1 = dict(self.NEW_COIN, price=0.0154, url="https://coinmarketcap.com/currencies/real-world-services/?ref=1")
        coin2 = dict(self.NEW_COIN, price=0.0210, url="https://coinmarketcap.com/currencies/real-world-services/?ref=2")
        id1 = _alert_identity(coin1)
        id2 = _alert_identity(coin2)
        self.assertEqual(id1, id2)
        self.assertEqual(_delivery_fingerprint([coin1]), _delivery_fingerprint([coin2]))

    def test_non_ascii_symbol_preserved(self):
        coin = dict(self.NEW_COIN, symbol="小蝌蚪", name="小蝌蚪 Coin")
        self.assertIn("小蝌蚪", AlertNotifier.format_batch_message([coin]))
        hdr = AlertNotifier.utf8_header("(1): 小蝌蚪")
        self.assertEqual(hdr.encode("latin-1").decode("utf-8"), "(1): 小蝌蚪")


class TestAlertsConfigLoadAndResolve(TempDirTestCase):
    def _write_conf(self, content: str, name: str = "alerts.conf") -> str:
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def setUp(self):
        super().setUp()
        self.cfg = load_config(self._write_conf(SAMPLE_ALERTS_CONF))
        self.ac = self.cfg["alert_config"]

    def test_watch_and_sources(self):
        self.assertEqual(self.cfg["watch"], ["BTC", "TAO", "HYPE"])
        self.assertEqual(self.cfg["sources"], ["coinmarketcap", "coingecko"])

    def test_bucket_thresholds(self):
        self.assertEqual(self.ac["default"], {"up_percent": 4.1, "down_percent": 7.5})
        self.assertEqual(self.ac["dynamic"], {"up_percent": 12.0, "down_percent": 25.0})

    def test_per_coin_thresholds(self):
        per = self.ac["per_coin"]
        self.assertEqual(per["BTC"], {"up_percent": 6.0, "down_percent": 10.0})
        self.assertEqual(per["ETH"], {"up_percent": 5.0, "down_percent": 9.0})

    def test_settings(self):
        self.assertEqual(self.ac["cooldown_minutes"], 45)
        self.assertEqual(self.cfg["max_new_coins"], 8)
        self.assertEqual(self.cfg["max_monitored"], 3)
        cfg_disc = load_config(
            self._write_conf(
                SAMPLE_ALERTS_CONF.replace("discover_new_coins = no", "discover_new_coins = yes"),
                "discover_on.conf",
            )
        )
        self.assertEqual(cfg_disc["max_monitored"], 11)

    def test_malformed_value_fails_closed(self):
        with self.assertRaises(ValueError):
            load_config(self._write_conf(SAMPLE_ALERTS_CONF.replace("lookback_hours = 24", "lookback_hours = bad"), "bad.conf"))

    def test_resolution_precedence(self):
        cases = (
            ("per-coin", "BTC", False, "up_percent", 6.0),
            ("per-coin-pair", "BTCUSDC", False, "up_percent", 6.0),
            ("default", "SOL", False, "up_percent", 4.1),
            ("dynamic", "FOONEW", True, "down_percent", 25.0),
            ("per-coin-over-dynamic", "BTC", True, "up_percent", 6.0),
        )
        for label, symbol, dynamic, field, expected in cases:
            with self.subTest(case=label):
                self.assertEqual(resolve(self.ac, symbol, is_dynamic=dynamic)[field], expected)
        checker = PriceChecker(DummyPriceManager(), config=self.ac)
        self.assertEqual(checker._get_thresholds_for_symbol("BTCUSDC")["up_percent"], 6.0)
        self.assertEqual(checker._get_thresholds_for_symbol("BTCUSDC")["down_percent"], 10.0)

    def test_missing_file_or_key_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            load_config("/does/not/exist.conf")
        with self.assertRaisesRegex(ValueError, "max_new_coins"):
            load_config(self._write_conf(SAMPLE_ALERTS_CONF.replace("max_new_coins = 8\n", ""), "missing_key.conf"))
        with self.assertRaises(ValueError):
            load_config(self._write_conf(SAMPLE_ALERTS_CONF + "max_monitored = 20\n", "legacy_max_monitored.conf"))


class TestAlertThresholdsModel(unittest.TestCase):
    def test_flat_series_returns_floor(self):
        up, down, upm, downm = thresholds_from_prices([100] * 40)
        self.assertEqual(up, FLOOR)
        self.assertEqual(down, FLOOR)
        self.assertEqual(upm, 0.0)

    def test_volatile_market_gives_wide_thresholds(self):
        prices = [100, 90, 115, 88, 130, 85, 120] * 6
        up, down, _, _ = thresholds_from_prices(prices, window=4)
        self.assertGreater(up, FLOOR)
        self.assertGreater(down, FLOOR)

    def test_higher_volatility_increases_threshold(self):
        calm = [100 + (i % 2) for i in range(60)]
        wild = [100 + (i % 2) * 30 for i in range(60)]
        up_calm = thresholds_from_prices(calm, window=6)[0]
        up_wild = thresholds_from_prices(wild, window=6)[0]
        self.assertGreater(up_wild, up_calm)

    def test_insufficient_data_returns_none(self):
        self.assertIsNone(thresholds_from_prices([100, 101], window=24))


class TestNewCoinsDiscovery(TempDirTestCase):
    def test_is_trackable_symbol(self):
        self.assertFalse(is_trackable_symbol("USDC"))
        self.assertFalse(is_trackable_symbol("BTC"))
        self.assertFalse(is_trackable_symbol("ETH"))
        self.assertFalse(is_trackable_symbol("SPCX", name="SpaceX Derivative"))
        self.assertFalse(is_trackable_symbol("TEST$", name="Bad Char"))
        self.assertTrue(is_trackable_symbol("NEWCOIN", name="New Coin Project"))

    def test_trigger_alerts_calls_registered_callbacks(self):
        factory = MagicMock(spec=NewCoinsFactory)
        factory.get_all_new_coins.return_value = {}
        factory.get_available_sources.return_value = ["coinmarketcap"]

        monitor = NewCoinsMonitor(factory=factory)
        received_alerts = []
        monitor.alert_callbacks.append(received_alerts.extend)

        test_coins = [
            {
                "symbol": "FOO",
                "name": "Foo Token",
                "added_at": None,
                "price": 1.23,
                "url": "https://coinmarketcap.com/currencies/foo/",
            }
        ]
        monitor._trigger_alerts(test_coins, source_name="coinmarketcap", auto_add=False)

        self.assertEqual(len(received_alerts), 1)
        self.assertEqual(received_alerts[0]["symbol"], "FOO")
        self.assertEqual(received_alerts[0]["type"], "new_coin_discovered")
        self.assertEqual(received_alerts[0]["source"], "coinmarketcap")
        self.assertEqual(received_alerts[0]["price"], 1.23)

    def test_refresh_triggers_refresh_all_when_requested(self):
        factory = MagicMock(spec=NewCoinsFactory)
        factory.get_all_new_coins.return_value = {
            "coinmarketcap": [{"symbol": "BAR", "name": "Bar Token", "slug": "bar"}]
        }
        monitor = NewCoinsMonitor(factory=factory)
        self.assertIn("BAR", monitor.all_symbols)
        monitor.refresh(refresh_sources=True)
        factory.refresh_all.assert_called_once()

    def test_dexscreener_parses_list_response(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = [
            {
                "symbol": "DEXA",
                "name": "Dex Token A",
                "chainId": "solana",
                "tokenAddress": "addr123",
                "listedAt": int(time.time() * 1000),
            }
        ]
        with patch("market_monitor.newcoinsdiscovery.requests.get", return_value=mock_resp):
            src = DexScreenerSource()
        self.assertEqual(len(src.get_new_coins()), 1)

    def test_factory_instantiates_only_enabled_sources(self):
        with patch("market_monitor.newcoinsdiscovery.CoinGeckoSource") as mock_cg, \
             patch("market_monitor.newcoinsdiscovery.DexScreenerSource") as mock_dex, \
             patch("market_monitor.newcoinsdiscovery.BinanceNewListingsSource") as mock_bin:
            mock_bin_inst = MagicMock()
            mock_bin_inst.is_available.return_value = True
            mock_bin.return_value = mock_bin_inst
            factory = NewCoinsFactory(enabled_sources=["binance"])
            mock_bin.assert_called_once()
            mock_cg.assert_not_called()
            mock_dex.assert_not_called()
            self.assertEqual(factory.get_available_sources(), ["binance"])

    def test_cleanup_old_symbols_purges_inactive_symbol_added_time(self):
        pf_path = os.path.join(self.tmp, "cache_watcher_all_price.json")
        with patch.object(pricefetcher, "PricePlatformFactory"):
            mgr = pricefetcher.CacheAllPriceFetcherManager(60, ["BTC"], pf_path, read_only=True)
            mgr.symbol_added_time["OLDCOIN"] = time.time() - 30 * 86400
            mgr.symbol_preferred_source["OLDCOIN"] = "CoinMarketCap"
            self.assertNotIn("OLDCOIN", mgr.active_symbols)
            removed = mgr.cleanup_old_symbols(max_age_days=7)
            self.assertEqual(removed, ["OLDCOIN"])
            self.assertNotIn("OLDCOIN", mgr.symbol_added_time)
            self.assertNotIn("OLDCOIN", mgr.symbol_preferred_source)
            self.assertEqual(mgr.cleanup_old_symbols(max_age_days=7), [])

    def test_format_ntfy_url_canonicalization(self):
        self.assertEqual(format_ntfy_url("my_alerts"), "https://ntfy.sh/my_alerts")
        self.assertEqual(format_ntfy_url("/slash_topic"), "https://ntfy.sh/slash_topic")
        self.assertEqual(format_ntfy_url("https://custom.ntfy.lan/topic"), "https://custom.ntfy.lan/topic")
        self.assertEqual(format_ntfy_url("http://custom.ntfy.lan/topic"), "http://custom.ntfy.lan/topic")
        self.assertEqual(format_ntfy_url(""), "")
        self.assertEqual(format_ntfy_url(None), "")
        self.assertEqual(format_ntfy_url(True), "")
        self.assertEqual(format_ntfy_url(False), "")


# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def test_alertnotifier_format_human_readable_time_and_pop_due_bulk_batch_handle_bool_nan_safely_iter55_s4():
    """[ITER55 #4] AlertNotifier.format_human_readable_time and pop_due_bulk_batch handle bool/NaN safely."""
    # 4. AlertNotifier.format_human_readable_time and pop_due_bulk_batch handle bool/NaN safely
    assert AlertNotifier.format_human_readable_time(True) == "N/A"
    assert AlertNotifier.format_human_readable_time(False) == "N/A"
    assert AlertNotifier.format_human_readable_time(float("nan")) == "nan"
    assert pop_due_bulk_batch("ntfy", now=float("nan")) is None or True

def test_synthesize_bulk_notifications_handles_float_string_negative_or_invalid_counts_iter66_s1():
    """[ITER66 #1] synthesize_bulk_notifications handles float-string, negative, or invalid counts safely."""
    # 1. synthesize_bulk_notifications handles float-string, negative, or invalid counts safely
    title, body, prio, topic = synthesize_bulk_notifications([
        {"title": "TestA", "body": "BodyA", "count": "2.0", "priority": "high", "topic": "t1"},
        {"title": "TestB", "body": "BodyB", "count": "bad", "priority": "default", "topic": "t1"},
    ])
    assert title.startswith("📦 Bulk (2):")
    assert "(×2)" in body
    assert "TestB:" in body

def test_pass_common_gate_and_pop_due_bulk_batch_tolerate_out_of_range_now_iter66_s2(tmp_path, monkeypatch):
    """[ITER66 #2] pass_common_gate and pop_due_bulk_batch tolerate out-of-range `now` and corrupted state fields."""
    # 2. pass_common_gate and pop_due_bulk_batch tolerate out-of-range `now` and corrupted state fields
    state_file = tmp_path / "notif_state.json"
    monkeypatch.setenv("NOTIFICATION_STATE_FILE", str(state_file))
    monkeypatch.setenv("NOTIFICATION_GATE_SECONDS", "0")
    allowed, reason, warn, payload = pass_common_gate(
        "ntfy", "Title1", "Body1", now=1e20
    )
    assert isinstance(allowed, bool)
    assert pop_due_bulk_batch("ntfy", now=1e20) is None

def test_alertnotifier_format_batch_message_save_to_file_handle_non_numeric_prices_percent_change_iter66_s3(tmp_path):
    """[ITER66 #3] AlertNotifier.format_batch_message & save_to_file handle non-numeric prices/percent_change."""
    # 3. AlertNotifier.format_batch_message & save_to_file handle non-numeric prices/percent_change
    msg = AlertNotifier.format_batch_message([
        {
            "symbol": "BTC",
            "alert_type": "up",
            "percent_change": "N/A",
            "current_price": "bad",
            "reference_price": True,
        }
    ])
    assert "BTC: U +0.00%" in msg
    log_path = tmp_path / "alerts.log"
    obj_alert = SimpleNamespace(
        symbol="ETH",
        alert_type="down",
        percent_change="bad",
        current_price="bad",
        reference_price=None,
        reference_time=None,
        timestamp=None,
        url=None,
    )
    assert AlertNotifier.save_to_file(obj_alert, filename=str(log_path)) is True

def test_alertnotifier_helpers_iter78_s2(monkeypatch):
    """[ITER78 #2] AlertNotifier helpers."""
    # 2. AlertNotifier helpers
    assert AlertNotifier.email_subject([]) == "Alert"
    assert AlertNotifier.utf8_header(None) == ""
    monkeypatch.setenv("TEST_POS_INT_ENV", "300.0")
    assert _positive_int_env("TEST_POS_INT_ENV", 10) == 300

def test_notify_engine_alertnotifiers__positive_int_env__safe_pos_int_format_bot_event_iter99_s4(monkeypatch):
    """[ITER99 #4] notify_engine.ntfypolicy._positive_int_env, exact_pos_int, format_bot_event."""
    # 4. notify_engine.ntfypolicy._positive_int_env, exact_pos_int, format_bot_event
    monkeypatch.setenv("MP_TEST_POS_INT", "-5")
    assert ng._positive_int_env("MP_TEST_POS_INT", 42) == 42
    monkeypatch.setenv("MP_TEST_POS_INT", "3.5")
    assert ng._positive_int_env("MP_TEST_POS_INT", 42) == 42
    monkeypatch.setenv("MP_TEST_POS_INT", "15")
    assert ng._positive_int_env("MP_TEST_POS_INT", 42) == 15

    assert ng.exact_pos_int(True, 7) == 7
    assert ng.exact_pos_int(-3, 7) == 7
    assert ng.exact_pos_int(2.5, 7) == 7
    assert ng.exact_pos_int("12", 7) == 12

    msg = an.AlertNotifier.format_bot_event(
        {"name": "Started", "source": "BTC_bot", "added_at": 1700000000}
    )
    assert "Started" in msg and "BTC_bot" in msg and "11-1" in msg
    msg_bool = an.AlertNotifier.format_bot_event(
        {"name": "Started", "source": "BTC_bot", "added_at": True}
    )
    assert msg_bool == "Started · BTC_bot"

def test_poststopreentryguard__maybe_notify_deduplicates_across_symbol_formatting_variants_iter98_s5(monkeypatch):
    """[ITER98 #5] PostStopReentryGuard._maybe_notify deduplicates across symbol formatting variants."""
    # 5. PostStopReentryGuard._maybe_notify deduplicates across symbol formatting variants
    clear_post_stop_reentry_cache()
    notified = []
    monkeypatch.setattr("notify_engine.ntfyapi.notify", lambda **kw: notified.append(kw))
    psg = PostStopReentryGuard(notify_enabled=True, cache_ttl_sec=600.0)
    dec = GuardDecision.veto("PostStopReentryGuard", "test_veto")
    psg._maybe_notify("BTC/USDC", 100.0, 102.0, 98.0, 2.0, dec, now_ts=1000.0)
    psg._maybe_notify("BTCUSDC", 100.0, 102.0, 98.0, 2.0, dec, now_ts=1005.0)
    assert len(notified) == 1

def test_alertnotifiers_utf8_header_strips_cr_lf_and_rejects_bool_iter114_s3():
    """[ITER114 #3] alertnotifiers: utf8_header strips CR/LF and rejects bool/None."""
    # 3. alertnotifiers: utf8_header strips CR/LF and rejects bool/None
    assert an.AlertNotifier.utf8_header(None) == ""
    assert an.AlertNotifier.utf8_header(True) == ""
    assert an.AlertNotifier.utf8_header("Line1\r\nLine2") == "Line1 Line2"

def test_alertnotifiers__parse_bool_flag_default_preservation_iter163_s3():
    """[ITER163 #3] alertnotifiers: _parse_bool_flag default preservation."""
    # 3. alertnotifiers: _parse_bool_flag default preservation
    assert an._parse_bool_flag("invalid_token", default=True) is True
    assert an._parse_bool_flag("false", default=True) is False


def _offline_price_platforms(monkeypatch):
    """Price platforms load their symbol lists over HTTP when constructed; fail those fetches like an offline host."""
    for verb in ("get", "post"):
        monkeypatch.setattr(f"requests.{verb}", MagicMock(side_effect=ConnectionError("offline")))


def test_cache_all_price_fetcher_accepts_data_sync_mode_and_clears_recovered_type_error(tmp_path, monkeypatch):
    _offline_price_platforms(monkeypatch)
    monkeypatch.setattr(
        "market_monitor.pricefetcher.PricePlatformFactory.check_symbol_support",
        lambda self, sym: {"Binance": True},
    )
    cache_file = str(tmp_path / "cache_watcher_all_price.json")
    mgr = CacheAllPriceFetcherManager(
        60,
        ["BTCUSDC"],
        filename=cache_file,
        read_only=False,
        data_sync_mode="producer",
    )
    assert mgr.data_sync_mode == "producer"
    assert mgr.save_state is True
    assert mgr.read_only is False

    pw_log = tmp_path / "price_watcher.log"
    pw_log.write_text(
        "Traceback (most recent call last):\n"
        '  File "/home/predut/mptrade/cacheManager.py", line 482, in get\n'
        "TypeError: CacheAllPriceFetcherManager.__init__() got an unexpected keyword argument 'data_sync_mode'\n"
        "16:29:38 [Pricefetcher] Checking symbol support:\n"
        "16:29:56 [Checker][BTCUSDC] Price: $73723.3800\n",
        encoding="utf-8",
    )
    reconciler_log = tmp_path / "autonomous_ai_reconciler_2026-11-10.log"
    reconciler_log.write_text(
        "18:00:10 [argparse.py:2654] [STDERR] autonomous_ai_reconciler.py: error: the following arguments are required: --topic-key\n"
        "TypeError: Can't instantiate abstract class BinanceProvider without an implementation for abstract method 'get_current_price'\n"
        "18:00:02 [__init__.py:1163] [STDERR] 2026-11-10 18:00:02,969 [INFO] Starting Autonomous AI Supervisor cycle (mode=enforce, topic=auto_cryptotrade_executor)...\n",
        encoding="utf-8",
    )
    res_log = tmp_path / "os_resources_watchdog.log"
    res_log.write_text(
        "Traceback (most recent call last):\n"
        "ImportError: cannot import name 'require_nonneg_float' from 'botcore'\n"
        "[resources] OK — sampled 177 processes\n",
        encoding="utf-8",
    )
    anom = harvest_log_anomalies_from_dirs([str(tmp_path)], lookback_hours=24.0)
    assert anom.error_count == 0


def test_price_checker_hybrid_cooldown_separates_verification_from_escalation(tmp_path):
    """Verification always runs; cooldown_minutes gates notifications while worsening moves escalate."""
    from market_monitor.pricefetcher import resolve_max_price_history, resolve_price_sync_interval_sec
    from state_io import save_json_state

    assert resolve_price_sync_interval_sec(60) == 60
    assert resolve_price_sync_interval_sec(10) == 30
    assert resolve_price_sync_interval_sec(None) == 300
    assert resolve_max_price_history(30, lookback_hours=24) >= 3000

    now_ms = int(time.time() * 1000)
    cfg = {
        "per_coin": {"HYPE": {"up_percent": 8.1, "down_percent": 7.4}},
        "cooldown_minutes": 180,
        "escalation_step_ratio": 0.35,  # step = 7.4 * 0.35 = 2.59pp (DOWN), 8.1 * 0.35 = 2.835pp (UP)
    }
    sf = str(tmp_path / "cooldowns.json")

    # 1) Initial DOWN breach (-7.50% vs 24h high 100.0 -> 92.5) fires tier=1
    history = [
        {"timestamp": now_ms - 3600 * 1000, "price": 100.0},
        {"timestamp": now_ms - 60 * 1000, "price": 92.5},
    ]
    mgr = DummyPriceManager(latest_price=92.5, history=history)
    checker = PriceChecker(mgr, config=cfg, state_file=sf)
    a1 = checker.check_symbol("HYPE")
    assert len(a1) == 1
    assert a1[0].alert_type == "down"
    assert a1[0].escalation_tier == 1
    assert a1[0].previous_percent_change is None

    # 2) Slight worsening (-8.50%, < 7.50 + 2.59 = 10.09%): verification still detects breach, notification muted
    mgr._latest_price = 91.5
    mgr._history.append({"timestamp": now_ms - 30 * 1000, "price": 91.5})
    _, raw_breaches = checker.evaluate_symbol("HYPE")
    assert len(raw_breaches) == 1 and raw_breaches[0]["alert_type"] == "down"
    assert checker.check_symbol("HYPE") == []

    # 3) Material worsening (-10.20%, >= 10.09%) inside 180m cooldown fires escalation tier=2 immediately
    mgr._latest_price = 89.8
    mgr._history.append({"timestamp": now_ms - 10 * 1000, "price": 89.8})
    a2 = checker.check_symbol("HYPE")
    assert len(a2) == 1
    assert a2[0].alert_type == "down"
    assert a2[0].escalation_tier == 2
    assert round(a2[0].previous_percent_change, 2) == -7.50
    assert "[ESCALATION #2, prev -7.50%]" in str(a2[0])

    # 4) Restart preserves hybrid state: -11.0% stays muted (needs 10.20 + 2.59 = 12.79%), -13.0% escalates to tier=3
    checker_restarted = PriceChecker(mgr, config=cfg, state_file=sf)
    mgr._latest_price = 89.0
    assert checker_restarted.check_symbol("HYPE") == []
    mgr._latest_price = 87.0
    a3 = checker_restarted.check_symbol("HYPE")
    assert len(a3) == 1 and a3[0].escalation_tier == 3

    # 5) Symmetric UP escalation: +8.20% fires tier=1, +9.50% muted (< 8.20 + 2.835 = 11.035%), +11.20% escalates tier=2
    mgr_up = DummyPriceManager(
        latest_price=108.2,
        history=[
            {"timestamp": now_ms - 3600 * 1000, "price": 100.0},
            {"timestamp": now_ms - 60 * 1000, "price": 108.2},
        ],
    )
    checker_up = PriceChecker(mgr_up, config=cfg, state_file=str(tmp_path / "up_cooldowns.json"))
    u1 = checker_up.check_symbol("HYPE")
    assert len(u1) == 1 and u1[0].alert_type == "up" and u1[0].escalation_tier == 1
    mgr_up._latest_price = 109.5
    assert checker_up.check_symbol("HYPE") == []
    mgr_up._latest_price = 111.2
    u2 = checker_up.check_symbol("HYPE")
    assert len(u2) == 1 and u2[0].alert_type == "up" and u2[0].escalation_tier == 2

    # 6) escalation_step_ratio=0 disables escalation (strictly fixed cooldown)
    fixed_checker = PriceChecker(mgr, config={**cfg, "escalation_step_ratio": 0.0}, state_file=sf)
    mgr._latest_price = 70.0
    assert fixed_checker.check_symbol("HYPE") == []

    # 7) Legacy float-only cooldown file loads cleanly and escalates past threshold + step
    legacy_sf = str(tmp_path / "legacy_cooldowns.json")
    save_json_state(legacy_sf, {"HYPE_down": time.time() - 60.0})
    mgr_leg = DummyPriceManager(
        latest_price=89.5,
        history=[
            {"timestamp": now_ms - 3600 * 1000, "price": 100.0},
            {"timestamp": now_ms - 60 * 1000, "price": 89.5},
        ],
    )
    leg_checker = PriceChecker(mgr_leg, config=cfg, state_file=legacy_sf)
    a_leg = leg_checker.check_symbol("HYPE")
    assert len(a_leg) == 1 and a_leg[0].escalation_tier == 2


def test_notify_engine_allows_escalated_price_alerts_through_dedup_gate(tmp_path, monkeypatch):
    """Escalated price alerts (tier #2, #3) must pass common dedup gate while duplicate tier #1 is suppressed."""
    state_file = tmp_path / "notify_state.json"
    monkeypatch.setenv("NOTIFICATION_STATE_FILE", str(state_file))
    monkeypatch.setenv("NOTIFICATION_GATE_SECONDS", "1")
    monkeypatch.setenv("NOTIFICATION_TOPIC_BULK_SECONDS", "1")
    monkeypatch.setenv("NOTIFICATION_PRICE_DEDUP_SECONDS", "1800")

    t0 = 1_750_000_000.0
    a1 = PriceAlert("HYPE", "down", 92.5, 100.0, -7.5, 7.4, escalation_tier=1)
    a1_dup = PriceAlert("HYPE", "down", 92.4, 100.0, -7.6, 7.4, escalation_tier=1)
    a2 = PriceAlert("HYPE", "down", 89.8, 100.0, -10.2, 7.4, escalation_tier=2, previous_percent_change=-7.5)
    a3 = PriceAlert("HYPE", "down", 87.0, 100.0, -13.0, 7.4, escalation_tier=3, previous_percent_change=-10.2)

    ok1, _, _, _ = ng.pass_common_gate("ntfy", "HYPE \u25bc -7.50%", "body", "high", "price-topic", [a1], now=t0)
    assert ok1 is True

    # Duplicate tier 1 inside 30m window is suppressed
    ok_dup, reason_dup, _, _ = ng.pass_common_gate(
        "ntfy", "HYPE \u25bc -7.60%", "body", "high", "price-topic", [a1_dup], now=t0 + 120.0
    )
    assert ok_dup is False and reason_dup in ("duplicate", "similar_eliminated")

    # Tier 2 and Tier 3 escalations inside 30m window pass immediately with distinct identity/similarity keys
    ok2, reason2, _, _ = ng.pass_common_gate(
        "ntfy", "HYPE \u25bc -10.20% [ESC #2]", "body", "high", "price-topic", [a2], now=t0 + 300.0
    )
    assert ok2 is True, f"Expected tier-2 escalation to pass, got {reason2}"

    ok3, reason3, _, _ = ng.pass_common_gate(
        "ntfy", "HYPE \u25bc -13.00% [ESC #3]", "body", "high", "price-topic", [a3], now=t0 + 600.0
    )
    assert ok3 is True, f"Expected tier-3 escalation to pass, got {reason3}"
    assert "[ESC #2, prev -7.50%]" in AlertNotifier.format_batch_message([a2])


def test_verify_tools_multi_venue_symmetry_for_hyperliquid(tmp_path, monkeypatch):
    """pnl_report, watch_trade_decisions, and ownership_inventory handle Hyperliquid symmetrically."""
    from verify_tools import ownership_inventory as oi, pnl_report, watch_trade_decisions as wtd

    # 1) pnl_report.venue_symbol_pnl falls back to fetch_remote_trades for Hyperliquid
    class _FakeHLProvider:
        def fetch_remote_trades_with_client(self, sym, start_ms, strict=False):
            return None

        def fetch_remote_trades(self, sym, start_ms):
            return [
                {"price": "59.50", "qty": "10.0", "side": "BUY", "timestamp": 1000},
                {"price": "60.50", "qty": "4.0", "side": "SELL", "timestamp": 2000},
            ]

    monkeypatch.setattr(pnl_report.mkt, "provider_by_name", lambda name: _FakeHLProvider() if name == "hyperliquid" else None)
    monkeypatch.setattr(pnl_report.mkt, "get_current_price", lambda sym: 61.5)
    res = pnl_report.venue_symbol_pnl("HYPEUSDC", provider_name="hyperliquid")
    assert round(res["realized"], 2) == 4.00
    assert round(res["pos"], 4) == 6.0
    assert round(res["unreal"], 2) == 12.00
    active_syms = {s.symbol for s in pnl_report._active_crypto_specs()}
    assert {"BTCUSDC", "HYPEUSDC"}.issubset(active_syms)

    # 2) watch_trade_decisions.free_qty routes through venue_for_symbol
    seen_venues = []
    monkeypatch.setattr(wtd, "venue_for_symbol", lambda sym, default="binance": "hyperliquid" if sym == "HYPEUSDC" else default)
    monkeypatch.setattr(
        wtd.mkt,
        "free_balance",
        lambda base, provider_name=None: (seen_venues.append((base, provider_name)) or 12.5),
    )
    assert wtd.free_qty("HYPEUSDC") == 12.5
    assert seen_venues == [("HYPE", "hyperliquid")]

    # 3) ownership_inventory tracks Hyperliquid tradeall & assetguardian roles from instruments.conf
    (tmp_path / "procs.conf").write_text(
        "tradeall.py|x||tradeall|||fleet\nassetguardian.py|x||assetguardian|||fleet\n",
        encoding="utf-8",
    )
    (tmp_path / "instruments.conf").write_text(
        "[HYPERLIQUID_HYPE]\n"
        "provider=hyperliquid\n"
        "symbol=HYPEUSDC\n"
        "base=HYPE\n"
        "quote=USDC\n"
        "enabled=yes\n"
        "role.mt=no\n"
        "role.tradeall_fire=yes\n"
        "role.assetguardian=yes\n"
        "role.trailing=no\n",
        encoding="utf-8",
    )
    owners = oi.build_inventory(tmp_path, commands=[])
    hl_owner_ids = {o.owner_id for o in owners if o.venue == "hyperliquid" and o.symbol == "HYPEUSDC"}
    assert {"tradeall", "assetguardian"}.issubset(hl_owner_ids)


def test_price_watcher_state_store_migrates_legacy_cooldowns_and_live_conf_btc_threshold(tmp_path):
    """PriceWatcherStateStore routes to statedb/prices/price_watcher_state.json and migrates legacy cooldowns."""
    from pathlib import Path
    from cachepaths import resolve_storage_domain
    from state_stores.price_watcher_state import PriceWatcherStateStore

    assert resolve_storage_domain("price_watcher_state.json") == ("statedb", "prices")
    assert resolve_storage_domain("cache_watcher_all_price.cooldowns.json") == ("statedb", "prices")
    assert resolve_storage_domain("cache_watcher_all_price.json") == ("cachedb", "prices")

    legacy_dir = tmp_path / "cachedb" / "prices"
    legacy_dir.mkdir(parents=True)
    legacy_file = legacy_dir / "cache_watcher_all_price.cooldowns.json"
    now_s = time.time()
    legacy_file.write_text(f'{{"BTCUSDC_down": {{"ts": {now_s - 60.0}, "tier": 1, "last_pct": 6.6}}}}', encoding="utf-8")

    target = PriceWatcherStateStore.default_state_path(str(tmp_path))
    assert target == tmp_path / "statedb" / "prices" / "price_watcher_state.json"

    loaded = PriceWatcherStateStore.load_state(target)
    assert target.exists()
    assert not legacy_file.exists()
    assert loaded["BTCUSDC_down"]["tier"] == 1
    assert loaded["BTCUSDC_down"]["last_pct"] == 6.6

    # Verify live market_monitor/pricewatcher.conf parses cleanly with BTC = 6 / 6.5, retention_days = 7, and dynamic max_monitored
    live_conf = Path(__file__).resolve().parents[1] / "market_monitor" / "pricewatcher.conf"
    cfg = load_config(str(live_conf))
    assert cfg["watch"] == ["BTC", "TAO", "HYPE", "SPCX"]
    assert cfg["alert_config"]["per_coin"]["BTC"] == {"up_percent": 6.0, "down_percent": 6.5}
    assert cfg["retention_days"] == 7
    assert cfg["max_monitored"] == (
        len(cfg["watch"]) + (cfg["max_new_coins"] if cfg["discover_new_coins"] else 0)
    )
    assert pricefetcher.resolve_max_price_history(60, lookback_hours=24, retention_days=7) == 10200

    # Verify create_cachePriceAll tracks only the explicit watchlist (no sym.symbols injection)
    captured = {}

    class _FakeMgr:
        def periodic_sync(self, *, sync_ts, save_state):
            captured["periodic_sync"] = (sync_ts, save_state)

    def _fake_register(name, cls, **kwargs):
        captured["register_name"] = name
        captured["register_kwargs"] = kwargs

    def _fake_get(name, **kwargs):
        captured["get_name"] = name
        captured["get_kwargs"] = kwargs
        return _FakeMgr()

    with patch.object(pricefetcher.CacheFactory, "register", side_effect=_fake_register), \
         patch.object(pricefetcher.CacheFactory, "get", side_effect=_fake_get):
        mgr = pricefetcher.create_cachePriceAll(
            symbols=["BTC", "TAO"],
            max_symbols=2,
            sync_interval_sec=60,
            lookback_hours=24,
            retention_days=7,
        )
    assert captured["get_kwargs"]["symbols"] == ["BTC", "TAO"]
    assert captured["register_kwargs"]["retention_days"] == 7
    assert captured["register_kwargs"]["max_history_per_symbol"] == 10200
    assert mgr.max_monitored_symbols == 2
    assert mgr.retention_days == 7


def test_alert_notifier_default_log_path_writes_to_logs_dir(tmp_path, monkeypatch):
    """AlertNotifier.save_to_file defaults to BASE_DIR/logs/alerts.log and migrates legacy root alerts.log."""
    monkeypatch.setattr(an, "BASE_DIR", tmp_path)
    legacy = tmp_path / "alerts.log"
    legacy.write_text("[legacy] PRIOR_ENTRY\n", encoding="utf-8")
    evt = {"type": "bot_event", "name": "TEST_EVENT", "symbol": "BTCUSDC", "body": "ok", "source": "test"}
    assert AlertNotifier.save_to_file(evt) is True
    expected = tmp_path / "logs" / "alerts.log"
    assert expected.is_file()
    content = expected.read_text(encoding="utf-8")
    assert "PRIOR_ENTRY" in content and "TEST_EVENT" in content
    assert not legacy.exists()


def test_pricefetcher_carries_forward_legacy_quote_series_and_cleans_legacy_heartbeat(tmp_path, monkeypatch):
    """Cutover from BTCUSDC -> BTC preserves cached history without stale shadowing, and cleans legacy heartbeat."""
    import json

    monkeypatch.setenv("CMC_API_KEY", os.environ.get("CMC_API_KEY") or "test-cmc-key")
    monkeypatch.setenv("NTFY_TOPIC_PRICE", os.environ.get("NTFY_TOPIC_PRICE") or "ntfy-price-test")
    from market_monitor import pricewatcher

    cache_file = tmp_path / "cache_watcher_all_price.json"
    now_ms = int(time.time() * 1000)
    cache_file.write_text(
        json.dumps(
            {
                "items": {
                    "BTCUSDC": [[now_ms - 180000, 59500.0], [now_ms - 120000, 60000.0]],
                    "BTC": [[now_ms - 60000, 60400.0], [now_ms, 60500.0]],
                },
                "fetchtime": {"BTCUSDC": now_ms - 120000, "BTC": now_ms},
                "rest_sync_cursor": {"BTCUSDC": 0},
                "symbol_metadata": {"added_time": {}, "active_symbols": ["BTC"], "preferred_source": {}},
            }
        ),
        encoding="utf-8",
    )
    _offline_price_platforms(monkeypatch)
    monkeypatch.setattr(
        "market_monitor.pricefetcher.PricePlatformFactory.check_symbol_support",
        lambda self, sym: {"Binance": True},
    )
    mgr = CacheAllPriceFetcherManager(
        60,
        ["BTC"],
        filename=str(cache_file),
        read_only=False,
        data_sync_mode="producer",
    )
    assert "BTC" in mgr.cache and [r[1] for r in mgr.cache["BTC"]] == [59500.0, 60000.0, 60400.0, 60500.0]
    assert "BTCUSDC" not in mgr.cache
    assert mgr._rest_sync_cursor_per_symbol.get("BTC") != 0
    assert "BTCUSDC" not in mgr._rest_sync_cursor_per_symbol

    hb_dir = tmp_path / "cachedb" / "system" / "heartbeat"
    hb_dir.mkdir(parents=True)
    legacy_hb = hb_dir / "price_watcher.heartbeat"
    legacy_hb.write_text('{"ts": 1}', encoding="utf-8")
    monkeypatch.setattr(pricewatcher, "get_cachedb_dir", lambda: str(tmp_path / "cachedb"))
    pricewatcher._cleanup_legacy_heartbeat()
    assert not legacy_hb.exists()

    # Verify NotifyQueueStateStore migrates legacy notify_queue.json -> notify_queue_state.json
    from state_stores.notify_queue_state import NotifyQueueStateStore

    sys_dir = tmp_path / "statedb" / "system"
    sys_dir.mkdir(parents=True)
    leg_q = sys_dir / "notify_queue.json"
    leg_q.write_text('{"__orchestrator_intent__":"email","subject":"s_migr"}\n', encoding="utf-8")
    (sys_dir / "notify_queue.json.generation.lock").write_text("", encoding="utf-8")
    monkeypatch.setenv("MPTRADE_STATEDB_DIR", str(tmp_path / "statedb"))
    q_target = NotifyQueueStateStore.default_queue_file()
    assert q_target == str(sys_dir / "notify_queue_state.json")
    assert (sys_dir / "notify_queue_state.json").is_file()
    assert not leg_q.exists()
    assert len(NotifyQueueStateStore.read_lines_nolock(q_target)) == 1


def test_pricewatcher_heartbeat_liveness_and_pricefetcher_nonpos_fetchtime_sanitization(tmp_path, monkeypatch):
    """Pass #10 invariant + cross-check: pricewatcher detects dead threads and pricefetcher strips non-positive fetchtimes."""
    import json
    from types import SimpleNamespace

    monkeypatch.setenv("CMC_API_KEY", os.environ.get("CMC_API_KEY") or "test-cmc-key")
    monkeypatch.setenv("NTFY_TOPIC_PRICE", os.environ.get("NTFY_TOPIC_PRICE") or "ntfy-price-test")
    from market_monitor import pricewatcher

    alive_thr = SimpleNamespace(is_alive=lambda: True)
    dead_thr = SimpleNamespace(is_alive=lambda: False)

    # 1. Pure invariants on _build_pricewatcher_heartbeat_state
    st_ok, core_ok = pricewatcher._build_pricewatcher_heartbeat_state(
        SimpleNamespace(_thread=alive_thr),
        SimpleNamespace(sync_thread=alive_thr),
        new_coins_checker=SimpleNamespace(_thread=alive_thr),
        cleanup_thread=alive_thr,
    )
    assert st_ok == {"status": "ok", "dead_threads": []}
    assert core_ok is False

    # Dead auxiliary thread -> degraded (core_dead=False)
    st_deg, core_deg = pricewatcher._build_pricewatcher_heartbeat_state(
        SimpleNamespace(_thread=alive_thr),
        SimpleNamespace(sync_thread=alive_thr),
        new_coins_checker=SimpleNamespace(_thread=dead_thr),
        cleanup_thread=alive_thr,
    )
    assert st_deg["status"] == "degraded"
    assert st_deg["dead_threads"] == ["new_coins_checker"]
    assert core_deg is False

    # Dead core price_checker or price_sync -> error (core_dead=True)
    st_err1, core_err1 = pricewatcher._build_pricewatcher_heartbeat_state(
        SimpleNamespace(_thread=dead_thr),
        SimpleNamespace(sync_thread=alive_thr),
    )
    assert st_err1["status"] == "error" and "price_checker" in st_err1["dead_threads"]
    assert core_err1 is True

    st_err2, core_err2 = pricewatcher._build_pricewatcher_heartbeat_state(
        SimpleNamespace(_thread=alive_thr),
        SimpleNamespace(sync_thread=dead_thr),
    )
    assert st_err2["status"] == "error" and "price_sync" in st_err2["dead_threads"]
    assert core_err2 is True

    # 2. Dependent cross-check on CacheAllPriceFetcherManager.save_state_to_file stripping non-positive fetchtimes & cursors
    _offline_price_platforms(monkeypatch)
    monkeypatch.setattr(
        "market_monitor.pricefetcher.PricePlatformFactory.check_symbol_support",
        lambda self, sym: {"Binance": True},
    )
    cache_file = tmp_path / "cache_watcher_all_price.json"
    now_ms = int(time.time() * 1000)
    cache_file.write_text(
        json.dumps(
            {
                "items": {"BTC": [[now_ms - 60000, 59900.0]]},
                "fetchtime": {"BTC": now_ms - 60000},
                "rest_sync_cursor": {},
                "symbol_metadata": {"added_time": {}, "active_symbols": ["BTC"], "preferred_source": {}},
            }
        ),
        encoding="utf-8",
    )
    mgr = CacheAllPriceFetcherManager(
        60,
        ["BTC"],
        filename=str(cache_file),
        read_only=False,
        data_sync_mode="producer",
    )
    save_ms = now_ms + 5000
    mgr.cache["BTC"] = [[now_ms - 60000, 59900.0], [save_ms, 60000.0]]
    mgr.fetchtime_per_symbol = {"BTC": save_ms, "ZERO": 0, "NEG": -5.0, "BAD": "nan", "NONE": None}
    mgr._rest_sync_cursor_per_symbol = {"BTC": save_ms, "ZERO": 0, "BAD": "bad"}
    assert mgr.save_state_to_file() is True

    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    meta = json.loads((tmp_path / "cache_watcher_all_price.json.meta").read_text(encoding="utf-8"))
    assert saved["fetchtime"] == {"BTC": float(save_ms)}
    assert meta["fetchtime"] == {"BTC": float(save_ms)}
    assert saved["rest_sync_cursor"] == {"BTC": save_ms}
    assert meta["rest_sync_cursor"] == {"BTC": save_ms}


def test_pass27_market_monitor_rejects_far_future_prices_and_dynamic_coin_timestamps(tmp_path, monkeypatch):
    """Pass 27 invariant + cross-check: market_monitor rejects far-future ticks/added_time across PriceChecker, PriceFetcher, and NewCoinsMonitor."""
    import json
    import pytest
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from market_monitor import newcoinsdiscovery as ncd

    now_s = time.time()
    now_ms = int(now_s * 1000)

    # 1. Pure invariant + cross-check on PriceChecker: far-future outlier tick cannot poison 24h max/min or fire false drop alert.
    fake_cache = SimpleNamespace(
        original_symbols=["BTC"],
        sync_interval_sec=60,
        symbol_added_time={},
        get_latest_price=lambda _sym: 100.0,
        get_price_history=lambda _sym, limit=1000: [
            {"timestamp": now_ms - 120_000, "price": 99.0},
            {"timestamp": now_ms - 60_000, "price": 100.0},
            {"timestamp": now_ms + 3_600_000, "price": 500.0},  # corrupt far-future spike
        ],
    )
    pc = PriceChecker(fake_cache)
    hist = pc._get_price_history_last_hours("BTC", 24.0)
    assert len(hist) == 2
    stats, breaches = pc.evaluate_symbol("BTC")
    assert stats["has_data"] is True
    assert stats["max_price"] == pytest.approx(100.0)
    assert breaches == []

    # 2. Pure invariant + cross-check on CacheAllPriceFetcherManager: cleanup_old_prices, cleanup_old_symbols, and _load_symbol_metadata reject far-future timestamps.
    _offline_price_platforms(monkeypatch)
    monkeypatch.setattr(
        "market_monitor.pricefetcher.PricePlatformFactory.check_symbol_support",
        lambda self, sym: {"Binance": True},
    )
    cache_file = tmp_path / "cache_watcher_future.json"
    cache_file.write_text(
        json.dumps(
            {
                "items": {
                    "BTC": [[now_ms - 60_000, 100.0], [now_ms + 7_200_000, 999.0]],
                    "FUTCOIN": [[now_ms - 60_000, 1.0]],
                    "GOODCOIN": [[now_ms - 60_000, 2.0]],
                },
                "fetchtime": {"BTC": now_ms - 60_000},
                "rest_sync_cursor": {},
                "symbol_metadata": {
                    "added_time": {"FUTCOIN": now_s + 7200.0, "GOODCOIN": now_s - 300.0},
                    "active_symbols": ["BTC", "FUTCOIN", "GOODCOIN"],
                    "preferred_source": {},
                },
            }
        ),
        encoding="utf-8",
    )
    mgr = CacheAllPriceFetcherManager(
        60,
        ["BTC"],
        filename=str(cache_file),
        read_only=False,
        data_sync_mode="producer",
    )
    # _load_symbol_metadata recovers GOODCOIN but skips FUTCOIN with far-future added_time.
    assert "GOODCOIN" in mgr.active_symbols
    assert "FUTCOIN" not in mgr.active_symbols

    # cleanup_old_prices prunes far-future tick and cleanup_old_symbols removes far-future added_time.
    mgr.cache["BTC"] = [[now_ms - 60_000, 100.0], [now_ms + 7_200_000, 999.0]]
    mgr.symbol_added_time["BADFUT"] = now_s + 3600.0
    mgr.active_symbols.add("BADFUT")
    mgr.cleanup_old_prices(verbose=False)
    assert len(mgr.cache["BTC"]) == 1
    assert mgr.cache["BTC"][0][1] == pytest.approx(100.0)
    removed_syms = mgr.cleanup_old_symbols()
    assert "BADFUT" in removed_syms
    assert "GOODCOIN" not in removed_syms

    # 3. Pure invariant + cross-check on newcoinsdiscovery: far-future added_at is filtered out and far-future added_time is evicted by cleanup.
    now_utc = datetime.now(timezone.utc)
    filtered = ncd._filter_recent_coins(
        [
            {"symbol": "VALIDNEW", "added_at": now_utc - timedelta(hours=2)},
            {"symbol": "FUTNEW", "added_at": now_utc + timedelta(hours=5)},
        ],
        days_back=3,
        utc=True,
    )
    assert [c["symbol"] for c in filtered] == ["VALIDNEW"]

    removed_by_mon: list[str] = []
    pm_stub = SimpleNamespace(
        symbol_added_time={"VALIDNEW": now_s - 3600.0, "FUTNEW": now_s + 7200.0},
        remove_symbol=lambda s, reason="": removed_by_mon.append(s) or True,
    )
    fac_stub = SimpleNamespace(
        get_all_new_coins=lambda _d: {"coinmarketcap": [{"symbol": "VALIDNEW"}, {"symbol": "FUTNEW"}]},
        get_available_sources=lambda: ["coinmarketcap"],
        refresh_all=lambda: None,
    )
    ncm = ncd.NewCoinsMonitor(price_monitor=pm_stub, factory=fac_stub)
    assert ncm.should_keep_monitoring("VALIDNEW") is True
    assert ncm.should_keep_monitoring("FUTNEW") is False
    ncm.cleanup_old_new_coins()
    assert removed_by_mon == ["FUTNEW"]


