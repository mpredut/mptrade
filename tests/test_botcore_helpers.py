from collections import OrderedDict
from decimal import Decimal
import importlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import types
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

import pytest
import requests

import botcore
from botcore import (
    clean_order_id_str,
    ensure_local_module_priority,
    extract_current_price_item,
    is_interval_due,
    is_us_rth_open,
    load_env_stack,
    load_local_module,
    normalize_scalar_order_id,
    parse_dotenv,
    resolve_order_notional,
    safe_float,
)
from cacheaccount import (
    CacheTradeManager,
    _AccountTradeBridgeBase,
    _HyperliquidAccountTradeBridge,
    _KrakenAccountTradeBridge,
    _T212AccountTradeBridge,
)
from cachepaths import (
    cache_path,
    cachedb_root_for_file,
    clean_symbol_key,
    get_cachedb_dir,
    normalize_venue_name,
    organize_cachedb_subdomains,
    resolve_cache_subdomain,
    resolve_cachedb_filepath,
)
import credentials
from credentials import (
    CredentialConfigurationError,
    CredentialProfileMissingError,
    kraken_credentials,
    resolve_credential_pair,
    t212_credentials,
)
from intelligence.macro.daemon_ssot import run_scheduled_step
import intelligence.macro_sentiment_ssot as mss
from intelligence.macro_sentiment_ssot import lookup_symbol_cache_items
import monitororder
from notify_engine import ntfyapi as alertnotifiers
from notify_engine.ntfypolicy import strip_owner_tags
from order_retry import exact_int
from priceAnalysis import require_int
from pricewindow import should_wait_short_trend
from providers.base import mount_connect_retry
from providers.execution_audit import _json_safe_value, _parse_cache_max
from providers.kraken_provider import KrakenProvider
from providers.order_ohlc_utils import parse_ohlc_interval_minutes
from state_io import exact_nonneg_int
from strategies.state_store import JsonStateStore, StatePersistenceError
from tests.conftest import TempDirTestCase, DummyCachedHttpJsonCollector
from trailing_core import vwap_or_fallback


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = ROOT / "offline" / "runners"


def _response(status=200, body=b"ok"):
    response = MagicMock()
    response.status = status
    response.read.return_value = body
    response.__enter__.return_value = response
    return response


class SharedHttpHelpersTest(unittest.TestCase):
    def test_json_and_form_requests_share_transport_without_changing_wire_format(self):
        with patch.object(
            botcore.urllib.request, "urlopen", return_value=_response(201, b"done")
        ) as urlopen:
            result = botcore.http_post_json(
                "https://example.test/orders", {"qty": 2}, {"Authorization": "x"}
            )
        request = urlopen.call_args.args[0]
        self.assertEqual(result, (201, b"done"))
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(json.loads(request.data), {"qty": 2})
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(request.get_header("Authorization"), "x")

        with patch.object(
            botcore.urllib.request, "urlopen", return_value=_response()
        ) as urlopen:
            botcore.http_post_form("https://example.test/orders", {"pair": "HYPE/USD"})
        request = urlopen.call_args.args[0]
        self.assertEqual(request.data, b"pair=HYPE%2FUSD")
        self.assertEqual(
            request.get_header("Content-type"),
            "application/x-www-form-urlencoded",
        )

    def test_http_and_transport_errors_keep_previous_fail_closed_contract(self):
        error = urllib.error.HTTPError(
            "https://example.test", 429, "rate limit", {}, io.BytesIO(b"slow down")
        )
        with patch.object(botcore.urllib.request, "urlopen", side_effect=error):
            self.assertEqual(botcore.http_get("https://example.test"),
                             (429, b"slow down"))

        with patch.object(
            botcore.urllib.request, "urlopen", side_effect=TimeoutError("timeout")
        ), patch.object(botcore, "log"):
            self.assertEqual(botcore.http_request("DELETE", "https://example.test"),
                             (0, b""))

    def test_json_and_form_payloads_cannot_be_mixed(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            botcore.http_request(
                "POST", "https://example.test", payload={"x": 1}, form={"x": 1}
            )


class DotenvHelpersTest(TempDirTestCase):
    def test_load_and_parse_share_syntax_but_keep_their_override_contracts(self):
        path = self.tmp / ".env"
        path.write_text(
            "# comment\n"
            "export FIRST=one # inline\n"
            "QUOTED='two # preserved'\n"
            "DUP=first\n"
            "DUP=last\n",
            encoding="utf-8",
        )

        parsed = botcore.parse_dotenv(str(path))
        self.assertEqual(parsed["FIRST"], "one")
        self.assertEqual(parsed["QUOTED"], "two # preserved")
        self.assertEqual(parsed["DUP"], "last")

        with patch.dict(os.environ, {"FIRST": "real"}, clear=True), patch.object(
            botcore, "log"
        ):
            botcore.load_dotenv(str(path))
            self.assertEqual(os.environ["FIRST"], "real")
            self.assertEqual(os.environ["QUOTED"], "two # preserved")
            self.assertEqual(os.environ["DUP"], "first")

    def test_required_settings_reject_missing_empty_and_invalid_values(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "REQUIRED_X"):
                botcore.required_env("REQUIRED_X")
        with patch.dict(os.environ, {"REQUIRED_X": " # comment"}, clear=True):
            with self.assertRaisesRegex(ValueError, "REQUIRED_X"):
                botcore.required_env("REQUIRED_X")
        with patch.dict(os.environ, {"REQUIRED_X": "infinity"}, clear=True):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                botcore.required_float_env("REQUIRED_X")
        with patch.dict(os.environ, {"REQUIRED_X": "1.5"}, clear=True):
            with self.assertRaisesRegex(ValueError, "integer"):
                botcore.required_int_env("REQUIRED_X")
        with patch.dict(os.environ, {"REQUIRED_X": "yes"}, clear=True):
            with self.assertRaisesRegex(ValueError, "boolean"):
                botcore.required_bool_env("REQUIRED_X")

    def test_required_settings_parse_explicit_values_and_inline_comments(self):
        env = {
            "TEXT": "value # explanation",
            "FLOAT": "1.25 # seconds",
            "INT": "4 # attempts",
            "BOOL": "false # kill switch",
        }
        self.assertEqual(botcore.required_env("TEXT", env), "value")
        self.assertEqual(botcore.required_float_env("FLOAT", env), 1.25)
        self.assertEqual(botcore.required_int_env("INT", env), 4)
        self.assertFalse(botcore.required_bool_env("BOOL", env))
        self.assertEqual(botcore.float_env("FLOAT", env), 1.25)
        self.assertEqual(botcore.int_env("INT", env), 4)
        self.assertIsNone(botcore.int_env("FLOAT", env))
        self.assertIsNone(botcore.int_env("MISSING", env))


class NumericCoercionHelpersTest(TempDirTestCase):
    def test_safe_float_and_pos_and_nonneg_float(self):
        self.assertEqual(botcore.safe_float("12.5", 0.0), 12.5)
        self.assertEqual(botcore.safe_float(None, 0.0), 0.0)
        self.assertEqual(botcore.safe_float(True, 0.0), 0.0)
        self.assertEqual(botcore.safe_float(False, 0.0), 0.0)
        self.assertEqual(botcore.safe_float(float("nan"), -1.0), -1.0)
        self.assertEqual(botcore.safe_float(float("inf"), -1.0), -1.0)
        self.assertIsNone(botcore.safe_float("bad", None))

        self.assertEqual(botcore.safe_pos_float("10.5", 0.0), 10.5)
        self.assertEqual(botcore.safe_pos_float("0.0", 5.0), 5.0)
        self.assertEqual(botcore.safe_pos_float("-2.5", 5.0), 5.0)
        self.assertIsNone(botcore.safe_pos_float("bad", None))

        self.assertEqual(botcore.safe_nonneg_float("0.0", -1.0), 0.0)
        self.assertEqual(botcore.safe_nonneg_float("15.2", -1.0), 15.2)
        self.assertEqual(botcore.safe_nonneg_float("-0.01", 1.0), 1.0)
        self.assertIsNone(botcore.safe_nonneg_float("invalid", None))

    def test_safe_int_and_pos_int(self):
        self.assertEqual(botcore.safe_int("42", 0), 42)
        self.assertEqual(botcore.safe_int(42.9, 0), 42)
        self.assertEqual(botcore.safe_int(True, 0), 0)
        self.assertEqual(botcore.safe_int(False, 0), 0)
        self.assertEqual(botcore.safe_int(None, 0), 0)
        self.assertEqual(botcore.safe_int(float("nan"), -1), -1)
        self.assertIsNone(botcore.safe_int("not_a_number", None))

        self.assertEqual(botcore.safe_pos_int("5", 1), 5)
        self.assertEqual(botcore.safe_pos_int("0", 1), 1)
        self.assertEqual(botcore.safe_pos_int("-3", 1), 1)
        self.assertEqual(botcore.safe_pos_int(True, 1), 1)
        self.assertIsNone(botcore.safe_pos_int("bad", None))

        large_id = (1 << 53) + 7
        self.assertEqual(botcore.safe_int(large_id, 0), large_id)
        self.assertEqual(botcore.safe_int(str(large_id), 0), large_id)
        self.assertEqual(botcore.safe_pos_int(str(large_id), None), large_id)
        self.assertEqual(botcore.exact_int(large_id, 0), large_id)
        self.assertEqual(botcore.exact_int(str(large_id), 0), large_id)
        self.assertEqual(botcore.exact_int("5.0", 0), 5)
        self.assertIsNone(botcore.exact_int("5.5", None))
        self.assertIsNone(botcore.exact_int(5.5, None))
        self.assertIsNone(botcore.exact_pos_int(0, None))
        self.assertEqual(botcore.exact_nonneg_int(0, None), 0)
        self.assertEqual(normalize_venue_name(SimpleNamespace(name="Kraken_Spot")), "kraken")
        self.assertIsNone(normalize_venue_name(SimpleNamespace(name=True), default=None))
        self.assertEqual(normalize_scalar_order_id(large_id), large_id)
        self.assertEqual(exact_int(large_id), large_id)
        self.assertEqual(exact_nonneg_int(large_id, default=None), large_id)

    def test_clamp_parse_ratio_validate_env_and_heartbeat_helpers(self):
        self.assertEqual(botcore.clamp_float(1.5, 0.0, 1.0, default=0.0), 1.0)
        self.assertEqual(botcore.clamp_float(-0.2, 0.0, 1.0, default=0.0), 0.0)
        self.assertEqual(botcore.clamp_float("0.42", 0.0, 1.0, default=0.0), 0.42)
        self.assertEqual(botcore.clamp_float("bad", 0.0, 1.0, default=0.25), 0.25)

        self.assertEqual(botcore.parse_ratio_or_pct("2.5"), 0.025)
        self.assertEqual(botcore.parse_ratio_or_pct("0.015"), 0.015)

        botcore.validate_required_env_keys(("A", "B"), env={"A": "1", "B": "2"}, label="TestMod")
        with self.assertRaisesRegex(ValueError, "Missing or empty mandatory TestMod settings: B"):
            botcore.validate_required_env_keys(("A", "B"), env={"A": "1", "B": "   "}, label="TestMod")

        hb_path = str(self.tmp / "sub" / "hb.heartbeat")
        ts = botcore.touch_heartbeat_file(hb_path, last_ts=0.0, force=True, now=123456.78)
        self.assertEqual(ts, 123456.78)
        self.assertTrue(Path(hb_path).exists())

    def test_unified_config_env_and_ini_parsers(self):
        self.assertEqual(botcore.parse_dotenv_line("export FOO = 'bar' # comment"), ("FOO", "bar"))
        self.assertIsNone(botcore.parse_dotenv_line("# comment only", strict=True))
        with self.assertRaises(ValueError):
            botcore.parse_dotenv_line("NO_EQUALS_SIGN", strict=True)
        with self.assertRaises(ValueError):
            botcore.parse_dotenv_line("=missing_key", strict=True)

        env_path = self.tmp / "sample.env"
        env_path.write_text(
            "export Alpha=true # inline\nBeta=12.5\nGamma='hello'\n",
            encoding="utf-8",
        )
        parsed_upper = botcore.parse_dotenv(env_path, upper_keys=True)
        self.assertEqual(parsed_upper, {"ALPHA": "true", "BETA": "12.5", "GAMMA": "hello"})

        parsed_lower_coerced = botcore.parse_dotenv(
            env_path, lower_keys=True, coerce_bools=True, coerce_floats=True
        )
        self.assertEqual(
            parsed_lower_coerced,
            {"alpha": True, "beta": 12.5, "gamma": "hello"},
        )

        ini_path = self.tmp / "sample.conf"
        ini_path.write_text("[sec]\nkey = val1 # inline\n", encoding="utf-8")
        cp1 = botcore.load_ini_config(ini_path)
        self.assertEqual(cp1.get("sec", "key"), "val1")
        cp2 = botcore.load_ini_config(ini_path)
        self.assertIs(cp1, cp2)

        ini_path.write_text("[sec]\nkey = val_updated_longer\n", encoding="utf-8")
        cp3 = botcore.load_ini_config(ini_path)
        self.assertEqual(cp3.get("sec", "key"), "val_updated_longer")
        self.assertIsNot(cp1, cp3)


class BoundNotifierTest(unittest.TestCase):
    def test_explicit_symbol_then_environment_priority_then_fallback(self):
        bound = alertnotifiers.bind_notify(
            ("SYMBOL_LABEL", "KRAKEN_PAIR"), "CRYPTO"
        )
        with patch.object(alertnotifiers, "notify") as shared, patch.dict(
            os.environ, {"SYMBOL_LABEL": "LABEL", "KRAKEN_PAIR": "PAIR"}, clear=False
        ):
            bound("title", "body", "source")
            self.assertEqual(shared.call_args.args[3], "LABEL")
            self.assertIsNone(shared.call_args.kwargs["email"])
            bound("title", "body", "source", symbol="EXPLICIT")
            self.assertEqual(shared.call_args.args[3], "EXPLICIT")

        with patch.object(alertnotifiers, "notify") as shared, patch.dict(
            os.environ, {}, clear=True
        ):
            bound("title", "body", "source")
            self.assertEqual(shared.call_args.args[3], "CRYPTO")


class NotificationIsolationTest(unittest.TestCase):
    def test_external_notification_kill_switch_blocks_all_delivery(self):
        with patch.dict(os.environ, {"DISABLE_EXTERNAL_NOTIFICATIONS": "true"}, clear=False), \
             patch.object(alertnotifiers.AlertNotifier, "send_phone_webhook_batch") as ntfy, \
             patch.object(alertnotifiers.AlertNotifier, "send_email_batch") as email:
            alertnotifiers.notify(
                "STOP-LOSS test", "paper event", "pytest", "TSTX",
                desktop=True, email=True,
            )
        ntfy.assert_not_called()
        email.assert_not_called()


class TestCachepaths(TempDirTestCase):
    def test_mptrade_cachedb_dir_override(self):
        with patch.dict(os.environ, {"MPTRADE_CACHEDB_DIR": "/custom/mptrade/cache"}, clear=False):
            self.assertEqual(get_cachedb_dir(), "/custom/mptrade/cache")
            path = cache_path("test.json")
            self.assertEqual(path.replace("\\", "/"), "/custom/mptrade/cache/test.json")

    def test_binance_cache_dir_fallback(self):
        env = dict(os.environ)
        env.pop("MPTRADE_CACHEDB_DIR", None)
        env["BINANCE_CACHE_DIR"] = "/custom/binance/cache"
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(get_cachedb_dir(), "/custom/binance/cache")
            path = cache_path("test.json")
            self.assertEqual(path.replace("\\", "/"), "/custom/binance/cache/test.json")

    def test_default_dir_ends_with_cachedb(self):
        env = dict(os.environ)
        env.pop("MPTRADE_CACHEDB_DIR", None)
        env.pop("BINANCE_CACHE_DIR", None)
        with patch.dict(os.environ, env, clear=True):
            d = get_cachedb_dir()
            self.assertTrue(d.replace("\\", "/").endswith("cachedb"))
            self.assertTrue(cache_path("test.json").replace("\\", "/").endswith("cachedb/test.json"))

    def test_preserves_absolute_paths(self):
        abs_path = os.path.abspath("already/absolute/file.json")
        self.assertEqual(cache_path(abs_path), abs_path)

    def test_empty_or_none(self):
        self.assertEqual(cache_path(""), "")
        self.assertIsNone(cache_path(None))

    def test_utils_cache_path_integration(self):
        with patch.dict(os.environ, {"MPTRADE_CACHEDB_DIR": "/tmp/custom_cache"}, clear=False):
            p = botcore.cache_path("my_cache.json")
            self.assertEqual(p.replace("\\", "/"), "/tmp/custom_cache/my_cache.json")

    def test_resolve_cache_subdomain_covers_all_thematic_domains_and_sidecars(self):
        cases = {
            "cache_current_price.json": "prices",
            "cache_24_price_BTCUSDC.json.meta": "prices",
            "cache_365_price_SOLUSDC.json.previous": "prices",
            "cache_sparse_price_TAOUSD.json": "prices",
            "cache_365_price_BTCUSDC.npz": "prices",
            "cache_short_trend.json": "trends",
            "cache_long_trend.json.lock": "trends",
            "cache_kalman_trend.json": "trends",
            "24trend": "trends",
            "orderbook_depth_BTCUSDC.json": "telemetry",
            "derivatives_telemetry_BTCUSDC.json": "telemetry",
            "whale_snapshot_ETHUSDC.json": "telemetry",
            "kinematic_impulse_signal.json": "telemetry",
            "fear_greed_index.json": "macro",
            "market_breadth_metrics.json": "macro",
            "news_feed_snapshot.json": "macro",
            "macro_lexicon_collect.json": "macro",
            "sentiment_eval.json": "macro",
            "geopolitical_eval.json": "macro",
            "cache_order.json": "account",
            "cache_order_binance.json": "account",
            "cache_trade_binance.jsonl": "account",
            "cache_orders_kraken.json": "account",
            "cache_trades_hyperliquid.json": "account",
            "cache_asset_value_t212.json": "account",
            "cache_balance_binance.json": "account",
            "cache_fee_schedule.json": "account",
            "cache_account_health.json": "account",
            "account_cache_health.json": "account",
            "binance_account_cache_health.json": "account",
            "order_retry_queue.json": "orders",
            "orders_active.json": "orders",
            "auto_order_intents_state.json": "orders",
            "autonomous_order_intents_state.json": "orders",
            "autonomous_trade_intents_state.json": "orders",
            "portfolio_positions_state.json": "portfolio",
            "nav_history_state.json": "portfolio",
            "venue_balances_state.json": "portfolio",
            "assetguardian_state_BTCUSDC.json": "bots",
            "mt_state.json": "bots",
            "rtrade_pairs_state.json": "bots",
            "trailing_state.json": "bots",
            "smart_stop_loss_state.json": "bots",
            "venue_fee_maintenance_state.json": "bots",
            "rtrade_BTCUSDC.heartbeat": "system/heartbeat",
            "auto_technical_repair.heartbeat": "system/heartbeat",
            "auto_technical_repair.heartbeat.previous": "system/heartbeat",
            "auto_repair_eval.json": "llm",
            "llm_quota_status.json": "llm",
            "llm_model_catalog.json": "llm",
            "ai_attribution_status.json": "llm",
            "llm_topic_threads.json": "llm",
            "fleet_health_status.json": "system",
            "dev_regression_status.json": "system",
            "notify_queue_state.json": "system",
            "notify_queue.json": "system",
            "price_watcher_state.json": "prices",
            "cache_watcher_all_price.cooldowns.json": "prices",
        }
        for filename, expected_domain in cases.items():
            self.assertEqual(
                resolve_cache_subdomain(filename),
                expected_domain,
                f"Expected {filename} -> {expected_domain}",
            )
        self.assertIsNone(resolve_cache_subdomain("unclassified_custom_file.json"))

    def test_organize_cachedb_subdomains_moves_files_and_cleans_staging(self):
        root = Path(self.tmp)
        (root / "cache_current_price.json").write_text('{"BTC": 100}', encoding="utf-8")
        (root / "cache_current_price.json.meta").write_text("{}", encoding="utf-8")
        (root / "cache_short_trend.json").write_text("{}", encoding="utf-8")
        (root / "fear_greed_index.json").write_text("{}", encoding="utf-8")
        (root / "rtrade_BTCUSDC.heartbeat").write_text("123", encoding="utf-8")
        (root / "system").mkdir(exist_ok=True)
        (root / "system" / "macro_analyzer.heartbeat").write_text("456", encoding="utf-8")
        (root / "orders").mkdir(exist_ok=True)
        (root / "orders" / "cache_order.json").write_text("{}", encoding="utf-8")
        (root / "orders" / "cache_trade.jsonl").write_text("", encoding="utf-8")
        stale_dir = root / ".cache_24_price_BTCUSDC.json.previous.abcd123"
        stale_dir.mkdir()
        (stale_dir / "staged.tmp").write_text("old", encoding="utf-8")

        moved = organize_cachedb_subdomains(self.tmp, remove_stale_staging=True)
        self.assertEqual(
            sorted(moved["prices"]),
            ["cache_current_price.json", "cache_current_price.json.meta"],
        )
        self.assertEqual(moved["trends"], ["cache_short_trend.json"])
        self.assertEqual(moved["macro"], ["fear_greed_index.json"])
        self.assertEqual(
            sorted(moved["account"]),
            ["cache_order_filled_binance.json", "cache_trade_binance.jsonl"],
        )
        self.assertEqual(
            sorted(moved["system/heartbeat"]),
            ["macro_analyzer.heartbeat", "rtrade_BTCUSDC.heartbeat"],
        )
        self.assertFalse(stale_dir.exists())
        self.assertTrue((root / "prices" / "cache_current_price.json").exists())
        self.assertTrue((root / "trends" / "cache_short_trend.json").exists())
        self.assertTrue((root / "macro" / "fear_greed_index.json").exists())
        self.assertTrue((root / "account" / "cache_order_filled_binance.json").exists())
        self.assertTrue((root / "account" / "cache_trade_binance.jsonl").exists())
        self.assertFalse((root / "orders" / "cache_order.json").exists())
        self.assertFalse((root / "orders" / "cache_trade.jsonl").exists())
        self.assertTrue((root / "system" / "heartbeat" / "rtrade_BTCUSDC.heartbeat").exists())
        self.assertTrue((root / "system" / "heartbeat" / "macro_analyzer.heartbeat").exists())
        self.assertFalse((root / "system" / "macro_analyzer.heartbeat").exists())

        resolved = resolve_cachedb_filepath(os.path.join(self.tmp, "cache_current_price.json"))
        self.assertEqual(
            Path(resolved),
            root / "prices" / "cache_current_price.json",
        )
        with patch.dict(os.environ, {"MPTRADE_CACHEDB_DIR": self.tmp}, clear=False):
            self.assertEqual(
                Path(cache_path("orderbook_depth_BTCUSDC.json")),
                root / "telemetry" / "orderbook_depth_BTCUSDC.json",
            )

    def test_organize_cachedb_subdomains_and_resolve_statedb_zero_split_brain(self):
        """Pre-cutover (no statedb/) runtime resolvers must match organize_cachedb_subdomains() 1:1."""
        from cachepaths import resolve_statedb_filepath

        ws = Path(self.tmp) / "ws"
        cdb = ws / "cachedb"
        for sub in ("state", "system", "orders"):
            (cdb / sub).mkdir(parents=True, exist_ok=True)
        seeded = [
            ("state", "nav_history_state.json", "portfolio", "nav_history_state.json"),
            ("state", "portfolio_positions_state.json", "portfolio", "portfolio_positions_state.json"),
            ("state", "venue_balances_state.json", "portfolio", "venue_balances_state.json"),
            ("state", "assetguardian_state.json", "bots", "assetguardian_state.json"),
            ("state", "mt_state.json", "bots", "mt_state.json"),
            ("state", "trailing_state.json", "bots", "trailing_state.json"),
            ("state", "smart_stop_loss_state.json", "bots", "smart_stop_loss_state.json"),
            ("state", "rtrade_pairs_state.json", "bots", "rtrade_pairs_state.json"),
            ("state", "venue_fee_maintenance_state.json", "bots", "venue_fee_maintenance_state.json"),
            ("state", "autonomous_trade_intents_state.json", "orders", "auto_order_intents_state.json"),
            ("orders", "orders_active.json", "orders", "orders_active.json"),
            ("orders", "order_retry_queue.jsonl", "orders", "order_retry_queue.jsonl"),
            ("orders", "cache_balance_binance.json", "account", "cache_balance_binance.json"),
            ("orders", "cache_account_health.json", "account", "cache_account_health.json"),
            ("system", "llm_topic_threads.json", "llm", "llm_topic_threads.json"),
            ("system", "notify_queue.json", "system", "notify_queue_state.json"),
        ]
        for old_sub, old_fn, _, _ in seeded:
            (cdb / old_sub / old_fn).write_text("{}", encoding="utf-8")

        organize_cachedb_subdomains(str(cdb), remove_stale_staging=True)
        self.assertFalse((cdb / "state").exists())

        for _, _, exp_sub, exp_fn in seeded:
            expected = cdb / exp_sub / exp_fn
            self.assertTrue(expected.is_file(), f"missing moved file {expected}")
            # Existing file resolves identically via both resolvers
            self.assertEqual(Path(str(resolve_statedb_filepath(str(cdb / exp_fn)))), expected)
            self.assertEqual(Path(str(resolve_cachedb_filepath(str(cdb / exp_fn)))), expected)
            # Newly created file (when removed) also resolves to the exact same subdomain directory
            expected.unlink()
            self.assertEqual(Path(str(resolve_statedb_filepath(str(cdb / exp_fn)))), expected)
            expected.write_text("{}", encoding="utf-8")

        # Pure legacy layout (cachedb/state & cachedb/system ONLY, without portfolio/bots/llm dirs) still resolves cleanly
        ws_leg = Path(self.tmp) / "ws_legacy"
        cdb_leg = ws_leg / "cachedb"
        (cdb_leg / "state").mkdir(parents=True)
        (cdb_leg / "system").mkdir(parents=True)
        (cdb_leg / "state" / "nav_history_state.json").write_text("{}", encoding="utf-8")
        (cdb_leg / "state" / "trailing_state.json").write_text("{}", encoding="utf-8")
        (cdb_leg / "system" / "llm_topic_threads.json").write_text("{}", encoding="utf-8")
        self.assertEqual(
            Path(str(resolve_statedb_filepath(str(cdb_leg / "nav_history_state.json")))),
            cdb_leg / "state" / "nav_history_state.json",
        )
        self.assertEqual(
            Path(str(resolve_statedb_filepath(str(cdb_leg / "trailing_state.json")))),
            cdb_leg / "state" / "trailing_state.json",
        )
        self.assertEqual(
            Path(str(resolve_statedb_filepath(str(cdb_leg / "llm_topic_threads.json")))),
            cdb_leg / "system" / "llm_topic_threads.json",
        )


def test_env_stack_preserves_process_secret_and_versioned_precedence(tmp_path, monkeypatch):
    env_file = tmp_path / "profile.env"
    config_file = tmp_path / "config.env"
    env_file.write_text(
        "STACK_SHARED=secret-file\nSTACK_SECRET_ONLY=secret\n",
        encoding="utf-8",
    )
    config_file.write_text(
        "STACK_SHARED=versioned\nSTACK_CONFIG_ONLY=config\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STACK_SHARED", "process")
    monkeypatch.delenv("STACK_SECRET_ONLY", raising=False)
    monkeypatch.delenv("STACK_CONFIG_ONLY", raising=False)

    load_env_stack(str(env_file))

    assert os.environ["STACK_SHARED"] == "process"
    assert os.environ["STACK_SECRET_ONLY"] == "secret"
    assert os.environ["STACK_CONFIG_ONLY"] == "config"


def test_env_stack_resolves_config_next_to_selected_env_file(tmp_path, monkeypatch):
    nested = tmp_path / "venue"
    nested.mkdir()
    env_file = nested / ".env"
    env_file.write_text("", encoding="utf-8")
    (nested / "runtime.env").write_text("STACK_ADJACENT=yes\n", encoding="utf-8")
    monkeypatch.delenv("STACK_ADJACENT", raising=False)

    load_env_stack(str(env_file), "runtime.env")

    assert os.environ["STACK_ADJACENT"] == "yes"


def test_venue_env_stack_overrides_root_config_env(tmp_path, monkeypatch):
    root_cfg = tmp_path / "root_config.env"
    root_cfg.write_text("VENUE_FALLBACK=root_val\nVENUE_ROOT_ONLY=root_only\n", encoding="utf-8")
    monkeypatch.setattr(botcore, "_ROOT_CONFIG_PATH", str(root_cfg.resolve()))
    monkeypatch.delenv("VENUE_FALLBACK", raising=False)
    monkeypatch.delenv("VENUE_ROOT_ONLY", raising=False)
    monkeypatch.delenv("VENUE_CFG_ONLY", raising=False)

    botcore.load_dotenv(str(root_cfg))
    assert os.environ["VENUE_FALLBACK"] == "root_val"
    assert os.environ["VENUE_ROOT_ONLY"] == "root_only"

    venue_dir = tmp_path / "venue"
    venue_dir.mkdir()
    venue_cfg = venue_dir / "config.env"
    venue_cfg.write_text("VENUE_FALLBACK=venue_val\nVENUE_CFG_ONLY=venue_only\n", encoding="utf-8")
    venue_env = venue_dir / ".env"
    venue_env.write_text("", encoding="utf-8")

    load_env_stack(str(venue_env))

    assert os.environ["VENUE_FALLBACK"] == "venue_val"
    assert os.environ["VENUE_CFG_ONLY"] == "venue_only"
    assert os.environ["VENUE_ROOT_ONLY"] == "root_only"


def test_root_config_defines_no_venue_key():
    from cachepaths import VENUE_CAPABILITIES
    root_dir = str(ROOT)
    root_keys = set(botcore.parse_dotenv(os.path.join(root_dir, "config.env")))
    for venue, caps in VENUE_CAPABILITIES.items():
        for fname in (caps.provider_config_filename, caps.bot_config_filename):
            if not fname:
                continue
            fpath = os.path.join(root_dir, caps.code_dir, fname)
            venue_keys = set(botcore.parse_dotenv(fpath))
            assert sorted(root_keys & venue_keys) == [], f"Conflict for {venue}/{fname}"


def test_venue_strategy_survives_root_config_loaded_first():
    root_dir = str(ROOT)
    for venue, cfg_name in (("kraken", "kraken_bot.conf"), ("hyperliquid", "hl_bot.conf")):
        venue_cfg = botcore.parse_dotenv(os.path.join(root_dir, venue, cfg_name))
        with patch.dict(os.environ, {}, clear=True):
            botcore.load_dotenv(os.path.join(root_dir, "config.env"))
            botcore.load_env_stack(os.path.join(root_dir, venue, ".env.absent-for-test"))
            for key in ("STRAT_EXECUTE", "STRAT_TAKEPROFIT_PCT", "STRAT_DCA_DROP_PCT"):
                if key in venue_cfg:
                    assert os.environ.get(key) == venue_cfg[key], f"{key} in {venue}"


def test_versioned_dev_profile_has_every_required_field():
    profile = parse_dotenv(str(RUNNERS / "dev_backtest.env"))
    required = {
        "DEV_HOST", "DEV_PORT", "DEV_USER", "DEV_PATH",
        "DEV_CODE_BRANCH", "BACKTEST_PROPOSALS_BRANCH",
    }
    assert required <= profile.keys()
    assert all(profile[key].strip() for key in required)


def test_shell_profile_loader_exports_the_versioned_values():
    env = dict(os.environ, RUNNER_DIR=str(RUNNERS))
    result = subprocess.run(
        ["bash", "-c", "source offline/runners/load_dev_backtest_env.sh; "
         "printf '%s|%s|%s' \"$DEV_HOST\" \"$DEV_CODE_BRANCH\" "
         "\"$BACKTEST_PROPOSALS_BRANCH\""],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True,
    )
    profile = parse_dotenv(str(RUNNERS / "dev_backtest.env"))
    assert result.stdout == "|".join([
        profile["DEV_HOST"], profile["DEV_CODE_BRANCH"],
        profile["BACKTEST_PROPOSALS_BRANCH"],
    ])


def test_kraken_cache_uses_complete_dedicated_pair():
    pair = kraken_credentials("cache", values={
        "KRAKEN_API_KEY_CACHE": "cache-key",
        "KRAKEN_API_SECRET_CACHE": "cache-secret",
        "KRAKEN_API_KEY_BOT": "bot-key",
        "KRAKEN_API_SECRET_BOT": "bot-secret",
    })
    assert (pair.key, pair.secret, pair.profile) == (
        "cache-key", "cache-secret", "Kraken CACHE",
    )


def test_kraken_cache_fallback_is_an_explicit_complete_pair():
    pair = kraken_credentials("cache", values={
        "KRAKEN_API_KEY_BOT": "bot-key",
        "KRAKEN_API_SECRET_BOT": "bot-secret",
    })
    assert pair.profile == "Kraken BOT fallback"


def test_partial_primary_profile_does_not_hide_behind_fallback():
    with pytest.raises(CredentialConfigurationError, match="CACHE"):
        kraken_credentials("cache", values={
            "KRAKEN_API_KEY_CACHE": "partial",
            "KRAKEN_API_KEY_BOT": "bot-key",
            "KRAKEN_API_SECRET_BOT": "bot-secret",
        })


def test_fleet_never_mixes_key_and_secret_from_different_profiles():
    with pytest.raises(CredentialConfigurationError, match="primary"):
        kraken_credentials("fleet", values={
            "KRAKEN_API_KEY": "primary-key",
            "KRAKEN_API_SECRET_SPARE": "spare-secret",
            "KRAKEN_API_KEY_BOT": "bot-key",
            "KRAKEN_API_SECRET_BOT": "bot-secret",
        })


def test_t212_requires_both_halves():
    with pytest.raises(CredentialConfigurationError, match="T212"):
        t212_credentials(values={"T212_API_KEY": "key-only"})


def test_monitororder_ttl_and_ordered_id_set():
    # Custom TTL parsing
    ttl = monitororder.resolve_effective_order_ttl("123", "client_456", custom_ttl_map={"123": "300"})
    assert ttl == 300.0
    ttl_invalid = monitororder.resolve_effective_order_ttl("123", "client_456", custom_ttl_map={"123": -10})
    assert ttl_invalid == monitororder.DEFAULT_ORDER_TTL_SEC

    # OrderedIdSet trim
    s = monitororder.OrderedIdSet()
    for i in range(10):
        s.add(str(i))
    assert len(s) == 10
    s.trim(5)
    assert len(s) == 5
    assert list(s) == ["5", "6", "7", "8", "9"]


def test_kraken_cache_touch_ws_fetchtimes():
    pairs = KrakenProvider.resolve_cache_daemon_config()["pairs"]
    covered = pairs[0]
    cache = {"items": {covered: [], "TAOUSDC": []}, "fetchtime": {"TAOUSDC": 12345}}
    CacheTradeManager.touch_venue_ws_fetchtimes_in_dict(cache, now_ms=1700000000, symbols=pairs, create_missing=True)
    assert cache["fetchtime"][covered] == 1700000000
    assert cache["fetchtime"]["TAOUSDC"] == 12345
    CacheTradeManager.touch_venue_ws_fetchtimes_in_dict(cache, now_ms="invalid", symbols=pairs, create_missing=True)
    assert cache["fetchtime"][covered] > 0
    assert cache["fetchtime"]["TAOUSDC"] == 12345


def test_autonomous_intent_gateway_extract_price():
    assert extract_current_price_item(100.5) == 100.5
    assert extract_current_price_item({"price": "101.2"}) == 101.2
    assert extract_current_price_item({"c": 102.3}) == 102.3
    assert extract_current_price_item([[1, 103.4]]) == 103.4
    assert extract_current_price_item([104.5]) == 104.5
    assert extract_current_price_item(None) is None
    assert extract_current_price_item(True) is None
    assert extract_current_price_item(-5.0) is None


def test_price_analysis_parse_strict_int():
    assert require_int(5, error_msg="not integral") == 5
    assert require_int(5.0, error_msg="not integral") == 5
    assert require_int("5.0", error_msg="not integral") == 5
    with pytest.raises(ValueError, match="not integral"):
        require_int(3.5, error_msg="not integral")
    with pytest.raises(ValueError, match="not integral"):
        require_int(None, error_msg="not integral")
    with pytest.raises(ValueError, match="not integral"):
        require_int(True, error_msg="not integral")


def test_execution_audit_json_safe_value():
    assert _json_safe_value(Decimal("123.45")) == 123.45
    assert _json_safe_value(Decimal("nan")) is None
    assert _json_safe_value(float("inf")) is None
    assert _json_safe_value({"a": Decimal("10.0"), "b": [1, 2.5]}) == {"a": 10.0, "b": [1, 2.5]}
    assert _parse_cache_max() >= 100


def test_iteration186_load_local_module_should_wait_short_trend_and_strip_owner_tags(tmp_path):
    # 1. strip_owner_tags cleans bracketed and parenthesized bot attribution tags
    assert strip_owner_tags("[TRADEALL] BUY BTCUSDC") == " BUY BTCUSDC"
    assert strip_owner_tags("(MANUAL) SELL ETHUSDC") == " SELL ETHUSDC"
    assert strip_owner_tags("[ASSETGUARDIAN] REENTRY") == " REENTRY"
    assert strip_owner_tags(None) == ""
    assert strip_owner_tags(True) == ""

    # 2. vwap_or_fallback computes weighted average or safely falls back
    assert vwap_or_fallback(100.0, 2.0, 45.0) == pytest.approx(50.0)
    assert vwap_or_fallback(0.0, 2.0, 45.0) == pytest.approx(45.0)
    assert vwap_or_fallback(100.0, 0.0, 45.0) == pytest.approx(45.0)
    assert vwap_or_fallback(None, None, 45.0) == pytest.approx(45.0)
    assert vwap_or_fallback("nan", 2.0, "bad") == pytest.approx(0.0)

    # 3. should_wait_short_trend evaluates short trend deferral
    assert should_wait_short_trend(SimpleNamespace(should_wait=lambda side, symbol, **kw: True), "SELL", "BTCUSDC") is True
    assert should_wait_short_trend(SimpleNamespace(should_wait=lambda side, symbol, **kw: False), "SELL", "BTCUSDC") is False

    # 4. load_local_module supports custom module_key and register=False, and ensure_local_module_priority evicts foreign modules
    mod_dir = tmp_path / "venue_mod"
    mod_dir.mkdir()
    (mod_dir / "sample_local.py").write_text("VALUE = 42\n", encoding="utf-8")
    mod = load_local_module(str(mod_dir), "sample_local", module_key="custom_sample_local", register=False)
    assert mod.VALUE == 42
    assert "custom_sample_local" not in sys.modules

    foreign_mod = type(sys)("sample_local")
    foreign_mod.__file__ = str(tmp_path / "other_dir" / "sample_local.py")
    sys.modules["sample_local"] = foreign_mod
    orig_sys_path = list(sys.path)
    try:
        ensure_local_module_priority(str(mod_dir), "sample_local")
        assert "sample_local" not in sys.modules
        assert sys.path[0] == os.path.abspath(str(mod_dir))
    finally:
        sys.path[:] = orig_sys_path


def test_shared_intelligence_and_agent_primitives_promoted_to_core():
    assert botcore.obj_float({"x": "12.5"}, "x") == pytest.approx(12.5)
    assert botcore.clean_json_value({"a": float("nan"), "b": [1.5, float("inf")]}) == {"a": None, "b": [1.5, None]}
    assert botcore.safe_thresh("75.4", 50) == 75
    assert botcore.safe_thresh("150", 50) == 50
    assert botcore.clean_scale("65%", default=1.0, allow_percent=True) == pytest.approx(0.65)
    assert botcore.clean_scale(50, default=1.0, allow_percent=True) == pytest.approx(0.5)
    assert botcore.resolve_now_ts(1700000000.0) == pytest.approx(1700000000.0)
    assert botcore.is_cache_fresh(100.0, 110.0, 30.0) is True
    assert botcore.is_cache_fresh(100.0, 110.0, 30.0, force_refresh=True) is False
    assert botcore.is_interval_due(150.0, 100.0, 30.0) is True
    assert botcore.is_interval_due(110.0, 100.0, 30.0) is False
    cd = {}
    assert botcore.check_cooldown_gate(cd, "k", 100.0, cooldown_sec=60.0) is True
    assert botcore.check_cooldown_gate(cd, "k", 120.0, cooldown_sec=60.0) is False
    assert botcore.split_csv(" a, b , a\nc ", upper=True) == ("A", "B", "C")
    assert botcore.parse_symbol_list("btcusdc, ethusdc") == ["BTCUSDC", "ETHUSDC"]
    assert clean_symbol_key("tao/usd-perp_1") == "TAOUSDPERP1"
    assert botcore.resolve_order_notional(None, 250.0, 3.0) == pytest.approx(750.0)
    assert botcore.resolve_order_notional(800.0, 250.0, 3.0) == pytest.approx(800.0)


def test_unified_heartbeat_api_and_cached_http_collector(tmp_path):
    hb_path = tmp_path / "rtrade_BTCUSDC.heartbeat"
    ts = botcore.touch_heartbeat_file(
        str(hb_path),
        last_ts=0.0,
        force=True,
        now=1700000100.0,
        status={"ts": 1700000100.0, "cycle": 1},
        symbols=["BTCUSDC"],
        intervals={"loop": 5},
    )
    assert ts == pytest.approx(1700000100.0)
    payload = json.loads(hb_path.read_text(encoding="utf-8"))
    assert payload["status"] == "alive"
    assert payload["ts"] == pytest.approx(1700000100.0)
    assert payload["last_run"] == {"ts": 1700000100.0, "cycle": 1}
    assert payload["symbols"] == ["BTCUSDC"]
    assert payload["intervals"] == {"loop": 5}
    assert isinstance(payload["pid"], int)

    mtime = os.path.getmtime(str(hb_path))
    is_fresh, age_sec, max_stale_duration, stale_file = botcore.evaluate_heartbeat_files_freshness(
        [str(hb_path)], stale_threshold_s=60.0, now_ts=mtime + 20.0
    )
    assert is_fresh is True
    assert age_sec == pytest.approx(20.0)
    assert max_stale_duration == pytest.approx(0.0)
    assert stale_file == ""

    runner = SimpleNamespace(last_step_ts=0.0, calls=0)

    def _step(x):
        runner.calls += x
        return {"count": runner.calls}

    runner._step = _step
    res = {}
    ran = run_scheduled_step(
        runner,
        current_ts=100.0,
        ts_attr="last_step_ts",
        interval_sec=30.0,
        fn=runner._step,
        fn_args=(2,),
        results=res,
        result_key="step",
    )
    assert ran is True
    assert runner.last_step_ts == pytest.approx(100.0)
    assert runner.calls == 2
    assert res["step"] is True
    assert run_scheduled_step(
        runner,
        current_ts=110.0,
        ts_attr="last_step_ts",
        interval_sec=30.0,
        fn=runner._step,
        fn_args=(2,),
        results=res,
        result_key="step",
    ) is False

    collector = DummyCachedHttpJsonCollector(
        60.0,
        60.0,
        "https://example.test/api",
        lambda: "https://example.test/api",
        parse_fn=lambda data, now: {"value": data.get("v", 0), "ts": now} if isinstance(data, dict) else None,
    )
    with patch.object(mss, "fetch_public_json", return_value={"v": 42}) as mock_fetch:
        first = collector.fetch(now_ts=1000.0)
        second = collector.fetch(now_ts=1020.0)
        assert first == {"value": 42, "ts": 1000.0}
        assert second == {"value": 42, "ts": 1000.0}
        assert mock_fetch.call_count == 1


def test_load_local_module_thread_safe_concurrent_execution(tmp_path):
    mod_path = tmp_path / "slow_venue_client.py"
    mod_path.write_text(
        "import time\n"
        "time.sleep(0.05)\n"
        "class VenueClient:\n"
        "    READY = True\n",
        encoding="utf-8",
    )
    sys.modules.pop("slow_venue_client", None)
    barrier = threading.Barrier(6)
    results = []
    errors = []

    def _worker():
        try:
            barrier.wait(timeout=2.0)
            mod = botcore.load_local_module(str(tmp_path), "slow_venue_client")
            results.append(mod.VenueClient.READY)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)
    sys.modules.pop("slow_venue_client", None)
    assert errors == []
    assert results == [True] * 6


def test_canonical_package1_unified_primitives():
    # 1. strict_ascii_int
    assert botcore.strict_ascii_int(42, min_value=1) == 42
    assert botcore.strict_ascii_int(" 123 ", min_value=1) == 123
    assert botcore.strict_ascii_int("123.0", allow_float_str=False) is None
    assert botcore.strict_ascii_int("123.0", allow_float_str=True) == 123
    assert botcore.strict_ascii_int("١٢٣", default=None) is None  # non-ASCII digits rejected
    assert botcore.strict_ascii_int(True, default=None) is None
    assert botcore.strict_ascii_int(0, min_value=1) is None

    # 2. normalize_epoch_sec & resolve_now_ts
    assert botcore.normalize_epoch_sec(1_700_000_000_000) == pytest.approx(1_700_000_000.0)
    assert botcore.normalize_epoch_sec(1_700_000_000.5) == pytest.approx(1_700_000_000.5)
    assert botcore.normalize_epoch_sec(0, allow_zero=False) is None
    assert botcore.normalize_epoch_sec(0, allow_zero=True) == 0.0
    assert botcore.normalize_epoch_sec("2026-01-01T00:00:00Z", allow_iso=True) == pytest.approx(1767225600.0)
    assert botcore.resolve_now_ts(1_700_000_000_000) == pytest.approx(1_700_000_000.0)

    # 3. resolve_patched_attr
    default_fn = lambda: "default"
    patched_fn = lambda: "patched"
    dummy_mod = types.ModuleType("_dummy_patch_target")
    dummy_mod.fn = patched_fn
    sys.modules["_dummy_patch_target"] = dummy_mod
    try:
        resolved = botcore.resolve_patched_attr(
            "fn",
            default_fn,
            local_val=default_fn,
            modules=("_dummy_patch_target",),
            require_callable=True,
        )
        assert resolved is patched_fn
    finally:
        sys.modules.pop("_dummy_patch_target", None)

    # 4. lookup_symbol_cache_items superset modes
    wrapped = {"items": {"BTCUSDT": [[1000, 50000.0]], "TAOUSD": {"median_d": 3.5}}}
    assert lookup_symbol_cache_items(wrapped, "BTCUSDC", require_list=True, unwrap_items=True) == [[1000, 50000.0]]
    assert lookup_symbol_cache_items(wrapped, "TAOUSDC", require_dict=True, unwrap_items=True) == {"median_d": 3.5}
    single_wrapped = {"items": {"HYPEUSD": [[1000, 25.0]]}}
    assert lookup_symbol_cache_items(
        single_wrapped,
        "HYPE",
        allow_base_fallback=False,
        single_item_quote_fallback=True,
        require_list=True,
        unwrap_items=True,
    ) == [[1000, 25.0]]

    # 5. Wave 2 primitives: require_*, clean_json_value, normalize_trend_direction, sanitizers, lru, order_id, cache root
    assert botcore.require_finite_float("3.5", "x") == 3.5
    assert botcore.require_pos_float("2.0", "x", min_value=1.5) == 2.0
    assert botcore.require_int("7", "n", min_value=1) == 7
    with pytest.raises(ValueError, match="x must be finite and positive"):
        botcore.require_pos_float(0.0, "x")
    with pytest.raises(ValueError, match="invalid count"):
        botcore.require_int(0, "count", min_value=1)

    cleaned_no_str = botcore.clean_json_value({1: [float("nan"), (2.5,)]}, stringify_keys=False)
    assert cleaned_no_str == {1: [None, [2.5]]}

    assert botcore.normalize_trend_direction("BULLISH", preserve_bull_bear=False) == "up"
    assert botcore.normalize_trend_direction("BULLISH", preserve_bull_bear=True) == "bull"
    assert botcore.normalize_trend_direction("up", preserve_bull_bear=True) == "up"
    assert botcore.normalize_trend_direction("short", allow_long_short=True) == "down"
    assert botcore.normalize_trend_direction("short", default="neutral", allow_long_short=False) == "neutral"

    assert botcore.sanitize_pipe_field("a|b\r\nc") == "a/b  c"
    assert botcore.sanitize_identifier("..my/id$1..", strip_chars="._") == "my_id_1"
    assert botcore.sanitize_identifier("a.b", allow_dots_hyphens=False) == "a_b"
    assert botcore.normalize_class_name(OrderedDict) == "OrderedDict"
    assert botcore.normalize_class_name("  MyCache ") == "MyCache"

    lru = OrderedDict()
    botcore.lru_dict_put(lru, "a", 1, 2)
    botcore.lru_dict_put(lru, "b", 2, 2)
    botcore.lru_dict_put(lru, "a", 10, 2)
    botcore.lru_dict_put(lru, "c", 3, 2)
    assert list(lru.items()) == [("a", 10), ("c", 3)]

    assert clean_order_id_str(None) == ""
    assert clean_order_id_str(" 12345.0 ") == "12345"
    assert normalize_scalar_order_id(42.0) == 42
    assert normalize_scalar_order_id("ABC-1") == "ABC-1"
    assert parse_ohlc_interval_minutes("5m", str_to_min={}, allow_unit_multiplier=True, require_unit_suffix=True) == 5
    assert cachedb_root_for_file("/tmp/cachedb/trends/cache_trend.json") == "/tmp/cachedb"
    assert cachedb_root_for_file("/tmp/cachedb/system/heartbeat/hb.json") == "/tmp/cachedb"

    saved_botcore_dict = dict(botcore.__dict__)
    try:
        pre_reload_resolve = botcore.resolve_patched_attr
        pre_unset = botcore._UNSET
        importlib.reload(botcore)
        assert botcore._UNSET is pre_unset
        assert pre_reload_resolve("NONEXISTENT_ATTR", 42, modules=("botcore",)) == 42
    finally:
        botcore.__dict__.update(saved_botcore_dict)
        botcore._sync_reexport_modules()


class HttpResilienceTest(unittest.TestCase):
    def _retry(self, **kw):

        session = requests.Session()
        self.assertTrue(mount_connect_retry(session, **kw))
        return session.get_adapter("https://api.example.com").max_retries

    def test_connect_only_is_the_default_and_never_retries_read_or_status(self):
        retry = self._retry()
        self.assertEqual(retry.connect, 3)
        self.assertEqual(retry.read, 0)
        self.assertEqual(retry.status, 0)

    def test_both_schemes_share_the_mounted_adapter(self):

        session = requests.Session()
        mount_connect_retry(session)
        self.assertIs(session.get_adapter("https://x").max_retries,
                      session.get_adapter("http://x").max_retries)

    def test_idempotent_profile_adds_read_and_status_but_excludes_post(self):
        retry = self._retry(attempts=3, backoff=1.0, read=3,
                            status_forcelist=[429, 502, 503, 504], raise_on_status=True)
        self.assertEqual(retry.connect, 3)
        self.assertEqual(retry.read, 3)
        self.assertEqual(sorted(retry.status_forcelist), [429, 502, 503, 504])
        self.assertTrue(retry.raise_on_status)
        allowed = (getattr(retry, "allowed_methods", None)
                   or getattr(retry, "method_whitelist", None))
        self.assertIsNotNone(allowed, "urllib3 Retry should expose an idempotent set")
        self.assertNotIn("POST", {str(m).upper() for m in allowed})

    def test_best_effort_returns_false_without_raising(self):
        bad_sess = SimpleNamespace(mount=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("cannot mount")))
        self.assertFalse(mount_connect_retry(bad_sess))


# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def test_botcore_diff_percent_are_close_reject_bool_and_nan_iter47_s1():
    """[ITER47 #1] botcore: diff_percent, are_close reject bool and NaN."""
    # 1. botcore: diff_percent, are_close reject bool and NaN
    assert math.isnan(botcore.diff_percent(1.0, True))
    assert math.isnan(botcore.diff_percent(float("nan"), 100.0))
    assert botcore.are_close(1.0, True, 0.05) is False
    assert botcore.are_close(100.0, 100.0, float("nan")) is False
    assert botcore.are_close(100.0, 100.0, True) is False
    assert botcore.are_close(100.0, 100.04, 0.05) is True

def test_credentials_resolve_credential_pair_rejects_boolean_values_instead_of_stringifying_iter63_s2():
    """[ITER63 #2] credentials.resolve_credential_pair rejects boolean values instead of stringifying True -> 'True'."""
    # 2. credentials.resolve_credential_pair rejects boolean values instead of stringifying True -> "True"
    with pytest.raises(CredentialProfileMissingError):
        resolve_credential_pair(
            (("Test", "K", "S"),),
            values={"K": True, "S": True},
        )

def test_safe_float_is_us_rth_open_handle_overflowerror_booleans_and_out_of_iter65_s2():
    """[ITER65 #2] safe_float & is_us_rth_open handle OverflowError, booleans, and out-of-range timestamps."""
    # 2. safe_float & is_us_rth_open handle OverflowError, booleans, and out-of-range timestamps
    assert safe_float(10**400, 12.5) == 12.5
    assert isinstance(is_us_rth_open(True), bool)
    assert isinstance(is_us_rth_open(float("inf")), bool)
    assert isinstance(is_us_rth_open(1e20), bool)

def test_utils_gaussian_weights_from_idx_handles_overflowerror_and_clamps_huge_t_iter71_s5():
    """[ITER71 #5] botcore.gaussian_weights_from_idx handles OverflowError and clamps huge T."""
    t_arr, w_arr = botcore.gaussian_weights_from_idx(10**400, 0)
    assert len(t_arr) == 0 and len(w_arr) == 0

def test_config__parse_bool_flag_handles_nan_inf_and_unrecognized_strings_iter81_s3():
    """[ITER81 #3] config._parse_bool_flag handles NaN/Inf and unrecognized strings by falling back to default."""
    # 3. config._parse_bool_flag handles NaN/Inf and unrecognized strings by falling back to default
    assert botcore._parse_bool_flag(float("nan"), default=False) is False
    assert botcore._parse_bool_flag(float("nan"), default=True) is True
    assert botcore._parse_bool_flag("unknown_token", default=True) is True
    assert botcore._parse_bool_flag("unknown_token", default=False) is False

def test_jsonstatestore_rejects_non_dict_loaded_payloads_even_if_iter84_s2(monkeypatch, tmp_path):
    """[ITER84 #2] JsonStateStore rejects non-dict loaded payloads even if load_json_state returns a list of pairs."""
    # 2. JsonStateStore rejects non-dict loaded payloads even if load_json_state returns a list of pairs
    monkeypatch.setattr("strategies.state_store.load_json_state", lambda *a, **k: [["cycle", 99]])
    store = JsonStateStore(
        str(tmp_path / "state.json"),
        lambda: {"cycle": 1, "qty": 0.0},
        label="test",
        logger=lambda _: None,
        fail_closed=True,
    )
    with pytest.raises(StatePersistenceError):
        store.load()

def test_http_resilience_mount_connect_retry_rejects_boolean_negative_and_non_finite_iter84_s4():
    """[ITER84 #4] http_resilience.mount_connect_retry rejects boolean, negative, and non-finite retry parameters."""
    # 4. http_resilience.mount_connect_retry rejects boolean, negative, and non-finite retry parameters
    sess = requests.Session()
    assert mount_connect_retry(sess, attempts=False) is False
    assert mount_connect_retry(sess, attempts=-1) is False
    assert mount_connect_retry(sess, backoff=float("nan")) is False
    assert mount_connect_retry(sess, attempts=2, backoff=0.2) is True

def test_botcore__dotenv_pairs_strips_trailing_inline_comments_after_quoted_iter89_s2(tmp_path):
    """[ITER89 #2] botcore._dotenv_pairs strips trailing inline comments after quoted values while preserving # inside quotes."""
    # 2. botcore._dotenv_pairs strips trailing inline comments after quoted values while preserving # inside quotes
    env_file = tmp_path / "test.env"
    env_file.write_text(
        'A="val_a" # trailing comment\n'
        "B='val#b' # another comment\n"
        'C="val#c"\n',
        encoding="utf-8",
    )
    parsed = botcore.parse_dotenv(str(env_file))
    assert parsed == {"A": "val_a", "B": "val#b", "C": "val#c"}

def test_credentials_kraken_credentials_normalizes_role_case_whitespace_and_rejects_iter89_s3():
    """[ITER89 #3] credentials.kraken_credentials normalizes role case/whitespace and rejects boolean role."""
    # 3. credentials.kraken_credentials normalizes role case/whitespace and rejects boolean role
    pair = kraken_credentials(
        " BOT ",
        values={"KRAKEN_API_KEY_BOT": "k1", "KRAKEN_API_SECRET_BOT": "s1"},
    )
    assert pair.key == "k1"
    with pytest.raises(ValueError, match="Unknown Kraken credential role"):
        kraken_credentials(True, values={})

def test_botcore_http_request_fail_closed_on_malformed_method_url_iter99_s2():
    """[ITER99 #2] botcore.http_request fail-closed on malformed method/url."""
    # 2. botcore.http_request fail-closed on malformed method/url
    assert botcore.http_request(None, "https://example.com") == (0, b"")
    assert botcore.http_request(True, "https://example.com") == (0, b"")
    assert botcore.http_request("GET", None) == (0, b"")
    assert botcore.http_request("GET", True) == (0, b"")
    assert botcore.http_request("GET", "not-a-valid-url") == (0, b"")

def test_utils_timestamp_decay_helpers_iter99_s3():
    """[ITER99 #3] botcore timestamp & decay helpers."""
    assert botcore.timestampToTime(None) == "N/A"
    assert botcore.timestampToTime(True) == "N/A"
    assert botcore.timestampToTime(-100) == "N/A"
    assert botcore.timestampToTime(float("nan")) == "N/A"
    assert botcore.timeToHMS(None) == "N/A"
    assert botcore.timeToHMS(False) == "N/A"
    assert botcore.timeToHMS(-5) == "N/A"
    assert botcore.timeToHMS(65).endswith(":01:05")

def test_providers_http_resilience_mount_connect_retry_rejects_boolean_status_forcelist_iter109_s2():
    """[ITER109 #2] providers.http_resilience: mount_connect_retry rejects boolean status_forcelist."""
    # 2. providers.http_resilience: mount_connect_retry rejects boolean status_forcelist
    assert mount_connect_retry(SimpleNamespace(), status_forcelist=True) is False

def test_utils_value_diff_to_percent_secondsto_cache_path_iter110_s3():
    """[ITER110 #3] botcore: value_diff_to_percent, secondsTo*, cache_path."""
    assert botcore.value_diff_to_percent(True, 100.0) == 0.0
    assert botcore.value_diff_to_percent(float("nan"), 100.0) == 0.0
    assert botcore.value_diff_to_percent(0.0, 100.0) == 0.0
    assert botcore.secondsToDays(True) == 0.0
    assert botcore.secondsToHours(None) == 0.0
    assert botcore.cache_path(True) is True

def test_botcore__dotenv_pairs_required_env_defined_env_required_bool_env_iter114_s2():
    """[ITER114 #2] botcore._dotenv_pairs, required_env, defined_env, required_bool_env."""
    # 2. botcore._dotenv_pairs, required_env, defined_env, required_bool_env
    assert botcore._dotenv_pairs(None) == ([], False)
    assert botcore._dotenv_pairs(True) == ([], False)
    with pytest.raises(ValueError):
        botcore.required_env("API_KEY", {"API_KEY": True})
    with pytest.raises(ValueError):
        botcore.defined_env("API_KEY", {"API_KEY": False})
    assert botcore.required_bool_env("FLAG", {"FLAG": True}) is True
    assert botcore.required_bool_env("FLAG", {"FLAG": False}) is False

def test_jsonstatestore_normalizes_string_fail_closed_false_iter127_s4(tmp_path):
    """[ITER127 #4] JsonStateStore normalizes string fail_closed='false'."""
    # 4. JsonStateStore normalizes string fail_closed="false"
    store = JsonStateStore(
        str(tmp_path / "corrupt.json"),
        lambda: {"cycle": 1, "qty": 0.0},
        label="test",
        logger=lambda _m: None,
        fail_closed="false",
    )
    assert store.fail_closed is False

def test_jsonstatestore_fail_closed_boolean_parsing_iter155_s1(tmp_path):
    """[ITER155 #1] JsonStateStore fail_closed boolean parsing."""
    # 1. JsonStateStore fail_closed boolean parsing
    s_nan = JsonStateStore(str(tmp_path / "s.json"), dict, label="T", logger=lambda _: None, fail_closed=float("nan"))  # type: ignore[arg-type]
    assert s_nan.fail_closed is True
    s_str = JsonStateStore(str(tmp_path / "s.json"), dict, label="T", logger=lambda _: None, fail_closed="nan")  # type: ignore[arg-type]
    assert s_str.fail_closed is False

def test_botcore_rejects_none_pair_id_and_cleans_order_id_metadata_iter160_s2():
    """[ITER160 #2] botcore: rejects 'None'/'0' pair_id and cleans '.0'/'0' order_id metadata."""
    # 2. botcore: rejects "None"/"0" pair_id and cleans ".0"/"0" order_id metadata
    assert botcore.clean_order_id("None") is None
    assert botcore.clean_order_id("0") is None
    assert botcore.clean_order_id("0.0") is None
    assert botcore.clean_order_id(float("nan")) is None
    assert botcore.normalize_scalar_order_id("999.0") == "999"
    assert botcore.normalize_scalar_order_id("0") is None
    assert botcore.normalize_scalar_order_id("None") is None

def test_botcore_load_dotenv_override_false_does_not_overwrite_existing_iter162_s1(tmp_path, monkeypatch):
    """[ITER162 #1] botcore: load_dotenv(override='false') does not overwrite existing os.environ."""
    # 1. botcore: load_dotenv(override="false") does not overwrite existing os.environ
    env_file = tmp_path / "test.env"
    env_file.write_text("ITER162_TEST_KEY=from_file\n", encoding="utf-8")
    monkeypatch.setenv("ITER162_TEST_KEY", "from_process")
    botcore.load_dotenv(str(env_file), override="false")
    assert botcore.os.environ["ITER162_TEST_KEY"] == "from_process"
    botcore.load_dotenv(str(env_file), override="true")
    assert botcore.os.environ["ITER162_TEST_KEY"] == "from_file"

def test_config__parse_bool_flag_with_default_false_and__read_properties_file_with_iter162_s2(tmp_path):
    """[ITER162 #2] config: _parse_bool_flag with default='false' and _read_properties_file with quoted # and invalid path."""
    # 2. config: _parse_bool_flag with default="false" and _read_properties_file with quoted # and invalid path
    assert botcore._parse_bool_flag("unknown_token", default="false") is False
    assert botcore._read_properties_file(True) == {}
    prop_file = tmp_path / "props.env"
    prop_file.write_text('QUOTED_HASH="abc#def" # inline comment\nTRADE_ENABLED="false"\n', encoding="utf-8")
    props = botcore._read_properties_file(str(prop_file))
    assert props["QUOTED_HASH"] == "abc#def"
    assert props["TRADE_ENABLED"] is False

def test_credentials_resolve_credential_pair_validation_for_non_mapping_values_and_iter165_s1():
    """[ITER165 #1] credentials.resolve_credential_pair validation for non-Mapping values and malformed profiles."""
    # 1. credentials.resolve_credential_pair validation for non-Mapping values and malformed profiles
    with pytest.raises(credentials.CredentialConfigurationError):
        credentials.resolve_credential_pair([("Bot", "K", "S")], values=["not_a_mapping"])
    with pytest.raises(credentials.CredentialConfigurationError):
        credentials.resolve_credential_pair("not_a_sequence_of_tuples", values={})
    with pytest.raises(credentials.CredentialConfigurationError):
        credentials.resolve_credential_pair([], values={})
    with pytest.raises(credentials.CredentialConfigurationError):
        credentials.resolve_credential_pair([("Bot", "", "S")], values={})
    pair = credentials.resolve_credential_pair(
        [(" Bot ", " K ", " S ")],
        values={"K": " key_val ", "S": " sec_val "},
    )
    assert pair.key == "key_val" and pair.secret == "sec_val" and pair.profile == "Bot"

def test_providers_http_resilience_mount_connect_retry_with_string_numbers_and_raise_on_status_iter168_s3():
    """[ITER168 #3] providers.http_resilience.mount_connect_retry with string numbers and raise_on_status='false'."""
    # 3. providers.http_resilience.mount_connect_retry with string numbers and raise_on_status="false"
    mounted = {}
    sess = SimpleNamespace(mount=lambda prefix, adapter: mounted.__setitem__(prefix, adapter))
    assert mount_connect_retry(
        sess,
        attempts="3",
        backoff="0.5",
        read="2",
        status_forcelist=["502", 503],
        raise_on_status="false",
    ) is True
    assert "https://" in mounted
    assert mounted["https://"].max_retries.raise_on_status is False
    assert mount_connect_retry(sess, status_forcelist="500") is False

def test_config_load_config_with_empty_trade_enabled_env_var_iter168_s4(tmp_path, monkeypatch):
    """[ITER168 #4] config.load_config with empty TRADE_ENABLED env var."""
    # 4. config.load_config with empty TRADE_ENABLED env var
    monkeypatch.setenv("TRADE_ENABLED", "   ")
    monkeypatch.setattr(botcore, "CONFIG_ENV_PATH", str(tmp_path / "nonexistent.env"))
    monkeypatch.setattr(botcore, "CONFIG_TXT_PATH", str(tmp_path / "nonexistent.txt"))
    botcore.load_config()
    assert botcore.is_trade_enabled() is True

def test_is_interval_due_handles_elapsed_non_elapsed_future_clock_skew_iter182_s1():
    """[ITER182 #1] is_interval_due handles elapsed, non-elapsed, future clock skew, None/bool/NaN, and force."""
    # 1. is_interval_due handles elapsed, non-elapsed, future clock skew, None/bool/NaN, and force
    assert is_interval_due(1050.0, 1000.0, 60.0) is False
    assert is_interval_due(1060.0, 1000.0, 60.0) is True
    assert is_interval_due(1050.0, 1000.0, 60.0, force=True) is True
    assert is_interval_due(990.0, 1000.0, 60.0) is True
    assert is_interval_due(1050.0, None, 60.0) is True
    assert is_interval_due(1050.0, float("nan"), 60.0) is True

def test_resolve_order_notional_handles_explicit_notional_price_qty_fallback_and_iter182_s2():
    """[ITER182 #2] resolve_order_notional handles explicit notional, price*qty fallback, and nonfinite behavior."""
    # 2. resolve_order_notional handles explicit notional, price*qty fallback, and nonfinite behavior
    assert resolve_order_notional(800.0, 100.0, 2.0) == pytest.approx(800.0)
    assert resolve_order_notional(None, 100.0, 2.5) == pytest.approx(250.0)
    assert resolve_order_notional(0.0, 100.0, 2.5) == pytest.approx(250.0)
    assert resolve_order_notional(None, 0.0, 2.5, default=None) is None
    assert resolve_order_notional(float("nan"), 100.0, 10.0, default=0.0, fallback_on_nonfinite=False) == pytest.approx(0.0)


def test_botcore_config_runtime_services_and_account_bridge_hierarchy(tmp_path, monkeypatch):
    """Verify botcore.Config/cfg facade, RuntimeServices cohesive methods, and cacheaccount _AccountTradeBridgeBase hierarchy."""
    env_file = tmp_path / "cfg_test.env"
    env_file.write_text("TRADE_ENABLED=false\nSAMPLE_NUM=42.5\n", encoding="utf-8")
    monkeypatch.delenv("TRADE_ENABLED", raising=False)
    monkeypatch.setattr(botcore, "CONFIG_ENV_PATH", str(env_file))
    monkeypatch.setattr(botcore, "CONFIG_TXT_PATH", str(tmp_path / "missing.txt"))

    assert isinstance(botcore.cfg, botcore.Config)
    reloaded = botcore.cfg.reload()
    assert reloaded["trade_enabled"] is False
    assert botcore.cfg.is_trade_enabled() is False
    assert botcore.cfg.cache is botcore.config_cache
    parsed = botcore.cfg.parse_dotenv(str(env_file))
    assert botcore.cfg.required_float_env("SAMPLE_NUM", parsed) == pytest.approx(42.5)

    rs = botcore.RuntimeServices()
    rs.configure(
        enforce_rth_gate=False,
        allow_live_network_backfill=False,
        allow_unmocked_llm_queries=False,
        allow_shared_disk_cache=False,
        stale_cache_retry_delay_sec=3.25,
    )
    assert rs.rth_gate_enabled() is False
    assert rs.live_network_backfill_enabled() is False
    assert rs.unmocked_llm_query_allowed() is False
    assert rs.shared_disk_cache_enabled() is False
    assert rs.stale_cache_retry_delay() == pytest.approx(3.25)

    assert issubclass(_KrakenAccountTradeBridge, _AccountTradeBridgeBase)
    assert issubclass(_T212AccountTradeBridge, _AccountTradeBridgeBase)
    ws_stub = SimpleNamespace(
        _lock=threading.Lock(),
        _symbols=["HYPE"],
        _candidate_mids_keys=lambda s: [s],
        registered=[],
    )
    ws_stub.register_channel_handler = lambda ch, fn, **kw: ws_stub.registered.append((ch, fn, kw))
    hl_bridge = _HyperliquidAccountTradeBridge(
        ws_stub,
        user_address="0x1111111111111111111111111111111111111111",
        fills_cache_path=str(tmp_path / "hl_trades.json"),
        resolve_env_user_address=False,
    )
    hl_bridge.attach()
    assert len(ws_stub.registered) == 1
    assert ws_stub.registered[0][0] == "userFills"
    assert ws_stub._resolve_fills_cache_file() == str(tmp_path / "hl_trades.json")


def test_profit_diff_pct_sell_denominator_matches_pnl_and_guard_probe():
    """Verify profit_diff_pct divides by ref_price on both BUY and SELL (matching PnL on deep underwater SELLs)."""
    from intelligence.sentiment.collectors.guard_probe_collector import probe_deterministic_guards

    # SELL PnL vs ref_price=100: -20.48% and -33.06% (previously distorted to -25.76% and -49.40%)
    assert botcore.profit_diff_pct("SELL", 79.52, 100.0) == pytest.approx(-20.48, abs=1e-6)
    assert botcore.profit_diff_pct("SELL", 66.94, 100.0) == pytest.approx(-33.06, abs=1e-6)
    assert botcore.profit_diff_pct("SELL", 101.15, 100.0) == pytest.approx(1.15, abs=1e-6)
    # Strict directional symmetry around ref_price
    assert botcore.profit_diff_pct("SELL", 85.0, 100.0) == pytest.approx(-botcore.profit_diff_pct("BUY", 85.0, 100.0))
    assert botcore.profit_diff_pct("SELL", 100.0, 100.0) == 0.0

    probe = probe_deterministic_guards(
        "ADAUSD",
        "SELL",
        66.94,
        venue="kraken",
        margins={"default": 1.15, "kraken": 1.15, "default_sell_reference": "average"},
        opposite_fill_px=100.0,
        allow_disk_cache=False,
    )
    g_prof_flags = [f for f in probe["flags"] if f.get("guard") == "G_PROF"]
    assert len(g_prof_flags) == 1
    assert "margin=-33.06%" in g_prof_flags[0]["reason"]

    # Sub-1e-4 G_PROF reference prices render as plain decimals without scientific notation
    micro_probe = probe_deterministic_guards(
        "PEPEUSDC",
        "SELL",
        0.000048,
        venue="binance",
        margins={"default": 1.15, "binance": 1.15, "default_sell_reference": "average"},
        opposite_fill_px=0.00005,
        allow_disk_cache=False,
    )
    micro_g_prof = [f for f in micro_probe["flags"] if f.get("guard") == "G_PROF"]
    assert len(micro_g_prof) == 1
    assert "ref=0.00005)" in micro_g_prof[0]["reason"]
    assert "e-05" not in micro_g_prof[0]["reason"].lower()


def test_heartbeat_freshness_and_fleet_health_invariants_and_crosschecks(tmp_path, monkeypatch):
    """Pure invariants + dependent cross-checks for heartbeat freshness, resolver, and FleetHealthMonitor."""
    from orchestratorOS.lib import technical_repair_ssot as tr_ssot
    from orchestratorOS.livecheck.fleet_health_monitor import FleetHealthMonitor

    now_ts = 1_800_000_000.0
    hb_good = tmp_path / "good.heartbeat"
    hb_future = tmp_path / "future.heartbeat"
    hb_zero = tmp_path / "zero.heartbeat"
    for p in (hb_good, hb_future, hb_zero):
        p.write_text(json.dumps({"status": "alive", "ts": now_ts - 5.0}), encoding="utf-8")
    os.utime(str(hb_good), (now_ts - 5.0, now_ts - 5.0))
    os.utime(str(hb_future), (now_ts + 7200.0, now_ts + 7200.0))

    # 1. Pure invariants on evaluate_heartbeat_files_freshness:
    #    - future-corrupted mtime (> now + 60s) must fail closed even alongside a fresh sibling
    fresh_f, _, stale_dur_f, stale_path_f = botcore.evaluate_heartbeat_files_freshness(
        [str(hb_good), str(hb_future)], 60.0, now_ts, fallback_start_ts=now_ts - 120.0
    )
    assert fresh_f is False
    assert stale_path_f == str(hb_future)
    assert stale_dur_f == pytest.approx(120.0)

    #    - non-positive mtime (0.0) or OSError on getmtime must fail closed AND identify the broken file
    real_getmtime = os.path.getmtime
    monkeypatch.setattr(
        os.path,
        "getmtime",
        lambda p: 0.0 if str(p) == str(hb_zero) else real_getmtime(p),
    )
    fresh_z, _, stale_dur_z, stale_path_z = botcore.evaluate_heartbeat_files_freshness(
        [str(hb_good), str(hb_zero)], 60.0, now_ts, fallback_start_ts=now_ts - 90.0
    )
    assert fresh_z is False
    assert stale_path_z == str(hb_zero)
    assert stale_dur_z == pytest.approx(90.0)

    def _boom_getmtime(p):
        if str(p) == str(hb_zero):
            raise OSError("transient stat race")
        return real_getmtime(p)

    monkeypatch.setattr(os.path, "getmtime", _boom_getmtime)
    fresh_e, _, stale_dur_e, stale_path_e = botcore.evaluate_heartbeat_files_freshness(
        [str(hb_good), str(hb_zero)], 60.0, now_ts, fallback_start_ts=now_ts - 75.0
    )
    assert fresh_e is False
    assert stale_path_e == str(hb_zero)
    assert stale_dur_e == pytest.approx(75.0)
    monkeypatch.setattr(os.path, "getmtime", real_getmtime)

    # 2. Pure invariants on _resolve_heartbeat_entry:
    #    - explicit zero/corrupt/future ts with allow_mtime_fallback=False must return None even on a fresh file
    for bad_payload in (
        {"status": "alive", "ts": 0},
        {"status": "alive", "ts": "0", "timestamp": "bad"},
        {"status": "alive", "ts": now_ts + 7200.0},
    ):
        assert (
            tr_ssot._resolve_heartbeat_entry(
                str(hb_good),
                bad_payload,
                now_ts,
                max_age=300.0,
                allow_mtime_fallback=False,
            )
            is None
        )
    #    - untimestamped dict uses file mtime age (fresh passes with age_seconds; stale/missing/future returns None)
    hb_stale = tmp_path / "stale_no_ts.heartbeat"
    hb_stale.write_text(json.dumps({"status": "alive"}), encoding="utf-8")
    os.utime(str(hb_stale), (now_ts - 600.0, now_ts - 600.0))
    ok_no_ts = tr_ssot._resolve_heartbeat_entry(
        str(hb_good), {"status": "alive"}, now_ts, max_age=300.0, allow_mtime_fallback=False
    )
    assert ok_no_ts is not None and ok_no_ts["age_seconds"] == pytest.approx(5.0)
    assert (
        tr_ssot._resolve_heartbeat_entry(
            str(hb_stale), {"status": "alive"}, now_ts, max_age=300.0, allow_mtime_fallback=False
        )
        is None
    )
    assert (
        tr_ssot._resolve_heartbeat_entry(
            str(tmp_path / "missing_no_ts.heartbeat"), {"status": "alive"}, now_ts, max_age=300.0, allow_mtime_fallback=False
        )
        is None
    )
    #    - future-corrupted mtime must NOT rescue an untimestamped or empty heartbeat file
    assert (
        tr_ssot._resolve_heartbeat_entry(
            str(hb_future),
            {"status": "alive", "ts": 0},
            now_ts,
            max_age=300.0,
            allow_mtime_fallback=True,
        )
        is None
    )
    assert (
        tr_ssot._resolve_heartbeat_entry(
            str(hb_future),
            None,
            now_ts,
            max_age=300.0,
            allow_mtime_fallback=True,
        )
        is None
    )

    # 3. Dependent cross-check: harvest_heartbeats_and_state_files excludes corrupt core & future mtime heartbeats
    cdb = tmp_path / "cachedb"
    hb_dir = cdb / "system" / "heartbeat"
    hb_dir.mkdir(parents=True, exist_ok=True)
    (hb_dir / "macro_analyzer.heartbeat").write_text(json.dumps({"status": "alive", "ts": 0}), encoding="utf-8")
    (hb_dir / "globaltelemetry_collector.heartbeat").write_text(
        json.dumps({"status": "alive", "ts": now_ts + 3600.0}), encoding="utf-8"
    )
    fut_rtrade = hb_dir / "rtrade.heartbeat"
    fut_rtrade.write_text("", encoding="utf-8")
    os.utime(str(fut_rtrade), (now_ts + 3600.0, now_ts + 3600.0))
    ok_bot = hb_dir / "tradeall.heartbeat"
    ok_bot.write_text(json.dumps({"status": "alive", "ts": now_ts - 10.0}), encoding="utf-8")
    os.utime(str(ok_bot), (now_ts - 10.0, now_ts - 10.0))

    active_hb, _ = tr_ssot.harvest_heartbeats_and_state_files(str(cdb), str(tmp_path), now_ts)
    assert "macro_analyzer.heartbeat" not in active_hb
    assert "globaltelemetry_collector.heartbeat" not in active_hb
    assert "rtrade.heartbeat" not in active_hb
    assert "tradeall.heartbeat" in active_hb and active_hb["tradeall.heartbeat"]["age_seconds"] == pytest.approx(10.0)

    # 4. Dependent cross-check: FleetHealthMonitor.run_cycle reports fleet_healthy=False when procs.conf is missing/empty
    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    (empty_ws / "order_guard.conf").write_text("supervisor_mode = shadow\n", encoding="utf-8")
    mon = FleetHealthMonitor(workspace_dir=str(empty_ws))
    monkeypatch.setattr(mon, "check_dev_backtest_progress", lambda: {"reachable": False, "running": False})
    rep = mon.run_cycle(persist=False)
    assert rep.total_processes == 0
    assert rep.fleet_healthy is False


def test_pass14_heartbeat_clock_rollback_and_daemon_ssot_future_ts_invariants(tmp_path, monkeypatch):
    """Pass #14 invariants & cross-checks: clock rollback/future last_ts never freezes touch_heartbeat_file,
    and far-future timestamps never poison inspect_daemon_heartbeat, compute_step_retry_ts, or load_last_thread_prune_ts."""
    import time as _t
    from intelligence.macro import daemon_ssot as ds

    # 1. Pure invariant: touch_heartbeat_file heals when last_ts > now instead of suppressing writes forever
    hb_path = tmp_path / "clock_rollback.heartbeat"
    ret_ts = botcore.touch_heartbeat_file(hb_path, last_ts=5000.0, interval_sec=30.0, force=False, now=1000.0)
    assert ret_ts == pytest.approx(1000.0)
    assert hb_path.is_file()
    # Normal throttle within [0, interval_sec) still suppresses writes cleanly
    ret_throttled = botcore.touch_heartbeat_file(hb_path, last_ts=1000.0, interval_sec=30.0, force=False, now=1010.0)
    assert ret_throttled == pytest.approx(1000.0)

    # 2. Pure invariants: compute_step_retry_ts drops corrupt far-future last_ts while preserving recent valid floor
    now_s = 1_750_000_000.0
    retry_healed = ds.compute_step_retry_ts(now_s + 86400.0, now_s, 120.0)
    assert retry_healed == pytest.approx(now_s - 120.0 + 30.0)
    # Normal valid prev_ts within current_ts + 60s preserves max(prev_ts, retry_ts)
    retry_normal = ds.compute_step_retry_ts(now_s - 50.0, now_s, 120.0)
    assert retry_normal == pytest.approx(now_s - 50.0)

    # 3. Pure invariants: inspect_daemon_heartbeat rejects far-future ts (> now + 60s) even for a live PID
    hb_dir = tmp_path / "hb_inspect"
    hb_dir.mkdir()
    live_pid = os.getpid()
    (hb_dir / "fut.heartbeat").write_text(
        json.dumps({"pid": live_pid, "status": "alive", "ts": _t.time() + 3600.0}),
        encoding="utf-8",
    )
    insp_fut = ds.inspect_daemon_heartbeat(str(hb_dir), ("fut.heartbeat",), max_alive_age_sec=120.0)
    assert insp_fut["running"] is False
    assert insp_fut["status"] == "stale"
    assert insp_fut["age_seconds"] is None

    (hb_dir / "ok.heartbeat").write_text(
        json.dumps({"pid": live_pid, "status": "alive", "ts": _t.time() - 5.0}),
        encoding="utf-8",
    )
    insp_ok = ds.inspect_daemon_heartbeat(str(hb_dir), ("ok.heartbeat",), max_alive_age_sec=120.0)
    assert insp_ok["running"] is True
    assert insp_ok["status"] == "alive"
    assert insp_ok["age_seconds"] is not None and insp_ok["age_seconds"] < 30.0

    # 4. Pure invariants: load_last_thread_prune_ts rejects far-future prune timestamps
    fut_prune_hb = tmp_path / "prune_fut.heartbeat"
    fut_prune_hb.write_text(json.dumps({"last_thread_prune_ts": _t.time() + 7200.0}), encoding="utf-8")
    assert ds.load_last_thread_prune_ts(str(fut_prune_hb)) == 0.0
    valid_prune_ts = _t.time() - 100.0
    ok_prune_hb = tmp_path / "prune_ok.heartbeat"
    ok_prune_hb.write_text(json.dumps({"last_thread_prune_ts": valid_prune_ts}), encoding="utf-8")
    assert ds.load_last_thread_prune_ts(str(ok_prune_hb)) == pytest.approx(valid_prune_ts)

    # 5. Dependent cross-check: run_scheduled_step recovers from poisoned far-future ts_attr on failure & retries cleanly
    calls = []
    stub = SimpleNamespace(_last_step_ts=now_s + 86400.0)
    monkeypatch.setattr(ds, "resolve_now_ts", lambda _x=None: now_s)

    def _flaky_step():
        calls.append(len(calls) + 1)
        return len(calls) >= 2

    res_map = {"ok_cnt": False}
    ran1 = run_scheduled_step(
        stub, current_ts=now_s, ts_attr="_last_step_ts", interval_sec=120.0, fn=_flaky_step,
        force=False, bounded=True, results=res_map, result_key="ok_cnt",
    )
    assert ran1 is False
    assert calls == [1]
    assert stub._last_step_ts == pytest.approx(now_s - 120.0 + 30.0)

    # 10s later -> still inside 30s retry backoff (does not hammer)
    ran2 = run_scheduled_step(
        stub, current_ts=now_s + 10.0, ts_attr="_last_step_ts", interval_sec=120.0, fn=_flaky_step,
        force=False, bounded=True, results=res_map, result_key="ok_cnt",
    )
    assert ran2 is False and calls == [1]

    # 31s later -> due again and succeeds!
    ran3 = run_scheduled_step(
        stub, current_ts=now_s + 31.0, ts_attr="_last_step_ts", interval_sec=120.0, fn=_flaky_step,
        force=False, bounded=True, results=res_map, result_key="ok_cnt",
    )
    assert ran3 is True and calls == [1, 2] and res_map["ok_cnt"] is True
    assert stub._last_step_ts == pytest.approx(now_s + 31.0)


def test_normalize_epoch_and_timestamp_ms_supports_exact_us_and_ns():
    """Verify s/ms/us/ns unit normalization preserves exact integer precision without float64 drift."""
    # Exact boundary near a millisecond roll-over: float("1795000000123999999") rounds UP to .124e18!
    ns_boundary_int = 1_795_000_000_123_999_999
    ns_boundary_str = "1795000000123999999"
    us_boundary_int = 1_795_000_000_123_999
    us_boundary_str = "1795000000123999"

    # 1. normalize_timestamp_ms exact integer path (no float64 +1ms rounding drift)
    assert botcore.normalize_timestamp_ms(1_795_000_000) == 1_795_000_000_000
    assert botcore.normalize_timestamp_ms(1_795_000_000_123) == 1_795_000_000_123
    assert botcore.normalize_timestamp_ms(us_boundary_int) == 1_795_000_000_123
    assert botcore.normalize_timestamp_ms(us_boundary_str) == 1_795_000_000_123
    assert botcore.normalize_timestamp_ms(ns_boundary_int) == 1_795_000_000_123
    assert botcore.normalize_timestamp_ms(ns_boundary_str) == 1_795_000_000_123
    assert botcore.normalize_timestamp_ms("1795000000123456.75") == 1_795_000_000_123
    assert botcore.normalize_timestamp_ms("2026-11-27T09:30:00.123456Z") == 1_795_771_800_123

    # 2. normalize_epoch_sec scales ms, us, and ns without premature float quantization
    assert botcore.normalize_epoch_sec(1_795_000_000_123) == pytest.approx(1_795_000_000.123, abs=1e-6)
    assert botcore.normalize_epoch_sec(us_boundary_int) == pytest.approx(1_795_000_000.123999, abs=1e-6)
    assert botcore.normalize_epoch_sec(us_boundary_str) == pytest.approx(1_795_000_000.123999, abs=1e-6)
    assert botcore.normalize_epoch_sec(ns_boundary_int) == pytest.approx(1_795_000_000.124, abs=1e-6)
    assert botcore.normalize_epoch_sec(ns_boundary_str) == pytest.approx(1_795_000_000.124, abs=1e-6)

    # 3. extract_timestamp_ms / extract_timestamp_s inherit exact us/ns support automatically
    assert botcore.extract_timestamp_ms({"E": us_boundary_int}) == 1_795_000_000_123
    assert botcore.extract_timestamp_ms({"E": ns_boundary_str}) == 1_795_000_000_123
    assert botcore.extract_timestamp_s({"E": us_boundary_int}) == pytest.approx(1_795_000_000.123999, abs=1e-6)

    # 4. Out-of-range / overflow safety: >= 1e20 stays unscaled; huge ints never raise OverflowError
    assert botcore.normalize_timestamp_ms(10**25) == 10**25
    assert botcore.normalize_epoch_sec(10**25) == pytest.approx(1e25)
    assert botcore.normalize_epoch_sec(10**400, default=None) is None


def test_clock_sync_policy_parsers_and_health_evaluator():
    """Verify SSOT core.clock_sync policy, parsers, pure evaluator, and Open-Closed extensibility."""
    from core.clock_sync import (
        ClockProbeRegistry,
        ClockRepairRegistry,
        ClockRepairResult,
        ClockRepairStrategyBase,
        ClockSample,
        ClockSyncService,
        OsClockProbeBase,
        VenueClockProbeBase,
        evaluate_clock_sync_health,
        parse_chronyc_tracking_csv,
        parse_timesync_status_text,
        resolve_clock_sync_policy,
    )

    pol = resolve_clock_sync_policy()
    assert pol.warn_ms == pytest.approx(50.0)
    assert pol.step_ms == pytest.approx(500.0)
    assert pol.venue_warn_ms == pytest.approx(200.0)
    assert pol.max_sync_rtt_ms == pytest.approx(1000.0)
    assert pol.consecutive_checks == 3

    # 1. chronyc -c tracking CSV parsing (synced + unsynced)
    csv_ok = "A29FC801,162.159.200.1,2,1795771800.123456,-0.000421,-0.000310,0.000500,-38.500,0.012,0.120,0.004200,0.000800,64.2,Normal"
    c_ok = parse_chronyc_tracking_csv(csv_ok)
    assert c_ok is not None
    assert c_ok.source == "chrony" and c_ok.synchronized is True and c_ok.stratum == 2
    assert c_ok.offset_ms == pytest.approx(-0.421)
    assert c_ok.root_delay_ms == pytest.approx(4.2)

    csv_unsync = "00000000,0.0.0.0,0,0.000000,0.000000,0.000000,0.000000,0.000,0.000,0.000,0.000000,0.000000,0.0,Not synchronised"
    c_bad = parse_chronyc_tracking_csv(csv_unsync)
    assert c_bad is not None and c_bad.synchronized is False

    # 2. timedatectl timesync-status parsing across us/ms/s/min units
    ts_txt = (
        "       Server: 185.125.190.56 (ntp.ubuntu.com)\n"
        "         Leap: normal\n"
        "      Stratum: 2\n"
        "       Offset: -3.216ms\n"
        "        Delay: 54.254ms\n"
        "       Jitter: 512us\n"
    )
    t_ok = parse_timesync_status_text(ts_txt, ntp_synchronized=True)
    assert t_ok is not None
    assert t_ok.synchronized is True and t_ok.offset_ms == pytest.approx(-3.216)
    assert t_ok.jitter_ms == pytest.approx(0.512)
    t_big = parse_timesync_status_text("Stratum: 2\nOffset: -1min 2.500s\n", ntp_synchronized=True)
    assert t_big is not None and t_big.offset_ms == pytest.approx(-62500.0)

    # 3. Pure health evaluation: Kraken 1s truncation (-850ms) and noisy RTT do not false-alarm
    ev_ok = evaluate_clock_sync_health(
        c_ok,
        {
            "binance": {"ok": True, "offset_ms": -12, "rtt_ms": 38, "resolution_ms": 1},
            "kraken": {"ok": True, "offset_ms": -850, "rtt_ms": 44, "resolution_ms": 1000},
        },
        policy=pol,
    )
    assert ev_ok.healthy is True and ev_ok.needs_repair is False

    ev_noisy = evaluate_clock_sync_health(
        c_ok,
        {"binance": {"ok": True, "offset_ms": 230, "rtt_ms": 120, "resolution_ms": 1}},
        policy=pol,
    )
    assert ev_noisy.healthy is True

    # 4. Real OS drift (>50ms) triggers slew repair; severe drift (>=500ms) flags makestep
    c_ok_d = c_ok.to_dict()
    ev_warn = evaluate_clock_sync_health({**c_ok_d, "offset_ms": 75.0}, policy=pol)
    assert ev_warn.healthy is False and ev_warn.needs_repair is True and ev_warn.needs_makestep is False
    ev_crit = evaluate_clock_sync_health({**c_ok_d, "offset_ms": -650.0}, policy=pol)
    assert ev_crit.healthy is False and ev_crit.needs_makestep is True and ev_crit.severity == "CRITICAL"

    # 5. Real venue clock skew beyond RTT + venue tolerance triggers repair
    ev_venue = evaluate_clock_sync_health(
        c_ok,
        {"binance": {"ok": True, "offset_ms": 420, "rtt_ms": 40, "resolution_ms": 1}},
        policy=pol,
    )
    assert ev_venue.healthy is False and any("binance_offset_ms=" in r for r in ev_venue.reasons)

    # 6. Open-Closed Principle extensibility: register custom OS probe, venue probe & repair strategy
    # without modifying any existing core class
    repaired_flag = [False]

    class _MockPtpOsProbe(OsClockProbeBase):
        name = "ptp4l"
        priority = 5

        def is_available(self) -> bool:
            return True

        def probe(self, *, timeout_sec: float = 3.0):
            _ = timeout_sec
            return ClockSample(
                source="ptp4l", kind="os", ok=True, synchronized=True, stratum=1,
                offset_ms=0.05 if repaired_flag[0] else 120.0,
            )

    class _MockNewVenueProbe(VenueClockProbeBase):
        name = "custom_venue"
        url = "https://example.invalid/time"
        resolution_ms = 1

        def extract_server_time_ms(self, payload):
            return botcore.normalize_timestamp_ms(payload.get("ts"), default=None)

        def probe(self, **kwargs):
            _ = kwargs
            return ClockSample(source=self.name, kind="venue", ok=True, server_ms=1_795_000_000_000, offset_ms=4.0, rtt_ms=20)

    class _MockFailingStrategy(ClockRepairStrategyBase):
        name = "mock-failing-first"
        priority = 0

        def can_apply(self) -> bool:
            return True

        def repair(self, *, needs_makestep: bool = False) -> ClockRepairResult:
            _ = needs_makestep
            return ClockRepairResult(ok=False, strategy=self.name, message="wrapper missing subcommand", returncode=2)

    class _MockRepairStrategy(ClockRepairStrategyBase):
        name = "mock-ptp-resync"
        priority = 1

        def can_apply(self) -> bool:
            return True

        def repair(self, *, needs_makestep: bool = False) -> ClockRepairResult:
            _ = needs_makestep
            repaired_flag[0] = True
            return ClockRepairResult(ok=True, strategy=self.name, message="ptp4l resynced")

    p_reg = ClockProbeRegistry()
    p_reg.register_os_probe(_MockPtpOsProbe())
    p_reg.register_venue_probe(_MockNewVenueProbe())
    r_reg = ClockRepairRegistry()
    r_reg.register_strategy(_MockFailingStrategy())
    r_reg.register_strategy(_MockRepairStrategy())
    svc = ClockSyncService(probe_registry=p_reg, repair_registry=r_reg)
    rep, repair_res = svc.check(include_venue_probes=True, auto_repair=True, policy=pol)
    assert repair_res is not None and repair_res.ok is True and repair_res.strategy == "mock-ptp-resync"
    assert rep.healthy is True and rep.os_clock["service"] == "ptp4l"
    assert rep.venue_probes["custom_venue"]["ok"] is True

    # 7. Canonical clamp_event_timestamp_ms (used by PublicPriceStreamBase for all venues)
    now_ms = 1_795_000_000_000
    assert botcore.clamp_event_timestamp_ms(1_795_000_000_000_999 - 2_000_000, now_ms=now_ms) == now_ms - 2_000
    assert botcore.clamp_event_timestamp_ms(now_ms + 120_000, now_ms=now_ms) == now_ms
    with pytest.raises(ValueError):
        botcore.clamp_event_timestamp_ms("not-a-timestamp", now_ms=now_ms, strict_invalid=True)


def test_touch_module_heartbeat_forces_health_label_transitions_and_throttles_steady_states(tmp_path, monkeypatch):
    """touch_module_heartbeat forces a write on every status["status"] label change (ok/degraded/error) and keeps
    steady states, healthy or not, throttled to interval_sec; explicit force and status-less calls still work.
    Each label change restamps the payload's status_since, which forced same-label writes leave untouched."""
    import core.heartbeat_runtime as heartbeat_runtime
    from state_io import read_json_dict

    hb = tmp_path / "label_transitions.heartbeat"
    wall = [0.0]
    monkeypatch.setattr(heartbeat_runtime, "_time", SimpleNamespace(time=lambda: wall[0], monotonic=lambda: wall[0]))

    def _touch(now: float, status=None, force: bool = False) -> float:
        wall[0] = now
        return botcore.touch_module_heartbeat(
            "label_transitions", path=hb, interval_sec=30.0, now=now, status=status, force=force
        )

    def _since() -> object:
        return read_json_dict(str(hb))["status_since"]

    assert _touch(1000.0, {"status": "ok"}) == 1000.0 and _since() == 1000.0       # first write
    assert _touch(1005.0, {"status": "ok"}) == 1000.0                              # steady ok: throttled
    assert _touch(1010.0, {"status": "error", "error": "net"}) == 1010.0           # ok -> error: forced
    assert _touch(1015.0, {"status": "error", "error": "net2"}) == 1010.0          # steady error: throttled
    assert read_json_dict(str(hb))["last_run"]["error"] == "net" and _since() == 1010.0
    assert _touch(1020.0, {"status": "degraded"}) == 1020.0 and _since() == 1020.0 # error -> degraded: forced
    assert _touch(1025.0, {"attempted": 0}) == 1025.0                              # label dropped (stats dict): forced
    assert _touch(1027.0, {"attempted": 1}) == 1025.0                              # steady label-less: throttled
    assert _touch(1028.0) == 1025.0                                                # status=None keeps the last label
    assert _touch(1029.0, {"attempted": 2}) == 1025.0                              # ... so no spurious transition
    assert _touch(1030.0, {"attempted": 3}, force=True) == 1030.0                  # explicit force still wins
    assert _since() == 1025.0                                                      # ... without restamping
    assert _touch(1031.0, {"status": "ok"}) == 1031.0 and _since() == 1031.0       # no label -> ok: forced
    assert read_json_dict(str(hb))["last_run"] == {"status": "ok"}


def test_touch_module_heartbeat_seeds_label_and_status_since_from_disk_after_restart(tmp_path, monkeypatch):
    """A fresh process (empty in-memory meta) seeds the health label and status_since from the existing disk
    payload, so an unchanged label keeps its original duration across restarts while a real transition restamps;
    a status-less first call republishes the seeded last_run without restamping."""
    import core.heartbeat_runtime as heartbeat_runtime
    from state_io import atomic_write_json, read_json_dict

    hb = tmp_path / "restart_seed.heartbeat"
    atomic_write_json(
        str(hb),
        {"status": "alive", "ts": 1000.0, "last_run": {"status": "error", "error": "net"}, "status_since": 1000.0},
    )
    wall = [0.0]
    monkeypatch.setattr(heartbeat_runtime, "_time", SimpleNamespace(time=lambda: wall[0], monotonic=lambda: wall[0]))

    def _touch(now: float, status=None) -> float:
        wall[0] = now
        return botcore.touch_module_heartbeat("restart_seed", path=hb, interval_sec=30.0, now=now, status=status)

    assert _touch(2000.0, {"status": "error", "error": "net2"}) == 2000.0   # first call writes (no in-memory ts)
    assert read_json_dict(str(hb))["status_since"] == 1000.0                # unchanged label keeps original since
    assert read_json_dict(str(hb))["last_run"]["error"] == "net2"
    assert _touch(2005.0, {"status": "error"}) == 2000.0                    # steady error: throttled
    assert _touch(2010.0, {"status": "ok"}) == 2010.0                       # real transition: forced + restamped
    assert read_json_dict(str(hb))["status_since"] == 2010.0

    hb2 = tmp_path / "restart_seed_statusless.heartbeat"
    atomic_write_json(
        str(hb2), {"status": "alive", "ts": 500.0, "last_run": {"status": "degraded"}, "status_since": 500.0}
    )
    wall[0] = 3000.0
    assert botcore.touch_module_heartbeat(
        "restart_seed_statusless", path=hb2, interval_sec=30.0, now=3000.0
    ) == 3000.0
    doc2 = read_json_dict(str(hb2))
    assert doc2["last_run"] == {"status": "degraded"} and doc2["status_since"] == 500.0


def test_resolve_health_label_shared_ok_degraded_error_rule():
    """resolve_health_label is the shared cycle health rule used by tradeall/monitororder/assetguardian/priceAnalysis/cacheManager/t212:
    error when every unit failed, degraded when only some failed, ok when none failed."""
    assert botcore.resolve_health_label(0, 0) == "ok"
    assert botcore.resolve_health_label(0, 5) == "ok"
    assert botcore.resolve_health_label(2, 5) == "degraded"
    assert botcore.resolve_health_label(5, 5) == "error"
    assert botcore.resolve_health_label(6, 5) == "error"
    assert botcore.resolve_health_label(1, 0) == "degraded"






