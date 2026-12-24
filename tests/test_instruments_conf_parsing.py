"""Regression coverage for the authoritative instrument registry (instruments.conf)."""

import ast
import configparser
import instrument_registry as registry
import json
import order_guard
import os
import pytest
import subprocess
import sys
import textwrap
import time
import unittest
from cacheprice import (
    CachePriceManagerBase,
    resolve_cached_symbol_price,
    resolve_ssot_price_from_cache,
)
from cachetrend import CacheShortTrendManager
from instrument import Instrument, load_instruments, load_tradable_instruments
from instrument_registry import InstrumentSpec, ROLES, venue_for_symbol
from intelligence.external.collectors import base_collector as obd_mod
from intelligence.external.collectors.base_collector import _has_hyperliquid_instrument
from intelligence.external.collectors.orderbook_depth_collector import OrderbookDepthCollector
from offline.research.backtest_ranges import scan_backtest_ranges
from pathlib import Path
from providers.base import MarketDataProvider, live_price_fetch_context
from providers.hyperliquid_provider import HyperliquidProvider
from providers.kraken_provider import KrakenProvider
from providers.market_api import MarketApi
from state_io import atomic_write_text
from tests.conftest import DummySpotExecutionProvider, SingleProviderApi, TempDirTestCase, set_profit_gate
from types import SimpleNamespace
from verify_tools.ownership_inventory import _fleet_role_instruments


ROOT = Path(__file__).resolve().parents[1]


NUMERIC_MT_KEYS = [
    "gain", "lost", "maxage_days", "buy_budget", "max_budget",
]


def _Api():
    return SingleProviderApi(DummySpotExecutionProvider("fake", reject_empty_symbol=True))


def section(name="BINANCE_TEST", **overrides):
    values = dict(provider="binance", symbol="TESTUSDC", base="TEST", quote="USDC",
                  enabled="yes", isolation="own_ledger", market_hours="24x7")
    values.update({f"role.{role}": "no" for role in registry.ROLES})
    values.update(overrides)
    return f"[{name}]\n" + "\n".join(f"{key} = {value}" for key, value in values.items()) + "\n"


class TestInstrumentRegistry(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.registry = self.tmp / "instruments.conf"

    def _write(self, content):
        # A new inode per rewrite: the INI cache keys on (mtime, size, inode), and both hosts stamp two
        # quick writes with the same mtime, so an in-place rewrite of the same length kept the old parse.
        atomic_write_text(str(self.registry), content)
        return str(self.registry)

    def _valid_section(self, *, name="ONE", symbol="BTCUSD", extra=""):
        return f"""[{name}]
provider = fake
symbol = {symbol}
base = BTC
quote = USD
enabled = yes
isolation = own_ledger
market_hours = 24x7
{chr(10).join('role.' + role + ' = no' for role in sorted(ROLES))}
{extra}
"""

    def test_missing_registry_fails_closed(self):
        missing = os.path.join(self.tmp, "missing.conf")
        with self.assertRaises(FileNotFoundError):
            load_instruments(missing, api=_Api())

    def test_missing_core_field_fails_closed(self):
        path = self._write(self._valid_section().replace('quote = USD\n', ""))
        with self.assertRaisesRegex(ValueError, "missing required 'quote'"):
            load_instruments(path, api=_Api())

    def test_invalid_core_enums_fail_closed(self):
        cases = {
            "enabled": self._valid_section().replace("enabled = yes", "enabled = perhaps"),
            "isolation": self._valid_section().replace(
                "isolation = own_ledger", "isolation = shared"),
            "market_hours": self._valid_section().replace(
                "market_hours = 24x7", "market_hours = weekends"),
        }
        for name, content in cases.items():
            with self.subTest(field=name):
                path = self._write(content)
                with self.assertRaises(ValueError):
                    load_instruments(path, api=_Api())

    def test_duplicate_provider_symbol_fails_closed(self):
        path = self._write(
            self._valid_section(name="ONE", symbol="BTCUSD")
            + self._valid_section(name="TWO", symbol="btcusd"))
        with self.assertRaisesRegex(ValueError, "duplicate provider/symbol"):
            load_instruments(path, api=_Api())

    def test_inline_comments_and_false_boolean_parse_without_defaults(self):
        path = self._write(
            self._valid_section(extra='enabled = off # intentionally disabled\n')
            .replace('enabled = yes\n', ""))
        instrument = load_instruments(path, api=_Api())["ONE"]
        self.assertFalse(instrument.enabled)
        self.assertEqual(instrument.isolation, "own_ledger")


    def test_ag_refill_share_override_parses_and_validates(self):
        registry._REGISTRY_CACHE.clear()
        path = self._write(section(**{"role.assetguardian": "yes", "ag.refill_share": "0.5"}))
        spec = registry.load_registry(path)["BINANCE_TEST"]
        self.assertEqual(spec.param("ag", "refill_share", None, float), 0.5)
        for bad in ("1.5", "-0.1"):
            with self.subTest(value=bad):
                registry._REGISTRY_CACHE.clear()
                path = self._write(section(**{"role.assetguardian": "yes", "ag.refill_share": bad}))
                with self.assertRaisesRegex(ValueError, "ag.refill_share"):
                    registry.load_registry(path)
        registry._REGISTRY_CACHE.clear()

    def test_ag_refill_share_absent_defaults_to_none(self):
        registry._REGISTRY_CACHE.clear()
        path = self._write(section(**{"role.assetguardian": "yes"}))
        spec = registry.load_registry(path)["BINANCE_TEST"]
        self.assertIsNone(spec.param("ag", "refill_share", None, float))
        registry._REGISTRY_CACHE.clear()


class TestCurrentRegistry(unittest.TestCase):
    def test_all_enabled_mt_instruments_parse_numeric_params(self):
        instruments = load_instruments()
        cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
        cp.read(ROOT / "instruments.conf")
        raw_sections = {sec: {k for k in cp[sec] if k.startswith("mt.")} for sec in cp.sections()}
        for name, inst in instruments.items():
            if not inst.enabled:
                continue
            for key in NUMERIC_MT_KEYS:
                if f"mt.{key}" not in raw_sections.get(name, set()):
                    continue
                value = inst.param("mt", key, None, float)
                self.assertIsNotNone(
                    value,
                    f"[{name}] mt.{key} is present but cannot be parsed as a float")

    def test_budget_regressions(self):
        instruments = load_instruments()
        cases = {
            "BINANCE_BTC": (250.0, 3500.0),
            "BINANCE_TAO": (250.0, 3500.0),
        }
        for name, (buy_budget, max_budget) in cases.items():
            with self.subTest(instrument=name):
                inst = instruments[name]
                self.assertEqual(inst.param("mt", "buy_budget", None, float), buy_budget)
                self.assertEqual(inst.param("mt", "max_budget", None, float), max_budget)


class TestInstrumentsSingleSource(unittest.TestCase):
    def test_binance_symbols_match_pre_refactor(self):
        self.assertEqual(
            registry.binance_symbols(),
            ["BTCUSDC", "TAOUSDC", "ARBUSDC", "ETHUSDC", "SOLUSDC"],
        )

    def test_trail_pct_map_matches_pre_refactor(self):
        expected = {
            item.symbol: float(item.number("trailing.pct"))
            for item in registry.select_instruments("binance", "trailing").values()
        }
        self.assertEqual(set(expected), {"BTCUSDC", "TAOUSDC", "ARBUSDC"})

    def test_tradeall_allowlist_matches_pre_refactor(self):
        self.assertEqual(set(registry.symbols_for("binance", "tradeall_fire")), {"BTCUSDC", "TAOUSDC", "ARBUSDC"})

    def test_arb_is_trend_tracked_and_traded(self):
        self.assertIn("ARBUSDC", registry.binance_symbols())
        self.assertIn("ARBUSDC", set(registry.symbols_for("binance", "trailing")))
        self.assertIn("ARBUSDC", set(registry.symbols_for("binance", "tradeall_fire")))

    def test_trail_and_trade_are_subsets_of_symbols(self):
        syms = set(registry.binance_symbols())
        self.assertLessEqual(set(registry.symbols_for("binance", "trailing")), syms)
        self.assertLessEqual(set(registry.symbols_for("binance", "tradeall_fire")), syms)

    def test_missing_registry_fails_loud(self):
        with self.assertRaises(FileNotFoundError):
            registry.binance_symbols(path="/nonexistent/instruments.conf")

    def test_registry_import_is_light(self):
        code = (
            "import sys, instrument_registry as instruments_config; "
            "assert 'providers.market_api' not in sys.modules, "
            "'instruments_config dragged in the provider stack'; "
            "print('ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=str(ROOT),
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_symbols_facade_constants_and_dynamic_lookup(self):
        self.assertEqual(
            registry.symbols,
            ["BTCUSDC", "TAOUSDC", "ARBUSDC", "ETHUSDC", "SOLUSDC"],
        )
        with self.assertRaises(AttributeError):
            getattr(registry, "nonexistentsymbol")

    def test_ownership_inventory_fleet_role_instruments(self):
        role_map = _fleet_role_instruments(ROOT)
        self.assertEqual(
            [sym for _v, sym, _b, _q in role_map["tradeall"]],
            ["BTCUSDC", "TAOUSDC", "HYPEUSDC", "ARBUSDC"],
        )
        self.assertEqual(
            [sym for _v, sym, _b, _q in role_map["rtrade"]],
            ["TAOUSDC"],
        )
        self.assertEqual(
            [sym for _v, sym, _b, _q in role_map["assetguardian"]],
            ["BTCUSDC", "TAOUSDC", "HYPEUSDC", "ARBUSDC"],
        )
        self.assertEqual(
            [sym for _v, sym, _b, _q in role_map["binance-trailing"]],
            ["BTCUSDC", "TAOUSDC", "ARBUSDC"],
        )


def test_current_execution_policy_is_preserved(tmp_path):
    assert registry.symbols_for("binance") == [
        "BTCUSDC", "TAOUSDC", "ARBUSDC", "ETHUSDC", "SOLUSDC",
    ]
    expected = {
        "tradeall_fire": {"BTCUSDC", "TAOUSDC", "ARBUSDC"}, "kalman_primary": {"BTCUSDC"},
        "mt": {"BTCUSDC", "TAOUSDC", "ARBUSDC"}, "assetguardian": {"BTCUSDC", "TAOUSDC", "ARBUSDC"},
        "archive": {"BTCUSDC", "TAOUSDC", "ARBUSDC", "ETHUSDC", "SOLUSDC"}, "rtrade": {"TAOUSDC"},
        "trailing": {"BTCUSDC", "TAOUSDC", "ARBUSDC"},
    }
    for role, symbols in expected.items():
        assert set(registry.symbols_for("binance", role)) == symbols
    modes = {item.symbol: item.setting("tradeall.kalman_mode") for item in
             registry.select_instruments("binance", "tradeall_fire").values()}
    assert modes == {"BTCUSDC": "permissive", "TAOUSDC": "permissive", "ARBUSDC": "permissive"}
    assert set(registry.symbols_for("hyperliquid", "tradeall_fire")) == {"HYPEUSDC"}
    hl_modes = {item.symbol: item.setting("tradeall.kalman_mode") for item in
                registry.select_instruments("hyperliquid", "tradeall_fire").values()}
    assert hl_modes == {"HYPEUSDC": "permissive"}
    trails = {item.symbol: item.number("trailing.pct") for item in
              registry.select_instruments("binance", "trailing").values()}
    assert set(trails) == {"BTCUSDC", "TAOUSDC", "ARBUSDC"}
    assert all(5.0 <= pct <= 50.0 for pct in trails.values())
    rebuys = {item.symbol: item.rebuy_mode() for item in
              registry.select_instruments("binance", "trailing").values()}
    assert rebuys == {"BTCUSDC": "on", "TAOUSDC": "on", "ARBUSDC": "auto"}
    assert set(registry.select_instruments(role="mt")) == {
        "BINANCE_BTC", "BINANCE_TAO", "BINANCE_ARB"}
    all_syms, all_providers = registry.tracked_price_instruments()
    assert all_syms == [
        "BTCUSDC", "TAOUSDC",
        "HYPEUSDC",
        "SPCX_US_EQ", "NVDA_US_EQ", "RGNT_US_EQ", "ANT_US_EQ", "AMD_US_EQ", "AVGO_US_EQ",
        "ARBUSDC", "ETHUSDC", "SOLUSDC",
        "SPCXxUSD",
    ]
    assert set(all_providers) == set(all_syms)
    # Pure invariant: symmetric conflict detection rejects conflicting venues regardless of whether Binance is involved
    bad_conf = tmp_path / "conflict_instruments.conf"
    bad_conf.write_text(
        section("A", provider="binance", symbol="HYPEUSDC", base="HYPE", quote="USDC")
        + section("B", provider="hyperliquid", symbol="HYPEUSDC", base="HYPE", quote="USDC"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="conflicting providers"):
        registry.tracked_price_instruments(path=bad_conf)
    bad_sym_conf = tmp_path / "conflict_kr_hl.conf"
    bad_sym_conf.write_text(
        section("K", provider="kraken", symbol="XPAIRUSD", base="XPAIR", quote="USD")
        + section("H", provider="hyperliquid", symbol="XPAIRUSD", base="XPAIR", quote="USD"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="conflicting providers"):
        registry.tracked_price_instruments(path=bad_sym_conf)
    assert all_providers == {
        "BTCUSDC": "binance",
        "TAOUSDC": "binance",
        "ARBUSDC": "binance",
        "ETHUSDC": "binance",
        "SOLUSDC": "binance",
        "HYPEUSDC": "hyperliquid",
        "SPCX_US_EQ": "t212",
        "NVDA_US_EQ": "t212",
        "RGNT_US_EQ": "t212",
        "ANT_US_EQ": "t212",
        "AMD_US_EQ": "t212",
        "AVGO_US_EQ": "t212",
        "SPCXxUSD": "kraken",
    }
    arch_syms, arch_prov = registry.tracked_price_instruments(role="archive")
    assert arch_syms == all_syms
    assert arch_prov == all_providers
    krk_trails = {
        item.base: (item.symbol, item.number("trailing.pct"), item.rebuy_mode())
        for item in registry.select_instruments("kraken", "trailing").values()
    }
    assert krk_trails == {}
    assert registry.symbols_for("kraken") == ["SPCXxUSD"]
    # Verify disabled pairs (BINANCE_ADA/KRAKEN_HYPE/KRAKEN_TAO/KRAKEN_ADA/KRAKEN_ANT) and observe-only leaders (ETHUSDC/SOLUSDC/AMD_US_EQ) cannot leak into AI tradables.
    tradable_crypto = registry.discover_tradable_specs(str(ROOT), asset_scope="crypto")
    assert "HYPERLIQUID_HYPE" in tradable_crypto and tradable_crypto["HYPERLIQUID_HYPE"].symbol == "HYPEUSDC"
    assert "KRAKEN_SPCX" in tradable_crypto and tradable_crypto["KRAKEN_SPCX"].symbol == "SPCXxUSD"
    assert "BINANCE_ADA" not in tradable_crypto
    assert "KRAKEN_HYPE" not in tradable_crypto
    assert "KRAKEN_TAO" not in tradable_crypto
    assert "KRAKEN_ADA" not in tradable_crypto
    assert "KRAKEN_ANT" not in tradable_crypto
    assert "BINANCE_ETH" not in tradable_crypto
    assert "BINANCE_SOL" not in tradable_crypto
    tradable_eq = registry.discover_tradable_specs(str(ROOT), asset_scope="equities", include_closed_rth=True)
    assert "T212_AMD" not in tradable_eq
    assert "T212_ANT" not in tradable_eq
    assert set(tradable_eq) == {"T212_SPCX", "T212_NVDA", "T212_AVGO"}  # RGNT temporarily off (dust-adoption churn)

    # Even if kraken/kraken_bot.conf, hyperliquid/hl_bot.conf, or t212/t212_bot.conf exist for symbols
    # disabled via enabled = no in instruments.conf, discover_tradable_specs and t212_bot must honor instruments.conf.
    ws_krk = tmp_path / "kraken"
    ws_krk.mkdir(parents=True, exist_ok=True)
    (ws_krk / "kraken_bot.conf").write_text("KRAKEN_CACHE_PAIRS=HYPEUSD,TAOUSD,ADAUSD\n", encoding="utf-8")
    ws_hl = tmp_path / "hyperliquid"
    ws_hl.mkdir(parents=True, exist_ok=True)
    (ws_hl / "hl_bot.conf").write_text("HL_LIVE_ORDERS=true\nHL_SPOT_TOKEN=HYPE\n", encoding="utf-8")
    ws_t212 = tmp_path / "t212"
    ws_t212.mkdir(parents=True, exist_ok=True)
    (ws_t212 / "t212_bot.conf").write_text(
        "[nvda]\nenabled = yes\nT212_TICKER = NVDA_US_EQ\n\n[spcx]\nenabled = yes\nT212_TICKER = SPCX_US_EQ\n",
        encoding="utf-8",
    )
    raw_inst_txt = (ROOT / "instruments.conf").read_text(encoding="utf-8")
    (tmp_path / "instruments.conf").write_text(raw_inst_txt, encoding="utf-8")
    ws_tradable = registry.discover_tradable_specs(str(tmp_path), asset_scope="crypto")
    assert "HYPERLIQUID_HYPE" in ws_tradable
    assert "KRAKEN_SPCX" in ws_tradable
    assert "KRAKEN_HYPE" not in ws_tradable
    assert "BINANCE_ADA" not in ws_tradable
    assert "KRAKEN_TAO" not in ws_tradable
    assert "KRAKEN_ADA" not in ws_tradable
    assert "KRAKEN_ANT" not in ws_tradable

    # Disabling HYPERLIQUID_HYPE and T212_NVDA in instruments.conf blocks discovery across crypto, equities, and t212_bot.
    import re
    dis_txt = re.sub(
        r"(\[HYPERLIQUID_HYPE\][\s\S]*?\benabled\s*=\s*)yes",
        r"\1no",
        raw_inst_txt,
        count=1,
    )
    dis_txt = re.sub(
        r"(\[T212_NVDA\][\s\S]*?\benabled\s*=\s*)yes",
        r"\1no",
        dis_txt,
        count=1,
    )
    assert dis_txt != raw_inst_txt
    ws_dis = tmp_path / "ws_disabled"
    ws_dis.mkdir(parents=True, exist_ok=True)
    (ws_dis / "hyperliquid").mkdir(parents=True, exist_ok=True)
    (ws_dis / "hyperliquid" / "hl_bot.conf").write_text("HL_LIVE_ORDERS=true\nHL_SPOT_TOKEN=HYPE\n", encoding="utf-8")
    (ws_dis / "t212").mkdir(parents=True, exist_ok=True)
    (ws_dis / "t212" / "t212_bot.conf").write_text(
        "[nvda]\nenabled = yes\nT212_TICKER = NVDA_US_EQ\n\n[spcx]\nenabled = yes\nT212_TICKER = SPCX_US_EQ\n",
        encoding="utf-8",
    )
    (ws_dis / "instruments.conf").write_text(dis_txt, encoding="utf-8")
    ws_crypto_dis = registry.discover_tradable_specs(str(ws_dis), asset_scope="crypto")
    assert "HYPERLIQUID_HYPE" not in ws_crypto_dis
    ws_eq_dis = registry.discover_tradable_specs(str(ws_dis), asset_scope="equities", include_closed_rth=True)
    assert "T212_SPCX" in ws_eq_dis
    assert "T212_NVDA" not in ws_eq_dis
    from botcore import load_local_module
    t212_bot_mod = load_local_module(str(ROOT / "t212"), "t212_bot")
    enabled_t212, skipped_t212 = t212_bot_mod.filter_enabled_assets(
        t212_bot_mod.discover_assets(str(ws_dis / "t212")), workspace_dir=str(ws_dis)
    )
    assert [n for n, _ in enabled_t212] == ["spcx"]
    assert skipped_t212 == [("nvda", "NVDA_US_EQ")]

    # Observe-only mode (enabled = yes + ai.tradable = no): collected by telemetry and tagged [OBSERVE-ONLY] in Section 3A
    obs_syms = registry.observe_only_registry_symbols(str(ROOT))
    dis_syms = registry.disabled_registry_symbols(str(ROOT))
    assert "ANTXUSD" not in obs_syms and "ANTXUSD" in dis_syms
    assert "ADAUSDC" in dis_syms
    assert "HYPEUSD" in dis_syms
    assert "ANT_US_EQ" in obs_syms
    assert "AMD_US_EQ" in obs_syms
    assert "ETHUSDC" in obs_syms
    assert "SOLUSDC" in obs_syms
    assert "BTCUSDC" not in obs_syms
    assert "SPCXXUSD" not in obs_syms
    from orchestratorOS.supervisor.prompt_sections import _format_market_prices_section
    sec3a_lines = "\n".join(
        _format_market_prices_section(
            {
                "BTCUSDC": {"price": 75000.0},
                "ETHUSDC": {"price": 2300.0},
                "SOLUSDC": {"price": 120.0},
                "AMD_US_EQ": {"price": 165.0},
            }
        )
    )
    assert "  * ETHUSDC: Price=$2,300.00 [OBSERVE-ONLY]" in sec3a_lines
    assert "  * SOLUSDC: Price=$120.00 [OBSERVE-ONLY]" in sec3a_lines
    assert "  * AMD_US_EQ: Price=$165.00 [OBSERVE-ONLY]" in sec3a_lines
    assert "  * BTCUSDC: Price=$75,000.00" in sec3a_lines
    assert "BTCUSDC: Price=$75,000.00 [OBSERVE-ONLY]" not in sec3a_lines
    assert registry.is_equity_symbol("SPCX_US_EQ") is True
    assert registry.is_equity_symbol("NVDA_US_EQ") is True
    assert registry.is_equity_symbol("AAPL_EQ") is True
    assert registry.is_equity_symbol("BTCUSDC") is False
    assert registry.is_equity_symbol("TAOUSD") is False
    assert registry.is_equity_symbol(None) is False
    assert registry.is_equity_symbol(True) is False
    custom_eq_conf = tmp_path / "instruments.conf"
    custom_eq_conf.write_text(
        section(
            "T212_AAPL",
            provider="t212",
            symbol="AAPL",
            base="AAPL",
            quote="USD",
            isolation="dedicated",
            market_hours="rth",
        ),
        encoding="utf-8",
    )
    assert registry.is_equity_symbol("AAPL", path=custom_eq_conf) is True


def test_invalid_policy_fails_before_selection(tmp_path):
    overrides = [
        {"role.trailing": "perhaps"}, {"role.trailng": "yes"},
        {"role.trailing": "yes"}, {"role.trailing": "yes", "trailing.pct": "nan"},
        {"role.trailing": "yes", "trailing.pct": "100"},
        {"role.trailing": "yes", "trailing.pct": "13"},
        {"role.trailing": "yes", "trailing.pct": "13", "trailing.rebuy": "maybe"},
        {"role.tradeall_fire": "yes"},
        {"role.tradeall_fire": "yes", "tradeall.kalman_mode": "typo"},
        {"role.kalman_primary": "yes"}, {"symbol": "testusdc"}, {"quote": "USD"},
        {"trail.enabled": "yes"}, {"trail.pct": "13"}, {"tradeall.trade": "yes"},
        {"mt.ref": "last"}, {"mt.typo_key": "5"}, {"ai.tradable": "maybe"},
        {"mt.price_reference": "median"}, {"trend.step_wols_power": "-1"},
    ]
    for override in overrides:
        path = tmp_path / "instruments.conf"
        path.write_text(section(**override), encoding="utf-8")
        with pytest.raises(ValueError):
            registry.symbols_for("binance", path=path)


def test_missing_role_is_not_an_implicit_opt_out(tmp_path):
    path = tmp_path / "instruments.conf"
    path.write_text(section().replace("role.trailing = no\n", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="role.trailing"):
        registry.load_registry(path)


def test_disabled_instrument_is_excluded_from_every_consumer(tmp_path):
    path = tmp_path / "instruments.conf"
    path.write_text(section(enabled="no", **{"role.trailing": "yes", "trailing.pct": "13",
                                             "trailing.rebuy": "yes"}),
                    encoding="utf-8")
    assert registry.symbols_for("binance", path=path) == []
    for role in registry.ROLES:
        assert registry.symbols_for("binance", role, path=path) == []
    assert len(registry.select_instruments(only_enabled=False, path=path)) == 1


def test_market_data_only_does_not_enable_any_order_consumer(tmp_path):
    path = tmp_path / "instruments.conf"
    path.write_text(section(), encoding="utf-8")
    assert registry.symbols_for("binance", path=path) == ["TESTUSDC"]
    for role in registry.ROLES:
        assert registry.symbols_for("binance", role, path=path) == []


def test_single_pair_consumer_rejects_ambiguous_or_empty_selection(tmp_path):
    path = tmp_path / "instruments.conf"
    first = section(**{"role.rtrade": "yes"})
    second = section("BINANCE_OTHER", symbol="OTHERUSDC", base="OTHER", **{"role.rtrade": "yes"})
    for content in (section(), first + second):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="exactly one"):
            registry.single_symbol_for("binance", "rtrade", path=path)
    path.write_text(first, encoding="utf-8")
    assert registry.single_symbol_for("binance", "rtrade", path=path) == "TESTUSDC"


def test_one_new_section_reaches_real_consumers_without_source_edits(tmp_path):
    path = tmp_path / "instruments.conf"
    path.write_text((ROOT / "instruments.conf").read_text() + section(**{
        "role.tradeall_fire": "yes", "tradeall.kalman_mode": "off",
        "role.kalman_primary": "yes", "role.trailing": "yes", "trailing.pct": "18",
        "trailing.rebuy": "yes",
        "role.assetguardian": "yes", "role.archive": "yes",
        "role.mt": "yes", "mt.gain": "9", "mt.lost": "5", "mt.maxage_days": "10",
    }), encoding="utf-8")
    code = textwrap.dedent('''
        import sys
        from pathlib import Path
        import instrument_registry as registry
        registry.DEFAULT_PATH = Path(sys.argv[1])
        assert not any(name in sys.modules for name in ("keys", "providers", "binance.client"))
        import tradeall, assetguardian, trailing_stop
        from binance_api import bapi_client
        from instrument import load_for
        assert "TESTUSDC" in registry.symbols
        assert "TESTUSDC" in tradeall.TRADEALL_FIRE_SYMBOLS
        assert "TESTUSDC" in tradeall.KALMAN_PRIMARY_SYMBOLS
        assert tradeall._kalman_gate_blocks("TESTUSDC", "BUY") == (False, "off", None)
        assert "TESTUSDC" in assetguardian.TRACKED_SYMBOLS
        assert "ARBUSDC" in tradeall.TRADEALL_FIRE_SYMBOLS
        assert "ARBUSDC" in assetguardian.TRACKED_SYMBOLS
        assert "TESTUSDC" in registry.symbols_for("binance", "archive")
        assert "BINANCE_TEST" in load_for("mt")
        bin_cfg = trailing_stop.get_venue_config("binance")
        assert bin_cfg.TRAIL_PCT["TESTUSDC"] == 18
        assert bin_cfg.TRAILING_INSTRUMENTS["TESTUSDC"].base == "TEST"
        assert bapi_client._client is None
    ''')
    result = subprocess.run([sys.executable, "-c", code, str(path)], cwd=ROOT,
                            env=dict(os.environ, BINANCE_API_KEY="", BINANCE_API_SECRET="",
                                     BINANCE_API_KEY_WS="", BINANCE_AUTO_START_WEBSOCKETS="0",
                                     TRADEALL_FIRE_SYMBOLS="ARBUSDC", AG_SYMBOLS="ARBUSDC"),
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_old_symbol_environment_lists_are_not_loaded_anywhere():
    for filename, keys in {
        "config.env": ["TRADEALL_FIRE_SYMBOLS=", "KALMAN_PRIMARY_SYMBOLS=",
                       "KALMAN_GATE_MODE=", "AG_SYMBOLS=", "LONGTREND_NONBINANCE="],
    }.items():
        content = (ROOT / filename).read_text()
        assert not any(key in content for key in keys)


def test_registry_refactor_preserves_existing_mt_values():
    cp = configparser.ConfigParser()
    cp.read(ROOT / "instruments.conf")
    assert cp["BINANCE_BTC"]["mt.buy_budget"] == "250"
    assert cp["BINANCE_TAO"]["mt.max_budget"] == "3500"
    assert cp["BINANCE_ARB"]["mt.max_budget"] == "3500"
    assert cp["KRAKEN_HYPE"]["enabled"] == "no"




def test_resolve_tradable_instrument_filtering_and_variants():

    btc_usd = SimpleNamespace(symbol="BTC/USD", provider_name="kraken", base="BTC", quote="USD", enabled=True)
    btc_eur = SimpleNamespace(symbol="BTC/EUR", provider_name="kraken", base="BTC", quote="EUR", enabled=True)
    hype_usdc = SimpleNamespace(symbol="HYPEUSDC", provider_name="hyperliquid", base="HYPE", quote="USDC", enabled=True)
    disabled_eth = SimpleNamespace(symbol="ETHUSDC", provider_name="binance", base="ETH", quote="USDC", enabled=False)

    inst_map = {
        "KRAKEN_BTC": btc_usd,
        "KRAKEN_BTC_EUR": btc_eur,
        "HYPERLIQUID_HYPE": hype_usdc,
        "BINANCE_ETH": disabled_eth,
    }

    # Rejects junk test symbols and empty/bool
    assert registry.resolve_instrument_spec("", instruments_map=inst_map) is None
    assert registry.resolve_instrument_spec(None, instruments_map=inst_map) is None
    assert registry.resolve_instrument_spec(False, instruments_map=inst_map) is None
    assert registry.resolve_instrument_spec("BTCUSDC", venue=True, instruments_map=inst_map) is None
    assert registry.resolve_instrument_spec("BTCX.T", instruments_map=inst_map) is None
    assert registry.resolve_instrument_spec("BTC.T", instruments_map=inst_map) is None

    # Disabled instrument not returned
    assert registry.resolve_instrument_spec("ETHUSDC", instruments_map=inst_map) is None

    # Exact symbol and variant matching
    assert registry.resolve_instrument_spec("BTC/USD", venue="kraken", instruments_map=inst_map) is btc_usd
    assert registry.resolve_instrument_spec("BTCUSD", venue="kraken", instruments_map=inst_map) is btc_usd
    assert registry.resolve_instrument_spec("BTCUSDT", venue="kraken", instruments_map=inst_map) is btc_usd
    assert registry.resolve_instrument_spec("BTC", venue="kraken", instruments_map=inst_map) is btc_usd

    # Quote isolation: BTC/EUR should resolve to btc_eur, not btc_usd
    assert registry.resolve_instrument_spec("BTC/EUR", venue="kraken", instruments_map=inst_map) is btc_eur
    assert registry.resolve_instrument_spec("BTCEUR", venue="kraken", instruments_map=inst_map) is btc_eur

    # Venue filtering
    assert registry.resolve_instrument_spec("HYPEUSDC", venue="hyperliquid", instruments_map=inst_map) is hype_usdc
    assert registry.resolve_instrument_spec("HYPEUSDC", venue="kraken", instruments_map=inst_map) is None


def test_load_tradable_instruments_duplicate_kraken_base(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "instrument_registry.discover_kraken_cache_pairs",
        lambda ws: [("BTC/USD", "BTC", "USD"), ("BTC/EUR", "BTC", "EUR")]
    )
    monkeypatch.setattr("instrument_registry.load_registry", lambda path: {})
    specs = registry.discover_tradable_specs(str(tmp_path), asset_scope="crypto")
    assert "KRAKEN_BTC" in specs
    assert "KRAKEN_BTC/EUR" in specs
    res = load_tradable_instruments(str(tmp_path), asset_scope="crypto")
    assert "KRAKEN_BTC" in res
    assert "KRAKEN_BTC/EUR" in res


def test_provider_ssot_cachemanager_coupling_and_telemetry_resolution(tmp_path):

    now = time.time()
    price_cache = tmp_path / "cache_current_price.json"
    price_cache.write_text(
        json.dumps({
            "timestamp": now,
            "items": {
                "HYPEUSDC": {"symbol": "HYPEUSDC", "price": 41.25, "timestamp": now},
                "HYPEUSD": {"symbol": "HYPEUSD", "price": 41.10, "timestamp": now},
                "ADAUSD": {"symbol": "ADAUSD", "price": 0.725, "timestamp": now},
            },
        }),
        encoding="utf-8",
    )

    trend_cache = tmp_path / "cache_short_trend.json"
    trend_cache.write_text(
        json.dumps({
            "timestamp": now,
            "items": {
                "HYPEUSDC": {"symbol": "HYPEUSDC", "trend": 0.42, "timestamp": now},
                "HYPEUSD": {"symbol": "HYPEUSD", "trend": -0.18, "timestamp": now},
                "ADAUSD": {"symbol": "ADAUSD", "trend": 0.11, "timestamp": now},
            },
        }),
        encoding="utf-8",
    )

    hist_points = [
        {"timestamp": int((now - (11 - i) * 300) * 1000), "price": 40.0 + i * 0.1}
        for i in range(12)
    ]
    (tmp_path / "cache_24_price_HYPEUSDC.json").write_text(
        json.dumps({"timestamp": now, "items": hist_points}),
        encoding="utf-8",
    )

    boom_cli = SimpleNamespace(
        spot_mid=lambda pair: (_ for _ in ()).throw(AssertionError("should have used SSOT cache")),
        last_price=lambda pair: (_ for _ in ()).throw(AssertionError("should have used SSOT cache")),
    )
    hl_prov = HyperliquidProvider(token="HYPE", live_enabled=False)
    hl_prov._client = boom_cli
    hl_prov._spot_pair = "@107"
    hl_prov._ssot_price_cache_path = str(price_cache)
    hl_prov._ssot_trend_cache_path = str(trend_cache)
    hl_prov._ssot_24price_cache_dir = str(tmp_path)

    kr_prov = KrakenProvider(client=boom_cli)
    kr_prov._ssot_price_cache_path = str(price_cache)
    kr_prov._ssot_trend_cache_path = str(trend_cache)
    kr_prov._ssot_24price_cache_dir = str(tmp_path)

    # Venue-isolated SSOT reads: HL gets HYPEUSDC (41.25), Kraken gets HYPEUSD (41.10) & ADAUSD (0.725)
    assert hl_prov.get_current_price("HYPE") == pytest.approx(41.25)
    assert hl_prov.get_current_price("HYPEUSDC") == pytest.approx(41.25)
    assert kr_prov.get_current_price("HYPEUSD") == pytest.approx(41.10)
    assert kr_prov.get_current_price("ADAUSD") == pytest.approx(0.725)

    # 24h history read from cache_24_price_HYPEUSDC.json
    hist = hl_prov.get_price_history("HYPEUSDC", 2.0)
    assert hist is not None and len(hist) == 12

    # Short-trend slope resolution lives canonically in CacheShortTrendManager (decoupled from providers)

    hl_snap = CacheShortTrendManager.read_ssot_short_trend_file(
        str(trend_cache), hl_prov._ssot_symbol_candidates("HYPEUSDC")
    )
    kr_hype_snap = CacheShortTrendManager.read_ssot_short_trend_file(
        str(trend_cache), kr_prov._ssot_symbol_candidates("HYPEUSD")
    )
    kr_ada_snap = CacheShortTrendManager.read_ssot_short_trend_file(
        str(trend_cache), kr_prov._ssot_symbol_candidates("ADAUSD")
    )
    assert CacheShortTrendManager.extract_slope(hl_snap, "HYPEUSDC") == pytest.approx(0.42)
    assert CacheShortTrendManager.extract_slope(kr_hype_snap, "HYPEUSD") == pytest.approx(-0.18)
    assert CacheShortTrendManager.extract_slope(kr_ada_snap, "ADAUSD") == pytest.approx(0.11)

    # Inside live_price_fetch_context (used by cacheManager & cachetrend pollers), SSOT cache is bypassed
    with live_price_fetch_context():
        assert hl_prov._cached_current_price("HYPEUSDC") is None
        assert kr_prov._cached_current_price("HYPEUSD") is None

    # Telemetry collectors resolve venues via SSOT registry
    assert venue_for_symbol("HYPEUSDC") == "hyperliquid"
    assert venue_for_symbol("HYPEUSD") == "kraken"
    assert venue_for_symbol("ADAUSD") == "kraken"
    assert venue_for_symbol("TAOUSDC") == "binance"
    assert venue_for_symbol("SUIUSD") == "binance"
    assert _has_hyperliquid_instrument("HYPEUSDC") is True
    assert _has_hyperliquid_instrument("HYPEUSD") is True
    assert _has_hyperliquid_instrument("ADAUSD") is False

    # SSOT orderbook payload normalization and collector reference price coupling

    assert resolve_ssot_price_from_cache("HYPEUSDC", cache_dir=str(tmp_path), now_ts=now) == pytest.approx(41.25)
    assert resolve_ssot_price_from_cache("ADAUSD", cache_dir=str(tmp_path), now_ts=now) == pytest.approx(0.725)

    hl_book = MarketDataProvider.normalize_orderbook_payload({
        "levels": [[{"px": "41.20", "sz": "10"}], [{"px": "41.30", "sz": "12"}]]
    })
    assert hl_book == {"bids": [(41.2, 10.0)], "asks": [(41.3, 12.0)]}

    kr_book = MarketDataProvider.normalize_orderbook_payload({
        "result": {"ADAUSD": {"bids": [["0.724", "1000", 123]], "asks": [["0.726", "1200", 123]]}}
    })
    assert kr_book == {"bids": [(0.724, 1000.0)], "asks": [(0.726, 1200.0)]}

    ob_col = OrderbookDepthCollector(cache_dir=str(tmp_path))
    assert ob_col._resolve_ssot_price("HYPEUSDC", now=now) == pytest.approx(41.25)

    # Shared SSOT fills cache for Hyperliquid (cache_trade_hyperliquid.json)
    now_ms = int(now * 1000)
    hl_fills_cache = tmp_path / "cache_trade_hyperliquid.json"
    hl_prov._ssot_fills_cache_path = str(hl_fills_cache)
    hl_prov.write_ssot_fills_cache("HYPEUSDC", str(hl_fills_cache), [
        {"coin": "@107", "oid": 991, "side": "B", "px": "40.5", "sz": "2.0", "time": now_ms - 5000},
        {"coin": "@107", "oid": 991, "side": "B", "px": "41.5", "sz": "2.0", "time": now_ms - 4000},
    ])
    cached_orders = hl_prov.get_orders("HYPEUSDC", "BUY", 3600.0)
    assert len(cached_orders) == 1
    assert cached_orders[0]["orderId"] == "991"
    assert cached_orders[0]["price"] == pytest.approx(41.0)
    assert cached_orders[0]["qty"] == pytest.approx(4.0)
    hl_prov.invalidate_ssot_fills_cache("HYPEUSDC", str(hl_fills_cache))
    assert hl_prov._fills_from_cache("HYPEUSDC") is None

    # parse_ssot_price_point must never treat timestamp element [0] as price when [1] is None/0
    assert CachePriceManagerBase.parse_ssot_price_point([1700000000000, None], fallback_ts=1700000000000) is None
    assert CachePriceManagerBase.parse_ssot_price_point([1700000000000, 0.0], fallback_ts=1700000000000) is None
    assert CachePriceManagerBase.parse_ssot_price_point([[1700000000000, 42.5]], fallback_ts=1700000000000) == (1700000000000, 42.5)

    # _ssot_symbol_candidates rejects bool and maps Kraken XXBTZUSD -> BTCUSD / XBTUSD
    assert kr_prov._ssot_symbol_candidates(True) == ()  # type: ignore[arg-type]
    assert "BTCUSD" in kr_prov._ssot_symbol_candidates("XXBTZUSD")
    assert "XBTUSD" in kr_prov._ssot_symbol_candidates("XXBTZUSD")

    # _resolve_configured_venue & _is_multi_venue_base inspect dict-based load_registry() without AttributeError
    orig_load = registry.load_registry
    try:
        registry.load_registry = lambda path=None: {
            "KRAKEN_SOL": SimpleNamespace(symbol="SOLUSD", base="SOL", quote="USD", provider="kraken", enabled=True),
            "HL_SOL": SimpleNamespace(symbol="SOLUSDC", base="SOL", quote="USDC", provider="hyperliquid", enabled=False),
        }
        assert registry.venue_for_symbol("SOLUSD") == "kraken"
        assert registry.venue_for_symbol("SOLUSDC") == "hyperliquid"
        assert obd_mod._is_multi_venue_base("SOLUSD") is True
        assert obd_mod._has_hyperliquid_instrument("SOLUSD") is True
    finally:
        registry.load_registry = orig_load


def test_registry_execution_independence_and_layered_binding(tmp_path):

    # 1. AST hygiene: instrument_registry has zero imports of execution/cache/intelligence layers and zero reload()
    reg_src = (ROOT / "instrument_registry.py").read_text(encoding="utf-8")
    tree = ast.parse(reg_src)
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint({"instrument", "providers", "state_io", "intelligence", "cacheprice", "binance_api"})
    assert "reload(" not in reg_src
    assert "load_env_file_defaults" not in reg_src
    assert "._provider" not in reg_src and '"_provider"' not in reg_src
    assert "_live_enabled" not in reg_src
    assert "_order_validity" not in reg_src

    # 2. InstrumentSpec.with_execution_policy and InstrumentSpec.param are pure value transformations
    spec = InstrumentSpec(
        name="T212_NVDA",
        provider="t212",
        symbol="NVDA_US_EQ",
        base="NVDA",
        quote="USD",
        enabled=True,
        isolation="own_ledger",
        market_hours="rth",
        params={"mt.buy_budget": "300"},
    ).with_execution_policy(live_enabled=True, order_validity="DAY")
    assert spec.param("mt", "buy_budget", None, float) == pytest.approx(300.0)
    assert spec.param("execution", "live_enabled") == "true"
    assert spec.param("execution", "order_validity") == "DAY"

    # 3. Instrument.from_spec binds provider and forwards per-order order_validity without mutating provider state
    captured_kwargs = {}
    fake_t212 = SimpleNamespace(
        name="t212",
        validate_symbol=DummySpotExecutionProvider("fake", reject_empty_symbol=True).validate_symbol,
        guards_internally=lambda: True,
        is_execution_enabled=lambda: True,
        place_order=lambda symbol, side, price, qty, **kwargs: (
            captured_kwargs.update(kwargs) or {"orderId": "t212_1", "status": "FILLED"}
        ),
    )
    inst = Instrument.from_spec(spec, api=SingleProviderApi(fake_t212))
    assert inst.spec is spec
    res = inst.place("BUY", 120.0, 2.0, market=True)
    assert res["orderId"] == "t212_1"
    assert captured_kwargs.get("order_validity") == "DAY"
    assert captured_kwargs.get("live_enabled") is True

    # 4. cacheprice.resolve_cached_symbol_price resolves orderbook fallback without intelligence collector imports
    telem_dir = tmp_path / "telemetry"
    telem_dir.mkdir(parents=True, exist_ok=True)
    (telem_dir / "orderbook_depth_SOLUSDC.json").write_text(
        json.dumps({"symbol": "SOLUSDC", "best_bid": 149.5, "best_ask": 150.5}),
        encoding="utf-8",
    )
    assert resolve_cached_symbol_price("SOLUSDC", venue="binance", base="SOL", quote="USDC", cache_dir=str(tmp_path)) == pytest.approx(150.0)


# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def test_marketapi_place_inherits_instrument_params_from_instrument_registry_bool_iter28_s4(monkeypatch):
    """[ITER28 #4] MarketApi.place inherits instrument params from instrument_registry & bool rejections."""
    # 4. MarketApi.place inherits instrument params from instrument_registry & bool rejections
    captured_bypasses = []
    orig_margins = dict(order_guard._load_margins())
    monkeypatch.setattr(order_guard, "_load_margins", lambda: orig_margins)
    monkeypatch.setattr(order_guard, "daily_limit_guard", lambda *a, **k: (True, None))
    set_profit_gate(monkeypatch, lambda *a, **k: (captured_bypasses.append(set(k.get("bypass_guards") or set())) or True))
    monkeypatch.setattr(
        registry,
        "select_instruments",
        lambda prov=None: {
            "KRAKEN:TAOUSD": SimpleNamespace(
                symbol="TAOUSD",
                base="TAO",
                quote="USD",
                params={"bypass_guards": "GI_WHALE"},
            )
        },
    )

    mapi = MarketApi([DummySpotExecutionProvider(symbol="TAOUSD", order_id="ord-28", free_bal=1000.0)])
    res_place = mapi.place(
        "TAOUSD", "BUY", 100.0, 1.0,
        provider_name="kraken", smart=False, wait_for_trend=False, caller_owns_retry=True,
    )
    assert res_place is not None
    assert len(captured_bypasses) == 1
    assert "gi_whale" in captured_bypasses[0]

    with pytest.raises(ValueError):
        mapi.latest_fill_price("TAOUSD", "BUY", True, provider_name="kraken")

def test_instrumentspec_programmatic_non_string_and_mixed_case_params_iter97_s1():
    """[ITER97 #1] InstrumentSpec programmatic non-string and mixed-case params handling."""
    # 1. InstrumentSpec programmatic non-string and mixed-case params handling
    spec = InstrumentSpec(
        name="BTC",
        provider="binance",
        symbol="BTCUSDC",
        base="BTC",
        quote="USDC",
        enabled=True,
        isolation="own_ledger",
        market_hours="24x7",
        params={"ROLE.MT": True, "TRAILING.PCT": 1.5, "trailing.rebuy": False},
    )
    assert spec.has_role("mt") is True
    assert spec.number("trailing.pct") == pytest.approx(1.5)
    assert spec.rebuy_mode() == "off"

def test_scan_backtest_ranges_rejects_bool_int_path_and_strips_trailing_iter139_s1(tmp_path):
    """[ITER139 #1] scan_backtest_ranges rejects bool/int path and strips trailing semicolon comments."""
    # 1. scan_backtest_ranges rejects bool/int path and strips trailing semicolon comments
    assert scan_backtest_ranges(True) == {}  # type: ignore[arg-type]
    assert scan_backtest_ranges(1) == {}  # type: ignore[arg-type]
    conf_file = tmp_path / "instruments.conf"
    conf_file.write_text(
        "[BINANCE_BTC]\n# BACKTEST: 5.0, 6.0, 7.0 ; inline INI comment\nmt.gain = 6.0\n",
        encoding="utf-8",
    )
    assert scan_backtest_ranges(str(conf_file)) == {"BINANCE_BTC.mt.gain": ["5.0", "6.0", "7.0"]}

def test_instrument_registry_select_instruments_accepts_provider_object_with_name_and_iter162_s4():
    """[ITER162 #4] instrument_registry: select_instruments accepts provider object with .name and rejects empty string provider."""
    # 4. instrument_registry: select_instruments accepts provider object with .name and rejects empty string provider
    selected = registry.select_instruments(SimpleNamespace(name="Binance"))
    assert len(selected) > 0
    with pytest.raises(ValueError):
        registry.select_instruments("   ")

def test_symbols_validate_ordertype_validate_symbols_and_validate_params_with_case_slash_iter167_s1():
    """[ITER167 #1] symbols.validate_ordertype, validate_symbols, and validate_params with case/slash/string inputs."""
    # 1. symbols.validate_ordertype, validate_symbols, and validate_params with case/slash/string inputs
    valid_sym = registry.symbols[0]
    registry.validate_ordertype("b")
    registry.validate_ordertype(" sell ")
    registry.validate_symbols(f" {valid_sym.lower()} ")
    registry.validate_params("b", f" {valid_sym.lower()} ", price="100.5", qty="0.25")
    with pytest.raises(ValueError):
        registry.validate_params("BUY", valid_sym, price=True, qty=1.0)
    with pytest.raises(ValueError):
        registry.validate_params("BUY", valid_sym, price="nan", qty=1.0)


def test_live_instruments_conf_matches_strict_copy_paste_template():
    """Live instruments.conf must obey the zero-default base schema, canonical key order, and column alignment."""
    issues = registry.validate_instruments_conf_strict(ROOT / "instruments.conf")
    assert issues == [], "Strict instruments.conf template violations:\n" + "\n".join(issues)


def test_strict_template_validator_catches_missing_reordered_unknown_and_unaligned_keys(tmp_path):
    """Adding a new instrument with missing mandatory fields, wrong order, typos, or bad alignment must fail."""
    def _canonical_section(**overrides):
        base = {
            "provider": "binance",
            "symbol": "TESTUSDC",
            "base": "TEST",
            "quote": "USDC",
            "enabled": "yes",
            "isolation": "own_ledger",
            "market_hours": "24x7",
            "role.mt": "yes",
            "role.tradeall_fire": "yes",
            "role.kalman_primary": "no",
            "role.trailing": "yes",
            "role.assetguardian": "no",
            "role.archive": "yes",
            "role.rtrade": "no",
            "ai.tradable": "yes",
            "tradeall.kalman_mode": "strict",
            "trend.step_wols_power": "2.0",
            "trend.fast_window_sec": "222.0",
            "trailing.pct": "25.0",
            "trailing.rebuy": "auto",
            "mt.gain": "8.0",
            "mt.lost": "4.0",
            "mt.maxage_days": "14",
            "mt.price_reference": "last",
            "mt.buy_budget": "250",
            "mt.max_budget": "3500",
        }
        base.update(overrides)
        w = registry.CANONICAL_KEY_WIDTH
        lines = ["[BINANCE_TEST]"]
        for k in registry.CANONICAL_KEY_ORDER:
            if k in base and base[k] is not None:
                lines.append(f"{k:<{w}} = {base[k]}")
        return "\n".join(lines) + "\n"

    # Valid canonical copy-paste section passes with zero issues
    good = tmp_path / "good.conf"
    good.write_text(_canonical_section(), encoding="utf-8")
    assert registry.validate_instruments_conf_strict(good) == []

    # 1. Missing ai.tradable (no implicit default allowed)
    p = tmp_path / "no_ai.conf"
    p.write_text(_canonical_section(**{"ai.tradable": None}), encoding="utf-8")
    assert any("ai.tradable" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 2. Missing mt.buy_budget / mt.max_budget when role.mt=yes (prevents uncapped qty=1 buys)
    p = tmp_path / "no_budget.conf"
    p.write_text(_canonical_section(**{"mt.buy_budget": None, "mt.max_budget": None}), encoding="utf-8")
    errs = registry.validate_instruments_conf_strict(p)
    assert any("mt.buy_budget" in msg and "mt.max_budget" in msg for msg in errs)

    # 3. Wrong attribute order (swapping symbol before provider)
    p = tmp_path / "reordered.conf"
    raw = _canonical_section().splitlines()
    raw[1], raw[2] = raw[2], raw[1]
    p.write_text("\n".join(raw) + "\n", encoding="utf-8")
    assert any("canonical copy-paste order" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 4. Misaligned '=' column
    p = tmp_path / "unaligned.conf"
    p.write_text(_canonical_section().replace("provider              = binance", "provider = binance"), encoding="utf-8")
    assert any("alignment mismatch" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 5. Obsolete mt.ref or unknown typo key rejected at load time
    p = tmp_path / "obsolete_ref.conf"
    p.write_text(_canonical_section().replace("mt.price_reference", "mt.ref            "), encoding="utf-8")
    assert any("mt.ref" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 6. Orphan tradeall.kalman_mode when role.tradeall_fire=no
    p = tmp_path / "orphan_kalman.conf"
    p.write_text(_canonical_section(**{"role.tradeall_fire": "no"}), encoding="utf-8")
    assert any("tradeall.kalman_mode is forbidden" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 7. Dangling # BACKTEST: comment not immediately above a numeric key
    p = tmp_path / "dangling_bt.conf"
    p.write_text(
        _canonical_section().replace("mt.price_reference", "# BACKTEST: 1, 2\nmt.price_reference"),
        encoding="utf-8",
    )
    assert any("BACKTEST" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 8. Orphan trailing.* forbidden when role.trailing=no
    p = tmp_path / "orphan_trailing.conf"
    p.write_text(_canonical_section(**{"role.trailing": "no"}), encoding="utf-8")
    assert any("forbidden when role.trailing=no" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 9. Orphan mt.* forbidden when role.mt=no
    p = tmp_path / "orphan_mt.conf"
    p.write_text(_canonical_section(**{"role.mt": "no"}), encoding="utf-8")
    assert any("forbidden when role.mt=no" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 10. Missing trend.fast_window_sec rejected (no hidden default)
    p = tmp_path / "no_fast_window.conf"
    p.write_text(_canonical_section(**{"trend.fast_window_sec": None}), encoding="utf-8")
    assert any("trend.fast_window_sec" in msg for msg in registry.validate_instruments_conf_strict(p))

    # 11. Obsolete mt.hardtp rejected fail-closed
    p = tmp_path / "obsolete_hardtp.conf"
    p.write_text(_canonical_section() + "mt.hardtp             = 17\n", encoding="utf-8")
    assert any("mt.hardtp" in msg for msg in registry.validate_instruments_conf_strict(p))

