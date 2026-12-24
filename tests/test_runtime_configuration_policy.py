import ast
import credentials
import order_guard
import os
import pytest
import re
import subprocess
import sys
import textwrap
import tomllib
import unittest
from binance_api import bapi_client
from botcore import resolve_cli_env_path
from pathlib import Path
from tests.conftest import TempDirTestCase, preserved_runtime_modules, stop_poll_loop_after_publish
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from verify_tools.direct_order_api_inventory import inventory, scan_direct_calls
from verify_tools.fallback_probe_inventory import count_probes
from verify_tools.ownership_inventory import build_inventory, find_overlaps
from verify_tools.pre_commit_gate import (
    DETERMINISTIC_GATES,
    OPERATIONAL_THRESHOLD_RUNTIME_FILES,
    REQUIRED_OPERATIONAL_CONFIG_KEYS,
    audit_static_config_policy,
)
from verify_tools.ssot_ast_audit import (
    audit_bespoke_atomic_writers,
    audit_fallback_probes_ast,
    audit_removed_shim_imports_ast,
)
from verify_tools.translation_audit import TEXT_FILENAMES, TEXT_SUFFIXES


ROOT = Path(__file__).resolve().parents[1]


def test_market_alerts_and_hyperliquid_provider_use_shared_env_stack():
    market = (ROOT / "market_monitor/pricewatcher.py").read_text(encoding="utf-8")
    provider = (ROOT / "providers/hyperliquid_provider.py").read_text(encoding="utf-8")
    assert "load_env_stack(" in market
    assert "from dotenv import" not in market
    assert "load_isolated_venue_cfg(" in provider
    assert "load_env_stack(" not in provider
    assert 'load_dotenv(os.path.join(_HL_DIR' not in provider


def test_venue_env_examples_do_not_duplicate_root_shared_secrets():
    shared_root_keys = {
        "SMTP_USERNAME",
        "SMTP_PASSWORD",
        "ALERT_TO_EMAIL",
        "PHONE_ALERT_URL",
        "NTFY_TOPIC",
        "CMC_API_KEY",
        "PIA_USER",
        "PIA_PASS",
    }
    for rel in (
        "binance_api/.env.example",
        "kraken/.env.example",
        "hyperliquid/.env.example",
        "t212/.env.example",
    ):
        lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
        defined = {
            line.split("=", 1)[0].strip()
            for line in lines
            if "=" in line and not line.lstrip().startswith("#")
        }
        overlap = sorted(defined & shared_root_keys)
        assert not overlap, f"{rel} duplicates root shared secrets: {overlap}"


def test_operational_thresholds_have_one_versioned_source():
    assert REQUIRED_OPERATIONAL_CONFIG_KEYS
    rel_targets = ["config.env", *sorted(OPERATIONAL_THRESHOLD_RUNTIME_FILES)]
    violations = audit_static_config_policy(ROOT, rel_paths=rel_targets)
    assert violations == [], f"Operational threshold SSOT violations: {violations}"


def test_specialized_atomic_writers_are_explicitly_bounded():
    # All bespoke atomic writers across the production fleet are fully migrated to state_io
    tracked = subprocess.check_output(
        ["git", "ls-files", "*.py"], cwd=ROOT, text=True,
    ).splitlines()
    violations = audit_bespoke_atomic_writers(ROOT, rel_paths=tracked)
    assert violations == [], f"Bespoke atomic writers detected: {violations}"


def test_dead_trade_cache_manager_is_archived_not_packaged():
    assert (ROOT / "archive/legacy_archive.tar.gz").is_file()
    assert not (ROOT / "tradeCacheManager.py").exists()
    packaging = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"tradeCacheManager"' not in packaging


def test_tracked_order_compatibility_shim_is_removed_after_consumer_migration():
    assert not (ROOT / "archive/providers_tracked_order.py").exists()
    assert not (ROOT / "providers/tracked_order.py").exists()
    assert audit_removed_shim_imports_ast(ROOT) == []


def test_live_launcher_env_defaults_are_location_based(monkeypatch):
    monkeypatch.delenv("ENV_FILE", raising=False)
    assert resolve_cli_env_path("/tmp/venue_dir/launcher.py", []) == "/tmp/venue_dir/.env"
    for relative in (
        "kraken/kraken_bot.py",
        "hyperliquid/hl_bot.py",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert 'os.environ.get("ENV_FILE", ".env")' not in text
        assert (
            'os.path.dirname(__file__), ".env"' in text
            or "resolve_cli_env_path(__file__" in text
            or "load_cli_env_stack(__file__" in text
        )


def test_live_venue_credentials_use_complete_profile_resolver():
    files = (
        "kraken/kraken_bot.py",
        "kraken/kraken_xstock_watch.py",
        "providers/kraken_provider.py",
        "t212/ipo.py",
        "t212/t212_bot.py",
        "t212/t212_status.py",
        "providers/t212_provider.py",
    )
    for relative in files:
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "_credentials" in text
        assert (
            "_credentials(" in text
            or "build_kraken_client(" in text
            or "build_t212_client_from_env(" in text
        )


def test_production_direct_order_boundaries_match_reviewed_allowlist():
    report = inventory()
    assert report["unapproved"] == []
    assert report["stale_allowlist"] == []


def test_new_direct_submit_is_detected(tmp_path: Path):
    path = tmp_path / "new_strategy.py"
    path.write_text(
        "def trade(client):\n    return client.order_market_buy(symbol='BTCUSDC', quantity=1)\n",
        encoding="utf-8",
    )
    calls = scan_direct_calls(tmp_path)
    assert {(call.path, call.function, call.method) for call in calls} == {
        ("new_strategy.py", "trade", "order_market_buy"),
    }


def test_production_fallback_probes_match_the_frozen_counts():
    """Zero Static Fallbacks as a gate: the repository holds exactly the probes frozen on 9 Dec 2026."""
    assert audit_fallback_probes_ast() == []
    assert "fallback_probes_ast" in {gate.name for gate in DETERMINISTIC_GATES}


def test_a_new_fallback_probe_fails_and_a_frozen_count_only_goes_down(tmp_path: Path):
    source = textwrap.dedent(
        """
        def run(provider, retry_mod, api, order):
            limit = getattr(provider, "MAX_ORDERS", 5)
            flagged = hasattr(provider, "SUPPORTS_X")
            process = getattr(retry_mod, "process_once", None)
            if hasattr(api, "_mock_name"):
                return None
            # Not probes of a name the code defines: a required read and an optional field of a record.
            return limit, flagged, process, getattr(provider, "MAX_ORDERS"), getattr(order, "price", None)
        """
    )
    held = {"constant": 2, "module": 1, "mock": 1}
    assert count_probes(ast.parse(source)) == held
    (tmp_path / "tests").mkdir()
    for rel in ("bot.py", "tests/test_bot.py"):  # Test code is not production code.
        (tmp_path / rel).write_text(source, encoding="utf-8")

    new = audit_fallback_probes_ast(tmp_path, frozen={})
    assert len(new) == 3 and all(line.startswith("bot.py: ") and "frozen at 0" in line for line in new)
    assert audit_fallback_probes_ast(tmp_path, ["bot.py", "tests/test_bot.py"], frozen={"bot.py": held}) == []
    # A probe was removed: its count follows it down, on a full scan and on the staged file alike.
    for rel_paths in (None, ["bot.py"]):
        (stale,) = audit_fallback_probes_ast(tmp_path, rel_paths, frozen={"bot.py": {**held, "mock": 2}})
        assert "frozen at 2 but 1 found" in stale
    # Only a full scan can tell that a file with a frozen count is gone.
    frozen = {"bot.py": held, "gone.py": {"mock": 1}}
    (gone,) = audit_fallback_probes_ast(tmp_path, frozen=frozen)
    assert gone.startswith("gone.py: ") and audit_fallback_probes_ast(tmp_path, ["bot.py"], frozen=frozen) == []


def _tracked_text_files():
    output = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT,
    ).decode("utf-8")
    for relative in output.split("\0"):
        if not relative:
            continue
        path = ROOT / relative
        if not path.is_file():
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_FILENAMES:
            yield path


def test_tracked_text_files_use_unix_line_endings():
    offenders = [
        str(path.relative_to(ROOT))
        for path in _tracked_text_files()
        if b"\r" in path.read_bytes()
    ]
    assert offenders == [], f"tracked text files contain CR/CRLF: {offenders}"


def _write_inv(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _ownership_fixture(root: Path) -> Path:
    _write_inv(root, "procs.conf", """
dn_bot.py$|x|x|DN|||bot
kraken_bot.py|x|x|Kraken|||bot
kraken/trailing_stop.py|x|x|Trail|||bot
monitortrades.py|x||MT|||fleet
""")
    _write_inv(root, "config.txt", "trade_enabled=true\n")
    _write_inv(root, "config.env", "BINANCE_ACCOUNT_REF=binance-main\n")
    _write_inv(root, "kraken/kraken_bot.conf", """
KRAKEN_PAIR=HYPEUSD
STRAT_EXECUTE=true
KRAKEN_ACCOUNT_REF=kraken-main
""")
    _write_inv(root, "kraken/.env", "KRAKEN_LIVE_ORDERS=true\n")
    _write_inv(root, "kraken/trailing_stop.conf", "KRAKEN_TRAILING_ENABLED=true\n")
    _write_inv(root, "hyperliquid/hl_bot.conf", """
HL_COIN=HYPE
HL_SPOT_TOKEN=HYPE
STRAT_EXECUTE=true
HL_LIVE_ORDERS=true
""")
    _write_inv(root, "instruments.conf", """
[KRAKEN_HYPE]
provider=kraken
symbol=HYPEUSD
base=HYPE
quote=USD
enabled=yes
mt.gain=9

[HYPERLIQUID_HYPE]
provider=hyperliquid
symbol=HYPEUSDC
base=HYPE
quote=USDC
enabled=no
mt.gain=9
""")
    _write_inv(root, "binance_api/trailing_stop.conf", "TRAILING_ENABLED=false\n")
    return root


class OwnershipInventoryTest(TempDirTestCase):
    def test_two_primary_kraken_owners_are_warning_but_trailing_is_protective(self):
        root = _ownership_fixture(Path(self.tmp))
        owners = build_inventory(root)
        overlap = next(
            item for item in find_overlaps(owners)
            if item["venue"] == "kraken" and item["symbol"] == "HYPEUSD"
        )
        self.assertEqual(overlap["severity"], "warning")
        self.assertEqual(set(overlap["primary_owners"]), {"kraken-spot-dca", "monitortrades:KRAKEN_HYPE"})
        self.assertIn("kraken-trailing", overlap["owners"])

    def test_running_scope_omits_disabled_dn_and_non_running_trailing(self):
        root = _ownership_fixture(Path(self.tmp))
        owners = build_inventory(root, commands=["python3 kraken_bot.py", "python monitortrades.py"])
        dn = next(owner for owner in owners if owner.owner_id == "hyperliquid-dn")
        self.assertTrue(dn.configured)
        self.assertTrue(dn.live_enabled)
        self.assertFalse(dn.active(require_running=True))
        overlap = next(
            item for item in find_overlaps(owners, require_running=True)
            if item["venue"] == "kraken"
        )
        self.assertNotIn("kraken-trailing", overlap["owners"])

    def test_running_scope_detects_owner_started_outside_manifest(self):
        root = _ownership_fixture(Path(self.tmp))
        owners = build_inventory(root, commands=["python3 hl_bot.py"])
        spot = next(owner for owner in owners if owner.owner_id == "hyperliquid-spot-dca")
        self.assertFalse(spot.configured)
        self.assertTrue(spot.live_enabled)
        self.assertTrue(spot.active(require_running=True))

    def test_explicit_monitortrades_account_removes_false_conflict(self):
        root = _ownership_fixture(Path(self.tmp))
        instruments = root / "instruments.conf"
        instruments.write_text(
            instruments.read_text(encoding="utf-8").replace(
                "enabled=yes\nmt.gain=9",
                "enabled=yes\nownership.account_ref=kraken-spare\nmt.gain=9",
                1,
            ),
            encoding="utf-8",
        )
        owners = build_inventory(root)
        warnings = [
            item for item in find_overlaps(owners)
            if item["severity"] == "warning" and item["venue"] == "kraken"
        ]
        self.assertEqual(warnings, [])

    def test_same_coordination_domain_is_informational_not_warning(self):
        root = _ownership_fixture(Path(self.tmp))
        _write_inv(root, "procs.conf", """
tradeall.py|x||tradeall|||fleet
monitortrades.py|x||monitortrades|||fleet
""")
        _write_inv(root, "instruments.conf", """
[BINANCE_BTC]
provider=binance
symbol=BTCUSDC
base=BTC
quote=USDC
enabled=yes
mt.gain=5
""")
        overlaps = find_overlaps(build_inventory(root))
        overlap = next(item for item in overlaps if item["venue"] == "binance")
        self.assertEqual(overlap["severity"], "info")
        self.assertEqual(overlap["primary_coordination_domains"], ["binance-order-pipeline"])

    def test_config_txt_trade_enabled_false_overrides_config_env_true(self):
        root = _ownership_fixture(Path(self.tmp))
        _write_inv(root, "config.env", "BINANCE_ACCOUNT_REF=binance-main\nTRADE_ENABLED=true\n")
        _write_inv(root, "config.txt", "trade_enabled=false\n")
        owners = build_inventory(root)
        mt_owner = next(owner for owner in owners if owner.owner_id == "monitortrades:KRAKEN_HYPE")
        self.assertFalse(mt_owner.live_enabled)


class RuntimeImportSafetyTest(unittest.TestCase):
    def test_provider_layer_imports_without_binance_key_module(self):
        code = textwrap.dedent(
            """
            import importlib

            from providers.t212_provider import T212Provider
            from providers import market_api
            importlib.import_module("t212.t212_client")

            if market_api._bapi is not None:
                raise AssertionError("Binance bapi a fost importat eager")
            T212Provider()
            if market_api.api.provider_by_name("t212") is None:
                raise AssertionError("T212 is missing from the registry after a direct import")

            from binance_api import bapi_ws
            if bapi_ws.api_key_ws:
                raise AssertionError("the test loaded a private key")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=dict(os.environ, BINANCE_AUTO_START_WEBSOCKETS="0", BINANCE_API_KEY_WS=""),
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cache_manager_import_is_network_and_worker_free(self):
        code = textwrap.dedent(
            """
            import threading
            import binance.client

            class ForbiddenClient:
                def __init__(self, *args, **kwargs):
                    raise AssertionError("Binance Client construit la import")

            binance.client.Client = ForbiddenClient
            import cacheManager
            from binance_api import bapi_trades

            forbidden = {
                "BinanceTimeResync", "CacheTradeManager",
                "CacheOrderFilledManager", "CacheOrderOpenManager",
                "CacheCurrentPriceManager", "HyperliquidPriceWS", "KrakenPriceWS",
                "InstantTrendFullEval", "InstantTrendFlush",
            }
            active = {thread.name for thread in threading.enumerate()}
            leaked = sorted(active & forbidden)
            if leaked:
                raise AssertionError(f"thread-uri pornite la import: {leaked}")
            """
        )
        env = dict(os.environ, BINANCE_AUTO_START_WEBSOCKETS="0",
                   BINANCE_API_KEY="", BINANCE_API_SECRET="", BINANCE_API_KEY_WS="")
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_rest_credentials_fail_before_client_construction(self):
        code = textwrap.dedent('''
            from unittest.mock import patch
            from binance_api import bapi_client
            import credentials
            assert credentials.api_key_ws == "", "REST key must not substitute for the Ed25519 key"
            with patch.object(bapi_client, "Client") as client:
                try:
                    bapi_client.getClient()
                except ValueError as exc:
                    assert "BINANCE_API_SECRET" in str(exc)
                else:
                    raise AssertionError("Missing credentials were accepted")
                client.assert_not_called()
        ''')
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=dict(os.environ, BINANCE_API_KEY="test-only", BINANCE_API_SECRET="",
                     BINANCE_API_KEY_WS="", BINANCE_AUTO_START_WEBSOCKETS="0"),
            text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_bapi_client_recvwindow_and_minus_1021_resync_retry(self):
        calls = []

        def _req_retry(method, uri, signed, force_params=False, **kwargs):
            data = kwargs.get("data")
            calls.append(dict(data) if isinstance(data, dict) else data)
            if len(calls) == 1:
                if isinstance(data, dict):
                    data["timestamp"] = 111
                    data["signature"] = "stale_sig"
                err = Exception("Timestamp outside recvWindow")
                err.code = -1021
                raise err
            return {"ok": True, "data": data}

        dummy = SimpleNamespace(
            session=MagicMock(),
            REQUEST_RECVWINDOW=None,
            timestamp_offset=0,
            get_server_time=lambda: {"serverTime": 1_700_000_005_000},
            _request=_req_retry,
        )
        bapi_client._install_recvwindow_retry(dummy)
        with patch.object(bapi_client, "_client", dummy):
            res = dummy._request("get", "https://api.binance.com/api/v3/account", True, data={"symbol": "BTCUSDC"})
        self.assertEqual(res["ok"], True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], {"symbol": "BTCUSDC"})
        self.assertEqual(bapi_client.REQUEST_RECVWINDOW_MS, 30000)

        def _make_html500():
            msg = "Invalid JSON error message from Binance: <html>\r\n<head><title>500 Internal Server Error</title></head>\r\n</html>"
            err = RuntimeError(f"APIError(code=0): {msg}")
            err.code = 0
            err.status_code = 500
            err.message = msg
            return err

        fail500 = SimpleNamespace(calls=0)
        fail500._request = lambda method, uri, signed, force_params=False, **kwargs: (
            setattr(fail500, "calls", fail500.calls + 1) or (_ for _ in ()).throw(_make_html500())
        )
        bapi_client._install_recvwindow_retry(fail500)
        with self.assertRaises(RuntimeError) as ctx:
            fail500._request("get", "https://api.binance.com/api/v3/account", True, data={"symbol": "BTCUSDC"})
        self.assertEqual(fail500.calls, 2)
        self.assertNotIn("\n", ctx.exception.message)
        self.assertNotIn("\r", ctx.exception.message)

    def test_get_client_disables_init_ping_and_installs_retries_before_sync(self):

        init_kwargs = {}
        events = []

        def _fake_sdk_client(api_key, api_secret, **kwargs):
            init_kwargs.update(kwargs)
            inst = SimpleNamespace(
                session=MagicMock(),
                REQUEST_RECVWINDOW=None,
                timestamp_offset=0,
                _request=lambda method, uri, signed, force_params=False, **kw: {"ok": True},
            )
            inst.get_server_time = lambda: (
                events.append(("get_server_time", getattr(inst, "_recvwindow_retry_installed", False)))
                or {"serverTime": 1_700_000_005_000}
            )
            return inst

        with (
            patch.object(bapi_client, "_client", None),
            patch.object(bapi_client, "Client", _fake_sdk_client),
            patch.object(bapi_client, "_start_periodic_resync"),
            patch.object(credentials, "api_key", "k"),
            patch.object(credentials, "api_secret", "s"),
        ):
            cl = bapi_client.getClient()

        self.assertIs(init_kwargs.get("ping"), False)
        self.assertEqual(events, [("get_server_time", True)])
        self.assertEqual(cl.REQUEST_RECVWINDOW, bapi_client.REQUEST_RECVWINDOW_MS)


def test_pyproject_python_version_and_active_packages_aligned():

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["requires-python"] == ">=3.12"
    assert pyproject["tool"]["black"]["target-version"] == ["py312"]
    assert pyproject["tool"]["ruff"]["target-version"] == "py312"
    assert pyproject["tool"]["mypy"]["python_version"] == "3.12"

    include_patterns = set(pyproject["tool"]["setuptools"]["packages"]["find"]["include"])
    py_modules = set(pyproject["tool"]["setuptools"]["py-modules"])
    assert "shmem*" not in include_patterns
    assert "lock*" not in include_patterns
    assert "utils" not in py_modules
    assert not (ROOT / "utils.py").exists()
    assert not (ROOT / "lock/cooldown.py").exists()
    expected_packages = {
        "t212*",
        "binance_api*",
        "discovery*",
        "hyperliquid*",
        "intelligence*",
        "kraken*",
        "market_monitor*",
        "notify_engine*",
        "orchestratorOS*",
        "orchestratorTrade*",
        "providers*",
        "strategies*",
        "verify_tools*",
        "visuals*",
    }
    assert expected_packages <= include_patterns

    base_margins = dict(order_guard._load_margins())
    with pytest.raises(ValueError, match="dynamic window progression"):
        order_guard._validate_margins_cfg(
            {**base_margins, "dynamic_window_favorable_h": 48.0, "dynamic_window_flat_h": 24.0},
            "order_guard.conf",
        )
    with pytest.raises(ValueError, match="parabolic bounds"):
        order_guard._validate_margins_cfg(
            {**base_margins, "parabolic_pullback_pct": 20.0, "parabolic_surge_pct": 15.0},
            "order_guard.conf",
        )
    with pytest.raises(ValueError, match="taker ratio bounds"):
        order_guard._validate_margins_cfg(
            {**base_margins, "min_taker_ratio": 0.95, "taker_downscale_threshold": 0.85},
            "order_guard.conf",
        )
    with pytest.raises(ValueError, match="orderbook imbalance bounds"):
        order_guard._validate_margins_cfg(
            {**base_margins, "min_buy_imbalance": 0.80, "max_sell_imbalance": 0.70},
            "order_guard.conf",
        )
    with pytest.raises(ValueError, match="funding rate bounds"):
        order_guard._validate_margins_cfg(
            {**base_margins, "funding_min_short_rate": 0.0001, "funding_max_long_rate": 0.0005},
            "order_guard.conf",
        )


def test_cache_ownership_and_passive_reader_invariants():
    import ast
    import inspect
    import state_io
    from orchestratorOS.supervisor.autonomous_ai_reconciler import AutonomousAIReconciler
    from providers.binance_provider import BinanceProvider

    # 1. Passive .previous readers never mutate files unless repair_files=True is passed by a producer.
    for fn in (
        state_io.read_json_file,
        state_io.read_json_dict,
        state_io.read_json_recovering,
        state_io.read_json_dict_recovering,
        state_io.read_text_file,
        state_io.read_bytes_file,
    ):
        assert inspect.signature(fn).parameters["repair_files"].default is False

    # 2. BinanceProvider uses SSOT market cache with zero private bapi.cprice RAM cache.
    assert BinanceProvider._USES_SSOT_MARKET_CACHE is True
    assert not (ROOT / "binance_api/bapi_price_cache.py").exists()
    cfg_text = (ROOT / "config.env").read_text(encoding="utf-8")
    assert "CM_BINANCE_REST_PRICE_CACHE_TTL_SEC" not in cfg_text

    # 3. Supervisor defaults to passive read_snapshot (allow_network=False, persist=False).
    sup_sig = inspect.signature(AutonomousAIReconciler.harvest_sensors_telemetry)
    assert sup_sig.parameters["allow_network"].default is False
    assert sup_sig.parameters["persist"].default is False

    # 4. GlobalTelemetryCollector and cacheprice preserve strict acyclic layering.
    for rel_path, forbidden_roots in (
        ("intelligence/globaltelemetry_collector.py", {"orchestratorTrade", "orchestratorOS"}),
        ("cacheprice.py", {"intelligence", "orchestratorTrade", "orchestratorOS"}),
    ):
        mod_tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        assert not (imported_roots & forbidden_roots), f"{rel_path} imported {imported_roots & forbidden_roots}"

    # 5. Canonical docs record the cache/tick/ownership invariants.
    cache_doc = (ROOT / "docs/CACHE_ARCHITECTURE_MAP.md").read_text(encoding="utf-8")
    tradeall_doc = (ROOT / "docs/TRADEALL.md").read_text(encoding="utf-8")
    ownership_doc = (ROOT / "docs/STATE_OWNERSHIP.md").read_text(encoding="utf-8")
    assert "current_price_ticks.sock" in cache_doc
    assert "repair_files=False" in cache_doc
    assert "current_price_ticks.sock" in tradeall_doc
    assert "confirm_interval_sec" in tradeall_doc
    assert "read_snapshot(allow_network=False, persist=False)" in ownership_doc
    assert "cache_kalman_trend.json" in ownership_doc
    assert "KalmanStateTracker(read_only=True)" in ownership_doc
    assert "cache_trade_kraken.json" in ownership_doc
    assert "smart_stop_loss_state.json" in ownership_doc
    assert "llm_topic_threads.json" in ownership_doc


def test_cross_process_serialized_state_merges_preserve_sibling_entries(tmp_path, monkeypatch):
    import json
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    import cacheaccount
    import intelligence.external.guards.smart_stop_loss_guard as ssl_guard
    from notify_engine import ntfypolicy as alertnotifiers
    from notify_engine.ntfydispatcher import NtfyDispatcher as NotificationServer
    from orchestratorOS.agy import topics
    from providers.base import MarketDataProvider
    import providers.kraken_provider  # noqa: F401 - ensure kraken provider registered
    from state_io import previous_generation_path

    # 1. Item 3: Kraken poll loop & WS touch preserve sibling fills and post-order invalidation.
    kr_cache = tmp_path / "cache_trade_kraken.json"
    now_ms = 1_770_000_000_000
    cacheaccount.CacheTradeManager.merge_venue_fills_snapshot(
        str(kr_cache),
        {"XBTUSD": [{"id": "fill_xbt_1", "orderId": "oid_xbt_1", "time": now_ms - 5000, "price": 90000.0, "qty": 0.01}]},
        now_ms=now_ms - 1000,
        is_snapshot=True,
    )
    stop_ev = threading.Event()
    kr_cls = MarketDataProvider.resolve_venue_provider_class("kraken")

    def _fake_ledger_fills(_client, *, pairs, lookback_sec):
        return {
            "TAOUSD": [
                {"id": "fill_tao_1", "orderId": "oid_tao_1", "time": now_ms - 2000, "price": 420.0, "qty": 1.0}
            ]
        }

    with patch.object(kr_cls, "fetch_ledger_fills_by_symbol", side_effect=_fake_ledger_fills), stop_poll_loop_after_publish(stop_ev):
        cacheaccount.run_kraken_trade_poll_loop(
            SimpleNamespace(),
            cache_file=str(kr_cache),
            pairs=["TAOUSD"],
            poll_interval=0.01,
            backoff_init=0.01,
            backoff_max=0.05,
            lookback_sec=3600.0,
            stop_event=stop_ev,
        )

    merged_kr = json.loads(kr_cache.read_text(encoding="utf-8"))
    assert "XBTUSD" in merged_kr["items"] and "TAOUSD" in merged_kr["items"]

    # Invalidate TAOUSD fetchtime; WS keepalive touch with create_missing=False must NOT resurrect it.
    cacheaccount.CacheTradeManager.invalidate_venue_fills_snapshot(
        "TAOUSD", str(kr_cache), candidate_keys=("TAOUSD",)
    )
    cacheaccount.CacheTradeManager.touch_venue_fills_snapshot(
        str(kr_cache),
        now_ms=now_ms + 5000,
        symbols=["TAOUSD", "XBTUSD"],
        create_missing=False,
    )
    after_touch = json.loads(kr_cache.read_text(encoding="utf-8"))
    assert "TAOUSD" not in after_touch["fetchtime"]
    assert after_touch["fetchtime"]["XBTUSD"] == now_ms + 5000

    # 2. Item 4: Delivery state .previous repair under lock + concurrent NotificationServer queue writes.
    deliv_file = tmp_path / "notification_delivery_state.json"
    deliv_file.write_text("{corrupt", encoding="utf-8")
    deliv_prev = tmp_path / "notification_delivery_state.json.previous"
    deliv_prev.write_text(
        json.dumps({"schema_version": 1, "date_utc": "2026-11-12", "channels": {"ntfy": {"sent": 3}}}),
        encoding="utf-8",
    )
    repaired_state = alertnotifiers._load_delivery_state(deliv_file, "2026-11-12")
    assert repaired_state["channels"]["ntfy"]["sent"] == 3
    assert json.loads(deliv_file.read_text(encoding="utf-8"))["channels"]["ntfy"]["sent"] == 3
    assert not deliv_prev.exists()

    q_file = tmp_path / "notify_queue_state.json"
    monkeypatch.setenv("NOTIFICATION_QUEUE_FILE", str(q_file))
    srv = NotificationServer()
    q_threads = [
        threading.Thread(target=srv._enqueue_payload, args=("ntfy_webhook", {"title": f"msg-{idx}"}))
        for idx in range(12)
    ]
    for t in q_threads:
        t.start()
    for t in q_threads:
        t.join()
    q_lines = [json.loads(ln) for ln in q_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert {item["title"] for item in q_lines} == {f"msg-{idx}" for idx in range(12)}

    # 3. Item 5A: SmartStopLossGuard preserves sibling bot symbols across independent tracker resets.
    ssl_file = tmp_path / "smart_stop_loss_state.json"
    monkeypatch.setattr(ssl_guard, "_SMART_SL_STATE_FILE", str(ssl_file))
    ssl_guard._GRACE_TRACKER.clear()
    ssl_guard._GRACE_FILE_MEMO.clear()
    ssl_guard._LOADED_STATE_FILE_KEY = None
    now_sec = 1_770_000_100.0
    whale_ok = SimpleNamespace(top_traders_long_pct=0.66, taker_buy_sell_ratio=1.10, divergence_regime="neutral")
    ob_ok = SimpleNamespace(imbalance_ratio=0.75, largest_bid_wall_usd=600_000.0)
    guard = ssl_guard.SmartStopLossGuard(mode="enforce", grace_seconds=120.0)

    with patch.object(ssl_guard, "_send_ntfy_alert"):
        exec_a, _, _ = guard.evaluate(
            "BTCUSDC", 0.030, 0.029, now=now_sec, provider="binance",
            whale_snapshot=whale_ok, orderbook_snapshot=ob_ok,
        )
        assert exec_a is False

        # Simulate Process B starting with a stale in-memory tracker lacking BTCUSDC.
        ssl_guard._GRACE_TRACKER.clear()
        ssl_guard._GRACE_TRACKER["SOLUSDC"] = {"start_ts": now_sec - 10.0, "provider": "replay"}
        exec_b, _, _ = guard.evaluate(
            "ETHUSDC", 0.030, 0.029, now=now_sec + 2.0, provider="binance",
            whale_snapshot=whale_ok, orderbook_snapshot=ob_ok,
        )
        assert exec_b is False

        disk_ssl = json.loads(ssl_file.read_text(encoding="utf-8"))
        assert "BTCUSDC" in disk_ssl and "ETHUSDC" in disk_ssl
        assert "SOLUSDC" not in disk_ssl

        # Process A clears BTCUSDC on recovery; ETHUSDC must survive on disk.
        assert guard.on_recovered(
            "BTCUSDC", 0.010, 0.029, now=now_sec + 15.0, provider="binance", batch=True
        ) is True
        ssl_guard._PENDING_RECOVERIES.clear()
        disk_ssl_after = json.loads(ssl_file.read_text(encoding="utf-8"))
        assert "BTCUSDC" not in disk_ssl_after
        assert "ETHUSDC" in disk_ssl_after

    ssl_guard._GRACE_TRACKER.clear()
    ssl_guard._GRACE_FILE_MEMO.clear()
    ssl_guard._LOADED_STATE_FILE_KEY = None

    # 4. Item 5B: Concurrent record_topic_turn across distinct topics preserves every topic entry.
    reg_file = tmp_path / "llm_topic_threads.json"
    cli_dir = tmp_path / "cli_base"
    cli_dir.mkdir(parents=True, exist_ok=True)
    topic_keys = (
        "macro_sentiment",
        "macro_geopolitical",
        "auto_cryptotrade_executor",
        "auto_sharetrade_executor",
        "guard_high_stake",
    )
    with patch.object(topics, "mirror_topic_thread_to_ui"), patch.object(
        topics, "get_thread_step_count", return_value=(True, 4, 4)
    ):
        topic_threads = [
            threading.Thread(
                target=topics.record_topic_turn,
                kwargs={
                    "topic_key": tk,
                    "conversation_id": f"cid-{tk}",
                    "response_text": json.dumps({"decision": "HOLD", "summary": f"ok-{tk}"}),
                    "cli_base": str(cli_dir),
                    "max_history_entries": 10,
                    "registry_path": str(reg_file),
                },
            )
            for tk in topic_keys
        ]
        for t in topic_threads:
            t.start()
        for t in topic_threads:
            t.join()

    saved_reg = topics.load_topic_registry(str(reg_file))
    assert set(saved_reg.keys()) == set(topic_keys)
    for tk in topic_keys:
        assert saved_reg[tk]["conversation_id"] == f"cid-{tk}"
        assert saved_reg[tk]["turn_count"] == 1
    assert not (tmp_path / previous_generation_path(reg_file.name)).exists()


def test_secondary_writers_and_t212_ssot_market_data(tmp_path, monkeypatch):
    import importlib
    import json
    import threading
    import time
    import numpy as np

    import intelligence.internal.state.survival as surv
    import intelligence.sentiment.collectors.microstructure_collector as mc
    import intelligence.sentiment.evaluators.price_series_evaluator as pse
    from providers.ssot_bridge import live_price_fetch_context
    from providers.t212_provider import T212Provider
    from state_io import save_json_state

    # 1. Concurrent survival.estimate_T calls preserve sibling symbol entries on disk.
    t_cache_file = tmp_path / "trend_survival_cache.json"
    monkeypatch.setattr(surv, "T_CACHE_FILE", str(t_cache_file))
    surv._T_CACHE_FILE_MEMO.clear()
    barrier = threading.Barrier(2)

    def _fake_fetch_klines(sym, days=540, interval="1h"):
        barrier.wait(timeout=5.0)
        n = 1200
        ts = np.arange(n, dtype=float) * 3600.0
        px = 100.0 + np.sin(np.arange(n, dtype=float) / 18.0) * 8.0 + (1.0 if "ETH" in sym else 0.0)
        return ts, px

    monkeypatch.setattr(surv, "fetch_klines", _fake_fetch_klines)
    t_threads = [
        threading.Thread(target=surv.estimate_T, args=("BTCUSDC",)),
        threading.Thread(target=surv.estimate_T, args=("ETHUSDC",)),
    ]
    for th in t_threads:
        th.start()
    for th in t_threads:
        th.join()

    saved_t = json.loads(t_cache_file.read_text(encoding="utf-8"))
    assert "BTCUSDC" in saved_t and "ETHUSDC" in saved_t
    assert saved_t["BTCUSDC"]["n"] > 0 and saved_t["ETHUSDC"]["n"] > 0

    # 2. refresh_stale_t212_cached_positions refreshes T212 prices in-memory only (never mutates venue_balances_state.json
    #    on disk), and providers.portfolio_state_store.upsert_venue_balances_snapshot merges touched keys without clobbering
    #    concurrent crypto balances on disk.
    from providers.portfolio_state_store import upsert_venue_balances_snapshot

    bals_file = tmp_path / "venue_balances_state.json"
    now_s = time.time()
    initial_bals = {
        "pos:t212:NVDA_US_EQ": {"symbol": "NVDA_US_EQ", "free": 2.0, "price": 120.0, "value_usd": 240.0, "ts": now_s - 600.0},
        "cash:binance:USDC": {"free": 500.0, "ts": now_s - 600.0},
    }
    save_json_state(str(bals_file), initial_bals, indent=2)
    stale_ram_copy = json.loads(json.dumps(initial_bals))
    # Simulate portfolio_collector updating crypto cash on disk before microstructure_collector refreshes its stale RAM copy.
    updated_disk = dict(initial_bals)
    updated_disk["cash:binance:USDC"] = {"free": 1250.0, "ts": now_s - 5.0}
    updated_disk["pos:kraken:TAOUSD"] = {"symbol": "TAOUSD", "free": 1.5, "price": 400.0, "ts": now_s - 5.0}
    save_json_state(str(bals_file), updated_disk, indent=2)

    class _FakeT212Provider:
        def portfolio_mark_prices(self):
            return {"NVDA_US_EQ": 135.25}

    monkeypatch.setattr(mc._t212_prov_mod, "T212Provider", _FakeT212Provider)
    monkeypatch.setattr(mc, "_LAST_T212_PORTFOLIO_POLL_TS", 0.0)
    assert mc.refresh_stale_t212_cached_positions(stale_ram_copy, str(bals_file), now_s, max_age_sec=180.0) is True
    assert stale_ram_copy["pos:t212:NVDA_US_EQ"]["price"] == 135.25
    assert stale_ram_copy["pos:t212:NVDA_US_EQ"]["value_usd"] == 270.5
    # Disk state MUST remain untouched by microstructure_collector (single producer invariant).
    disk_after_mc = json.loads(bals_file.read_text(encoding="utf-8"))
    assert disk_after_mc["pos:t212:NVDA_US_EQ"]["price"] == 120.0
    assert disk_after_mc["cash:binance:USDC"]["free"] == 1250.0
    assert disk_after_mc["pos:kraken:TAOUSD"]["free"] == 1.5
    # Official single writer merges touched keys under lock without clobbering concurrent crypto balances.
    assert upsert_venue_balances_snapshot(
        str(bals_file),
        {"pos:t212:NVDA_US_EQ": stale_ram_copy["pos:t212:NVDA_US_EQ"]},
        fallback_state=stale_ram_copy,
    ) is True
    merged_bals = json.loads(bals_file.read_text(encoding="utf-8"))
    assert merged_bals["pos:t212:NVDA_US_EQ"]["price"] == 135.25
    assert merged_bals["pos:t212:NVDA_US_EQ"]["value_usd"] == 270.5
    assert merged_bals["cash:binance:USDC"]["free"] == 1250.0
    assert merged_bals["pos:kraken:TAOUSD"]["free"] == 1.5

    # 3. load_stitched_24h_ohlc_points resolves prices/ subdir and never overwrites fresh Cache24PriceManager equity OHLCV.
    cdir_eq = tmp_path / "cachedb_eq"
    (cdir_eq / "prices").mkdir(parents=True, exist_ok=True)
    eq_ohlc_path = cdir_eq / "prices" / "cache_ohlc_24h_NVDA_US_EQ.json"
    cm_pts = [[int((now_s - (24 - i) * 3600) * 1000), 130.0 + i * 0.25, 1000.0] for i in range(25)]
    save_json_state(str(eq_ohlc_path), {"ts": now_s - 30.0, "symbol": "NVDA_US_EQ", "points": cm_pts})
    mc._OHLC_24H_DISK_MEMO.clear()
    # Even if forced to fetch (e.g. cold reader memo bypassed), writer check preserves fresh (<240s) equity OHLCV.
    loaded_eq = mc.load_stitched_24h_ohlc_points(
        None, "NVDA_US_EQ", now_s - 86400.0, cache_dir=str(cdir_eq)
    )
    assert len(loaded_eq) == len(cm_pts)
    # Now simulate stale mtime on read check while Cache24PriceManager concurrently refreshes disk just before lock acquisition.
    stale_check_cdir = tmp_path / "cachedb_race"
    (stale_check_cdir / "prices").mkdir(parents=True, exist_ok=True)
    race_path = stale_check_cdir / "prices" / "cache_ohlc_24h_NVDA_US_EQ.json"

    def _racing_ohlc_fn(_sym, _iv):
        save_json_state(str(race_path), {"ts": time.time(), "symbol": "NVDA_US_EQ", "points": cm_pts})
        return [[int((now_s - (24 - i) * 3600) * 1000), 999.0, 500.0] for i in range(25)]

    mc.load_stitched_24h_ohlc_points(_racing_ohlc_fn, "NVDA_US_EQ", now_s - 86400.0, cache_dir=str(stale_check_cdir))
    saved_race = json.loads(race_path.read_text(encoding="utf-8"))
    assert saved_race["points"][0][1] == 130.0

    # 4. t212.market_data serves fresh SSOT equity price & 5m slope with 0 Yahoo HTTP calls,
    #    while bypassing SSOT inside live_price_fetch_context() and for FX symbols.
    assert T212Provider._SSOT_PRICE_MAX_AGE_SEC >= 15.0
    md = importlib.import_module("t212.market_data")
    ssot_dir = tmp_path / "ssot_t212"
    (ssot_dir / "prices").mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    save_json_state(
        str(ssot_dir / "prices" / "cache_current_price.json"),
        {
            "ts": time.time(),
            "items": {"NVDA_US_EQ": [now_ms, 142.75]},
            "fetchtime": {"NVDA_US_EQ": now_ms},
        },
    )
    slope_pts = [[now_ms - (12 - i) * 300_000, 140.0 + i * 0.5, 1200.0] for i in range(13)]
    save_json_state(
        str(ssot_dir / "prices" / "cache_ohlc_24h_NVDA_US_EQ.json"),
        {"ts": time.time(), "symbol": "NVDA_US_EQ", "points": slope_pts},
    )
    monkeypatch.setattr(md, "_SSOT_CACHE_DIR_OVERRIDE", str(ssot_dir))

    # Ensure real _ORIG_HTTP_GET/_ORIG_CHART references remain intact while blocking any real network socket call.
    import urllib.request

    def _forbid_urlopen(*_a, **_kw):
        raise AssertionError("Yahoo network HTTP must not be called when SSOT equity cache is fresh")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)
    assert md.get_price_usd("NVDA") == 142.75
    slope_val = md.trend_slope_pct("NVDA", bars=12)
    assert slope_val is not None and slope_val > 0.3

    # Inside live_price_fetch_context() (cacheManager polling Yahoo), SSOT fast-path must be bypassed.
    chart_calls = []

    def _fake_chart(sym, rng="1d", interval="5m"):
        chart_calls.append(sym)
        return {"regularMarketPrice": 143.5}, [(int(time.time()), 143.5, 100.0)]

    with live_price_fetch_context():
        assert md._can_use_ssot_equity_cache("NVDA") is None
    assert md._can_use_ssot_equity_cache("EURUSD=X") is None
    monkeypatch.setattr(md, "_chart", _fake_chart)
    assert md.get_price_usd("NVDA") == 143.5
    assert chart_calls == ["NVDA"]


def test_cachepaths_symbol_case_delegates_to_symbol_api_preserving_dag(tmp_path):
    """Verify cachepaths delegates canonical xStock symbol case to instrument_registry via DI without violating DAG."""
    import cachepaths
    import instrument_registry  # noqa: F401 - binds symbol case resolver on import

    cp_src = (ROOT / "cachepaths.py").read_text(encoding="utf-8")
    assert "import instrument_registry" not in cp_src
    assert "from instrument_registry" not in cp_src

    assert cachepaths.cache_24_price_filename("SPCXXUSD") == "cache_24_price_SPCXxUSD.jsonl"
    assert cachepaths.cache_365_price_filename("ANTXUSD") == "cache_365_price_ANTxUSD.jsonl"
    assert cachepaths.cache_sparse_price_filename("spcxxusd") == "cache_sparse_price_SPCXxUSD.jsonl"
    assert cachepaths.cache_ohlc_24h_filename("SPCXXUSD") == "cache_ohlc_24h_SPCXxUSD.json"
    assert cachepaths.cache_ohlc_24h_filename("SPCXXUSD", preserve_case=True) == "cache_ohlc_24h_SPCXXUSD.json"
    assert cachepaths.telemetry_cache_file_path(str(tmp_path), "orderbook_depth", "SPCXXUSD").endswith(
        "orderbook_depth_SPCXxUSD.json"
    )
    assert cachepaths.telemetry_cache_file_path(str(tmp_path), "orderbook_depth", "antxusd").endswith(
        "orderbook_depth_ANTxUSD.json"
    )
    import importlib

    with preserved_runtime_modules():
        importlib.reload(cachepaths)
        assert cachepaths.cache_24_price_filename("SPCXXUSD") == "cache_24_price_SPCXxUSD.jsonl"
    assert cachepaths.cache_24_price_filename("SPCXXUSD") == "cache_24_price_SPCXxUSD.jsonl"


def test_ssot_ast_audit_pre_commit_blocks_manual_parsing_and_allows_ssot_delegation(tmp_path):
    """Verify verify_tools.ssot_ast_audit blocks manual parsing/venue/IO/re-export violations in pre-commit mode."""
    from verify_tools import ssot_ast_audit as audit

    # 1. Manual quote/equity/xStock suffix parsing, corrupted uppercase xStock literals, venue branching, raw coercion/IO/env, and f-string assembly are blocked.
    bad_upper_xstock = "SPCXx".upper()
    bad_collector = tmp_path / "intelligence" / "collector_bad.py"
    bad_collector.parent.mkdir(parents=True, exist_ok=True)
    bad_collector.write_text(
        textwrap.dedent(
            f'''
            import json
            import os

            BAD_LIT = "{bad_upper_xstock}"

            def ingest(sym: str, venue: str, raw: str) -> bool:
                if sym.endswith(("USDT", "USDC")) or sym.endswith("_US_EQ") or sym.endswith("X.T"):
                    _ = f"{{sym}}_US_EQ"
                    _ = f"{{sym}}xUSD"
                    _ = f"{{sym}}USD"
                    _ = f"{{sym}}USDC"
                    _ = f"{{sym}}USDT"
                    _ = f"{{sym}}x"
                    _ = sym + "xUSD"
                    _ = sym + "USDC"
                    _ = f"cache_24_price_{{sym}}.json"
                    _ = "cache_365_price_BTCUSDC.json"
                    _ = "24price_BTCUSDC.json"
                    _ = "orders_closed_"
                    _ = "whale_snapshot_"
                    _ = f".state_{{sym}}.json"
                if venue == "kraken":
                    _ = float(raw)
                    _ = os.getenv("FOO")
                    _ = json.loads("{{}}")
                return False
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    violations = audit.audit_all_ssot_ast(tmp_path, rel_paths=["intelligence/collector_bad.py"])
    joined = "\n".join(violations)
    assert "manual quote .endswith" in joined
    assert "manual equity .endswith" in joined
    assert "manual xStock .endswith" in joined
    assert "manual f-string _US_EQ concatenation" in joined
    assert "manual f-string xStock pair concatenation" in joined
    assert "manual f-string USD pair concatenation" in joined
    assert "manual f-string USDC pair concatenation" in joined
    assert "manual f-string USDT pair concatenation" in joined
    assert "manual f-string xStock asset concatenation" in joined
    assert "manual f-string .state_ cycle filename" in joined
    assert "manual string concatenation 'xUSD'" in joined
    assert "manual string concatenation 'USDC'" in joined
    assert "hardcoded cache_24_price_ filename prefix" in joined
    assert "hardcoded cache_365_price_ filename prefix" in joined
    assert "hardcoded 24price_ filename prefix" in joined
    assert "hardcoded orders_closed_ filename prefix" in joined
    assert "hardcoded whale_snapshot_ filename prefix" in joined
    assert "corrupted uppercase xStock literal" in joined
    assert "hardcoded venue branch 'kraken'" in joined
    assert "raw float()" in joined
    assert "os.getenv" in joined
    assert "raw json.loads" in joined
    assert audit.cmd_pre_commit(SimpleNamespace(files=["intelligence/collector_bad.py"], root=str(tmp_path))) == 1

    # 2. Transitive re-export imports are caught incrementally without scanning the whole repo.
    (tmp_path / "canonical_mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "middle_mod.py").write_text("from canonical_mod import VALUE\n", encoding="utf-8")
    (tmp_path / "consumer_bad.py").write_text("from middle_mod import VALUE\nX = VALUE\n", encoding="utf-8")
    reexp_violations = audit.audit_all_ssot_ast(tmp_path, rel_paths=["consumer_bad.py"])
    assert any("non-canonical transitive re-export import from middle_mod" in v for v in reexp_violations)
    assert audit.cmd_pre_commit(SimpleNamespace(files=["consumer_bad.py"], root=str(tmp_path))) == 1

    # 3. Clean SSOT delegation passes, leaf venue adapters allow venue strings, and tests/ fixtures are skipped.
    clean_collector = tmp_path / "intelligence" / "collector_ok.py"
    clean_collector.write_text(
        textwrap.dedent(
            """
            from cachepaths import cycle_state_filename, ensure_equity_suffix, ensure_quote_suffix, ensure_xstock_asset, ensure_xstock_pair, has_equity_suffix, symbol_quote_asset

            def ingest(sym: str) -> str:
                if symbol_quote_asset(sym) in ("USDT", "USDC") or has_equity_suffix(sym):
                    return ensure_equity_suffix(sym)
                _ = ensure_xstock_asset(sym)
                _ = ensure_xstock_pair(sym)
                _ = cycle_state_filename(sym)
                return ensure_quote_suffix(sym, "USD")
            """
        ).lstrip(),
        encoding="utf-8",
    )
    leaf_adapter = tmp_path / "providers" / "kraken_provider.py"
    leaf_adapter.parent.mkdir(parents=True, exist_ok=True)
    leaf_adapter.write_text('def check(v: str) -> bool:\n    return v == "kraken"\n', encoding="utf-8")
    test_fixture = tmp_path / "tests" / "test_fixture.py"
    test_fixture.parent.mkdir(parents=True, exist_ok=True)
    test_fixture.write_text('def f(s):\n    return s.endswith(("USDT", "USDC"))\n', encoding="utf-8")

    assert (
        audit.cmd_pre_commit(
            SimpleNamespace(
                files=["intelligence/collector_ok.py", "providers/kraken_provider.py", "tests/test_fixture.py"],
                root=str(tmp_path),
            )
        )
        == 0
    )


def test_pre_commit_gate_runs_all_deterministic_checks_and_blocks_violations(tmp_path):
    """Verify verify_tools.pre_commit_gate orchestrates every deterministic gate cleanly on staged files."""
    from verify_tools import pre_commit_gate as gate

    assert len(DETERMINISTIC_GATES) >= 20
    assert gate.cmd_list(SimpleNamespace()) == 0

    # Seed one violation for each non-trivial deterministic gate in tmp_path.
    (tmp_path / "broken.sh").write_text("#!/usr/bin/env bash\nif [ 1 -eq 1 ]; then\n  echo hi\n", encoding="utf-8")
    (tmp_path / "bad.json").write_text('{"a": 1,}\n', encoding="utf-8")
    (tmp_path / "bad.toml").write_text("[section\nx = 1\n", encoding="utf-8")
    (tmp_path / "config.env").write_text("X=$UNBOUND_VAR\n", encoding="utf-8")
    (tmp_path / "instruments.conf").write_text("[BAD_INST]\nprovider=binance\n", encoding="utf-8")
    (tmp_path / "cachepaths.py").write_text(
        "import providers\nX = providers\ndef symbol_quote_asset(sym: str) -> str:\n    return 'USDC'\n",
        encoding="utf-8",
    )
    (tmp_path / "cyc_a.py").write_text("import cyc_b\nX = cyc_b\n", encoding="utf-8")
    (tmp_path / "cyc_b.py").write_text("import cyc_a\nY = cyc_a\n", encoding="utf-8")
    (tmp_path / "intelligence" / "sentiment" / "evaluators").mkdir(parents=True, exist_ok=True)
    (tmp_path / "intelligence" / "sentiment" / "evaluators" / "bad_eval.py").write_text(
        textwrap.dedent(
            """
            import time

            def evaluate(entry: dict, x: float) -> str:
                entry["quote_source"] = "rogue"
                _ = time.time()
                return f"{x:+.2f}%"
            """
        ).lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "consumer_bad.py").write_text(
        textwrap.dedent(
            """
            import os
            from state_io import save_json_state

            def run(client, sym: str, bcache_path: str):
                tmp_path = "a.tmp"
                os.replace(tmp_path, "a.json")
                _ = get_current_price_manager(data_sync_mode="producer")
                save_json_state(bcache_path, {})
                client.order_market_buy(symbol=sym, quantity=1)
                return sym.endswith(("USDT", "USDC")) or sym.endswith("_US_EQ")
            """
        ).lstrip(),
        encoding="utf-8",
    )

    bad_files = [
        "broken.sh",
        "bad.json",
        "bad.toml",
        "config.env",
        "instruments.conf",
        "cachepaths.py",
        "cyc_a.py",
        "consumer_bad.py",
        "intelligence/sentiment/evaluators/bad_eval.py",
    ]
    ctx = gate.GateContext(
        root=tmp_path,
        mode="pre-commit",
        rel_paths=tuple(bad_files),
        python_rels=tuple(f for f in bad_files if f.endswith(".py")),
        explicit_files=True,
    )
    failures = gate.run_gates(ctx)
    for expected_gate in (
        "shell_syntax",
        "config_policy",
        "ssot_primitives_ast",
        "equity_suffix_ast",
        "layer_dag_ast",
        "import_cycles_ast",
        "producer_only_caches_ast",
        "atomic_writers_ast",
        "direct_order_boundaries_ast",
        "evaluator_clock_purity_ast",
        "equity_quote_provenance_ast",
        "signed_zero_format_ast",
        "venue_balances_single_writer_ast",
    ):
        assert expected_gate in failures, f"Expected gate {expected_gate} to fail; got {sorted(failures)}"
    assert gate.cmd_pre_commit(SimpleNamespace(files=bad_files, root=str(tmp_path), min_score=2)) == 1
    # Calling the typed producer API from a non-producer module is also blocked by venue_balances_single_writer_ast.
    (tmp_path / "rogue_producer.py").write_text(
        "from providers.portfolio_state_store import upsert_portfolio_positions_snapshot, upsert_venue_balances_snapshot\n"
        "def write(p: str):\n"
        "    upsert_portfolio_positions_snapshot(p, {'pos:binance:BTCUSDC': {'free_base': 1.0}})\n"
        "    return upsert_venue_balances_snapshot(p, {'cash:binance:USDC': {'free': 1.0}})\n",
        encoding="utf-8",
    )
    rogue_ctx = gate.GateContext(
        root=tmp_path,
        mode="pre-commit",
        rel_paths=("rogue_producer.py",),
        python_rels=("rogue_producer.py",),
        explicit_files=True,
    )
    rogue_failures = gate.run_gates(rogue_ctx)
    assert "venue_balances_single_writer_ast" in rogue_failures
    assert len(rogue_failures["venue_balances_single_writer_ast"]) >= 2

    # New static policy gates: root venue leak, venue .env.example root-secret dup, legacy venue config,
    # pyproject.toml Python 3.12 alignment, and retired shim import (gate #21).
    assert len(DETERMINISTIC_GATES) >= 21
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.11"\n', encoding="utf-8")
    (tmp_path / "kraken").mkdir(parents=True, exist_ok=True)
    (tmp_path / "kraken" / ".env.example").write_text("SMTP_PASSWORD=secret\n", encoding="utf-8")
    (tmp_path / "kraken" / "runtime.env").write_text("FOO=1\n", encoding="utf-8")
    (tmp_path / "shim_user.py").write_text("import providers.tracked_order\nX = providers.tracked_order\n", encoding="utf-8")
    extra_ctx = gate.GateContext(
        root=tmp_path,
        mode="pre-commit",
        rel_paths=("pyproject.toml", "kraken/.env.example", "kraken/runtime.env", "shim_user.py"),
        python_rels=("shim_user.py",),
        explicit_files=True,
    )
    extra_failures = gate.run_gates(extra_ctx)
    assert "config_policy" in extra_failures
    cfg_msgs = "\n".join(extra_failures["config_policy"])
    assert "pyproject.toml" in cfg_msgs and "SMTP_PASSWORD" in cfg_msgs and "kraken/runtime.env" in cfg_msgs
    assert "removed_shim_imports_ast" in extra_failures

    # Clean staged files across shell, JSON, TOML, and SSOT-delegating Python pass with exit code 0.
    (tmp_path / "ok.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\necho ok\n", encoding="utf-8")
    (tmp_path / "ok.json").write_text('{"ok": true}\n', encoding="utf-8")
    (tmp_path / "ok.toml").write_text('[project]\nname = "mptrade"\n', encoding="utf-8")
    (tmp_path / "clean_mod.py").write_text(
        "from cachepaths import symbol_quote_asset\n\ndef is_usd(sym: str) -> bool:\n    return symbol_quote_asset(sym) == 'USDC'\n",
        encoding="utf-8",
    )
    assert (
        gate.cmd_pre_commit(
            SimpleNamespace(
                files=["ok.sh", "ok.json", "ok.toml", "clean_mod.py"],
                root=str(tmp_path),
                min_score=2,
            )
        )
        == 0
    )


def test_venue_configs_follow_strict_1to1_module_naming_and_no_legacy_fragments():
    """Every venue has a general `<provider>.conf`, strict 1:1 `<module>.conf` files, and zero venue keys in root `config.env`."""
    from botcore import env_value, parse_dotenv, parse_ini_profiles
    from cachepaths import VENUE_CAPABILITIES

    root_keys = set(parse_dotenv(ROOT / "config.env"))
    forbidden_root_prefixes = (
        "BINANCE_BNB_",
        "CM_BINANCE_",
        "PLACE_ORDER_",
        "KRAKEN_",
        "HL_",
        "T212_",
        "STRAT_",
    )
    leaked_root = sorted(k for k in root_keys if k.startswith(forbidden_root_prefixes))
    assert leaked_root == [], f"Venue-specific keys must not live in root config.env: {leaked_root}"

    for venue, caps in VENUE_CAPABILITIES.items():
        vdir = ROOT / caps.code_dir
        assert vdir.is_dir(), f"Missing venue code dir for {venue}: {vdir}"
        assert caps.provider_config_filename, f"Missing provider_config_filename for {venue}"
        prov_path = vdir / caps.provider_config_filename
        assert prov_path.is_file(), f"Missing general provider config for {venue}: {prov_path}"
        prov_keys = set(parse_dotenv(prov_path))
        assert prov_keys, f"General provider config is empty: {prov_path}"
        strat_in_prov = sorted(k for k in prov_keys if k.startswith("STRAT_"))
        assert strat_in_prov == [], f"Strategy keys belong in *_bot.conf, not {prov_path}: {strat_in_prov}"
        if caps.bot_config_filename:
            cfg_path = vdir / caps.bot_config_filename
            mod_path = vdir / f"{Path(caps.bot_config_filename).stem}.py"
            assert cfg_path.is_file(), f"Missing 1:1 config for {venue}: {cfg_path}"
            assert mod_path.is_file(), f"Config {cfg_path} does not match a 1:1 Python module {mod_path}"
        if caps.trailing_config_filename:
            cfg_path = vdir / caps.trailing_config_filename
            root_mod_path = ROOT / f"{Path(caps.trailing_config_filename).stem}.py"
            dup_mod_path = vdir / f"{Path(caps.trailing_config_filename).stem}.py"
            assert cfg_path.is_file(), f"Missing trailing config for {venue}: {cfg_path}"
            assert root_mod_path.is_file(), f"Missing unified root module {root_mod_path}"
            assert not dup_mod_path.exists(), f"Legacy per-venue trailing module must remain unified: {dup_mod_path}"
        for forbidden in ("config.env", "runtime.env", "trailing.conf"):
            assert not (vdir / forbidden).exists(), f"Legacy venue config must not exist: {vdir / forbidden}"
        assert not list(vdir.glob("config.*.env*")), f"Legacy split config.*.env files remain in {vdir}"

    t212_conf = ROOT / "t212" / "t212_bot.conf"
    enabled_names = [name for name, _ in parse_ini_profiles(t212_conf, only_enabled=True)]
    all_names = [name for name, _ in parse_ini_profiles(t212_conf, only_enabled=False)]
    assert enabled_names == ["avgo", "nvda", "spcx"]
    assert "ant" in all_names and "ant" not in enabled_names
    assert "rgnt" in all_names and "rgnt" not in enabled_names  # temporarily off: dust-adoption churn loop
    assert env_value(ROOT / "t212", "T212_ENV") == "live"
    assert env_value(ROOT / "t212", "STRAT_TAKEPROFIT_PCT") is None
    assert env_value(ROOT / "binance_api", "BINANCE_BNB_RESERVE_MIN_USDC") == "100.0"
    assert env_value(ROOT / "kraken", "KRAKEN_IDLE_USDC_ALERT_MIN") == "25.0"
    assert env_value(ROOT / "hyperliquid", "HL_MAINNET") == "true"








