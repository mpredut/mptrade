"""Global safety and cleanup for the test suite."""

import contextlib
import importlib
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import pytest
import cacheManager as cm


class OutboundNetworkBlockedError(RuntimeError):
    """Raised when code under test opens a connection or DNS lookup towards a non-loopback host, or starts a real LLM client."""


# Unit tests must never reach the internet: live HTTP made the suite slow and flaky. Loopback
# and AF_UNIX stay open for in-process servers and the AF_UNIX price fanout. The guard is
# installed from pytest_configure (this module is imported twice, as conftest and tests.conftest)
# and also fails the test at teardown, since most fetchers swallow the error.
_REPO_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REAL_SOCKET_CONNECT = socket.socket.connect
_REAL_GETADDRINFO = socket.getaddrinfo
_BLOCKED_NETWORK_ATTEMPTS: list[str] = []


def _is_loopback_host(host) -> bool:
    name = (host.decode() if isinstance(host, bytes) else str(host or "")).strip("[]").split("%")[0].lower()
    if name in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _network_call_site() -> str:
    """Innermost repository frame outside this guard and the SSOT HTTP layer."""
    for frame in reversed(traceback.extract_stack()):
        rel = os.path.relpath(frame.filename, _REPO_ROOT_DIR)
        if not rel.startswith("..") and "-packages" not in rel and rel not in ("tests/conftest.py", "core/http.py"):
            return f"{rel}:{frame.lineno}"
    return "<outside repo>"


def _block_outbound(kind: str, target) -> None:
    attempt = f"{kind} {target!r} from {_network_call_site()} [{threading.current_thread().name}]"
    _BLOCKED_NETWORK_ATTEMPTS.append(attempt)
    raise OutboundNetworkBlockedError(f"tests must not reach the network: {attempt}")


def _guarded_connect(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback_host(address[0]):
        _block_outbound("connect", address)
    return _REAL_SOCKET_CONNECT(sock, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if not _is_loopback_host(host):
        _block_outbound("getaddrinfo", host)
    return _REAL_GETADDRINFO(host, *args, **kwargs)


# The same rule for the LLM command-line clients: a real one talks to a paid subscription from its own
# process, where the socket guard cannot see it. A test reaches such a client only through a stand-in.
_REAL_POPEN = subprocess.Popen
_REAL_LLM_CLI_PATHS: set[str] = set()


def _program_path(program) -> str:
    text = os.fsdecode(program)
    return os.path.realpath(os.path.expanduser(shutil.which(text) or text))


class _GuardedPopen(_REAL_POPEN):
    """``subprocess.Popen`` that refuses to start an installed LLM command-line client."""

    def __init__(self, args, *popen_args, **popen_kwargs):
        argv = args.split() if isinstance(args, str) else [args] if isinstance(args, (bytes, os.PathLike)) else list(args)
        if argv and _program_path(argv[0]) in _REAL_LLM_CLI_PATHS:
            _block_outbound("spawn", argv[0])
        super().__init__(args, *popen_args, **popen_kwargs)


def pytest_configure(config):
    _REAL_LLM_CLI_PATHS.update(
        _program_path(program)
        for program in (
            *(_botcore_init.optional_env(key, "") for key in ("AGY_BOT_BIN", "QWEN_CLI_BIN", "CLAUDE_CODE_BIN")),
            *(shutil.which(name) or "" for name in ("agy", "agy-bot", "qwen", "claude")),
        )
        if program
    )
    guard = pytest.MonkeyPatch()
    guard.setattr(socket.socket, "connect", _guarded_connect)
    guard.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    guard.setattr(subprocess, "Popen", _GuardedPopen)
    config.add_cleanup(guard.undo)


@pytest.fixture(autouse=True)
def _fail_on_outbound_network():
    """Fail any test that tried to reach a non-loopback host, even when the code under test swallowed the error."""
    first_attempt = len(_BLOCKED_NETWORK_ATTEMPTS)
    yield
    if blocked := _BLOCKED_NETWORK_ATTEMPTS[first_attempt:]:
        pytest.fail(
            "outbound network access and the real LLM clients are blocked in tests; patch the network-bound"
            " step, the fetcher or the client:\n  "
            + "\n  ".join(blocked),
            pytrace=False,
        )


# Set at import time, before the test modules are collected. That way not even the calls
# made at import time, and subprocesses started by tests cannot send
# real notifications towards ntfy, email or the desktop.
os.environ["DISABLE_EXTERNAL_NOTIFICATIONS"] = "1"
os.environ.setdefault("BINANCE_AUTO_START_WEBSOCKETS", "0")
for _bt_env_var in ("BACKTEST_MODE", "REPLAY_MODE", "DISABLE_GEMINI_LLM"):
    os.environ.pop(_bt_env_var, None)

import botcore as _botcore_init  # noqa: E402
import log as _log_init  # noqa: E402
from verify_tools.translation_audit import ensure_git_hooks_configured as _ensure_git_hooks  # noqa: E402

_ensure_git_hooks()

_botcore_init.configure_runtime_services(
    stale_cache_retry_delay_sec=0.25,
    enforce_rth_gate=False,
    allow_live_network_backfill=False,
    allow_unmocked_llm_queries=False,
    allow_shared_disk_cache=False,
)
_log_init.set_suppress_default_folder_writes(True)

# Track all tempfile.mkdtemp() directories created during the test session so
# tests that omit explicit shutil.rmtree() never leak directories into /tmp.
_REAL_MKDTEMP = tempfile.mkdtemp
_TRACKED_MKDTEMP_DIRS: list[str] = []


def _tracked_mkdtemp(*args, **kwargs) -> str:
    path = _REAL_MKDTEMP(*args, **kwargs)
    _TRACKED_MKDTEMP_DIRS.append(path)
    return path


tempfile.mkdtemp = _tracked_mkdtemp

# Some tests build the live engines with fake executors. Without a separate
# directory, the default audit ended up in logger/execution_audit and mixed
# TEST_US_EQ with the real fills used for calibration.
_execution_audit_tmp = tempfile.TemporaryDirectory(
    prefix="binance-tests-execution-audit-",
)
os.environ["EXECUTION_AUDIT_DIR"] = _execution_audit_tmp.name

_notification_state_tmp = tempfile.TemporaryDirectory(
    prefix="mptrade-tests-notification-state-",
)
os.environ["NOTIFICATION_STATE_FILE"] = os.path.join(
    _notification_state_tmp.name, "notification_delivery_state.json"
)

import order_lifecycle as _order_lifecycle_init  # noqa: E402,F401
from intelligence.external.collectors import bybit_liquidations_collector as _liq_col_init  # noqa: E402,F401
os.environ["NOTIFICATION_QUEUE_FILE"] = os.path.join(
    _notification_state_tmp.name, "notify_queue_state.json"
)

_cachedb_tmp = tempfile.TemporaryDirectory(
    prefix="mptrade-tests-cachedb-",
)
_statedb_tmp = tempfile.TemporaryDirectory(
    prefix="mptrade-tests-statedb-",
)
os.environ["MPTRADE_CACHEDB_DIR"] = _cachedb_tmp.name
os.environ["MPTRADE_STATEDB_DIR"] = _statedb_tmp.name

_t212_cfg_tmp = tempfile.TemporaryDirectory(
    prefix="mptrade-tests-t212-cfg-",
)
_tracked_t212_conf = Path(_botcore_init._REPO_ROOT) / "t212" / "t212.conf"
if _tracked_t212_conf.is_file():
    shutil.copyfile(_tracked_t212_conf, Path(_t212_cfg_tmp.name) / "t212.conf")
from providers import market_api as _mkt_mod, t212_provider as _t212_prov_mod  # noqa: E402
import credentials as _credentials_init  # noqa: E402
import monitortrades as _mt_init  # noqa: E402
import order_retry as _order_retry_init  # noqa: E402
from notify_engine import ntfymailer as _mailer_init  # noqa: E402
import account_cache_health as _ach_init  # noqa: E402
from intelligence.sentiment import llm_client as _llm_client_init  # noqa: E402


@pytest.fixture
def _isolation_patch():
    """Private MonkeyPatch for the autouse isolation fixtures below.

    A test calling ``monkeypatch.undo()`` only drops its own patches; the cachedb, notification,
    credential and journal isolation stays in force until the test has fully torn down."""
    with pytest.MonkeyPatch.context() as isolation_patch:
        yield isolation_patch


@pytest.fixture(autouse=True)
def _isolate_cachedb_dir(tmp_path, _isolation_patch):
    """Keep every test isolated from live/rsynced cachedb, statedb, and notification state files and reset runtime services."""
    _isolation_patch.setenv("MPTRADE_CACHEDB_DIR", str(tmp_path / "cachedb"))
    _isolation_patch.setenv("MPTRADE_STATEDB_DIR", str(tmp_path / "statedb"))
    _isolation_patch.setenv("AGY_BOT_HOME", str(tmp_path / "agy_bot_home"))
    _isolation_patch.setenv("NOTIFICATION_STATE_FILE", str(tmp_path / "notification_delivery_state.json"))
    _isolation_patch.setenv("NOTIFICATION_QUEUE_FILE", str(tmp_path / "notify_queue_state.json"))
    _isolation_patch.delenv("OPENAI_COMPAT_FALLBACK_API_KEY", raising=False)
    _isolation_patch.setenv("QWEN_CLI_BIN", "")
    for _qwen_env_var in (
        "QWEN_CLI_AUTH_TYPE",
        "QWEN_CLI_MODELS",
        "QWEN_CLI_EXTREME_MODEL",
        "QWEN_CLI_PRIMARY_TOPICS",
        "LLM_TRACE_DIR",
    ):
        _isolation_patch.delenv(_qwen_env_var, raising=False)
    _isolation_patch.setenv("CLAUDE_CODE_BIN", "")
    _isolation_patch.setenv("CLAUDE_CODE_TOKEN", "")
    _isolation_patch.setenv("LLM_PRIMARY_ROTATION_MODELS", "")
    _isolation_patch.setenv("LLM_TOPIC_ROTATION_MODELS_AUTO_TECHNICAL_REPAIR", "")
    for _claude_env_var in (
        "CLAUDE_CODE_MODELS",
        "CLAUDE_CODE_EXTREME_MODEL",
        "CLAUDE_CODE_PRIMARY_TOPICS",
        "LLM_PRIMARY_ROTATION_BLOCK_HOURS",
        "LLM_PRIMARY_ROTATION_STICKY_ACTIVE_TRADE",
    ):
        _isolation_patch.delenv(_claude_env_var, raising=False)
    _botcore_init.configure_runtime_services(
        clock_fn=None,
        sleep_fn=None,
        stale_cache_retry_delay_sec=0.25,
        enforce_rth_gate=False,
        allow_live_network_backfill=False,
        allow_unmocked_llm_queries=False,
        allow_shared_disk_cache=False,
    )
    _log_init.set_suppress_default_folder_writes(True)


@pytest.fixture(autouse=True)
def _sink_smtp(_isolation_patch):
    """Never reach a real SMTP server, even in tests that re-enable notifications."""
    sent = []
    _isolation_patch.setattr(_mailer_init, "_smtp_send", lambda msg, cfg: sent.append(msg))
    return sent


@pytest.fixture(autouse=True)
def _isolate_order_retry_queue(tmp_path, _isolation_patch):
    """Keep every test away from the ignored operational retry outbox."""
    _isolation_patch.setattr(
        _order_retry_init, "QUEUE_FILE", str(tmp_path / "order_retry_queue.jsonl"))
    _isolation_patch.setattr(
        _order_retry_init, "LOCK_FILE", str(tmp_path / "order_retry_queue.lock"))


@pytest.fixture(autouse=True)
def _isolate_order_outcomes_journal(tmp_path, _isolation_patch):
    """Keep every test away from the live order journal (logger/order_outcomes_*.log).

    Several tests drive the real placement pipeline; without this their synthetic
    fills (CHARPIPEUSD, "BTCUSDC SELL 0.2 @ 100 accepted") landed in the journal that
    tradeall_observe.py reads for the production fleet.
    """

    _isolation_patch.setattr(
        _order_lifecycle_init, "ORDER_OUTCOMES_LOG_DIR", str(tmp_path / "order_outcomes"))


@pytest.fixture(autouse=True)
def _isolate_t212_provider_credentials(_isolation_patch):
    """Prevent global T212Provider from reading gitignored t212/.env live credentials in tests."""
    _isolation_patch.setattr(_t212_prov_mod, "_T212_DIR", _t212_cfg_tmp.name)
    for env_key in ("T212_API_KEY", "T212_API_SECRET"):
        _isolation_patch.delenv(env_key, raising=False)
    global_t212 = _mkt_mod.api.provider_by_name("t212")
    if global_t212 is not None:
        _isolation_patch.setattr(global_t212, "_cli", None, raising=False)


@pytest.fixture(autouse=True)
def _isolate_binance_rest_credentials(_isolation_patch):
    """Keep the Binance REST client keyless so gitignored binance_api/.env keys never build a live client in tests."""
    _isolation_patch.setattr(_credentials_init, "api_key", "")
    _isolation_patch.setattr(_credentials_init, "api_secret", "")


@pytest.fixture(autouse=True)
def _isolate_account_cache_writer():
    """A test that enabled the account-cache writer never leaves it on: the read-only managers of the tests
    that run after it would accept producer writes, so their result would depend on the file order."""
    yield
    _ach_init.disable_writer()


@pytest.fixture(autouse=True)
def _isolate_llm_soft_timeout_flag():
    """``LlmClient._execute_cli`` clears the thread-local soft-timeout flag before each call; a test that stubs
    it would inherit a flag an earlier test left set and skip the /compact turn (thread rotation instead)."""
    yield
    _llm_client_init.LlmClient._JSON_MODE_LOCAL.exceeded_soft_timeout = False


def llm_doubles(*families):
    """The transport names behind what a test replaced: ``"cli"`` is the process runner (agy and the transports
    that shell out through it), ``"rest"`` the HTTP transport, and a transport name stands for itself."""
    from intelligence.sentiment.claude_code_runner import ClaudeCodeTransport
    from intelligence.sentiment.llm_quota_router import AGY_TRANSPORT_NAME, EXTERNAL_TRANSPORT_BY_NAME
    from intelligence.sentiment.openai_compat_rest import OpenAiCompatTransport
    from intelligence.sentiment.qwen_cli_runner import QwenCliTransport

    groups = {
        **{name: (name,) for name in (AGY_TRANSPORT_NAME, *EXTERNAL_TRANSPORT_BY_NAME)},
        "cli": (AGY_TRANSPORT_NAME, QwenCliTransport.name, ClaudeCodeTransport.name),
        "rest": (OpenAiCompatTransport.name,),
    }
    return frozenset(name for family in families for name in groups[family])


def llm_transport_doubles(*families):
    """Decorator or context manager that declares the LLM transports a test has replaced with stand-ins.

    While it is active ``LlmClient`` lets a query run through those transports (``llm_doubles`` names the
    families); without it a query is suppressed, whatever the test has patched."""
    return unittest.mock.patch(
        "intelligence.sentiment.llm_client.LlmClient.transport_doubles", llm_doubles(*families)
    )


@contextlib.contextmanager
def agy_cli_stand_in(fake_run):
    """Start the agy CLI through ``fake_run`` on both paths ``LlmClient`` uses with a CLI store in place: the
    plain ``subprocess.run`` and the soft-timeout runner, which starts the program through ``Popen``."""

    def _soft_timeout_run(cmd, *, soft_timeout, **_unused):
        return fake_run(cmd, timeout=soft_timeout), False

    with unittest.mock.patch("subprocess.run", side_effect=fake_run) as run_mock, \
         unittest.mock.patch.object(
             _llm_client_init.LlmClient, "_run_subprocess_with_soft_extend", staticmethod(_soft_timeout_run)
         ):
        yield run_mock


def profit_gate_verdict(result=True):
    """The ``ProfitGuardVerdict`` a test hands to ``Instrument.place``: ``result`` is whether the order passes
    (a verdict is passed through)."""
    import order_guard

    if isinstance(result, order_guard.ProfitGuardVerdict):
        return result
    return order_guard.ProfitGuardVerdict(allowed=bool(result), reason=None if result else "profit_guard")


def set_profit_gate(monkeypatch, decide=True):
    """The ``monkeypatch`` form of ``patched_profit_gate``: ``decide`` is whether the order passes, or a
    callable with the guard's own arguments that answers it (a bool or a ``ProfitGuardVerdict``)."""
    import order_guard

    monkeypatch.setattr(order_guard, "check_math_profit_reference", lambda *a, **k: True)
    monkeypatch.setattr(
        order_guard,
        "evaluate_profit_guard",
        lambda *a, **k: profit_gate_verdict(decide(*a, **k) if callable(decide) else decide),
    )


@contextlib.contextmanager
def patched_profit_gate(allowed=True, *, side_effect=None):
    """Decide the profit gate of ``Instrument.place`` in a test.

    The stage-1 reference check passes and the verdict of the sized order is ``allowed``, or what the function
    ``side_effect`` answers for the guard's own arguments (a bool or a ``ProfitGuardVerdict``); an exception
    given as ``side_effect`` is raised. Yields the mock standing in for ``order_guard.evaluate_profit_guard``.
    """
    import order_guard

    if side_effect is None:
        verdict_kw = {"return_value": profit_gate_verdict(allowed)}
    elif callable(side_effect) and not isinstance(side_effect, type):
        verdict_kw = {"side_effect": lambda *a, **k: profit_gate_verdict(side_effect(*a, **k))}
    else:
        verdict_kw = {"side_effect": side_effect}
    with unittest.mock.patch.object(order_guard, "check_math_profit_reference", return_value=True), \
         unittest.mock.patch.object(order_guard, "evaluate_profit_guard", **verdict_kw) as verdict_mock:
        yield verdict_mock


@contextlib.contextmanager
def stop_poll_loop_after_publish(stop_event):
    """Set ``stop_event`` once an account poll loop's sync has published its fills.

    The loop gives an in-flight sync 0.4 s after a stop request and then returns without it. A fake fetch that
    requests the stop itself made the test read the cache before the write whenever the machine was busy.
    """
    import cacheaccount

    real_publish = cacheaccount.publish_venue_fills_bundle

    def _publish_then_stop(*args, **kwargs):
        try:
            return real_publish(*args, **kwargs)
        finally:
            stop_event.set()

    with unittest.mock.patch.object(cacheaccount, "publish_venue_fills_bundle", side_effect=_publish_then_stop):
        yield


# Modules the fleet reloads in place (orchestrator hot reload, botcore re-import of its core submodules).
_RELOADABLE_RUNTIME_MODULES = ("cachepaths", "state_io", "botcore", *_botcore_init._CORE_SUBMODULE_NAMES)


@contextlib.contextmanager
def preserved_runtime_modules(*extra_modules):
    """Let the block reload cachepaths, state_io, botcore or its core submodules; afterwards they, and
    ``extra_modules``, hold the objects they held before.

    ``importlib.reload`` re-executes a module in place: its classes and functions become new objects while the
    test modules collected earlier keep the old ones, so an identity check (``is``) in a later test passes or
    fails with the order the files run in. The saved namespaces are put back and the re-export syncs run again,
    so every module is bound to the objects it had before the block.
    """
    modules = [sys.modules[name] for name in _RELOADABLE_RUNTIME_MODULES if name in sys.modules] + list(extra_modules)
    saved = [(mod, dict(vars(mod))) for mod in modules]
    try:
        yield
    finally:
        for mod, namespace in saved:
            vars(mod).clear()
            vars(mod).update(namespace)
        sys.modules["cachepaths"]._sync_cachepaths_reexports()
        _botcore_init._sync_reexport_modules()


@pytest.fixture(autouse=True)
def _ai_guard_lanes_off_by_default(_isolation_patch):
    """Gateway tests drive mock instruments and predate the two-lane AI policy: keep the guarded/override
    lanes and the per-symbol risk budget off unless a test turns them on (``gw.guard_override_min_confidence``,
    ``gw.risk_budget_nav_pct``). The stop-loss grace after the US cash open reads the wall clock, so it is off
    as well unless a test sets ``gw.stop_loss_us_open_grace_min``: a stop-loss test must pass at any hour.
    The live order_guard.conf values are asserted by the config snapshot tests."""
    import orchestratorTrade.autonomous_intent_gateway as gw_mod

    real_parse = gw_mod.parse_intent_circuit_breaker_config

    def _parse_without_lanes(conf):
        cfg = real_parse(conf)
        cfg["guard_override_min_confidence"] = 0.0
        cfg["risk_budget_nav_pct"] = 0.0
        cfg["stop_loss_us_open_grace_min"] = 0.0
        return cfg

    _isolation_patch.setattr(gw_mod, "parse_intent_circuit_breaker_config", _parse_without_lanes)


@pytest.fixture(autouse=True)
def _symbol_cap_off_by_default(_isolation_patch):
    """Placement tests drive mock providers and predate the per-symbol exposure cap, which reads the lot book
    and the live NAV: every module buys outside it unless a test turns it on (``order_guard.symbol_cap_cfg``).
    ``real_symbol_cap_cfg`` hands a test the function itself."""
    import order_guard

    def exempt(module):
        return None

    exempt.real = order_guard.symbol_cap_cfg
    _isolation_patch.setattr(order_guard, "symbol_cap_cfg", exempt)


@pytest.fixture
def real_symbol_cap_cfg():
    import order_guard

    return order_guard.symbol_cap_cfg.real


@pytest.fixture
def no_kline_history(monkeypatch):
    """Serve empty kline history so estimate_T falls back to defaults instead of fetching candles over HTTP."""
    from intelligence.internal.state import survival

    monkeypatch.setattr(survival, "fetch_klines", lambda *_a, **_kw: ([], []))


@pytest.fixture
def offline_requests(monkeypatch):
    """Fail requests.get/post like an offline host (price-platform symbol discovery and other requests seams)."""
    from unittest.mock import MagicMock

    import requests

    for verb in ("get", "post"):
        monkeypatch.setattr(requests, verb, MagicMock(side_effect=ConnectionError("offline")))


@pytest.fixture
def no_kraken_pair_precision(monkeypatch):
    """Skip the Kraken pair-metadata HTTP fetch; round_price keeps the raw reprice target."""
    from unittest.mock import MagicMock

    from providers.kraken_provider import KrakenProvider

    monkeypatch.setattr(KrakenProvider, "pair_precision", MagicMock(return_value=None))


def write_empty_price_snapshot(directory: object, name: str) -> str:
    """Write an empty price-cache snapshot so a manager skips first-run live seeding; return its path."""
    path = os.path.join(str(directory), name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"items": {}, "fetchtime": {}}, fh)
    return path


@pytest.fixture
def temp_cache_dir(tmp_path):
    """Shared temporary cachedb directory fixture."""
    cache_dir = tmp_path / "cachedb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return str(cache_dir)


def setup_isolated_agy_stores(tmp_path, monkeypatch, *, autonomous_project_uuid: str | None = None) -> None:
    """Isolate Antigravity Web UI conversation store and topic registry inside ``tmp_path``."""
    ui_base = tmp_path / "ui_home" / ".gemini" / "antigravity-cli"
    (ui_base / "conversations").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AGY_UI_CLI_BASE", str(ui_base))
    monkeypatch.setenv("LLM_TOPIC_REGISTRY_PATH", str(tmp_path / "llm_topic_threads.json"))
    if autonomous_project_uuid is not None:
        projects = tmp_path / "ui_home" / ".gemini" / "config" / "projects"
        projects.mkdir(parents=True, exist_ok=True)
        (projects / "autonom.json").write_text(
            f'{{"id": "{autonomous_project_uuid}", "name": "autonommptrade"}}', encoding="utf-8",
        )
        (projects / "mptrade.json").write_text('{"id": "3ed4aa5d-mptrade", "name": "mptrade"}', encoding="utf-8")


T212_TEST_BASE_ENV: dict[str, str] = {
    "STRAT_CURRENCY": "USD",
    "YAHOO_SYMBOL": "TEST",
    "STRATEGY_MODE": "avg_tp",
    "STRAT_ENTRY_PCT": "20",
    "STRAT_DCA_PCT": "10",
    "STRAT_ENTRY_DISCOUNT_PCT": "0.2",
    "STRAT_DCA_DROP_PCT": "2",
    "STRAT_TAKEPROFIT_PCT": "3",
    "STRAT_MAX_DCA_BUYS": "3",
    "STRAT_MAX_BUDGET": "500",
    "STRAT_FX_FEE_PCT": "0.15",
    "STRAT_STOP_LOSS_PCT": "20",
    "STRAT_CHECK_MINUTES": "5",
    "STRAT_ORDER_TTL_MIN": "10",
    "STRAT_REENTRY_DROP_PCT": "0",
    "STRAT_REENTRY_TOLERANCE_PCT": "0",
    "STRAT_LOSS_ALERT_STEP": "1",
    "STRAT_LADDER_MIN_FREE": "6",
    "STRAT_SL_REBUY_ENABLED": "false",
    "STRAT_SL_REBUY_BOUNCE_PCT": "1.2",
    "STRAT_DCA_TREND_GATE_PCT": "0",
    "STRAT_TRAIL_PCT": "0",
    "STRAT_TRAIL_MIN_PROFIT_PCT": "5",
    "STRAT_REENTRY_HYBRID_ENABLED": "false",
    "STRAT_REENTRY_PEAK_RELATIVE": "false",
    "STRAT_REENTRY_PULLBACK_PCT": "1.5",
    "STRAT_REENTRY_PULLBACK_ADAPTIVE": "false",
    "STRAT_REENTRY_PULLBACK_K": "1.0",
    "STRAT_REENTRY_PULLBACK_MIN": "0.8",
    "STRAT_REENTRY_PULLBACK_MAX": "4.0",
    "STRAT_REENTRY_TTL_HOURS": "0.0",
    "STRAT_SL_MHDSL_ENABLED": "false",
    "STRAT_SL_DISASTER_BUFFER_RATIO": "0.30",
    "STRAT_SL_DISASTER_BUFFER_MAX_PCT": "15.0",
    "STRAT_SL_TREND_DEFER_MAX_SEC": "220.0",
    "STRAT_SL_BOUNCE_MIN_RECOVERY_PCT": "0.40",
    "STRAT_SL_BOUNCE_PULLBACK_PCT": "0.30",
    "STRAT_SL_STRUCTURAL_BREAK_ENABLED": "true",
    "STRAT_TP_MDHTP_ENABLED": "false",
    "STRAT_TP_STAGNATION_MAX_SEC": "1080.0",
}


def make_t212_test_env(**overrides) -> dict[str, str]:
    """Build a standard Trading 212 test environment dictionary with stringified overrides."""
    cfg = dict(T212_TEST_BASE_ENV)
    cfg.update({k: str(v) for k, v in overrides.items()})
    return cfg


def make_spot_test_params(**overrides):
    """Build a standard ``strategies.spot_engine.StratParams`` test instance with overrides."""
    from strategies import spot_engine as strat

    values = dict(
        currency="USD", entry_amount=100.0, entry_discount_pct=0.2,
        dca_amount=50.0, dca_drop_pct=2.0, check_minutes=2.0,
        takeprofit_pct=3.0, max_budget=500.0, max_dca_buys=3,
        enable_takeprofit=True, order_ttl_min=10.0, stop_loss_pct=12.5,
        adopt_cost=0.0, adopt_qty=0.0, reentry_drop_pct=0.0,
        reentry_tolerance_pct=0.05, reentry_adaptive=False,
        reentry_sl_bounce_pct=1.5, tp_tranches=[],
    )
    values.update(overrides)
    return strat.StratParams(**values)


def make_spot_live_test_params(**overrides):
    """Build a live-reconciliation ``strategies.spot_engine.StratParams`` test instance with overrides."""
    return make_spot_test_params(**{
        "takeprofit_pct": 5.0, "max_budget": 1000.0, "max_dca_buys": 10,
        "reentry_drop_pct": 2.2, "reentry_tolerance_pct": 0.0, **overrides,
    })


_DEFAULT_MARGINS_SNAPSHOT: dict | None = None


def make_test_margins(*, disable_external_pillars: bool = False, strip_venue_refs: bool = False, **overrides) -> dict:
    """Build an ``order_guard._load_margins()`` copy with optional test overrides."""
    global _DEFAULT_MARGINS_SNAPSHOT
    if _DEFAULT_MARGINS_SNAPSHOT is None:
        import guard_hierarchy

        _DEFAULT_MARGINS_SNAPSHOT = dict(
            guard_hierarchy._MARGINS
            or _botcore_init.parse_dotenv(
                os.path.join(os.path.dirname(guard_hierarchy._DEFAULT_ORDER_GUARD_ANCHOR), "order_guard.conf"),
                lower_keys=True,
                coerce_floats=True,
            )
        )
    base = dict(_DEFAULT_MARGINS_SNAPSHOT)
    if disable_external_pillars:
        base.update({
            "whale_guard_mode": "off",
            "orderbook_wall_guard_mode": "off",
            "funding_guard_mode": "off",
            "onchain_flow_guard_mode": "off",
            "geopolitical_guard_mode": "off",
            "weibull_exhaustion_policy": "off",
        })
    if strip_venue_refs:
        for k in (
            "binance_buy_reference", "binance_sell_reference",
            "kraken_buy_reference", "kraken_sell_reference",
            "hyperliquid_buy_reference", "hyperliquid_sell_reference",
            "assetguardian_buy_reference", "assetguardian_sell_reference",
            "monitortrades_buy_reference", "monitortrades_sell_reference",
            "tradeall_buy_reference", "tradeall_sell_reference",
            "rtrade_buy_reference", "rtrade_sell_reference",
            "vexecutor_buy_reference", "vexecutor_sell_reference",
            "vexecutor_rise_buy_reference", "vexecutor_rise_sell_reference",
            "kraken_window_h", "hyperliquid_window_h",
        ):
            base.pop(k, None)
        base.update({
            "default": 1.15, "binance": 1.15, "default_window_h": 0.0,
            "default_max_daily_trades": 30, "default_safeback_sec": 14 * 24 * 3600 + 60,
            "default_buy_reference": "strict",
            "default_sell_reference": "strict",
        })
    base.update(overrides)
    return base


def make_test_regime_context(symbol: str = "BTCUSDC", provider: str = "binance", *, regime: str = "bull"):
    """Build a fresh mock ``MarketRegimeContext`` for guard and instrument tests."""
    from market_regime import MarketRegimeContext, MarketRegimeDecision

    decision = MarketRegimeDecision(
        regime=regime, gradient=0.5, epsilon=0.1, strength=5.0,
        fresh=True, reason="signal", source="mock",
    )
    return MarketRegimeContext.from_decision(decision, symbol=symbol, provider=provider)


def make_cache24_test_manager(symbol: str, entries: list, tmp_dir: str, *, api_client=None):
    """Create a ``Cache24PriceManager`` pre-populated with ``entries = [[ts_ms, price], ...]``."""

    fname = os.path.join(tmp_dir, f"cache_24_{symbol}.json")
    with open(fname, "w", encoding="utf-8") as fh:
        json.dump({"items": {symbol: entries}, "fetchtime": {}}, fh)
    return cm.Cache24PriceManager(
        sync_ts=9999,
        symbols=[symbol],
        filename=fname,
        api_client=api_client if api_client is not None else MagicMock(),
    )


def make_synthetic_price_entries(
    n: int = 100,
    start_price: float = 60000.0,
    delta: float = 10.0,
    interval_ms: int = 800,
    start_ts_ms: int | None = None,
) -> list[list]:
    """Generate ``n`` ``[ts_ms, price]`` entries with a constant interval and price delta."""
    if start_ts_ms is None:
        start_ts_ms = int(time.time() * 1000) - n * interval_ms
    return [[start_ts_ms + i * interval_ms, start_price + i * delta] for i in range(n)]


_VENUE_ISOLATED_MODULES = (
    "common",
    "notify",
    "hl_client",
    "ipo_notify",
    "t212_broker_lifecycle",
    "t212_client",
    "market_data",
    "price_analysis",
    "signals",
    "strategy",
    "replay",
    "backtest",
    "order_manager",
)


def load_venue_modules(venue_subdir: str, *module_names: str):
    """Import ``module_names`` from ``<repo_root>/<venue_subdir>`` while preserving ``sys.path`` and ``sys.modules``."""
    venue_dir = os.path.join(_botcore_init._REPO_ROOT, venue_subdir)
    orig_sys_path = list(sys.path)
    clear_keys = set(_VENUE_ISOLATED_MODULES) | set(module_names)
    saved_mods = {k: sys.modules.get(k) for k in clear_keys}
    try:
        for k in clear_keys:
            sys.modules.pop(k, None)
        sys.path.insert(0, venue_dir)
        loaded = tuple(importlib.import_module(name) for name in module_names)
        return loaded[0] if len(loaded) == 1 else loaded
    finally:
        sys.path[:] = orig_sys_path
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class SingleProviderApi:
    """Minimal ``api`` test stub exposing ``provider_by_name`` for ``Instrument`` and registry tests."""

    def __init__(self, provider):
        self.provider = provider

    def provider_by_name(self, name):
        if str(name or "").casefold() == str(self.provider.name).casefold():
            return self.provider
        return None

    def cancel_order(self, symbol, order_id, *, provider_name=None):
        return self.provider.cancel_order(symbol, order_id)


from providers.base import MarketDataProvider


class DummySpotExecutionProvider(MarketDataProvider):
    """Minimal spot execution provider stub for ``Instrument.place`` and ``MarketApi.place`` tests."""

    name = "kraken"

    def __init__(
        self,
        name: str | None = None,
        *,
        symbol: str | None = None,
        order_id: str = "ord-1",
        free_bal: float = 10000.0,
        wait_short_trend: bool = False,
        requires_permit: bool = False,
        use_real_quantity_decision: bool = False,
        last_fill: float | None = None,
        orders=(),
        side_filter: str | None = None,
        orders_by_side: dict | None = None,
        filter_orders_by_side: bool = False,
        reject_empty_symbol: bool = False,
    ):
        if name is not None:
            self.name = name
        if last_fill is None and orders and isinstance(orders[-1], dict) and "price" in orders[-1]:
            last_fill = orders[-1]["price"]
        self._symbol = symbol
        self._order_id = order_id
        self._free_bal = free_bal
        self._wait_short_trend = wait_short_trend
        self._requires_permit = requires_permit
        self._use_real_quantity_decision = use_real_quantity_decision
        self._last_fill = last_fill
        self._orders = list(orders)
        self._side_filter = side_filter
        self._orders_by_side = orders_by_side
        self._filter_orders_by_side = filter_orders_by_side
        self._reject_empty_symbol = reject_empty_symbol

    def supports_symbol(self, sym):
        return self._symbol is None or sym == self._symbol

    def validate_symbol(self, sym):
        if self._reject_empty_symbol and not sym:
            raise ValueError("empty symbol")
        return None

    def last_opposite_fill(self, symbol, order_type):
        if self._last_fill is not None:
            return self._last_fill
        return super().last_opposite_fill(symbol, order_type)

    def guards_internally(self):
        return False

    def requires_cache_permit(self):
        return self._requires_permit

    def adjust_order_price(self, _sym, _side, px, **_kw):
        return float(px)

    def prepare_order_state(self, *_a, **_kw):
        return {}

    def defers_smart_cancel(self):
        return False

    def defers_smart_cancellation(self):
        return False

    def supports_business_minimum(self):
        return False

    def execution_enabled(self):
        return True

    def preflight_order(self, *a, **k):
        return None

    def round_amount(self, sym, q):
        return round(float(q), 4)

    def format_price(self, _sym, p):
        return float(p)

    def format_quantity(self, _sym, q):
        return float(q)

    def validate_order(self, _sym, _side, _px, _q):
        return None

    def min_notional(self, _sym):
        return 5.0

    def get_orders(self, _sym, side, _since):
        if self._orders_by_side is not None:
            return list(self._orders_by_side.get(side, []))
        if self._side_filter is not None and side != self._side_filter:
            return []
        if self._filter_orders_by_side:
            return [dict(x) for x in self._orders if x.get("side") == side]
        return list(self._orders)

    def should_wait_for_short_trend(self, _sym, _side):
        return self._wait_short_trend

    def free_balance(self, asset):
        return self._free_bal

    def get_current_price(self, sym):
        return 100.0

    def profit_guard_window_ref(self, *a, **k):
        return None

    def quantity_decision(self, symbol, side, price, qty, **kw):
        if self._use_real_quantity_decision:
            return super().quantity_decision(symbol, side, price, qty, **kw)
        from providers.quantity import QuantityDecision

        rc = kw.get("regime_context")
        sc = getattr(rc, "suggested_scale", 1.0) if (rc is not None and side == "BUY") else 1.0
        final_q = float(qty or 1.0) * (sc if 0 < sc < 1.0 else 1.0)
        return QuantityDecision(
            requested_qty=float(qty or 1.0),
            balance_cap=100.0,
            policy_cap=100.0,
            fee_cap=100.0,
            final_qty=final_q,
            scale_applied=(0 < sc < 1.0),
            applied_scale=sc,
        )

    def place_order(self, symbol, side, price, qty, **kw):
        return {"orderId": self._order_id, "qty": qty}


def make_transient_complete_claim(order_retry_mod):
    """Return ``(attempts, transient_complete_fn)`` that raises ``OSError`` on the first call and delegates thereafter."""
    real_complete = order_retry_mod.complete_claim
    attempts = []

    def transient_complete(*args, **kwargs):
        attempts.append((args, kwargs))
        if len(attempts) == 1:
            raise OSError("transient fsync failure")
        return real_complete(*args, **kwargs)

    return attempts, transient_complete


class MockHttpResponse:
    """Reusable mock HTTP response (``urllib.request.urlopen`` or ``requests``) supporting ``bytes``, ``str``, or JSON payloads."""

    def __init__(self, payload: bytes | str | dict | list = b"{}", *, status: int = 200, headers: dict | None = None):
        self._raw_payload = payload
        if isinstance(payload, bytes):
            self._body = payload
        elif isinstance(payload, str):
            self._body = payload.encode("utf-8")
        else:
            self._body = json.dumps(payload).encode("utf-8")
        self.status = status
        self.headers = dict(headers) if headers is not None else {}

    def read(self, _max_bytes: int | None = None) -> bytes:
        return self._body

    def json(self):
        if isinstance(self._raw_payload, (dict, list)):
            return self._raw_payload
        return json.loads(self._body.decode("utf-8"))

    def raise_for_status(self) -> None:
        return None

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class DummyTrailingAdapter:
    """Minimal ``TrailingCore`` adapter stub with configurable ``assets_list``, ``free``, ``px``, and ``trend_val``."""

    def __init__(
        self,
        *,
        assets_list=None,
        free=1.0,
        px=100.0,
        trend_val: float = 0.0,
    ):
        self._assets = list(assets_list) if assets_list is not None else [("BTC", "BTC", "BTCUSDC", 15.0)]
        self.free = free
        self.px = px
        self.trend_val = trend_val
        self.skip_sell_trends = []

    def assets(self):
        return list(self._assets)

    def begin_tick(self):
        return True

    def free_qty(self, _asset):
        return self.free

    def total_qty(self, _asset):
        return self.free

    def price(self, _pair):
        return self.px

    def trend(self, _pair):
        return self.trend_val

    def log_hold(self, *_a):
        pass

    def log_skip_sell_trend(self, sym, tr):
        self.skip_sell_trends.append((sym, tr))


# Longest rendering of the clock-driven macro calendar line in a bare supervisor prompt over a 400-day sweep, while no
# tier-1 release is listed: the evening of a US market holiday with a long name (Martin Luther King Jr. Day, 2027-01-18
# 21:00 EET). Word-budget tests pin the sensor clock here so their result does not depend on the hour the suite runs.
# Not covered: on six days of 2027 a listed release makes the line up to 6 words longer (81 on 2027-04-28 12:55 UTC).
PEAK_MACRO_CALENDAR_TS = 1800298800.0


class DummyLlmClient:
    """Reusable deterministic ``LlmClient`` test stub recording calls and prompts."""

    _custom_runner = True

    def __init__(self, response_dict=None, *, raises_timeout: bool = False):
        self.response_dict = response_dict
        self.raises_timeout = raises_timeout
        self.last_prompt = None
        self.prompts = []
        self.calls = []
        self.call_count = 0

    def query_json(self, prompt: str = "", timeout_sec: float = 25.0, thread_title=None, **kwargs):
        self.call_count += 1
        self.last_prompt = prompt
        self.prompts.append(prompt)
        self.calls.append((prompt, {"timeout_sec": timeout_sec, "thread_title": thread_title, **kwargs}))
        if self.raises_timeout:
            return None
        if callable(self.response_dict):
            return self.response_dict(prompt, timeout_sec=timeout_sec, thread_title=thread_title, **kwargs)
        return self.response_dict

    def query_topic_json(self, topic_key: str, prompt: str, *, subtitle: str | None = None, **kwargs):
        from intelligence.sentiment.llm_client import query_topic_json

        return query_topic_json(self, topic_key, prompt, subtitle=subtitle, **kwargs)


class _TempDirPath(str):
    """Temporary directory path string that also exposes ``/`` and ``.cleanup()``."""

    def __truediv__(self, other: str) -> Path:
        return Path(str(self)) / other

    def cleanup(self) -> None:
        shutil.rmtree(str(self), ignore_errors=True)


class TempDirTestCase(unittest.TestCase):
    """Shared ``unittest.TestCase`` base class that provisions ``self.tmp = _TempDirPath(tempfile.mkdtemp())`` in ``setUp``."""

    def setUp(self):
        self.tmp = _TempDirPath(tempfile.mkdtemp())

    def tearDown(self):
        self.tmp.cleanup()


from intelligence.macro.daemon_ssot import CachedHttpJsonCollector


class DummyCachedHttpJsonCollector(CachedHttpJsonCollector):
    """Reusable ``CachedHttpJsonCollector`` test stub with configurable payload parser."""

    def __init__(
        self,
        cache_ttl_sec: float = 60.0,
        default_ttl_sec: float = 60.0,
        endpoint_url: str = "https://example.test/api",
        default_endpoint_fn=lambda: "https://example.test/api",
        *,
        parse_fn=None,
        **kwargs,
    ):
        self._parse_fn = parse_fn
        super().__init__(cache_ttl_sec, default_ttl_sec, endpoint_url, default_endpoint_fn, **kwargs)

    def _parse_fetched_payload(self, data, now):
        if self._parse_fn is not None:
            return self._parse_fn(data, now)
        if not isinstance(data, dict):
            return None
        return {"ok": True, "value": data.get("v", 0), "val": data.get("val"), "ts": now}


class TrailingTestBase(TempDirTestCase):
    """Shared base class for trailing-stop unit tests with isolated temp state file and TRAIL_PCT restore."""

    TRAIL_MODULE = None
    TRAIL_DEFAULTS: dict[str, float] = {}
    ENV_OVERRIDES: dict[str, str | None] = {}
    SUPPRESS_MODULE_NOTIFY: bool = False

    def setUp(self):
        super().setUp()
        self.sf = os.path.join(self.tmp, "trailing_state.json")
        self._orig_trail_pct = {}
        if self.TRAIL_MODULE is not None:
            self._orig_trail_pct = dict(self.TRAIL_MODULE.TRAIL_PCT)
            self.TRAIL_MODULE.TRAIL_PCT.update(self.TRAIL_DEFAULTS)
            if self.SUPPRESS_MODULE_NOTIFY:
                self.TRAIL_MODULE.notify = lambda **kw: None
        self._orig_env = {k: os.environ.get(k) for k in self.ENV_OVERRIDES}
        for k, v in self.ENV_OVERRIDES.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def tearDown(self):
        for k, prev in getattr(self, "_orig_env", {}).items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        if self.TRAIL_MODULE is not None:
            self.TRAIL_MODULE.TRAIL_PCT.clear()
            self.TRAIL_MODULE.TRAIL_PCT.update(self._orig_trail_pct)
        super().tearDown()


def make_fake_chronos_pipeline(fill_value: float = 0.5, *, last_col_value: float | None = None):
    """Return a minimal Chronos pipeline stub whose ``predict`` returns tensor-like objects with ``.numpy()``."""
    import numpy as np

    def _predict(contexts, prediction_length: int):
        out = []
        for _ in contexts:
            mat = np.full((3, prediction_length), fill_value, dtype=float)
            if last_col_value is not None:
                mat[:, -1] = last_col_value
            out.append(SimpleNamespace(numpy=lambda m=mat: m))
        return out

    return SimpleNamespace(predict=_predict)


@pytest.fixture(autouse=True)
def restore_strategy_step():
    """Ensure spot_engine.Strategy.step is restored if a test monkeypatches it directly."""
    from strategies import spot_engine

    orig = spot_engine.Strategy.step
    yield
    spot_engine.Strategy.step = orig


@pytest.fixture(autouse=True)
def _restore_tradeall_kalman_ref():
    """Undo the Kalman tracker that TrendCoordinator.__init__ publishes in tradeall._kalman_ref.

    The global gates every later track_and_place_order; left behind, its empty signal
    fails closed for BUYs in unrelated tests. Resolved lazily so tests that import
    tradeall mid-test are covered and conftest never imports it eagerly."""
    saved = getattr(sys.modules.get("tradeall"), "_kalman_ref", None)
    yield
    if (tradeall_mod := sys.modules.get("tradeall")) is not None:
        tradeall_mod._kalman_ref = saved


@pytest.fixture(autouse=True)
def _isolate_monitortrades_state(tmp_path, _isolation_patch):
    """Keep every test away from the shared monitortrades state file (cachedb/mt_state.json)."""
    _isolation_patch.setattr(
        _mt_init, "_MT_STATE_FILE", str(tmp_path / "mt_state.json"))


@pytest.fixture(scope="session", autouse=True)
def _shutdown_runtime_threads_after_suite():
    yield

    cm.CacheManagerInterface.shutdown_all_instances()
    cm.CacheShortTrendManager.shutdown_all_instances()
    cm.CacheFactory.shutdown_all()

    from binance_api import bapi_client, bapi_ws, bapi_ws_bridge
    if bapi_ws_bridge._ws_bridge is not None:
        bapi_ws_bridge._ws_bridge.stop()
    assert bapi_client.stop_periodic_resync(), "BinanceTimeResync did not stop"
    bapi_ws.bapi_ws_manager.stop()

    forbidden = {
        "BinanceTimeResync", "CacheTradeManager",
        "CacheOrderFilledManager",
        "CacheOrderOpenManager",
        "CacheCurrentPriceManager", "HyperliquidPriceWS", "KrakenPriceWS",
        "InstantTrendFullEval", "InstantTrendFlush",
        "ShortTrendFullEval", "ShortTrendFlush",
    }
    leaked = sorted(thread.name for thread in threading.enumerate()
                    if thread.name in forbidden)
    assert not leaked, f"runtime threads left behind after the suite: {leaked}"
    for path in _TRACKED_MKDTEMP_DIRS:
        shutil.rmtree(path, ignore_errors=True)
    _TRACKED_MKDTEMP_DIRS.clear()
    _execution_audit_tmp.cleanup()
    _notification_state_tmp.cleanup()
    _t212_cfg_tmp.cleanup()
    _cachedb_tmp.cleanup()

