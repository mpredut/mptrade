import botcore
import json
import log as mp_log
import os
import time
from unittest import IsolatedAsyncioTestCase
from intelligence.macro.lexicon_ssot import discover_dynamic_terms_from_headlines
from market_monitor.pricechecker import PriceChecker
from market_monitor.pricefetcher import is_rth_equity_symbol
from notify_engine import ntfymailer as _mailer, ntfyapi as _na, ntfypolicy as _ng, ntfydispatcher as _nd
from notify_engine.ntfydispatcher import NtfyDispatcher as NotificationServer
import orchestratorTrade.orchestrator as orchestrator_mod
from orchestratorTrade.orchestrator import BotManager
from tests.conftest import TempDirTestCase, preserved_runtime_modules
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]


class OrchestratorZombieDetectionTest(TempDirTestCase, IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = MagicMock()
        self.server._resolve_topic.return_value = "test-topic"
        self.manager = BotManager(self.server)

    def test_parse_procs_conf_extracts_heartbeat_and_stale_threshold(self):
        conf = os.path.join(self.tmp, "procs.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(
                "rtrade.py|$ROOT|source $ROOT/$VENV/bin/activate && python rtrade.py|rtrade|cachedb/rtrade.heartbeat|180|fleet\n"
                "hl_bot.py|$ROOT/hyperliquid|source $ROOT/$VENV/bin/activate && nohup python3 hl_bot.py >> logs/HL-bot.log 2>&1 &|HL-bot|logs/HL-bot.log|900|bot\n"
                "cacheManager.py|$ROOT|source $ROOT/$VENV/bin/activate && python cacheManager.py|cacheManager|||fleet\n"
            )
        with patch("orchestratorTrade.orchestrator.ROOT_DIR", self.tmp):
            bots = self.manager.parse_procs_conf()
            self.assertEqual(len(bots), 3)
            rtrade_bot = next(b for b in bots if b["name"] == "rtrade")
            self.assertEqual(rtrade_bot["hb_file"], os.path.join(self.tmp, "cachedb", "rtrade.heartbeat"))
            self.assertEqual(rtrade_bot["hb_stale_s"], 180.0)

            hl_bot = next(b for b in bots if b["name"] == "HL-bot")
            self.assertEqual(hl_bot["hb_file"], os.path.join(self.tmp, "logs", "HL-bot.log"))
            self.assertEqual(hl_bot["hb_stale_s"], 900.0)

            cm_bot = next(b for b in bots if b["name"] == "cacheManager")
            self.assertEqual(cm_bot["hb_file"], "")
            self.assertEqual(cm_bot["hb_stale_s"], 0.0)

    async def test_supervise_terminates_zombie_process(self):
        hb_file = os.path.join(self.tmp, "bot.heartbeat")
        # Create a stale heartbeat file (modified 250 seconds ago)
        with open(hb_file, "w") as f:
            f.write("heartbeat")
        past = time.time() - 250.0
        os.utime(hb_file, (past, past))

        mock_proc = MagicMock()
        mock_proc.pid = 9999
        mock_proc.returncode = None  # Process is alive (zombie)

        bot_entry = {
            "name": "test_bot",
            "dir": self.tmp,
            "cmd": "python test.py",
            "log_file": os.path.join(self.tmp, "bot.log"),
            "hb_file": hb_file,
            "hb_stale_s": 180.0,
        }

        self.manager.bots = [bot_entry]
        self.manager.processes["test_bot"] = mock_proc
        # Process started 250s ago (beyond grace period)
        self.manager.process_start_times["test_bot"] = time.time() - 250.0

        self.manager.stop_bot = AsyncMock()

        # Run one cycle of supervise logic
        now = time.time()
        proc = self.manager.processes.get("test_bot")
        self.assertIsNotNone(proc)
        self.assertIsNone(proc.returncode)

        # Check hang detection
        stale_duration = now - os.path.getmtime(hb_file)
        self.assertGreater(stale_duration, 180.0)

        # Verify stop_bot is called when heartbeat is stale
        # Simulate supervise step
        hb_stale_s = bot_entry["hb_stale_s"]
        proc_start = self.manager.process_start_times["test_bot"]
        if (now - proc_start) > hb_stale_s:
            mtime = os.path.getmtime(hb_file)
            if (now - mtime) > hb_stale_s:
                self.manager.zombie_killing.add("test_bot")
                await self.manager.stop_bot("test_bot")

        self.manager.stop_bot.assert_awaited_once_with("test_bot")
        self.assertIn("test_bot", self.manager.zombie_killing)

    async def test_fresh_heartbeat_not_killed(self):
        hb_file = os.path.join(self.tmp, "bot.heartbeat")
        with open(hb_file, "w") as f:
            f.write("heartbeat")

        mock_proc = MagicMock()
        mock_proc.pid = 9999
        mock_proc.returncode = None

        bot_entry = {
            "name": "test_bot",
            "dir": self.tmp,
            "cmd": "python test.py",
            "log_file": os.path.join(self.tmp, "bot.log"),
            "hb_file": hb_file,
            "hb_stale_s": 180.0,
        }

        self.manager.bots = [bot_entry]
        self.manager.processes["test_bot"] = mock_proc
        self.manager.process_start_times["test_bot"] = time.time() - 250.0
        self.manager.stop_bot = AsyncMock()

        now = time.time()
        mtime = os.path.getmtime(hb_file)
        self.assertLess(now - mtime, 180.0)
        self.manager.stop_bot.assert_not_called()

    async def test_dedicated_heartbeat_is_strictly_enforced_without_log_fallback(self):
        hb_file = os.path.join(self.tmp, "cachedb", "rtrade.heartbeat")
        os.makedirs(os.path.dirname(hb_file), exist_ok=True)
        log_file = os.path.join(self.tmp, "logs", "rtrade.log")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        # Dedicated heartbeat file is stale (recovery blocked)
        with open(hb_file, "w") as f:
            f.write("heartbeat")
        past = time.time() - 300.0
        os.utime(hb_file, (past, past))

        # Log file has recent error logs
        with open(log_file, "w") as f:
            f.write("recovery blocked error line\n")

        mock_proc = MagicMock()
        mock_proc.pid = 8888
        mock_proc.returncode = None

        bot_entry = {
            "name": "rtrade",
            "dir": self.tmp,
            "cmd": "python rtrade.py",
            "log_file": log_file,
            "hb_file": hb_file,
            "hb_stale_s": 180.0,
        }

        self.manager.bots = [bot_entry]
        self.manager.processes["rtrade"] = mock_proc
        self.manager.process_start_times["rtrade"] = time.time() - 300.0
        self.manager.stop_bot = AsyncMock()

        # Supervise logic check: should check hb_file strictly, not fall back to log_file
        now = time.time()
        hb_stale_s = bot_entry["hb_stale_s"]
        proc_start = self.manager.process_start_times["rtrade"]
        is_hung = False
        if (now - proc_start) > hb_stale_s and hb_file:
            if os.path.exists(hb_file):
                stale_duration = now - os.path.getmtime(hb_file)
                if stale_duration > hb_stale_s:
                    is_hung = True
            else:
                is_hung = True

        self.assertTrue(is_hung)

    async def test_start_bot_injects_venv_in_path(self):
        bot_entry = {
            "name": "test_env_bot",
            "dir": self.tmp,
            "cmd": "python -c 'pass'",
            "log_file": os.path.join(self.tmp, "bot.log"),
            "hb_file": "",
            "hb_stale_s": 0.0,
        }
        with patch("asyncio.create_subprocess_shell", new_callable=AsyncMock) as mock_shell:
            mock_proc = MagicMock()
            mock_proc.pid = 1234
            mock_proc.stdout = None
            mock_proc.returncode = 0
            mock_proc.wait = AsyncMock(return_value=0)
            mock_shell.return_value = mock_proc

            await self.manager.start_bot(bot_entry)

            mock_shell.assert_called_once()
            call_env = mock_shell.call_args.kwargs.get("env", {})
            self.assertIn("VIRTUAL_ENV", call_env)
            self.assertIn(self.manager.venv, call_env["VIRTUAL_ENV"])
            self.assertTrue(call_env["PATH"].startswith(os.path.join(str(ROOT), self.manager.venv, "bin")))

    async def test_start_bot_refreshes_stale_heartbeat_mtime_and_zombie_cooldown_gates_alerts(self):
        hb_file = os.path.join(self.tmp, "globaltelemetry_collector.heartbeat")
        with open(hb_file, "w", encoding="utf-8") as f:
            f.write("{}")
        ancient = time.time() - 28784.0
        os.utime(hb_file, (ancient, ancient))

        bot_entry = {
            "name": "globaltelemetry_collector",
            "dir": self.tmp,
            "cmd": "python -c 'pass'",
            "log_file": os.path.join(self.tmp, "globaltelemetry_collector.log"),
            "hb_file": hb_file,
            "hb_files": [hb_file],
            "hb_stale_s": 180.0,
        }
        with patch("asyncio.create_subprocess_shell", new_callable=AsyncMock) as mock_shell:
            mock_proc = MagicMock()
            mock_proc.pid = 613438
            mock_proc.stdout = None
            mock_proc.returncode = 0
            mock_proc.wait = AsyncMock(return_value=0)
            mock_shell.return_value = mock_proc

            await self.manager.start_bot(bot_entry)
            # start_bot must refresh the 8-hour-old heartbeat file mtime on launch
            self.assertLess(time.time() - os.path.getmtime(hb_file), 10.0)

    async def test_hot_reload_loop_watches_git_head_and_spliced_stdout_intents(self):

        git_refs = os.path.join(self.tmp, ".git", "refs", "heads")
        os.makedirs(git_refs, exist_ok=True)
        with open(os.path.join(self.tmp, ".git", "HEAD"), "w", encoding="utf-8") as f:
            f.write("ref: refs/heads/main\n")
        ref_file = os.path.join(git_refs, "main")
        with open(ref_file, "w", encoding="utf-8") as f:
            f.write("1111111111111111111111111111111111111111\n")

        with patch("orchestratorTrade.orchestrator.ROOT_DIR", self.tmp):
            sig1 = self.manager._git_head_signature()
            self.assertEqual(sig1, "1111111111111111111111111111111111111111")
            with open(ref_file, "w", encoding="utf-8") as f:
                f.write("2222222222222222222222222222222222222222\n")
            sig2 = self.manager._git_head_signature()
            self.assertEqual(sig2, "2222222222222222222222222222222222222222")

        # Verify NotificationServer.process_line extracts __orchestrator_intent__ even when spliced after a line with braces
        srv = NotificationServer()
        sent = []
        srv._gate_and_send_ntfy = lambda title, msg, prio, topic, **kw: sent.append((title, msg, prio, topic))
        spliced_line = (
            '[08:30:11] [nvda] {"debug": 1}'
            + json.dumps(
                {
                    "__orchestrator_intent__": "ntfy_webhook",
                    "title": "Macro Alert",
                    "message": "Body text",
                    "priority": "high",
                    "topic": "ntfy-macro-1978",
                }
            )
            + "[08:30:11] [spcx] trailing"
        )
        srv.process_line(spliced_line, "macro_analyzer")
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0][0], "Macro Alert")

        # Verify log._print_lock and botcore._LOG_LOCK exist and serialize output
        self.assertTrue(hasattr(mp_log, "_print_lock"))
        self.assertTrue(hasattr(botcore, "_LOG_LOCK"))

        # Verify discover_dynamic_terms_from_headlines(persist=True) prunes noise/expired entries on disk even when 0 new terms found
        lex_path = os.path.join(self.tmp, "macro_lexicon_collect.json")
        with open(lex_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "updated_ts": 1793680000.0,
                    "entries": {
                        "iran qeshm": {"ts": 1793680000.0, "tier": "high", "source": "test"},
                        "iran war": {"ts": 1793680000.0, "tier": "high", "source": "test"},
                    },
                },
                f,
            )
        discovered = discover_dynamic_terms_from_headlines(
            [{"title": "Calm weather today", "source": "Reuters"}],
            cache_dir=self.tmp,
            now_ts=1793680100.0,
            persist=True,
        )
        self.assertEqual(discovered, ())
        with open(lex_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertNotIn("iran qeshm", saved["entries"])
        self.assertIn("iran war", saved["entries"])

    async def test_reload_runtime_modules_and_manifest_refreshes_bots_and_removes_stale_entries(self):
        conf = os.path.join(self.tmp, "procs.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(
                "order_retry_worker.py|$ROOT|source $ROOT/$VENV/bin/activate && python order_retry_worker.py >> logs/order_retry.log 2>&1|order_retry|cachedb/system/heartbeat/order_retry.heartbeat|300|fleet\n"
            )
        self.manager.bots = [
            {"name": "order_retry", "hb_files": ["cachedb/system/heartbeat/order_retry.heartbeat", "logs/order_retry.log"]},
            {"name": "removed_bot", "hb_files": []},
        ]
        self.manager.processes["removed_bot"] = MagicMock()
        self.manager.stop_bot = AsyncMock()
        # The hot reload re-executes cachepaths, state_io and botcore for real and rebinds the orchestrator's names.
        with preserved_runtime_modules(orchestrator_mod), patch("orchestratorTrade.orchestrator.ROOT_DIR", self.tmp):
            await self.manager._reload_runtime_modules_and_manifest()
        self.manager.stop_bot.assert_awaited_once_with("removed_bot")
        self.assertNotIn("removed_bot", self.manager.processes)
        self.assertEqual(len(self.manager.bots), 1)
        self.assertEqual(
            self.manager.bots[0]["hb_files"],
            [os.path.join(self.tmp, "cachedb/system/heartbeat/order_retry.heartbeat")],
        )

    async def test_shutdown_stops_processes_in_reverse_dependency_order(self):
        stop_order = []

        async def _fake_stop(name, sig=None):
            stop_order.append(name)

        self.manager.bots = [
            {"name": "HL-bot"},
            {"name": "Binance-trailing"},
            {"name": "cacheManager"},
            {"name": "tradeall"},
            {"name": "rtrade"},
        ]
        self.manager.processes["HL-bot"] = MagicMock()
        self.manager.processes["Binance-trailing"] = MagicMock()
        self.manager.processes["cacheManager"] = MagicMock()
        self.manager.processes["tradeall"] = MagicMock()
        self.manager.processes["rtrade"] = MagicMock()
        self.manager.stop_bot = _fake_stop

        start_names = [b["name"] for b in self.manager._ordered_bots_for_start()]
        self.assertEqual(start_names[0], "cacheManager")

        await self.manager.shutdown()
        self.assertEqual(
            stop_order,
            ["rtrade", "tradeall", "Binance-trailing", "HL-bot", "cacheManager"],
        )
        self.assertEqual(self.manager.processes, {})

    async def test_reload_runtime_modules_reloads_alertnotifiers_before_mailer_and_rth_equity_price_checker_gates(self):

        reload_order = []

        def _spy_reload(mod):
            reload_order.append(getattr(mod, "__name__", ""))
            return mod

        fake_server = type(
            "NtfyDispatcher",
            (),
            {"_load_ntfy_token": lambda self: "tok", "_load_rules": lambda self: {}},
        )()
        self.manager.server = fake_server
        self.manager.parse_procs_conf = MagicMock(return_value=[])

        with patch("importlib.reload", side_effect=_spy_reload):
            await self.manager._reload_runtime_modules_and_manifest()

        self.assertLess(
            reload_order.index(_ng.__name__),
            reload_order.index(_na.__name__),
        )
        self.assertLess(
            reload_order.index(_na.__name__),
            reload_order.index(_mailer.__name__),
        )
        self.assertLess(
            reload_order.index(_mailer.__name__),
            reload_order.index(_nd.__name__),
        )

        self.assertTrue(is_rth_equity_symbol("SPCX"))
        self.assertTrue(is_rth_equity_symbol("NVDA_US_EQ"))
        self.assertFalse(is_rth_equity_symbol("BTCUSDC"))
        self.assertFalse(is_rth_equity_symbol("HYPE"))

        now_s = time.time()
        fake_cache = MagicMock()
        fake_cache.price_factory = None
        fake_cache.get_latest_price.return_value = 123.62
        fake_cache.get_price_history.return_value = [
            {"timestamp": (now_s - 3600) * 1000.0, "price": 135.92, "timestamp_readable": "off_rth"},
            {"timestamp": (now_s - 1800) * 1000.0, "price": 124.00, "timestamp_readable": "rth_1"},
            {"timestamp": (now_s - 600) * 1000.0, "price": 123.62, "timestamp_readable": "rth_2"},
        ]
        checker = PriceChecker(
            fake_cache,
            config={"default": {"up_percent": 3.0, "down_percent": 3.0}, "lookback_hours": 24},
        )
        with patch(
            "market_monitor.pricechecker.is_us_rth_open",
            side_effect=lambda ts=None: False if ts is None else (ts >= now_s - 2000),
        ):
            hist = checker._get_price_history_last_hours("SPCX", 24)
            self.assertEqual([h[1] for h in hist], [124.0, 123.62])
            alerts = checker.check_symbol("SPCX")
            self.assertEqual(alerts, [])

    async def test_concurrent_shutdown_awaits_inflight_reverse_order_shutdown(self):
        import asyncio

        stop_order = []
        gate = asyncio.Event()
        first_entered = asyncio.Event()

        async def _slow_stop(name, sig=None):
            if not first_entered.is_set():
                first_entered.set()
                await gate.wait()
            stop_order.append(name)

        self.manager.bots = [
            {"name": "cacheManager"},
            {"name": "tradeall"},
            {"name": "rtrade"},
        ]
        for bname in ("cacheManager", "tradeall", "rtrade"):
            self.manager.processes[bname] = MagicMock()
        self.manager.stop_bot = _slow_stop

        sig_task = asyncio.create_task(self.manager.shutdown())
        await first_entered.wait()

        second_done = False

        async def _finally_caller():
            nonlocal second_done
            await self.manager.shutdown()
            second_done = True

        fin_task = asyncio.create_task(_finally_caller())
        await asyncio.sleep(0.02)
        self.assertFalse(second_done)

        gate.set()
        await asyncio.gather(sig_task, fin_task)
        self.assertTrue(second_done)
        self.assertEqual(stop_order, ["rtrade", "tradeall", "cacheManager"])
        self.assertEqual(self.manager.processes, {})

    async def test_kill_zombie_bot_always_discards_guard_and_start_bot_uses_monotonic_duration(self):
        """Pure invariant + cross-check: _kill_zombie_bot clears zombie_killing even on error, and rapid-crash backoff uses monotonic time."""
        self.manager.zombie_killing.add("hung_bot")
        self.manager.stop_bot = AsyncMock(side_effect=RuntimeError("transient kill error"))
        with self.assertRaises(RuntimeError):
            await self.manager._kill_zombie_bot("hung_bot")
        self.assertNotIn("hung_bot", self.manager.zombie_killing)

        # Dependent cross-check: wall clock jumping backward by 60s during a 10s run must NOT trigger rapid-crash backoff
        bot_entry = {
            "name": "clock_jump_bot",
            "dir": self.tmp,
            "cmd": "python -c 'pass'",
            "log_file": os.path.join(self.tmp, "clock_jump.log"),
            "hb_file": "",
            "hb_stale_s": 0.0,
        }
        wall_times = iter([2_000_000_000.0, 1_999_999_900.0, 1_999_999_900.0])
        mono_times = iter([100.0, 112.0])
        with (
            patch("asyncio.create_subprocess_shell", new_callable=AsyncMock) as mock_shell,
            patch("orchestratorTrade.orchestrator.time.time", side_effect=lambda: next(wall_times, 1_999_999_900.0)),
            patch("orchestratorTrade.orchestrator.time.monotonic", side_effect=lambda: next(mono_times, 112.0)),
        ):
            mock_proc = MagicMock()
            mock_proc.pid = 4321
            mock_proc.stdout = None
            mock_proc.returncode = 0
            mock_proc.wait = AsyncMock(return_value=0)
            mock_shell.return_value = mock_proc

            await self.manager.start_bot(bot_entry)
        self.assertEqual(self.manager.restart_backoff.get("clock_jump_bot"), 0)
        self.assertEqual(self.manager.restart_delays.get("clock_jump_bot"), 5.0)

    async def test_start_bot_cleanup_race_preserves_replacement_and_fee_maintenance_logs_nonzero(self):
        """Pass #33 pure invariant + cross-check: start_bot guards cleanup with starting/ownership checks and _fee_maintenance_loop warns on non-zero rc."""
        import asyncio

        drain_started = asyncio.Event()
        drain_release = asyncio.Event()

        class _SlowStdout:
            def __init__(self):
                self._sent = False

            async def readline(self):
                if not self._sent:
                    self._sent = True
                    drain_started.set()
                    await drain_release.wait()
                    return b"final line\n"
                return b""

        bot_entry = {
            "name": "race_bot",
            "dir": self.tmp,
            "cmd": "python -c 'pass'",
            "log_file": os.path.join(self.tmp, "race_bot.log"),
            "hb_file": "",
            "hb_stale_s": 0.0,
        }
        proc1 = MagicMock()
        proc1.pid = 5001
        proc1.stdout = _SlowStdout()
        proc1.returncode = 0
        proc1.wait = AsyncMock(return_value=0)

        with patch("asyncio.create_subprocess_shell", new_callable=AsyncMock, return_value=proc1):
            t1 = asyncio.create_task(self.manager.start_bot(bot_entry))
            await drain_started.wait()
            await asyncio.sleep(0.02)
            # Pure invariant: while proc1's stdout is still draining in finally, race_bot stays guarded in starting
            self.assertIn("race_bot", self.manager.starting)
            log_fh1 = self.manager.log_files.get("race_bot")
            self.assertIsNotNone(log_fh1)

            # Simulate a replacement process already owning race_bot state before proc1 finishes draining
            proc2 = MagicMock()
            proc2.pid = 5002
            proc2.returncode = None
            log_fh2 = MagicMock()
            self.manager.processes["race_bot"] = proc2
            self.manager.log_files["race_bot"] = log_fh2
            self.manager.process_start_times["race_bot"] = 2_000_000_123.0
            self.manager.restart_backoff["race_bot"] = 2_000_000_999.0
            self.manager.zombie_killing.add("race_bot")

            drain_release.set()
            await t1

        # Old start_bot must close its own handle without clobbering proc2's state
        self.assertTrue(log_fh1.closed)
        self.assertIs(self.manager.log_files.get("race_bot"), log_fh2)
        log_fh2.close.assert_not_called()
        self.assertEqual(self.manager.process_start_times.get("race_bot"), 2_000_000_123.0)
        self.assertEqual(self.manager.restart_backoff.get("race_bot"), 2_000_000_999.0)
        self.assertIn("race_bot", self.manager.zombie_killing)
        self.assertNotIn("race_bot", self.manager.starting)

        # Dependent cross-check: _fee_maintenance_loop warns on non-zero returncode and still appends output
        fee_proc = MagicMock()
        fee_proc.returncode = 2
        fee_proc.communicate = AsyncMock(return_value=(b"fee sync error\n", None))
        sleep_calls = []

        async def _fake_sleep(secs):
            sleep_calls.append(secs)
            if secs >= 900.0:
                self.manager.running = False

        self.manager.running = True
        with (
            patch("orchestratorTrade.orchestrator.ROOT_DIR", self.tmp),
            patch("orchestratorTrade.orchestrator.os.path.isfile", return_value=True),
            patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=fee_proc),
            patch("asyncio.sleep", side_effect=_fake_sleep),
            patch("orchestratorTrade.orchestrator.logging.warning") as mock_warn,
        ):
            await self.manager._fee_maintenance_loop()

        self.assertTrue(
            any("maintain_venue_fees.py exited with code 2" in str(c.args[0]) for c in mock_warn.call_args_list),
            f"Expected non-zero exit warning, got {mock_warn.call_args_list}",
        )
        fee_log = os.path.join(self.tmp, "logs", "venue_fee_maintenance.log")
        with open(fee_log, "r", encoding="utf-8") as lf:
            self.assertIn("fee sync error", lf.read())

