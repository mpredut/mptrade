import asyncio
from collections import defaultdict, deque
import contextlib
import hashlib
import importlib
import logging
import math
import os
import re
import signal
import sys
import time
from typing import Dict, Any, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] Orchestrator: %(message)s")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
import botcore
from botcore import evaluate_heartbeat_files_freshness, parse_procs_manifest
botcore.load_root_config()
import cachepaths as _cp
from cachepaths import organize_cachedb_subdomains, resolve_cachedb_filepath
from instrument_registry import adopted_instruments_path
import notify_engine.ntfypolicy as _ng
import notify_engine.ntfyapi as _na
import notify_engine.ntfymailer as _mailer
import notify_engine.ntfydispatcher as _nd
from notify_engine.ntfydispatcher import NtfyDispatcher
import state_io as _sio
from state_io import open_append_text_file, read_bytes_file


def _bot_hb_files(bot: Dict[str, Any]) -> List[str]:
    return bot.get("hb_files") or ([bot["hb_file"]] if bot.get("hb_file") else [])


def _close_process_transport(proc: Any) -> None:
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        try:
            transport.close()
        except Exception:
            pass


_APPEND_REDIRECT_RE = re.compile(r">>\s*[^\s]+")


class BotManager:
    def __init__(self, server: NtfyDispatcher):
        self.server = server
        self.processes: Dict[str, asyncio.subprocess.Process] = {}
        self.log_files: Dict[str, Any] = {}
        self.bots: List[Dict[str, Any]] = []
        self.restart_backoff: Dict[str, float] = {}
        self.restart_delays: Dict[str, float] = {}
        self.starting: set[str] = set()
        self.process_start_times: Dict[str, float] = {}
        self.zombie_killing: set[str] = set()
        self.zombie_alert_cooldowns: Dict[str, float] = {}
        self.recent_lines: Dict[str, deque] = defaultdict(lambda: deque(maxlen=20))
        self.last_hb_status_log = time.time()
        self.running = True
        self.venv = botcore.optional_env("VENV") or next(
            (cand for cand in (".venv", "myenv") if os.path.exists(os.path.join(ROOT_DIR, cand, "bin", "activate"))),
            "myenv",
        )
        if not botcore.is_env_defined("ORCHESTRATOR_VERBOSE_STDOUT"):
            raise KeyError("Missing required env key 'ORCHESTRATOR_VERBOSE_STDOUT' in config.env")
        self.verbose_stdout = botcore.bool_env("ORCHESTRATOR_VERBOSE_STDOUT", default=False)
        if not botcore.is_env_defined("ORCHESTRATOR_ZOMBIE_COOLDOWN_SEC"):
            raise KeyError("Missing required env key 'ORCHESTRATOR_ZOMBIE_COOLDOWN_SEC' in config.env")
        self.zombie_cooldown_sec = botcore.required_float_env("ORCHESTRATOR_ZOMBIE_COOLDOWN_SEC")
        if self.zombie_cooldown_sec < 0:
            raise ValueError(f"Invalid ORCHESTRATOR_ZOMBIE_COOLDOWN_SEC: {self.zombie_cooldown_sec!r}")
        self._shutting_down = False
        self._shutdown_task = None
        self._reloading = False

    def parse_procs_conf(self) -> List[Dict[str, Any]]:
        conf_path = os.path.join(ROOT_DIR, "procs.conf")
        if not os.path.exists(conf_path):
            logging.error(f"Manifest not found: {conf_path}")
            return []
        return parse_procs_manifest(
            ROOT_DIR,
            venv=self.venv,
            roles=("bot", "fleet"),
            include_stdout_with_heartbeat_file=False,
            require_cmd=True,
        )

    async def _read_stream(self, stream, bot_name: str, log_file):
        verbose_stdout = self.verbose_stdout
        last_flush = 0.0
        while True:
            line = await stream.readline()
            if not line:
                break
            decoded = line.decode("utf-8", errors="replace")
            clean_line = decoded.strip()
            if clean_line:
                self.recent_lines[bot_name].append(clean_line)

            # 1. Write to dedicated log file (flush immediately when buffer drains or every 0.25s during bursts)
            if log_file:
                try:
                    log_file.write(decoded)
                    now_mono = time.monotonic()
                    if not getattr(stream, "_buffer", None) or (now_mono - last_flush) >= 0.25:
                        log_file.flush()
                        last_flush = now_mono
                except OSError:
                    pass

            # 2. Analyze for notifications
            try:
                self.server.process_line(decoded, bot_name)
            except Exception as exc:
                logging.debug(f"Notification process_line error for {bot_name}: {exc}")

            # 3. Print to console / journalctl ONLY for warnings, errors, or if verbose
            if verbose_stdout or any(err in decoded.upper() for err in ("ERROR", "CRITICAL", "EXCEPTION", "TRACEBACK", "RECOVERY", "WARN")):
                try:
                    sys.stdout.write(f"[{bot_name}] {decoded}")
                    sys.stdout.flush()
                except OSError:
                    pass

    async def start_bot(self, bot: Dict[str, str]):
        if not self.running:
            return
        name = bot["name"]
        cmd = bot["cmd"]
        directory = bot["dir"]

        # Clean up legacy bash wrappers (nohup, redirects, backgrounding)
        cmd = cmd.replace("nohup ", "")
        cmd = _APPEND_REDIRECT_RE.sub("", cmd)
        cmd = cmd.replace("2>&1", "")
        cmd = cmd.removesuffix("&").strip()
        cmd = cmd.strip()

        logging.info(f"Starting {name} in {directory}: {cmd}")
        start_time = time.time()
        start_mono = time.monotonic()
        log_fh = None
        task = None
        try:
            fresh_env = botcore.clone_process_env()
            for env_fname in ("config.env", ".env"):
                env_path = os.path.join(ROOT_DIR, env_fname)
                if os.path.exists(env_path):
                    try:
                        fresh_env.update(botcore.parse_dotenv(env_path))
                    except Exception as env_err:
                        logging.warning(f"Could not parse fresh {env_fname} for {name}: {env_err}")
            venv_bin = os.path.join(ROOT_DIR, self.venv, "bin")
            bot_env = {
                **fresh_env,
                "MPTRADE_ORCHESTRATED": "1",
                "PYTHONUNBUFFERED": "1",
                "VIRTUAL_ENV": os.path.join(ROOT_DIR, self.venv),
                "PATH": f"{venv_bin}:{fresh_env.get('PATH', '')}",
            }
            process = await asyncio.create_subprocess_shell(
                cmd,
                executable='/bin/bash',
                cwd=directory,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                env=bot_env
            )
            self.processes[name] = process
            self.process_start_times[name] = start_time
            self.zombie_killing.discard(name)
        except Exception as e:
            logging.error(f"Failed to launch {name}: {e}")
            self.restart_backoff[name] = time.time() + 5
            return
        finally:
            self.starting.discard(name)

        log_path = bot.get("log_file")
        if log_path:
            abs_log_path = log_path if os.path.isabs(log_path) else os.path.join(directory, log_path)
            try:
                log_fh = open_append_text_file(abs_log_path)
                try:
                    os.utime(abs_log_path, None)
                except OSError:
                    pass
                self.log_files[name] = log_fh
            except Exception as e:
                logging.error(f"Failed to open log {abs_log_path} for {name}: {e}")

        # Refresh mtime on existing dedicated heartbeat files on launch so a newly
        # started process is not immediately blamed for a predecessor's stale file.
        for raw_hbf in _bot_hb_files(bot):
            hbf = str(resolve_cachedb_filepath(raw_hbf)) if raw_hbf else ""
            if hbf and os.path.exists(hbf):
                try:
                    os.utime(hbf, None)
                except OSError:
                    pass

        if process.stdout:
            task = asyncio.create_task(self._read_stream(process.stdout, name, log_fh))

        try:
            await process.wait()
        except asyncio.CancelledError:
            await self.stop_bot(name)
            raise
        finally:
            cleanup_guard_added = False
            if self.processes.get(name) is process and name not in self.starting:
                self.starting.add(name)
                cleanup_guard_added = True
            try:
                if task:
                    try:
                        await asyncio.wait_for(task, timeout=2.0)
                    except (asyncio.TimeoutError, TimeoutError):
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):
                            pass
                    except Exception:
                        pass

                duration = max(0.0, time.monotonic() - start_mono)
                logging.warning(f"Bot {name} exited with code {process.returncode} (ran for {duration:.1f}s)")

                if self.processes.get(name) is process:
                    self.process_start_times.pop(name, None)
                    self.zombie_killing.discard(name)
                    # Exponential backoff on rapid crash loop
                    if duration < 5:
                        prev_delay = self.restart_delays.get(name, 2.5)
                        new_delay = min(prev_delay * 2, 60.0)
                        self.restart_delays[name] = new_delay
                        self.restart_backoff[name] = time.time() + new_delay
                        logging.warning(f"Bot {name} rapid crash detected; backoff for {new_delay:.1f}s")
                    else:
                        self.restart_delays[name] = 5.0
                        self.restart_backoff[name] = 0
            finally:
                if log_fh:
                    try:
                        log_fh.close()
                    except Exception:
                        pass
                    if self.log_files.get(name) is log_fh:
                        self.log_files.pop(name, None)
                _close_process_transport(process)
                if cleanup_guard_added:
                    self.starting.discard(name)

    async def stop_bot(self, name: str, sig=signal.SIGTERM):
        if name in self.processes:
            proc = self.processes[name]
            if isinstance(proc, asyncio.subprocess.Process) and proc.returncode is None:
                logging.info(f"Stopping bot {name} (pid={proc.pid})...")
                try:
                    os.killpg(os.getpgid(proc.pid), sig)
                except ProcessLookupError:
                    pass
                except Exception as e:
                    logging.warning(f"Failed to signal process group for {name}: {e}")
                    try:
                        proc.send_signal(sig)
                    except Exception:
                        pass

                stop_timeout = 6.0 if name in ("cacheManager", "tradeall") else 4.0
                try:
                    await asyncio.wait_for(proc.wait(), timeout=stop_timeout)
                except (asyncio.TimeoutError, TimeoutError):
                    logging.warning(f"Bot {name} did not exit within {stop_timeout:g}s, sending SIGKILL...")
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except (ProcessLookupError, Exception):
                        pass
                    try:
                        proc.kill()
                    except (ProcessLookupError, Exception):
                        pass
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except (asyncio.TimeoutError, TimeoutError):
                        pass
            _close_process_transport(proc)

    async def _kill_zombie_bot(self, name: str) -> None:
        try:
            await self.stop_bot(name)
        finally:
            self.zombie_killing.discard(name)

    def _ordered_process_names_reversed(self) -> list[str]:
        manifest_names = [
            b["name"]
            for b in getattr(self, "bots", ())
            if isinstance(b, dict) and b.get("name") in self.processes
        ]
        seen = set(manifest_names)
        extra_names = [n for n in self.processes.keys() if n not in seen]
        ordered = list(reversed(manifest_names + extra_names))
        core_writers = [n for n in ("cacheManager",) if n in ordered]
        if core_writers:
            ordered = [n for n in ordered if n not in core_writers] + core_writers
        return ordered

    def _ordered_bots_for_start(self) -> list[Dict[str, Any]]:
        bots_list = list(getattr(self, "bots", ()) or ())
        priority = {"cacheManager": 0}
        return sorted(
            bots_list,
            key=lambda b: priority.get(b.get("name") if isinstance(b, dict) else "", 2),
        )

    async def shutdown(self):
        if getattr(self, "_shutting_down", False):
            task = getattr(self, "_shutdown_task", None)
            if task is not None and task is not asyncio.current_task() and not task.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            if not self.processes:
                return
        self._shutting_down = True
        self._shutdown_task = asyncio.current_task()
        logging.info("Shutting down all bots gracefully...")
        self.running = False
        try:
            for name in self._ordered_process_names_reversed():
                await self.stop_bot(name)
                self.processes.pop(name, None)
        finally:
            if getattr(self, "_shutdown_task", None) is asyncio.current_task():
                self._shutdown_task = None

    def _hash_file(self, filepath: str) -> str:
        data = read_bytes_file(filepath, default=None)
        return hashlib.md5(data).hexdigest() if data is not None else ""

    def _git_head_signature(self) -> str:
        git_dir = os.path.join(ROOT_DIR, ".git")
        head_bytes = read_bytes_file(os.path.join(git_dir, "HEAD"), default=None)
        if not head_bytes:
            return ""
        head_str = head_bytes.decode("utf-8", errors="replace").strip()
        if head_str.startswith("ref:"):
            ref_rel = head_str.split(":", 1)[1].strip()
            ref_bytes = read_bytes_file(os.path.join(git_dir, ref_rel), default=None)
            if ref_bytes:
                return ref_bytes.decode("utf-8", errors="replace").strip()
            packed_bytes = read_bytes_file(os.path.join(git_dir, "packed-refs"), default=None)
            if packed_bytes:
                return hashlib.md5(head_bytes + b"\n" + packed_bytes).hexdigest()
        return head_str

    async def _reload_runtime_modules_and_manifest(self) -> None:
        global evaluate_heartbeat_files_freshness, parse_procs_manifest, NtfyDispatcher, organize_cachedb_subdomains, resolve_cachedb_filepath, open_append_text_file, read_bytes_file
        try:
            importlib.reload(_cp)
            importlib.reload(_sio)
            importlib.reload(botcore)
            organize_cachedb_subdomains = _cp.organize_cachedb_subdomains
            resolve_cachedb_filepath = _cp.resolve_cachedb_filepath
            open_append_text_file = _sio.open_append_text_file
            read_bytes_file = _sio.read_bytes_file
            for env_fname in ("config.env", ".env"):
                env_path = os.path.join(ROOT_DIR, env_fname)
                if os.path.exists(env_path):
                    botcore.load_dotenv(env_path, override=True)
            evaluate_heartbeat_files_freshness = botcore.evaluate_heartbeat_files_freshness
            parse_procs_manifest = botcore.parse_procs_manifest
            if type(getattr(self, "server", None)).__name__ in ("NtfyDispatcher", "NotificationServer"):
                importlib.reload(_ng)
                importlib.reload(_na)
                importlib.reload(_mailer)
                importlib.reload(_nd)
                NtfyDispatcher = _nd.NtfyDispatcher
                self.server.__class__ = _nd.NtfyDispatcher
                self.server.ntfy_token = self.server._load_ntfy_token()
                self.server.rules = self.server._load_rules()
        except Exception as exc:
            logging.warning(f"Could not reload runtime heartbeat modules: {exc}")
        new_bots = self.parse_procs_conf()
        if new_bots:
            old_names = {b["name"] for b in self.bots}
            self.bots = new_bots
            new_names = {b["name"] for b in self.bots}
            # Cleanly terminate bots removed from manifest
            for removed in (old_names - new_names):
                logging.info(f"Bot {removed} was removed from manifest. Stopping...")
                await self.stop_bot(removed)
                self.processes.pop(removed, None)

    async def _hot_reload_loop(self):
        """Watches config files, core supervisor modules, and git HEAD for changes to trigger restarts."""
        config_path = os.path.join(ROOT_DIR, "config.env")
        procs_path = os.path.join(ROOT_DIR, "procs.conf")
        instruments_path = os.path.join(ROOT_DIR, "instruments.conf")
        adopted_path = adopted_instruments_path()
        order_guard_path = os.path.join(ROOT_DIR, "order_guard.conf")
        macro_conf_path = os.path.join(ROOT_DIR, "macro_intelligence.conf")
        self_path = os.path.abspath(__file__)
        botcore_path = os.path.join(ROOT_DIR, "botcore.py")
        trs_path = os.path.join(ROOT_DIR, "orchestratorOS", "lib", "technical_repair_ssot.py")
        hashes = {
            config_path: self._hash_file(config_path),
            procs_path: self._hash_file(procs_path),
            instruments_path: self._hash_file(instruments_path),
            adopted_path: self._hash_file(adopted_path),
            order_guard_path: self._hash_file(order_guard_path),
            macro_conf_path: self._hash_file(macro_conf_path),
            self_path: self._hash_file(self_path),
            botcore_path: self._hash_file(botcore_path),
            trs_path: self._hash_file(trs_path),
        }
        last_git_head = self._git_head_signature()

        while self.running:
            await asyncio.sleep(10)
            if not self.running or getattr(self, "_shutting_down", False):
                return
            changed_paths = []
            for path in list(hashes.keys()):
                curr = self._hash_file(path)
                if curr and curr != hashes[path]:
                    logging.warning(f"Config/module {path} changed! Applying reload...")
                    hashes[path] = curr
                    changed_paths.append(path)

            curr_git_head = self._git_head_signature()
            if curr_git_head and last_git_head and curr_git_head != last_git_head:
                logging.warning(f"Git HEAD changed ({last_git_head[:8]} -> {curr_git_head[:8]})! Applying reload...")
                last_git_head = curr_git_head
                changed_paths.append(".git/HEAD")
            elif curr_git_head and not last_git_head:
                last_git_head = curr_git_head

            if not changed_paths:
                continue

            if self_path in changed_paths and botcore.optional_env("INVOCATION_ID"):
                logging.warning("Orchestrator source changed under systemd; shutting down for clean service restart...")
                await self.shutdown()
                return

            await self._reload_runtime_modules_and_manifest()
            if not self.running or getattr(self, "_shutting_down", False):
                return

            self._reloading = True
            try:
                for name in self._ordered_process_names_reversed():
                    if not self.running or getattr(self, "_shutting_down", False):
                        return
                    await self.stop_bot(name)
                    self.restart_backoff[name] = 0
                if not self.running or getattr(self, "_shutting_down", False):
                    return
                # Start core cache writers immediately before releasing _reloading so
                # trading bots never wake up before account/price cache writers are live.
                for bot in self._ordered_bots_for_start():
                    bname = bot.get("name")
                    if bname == "cacheManager" and bname not in self.starting:
                        proc = self.processes.get(bname)
                        if proc is None or proc.returncode is not None:
                            self.starting.add(bname)
                            asyncio.create_task(self.start_bot(bot))
                await asyncio.sleep(0.5)
            finally:
                self._reloading = False

    async def _fee_maintenance_loop(self):
        """Periodically invoke idempotent venue fee & BNB reserve maintenance (4h gate in state)."""
        script_path = os.path.join(ROOT_DIR, "orchestratorOS", "admin", "maintain_venue_fees.py")
        log_dir = os.path.join(ROOT_DIR, "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "venue_fee_maintenance.log")
        await asyncio.sleep(45.0)
        while self.running and not getattr(self, "_shutting_down", False):
            if not getattr(self, "_reloading", False) and os.path.isfile(script_path):
                child_env = botcore.clone_process_env({"MPTRADE_ORCHESTRATED": None})
                proc = None
                try:
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable,
                        script_path,
                        cwd=ROOT_DIR,
                        env=child_env,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                    out_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=90.0)
                    if out_bytes:
                        decoded = out_bytes.decode("utf-8", errors="replace")
                        with open_append_text_file(log_path) as lf:
                            lf.write(decoded)
                    if proc.returncode not in (0, None):
                        logging.warning(f"maintain_venue_fees.py exited with code {proc.returncode}")
                except asyncio.TimeoutError:
                    logging.warning("maintain_venue_fees.py timed out after 90s; terminating child.")
                    if proc is not None and proc.returncode is None:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                        with contextlib.suppress(Exception):
                            await proc.wait()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logging.warning(f"Fee maintenance subprocess check failed: {exc}")
                finally:
                    if proc is not None:
                        _close_process_transport(proc)
            await asyncio.sleep(900.0)

    async def supervise(self):
        try:
            organize_cachedb_subdomains(os.path.join(ROOT_DIR, "cachedb"))
        except Exception as exc:
            logging.warning(f"Could not organize cachedb subdomains on startup: {exc}")
        self.bots = self.parse_procs_conf()
        if not self.bots:
            logging.error("No bots found to start.")
            return

        asyncio.create_task(self._hot_reload_loop())
        asyncio.create_task(self.server.flush_queue_loop())
        asyncio.create_task(self._fee_maintenance_loop())

        while self.running:
            now = time.time()
            last_hb_log = getattr(self, "last_hb_status_log", 0.0)
            if last_hb_log > now + 60.0 or (now - last_hb_log) >= 300.0:
                self.last_hb_status_log = now
                hb_statuses = []
                for b in self.bots:
                    hb_files = _bot_hb_files(b)
                    if b.get("hb_stale_s", 0) > 0 and hb_files:
                        for raw_hbf in hb_files:
                            hbf = resolve_cachedb_filepath(raw_hbf)
                            if os.path.exists(hbf):
                                try:
                                    hb_mtime = os.path.getmtime(hbf)
                                    if hb_mtime <= 0.0 or hb_mtime > now + 60.0:
                                        hb_statuses.append(f"{b['name']} ({os.path.basename(hbf)}: invalid_ts)")
                                    else:
                                        age = max(0.0, now - hb_mtime)
                                        hb_statuses.append(f"{b['name']} ({os.path.basename(hbf)}: {age:.1f}s/{b['hb_stale_s']:.0f}s)")
                                except OSError:
                                    hb_statuses.append(f"{b['name']} ({os.path.basename(hbf)}: missing)")
                            else:
                                hb_statuses.append(f"{b['name']} ({os.path.basename(hbf)}: missing)")
                if hb_statuses:
                    logging.info(f"Heartbeat healthcheck status: {', '.join(hb_statuses)}")

            for bot in self._ordered_bots_for_start():
                if getattr(self, "_reloading", False):
                    continue
                name = bot["name"]
                if name in self.starting:
                    continue
                proc = self.processes.get(name)
                if proc is None or proc.returncode is not None:
                    next_allowed = self.restart_backoff.get(name, 0)
                    if next_allowed > now + 65.0:
                        next_allowed = now
                        self.restart_backoff[name] = now
                    if now >= next_allowed:
                        self.starting.add(name)
                        asyncio.create_task(self.start_bot(bot))
                elif name not in self.zombie_killing:
                    # Zombie / Hang detection: check if process is alive but heartbeat is stale
                    hb_files = _bot_hb_files(bot)
                    hb_stale_s = bot.get("hb_stale_s", 0.0)
                    if hb_stale_s > 0 and hb_files:
                        proc_start = self.process_start_times.get(name, now)
                        if proc_start > now:
                            proc_start = now
                            self.process_start_times[name] = now
                        if (now - proc_start) > hb_stale_s:
                            hb_fresh, _, max_stale_duration, stale_file = evaluate_heartbeat_files_freshness(
                                hb_files,
                                hb_stale_s * 1.0,
                                now,
                                fallback_start_ts=proc_start,
                            )
                            is_hung = not hb_fresh

                            if is_hung:
                                recent_logs = list(self.recent_lines.get(name, []))[-5:]
                                last_activity = "\n".join(f"  > {l}" for l in recent_logs) if recent_logs else "  (no recent logs)"
                                logging.critical(
                                    f"Bot {name} (PID {proc.pid}) is HUNG / ZOMBIE! "
                                    f"Heartbeat {stale_file} stale by {max_stale_duration:.1f}s (> {hb_stale_s:.0f}s threshold).\n"
                                    f"Recent bot activity:\n{last_activity}\n"
                                    f"Terminating zombie process..."
                                )
                                self.zombie_killing.add(name)
                                zombie_cd = self.zombie_cooldown_sec
                                cd_until = self.zombie_alert_cooldowns.get(name, 0.0)
                                if cd_until > now + zombie_cd + 5.0:
                                    cd_until = 0.0
                                if now >= cd_until:
                                    self.zombie_alert_cooldowns[name] = now + zombie_cd
                                    alert_body = (
                                        f"Process {name} (PID {proc.pid}) hung: heartbeat {os.path.basename(stale_file)} "
                                        f"stale by {math.trunc(max_stale_duration)}s > {math.trunc(hb_stale_s)}s.\n"
                                        f"Last logs:\n{last_activity}"
                                    )
                                    zombie_title = f"Zombie Bot Terminated: {name}"
                                    self.server._send_ntfy(
                                        zombie_title,
                                        alert_body,
                                        "high",
                                        self.server._resolve_topic("SERVER")
                                    )
                                asyncio.create_task(self._kill_zombie_bot(name))
            await asyncio.sleep(2)


async def main():
    server = NtfyDispatcher()
    manager = BotManager(server)

    # Register OS signals for graceful shutdown
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(manager.shutdown()))
        except NotImplementedError:
            pass

    logging.info("Starting Orchestrator...")
    try:
        await manager.supervise()
    except asyncio.CancelledError:
        pass
    finally:
        await manager.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
