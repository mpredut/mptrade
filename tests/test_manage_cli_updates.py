"""Safety-gate tests for orchestratorOS/admin/manage_cli_updates.sh (agy harness pattern).

Covers: qwen busy-deferral + hourly retry, serve-daemon cgroup exclusion, session-idle
gating of update/restart, claude atomic update while busy + deferred claude-rc restart,
and the up-to-date no-op path.
"""

import os
import stat
import subprocess
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT_DIR, "orchestratorOS", "admin", "manage_cli_updates.sh")


def _stub(fake_bin, name, body):
    p = fake_bin / name
    p.write_text("#!/usr/bin/env bash\n" + body + "\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _proc(proc_root, pid, cmd, state="S", ppid=1):
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    rest = ["0"] * 25
    rest[0] = state
    rest[1] = str(ppid)
    (pdir / "stat").write_text(f"{pid} (proc name) {' '.join(rest)}\n", encoding="utf-8")
    (pdir / "cmdline").write_bytes(cmd.encode().replace(b" ", b"\x00") + b"\x00")


def _harness(tmp_path, qwen_bump=None, claude_bump=None):
    fake_home = tmp_path / "home"
    (fake_home / ".qwen" / "sessions").mkdir(parents=True)
    (fake_home / ".qwen" / "projects").mkdir(parents=True)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    units_dir = tmp_path / "units"
    units_dir.mkdir()
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    cg_root = tmp_path / "cg"
    cg_root.mkdir()
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    calls_log = tmp_path / "calls.log"
    qwen_ver = tmp_path / "qwen_version"
    qwen_ver.write_text("0.30.6", encoding="utf-8")
    claude_ver = tmp_path / "claude_version"
    claude_ver.write_text("2.1.191 (Claude Code)", encoding="utf-8")
    qwen_pids = tmp_path / "qwen_pids"
    claude_pids = tmp_path / "claude_pids"
    qwen_pids.write_text("", encoding="utf-8")
    claude_pids.write_text("", encoding="utf-8")

    for name, ver_file, bump in (("qwen", qwen_ver, qwen_bump), ("claude", claude_ver, claude_bump)):
        bump_cmd = f'printf "%s" "{bump}" > "{ver_file}"' if bump else "true"
        _stub(fake_bin, name, (
            f'echo "{name} $*" >> "{calls_log}"\n'
            f'case "${{1:-}}" in\n'
            f'  --version) cat "{ver_file}" ;;\n'
            f'  update) {bump_cmd}; echo "Update successful" ;;\n'
            f'esac\nexit 0'
        ))

    _stub(fake_bin, "systemctl", (
        'cmd=""; unit=""\n'
        'for a in "$@"; do case "$a" in is-active|show|restart) cmd="$a" ;; *.service) unit="$a" ;; esac; done\n'
        'case "$cmd" in\n'
        f'  is-active) [ -f "{units_dir}/$unit.active" ]; exit $? ;;\n'
        f'  show) [ -f "{units_dir}/$unit.cg" ] && {{ cat "{units_dir}/$unit.cg"; exit 0; }}; exit 1 ;;\n'
        f'  restart) echo "restart $unit" >> "{calls_log}"; exit 0 ;;\n'
        'esac\nexit 1'
    ))
    _stub(fake_bin, "pgrep", (
        'pattern="${*: -1}"\n'
        'case "$pattern" in\n'
        f'  *qwen-code*) f="{qwen_pids}" ;;\n'
        f'  *claude*) f="{claude_pids}" ;;\n'
        '  *) exit 1 ;;\n'
        'esac\n'
        '[ -s "$f" ] && { cat "$f"; exit 0; }\nexit 1'
    ))
    _stub(fake_bin, "curl", "exit 0")
    _stub(fake_bin, "systemd-run", "exit 1")

    self_cg = tmp_path / "self.cgroup"
    self_cg.write_text("0::/user.slice/cron.service\n", encoding="utf-8")

    env = dict(os.environ)
    env.update({
        "HOME": str(fake_home),
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "XDG_RUNTIME_DIR": str(xdg),
        "QWEN_BIN": str(fake_bin / "qwen"),
        "CLAUDE_BIN": str(fake_bin / "claude"),
        "CLI_UPDATE_SUPPRESS_ALERTS": "1",
        "CLI_UPDATE_WAIT_SEC": "0",
        "CLI_UPDATE_POLL_SEC": "1",
        "CLI_UPDATE_IDLE_MIN": "10",
        "CLI_UPDATE_PROC_ROOT": str(proc_root),
        "CLI_UPDATE_CGROUP_ROOT": str(cg_root),
        "CLI_UPDATE_SELF_CGROUP_FILE": str(self_cg),
    })
    return {
        "env": env, "calls": calls_log, "units": units_dir, "proc": proc_root,
        "cg": cg_root, "xdg": xdg, "qwen_pids": qwen_pids, "claude_pids": claude_pids,
        "sessions": fake_home / ".qwen" / "sessions", "qwen_ver": qwen_ver,
    }


def _run(h, cmd):
    return subprocess.run(["/bin/bash", SCRIPT, cmd], cwd=ROOT_DIR, env=h["env"],
                          capture_output=True, text=True, timeout=30)


def _calls(h):
    return h["calls"].read_text(encoding="utf-8") if h["calls"].exists() else ""


def _activate_serve(h, daemon_pid=999900):
    (h["units"] / "qwen-serve.service.active").write_text("", encoding="utf-8")
    (h["units"] / "qwen-serve.service.cg").write_text("/user.slice/qwen-serve.service", encoding="utf-8")
    cg_dir = h["cg"] / "user.slice" / "qwen-serve.service"
    cg_dir.mkdir(parents=True, exist_ok=True)
    (cg_dir / "cgroup.procs").write_text(f"{daemon_pid}\n", encoding="utf-8")
    _proc(h["proc"], daemon_pid, "/home/predut/.local/lib/qwen-code/node/bin/node /home/predut/.local/lib/qwen-code/lib/cli-entry.js serve")


def test_qwen_defers_when_busy_then_retry_updates_when_quiet(tmp_path):
    h = _harness(tmp_path, qwen_bump="0.30.7")
    h["qwen_pids"].write_text("999901\n", encoding="utf-8")
    _proc(h["proc"], 999901, "/home/predut/.local/lib/qwen-code/node/bin/node /home/predut/.local/lib/qwen-code/lib/cli-entry.js")

    r1 = _run(h, "cron-update")
    assert r1.returncode == 0, r1.stderr
    assert "update deferred" in r1.stdout
    assert (h["xdg"] / "cli_update_pending_qwen_update").exists()
    assert "qwen update" not in _calls(h)

    h["qwen_pids"].write_text("", encoding="utf-8")
    r2 = _run(h, "retry-pending")
    assert r2.returncode == 0, r2.stderr
    assert "qwen updated: 0.30.6 -> 0.30.7" in r2.stdout
    assert "qwen update" in _calls(h)
    assert not (h["xdg"] / "cli_update_pending_qwen_update").exists()
    assert "restart" not in _calls(h)  # no serve daemon on this host


def test_qwen_serve_daemon_excluded_sessions_gate_update_and_restart(tmp_path):
    h = _harness(tmp_path, qwen_bump="0.30.7")
    _activate_serve(h)
    h["qwen_pids"].write_text("999900\n", encoding="utf-8")  # only the daemon -> excluded
    fresh = h["sessions"] / "1535944.json"
    fresh.write_text("live-turn", encoding="utf-8")

    # Live session -> update itself deferred even though only the daemon runs
    r1 = _run(h, "cron-update")
    assert r1.returncode == 0, r1.stderr
    assert "update deferred" in r1.stdout
    assert "qwen update" not in _calls(h)

    # Sessions aged past idle window -> retry updates AND restarts the serve unit
    old = time.time() - 1500
    os.utime(fresh, (old, old))
    r2 = _run(h, "retry-pending")
    assert r2.returncode == 0, r2.stderr
    assert "qwen updated: 0.30.6 -> 0.30.7" in r2.stdout
    assert "restart qwen-serve.service" in _calls(h)
    assert not (h["xdg"] / "cli_update_pending_qwen_restart").exists()

    # A pending restart with fresh sessions must stay deferred
    (h["xdg"] / "cli_update_pending_qwen_restart").write_text("", encoding="utf-8")
    fresh.write_text("live-turn-again", encoding="utf-8")
    r3 = _run(h, "retry-pending")
    assert r3.returncode == 0, r3.stderr
    assert "still deferred" in r3.stdout
    assert (h["xdg"] / "cli_update_pending_qwen_restart").exists()
    assert _calls(h).count("restart qwen-serve.service") == 1


def test_claude_updates_while_busy_and_defers_rc_restart(tmp_path):
    h = _harness(tmp_path, claude_bump="2.1.334 (Claude Code)")
    (h["units"] / "claude-rc.service.active").write_text("", encoding="utf-8")
    # 999902 = active SDK conversation child; 999903 = persistent rc daemon (excluded)
    h["claude_pids"].write_text("999902\n999903\n", encoding="utf-8")
    _proc(h["proc"], 999902, "/home/predut/.local/share/claude/versions/2.1.332 --print --sdk-url https://api.anthropic.com/x")
    _proc(h["proc"], 999903, "/home/predut/.local/bin/claude remote-control --name prod-vm")

    r1 = _run(h, "cron-update")
    assert r1.returncode == 0, r1.stderr
    # claude native binary flips atomically: update proceeds despite active conversation
    assert "claude updated: 2.1.191 (Claude Code) -> 2.1.334 (Claude Code)" in r1.stdout
    assert "claude update" in _calls(h)
    assert (h["xdg"] / "cli_update_pending_claude_restart").exists()
    assert "restart claude-rc.service" not in _calls(h)

    # Conversation ends; only the rc daemon remains -> retry restarts it
    h["claude_pids"].write_text("999903\n", encoding="utf-8")
    r2 = _run(h, "retry-pending")
    assert r2.returncode == 0, r2.stderr
    assert "restart claude-rc.service" in _calls(h)
    assert not (h["xdg"] / "cli_update_pending_claude_restart").exists()


def test_noop_when_up_to_date(tmp_path):
    h = _harness(tmp_path)  # no version bumps
    r = _run(h, "cron-update")
    assert r.returncode == 0, r.stderr
    assert "qwen already up to date (0.30.6)" in r.stdout
    assert "claude already up to date (2.1.191 (Claude Code))" in r.stdout
    assert "restart" not in _calls(h)
    assert not any(h["xdg"].glob("cli_update_pending_*"))


def test_failed_restart_keeps_the_retry_and_the_rest_of_the_run(tmp_path):
    """Before: under ``set -e`` a failed restart ended the run: claude unchecked, no pending file, no alert."""
    h = _harness(tmp_path, qwen_bump="0.30.7", claude_bump="2.1.334 (Claude Code)")
    _activate_serve(h)
    fake = tmp_path / "bin" / "systemctl"
    fake.write_text(fake.read_text(encoding="utf-8").replace("exit 0 ;;\n  esac", "exit 0 ;;\n  esac").replace(
        f'restart $unit" >> "{h["calls"]}"; exit 0', f'restart $unit" >> "{h["calls"]}"; exit 1'), encoding="utf-8")
    r = _run(h, "cron-update")
    assert r.returncode == 0, r.stderr
    assert "claude updated" in r.stdout
    assert "restart failed" in r.stderr
    assert (h["xdg"] / "cli_update_pending_qwen_restart").exists()
