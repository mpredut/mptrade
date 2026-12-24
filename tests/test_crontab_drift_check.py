"""Tests for the crontab drift alert and the supervisor cycle audit."""
from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from offline.research.supervisor_cycle_audit import format_report, parse_cycles

REPO = Path(__file__).resolve().parents[1]
USER = getpass.getuser()


@pytest.fixture()
def drift_repo(tmp_path):
    """Return a helper around a throwaway repo whose crontabs match the rendered templates."""
    repo, fake_bin, installed, state = (tmp_path / name for name in ("repo", "bin", "installed", "state"))
    for folder in (repo / ".git", repo / "logs", fake_bin, installed, state):
        folder.mkdir(parents=True)
    shutil.copytree(REPO / "systemd", repo / "systemd")
    shutil.copytree(REPO / "orchestratorOS" / "lib", repo / "orchestratorOS" / "lib")
    (repo / "orchestratorOS" / "livecheck").mkdir()
    script = repo / "orchestratorOS" / "livecheck" / "crontab_drift_check.sh"
    shutil.copy2(REPO / "orchestratorOS" / "livecheck" / "crontab_drift_check.sh", script)
    (repo / "procs.conf").write_text("", encoding="utf-8")
    (repo / "config.env").write_text("NTFY_TOPIC_ERROR=drift-test\n", encoding="utf-8")
    pushes = tmp_path / "pushes.log"
    for name, body in (
        ("crontab", f'[ "$1" = -u ] && [ "$3" = -l ] || exit 9\ncat "{installed}/$2"\n'),
        ("curl", f'printf "%s\\n" "$*" >> "{pushes}"\nexit "${{FAKE_CURL_RC:-0}}"\n'),
    ):
        (fake_bin / name).write_text("#!/bin/bash\n" + body, encoding="utf-8")
        (fake_bin / name).chmod(0o755)
    env = {
        **os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "TRADING_PYTHON": sys.executable,
        "ROOT": str(repo), "TRADING_ROOT": str(repo), "OS_NOTIFY_DEDUP_SECONDS": "0",
    }
    subprocess.run(
        ["bash", str(repo / "systemd" / "install_prod.sh"), "--render-only"],
        env={**env, "TRADING_USER": USER, "TRADING_RENDER_DIR": str(tmp_path / "render")}, check=True,
        capture_output=True,
    )
    shutil.copy(tmp_path / "render" / "crontab.prod.txt", installed / USER)
    shutil.copy(tmp_path / "render" / "crontab.root.prod.txt", installed / "root")

    class Helper:
        seen = state / "crontab_drift_seen"

        @staticmethod
        def run(**extra_env):
            return subprocess.run(
                ["bash", str(script), str(state)], env={**env, **extra_env}, capture_output=True, text=True, timeout=60,
            )

        @staticmethod
        def edit(user, old, new):
            text = (installed / user).read_text(encoding="utf-8")
            assert old in text
            (installed / user).write_text(text.replace(old, new), encoding="utf-8")

        @staticmethod
        def push_lines():
            return pushes.read_text(encoding="utf-8").splitlines() if pushes.exists() else []

    Helper.repo = repo
    return Helper


def test_matching_crontabs_stay_silent_even_when_comments_differ(drift_repo):
    drift_repo.edit(USER, "# Production crontab template", "# Another comment")
    result = drift_repo.run()
    assert (result.returncode, result.stdout, drift_repo.push_lines()) == (0, "", [])


def test_changed_timeout_alerts_once_without_leaking_the_line(drift_repo):
    drift_repo.edit(USER, "timeout 3660 ", "timeout 1500 ")
    first = drift_repo.run()
    assert "timeout 1500" in first.stdout and "timeout 3660" in first.stdout
    (push,) = drift_repo.push_lines()
    assert f"{USER}: 1 installed line(s) not in the template, 1 template line(s) not installed" in push
    assert "timeout" not in push and "root:" not in push
    assert drift_repo.run().stdout == "" and len(drift_repo.push_lines()) == 1


def test_root_crontab_drift_alerts(drift_repo):
    drift_repo.edit("root", "*/5 * * * *", "*/7 * * * *")
    drift_repo.run()
    (push,) = drift_repo.push_lines()
    assert "root: 1 installed line(s)" in push


def test_drift_repeats_daily_and_when_it_changes_and_clears(drift_repo):
    drift_repo.edit(USER, "timeout 3660 ", "timeout 1500 ")
    drift_repo.run()
    two_days_ago = drift_repo.seen.stat().st_mtime - 2 * 86400
    os.utime(drift_repo.seen, (two_days_ago, two_days_ago))
    drift_repo.run()
    assert len(drift_repo.push_lines()) == 2
    drift_repo.edit(USER, "timeout 1500 ", "timeout 1400 ")
    drift_repo.run()
    assert len(drift_repo.push_lines()) == 3
    drift_repo.edit(USER, "timeout 1400 ", "timeout 3660 ")
    drift_repo.run()
    assert len(drift_repo.push_lines()) == 3 and not drift_repo.seen.exists()


def test_failed_push_is_retried_on_the_next_run(drift_repo):
    drift_repo.edit(USER, "timeout 3660 ", "timeout 1500 ")
    drift_repo.run(FAKE_CURL_RC="1")
    assert not drift_repo.seen.exists()
    drift_repo.run()
    assert drift_repo.seen.exists()


def test_unrenderable_templates_alert_instead_of_passing(drift_repo):
    with (drift_repo.repo / "systemd" / "crontab.prod.txt").open("a", encoding="utf-8") as handle:
        handle.write("0 0 * * * @TRADING_UNKNOWN@\n")
    drift_repo.run()
    (push,) = drift_repo.push_lines()
    assert "Cannot render the crontab templates" in push


def test_autodeploy_runs_the_check_as_root_before_it_fetches():
    text = (REPO / "orchestratorOS" / "admin" / "manage_gitautodeploy.sh").read_text(encoding="utf-8")
    call = '[ "$(id -u)" -eq 0 ] && bash "$ROOT/orchestratorOS/livecheck/crontab_drift_check.sh" "$STATE_DIR"'
    assert text.index('mkdir -p "$STATE_DIR"') < text.index(call) < text.index("g fetch --quiet")


def test_cycle_audit_reports_only_the_cycle_without_an_end():
    start = "Starting Autonomous AI Supervisor cycle (mode=enforce, topic=t)..."
    cycles = parse_cycles([
        f"2026-12-03 03:35:04,000 [INFO] {start}",
        "2026-12-03 03:47:15,000 [WARNING] trying fallback",
        "a line without a timestamp",
        f"2026-12-04 03:35:00,000 [INFO] {start}",
        "2026-12-04 03:51:43,000 [INFO] Autonomous AI Supervisor cycle complete: ok",
        "2026-12-04 03:51:44,000 [INFO] late line",
        f"2026-12-05 03:35:00,000 [INFO] {start}",
        "2026-12-05 03:35:01,500 [INFO] closed; cycle skipped.",
    ])
    assert [(cycle.end is None, cycle.duration_sec) for cycle in cycles] == [(True, 731.0), (False, 1003.0), (False, 1.5)]
    report = format_report(cycles)
    assert "3 started, 2 ended, 1 without an end" in report
    assert report.count("NO END") == 1 and "last line +731s" in report and "trying fallback" in report
    assert format_report([]) == "no supervisor cycles found"
