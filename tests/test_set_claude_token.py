"""The yearly command that stores a Claude token: a real terminal, a stand-in for the claude CLI, a temporary .env."""
from __future__ import annotations

from datetime import date, timedelta
import os
import stat
import termios
import threading
import time

import pytest

from orchestratorOS.admin import set_claude_token as cmd

_CLI = """#!/bin/sh
if [ "$1" = setup-token ]; then echo created; exit 0; fi
if [ "$CLAUDE_CODE_OAUTH_TOKEN" = sk-ant-oat01-GOOD-half ]; then echo '{"type": "result", "result": "OK"}'; exit 0; fi
echo '{"type": "result", "is_error": true, "result": "401 OAuth access token is invalid."}'; exit 1
"""
_ENV = "# secrets\nPIA_USER=p1\nCLAUDE_CODE_TOKEN=old\nCLAUDE_CODE_TOKEN_EXPIRES=2026-01-01\nSMTP_PASSWORD=a#b=c\n"


@pytest.fixture
def run_command(tmp_path, monkeypatch):
    cli, env_file = tmp_path / "claude", tmp_path / ".env"
    cli.write_text(_CLI, encoding="utf-8")
    cli.chmod(0o755)
    env_file.write_text(_ENV, encoding="utf-8")
    env_file.chmod(0o640)
    monkeypatch.setattr(cmd, "_ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(cmd, "load_root_config", lambda: None)
    for key, value in {"BIN": str(cli), "MODELS": "opus", "TOKEN_LIFETIME_DAYS": "365"}.items():
        monkeypatch.setenv(f"CLAUDE_CODE_{key}", value)

    def run(paste: str) -> tuple[int, str]:
        master, slave = os.openpty()

        def type_once_hidden():
            while termios.tcgetattr(slave)[3] & termios.ECHO:
                time.sleep(0.01)
            os.write(master, paste.encode())

        with os.fdopen(slave, "r", encoding="utf-8", closefd=True) as terminal:
            monkeypatch.setattr(cmd.sys, "stdin", terminal)
            writer = threading.Thread(target=type_once_hidden, daemon=True)
            writer.start()
            code = cmd.main()
            writer.join(5)
            assert termios.tcgetattr(slave)[3] & termios.ECHO
        os.close(master)
        return code, env_file.read_text(encoding="utf-8")

    run.env_file = env_file
    return run


def test_a_working_token_replaces_the_old_one_and_nothing_else(run_command, capfd):
    code, env_text = run_command("Your token:\n\nsk-ant-oat01-GOOD\n  -half\n\nStore it safely\n")
    ends = (date.today() + timedelta(days=365)).isoformat()
    assert code == 0
    assert env_text == (
        "# secrets\nPIA_USER=p1\nSMTP_PASSWORD=a#b=c\n"
        f"CLAUDE_CODE_TOKEN=sk-ant-oat01-GOOD-half\nCLAUDE_CODE_TOKEN_EXPIRES={ends}\n"
    )
    assert stat.S_IMODE(run_command.env_file.stat().st_mode) == 0o640
    out = "".join(capfd.readouterr())
    assert ends in out and "sk-ant-oat01" not in out


@pytest.mark.parametrize("paste, said", [("sk-ant-oat01-BAD\n\n", "401 OAuth access token is invalid"), ("\x04", "No token was pasted")])
def test_a_refused_or_missing_token_changes_nothing(run_command, capfd, paste, said):
    assert run_command(paste) == (1, _ENV)
    assert said in "".join(capfd.readouterr())
