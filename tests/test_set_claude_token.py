"""The yearly command that stores a Claude token, run against a stand-in for the claude CLI and a temporary .env."""
from __future__ import annotations

from datetime import date, timedelta
import io
import stat

import pytest

from orchestratorOS.admin import set_claude_token as cmd

_CLI = """#!/bin/sh
if [ "$1" = setup-token ]; then echo created; exit 0; fi
if [ "$CLAUDE_CODE_OAUTH_TOKEN" = sk-ant-oat01-GOOD-half ]; then echo '{"type": "result", "result": "OK"}'; exit 0; fi
echo '{"type": "result", "is_error": true, "result": "401 OAuth access token is invalid."}'; exit 1
"""
_ENV = "# secrets\nPIA_USER=p1\nCLAUDE_CODE_TOKEN=old\nCLAUDE_CODE_TOKEN_EXPIRES=2026-01-01\nSMTP_PASSWORD=a#b=c\n"


@pytest.fixture
def run_command(tmp_path, monkeypatch, capfd):
    cli, env_file = tmp_path / "claude", tmp_path / ".env"
    cli.write_text(_CLI, encoding="utf-8")
    cli.chmod(0o755)
    env_file.write_text(_ENV, encoding="utf-8")
    env_file.chmod(0o640)
    monkeypatch.setattr(cmd, "_ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(cmd, "load_root_config", lambda: None)
    for key, value in {"BIN": str(cli), "MODELS": "opus", "TOKEN_LIFETIME_DAYS": "365"}.items():
        monkeypatch.setenv(f"CLAUDE_CODE_{key}", value)

    def run(typed: str) -> tuple[int, str, str]:
        monkeypatch.setattr(cmd.sys, "stdin", io.StringIO(typed))
        code = cmd.main()
        assert stat.S_IMODE(env_file.stat().st_mode) == 0o640
        return code, env_file.read_text(encoding="utf-8"), "".join(capfd.readouterr())

    return run


def test_asks_until_a_token_works_then_replaces_only_the_old_one(run_command):
    code, env_text, out = run_command(
        "a code from the browser\n\nsk-ant-oat01-BAD\n\nYour token:\nsk-ant-oat01-GOOD\n  -half\n\nStore it safely\n")
    ends = (date.today() + timedelta(days=365)).isoformat()
    assert code == 0
    assert env_text == (
        "# secrets\nPIA_USER=p1\nSMTP_PASSWORD=a#b=c\n"
        f"CLAUDE_CODE_TOKEN=sk-ant-oat01-GOOD-half\nCLAUDE_CODE_TOKEN_EXPIRES={ends}\n"
    )
    assert out.index("NOT DONE YET") < out.index("no token in that text") < out.index("401 OAuth") < out.index("DONE: the")
    assert ends in out and "sk-ant-oat01" not in out


@pytest.mark.parametrize("typed", ["", "sk-ant-oat01-BAD\n\n"])
def test_giving_up_changes_nothing_and_says_so(run_command, typed):
    code, env_text, out = run_command(typed)
    assert (code, env_text) == (1, _ENV)
    assert "NOT STORED: nothing was changed." in out
