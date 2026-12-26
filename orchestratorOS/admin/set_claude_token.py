#!/usr/bin/env python3
"""Store a one-year Claude token for the AI executors, which use it once the monthly Claude sign-in has ended.

Run it over SSH on PROD: ``./orchestratorOS/run_python.sh orchestratorOS/admin/set_claude_token.py``

``claude setup-token`` shows a link to approve in a browser signed in to the account whose subscription the executors
use, then prints the token. The token is pasted hidden, tried with one call through the executors' own runner, and only
then written to the root ``.env`` with the day it ends. Remote Control does not accept such a token.
"""
from __future__ import annotations

from datetime import date, timedelta
import os
import re
import subprocess
import sys
import termios
from typing import Any, Callable, Optional

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from botcore import load_root_config, required_int_env  # noqa: E402
from intelligence.sentiment.claude_code_runner import (  # noqa: E402
    ClaudeCodeConfig,
    query_claude_code_chat,
    resolve_claude_code_config,
)
from state_io import atomic_write_text, read_text_file  # noqa: E402


def read_hidden_token() -> str:
    """Read a pasted token without echo, up to the empty line after it: a terminal may break it over several lines."""
    fd = sys.stdin.fileno()
    shown = termios.tcgetattr(fd)
    hidden = [*shown[:3], shown[3] & ~termios.ECHO, *shown[4:]]
    termios.tcsetattr(fd, termios.TCSAFLUSH, hidden)
    try:
        print("Paste the token (sk-ant-...; it stays hidden), then press Enter twice: ", end="", flush=True)
        text = ""
        while (line := sys.stdin.readline()) and (line.strip() or "sk-ant-" not in text):
            text += line.strip()
        found = re.search(r"sk-ant-[\w-]+", text)
        return found.group() if found else ""
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, shown)   # drops the rest of a longer paste, or the shell would run it
        print()


def token_refusal(token: str, config: ClaudeCodeConfig, run_fn: Callable[..., Any] = subprocess.run) -> Optional[str]:
    """Return why Claude does not answer with this token, or None when it does."""
    reasons: list[str] = []
    answer, _model = query_claude_code_chat(
        "Reply with the single word OK.",
        config,
        run_fn=lambda cmd, **kw: run_fn(cmd, **{**kw, "env": {**kw["env"], "CLAUDE_CODE_OAUTH_TOKEN": token}}),
        failure_sink=lambda _model_slug, detail: reasons.append(detail),
    )
    return None if answer else "; ".join(reasons) or "no answer"


def store_token(env_path: str, token: str, ends: date) -> None:
    """Replace the two token lines of ``env_path`` and leave every other line as it is."""
    kept = [
        line for line in read_text_file(env_path).splitlines()
        if not line.startswith(("CLAUDE_CODE_TOKEN=", "CLAUDE_CODE_TOKEN_EXPIRES="))
    ]
    lines = [*kept, f"CLAUDE_CODE_TOKEN={token}", f"CLAUDE_CODE_TOKEN_EXPIRES={ends.isoformat()}"]
    atomic_write_text(env_path, "\n".join(lines) + "\n", preserve_mode=True)


def main() -> int:
    load_root_config()
    config = resolve_claude_code_config()
    if config is None:
        print("Claude Code is not set up on this host (CLAUDE_CODE_BIN).")
        return 1
    subprocess.run([config.bin_path, "setup-token"], check=False)
    token = read_hidden_token()
    if not token:
        print("No token was pasted; nothing was changed.")
        return 1
    print("Trying the token with one call...", flush=True)
    if (refusal := token_refusal(token, config)) is not None:
        print(f"Claude did not accept the token, so nothing was changed: {refusal}")
        return 1
    ends = date.today() + timedelta(days=required_int_env("CLAUDE_CODE_TOKEN_LIFETIME_DAYS"))
    store_token(os.path.realpath(os.path.join(_ROOT_DIR, ".env")), token, ends)
    print(f"Stored. The token works and ends on {ends.isoformat()}; an alert comes before that day.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
