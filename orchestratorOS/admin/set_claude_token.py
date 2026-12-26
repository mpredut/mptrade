#!/usr/bin/env python3
"""Store a one-year Claude token for the AI executors, which use it once the monthly Claude sign-in has ended.

Run it over SSH on PROD: ``./orchestratorOS/run_python.sh orchestratorOS/admin/set_claude_token.py``

``claude setup-token`` shows a link to approve in a browser signed in to the account whose subscription the executors
use, then prints the token and stores it nowhere. The token is pasted back here, tried with one call through the
executors' own runner, and only once it works written to the root ``.env`` with the day it ends. Remote Control does not
accept such a token.
"""
from __future__ import annotations

from datetime import date, timedelta
import os
import re
import subprocess
import sys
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


def ask_for_working_token(config: ClaudeCodeConfig) -> str:
    """Ask until Claude answers with the pasted token. An empty line ends a paste: a terminal may break it over lines."""
    while True:
        print("Copy the token (it starts with sk-ant-), paste it here, then press Enter twice:", flush=True)
        found = re.search(r"sk-ant-[\w-]+", "".join(line.strip() for line in iter(input, "")))
        if found:
            print("Trying it with one call...", flush=True)
        refusal = token_refusal(found.group(), config) if found else "there is no token in that text"
        if refusal is None:
            return found.group()
        print(f"\nNOT STORED YET: {refusal}", flush=True)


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
    print("Step 1 of 2: open the link below and approve. Step 2 of 2: paste the token you get back here.", flush=True)
    subprocess.run([config.bin_path, "setup-token"], check=False)
    print("\nNOT DONE YET: the token is not stored on this server.", flush=True)
    try:
        token = ask_for_working_token(config)
    except (EOFError, KeyboardInterrupt):
        print("\nNOT STORED: nothing was changed.")
        return 1
    ends = date.today() + timedelta(days=required_int_env("CLAUDE_CODE_TOKEN_LIFETIME_DAYS"))
    store_token(os.path.realpath(os.path.join(_ROOT_DIR, ".env")), token, ends)
    print(f"\nDONE: the token works and is stored. It ends on {ends.isoformat()}; an alert comes before that day.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
