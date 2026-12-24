#!/usr/bin/env bash
# env_common.sh -- single source of truth for shell execution environment.
# Resolves repository root, virtual environment, and Python interpreter.

# Resolve REPO_ROOT
if [ -z "${REPO_ROOT:-}" ]; then
  _DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [ -f "$_DIR/procs.conf" ]; then
    REPO_ROOT="$_DIR"
  elif [ -f "$_DIR/../../procs.conf" ]; then
    REPO_ROOT="$(cd "$_DIR/../.." && pwd)"
  elif [ -f "$_DIR/../procs.conf" ]; then
    REPO_ROOT="$(cd "$_DIR/.." && pwd)"
  else
    REPO_ROOT="$_DIR"
  fi
fi
export ROOT="${ROOT:-$REPO_ROOT}"

# Auto-activate versioned git hooks (.githooks) across all clones (WSL, DEV, PROD)
if [ -d "$ROOT/.git" ] && [ -d "$ROOT/.githooks" ] && ! grep -q "hooksPath = .githooks" "$ROOT/.git/config" 2>/dev/null; then
  git -C "$ROOT" config core.hooksPath .githooks 2>/dev/null || true
fi

# Resolve virtual environment folder (.venv or myenv)
if [ -z "${VENV:-}" ]; then
  for _candidate in .venv myenv; do
    if [ -f "$ROOT/$_candidate/bin/activate" ]; then
      VENV="$_candidate"
      break
    fi
  done
fi
export VENV

# Resolve Python binary
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -n "${TRADING_PYTHON:-}" ] && [ -x "$TRADING_PYTHON" ]; then
    PYTHON_BIN="$TRADING_PYTHON"
  elif [ -n "${VENV:-}" ] && [ -x "$ROOT/$VENV/bin/python" ]; then
    PYTHON_BIN="$ROOT/$VENV/bin/python"
  elif [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
  elif [ -x "$ROOT/myenv/bin/python" ]; then
    PYTHON_BIN="$ROOT/myenv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi
export PYTHON_BIN
export TRADING_PYTHON="${TRADING_PYTHON:-$PYTHON_BIN}"

# SSOT helper: safely read variable from .env (secrets) or config.env (versioned)
env_get() {  # $1=KEY [$2=DEFAULT]
  local key="$1" default="${2:-}"
  local val home_dir
  val=$(grep -Ehs -m1 "^[[:space:]]*(export[[:space:]]+)?${key}[[:space:]]*=" "$ROOT/.env" "$ROOT/config.env" 2>/dev/null | head -1 | cut -d= -f2- | sed -E 's/[[:space:]]+#.*$//; s/^[[:space:]"'"'"']+|[[:space:]"'"'"']+$//g')
  home_dir="${HOME:-}"
  if [ -z "$home_dir" ]; then
    home_dir="$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6 || true)"
  fi
  if [ -n "$home_dir" ]; then
    val="${val/#\~/$home_dir}"
    val="${val//\$\{HOME\}/$home_dir}"
    val="${val//\$HOME/$home_dir}"
  fi
  echo "${val:-$default}"
}

# SSOT helper: resolve the isolated HOME of the automated agy-bot CLI store
resolve_agy_bot_home() {
    local raw
    raw="${AGY_BOT_HOME:-$(env_get AGY_BOT_HOME "$HOME/agy_bot_home")}"
    raw="${raw//\$HOME/$HOME}"
    raw="${raw/#\~/$HOME}"
    echo "${raw:-$HOME/agy_bot_home}"
}

# SSOT helper: safely export root config.env (and optionally .env when --with-secrets is passed)
load_root_env_sh() {
  local with_secrets=0
  [ "${1:-}" = "--with-secrets" ] && with_secrets=1
  set -a
  # shellcheck disable=SC1091
  [ -r "$ROOT/config.env" ] && . "$ROOT/config.env"
  if [ "$with_secrets" -eq 1 ] && [ -r "$ROOT/.env" ]; then
    # shellcheck disable=SC1091
    . "$ROOT/.env"
  fi
  set +a
}

