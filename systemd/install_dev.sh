#!/bin/bash
# DEV user-session units only (no sudo, no fleet/VPN/crontab changes). Templates render from
# this checkout, but WorkingDirectory targets the stable DEV checkout so a worktree never leaks in.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${TRADING_ROOT:-$HOME/mptrade}"
test -d "$ROOT" || { echo "Trading root missing: $ROOT"; exit 1; }
TRADING_HOME="$(getent passwd "$(id -un)" | cut -d: -f6)"
CLAUDE_RC_NAME="${CLAUDE_RC_NAME:-dev-vm}"

escape_replacement() { printf '%s' "$1" | sed 's/[&|\\]/\\&/g'; }
ROOT_SED="$(escape_replacement "$ROOT")"
HOME_SED="$(escape_replacement "$TRADING_HOME")"
NAME_SED="$(escape_replacement "$CLAUDE_RC_NAME")"

UNIT_DIR="$TRADING_HOME/.config/systemd/user"
mkdir -p "$UNIT_DIR"
sed -e "s|@TRADING_ROOT@|$ROOT_SED|g" \
    -e "s|@TRADING_HOME@|$HOME_SED|g" \
    -e "s|@CLAUDE_RC_NAME@|$NAME_SED|g" \
    "$SCRIPT_DIR/claude-rc.service" > "$UNIT_DIR/claude-rc.service"
! grep -qE '@(TRADING_|CLAUDE_RC_)' "$UNIT_DIR/claude-rc.service" || { echo "Unresolved deployment placeholder in claude-rc.service" >&2; exit 1; }

systemctl --user daemon-reload
if [ -x "$TRADING_HOME/.local/bin/claude" ]; then
  systemctl --user enable --now claude-rc.service
else
  echo "claude CLI missing: unit installed but not started" >&2
fi
systemctl --user --no-pager --full status claude-rc.service || true
