#!/usr/bin/env bash
# manage_cli_updates.sh - Weekly auto-update for Qwen Code & Claude Code CLIs (agy pattern).
# Commands: cron-update | retry-pending | status
#
# Safety gates (trading LLM transports use these CLIs):
#   qwen   - JS chunks load from disk, so the directory swap must happen only when no
#            non-daemon qwen process is running AND (if qwen-serve daemon exists) session
#            files have been quiet for CLI_UPDATE_IDLE_MIN minutes. Daemon restart is
#            deferred while conversations are active (pending file + hourly retry).
#   claude - native single binary, atomic symlink flip: safe to update while running.
#            claude-rc daemon restart is deferred while conversation/runner processes run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=../lib/os_notify.sh
source "$SCRIPT_DIR/../lib/os_notify.sh"
mkdir -p "$ROOT/logs"

export PATH="$HOME/.local/bin:$PATH"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [ -S "${XDG_RUNTIME_DIR}/bus" ]; then
    export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"
fi

LOCK_FILE="${XDG_RUNTIME_DIR}/manage_cli_updates.lock"
PENDING_UPDATE_QWEN="${XDG_RUNTIME_DIR}/cli_update_pending_qwen_update"
PENDING_RESTART_QWEN="${XDG_RUNTIME_DIR}/cli_update_pending_qwen_restart"
PENDING_RESTART_CLAUDE="${XDG_RUNTIME_DIR}/cli_update_pending_claude_restart"

QWEN_BIN="${QWEN_BIN:-$(command -v qwen || echo "$HOME/.local/bin/qwen")}"
CLAUDE_BIN="${CLAUDE_BIN:-$(command -v claude || echo "$HOME/.local/bin/claude")}"
QWEN_SERVE_UNIT="${QWEN_SERVE_UNIT:-qwen-serve.service}"
CLAUDE_RC_UNIT="${CLAUDE_RC_UNIT:-claude-rc.service}"
WAIT_SEC="${CLI_UPDATE_WAIT_SEC:-1800}"
POLL_SEC="${CLI_UPDATE_POLL_SEC:-60}"
IDLE_MIN="${CLI_UPDATE_IDLE_MIN:-10}"
UPDATE_TIMEOUT="${CLI_UPDATE_TIMEOUT_SEC:-900}"
PROC_ROOT="${CLI_UPDATE_PROC_ROOT:-/proc}"
CGROUP_ROOT="${CLI_UPDATE_CGROUP_ROOT:-/sys/fs/cgroup}"
SELF_CGROUP_FILE="${CLI_UPDATE_SELF_CGROUP_FILE:-/proc/self/cgroup}"
SESSIONS_DIR="${QWEN_SESSIONS_DIR:-$HOME/.qwen/sessions}"
PROJECTS_DIR="${QWEN_PROJECTS_DIR:-$HOME/.qwen/projects}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [manage_cli_updates] $*"; }
send_alert() { [ "${CLI_UPDATE_SUPPRESS_ALERTS:-0}" = "1" ] && return 0; send_os_ntfy "CLI update ($(hostname))" "$1" "${2:-default}" "${3:-$(ntfy_server_topic)}" || true; }

unit_active() { systemctl --user is-active --quiet "$1" 2>/dev/null; }

unit_pids() {  # PIDs in a user unit's cgroup (daemon tree), empty if unknown
    local cg
    cg="$(systemctl --user show -p ControlGroup --value "$1" 2>/dev/null || true)"
    [ -n "$cg" ] && [ -r "$CGROUP_ROOT$cg/cgroup.procs" ] && cat "$CGROUP_ROOT$cg/cgroup.procs" 2>/dev/null || true
}

proc_field() {  # $1=pid $2=field-index-after-comm (1=state, 2=ppid)
    local stat_line
    stat_line="$(cat "$PROC_ROOT/$1/stat" 2>/dev/null || true)"
    [ -n "$stat_line" ] || return 0
    printf '%s' "${stat_line#*) }" | awk -v i="$2" '{print $i}'
}

is_self_descendant() {  # walk ppid chain up to this script's PID
    local pid="$1" depth=0 ppid
    while [ "$pid" != "1" ] && [ "$depth" -lt 64 ]; do
        [ "$pid" = "$$" ] && return 0
        ppid="$(proc_field "$pid" 2)"
        [ -n "$ppid" ] || return 1
        pid="$ppid"
        depth=$((depth + 1))
    done
    return 1
}

filter_busy() {  # stdin: candidate PIDs; drops zombies, self-descendants, daemon-tree PIDs
    local daemon_pids=" $1 " pid state
    while read -r pid; do
        [ -n "$pid" ] || continue
        [[ "$pid" =~ ^[0-9]+$ ]] || continue
        state="$(proc_field "$pid" 1)"
        [ "$state" = "Z" ] && continue
        case "$daemon_pids" in *" $pid "*) continue ;; esac
        is_self_descendant "$pid" && continue
        echo "$pid"
    done
}

qwen_busy_pids() {
    local serve_pids=""
    unit_active "$QWEN_SERVE_UNIT" && serve_pids="$(unit_pids "$QWEN_SERVE_UNIT" | tr '\n' ' ')"
    pgrep -f 'qwen-code/' 2>/dev/null | filter_busy "$serve_pids" || true
}

claude_busy_pids() {  # active conversations/runner calls; rc daemon+tmux loop are persistent
    local pid cmd
    while read -r pid; do
        [ -n "$pid" ] || continue
        [[ "$pid" =~ ^[0-9]+$ ]] || continue
        cmd="$(tr '\0' ' ' < "$PROC_ROOT/$pid/cmdline" 2>/dev/null || true)"
        case "$cmd" in *remote-control*) continue ;; esac
        echo "$pid"
    done < <(pgrep -f 'claude/versions/|bin/claude' 2>/dev/null || true) | filter_busy ""
}

sessions_active() {  # recent writes = live turn in the serve daemon
    [ -n "$(find "$SESSIONS_DIR" -name '*.json' -mmin "-$IDLE_MIN" 2>/dev/null | head -1)" ] && return 0
    [ -n "$(find "$PROJECTS_DIR" -maxdepth 2 -name 'meta.json' -mmin "-$IDLE_MIN" 2>/dev/null | head -1)" ] && return 0
    return 1
}

qwen_quiet() {
    [ -z "$(qwen_busy_pids)" ] || return 1
    if unit_active "$QWEN_SERVE_UNIT"; then
        sessions_active && return 1
    fi
    return 0
}

wait_qwen_quiet() {  # $1=wait budget seconds (0 = single check)
    local deadline=$(( $(date +%s) + ${1:-0} ))
    while :; do
        qwen_quiet && return 0
        [ "$(date +%s)" -ge "$deadline" ] && return 1
        sleep "$POLL_SEC"
    done
}

restart_unit_safe() {  # never restart the unit we ourselves run inside; delegate if so
    local unit="$1"
    if [ -r "$SELF_CGROUP_FILE" ] && grep -q "$unit" "$SELF_CGROUP_FILE" 2>/dev/null && command -v systemd-run >/dev/null 2>&1; then
        local job_unit="cli-update-restart-$(date +%s)-$$"
        log "Inside $unit cgroup; delegating restart to transient unit $job_unit."
        systemd-run --user --unit="$job_unit" bash -c "sleep 3; systemctl --user restart '$unit'" >/dev/null 2>&1 || {
            log "ERROR: failed to queue transient restart for $unit" >&2
            return 1
        }
        return 0
    fi
    systemctl --user restart "$unit"
}

maybe_restart_serve() {  # after a successful qwen update on a serve-daemon host
    unit_active "$QWEN_SERVE_UNIT" || return 0
    if sessions_active; then
        touch "$PENDING_RESTART_QWEN"
        log "qwen updated but conversations are active; deferred $QWEN_SERVE_UNIT restart ($PENDING_RESTART_QWEN)."
    else
        log "qwen updated and sessions idle; restarting $QWEN_SERVE_UNIT."
        restart_unit_safe "$QWEN_SERVE_UNIT"
        rm -f "$PENDING_RESTART_QWEN" 2>/dev/null || true
    fi
}

update_qwen() {  # $1=wait budget seconds
    [ -x "$QWEN_BIN" ] || { log "qwen binary not found ($QWEN_BIN); skipping."; return 0; }
    local before after out rc=0
    before="$("$QWEN_BIN" --version 2>/dev/null || echo unknown)"
    if ! wait_qwen_quiet "${1:-0}"; then
        touch "$PENDING_UPDATE_QWEN"
        log "qwen busy (active CLI processes or live sessions); update deferred ($PENDING_UPDATE_QWEN)."
        return 0
    fi
    log "Updating qwen (current: $before)..."
    out="$(timeout "$UPDATE_TIMEOUT" "$QWEN_BIN" update 2>&1)" || rc=$?
    echo "$out"
    after="$("$QWEN_BIN" --version 2>/dev/null || echo unknown)"
    rm -f "$PENDING_UPDATE_QWEN" 2>/dev/null || true
    if [ "$rc" -ne 0 ]; then
        log "ERROR: qwen update failed (rc=$rc)." >&2
        send_alert "FAILED: qwen update rc=$rc (version $before). Output: $(printf '%s' "$out" | tr '\n' ' ' | cut -c1-200)" "high" "$(ntfy_error_topic)"
        return 0
    fi
    if [ "$after" != "$before" ]; then
        log "qwen updated: $before -> $after."
        send_alert "qwen updated: $before -> $after."
        maybe_restart_serve
    else
        log "qwen already up to date ($after)."
    fi
}

maybe_restart_claude_rc() {
    unit_active "$CLAUDE_RC_UNIT" || return 0
    if [ -n "$(claude_busy_pids)" ]; then
        touch "$PENDING_RESTART_CLAUDE"
        log "claude updated but conversations/runner calls are active; deferred $CLAUDE_RC_UNIT restart ($PENDING_RESTART_CLAUDE)."
    else
        log "claude updated and idle; restarting $CLAUDE_RC_UNIT."
        restart_unit_safe "$CLAUDE_RC_UNIT"
        rm -f "$PENDING_RESTART_CLAUDE" 2>/dev/null || true
    fi
}

update_claude() {
    [ -x "$CLAUDE_BIN" ] || { log "claude binary not found ($CLAUDE_BIN); skipping."; return 0; }
    local before after out rc=0
    before="$("$CLAUDE_BIN" --version 2>/dev/null || echo unknown)"
    log "Updating claude (current: $before)..."
    out="$(timeout "$UPDATE_TIMEOUT" "$CLAUDE_BIN" update 2>&1)" || rc=$?
    echo "$out"
    after="$("$CLAUDE_BIN" --version 2>/dev/null || echo unknown)"
    if [ "$rc" -ne 0 ]; then
        log "ERROR: claude update failed (rc=$rc)." >&2
        send_alert "FAILED: claude update rc=$rc (version $before). Output: $(printf '%s' "$out" | tr '\n' ' ' | cut -c1-200)" "high" "$(ntfy_error_topic)"
        return 0
    fi
    if [ "$after" != "$before" ]; then
        log "claude updated: $before -> $after."
        send_alert "claude updated: $before -> $after."
        maybe_restart_claude_rc
    else
        log "claude already up to date ($after)."
    fi
}

do_cron_update() {
    acquire_lock 20 || { log "Another run holds the lock; skipping."; exit 0; }
    log "=== CLI update check (qwen + claude) ==="
    update_qwen "$WAIT_SEC"
    update_claude
    log "=== CLI update check finished ==="
}

do_retry_pending() {
    acquire_lock 0 || exit 0
    local did=0
    if [ -f "$PENDING_UPDATE_QWEN" ]; then
        did=1
        log "retry-pending: deferred qwen update found; re-checking quiet window."
        update_qwen 0
    fi
    if [ -f "$PENDING_RESTART_QWEN" ]; then
        did=1
        if unit_active "$QWEN_SERVE_UNIT" && ! sessions_active; then
            log "retry-pending: sessions idle; restarting $QWEN_SERVE_UNIT."
            restart_unit_safe "$QWEN_SERVE_UNIT"
            rm -f "$PENDING_RESTART_QWEN" 2>/dev/null || true
        else
            log "retry-pending: $QWEN_SERVE_UNIT restart still deferred (sessions active)."
        fi
    fi
    if [ -f "$PENDING_RESTART_CLAUDE" ]; then
        did=1
        if unit_active "$CLAUDE_RC_UNIT" && [ -z "$(claude_busy_pids)" ]; then
            log "retry-pending: claude idle; restarting $CLAUDE_RC_UNIT."
            restart_unit_safe "$CLAUDE_RC_UNIT"
            rm -f "$PENDING_RESTART_CLAUDE" 2>/dev/null || true
        else
            log "retry-pending: $CLAUDE_RC_UNIT restart still deferred (conversations active)."
        fi
    fi
    [ "$did" = "1" ] || log "retry-pending: nothing pending."
}

do_status() {
    log "qwen:   $QWEN_BIN ($("$QWEN_BIN" --version 2>/dev/null || echo unknown))"
    log "claude: $CLAUDE_BIN ($("$CLAUDE_BIN" --version 2>/dev/null || echo unknown))"
    log "$QWEN_SERVE_UNIT: $(unit_active "$QWEN_SERVE_UNIT" && echo active || echo inactive)"
    log "$CLAUDE_RC_UNIT: $(unit_active "$CLAUDE_RC_UNIT" && echo active || echo inactive)"
    log "qwen busy PIDs: $(qwen_busy_pids | tr '\n' ' ')(end)"
    log "claude busy PIDs: $(claude_busy_pids | tr '\n' ' ')(end)"
    local f
    for f in "$PENDING_UPDATE_QWEN" "$PENDING_RESTART_QWEN" "$PENDING_RESTART_CLAUDE"; do
        [ -f "$f" ] && log "PENDING: $f" || true
    done
}

_MANAGE_CLI_LOCKED=0
acquire_lock() {
    local wait_s="${1:-20}"
    [ "$_MANAGE_CLI_LOCKED" = "1" ] && return 0
    exec 200>"$LOCK_FILE"
    if [ "$wait_s" -le 0 ]; then
        flock -n 200 || return 1
    else
        flock -w "$wait_s" 200 || return 1
    fi
    _MANAGE_CLI_LOCKED=1
}

CMD="${1:-cron-update}"
case "$CMD" in
    cron-update|--cron-update)  do_cron_update ;;
    retry-pending|--retry)      do_retry_pending ;;
    status|--status)            do_status ;;
    -h|--help|help)             echo "Usage: $0 [cron-update|retry-pending|status]" ;;
    *)                          echo "Unknown command: $CMD. Run '$0 --help' for usage." >&2; exit 1 ;;
esac
