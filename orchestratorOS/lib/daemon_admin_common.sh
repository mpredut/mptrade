#!/usr/bin/env bash
# daemon_admin_common.sh -- shared scaffolding for CLI/daemon lifecycle managers
# (manage_agy.sh, manage_cli_updates.sh): user-session environment, flock wrapper,
# tagged logging + ntfy alerts, and cgroup-safe systemd unit restarts.
#
# Caller contract (variables read at call time, set before first use):
#   ADMIN_LOG_TAG          log line tag, e.g. "manage_agy"
#   ADMIN_ALERT_TITLE      ntfy title prefix, e.g. "AGY Manager"
#   ADMIN_SUPPRESS_ALERTS  "1" silences send_alert (map from the per-script env var)
#   LOCK_FILE              lock path for acquire_lock (fd 200)
#   SELF_CGROUP_FILE       optional override of /proc/self/cgroup (tests)

_DAEMON_ADMIN_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=os_notify.sh
source "$_DAEMON_ADMIN_COMMON_DIR/os_notify.sh"
mkdir -p "$ROOT/logs"

export PATH="$HOME/.local/bin:$PATH"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [ -S "${XDG_RUNTIME_DIR}/bus" ]; then
    export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"
fi

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${ADMIN_LOG_TAG}] $*"; }
send_alert() {
    [ "${ADMIN_SUPPRESS_ALERTS:-0}" = "1" ] && return 0
    send_os_ntfy "$ADMIN_ALERT_TITLE ($(hostname))" "$1" "${2:-default}" "${3:-$(ntfy_server_topic)}" || true
}

_DAEMON_ADMIN_LOCKED=0
acquire_lock() {  # $1=wait seconds (0 = non-blocking); locks the caller's LOCK_FILE
    local wait_s="${1:-20}"
    [ "$_DAEMON_ADMIN_LOCKED" = "1" ] && return 0
    exec 200>"$LOCK_FILE"
    if [ "$wait_s" -le 0 ]; then
        flock -n 200 || return 1
    else
        flock -w "$wait_s" 200 || return 1
    fi
    _DAEMON_ADMIN_LOCKED=1
}

inside_unit_cgroup() {  # $1=unit name; true if we run inside it and can delegate a restart
    local self_cg="${SELF_CGROUP_FILE:-/proc/self/cgroup}"
    [ -r "$self_cg" ] && grep -q "$1" "$self_cg" 2>/dev/null && command -v systemd-run >/dev/null 2>&1
}

restart_unit_safe() {  # $1=unit; never restart the unit we ourselves run inside; delegate if so
    local unit="$1"
    if inside_unit_cgroup "$unit"; then
        local job_unit="daemon-restart-$(date +%s)-$$"
        log "Inside $unit cgroup; delegating restart to transient unit $job_unit."
        systemd-run --user --unit="$job_unit" bash -c "sleep 3; systemctl --user restart '$unit'" >/dev/null 2>&1 || {
            log "ERROR: failed to queue transient restart for $unit" >&2
            return 1
        }
        return 0
    fi
    systemctl --user restart "$unit"
}

restart_when_idle() {  # $1=unit $2=pending file $3=busy predicate; the file stays until a restart succeeds
    systemctl --user is-active --quiet "$1" 2>/dev/null || { rm -f "$2"; return 0; }
    touch "$2"
    if "$3"; then
        log "$1 restart still deferred: conversations are active ($2)."
    elif restart_unit_safe "$1"; then
        rm -f "$2"
        log "$1 restarted on the updated CLI."
    else
        log "ERROR: $1 restart failed; the next retry-pending tries again ($2)." >&2
        send_alert "FAILED: $1 restart after a CLI update; it still runs the old version." "high" "$(ntfy_error_topic)"
    fi
}
