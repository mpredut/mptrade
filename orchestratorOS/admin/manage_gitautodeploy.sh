#!/bin/bash
# manage_gitautodeploy.sh -- optional auto-deploy, part of disaster recovery.
# Runs from the ROOT crontab (systemd/crontab.root.prod.txt); executes git as the repo owner via runuser.
# Modes (in autodeploy.local.conf):
#   off    -- do nothing
#   shadow -- (DEFAULT) detect a moved origin, log what it would do; apply NOTHING
#   on     -- pull the fast-forward and `systemctl restart python_orchestrator.service`
#             (no restart when the pull changes only docs/, tests/, offline/ or Markdown files)
set -u
export PATH="/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=../lib/os_notify.sh
source "$ROOT/orchestratorOS/lib/os_notify.sh"

OWNER="$(stat -c %U "$ROOT")"
STATE_DIR="/var/lib/git_autodeploy"
[ "$(id -u)" -ne 0 ] && [ ! -w "$STATE_DIR" ] && STATE_DIR="$ROOT/logs/.git_autodeploy"
LAST_MARK="$STATE_DIR/last_deploy"
SHADOW_MARK="$STATE_DIR/shadow_seen"
last_sha=""; last_ts=0
[ -f "$LAST_MARK" ] && { read -r last_sha last_ts < "$LAST_MARK" 2>/dev/null || true; }

AUTODEPLOY_MODE=shadow
AUTODEPLOY_BRANCH=main
AUTODEPLOY_COOLDOWN=900
AUTODEPLOY_RESTART_ON_LOCAL=false
LOCAL_CONF="$ROOT/autodeploy.local.conf"
[ -r "$LOCAL_CONF" ] && . "$LOCAL_CONF"
case "${AUTODEPLOY_MODE:-shadow}" in
    off) exit 0 ;;
    shadow|on) ;;
    *) AUTODEPLOY_MODE=shadow ;;
esac
BRANCH="${AUTODEPLOY_BRANCH:-main}"
COOLDOWN="${AUTODEPLOY_COOLDOWN:-900}"
RESTART_ON_LOCAL="${AUTODEPLOY_RESTART_ON_LOCAL:-false}"
mkdir -p "$STATE_DIR" 2>/dev/null

log() { echo "$(date '+%F %T') $*"; }
g() {
    if [ "$(id -u)" -eq 0 ]; then
        runuser -u "$OWNER" -- git -C "$ROOT" "$@"
    else
        git -C "$ROOT" "$@"
    fi
}
alert() { send_os_ntfy "$1" "$2" "${3:-high}" "${4:-$(ntfy_error_topic)}" || true; }

shadow_report_and_exit() {  # $1=action_desc
    log "SHADOW: origin/$BRANCH=$remote_sha (HEAD=$local_sha) -- WOULD $1. Not applied."
    local seen=""; [ -f "$SHADOW_MARK" ] && seen="$(cat "$SHADOW_MARK" 2>/dev/null)"
    if [ "$seen" != "$remote_sha" ]; then
        echo "$remote_sha" > "$SHADOW_MARK"
    fi
    exit 0
}

fetched=0
for _i in 1 2 3; do g fetch --quiet origin "$BRANCH" 2>/dev/null && { fetched=1; break; }; sleep 5; done
[ "$fetched" = 1 ] || { log "fetch of origin/$BRANCH failed after retries; retrying next run"; exit 0; }

local_sha="$(g rev-parse HEAD 2>/dev/null)"
remote_sha="$(g rev-parse "origin/$BRANCH" 2>/dev/null)"
[ -n "$local_sha" ] && [ -n "$remote_sha" ] || { log "cannot resolve SHAs; skipping"; exit 0; }

if [ -n "$(g status --porcelain -uno 2>/dev/null)" ]; then
    log "REFUSED: tracked working tree is dirty"
    if [ "$local_sha" != "$remote_sha" ] && [ "$AUTODEPLOY_MODE" = on ]; then
        alert "autodeploy FAILED ($(hostname))" \
            "Tracked working tree is dirty; cannot deploy origin/$BRANCH -> ${remote_sha:0:9}." \
            "high" "$(ntfy_error_topic)"
    fi
    exit 0
fi

if [ "$local_sha" = "$remote_sha" ]; then
    case "${RESTART_ON_LOCAL:-false}" in
        1|[tT][rR][uU][eE]|[yY][eE][sS]|[oO][nN])
            [ -n "$last_sha" ] && [ "$last_sha" = "$local_sha" ] && exit 0 ;;
        *) exit 0 ;;
    esac
fi

if [ "$local_sha" != "$remote_sha" ]; then
    if [ "$(g merge-base HEAD "origin/$BRANCH" 2>/dev/null)" != "$local_sha" ]; then
        log "REFUSED: origin/$BRANCH is not a fast-forward of HEAD (diverged)"
        if [ "$AUTODEPLOY_MODE" = on ]; then
            alert "autodeploy FAILED ($(hostname))" \
                "HEAD (${local_sha:0:9}) diverged from origin/$BRANCH (${remote_sha:0:9}); cannot fast-forward deploy." \
                "high" "$(ntfy_error_topic)"
        fi
        exit 0
    fi
    [ "$AUTODEPLOY_MODE" = shadow ] && shadow_report_and_exit "pull + restart python_orchestrator.service"
    pull_err="$(g pull --ff-only --quiet origin "$BRANCH" 2>&1)"
    pull_rc=$?
    if [ "$pull_rc" -ne 0 ]; then
        pull_reason="$(printf '%s' "$pull_err" | tr '\r\n' ' ' | sed -E 's/[[:space:]]+/ /g; s/^ //; s/ $//' | cut -c1-300)"
        [ -n "$pull_reason" ] || pull_reason="exit code $pull_rc"
        log "git pull --ff-only failed: $pull_reason"
        alert "autodeploy FAILED ($(hostname))" "git pull --ff-only origin/$BRANCH failed ($pull_reason); fleet NOT restarted." "high" "$(ntfy_error_topic)"
        exit 0
    fi
    g ls-files --stage 2>/dev/null | awk '$1 == "100755" {print $4}' | while IFS= read -r _f; do
        [ -f "$ROOT/$_f" ] && [ ! -x "$ROOT/$_f" ] && chmod +x "$ROOT/$_f" 2>/dev/null || true
    done
    # No fleet process loads docs, tests, offline research or Markdown: a pull that changes nothing else
    # is deployed without a restart. Any other path, or a diff that cannot be read, restarts as before.
    # The diff starts at the last deployed commit, not at HEAD, so a runtime change that reached the tree
    # by a manual pull (no restart) is still loaded by the next deploy.
    changed="$(g diff --name-only --no-renames "${last_sha:-$local_sha}" "$remote_sha" 2>/dev/null)"
    if [ -n "$changed" ] && ! printf '%s\n' "$changed" | grep -qvE '^(docs|tests|offline)/|\.md$'; then
        printf '%s %s\n' "$remote_sha" "$(date +%s)" > "$LAST_MARK"
        log "OK deployed $BRANCH -> ${remote_sha:0:9} without a restart (docs, tests, offline or Markdown only)"
        exit 0
    fi
fi

[ "$AUTODEPLOY_MODE" = shadow ] && shadow_report_and_exit "restart python_orchestrator.service"

[[ "${last_ts:-}" =~ ^[0-9]+$ ]] || last_ts=0
deploy_age=$(( $(date +%s) - last_ts ))
if [ -n "$last_sha" ] && [ "$last_sha" = "$remote_sha" ] && [ "$deploy_age" -ge -60 ] && [ "$deploy_age" -lt "$COOLDOWN" ]; then
    log "already deployed $remote_sha within the ${COOLDOWN}s cooldown; skipping"
    exit 0
fi

log "deployed $remote_sha; restarting python_orchestrator.service (role=fleet reloads; role=bot reload on next supervise)"
if systemctl restart python_orchestrator.service >/dev/null 2>&1; then
    printf '%s %s\n' "$remote_sha" "$(date +%s)" > "$LAST_MARK"
    log "OK deployed $BRANCH -> ${remote_sha:0:9} and restarted python_orchestrator.service"
else
    log "ERROR: systemctl restart python_orchestrator.service failed after pulling $remote_sha"
    alert "autodeploy FAILED ($(hostname))" \
        "Pulled $BRANCH -> ${remote_sha:0:9} but systemctl restart python_orchestrator.service failed; check systemd status." \
        "high" "$(ntfy_error_topic)"
    exit 1
fi
