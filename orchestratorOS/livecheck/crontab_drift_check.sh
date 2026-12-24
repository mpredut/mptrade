#!/bin/bash
# crontab_drift_check.sh -- alert when an installed PROD crontab differs from its systemd/ template.
# Auto-deploy pulls the templates, but only systemd/install_prod.sh installs them, so a merged cron
# change stays inactive until somebody installs it. manage_gitautodeploy.sh calls this as root, the
# only user that can read both crontabs. Read-only: it never changes a crontab.
# Usage: crontab_drift_check.sh <state_dir>
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/os_notify.sh
source "$HERE/../lib/os_notify.sh"

SEEN="${1:?usage: crontab_drift_check.sh <state_dir>}/crontab_drift_seen"
REMIND_AFTER_MIN=$((24 * 60))
OWNER="$(stat -c %U "$ROOT")"
RENDER_DIR="$(mktemp -d)"
trap 'rm -rf "$RENDER_DIR"' EXIT

active_lines() { grep -vE '^[[:space:]]*(#|$)' | sort; }

details=""; summary=""
if TRADING_USER="$OWNER" TRADING_RENDER_DIR="$RENDER_DIR" bash "$ROOT/systemd/install_prod.sh" --render-only >/dev/null; then
    for spec in "$OWNER:crontab.prod.txt" "root:crontab.root.prod.txt"; do
        user="${spec%%:*}"; template="${spec#*:}"
        changes="$(diff <(crontab -u "$user" -l 2>/dev/null | active_lines) <(active_lines < "$RENDER_DIR/$template") | grep '^[<>]')"
        [ -n "$changes" ] || continue
        details+="[$user] installed (<) vs systemd/$template (>)"$'\n'"$changes"$'\n'
        summary+="$user: $(grep -c '^<' <<< "$changes") installed line(s) not in the template, $(grep -c '^>' <<< "$changes") template line(s) not installed. "
    done
else
    summary="Cannot render the crontab templates with systemd/install_prod.sh --render-only. "
    details="$summary"$'\n'
fi

[ -n "$details" ] || { rm -f "$SEEN"; exit 0; }

# One alert per distinct drift, repeated daily while it lasts.
fingerprint="$(sha256sum <<< "$details" | cut -d' ' -f1)"
[ "$(cat "$SEEN" 2>/dev/null)" = "$fingerprint" ] && [ -z "$(find "$SEEN" -mmin "+$REMIND_AFTER_MIN")" ] && exit 0

printf '%s crontab drift:\n%s' "$(date '+%F %T')" "$details"
# Cron lines can carry secrets, so the push holds only counts; the lines stay in the local log.
send_os_ntfy "crontab DRIFT ($(hostname))" \
    "${summary}Lines: logs/autodeploy.log. Nothing was changed; systemd/install_prod.sh installs the templates but also restarts the VPN and the fleet." \
    "high" "$(ntfy_error_topic)" && printf '%s\n' "$fingerprint" > "$SEEN"
