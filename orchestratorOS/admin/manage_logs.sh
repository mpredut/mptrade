#!/usr/bin/env bash
# manage_logs.sh -- combined log rotation, logger/ retention, and daily (04:00) agy-bot thread pruning.
# Runs hourly on PROD and DEV; a path that a host does not have is skipped.
# 1. logrotate: caps the size of continuous nohup console logs, ~/agy_store_fix.log and the DEV shadow
#    forward-test records via copytruncate.
# 2. retention: age-based compression and deletion for dated files in logger/ and stream archives, and deletion
#    of aged agy/qwen CLI logs. Research data (backtests, forward tests) is only compressed, never deleted.
# 3. disk alert: one push a day while the disk is fuller than DISK_ALERT_USED_PCT.
# 4. prune_llm_threads.py: runs once daily at 04:00 to conservatively prune expired automated agy-bot threads.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/env_common.sh
source "$SCRIPT_DIR/../lib/env_common.sh"

echo "=== manage_logs $(date '+%Y-%m-%d %H:%M:%S') ==="

STREAM_DIRS=(logs kraken hyperliquid t212 binance_api)
for d in "${STREAM_DIRS[@]}"; do
    mkdir -p "$ROOT/$d/archive"
done

# 1. Rotate continuous stream logs via logrotate
POLICY="$ROOT/config.env"
if [ -r "$POLICY" ]; then
    load_root_env_sh
    LOGROTATE="$(command -v logrotate || echo /usr/sbin/logrotate)"
    if [ -x "$LOGROTATE" ]; then
        CONF="$(mktemp)"
        trap 'rm -f "$CONF"' EXIT
        cat > "$CONF" <<EOF
$ROOT/logs/*.log
$ROOT/kraken/*.log
$ROOT/hyperliquid/*.log
$ROOT/t212/*.log
$ROOT/binance_api/*.log
{
    size ${LOGROTATE_MAX_SIZE:-20M}
    rotate ${LOGROTATE_KEEP:-5}
    missingok
    notifempty
    compress
    copytruncate
    olddir archive
}
$ROOT/*.log
$HOME/agy_store_fix.log
{
    size ${LOGROTATE_MAX_SIZE:-20M}
    rotate ${LOGROTATE_KEEP:-5}
    missingok
    notifempty
    compress
    copytruncate
    olddir $ROOT/logs/archive
}
EOF
        # Every shadow record repeats the whole forward trace, so the files grow faster every day and compress
        # about 30 times. Their rotations stay next to them, outside the age-based deletion of the log archives.
        if [ -d "$ROOT/offline/shadow_runs" ]; then
            mkdir -p "$ROOT/offline/shadow_runs/archive"
            cat >> "$CONF" <<EOF
$ROOT/offline/shadow_runs/*/*.jsonl
{
    size ${LOGROTATE_MAX_SIZE:-20M}
    rotate -1
    missingok
    notifempty
    compress
    copytruncate
    olddir $ROOT/offline/shadow_runs/archive
}
EOF
        fi
        "$LOGROTATE" -s "$ROOT/.logrotate.state" "$CONF"
        rm -f "$CONF"
        echo "✔ logrotate complete."
    else
        echo "⚠ logrotate not found, skipping."
    fi
else
    echo "⚠ policy $POLICY missing, logrotate skipped."
fi

# 2. Age-based retention for dated logs in logger/ and stream archives
LOGGER_DIR="$ROOT/logger"
LOGGER_ARCHIVE_DIR="$LOGGER_DIR/archive"
COMPRESS_AFTER_DAYS="${LOG_COMPRESS_AFTER_DAYS:-1}"
DELETE_AFTER_DAYS="${LOG_DELETE_AFTER_DAYS:-45}"

if [ -d "$LOGGER_DIR" ]; then
    mkdir -p "$LOGGER_ARCHIVE_DIR"
    echo "  before retention: $(du -sh "$LOGGER_DIR" 2>/dev/null | cut -f1)"

    find "$LOGGER_DIR" -maxdepth 1 -name "*.log" -mtime +"$COMPRESS_AFTER_DAYS" -print0 | xargs -0 -r gzip -f

    for dir_pair in "$LOGGER_DIR:$LOGGER_ARCHIVE_DIR" "$ROOT/logs:$ROOT/logs/archive"; do
        src_d="${dir_pair%%:*}"; dst_d="${dir_pair#*:}"
        [ -d "$src_d" ] && find "$src_d" -maxdepth 1 -name "*.log*.gz" -exec mv -f {} "$dst_d/" \;
    done

    # The order outcomes and the AI cycle summaries say why a trade was made or refused: kept for good.
    for arch_dir in "$LOGGER_ARCHIVE_DIR" "${STREAM_DIRS[@]/#/$ROOT/}"; do
        [[ "$arch_dir" != */archive ]] && arch_dir="$arch_dir/archive"
        [ -d "$arch_dir" ] && find "$arch_dir" -maxdepth 1 -name "*.gz" ! -name "order_outcomes_*" \
            ! -name "autonomous_ai_reconciler_*" -mtime +"$DELETE_AFTER_DAYS" -print0 | xargs -0 -r rm -f
    done

    # Research data (backtest runs, walk-forward results, suite logs) is compressed in place and never deleted: the
    # owner decides on it later. Undated reports and databases stay as they are; only empty run folders go.
    RESEARCH_COMPRESS_DAYS="${RESEARCH_COMPRESS_AFTER_DAYS:-45}"
    for run_dir in "$LOGGER_DIR/backtest" "$ROOT/logs/overnight_runs" "$ROOT/logs/backtest_parallel"; do
        [ -d "$run_dir" ] || continue
        find "$run_dir" -mindepth 1 -type f ! -name "*.gz" -mtime +"$RESEARCH_COMPRESS_DAYS" -print0 | xargs -0 -r gzip -f
        find "$run_dir" -mindepth 1 -maxdepth 1 -type d -empty -mtime +1 -delete
    done
    if [ -d "$ROOT/offline/results" ]; then
        find "$ROOT/offline/results" -type f ! -name "*.gz" \
            -name "*_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z.*" \
            -mtime +"$RESEARCH_COMPRESS_DAYS" -print0 | xargs -0 -r gzip -f
    fi

    ORDER_EVENTS_RETENTION_DAYS="${ORDER_EVENTS_DELETE_AFTER_DAYS:-180}"
    for orders_dir in "$ROOT/statedb/orders" "$ROOT/cachedb/orders"; do
        if [ -d "$orders_dir" ]; then
            # Prune aged daily order_events_*.jsonl journals while permanently retaining monthly orders_closed_*.jsonl & orders_active.json.
            find "$orders_dir" -maxdepth 1 -name "order_events_*.jsonl" -mtime +"$ORDER_EVENTS_RETENTION_DAYS" -print0 | xargs -0 -r rm -f
        fi
    done

    find /tmp -maxdepth 1 -user "$(id -un)" \( -name "tmp*" -o -name "pytest-of-*" -o -name "binance-tests-*" -o -name "mptrade-tests-*" -o -name "rtrade-*" -o -name "test_reentry_state_*" \) -mtime +1 -exec rm -rf {} + 2>/dev/null || true
    echo "  after retention:  $(du -sh "$LOGGER_DIR" 2>/dev/null | cut -f1)"
fi

# agy writes one cli-<timestamp>.log per run, in the bot store and in the human Web UI store, and qwen archives its
# daemon log; neither prunes them. A running daemon keeps writing its log, so its age stays below the limit.
for cli_logs in "$(resolve_agy_bot_home)/.gemini/antigravity-cli/log:cli-*.log" \
                "$HOME/.gemini/antigravity-cli/log:cli-*.log" \
                "$HOME/.qwen/debug/daemon/archive:daemon-*.log"; do
    cli_log_dir="${cli_logs%:*}"
    [ -d "$cli_log_dir" ] || continue
    find "$cli_log_dir" -maxdepth 1 -type f -name "${cli_logs##*:}" -mtime +"$DELETE_AFTER_DAYS" -print0 | xargs -0 -r rm -f
done

# 3. Disk alert, after the clean-up above had its chance
if [ -n "${DISK_ALERT_USED_PCT:-}" ]; then
    DISK_ALERT_SENT="$ROOT/logs/.disk_alert_sent"
    disk_used="$(df --output=pcent "$ROOT" | tail -n 1 | tr -dc '0-9')"
    if [ "$disk_used" -lt "$DISK_ALERT_USED_PCT" ]; then
        rm -f "$DISK_ALERT_SENT"
    elif [ -z "$(find "$DISK_ALERT_SENT" -mmin -1440 2>/dev/null)" ]; then
        # shellcheck source=../lib/os_notify.sh
        source "$SCRIPT_DIR/../lib/os_notify.sh"
        send_os_ntfy "Disk almost full ($(hostname))" "$disk_used% used, alert limit $DISK_ALERT_USED_PCT%." \
            "high" "$(ntfy_error_topic)" && touch "$DISK_ALERT_SENT" || true
    fi
fi

# 4. Conservative daily retention for expired autonomous LLM CLI threads (04:00 quiet window only)
if [ "$(date +%-H)" -eq 4 ] && [ -f "$ROOT/orchestratorOS/admin/prune_llm_threads.py" ]; then
    echo "  pruning verified-stale automated agy-bot CLI threads (daily 04:00 cycle)..."
    "$ROOT/orchestratorOS/run_python.sh" "$ROOT/orchestratorOS/admin/prune_llm_threads.py" || true
fi
