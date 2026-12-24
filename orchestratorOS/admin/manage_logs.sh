#!/usr/bin/env bash
# manage_logs.sh -- combined log rotation, logger/ retention, and daily (04:00) agy-bot thread pruning.
# 1. logrotate: caps the size of continuous nohup console logs and ~/agy_store_fix.log via copytruncate.
# 2. retention: age-based compression and deletion for dated files in logger/ and stream archives, and deletion
#    of aged per-run agy-bot CLI logs.
# 3. prune_llm_threads.py: runs once daily at 04:00 to conservatively prune expired automated agy-bot threads.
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

    for arch_dir in "$LOGGER_ARCHIVE_DIR" "${STREAM_DIRS[@]/#/$ROOT/}"; do
        [[ "$arch_dir" != */archive ]] && arch_dir="$arch_dir/archive"
        [ -d "$arch_dir" ] && find "$arch_dir" -maxdepth 1 -name "*.gz" -mtime +"$DELETE_AFTER_DAYS" -print0 | xargs -0 -r rm -f
    done

    BACKTEST_RETENTION_DAYS="${LOG_BACKTEST_DELETE_AFTER_DAYS:-14}"
    for run_dir in "$LOGGER_DIR/backtest" "$ROOT/logs/overnight_runs"; do
        [ -d "$run_dir" ] && find "$run_dir" -mindepth 1 -maxdepth 1 -mtime +"$BACKTEST_RETENTION_DAYS" -exec rm -rf {} + 2>/dev/null || true
    done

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

# The agy-bot CLI writes one cli-<timestamp>.log per headless run and never prunes them. The human Web UI store
# (~/.gemini) is left alone: agy_store_fix.py reads the logs of the running daemon there.
AGY_BOT_LOG_DIR="$(resolve_agy_bot_home)/.gemini/antigravity-cli/log"
if [ -d "$AGY_BOT_LOG_DIR" ]; then
    find "$AGY_BOT_LOG_DIR" -maxdepth 1 -type f -name "cli-*.log" -mtime +"$DELETE_AFTER_DAYS" -print0 | xargs -0 -r rm -f
fi

# 3. Conservative daily retention for expired autonomous LLM CLI threads (04:00 quiet window only)
if [ "$(date +%-H)" -eq 4 ] && [ -f "$ROOT/orchestratorOS/admin/prune_llm_threads.py" ]; then
    echo "  pruning verified-stale automated agy-bot CLI threads (daily 04:00 cycle)..."
    "$ROOT/orchestratorOS/run_python.sh" "$ROOT/orchestratorOS/admin/prune_llm_threads.py" || true
fi
