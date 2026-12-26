# Scripts Catalog

This document provides a persistent mapping and explanation of all shell scripts in the repository, organized by directory and purpose. It prevents having to re-analyze what each script does and how they interlock.

## Root Level
Core execution boundaries and entrypoints.

- **`deploy_providers.sh`**
  The main deployment script. Validates python configuration (`--check` mode) or updates the local tree (`git pull --ff-only`), triggers python imports tests, and restarts the processes defined in `procs.conf`. Returns a failure if caching checks fail after deployment.
- **`env_common.sh`**
  A shared environment bootstrapping file. Discovered and sourced by almost every other script to find the correct python `.venv` and export `$PYTHON_BIN`.
- **`python_orchestrator/orchestrator.py`** (formerly `flota_start.sh`)
  The continuous execution daemon for the system's core "fleet" role. Used exclusively as `ExecStart=` by `systemd/binance.service`. Supervises processes like CacheManager.
- **`python_orchestrator/orchestrator.py`**
  Diagnostic and health monitoring script. Validates the VPN tunnel (`PIA_VPN_IF`), tests real outbound traffic via curl to `api.binance.com`, and confirms fleet operation. If errors occur, it pushes alerts via `ntfy` to the user's phone.
- **`pia_supervisor.sh`** (formerly `pia_start.sh`)
  The continuous execution daemon for the Private Internet Access VPN. Used as `ExecStart=` by `systemd/pia.service`. Applies MTU fixes, configures `gai.conf` (IPv4 precedence), logs in with `piatoken.txt`, and enables the tunnel kill switch.
- **`restart_bots.sh`** (formerly `bots_start.sh`)
  A one-shot executable called by `deploy_providers.sh` (or manually) that signals all running `role=bot` processes listed in `procs.conf` to reload themselves.

## `os_orchestrator/admin/`
Administrative and disaster recovery tools.

- **`manage_logs.sh`** (merges `rotate_logs.sh` & `logger_retention.sh`)
  Scheduled via `crontab.prod.txt` every hour. Truncates console logs (e.g. `cron.log`, `deploy.log`) if they exceed 50MB and aggressively deletes archived `.log.gz` or dated logs older than 7 days.
- **`manage_gitautodeploy.sh`**
  Automated deployment daemon run by root's cron. Can observe (`shadow` mode) or automatically apply (`on` mode) new commits from `origin/main`, restarting `python_orchestrator.service` safely and applying cooldowns.
- **`vpn_watchdog.sh`**
  Emergency disaster recovery watchdog for `pia.service`. Runs from root cron to heal VPN drops gracefully with backoff and an on-disk alert spool.
- **`manage_backups.sh`**
  Unified script for backup and disaster recovery (`local`, `remote`, `pull-prices`, `restore`). Creates the full DR tarball (`mptrade-secrets-backup.tar.gz`) and moves it to the DEV home, builds and uploads the raw price-only archive (`~/mptrade-price-data.tar.gz`) to Storj (`storj:mptrade-price-data/`), and performs full machine restoration (including automatic Storj price archive fallback).
- **`windows/pull-binance-backup.ps1`**
  Executed daily at `03:45 AM` by the Windows Scheduled Task `BinanceBackupPull`. Downloads `mptrade-secrets-backup.tar.gz` from DEV via SSH, copies it into WSL `Ubuntu-24.04`, and triggers `offline/runners/sync_cache_to.sh wsl --unpack-backup`.
- **`make_venv_portable.sh`**
  Fixes hardcoded absolute paths inside `.venv/bin/` wrappers when the repository is cloned or moved to a new path.
- **`manage_agy.sh`**
  Unified lifecycle and update manager for Antigravity CLI (`agy`). Supports `update` (manual update + daemon cycle as `prod-vm`), `watchdog` (runs every 2 minutes via cron to self-heal and revive `prod-vm` if stopped), `cron-update` (unattended update, every two days on PROD), `restart`, `status`, and `stop`.
- **`set_claude_token.py`**
  Run by hand over SSH on PROD, once a year. Creates a one-year Claude token (`claude setup-token`), tries it with one call and stores it with its end date in the root `.env`; the AI executors use it once the monthly Claude sign-in has ended.
- **`manage_cli_updates.sh`**
  Unattended auto-update for Qwen Code & Claude Code CLIs (04:30 cron, after agy: every two days on PROD, Sunday on DEV). `cron-update` runs `qwen update` only in a quiet window (no non-daemon qwen processes; with `qwen-serve` present, session files idle ≥10 min) and `claude update` unconditionally (atomic symlink flip); daemon restarts (`qwen-serve`, `claude-rc`) are deferred while conversations are active. `retry-pending` (hourly cron) retries deferred updates/restarts and failed restarts via pending files in `$XDG_RUNTIME_DIR`; `status` shows versions, daemons, busy PIDs, and pending deferrals. ntfy alerts on version changes and failures.

## `orchestratorOS/`
Observability and administration scripts.

- **`deadman_switch.sh`**
  Cron job that continuously pings a `healthchecks.io` URL to prove the PROD machine is online and scheduling jobs. If this ping stops, `healthchecks.io` sends an alert, ensuring major outages are caught even if local `ntfy` fails.
- **`livecheck/crontab_drift_check.sh`**
  Alerts when an installed PROD crontab (trading user or root) differs from its rendered `systemd/` template, because auto-deploy pulls a template but never installs it. Called as root by `manage_gitautodeploy.sh` every 10 minutes; one alert per distinct drift, repeated daily, with the differing lines only in `logs/autodeploy.log`. Read-only.
- **`check_workload.sh`**
  Collects `top`/`ps` metrics of the running bots and dumps a CPU footprint report.
- **`ntfy_check.sh`**
  Simple CLI tool to manually test push notifications.
- **`local_watch_start.sh`**
  Developer utility leveraging `inotifywait` to automatically restart bots when a `.py` file is saved locally.

## `os_orchestrator/lib/`
Shared utility libraries.

- **`process_control.sh`**
  Bash function library that parses `procs.conf`, matches binary paths via `ps`, and exposes `manifest_pids()` and `stop_manifest_process()` for clean process shutdowns.
- **`backup_sync_common.sh`**
  Shared SSOT library sourcing `env_common.sh` that provides `ensure_rclone_storj_config()`, `rclone_cmd()`, `rsync_cachedb()`, `unpack_repo_payload()`, `dev_ssh()`, `dev_remote_git_pull()`, `dev_launch_regression_bg()`, and `dev_sync_regression_status()` used across `manage_backups.sh`, `sync_cache_to.sh`, `trigger_dev_regression.sh`, and `check_dev_regression.sh`.
- **`daemon_admin_common.sh`**
  Shared scaffolding for the CLI/daemon lifecycle managers (`manage_agy.sh`, `manage_cli_updates.sh`). Sources `os_notify.sh`, sets up the user-session environment (`PATH`, `XDG_RUNTIME_DIR`, `DBUS_SESSION_BUS_ADDRESS`), and exposes `log()`, `send_alert()`, `acquire_lock()`, `inside_unit_cgroup()`, `restart_unit_safe()` (delegates to a transient systemd unit when running inside the target unit's own cgroup), and `restart_when_idle()` (defers the restart behind a pending file while a busy check holds, and keeps the file until a restart succeeds). Callers configure it through `ADMIN_LOG_TAG`, `ADMIN_ALERT_TITLE`, `ADMIN_SUPPRESS_ALERTS`, `LOCK_FILE`, and `SELF_CGROUP_FILE`.

## `offline/runners/`
Backtesting and simulation execution scripts.

- **`load_dev_backtest_env.sh`**
  Sets required environment variables like `BACKTEST_PROPOSALS_BRANCH`.
- **`sync_cache_to.sh`**
  Unified cache and repository synchronization script supporting two targets:
  - `sync_cache_to.sh dev`: Runs every 30 minutes on PROD to fast-forward `main` on DEV and `rsync` live `cachedb/` data from PROD $\rightarrow$ DEV.
  - `sync_cache_to.sh wsl [--unpack-backup]`: Runs every 30 minutes via WSL cron (and at `03:45 AM` with `--unpack-backup` from `pull-binance-backup.ps1`) to unpack the daily PROD backup archive and `rsync` live `cachedb/` data from PROD and `.npz` archives from DEV into `/home/mariusp/mptrade/cachedb/` on WSL.
- **`run_backtest_cycle.sh`** (`[local|remote]`)
  Unified end-to-end backtest proposal cycle:
  - `local` (default, on DEV): runs `scheduled_pilot.py --propose` and publishes proposals to the `backtest-proposals` git branch via a dedicated git worktree.
  - `remote` (from PROD): runs `sync_cache_to.sh dev`, triggers `run_backtest_cycle.sh local` on DEV over SSH, and runs `apply_proposals.py` on PROD.
- **`run_dev_regression.sh`** (`{run|watch|trigger [--wait]|check}`)
  Unified DEV CI regression controller: runs the full pytest suite on DEV (`run`), watches `origin/main` from cron every 2 minutes (`watch`), triggers remote DEV execution (`trigger`, aliased by `trigger_dev_regression.sh`), and inspects status (`check`, aliased by `check_dev_regression.sh`).
- **`run_backtest_parallel.sh`** & **`run_financial_baseline.sh`**
  Execution wrappers for historical validation and financial sanity checking of the simulation environment.

## `systemd/`
OS-level provisioning tools.

- **`install_prod.sh`**
  Executed with `sudo`. Renders the `@TRADING_*@` placeholders and installs the systemd units (`python_orchestrator.service`, `pia.service`, `piavpn.service`), the user units (`antigravity-cli-daemon.service`, `claude-rc.service`), the `/etc` drop-ins (resolved, networkd, needrestart, sshd, sysctl, netplan, logrotate, sudoers), `trading-admin`, `crontab.prod.txt` (as the local user) and `crontab.root.prod.txt` (as root), then restarts the VPN and the fleet.
- **`pia_settings_mtu.sh`**
  Adjusts interface MTU size.

## `hyperliquid/` & `kraken/`
Provider-specific lifecycle scripts (startup wrappers and emergency closer scripts for different exchanges).
