# OPERATIONS — how it works, and the pitfalls (runbook)

The system's "why", and the traps that are invisible from the code. For a full rebuild
see [DISASTER_RECOVERY.md](DISASTER_RECOVERY.md).

## Architecture in brief
- **The Binance fleet** (8 processes): `cacheManager`, `assetguardian`, `priceAnalysis`,
  `tradeall`, `monitortrades`, `rtrade`, `market_alerts`, `order_executor_worker`. Started
  and supervised by `trade_engine/orchestrator.py`, under **systemd `binance`**.
- **Bots running outside the fleet**: `hl_bot`, `t212_bot`, and the unified
  multi-venue `trailing_stop.py --venue all` (Binance, Kraken, Hyperliquid). They are started from the `bot` roles in `procs.conf` and
  supervised by `healthcheck.sh --supervise` (cron */5).
- **Hyperliquid**: `dn_bot`/watch are stopped and commented out in the manifest. `hl_bot`
  is configured in `procs.conf` to run HYPE spot with REAL gates active.
- **Market/account facade**: `providers/market_api.py` routes by symbol to
  `BinanceProvider` / `HyperliquidProvider` / `kraken` / `t212`. `monitortrades` uses it.

## The single source of processes: `procs.conf`
Format: `pat | dir | start_cmd | label | hb_log | hb_stale_s | role` (`role=bot|fleet`).
Read by **all of them**: `healthcheck.sh`, `trade_engine/orchestrator.py`, `restart_bots.sh`, `deploy_providers.sh`.
**To add, remove or change a process, edit ONLY `procs.conf`.**

## Supervision — `healthcheck.sh`
- `--check` — a READ-ONLY preview (what it would do, without touching anything). Always safe.
- `--supervise` (cron */5) — restarts `role=bot` processes that are dead OR frozen; `role=fleet` is
  alert-only (fleet_supervisor owns those). Backoff: at most 3 restarts per 30 min, then a crash-loop alert.
- `--alert` — alerts only, no restart.
- **Double detection:** absence (`pgrep`) **and HANG** (a live process whose `hb_log` has not been
  written for `hb_stale_s`). The active heartbeats are the ones declared on each manifest
  line; the commented-out HL entries are neither supervised nor restarted.

## Startup / deploy / backup
- **Startup:** `trade_engine/orchestrator.py` (the fleet, systemd) · `restart_bots.sh` (the bots).
- **Code deploy:** `deploy_providers.sh` — `git pull` -> an **import gate** (it does not restart
  if the facade fails to load) -> fleet restart -> verification.
- **Backup/DR:** `tools/admin/backup_local.sh` (local, derived automatically from `git ls-files`), `tools/admin/backup_remote.sh`
  (encrypted Storj), `restore.sh`. Details in DISASTER_RECOVERY.md.

## On REBOOT — everything comes back on its own
- `piavpn.service` + `pia.service` bring the tunnel up; `python_orchestrator.service` starts every active `procs.conf` entry and
  restarts the ones that die. All three are `enabled` with `Restart=always`.
- The root cron `vpn_watchdog.sh` (*/5) clears and starts `pia.service` / `python_orchestrator.service` when systemd gave up on them.
- Both crontabs persist (AI executors, watchdogs, backups, auto-deploy). User lingering starts `claude-rc.service` and the agy daemon without a login.
- A kernel panic or oops reboots the VM after 30 s (`systemd/sysctl-91-panic-reboot.conf`). Both VMs have `onboot: 1` on Proxmox.
- `deadman_switch.sh` reports the reboot, and healthchecks.io the absence of a heartbeat.
- Checked on the unclean boot of 25 Nov 2026: the tunnel was verified 161 s after boot.

### Remote access without the home LAN
- SSH: DEV (`backtest`) is on Tailscale and relays to PROD port 32238. The Proxmox UI is reachable the same way
  (`ssh -L 8006:192.168.0.2:8006` through DEV), which allows a console or a reset of either VM.
- Independent of DEV: the Claude Code and agy remote-control daemons on PROD, both outbound connections.
- A Claude Code sign-in lasts about 30 days and use does not extend it: renew it with `~/.local/bin/claude auth login` over SSH.
  `monitor_credentials_health.py` alerts from `CREDENTIALS_EXPIRY_WARN_DAYS` before that date, and when the Claude, agy or Qwen sign-in is missing.
- Once that sign-in has ended, the AI executors go on with a one-year Claude token from the root `.env`. Store or replace it over SSH with
  `./orchestratorOS/run_python.sh orchestratorOS/admin/set_claude_token.py` (one approval in a browser); the same monitor alerts before it ends.
  Remote Control does not accept that token and stops until the next sign-in.
- Root on PROD without a password is limited to `trading-admin`: commit the host change under `systemd/`, let it deploy, then run
  `sudo /usr/local/sbin/trading-admin reinstall` (it restarts the VPN and the fleet).

### Enabling HL after funding

1. Confirm at least `7,000 USDC` free; `7,200` is recommended for fees and slippage.
2. Confirm zero HYPE orders and a single owner in `ownership_inventory.py --running`.
3. Run the tests and the backtest on DEV after syncing `cachedb`; never on PROD.
4. Start `hl_bot.py` in a controlled way, then check the detached PID, the LIVE state and
   two consecutive ticks.

## ⚠ PITFALLS AND LESSONS (read before changing anything)

### 1. Lock leak through fd inheritance (a supervisor disabled "silently")
`trade_engine/orchestrator.py` (`exec 9>fleet_supervisor.lock`) and `healthcheck --supervise`
(`exec 8>/tmp/binance_supervise.lock`) use `flock`. If they start a child with
`nohup … &`, the child **inherits the lock's fd** -> it keeps the lock open after the
script exits -> the next run reports "**already running**" forever, which means supervision
is **silently disabled**.
- **Fix (applied):** `8>&-` / `9>&-` at spawn time (the child no longer inherits the fd).
- **Diagnosis:** `lsof /tmp/binance_supervise.lock` (or `fleet_supervisor.lock`) -> a PID holding `8w`/`9w`.
- **Immediate unblock:** `rm /tmp/binance_supervise.lock` (the next run takes a fresh inode).

### 2. A hang is not a crash (a lesson kept from DN)
While it was active, `dn_bot` could freeze silently (a live process producing no ticks), which
is why `pgrep` alone was not enough. If DN is ever reintroduced, its manifest entries
must carry a heartbeat on `hb_log`/`hb_stale_s` again; they are commented out today.

### 3. ⚠ SPOT co-mingling on Hyperliquid
The HYPE spot balance is a single pool per wallet. If DN is restarted, its LONG spot leg,
`hl_bot` and any `monitortrades` owner would all see the same balance; a SELL of "everything
available" can undo the hedge or another engine's position. Before any second owner exists, exclusive ownership must be demonstrated, or a
separate subaccount/wallet used. `STRAT_EXECUTE` and `HL_LIVE_ORDERS` are necessary gates, not
proof of ownership and not deploy approval.

### 4. The execute bit is lost on edits from Windows
Editing a `.sh` from Windows/UNC resets it to `644` -> cron's `./script.sh` reports
"Permission denied". **Fix:** `chmod +x x.sh && git update-index --chmod=+x x.sh`.

### 5. `pkill -f` can catch ITSELF
`pkill -f trade_engine/orchestrator.py` run from a command whose own string CONTAINS the pattern kills
its own shell. **Use script files or PIDs**, not inline patterns.

### 6. WSL does NOT reach the server
From WSL, `192.168.0.144` loops back to localhost (VPN routing). **Only Windows**
(plink/pscp) reaches the server. Backups are PULLED from Windows into WSL, not the other way round.

### 7. Quoting through plink -> PowerShell -> bash is fragile
Avoid in inline commands: `$( )`, `<`, `|` (alternation in grep), `\"`, `\$`, parentheses in
`echo`. Put the logic in a **script file** (pscp then run) whenever it is non-trivial.

### 8. Do NOT run the fleet in two places on the same keys
The fleet started SIMULTANEOUSLY locally (WSL `/home/mariusp`) AND on the server (`/home/predut`),
on the SAME live API keys -> **duplicated trades** plus Kraken nonce conflicts. Run the
fleet in ONE place; for local testing use separate keys or a demo account, or stop the
server first. (The guard in `--supervise` refuses to start on `/home/mariusp`, but
`fleet_supervisor`/`restart_bots` have NO such guard — be careful.)

## What is kept for later analysis, and for how long
- **Orders:** `statedb/orders/orders_closed_YYYY-MM.jsonl` (every terminal order: owner, side, quantity, price, fee) is never
  deleted. `order_events_YYYY-MM-DD.jsonl` (every submit, scale, cancel and status) is kept 180 days
  (`ORDER_EVENTS_DELETE_AFTER_DAYS`). An order a guard sized down leaves a `SCALED` event with `scale` and
  `scale_reason`, the guard reason, which carries the reading it acted on.
- **Order attempts and refusals:** `logger/order_outcomes_YYYY-MM-DD.log` has one pipe-delimited row per
  `Instrument.place()` call (accepted or refused, with the reason and the caller's motivation) and per tradeall
  Kalman-gate block; read it first to learn why an order was not placed. The Order Ledger gets a `GUARD_BLOCKED`
  event only for an order that carries an intent or client id or was queued for retry, so a `profit_guard` or
  `qty_zero_after_policy` refusal of a producer that passes neither (tradeall) is not there. Never deleted
  (`logger/archive/order_outcomes_*.log.gz`, read with `zcat`).
- **AI decisions:** `statedb/orders/auto_order_intents_state.json` keeps every intent (thesis, confidence, size, lane,
  `size_guard_scaled`); the cycle summaries are in `logger/autonomous_ai_reconciler_YYYY-MM-DD.log`,
  compressed like the bot output but never deleted.
- **AI prompts and answers:** the newest `LLM_TRACE_MAX_FILES_PER_TOPIC` per topic stay readable in
  `logs/llm_traces/<topic>/`; older ones move to `logs/archive/llm_trace_<topic>_*.log.gz` and are kept
  `LOG_DELETE_AFTER_DAYS` (read one with `zcat`).
- **Bot output:** dated `logger/<module>_YYYY-MM-DD.log` (`log.py` mirrors every `print` of the process there),
  compressed into `logger/archive/` after `LOG_COMPRESS_AFTER_DAYS` and deleted after `LOG_DELETE_AFTER_DAYS`.
  `logs/*.log` are short console streams (`LOGROTATE_KEEP` rotations of `LOGROTATE_MAX_SIZE`). A Python process
  writes the same lines to both, so rotating its console log loses nothing; a shell script's log (`autodeploy`,
  `manage_logs`, the watchdogs) exists only in `logs/`.
- **agy logs outside the repo:** `manage_logs.sh` rotates `~/agy_store_fix.log` into `logs/archive/` above
  `LOGROTATE_MAX_SIZE` and deletes the per-run `cli-*.log` files of both agy stores (`AGY_BOT_HOME` and
  `~/.gemini`) and the archived qwen daemon logs after `LOG_DELETE_AFTER_DAYS`.
- **Disk alert:** `manage_logs.sh` sends one push a day, on PROD and DEV, while the disk is fuller than
  `DISK_ALERT_USED_PCT`.
- **Research data (backtests, forward tests), never deleted:** `manage_logs.sh` runs hourly on DEV too.
  `offline/shadow_runs/*/*.jsonl` rotates into `offline/shadow_runs/archive/` and every compressed rotation is kept
  (`parse_shadow.py` reads the live file, which is empty until the next hourly record after a rotation). Files of
  `offline/results/` with a UTC timestamp in the name and the runs of `logger/backtest/`, `logs/overnight_runs/` and
  `logs/backtest_parallel/` are compressed in place after 45 days (`RESEARCH_COMPRESS_AFTER_DAYS`); `gunzip` a file
  before a script reads it. Only empty run folders are deleted.
- **tradeall fire trail (always on, every line names its symbol):** `[<SYM> SMALL|BIG] Start of UP|DOWN trend`;
  `[SMALL-WINDOW] <SYM> ... surge|plunge` (the detection with its kinematics, on every evaluation it holds);
  `[TRADEALL] <SYM> BUY|SELL attempt: reason=..., confirms=N` followed by the guard lines and the `order_outcomes` row;
  `[FIRE-GATE] <SYM> UP|DOWN <gate> reason=... confirms=N age=Ns` when a fire condition placed no order
  (`throttle_limit`, `retry_cooldown`, `not_uniform`, `not_fresh`, `not_consistent`: at once for each trend, gate and
  reason, then once per retry interval); `[KALMAN-GATE] ... BLOCKED`; `[<SYM> SMALL|BIG] Trend expired` /
  `Trend ended ... after N confirmations`; and the stack of an evaluation error. `TREND_EVAL_DEBUG=true` adds only
  the per-evaluation repeats of these facts, so the trail of a past moment does not depend on it.
- **Not archived here:** telemetry snapshots under `cachedb/telemetry/` are overwritten on every run. The market and
  on-chain history used in research (Binance klines, CoinMetrics flows, DefiLlama stablecoin supply) is public and can
  be fetched again in full.
- PROD copies `cachedb/` and `statedb/` to DEV every hour (`offline/runners/sync_cache_to.sh dev`), so the ledger is
  there for heavy analysis.

## The daily lot audit line

The technical run of 03:35 (`auto_technical_repair`) ends its notification with `Lot audit: ...`
(`orchestratorOS/lib/lot_book_audit.py`, read-only). It reads the lot book of every instrument whose SELL
reference is `lots` and looks back over the same hours as the log scan:

- `OK, no sale closed another owner's lot under the margin (books read: N)` is the normal line.
- `N sale(s) closed another owner's lot under the margin: <seller> sold <qty> <symbol> at <price> from the
  <owner> lot at <lot price> (<time> UTC)` means a sale got past the lot rule (the profit gate refuses such a
  sale before it is placed, so look for a path that skips the gate, or for an order placed by hand). The AI's
  stop of its own lots, rtrade's and VExecutor's exits are a seller's own lots and are not listed.
- `held without a lot: <symbol> <qty>` is inventory the book has no buy for (older than `<venue>_window_h`, or
  received some other way): the gate judges no sale of it.
- `unreadable: <symbol>@<venue>` is a book the run could not read that night.

The same line is kept in `cachedb/llm/auto_technical_repair_eval.json` under `sensor_health.lot_audit`.

## Quick diagnostics
```bash
./healthcheck.sh --check                 # state of every process (read-only)
./healthcheck.sh                         # full report (processes plus HL/Kraken/T212 accounts)
ps -ef | grep -E '[h]l_dca_bot|[d]n_bot' # HL processes, including those outside the manifest
python3 verify_tools/ownership_inventory.py --running
lsof /tmp/binance_supervise.lock         # who holds the supervise lock (a leak?)
tail -n 5 logs/healthcheck.log           # what the supervisor did (cron)
```
