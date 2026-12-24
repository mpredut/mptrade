# Systemd & Orchestration (mptrade)

This directory contains the systemd services, administration tools, and deployment configuration required to run the automated trading fleet on the PROD machine.

## Components

1. **`python_orchestrator.service`**: The main fleet entry point. It runs `orchestratorTrade/orchestrator.py`, which parses `procs.conf` and spawns all trading bots and background processes asynchronously with process group isolation, hot-reload, and crash-loop backoff.
2. **`pia.service` & `piavpn.service`**: Private Internet Access daemon and supervisor. Managed by `orchestratorOS/livecheck/pia_supervisor.sh` to enforce Dedicated IP binding, MTU clamping, and fallback routing.
3. **`trading-admin`**: Privileged management CLI wrapper (installed to `/usr/local/sbin/trading-admin`) granting scoped passwordless sudo for:
   - `trading-admin status`: Show live status for fleet and VPN services.
   - `trading-admin restart|stop|start`: Control the fleet and VPN services safely.
   - `trading-admin reinstall`: Re-render systemd units and crontabs from a clean git repo.
   - `trading-admin pin-dns`: Apply DNS cache tuning and restart systemd-resolved without restarting the fleet.
   - `trading-admin sync-clock`: Apply chrony NTP tuning and force an immediate clock resync without restarting the fleet.
4. **`crontab.root.prod.txt`**: Root-level cron jobs (such as `vpn_watchdog.sh` and `manage_gitautodeploy.sh`).
5. **`crontab.prod.txt`**: Unprivileged trading user cron jobs (such as log pruning, deadman switch, backups, resource watchdog, PROD $\rightarrow$ DEV sync via `sync_cache_to.sh dev`, scheduled DEV backtests via `run_backtest_cycle.sh remote`, and `manage_agy.sh` watchdog/update).
6. **`antigravity-cli-daemon.service` & `agy-bot`**:
   - `antigravity-cli-daemon.service`: Systemd user-session daemon template for remote AI agent control via `agy remote-control serve`.
   - `antigravity-cli-daemon.service.d/override.conf`: Bounded settle gate (`wait_for_vpn.sh`, max `AGY_VPN_WAIT_MAX_SEC=8s`) that prefers binding WebChannel after `wgpia0` routing settles during boot/reconnect without requiring VPN when operating on fallback or direct ISP.
   - `antigravity-cli-daemon.service.d/store-fix.conf`: Runs `orchestratorOS/admin/agy_store_fix.py pre/post` around daemon start to keep the Web UI conversation summary store synchronized.
   - `agy-bot`: Wrapper script installed to `~/.local/bin/agy-bot` that isolates headless bot/supervisor LLM invocations in `~/agy_bot_home` so automated prompts never overwrite the human Web UI summary store.
7. **`claude-rc.service`**: Systemd user unit that keeps `claude remote-control --name @CLAUDE_RC_NAME@` alive in the tmux session `claude` (needs `tmux` and a per-host `claude auth login`). `install_prod.sh` renders the name `prod-vm`; `install_dev.sh` renders `dev-vm` so each host signs in with its own account. `manage_cli_updates.sh` restarts it after a CLI update, once no conversation is running.
8. **Network & System Tuning**:
   - `resolved-20-trading-cache.conf`: Systemd-resolved DNS cache drop-in.
   - `chrony-trading.conf` & `install_clock_sync.sh`: Low-latency multi-source chrony UTC sync (`time.cloudflare.com`, `ro.pool.ntp.org`, `europe.pool.ntp.org`) with zero-downtime install for PROD and DEV.
   - `netplan-99-force-gateway.yaml`: Direct uplink routing bypass for Proxmox hairpinning.
   - `networkd-10-keep-vpn-routing.conf`: Stops `systemd-networkd` from removing the PIA policy rule and routes when it restarts (otherwise traffic leaves through the ISP uplink until the supervisor reconnects).
   - `needrestart-mptrade.conf`: Defers the automatic restart of `python_orchestrator.service` and `systemd-networkd` after unattended library upgrades.
   - `logrotate-pia-daemon.conf`: Caps PIA daemon debug logs to prevent disk exhaustion.
   - `install_prod.sh` masks `multipathd`, `fwupd`, `ModemManager`, `udisks2` and `upower`, which a single-disk VM does not need (undo with `sudo systemctl unmask <unit>`; needed again only for multipath storage or device passthrough).
   - `sysctl-91-panic-reboot.conf`: Reboots the VM 30 s after a kernel panic or oops instead of halting until someone reaches the console.
   - `pia_settings_mtu.sh`: Pre-start WireGuard MTU clamp.
   - `DNS_RESILIENCE.md`: Hyperliquid DNS resolution resilience runbook (cache + connect-retry).

## Manual Diagnostics

To manually test the PIA WireGuard tunnel and Binance connectivity on demand without restarting the daemon:
```bash
./orchestratorOS/livecheck/pia_supervisor.sh --check
```

## Installation

To install or reconfigure on the target machine:
```bash
sudo env TRADING_ROOT="$PWD" TRADING_USER="$(id -un)" systemd/install_prod.sh
```

The installer restarts the VPN and the fleet. To apply only the two upgrade-safety drop-ins on a running host (nothing is restarted; both are read at the next networkd start or needrestart run):
```bash
sudo install -D -m 0644 systemd/networkd-10-keep-vpn-routing.conf /etc/systemd/networkd.conf.d/10-keep-vpn-routing.conf
sudo install -D -m 0644 systemd/needrestart-mptrade.conf /etc/needrestart/conf.d/mptrade.conf
```

On DEV, install only the user-session Claude unit (no sudo, no fleet/VPN/crontab changes):
```bash
systemd/install_dev.sh
```
It renders `claude-rc.service` with `--name dev-vm` into `~/.config/systemd/user` and enables it; the unit keeps retrying until `claude auth login` is completed on DEV with its own (non-PROD) account.

For bare-metal rebuild procedures, see `docs/DISASTER_RECOVERY.md` and `docs/PROXMOX_DR.md`.

