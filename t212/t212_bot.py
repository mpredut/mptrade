#!/usr/bin/env python3
"""
t212_bot.py -- UNIFIED Trading 212 bot: ONE process, multiple assets.

Replaces `ipo.py --profile X`, which used one process per asset. It discovers every
enabled equity section in `t212_bot.conf` and starts one THREAD for each:
  * ISOLATED: one asset's error cannot terminate the others; it catches and retries;
  * ONE T212 client with shared throttling reduces rate-limit 429 responses;
  * all shared defaults and per-equity overrides live in `t212_bot.conf`.

Add an asset by adding a `[<asset>]` section to `t212_bot.conf`, without new code/process/cron entries.
Disable one by setting `enabled = no` inside its section.

  python3 t212_bot.py                # run every enabled section in t212_bot.conf; REAL if STRAT_EXECUTE=true
  python3 t212_bot.py --paper        # force safe PAPER mode for all assets
  python3 t212_bot.py --only nvda    # run one asset for debugging
  python3 t212_bot.py --skip-wait    # bypass launch waiting and start directly
  python3 t212_bot.py --list         # show assets without starting them
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_HERE)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
from botcore import (  # noqa: E402
    add_paper_skip_wait_cli_args,
    bool_env,
    ensure_local_module_priority,
    log,
    optional_env,
    required_bool_env,
    required_env,
    required_float_env,
    resolve_health_label,
    single_instance,
    touch_module_heartbeat,
)
ensure_local_module_priority(_HERE, "common", "listing_watcher", "strategy", "t212_client")
from cachepaths import clean_symbol_key  # noqa: E402
from credentials import t212_credentials  # noqa: E402
from instrument_registry import disabled_registry_symbols  # noqa: E402
from providers.t212_provider import T212Provider  # noqa: E402
from common import (  # noqa: E402
    build_t212_client_from_env,
    discover_t212_profiles,
    load_t212_environment,
    notify,
    parse_t212_cli_args,
    t212_config_path,
)
from listing_watcher import verify_instrument_isin, wait_for_launch  # noqa: E402
from providers.order_ohlc_utils import format_strategy_execution_mode  # noqa: E402
from strategy import StratParams, Strategy  # noqa: E402
from strategies.state_store import resolve_bot_state_dir  # noqa: E402
from t212_client import T212Client  # noqa: E402

STOP = threading.Event()


def discover_assets(cfg_dir: str) -> list[tuple[str, dict[str, str]]]:
    """Return sorted enabled equity sections from ``t212_bot.conf`` as ``[(name, cfg), ...]``."""
    return discover_t212_profiles(cfg_dir, only_enabled=True)


def filter_enabled_assets(
    assets: list[tuple[str, dict[str, str]]], *, workspace_dir: str | None = None
) -> tuple[list[tuple[str, dict[str, str]]], list[tuple[str, str]]]:
    """Split discovered T212 config assets into (enabled, skipped_disabled) using instruments.conf SSOT."""
    ws_dir = workspace_dir or _ROOT_DIR
    disabled_syms = disabled_registry_symbols(ws_dir)
    if not disabled_syms:
        return list(assets), []
    enabled_out: list[tuple[str, dict[str, str]]] = []
    skipped_out: list[tuple[str, str]] = []
    for name, cfg in assets:
        ticker = (optional_env("T212_TICKER", "", env=cfg) or "").strip().upper()
        ticker_k = clean_symbol_key(ticker) if ticker else ""
        if ticker and (ticker in disabled_syms or (ticker_k and ticker_k in disabled_syms)):
            skipped_out.append((name, ticker))
        else:
            enabled_out.append((name, cfg))
    return enabled_out, skipped_out


def run_asset(name: str, cfg: dict, client: T212Client, force_paper: bool, skip_wait: bool) -> None:
    """Run an asset lifecycle in its isolated thread, catching and retrying errors
    without terminating the process or other bots."""
    ticker = required_env("T212_TICKER", cfg)
    label = required_env("SYMBOL_LABEL", cfg)
    yahoo = required_env("YAHOO_SYMBOL", cfg)
    isin = optional_env("EXPECTED_ISIN", env=cfg)
    strat_enabled = required_bool_env("STRAT_ENABLED", cfg)
    strat_dry = T212Provider.strategy_dry_run(force_paper, required_bool_env("STRAT_EXECUTE", cfg))
    observe_only = bool_env("T212_BOT_OBSERVE_ONLY", bool_env("T212_BOT_OBSERVE_ONLY", False), env=cfg)
    interval = required_float_env("POLL_SECONDS", cfg)
    if not (interval >= 30 and interval <= 86400):
        raise ValueError("POLL_SECONDS must be a finite number between 30 and 86400")

    if not strat_enabled:
        log(f"  ! [{name}] STRAT_ENABLED!=true \u2014 skipping (t212_bot only runs strategies)"); return

    exec_mode_str = format_strategy_execution_mode(
        observe_only, strat_dry, paper_label="PAPER", real_label="\u26a0 REAL \u2014 MONEY"
    )
    log(f"  \u25b6 [{label}] {ticker} | price through {yahoo} | {exec_mode_str} | poll {interval}s")
    while not STOP.is_set():
        try:
            if not verify_instrument_isin(
                client, ticker, isin, notify_fn=notify, notify_source="T212", verbose=False
            ):
                return  # invalid configuration: do not retry blindly
            if not skip_wait:
                t_wait = time.monotonic()
                ok = wait_for_launch(yahoo, label, interval, stop=STOP)
                if not ok:
                    return  # stop requested
                if (time.monotonic() - t_wait) >= interval * 0.5 and not verify_instrument_isin(
                    client, ticker, isin, notify_fn=notify, notify_source="T212", verbose=False
                ):
                    return
            # Block in the strategy's self-healing loop. It returns only after an
            # unexpected stop, at which point verification and startup are retried.
            Strategy(
                client,
                ticker,
                StratParams.from_env(cfg),
                dry_run=strat_dry,
                state_dir=resolve_bot_state_dir("t212", dry_run=strat_dry),
                observe_only=observe_only,
            ).run(stop=STOP)
            return
        except Exception as e:  # noqa: BLE001 -- resilience: one asset cannot terminate the process
            log(f"  ! [{label}] cycle error ({e.__class__.__name__}: {e}) \u2014 retrying in 60s")
            STOP.wait(60)
    log(f"  \u23f9 [{label}] stopped")


def _build_t212_heartbeat_state(threads: list[threading.Thread]) -> tuple[list[str], list[str], dict]:
    """Return ``(alive_names, dead_names, status_dict)`` without masking dead asset threads behind alive siblings."""
    alive_names = [t.name for t in threads if t.is_alive()]
    dead_names = [t.name for t in threads if not t.is_alive()]
    status: dict = {"status": resolve_health_label(len(dead_names), len(threads))}
    if dead_names:
        status["dead_assets"] = dead_names
    return alive_names, dead_names, status


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified T212 bot: one process, multiple assets (t212_bot.conf).")
    ap.add_argument("--only", metavar="NAME", help="Run only the asset section with this name in t212_bot.conf")
    add_paper_skip_wait_cli_args(
        ap,
        paper_help="Force PAPER on all of them (a safe test)",
        skip_wait_help="Skip waiting for the launch",
    )
    ap.add_argument("--list", action="store_true", help="Show the assets and exit")
    args = parse_t212_cli_args(ap, _HERE)
    if not args.list:
        single_instance("t212_bot")   # one instance prevents duplicate trading

    cfg_dir = os.path.dirname(args.env_file) or _HERE
    load_t212_environment(args.env_file, config_file=t212_config_path(cfg_dir))
    assets = discover_assets(cfg_dir)
    if args.only:
        only_cf = args.only.strip().casefold()
        assets = [(n, c) for (n, c) in assets if n.casefold() == only_cf]
    else:
        assets, skipped_disabled = filter_enabled_assets(assets, workspace_dir=_ROOT_DIR)
        for skipped_name, skipped_ticker in skipped_disabled:
            log(f"  - [{skipped_name}] {skipped_ticker} disabled in instruments.conf -- skipping")
    if not assets:
        log(f"! no enabled equity profiles found in {t212_config_path(cfg_dir)}" + (f" for '{args.only}'" if args.only else ""))
        return 1

    if args.list:
        log(f"=== {len(assets)} assets ===")
        for n, c in assets:
            real = bool_env("STRAT_EXECUTE", False, env=c) and not args.paper
            on = bool_env("STRAT_ENABLED", False, env=c)
            log(f"  {n:<8} {optional_env('T212_TICKER', '?', env=c):<14} "
                f"{'STRAT' if on else 'OFF':<6} {'\u26a0 REAL' if real else 'PAPER'}")
        return 0

    client = build_t212_client_from_env(
        T212Client, t212_credentials, include_order_gap=True, lower_env=False
    )

    log(f"=== t212_bot: {len(assets)} assets in ONE process ({'PAPER forced' if args.paper else 'config'}) ===")
    client.list_instruments()  # warm the cache ONCE so threads avoid the expensive call
    STOP.clear()
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    threads = []
    for name, cfg in assets:
        if STOP.is_set():
            break
        if "STRAT_ENABLED" in cfg and not bool_env("STRAT_ENABLED", True, env=cfg):
            log(f"  ! [{name}] STRAT_ENABLED!=true -- skipping (t212_bot only runs strategies)")
            continue
        t = threading.Thread(target=run_asset, name=name, daemon=True,
                             args=(name, cfg, client, args.paper, args.skip_wait))
        t.start()
        threads.append(t)
        if STOP.wait(0.5):  # stagger startup to avoid simultaneous API calls
            break

    if not threads:
        log("  ! [t212_bot] no STRAT_ENABLED=true assets to run -- exiting cleanly")
        return 0

    exit_code = 0
    try:
        alive_names, prev_dead_names, hb_status = _build_t212_heartbeat_state(threads)
        touch_module_heartbeat("T212-bot", force=True, symbols=alive_names, status=hb_status)
        while not STOP.is_set() and any(t.is_alive() for t in threads):
            alive_names, dead_names, hb_status = _build_t212_heartbeat_state(threads)
            dead_changed = dead_names != prev_dead_names
            if dead_changed and dead_names:
                log(f"  ! [t212_bot] asset thread(s) exited unexpectedly: {', '.join(dead_names)}")
            touch_module_heartbeat("T212-bot", force=dead_changed, symbols=alive_names, status=hb_status)
            prev_dead_names = dead_names
            STOP.wait(1.0)
        if not STOP.is_set() and threads and not any(t.is_alive() for t in threads):
            alive_names, dead_names, hb_status = _build_t212_heartbeat_state(threads)
            log(f"  ! [t212_bot] all asset threads exited unexpectedly: {', '.join(dead_names)}")
            touch_module_heartbeat("T212-bot", force=True, symbols=alive_names, status=hb_status)
            exit_code = 1
    except KeyboardInterrupt:
        log("Shutdown requested (Ctrl+C)...")
        STOP.set()
    join_deadline = time.monotonic() + 2.5
    for t in threads:
        t.join(timeout=max(0.05, join_deadline - time.monotonic()))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
