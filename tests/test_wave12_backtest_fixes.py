"""Regression tests for Wave 12 backtesting, calibration, grid, and runner fixes."""

import argparse
import ast
import dataclasses
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

from offline.backtests.execution_calibration import calibrate_execution_events
from offline.research import chop_weight_backtest as chop_bt, compare_mhdsl_reentry_replay as cmp_mhdsl
from offline.research.kraken_continuous_grid import (
    fetch_data as kcg_fetch,
    grid as kcg_grid,
    grid2 as kcg_grid2,
    grid3 as kcg_grid3,
    report2 as kcg_report2,
    report3 as kcg_report3,
)
from offline.research.monitortrades_backtest import (
    run_replay_backtest as rrb,
    sweep_mt_models as smm,
)
from offline.runners import kraken_financial_benchmark as kfb
from state_io import atomic_write_jsonl, atomic_write_text, read_text_file
from strategies import spot_engine as strat

ROOT = Path(__file__).resolve().parents[1]

WAVE12_PY_FILES = (
    "offline/runners/kraken_financial_benchmark.py",
    "offline/backtests/execution_calibration.py",
    "offline/research/compare_mhdsl_reentry_replay.py",
    "offline/research/intelligence_backtest.py",
    "offline/research/chop_weight_backtest.py",
    "offline/research/kraken_continuous_grid/fetch_data.py",
    "offline/research/kraken_continuous_grid/grid2.py",
    "offline/research/kraken_continuous_grid/grid3.py",
    "offline/research/kraken_continuous_grid/report2.py",
    "offline/research/kraken_continuous_grid/report3.py",
    "offline/research/monitortrades_backtest/run_replay_backtest.py",
    "offline/research/monitortrades_backtest/sweep_mt_models.py",
    "offline/research/monitortrades_backtest/sweep_multiwindow_mt.py",
    "offline/research/verify_optimizations_parity.py",
    "tests/test_wave12_backtest_fixes.py",
)

WAVE12_SH_FILES = (
    "offline/runners/run_backtest_cycle.sh",
)


def test_wave12_ascii_ast_and_shell_hygiene() -> None:
    """Enforce 100% ASCII, zero raw float/int/open calls, and clean bash -n syntax."""
    for rel in WAVE12_PY_FILES:
        src = read_text_file(str(ROOT / rel))
        assert src.isascii(), f"Non-ASCII content in {rel}"
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"float", "int", "open"}, (
                    f"Forbidden raw {node.func.id}() in {rel}:{node.lineno}"
                )
    for sh_rel in WAVE12_SH_FILES:
        sh_path = ROOT / sh_rel
        sh_src = read_text_file(str(sh_path))
        assert sh_src.isascii(), f"Non-ASCII content in {sh_rel}"
        proc = subprocess.run(
            ["bash", "-n", str(sh_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for {sh_rel}: {proc.stderr}"


def test_kraken_financial_benchmark_scales_subbar_timeouts_and_validates_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_scenario_windows scales sub-bar timeouts via prepare_spot_interval_params; CLI rejects non-finite values."""
    captured: list[strat.StratParams] = []
    orig_make = kfb.kraken_replay.make_spot_replay_adapter

    def _spy_make(params, **kwargs):
        captured.append(params)
        return orig_make(params, **kwargs)

    monkeypatch.setattr(kfb.kraken_replay, "make_spot_replay_adapter", _spy_make)
    records = [
        {"timestamp": 1700000000 + i * 14400, "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0}
        for i in range(40)
    ]
    raw_params = dataclasses.replace(
        kcg_grid.LIVE,
        check_minutes=2.0,
        sl_trend_defer_max_sec=220.0,
        tp_stagnation_max_sec=1080.0,
    )
    central, _ = kfb.default_scenarios()
    windows = kfb._scenario_windows(
        records,
        raw_params,
        central,
        interval=240,
        train=10,
        validation=10,
        test=10,
        step=10,
        warmup=5,
    )
    assert len(windows) == 2
    assert len(captured) == 1
    assert captured[0].check_minutes == pytest.approx(240.0)
    assert captured[0].sl_trend_defer_max_sec == pytest.approx(220.0 * 120.0)
    assert captured[0].tp_stagnation_max_sec == pytest.approx(1080.0 * 120.0)

    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, default=Path("~/env"))
    parser.add_argument("--config-file", type=Path, default=Path("~/cfg"))
    kfb.add_financial_benchmark_common_args(parser)
    parser.add_argument("--verify", type=Path, default=Path("~/ver.json"))
    with pytest.raises(SystemExit):
        parser.parse_args(["--regime-threshold", "nan"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--train", "12.5"])
    parsed = parser.parse_args([])
    kfb.validate_financial_benchmark_args(
        parser, parsed, path_attrs=("env_file", "config_file", "verify")
    )
    assert parsed.verify.is_absolute()
    assert parsed.env_file.is_absolute()
    assert parsed.config_file.is_absolute()


def test_execution_calibration_missing_ts_partial_cost_and_false_cid() -> None:
    """Missing timestamps do not fabricate 0s latency, partial multi-leg cost/fee returns None, and False cid is invalid."""
    events = [
        # Intent 1: retry leg B missing cost -> avg_fill and fee_bps must be None (no fake -6000 bps slippage)
        {
            "ts": 100.0,
            "event": "submit_requested",
            "intent_id": "partial-cost",
            "venue": "kraken",
            "symbol": "HYPEUSD",
            "side": "BUY",
            "qty": 1.0,
            "price": 100.0,
            "market": False,
            "client_order_id": False,
        },
        {"ts": None, "event": "submit_accepted", "intent_id": "partial-cost", "order_id": "OA"},
        {
            "ts": 105.0,
            "event": "order_terminal_retry",
            "intent_id": "partial-cost",
            "order_id": "OA",
            "filled_qty": 0.4,
            "cost": 40.0,
            "fee": 0.04,
        },
        {"ts": 106.0, "event": "submit_accepted", "intent_id": "partial-cost", "order_id": "OB"},
        {
            "ts": 110.0,
            "event": "order_terminal",
            "intent_id": "partial-cost",
            "order_id": "OB",
            "filled_qty": 0.6,
            "cost": None,
            "fee": 0.06,
        },
        # Intent 2: first leg cancelled with 0 fill & None fee, second leg fully filled with known cost & fee
        {
            "ts": 200.0,
            "event": "submit_requested",
            "intent_id": "unfilled-leg-1",
            "venue": "kraken",
            "symbol": "HYPEUSD",
            "side": "BUY",
            "qty": 1.0,
            "price": 100.0,
            "market": False,
            "client_order_id": "a" * 32,
        },
        {"ts": 201.0, "event": "submit_accepted", "intent_id": "unfilled-leg-1", "order_id": "OC"},
        {
            "ts": 202.0,
            "event": "order_terminal_retry",
            "intent_id": "unfilled-leg-1",
            "order_id": "OC",
            "filled_qty": 0.0,
            "cost": 0.0,
            "fee": None,
        },
        {"ts": 203.0, "event": "submit_accepted", "intent_id": "unfilled-leg-1", "order_id": "OD"},
        {
            "ts": 205.0,
            "event": "order_terminal",
            "intent_id": "unfilled-leg-1",
            "order_id": "OD",
            "filled_qty": 1.0,
            "cost": 100.0,
            "fee": 0.26,
        },
    ]
    rep = calibrate_execution_events(events)
    by_intent = {o["intent_id"]: o for o in rep["orders"]}

    p_ord = by_intent["partial-cost"]
    assert p_ord["filled_qty"] == pytest.approx(1.0)
    assert p_ord["first_fill_latency_s"] is None
    assert p_ord["limit_fill_deviation_bps"] is None
    assert p_ord["fee_bps"] is None
    assert p_ord["client_order_id_valid"] is False

    u_ord = by_intent["unfilled-leg-1"]
    assert u_ord["filled_qty"] == pytest.approx(1.0)
    assert u_ord["limit_fill_deviation_bps"] == pytest.approx(0.0)
    assert u_ord["fee_bps"] == pytest.approx(26.0)
    assert u_ord["first_fill_latency_s"] == pytest.approx(4.0)

    cid_val = rep["client_order_id_validation"]
    assert cid_val["supported_accepted_orders"] == 2
    assert cid_val["with_client_order_id"] == 2
    assert cid_val["valid_client_order_ids"] == 1
    assert cid_val["invalid_client_order_ids"] == 1
    assert cid_val["missing_client_order_ids"] == 0


def test_compare_mhdsl_reentry_replay_scales_check_minutes_and_defer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """compare_mhdsl_reentry_replay scales check_minutes=2.0 -> 240.0 and sl_trend_defer_max_sec -> 43200s."""
    csv_p = tmp_path / "hype.csv"
    lines = ["timestamp,open,high,low,close"]
    for i in range(70):
        ts = 1700000000 + i * 14400
        lines.append(f"{ts},10.0,10.2,9.8,10.0")
    atomic_write_text(str(csv_p), "\n".join(lines) + "\n")

    seen_params: list[strat.StratParams] = []
    orig_replay = cmp_mhdsl.run_replay

    def _spy_replay(ohlc, params, **kwargs):
        seen_params.append(params)
        return orig_replay(ohlc, params, **kwargs)

    monkeypatch.setattr(cmp_mhdsl, "run_replay", _spy_replay)
    monkeypatch.setattr(cmp_mhdsl, "prewarm_trend_series", lambda *a, **kw: None)
    res = cmp_mhdsl.run_comparison(str(csv_p))
    assert len(res) == 4
    prop_runs = [p for p in seen_params if p.sl_mhdsl_enabled]
    assert len(prop_runs) == 4
    assert prop_runs[0].check_minutes == pytest.approx(240.0)
    assert prop_runs[0].sl_trend_defer_max_sec == pytest.approx(43200.0)


def test_grid_fetch_report2_and_report3_metadata_and_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fetch_data validates CSV bar count, report2 unions assets & dedups select/wave1, report3 filters stale specs."""
    bad_csv = tmp_path / "BAD_240m.csv"
    atomic_write_text(str(bad_csv), "timestamp,open,high,low,close\n" + ("not,a,valid,csv,row\n" * 80))
    assert kcg_fetch._has_usable_csv(str(bad_csv)) is False

    short_csv = tmp_path / "SHORT_240m.csv"
    short_lines = ["timestamp,open,high,low,close"] + [
        f"{1700000000 + i * 14400},10.0,10.5,9.5,10.1" for i in range(10)
    ]
    atomic_write_text(str(short_csv), "\n".join(short_lines) + "\n")
    assert kcg_fetch._has_usable_csv(str(short_csv)) is False

    good_csv = tmp_path / "GOOD_240m.csv"
    good_lines = ["timestamp,open,high,low,close"] + [
        f"{1700000000 + i * 14400},10.0,10.5,9.5,10.1" for i in range(50)
    ]
    atomic_write_text(str(good_csv), "\n".join(good_lines) + "\n")
    assert kcg_fetch._has_usable_csv(str(good_csv)) is True

    # report2: union of assets across wave1 and wave2 + deduplicated select & wave1 last-wins
    exp_dir = tmp_path / "exp2"
    exp_dir.mkdir()
    live_p, live_pk = kcg_grid2.ALL["live"]
    atomic_write_jsonl(
        str(exp_dir / "results.jsonl"),
        [
            {
                "asset": "BTC",
                "cfg": "live",
                "params_repr": repr(live_p),
                "peak": bool(live_pk),
                "full": {"ret": -99.0, "dd": 50.0},
                "w90": [[1.0, 2.0, 0.5, 1]],
            },
            {
                "asset": "BTC",
                "cfg": "live",
                "params_repr": repr(live_p),
                "peak": bool(live_pk),
                "full": {"ret": 12.0, "dd": 5.0},
                "w90": [[2.0, 2.0, 0.5, 1]],
            },
            {
                "asset": "ETH",
                "cfg": "live",
                "params_repr": repr(live_p),
                "peak": bool(live_pk),
                "full": {"ret": 8.0, "dd": 4.0},
                "w90": [[1.5, 2.0, 0.5, 1]],
            },
        ],
    )
    ov_p, ov_pk = kcg_grid2.ALL["ov500_t7"]
    atomic_write_jsonl(
        str(exp_dir / "results2.jsonl"),
        [
            # Partial wave2 config (only BTC, missing ETH) -> must NOT appear in complete summary table
            {
                "kind": "views",
                "fee": "std",
                "asset": "BTC",
                "cfg": "ov500_t7",
                "params_repr": repr(ov_p),
                "peak": bool(ov_pk),
                "full": {"ret": 20.0, "dd": 6.0},
                "w90": [[3.0, 2.0, 0.5, 1]],
            },
            # Duplicate select rows for BTC -> last wins, not summed twice
            {
                "kind": "select",
                "asset": "BTC",
                "steps": [{"t": 1, "pick": "live", "pick_ret": 100.0, "oos": {"live": 100.0}}],
            },
            {
                "kind": "select",
                "asset": "BTC",
                "steps": [{"t": 1, "pick": "live", "pick_ret": 5.0, "oos": {"live": 5.0}}],
            },
        ],
    )
    r2_lines = kcg_report2.generate_report(str(exp_dir))
    r2_text = "\n".join(r2_lines)
    assert "| live | std | 0/2 | +10.0 |" in r2_text
    assert "| ov500_t7 | std |" not in r2_text
    assert "| SELECTOR | +5.0 |" in r2_text

    # report3: rejects stale params_repr, never prints -1e300, and handles non-numeric per-asset cell
    exp3 = tmp_path / "exp3"
    exp3.mkdir()
    atomic_write_jsonl(
        str(exp3 / "results3.jsonl"),
        [
            {
                "asset": "BTC",
                "cfg": "live",
                "params_repr": repr(live_p),
                "peak": bool(live_pk),
                "0.26": {"ret": 15.0, "dd": 5.0, "refused": 0, "min_cash": 3500.0},
                "0.40": {"ret": 12.0, "dd": 6.0, "refused": 0, "min_cash": 3400.0},
            },
            {
                "asset": "BTC",
                "cfg": "sl0",
                "params_repr": "STALE_PARAMS_REPR",
                "peak": False,
                "0.26": {"ret": 99.0, "dd": 1.0, "refused": 0, "min_cash": 3900.0},
                "0.40": {"ret": 95.0, "dd": 1.0, "refused": 0, "min_cash": 3900.0},
            },
        ],
    )
    r3_lines = kcg_report3.generate_report(str(exp3))
    r3_text = "\n".join(r3_lines)
    assert "| live |" in r3_text
    assert "sl0" not in r3_text
    assert "-1e+300" not in r3_text and "-1e300" not in r3_text

    # grid3.task stamps metadata fields
    monkeypatch.setattr(
        kcg_grid,
        "load_asset",
        lambda _a: ([(1700000000 + i * 14400, 10.0, 10.2, 9.8, 10.0) for i in range(45)], [], []),
    )
    kcg_grid3._TASK3_CACHE.clear()
    g3_row = kcg_grid3.task(("SYNTH", "live"))
    assert g3_row["bars"] == 45
    assert g3_row["start_ts"] == 1700000000
    assert g3_row["params_repr"] == repr(live_p)
    assert g3_row["peak"] is bool(live_pk)


def test_run_backtest_cycle_invalid_mode_and_pilot_disabled(tmp_path: Path) -> None:
    """run_backtest_cycle.sh rejects unknown modes with exit 2 and exits 76 (nothing published) when PILOT_DISABLED=true."""
    script = ROOT / "offline" / "runners" / "run_backtest_cycle.sh"
    bad_proc = subprocess.run(
        ["bash", str(script), "bogus_mode"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2
    assert "invalid mode" in bad_proc.stderr

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "PILOT_DISABLED": "true",
        "BACKTEST_CYCLE_LOCK": str(tmp_path / "cycle.lock"),
    }
    disabled_proc = subprocess.run(
        ["bash", str(script), "local"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert disabled_proc.returncode == 76
    assert "PILOT_DISABLED" in disabled_proc.stdout


def test_run_backtest_cycle_remote_skips_apply_when_dev_publishes_nothing(tmp_path: Path) -> None:
    """A DEV cycle that exits 76 (PILOT_DISABLED, nothing published) must NOT trigger apply_proposals on PROD."""
    script = ROOT / "offline" / "runners" / "run_backtest_cycle.sh"
    stub_repo = tmp_path / "repo"
    runners = stub_repo / "offline" / "runners"
    runners.mkdir(parents=True)
    sync_stub = runners / "sync_cache_to.sh"
    sync_stub.write_text("#!/usr/bin/env bash\nexit \"${FAKE_SYNC_RC:-0}\"\n")
    sync_stub.chmod(0o755)
    marker = tmp_path / "apply_marker.txt"
    (runners / "apply_proposals.py").write_text(
        "import os\nfrom pathlib import Path\nPath(os.environ['APPLY_MARKER']).write_text('applied')\n"
    )
    profile = tmp_path / "dev_backtest.env"
    profile.write_text(
        "DEV_HOST=dev.invalid\nDEV_PORT=22\nDEV_USER=test\nDEV_PATH=/tmp/dev\n"
        "DEV_CODE_BRANCH=main\nBACKTEST_PROPOSALS_BRANCH=backtest-proposals\n"
    )
    ssh_bin = tmp_path / "bin"
    ssh_bin.mkdir()
    ssh_stub = ssh_bin / "ssh"
    ssh_stub.write_text("#!/usr/bin/env bash\nexit \"${FAKE_SSH_RC:-0}\"\n")
    ssh_stub.chmod(0o755)

    env = {
        "PATH": f"{ssh_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "BINANCE_REPO_ROOT": str(stub_repo),
        "DEV_BACKTEST_ENV": str(profile),
        "APPLY_MARKER": str(marker),
        "BACKTEST_CYCLE_LOCK": str(tmp_path / "cycle.lock"),
    }
    disabled = subprocess.run(
        ["bash", str(script), "remote"],
        capture_output=True, text=True, check=False,
        env={**env, "FAKE_SSH_RC": "76"},
    )
    assert disabled.returncode == 0, disabled.stderr
    assert "rc=76" in disabled.stdout
    assert not marker.exists(), "apply_proposals must be skipped when the DEV cycle published nothing"

    published = subprocess.run(
        ["bash", str(script), "remote"],
        capture_output=True, text=True, check=False,
        env={**env, "FAKE_SSH_RC": "0"},
    )
    assert published.returncode == 0, published.stderr
    assert marker.exists(), "apply_proposals must run after a successful DEV cycle"

    marker.unlink()
    sync_busy = subprocess.run(
        ["bash", str(script), "remote"],
        capture_output=True, text=True, check=False,
        env={**env, "FAKE_SYNC_RC": "75", "FAKE_SSH_RC": "0"},
    )
    assert sync_busy.returncode == 0, sync_busy.stderr
    assert "rc=75" in sync_busy.stdout
    assert not marker.exists(), "a skipped (in-progress) DEV sync must skip the whole cycle, not backtest stale data"


def test_sync_cache_to_dev_lock_skip_signals_rc75(tmp_path: Path) -> None:
    """A held DEV sync lock exits 75 (explicit no-op) instead of silent success, so consumers can skip stale-data work."""
    script = ROOT / "offline" / "runners" / "sync_cache_to.sh"
    lock_file = tmp_path / "held_sync.lock"
    proc = subprocess.run(
        [
            "bash",
            "-c",
            'exec 8>"$1"; flock -x 8; SYNC_CACHE_DEV_LOCK="$1" SYNC_CACHE_DEV_LOCK_WAIT=1 bash "$2" dev',
            "_",
            str(lock_file),
            str(script),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 75
    assert "skipping" in proc.stdout


def test_apply_code_patch_safely_is_idempotent_for_additive_patches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An additive self-heal patch (replace_block contains search_block) must not be inserted twice on re-proposal."""
    from orchestratorOS.lib import technical_repair_ssot as trs

    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "victim.py"
    target.write_text("def f():\n    return 1\n")
    monkeypatch.setattr(
        trs.subprocess, "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    search = "    return 1\n"
    replace = "    return 1\n    # guard\n"
    assert trs.apply_code_patch_safely("victim.py", search, replace, "add guard", str(ws)) is True
    first = target.read_text()
    assert first.count("# guard") == 1
    assert trs.apply_code_patch_safely("victim.py", search, replace, "add guard", str(ws)) is False
    assert target.read_text() == first


def test_apply_code_patch_safely_rebases_on_behind_origin_and_alerts_on_git_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Self-heal auto-rebases & pushes when origin/main moved, rolls back on commit/rebase errors, and alerts on any git failure."""
    from orchestratorOS.lib import technical_repair_ssot as trs

    real_subproc_run = subprocess.run

    def _init_repo(name: str) -> tuple[Path, Path, Path]:
        bare = tmp_path / f"{name}_origin.git"
        ws = tmp_path / f"{name}_ws"
        peer = tmp_path / f"{name}_peer"
        real_subproc_run(["git", "init", "--bare", "-q", "-b", "main", str(bare)], check=True)
        real_subproc_run(["git", "init", "-q", "-b", "main", str(ws)], check=True)
        real_subproc_run(["git", "config", "user.email", "bot@example.com"], cwd=ws, check=True)
        real_subproc_run(["git", "config", "user.name", "Bot"], cwd=ws, check=True)
        (ws / "victim.py").write_text("VALUE = 1\n", encoding="utf-8")
        (ws / "other.py").write_text("OTHER = 1\n", encoding="utf-8")
        real_subproc_run(["git", "add", "."], cwd=ws, check=True)
        real_subproc_run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
        real_subproc_run(["git", "remote", "add", "origin", str(bare)], cwd=ws, check=True)
        real_subproc_run(["git", "push", "-q", "-u", "origin", "main"], cwd=ws, check=True)
        real_subproc_run(["git", "clone", "-q", str(bare), str(peer)], check=True)
        real_subproc_run(["git", "config", "user.email", "dev@example.com"], cwd=peer, check=True)
        real_subproc_run(["git", "config", "user.name", "Dev"], cwd=peer, check=True)
        return bare, ws, peer

    def _run_with_fake_pytest(cmd, *args, **kwargs):
        if cmd and "pytest" in str(cmd[0]):
            return subprocess.CompletedProcess(cmd, 0, "1 passed\n", "")
        return real_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(trs.subprocess, "run", _run_with_fake_pytest)

    # 1. Behind origin/main on a different file -> initial push rejected -> auto-fetch + rebase + re-test + push succeeds!
    bare1, ws1, peer1 = _init_repo("rebase_ok")
    (peer1 / "other.py").write_text("OTHER = 2\n", encoding="utf-8")
    real_subproc_run(["git", "commit", "-q", "-am", "dev update other"], cwd=peer1, check=True)
    real_subproc_run(["git", "push", "-q", "origin", "main"], cwd=peer1, check=True)
    alerts1: list[tuple[str, str]] = []
    assert trs.apply_code_patch_safely(
        "victim.py", "VALUE = 1", "VALUE = 2", "fix value", str(ws1), notify_error_fn=lambda t, b: alerts1.append((t, b))
    ) is True
    assert alerts1 == []
    # Verify origin/main now holds BOTH commits (rebased cleanly)
    remote_log = real_subproc_run(["git", "--git-dir", str(bare1), "log", "--oneline", "main"], capture_output=True, text=True, check=True).stdout
    assert "[AI-SUPERVISOR] Autonomous self-heal: fix value" in remote_log
    assert "dev update other" in remote_log

    # 2. git commit rejected by pre-commit hook -> rolls back file (clean tree), alerts error, returns False
    _, ws2, _ = _init_repo("hook_fail")
    hook_path = ws2 / ".git" / "hooks" / "pre-commit"
    hook_path.write_text("#!/bin/sh\necho 'AST hygiene blocked' >&2\nexit 1\n", encoding="utf-8")
    hook_path.chmod(0o755)
    alerts2: list[tuple[str, str]] = []
    assert trs.apply_code_patch_safely(
        "victim.py", "VALUE = 1", "VALUE = 99", "bad ast", str(ws2), notify_error_fn=lambda t, b: alerts2.append((t, b))
    ) is False
    assert (ws2 / "victim.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert real_subproc_run(["git", "status", "--porcelain"], cwd=ws2, capture_output=True, text=True, check=True).stdout.strip() == ""
    assert len(alerts2) == 1 and "git commit" in alerts2[0][0] and "AST hygiene blocked" in alerts2[0][1]

    # 3. Rebase conflict with newer origin/main -> aborts rebase, resets to pre-commit HEAD (not diverged), alerts error, returns False
    _, ws3, peer3 = _init_repo("rebase_conflict")
    pre_sha3 = real_subproc_run(["git", "rev-parse", "HEAD"], cwd=ws3, capture_output=True, text=True, check=True).stdout.strip()
    (peer3 / "victim.py").write_text("VALUE = 777\n", encoding="utf-8")
    real_subproc_run(["git", "commit", "-q", "-am", "dev fix same line"], cwd=peer3, check=True)
    real_subproc_run(["git", "push", "-q", "origin", "main"], cwd=peer3, check=True)
    alerts3: list[tuple[str, str]] = []
    assert trs.apply_code_patch_safely(
        "victim.py", "VALUE = 1", "VALUE = 2", "conflicting fix", str(ws3), notify_error_fn=lambda t, b: alerts3.append((t, b))
    ) is False
    post_sha3 = real_subproc_run(["git", "rev-parse", "HEAD"], cwd=ws3, capture_output=True, text=True, check=True).stdout.strip()
    assert post_sha3 == pre_sha3
    assert real_subproc_run(["git", "status", "--porcelain"], cwd=ws3, capture_output=True, text=True, check=True).stdout.strip() == ""
    assert len(alerts3) == 1 and "rebase conflict" in alerts3[0][0]

    # 4. Persistent push failure (broken remote) -> keeps verified local commit AND sends urgent error alert
    _, ws4, _ = _init_repo("push_fail")
    real_subproc_run(["git", "remote", "set-url", "origin", str(tmp_path / "missing_remote.git")], cwd=ws4, check=True)
    alerts4: list[tuple[str, str]] = []
    assert trs.apply_code_patch_safely(
        "victim.py", "VALUE = 1", "VALUE = 3", "offline push", str(ws4), notify_error_fn=lambda t, b: alerts4.append((t, b))
    ) is True
    assert (ws4 / "victim.py").read_text(encoding="utf-8") == "VALUE = 3\n"
    assert len(alerts4) == 1 and "git push" in alerts4[0][0]


def test_monitortrades_npz_validation_worker_cap_and_chop_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """load_fresh_365_npz_arrays filters non-finite/non-positive rows; worker cap honors low RAM; chop CLI rejects floats."""
    npz_file = tmp_path / "cache_365_price_TESTSYM.npz"
    np.savez(
        npz_file,
        ts=np.array([1000.0, math.nan, 1002.0, 1003.0], dtype=np.float64),
        px=np.array([50.0, 51.0, 0.0, 52.5], dtype=np.float64),
    )
    monkeypatch.setattr(smm, "cache_path", lambda name: str(tmp_path / name))
    loaded = smm.load_fresh_365_npz_arrays("TESTSYM")
    assert loaded is not None
    ts_arr, px_arr = loaded
    assert ts_arr.tolist() == [1000.0, 1003.0]
    assert px_arr.tolist() == [50.0, 52.5]

    # 2D corrupt npz returns None cleanly
    bad_npz = tmp_path / "cache_365_price_BAD2D.npz"
    np.savez(bad_npz, ts=np.zeros((2, 2)), px=np.ones((2, 2)))
    assert smm.load_fresh_365_npz_arrays("BAD2D") is None

    # print_mt_buy_hold_footer handles None / non-numeric entries and negative col_width
    smm.print_mt_buy_hold_footer(["BTCUSDC"], {"BTCUSDC": None}, "hdr", col_width=0)
    out = capsys.readouterr().out
    assert "+0.00" in out

    # Low-RAM worker cap in run_replay_backtest
    monkeypatch.delenv("WORKERS", raising=False)
    monkeypatch.setattr(rrb.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(rrb, "read_text_file", lambda *_a, **_kw: "MemTotal:        3959808 kB\n")
    assert rrb._resolve_replay_worker_cap(False) == 2

    # parse_cli_int used in chop_weight_backtest rejects float string
    with pytest.raises(argparse.ArgumentTypeError):
        chop_bt.parse_cli_int("15.5")
