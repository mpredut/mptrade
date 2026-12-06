#!/usr/bin/env python3
"""Trading212 walk-forward baseline over the live engine and Yahoo OHLC.

The configuration comes straight from ``212trading/t212_bot.conf``. The runner
optimises no parameters and never contacts the Trading212 order API.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
T212_DIR = ROOT / "212trading"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from botcore import _parse_bool_flag, exact_nonneg_int, parse_ini_section, safe_pos_float  # noqa: E402
from state_io import atomic_write_json  # noqa: E402
from offline.backtests.datasets import (  # noqa: E402
    dataset_metadata,
    load_dataset,
    merge_datasets,
    save_dataset,
    validate_dataset,
)
from offline.backtests.evaluation import (  # noqa: E402
    add_walk_forward_cli_args,
    assess_decision_evidence,
    build_execution_model_from_args,
    evaluate_walk_forward,
    load_venue_replay_module,
    parse_cli_float,
    resolve_window_sizes,
    validate_bt_cli_token,
)

from providers.market_api import api as mkt  # noqa: E402

t212_replay = load_venue_replay_module("t212", "t212_wf_replay")
StratParams = t212_replay._strat.StratParams
_t212_md = t212_replay._md
parse_interval_minutes = _t212_md.parse_interval_minutes


def fetch_yahoo_candles(
    symbol: str,
    range_: str,
    interval: str,
    *,
    drop_incomplete: bool = True,
    **kwargs,
) -> list[dict]:
    """Fetch completed Yahoo OHLC records via archive-first ``MarketApi``."""
    return mkt.fetch_ohlc_candles(
        symbol,
        interval=interval,
        range_=range_,
        drop_incomplete=drop_incomplete,
        provider_name="t212",
        **kwargs,
    )


def periods_per_year(interval_minutes: int) -> float:
    return t212_replay.equity_periods_per_year(interval_minutes)


_validate_safe_token = validate_bt_cli_token


def fx_quote(currency: str) -> tuple[str, bool]:
    """Return the Yahoo symbol and whether the value must be inverted to USD per unit."""
    if currency is None or isinstance(currency, bool):
        raise ValueError("currency must be a non-empty string")
    raw_ccy = str(currency).strip()
    norm_ccy = raw_ccy.upper()
    if not norm_ccy:
        raise ValueError("currency must be a non-empty string")
    if norm_ccy == "USD":
        raise ValueError("USD does not require FX conversion")
    if raw_ccy in ("GBX", "GBp") or norm_ccy == "GBX":
        raise ValueError("GBX pence quotes require pence-to-GBP scaling before USD conversion")
    if norm_ccy == "RON":
        return "USDRON=X", True
    return f"{norm_ccy}USD=X", False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default_val, help_text in (
        ("--profile", "nvda", "section in 212trading/t212_bot.conf"),
        ("--range", "2y", "range Yahoo: 60d, 1y, 2y etc."),
        ("--interval", "1d", "interval Yahoo: 5m, 1h, 1d"),
    ):
        parser.add_argument(flag, default=default_val, help=help_text)
    parser.add_argument("--dataset", type=Path, help="a frozen CSV instead of Yahoo")
    parser.add_argument(
        "--seed-dataset", type=Path,
        help="frozen unit history plus the new Yahoo window (intraday accumulation)",
    )
    parser.add_argument(
        "--fx-to-usd", type=parse_cli_float,
        help="fixed FX override; by default the historical series is downloaded for non-USD",
    )
    parser.add_argument("--fx-dataset", type=Path, help="a frozen FX OHLC CSV")
    parser.add_argument("--fx-symbol", help="override Yahoo FX symbol, e.g. EURUSD=X")
    parser.add_argument("--fx-invert", action="store_true", help="invert the FX close")
    add_walk_forward_cli_args(
        parser,
        include_warmup=True,
        default_warmup=None,
        default_output_dir=ROOT / "offline/results/t212_walk_forward",
    )
    args = parser.parse_args(argv)

    try:
        profile_tok = _validate_safe_token(args.profile, "--profile")
        range_tok = _validate_safe_token(args.range, "--range")
        interval_tok = _validate_safe_token(args.interval, "--interval")
        interval_minutes = parse_interval_minutes(interval_tok)
        config_path = T212_DIR / "t212_bot.conf"
        if not config_path.exists():
            parser.error(f"non-existent T212 config: {config_path}")
        try:
            config = parse_ini_section(
                config_path,
                profile_tok,
                defaults_section="strategy_defaults",
                exclude_keys=frozenset({"enabled"}),
            )
        except KeyError:
            parser.error(f"non-existent profile {profile_tok!r} in {config_path}")
        params = StratParams.from_env(config)
        symbol = str(config.get("YAHOO_SYMBOL") or params.yahoo_sym or "").strip().upper()
        if not symbol:
            parser.error("the profile does not define YAHOO_SYMBOL")
        symbol = _validate_safe_token(symbol, "YAHOO_SYMBOL")
        if args.fx_symbol is not None:
            _validate_safe_token(args.fx_symbol, "--fx-symbol")
        if args.fx_to_usd is not None and args.fx_dataset is not None:
            parser.error("--fx-to-usd and --fx-dataset are alternatives")
        if args.dataset is not None and args.seed_dataset is not None:
            parser.error("--dataset and --seed-dataset are alternatives")
        if args.fx_to_usd is not None and safe_pos_float(args.fx_to_usd, default=None) is None:
            parser.error("--fx-to-usd must be positive")
        execution = build_execution_model_from_args(parser, args)
        needs_warmup = bool(
            params.dca_trend_gate_pct > 0
            or params.reentry_hybrid_enabled
            or params.sl_mhdsl_enabled
            or params.tp_mdhtp_enabled
        )
        raw_warmup = (12 if needs_warmup else 0) if args.warmup is None else args.warmup
        warmup = exact_nonneg_int(raw_warmup, default=None)
        if warmup is None:
            parser.error("--warmup cannot be negative")

        source = args.dataset.expanduser().resolve() if args.dataset else None
        seed_source = args.seed_dataset.expanduser().resolve() if args.seed_dataset else None
        if source:
            records = load_dataset(source)
            source_label = str(source)
        else:
            fetched = fetch_yahoo_candles(symbol, range_tok, interval_tok)
            records = merge_datasets(load_dataset(seed_source), fetched) if seed_source else fetched
            source_label = (
                f"Yahoo chart {range_tok}/{interval_tok} + seed {seed_source}"
                if seed_source else f"Yahoo chart {range_tok}/{interval_tok}"
            )
        records = validate_dataset(records)
        output_dir = args.output_dir.expanduser().resolve() / profile_tok

        fx_records = None
        fx_metadata = None
        fx_fixed = args.fx_to_usd
        fx_source = None
        fx_symbol = None
        fx_invert = False
        if params.currency == "USD":
            if args.fx_dataset or args.fx_symbol or args.fx_invert:
                parser.error("the historical FX options are not needed for a USD profile")
            fx_fixed = 1.0 if fx_fixed is None else fx_fixed
            usd_mode = "identity" if (args.fx_to_usd is None or fx_fixed == 1.0) else "fixed_override"
            fx_metadata = {"mode": usd_mode, "currency": "USD", "usd_per_unit": fx_fixed}
        elif fx_fixed is not None:
            fx_metadata = {
                "mode": "fixed_override", "currency": params.currency,
                "usd_per_unit": fx_fixed,
            }
        else:
            default_symbol, default_invert = fx_quote(params.currency)
            fx_symbol = _validate_safe_token((args.fx_symbol or default_symbol).upper(), "fx_symbol")
            fx_invert = args.fx_invert or (args.fx_symbol is None and default_invert)
            fx_source = args.fx_dataset.expanduser().resolve() if args.fx_dataset else None
            fx_records = (
                load_dataset(fx_source) if fx_source
                else fetch_yahoo_candles(fx_symbol, range_tok, interval_tok)
            )
            fx_records = validate_dataset(fx_records)
            fx_data = dataset_metadata(fx_records)
            fx_frozen = (
                output_dir / "datasets"
                / f"{fx_symbol.replace('=', '')}_{interval_tok}_{fx_data['sha256'][:12]}.csv"
            )
            save_dataset(fx_records, fx_frozen)
            fx_metadata = {
                "mode": "historical_asof", "currency": params.currency,
                "quote_symbol": fx_symbol, "invert": fx_invert,
                "source": str(fx_source) if fx_source else f"Yahoo chart {range_tok}/{interval_tok}",
                "frozen_file": str(fx_frozen), **fx_data,
            }
        train, validation, test, step = resolve_window_sizes(args, len(records))

        metadata = dataset_metadata(records)
        frozen_path = output_dir / "datasets" / f"{symbol}_{interval_tok}_{metadata['sha256'][:12]}.csv"
        save_dataset(records, frozen_path)
        adapter = t212_replay.make_t212_replay_adapter(
            params,
            bar_minutes=interval_minutes,
            fx_to_usd=fx_fixed,
            fx_records=fx_records,
            fx_invert=fx_invert,
            periods_per_year=periods_per_year(interval_minutes),
            execution=execution,
        )
        result = evaluate_walk_forward(
            records,
            adapter,
            train_size=train,
            validation_size=validation,
            test_size=test,
            step_size=step,
            warmup_bars=warmup,
            validate_contract=True,
        )
        evidence = assess_decision_evidence(records, result["aggregate_test"])

        generated_at = dt.datetime.now(tz=dt.timezone.utc)
        report = {
            "schema_version": 1,
            "generated_at_utc": generated_at.isoformat(),
            "purpose": "Trading212 live-engine fixed-config walk-forward baseline",
            "runtime": {
                "profile": profile_tok,
                "ticker": config.get("T212_TICKER"),
                "yahoo_symbol": symbol,
                "interval": interval_tok,
                "interval_minutes": interval_minutes,
                "execute_live": _parse_bool_flag(config.get("STRAT_EXECUTE"), False),
            },
            "strategy_params": dataclasses.asdict(params),
            "fee_pct_per_leg": params.fx_fee_pct,
            "fx_model": fx_metadata,
            "dataset": {
                "source": source_label,
                "frozen_file": str(frozen_path),
                **metadata,
            },
            "window_sizes": {
                "train": train, "validation": validation, "test": test, "step": step,
                "signal_warmup_bars": warmup,
            },
            "execution_model": {
                "decision": "live Strategy.step at close",
                "earliest_fill": "next bar",
                "orders": "limit fill against OHLC high/low",
                "fx_fee_pct_per_leg": params.fx_fee_pct,
                "calendar_periods_per_year": periods_per_year(interval_minutes),
                **dataclasses.asdict(execution),
            },
            "evidence_gate": evidence,
            **result,
        }
        stamp = generated_at.strftime("%Y%m%dT%H%M%SZ")
        report_path = output_dir / f"baseline_{symbol}_{stamp}.json"
        atomic_write_json(report_path, report, indent=2, ensure_ascii=True)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    aggregate = result["aggregate_test"]
    print(f"Baseline saved: {report_path}")
    print(
        f"{args.profile}/{symbol} | folds={aggregate['fold_count']} "
        f"mean={(aggregate.get('mean_return_pct') or 0.0):+.3f}% "
        f"worst={(aggregate.get('worst_return_pct') or 0.0):+.3f}% "
        f"worstDD={(aggregate.get('worst_max_drawdown_pct') or 0.0):.3f}% "
        f"cycles={aggregate['total_cycles']} fills={aggregate['total_fills']} "
        f"ambiguous={aggregate['total_ambiguous_bars']} "
        f"evidence={evidence['verdict']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
