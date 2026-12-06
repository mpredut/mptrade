#!/usr/bin/env python3
"""hl_bot.py -- base v2 spot_dca engine on Hyperliquid SPOT via HyperliquidProvider.

The SAME engine as kraken_bot (DCA + take profit + trailing + stop), with only the
venue changed. It trades only HYPE spot on HL. In provider-agnostic path B, the strategy
requires StrategyExecutor and HyperliquidProvider implements it.

  python3 hl_bot.py --paper   # PAPER validation without money
  python3 hl_bot.py           # REAL requires STRAT_EXECUTE=true + HL_LIVE_ORDERS=true;
                              # provider safety-gates real orders

CAUTION: base v2 SELLS into strength at +TP%. It uses the SAME HYPE spot balance as a
directional long, so do not run base v2 and long-hold over the same HYPE.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from botcore import (  # noqa: E402
    add_paper_skip_wait_cli_args,
    bool_env,
    create_env_cli_parser,
    load_cli_env_stack,
    load_env_stack,
    load_local_module,
    log,
    required_bool_env,
    required_env,
    single_instance,
)

_common_mod = load_local_module(_HERE, "common")
from cachepaths import resolve_venue_runtime_dir
from strategies.spot_engine import Strategy, StratParams
from providers.order_ohlc_utils import format_strategy_execution_mode
from providers.execution_audit import AuditedStrategyExecutor
from providers.hyperliquid_provider import HyperliquidProvider


def state_dir_for(dry_run: bool) -> str:
    """Isolate HL state under statedb/bots/hyperliquid and separate PAPER from LIVE."""
    base_dir = resolve_venue_runtime_dir("hyperliquid")
    state_dir = os.path.join(base_dir, ".paper_state") if dry_run else base_dir
    os.makedirs(state_dir, exist_ok=True)
    return state_dir


def main() -> int:
    # Load configuration before CLI defaults and PAPER/REAL calculation. `.env` wins
    # because load_dotenv does not override already defined variables.
    env_file = load_cli_env_stack(__file__, load_fn=load_env_stack, config_name="hl_bot.conf")
    # Fill shared notification/SMTP/global gaps from repository root without overwriting venue keys.
    load_env_stack()

    ap = create_env_cli_parser("base v2 (spot_dca) on Hyperliquid HYPE.", env_file)
    ap.add_argument("--token", default=None, help="Token to trade (defaults to HL_SPOT_TOKEN)")
    add_paper_skip_wait_cli_args(
        ap,
        paper_help="Force PAPER (no money)",
        include_skip_wait=False,
        test_strategy_metavar="TOKEN",
        test_strategy_help="Run strategy once on given token",
    )
    args = ap.parse_args()

    token = (args.test_strategy or args.token or required_env("HL_SPOT_TOKEN")).strip().upper()
    strategy_enabled = required_bool_env("STRAT_EXECUTE")
    required_bool_env("HL_LIVE_ORDERS")
    strat_dry = HyperliquidProvider.strategy_dry_run(args.paper, strategy_enabled)
    observe_only = bool_env("HL_BOT_OBSERVE_ONLY", False)
    if args.test_strategy:
        args.test_strategy = args.test_strategy.strip().upper()
    single_instance(f"hl_bot_{token}")   # one instance per token

    provider = AuditedStrategyExecutor(
        HyperliquidProvider(token=token), venue="Hyperliquid",
    )
    log("=== HL base v2 bot (spot_engine) ===")
    log(f"    token      : {token} (HYPE spot on Hyperliquid)")
    log(f"    execution  : {format_strategy_execution_mode(observe_only, strat_dry)}")
    log("    engine     : strategies.spot_engine (IDENTICAL to kraken_bot)")
    Strategy(
        provider, token, StratParams.from_env(), dry_run=strat_dry,
        state_dir=state_dir_for(strat_dry),
        notification_source="hyperliquid", venue_label="Hyperliquid",
        fee_note="fee HL spot base ~0.04% maker / ~0.07% taker per fill",
        observe_only=observe_only,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
