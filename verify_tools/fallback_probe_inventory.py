"""Frozen inventory of the probes AGENTS.md forbids (Zero Static Fallbacks, Strict Acyclic Layering).

Three shapes are counted per production file:
- ``constant``: ``getattr(obj, "UPPER_NAME", default)`` or ``hasattr(obj, "UPPER_NAME")`` -- a constant
  read with a fallback instead of by direct attribute access on its canonical import;
- ``module``: ``getattr(x_mod, "name", default)`` or ``hasattr(x_mod, "name")`` -- a module handed in or
  loaded lazily and probed by name;
- ``mock``: the literal ``"_mock_name"`` -- production code asking whether it runs against a test double.

``FROZEN_PROBES`` holds what the code contained on 9 Dec 2026, when the rule was written down. A count may
only go down: ``audit_fallback_probes_ast`` (verify_tools/ssot_ast_audit.py) fails on a probe above the
frozen count and on a frozen count left above what the file now holds.
"""
from __future__ import annotations

import ast

PROBE_KINDS = ("constant", "module", "mock")
_MODULE_NAME_SUFFIXES = ("_mod", "_module")

FROZEN_PROBES: dict[str, dict[str, int]] = {
    "assetguardian.py": {"mock": 1},
    "binance_api/bapi_client.py": {"constant": 3},
    "cacheInterface.py": {"module": 6},
    "cacheManager.py": {"constant": 3},
    "cacheprice.py": {"constant": 4, "module": 3},
    "core/heartbeat_runtime.py": {"constant": 1, "module": 1},
    "core/time_market.py": {"constant": 1},
    "hyperliquid/shadow_longterm.py": {"module": 1},
    "instrument.py": {"mock": 2},
    "instrument_registry.py": {"module": 2},
    "intelligence/cli.py": {"mock": 1},
    "intelligence/external/collectors/base_collector.py": {"constant": 1},
    "intelligence/globaltelemetry_collector.py": {"constant": 2},
    "intelligence/internal/state/survival.py": {"module": 1},
    "intelligence/macro_sentiment_ssot.py": {"constant": 1},
    "intelligence/sentiment/collectors/macro_telemetry_collector.py": {"constant": 1, "module": 4},
    "intelligence/sentiment/collectors/portfolio_collector.py": {"constant": 2, "mock": 1},
    "intelligence/sentiment/llm_client.py": {"mock": 13},
    "intelligence/sentiment/llm_quota_router.py": {"constant": 1, "mock": 2},
    "kraken/kraken_client.py": {"constant": 1},
    "market_monitor/newcoinsdiscovery.py": {"constant": 8},
    "market_monitor/priceplatforms.py": {"constant": 4},
    "monitortrades.py": {"mock": 1},
    "notify_engine/ntfyapi.py": {"module": 2},
    "orchestratorOS/admin/agy_store_fix.py": {"constant": 1},
    "order_lifecycle.py": {"module": 2, "mock": 5},
    "order_retry.py": {"mock": 2},
    "providers/base.py": {"constant": 7},
    "providers/binance_provider.py": {"constant": 2, "module": 5},
    "providers/execution_audit.py": {"mock": 1},
    "providers/intent_execution.py": {"mock": 12},
    "providers/kraken_provider.py": {"constant": 1},
    "providers/market_api.py": {"constant": 12},
    "providers/order_id_context.py": {"constant": 3},
    "providers/order_ohlc_utils.py": {"module": 1, "mock": 1},
    "providers/price_poller.py": {"constant": 1},
    "providers/quantity.py": {"constant": 2, "mock": 2},
    "providers/ssot_bridge.py": {"module": 3, "mock": 2},
    "providers/venue_metadata.py": {"constant": 17},
    "strategies/state_store.py": {"constant": 1},
    "t212/t212_broker_lifecycle.py": {"mock": 2},
    "tradeall.py": {"constant": 2, "mock": 4},
    "trailing_core.py": {"constant": 1, "mock": 1},
}


def count_probes(tree: ast.AST) -> dict[str, int]:
    """Pure: the number of probes of each kind in one parsed module (kinds without any are left out)."""
    counts = dict.fromkeys(PROBE_KINDS, 0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "_mock_name":
            counts["mock"] += 1
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        probes_by_name = (node.func.id == "getattr" and len(node.args) == 3) or (
            node.func.id == "hasattr" and len(node.args) == 2
        )
        name = node.args[1] if probes_by_name else None
        if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
            continue
        if ast.unparse(node.args[0]).endswith(_MODULE_NAME_SUFFIXES):
            counts["module"] += 1
        elif name.value.isupper():
            counts["constant"] += 1
    return {kind: found for kind, found in counts.items() if found}
