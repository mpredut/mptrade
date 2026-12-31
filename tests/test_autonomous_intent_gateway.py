"""Unit tests for AutonomousIntentGateway in orchestratorTrade."""
from datetime import datetime, timezone
import json
import math
import os
import shutil
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from botcore import clean_scale
from intelligence.sentiment.collectors.portfolio_collector import (
    harvest_bot_runtime_states,
    harvest_tradable_positions_and_orders,
)
from intelligence.sentiment.evaluators.price_series_evaluator import apply_short_trend_item
from intelligence.sentiment.guards.high_stake_guard import collect_pretrade_telemetry
import order_retry
from orchestratorOS.agy.topics import condense_decision, topic_spec
from tests.conftest import patched_profit_gate
from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
from orchestratorOS.supervisor.autonomous_ai_reconciler import (
    AutonomousAIReconciler,
    TelemetrySensorSnapshot,
)
from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
from orchestratorTrade.autonomous_intent_gateway import (
    AUTONOMOUS_BYPASS_GUARDS,
    AutonomousIntentGateway,
)
from providers import order_id_context as rc
from providers.execution_audit import (
    _resolve_intent_execution_details,
    build_last_cycle_execution_status,
    cancel_existing_ai_open_orders,
    collect_known_ai_order_ids,
    durable_intents_lock,
    execute_enforce_intent_order,
    extract_intent_notional,
    find_duplicate_ai_open_limit_order,
    intent_venue_client_order_ids,
    load_durable_intents_state,
    normalize_trading_decisions,
    reconcile_intents_from_execution_audit,
    save_durable_intents_state,
    summarize_recent_ai_intents,
    upsert_durable_intent,
)
from providers.hyperliquid_provider import HyperliquidProvider
from providers.kraken_provider import KrakenProvider
from providers.order_id_context import REPRICEABLE_BOTS, resolve_order_owner
from providers.order_ohlc_utils import normalize_open_order


@pytest.fixture
def temp_workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    cache = ws / "cachedb"
    cache.mkdir(parents=True, exist_ok=True)

    # Write a test order_guard.conf
    conf_path = ws / "order_guard.conf"
    with open(conf_path, "w", encoding="utf-8") as f:
        f.write("autonomous_trading_mode = shadow\n")
        f.write("autonomous_trading_max_notional_usd = 2000.0\n")
        f.write("autonomous_trading_min_notional_usd = 10.0\n")
        f.write("autonomous_trading_min_confidence = 0.85\n")
        f.write("autonomous_trading_notify = 1\n")

    return str(ws), str(cache)


def test_gateway_initialization(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb")
    assert gw.mode == "shadow"
    assert gw.max_notional_usd == 2000.0
    assert gw.min_notional_usd == 10.0
    assert gw.min_confidence == 0.85
    assert gw.notify_enabled is True
    assert gw.load_all_intents() == []


def test_gateway_fails_fast_without_usd_config_keys(tmp_path):
    ws = tmp_path / "legacy_ws"
    ws.mkdir()
    legacy_conf = ws / "order_guard.conf"
    legacy_conf.write_text(
        "autonomous_trading_mode = shadow\n"
        "autonomous_trading_max_notional_eur = 500.0\n"
        "autonomous_trading_min_notional_eur = 10.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 1\n",
        encoding="utf-8",
    )
    with patch(
        "orchestratorTrade.autonomous_intent_gateway.load_key_value_conf",
        return_value={
            "autonomous_trading_mode": "shadow",
            "autonomous_trading_max_notional_eur": "500.0",
            "autonomous_trading_min_confidence": "0.85",
            "autonomous_trading_notify": "1",
        },
    ):
        with pytest.raises(KeyError, match="autonomous_trading_min_notional_usd"):
            AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb")


def test_intent_persistence(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb")

    intents = [
        {
            "intent_id": "test_1",
            "timestamp": time.time(),
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.90,
            "suggested_notional_usd": 500.0,
            "status": "PENDING",
            "thesis": "High breadth",
        }
    ]
    ok = gw.save_all_intents(intents)
    assert ok is True

    loaded = gw.load_all_intents()
    assert len(loaded) == 1
    assert loaded[0]["intent_id"] == "test_1"
    assert loaded[0]["symbol"] == "BTCUSDC"


def test_process_intent_low_confidence_rejected(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb")

    intent = {
        "intent_id": "low_conf_1",
        "decision": "BUY",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "confidence": 0.70,  # Below 0.85
        "suggested_notional_usd": 200.0,
        "status": "PENDING",
    }
    processed = gw.process_intent(intent)
    assert processed["status"] == "REJECTED_LOW_CONFIDENCE"
    assert len(processed.get("history", [])) == 1


def test_process_intent_unknown_instrument_rejected(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb")

    intent = {
        "intent_id": "unknown_inst_1",
        "decision": "BUY",
        "symbol": "XYZNONEXISTENT",
        "venue": "binance",
        "confidence": 0.90,
        "suggested_notional_usd": 100.0,
        "status": "PENDING",
    }
    processed = gw.process_intent(intent, instruments_map={})
    assert processed["status"] == "REJECTED_UNKNOWN_INSTRUMENT"


def _make_mock_inst(
    symbol="BTCUSDC",
    *,
    base="BTC",
    quote="USDC",
    venue="binance",
    price=80000.0,
    free_balance=None,
    enabled=True,
    place_return=None,
):
    inst = MagicMock()
    inst.enabled = enabled
    inst.symbol = symbol
    inst.base = base
    inst.quote = quote
    inst.provider_name = venue
    inst._provider.name = venue
    inst._provider.get_current_price.return_value = price
    if free_balance is not None:
        inst._provider.free_balance.return_value = free_balance
    if place_return is not None:
        inst.place.return_value = place_return
    inst.profit_qty_cap.return_value = None  # the profit gate passes the whole quantity
    inst.open_lots.return_value = []
    return inst


def test_process_intent_shadow_mode_observation(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="shadow", max_notional_usd=2000.0)

    mock_inst = _make_mock_inst()

    intent = {
        "intent_id": "shadow_buy_1",
        "decision": "BUY",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "confidence": 0.92,
        "suggested_notional_usd": 2500.0,  # Capped at 2000.0 USD
        "status": "PENDING",
        "thesis": "Bull breakout with positive macro sentiment",
    }

    with patch("order_guard.daily_limit_guard", return_value=(True, None)), \
         patch.object(gw, "_dispatch_notify", return_value=True) as mock_notify:
        processed = gw.process_intent(intent, instruments_map={"BTC": mock_inst})

    mock_inst.place.assert_not_called()
    assert processed["status"] == "OBSERVED_SHADOW"
    assert processed["history"][-1]["notional_usd"] == 2000.0
    mock_notify.assert_called_once()
    assert "BTCUSDC" in mock_notify.call_args[1]["symbol"]
    assert mock_notify.call_args[1]["title"] == "SHADOW BUY BTC@80064.00 ~2000 $~ [binance:auto_cryptotrade_executor]"


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_process_intent_symmetric_buy_and_sell_bypass_all_profit_guards(temp_workspace, side):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    mock_inst = _make_mock_inst(
        price=79500.0,
        free_balance=2500.0 if side == "BUY" else 0.08,
        place_return={"orderId": f"ord_{side}", "status": "FILLED"},
    )

    intent = {
        "id": f"intent_sym_{side.lower()}",
        "decision": side,
        "symbol": "BTCUSDC",
        "venue": "binance",
        "confidence": 0.93,
        "suggested_notional_usd": 1200.0,
        "status": "PENDING",
        "thesis": f"Symmetric {side} decision including protective de-risking below entry",
    }

    #Neither profit_guard nor daily_limit_guard may ever block autonomous AI orders on BUY or SELL.
    with patched_profit_gate(side_effect=AssertionError("the profit guard must not be called")), \
         patch("order_guard.daily_limit_guard", side_effect=AssertionError("daily_limit_guard must not be called")), \
         patch.object(gw, "_dispatch_notify", return_value=True) as mock_notify:
        processed = gw.process_intent(intent, instruments_map={"BTC": mock_inst})

    assert processed["status"] == "EXECUTED"
    assert processed["execution_payload"]["orderId"] == f"ord_{side}"
    mock_inst.place.assert_called_once()
    kwargs = mock_inst.place.call_args.kwargs
    assert kwargs["side"] == side
    assert kwargs["market"] is False
    assert kwargs["smart"] is False
    expected_px = round(79500.0 * (1.0008 if side == "BUY" else 0.9992), 8)
    assert kwargs["price"] == pytest.approx(expected_px)
    assert kwargs["post_only"] is False
    assert processed["order_type"] == "LIMIT"
    assert processed["limit_price"] == pytest.approx(expected_px)
    assert "force" not in kwargs
    assert "is_market" not in kwargs
    assert kwargs["enforce_business_minimum"] is False
    assert kwargs["wait_for_trend"] is False
    assert kwargs["regime_context"] is None
    assert kwargs["intent_id"] == f"intent_sym_{side.lower()}"
    assert kwargs["client_order_id"] == f"AI_intent_sym_{side.lower()}"
    assert kwargs["bypass_guards"] == AUTONOMOUS_BYPASS_GUARDS
    assert {"all", "daily_limit", "profit_guard", "trend", "qlimit", "intelligence", "llm"} <= set(kwargs["bypass_guards"])
    assert mock_notify.call_args[1]["title"] == f"FILLED {side} BTC@{expected_px:.2f} ~1200 $~ [binance:auto_cryptotrade_executor]"


def test_process_intent_clamps_to_available_wallet_balance_and_blocks_zero_balance(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    # 1. SELL $2000 on ARBUSDC when wallet holds 600 ARB @ $0.20 ($120) -> smoothly clamps to $120
    mock_arb = _make_mock_inst(
        "ARBUSDC",
        base="ARB",
        quote="USDC",
        price=0.20,
        free_balance=600.0,
        place_return={"orderId": "arb_sell_1"},
    )

    sell_intent = {
        "intent_id": "clamp_sell_1",
        "decision": "SELL",
        "symbol": "ARBUSDC",
        "venue": "binance",
        "confidence": 0.91,
        "suggested_notional_usd": 2000.0,
        "status": "PENDING",
    }
    with patch("order_guard.daily_limit_guard", return_value=(True, None)), \
         patch.object(gw, "_dispatch_notify", return_value=True):
        res_sell = gw.process_intent(sell_intent, instruments_map={"ARB": mock_arb})

    assert res_sell["status"] == "EXECUTED"
    assert mock_arb.place.call_args.kwargs["qty"] == pytest.approx(600.0)
    assert res_sell["history"][-1]["notional_usd"] == pytest.approx(600.0 * round(0.20 * 0.9992, 8))

    # 2. BUY on Kraken HYPEUSD when free USD balance is $0.00 -> blocked cleanly before placement
    mock_krk = _make_mock_inst(
        "HYPEUSD",
        base="HYPE",
        quote="USD",
        venue="kraken",
        price=75.0,
        free_balance=0.0,
    )

    buy_zero = {
        "intent_id": "zero_usd_buy",
        "decision": "BUY",
        "symbol": "HYPEUSD",
        "venue": "kraken",
        "confidence": 0.92,
        "suggested_notional_usd": 500.0,
        "status": "PENDING",
    }
    with patch.object(gw, "_dispatch_notify", return_value=True):
        res_zero = gw.process_intent(buy_zero, instruments_map={"KRAKEN_HYPE": mock_krk})

    assert res_zero["status"] == "BLOCKED_BY_GUARD"
    assert "Insufficient free USD balance" in res_zero["history"][-1]["guard_reason"]
    mock_krk.place.assert_not_called()


def test_multi_tranche_same_side_scaling_has_zero_dedup_lock_and_previous_recovery(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    mock_inst = _make_mock_inst(
        free_balance=0.09,  # $7,200 USD BTC position
        place_return={"orderId": "tranche_ok"},
    )

    sell_dec = {
        "decision": "SELL",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "confidence": 0.92,
        "suggested_notional_usd": 2000.0,
        "thesis": "Protective multi-tranche trim",
    }

    with patch.object(gw, "_dispatch_notify", return_value=True):
        first = gw.submit(sell_dec, source="auto_trade_executor", max_mode="enforce", instruments_map={"BTC": mock_inst})
        second = gw.submit(sell_dec, source="auto_trade_executor", max_mode="enforce", instruments_map={"BTC": mock_inst})
        assert first["status"] == "EXECUTED"
        assert second["status"] == "EXECUTED"
        assert second["intent_id"] != first["intent_id"]
        assert mock_inst.place.call_count == 2
        cid_1 = mock_inst.place.call_args_list[0].kwargs["client_order_id"]
        cid_2 = mock_inst.place.call_args_list[1].kwargs["client_order_id"]
        assert cid_1.startswith("AI_") and cid_2.startswith("AI_")
        assert cid_1 != cid_2

    # Verify .previous crash recovery on corrupted primary intents file
    shutil.copyfile(gw.intents_file, f"{gw.intents_file}.previous")
    with open(gw.intents_file, "w", encoding="utf-8") as f:
        f.write("{corrupted_json")
    recovered = gw.load_all_intents()
    assert len(recovered) == 2
    assert recovered[-1]["intent_id"] == second["intent_id"]


def test_process_all_pending_lifecycle(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="shadow")

    intents = [
        {
            "intent_id": "intent_old",
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.90,
            "status": "EXECUTED",
        },
        {
            "intent_id": "intent_pending",
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.91,
            "suggested_notional_usd": 450.0,
            "status": "PENDING",
        },
    ]
    gw.save_all_intents(intents)

    mock_inst = _make_mock_inst()

    with patch("instrument.load_instruments", return_value={"BTC": mock_inst}), \
         patch("order_guard.daily_limit_guard", return_value=(True, None)), \
         patch.object(gw, "_dispatch_notify", return_value=True):
        processed = gw.process_all_pending()

    assert len(processed) == 1
    assert processed[0]["intent_id"] == "intent_pending"
    assert processed[0]["status"] == "OBSERVED_SHADOW"

    reloaded = gw.load_all_intents()
    assert len(reloaded) == 2
    assert reloaded[0]["status"] == "EXECUTED"
    assert reloaded[1]["status"] == "OBSERVED_SHADOW"


def test_resolve_instrument_strict_venue_isolation_and_disabled_filtering(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb")

    mock_binance = _make_mock_inst("BTCUSDC", venue="binance")
    mock_kraken = _make_mock_inst("ETHUSD", base="ETH", quote="USD", venue="kraken")
    mock_disabled = _make_mock_inst("HYPEUSDC", base="HYPE", venue="hyperliquid", enabled=False)

    inst_map = {
        "BTC_BINANCE": mock_binance,
        "ETH_KRAKEN": mock_kraken,
        "HL_DISABLED": mock_disabled,
    }

    assert gw.resolve_instrument("BTCUSDC", venue="kraken", instruments_map=inst_map) is None
    assert gw.resolve_instrument("BTCUSDC", venue="binance", instruments_map=inst_map) is mock_binance
    assert gw.resolve_instrument("HYPEUSDC", venue="hyperliquid", instruments_map=inst_map) is None


def test_load_tradable_instruments_includes_kraken_cache_pairs(temp_workspace):
    ws, _ = temp_workspace
    krk_dir = os.path.join(ws, "kraken")
    os.makedirs(krk_dir, exist_ok=True)
    with open(os.path.join(krk_dir, "kraken_bot.conf"), "w", encoding="utf-8") as f:
        f.write("KRAKEN_CACHE_PAIRS=HYPEUSD,TAOUSD,ADAUSD\n")

    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb")
    mock_btc = MagicMock(enabled=True, symbol="BTCUSDC", provider_name="binance")
    mock_hype = MagicMock(enabled=True, symbol="HYPEUSD", provider_name="kraken")
    mock_hl = MagicMock(enabled=False, symbol="HYPEUSDC", provider_name="hyperliquid")

    with patch(
        "instrument.load_instruments",
        return_value={"BINANCE_BTC": mock_btc, "KRAKEN_HYPE": mock_hype, "HL_HYPE": mock_hl},
    ):
        tradable = gw.load_tradable_instruments()

    assert "BINANCE_BTC" in tradable
    assert "KRAKEN_HYPE" in tradable
    assert "HL_HYPE" not in tradable
    assert "KRAKEN_TAO" in tradable and tradable["KRAKEN_TAO"].symbol == "TAOUSD"
    assert "KRAKEN_ADA" in tradable and tradable["KRAKEN_ADA"].symbol == "ADAUSD"


def test_process_intent_mode_off_rejected(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="off")

    mock_inst = _make_mock_inst()

    intent = {
        "intent_id": "mode_off_1",
        "decision": "BUY",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "confidence": 0.95,
        "suggested_notional_usd": 200.0,
        "status": "PENDING",
    }

    with patch("order_guard.daily_limit_guard", return_value=(True, None)):
        processed = gw.process_intent(intent, instruments_map={"BTC": mock_inst})

    assert processed["status"] == "REJECTED_GATEWAY_DISABLED"
    mock_inst.place.assert_not_called()


def test_submit_is_the_single_validated_entry_point(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    seen_modes = []

    def fake_process(intent, instruments_map=None, mode=None):
        seen_modes.append(mode)
        intent["status"] = "OBSERVED_SHADOW" if mode == "shadow" else "EXECUTED"
        return intent

    gw.process_intent = fake_process
    assert gw.submit({"decision": "HOLD", "confidence": 0.99}, source="t", max_mode="enforce") is None
    assert gw.submit({"decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "confidence": 0.5},
                     source="t", max_mode="enforce") is None
    assert gw.submit({"decision": "BUY", "symbol": "TAOUSDC", "confidence": 0.95}, source="t",
                     max_mode="enforce") is None   # venue is mandatory

    buy = {"decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "confidence": 0.95,
           "suggested_notional_usd": 9999.0}
    first = gw.submit(buy, source="auto_trade_executor", max_mode="shadow")
    assert seen_modes == ["shadow"]                      # producer mode bounds an enforce gateway
    assert first["status"] == "OBSERVED_SHADOW" and first["created_by"] == "auto_trade_executor"
    assert first["suggested_notional_usd"] == gw.max_notional_usd   # clamped to 2000.0 USD

    second = gw.submit(buy, source="auto_trade_executor", max_mode="enforce")
    assert second["intent_id"] != first["intent_id"] and seen_modes == ["shadow", "enforce"]
    assert len(gw.load_all_intents()) == 2

    sell = gw.submit(dict(buy, decision="SELL"), source="auto_trade_executor", max_mode="enforce")
    assert sell["status"] == "EXECUTED" and seen_modes == ["shadow", "enforce", "enforce"]


def test_reconcile_failed_intent_from_execution_audit_and_capture_outcome_reason(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    mock_inst = _make_mock_inst("TAOUSDC", base="TAO", quote="USDC", price=251.0, free_balance=4.70)

    def place_deferred(**kwargs):
        ctx = kwargs.get("_outcome_context")
        if isinstance(ctx, dict):
            ctx["category"] = "deferred"
            ctx["reason"] = "retry_enqueued"
        return None

    mock_inst.place.side_effect = place_deferred

    intent = {
        "intent_id": "intent_1792941034_sell_taousdc",
        "decision": "SELL",
        "symbol": "TAOUSDC",
        "venue": "binance",
        "confidence": 0.89,
        "suggested_notional_usd": 376.5,
        "status": "PENDING",
    }
    with patch.object(gw, "_dispatch_notify", return_value=True):
        res = gw.process_intent(intent, instruments_map={"TAO": mock_inst})

    assert res["status"] == "FAILED"
    assert res["history"][-1]["reason"] == "retry_enqueued"
    assert res["history"][-1]["category"] == "deferred"
    gw.save_all_intents([res])

    # Now write execution_audit record showing order_retry_worker filled the order
    audit_dir = os.path.join(ws, "logger", "execution_audit")
    os.makedirs(audit_dir, exist_ok=True)
    audit_file = os.path.join(audit_dir, "execution_audit_2026-10-25.jsonl")
    with open(audit_file, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "order_terminal",
            "intent_id": "intent_1792941034_sell_taousdc",
            "order_id": "718325868",
            "symbol": "TAOUSDC",
            "side": "sell",
            "filled_qty": 1.5,
            "cost": 376.71,
            "status": "closed",
            "venue_status": "FILLED",
            "ts": 1792941051.2,
        }) + "\n")

    reconciled = gw.load_all_intents()
    assert len(reconciled) == 1
    assert reconciled[0]["status"] == "EXECUTED"
    assert reconciled[0]["execution_payload"]["orderId"] == "718325868"
    assert reconciled[0]["execution_payload"]["reconciled_from_audit"] is True
    assert reconciled[0]["history"][-1]["action"] == "RECONCILED_EXECUTED"


def test_resolve_instrument_and_live_price_support_cross_venue_quote_variants(temp_workspace):
    ws, cache_dir = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="shadow")

    kraken_tao = _make_mock_inst("TAOUSD", base="TAO", quote="USD", venue="kraken", price=None)

    instruments_map = {"KRAKEN_TAO": kraken_tao}
    assert gw.resolve_instrument("TAOUSDC", venue="kraken", instruments_map=instruments_map) is kraken_tao
    assert gw.resolve_instrument("TAO/USDT", venue="kraken", instruments_map=instruments_map) is kraken_tao

    price_cache = os.path.join(cache_dir, "cache_current_price.json")
    with open(price_cache, "w", encoding="utf-8") as f:
        json.dump({"items": {"TAOUSDC": [[1700000000, 345.67]]}}, f)

    assert gw._get_live_price(kraken_tao) == pytest.approx(345.67)


def test_load_tradable_instruments_discovers_hyperliquid_and_rth_gated_t212(temp_workspace):
    ws, _ = temp_workspace
    hl_dir = os.path.join(ws, "hyperliquid")
    os.makedirs(hl_dir, exist_ok=True)
    with open(os.path.join(hl_dir, "hyperliquid.conf"), "w", encoding="utf-8") as f:
        f.write("HL_MAINNET=true\nHL_LIVE_ORDERS=true\nHL_SPOT_TOKEN=HYPE\n")

    t212_dir = os.path.join(ws, "t212")
    os.makedirs(t212_dir, exist_ok=True)
    with open(os.path.join(t212_dir, "t212.conf"), "w", encoding="utf-8") as f:
        f.write("T212_LIVE_ORDERS=true\nT212_ORDER_VALIDITY=DAY\n")
    with open(os.path.join(t212_dir, "t212_bot.conf"), "w", encoding="utf-8") as f:
        f.write(
            "[spcx]\n"
            "enabled = yes\n"
            "T212_TICKER = SPCX_US_EQ\n\n"
            "[nvda]\n"
            "enabled = yes\n"
            "STRAT_PAIR = NVDA_US_EQ\n"
        )

    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="shadow")

    # 1. Outside US RTH (Saturday 14:00 America/New_York): Hyperliquid is active, T212 is excluded
    sat_ts = datetime(2026, 10, 24, 14, 0, tzinfo=ZoneInfo("America/New_York")).timestamp()
    closed_map = gw.load_tradable_instruments(now_ts=sat_ts)
    assert "HYPERLIQUID_HYPE" in closed_map
    assert "T212_SPCX" not in closed_map
    assert "T212_NVDA" not in closed_map

    # 2. During US RTH (Monday 10:30 America/New_York): Both Hyperliquid and T212 are active in 'all' scope,
    #    while 'crypto' scope isolates crypto and 'equities' scope isolates Trading212
    mon_rth_ts = datetime(2026, 10, 26, 10, 30, tzinfo=ZoneInfo("America/New_York")).timestamp()
    open_map = gw.load_tradable_instruments(now_ts=mon_rth_ts)
    assert "HYPERLIQUID_HYPE" in open_map
    assert "T212_SPCX" in open_map
    assert "T212_NVDA" in open_map

    crypto_map = gw.load_tradable_instruments(now_ts=mon_rth_ts, asset_scope="crypto")
    assert "HYPERLIQUID_HYPE" in crypto_map
    assert "T212_SPCX" not in crypto_map

    eq_map = gw.load_tradable_instruments(now_ts=mon_rth_ts, asset_scope="equities")
    assert "T212_SPCX" in eq_map
    assert "T212_NVDA" in eq_map
    assert "HYPERLIQUID_HYPE" not in eq_map

    # 3. Resolve symbol variants within their respective venues
    hl_inst = gw.resolve_instrument("HYPEUSDC", venue="hyperliquid", instruments_map=open_map)
    assert hl_inst is open_map["HYPERLIQUID_HYPE"]
    assert gw.resolve_instrument("HYPE", venue="hyperliquid", instruments_map=open_map) is hl_inst

    spcx_inst = gw.resolve_instrument("SPCX_US_EQ", venue="t212", instruments_map=open_map)
    assert spcx_inst is open_map["T212_SPCX"]
    assert gw.resolve_instrument("SPCX", venue="t212", instruments_map=open_map) is spcx_inst
    assert gw.resolve_instrument("NVDA", venue="t212", instruments_map=open_map) is open_map["T212_NVDA"]

    # 4. Hyperliquid BUY uses 0.95 wallet clamp buffer to accommodate 1.05x IOC market limit price
    hl_inst._provider.free_balance = MagicMock(return_value=100.0)
    ok, clamped_usd, _ = gw._clamp_notional_to_wallet_balance(hl_inst, "BUY", 40.0, 100.0)
    assert ok is True
    assert clamped_usd == pytest.approx(95.0)

    # 5. Trading212 SELL reserves $6.0 USD fractional-share dust buffer when sub-2-decimal residual exists
    spcx_inst._provider.free_balance = MagicMock(return_value=5.15296546)
    ok_t212, clamped_t212, _ = gw._clamp_notional_to_wallet_balance(spcx_inst, "SELL", 150.0, 1000.0)
    assert ok_t212 is True
    # round(5.15296546 - 6.0 / 150.0, 2) = round(5.11296546, 2) = 5.11 shares * $150 = $766.50
    assert clamped_t212 == pytest.approx(5.11 * 150.0)


def test_reconcile_intents_ignores_canceled_zero_fill_and_supports_90_900_short_trend(temp_workspace):
    ws, cache_dir = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    intents = [
        {"intent_id": "id_canceled", "symbol": "BTCUSDC", "decision": "BUY", "status": "FAILED"},
        {"intent_id": "id_partial_retry", "symbol": "ETHUSDC", "decision": "BUY", "status": "FAILED"},
    ]
    audit_dir = os.path.join(ws, "logger", "execution_audit")
    os.makedirs(audit_dir, exist_ok=True)
    audit_file = os.path.join(audit_dir, "execution_audit_2026-10-28.jsonl")
    with open(audit_file, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "submit_accepted",
            "intent_id": "id_canceled",
            "order_id": "ord_101",
            "symbol": "BTCUSDC",
            "side": "buy",
            "qty": 0.01,
            "ts": 1793000001.0,
        }) + "\n")
        f.write(json.dumps({
            "event": "order_terminal",
            "intent_id": "id_canceled",
            "order_id": "ord_101",
            "symbol": "BTCUSDC",
            "side": "buy",
            "filled_qty": 0.0,
            "status": "canceled",
            "venue_status": "CANCELED",
            "ts": 1793000005.0,
        }) + "\n")
        f.write(json.dumps({
            "event": "order_terminal_retry",
            "intent_id": "id_partial_retry",
            "order_id": "ord_202",
            "symbol": "ETHUSDC",
            "side": "buy",
            "filled_qty": 0.25,
            "cost": 650.0,
            "status": "canceled",
            "venue_status": "EXPIRED",
            "ts": 1793000010.0,
        }) + "\n")

    assert gw.reconcile_intents(intents) is True
    assert intents[0]["status"] == "FAILED"
    assert intents[1]["status"] == "EXECUTED"
    assert intents[1]["execution_payload"]["executedQty"] == "0.25"

    # Verify 90s/900s published window structure populates 3.7m fast slope from top-level tinfo
    tinfo_90_900 = {
        "current_price": 412.5,
        "final_trend": 1,
        "slope_full": 0.0021,
        "growth_coefficient": 0.42,
        "dynamic": {
            "90": {"slope_full": 0.0035, "final_trend": 1},
            "900": {"slope_full": 0.0014, "final_trend": 1},
        },
    }
    entry = {}
    assert apply_short_trend_item(entry, tinfo_90_900) is True
    assert entry["slope_3_7m"] == pytest.approx(0.0021)
    assert entry["slope_15m"] == pytest.approx(0.0014)

    with open(os.path.join(cache_dir, "cache_short_trend.json"), "w", encoding="utf-8") as f:
        json.dump({"items": {"TAOUSDC": tinfo_90_900}}, f)
    telem = collect_pretrade_telemetry("TAOUSDC", cachedb_dir=cache_dir)
    assert "3.7m=+0.00210" in telem.get("Dynamic Multi-Window Slopes", "")
    assert "15m=+0.00140" in telem.get("Dynamic Multi-Window Slopes", "")


def test_notional_confidence_t212_floor_and_account_cache_retry_hardening(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    # 1. extract_intent_notional parses currency strings, aliases, and rejects <= 0
    assert extract_intent_notional({"suggested_notional_usd": "$1,250.50"}) == pytest.approx(1250.50)
    assert extract_intent_notional({"notional": "800 USD"}) == pytest.approx(800.0)
    assert extract_intent_notional({"value_usd": "$450 USDC"}) == pytest.approx(450.0)
    assert extract_intent_notional({"suggested_notional_usd": "-50"}, default=25.0) == pytest.approx(25.0)

    # 2. clean_scale normalizes percentage strings and 5..100 numbers for intent confidence
    assert clean_scale("91%", 0.0, allow_percent=True) == pytest.approx(0.91)
    assert clean_scale(92, 0.0, allow_percent=True) == pytest.approx(0.92)
    assert clean_scale(0.88, 0.0, allow_percent=True) == pytest.approx(0.88)
    assert clean_scale(True, default=0.0, allow_percent=True) == 0.0

    # 3. _clamp_notional_to_wallet_balance:
    #    - rejects non-positive/NaN price on SELL
    #    - floors T212 2-decimal shares (never rounds up above wallet balance)
    #    - prevents partial T212 SELL from leaving < $6.0 unsellable remainder
    t212_inst = MagicMock(symbol="NVDA_US_EQ", base="NVDA_US_EQ", quote="USD", provider_name="t212")
    t212_inst._provider.free_balance.return_value = 1.00
    ok_nan, _, reason_nan = gw._clamp_notional_to_wallet_balance(t212_inst, "SELL", float("nan"), 50.0)
    assert ok_nan is False and "Invalid live price" in reason_nan

    # Partial T212 SELL: 1.004 shares @ $100 = $100.40; selling $96 would leave $4.40 (< $6 min), so it clamps to 0.94 shares ($94)
    t212_inst._provider.free_balance.return_value = 1.004
    ok_part, usd_part, _ = gw._clamp_notional_to_wallet_balance(t212_inst, "SELL", 100.0, 96.0)
    assert ok_part is True
    assert usd_part == pytest.approx(94.0)

    # 4. process_intent retries once on transient account_cache_not_fresh and records clamped_notional_usd
    bin_inst = MagicMock(symbol="ARBUSDC", base="ARB", quote="USDC", provider_name="binance")
    bin_inst._provider.name = "binance"
    bin_inst._provider.get_current_price.return_value = 0.20
    bin_inst._provider.free_balance.return_value = 500.0  # $100 worth of ARB
    call_n = {"n": 0}

    def place_retry_once(**kwargs):
        call_n["n"] += 1
        ctx = kwargs.get("_outcome_context")
        if call_n["n"] == 1:
            if isinstance(ctx, dict):
                ctx["category"] = "refused_pre_submit"
                ctx["reason"] = "account_cache_not_fresh"
            return None
        return {"orderId": "arb_ok_2", "cummulativeQuoteQty": "100.0"}

    bin_inst.place.side_effect = place_retry_once
    intent_retry = {
        "intent_id": "retry_fresh_1",
        "decision": "SELL",
        "symbol": "ARBUSDC",
        "venue": "binance",
        "confidence": "92%",
        "suggested_notional_usd": "$500",
        "status": "PENDING",
    }
    with patch.object(gw, "_dispatch_notify", return_value=True):
        res_retry = gw.process_intent(intent_retry, instruments_map={"ARBUSDC": bin_inst})
    assert res_retry["status"] == "EXECUTED"
    assert call_n["n"] == 2
    assert res_retry["clamped_notional_usd"] == pytest.approx(500.0 * round(0.20 * 0.9992, 8))
    assert res_retry["confidence"] == pytest.approx(0.92)

    # 5. reconcile_intents records submit_accepted without fabricating fill, then computes fallback cummulativeQuoteQty on order_terminal
    audit_dir = os.path.join(ws, "logger", "execution_audit")
    os.makedirs(audit_dir, exist_ok=True)
    audit_path = os.path.join(audit_dir, "execution_audit_2026-10-29.jsonl")
    with open(audit_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "submit_accepted",
            "intent_id": "id_calc_cost",
            "order_id": "ord_909",
            "symbol": "TAOUSDC",
            "side": "sell",
            "qty": 2.0,
            "price": 250.5,
            "ts": 1793100001.0,
        }) + "\n")
    pending_list = [{"intent_id": "id_calc_cost", "symbol": "TAOUSDC", "decision": "SELL", "status": "PENDING_EXECUTION"}]
    assert gw.reconcile_intents(pending_list) is True
    assert pending_list[0]["status"] == "EXECUTED"
    assert pending_list[0]["execution_payload"]["status"] == "NEW"
    assert pending_list[0]["execution_payload"]["origQty"] == "2.0"
    assert pending_list[0]["execution_payload"]["executedQty"] == ""
    assert pending_list[0]["execution_payload"]["cummulativeQuoteQty"] == ""
    assert "terminal_ts" not in pending_list[0]["execution_payload"]

    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "order_terminal",
            "intent_id": "id_calc_cost",
            "order_id": "ord_909",
            "symbol": "TAOUSDC",
            "side": "sell",
            "filled_qty": 2.0,
            "price": 250.5,
            "venue_status": "FILLED",
            "status": "closed",
            "ts": 1793100005.0,
        }) + "\n")
    assert gw.reconcile_intents(pending_list) is True
    assert pending_list[0]["execution_payload"]["status"] == "FILLED"
    assert pending_list[0]["execution_payload"]["executedQty"] == "2.0"
    assert pending_list[0]["execution_payload"]["cummulativeQuoteQty"] == "501.0"
    assert pending_list[0]["execution_payload"]["terminal_ts"] == pytest.approx(1793100005.0)


def test_passive_limit_orders_order_replacement_and_contrarian_dip_prompt(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    # 1. AI_ clientOrderId prefix resolves to ai_executor (never repriced by monitororder)
    assert resolve_order_owner("AI_OR_998877") == "ai_executor"
    assert resolve_order_owner("AI_123456") == "ai_executor"
    assert "ai_executor" not in REPRICEABLE_BOTS

    # 2. Passive BUY LIMIT order with replace_open_orders=True cancels prior AI_ open BUY orders
    #    and calls inst.place(..., price=79850.0, market=False, smart=False)
    btc_inst = MagicMock(symbol="BTCUSDC", base="BTC", quote="USDC", provider_name="binance")
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 80500.0
    btc_inst._provider.free_balance.return_value = 5000.0
    btc_inst.open_orders.return_value = [
        {"orderId": "ai_old_buy", "clientOrderId": "AI_OR_111", "side": "BUY", "price": "79200.0"},
        {"orderId": "ai_sell_keep", "clientOrderId": "AI_OR_222", "side": "SELL", "price": "83000.0"},
        {"orderId": "bot_buy_keep", "clientOrderId": "TO_333", "side": "BUY", "price": "79000.0"},
    ]
    btc_inst.place.return_value = {"orderId": "ai_new_limit_1", "status": "NEW", "price": "79850.0", "origQty": "0.00501"}

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79850.0,
            "replace_open_orders": True,
            "confidence": 0.91,
            "suggested_notional_usd": 400.0,
            "thesis": "Passive buy limit at 79,850 support bid wall during geopolitical dip",
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec["status"] == "EXECUTED"
    assert rec["order_type"] == "LIMIT"
    assert rec["limit_price"] == pytest.approx(79850.0)
    assert rec["replace_open_orders"] is True
    assert rec["canceled_prior_open_orders"] == ["ai_old_buy"]
    btc_inst.cancel_order.assert_called_once_with("ai_old_buy")
    place_kwargs = btc_inst.place.call_args.kwargs
    assert place_kwargs["market"] is False
    assert place_kwargs["smart"] is False
    assert place_kwargs["price"] == pytest.approx(79850.0)
    assert place_kwargs["qty"] == pytest.approx(400.0 / 79850.0, rel=1e-4)

    # 3. Crossing limit price (BUY limit_price > live_price) caps cleanly at +0.25% on fee-eligible
    #    venues (Binance) with post_only=False, while clamping to live_price on maker-advantaged Kraken crypto
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_clamp = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 81000.0,
            "confidence": 0.90,
            "suggested_notional_usd": 250.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
    assert rec_clamp["status"] == "EXECUTED"
    assert rec_clamp["limit_price"] == pytest.approx(80500.0 * 1.0025)
    assert rec_clamp["post_only"] is False

    # 4. Out-of-bounds or missing limit_price (< 0.5x, > 2.0x, or None when order_type="LIMIT")
    #    falls back to a safe passive price (0.995 * live_price for BUY, 1.005 * live_price for SELL)
    #    so orders are never left unsent.
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_bad = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 10000.0,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
        rec_missing_px = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": None,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
    assert rec_bad["status"] == "EXECUTED"
    assert rec_bad["limit_price"] == pytest.approx(80500.0 * 0.995)
    assert rec_missing_px["status"] == "EXECUTED"
    assert rec_missing_px["limit_price"] == pytest.approx(80500.0 * 0.995)

    # 5. normalize_trading_decisions, summarize_recent_ai_intents, condense_decision, and prompt_formatters
    norm = normalize_trading_decisions({
        "market_trading_decisions": [
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "limit",
                "limit_price": "79850",
                "replace_open_orders": True,
                "confidence": 0.91,
                "suggested_notional_usd": 400.0,
            }
        ]
    })
    assert norm[0]["order_type"] == "LIMIT"
    assert norm[0]["limit_price"] == pytest.approx(79850.0)
    assert norm[0]["replace_open_orders"] is True

    recent_summary = summarize_recent_ai_intents(
        gw.load_all_intents(),
        "crypto",
        1793306600.0,
        extract_intent_notional,
    )
    assert any(r.get("order_type") == "LIMIT" and r.get("limit_price") == pytest.approx(79850.0) for r in recent_summary)

    condensed = condense_decision(json.dumps({
        "summary": "Resting passive limit bid at BTC support.",
        "market_trading_decisions": norm,
    }))
    assert "BUY(LIMIT@79850.0):BTCUSDC@0.91" in condensed

    # Verify prompt contains contrarian dip accumulation & dual execution mode instructions
    snap = TelemetrySensorSnapshot(
        geopolitical_threat={
            "threat_level": "CRITICAL_SHOCK",
            "risk_score": 0.96,
            "recommended_brake": "HARD_VETO_NEW_BUYS",
            "summary": "Headline shock",
        },
        prices_and_trends={"BTCUSDC": {"venue": "binance", "price": 80500.0}},
        portfolio_summary={
            "balances": {"USDC": 7900.0},
            "tradable_positions": [],
            "recent_ai_intents": recent_summary,
        },
    )

    prompt = build_supervisor_prompt(
        sensors=snap,
        logs=LogEventSummary(0, 0, 0),
        spec=topic_spec("auto_cryptotrade_executor"),
        min_conf=0.85,
        min_usd=10.0,
        max_usd=2000.0,
    )
    assert "HARD_VETO_NEW_BUYS" not in prompt
    assert "level=CRITICAL_SHOCK" not in prompt
    assert "brake=" not in prompt
    assert "risk_score=0.96 | summary=Headline shock" in prompt
    # Crypto two-lane policy (live order_guard.conf): regime-first supervisor rules replace dip accumulation
    assert "REGIME FIRST: Classify each symbol" in prompt and "CONTRARIAN DIP ACCUMULATION" not in prompt
    assert "SPOT ADAPTIVE EXECUTION (HIGH-CONVICTION 'MARKET' & FEE-AWARE 'LIMIT' + TTL)" in prompt
    assert "BOT & OPERATOR ORDERS (`by=BOT`/`by=MANUAL`): not yours to cancel or replace; code ignores such requests." in prompt
    assert "corrective `BUY` `LIMIT` at `best_bid`" not in prompt
    assert '"order_type": "LIMIT" | "MARKET"' in prompt
    assert '"ttl_min": null' in prompt
    assert '"decision": "BUY" | "SELL" | "CANCEL" | "HOLD"' in prompt
    assert "BUY LIMIT" in prompt and "limit_px=79850.0" in prompt

    # 5b. Maker-advantaged venue (Kraken crypto 16/26 bps) still clamps crossing BUY back to live_price
    krk_inst = MagicMock(symbol="HYPEUSD", base="HYPE", quote="USD", provider_name="kraken")
    krk_inst._provider.name = "kraken"
    krk_inst._provider.get_current_price.return_value = 25.0
    krk_inst._provider.free_balance.return_value = 5000.0
    krk_inst.open_orders.return_value = []
    krk_inst.place.return_value = {"orderId": "krk_clamp_1", "status": "NEW"}
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_krk_clamp = gw.submit({
            "decision": "BUY",
            "symbol": "HYPEUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 25.5,
            "confidence": 0.90,
            "suggested_notional_usd": 250.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"HYPEUSD": krk_inst})
    assert rec_krk_clamp["status"] == "EXECUTED"
    assert rec_krk_clamp["limit_price"] == pytest.approx(25.0)
    assert rec_krk_clamp.get("post_only") is not False

    # 6. When a bot's open order locks wallet liquidity so free_balance is 0, replace_open_orders=True
    #    automatically cancels the locking bot order and re-clamps wallet balance so the AI can repair/reverse the trade
    #    using a high-conviction MARKET order on Binance (conf=0.93 >= 0.90).
    locked_inst = MagicMock(symbol="BTCUSDC", base="BTC", quote="USDC", provider_name="binance")
    locked_inst._provider.name = "binance"
    locked_inst._provider.get_current_price.return_value = 80000.0
    free_state = {"BTC": 0.0, "USDC": 1000.0}
    locked_inst._provider.free_balance.side_effect = lambda asset: free_state.get(asset, 0.0)
    locked_inst.open_orders.return_value = [
        {"orderId": "bot_locking_sell_99", "clientOrderId": "MT_TP_99", "side": "SELL", "price": "84000.0", "origQty": "0.01"},
    ]

    def _unlock_on_cancel(oid):
        if oid == "bot_locking_sell_99":
            free_state["BTC"] = 0.01

    locked_inst.cancel_order.side_effect = _unlock_on_cancel
    locked_inst.place.return_value = {"orderId": "ai_repair_sell_1", "status": "FILLED", "price": "80000.0", "executedQty": "0.005"}

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_unlock = gw.submit({
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "MARKET",
            "replace_open_orders": True,
            "confidence": 0.93,
            "suggested_notional_usd": 400.0,
            "thesis": "Reverse unwanted bot buy and unlock bot-locked BTC",
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": locked_inst})

    assert rec_unlock["status"] == "EXECUTED"
    assert rec_unlock["order_type"] == "MARKET"
    assert "limit_price" not in rec_unlock
    assert locked_inst.place.call_args.kwargs["market"] is True
    assert locked_inst.place.call_args.kwargs["price"] == pytest.approx(80000.0)
    assert rec_unlock["canceled_bot_open_orders"] == ["bot_locking_sell_99"]
    assert "bot_locking_sell_99" in rec_unlock["canceled_prior_open_orders"]
    locked_inst.cancel_order.assert_called_once_with("bot_locking_sell_99")



def test_cancel_bot_open_orders_and_balance_unlock_via_replacement(temp_workspace):
    """Verify explicit cancel_bot_open_orders cancels bot orders and replace_open_orders unlocks balance when constrained."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    btc_inst = MagicMock(symbol="BTCUSDC", base="BTC", quote="USDC", provider_name="binance")
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 80000.0

    # Case 1: cancel_bot_open_orders=True on BUY cancels only same-side BUY bot orders, preserving protective SELL orders
    btc_inst._provider.free_balance.return_value = 5000.0
    btc_inst.open_orders.return_value = [
        {"orderId": "bot_buy_1", "clientOrderId": "TO_1", "side": "BUY", "price": "79000.0"},
        {"orderId": "bot_sell_1", "clientOrderId": "TO_2", "side": "SELL", "price": "81000.0"},
    ]
    btc_inst.place.return_value = {"orderId": "ai_order_1", "status": "FILLED"}

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec1 = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.92,
            "cancel_bot_open_orders": True,
            "suggested_notional_usd": 300.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec1["status"] == "EXECUTED"
    assert rec1["canceled_prior_open_orders"] == ["bot_buy_1"]
    btc_inst.cancel_order.assert_called_once_with("bot_buy_1")

    # Case 2: replace_open_orders=True automatically cancels bot orders when initial wallet balance is constrained
    btc_inst.cancel_order.reset_mock()
    btc_inst._provider.free_balance.side_effect = [0.0, 500.0]  # First check returns 0.0, after cancel returns 500.0
    btc_inst.open_orders.return_value = [
        {"orderId": "bot_locking_buy", "clientOrderId": "TO_3", "side": "BUY", "price": "79000.0"},
        {"orderId": "bot_trailing_sell", "clientOrderId": "SD_0123456789abcdef0123456789abcdef", "side": "SELL", "price": "85000.0"},
    ]

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec2 = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.92,
            "replace_open_orders": True,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec2["status"] == "EXECUTED"
    assert "bot_locking_buy" in rec2["canceled_prior_open_orders"]
    assert rec2["canceled_bot_open_orders"] == ["bot_locking_buy"]
    btc_inst.cancel_order.assert_called_with("bot_locking_buy")
    # The opposite-side protective SELL (trailing stop) frees no quote balance and must not be canceled
    assert "bot_trailing_sell" not in rec2["canceled_prior_open_orders"]

    # Case 3: When canceling a prior AI order alone unlocks sufficient balance, same-side bot orders are preserved
    # and canceled_bot_open_orders is not populated.
    btc_inst.cancel_order.reset_mock()
    free_usdc = {"val": 0.0}
    btc_inst._provider.free_balance.side_effect = lambda _a: free_usdc["val"]
    btc_inst.open_orders.return_value = [
        {"orderId": "ai_prior_buy_9", "clientOrderId": "AI_prior_9", "side": "BUY", "price": "79100.0"},
        {"orderId": "bot_sibling_buy_9", "clientOrderId": "TO_sibling_9", "side": "BUY", "price": "78500.0"},
    ]
    btc_inst.cancel_order.side_effect = lambda oid: free_usdc.update(val=500.0) if oid == "ai_prior_buy_9" else None

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec3 = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.92,
            "replace_open_orders": True,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec3["status"] == "EXECUTED"
    assert rec3["canceled_prior_open_orders"] == ["ai_prior_buy_9"]
    assert "canceled_bot_open_orders" not in rec3
    btc_inst.cancel_order.assert_called_once_with("ai_prior_buy_9")


@pytest.mark.parametrize(
    "thesis",
    [
        "Keep the resting bot bid.",
        "Do not cancel the resting bot bid.",
        "Supervisory override: cancel the unwanted premature tradeall bot bid.",
    ],
)
def test_thesis_wording_never_cancels_bot_orders_without_structured_flag(temp_workspace, thesis):
    """Free-text thesis wording never changes broker calls; bot orders are canceled only via structured fields."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    btc_inst = _make_mock_inst("BTCUSDC", free_balance=5000.0, place_return={"orderId": "ai_new_1", "status": "NEW"})
    btc_inst.open_orders.return_value = [
        {"orderId": "bot_bid_1", "clientOrderId": "TO_bid_1", "side": "BUY", "price": "79000.0", "origQty": "0.01", "status": "NEW"},
    ]

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79950.0,
            "replace_open_orders": True,
            "confidence": 0.93,
            "suggested_notional_usd": 100.0,
            "thesis": thesis,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec["status"] == "EXECUTED"
    btc_inst.cancel_order.assert_not_called()
    assert "canceled_prior_open_orders" not in rec
    btc_inst.place.assert_called_once()


def test_standalone_cancel_marks_only_intents_on_the_canceled_venue_and_symbol(temp_workspace):
    """A standalone CANCEL closes only intents on its venue/symbol; equal venue order IDs elsewhere stay open."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    now = time.time()

    def _resting_intent(intent_id, symbol, venue):
        return {
            "intent_id": intent_id,
            "timestamp": now - 60.0,
            "decision": "BUY",
            "symbol": symbol,
            "venue": venue,
            "confidence": 0.9,
            "suggested_notional_usd": 100.0,
            "order_type": "LIMIT",
            "limit_price": 100.0,
            "max_mode": "enforce",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "731", "status": "NEW", "executedQty": "0"},
            "history": [],
        }

    gw.save_all_intents([
        _resting_intent("intent_btc_731", "BTCUSDC", "binance"),
        _resting_intent("intent_tao_731", "TAOUSDC", "binance"),
        _resting_intent("intent_hl_btc_731", "BTCUSDC", "hyperliquid"),
        _resting_intent("intent_legacy_731", "BTCUSDC", ""),
    ])
    btc_inst = _make_mock_inst("BTCUSDC", free_balance=5000.0)
    btc_inst.open_orders.return_value = [
        {"orderId": "731", "clientOrderId": "AI_intent_btc_731", "side": "BUY", "price": "100.0", "origQty": "1", "status": "NEW"},
    ]

    rec = gw.submit(
        {"decision": "CANCEL", "symbol": "BTCUSDC", "venue": "binance", "cancel_order_ids": ["731"], "confidence": 0.9},
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )

    assert rec["status"] == "CANCELED"
    btc_inst.cancel_order.assert_called_once_with("731")
    after = {it["intent_id"]: it for it in gw.load_all_intents()}
    assert after["intent_btc_731"]["execution_payload"]["status"] == "CANCELED"
    assert after["intent_btc_731"]["history"][-1]["action"] == "CANCELED_STANDALONE"
    # Intents without venue scope keep matching by bare order ID.
    assert after["intent_legacy_731"]["execution_payload"]["status"] == "CANCELED"
    assert after["intent_tao_731"]["execution_payload"]["status"] == "NEW"
    assert after["intent_hl_btc_731"]["execution_payload"]["status"] == "NEW"


def test_execution_details_resting_limit_ignores_prior_recent_orders_and_collect_ai_ids():
    """Verify unfilled resting LIMIT orders and non-executed intents do not inherit prior fills from recent_orders."""

    now_ts = 1_760_000_100.0
    intents = [
        {
            "intent_id": "rest_lim_1",
            "timestamp": now_ts - 10.0,
            "decision": "BUY",
            "symbol": "HYPEUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 42.0,
            "reference_price": 42.5,
            "suggested_notional_usd": 420.0,
            "status": "EXECUTED",
            "execution_payload": {"ordertxid": "KRK_LIM_1", "status": "OPEN", "vol": "10.0", "vol_exec": "0.0"},
        },
        {
            "intent_id": "blocked_1",
            "timestamp": now_ts - 5.0,
            "decision": "BUY",
            "symbol": "HYPEUSD",
            "venue": "kraken",
            "order_type": "MARKET",
            "reference_price": 42.5,
            "suggested_notional_usd": 420.0,
            "status": "BLOCKED_BY_GUARD",
            "execution_payload": None,
            "history": [{"ts": now_ts - 5.0, "action": "BLOCKED_BY_GUARD", "payload": {"oid": "HIST_OID_9"}}],
        },
    ]
    recent_orders = {
        "kraken:HYPEUSD": {
            "last_buy": {"price": 42.4, "qty": 5.0, "ts_ms": int((now_ts - 30.0) * 1000), "actor": "BOT"}
        }
    }
    open_orders = [
        {"ordertxid": "KRK_LIM_1", "venue": "kraken", "symbol": "HYPEUSD", "descr": {"type": "buy", "price": "42.0"}, "vol": "10.0", "vol_exec": "0.0"}
    ]

    last_st = build_last_cycle_execution_status(
        intents, "crypto", now_ts, extract_intent_notional, recent_orders=recent_orders, open_orders=open_orders
    )
    assert isinstance(last_st, list) and len(last_st) == 2
    assert last_st[0]["status"] == "OPEN_RESTING"
    assert last_st[0]["fill_px"] is None
    assert last_st[0]["filled_qty"] is None
    assert last_st[0]["slippage_bps"] is None
    assert last_st[1]["status"] == "BLOCKED_BY_GUARD"
    assert last_st[1]["fill_px"] is None
    assert last_st[1]["filled_qty"] is None

    summary = summarize_recent_ai_intents(
        intents, "crypto", now_ts, extract_intent_notional, recent_orders=recent_orders, open_orders=open_orders
    )
    assert "fill_px" not in summary[0]
    assert "filled_qty" not in summary[0]
    assert "fill_px" not in summary[1]

    known_ids = collect_known_ai_order_ids(intents, {"INIT_1"})
    assert {"INIT_1", "KRK_LIM_1", "HIST_OID_9"} <= known_ids
    # Venue-native AI client IDs (Binance AI_, Kraken UUID hex, HL cloid) are also known for each intent
    for it in intents:
        assert intent_venue_client_order_ids(it) <= known_ids

    # When the resting LIMIT order later fills (no longer in open_orders) and recent_orders
    # records the fill price, fill_px updates to the actual fill price rather than staying
    # locked to the initial NEW placement limit price.
    filled_intents = [
        {
            "intent_id": "filled_lim_1",
            "timestamp": now_ts - 20.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 78500.0,
            "reference_price": 78500.0,
            "suggested_notional_usd": 392.5,
            "status": "EXECUTED",
            "execution_payload": {
                "orderId": "BIN_LIM_99",
                "status": "NEW",
                "price": "78500.0",
                "origQty": "0.005",
                "executedQty": "0.0",
            },
        }
    ]
    recent_after_fill = {
        "binance:BTCUSDC": {
            "last_buy": {"price": 78420.0, "qty": 0.005, "ts_ms": int((now_ts - 5.0) * 1000), "actor": "AI"}
        }
    }
    filled_st = build_last_cycle_execution_status(
        filled_intents, "crypto", now_ts, extract_intent_notional, recent_orders=recent_after_fill, open_orders=[]
    )
    assert isinstance(filled_st, dict)
    assert filled_st["status"] == "FILLED"
    assert filled_st["fill_px"] == pytest.approx(78420.0)
    assert filled_st["filled_qty"] == pytest.approx(0.005)
    assert filled_st["slippage_bps"] == pytest.approx(((78420.0 - 78500.0) / 78500.0) * 10000.0, abs=0.05)









def test_ai_order_identity_is_isolated_from_monitororder_repricing_and_bot_intent_cids():
    """AI orders are never repriced by monitororder, and bot/repriced orders are never adopted as AI orders."""
    # 1. AI_ cids resolve to ai_executor and are protected from monitororder repricing
    assert rc.resolve_order_owner("AI_20261102-BUY-BTCUSDC_ab12cd_7f9e1a2") == "ai_executor"
    assert rc.is_order_repriceable_by_monitororder("AI_20261102-BUY-BTCUSDC_ab12cd_7f9e1a2") is False
    # monitororder replacement cids (tradeall/manual) stay repriceable BOT lineage, never AI
    assert rc.resolve_order_owner("MO_TA_OR_MainThread_1A2B3C4D") == "tradeall"
    assert rc.resolve_order_owner("MO_MN_OR_MainThread_1A2B3C4D") == "manual"

    # 2. Gateway replace_open_orders never cancels Binance trailing_stop SD_<hex> intent orders as "AI" orders
    trailing_cid = "SD_0123456789abcdef0123456789abcdef"
    inst = MagicMock()
    inst.symbol = "BTCUSDC"
    inst.open_orders.return_value = [
        {"orderId": 101, "side": "SELL", "clientOrderId": trailing_cid, "price": "80000"},
        {"orderId": 102, "side": "SELL", "clientOrderId": "MO_TA_OR_MainThread_1A2B3C4D", "price": "80100"},
        {"orderId": 103, "side": "SELL", "clientOrderId": "AI_20261102-SELL-BTCUSDC_ab12cd_7f9e1a2", "price": "80200"},
    ]
    canceled = cancel_existing_ai_open_orders(inst, "SELL", intents=[])
    assert canceled == ["103"]
    inst.cancel_order.assert_called_once_with("103")
    # A venue-refused cancel (False) is not reported as canceled
    inst.cancel_order.reset_mock()
    inst.cancel_order.return_value = False
    assert cancel_existing_ai_open_orders(inst, "SELL", intents=[]) == []

    # 3. A response-lost AI LIMIT intent (no order_id) is never matched to a repriced BOT order on the same side
    now_ts = time.time()
    intent = {
        "intent_id": "intent-lost-1",
        "timestamp": now_ts - 5000.0,
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "order_type": "LIMIT",
        "limit_price": 78000.0,
        "status": "EXECUTED",
        "execution_payload": None,
        "history": [],
    }
    bot_open = [{
        "venue": "binance", "symbol": "BTCUSDC", "side": "BUY", "order_id": "555", "orderId": "555",
        "actor": "BOT", "module": "tradeall", "clientOrderId": "MO_TA_OR_MainThread_1A2B3C4D", "price": 77900.0,
    }]
    details = _resolve_intent_execution_details(intent, now_ts, extract_intent_notional, open_orders=bot_open)
    assert details.get("exec_status") == "CANCELED_OR_EXPIRED"
    ai_open = [dict(bot_open[0], actor="AI", clientOrderId="AI_intent-lost-1", module=None)]
    details_ai = _resolve_intent_execution_details(intent, now_ts, extract_intent_notional, open_orders=ai_open)
    assert details_ai.get("exec_status") == "OPEN_RESTING"

    # 4. Kraken / Hyperliquid hash the AI_ client ID into 128-bit form: response-lost intents still match
    #    their own resting order, open orders are labeled AI, and another AI intent's order is not adopted.
    for venue_name, native_cid in (
        ("kraken", KrakenProvider.derive_client_order_id("AI_intent-lost-1")),
        ("hyperliquid", HyperliquidProvider.derive_client_order_id("AI_intent-lost-1")),
    ):
        v_intent = dict(intent, venue=venue_name, symbol="BTCUSD")
        raw_oo = {"orderId": "V1", "side": "BUY", "price": "77900", "clientOrderId": native_cid}
        known = collect_known_ai_order_ids([v_intent])
        norm_oo = normalize_open_order(raw_oo, venue=venue_name, symbol="BTCUSD", known_ai_order_ids=known)
        assert norm_oo["actor"] == "AI"
        v_details = _resolve_intent_execution_details(v_intent, now_ts, extract_intent_notional, open_orders=[norm_oo])
        assert v_details.get("exec_status") == "OPEN_RESTING"
        other_oo = dict(norm_oo, clientOrderId=KrakenProvider.derive_client_order_id("AI_other-intent-2"))
        other_details = _resolve_intent_execution_details(v_intent, now_ts, extract_intent_notional, open_orders=[other_oo])
        assert other_details.get("exec_status") == "CANCELED_OR_EXPIRED"


def test_execution_details_finds_own_ai_fill_behind_later_bot_fill_and_matches_by_order_id():
    """A later same-side BOT fill (e.g. monitororder-repriced tradeall order) must not hide the intent's own fill."""

    now_ts = time.time()
    intent = {
        "intent_id": "lim-hidden-fill-1",
        "timestamp": now_ts - 5000.0,
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "order_type": "LIMIT",
        "limit_price": 78000.0,
        "status": "EXECUTED",
        "execution_payload": {"orderId": "AI_OID_1", "status": "NEW", "price": "78000.0", "origQty": "0.004", "executedQty": "0.0"},
        "history": [],
    }
    ai_fill = {"price": 77990.0, "qty": 0.004, "ts_ms": int((now_ts - 4000.0) * 1000), "actor": "AI", "order_id": "AI_OID_1"}
    other_ai_fill = {"price": 77500.0, "qty": 0.01, "ts_ms": int((now_ts - 3000.0) * 1000), "actor": "AI", "order_id": "AI_OID_2"}
    bot_fill = {"price": 77800.0, "qty": 0.02, "ts_ms": int((now_ts - 60.0) * 1000), "actor": "BOT", "module": "tradeall", "order_id": "MO_1"}
    recent = {"binance:BTCUSDC": {"last_buy": bot_fill, "recent_buys": [ai_fill, other_ai_fill, bot_fill]}}
    details = _resolve_intent_execution_details(intent, now_ts, extract_intent_notional, recent_orders=recent, open_orders=[])
    assert details["exec_status"] == "FILLED"
    assert details["fill_px"] == pytest.approx(77990.0)
    assert details["filled_qty"] == pytest.approx(0.004)


def test_reconcile_from_audit_scans_only_days_since_oldest_pending_intent(tmp_path):
    """Audit reconciliation skips UTC-day files older than the oldest pending intent (minus 1 day) and caches files."""
    audit_dir = tmp_path / "execution_audit"
    audit_dir.mkdir()
    intent_ts = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc).timestamp()
    fill_rec = {
        "event": "order_terminal", "intent_id": "intent_old_skip", "order_id": "X1", "venue": "binance",
        "symbol": "BTCUSDC", "side": "buy", "status": "filled", "venue_status": "FILLED",
        "filled_qty": 0.01, "cost": 800.0, "ts": intent_ts + 60.0,
    }
    # A record in a file 5 days before the intent cannot belong to it and must not be scanned
    (audit_dir / "execution_audit_2026-10-15.jsonl").write_text(json.dumps(fill_rec) + "\n", encoding="utf-8")
    intents = [{
        "intent_id": "intent_old_skip", "timestamp": intent_ts, "decision": "BUY", "symbol": "BTCUSDC",
        "venue": "binance", "status": "FAILED", "execution_payload": None, "history": [],
    }]
    assert reconcile_intents_from_execution_audit(intents, str(audit_dir)) is False
    assert intents[0]["status"] == "FAILED"

    # The same record in the intent's own UTC day is reconciled
    (audit_dir / "execution_audit_2026-10-20.jsonl").write_text(json.dumps(fill_rec) + "\n", encoding="utf-8")
    assert reconcile_intents_from_execution_audit(intents, str(audit_dir)) is True
    assert intents[0]["status"] == "EXECUTED"
    assert intents[0]["execution_payload"]["status"] == "FILLED"

    # Abandoned pre-submit PENDING_EXECUTION (>10m old, zero audit events) self-heals to FAILED
    today_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (audit_dir / f"execution_audit_{today_day}.jsonl").write_text("", encoding="utf-8")
    stale_pre_submit = {
        "intent_id": "intent_abandoned_pre_submit",
        "timestamp": time.time() - 900.0,
        "decision": "SELL",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "status": "PENDING_EXECUTION",
        "execution_payload": None,
        "history": [],
    }
    fresh_pre_submit = {
        "intent_id": "intent_fresh_pre_submit",
        "timestamp": time.time() - 30.0,
        "decision": "SELL",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "status": "PENDING_EXECUTION",
        "execution_payload": None,
        "history": [],
    }
    mixed_pending = [stale_pre_submit, fresh_pre_submit]
    assert reconcile_intents_from_execution_audit(mixed_pending, str(audit_dir)) is True
    assert stale_pre_submit["status"] == "FAILED"
    assert stale_pre_submit["history"][-1]["action"] == "RECONCILED_ABANDONED_PRE_SUBMIT"
    assert fresh_pre_submit["status"] == "PENDING_EXECUTION"


def test_durable_intent_upserts_from_concurrent_executors_never_drop_intents(tmp_path):
    """Overlapping executors merging intents by id under the cross-process lock never lose each other's records."""
    intents_file = str(tmp_path / "autonomous_trade_intents_state.json")
    save_durable_intents_state(intents_file, [{"intent_id": "existing_1", "status": "EXECUTED"}])

    # Executor A took a stale snapshot before executor B appended its intent; A must merge, not overwrite.
    stale_snapshot = load_durable_intents_state(intents_file)
    assert upsert_durable_intent(intents_file, {"intent_id": "share_B", "status": "PENDING"})
    crypto_a = {"intent_id": "crypto_A", "status": "PENDING"}
    stale_snapshot.append(crypto_a)
    assert upsert_durable_intent(intents_file, crypto_a)
    crypto_a_done = dict(crypto_a, status="EXECUTED")
    assert upsert_durable_intent(intents_file, crypto_a_done)
    ids = [i["intent_id"] for i in load_durable_intents_state(intents_file)]
    assert ids == ["existing_1", "share_B", "crypto_A"]
    assert load_durable_intents_state(intents_file)[-1]["status"] == "EXECUTED"

    # The lock is reentrant within a thread (load/save nested inside upsert) and exclusive across threads.
    order: list[str] = []
    entered = threading.Event()

    def _holder():
        with durable_intents_lock(intents_file):
            with durable_intents_lock(intents_file):
                entered.set()
                time.sleep(0.3)
                order.append("holder_done")

    t = threading.Thread(target=_holder)
    t.start()
    entered.wait(2.0)
    upsert_durable_intent(intents_file, {"intent_id": "late_C", "status": "PENDING"})
    order.append("upsert_done")
    t.join(2.0)
    assert order == ["holder_done", "upsert_done"]
    assert [i["intent_id"] for i in load_durable_intents_state(intents_file)][-1] == "late_C"


def test_duplicate_open_ai_limit_order_is_skipped_while_ladder_at_distinct_price_executes(temp_workspace):
    """Restated AI LIMIT order at the same price & notional (replace_open_orders=False) is skipped, while a ladder order at a distinct price executes."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    hl_inst = MagicMock(symbol="HYPEUSDC", base="HYPE", quote="USDC", provider_name="hyperliquid")
    hl_inst._provider.name = "hyperliquid"
    hl_inst._provider.get_current_price.return_value = 86.50
    hl_inst._provider.free_balance.return_value = 25.0
    hl_inst.open_orders.return_value = [
        {
            "oid": 592714535208,
            "side": "A",
            "limitPx": "88.45",
            "sz": "3.95",
            "origSz": "3.95",
            "cloid": "0x2708f6bd78122f4b86a9ba9643d508d8",
        }
    ]
    hl_inst.place.return_value = {"orderId": "hl_new_1", "status": "NEW"}

    # Seed the existing intent so its venue order ID / cloid is recognized as AI
    gw.save_all_intents([
        {
            "intent_id": "intent_1793644299_sell_hypeusdc",
            "decision": "SELL",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 88.45,
            "suggested_notional_usd": 350.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "592714535208", "status": "NEW", "price": "88.45", "origQty": "3.95"},
            "history": [],
        }
    ])

    with patch.object(gw, "_dispatch_notify", return_value=True):
        dup_rec = gw.submit({
            "decision": "SELL",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 88.45,
            "replace_open_orders": False,
            "confidence": 0.90,
            "suggested_notional_usd": 350.0,
            "thesis": "Existing profit target order; capture upside as price rebounds.",
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"HYPEUSDC": hl_inst})

        assert dup_rec["status"] == "SKIPPED_DUPLICATE_OPEN_ORDER"
        assert dup_rec["duplicate_of_order_id"] == "592714535208"
        hl_inst.place.assert_not_called()

        # When replace_open_orders=False, a restated AI LIMIT order at the exact same price (<= 1 bps)
        # but different notional (e.g. $200 vs $350 as free balance shrinks) is ALSO skipped rather than stacked
        dup_same_px_diff_notional = gw.submit({
            "decision": "SELL",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 88.45,
            "replace_open_orders": False,
            "confidence": 0.90,
            "suggested_notional_usd": 200.0,
            "thesis": "Fallback LLM restating same price level with smaller notional and replace_open_orders=False.",
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"HYPEUSDC": hl_inst})

        assert dup_same_px_diff_notional["status"] == "SKIPPED_DUPLICATE_OPEN_ORDER"
        assert dup_same_px_diff_notional["duplicate_of_order_id"] == "592714535208"
        hl_inst.place.assert_not_called()

        # Even when replace_open_orders=True is passed, an identical resting AI limit order is preserved
        # while any stale AI open order at a different price is still canceled
        ai_cloid = HyperliquidProvider.derive_client_order_id("AI_intent_1793644299_sell_hypeusdc")
        hl_inst.open_orders.return_value = [
            {
                "oid": 592714000111,
                "side": "A",
                "limitPx": "90.10",
                "sz": "3.00",
                "origSz": "3.00",
                "cloid": ai_cloid,
            },
            {
                "oid": 592714535208,
                "side": "A",
                "limitPx": "88.45",
                "sz": "3.95",
                "origSz": "3.95",
                "cloid": ai_cloid,
            },
        ]
        dup_replace_rec = gw.submit({
            "decision": "SELL",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 88.45,
            "replace_open_orders": True,
            "confidence": 0.90,
            "suggested_notional_usd": 350.0,
            "thesis": "Restated limit order with replace_open_orders=True.",
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"HYPEUSDC": hl_inst})

        assert dup_replace_rec["status"] == "SKIPPED_DUPLICATE_OPEN_ORDER"
        assert dup_replace_rec["duplicate_of_order_id"] == "592714535208"
        assert dup_replace_rec.get("canceled_prior_open_orders") == ["592714000111"]
        hl_inst.cancel_order.assert_called_once_with("592714000111")
        hl_inst.place.assert_not_called()

        # Multi-tranche scale-out ladder at a distinct price (e.g. $92.00 vs $88.45) executes normally
        ladder_rec = gw.submit({
            "decision": "SELL",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 92.00,
            "replace_open_orders": False,
            "confidence": 0.90,
            "suggested_notional_usd": 350.0,
            "thesis": "Second scale-out tranche at $92.00 resistance.",
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"HYPEUSDC": hl_inst})

        assert ladder_rec["status"] == "EXECUTED"
        hl_inst.place.assert_called_once()

    # Lot-size rounded small order ($10.00 requested -> 0.11 * $84.00 = $9.24 resting) is also recognized as duplicate
    hl_inst.open_orders.return_value = [
        {
            "oid": 592714999999,
            "side": "B",
            "limitPx": "84.00",
            "sz": "0.11",
            "origSz": "0.11",
            "cloid": "0x2708f6bd78122f4b86a9ba9643d508d8",
        }
    ]
    assert find_duplicate_ai_open_limit_order(
        hl_inst, "BUY", 84.00, 10.00, known_ai_order_ids={"592714999999"}
    ) == "592714999999"

    # Superseded canceled intent on quote-compatible alias (HYPEUSDC vs HYPEUSD) is deduplicated in summarize_recent_ai_intents
    alias_intents = [
        {
            "intent_id": "krk_old_canceled",
            "timestamp": 1793660000.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 80.0,
            "suggested_notional_usd": 100.0,
            "status": "EXECUTED",
            "execution_payload": {"ordertxid": "KRK_OLD_CANC", "status": "CANCELED", "vol_exec": "0.0"},
        },
        {
            "intent_id": "krk_new_resting",
            "timestamp": 1793660300.0,
            "decision": "BUY",
            "symbol": "HYPEUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 81.0,
            "suggested_notional_usd": 100.0,
            "status": "EXECUTED",
            "execution_payload": {"ordertxid": "KRK_NEW_OPEN", "status": "OPEN", "vol_exec": "0.0"},
        },
    ]
    sum_alias = summarize_recent_ai_intents(
        alias_intents, "crypto", 1793660400.0, extract_intent_notional,
        open_orders=[{"venue": "kraken", "symbol": "HYPEUSD", "side": "BUY", "order_id": "KRK_NEW_OPEN", "price": 81.0}],
    )
    assert [x.get("order_id") for x in sum_alias] == ["KRK_NEW_OPEN"]



def test_reconcile_canceled_prior_open_orders_and_carried_resting_multi_tranche(tmp_path):

    now_ts = 1793660000.0
    intents = [
        {
            "intent_id": "intent_old_replaced",
            "timestamp": now_ts - 3600.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 41.0,
            "reference_price": 41.2,
            "suggested_notional_usd": 120.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "HL_OLD_1", "status": "NEW", "msg": "resting", "executedQty": "0.0"},
        },
        {
            "intent_id": "intent_new_replacer",
            "timestamp": now_ts - 1800.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 41.5,
            "reference_price": 41.6,
            "suggested_notional_usd": 120.0,
            "status": "EXECUTED",
            "canceled_prior_open_orders": ["HL_OLD_1"],
            "execution_payload": {"orderId": "HL_OPEN_2", "status": "NEW", "price": "41.5", "executedQty": "0.0"},
        },
        {
            "intent_id": "intent_blocked_latest",
            "timestamp": now_ts - 600.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 41.6,
            "reference_price": 41.7,
            "suggested_notional_usd": 120.0,
            "status": "BLOCKED_BY_GUARD",
            "execution_payload": {"guard": "G_QLIMIT1"},
        },
        {
            "intent_id": "intent_arb_tranche_1",
            "timestamp": now_ts - 1200.0,
            "decision": "SELL",
            "symbol": "ARBUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 0.1628,
            "reference_price": 0.1610,
            "suggested_notional_usd": 120.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "562350381", "status": "NEW", "price": "0.1628", "executedQty": "0.0"},
        },
        {
            "intent_id": "intent_arb_tranche_2",
            "timestamp": now_ts - 10.0,
            "decision": "SELL",
            "symbol": "ARBUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 0.1598,
            "reference_price": 0.1585,
            "suggested_notional_usd": 85.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": "562352955", "status": "NEW", "price": "0.1598", "executedQty": "0.0"},
        },
    ]

    changed = reconcile_intents_from_execution_audit(intents, str(tmp_path))
    assert changed is True
    assert intents[0]["execution_payload"]["status"] == "CANCELED"
    assert intents[0]["execution_payload"]["reconciled_terminal"] is True
    assert "msg" not in intents[0]["execution_payload"]

    open_orders = [
        {"venue": "hyperliquid", "symbol": "HYPEUSDC", "side": "BUY", "order_id": "HL_OPEN_2", "price": 41.5, "by": "AI"},
        {"venue": "binance", "symbol": "ARBUSDC", "side": "SELL", "order_id": "562350381", "price": 0.1628},
        {"venue": "binance", "symbol": "ARBUSDC", "side": "SELL", "order_id": "562352955", "price": 0.1598},
    ]
    last_st = build_last_cycle_execution_status(
        intents, "crypto", now_ts, extract_intent_notional, recent_orders={}, open_orders=open_orders
    )
    assert isinstance(last_st, list)
    assert [x.get("order_id") for x in last_st] == ["HL_OPEN_2", "562350381", "562352955"]
    assert all(x["status"] == "OPEN_RESTING" for x in last_st)

    # Partial fill in audit does not prematurely lock reconciled_terminal=True before final FILLED audit arrives,
    # and a non-fill cancel audit does not overwrite a fill audit on the same intent.
    audit_file = tmp_path / "execution_audit_2026-11-03.jsonl"
    audit_file.write_text(
        json.dumps({
            "ts": now_ts - 5.0,
            "event": "order_terminal",
            "intent_id": "intent_arb_tranche_1",
            "order_id": "562350381",
            "venue_status": "PARTIALLY_FILLED",
            "status": "partially_filled",
            "filled_qty": "250.0",
            "price": "0.1628",
            "cost": "40.70",
        }) + "\n",
        encoding="utf-8",
    )
    assert reconcile_intents_from_execution_audit(intents, str(tmp_path)) is True
    assert intents[3]["execution_payload"]["status"] == "PARTIALLY_FILLED"
    assert intents[3]["execution_payload"]["executedQty"] == "250.0"
    assert "reconciled_terminal" not in intents[3]["execution_payload"]
    # Second pass without new audit events does not report a spurious state change
    assert reconcile_intents_from_execution_audit(intents, str(tmp_path)) is False

    # Subsequent FILLED event (plus a trailing non-fill cancel event) transitions intent to terminal FILLED
    audit_file.write_text(
        audit_file.read_text(encoding="utf-8")
        + json.dumps({
            "ts": now_ts - 2.0,
            "event": "order_terminal",
            "intent_id": "intent_arb_tranche_1",
            "order_id": "562350381",
            "venue_status": "FILLED",
            "status": "closed",
            "filled_qty": "737.1",
            "price": "0.1628",
            "cost": "120.0",
        }) + "\n"
        + json.dumps({
            "ts": now_ts - 1.0,
            "event": "order_terminal_retry",
            "intent_id": "intent_arb_tranche_1",
            "order_id": "562350381",
            "venue_status": "CANCELED",
            "status": "canceled",
            "filled_qty": "0.0",
        }) + "\n",
        encoding="utf-8",
    )
    assert reconcile_intents_from_execution_audit(intents, str(tmp_path)) is True
    assert intents[3]["execution_payload"]["status"] == "FILLED"
    assert intents[3]["execution_payload"]["executedQty"] == "737.1"
    assert intents[3]["execution_payload"]["reconciled_terminal"] is True


def test_reconcile_prior_cancel_shortcut_is_scoped_to_the_canceling_venue_and_symbol(tmp_path):
    """canceled_prior_open_orders closes only same venue/symbol intents; an equal order ID elsewhere stays reconcilable."""
    now_ts = 1793660000.0

    def _resting_intent(intent_id, symbol, order_id):
        return {
            "intent_id": intent_id,
            "timestamp": now_ts - 600.0,
            "decision": "BUY",
            "symbol": symbol,
            "venue": "binance",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "execution_payload": {"orderId": order_id, "status": "NEW", "executedQty": "0.0"},
        }

    replaced = _resting_intent("intent_btc_replaced", "BTCUSDC", "731")
    other_symbol = _resting_intent("intent_tao_live", "TAOUSDC", "731")
    replacer = _resting_intent("intent_btc_replacer", "BTCUSDC", "999")
    replacer["timestamp"] = now_ts - 60.0
    replacer["canceled_prior_open_orders"] = ["731"]
    intents = [replaced, other_symbol, replacer]

    assert reconcile_intents_from_execution_audit(intents, str(tmp_path)) is True
    assert replaced["execution_payload"]["status"] == "CANCELED"
    assert replaced["execution_payload"]["reconciled_terminal"] is True
    assert other_symbol["execution_payload"]["status"] == "NEW"
    assert "reconciled_terminal" not in other_symbol["execution_payload"]

    # The other symbol's same-ID order stays reconcilable, so its later fill is recorded instead of lost.
    (tmp_path / "execution_audit_2026-11-02.jsonl").write_text(
        json.dumps({
            "ts": now_ts - 5.0,
            "event": "order_terminal",
            "intent_id": "intent_tao_live",
            "order_id": "731",
            "venue_status": "FILLED",
            "status": "closed",
            "filled_qty": "1.0",
            "price": "100.0",
            "cost": "100.0",
        }) + "\n",
        encoding="utf-8",
    )
    assert reconcile_intents_from_execution_audit(intents, str(tmp_path)) is True
    assert other_symbol["execution_payload"]["status"] == "FILLED"
    assert other_symbol["execution_payload"]["executedQty"] == "1.0"


def test_reconcile_prior_cancel_terminal_ts_backfill_is_scoped_to_the_canceling_symbol(tmp_path):
    """terminal_ts backfill prefers the same venue/symbol cancel's timestamp when venue order IDs collide."""
    now_ts = 1793660000.0

    def _resting_intent(intent_id, symbol, order_id, ts):
        return {
            "intent_id": intent_id,
            "timestamp": ts,
            "decision": "BUY",
            "symbol": symbol,
            "venue": "binance",
            "order_type": "LIMIT",
            "status": "EXECUTED",
            "execution_payload": {"orderId": order_id, "status": "NEW", "executedQty": "0.0"},
        }

    btc_replaced = _resting_intent("intent_btc_replaced", "BTCUSDC", "731", now_ts - 600.0)
    tao_replaced = _resting_intent("intent_tao_replaced", "TAOUSDC", "731", now_ts - 600.0)
    btc_replacer = _resting_intent("intent_btc_replacer", "BTCUSDC", "999", now_ts - 300.0)
    btc_replacer["canceled_prior_open_orders"] = ["731"]
    tao_replacer = _resting_intent("intent_tao_replacer", "TAOUSDC", "888", now_ts - 60.0)
    tao_replacer["canceled_prior_open_orders"] = ["731"]
    intents = [btc_replaced, tao_replaced, btc_replacer, tao_replacer]

    assert reconcile_intents_from_execution_audit(intents, str(tmp_path)) is True
    assert btc_replaced["execution_payload"]["status"] == "CANCELED"
    assert btc_replaced["execution_payload"]["terminal_ts"] == now_ts - 300.0
    assert tao_replaced["execution_payload"]["status"] == "CANCELED"
    assert tao_replaced["execution_payload"]["terminal_ts"] == now_ts - 60.0


def test_canceled_id_collision_across_symbols_does_not_skew_buy_caps_or_survival_classification():
    """A BTCUSDC cancel of order ID 731 must not exclude a live TAOUSDC BUY with the same venue ID from the 24h
    BUY caps, nor classify it as canceled-terminal in the survival guards; the same-symbol intent stays excluded."""
    from providers.ai_circuit_breaker import evaluate_ai_intent_circuit_breaker
    from providers.ai_survival_guard import _is_terminal_or_stale_unfilled_intent
    from providers.intent_state import collect_canceled_order_ids

    now_ts = 1793660000.0
    btc_cancel = {
        "intent_id": "intent_btc_replacer",
        "timestamp": now_ts - 60.0,
        "decision": "BUY",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "status": "EXECUTED",
        "execution_payload": {"orderId": "999", "status": "NEW", "executedQty": "0.0"},
        "canceled_prior_open_orders": ["731"],
    }
    tao_buy = {
        "intent_id": "intent_tao_live",
        "timestamp": now_ts - 120.0,
        "decision": "BUY",
        "symbol": "TAOUSDC",
        "venue": "binance",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "clamped_notional_usd": 100.0,
        "execution_payload": {"orderId": "731", "status": "NEW", "executedQty": "0.0"},
    }
    btc_resting = {
        "intent_id": "intent_btc_replaced",
        "timestamp": now_ts - 300.0,
        "decision": "BUY",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "clamped_notional_usd": 100.0,
        "execution_payload": {"orderId": "731", "status": "NEW", "executedQty": "0.0"},
    }
    intents = [btc_cancel, tao_buy, btc_resting]

    canceled = collect_canceled_order_ids(intents)
    assert canceled.matches("731", venue="binance", symbol="BTCUSDC")
    assert not canceled.matches("731", venue="binance", symbol="TAOUSDC")

    _, _, _, metrics = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "next_buy", "decision": "BUY"},
        intents,
        decision="BUY",
        symbol="TAOUSDC",
        venue="binance",
        price=100.0,
        effective_usd=100.0,
        min_notional_usd=10.0,
        now_ts=now_ts,
    )
    assert metrics["daily_sym_buys"] == 1
    assert metrics["daily_buy_notional_usd"] == 100.0

    assert _is_terminal_or_stale_unfilled_intent(tao_buy, canceled, now_ts=now_ts, ref_ts=now_ts - 120.0) is False
    assert _is_terminal_or_stale_unfilled_intent(btc_resting, canceled, now_ts=now_ts, ref_ts=now_ts - 300.0) is True


def test_enforce_intent_order_cleans_up_refused_retry_record_when_second_attempt_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_a, **_kw: None)
    q_file = tmp_path / "order_retry_queue.jsonl"
    l_file = tmp_path / "order_retry_queue.lock"
    monkeypatch.setattr(order_retry, "QUEUE_FILE", str(q_file))
    monkeypatch.setattr(order_retry, "LOCK_FILE", str(l_file))

    q_file.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"id": "refused_attempt0_rec", "intent_id": "intent_1793650000_buy_btcusdc", "submission_state": "refused"},
                {"id": "other_rec", "intent_id": "intent_other", "submission_state": "refused"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    calls = []

    def _dummy_place(**kwargs):
        calls.append(kwargs)
        ctx = kwargs.get("_outcome_context")
        if len(calls) == 1:
            if isinstance(ctx, dict):
                ctx.update({"state": "refused", "reason": "account_cache_not_fresh"})
            return None
        if isinstance(ctx, dict):
            ctx.update({"state": "accepted", "accepted": True})
        return {"orderId": "99887766", "status": "FILLED"}

    intent = {
        "intent_id": "intent_1793650000_buy_btcusdc",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "status": "PENDING",
    }
    execute_enforce_intent_order(
        SimpleNamespace(symbol="BTCUSDC", provider_name="binance", place=_dummy_place),
        intent,
        intent_id="intent_1793650000_buy_btcusdc",
        decision="BUY",
        target_qty=0.01,
        price=70000.0,
        effective_usd=700.0,
        guard_allowed=True,
        guard_reason="",
        thesis="Retest support",
        trade_tag="[AI]",
        now_ts=1793650000.0,
        bypass_guards=set(),
        is_limit=False,
        dispatch_notify_fn=None,
        log=None,
    )

    assert len(calls) == 2
    assert intent["status"] == "EXECUTED"
    remaining = order_retry.load_all()
    assert [r["id"] for r in remaining] == ["other_rec"]


def test_harvest_bot_runtime_states_excludes_executed_and_rejected_ai_intents(tmp_path):

    now_ts = time.time()
    intents_file = tmp_path / "autonomous_trade_intents_state.json"
    intents_file.write_text(
        json.dumps([
            {"intent_id": "intent_done_1", "status": "EXECUTED"},
            {"intent_id": "intent_rej_2", "status": "REJECTED_LOW_CONFIDENCE"},
            {"intent_id": "intent_dup_3", "status": "SKIPPED_DUPLICATE_OPEN_ORDER"},
            {"intent_id": "intent_pending_4", "status": "PENDING"},
        ]),
        encoding="utf-8",
    )
    retry_q = tmp_path / "order_retry_queue.jsonl"
    retry_q.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "id": "r1",
                    "intent_id": "intent_done_1",
                    "symbol": "BTCUSDC",
                    "side": "BUY",
                    "qty": 0.01,
                    "lifecycle": "submit_pending",
                    "created_ts": now_ts - 10,
                },
                {
                    "id": "r2",
                    "intent_id": "intent_rej_2",
                    "symbol": "ETHUSDC",
                    "side": "BUY",
                    "qty": 0.1,
                    "lifecycle": "submit_pending",
                    "created_ts": now_ts - 10,
                },
                {
                    "id": "r3",
                    "intent_id": "intent_dup_3",
                    "symbol": "SOLUSDC",
                    "side": "SELL",
                    "qty": 1.0,
                    "lifecycle": "submit_pending",
                    "created_ts": now_ts - 10,
                },
                {
                    "id": "r4",
                    "intent_id": "intent_pending_4",
                    "symbol": "TAOUSDC",
                    "side": "BUY",
                    "qty": 0.5,
                    "lifecycle": "submit_pending",
                    "created_ts": now_ts - 10,
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res = harvest_bot_runtime_states(str(tmp_path), now_ts=now_ts)
    active_q = res.get("active_retry_queue") or []
    assert [x.get("symbol") for x in active_q] == ["TAOUSDC"]


def _make_tao_inst_with_orders(*, free_fn, price: float, open_orders_fn, cancel_fn=None, params=None):
    prov = SimpleNamespace(
        free_balance=free_fn,
        get_current_price=lambda _symbol: price,
    )
    return SimpleNamespace(
        symbol="TAOUSDC",
        base="TAO",
        quote="USDC",
        provider_name="binance",
        params=params or {},
        _provider=prov,
        open_orders=open_orders_fn,
        cancel_order=cancel_fn or (lambda _oid: False),
    )


def test_process_intent_replace_open_orders_unlocks_bot_order_when_free_remainder_clamped(temp_workspace, monkeypatch):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    locked_state = {"locked_shares": 1.0}

    def _cancel_order(oid):
        if str(oid) == "bot_tp_1":
            locked_state["locked_shares"] = 0.0
            return True
        return False

    inst = _make_tao_inst_with_orders(
        free_fn=lambda asset: (1.24 - locked_state["locked_shares"]) if asset == "TAO" else 500.0,
        price=100.0,
        open_orders_fn=lambda: (
            [{"orderId": "bot_tp_1", "symbol": "TAOUSDC", "side": "SELL", "price": 108.0, "origQty": 1.0, "executedQty": 0.0}]
            if locked_state["locked_shares"] > 0
            else []
        ),
        cancel_fn=_cancel_order,
    )
    monkeypatch.setattr(gw, "resolve_instrument", lambda *_a, **_kw: inst)

    executed_calls = []

    def _fake_exec(inst_arg, intent_arg, **kwargs):
        executed_calls.append(kwargs)
        intent_arg["status"] = "EXECUTED"
        return intent_arg

    monkeypatch.setattr("orchestratorTrade.autonomous_intent_gateway.execute_enforce_intent_order", _fake_exec)

    intent = {
        "intent_id": "intent_replace_bot_tp",
        "symbol": "TAOUSDC",
        "venue": "binance",
        "decision": "SELL",
        "confidence": 0.90,
        "reference_price": 100.0,
        "suggested_notional_usd": 124.0,
        "replace_open_orders": True,
        "status": "PENDING",
    }
    out = gw.process_intent(intent, instruments_map={"BINANCE_TAO": inst})
    assert out["status"] == "EXECUTED"
    assert out.get("canceled_bot_open_orders") == ["bot_tp_1"]
    assert len(executed_calls) == 1
    assert executed_calls[0]["effective_usd"] == pytest.approx(1.24 * round(100.0 * 0.9992, 8))


def test_harvest_tradable_positions_preserves_trailing_peak_for_100pct_locked_sell_and_updates_bcache(tmp_path):
    bcache_file = tmp_path / "venue_balances_state.json"
    bcache_file.write_text("{}", encoding="utf-8")

    inst = _make_tao_inst_with_orders(
        free_fn=lambda asset: 0.0 if str(asset).upper() == "TAO" else 50.0,
        price=400.0,
        params={"trailing.pct": 1.5},
        open_orders_fn=lambda: [
            {
                "orderId": "sell_lock_1",
                "symbol": "TAOUSDC",
                "side": "SELL",
                "price": 420.0,
                "origQty": 1.5,
                "executedQty": 0.0,
                "status": "NEW",
            }
        ],
    )

    prices_and_trends = {"TAOUSDC": {"price": 400.0, "trend": 1, "growth_coefficient": 0.1}}
    trailing_by_venue = {"binance": {"TAOUSDC": {"peak": 440.0}}}
    positions, open_orders, cash_map, _ = harvest_tradable_positions_and_orders(
        {"BINANCE_TAO": inst},
        prices_and_trends,
        {},
        trailing_by_venue,
        known_ai_order_ids=set(),
        gateway_max_usd=250.0,
        cache_dir=str(tmp_path),
    )
    assert len(positions) == 1
    pos = positions[0]
    assert pos["free_base"] == 0.0
    assert pos["locked_base_qty"] == pytest.approx(1.5)
    assert pos["trailing_peak"] == pytest.approx(440.0)
    assert pos["dd_from_peak_pct"] == pytest.approx(-9.09)

    from state_stores.portfolio_positions_state import PortfolioPositionsStateStore

    saved_positions = PortfolioPositionsStateStore.load_dict(str(tmp_path))
    cached_pos = saved_positions["pos:binance:TAOUSDC"]
    assert cached_pos["locked_base_qty"] == pytest.approx(1.5)
    assert cached_pos["trailing_peak"] == pytest.approx(440.0)

    # Verify harvest_bot_runtime_states does NOT classify a 100%-locked SELL position (value_usd=0, locked_base_usd=600) as dust
    ag_path = tmp_path / "assetguardian_state.json"
    ag_path.write_text(
        json.dumps({"symbols": {"TAOUSDC": {"sell": {"pending": False, "reason": "guard_watch"}}}}),
        encoding="utf-8",
    )
    runtime_states = harvest_bot_runtime_states(
        str(tmp_path),
        lambda p: json.loads(open(p, encoding="utf-8").read()) if os.path.exists(p) else None,
        tradable_positions=positions,
    )
    assert "sell" in runtime_states["assetguardian_state"]["TAOUSDC"]

    # Verify allow_empty_inst_recovery preserves step_size/exchange_min_notional_usd when open orders remain,
    # and strips stale locked_* / ghost trailing_peak when open_orders in cached_bals becomes empty
    cached_pos["step_size"] = 0.001
    cached_pos["exchange_min_notional_usd"] = 5.0
    PortfolioPositionsStateStore.upsert_locked(
        PortfolioPositionsStateStore.resolve_path(str(tmp_path)), saved_positions
    )

    rec_positions_with_oo, rec_oo, _, _ = harvest_tradable_positions_and_orders(
        {},
        {"TAOUSDC": {"price": 410.0, "trend": 1, "growth_coefficient": 0.1}},
        {},
        {},
        known_ai_order_ids=set(),
        gateway_max_usd=250.0,
        cache_dir=str(tmp_path),
        allow_empty_inst_recovery=True,
    )
    assert len(rec_positions_with_oo) == 1
    assert rec_positions_with_oo[0]["locked_base_qty"] == pytest.approx(1.5)
    assert rec_positions_with_oo[0]["step_size"] == pytest.approx(0.001)
    assert rec_positions_with_oo[0]["trailing_peak"] == pytest.approx(440.0)

    # Now clear open_orders in cache_order_open_binance.json and recover again -> stale locked_* and ghost trailing_peak (since free_base=0) are stripped
    open_file = tmp_path / "cache_order_open_binance.json"
    open_file.write_text(json.dumps({"items": {"TAOUSDC": []}, "fetchtime": {"TAOUSDC": 1700000000000}, "verified_ts": 1700000000.0}), encoding="utf-8")
    rec_positions_no_oo, _, _, _ = harvest_tradable_positions_and_orders(
        {},
        {"TAOUSDC": {"price": 410.0, "trend": 1, "growth_coefficient": 0.1}},
        {},
        {},
        known_ai_order_ids=set(),
        gateway_max_usd=250.0,
        cache_dir=str(tmp_path),
        allow_empty_inst_recovery=True,
    )
    assert len(rec_positions_no_oo) == 1
    assert "locked_base_qty" not in rec_positions_no_oo[0]
    assert "locked_base_usd" not in rec_positions_no_oo[0]
    assert "replace_max_sell_usd" not in rec_positions_no_oo[0]
    assert "trailing_peak" not in rec_positions_no_oo[0]

# ============================================================================
# Domain Regressions & Input Hygiene (Targeted Validation)
# ============================================================================


def test_autonomousaireconciler_synthesize_and_diagnose_handles_none_bool_nan_in_prices_and_trends_iter56_s4(tmp_path):
    """[ITER56 #4] AutonomousAIReconciler.synthesize_and_diagnose handles None/bool/NaN in prices_and_trends, microstructure, and portfolio_summary."""
    # 4. AutonomousAIReconciler.synthesize_and_diagnose handles None/bool/NaN in prices_and_trends, microstructure, and portfolio_summary
    (tmp_path / "order_guard.conf").write_text("supervisor_mode = shadow\nsupervisor_notify = 0\n", encoding="utf-8")
    (tmp_path / "config.env").write_text("NTFY_TOPIC_GUARD=test-guard\n", encoding="utf-8")
    mock_llm = MagicMock()
    mock_llm.query_json.return_value = {"summary": "OK", "market_trading_decisions": []}
    rec = AutonomousAIReconciler(workspace_dir=str(tmp_path), gemini_auditor=mock_llm)
    snap = TelemetrySensorSnapshot(
        prices_and_trends={
            "BTCUSDC": {
                "price": float("nan"),
                "trend": None,
                "growth_coefficient": None,
                "chg_15m_pct": None,
                "chg_30m_pct": float("nan"),
                "chg_1h_pct": True,
                "chg_3h_pct": None,
                "low_24h": None,
                "high_24h": float("nan"),
                "chg_7d_pct": None,
                "slope_15m": None,
                "slope_3_7m": float("nan"),
                "slope_2_5h": True,
                "trend_3_7m": None,
                "trend_15m": float("nan"),
                "trend_2_5h": True,
                "gradient_recent_fast": True,
                "epsilon": float("nan"),
                "kalman_vel": True,
            }
        },
        microstructure={
            "BTCUSDC": {
                "bid_wall_px": float("nan"),
                "ask_wall_px": True,
            }
        },
        portfolio_summary={
            "total_value_usdc": float("nan"),
            "venue_quote_cash": {"binance:USDC": {"venue": "binance", "asset": "USDC", "free": float("nan")}},
            "recent_orders": {"BTCUSDC": {"last_buy": {"ts_ms": "nan"}, "last_sell": None}},
        },
    )
    logs = LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0)
    res = rec.synthesize_and_diagnose(snap, logs, topic_key="auto_cryptotrade_executor")
    assert res["summary"] == "OK"

def test_autonomousintentgateway__get_live_price_rejects_boolean_true_prices_from_provider_iter65_s3(tmp_path):
    """[ITER65 #3] AutonomousIntentGateway._get_live_price rejects boolean True prices from provider and cache."""
    # 3. AutonomousIntentGateway._get_live_price rejects boolean True prices from provider and cache
    ws = tmp_path / "gw_ws"
    ws.mkdir()
    cache = ws / "cachedb"
    cache.mkdir()
    (ws / "order_guard.conf").write_text(
        "autonomous_trading_mode = shadow\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n",
        encoding="utf-8",
    )
    (cache / "cache_current_price.json").write_text(
        json.dumps({"items": {"BTCUSDC": [[1000, True]]}}),
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb")
    inst = SimpleNamespace(
        symbol="BTCUSDC",
        base="BTC",
        _provider=SimpleNamespace(get_current_price=lambda _s: True),
    )
    assert math.isnan(gw._get_live_price(inst))

def test_autonomousintentgateway_resolve_instrument_rejects_empty_boolean_symbol_venue_and_iter120_s5(monkeypatch, tmp_path):
    """[ITER120 #5] AutonomousIntentGateway.resolve_instrument rejects empty/boolean symbol/venue and process_intent normalizes mode."""
    # 5. AutonomousIntentGateway.resolve_instrument rejects empty/boolean symbol/venue and process_intent normalizes mode
    gw = AutonomousIntentGateway(
        workspace_dir=str(tmp_path),
        mode="shadow",
        max_notional_usd=100.0,
        min_confidence=0.80,
        notify_enabled=False,
    )
    fake_inst = SimpleNamespace(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", enabled=True)
    inst_map = {"BINANCE_BTC": fake_inst}
    assert gw.resolve_instrument("", venue="binance", instruments_map=inst_map) is None
    assert gw.resolve_instrument(True, venue="binance", instruments_map=inst_map) is None
    assert gw.resolve_instrument("BTCUSDC", venue=True, instruments_map=inst_map) is None
    assert gw.resolve_instrument("BTCUSDC", venue="binance", instruments_map=inst_map) is fake_inst

    monkeypatch.setattr(gw, "_get_live_price", lambda _i: 50000.0)
    out = gw.process_intent(
        {
            "intent_id": True,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": None,
            "confidence": 0.90,
            "suggested_notional_usd": 50.0,
        },
        instruments_map=inst_map,
        mode=" SHADOW ",
    )
    assert out["status"] == "OBSERVED_SHADOW"


def test_execution_contract_persistence_shadow_cap_client_id_and_strict_identity_notional(temp_workspace, monkeypatch):
    """Verify gateway execution contract: fail-closed initial save, persisted shadow ceiling on resume,
    client_order_id reconciliation before resubmit, explicit positive notional, and zero prefix collisions."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce", notify_enabled=False)

    ethfi_inst = _make_mock_inst("ETHFIUSDC", base="ETHFI", quote="USDC", venue="binance", price=2.50, free_balance=1000.0)
    btc_inst = _make_mock_inst(
        "BTCUSDC",
        base="BTC",
        quote="USDC",
        venue="binance",
        price=80000.0,
        free_balance=1000.0,
        place_return={"orderId": "ord_btc_1", "status": "FILLED"},
    )
    inst_map = {"BINANCE_ETHFI": ethfi_inst, "BINANCE_BTC": btc_inst}

    # 1. Prefix collision blocked: 'ETH' never resolves to 'ETHFIUSDC', and no executable intent is created
    assert gw.resolve_instrument("ETH", venue="binance", instruments_map=inst_map) is None
    assert (
        gw.submit(
            {"decision": "BUY", "symbol": "ETH", "venue": "binance", "confidence": 0.95, "suggested_notional_usd": 100.0},
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map=inst_map,
        )
        is None
    )
    ethfi_inst.place.assert_not_called()
    assert gw.load_all_intents() == []

    # Ambiguous multi-candidate base match is also rejected rather than picking first
    btc_dup = _make_mock_inst("BTCUSDT", base="BTC", quote="USDT", venue="binance", price=80000.0, free_balance=1000.0)
    assert gw.resolve_instrument("BTC", venue="binance", instruments_map={"B1": btc_inst, "B2": btc_dup}) is None

    # 2. Missing, invalid, zero, or negative notional USD is rejected (never defaults to $2,000 or $10)
    for bad_dec in (
        {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.95},
        {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.95, "suggested_notional_usd": "invalid"},
        {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.95, "suggested_notional_usd": 0},
        {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.95, "suggested_notional_usd": -50.0},
    ):
        assert gw.submit(bad_dec, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map=inst_map) is None
    assert gw.load_all_intents() == []

    bad_preflight = gw.process_intent(
        {"intent_id": "missing_notional_1", "decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.95},
        instruments_map=inst_map,
    )
    assert bad_preflight["status"] == "REJECTED_INVALID_NOTIONAL"
    btc_inst.place.assert_not_called()

    # 3. Initial save returning False aborts before process_intent / venue submission
    with patch("orchestratorTrade.autonomous_intent_gateway.upsert_durable_intent", return_value=False):
        aborted = gw.submit(
            {"decision": "BUY", "symbol": "BTC", "venue": "binance", "confidence": 0.95, "suggested_notional_usd": 150.0},
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map=inst_map,
        )
    assert aborted is None
    btc_inst.place.assert_not_called()

    # 4. Interruption between initial save and processing preserves max_mode='shadow' when resumed in an enforce gateway
    def _boom(*_a, **_kw):
        raise RuntimeError("simulated interruption before execution")

    with patch.object(gw, "process_intent", side_effect=_boom):
        with pytest.raises(RuntimeError, match="simulated interruption"):
            gw.submit(
                {"decision": "BUY", "symbol": "BTC", "venue": "binance", "confidence": 0.95, "suggested_notional_usd": 150.0},
                source="auto_cryptotrade_executor",
                max_mode="shadow",
                instruments_map=inst_map,
            )

    queued = gw.load_all_intents()
    assert len(queued) == 1
    assert queued[0]["symbol"] == "BTCUSDC"
    assert queued[0]["max_mode"] == "shadow"
    assert queued[0]["status"] == "PENDING_EXECUTION"

    gw_enforce_resume = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce", notify_enabled=False)
    monkeypatch.setattr(gw_enforce_resume, "load_tradable_instruments", lambda **_kw: inst_map)
    resumed_shadow = gw_enforce_resume.process_all_pending()
    assert len(resumed_shadow) == 1
    assert resumed_shadow[0]["status"] == "OBSERVED_SHADOW"
    btc_inst.place.assert_not_called()

    # 5. Resuming a claimed enforce intent reconciles an open order carrying AI_<intent_id> without resubmitting
    claimed_id = "intent_1794000001_buy_btcusdc"
    gw.save_all_intents([
        {
            "intent_id": claimed_id,
            "timestamp": 1794000001.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.95,
            "suggested_notional_usd": 160.0,
            "order_type": "LIMIT",
            "limit_price": 79000.0,
            "max_mode": "enforce",
            "status": "PENDING_EXECUTION",
            "history": [],
        }
    ])
    btc_inst.open_orders.return_value = [
        {
            "orderId": "99887766",
            "clientOrderId": f"AI_{claimed_id}",
            "side": "BUY",
            "price": "79000.0",
            "origQty": "0.00202",
            "status": "NEW",
        }
    ]
    resumed_enforce = gw_enforce_resume.process_all_pending()
    assert len(resumed_enforce) == 1
    assert resumed_enforce[0]["status"] == "EXECUTED"
    assert resumed_enforce[0]["execution_payload"]["orderId"] == "99887766"
    assert resumed_enforce[0]["history"][-1]["action"] == "RECONCILED_CLIENT_ORDER_ID"
    btc_inst.place.assert_not_called()


def test_audit_reconciliation_explicit_accepted_unknown_partial_terminal_and_pending_recovery(temp_workspace):
    import json
    from providers.intent_reconciliation import _resolve_intent_execution_details, reconcile_intents_from_execution_audit
    from providers.intent_state import extract_intent_notional

    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    audit_dir = os.path.join(ws, "logger", "execution_audit")
    os.makedirs(audit_dir, exist_ok=True)
    audit_file = os.path.join(audit_dir, "execution_audit_2026-11-12.jsonl")

    # 1. submit_accepted on MARKET order recovers both FAILED and PENDING as accepted (NEW, empty executedQty, no terminal_ts)
    with open(audit_file, "w", encoding="utf-8") as f:
        for iid, oid in (("mkt_failed", "ord_f1"), ("mkt_pending", "ord_p1")):
            f.write(json.dumps({
                "event": "submit_accepted",
                "intent_id": iid,
                "order_id": oid,
                "symbol": "BTCUSDC",
                "venue": "binance",
                "side": "buy",
                "qty": 0.01,
                "price": 80000.0,
                "market": True,
                "ts": 1794500001.0,
            }) + "\n")
        f.write(json.dumps({
            "event": "submit_unknown",
            "intent_id": "mkt_unknown",
            "symbol": "ETHUSDC",
            "venue": "binance",
            "side": "buy",
            "qty": 0.5,
            "client_order_id": "AI_mkt_unknown",
            "failure_reason": "timeout",
            "ts": 1794500002.0,
        }) + "\n")

    intents = [
        {"intent_id": "mkt_failed", "symbol": "BTCUSDC", "venue": "binance", "decision": "BUY", "order_type": "MARKET", "status": "FAILED"},
        {"intent_id": "mkt_pending", "symbol": "BTCUSDC", "venue": "binance", "decision": "BUY", "order_type": "MARKET", "status": "PENDING"},
        {"intent_id": "mkt_unknown", "symbol": "ETHUSDC", "venue": "binance", "decision": "BUY", "order_type": "MARKET", "status": "PENDING"},
    ]
    assert reconcile_intents_from_execution_audit(intents, audit_dir) is True
    # Idempotence when no new audit records arrive
    assert reconcile_intents_from_execution_audit(intents, audit_dir) is False

    for rec_item in (intents[0], intents[1]):
        assert rec_item["status"] == "EXECUTED"
        assert rec_item["history"][-1]["action"] == "RECONCILED_ACCEPTED"
        ep = rec_item["execution_payload"]
        assert ep["status"] == "NEW"
        assert ep["origQty"] == "0.01"
        assert ep["executedQty"] == ""
        assert ep["cummulativeQuoteQty"] == ""
        assert ep["accepted_at"] == pytest.approx(1794500001.0)
        assert "filled_at" not in ep
        assert "terminal_ts" not in ep
        assert "reconciled_terminal" not in ep
        det = _resolve_intent_execution_details(rec_item, 1794500010.0, extract_intent_notional)
        assert det["exec_status"] == "ACCEPTED"
        assert det["filled_qty"] is None
        assert det["fill_px"] is None

    # Unknown submission prevents PENDING re-execution and models UNKNOWN explicitly
    assert intents[2]["status"] == "SUBMIT_UNKNOWN"
    assert intents[2]["history"][-1]["action"] == "RECONCILED_UNKNOWN"
    assert intents[2]["execution_payload"]["status"] == "UNKNOWN"
    assert intents[2]["execution_payload"]["submission_state"] == "unknown"
    intents[2]["execution_payload"]["origQty"] = "7753.6"
    det_unk = _resolve_intent_execution_details(intents[2], 1794500010.0, extract_intent_notional)
    assert det_unk["exec_status"] == "SUBMIT_UNKNOWN"
    assert det_unk["filled_qty"] is None

    gw.save_all_intents(intents)
    mock_btc = _make_mock_inst("BTCUSDC", base="BTC", quote="USDC", price=80000.0, free_balance=5000.0)
    with patch.object(gw, "load_tradable_instruments", return_value={"BTCUSDC": mock_btc}):
        assert gw.process_all_pending() == []
    mock_btc.place.assert_not_called()

    # 2. Partial fill (order_status) advances mkt_failed without setting terminal_ts; mkt_unknown resolves via order_recovered + terminal EXPIRED
    with open(audit_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "order_status",
            "intent_id": "mkt_failed",
            "order_id": "ord_f1",
            "symbol": "BTCUSDC",
            "venue_status": "PARTIALLY_FILLED",
            "status": "partially_filled",
            "filled_qty": 0.004,
            "cost": 320.0,
            "ts": 1794500004.0,
        }) + "\n")
        f.write(json.dumps({
            "event": "order_recovered",
            "intent_id": "mkt_unknown",
            "order_id": "ord_u1",
            "symbol": "ETHUSDC",
            "ts": 1794500005.0,
        }) + "\n")
        f.write(json.dumps({
            "event": "order_terminal",
            "intent_id": "mkt_unknown",
            "order_id": "ord_u1",
            "symbol": "ETHUSDC",
            "venue_status": "EXPIRED",
            "status": "expired",
            "filled_qty": 0.0,
            "ts": 1794500006.0,
        }) + "\n")

    assert reconcile_intents_from_execution_audit(intents, audit_dir) is True
    ep_part = intents[0]["execution_payload"]
    assert ep_part["status"] == "PARTIALLY_FILLED"
    assert ep_part["executedQty"] == "0.004"
    assert ep_part["cummulativeQuoteQty"] == "320.0"
    assert "terminal_ts" not in ep_part
    assert "reconciled_terminal" not in ep_part

    assert intents[2]["status"] == "FAILED"
    assert intents[2]["history"][-1]["action"] == "RECONCILED_TERMINAL"
    assert intents[2]["execution_payload"]["status"] == "EXPIRED"
    assert intents[2]["execution_payload"]["terminal_ts"] == pytest.approx(1794500006.0)
    assert intents[2]["execution_payload"]["reconciled_terminal"] is True

    # 3. Terminal FILLED completes mkt_failed with terminal_ts and reconciled_terminal=True
    with open(audit_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "order_terminal",
            "intent_id": "mkt_failed",
            "order_id": "ord_f1",
            "symbol": "BTCUSDC",
            "venue_status": "FILLED",
            "status": "closed",
            "filled_qty": 0.01,
            "cost": 800.5,
            "ts": 1794500008.0,
        }) + "\n")

    assert reconcile_intents_from_execution_audit(intents, audit_dir) is True
    ep_done = intents[0]["execution_payload"]
    assert ep_done["status"] == "FILLED"
    assert ep_done["executedQty"] == "0.01"
    assert ep_done["cummulativeQuoteQty"] == "800.5"
    assert ep_done["filled_at"] == pytest.approx(1794500008.0)
    assert ep_done["terminal_ts"] == pytest.approx(1794500008.0)
    assert ep_done["reconciled_terminal"] is True
    det_done = _resolve_intent_execution_details(intents[0], 1794500015.0, extract_intent_notional)
    assert det_done["exec_status"] == "FILLED"
    assert det_done["filled_qty"] == pytest.approx(0.01)
    assert det_done["fill_px"] == pytest.approx(80050.0)


def test_explicit_cancel_order_ids_and_abort_replacement_on_cancel_failure(temp_workspace):
    """Explicit cancel_order_ids limits cancellation to listed orders, and cancel refusal/exception aborts replacement."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")

    btc_inst = MagicMock(symbol="BTCUSDC", base="BTC", quote="USDC", provider_name="binance")
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 80000.0
    btc_inst._provider.free_balance.return_value = 5000.0

    # 1. Explicit cancel_order_ids cancels ONLY the identified order (keeping other BUY ladder & protective SELL intact)
    btc_inst.open_orders.return_value = [
        {"orderId": "bot_buy_target", "clientOrderId": "TO_1", "side": "BUY", "price": "79000.0"},
        {"orderId": "bot_buy_keep", "clientOrderId": "TO_2", "side": "BUY", "price": "77500.0"},
        {"orderId": "bot_sell_sl", "clientOrderId": "SD_0123456789abcdef0123456789abcdef", "side": "SELL", "price": "84000.0"},
    ]
    btc_inst.cancel_order.return_value = True
    btc_inst.place.return_value = {"orderId": "ai_new_1", "status": "NEW", "price": "79500.0"}

    norm = normalize_trading_decisions({
        "market_trading_decisions": [
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 79500.0,
                "cancel_bot_open_orders": True,
                "cancel_order_ids": ["bot_buy_target"],
                "confidence": 0.92,
                "suggested_notional_usd": 300.0,
            }
        ]
    })
    assert norm[0]["cancel_order_ids"] == ["bot_buy_target"]

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_targeted = gw.submit(
            norm[0],
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": btc_inst},
        )
    assert rec_targeted["status"] == "EXECUTED"
    assert rec_targeted["cancel_order_ids"] == ["bot_buy_target"]
    assert rec_targeted["canceled_prior_open_orders"] == ["bot_buy_target"]
    btc_inst.cancel_order.assert_called_once_with("bot_buy_target")
    btc_inst.place.assert_called_once()

    # 2. Venue refuses cancellation (returns False) -> gateway aborts replacement and does NOT submit new order
    btc_inst.cancel_order.reset_mock()
    btc_inst.place.reset_mock()
    btc_inst.open_orders.return_value = [
        {"orderId": "ai_old_buy", "clientOrderId": "AI_old_1", "side": "BUY", "price": "78500.0"},
    ]
    btc_inst.cancel_order.return_value = False

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_refused = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79400.0,
            "replace_open_orders": True,
            "confidence": 0.93,
            "suggested_notional_usd": 350.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec_refused["status"] == "FAILED"
    assert rec_refused["failed_cancel_order_ids"] == ["ai_old_buy"]
    assert rec_refused["history"][-1]["action"] == "CANCEL_PRIOR_ORDER_FAILED"
    btc_inst.cancel_order.assert_called_once_with("ai_old_buy")
    btc_inst.place.assert_not_called()

    # 3. Venue raises exception during balance-unlock cancel -> gateway aborts replacement without submitting
    btc_inst.cancel_order.reset_mock()
    btc_inst.place.reset_mock()
    btc_inst._provider.free_balance.return_value = 0.0
    btc_inst.open_orders.return_value = [
        {"orderId": "bot_lock_buy", "clientOrderId": "TO_9", "side": "BUY", "price": "78000.0"},
    ]
    btc_inst.cancel_order.side_effect = RuntimeError("venue cancel timeout")

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_exc = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "MARKET",
            "replace_open_orders": True,
            "confidence": 0.94,
            "suggested_notional_usd": 350.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec_exc["status"] == "FAILED"
    assert rec_exc["failed_cancel_order_ids"] == ["bot_lock_buy"]
    btc_inst.place.assert_not_called()

    # 4. Targeted replacement order already raced to FILLED (absent from open_orders, order_status='closed') -> abort double-buy
    btc_inst.cancel_order.reset_mock()
    btc_inst.cancel_order.side_effect = None
    btc_inst.cancel_order.return_value = True
    btc_inst.place.reset_mock()
    btc_inst._provider.free_balance.return_value = 5000.0
    btc_inst.open_orders.return_value = []
    btc_inst.order_status.return_value = SimpleNamespace(status="closed", filled_qty=0.005)

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_raced = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79600.0,
            "replace_open_orders": True,
            "cancel_order_ids": ["ai_race_filled"],
            "confidence": 0.94,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec_raced["status"] == "FAILED"
    assert rec_raced["failed_cancel_order_ids"] == ["ai_race_filled"]
    btc_inst.place.assert_not_called()

    # 4b. Targeted bot order via cancel_bot_open_orders + cancel_order_ids (without replace_open_orders) also aborts when already FILLED
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_bot_raced = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79600.0,
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["bot_race_filled"],
            "confidence": 0.94,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec_bot_raced["status"] == "FAILED"
    assert rec_bot_raced["failed_cancel_order_ids"] == ["bot_race_filled"]
    btc_inst.place.assert_not_called()

    # 5. Targeted replacement order already canceled with zero fill -> safe to submit replacement; also supports clientOrderId match
    btc_inst.place.reset_mock()
    btc_inst.cancel_order.reset_mock()
    btc_inst.order_status.return_value = SimpleNamespace(status="canceled", filled_qty=0.0)
    btc_inst.open_orders.return_value = [
        {"orderId": "venue_77", "clientOrderId": "TO_CLIENT_77", "side": "BUY", "price": "78800.0"},
    ]

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_ok = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79650.0,
            "replace_open_orders": True,
            "cancel_order_ids": ["ai_already_canceled", "TO_CLIENT_77"],
            "confidence": 0.95,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})

    assert rec_ok["status"] == "EXECUTED"
    assert rec_ok["canceled_prior_open_orders"] == ["venue_77"]
    btc_inst.cancel_order.assert_called_once_with("venue_77")
    btc_inst.place.assert_called_once()

    # 6. Opposite-side bot BUY order that already filled does NOT abort AI SELL replacement,
    #    while a same-side raced fill aborts BEFORE canceling other open orders.
    btc_inst.place.reset_mock()
    btc_inst.cancel_order.reset_mock()
    btc_inst.order_status.side_effect = lambda oid: (
        SimpleNamespace(status="closed", filled_qty=0.5942, side="BUY")
        if oid == "bot_buy_filled"
        else SimpleNamespace(status="closed", filled_qty=0.01, side="SELL")
    )
    btc_inst.open_orders.return_value = [
        {"orderId": "ai_sell_open", "clientOrderId": "AI_sell_1", "side": "SELL", "price": "82000.0"},
    ]
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_opp_filled = gw.submit({
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 81500.0,
            "replace_open_orders": True,
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["bot_buy_filled", "ai_sell_open"],
            "confidence": 0.96,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
    assert rec_opp_filled["status"] == "EXECUTED"
    assert rec_opp_filled["canceled_prior_open_orders"] == ["ai_sell_open"]
    btc_inst.cancel_order.assert_called_once_with("ai_sell_open")
    btc_inst.place.assert_called_once()

    btc_inst.place.reset_mock()
    btc_inst.cancel_order.reset_mock()
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_same_filled = gw.submit({
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 81500.0,
            "replace_open_orders": True,
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["bot_sell_filled", "ai_sell_open"],
            "confidence": 0.96,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
    assert rec_same_filled["status"] == "FAILED"
    assert rec_same_filled["failed_cancel_order_ids"] == ["bot_sell_filled"]
    btc_inst.cancel_order.assert_not_called()
    btc_inst.place.assert_not_called()

    # 7. When monitororder reprices a targeted bot order (old ID canceled with 0 fill, new MO_ order open with
    #    explicit parent-child link), cancel_existing_ai_open_orders cancels the linked replacement and unlocks balance.
    btc_inst.place.reset_mock()
    btc_inst.cancel_order.reset_mock()
    btc_inst.order_status.side_effect = None
    btc_inst.order_status.return_value = SimpleNamespace(status="canceled", filled_qty=0.0, side="SELL")
    btc_inst.open_orders.return_value = [
        {
            "orderId": "10863524639",
            "clientOrderId": "MO_TA_OR_4a2f467af57547fb972a2277_0",
            "replaces_order_id": "10863498235",
            "side": "SELL",
            "price": "64802.1",
        },
    ]
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_repriced = gw.submit({
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 65550.0,
            "replace_open_orders": True,
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["10863498235"],
            "confidence": 0.95,
            "suggested_notional_usd": 400.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
    assert rec_repriced["status"] == "EXECUTED"
    assert rec_repriced["canceled_prior_open_orders"] == ["10863524639"]
    btc_inst.cancel_order.assert_called_once_with("10863524639")
    btc_inst.place.assert_called_once()

    # 8. HOLD decision with cancel_bot_open_orders=True / cancel_order_ids cancels targeted bot open orders
    #    while preserving untargeted AI resting orders and placing no new order.
    btc_inst.place.reset_mock()
    btc_inst.cancel_order.reset_mock()
    btc_inst.open_orders.return_value = [
        {"orderId": "725781222", "clientOrderId": "AI_intent_1794905565_sell_taousdc", "side": "SELL", "price": "196.4"},
        {"orderId": "725793121", "clientOrderId": "RT_BUY_1", "side": "BUY", "price": "189.3"},
        {"orderId": "725793123", "clientOrderId": "RT_SELL_1", "side": "SELL", "price": "191.7"},
    ]
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_hold_cancel = gw.submit({
            "decision": "HOLD",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["725793121", "725793123"],
            "confidence": 0.95,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
    assert rec_hold_cancel is not None
    assert rec_hold_cancel["decision"] == "HOLD_CANCEL"
    assert rec_hold_cancel["status"] == "CANCELED"
    assert rec_hold_cancel["requested_order_ids"] == ["725793121", "725793123"]
    assert rec_hold_cancel["canceled_order_ids"] == ["725793121", "725793123"]
    assert rec_hold_cancel["failed_order_ids"] == []
    assert [c.args[0] for c in btc_inst.cancel_order.call_args_list] == ["725793121", "725793123"]
    btc_inst.place.assert_not_called()

    # 9. Rejected BUY/SELL decisions (low confidence or invalid notional), low-confidence HOLD decisions,
    #    HOLD without explicit cancel_order_ids, HOLD with an already-canceled target order, and BUY with
    #    missing target order alongside an opposite-side MO_ SELL order must NEVER cancel protective SELL orders.
    btc_inst.cancel_order.reset_mock()
    btc_inst.open_orders.return_value = [
        {"orderId": "bot_buy_1", "clientOrderId": "RT_BUY_1", "side": "BUY", "price": "189.3"},
        {"orderId": "725793123", "clientOrderId": "RT_SELL_1", "side": "SELL", "price": "191.7"},
        {"orderId": "mo_sell_tp", "clientOrderId": "MO_AG_SELL_1", "side": "SELL", "price": "195.0"},
    ]
    btc_inst.order_status.return_value = SimpleNamespace(status="canceled", filled_qty=0.0, side="BUY")
    for non_canceling_dec in (
        # Rejected BUY due to confidence < min_confidence
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["bot_buy_1"],
            "confidence": 0.20,
            "suggested_notional_usd": 300.0,
        },
        # Rejected BUY due to invalid notional
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["bot_buy_1"],
            "confidence": 0.95,
            "suggested_notional_usd": 0.0,
        },
        # Rejected HOLD due to confidence < min_confidence
        {
            "decision": "HOLD",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["bot_buy_1"],
            "confidence": 0.20,
        },
        # HOLD without explicit cancel_order_ids
        {
            "decision": "HOLD",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_bot_open_orders": True,
            "confidence": 0.95,
        },
        # HOLD targeting an order ("725793121") already absent/canceled must not wipe untargeted RT_SELL_1 / MO_AG_SELL_1
    ):
        assert gw.submit(
            non_canceling_dec,
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": btc_inst},
        ) is None
    absent_hold_res = gw.submit(
        {
            "decision": "HOLD",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["725793121"],
            "confidence": 0.95,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert absent_hold_res is not None
    assert absent_hold_res["status"] == "CANCEL_NOOP"
    assert absent_hold_res["canceled_order_ids"] == []
    assert absent_hold_res["failed_order_ids"] == []
    btc_inst.cancel_order.assert_not_called()

    # BUY with missing targeted BUY order ("stale_bot_buy_1") must NOT cancel opposite-side MO_AG_SELL_1
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_buy_preserve_mo_sell = gw.submit({
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 190.0,
            "replace_open_orders": True,
            "cancel_bot_open_orders": True,
            "cancel_order_ids": ["stale_bot_buy_1"],
            "confidence": 0.95,
            "suggested_notional_usd": 300.0,
        }, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst})
    assert rec_buy_preserve_mo_sell["status"] == "EXECUTED"
    btc_inst.cancel_order.assert_not_called()


def test_reconcile_resumed_intent_adopts_already_filled_order_via_client_id_without_duplicate_place(temp_workspace, monkeypatch):
    """Resumed enforce intents adopt orders that already filled on the venue (absent from open_orders) via order_by_client_id, while 0-fill canceled orders still execute."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce", notify_enabled=False)
    btc_inst = _make_mock_inst(
        "BTCUSDC",
        base="BTC",
        quote="USDC",
        venue="binance",
        price=80000.0,
        free_balance=1000.0,
        place_return={"orderId": "ord_retry_ok", "status": "FILLED"},
    )
    inst_map = {"BINANCE_BTC": btc_inst}
    monkeypatch.setattr(gw, "load_tradable_instruments", lambda **_kw: inst_map)

    # 1. Filled order absent from open_orders() is recovered via _provider.order_by_client_id -> no duplicate place()
    filled_id = "intent_1795000001_buy_btcusdc"
    gw.save_all_intents([
        {
            "intent_id": filled_id,
            "timestamp": 1795000001.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.95,
            "suggested_notional_usd": 160.0,
            "order_type": "MARKET",
            "max_mode": "enforce",
            "status": "PENDING_EXECUTION",
            "history": [],
        }
    ])
    btc_inst.open_orders.return_value = []
    del btc_inst.order_by_client_id  # As on the real Instrument: the lookup by client ID lives on the provider.
    btc_inst._provider.order_by_client_id = MagicMock(
        return_value={
            "orderId": "fill_771",
            "clientOrderId": f"AI_{filled_id}",
            "status": "FILLED",
            "executedQty": "0.002",
        }
    )
    resumed_filled = gw.process_all_pending()
    assert len(resumed_filled) == 1
    assert resumed_filled[0]["status"] == "EXECUTED"
    assert resumed_filled[0]["execution_payload"]["orderId"] == "fill_771"
    assert resumed_filled[0]["history"][-1]["action"] == "RECONCILED_CLIENT_ORDER_ID"
    btc_inst._provider.order_by_client_id.assert_called_once_with("BTCUSDC", f"AI_{filled_id}")
    btc_inst.place.assert_not_called()

    # 2. Canceled order with 0 fill is NOT falsely adopted as EXECUTED -> proceeds to place()
    canceled_id = "intent_1795000002_buy_btcusdc"
    gw.save_all_intents([
        {
            "intent_id": canceled_id,
            "timestamp": 1795000002.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "confidence": 0.95,
            "suggested_notional_usd": 160.0,
            "order_type": "LIMIT",
            "limit_price": 79500.0,
            "max_mode": "enforce",
            "status": "PENDING_EXECUTION",
            "history": [],
        }
    ])
    btc_inst.order_status.return_value = SimpleNamespace(status="canceled", filled_qty=0.0)
    btc_inst._provider.order_by_client_id = MagicMock(
        return_value={
            "orderId": "canc_0",
            "clientOrderId": f"AI_{canceled_id}",
            "status": "CANCELED",
            "executedQty": "0.0",
        }
    )
    resumed_canceled = gw.process_all_pending()
    assert len(resumed_canceled) == 1
    assert resumed_canceled[0]["status"] == "EXECUTED"
    assert resumed_canceled[0]["execution_payload"]["orderId"] == "ord_retry_ok"
    btc_inst.place.assert_called_once()


def test_atomic_rollback_restores_canceled_open_orders_when_replacement_fails_or_is_blocked(temp_workspace):
    """When prior same-side open orders are canceled to unlock credit/balance and the replacement placement
    is subsequently blocked or refused, the canceled order is atomically restored via restore_cancelled_instrument_orders."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce", notify_enabled=False)

    btc_inst = MagicMock(symbol="BTCUSDC", base="BTC", quote="USDC", provider_name="binance")
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 80000.0
    btc_inst._provider.free_balance.return_value = 500.0
    btc_inst.open_orders.return_value = [
        {
            "orderId": "ai_prior_buy_1",
            "clientOrderId": "AI_prior_1",
            "side": "BUY",
            "price": "78500.0",
            "origQty": "0.005",
            "executedQty": "0.0",
        }
    ]
    btc_inst.cancel_order.return_value = True

    place_calls = []

    def _place_side_effect(**kwargs):
        place_calls.append(kwargs)
        if len(place_calls) == 1:
            # Replacement order refused on venue
            ctx = kwargs.get("_outcome_context")
            if isinstance(ctx, dict):
                ctx["state"] = "refused"
                ctx["reason"] = "exchange_filter_failure"
            return None
        # Second call is atomic rollback restoring the canceled order
        return {"orderId": "restored_buy_1", "status": "NEW"}

    btc_inst.place.side_effect = _place_side_effect

    res = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79200.0,
            "replace_open_orders": True,
            "confidence": 0.94,
            "suggested_notional_usd": 400.0,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )

    assert res["status"] == "FAILED"
    assert res["canceled_prior_open_orders"] == ["ai_prior_buy_1"]
    assert res["restored_prior_open_orders"] == 1
    assert "restored_buy_1" in res.get("restored_ai_order_ids", [])
    assert len(place_calls) == 2
    rollback_call = place_calls[1]
    assert rollback_call["side"] == "BUY"
    assert rollback_call["price"] == pytest.approx(78500.0)
    assert rollback_call["qty"] == pytest.approx(0.005)
    assert rollback_call["market"] is False
    assert rollback_call["caller_owns_retry"] is True
    assert rollback_call["smart"] is False
    assert str(rollback_call.get("client_order_id") or "").startswith("AI_")
    # Restored AI order is tracked in known_ai_order_ids so even without clientOrderId on the venue open order
    # it is recognized as actor="AI" on the next cycle.
    known_after_rollback = collect_known_ai_order_ids(gw.load_all_intents())
    assert "restored_buy_1" in known_after_rollback
    assert rc.resolve_order_actor({"orderId": "restored_buy_1", "side": "BUY", "price": "78500.0"}, known_after_rollback) == "AI"

    # 2. Verify zero double-cancel when initial AI cancel pass is followed by balance-unlock pass on static open_orders
    btc_inst.cancel_order.reset_mock()
    place_calls.clear()
    btc_inst._provider.free_balance.side_effect = [100.0, 500.0, 500.0]
    btc_inst.open_orders.return_value = [
        {
            "orderId": "ai_prior_buy_1",
            "clientOrderId": "AI_prior_1",
            "side": "BUY",
            "price": "78500.0",
            "origQty": "0.002",
            "executedQty": "0.0",
        },
        {
            "orderId": "bot_prior_buy_2",
            "clientOrderId": "TO_prior_2",
            "side": "BUY",
            "price": "78000.0",
            "origQty": "0.003",
            "executedQty": "0.0",
        },
    ]
    res_no_dup = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79200.0,
            "replace_open_orders": True,
            "confidence": 0.94,
            "suggested_notional_usd": 400.0,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert [c.args[0] for c in btc_inst.cancel_order.call_args_list] == ["ai_prior_buy_1", "bot_prior_buy_2"]
    assert res_no_dup["restored_prior_open_orders"] == 2

    # 3. Verify ambiguous submission (state='unknown' / submit_ambiguous) does NOT restore canceled orders on top of in-flight order
    place_calls.clear()

    def _place_ambiguous(**kwargs):
        place_calls.append(kwargs)
        ctx = kwargs.get("_outcome_context")
        if isinstance(ctx, dict):
            ctx["state"] = "unknown"
            ctx["reason"] = "submit_ambiguous"
        return None

    btc_inst.place.side_effect = _place_ambiguous
    res_ambig = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 79200.0,
            "replace_open_orders": True,
            "confidence": 0.94,
            "suggested_notional_usd": 400.0,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert res_ambig["status"] == "FAILED"
    assert "restored_prior_open_orders" not in res_ambig
    assert len(place_calls) == 1

    # 4. Verify manual (web_*/MN_*) and trailing-stop (TS_*/TRL_*) orders preserve canonical MN_ / SD_ prefixes on rollback
    import order_lifecycle as ol_mod

    assert rc.resolve_priority_bot_owner("web_abc123") == "manual"
    assert rc.resolve_priority_bot_owner("TS_trail_99") == "trailing_stop"
    assert rc.resolve_owner_cid_prefix("manual") == "MN"
    assert rc.resolve_owner_cid_prefix("trailing_stop") == "SD"
    restored_kwargs = []
    dummy_inst = MagicMock()
    dummy_inst.place.side_effect = lambda **kw: restored_kwargs.append(kw) or {"orderId": f"r_{len(restored_kwargs)}"}
    cnt_restored = ol_mod.restore_cancelled_instrument_orders(
        dummy_inst,
        [
            {"orderId": "m1", "clientOrderId": "web_abc123", "side": "BUY", "price": "75000.0", "origQty": "0.004"},
            {"orderId": "t1", "clientOrderId": "TS_trail_99", "side": "SELL", "price": "85000.0", "origQty": "0.004"},
        ],
        bypass_guards={"all"},
        reason="test_manual_and_ts_rollback",
    )
    assert cnt_restored == 2
    assert str(restored_kwargs[0].get("client_order_id") or "").startswith("MN_")
    assert str(restored_kwargs[1].get("client_order_id") or "").startswith("SD_")

    # 5. extract_executed_qty never reports origQty on UNKNOWN/FAILED payloads and prompt_sections ages stale SUBMIT_UNKNOWN & omits entry_px=None
    from orchestratorOS.supervisor.prompt_sections import _format_portfolio_section, _format_venue_cycle_line
    from providers.order_ohlc_utils import extract_executed_qty

    assert extract_executed_qty({"status": "UNKNOWN", "submission_state": "unknown", "executedQty": "", "origQty": "7753.6"}) == 0.0
    assert extract_executed_qty({"status": "FAILED", "origQty": "12.5"}) == 0.0

    rgnt_cyc_line = _format_venue_cycle_line(
        "t212",
        "RGNT_US_EQ",
        {"qty": 3.93, "cost_usd": 5.64, "avg_cost_px": 1.434575, "entry_price": None, "last_buy_price": 1.43, "last_sell_price": 1.5, "dca_buys": 0, "dd_pct": -15.65},
    )
    assert "entry_px=None" not in rgnt_cyc_line

    sec3c_lines = "\n".join(
        _format_portfolio_section(
            {
                "recent_ai_intents": [
                    {"decision": "SELL", "symbol": "ARBUSDC", "venue": "binance", "status": "SUBMIT_UNKNOWN", "venue_status": "UNKNOWN", "age_h": 59.5},
                    {"decision": "SELL", "symbol": "ARBUSDC", "venue": "binance", "status": "EXECUTED", "venue_status": "OPEN", "order_id": "566749020", "age_h": 0.8},
                ]
            },
            "crypto",
        )
    )
    assert "SUBMIT_UNKNOWN" not in sec3c_lines
    assert "RESTING_IN_BOOK" in sec3c_lines


def test_proposal4c_asymmetric_ai_circuit_breaker_and_replace_churn_cap(tmp_path):
    """Verify 4C standalone asymmetric by=AI circuit-breaker (24h BUY count/notional + 1h micro-replace cap; SELL & HIGH escape)."""
    from botcore import load_key_value_conf
    from orchestratorTrade.autonomous_intent_gateway import ROOT_DIR as GW_ROOT_DIR
    import providers.intent_state as intent_state_mod
    from providers.ai_circuit_breaker import (
        evaluate_ai_intent_circuit_breaker,
        parse_intent_circuit_breaker_config,
    )

    # 0. Strict acyclic decoupling: circuit-breaker SSOT lives in providers.ai_circuit_breaker with zero reverse shims
    assert not hasattr(intent_state_mod, "evaluate_ai_intent_circuit_breaker")
    assert not hasattr(intent_state_mod, "parse_intent_circuit_breaker_config")

    # 1. Versioned order_guard.conf exposes the calibrated circuit-breaker and survival knobs
    root_cfg = load_key_value_conf(GW_ROOT_DIR, GW_ROOT_DIR)
    cb_cfg = parse_intent_circuit_breaker_config(root_cfg)
    assert cb_cfg["max_daily_buys_per_symbol"] == 20
    assert cb_cfg["max_hourly_replaces_per_symbol"] == 10
    assert cb_cfg["replace_min_price_delta_pct"] == pytest.approx(0.25)
    assert cb_cfg["max_daily_buy_notional_usd"] == pytest.approx(30000.0)
    assert cb_cfg["flip_cooldown_min"] == pytest.approx(45.0)
    assert cb_cfg["flip_min_edge_pct"] == pytest.approx(0.40)
    assert cb_cfg["target_ev_fee_mult"] == pytest.approx(2.0)
    assert cb_cfg["min_target_rr"] == pytest.approx(1.0)
    assert cb_cfg["guard_override_min_confidence"] == pytest.approx(0.92)
    assert cb_cfg["risk_budget_nav_pct"] == pytest.approx(45.0)
    # The AI stops at a loss only the lots it bought: no timer and no list is left for another owner's lot.
    assert not any("entry_grace" in key or "stop_loss_owners" in key for key in cb_cfg)
    assert not any("kinematic" in key or "accel" in key for key in cb_cfg)

    # 2. Pure unit tests on evaluate_ai_intent_circuit_breaker
    now_s = 1_795_000_000.0
    prior_12_buys = [
        {
            "intent_id": f"buy_{k}",
            "timestamp": now_s - 600.0 * (k + 1),
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "limit_price": 90000.0,
            "execution_payload": {"orderId": f"ord_{k}", "status": "FILLED", "executedQty": "0.005"},
        }
        for k in range(12)
    ]
    # Relaxed defaults comfortably allow a 7th BUY (6 prior fills + canceled unfilled order must NOT count)
    prior_with_canceled = [
        *prior_12_buys[:6],
        {
            "intent_id": "canceled_buy",
            "timestamp": now_s - 500.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 1500.0,
            "limit_price": 89900.0,
            "execution_payload": {"orderId": "ord_canceled", "status": "CANCELED", "executedQty": "0.0"},
        },
    ]
    ok_7th, usd_7th, rsn_7th, m_7th = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "new_7", "decision": "BUY", "urgency": "NORMAL"},
        prior_with_canceled,
        decision="BUY",
        symbol="BTCUSDC",
        venue="binance",
        price=90000.0,
        effective_usd=500.0,
        min_notional_usd=10.0,
        now_ts=now_s,
    )
    assert ok_7th is True and usd_7th == pytest.approx(500.0) and rsn_7th == ""
    assert m_7th["daily_sym_buys"] == 6 and m_7th["daily_buy_notional_usd"] == pytest.approx(3000.0)

    # 13th BUY on same symbol blocked by per-symbol 24h BUY cap (default 12)
    ok_13, _, rsn_13, _ = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "new_13", "decision": "BUY", "urgency": "NORMAL"},
        prior_12_buys,
        decision="BUY",
        symbol="BTCUSDC",
        venue="binance",
        price=90000.0,
        effective_usd=500.0,
        min_notional_usd=10.0,
        now_ts=now_s,
    )
    assert ok_13 is False and "ai_daily_buy_count_cap" in rsn_13

    # Asymmetric safety: protective SELL on same symbol is NEVER blocked by BUY cap
    ok_sell, usd_sell, rsn_sell, _ = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "prot_sell", "decision": "SELL", "urgency": "NORMAL"},
        prior_12_buys,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=89500.0,
        effective_usd=1500.0,
        min_notional_usd=10.0,
        now_ts=now_s,
    )
    assert ok_sell is True and usd_sell == pytest.approx(1500.0) and rsn_sell == ""

    # Relaxed default $20k notional cap allows $6,500 daily BUY without clamping
    prior_6500 = [
        {
            "intent_id": f"big_{k}",
            "timestamp": now_s - 1000.0 * (k + 1),
            "decision": "BUY",
            "symbol": f"SYM{k}USDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 2000.0,
            "execution_payload": {"orderId": f"big_ord_{k}", "status": "FILLED", "executedQty": "1.0"},
        }
        for k in range(3)
    ]
    ok_rel, usd_rel, rsn_rel, _ = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "relaxed_buy", "decision": "BUY", "urgency": "NORMAL"},
        prior_6500,
        decision="BUY",
        symbol="TAOUSDC",
        venue="binance",
        price=300.0,
        effective_usd=500.0,
        min_notional_usd=10.0,
        now_ts=now_s,
    )
    assert ok_rel is True and usd_rel == pytest.approx(500.0) and rsn_rel == ""

    # Global 24h BUY notional cap smoothly clamps remaining headroom, then blocks when exhausted
    prior_5400 = [
        {
            "intent_id": f"big_{k}",
            "timestamp": now_s - 1000.0 * (k + 1),
            "decision": "BUY",
            "symbol": f"SYM{k}USDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 1800.0,
            "execution_payload": {"orderId": f"big_ord_{k}", "status": "FILLED", "executedQty": "1.0"},
        }
        for k in range(3)
    ]
    ok_clamp, usd_clamp, rsn_clamp, _ = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "clamp_buy", "decision": "BUY", "urgency": "NORMAL"},
        prior_5400,
        decision="BUY",
        symbol="TAOUSDC",
        venue="binance",
        price=300.0,
        effective_usd=1000.0,
        min_notional_usd=10.0,
        now_ts=now_s,
        max_daily_buy_notional_usd=6000.0,
    )
    assert ok_clamp is True and usd_clamp == pytest.approx(600.0) and "ai_daily_buy_notional_clamped" in rsn_clamp

    prior_6000 = [*prior_5400, {"intent_id": "big_4", "timestamp": now_s - 300.0, "decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "status": "EXECUTED", "clamped_notional_usd": 600.0}]
    ok_full, _, rsn_full, _ = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "over_buy", "decision": "BUY", "urgency": "NORMAL"},
        prior_6000,
        decision="BUY",
        symbol="ARBUSDC",
        venue="binance",
        price=1.0,
        effective_usd=200.0,
        min_notional_usd=10.0,
        now_ts=now_s,
        max_daily_buy_notional_usd=6000.0,
    )
    assert ok_full is False and "ai_daily_buy_notional_cap" in rsn_full

    # 3. End-to-end gateway test for 1h micro-replace churn cap (MUST NOT cancel resting order when blocked!)
    (tmp_path / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n"
        "autonomous_trading_max_daily_buys_per_symbol = 6\n"
        "autonomous_trading_max_hourly_replaces_per_symbol = 3\n"
        "autonomous_trading_replace_min_price_delta_pct = 0.50\n"
        "autonomous_trading_max_daily_buy_notional_usd = 6000.0\n",
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path))
    recent_replaces = [
        {
            "intent_id": f"rep_{k}",
            "timestamp": time.time() - 300.0 * (3 - k),
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "order_type": "LIMIT",
            "limit_price": 90000.0 + k * 5.0,
            "replace_open_orders": True,
            "canceled_prior_open_orders": [f"old_ord_{k}"],
            "clamped_notional_usd": 300.0,
            "execution_payload": {"orderId": f"rep_ord_{k}", "status": "CANCELED" if k < 2 else "NEW", "executedQty": "0.0"},
        }
        for k in range(3)
    ]
    gw.save_all_intents(recent_replaces)

    btc_inst = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 90500.0
    btc_inst._provider.free_balance.return_value = 2000.0
    btc_inst.open_orders.return_value = [
        {"orderId": "rep_ord_2", "clientOrderId": "AI_rep_2", "side": "BUY", "price": "90010.0", "origQty": "0.0033", "executedQty": "0.0"}
    ]
    btc_inst.cancel_order.return_value = True
    btc_inst.place.return_value = {"orderId": "new_placed_9", "status": "NEW", "executedQty": "0.0"}

    # 4th micro-replace (+0.05% delta < 0.50%, NORMAL urgency) -> BLOCKED without canceling rep_ord_2!
    rec_micro = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 90050.0,
            "replace_open_orders": True,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_micro["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "ai_hourly_replace_churn_cap" in rec_micro["circuit_breaker_reason"]
    btc_inst.cancel_order.assert_not_called()
    btc_inst.place.assert_not_called()

    # Shadow mode reports guard_allowed=False with the same circuit-breaker reason
    rec_shadow = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 90050.0,
            "replace_open_orders": True,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="shadow",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_shadow["status"] == "OBSERVED_SHADOW"
    assert rec_shadow["history"][-1]["guard_allowed"] is False
    assert "ai_hourly_replace_churn_cap" in rec_shadow["history"][-1]["guard_reason"]

    # Same 4th replace with material price move (>= 0.50%) -> ALLOWED!
    rec_moved = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 89400.0,
            "replace_open_orders": True,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_moved["status"] == "EXECUTED"
    btc_inst.cancel_order.assert_called_once_with("rep_ord_2")
    btc_inst.place.assert_called_once()

    # Urgency=HIGH on BUY no longer bypasses the hourly micro-replace cap (bypass reserved for defensive SELL)
    btc_inst.cancel_order.reset_mock()
    btc_inst.place.reset_mock()
    btc_inst.open_orders.return_value = [
        {"orderId": "new_placed_9", "clientOrderId": "AI_rep_9", "side": "BUY", "price": "89400.0", "origQty": "0.0033", "executedQty": "0.0"}
    ]
    rec_high = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 89450.0,
            "replace_open_orders": True,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "HIGH",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_high["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "ai_hourly_replace_churn_cap" in rec_high["circuit_breaker_reason"]
    btc_inst.place.assert_not_called()


def test_scorecard_cooldown_advisory_mode_allows_ai_override(tmp_path):
    """Advisory scorecard cooldown surfaces the loss-streak signal but lets the AI engine re-enter; survival guards still run."""
    import json
    import time
    from unittest.mock import MagicMock

    from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway

    now_s = 1_795_100_000.0
    losing_history = [
        {"intent_id": "l1_b", "timestamp": now_s - 10800.0, "decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "status": "EXECUTED", "clamped_notional_usd": 1000.0, "execution_payload": {"orderId": "ol1b", "status": "FILLED", "executedQty": "4.76", "avg_fill_price": 210.0}},
        {"intent_id": "l1_s", "timestamp": now_s - 9000.0, "decision": "SELL", "symbol": "TAOUSDC", "venue": "binance", "status": "EXECUTED", "clamped_notional_usd": 1000.0, "execution_payload": {"orderId": "ol1s", "status": "FILLED", "executedQty": "4.76", "avg_fill_price": 205.0}},
        {"intent_id": "l2_b", "timestamp": now_s - 7200.0, "decision": "BUY", "symbol": "ARBUSDC", "venue": "binance", "status": "EXECUTED", "clamped_notional_usd": 500.0, "execution_payload": {"orderId": "ol2b", "status": "FILLED", "executedQty": "3205", "avg_fill_price": 0.156}},
        {"intent_id": "l2_s", "timestamp": now_s - 5400.0, "decision": "SELL", "symbol": "ARBUSDC", "venue": "binance", "status": "EXECUTED", "clamped_notional_usd": 480.75, "execution_payload": {"orderId": "ol2s", "status": "FILLED", "executedQty": "3205", "avg_fill_price": 0.15}},
        {"intent_id": "l3_b", "timestamp": now_s - 3600.0, "decision": "BUY", "symbol": "HYPEUSDC", "venue": "hyperliquid", "status": "EXECUTED", "clamped_notional_usd": 800.0, "execution_payload": {"orderId": "ol3b", "status": "FILLED", "executedQty": "10.0", "avg_fill_price": 80.0}},
    ]
    (tmp_path / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n"
        "autonomous_trading_flip_cooldown_min = 45\n"
        "autonomous_trading_flip_min_edge_pct = 0.90\n"
        "autonomous_trading_max_flips_6h = 2\n"
        "autonomous_trading_scorecard_window_trades = 5\n"
        "autonomous_trading_scorecard_max_loss_streak = 3\n"
        "autonomous_trading_scorecard_cooldown_hours = 4.0\n"
        "autonomous_trading_scorecard_cooldown_mode = advisory\n",
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path))
    live_now = time.time()
    shifted = [{**it, "timestamp": live_now - (now_s - it["timestamp"])} for it in losing_history]
    gw.save_all_intents(shifted)
    (tmp_path / "cachedb" / "prices").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cachedb" / "prices" / "cache_current_price.json").write_text(
        json.dumps({"items": {"HYPEUSDC": 77.5, "BTCUSDC": 70000.0}}), encoding="utf-8",
    )
    btc_inst = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 70000.0
    btc_inst._provider.free_balance.side_effect = lambda a: 3000.0 if a == "USDC" else 0.1
    btc_inst.open_orders.return_value = []
    btc_inst.place.return_value = {"orderId": "buy_advisory_1", "status": "NEW", "executedQty": "0.0"}

    rec = gw.submit(
        {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "order_type": "LIMIT", "limit_price": 69800.0, "confidence": 0.95, "suggested_notional_usd": 500.0, "urgency": "HIGH"},
        source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst},
    )
    # Advisory: cooldown surfaced as a signal, NOT a veto -> AI re-entry allowed; no shadow downgrade.
    assert "ai_scorecard_buy_shadow_cooldown" in rec.get("scorecard_cooldown_advisory", "")
    assert "scorecard_downgraded_to_shadow" not in rec
    assert rec["status"] == "EXECUTED"
    btc_inst.place.assert_called_once()


def test_ping_pong_reclaim_bypass_and_advisory_mode():
    """Confirmed V-reclaim bypasses the flip cooldown; advisory mode lets the AI override edge-less flips."""
    from providers.ai_survival_guard import evaluate_ai_ping_pong_guard

    now_s = 1_795_100_000.0
    # Opposite SELL fill 10m ago @ 50000; new BUY @ 52000 (buy-back higher => negative backward-looking edge).
    hist = [
        {"intent_id": "s1", "timestamp": now_s - 600.0, "decision": "SELL", "symbol": "BTCUSDC", "venue": "binance", "status": "EXECUTED", "execution_payload": {"orderId": "os1", "status": "FILLED", "executedQty": "0.01", "avg_fill_price": 50000.0}},
    ]
    buy_intent = {"intent_id": "b1", "decision": "BUY", "urgency": "NORMAL"}
    common = dict(decision="BUY", symbol="BTCUSDC", venue="binance", price=52000.0, now_ts=now_s, flip_cooldown_min=120.0)

    ok0, r0, _ = evaluate_ai_ping_pong_guard(buy_intent, hist, **common)
    assert ok0 is False and "ai_ping_pong_flip_cooldown" in r0

    ok1, _r1, m1 = evaluate_ai_ping_pong_guard(buy_intent, hist, reclaim_confirmed=True, **common)
    assert ok1 is True and m1.get("flip_cooldown_bypassed_by_reclaim") is True

    ok2, _r2, m2 = evaluate_ai_ping_pong_guard(buy_intent, hist, flip_cooldown_mode="advisory", **common)
    assert ok2 is True and m2.get("flip_cooldown_advisory") is True


def test_ai_ping_pong_guard_and_scorecard_circuit_breaker(tmp_path):
    """Verify deterministic anti-ping-pong flip protection, 6h whipsaw cap, and 48h AI decision scorecard BUY shadow cooldown."""
    from providers.ai_survival_guard import (
        evaluate_ai_decision_scorecard,
        evaluate_ai_ping_pong_guard,
        format_ai_decision_scorecard_line,
    )

    now_s = 1_795_100_000.0

    # 1. Rapid opposite-side flip within 30m without edge (< +0.60%) -> BLOCKED
    recent_buy_fill = [
        {
            "intent_id": "ai_b1",
            "timestamp": now_s - 600.0,  # 10m ago
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "limit_price": 70000.0,
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "o_b1", "status": "FILLED", "executedQty": "0.014", "avg_fill_price": 70000.0},
        }
    ]
    ok_pp, rsn_pp, m_pp = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s1", "decision": "SELL", "urgency": "NORMAL"},
        recent_buy_fill,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70100.0,  # +0.14% < 0.60% min edge
        now_ts=now_s,
    )
    assert ok_pp is False and "ai_ping_pong_flip_cooldown" in rsn_pp
    assert m_pp["flip_ref_actor"] == "AI"

    # Calibrated take-profit >= 0.60% passes immediately (e.g. +0.65% on low-fee venues)
    ok_tp, _, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s2", "decision": "SELL", "urgency": "NORMAL"},
        recent_buy_fill,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70455.0,  # +0.65% >= 0.60%
        now_ts=now_s,
    )
    assert ok_tp is True

    # Intraday noise drop (-1.60% > -2.40% = -4.0 * 0.60%) stays BLOCKED during 120m cooldown even with urgency=HIGH
    ok_noise_hi, rsn_noise_hi, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s3_hi", "decision": "SELL", "urgency": "HIGH"},
        recent_buy_fill,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=68880.0,  # -1.60% > -2.40%
        now_ts=now_s,
    )
    assert ok_noise_hi is False and "ai_ping_pong_flip_cooldown" in rsn_noise_hi

    # Formulaic emergency SELL drop (<= -2.40% = -max(2.0%, 4.0 * 0.60%)) passes immediately
    ok_emg, _, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s3", "decision": "SELL", "urgency": "NORMAL"},
        recent_buy_fill,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=68250.0,  # -2.50% <= -2.40%
        now_ts=now_s,
    )
    assert ok_emg is True

    # After calibrated 120m cooldown elapses (121m), small-edge flip is allowed cleanly
    ok_cd_exp, _, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s_cd", "decision": "SELL", "urgency": "NORMAL"},
        recent_buy_fill,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70100.0,
        now_ts=now_s + 6660.0,  # 121m after fill (fill was 10m before now_s)
    )
    assert ok_cd_exp is True

    # Tight micro-stop invalidation_px breach (-0.50% > -2.40%) does NOT bypass flip cooldown
    plan_buy_fill = [
        {
            **recent_buy_fill[0],
            "invalidation_px": 69700.0,
            "target_px": 72500.0,
        }
    ]
    ok_tight_inv, rsn_tight_inv, m_tight_inv = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s4_tight", "decision": "SELL", "urgency": "NORMAL"},
        plan_buy_fill,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=69650.0,
        spot_price=69650.0,
        now_ts=now_s,
    )
    assert ok_tight_inv is False and "ai_ping_pong_flip_cooldown" in rsn_tight_inv
    assert m_tight_inv.get("plan_invalidation_below_emergency") is True

    # Structural invalidation_px breach (>= emergency_drop_pct, -2.50% <= -2.40%) bypasses flip cooldown immediately
    struct_plan_buy = [{**recent_buy_fill[0], "invalidation_px": 68300.0, "target_px": 73000.0}]
    ok_inv, _, m_inv = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s4", "decision": "SELL", "urgency": "NORMAL"},
        struct_plan_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=68250.0,
        spot_price=68250.0,
        now_ts=now_s,
    )
    assert ok_inv is True and m_inv.get("plan_triggered") == "INVALIDATED" and m_inv.get("flip_bypassed_by_plan") is True

    # Frozen TARGET_HIT always bypasses flip cooldown; frozen INVALIDATED bypasses only on structural drop (not bounced scratch)
    frozen_tgt_buy = [{**plan_buy_fill[0], "resolved_plan_status": "TARGET_HIT"}]
    ok_frz_tgt, _, m_frz_tgt = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_frz_TARGET_HIT", "decision": "SELL", "urgency": "NORMAL"},
        frozen_tgt_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70100.0,
        spot_price=70100.0,
        now_ts=now_s,
    )
    assert ok_frz_tgt is True and m_frz_tgt.get("plan_triggered") == "TARGET_HIT" and m_frz_tgt.get("flip_bypassed_by_plan") is True

    frozen_inv_buy = [{**struct_plan_buy[0], "resolved_plan_status": "INVALIDATED"}]
    ok_frz_bounce, rsn_frz_bounce, m_frz_bounce = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_frz_inv_bounce", "decision": "SELL", "urgency": "NORMAL"},
        frozen_inv_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70100.0,  # bounced back to +0.14% scratch (< +0.60% edge, not an emergency drop) -> blocked
        spot_price=70100.0,
        now_ts=now_s,
    )
    assert ok_frz_bounce is False and "ai_ping_pong_flip_cooldown" in rsn_frz_bounce
    assert m_frz_bounce.get("plan_invalidation_below_emergency") is True

    ok_frz_drop, _, m_frz_drop = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_frz_inv_drop", "decision": "SELL", "urgency": "NORMAL"},
        frozen_inv_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=68250.0,  # -2.50% <= -2.40% structural drop -> bypasses immediately
        spot_price=68250.0,
        now_ts=now_s,
    )
    assert ok_frz_drop is True and m_frz_drop.get("plan_triggered") == "INVALIDATED" and m_frz_drop.get("flip_bypassed_by_plan") is True

    # Unfilled resting LIMIT order does NOT trigger flip cooldown (including status-less Binance/Kraken/HL ACKs)
    unfilled_buy = [
        {
            **recent_buy_fill[0],
            "execution_payload": {"orderId": "o_rest", "status": "NEW", "executedQty": "0.0"},
        },
        {
            "intent_id": "ai_b_ack",
            "timestamp": now_s - 300.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 70000.0,
            "status": "EXECUTED",
            "execution_payload": {"symbol": "BTCUSDC", "orderId": 567222023, "transactTime": 1795099700000},
        },
        {
            "intent_id": "ai_kr_ack",
            "timestamp": now_s - 5000.0,
            "decision": "BUY",
            "symbol": "SPCXxUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 10.0,
            "clamped_notional_usd": 500.0,
            "status": "EXECUTED",
            "execution_payload": {"txid": ["OCKOPE-6YBJP-3IKD27"], "descr": {"order": "buy 50 SPCXxUSD @ limit 10.0"}},
        },
        {
            "intent_id": "ai_hl_rest",
            "timestamp": now_s - 4000.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 65.0,
            "clamped_notional_usd": 500.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": 611083964170, "ok": True, "msg": "resting"},
        },
    ]
    ok_rest, _, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s5", "decision": "SELL", "urgency": "NORMAL"},
        unfilled_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70050.0,
        now_ts=now_s,
    )
    assert ok_rest is True
    sc_unfilled = evaluate_ai_decision_scorecard(
        unfilled_buy,
        now_ts=now_s,
        live_prices={"BTCUSDC": 65000.0, "SPCXxUSD": 8.0, "HYPEUSDC": 50.0},
    )
    assert sc_unfilled["count"] == 0 and sc_unfilled["buy_shadow_active"] is False

    # Reconciled passive LIMIT order placed 3h ago that filled 5m ago enforces cooldown from filled_at
    late_fill_buy = [
        {
            "intent_id": "ai_late_fill",
            "timestamp": now_s - 10800.0,  # staged 3h ago
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 70000.0,
            "status": "EXECUTED",
            "execution_payload": {
                "orderId": "o_late",
                "status": "FILLED",
                "executedQty": "0.01",
                "price": 70000.0,
                "filled_at": now_s - 300.0,  # filled 5m ago
                "reconciled_terminal": True,
            },
        }
    ]
    ok_late, rsn_late, m_late = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_s_late", "decision": "SELL", "urgency": "NORMAL"},
        late_fill_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70050.0,
        now_ts=now_s,
    )
    assert ok_late is False and "ai_ping_pong_flip_cooldown" in rsn_late
    assert m_late["flip_elapsed_min"] == pytest.approx(5.0)

    # Fresh by=BOT fill within 30m also blocks unprofitable reversal
    ok_bot, rsn_bot, m_bot = evaluate_ai_ping_pong_guard(
        {"intent_id": "cur_b_rev", "decision": "BUY", "urgency": "NORMAL"},
        [],
        decision="BUY",
        symbol="BTCUSDC",
        venue="binance",
        price=70020.0,
        now_ts=now_s,
        recent_bot_fill={"ts": now_s - 420.0, "price": 70000.0, "side": "SELL", "actor": "BOT"},
    )
    assert ok_bot is False and "by=BOT" in rsn_bot and m_bot["flip_ref_actor"] == "BOT"

    # 6-hour whipsaw cap (2 flips already happened: BUY -> SELL -> BUY -> 3rd reversal SELL blocked even at +1.2%)
    whipsaw_hist = [
        {
            "intent_id": "w1",
            "timestamp": now_s - 14400.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "ow1", "status": "FILLED", "executedQty": "2.0", "avg_fill_price": 200.0},
        },
        {
            "intent_id": "w2",
            "timestamp": now_s - 10800.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "ow2", "status": "FILLED", "executedQty": "2.0", "avg_fill_price": 205.0},
        },
        {
            "intent_id": "w3",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "ow3", "status": "FILLED", "executedQty": "2.0", "avg_fill_price": 201.0},
        },
    ]
    ok_ws, rsn_ws, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "w4", "decision": "SELL", "urgency": "NORMAL"},
        whipsaw_hist,
        decision="SELL",
        symbol="TAOUSDC",
        venue="binance",
        price=201.5,  # +0.25% edge-less churn, cooldown expired (45m), 3rd flip in 6h -> BLOCKED by cap
        now_ts=now_s,
        flip_cooldown_min=45.0,
    )
    assert ok_ws is False and "ai_ping_pong_whipsaw_cap" in rsn_ws

    # Edge-aware cap: a PROFITABLE reversal (+1.49% >= min_edge) passes beyond the 6h cap.
    ok_ws_profit, rsn_ws_profit, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "w4p", "decision": "SELL", "urgency": "NORMAL"},
        whipsaw_hist,
        decision="SELL",
        symbol="TAOUSDC",
        venue="binance",
        price=204.0,  # +1.49% favorable vs last BUY@201 -> edge-aware cap allows it
        now_ts=now_s,
        flip_cooldown_min=45.0,
    )
    assert ok_ws_profit is True and rsn_ws_profit == ""

    # 2. AI Decision Scorecard: standalone profit-taking SELL never penalized
    standalone_sell = [
        {
            "intent_id": "ss1",
            "timestamp": now_s - 3600.0,
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "oss1", "status": "FILLED", "executedQty": "0.015", "avg_fill_price": 70000.0},
        }
    ]
    sc_empty = evaluate_ai_decision_scorecard(standalone_sell, now_ts=now_s, live_prices={"BTCUSDC": 75000.0})
    assert sc_empty["count"] == 0 and sc_empty["buy_shadow_active"] is False

    # 3 consecutive LOSS outcomes (closed BUY->SELL loss + bad SELL->BUY reload + matured losing BUY MTM) -> BUY shadow cooldown!
    losing_history = [
        # Loss 1: BUY @ 210 -> SELL @ 205 (-2.38%)
        {
            "intent_id": "l1_b",
            "timestamp": now_s - 10800.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "ol1b", "status": "FILLED", "executedQty": "4.76", "avg_fill_price": 210.0},
        },
        {
            "intent_id": "l1_s",
            "timestamp": now_s - 9000.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "ol1s", "status": "FILLED", "executedQty": "4.76", "avg_fill_price": 205.0},
        },
        # Loss 2: losing spot BUY @ 0.156 -> SELL @ 0.150 (-3.85%)
        {
            "intent_id": "l2_b",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "symbol": "ARBUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "ol2b", "status": "FILLED", "executedQty": "3205", "avg_fill_price": 0.156},
        },
        {
            "intent_id": "l2_s",
            "timestamp": now_s - 5400.0,
            "decision": "SELL",
            "symbol": "ARBUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 480.75,
            "execution_payload": {"orderId": "ol2s", "status": "FILLED", "executedQty": "3205", "avg_fill_price": 0.15},
        },
        # Loss 3: matured open BUY @ 80.0 now trading at 77.5 (-3.125%)
        {
            "intent_id": "l3_b",
            "timestamp": now_s - 3600.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "status": "EXECUTED",
            "clamped_notional_usd": 800.0,
            "execution_payload": {"orderId": "ol3b", "status": "FILLED", "executedQty": "10.0", "avg_fill_price": 80.0},
        },
    ]
    sc_bad = evaluate_ai_decision_scorecard(
        losing_history,
        now_ts=now_s,
        live_prices={"hyperliquid:HYPEUSDC": 77.5},
        window_trades=5,
        max_loss_streak=3,
        cooldown_hours=4.0,
    )
    assert sc_bad["count"] == 3 and sc_bad["losses"] == 3 and sc_bad["loss_streak"] == 3
    assert sc_bad["buy_shadow_active"] is True
    assert sc_bad["status"] == "BUY_SHADOW_COOLDOWN"
    assert sc_bad["cooldown_remaining_h"] > 2.5
    sc_line = format_ai_decision_scorecard_line(sc_bad)
    assert "0W/0BE/3L" in sc_line and "BUY_SHADOW_COOLDOWN" in sc_line

    # Cooldown auto-expires once > 4h elapsed from latest loss
    sc_expired = evaluate_ai_decision_scorecard(
        losing_history,
        now_ts=now_s + 4.5 * 3600.0,
        live_prices={"hyperliquid:HYPEUSDC": 77.5},
        window_trades=5,
        max_loss_streak=3,
        cooldown_hours=4.0,
    )
    assert sc_expired["buy_shadow_active"] is False

    # 3. End-to-end gateway test: scorecard downgrades BUY to OBSERVED_SHADOW while allowing protective SELL live
    (tmp_path / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n"
        "autonomous_trading_flip_cooldown_min = 45\n"
        "autonomous_trading_flip_min_edge_pct = 0.90\n"
        "autonomous_trading_max_flips_6h = 2\n"
        "autonomous_trading_scorecard_window_trades = 5\n"
        "autonomous_trading_scorecard_max_loss_streak = 3\n"
        "autonomous_trading_scorecard_cooldown_hours = 4.0\n"
        "autonomous_trading_scorecard_cooldown_mode = enforce\n",
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path))
    live_now = time.time()
    shifted = []
    for it in losing_history:
        dt = now_s - it["timestamp"]
        shifted.append({**it, "timestamp": live_now - dt})
    gw.save_all_intents(shifted)
    (tmp_path / "cachedb" / "prices").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cachedb" / "prices" / "cache_current_price.json").write_text(
        json.dumps({"items": {"HYPEUSDC": 77.5, "BTCUSDC": 70000.0}}),
        encoding="utf-8",
    )

    btc_inst = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 70000.0
    btc_inst._provider.free_balance.side_effect = lambda a: 3000.0 if a == "USDC" else 0.1
    btc_inst.open_orders.return_value = []
    btc_inst.place.return_value = {"orderId": "sell_live_1", "status": "NEW", "executedQty": "0.0"}

    # New BUY during 3L streak -> downgraded to OBSERVED_SHADOW without touching exchange!
    rec_buy_cd = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 69800.0,
            "confidence": 0.95,
            "suggested_notional_usd": 500.0,
            "urgency": "HIGH",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_buy_cd["status"] == "OBSERVED_SHADOW"
    assert "ai_scorecard_buy_shadow_cooldown" in rec_buy_cd.get("scorecard_downgraded_to_shadow", "")
    btc_inst.place.assert_not_called()

    # Protective SELL during the same 3L streak -> still executes live!
    rec_sell_ok = gw.submit(
        {
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 70050.0,
            "confidence": 0.92,
            "suggested_notional_usd": 500.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_sell_ok["status"] == "EXECUTED"
    btc_inst.place.assert_called_once()

    # 4. Regression checks from verification pass:
    # (a) Closed stale AI BUY plan does NOT bypass a fresh by=BOT BUY flip cooldown
    closed_plan_hist = [
        {
            "intent_id": "cp_b1",
            "timestamp": now_s - 86400.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "invalidation_px": 68000.0,
            "execution_payload": {"orderId": "ocp1", "status": "FILLED", "executedQty": "0.01", "avg_fill_price": 70000.0},
        },
        {
            "intent_id": "cp_s1",
            "timestamp": now_s - 43200.0,
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "ocp2", "status": "FILLED", "executedQty": "0.01", "avg_fill_price": 68000.0},
        },
    ]
    ok_stale_plan, rsn_stale_plan, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "cp_s2", "decision": "SELL", "urgency": "NORMAL"},
        closed_plan_hist,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=67500.0,
        spot_price=67500.0,
        now_ts=now_s,
        recent_bot_fill={"ts": now_s - 300.0, "price": 67550.0, "side": "BUY", "actor": "BOT"},
    )
    assert ok_stale_plan is False and "by=BOT" in rsn_stale_plan

    # (b) 6h whipsaw cap MUST still allow emergency crash SELL even when last AI BUY is > 45m old
    ok_ws_crash, _, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "w_crash", "decision": "SELL", "urgency": "NORMAL"},
        whipsaw_hist,  # last BUY @ 201.0 was 2h ago (> 45m flip cooldown)
        decision="SELL",
        symbol="TAOUSDC",
        venue="binance",
        price=190.0,  # -5.47% crash <= -2.25% emergency drop
        now_ts=now_s,
    )
    assert ok_ws_crash is True

    # (c) LIFO matching: harvesting a profitable dip BUY (75k -> 68k -> SELL 70k) scores latest outcome as WIN
    lifo_hist = [
        {
            "intent_id": "lf1",
            "timestamp": now_s - 10800.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "olf1", "status": "FILLED", "executedQty": "0.0067", "avg_fill_price": 75000.0},
        },
        {
            "intent_id": "lf2",
            "timestamp": now_s - 7200.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "olf2", "status": "FILLED", "executedQty": "0.0073", "avg_fill_price": 68000.0},
        },
        {
            "intent_id": "lf3",
            "timestamp": now_s - 1800.0,
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 515.0,
            "execution_payload": {"orderId": "olf3", "status": "FILLED", "executedQty": "0.0073", "avg_fill_price": 70000.0},
        },
    ]
    sc_lifo = evaluate_ai_decision_scorecard(lifo_hist, now_ts=now_s, live_prices={"BTCUSDC": 70000.0})
    assert sc_lifo["wins"] == 1 and sc_lifo["losses"] == 1 and sc_lifo["loss_streak"] == 0

    # (d) Gateway scorecard parses production [[ts_ms, price]] cache_current_price format & isolates crypto vs equities scope
    (tmp_path / "cachedb" / "prices" / "cache_current_price.json").write_text(
        json.dumps({"items": {"HYPEUSDC": [[int(live_now * 1000), 77.5]], "BTCUSDC": [[int(live_now * 1000), 70000.0]]}}),
        encoding="utf-8",
    )
    loaded_px = gw._load_live_prices_for_scorecard("BTCUSDC", "binance", 70000.0)
    assert loaded_px["HYPEUSDC"] == pytest.approx(77.5)

    # 3 T212 equity losses must NOT downgrade a Binance crypto BUY (asset-scope isolation)
    eq_losses = [
        {
            "intent_id": f"eq_l{k}",
            "timestamp": live_now - (3600.0 * (4 - k)),
            "decision": "BUY",
            "symbol": "NVDA_US_EQ",
            "venue": "t212",
            "status": "EXECUTED",
            "clamped_notional_usd": 300.0,
            "execution_payload": {"orderId": f"oeq{k}", "status": "FILLED", "executedQty": "1.5", "avg_fill_price": 200.0},
        }
        for k in range(3)
    ]
    gw.save_all_intents(eq_losses)
    (tmp_path / "cachedb" / "prices" / "cache_current_price.json").write_text(
        json.dumps({"items": {"NVDA_US_EQ": [[int(live_now * 1000), 185.0]], "BTCUSDC": [[int(live_now * 1000), 70000.0]]}}),
        encoding="utf-8",
    )
    btc_inst.place.reset_mock()
    btc_inst.place.return_value = {"orderId": "btc_buy_isolated", "status": "NEW", "executedQty": "0.0"}
    rec_crypto_ok = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 69800.0,
            "confidence": 0.92,
            "suggested_notional_usd": 500.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_crypto_ok["status"] == "EXECUTED"
    btc_inst.place.assert_called_once()

    # (e) _resolve_recent_bot_opposite_fill ignores synthetic ID-less fallbacks (e.g. T212 averagePrice) and non-fills
    fake_t212_inst = MagicMock(symbol="NVDA_US_EQ", provider_name="t212")
    fake_t212_inst._provider.get_orders.return_value = [
        {"side": "BUY", "price": 190.0, "qty": 1.0, "timestamp": int((live_now - 900.0) * 1000)},
        {"orderId": "bot_canc_1", "side": "BUY", "price": 190.0, "status": "CANCELED", "timestamp": int((live_now - 300.0) * 1000)},
    ]
    assert AutonomousIntentGateway._resolve_recent_bot_opposite_fill(fake_t212_inst, "SELL", live_now, []) is None
    fake_t212_inst._provider.get_orders.return_value.extend([
        {"orderId": "ai_known_1", "side": "BUY", "price": 192.0, "status": "FILLED", "timestamp": int((live_now - 120.0) * 1000)},
        {"orderId": "bot_fill_1", "side": "BUY", "price": 191.0, "status": "FILLED", "timestamp": int((live_now - 240.0) * 1000)},
    ])
    known_ai_intents = [{"intent_id": "ai_k1", "execution_payload": {"orderId": "ai_known_1"}}]
    bot_hit = AutonomousIntentGateway._resolve_recent_bot_opposite_fill(fake_t212_inst, "SELL", live_now, known_ai_intents)
    assert bot_hit is not None and bot_hit["actor"] == "BOT" and bot_hit["price"] == pytest.approx(191.0)

    # (f) Real Binance MARKET fills (price='0.00000000' + fills/cummulativeQuoteQty), partial fills, and reconciled LIMIT fill timestamps
    from providers.ai_survival_guard import (
        _extract_intent_exec_price,
        _extract_intent_exec_ts,
        _extract_intent_notional_usd,
    )
    from intelligence.sentiment.collectors.guard_probe_collector import probe_deterministic_guards

    binance_mkt_buy = {
        "intent_id": "bn_mkt_1",
        "timestamp": live_now - 7200.0,
        "decision": "BUY",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "status": "EXECUTED",
        "clamped_notional_usd": 800.0,
        "execution_payload": {
            "orderId": 9001,
            "status": "FILLED",
            "price": "0.00000000",
            "executedQty": "0.005",
            "cummulativeQuoteQty": "400.0",
            "transactTime": int((live_now - 7190.0) * 1000),
            "fills": [{"price": "80000.00000000", "qty": "0.005"}],
        },
    }
    assert _extract_intent_exec_price(binance_mkt_buy) == pytest.approx(80000.0)
    assert _extract_intent_exec_ts(binance_mkt_buy) == pytest.approx(live_now - 7190.0)
    assert _extract_intent_notional_usd(binance_mkt_buy) == pytest.approx(400.0)

    # Placement executed_at must NOT shadow a later resting LIMIT fill_at / RECONCILED_EXECUTED history ts
    reconciled_limit = {
        "intent_id": "lim_rec_1",
        "timestamp": live_now - 10800.0,
        "executed_at": live_now - 10795.0,
        "decision": "BUY",
        "symbol": "TAOUSDC",
        "venue": "binance",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "execution_payload": {"orderId": 9002, "status": "FILLED", "executedQty": "2.0", "filled_at": live_now - 600.0},
    }
    assert _extract_intent_exec_ts(reconciled_limit) == pytest.approx(live_now - 600.0)

    hist_reconciled = {
        "intent_id": "hist_rec_1",
        "timestamp": live_now - 10800.0,
        "decision": "SELL",
        "symbol": "TAOUSDC",
        "venue": "binance",
        "status": "EXECUTED",
        "execution_payload": {"orderId": 9003, "status": "FILLED", "executedQty": "2.0", "cummulativeQuoteQty": "420.0"},
        "history": [{"ts": live_now - 900.0, "action": "RECONCILED_EXECUTED"}],
    }
    assert _extract_intent_exec_price(hist_reconciled) == pytest.approx(210.0)
    assert _extract_intent_exec_ts(hist_reconciled) == pytest.approx(live_now - 900.0)

    # (g) probe_deterministic_guards honors intelligence_guards_mode='off', venue reference='off', and stale micro timestamps
    stale_micro = {
        "ob_imbalance": 0.10,
        "ask_wall_usd": 2_000_000.0,
        "ask_wall_px": 100.5,
        "_ob_raw_ts": live_now - 86400.0 * 3,
        "taker_buy_sell_ratio": 0.50,
        "_whale_ts": live_now - 86400.0 * 3,
    }
    p_stale = probe_deterministic_guards(
        "BTCUSDC", "BUY", 100.0, venue="binance", microstructure_entry=stale_micro, now_ts=live_now, allow_disk_cache=False
    )
    assert p_stale["flags"] == []

    fresh_micro = {
        "ob_imbalance": 0.10,
        "ask_wall_usd": 2_000_000.0,
        "ask_wall_px": 100.5,
        "_ob_raw_ts": live_now - 30.0,
    }
    p_master_off = probe_deterministic_guards(
        "BTCUSDC",
        "BUY",
        100.0,
        venue="binance",
        margins={"intelligence_guards_mode": "off", "default": 1.15},
        microstructure_entry=fresh_micro,
        opposite_fill_px=100.2,
        now_ts=live_now,
        allow_disk_cache=False,
    )
    assert [f["guard"] for f in p_master_off["flags"]] == ["G_PROF"]

    p_ref_off = probe_deterministic_guards(
        "BTCUSDC",
        "BUY",
        100.0,
        venue="binance",
        margins={"intelligence_guards_mode": "off", "binance_buy_reference": "off", "default": 1.15},
        opposite_fill_px=100.2,
        now_ts=live_now,
        allow_disk_cache=False,
    )
    assert p_ref_off["flags"] == []

    # (h) Open BUY_MTM calibration: normal intraday DCA dip (-0.50% above invalidation) NEVER triggers false BUY cooldown,
    # whereas breaching invalidation_px (even at 20m) or maturing (>= 60m) below -1.50% DOES score LOSS.
    dca_dip_open = [
        {
            "intent_id": f"dca_{k}",
            "timestamp": now_s - (2700.0 if k == 0 else 5400.0 + k * 600.0),  # 45m (immature) + 90m/100m (matured)
            "decision": "BUY",
            "symbol": f"SYMDCA{k}USDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "invalidation_px": 97.0,
            "target_px": 106.0,
            "execution_payload": {"orderId": f"odca_{k}", "status": "FILLED", "executedQty": "5.0", "avg_fill_price": 100.0},
        }
        for k in range(3)
    ]
    sc_dca = evaluate_ai_decision_scorecard(
        dca_dip_open,
        now_ts=now_s,
        live_prices={"SYMDCA0USDC": 99.5, "SYMDCA1USDC": 99.5, "SYMDCA2USDC": 99.5},  # -0.50% dip, above 97.0 invalidation
    )
    assert sc_dca["count"] == 2  # 45m tranche still immature (< 60m); 90m & 100m tranches matured as SCRATCH
    assert sc_dca["losses"] == 0 and sc_dca["scratches"] == 2 and sc_dca["buy_shadow_active"] is False

    # Breaching invalidation_px scores LOSS immediately even before 60m maturity (20m old, -0.50% vs 69700 invalidation)
    inv_open = [
        {
            "intent_id": "inv_fast",
            "timestamp": now_s - 1200.0,  # 20m ago
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "invalidation_px": 69700.0,
            "target_px": 73000.0,
            "execution_payload": {"orderId": "oinv_fast", "status": "FILLED", "executedQty": "0.007", "avg_fill_price": 70000.0},
        }
    ]
    sc_inv = evaluate_ai_decision_scorecard(inv_open, now_ts=now_s, live_prices={"BTCUSDC": 69650.0})
    assert sc_inv["count"] == 1 and sc_inv["losses"] == 1 and sc_inv["loss_streak"] == 1
    # Frozen path-invalidated open BUY stays LOSS before 60m maturity even if spot bounces above invalidation_px
    inv_open_frozen = [{**inv_open[0], "resolved_plan_status": "INVALIDATED"}]
    sc_inv_frz = evaluate_ai_decision_scorecard(inv_open_frozen, now_ts=now_s, live_prices={"BTCUSDC": 69850.0})
    assert sc_inv_frz["count"] == 1 and sc_inv_frz["losses"] == 1 and sc_inv_frz["loss_streak"] == 1

    # Closed realized BUY->SELL round-trip at -0.50% STILL scores LOSS (< -0.35% closed threshold)
    closed_small_loss = [
        {
            "intent_id": "csl_b",
            "timestamp": now_s - 3600.0,
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 500.0,
            "execution_payload": {"orderId": "ocsl_b", "status": "FILLED", "executedQty": "2.5", "avg_fill_price": 200.0},
        },
        {
            "intent_id": "csl_s",
            "timestamp": now_s - 1800.0,
            "decision": "SELL",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 497.5,
            "execution_payload": {"orderId": "ocsl_s", "status": "FILLED", "executedQty": "2.5", "avg_fill_price": 199.0},
        },
    ]
    sc_csl = evaluate_ai_decision_scorecard(closed_small_loss, now_ts=now_s)
    assert sc_csl["count"] == 1 and sc_csl["losses"] == 1

    # Zero-fill CANCELED_OR_EXPIRED / FAILED intents must not consume daily BUY budget, and circuit-breaker rejections are terminal
    from providers.ai_circuit_breaker import evaluate_ai_intent_circuit_breaker
    from providers.order_status_ssot import TERMINAL_ACTIVE_INTENT_STATUSES

    assert "rejected_ai_circuit_breaker" in TERMINAL_ACTIVE_INTENT_STATUSES
    zero_fill_non_counted = [
        {
            "intent_id": "zf_1",
            "timestamp": now_s - 600.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 5000.0,
            "execution_payload": {"orderId": "ozf1", "status": "CANCELED_OR_EXPIRED", "executedQty": "0.0"},
        },
        {
            "intent_id": "zf_2",
            "timestamp": now_s - 500.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "clamped_notional_usd": 5000.0,
            "execution_payload": {"orderId": "ozf2", "status": "FAILED", "executedQty": "0.0"},
        },
    ]
    ok_zf, usd_zf, _, m_zf = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "zf_new", "decision": "BUY"},
        zero_fill_non_counted,
        decision="BUY",
        symbol="BTCUSDC",
        venue="binance",
        price=70000.0,
        effective_usd=1000.0,
        min_notional_usd=10.0,
        now_ts=now_s,
        max_daily_buy_notional_usd=5000.0,
    )
    assert ok_zf is True and usd_zf == pytest.approx(1000.0) and m_zf["daily_buy_notional_usd"] == 0.0


def test_fee_aware_ping_pong_and_4b1_negative_ev_target_guard(tmp_path):
    """Verify venue-fee-aware ping-pong thresholds and 4B-1 negative-EV target_px filtering."""
    from providers.ai_survival_guard import (
        evaluate_ai_ping_pong_guard,
        evaluate_ai_target_ev_guard,
        resolve_venue_flip_min_edge_pct,
        resolve_venue_round_trip_fee_bps,
    )

    # 1. Venue SSOT round-trip fees and fee-aware flip minimum edge scaling
    assert resolve_venue_round_trip_fee_bps("kraken", "SPCXxUSD", order_type="LIMIT") == pytest.approx(0.0)
    assert resolve_venue_round_trip_fee_bps("hyperliquid", "HYPEUSDC", order_type="LIMIT") == pytest.approx(8.0)
    assert resolve_venue_round_trip_fee_bps("hyperliquid", "HYPEUSDC", order_type="MARKET") == pytest.approx(14.0)
    assert resolve_venue_round_trip_fee_bps("binance", "BTCUSDC", order_type="LIMIT") == pytest.approx(20.0)
    assert resolve_venue_round_trip_fee_bps("t212", "NVDA_US_EQ", order_type="LIMIT") == pytest.approx(30.0)
    assert resolve_venue_round_trip_fee_bps("kraken", "TAOUSD", order_type="LIMIT") == pytest.approx(32.0)
    assert resolve_venue_round_trip_fee_bps("kraken", "TAOUSD", order_type="MARKET") == pytest.approx(52.0)

    assert resolve_venue_flip_min_edge_pct("kraken", "SPCXxUSD", order_type="LIMIT") == (pytest.approx(0.20), pytest.approx(0.0))
    assert resolve_venue_flip_min_edge_pct("hyperliquid", "HYPEUSDC", order_type="LIMIT") == (pytest.approx(0.36), pytest.approx(8.0))
    assert resolve_venue_flip_min_edge_pct("binance", "BTCUSDC", order_type="LIMIT") == (pytest.approx(0.60), pytest.approx(20.0))
    assert resolve_venue_flip_min_edge_pct("t212", "NVDA_US_EQ", order_type="LIMIT") == (pytest.approx(0.80), pytest.approx(30.0))
    assert resolve_venue_flip_min_edge_pct("kraken", "TAOUSD", order_type="LIMIT") == (pytest.approx(0.84), pytest.approx(32.0))
    assert resolve_venue_flip_min_edge_pct("kraken", "TAOUSD", order_type="MARKET") == (pytest.approx(1.24), pytest.approx(52.0))

    # 2. Ping-pong respects per-venue fee tiers: +0.45% passes on HL LIMIT (0.36%), +0.65% blocks on Kraken Crypto LIMIT (0.84%), +0.25% passes on xStock (0.20%)
    now_s = 1_795_200_000.0
    hl_buy = [{
        "intent_id": "hl_b1",
        "timestamp": now_s - 600.0,
        "decision": "BUY",
        "symbol": "HYPEUSDC",
        "venue": "hyperliquid",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "execution_payload": {"orderId": "ohl1", "status": "FILLED", "executedQty": "10.0", "avg_fill_price": 50.0},
    }]
    ok_hl, _, m_hl = evaluate_ai_ping_pong_guard(
        {"intent_id": "hl_s1", "decision": "SELL", "order_type": "LIMIT", "urgency": "NORMAL"},
        hl_buy,
        decision="SELL",
        symbol="HYPEUSDC",
        venue="hyperliquid",
        price=50.225,  # +0.45% >= 0.36%
        now_ts=now_s,
    )
    assert ok_hl is True and m_hl["effective_flip_min_edge_pct"] == pytest.approx(0.36)

    kr_buy = [{
        "intent_id": "kr_b1",
        "timestamp": now_s - 600.0,
        "decision": "BUY",
        "symbol": "TAOUSD",
        "venue": "kraken",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "execution_payload": {"orderId": "okr1", "status": "FILLED", "executedQty": "2.0", "avg_fill_price": 200.0},
    }]
    ok_kr, rsn_kr, m_kr = evaluate_ai_ping_pong_guard(
        {"intent_id": "kr_s1", "decision": "SELL", "order_type": "LIMIT", "urgency": "NORMAL"},
        kr_buy,
        decision="SELL",
        symbol="TAOUSD",
        venue="kraken",
        price=201.30,  # +0.65% < 0.84% Kraken Crypto LIMIT edge
        now_ts=now_s,
    )
    assert ok_kr is False and "ai_ping_pong_flip_cooldown" in rsn_kr
    assert m_kr["effective_flip_min_edge_pct"] == pytest.approx(0.84)

    xs_buy = [{
        "intent_id": "xs_b1",
        "timestamp": now_s - 600.0,
        "decision": "BUY",
        "symbol": "SPCXxUSD",
        "venue": "kraken",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "execution_payload": {"orderId": "oxs1", "status": "FILLED", "executedQty": "50.0", "avg_fill_price": 10.0},
    }]
    ok_xs, _, m_xs = evaluate_ai_ping_pong_guard(
        {"intent_id": "xs_s1", "decision": "SELL", "order_type": "LIMIT", "urgency": "NORMAL"},
        xs_buy,
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=10.025,  # +0.25% >= 0.20% xStock zero-fee edge
        now_ts=now_s,
    )
    assert ok_xs is True and m_xs["venue_rt_fee_bps"] == pytest.approx(0.0)

    # 3. 4B-1 Negative-EV target_px guard unit tests
    ok_ev_bad, rsn_ev_bad, m_ev_bad = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "NORMAL", "target_px": 200.6, "invalidation_px": 196.0},
        decision="BUY",
        symbol="TAOUSD",
        venue="kraken",
        price=200.0,  # +0.30% < 0.64% (2x 32 bps)
    )
    assert ok_ev_bad is False and "ai_negative_ev_target" in rsn_ev_bad
    assert m_ev_bad["min_target_ev_pct"] == pytest.approx(0.64)

    # Valid Kraken Crypto target (+1.50% >= 0.64%) passes
    ok_ev_good, _, _ = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "NORMAL", "target_px": 203.0, "invalidation_px": 196.0},
        decision="BUY",
        symbol="TAOUSD",
        venue="kraken",
        price=200.0,
    )
    assert ok_ev_good is True

    # Urgency=HIGH still enforces 4B-1 on BUY entries (no breakout bypass), while defensive SELL exits pass
    ok_ev_high_buy, rsn_ev_high_buy, _ = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "HIGH", "target_px": 200.4},
        decision="BUY",
        symbol="TAOUSD",
        venue="kraken",
        price=200.0,
    )
    assert ok_ev_high_buy is False and "ai_negative_ev_target" in rsn_ev_high_buy
    ok_ev_high_sell, _, _ = evaluate_ai_target_ev_guard(
        {"decision": "SELL", "order_type": "LIMIT", "urgency": "HIGH", "target_px": 199.6},
        decision="SELL",
        symbol="TAOUSD",
        venue="kraken",
        price=200.0,
    )
    assert ok_ev_high_sell is True
    ok_ev_notgt, _, _ = evaluate_ai_target_ev_guard(
        {"decision": "SELL", "order_type": "LIMIT", "urgency": "NORMAL"},
        decision="SELL",
        symbol="TAOUSD",
        venue="kraken",
        price=200.0,
    )
    assert ok_ev_notgt is True

    # Hyperliquid LIMIT (+0.30% >= 0.16%) passes while xStock below 0.10% floor blocks
    ok_ev_hl, _, _ = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "NORMAL", "target_px": 50.15},
        decision="BUY",
        symbol="HYPEUSDC",
        venue="hyperliquid",
        price=50.0,
    )
    assert ok_ev_hl is True
    ok_ev_xs_bad, _, _ = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "NORMAL", "target_px": 10.005},
        decision="BUY",
        symbol="SPCXxUSD",
        venue="kraken",
        price=10.0,
    )
    assert ok_ev_xs_bad is False

    # 4. End-to-end gateway enforcement: blocks negative-EV target_px without placing/canceling orders
    (tmp_path / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n"
        "autonomous_trading_target_ev_fee_mult = 2.0\n",
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path))
    tao_inst = MagicMock(symbol="TAOUSD", provider_name="kraken", base="TAO", quote="USD", params={})
    tao_inst._provider.name = "kraken"
    tao_inst._provider.get_current_price.return_value = 200.0
    tao_inst._provider.free_balance.return_value = 2000.0
    tao_inst.open_orders.return_value = []
    tao_inst.place.return_value = {"orderId": "kr_ok_1", "status": "NEW", "executedQty": "0.0"}

    rec_bad = gw.submit(
        {
            "decision": "BUY",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 200.0,
            "target_px": 200.5,  # +0.25% < 0.64% Kraken LIMIT RT EV floor
            "invalidation_px": 195.0,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"TAOUSD": tao_inst},
    )
    assert rec_bad["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "ai_negative_ev_target" in rec_bad["circuit_breaker_reason"]
    tao_inst.place.assert_not_called()

    rec_ok = gw.submit(
        {
            "decision": "BUY",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 200.0,
            "target_px": 204.0,  # +2.00% >= 0.64%
            "invalidation_px": 198.0,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"TAOUSD": tao_inst},
    )
    assert rec_ok["status"] == "EXECUTED"
    tao_inst.place.assert_called_once()


def test_passive_limit_fill_reports_zero_limit_slippage_and_separate_arrival_shortfall():
    """Verify passive LIMIT fills measure slippage_bps vs limit_price while preserving arrival_shortfall_bps vs reference_price."""
    from providers.intent_telemetry import build_last_cycle_execution_status, summarize_recent_ai_intents

    now_s = 1_795_000_000.0
    intents = [
        {
            "intent_id": "lim_sell_arb_1",
            "timestamp": now_s - 4200.0,
            "decision": "SELL",
            "symbol": "ARBUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 0.1201,
            "reference_price": 0.1194,
            "suggested_notional_usd": 240.2,
            "status": "EXECUTED",
            "execution_payload": {
                "orderId": "ARB_LIM_1",
                "status": "FILLED",
                "price": "0.1201",
                "avgPrice": "0.1201",
                "origQty": "2000.0",
                "executedQty": "2000.0",
                "filled_ts": now_s - 30.0,
            },
        }
    ]
    st = build_last_cycle_execution_status(intents, "crypto", now_s, lambda d, default=None: d.get("suggested_notional_usd", default))
    assert isinstance(st, dict)
    assert st["status"] == "FILLED"
    assert st["fill_px"] == pytest.approx(0.1201)
    assert st["limit_px"] == pytest.approx(0.1201)
    assert st["slippage_bps"] == 0.0
    assert st["arrival_shortfall_bps"] == pytest.approx(-58.63, abs=0.05)

    summ = summarize_recent_ai_intents(intents, "crypto", now_s, lambda d, default=None: d.get("suggested_notional_usd", default))
    assert len(summ) == 1
    assert summ[0]["slippage_bps"] == 0.0
    assert summ[0]["arrival_shortfall_bps"] == pytest.approx(-58.63, abs=0.05)


def test_etapa0_gateway_survival_guards_use_persisted_live_venue_fees(tmp_path):
    """Verify Q3: AutonomousIntentGateway feeds live persisted venue fees into 4B-1 EV and anti-ping-pong guards."""
    now_s = time.time()
    (tmp_path / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n"
        "autonomous_trading_target_ev_fee_mult = 2.0\n"
        "autonomous_trading_flip_cooldown_min = 60.0\n"
        "autonomous_trading_flip_min_edge_pct = 0.60\n",
        encoding="utf-8",
    )
    fee_state_path = tmp_path / "cachedb" / "state" / "venue_fee_maintenance_state.json"
    fee_state_path.parent.mkdir(parents=True, exist_ok=True)
    fee_payload = {
        "schema_version": 1,
        "ts": now_s - 60.0,
        "interval_sec": 14400.0,
        "state_max_age_sec": 86400.0,
        "venues": {
            "kraken": {
                "ts": now_s - 60.0,
                "fee_spec": {"fee_tier": "LIVE_VOL", "maker_fee_bps": 22.0, "taker_fee_bps": 38.0},
            },
            "binance": {
                "ts": now_s - 60.0,
                "fee_spec": {"fee_tier": "VIP0", "maker_fee_bps": 10.0, "taker_fee_bps": 10.0},
                "by_symbol": {
                    "BTCUSDC": {"fee_tier": "VIP0_BNB", "maker_fee_bps": 7.5, "taker_fee_bps": 7.12},
                },
            },
        },
    }
    fee_state_path.write_text(json.dumps(fee_payload), encoding="utf-8")

    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path))

    tao_inst = MagicMock(symbol="TAOUSD", provider_name="kraken", base="TAO", quote="USD", params={})
    tao_inst._provider.name = "kraken"
    tao_inst._provider.get_current_price.return_value = 200.0
    tao_inst._provider.free_balance.return_value = 2000.0
    tao_inst.open_orders.return_value = []
    tao_inst.place.return_value = {"orderId": "kr_ok_1", "status": "NEW", "executedQty": "0.0"}

    btc_inst = MagicMock(symbol="BTCUSDC", provider_name="binance", base="BTC", quote="USDC", params={})
    btc_inst._provider.name = "binance"
    btc_inst._provider.get_current_price.return_value = 62000.0
    btc_inst._provider.free_balance.return_value = 5000.0
    btc_inst.open_orders.return_value = []
    btc_inst.place.return_value = {"orderId": "bn_ok_1", "status": "NEW", "executedQty": "0.0"}

    # 1. Kraken live maker=22bps (44bps RT -> 0.88% EV floor) blocks +0.75% target that static 32bps (0.64%) would allow
    rec_kr_block = gw.submit(
        {
            "decision": "BUY",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 200.0,
            "target_px": 201.5,  # +0.75% < 0.88%
            "invalidation_px": 195.0,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"TAOUSD": tao_inst},
    )
    assert rec_kr_block["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "ai_negative_ev_target" in rec_kr_block["circuit_breaker_reason"]
    assert "rt_fee=44bps" in rec_kr_block["circuit_breaker_reason"]
    tao_inst.place.assert_not_called()

    # 2. Binance per-symbol BTCUSDC live maker=7.5bps (15bps RT -> 0.30% EV floor) allows +0.35% target (static 20bps -> 0.40%)
    rec_bn_ok = gw.submit(
        {
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 62000.0,
            "target_px": 62217.0,  # +0.35% >= 0.30%
            "invalidation_px": 61800.0,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert rec_bn_ok["status"] == "EXECUTED"
    btc_inst.place.assert_called_once()

    # 3. Anti-ping-pong guard uses live Kraken 44bps RT -> flip min edge 1.08% (blocks +0.90% flip that static 0.84% would pass)
    gw.save_all_intents([
        {
            "intent_id": "prior_kr_buy_1",
            "timestamp": now_s - 600.0,
            "decision": "BUY",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 200.0,
            "suggested_notional_usd": 300.0,
            "status": "EXECUTED",
            "execution_payload": {
                "orderId": "kr_buy_1",
                "status": "FILLED",
                "executedQty": "1.5",
                "avgPrice": "200.0",
                "filled_ts": now_s - 500.0,
            },
        }
    ])
    tao_inst._provider.get_current_price.return_value = 201.8
    rec_pp_block = gw.submit(
        {
            "decision": "SELL",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 201.8,  # +0.90% < live 1.08% flip edge (static 32bps would be 0.84%)
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"TAOUSD": tao_inst},
    )
    assert rec_pp_block["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "ai_ping_pong" in rec_pp_block["circuit_breaker_reason"]
    tao_inst.place.assert_not_called()

    # 4. Stale fee state (>state_max_age_sec) falls back cleanly to static defaults (Kraken 32bps -> 0.64% allows +0.75%)
    gw.save_all_intents([])
    fee_payload["ts"] = now_s - 10 * 86400.0
    fee_payload["venues"]["kraken"]["ts"] = now_s - 10 * 86400.0
    fee_state_path.write_text(json.dumps(fee_payload), encoding="utf-8")
    tao_inst._provider.get_current_price.return_value = 200.0
    rec_stale_fallback = gw.submit(
        {
            "decision": "BUY",
            "symbol": "TAOUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 200.0,
            "target_px": 201.5,  # +0.75% >= static 0.64%
            "invalidation_px": 199.0,
            "confidence": 0.92,
            "suggested_notional_usd": 300.0,
            "urgency": "NORMAL",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"TAOUSD": tao_inst},
    )
    assert rec_stale_fallback["status"] == "EXECUTED"
    tao_inst.place.assert_called_once()


def test_ping_pong_guard_allows_same_side_continuation_after_already_completed_flip():
    """Verify BUY(t=0) -> SELL(t=10m, valid flip) -> second same-side SELL(t=20m) is NOT falsely blocked as BUY->SELL flip."""
    from providers.ai_survival_guard import evaluate_ai_ping_pong_guard

    now_s = 1_795_000_000.0
    prior_intents = [
        {
            "intent_id": "b1",
            "timestamp": now_s - 1200.0,  # 20m ago
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "limit_price": 70000.0,
            "execution_payload": {"orderId": "o_b1", "status": "FILLED", "executedQty": "0.01", "avg_fill_price": 70000.0},
        },
        {
            "intent_id": "s1",
            "timestamp": now_s - 600.0,  # 10m ago (valid profit-take flip)
            "decision": "SELL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "limit_price": 71000.0,
            "execution_payload": {"orderId": "o_s1", "status": "FILLED", "executedQty": "0.005", "avg_fill_price": 71000.0},
        },
    ]
    # Second same-side SELL at $70,200 (fav vs older BUY is only +0.29% < +0.60%, but latest side is already SELL!)
    allowed, reason, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "s2", "decision": "SELL", "symbol": "BTCUSDC", "venue": "binance", "limit_price": 70200.0},
        prior_intents,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70200.0,
        now_ts=now_s,
    )
    assert allowed is True, f"Same-side continuation SELL was falsely blocked: {reason}"


def test_pre_cancel_submit_cache_gate_and_rollback_stale_cache_retry(temp_workspace, monkeypatch):
    """Verify replace_open_orders never cancels live resting orders when account_cache_not_fresh, and atomic rollback retries transient stale cache."""
    import order_lifecycle as ol_mod
    import providers.intent_execution as ie_mod

    monkeypatch.setattr(ie_mod, "get_stale_cache_retry_delay_sec", lambda _d=None: 0.0)
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce", notify_enabled=False)

    canceled_calls: list[str] = []
    place_calls: list[dict] = []
    fake_prov = SimpleNamespace(
        name="binance",
        get_current_price=lambda _s: 188.0,
        free_balance=lambda _a: 3.15,
        prepare_order_state=lambda: None,
    )
    tao_inst = SimpleNamespace(
        symbol="TAOUSDC",
        base="TAO",
        quote="USDC",
        provider_name="binance",
        _provider=fake_prov,
        _provider_bool_cap=lambda cap, **_kw: cap == "requires_cache_permit",
        open_orders=lambda: [
            {
                "orderId": "727100712",
                "clientOrderId": "AI_prior_tao_buy",
                "side": "BUY",
                "price": "188.80",
                "origQty": "3.1493",
                "executedQty": "0.0",
            }
        ],
        cancel_order=lambda oid: canceled_calls.append(oid) or True,
        place=lambda **kw: place_calls.append(kw) or {"orderId": "new_1"},
    )

    # BUY with replace_open_orders=True must fail closed before canceling prior live BUY orders
    res = gw.submit(
        {
            "decision": "BUY",
            "symbol": "TAOUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 188.40,
            "replace_open_orders": True,
            "confidence": 0.94,
            "suggested_notional_usd": 593.0,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"TAOUSDC": tao_inst},
    )
    assert res["status"] == "FAILED"
    assert res["history"][-1]["reason"] == "account_cache_not_fresh"
    assert canceled_calls == []
    assert place_calls == []

    # SELL exits fail OPEN on stale account cache so protective exits are never trapped
    assert ie_mod.ensure_submit_account_cache_ready(tao_inst, side="SELL") == (True, "")

    # Atomic rollback retries transient account_cache_not_fresh and restores the canceled order
    rb_attempts = []

    def _flaky_rb_place(**kw):
        rb_attempts.append(kw)
        if len(rb_attempts) < 3:
            if isinstance(ctx := kw.get("_outcome_context"), dict):
                ctx["state"] = "refused"
                ctx["reason"] = "account_cache_not_fresh"
            return None
        return {"orderId": "restored_tao_727", "status": "NEW"}

    rb_inst = SimpleNamespace(place=_flaky_rb_place)
    restored_out: list[dict] = []
    cnt = ol_mod.restore_cancelled_instrument_orders(
        rb_inst,
        [{"orderId": "727100712", "clientOrderId": "AI_prior_tao_sell", "side": "SELL", "price": "188.80", "origQty": "3.1493"}],
        bypass_guards={"all"},
        reason="test_stale_cache_rollback",
        restored_orders_out=restored_out,
        retry_delay_sec=0.0,
        sleep_fn=lambda _d: None,
    )
    assert cnt == 1
    assert len(rb_attempts) == 3
    assert restored_out[0]["order_id"] == "restored_tao_727"
    assert restored_out[0]["actor"] == "AI"


def test_tokenized_equity_longterm_sell_survival_guard_and_gateway(tmp_path):
    """Verify SELL-only tokenized equity (SPCXxUSD) long-term holding survival guard blocks premature/panic exits and allows high-conviction multi-day profit exits."""
    from providers.ai_survival_guard import evaluate_ai_tokenized_equity_sell_guard

    now_s = 1_795_530_000.0
    cost_px = 134.844

    # 1. Blocks routine SELL at a loss or small profit (+4.9% < +6.0%), including HIGH urgency with shallow drop (< 8%)
    ok_loss_norm, rsn_loss_norm, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "NORMAL", "target_px": 115.0},
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=130.0,
        confidence=0.96,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_loss_norm is False and "ai_xstock_longterm_min_profit" in rsn_loss_norm

    ok_loss_shallow, rsn_loss_shallow, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "HIGH", "target_px": 122.0},  # -6.15% < 8.0% crash floor
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=130.0,
        confidence=0.96,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_loss_shallow is False and "ai_xstock_longterm_min_profit" in rsn_loss_shallow

    ok_small, rsn_small, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "HIGH", "target_px": 131.0},  # -7.42% < 8.0% crash floor
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=141.5,  # +4.9% < +6.0%
        confidence=0.95,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_small is False and "ai_xstock_longterm_min_profit" in rsn_small

    # 1b. Allows imminent-crash capital-preservation SELL even at a loss ONLY when urgency=HIGH, conf>=0.92, target drop>=8%, and cooldown clear
    ok_crash_lowconf, rsn_crash_lowconf, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "HIGH", "target_px": 115.0},  # -11.54% >= 8.0%
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=130.0,
        confidence=0.90,  # < 0.92 crash floor
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_crash_lowconf is False and "ai_xstock_longterm_min_profit" in rsn_crash_lowconf

    ok_crash, rsn_crash, m_crash = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "HIGH", "target_px": 115.0},  # -11.54% >= 8.0%
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=130.0,
        confidence=0.94,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_crash is True and rsn_crash == ""
    assert m_crash.get("xstock_crash_protection_exit") is True
    assert m_crash["xstock_target_drop_pct"] >= 8.0

    # 2. Fail-closed when active cost basis is unavailable
    ok_nocost, rsn_nocost, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "NORMAL", "target_px": 140.0},
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=160.0,
        confidence=0.95,
        now_ts=now_s,
        cost_basis_px=None,
    )
    assert ok_nocost is False and "ai_xstock_longterm_missing_cost_basis" in rsn_nocost

    # 3. Blocks when profit >= +6% but target_px is missing or drop < 4% (insufficient to clear heavy manual rebuy commission)
    ok_notgt, rsn_notgt, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "NORMAL"},
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=145.0,  # +7.53%
        confidence=0.95,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_notgt is False and "ai_xstock_longterm_missing_target_px" in rsn_notgt

    ok_shallow, rsn_shallow, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "NORMAL", "target_px": 141.0},  # -2.76% < 4.0%
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=145.0,
        confidence=0.95,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_shallow is False and "ai_xstock_longterm_min_target_drop" in rsn_shallow

    # 4. Blocks low confidence (< 0.90) and repeat SELL within 24h cooldown
    ok_conf, rsn_conf, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "NORMAL", "target_px": 138.0},
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=145.0,
        confidence=0.87,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_conf is False and "ai_xstock_longterm_low_confidence" in rsn_conf

    prior_sell = [{
        "intent_id": "xs_prev_sell",
        "timestamp": now_s - 6 * 3600.0,
        "decision": "SELL",
        "symbol": "SPCXxUSD",
        "venue": "kraken",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "execution_payload": {"orderId": "ok1", "status": "FILLED", "executedQty": "5.0", "avg_fill_price": 144.5},
    }]
    ok_cd, rsn_cd, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"intent_id": "xs_new_sell", "decision": "SELL", "urgency": "NORMAL", "target_px": 138.0},
        prior_sell,
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=145.0,
        confidence=0.92,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_cd is False and "ai_xstock_longterm_sell_cooldown" in rsn_cd

    # 5. Allows SELL when profit > +6%, target drop >= 4%, confidence >= 0.90, and cooldown clear
    ok_pass, rsn_pass, m_pass = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "NORMAL", "target_px": 138.0},  # -4.83% drop
        [],
        decision="SELL",
        symbol="SPCXxUSD",
        venue="kraken",
        price=145.0,  # +7.53% profit (> 6%)
        confidence=0.91,
        now_ts=now_s,
        cost_basis_px=cost_px,
    )
    assert ok_pass is True and rsn_pass == ""
    assert m_pass["xstock_profit_pct"] > 6.0
    assert m_pass["xstock_target_drop_pct"] > 4.0

    # 6. Never affects regular crypto or RTH equities
    ok_btc, _, _ = evaluate_ai_tokenized_equity_sell_guard(
        {"decision": "SELL", "urgency": "NORMAL"},
        [],
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=60000.0,
        confidence=0.86,
        now_ts=now_s,
        cost_basis_px=70000.0,
    )
    assert ok_btc is True

    # 7. End-to-end AutonomousIntentGateway blocks premature SPCXxUSD SELL using statedb/bots/kraken/.state_SPCXxUSD.json
    krk_dir = tmp_path / "statedb" / "bots" / "kraken"
    krk_dir.mkdir(parents=True, exist_ok=True)
    (krk_dir / ".state_SPCXxUSD.json").write_text(
        json.dumps({"qty": 24.47, "cost": 3300.0, "entry_price": 134.844}),
        encoding="utf-8",
    )
    (tmp_path / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n"
        "autonomous_trading_xstock_sell_min_profit_pct = 6.0\n"
        "autonomous_trading_xstock_sell_min_target_drop_pct = 4.0\n"
        "autonomous_trading_xstock_sell_min_confidence = 0.90\n"
        "autonomous_trading_xstock_sell_cooldown_hours = 24.0\n"
        "autonomous_trading_xstock_sell_crash_min_target_drop_pct = 8.0\n"
        "autonomous_trading_xstock_sell_crash_min_confidence = 0.92\n",
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path))
    place_calls = []
    spcx_inst = MagicMock(symbol="SPCXxUSD", provider_name="kraken", base="SPCXx", quote="USD", params={})
    spcx_inst._provider.name = "kraken"
    spcx_inst._provider.get_current_price.return_value = 140.0
    spcx_inst._provider.free_balance.return_value = 24.47
    spcx_inst.open_orders.return_value = []
    spcx_inst.place.side_effect = lambda **kw: place_calls.append(kw) or {"orderId": "xs_ok_1", "status": "NEW"}

    res_blk = gw.submit(
        {
            "decision": "SELL",
            "symbol": "SPCXxUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 140.0,  # +3.8% < +12%
            "target_px": 130.0,
            "confidence": 0.95,
            "urgency": "HIGH",
            "suggested_notional_usd": 1000.0,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"SPCXxUSD": spcx_inst},
    )
    assert res_blk["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "ai_xstock_longterm_min_profit" in str(res_blk["history"][-1].get("reason") or "")
    assert place_calls == []

    # 8. End-to-end AutonomousIntentGateway refuses an imminent-crash SELL below cost basis on urgency=HIGH + conf>=0.92 + drop>=8%
    # while the hold-bias floor of the xStock is firm, and permits it when it is not
    spcx_inst._provider.get_current_price.return_value = 127.0

    def _crash_sell():
        return gw.submit(
            {
                "decision": "SELL",
                "symbol": "SPCXxUSD",
                "venue": "kraken",
                "order_type": "LIMIT",
                "limit_price": 127.0,  # -5.8% loss, but imminent crash target_px=114 (-10.2% >= 8.0%)
                "target_px": 114.0,
                "confidence": 0.94,
                "urgency": "HIGH",
                "suggested_notional_usd": 1000.0,
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"SPCXxUSD": spcx_inst},
        )

    assert _crash_sell()["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and place_calls == []
    gw.hold_bias_firm_symbols = frozenset()
    res_crash = _crash_sell()
    assert res_crash["status"] == "EXECUTED"
    assert len(place_calls) == 1

    # 9. With all xstock_sell_* thresholds disabled (=0, live config), normal SPCXxUSD SELL executes without hold gating
    ws_norm = tmp_path / "ws_norm"
    (ws_norm / "statedb" / "bots" / "kraken").mkdir(parents=True, exist_ok=True)
    (ws_norm / "statedb" / "bots" / "kraken" / ".state_SPCXxUSD.json").write_text(
        json.dumps({"qty": 24.47, "cost": 3300.0, "entry_price": 134.844}),
        encoding="utf-8",
    )
    (ws_norm / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n"
        "autonomous_trading_xstock_sell_min_profit_pct = 0.0\n"
        "autonomous_trading_xstock_sell_min_target_drop_pct = 0.0\n"
        "autonomous_trading_xstock_sell_min_confidence = 0.0\n"
        "autonomous_trading_xstock_sell_cooldown_hours = 0.0\n"
        "autonomous_trading_xstock_sell_crash_min_target_drop_pct = 0.0\n"
        "autonomous_trading_xstock_sell_crash_min_confidence = 0.0\n",
        encoding="utf-8",
    )
    gw_norm = AutonomousIntentGateway(workspace_dir=str(ws_norm))
    gw_norm._load_long_horizon_record = lambda symbol: {"adr_7d_pct": 4.4, "high_2d": 141.0}  # Floor 0.75 x 4.4% = 3.3%
    spcx_inst._provider.get_current_price.return_value = 140.0
    res_norm = gw_norm.submit(
        {
            "decision": "SELL",
            "symbol": "SPCXxUSD",
            "venue": "kraken",
            "order_type": "LIMIT",
            "limit_price": 140.0,  # ordinary +3.8% profit, ordinary confidence 0.87
            "target_px": 135.0,
            "invalidation_px": 142.0,
            "confidence": 0.87,
            "urgency": "NORMAL",
            "suggested_notional_usd": 1000.0,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"SPCXxUSD": spcx_inst},
    )
    assert res_norm["status"] == "EXECUTED"
    assert len(place_calls) == 2


def test_gateway_stale_cache_abort_rolls_back_prior_canceled_orders(temp_workspace):
    """If Step-2 balance-unlock aborts on stale account cache, already-canceled Step-1 AI orders must be restored."""
    gw = AutonomousIntentGateway(workspace_dir=str(temp_workspace))
    inst = MagicMock()
    inst.symbol = "BTCUSDC"
    inst.provider_name = "binance"
    intent = {"intent_id": "intent_stale_rollback", "symbol": "BTCUSDC", "venue": "binance", "history": []}
    prior_snaps = [
        {
            "order_id": "prior-ai-1",
            "client_order_id": "AI_intent_old",
            "side": "BUY",
            "price": 69000.0,
            "qty": 0.01,
            "actor": "AI",
        }
    ]
    rollback_calls = []
    with (
        patch(
            "orchestratorTrade.autonomous_intent_gateway.ensure_submit_account_cache_ready",
            return_value=(False, "account_cache_stale:binance"),
        ),
        patch.object(
            gw,
            "_rollback_canceled_orders",
            side_effect=lambda i, it, snaps, **kw: rollback_calls.append((list(snaps), kw.get("reason"))),
        ),
    ):
        ok, cids = gw._cancel_prior_orders_or_abort(
            inst,
            intent,
            intent_id="intent_stale_rollback",
            decision="BUY",
            now_ts=1_795_500_000.0,
            canceled_order_snapshots=prior_snaps,
        )
    assert ok is False and cids == []
    assert intent["status"] == "FAILED"
    assert len(rollback_calls) == 1
    assert rollback_calls[0][0][0]["order_id"] == "prior-ai-1"
    assert prior_snaps == []


def test_circuit_breaker_and_reconciliation_handle_compound_terminal_and_orphan_records(tmp_path):
    """Circuit breaker ignores compound non-fill zero-fill statuses; reconciliation correlates iid=None orphan rows."""
    from providers.ai_circuit_breaker import evaluate_ai_intent_circuit_breaker
    from providers.order_id_context import derive_ai_intent_client_order_id, derive_venue_128bit_client_order_id
    from providers.order_ledger import OrderEventType, OrderLedgerWriter, build_order_event

    now_s = 1_795_500_000.0
    # 1. Compound terminal non-fill status (MINTRADENTLREJECTED) with 0 fill must NOT count toward daily buy cap
    rejected_intents = [
        {
            "intent_id": f"intent_rej_{i}",
            "timestamp": now_s - 60.0 * (i + 1),
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "decision": "BUY",
            "status": "EXECUTED",
            "suggested_notional_usd": 500.0,
            "execution_payload": {"orderId": f"hl_{i}", "status": "MINTRADENTLREJECTED", "executedQty": "0"},
        }
        for i in range(5)
    ]
    ok_cb, _adj_usd, reason_cb, metrics_cb = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "intent_cur", "symbol": "HYPEUSDC", "venue": "hyperliquid", "decision": "BUY"},
        rejected_intents,
        symbol="HYPEUSDC",
        venue="hyperliquid",
        decision="BUY",
        effective_usd=500.0,
        min_notional_usd=10.0,
        price=50.0,
        now_ts=now_s,
        max_daily_buys_per_symbol=2,
        max_daily_buy_notional_usd=1000.0,
    )
    assert ok_cb is True, f"unexpected block: {reason_cb}"
    assert metrics_cb["daily_sym_buys"] == 0

    # 2. Orphan-adopted ledger record with iid=None reconciles via 128-bit Hyperliquid cloid AND via order_id
    cdir = tmp_path / "cachedb"
    audit_dir = tmp_path / "logs" / "execution_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    writer = OrderLedgerWriter(cachedb_dir=str(cdir))
    iid_cloid = "intent_1795500000_hl01"
    hl_cloid = derive_venue_128bit_client_order_id("hyperliquid", derive_ai_intent_client_order_id(iid_cloid))
    writer.record_event(
        OrderEventType.RECONCILED_FILLED.value,
        venue="hyperliquid",
        symbol="HYPEUSDC",
        ts=now_s - 10.0,
        owner="ai_executor",
        side="BUY",
        qty=2.0,
        fq=2.0,
        px=50.0,
        cid=hl_cloid,
        vid="777111",
        vst="FILLED",
        iid=None,
    )
    iid_oid = "intent_1795500000_bn02"
    writer.record_event(
        OrderEventType.STATUS.value,
        venue="hyperliquid",
        symbol="HYPEUSDC",
        ts=now_s - 5.0,
        owner="ai_executor",
        side="BUY",
        qty=1.0,
        px=50.0,
        vid="777222",
        vst="MINTRADENTLREJECTED",
        iid=None,
    )
    intents = [
        {
            "intent_id": iid_cloid,
            "timestamp": now_s - 30.0,
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "decision": "BUY",
            "status": "SUBMIT_UNKNOWN",
            "history": [],
        },
        {
            "intent_id": iid_oid,
            "timestamp": now_s - 20.0,
            "venue": "hyperliquid",
            "symbol": "HYPEUSDC",
            "decision": "BUY",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "777222", "status": "NEW"},
            "history": [],
        },
    ]
    changed = reconcile_intents_from_execution_audit(intents, str(audit_dir), cachedb_dir=str(cdir))
    assert changed is True
    assert intents[0]["status"] == "EXECUTED"
    assert intents[0]["execution_payload"]["status"] == "FILLED"
    assert intents[1]["execution_payload"]["status"] == "MINTRADENTLREJECTED"
    assert intents[1]["execution_payload"].get("reconciled_terminal") is True


def test_min_target_rr_guard_explicit_cancel_decision_horizon_and_prompt_parity(temp_workspace):
    """Verify:
    1. evaluate_ai_target_ev_guard + gateway block poor R:R plans (e.g. chased REPLACE dropping BTC R:R from 0.99 -> 0.24)
       on urgency=NORMAL while allowing healthy R:R (>= 0.50) and urgency=HIGH exits.
    2. Explicit decision='CANCEL' with cancel_order_ids cancels listed AI or BOT orders directly without replace_open_orders=True,
       while rejecting CANCEL without cancel_order_ids or below min_confidence.
    3. Optional horizon_h parses numeric & compact unit strings ('12h', '2d', '90m') and persists on emitted intents.
    4. Full & compact continuation prompts stay aligned on LIMIT-only execution, AI survival breakers, R:R replace rule, and CANCEL.
    """
    from botcore import topic_spec
    from intelligence.macro_sentiment_ssot import TelemetrySensorSnapshot
    from orchestratorOS.lib.technical_repair_ssot import LogEventSummary
    from orchestratorOS.supervisor.prompt_formatters import build_supervisor_prompt
    from providers.ai_survival_guard import evaluate_ai_target_ev_guard
    from providers.intent_state import extract_intent_horizon_hours, normalize_trading_decisions

    # 1. Pure R:R check on BTC chase-replace example ($59,680 -> $60,397.68 with same target $60,650 / inv $58,700)
    ok_orig, rsn_orig, m_orig = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "NORMAL", "target_px": 60650.0, "invalidation_px": 58700.0},
        decision="BUY",
        symbol="BTCUSDC",
        venue="binance",
        price=59680.0,
        target_ev_fee_mult=2.0,
        min_target_rr=0.50,
    )
    assert ok_orig is True and rsn_orig == ""
    assert m_orig["reward_risk_ratio"] == pytest.approx(0.99, abs=0.02)

    ok_chased, rsn_chased, m_chased = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "NORMAL", "target_px": 60650.0, "invalidation_px": 58700.0},
        decision="BUY",
        symbol="BTCUSDC",
        venue="binance",
        price=60397.68,
        target_ev_fee_mult=2.0,
        min_target_rr=0.50,
    )
    assert ok_chased is False
    assert "ai_poor_rr_plan" in rsn_chased
    assert m_chased["reward_risk_ratio"] < 0.25

    # BUY with urgency=HIGH still enforces EV and R:R floors (momentum/breakout entries cannot bypass risk checks)
    ok_high_buy_rr, rsn_high_buy_rr, m_high_buy_rr = evaluate_ai_target_ev_guard(
        {"decision": "BUY", "order_type": "LIMIT", "urgency": "HIGH", "target_px": 60850.0, "invalidation_px": 58700.0},
        decision="BUY",
        symbol="BTCUSDC",
        venue="binance",
        price=60577.10,
        target_ev_fee_mult=2.0,
        min_target_rr=0.50,
    )
    assert ok_high_buy_rr is False
    assert "ai_poor_rr_plan" in rsn_high_buy_rr
    assert m_high_buy_rr["reward_risk_ratio"] < 0.20

    # urgency=HIGH bypasses R:R floor strictly for defensive SELL exits
    ok_high, _, _ = evaluate_ai_target_ev_guard(
        {"decision": "SELL", "order_type": "LIMIT", "urgency": "HIGH", "target_px": 60000.0, "invalidation_px": 62000.0},
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=60300.0,
        target_ev_fee_mult=2.0,
        min_target_rr=0.50,
    )
    assert ok_high is True

    # 2. Gateway enforcement for R:R, horizon_h persistence, and explicit CANCEL for AI + BOT orders
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce", notify_enabled=False)
    btc_inst = _make_mock_inst("BTCUSDC", venue="binance", price=60500.0, free_balance={"USDC": 5000.0, "BTC": 0.1})
    btc_inst.open_orders.return_value = [
        {"orderId": "ai_ord_1", "clientOrderId": "AI_intent_1795000001_buy_btcusdc", "side": "BUY", "price": "59680.0"},
        {"orderId": "bot_ord_2", "clientOrderId": "RT_BUY_2", "side": "BUY", "price": "59500.0"},
        {"orderId": "ai_keep_3", "clientOrderId": "AI_intent_1795000002_sell_btcusdc", "side": "SELL", "price": "62000.0"},
    ]

    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_poor_rr = gw.submit(
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 60397.68,
                "target_px": 60650.0,
                "invalidation_px": 58700.0,
                "horizon_h": "12h",
                "confidence": 0.90,
                "suggested_notional_usd": 500.0,
                "urgency": "NORMAL",
                "thesis": "Chased replace",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": btc_inst},
        )
    assert rec_poor_rr["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert "ai_poor_rr_plan" in rec_poor_rr["circuit_breaker_reason"]
    assert rec_poor_rr["horizon_h"] == pytest.approx(12.0)

    # Explicit CANCEL cancels both AI and BOT targeted IDs without requiring replace_open_orders=True
    # and returns structured per-ID confirmation without polluting autonomous_trade_intents.json
    intents_before = len(gw.load_all_intents())
    btc_inst.cancel_order.reset_mock()
    btc_inst.place.reset_mock()
    res_cancel = gw.submit(
        {
            "decision": "CANCEL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_order_ids": ["ai_ord_1", "bot_ord_2"],
            "confidence": 0.90,
            "thesis": "Cancel stale ladder legs",
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert res_cancel is not None
    assert res_cancel["decision"] == "CANCEL"
    assert res_cancel["status"] == "CANCELED"
    assert res_cancel["requested_order_ids"] == ["ai_ord_1", "bot_ord_2"]
    assert res_cancel["canceled_order_ids"] == ["ai_ord_1", "bot_ord_2"]
    assert res_cancel["failed_order_ids"] == []
    assert len(gw.load_all_intents()) == intents_before
    assert [c.args[0] for c in btc_inst.cancel_order.call_args_list] == ["ai_ord_1", "bot_ord_2"]
    btc_inst.place.assert_not_called()

    # Partial and failed CANCEL outcomes propagate per-ID status through submit_supervisor_trading_decisions
    from orchestratorOS.lib.technical_repair_ssot import submit_supervisor_trading_decisions

    btc_inst.cancel_order.reset_mock()
    btc_inst.cancel_order.side_effect = lambda oid: False if oid == "bot_ord_2" else True
    btc_inst.open_orders.return_value = [
        {"orderId": "ai_ord_1", "clientOrderId": "AI_intent_1795000001_buy_btcusdc", "side": "BUY", "price": "59680.0"},
        {"orderId": "bot_ord_2", "clientOrderId": "RT_BUY_2", "side": "BUY", "price": "59500.0"},
    ]
    res_partial = gw.submit(
        {
            "decision": "CANCEL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_order_ids": ["ai_ord_1", "bot_ord_2"],
            "confidence": 0.92,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert res_partial["status"] == "CANCEL_PARTIAL"
    assert res_partial["canceled_order_ids"] == ["ai_ord_1"]
    assert res_partial["failed_order_ids"] == ["bot_ord_2"]

    btc_inst.cancel_order.reset_mock()
    res_failed = gw.submit(
        {
            "decision": "CANCEL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_order_ids": ["bot_ord_2"],
            "confidence": 0.92,
        },
        source="auto_cryptotrade_executor",
        max_mode="enforce",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert res_failed["status"] == "CANCEL_FAILED"
    assert res_failed["canceled_order_ids"] == []
    assert res_failed["failed_order_ids"] == ["bot_ord_2"]

    res_shadow_cancel = gw.submit(
        {
            "decision": "CANCEL",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "cancel_order_ids": ["ai_ord_1"],
            "confidence": 0.92,
        },
        source="auto_cryptotrade_executor",
        max_mode="shadow",
        instruments_map={"BTCUSDC": btc_inst},
    )
    assert res_shadow_cancel["status"] == "OBSERVED_SHADOW"
    assert res_shadow_cancel["requested_order_ids"] == ["ai_ord_1"]

    with patch.object(gw, "submit", return_value=res_partial):
        _, _, emitted_rep, _, any_exec_rep = submit_supervisor_trading_decisions(
            {
                "market_trading_decisions": [
                    {
                        "decision": "CANCEL",
                        "symbol": "BTCUSDC",
                        "venue": "binance",
                        "cancel_order_ids": ["ai_ord_1", "bot_ord_2"],
                        "confidence": 0.92,
                    }
                ]
            },
            topic_spec("auto_cryptotrade_executor"),
            topic_key="auto_cryptotrade_executor",
            mode="enforce",
            now_ts=time.time(),
            intent_gateway=gw,
            is_rth_open_fn=lambda _: True,
        )
    assert len(emitted_rep) == 1 and emitted_rep[0]["status"] == "CANCEL_PARTIAL"
    assert any_exec_rep is True
    with patch.object(gw, "submit", return_value=res_failed):
        _, _, emitted_fail, _, any_exec_fail = submit_supervisor_trading_decisions(
            {
                "market_trading_decisions": [
                    {
                        "decision": "CANCEL",
                        "symbol": "BTCUSDC",
                        "venue": "binance",
                        "cancel_order_ids": ["bot_ord_2"],
                        "confidence": 0.92,
                    }
                ]
            },
            topic_spec("auto_cryptotrade_executor"),
            topic_key="auto_cryptotrade_executor",
            mode="enforce",
            now_ts=time.time(),
            intent_gateway=gw,
            is_rth_open_fn=lambda _: True,
        )
    assert len(emitted_fail) == 1 and emitted_fail[0]["status"] == "CANCEL_FAILED"
    assert any_exec_fail is False
    btc_inst.cancel_order.side_effect = None

    # CANCEL without explicit cancel_order_ids or low confidence is a safe no-op
    btc_inst.cancel_order.reset_mock()
    for bad_cancel in (
        {"decision": "CANCEL", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.95},
        {"decision": "CANCEL", "symbol": "BTCUSDC", "venue": "binance", "cancel_order_ids": ["ai_keep_3"], "confidence": 0.50},
    ):
        assert gw.submit(bad_cancel, source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": btc_inst}) is None
    btc_inst.cancel_order.assert_not_called()

    # 3. horizon_h parsing & normalization
    assert extract_intent_horizon_hours({"horizon_h": 24}) == pytest.approx(24.0)
    assert extract_intent_horizon_hours({"horizon_h": "90m"}) == pytest.approx(1.5)
    assert extract_intent_horizon_hours({"horizon": "2d"}) == pytest.approx(48.0)
    assert extract_intent_horizon_hours({"horizon_h": -5}) is None
    assert extract_intent_horizon_hours({"horizon_h": 9999}) is None
    norm = normalize_trading_decisions(
        {"market_trading_decisions": [{"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "horizon_h": "6h"}]}
    )
    assert norm[0]["horizon_h"] == pytest.approx(6.0)

    # 4. Full & compact prompts surface LIMIT-only execution, AI survival breakers, R:R rule, CANCEL, and horizon_h
    empty_logs = LogEventSummary(0, 0, 0)
    full_p = build_supervisor_prompt(TelemetrySensorSnapshot(), empty_logs, topic_spec("auto_cryptotrade_executor"), compact_rules=False)
    comp_p = build_supervisor_prompt(TelemetrySensorSnapshot(), empty_logs, topic_spec("auto_cryptotrade_executor"), compact_rules=True)
    assert "min R:R >=" not in full_p  # deterministic EV/RR floor stays in code, out of the prompt
    assert "always re-evaluate R:R from the new `limit_price`" in full_p
    assert '"horizon_h": null' in full_p and '"horizon_h": null' in comp_p
    assert "AI survival breakers active:" in comp_p
    assert "RR>=" not in comp_p  # deterministic RR floor stays in code, out of the compact prompt
    assert "re-evaluate R:R from new `limit_price` on replace" in comp_p
    assert "zero deterministic guards," not in comp_p
    assert "only on poor R:R" not in full_p and "only on poor R:R" not in comp_p
    assert "instead of chasing into poor R:R" in full_p and "instead of chasing into poor R:R" in comp_p
    assert 'near-BBO maker `LIMIT` (`urgency:"HIGH"' not in full_p
    assert 'near-BBO maker `LIMIT` (`urgency:"HIGH"' not in comp_p
    # Two-lane policy: no fixed "$X-$Y dip size" rule; stop-losses are HIGH urgency and gate overrides need 0.92
    assert '`urgency:"NORMAL"`' not in full_p and '`urgency:"NORMAL"`' not in comp_p
    assert 'SELL with `urgency:"HIGH"`' in full_p and "your SELL is cut to what qualifies" in full_p
    assert "bots' profit+trend gates apply to your orders, `conf>=0.92` lifts only the profit gate" in comp_p


def test_simultaneous_buys_share_cycle_venue_quote_cash_budget(tmp_path):
    """Simultaneous BUYs on the same (venue, quote) within one cycle share a cumulative quote cap without double-deducting live balance refreshes."""
    from orchestratorOS.lib.technical_repair_ssot import submit_supervisor_trading_decisions

    ws = tmp_path / "ws"
    (ws / "cachedb").mkdir(parents=True)
    (ws / "order_guard.conf").write_text(
        "autonomous_trading_mode = enforce\n"
        "autonomous_trading_min_notional_usd = 10.0\n"
        "autonomous_trading_max_notional_usd = 2000.0\n"
        "autonomous_trading_min_confidence = 0.85\n"
        "autonomous_trading_notify = 0\n",
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb", mode="enforce")

    def _make_inst(venue: str, sym: str, base: str, quote: str, px: float, bal_box: dict):
        inst = MagicMock()
        inst.symbol = sym
        inst.provider_name = venue
        inst.base = base
        inst.quote = quote
        inst._provider = MagicMock()
        inst._provider.name = venue
        inst._provider.free_balance.side_effect = lambda asset: bal_box.get(str(asset).upper(), 0.0)
        inst._provider.get_open_orders.return_value = []
        inst._provider.get_orders.return_value = []
        inst.open_orders.return_value = []
        inst.cancel_order.return_value = True
        inst.get_price.return_value = px

        def _place(**kwargs):
            if bal_box.get("_live_deduct"):
                bal_box[quote] = max(0.0, bal_box[quote] - float(kwargs.get("qty", 0.0)) * float(kwargs.get("price", px)))
            return {"orderId": f"oid_{sym}_{int(kwargs.get('price', px) * 100)}", "status": "NEW"}

        inst.place.side_effect = _place
        return inst

    # 1. Stale balance cache ($2000 stays static across back-to-back calls):
    #    BUY #1 BTC $1500 executes, BUY #2 ARB $1500 clamps to ~$499 (500 * 0.998), BUY #3 ADA $500 is blocked;
    #    meanwhile Hyperliquid BUY $1200 uses its own independent venue quote cash unaffected by Binance spend.
    bn_bal_stale = {"USDC": 2000.0, "BTC": 0.0, "ARB": 0.0, "ADA": 0.0}
    hl_bal_stale = {"USDC": 1500.0, "HYPE": 0.0}
    btc_inst = _make_inst("binance", "BTCUSDC", "BTC", "USDC", 60000.0, bn_bal_stale)
    arb_inst = _make_inst("binance", "ARBUSDC", "ARB", "USDC", 0.11, bn_bal_stale)
    ada_inst = _make_inst("binance", "ADAUSDC", "ADA", "USDC", 0.15, bn_bal_stale)
    hype_inst = _make_inst("hyperliquid", "HYPEUSDC", "HYPE", "USDC", 60.0, hl_bal_stale)
    inst_map = {
        ("binance", "BTCUSDC"): btc_inst,
        ("binance", "ARBUSDC"): arb_inst,
        ("binance", "ADAUSDC"): ada_inst,
        ("hyperliquid", "HYPEUSDC"): hype_inst,
    }
    gw.resolve_instrument = lambda sym, venue=None, instruments_map=None: inst_map[(str(venue).lower(), str(sym).upper())]
    gw._get_live_price = lambda inst: inst.get_price()

    plan_stale = {
        "market_trading_decisions": [
            {"decision": "BUY", "venue": "binance", "symbol": "BTCUSDC", "order_type": "LIMIT", "limit_price": 59900.0, "target_px": 62000.0, "invalidation_px": 58500.0, "confidence": 0.92, "suggested_notional_usd": 1500.0, "thesis": "BTC dip"},
            {"decision": "BUY", "venue": "binance", "symbol": "ARBUSDC", "order_type": "LIMIT", "limit_price": 0.1095, "target_px": 0.1160, "invalidation_px": 0.1050, "confidence": 0.91, "suggested_notional_usd": 1500.0, "thesis": "ARB dip"},
            {"decision": "BUY", "venue": "binance", "symbol": "ADAUSDC", "order_type": "LIMIT", "limit_price": 0.1490, "target_px": 0.1580, "invalidation_px": 0.1440, "confidence": 0.90, "suggested_notional_usd": 500.0, "thesis": "ADA dip"},
            {"decision": "BUY", "venue": "hyperliquid", "symbol": "HYPEUSDC", "order_type": "LIMIT", "limit_price": 59.5, "target_px": 63.0, "invalidation_px": 57.5, "confidence": 0.92, "suggested_notional_usd": 1200.0, "thesis": "HYPE dip"},
        ]
    }
    _, _, emitted_stale, _, any_exec = submit_supervisor_trading_decisions(
        plan_stale,
        topic_spec("auto_cryptotrade_executor"),
        topic_key="auto_cryptotrade_executor",
        mode="enforce",
        now_ts=time.time(),
        intent_gateway=gw,
        is_rth_open_fn=lambda _: True,
    )
    assert any_exec is True
    assert len(emitted_stale) == 4
    by_sym_stale = {e["symbol"]: e for e in emitted_stale}
    assert by_sym_stale["BTCUSDC"]["status"] == "EXECUTED" and by_sym_stale["BTCUSDC"]["clamped_notional_usd"] == pytest.approx(1500.0, abs=0.05)
    assert by_sym_stale["ARBUSDC"]["status"] == "EXECUTED" and by_sym_stale["ARBUSDC"]["clamped_notional_usd"] == pytest.approx(499.0, abs=1.5)
    assert by_sym_stale["ADAUSDC"]["status"] == "BLOCKED_BY_GUARD"
    assert by_sym_stale["HYPEUSDC"]["status"] == "EXECUTED" and by_sym_stale["HYPEUSDC"]["clamped_notional_usd"] == pytest.approx(1200.0, abs=0.05)
    ada_inst.place.assert_not_called()

    # 2. Live balance refresh between BUY #1 and BUY #2 must NOT double-deduct:
    #    $2000 -> live drops to $500 after BUY #1 -> BUY #2 still gets ~$499 (not $0).
    gw2 = AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb", mode="enforce")
    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    bn_bal_live = {"USDC": 2000.0, "BTC": 0.0, "ARB": 0.0, "_live_deduct": True}
    btc_live = _make_inst("binance", "BTCUSDC", "BTC", "USDC", 60000.0, bn_bal_live)
    arb_live = _make_inst("binance", "ARBUSDC", "ARB", "USDC", 0.11, bn_bal_live)
    live_map = {("binance", "BTCUSDC"): btc_live, ("binance", "ARBUSDC"): arb_live}
    gw2.resolve_instrument = lambda sym, venue=None, instruments_map=None: live_map[(str(venue).lower(), str(sym).upper())]
    gw2._get_live_price = lambda inst: inst.get_price()

    _, _, emitted_live, _, _ = submit_supervisor_trading_decisions(
        {"market_trading_decisions": plan_stale["market_trading_decisions"][:2]},
        topic_spec("auto_cryptotrade_executor"),
        topic_key="auto_cryptotrade_executor",
        mode="enforce",
        now_ts=time.time(),
        intent_gateway=gw2,
        is_rth_open_fn=lambda _: True,
    )
    assert emitted_live[0]["status"] == "EXECUTED" and emitted_live[0]["clamped_notional_usd"] == pytest.approx(1500.0, abs=0.05)
    assert emitted_live[1]["status"] == "EXECUTED" and emitted_live[1]["clamped_notional_usd"] == pytest.approx(499.0, abs=1.5)

    # 3. Replacing a resting BUY order in BUY #2 credits its freed quote notional cleanly; shadow mode enforces identical cap.
    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    bn_bal_rep = {"USDC": 2000.0, "BTC": 0.0, "ARB": 0.0}
    btc_rep = _make_inst("binance", "BTCUSDC", "BTC", "USDC", 60000.0, bn_bal_rep)
    arb_rep = _make_inst("binance", "ARBUSDC", "ARB", "USDC", 0.11, bn_bal_rep)
    arb_rep.open_orders.return_value = [
        {"orderId": "old_arb_1", "clientOrderId": "AI_intent_1_buy_arbusdc", "side": "BUY", "price": "0.10", "origQty": "9000", "executedQty": "0"}
    ]
    rep_map = {("binance", "BTCUSDC"): btc_rep, ("binance", "ARBUSDC"): arb_rep}
    gw2.resolve_instrument = lambda sym, venue=None, instruments_map=None: rep_map[(str(venue).lower(), str(sym).upper())]
    plan_rep = {
        "market_trading_decisions": [
            plan_stale["market_trading_decisions"][0],
            {**plan_stale["market_trading_decisions"][1], "replace_open_orders": True, "suggested_notional_usd": 1200.0},
        ]
    }
    _, _, emitted_rep, _, _ = submit_supervisor_trading_decisions(
        plan_rep,
        topic_spec("auto_cryptotrade_executor"),
        topic_key="auto_cryptotrade_executor",
        mode="enforce",
        now_ts=time.time(),
        intent_gateway=gw2,
        is_rth_open_fn=lambda _: True,
    )
    assert emitted_rep[0]["status"] == "EXECUTED" and emitted_rep[0]["clamped_notional_usd"] == pytest.approx(1500.0, abs=0.05)
    # Remaining $500 + $900 canceled ARB BUY = $1400 cap -> full $1200 replacement fits cleanly!
    assert emitted_rep[1]["status"] == "EXECUTED" and emitted_rep[1]["clamped_notional_usd"] == pytest.approx(1200.0, abs=0.05)

    # 4. Shadow mode also clamps simultaneous BUYs sharing venue cash.
    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    arb_rep.open_orders.return_value = []
    _, _, emitted_sh, _, _ = submit_supervisor_trading_decisions(
        {"market_trading_decisions": plan_stale["market_trading_decisions"][:2]},
        topic_spec("auto_cryptotrade_executor"),
        topic_key="auto_cryptotrade_executor",
        mode="shadow",
        now_ts=time.time(),
        intent_gateway=gw2,
        is_rth_open_fn=lambda _: True,
    )
    assert emitted_sh[0]["status"] == "OBSERVED_SHADOW" and emitted_sh[0]["clamped_notional_usd"] == pytest.approx(1500.0, abs=0.05)
    assert emitted_sh[1]["status"] == "OBSERVED_SHADOW" and emitted_sh[1]["clamped_notional_usd"] == pytest.approx(499.0, abs=1.5)

    # 5. Ambiguous BUY submission conservatively reserves quote spend (fail-closed) so BUY #2 cannot overspend.
    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    bn_bal_amb = {"USDC": 2000.0, "BTC": 0.0, "ARB": 0.0}
    btc_amb = _make_inst("binance", "BTCUSDC", "BTC", "USDC", 60000.0, bn_bal_amb)
    arb_amb = _make_inst("binance", "ARBUSDC", "ARB", "USDC", 0.11, bn_bal_amb)

    def _ambiguous_place(**kwargs):
        ctx = kwargs.get("_outcome_context")
        if isinstance(ctx, dict):
            ctx.update({"state": "unknown", "reason": "submit_ambiguous"})
        return None

    btc_amb.place.side_effect = _ambiguous_place
    amb_map = {("binance", "BTCUSDC"): btc_amb, ("binance", "ARBUSDC"): arb_amb}
    gw2.resolve_instrument = lambda sym, venue=None, instruments_map=None: amb_map[(str(venue).lower(), str(sym).upper())]
    _, _, emitted_amb, _, _ = submit_supervisor_trading_decisions(
        {"market_trading_decisions": plan_stale["market_trading_decisions"][:2]},
        topic_spec("auto_cryptotrade_executor"),
        topic_key="auto_cryptotrade_executor",
        mode="enforce",
        now_ts=time.time(),
        intent_gateway=gw2,
        is_rth_open_fn=lambda _: True,
    )
    by_amb = {e["symbol"]: e for e in emitted_amb}
    assert by_amb["BTCUSDC"]["history"][-1].get("submission_state") == "unknown"
    assert by_amb["ARBUSDC"]["status"] == "EXECUTED" and by_amb["ARBUSDC"]["clamped_notional_usd"] == pytest.approx(499.0, abs=1.5)

    # 6. Standalone CANCEL runs BEFORE same-cycle BUYs in submit_supervisor_trading_decisions (unlocking locked quote
    #    on the exchange first), AND mid-scope BUY -> standalone CANCEL -> BUY also credits freed BUY quote cleanly.
    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    bn_bal_can = {"USDC": 2000.0, "BTC": 0.0, "ARB": 0.0, "ADA": 0.0}
    btc_can = _make_inst("binance", "BTCUSDC", "BTC", "USDC", 60000.0, bn_bal_can)
    ada_can = _make_inst("binance", "ADAUSDC", "ADA", "USDC", 0.15, bn_bal_can)
    arb_can = _make_inst("binance", "ARBUSDC", "ARB", "USDC", 0.11, bn_bal_can)
    ada_can.open_orders.return_value = [
        {"orderId": "ada_rest_1", "clientOrderId": "AI_intent_9_buy_adausdc", "side": "BUY", "price": "0.14", "origQty": "6000", "executedQty": "0"}
    ]

    def _unlock_cancel(oid):
        if oid == "ada_rest_1":
            bn_bal_can["USDC"] += 840.0
        return True

    ada_can.cancel_order.side_effect = _unlock_cancel
    can_map = {
        ("binance", "BTCUSDC"): btc_can,
        ("binance", "ADAUSDC"): ada_can,
        ("binance", "ARBUSDC"): arb_can,
    }
    gw2.resolve_instrument = lambda sym, venue=None, instruments_map=None: can_map[(str(venue).lower(), str(sym).upper())]
    plan_can = {
        "market_trading_decisions": [
            {**plan_stale["market_trading_decisions"][0], "confidence": 0.95},
            {"decision": "CANCEL", "venue": "binance", "symbol": "ADAUSDC", "cancel_order_ids": ["ada_rest_1"], "confidence": 0.93},
            {**plan_stale["market_trading_decisions"][1], "confidence": 0.90, "suggested_notional_usd": 1200.0},
        ]
    }
    _, _, emitted_can, _, _ = submit_supervisor_trading_decisions(
        plan_can,
        topic_spec("auto_cryptotrade_executor"),
        topic_key="auto_cryptotrade_executor",
        mode="enforce",
        now_ts=time.time(),
        intent_gateway=gw2,
        is_rth_open_fn=lambda _: True,
    )
    assert emitted_can[0]["decision"] == "CANCEL" and emitted_can[0]["status"] == "CANCELED"
    by_can = {e["symbol"]: e for e in emitted_can}
    assert by_can["BTCUSDC"]["status"] == "EXECUTED" and by_can["BTCUSDC"]["clamped_notional_usd"] == pytest.approx(1500.0, abs=0.05)
    # Unlocked $840 + initial $2000 = $2840 -> $1500 BTC + $1200 ARB both fit cleanly!
    assert by_can["ARBUSDC"]["status"] == "EXECUTED" and by_can["ARBUSDC"]["clamped_notional_usd"] == pytest.approx(1200.0, abs=0.05)

    # 6b. Direct cycle_shared_cash_scope() BUY -> standalone CANCEL -> BUY also credits freed quote into cycle_caps.
    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    bn_bal_can["USDC"] = 2000.0
    ada_can.cancel_order.side_effect = None
    ada_can.cancel_order.return_value = True
    with gw2.cycle_shared_cash_scope():
        r_b1 = gw2.submit(plan_can["market_trading_decisions"][0], source="auto_cryptotrade_executor", max_mode="enforce")
        r_c1 = gw2.submit(plan_can["market_trading_decisions"][1], source="auto_cryptotrade_executor", max_mode="enforce")
        r_b2 = gw2.submit(plan_can["market_trading_decisions"][2], source="auto_cryptotrade_executor", max_mode="enforce")
    assert r_b1["status"] == "EXECUTED" and r_b1["clamped_notional_usd"] == pytest.approx(1500.0, abs=0.05)
    assert r_c1["status"] == "CANCELED"
    assert r_b2["status"] == "EXECUTED" and r_b2["clamped_notional_usd"] == pytest.approx(1200.0, abs=0.05)

    # 7. Deferred BUY (queued to order_retry_worker) reserves quote spend so BUY #2 cannot steal its cash in the same cycle.
    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    bn_bal_def = {"USDC": 2000.0, "BTC": 0.0, "ARB": 0.0}
    btc_def = _make_inst("binance", "BTCUSDC", "BTC", "USDC", 60000.0, bn_bal_def)
    arb_def = _make_inst("binance", "ARBUSDC", "ARB", "USDC", 0.11, bn_bal_def)

    def _deferred_place(**kwargs):
        ctx = kwargs.get("_outcome_context")
        if isinstance(ctx, dict):
            ctx.update({"category": "deferred", "reason": "queued_for_retry"})
        return None

    btc_def.place.side_effect = _deferred_place
    def_map = {("binance", "BTCUSDC"): btc_def, ("binance", "ARBUSDC"): arb_def}
    gw2.resolve_instrument = lambda sym, venue=None, instruments_map=None: def_map[(str(venue).lower(), str(sym).upper())]
    _, _, emitted_def, _, _ = submit_supervisor_trading_decisions(
        {"market_trading_decisions": plan_stale["market_trading_decisions"][:2]},
        topic_spec("auto_cryptotrade_executor"),
        topic_key="auto_cryptotrade_executor",
        mode="enforce",
        now_ts=time.time(),
        intent_gateway=gw2,
        is_rth_open_fn=lambda _: True,
    )
    by_def = {e["symbol"]: e for e in emitted_def}
    assert by_def["BTCUSDC"]["history"][-1].get("category") == "deferred"
    assert by_def["ARBUSDC"]["status"] == "EXECUTED" and by_def["ARBUSDC"]["clamped_notional_usd"] == pytest.approx(499.0, abs=1.5)

    # 8. normalize_trading_decisions preserves same-symbol standalone CANCEL directives alongside BUY/SELL and
    #    deduplicates overlapping cancel_order_ids + plain HOLD cleanly.
    same_sym_decs = normalize_trading_decisions({
        "market_trading_decisions": [
            {"venue": "binance", "symbol": "BTCUSDC", "decision": "BUY", "confidence": 0.91, "suggested_notional_usd": 500.0},
            {"venue": "binance", "symbol": "BTCUSDC", "decision": "CANCEL", "cancel_order_ids": ["ord-opp-1"], "confidence": 0.90},
            {"venue": "binance", "symbol": "BTCUSDC", "decision": "CANCEL", "cancel_order_ids": ["ord-opp-1", "ord-opp-2"], "confidence": 0.89},
            {"venue": "binance", "symbol": "BTCUSDC", "decision": "HOLD", "confidence": 0.95},
        ]
    })
    assert [(d["decision"], d.get("cancel_order_ids")) for d in same_sym_decs] == [
        ("BUY", None),
        ("CANCEL", ["ord-opp-1"]),
        ("CANCEL", ["ord-opp-2"]),
    ]
    # Redundant standalone CANCEL targeting an order_id already covered by BUY is deduplicated cleanly
    overlap_decs = normalize_trading_decisions({
        "market_trading_decisions": [
            {"venue": "binance", "symbol": "BTCUSDC", "decision": "BUY", "cancel_order_ids": ["ord-1"], "confidence": 0.92, "suggested_notional_usd": 500.0},
            {"venue": "binance", "symbol": "BTCUSDC", "decision": "CANCEL", "cancel_order_ids": ["ord-1"], "confidence": 0.90},
        ]
    })
    assert len(overlap_decs) == 1 and overlap_decs[0]["decision"] == "BUY"

    # 9. Standalone CANCEL marks matching unfilled EXECUTED AI intents as terminal CANCELED in durable state so
    #    daily BUY circuit-breaker stops counting them and prune_reconciled_terminal_open_orders drops stale book ghosts.
    from providers.ai_circuit_breaker import evaluate_ai_intent_circuit_breaker
    from providers.intent_state import prune_reconciled_terminal_open_orders

    (ws / "cachedb" / "autonomous_trade_intents.json").unlink(missing_ok=True)
    now_sc = time.time()
    gw2.save_all_intents([
        {
            "intent_id": "ai_buy_to_cancel",
            "timestamp": now_sc - 120.0,
            "decision": "BUY",
            "symbol": "ADAUSDC",
            "venue": "binance",
            "order_type": "LIMIT",
            "limit_price": 0.14,
            "status": "EXECUTED",
            "clamped_notional_usd": 840.0,
            "execution_payload": {"orderId": "ada_rest_1", "status": "NEW", "executedQty": "0.0"},
            "history": [],
        }
    ])
    ada_can.open_orders.return_value = [
        {"orderId": "ada_rest_1", "clientOrderId": "AI_ai_buy_to_cancel", "side": "BUY", "price": "0.14", "origQty": "6000", "executedQty": "0"}
    ]
    gw2.resolve_instrument = lambda sym, venue=None, instruments_map=None: can_map[(str(venue).lower(), str(sym).upper())]
    res_sc = gw2.submit(
        {"decision": "CANCEL", "venue": "binance", "symbol": "ADAUSDC", "cancel_order_ids": ["ada_rest_1"], "confidence": 0.92},
        source="auto_cryptotrade_executor",
        max_mode="enforce",
    )
    assert res_sc is not None and res_sc["status"] == "CANCELED"
    persisted_after = gw2.load_all_intents()
    assert persisted_after[0]["execution_payload"]["status"] == "CANCELED"
    assert persisted_after[0]["execution_payload"]["reconciled_terminal"] is True
    _, _, _, cb_after = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "next_buy", "decision": "BUY"},
        persisted_after,
        decision="BUY",
        symbol="ADAUSDC",
        venue="binance",
        price=0.14,
        effective_usd=500.0,
        min_notional_usd=10.0,
        now_ts=now_sc,
    )
    assert cb_after["daily_sym_buys"] == 0 and cb_after["daily_buy_notional_usd"] == 0.0
    assert prune_reconciled_terminal_open_orders([{"venue": "binance", "order_id": "ada_rest_1"}], persisted_after) == []


def test_format_exec_intent_item_preserves_non_executed_status_and_canceled_order_ids_ssot():
    """Non-EXECUTED intents keep their true status over venue_status, and standalone canceled_order_ids are recognized across SSOT consumers."""
    from orchestratorOS.supervisor.prompt_sections import _format_exec_intent_item
    from providers.ai_circuit_breaker import evaluate_ai_intent_circuit_breaker
    from providers.ai_survival_guard import _collect_canceled_order_ids
    from providers.intent_reconciliation import _partition_intents_for_audit_reconciliation
    from providers.intent_state import collect_canceled_order_ids

    assert "SUBMIT_UNKNOWN" in _format_exec_intent_item(
        {"venue": "binance", "symbol": "TAOUSDC", "decision": "SELL", "order_type": "LIMIT", "status": "SUBMIT_UNKNOWN", "venue_status": "UNKNOWN", "notional_usd": 500.0}
    )
    assert "REJECTED_AI_CIRCUIT_BREAKER" in _format_exec_intent_item(
        {"venue": "hyperliquid", "symbol": "HYPEUSDC", "decision": "SELL", "order_type": "LIMIT", "status": "REJECTED_AI_CIRCUIT_BREAKER", "venue_status": "CANCELED_OR_EXPIRED", "notional_usd": 1225.0, "reason": "ai_ping_pong_whipsaw_cap"}
    )
    assert "BLOCKED_BY_GUARD" in _format_exec_intent_item(
        {"venue": "binance", "symbol": "ADAUSDC", "decision": "BUY", "order_type": "LIMIT", "status": "BLOCKED_BY_GUARD", "venue_status": "UNKNOWN", "notional_usd": 500.0}
    )
    assert "FILLED" in _format_exec_intent_item(
        {"venue": "binance", "symbol": "BTCUSDC", "decision": "BUY", "order_type": "LIMIT", "status": "EXECUTED", "venue_status": "FILLED", "fill_px": 60000.0, "filled_qty": 0.01, "notional_usd": 600.0}
    )
    assert "RESTING_IN_BOOK" in _format_exec_intent_item(
        {"venue": "binance", "symbol": "ARBUSDC", "decision": "SELL", "order_type": "LIMIT", "status": "RESTING_IN_BOOK", "venue_status": "NEW", "limit_price": 0.1146, "notional_usd": 268.0}
    )

    now_s = 1_795_725_000.0
    intents = [
        {
            "intent_id": "buy_unfilled_1",
            "timestamp": now_s - 600.0,
            "decision": "BUY",
            "venue": "binance",
            "symbol": "ADAUSDC",
            "status": "EXECUTED",
            "clamped_notional_usd": 1000.0,
            "execution_payload": {"orderId": "oid_standalone_1", "status": "NEW", "executedQty": "0"},
        },
        {
            "intent_id": "cancel_standalone_1",
            "timestamp": now_s - 300.0,
            "decision": "CANCEL",
            "venue": "binance",
            "symbol": "ADAUSDC",
            "status": "CANCELED",
            "canceled_order_ids": ["oid_standalone_1"],
        },
    ]
    assert collect_canceled_order_ids(intents) == {"oid_standalone_1"}
    assert _collect_canceled_order_ids(intents) == {"oid_standalone_1"}
    _, _, _, cb_metrics = evaluate_ai_intent_circuit_breaker(
        {"intent_id": "next_buy_2", "decision": "BUY"},
        intents,
        decision="BUY",
        symbol="ADAUSDC",
        venue="binance",
        price=0.15,
        effective_usd=500.0,
        min_notional_usd=10.0,
        now_ts=now_s,
    )
    assert cb_metrics["daily_sym_buys"] == 0 and cb_metrics["daily_buy_notional_usd"] == 0.0

    intents_copy = [dict(it, execution_payload=dict(it["execution_payload"])) if isinstance(it.get("execution_payload"), dict) else dict(it) for it in intents]
    _, incomplete, updated = _partition_intents_for_audit_reconciliation(intents_copy)
    assert updated is True
    assert "buy_unfilled_1" not in incomplete
    assert intents_copy[0]["execution_payload"]["status"] == "CANCELED"


def test_intent_execution_pass5_partial_fill_dict_and_canceled_order_status_fail_closed():
    """Pass 5 invariants: _missing_target_order_blocks_replacement extracts venue dict partial fills (executedQty/vol_exec),
    and reconcile_open_intent_by_client_id fails closed (defers) on transient order_status error for canceled orders."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from providers.intent_execution import (
        _missing_target_order_blocks_replacement,
        cancel_existing_ai_open_orders,
        reconcile_open_intent_by_client_id,
    )
    from providers.ohlc_utils import ProviderError
    from providers.strategy_executor import OrderNotFound

    # 1. Dict order_status with executedQty / vol_exec on CANCELED order MUST block replacement (partial fill)
    for field_name in ("executedQty", "vol_exec", "filled_qty"):
        inst_partial = SimpleNamespace(
            provider_name="binance",
            symbol="BTCUSDC",
            open_orders=MagicMock(return_value=[]),
            cancel_order=MagicMock(return_value=True),
            order_status=MagicMock(return_value={"orderId": "oid-p1", "status": "CANCELED", field_name: "0.25"}),
        )
        assert _missing_target_order_blocks_replacement(inst_partial, "oid-p1") is True
        failed: list[str] = []
        cancel_existing_ai_open_orders(
            inst_partial, "BUY", include_bot_orders=True, target_order_ids=["oid-p1"],
            verify_not_filled=True, failed_order_ids=failed,
        )
        assert failed == ["oid-p1"]

    # 2. reconcile_open_intent_by_client_id: canceled summary + transient order_status error MUST defer (not resubmit and not mark EXECUTED)
    inst_err = SimpleNamespace(
        provider_name="binance",
        symbol="ETHUSDC",
        open_orders=MagicMock(return_value=[]),
        order_by_client_id=MagicMock(return_value={"orderId": "oid-c1", "clientOrderId": "AI_iid_c1", "status": "CANCELED"}),
        order_status=MagicMock(side_effect=ProviderError("503 unavailable")),
    )
    intent_err = {"intent_id": "iid_c1", "venue": "binance", "symbol": "ETHUSDC", "status": "PENDING_EXECUTION", "history": []}
    assert reconcile_open_intent_by_client_id(inst_err, intent_err, 1_795_800_100.0) is True
    assert intent_err["status"] == "PENDING_EXECUTION"
    assert intent_err["history"][-1]["action"] == "RECONCILE_DEFERRED_LOOKUP_ERROR"

    # 3. Canceled summary + dict order_status showing partial fill (executedQty > 0) MUST adopt as EXECUTED
    inst_adopt = SimpleNamespace(
        provider_name="binance",
        symbol="ETHUSDC",
        open_orders=MagicMock(return_value=[]),
        order_by_client_id=MagicMock(return_value={"orderId": "oid-c2", "clientOrderId": "AI_iid_c2", "status": "CANCELED"}),
        order_status=MagicMock(return_value={"orderId": "oid-c2", "status": "CANCELED", "executedQty": "0.15"}),
    )
    intent_adopt = {"intent_id": "iid_c2", "venue": "binance", "symbol": "ETHUSDC", "status": "PENDING_EXECUTION", "history": []}
    assert reconcile_open_intent_by_client_id(inst_adopt, intent_adopt, 1_795_800_200.0) is True
    assert intent_adopt["status"] == "EXECUTED"

    # 4. Canceled summary + OrderNotFound (or zero-fill CANCELED) permits clean resubmission (returns False)
    for st_side_effect in (OrderNotFound("gone"), {"orderId": "oid-c3", "status": "CANCELED", "executedQty": "0"}):
        mock_st = MagicMock(side_effect=st_side_effect) if isinstance(st_side_effect, Exception) else MagicMock(return_value=st_side_effect)
        inst_ok = SimpleNamespace(
            provider_name="binance",
            symbol="ETHUSDC",
            open_orders=MagicMock(return_value=[]),
            order_by_client_id=MagicMock(return_value={"orderId": "oid-c3", "clientOrderId": "AI_iid_c3", "status": "CANCELED"}),
            order_status=mock_st,
        )
        intent_ok = {"intent_id": "iid_c3", "venue": "binance", "symbol": "ETHUSDC", "status": "PENDING_EXECUTION", "history": []}
        assert reconcile_open_intent_by_client_id(inst_ok, intent_ok, 1_795_800_300.0) is False
        assert intent_ok["status"] == "PENDING_EXECUTION"


def test_pass25_intent_telemetry_ignores_far_future_timestamps_and_preserves_age():
    """[Pass 25] Far-future intent or filled_at timestamps cannot hijack last_cycle_execution_status or suppress age fields."""
    from providers.intent_telemetry import (
        _attach_intent_age_fields,
        _resolve_intent_execution_details,
        build_last_cycle_execution_status,
    )

    now_ts = 1_795_800_500.0
    real_intent = {
        "intent_id": "iid_real_1",
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "order_type": "MARKET",
        "status": "EXECUTED",
        "timestamp": now_ts - 180.0,
        "suggested_notional_usd": 500.0,
        "execution_payload": {
            "orderId": "ord_real_1",
            "status": "FILLED",
            "executedQty": "0.008",
            "price": "62500.0",
            "filled_at": now_ts + 86400.0,  # corrupt far-future filled_at must be ignored
        },
        "history": [],
    }
    poison_future_intent = {
        "intent_id": "iid_future_poison",
        "venue": "binance",
        "symbol": "ETHUSDC",
        "decision": "SELL",
        "order_type": "MARKET",
        "status": "EXECUTED",
        "timestamp": now_ts + 86400.0,
        "suggested_notional_usd": 400.0,
        "execution_payload": {"orderId": "ord_poison", "status": "FILLED", "executedQty": "0.2", "price": "2000.0"},
        "history": [],
    }

    # 1. Pure invariant: corrupt far-future filled_at does not overwrite fill_ts_val or drop age_m
    det = _resolve_intent_execution_details(
        real_intent, now_ts, lambda it, default=None: it.get("suggested_notional_usd", default)
    )
    assert det["fill_ts_val"] == pytest.approx(now_ts - 180.0)
    age_out: dict = {}
    _attach_intent_age_fields(age_out, det, now_ts, unit_sec=60.0, ndigits=1, suffix="m")
    assert age_out["age_m"] == pytest.approx(3.0)

    # 2. Dependent cross-check: build_last_cycle_execution_status selects real_intent, NOT poison_future_intent
    status_out = build_last_cycle_execution_status(
        [real_intent, poison_future_intent],
        "crypto",
        now_ts,
        lambda it, default=None: it.get("suggested_notional_usd", default),
    )
    assert isinstance(status_out, dict)
    assert status_out["symbol"] == "BTCUSDC"
    assert status_out["order_id"] == "ord_real_1"


def test_pass32_venue_prune_zero_fill_markers_future_ts_and_plan_bar_bounds():
    """Pass 32 pure invariants + cross-checks for intent_state, ai_survival_guard, intent_telemetry, and ai_attribution."""
    from datetime import datetime
    from botcore import BUCHAREST
    from providers.ai_attribution import summarize_delta_gate_logs
    from providers.ai_survival_guard import (
        _extract_intent_exec_ts,
        _is_filled_ai_intent,
        evaluate_ai_ping_pong_guard,
        evaluate_filled_trade_plans,
    )
    from providers.intent_state import prune_reconciled_terminal_open_orders
    from providers.intent_telemetry import (
        build_last_cycle_execution_status,
        summarize_active_ai_trade_plans,
    )

    now_ts = 1_760_000_000.0

    # 1. Pure invariant: prune_reconciled_terminal_open_orders handles Kraken (vol_exec/vol),
    # T212 (filledQuantity/orderedQuantity), and Hyperliquid (nested filled.totalSz/origSz),
    # while keeping partial fills intact.
    intents_prune = [
        {
            "intent_id": "i_kr_full",
            "venue": "kraken",
            "status": "EXECUTED",
            "execution_payload": {"txid": "KR-FULL", "status": "CLOSED", "vol": "2.0", "vol_exec": "2.0"},
        },
        {
            "intent_id": "i_kr_part",
            "venue": "kraken",
            "status": "EXECUTED",
            "execution_payload": {"txid": "KR-PART", "status": "CLOSED", "vol": "5.0", "vol_exec": "1.0"},
        },
        {
            "intent_id": "i_t212_full",
            "venue": "t212",
            "status": "EXECUTED",
            "execution_payload": {"orderId": "T212-1", "status": "FILLED", "orderedQuantity": 3.0, "filledQuantity": 3.0},
        },
        {
            "intent_id": "i_hl_full",
            "venue": "hyperliquid",
            "status": "EXECUTED",
            "execution_payload": {"oid": "HL-1", "status": "FILLED", "origSz": "10.0", "filled": {"totalSz": "10.0"}},
        },
    ]
    open_book = [
        {"venue": "kraken", "order_id": "KR-FULL"},
        {"venue": "kraken", "order_id": "KR-PART"},
        {"venue": "t212", "order_id": "T212-1"},
        {"venue": "hyperliquid", "order_id": "HL-1"},
    ]
    pruned_book = prune_reconciled_terminal_open_orders(open_book, intents_prune)
    assert [o["order_id"] for o in pruned_book] == ["KR-PART"]

    # 2. Pure invariant + dependent cross-check: zero/blank fill markers (avgPrice="0.00000000", filled_ts=0, fill_px=0.0)
    # on an unfilled LIMIT order must NOT classify as filled or trigger ping-pong cooldown.
    unfilled_zero_markers = {
        "intent_id": "i_unfilled_zero",
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "timestamp": now_ts - 120.0,
        "limit_price": 60000.0,
        "filled_ts": 0,
        "fill_px": 0.0,
        "execution_payload": {
            "orderId": "BN-ZERO",
            "avgPrice": "0.00000000",
            "filled_at": "",
            "filled_ts": 0,
        },
    }
    from providers.order_id_context import ScopedOrderIdSet

    assert _is_filled_ai_intent(unfilled_zero_markers, ScopedOrderIdSet()) is False
    ok_pp_unfilled, _, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "i_sell_try", "decision": "SELL"},
        [unfilled_zero_markers],
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=60010.0,
        now_ts=now_ts,
    )
    assert ok_pp_unfilled is True

    # 3. Pure invariant + cross-check: corrupt far-future updateTime in execution_payload must NOT
    # cause _extract_intent_exec_ts(..., max_ts=...) to drop a real filled BUY and bypass ping-pong cooldown.
    filled_with_future_upd = {
        "intent_id": "i_buy_real",
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "order_type": "MARKET",
        "status": "EXECUTED",
        "timestamp": now_ts - 300.0,
        "execution_payload": {
            "orderId": "BN-BUY-1",
            "status": "FILLED",
            "executedQty": "0.01",
            "price": "60000.0",
            "updateTime": int((now_ts + 7 * 86400.0) * 1000),
        },
    }
    assert _extract_intent_exec_ts(filled_with_future_upd, max_ts=now_ts + 60.0) == pytest.approx(now_ts - 300.0)
    ok_pp_real, rsn_pp_real, _ = evaluate_ai_ping_pong_guard(
        {"intent_id": "i_sell_flip", "decision": "SELL"},
        [filled_with_future_upd],
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=60050.0,
        now_ts=now_ts,
    )
    assert ok_pp_real is False
    assert "ai_ping_pong_flip_cooldown" in rsn_pp_real

    # 4. Pure invariant + cross-check: far-future OHLC bar must NOT falsely invalidate/freeze an active plan,
    # and far-future last_buy.ts_ms must NOT erase an active SELL plan in summarize_active_ai_trade_plans.
    bars_with_future_crash = [
        [int((now_ts - 600.0) * 1000), 60500.0, 10.0, 60800.0, 60200.0],
        [int((now_ts + 30 * 86400.0) * 1000), 40000.0, 10.0, 41000.0, 39000.0],
    ]
    newly_res: dict[str, str] = {}
    st_counts, _, _ = evaluate_filled_trade_plans(
        [
            {
                "intent_id": "i_plan_buy",
                "ts": now_ts - 900.0,
                "venue": "binance",
                "symbol": "BTCUSDC",
                "inst_key": ("binance", "BTC", ("USDC", "USDT", "USD")),
                "side": "BUY",
                "px": 60000.0,
                "has_plan": True,
                "invalidation_px": 55000.0,
                "target_px": 66000.0,
            }
        ],
        {"BTCUSDC": 60500.0},
        price_bars_by_symbol={"BTCUSDC": bars_with_future_crash},
        newly_resolved_out=newly_res,
        now_ts=now_ts,
    )
    assert st_counts["ACTIVE"] == 1
    assert st_counts["INVALIDATED"] == 0
    assert newly_res == {}

    # Filled spot SELL exits are excluded from active directional plans; resting SELL LIMIT plans remain active and ignore far-future bars.
    sell_plan_intent = {
        "intent_id": "i_plan_sell",
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "SELL",
        "order_type": "LIMIT",
        "limit_price": 60000.0,
        "status": "EXECUTED",
        "timestamp": now_ts - 1800.0,
        "invalidation_px": 64000.0,
        "target_px": 56000.0,
        "execution_payload": {"orderId": "BN-SELL-1", "status": "NEW", "executedQty": "0.0", "price": "60000.0"},
    }
    plans_out = summarize_active_ai_trade_plans(
        [sell_plan_intent],
        "crypto",
        now_ts,
        lambda it, default=None: it.get("suggested_notional_usd", default),
        tradable_positions=[{"venue": "binance", "symbol": "BTCUSDC", "price": 59500.0, "value_usd": 500.0, "effective_max_buy_usd": 500.0}],
        open_orders=[{"venue": "binance", "symbol": "BTCUSDC", "side": "SELL", "order_id": "BN-SELL-1", "price": 60000.0, "status": "NEW"}],
        recent_orders={"binance:BTCUSDC": {"last_buy": {"ts_ms": int((now_ts + 30 * 86400.0) * 1000), "price": 59000.0}}},
        price_bars_by_symbol={"BTCUSDC": [[int((now_ts + 30 * 86400.0) * 1000), 90000.0, 1.0, 91000.0, 89000.0]]},
    )
    assert len(plans_out) == 1
    assert plans_out[0]["side"] == "SELL"
    assert plans_out[0]["order_state"] == "RESTING"
    assert plans_out[0]["status"] == "ACTIVE"

    # 5. Pure invariant: resting order with filled_ts=0 must NOT promote updated_ts as a fill timestamp in build_last_cycle_execution_status.
    resting_zero_ft = {
        "intent_id": "i_rest_zero",
        "venue": "binance",
        "symbol": "ETHUSDC",
        "decision": "BUY",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "timestamp": now_ts - 5000.0,
        "limit_price": 1700.0,
        "execution_payload": {"orderId": "ETH-REST-0", "status": "NEW", "filled_ts": 0, "updated_ts": now_ts - 10.0},
    }
    recent_fill = {
        "intent_id": "i_btc_recent",
        "venue": "binance",
        "symbol": "BTCUSDC",
        "decision": "BUY",
        "order_type": "MARKET",
        "status": "EXECUTED",
        "timestamp": now_ts - 120.0,
        "execution_payload": {"orderId": "BTC-REAL-1", "status": "FILLED", "executedQty": "0.01", "price": "60000.0"},
    }
    last_cyc = build_last_cycle_execution_status(
        [resting_zero_ft, recent_fill],
        "crypto",
        now_ts,
        lambda it, default=None: it.get("suggested_notional_usd", default),
    )
    assert isinstance(last_cyc, dict)
    assert last_cyc["order_id"] == "BTC-REAL-1"

    # 6. Pure invariant: summarize_delta_gate_logs rejects corrupt far-future log lines and eval_state.ts
    valid_ts_str = datetime.fromtimestamp(now_ts - 60.0, tz=BUCHAREST).strftime("%Y-%m-%d %H:%M:%S")
    future_ts_str = datetime.fromtimestamp(now_ts + 10 * 86400.0, tz=BUCHAREST).strftime("%Y-%m-%d %H:%M:%S")
    dg = summarize_delta_gate_logs(
        [
            f"{valid_ts_str} [DELTA GATE] Delta-Gate HOLD carry-forward",
            f"{future_ts_str} [DELTA GATE] Delta-Gate HOLD carry-forward",
            f"{future_ts_str} Autonomous AI Supervisor cycle complete: ok",
        ],
        cutoff_ts=now_ts - 3600.0,
        now_ts=now_ts,
        eval_state={"model_used": "gemini-3", "ts": now_ts + 10 * 86400.0},
    )
    assert dg["delta_gate_skips"] == 1
    assert dg["llm_cycles_completed"] == 0
    assert dg["last_eval_ts"] == 0.0


def test_pass33_gateway_partial_fill_cancel_guard_and_xstock_cost_basis_future_filter(tmp_path):
    """Pass #33 pure invariants + dependent cross-checks:
    1. _mark_canceled_ai_intents does NOT overwrite a partially-filled intent with top-level filled_qty > 0 as zero-fill CANCELED.
    2. resolve_kraken_trade_cache_position & AutonomousIntentGateway._resolve_tokenized_equity_cost_basis ignore far-future SELL rows
       when now_ts is supplied, and cycle state cost_usd=0 does NOT shadow valid positive cost.
    3. Dependent cross-check: KrakenXstocksCollector preserves live BUY alloc_price despite a corrupt far-future SELL row in cache_trade_kraken.json.
    """
    from pathlib import Path
    from cachepaths import cycle_state_filename, resolve_cachedb_filepath
    from intelligence.sentiment.collectors.portfolio_collector import KrakenXstocksCollector
    from providers.portfolio_state_store import resolve_kraken_trade_cache_position
    from state_stores.venue_balances_state import VenueBalancesStateStore

    now_s = 1793660000.0
    ws = tmp_path / "ws"
    cdb = ws / "cachedb"
    cdb.mkdir(parents=True)
    kdir = ws / "kraken"
    kdir.mkdir(parents=True)
    kstate_dir = ws / "statedb" / "bots" / "kraken"
    kstate_dir.mkdir(parents=True)

    gw = AutonomousIntentGateway(workspace_dir=str(ws), cache_dir="cachedb")

    # 1. Pure invariant: top-level filled_qty > 0 blocks terminal zero-fill CANCELED overwrite
    gw.save_all_intents(
        [
            {
                "intent_id": "i_partial_top",
                "status": "EXECUTED",
                "filled_qty": 0.25,
                "execution_payload": {"orderId": "OID_PARTIAL", "status": "NEW"},
            },
            {
                "intent_id": "i_zero_fill",
                "status": "EXECUTED",
                "filled_qty": 0.0,
                "execution_payload": {"orderId": "OID_ZERO", "status": "NEW"},
            },
        ]
    )
    updated = gw._mark_canceled_ai_intents(["OID_PARTIAL", "OID_ZERO"], now_ts=now_s, venue="binance", symbol="BTCUSDC")
    assert updated == 1
    after = {it["intent_id"]: it for it in load_durable_intents_state(gw.intents_file, read_only=True)}
    assert after["i_partial_top"]["execution_payload"]["status"] == "NEW"
    assert after["i_zero_fill"]["execution_payload"]["status"] == "CANCELED"

    # 2. Pure invariant: far-future SELL row in cache_trade_kraken.json must not wipe SPCXxUSD cost basis
    krk_trade_path = Path(resolve_cachedb_filepath(str(cdb / "cache_trade_kraken.json")))
    krk_trade_path.parent.mkdir(parents=True, exist_ok=True)
    krk_trade_path.write_text(
        json.dumps(
            {
                "items": {
                    "SPCXxUSD": [
                        {
                            "id": "T_BUY_1",
                            "timestamp": int((now_s - 3600.0) * 1000),
                            "side": "buy",
                            "price": 130.0,
                            "qty": 10.0,
                        },
                        {
                            "id": "T_FUTURE_SELL_CORRUPT",
                            "timestamp": int((now_s + 30 * 86400.0) * 1000),
                            "side": "sell",
                            "price": 150.0,
                            "qty": 10.0,
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    pos = resolve_kraken_trade_cache_position("SPCXxUSD", str(cdb), now_ts=now_s)
    assert isinstance(pos, dict)
    assert pos["net_fills_qty"] == pytest.approx(10.0)
    assert pos["avg_cost_px"] == pytest.approx(130.0)
    assert gw._resolve_tokenized_equity_cost_basis("kraken", "SPCXxUSD", now_ts=now_s) == pytest.approx(130.0)

    # Pure invariant: cycle state cost_usd=0 must NOT shadow positive cost
    (kstate_dir / cycle_state_filename("NVDAxUSD", preserve_case=True)).write_text(
        json.dumps({"qty": 2.0, "cost_usd": 0, "cost": 360.0}),
        encoding="utf-8",
    )
    assert gw._resolve_tokenized_equity_cost_basis("kraken", "NVDAxUSD", now_ts=now_s) == pytest.approx(180.0)

    # 3. Dependent cross-check: KrakenXstocksCollector preserves BUY cost basis when future SELL is present
    bal_path = Path(VenueBalancesStateStore.resolve_path(str(cdb)))
    bal_path.parent.mkdir(parents=True, exist_ok=True)
    bal_path.write_text(
        json.dumps(
            {
                "pos:kraken:SPCXxUSD": {
                    "symbol": "SPCXxUSD",
                    "base": "SPCXx.T",
                    "free_base": 10.0,
                    "locked_base_qty": 0.0,
                    "ts": now_s - 5.0,
                }
            }
        ),
        encoding="utf-8",
    )
    xs = KrakenXstocksCollector(start_sync=False).collect(
        str(cdb),
        kraken_dir=str(kdir),
        prices_and_trends={"SPCXxUSD": {"price": 135.0}, "SPCX_US_EQ": {"price": 136.0}},
        now_ts=now_s,
    )
    assert isinstance(xs, dict)
    assert xs["alloc_price"] == pytest.approx(130.0)


def test_deep_passive_ttl_horizon_correlation_and_cap_fail_fast(monkeypatch):
    """Deep passive AI LIMIT TTL derives from thesis horizon_h (clamped to floor/cap); cap config is fail-fast."""
    import providers.intent_execution as ie

    cap_cfg = ie.resolve_ai_deep_passive_ttl_cap_sec()
    assert cap_cfg == pytest.approx(43200.0)
    # horizon 72h capped to config cap; horizon 4h honored; sub-floor horizon clamps to 15x base floor (60m)
    assert ie.resolve_ai_limit_order_ttl_sec({"horizon_h": 72}, limit_price=39.0, live_price=40.0, base_ttl_sec=240.0) == pytest.approx(min(72 * 3600.0, cap_cfg))
    assert ie.resolve_ai_limit_order_ttl_sec({"horizon_h": 4}, limit_price=39.0, live_price=40.0, base_ttl_sec=240.0, deep_cap_sec=43200.0) == pytest.approx(14400.0)
    assert ie.resolve_ai_limit_order_ttl_sec({"horizon_h": 0.5}, limit_price=39.0, live_price=40.0, base_ttl_sec=240.0, deep_cap_sec=43200.0) == pytest.approx(3600.0)
    # no declared horizon -> legacy 15x floor; explicit ttl_min and near-spot still take precedence
    assert ie.resolve_ai_limit_order_ttl_sec({}, limit_price=39.0, live_price=40.0, base_ttl_sec=240.0) == pytest.approx(3600.0)
    assert ie.resolve_ai_limit_order_ttl_sec({"horizon_h": 72, "ttl_min": 3}, limit_price=39.0, live_price=40.0, base_ttl_sec=240.0, deep_cap_sec=43200.0) == pytest.approx(180.0)
    assert ie.resolve_ai_limit_order_ttl_sec({"horizon_h": 72}, limit_price=39.9, live_price=40.0, base_ttl_sec=240.0, deep_cap_sec=43200.0) == pytest.approx(240.0)
    monkeypatch.setattr(ie, "env_values_map", lambda *a, **k: {})
    with pytest.raises(ValueError, match="AI_DEEP_PASSIVE_TTL_CAP_SEC"):
        ie.resolve_ai_deep_passive_ttl_cap_sec()


def test_high_conviction_market_execution_policy_ttl_and_ledger_cancel_reconciliation(temp_workspace):
    """Verify polymorphic AI MARKET capability, confidence gating, formulaic LIMIT TTL forwarding, and OrderLedger CANCEL_ACK reconciliation."""
    from providers.base import MarketDataProvider
    from providers.intent_execution import (
        AI_MARKET_MAX_SLIPPAGE_RATIO,
        resolve_ai_limit_order_ttl_sec,
    )
    from providers.intent_reconciliation import reconcile_intents_from_execution_audit
    from providers.intent_state import extract_intent_ttl_sec, normalize_trading_decisions
    from providers.order_ledger import OrderEventType, OrderLedgerWriter, build_order_event

    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    assert gw.market_min_confidence == pytest.approx(0.90)

    # 1. Polymorphic venue capability (Open-Closed SSOT)
    assert MarketDataProvider.allows_ai_market_execution("hyperliquid") is True
    assert MarketDataProvider.allows_ai_market_execution("binance") is True
    assert MarketDataProvider.allows_ai_market_execution("kraken") is False
    assert MarketDataProvider.allows_ai_market_execution("t212") is False

    # 2. Formulaic LIMIT TTL derivation & explicit ttl_min clamping
    assert resolve_ai_limit_order_ttl_sec({}, limit_price=39.90, live_price=40.0, base_ttl_sec=240.0) == pytest.approx(240.0)
    assert resolve_ai_limit_order_ttl_sec({}, limit_price=39.00, live_price=40.0, base_ttl_sec=240.0) == pytest.approx(3600.0)
    assert resolve_ai_limit_order_ttl_sec({"ttl_min": 3}, limit_price=39.00, live_price=40.0, base_ttl_sec=240.0) == pytest.approx(180.0)
    assert extract_intent_ttl_sec({"ttl_min": 0.2}) == pytest.approx(60.0)
    assert extract_intent_ttl_sec({"ttl_min": 9999}) == pytest.approx(86400.0)
    norm_decs = normalize_trading_decisions({
        "market_trading_decisions": [
            {"decision": "BUY", "symbol": "HYPEUSDC", "venue": "hyperliquid", "order_type": "LIMIT", "limit_price": 39.8, "ttl_min": 3.5, "confidence": 0.90, "suggested_notional_usd": 500.0},
            {"decision": "BUY", "symbol": "BTCUSDC", "venue": "binance", "order_type": "MARKET", "ttl_min": 5.0, "confidence": 0.93, "suggested_notional_usd": 500.0},
        ]
    })
    by_sym = {d["symbol"]: d for d in norm_decs}
    assert by_sym["HYPEUSDC"]["ttl_min"] == pytest.approx(3.5)
    assert "ttl_min" not in by_sym["BTCUSDC"]

    # 3. Hyperliquid MARKET with high conviction (>= 0.90) submits native IOC MARKET with bounded slippage
    hl_inst = _make_mock_inst(
        "HYPEUSDC",
        venue="hyperliquid",
        base="HYPE",
        quote="USDC",
        price=40.0,
        free_balance=2000.0,
        place_return={"orderId": 991001, "ok": True, "msg": "filled"},
    )
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_hl_mkt = gw.submit(
            {
                "decision": "BUY",
                "symbol": "HYPEUSDC",
                "venue": "hyperliquid",
                "order_type": "MARKET",
                "confidence": 0.92,
                "suggested_notional_usd": 400.0,
                "target_px": 41.2,
                "invalidation_px": 39.2,
                "thesis": "High-conviction HYPE breakout",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"HYPEUSDC": hl_inst},
        )
    assert rec_hl_mkt["status"] == "EXECUTED"
    assert rec_hl_mkt["order_type"] == "MARKET"
    assert "order_ttl_sec" not in rec_hl_mkt
    mkt_kw = hl_inst.place.call_args.kwargs
    assert mkt_kw["market"] is True
    assert mkt_kw["slippage"] == pytest.approx(AI_MARKET_MAX_SLIPPAGE_RATIO)
    assert "ttl_sec" not in mkt_kw

    # 4. Hyperliquid MARKET with conf=0.87 (< 0.90) downgrades to LIMIT and forwards 240s near-spot TTL
    hl_inst.place.reset_mock()
    hl_inst.place.return_value = {"orderId": 991002, "ok": True, "msg": "resting"}
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_hl_down = gw.submit(
            {
                "decision": "BUY",
                "symbol": "HYPEUSDC",
                "venue": "hyperliquid",
                "order_type": "MARKET",
                "confidence": 0.87,
                "suggested_notional_usd": 300.0,
                "target_px": 41.2,
                "invalidation_px": 39.2,
                "thesis": "Moderate conviction HYPE entry",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"HYPEUSDC": hl_inst},
        )
    assert rec_hl_down["status"] == "EXECUTED"
    assert rec_hl_down["order_type"] == "LIMIT"
    assert rec_hl_down["order_ttl_sec"] == pytest.approx(240.0)
    assert any(h.get("action") == "DOWNGRADED_MARKET_TO_LIMIT" and h.get("reason") == "confidence_below_market_threshold" for h in rec_hl_down["history"])
    down_kw = hl_inst.place.call_args.kwargs
    assert down_kw["market"] is False
    assert down_kw["ttl_sec"] == pytest.approx(240.0)

    # 5. Deep passive LIMIT (> 0.5% below live) forwards derived 3600s TTL; explicit ttl_min overrides
    hl_inst.place.reset_mock()
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_deep = gw.submit(
            {
                "decision": "BUY",
                "symbol": "HYPEUSDC",
                "venue": "hyperliquid",
                "order_type": "LIMIT",
                "limit_price": 38.5,
                "confidence": 0.92,
                "suggested_notional_usd": 300.0,
                "target_px": 40.5,
                "invalidation_px": 37.0,
                "thesis": "Deep passive wall bid",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"HYPEUSDC": hl_inst},
        )
    assert rec_deep["order_ttl_sec"] == pytest.approx(3600.0)
    assert hl_inst.place.call_args.kwargs["ttl_sec"] == pytest.approx(3600.0)

    # 6. Kraken MARKET with conf=0.96 still downgrades cleanly to LIMIT (venue capability is False)
    krk_inst = _make_mock_inst(
        "HYPEUSD",
        venue="kraken",
        base="HYPE",
        quote="USD",
        price=40.0,
        free_balance=1000.0,
        place_return={"orderId": "OKRK-1", "status": "OPEN"},
    )
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec_krk = gw.submit(
            {
                "decision": "BUY",
                "symbol": "HYPEUSD",
                "venue": "kraken",
                "order_type": "MARKET",
                "confidence": 0.96,
                "suggested_notional_usd": 200.0,
                "target_px": 42.0,
                "invalidation_px": 38.5,
                "thesis": "Kraken must remain passive LIMIT",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"HYPEUSD": krk_inst},
        )
    assert rec_krk["order_type"] == "LIMIT"
    assert krk_inst.place.call_args.kwargs["market"] is False
    assert any(h.get("action") == "DOWNGRADED_MARKET_TO_LIMIT" and h.get("reason") == "venue_disallows_market" for h in rec_krk["history"])

    # 7. OrderLedger CANCEL_ACK (monitororder TTL cancel) reconciles resting EXECUTED AI intent to terminal CANCELED
    from pathlib import Path
    now_ts = 1_796_000_500.0
    ledger_cdb = Path(ws) / "cachedb_ledger_cancel"
    ledger_cdb.mkdir(parents=True, exist_ok=True)
    writer = OrderLedgerWriter(cachedb_dir=str(ledger_cdb))
    assert writer.append_event(
        build_order_event(
            OrderEventType.CANCEL_ACK,
            venue="hyperliquid",
            symbol="HYPEUSDC",
            vid="991002",
            ts=now_ts,
            src="monitororder",
        )
    ) is True
    intents = [
        {
            "intent_id": "intent_hl_ttl_expire",
            "timestamp": now_ts - 260.0,
            "decision": "BUY",
            "symbol": "HYPEUSDC",
            "venue": "hyperliquid",
            "order_type": "LIMIT",
            "limit_price": 39.95,
            "order_ttl_sec": 240.0,
            "status": "EXECUTED",
            "execution_payload": {"orderId": 991002, "ok": True, "msg": "resting"},
            "history": [],
        }
    ]
    changed = reconcile_intents_from_execution_audit(
        intents,
        audit_dir=str(Path(ws) / "logger" / "execution_audit"),
        cachedb_dir=str(ledger_cdb),
    )
    assert changed is True
    ep = intents[0]["execution_payload"]
    assert ep["status"] == "CANCELED"
    assert ep["reconciled_terminal"] is True
    assert ep["terminal_ts"] == pytest.approx(now_ts)
    assert "msg" not in ep


def test_annual_low_panic_sell_guard_unit_and_gateway_integration(tmp_path) -> None:
    """Verify deterministic annual-low loss-sell guard blocks tentative panic SELLs near 52w low while allowing breakouts/profits/high-conviction exits."""
    from cachepaths import CACHE_LONG_HORIZON_FILENAME, resolve_cachedb_filepath
    from providers.ai_survival_guard import evaluate_ai_annual_low_sell_guard

    now_ts = 1_796_228_954.0
    prior_buy = [
        {
            "intent_id": "buy_btc_1",
            "timestamp": now_ts - 7200.0,
            "decision": "BUY",
            "symbol": "BTCUSDC",
            "venue": "binance",
            "status": "EXECUTED",
            "fill_price": 62500.0,
            "execution_payload": {"orderId": "ord_b1", "status": "FILLED", "executedQty": "0.02"},
        }
    ]

    # 1. Loss SELL at Pos52w=11.2% with normal confidence/urgency -> BLOCKED
    ok_panic, rsn_panic, m_panic = evaluate_ai_annual_low_sell_guard(
        {"intent_id": "s1", "decision": "SELL", "urgency": "NORMAL"},
        prior_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=59900.0,
        confidence=0.88,
        low_52w=55100.0,
        high_52w=98000.0,
        spot_price=59900.0,
    )
    assert ok_panic is False
    assert "ai_annual_low_panic_sell_guard" in rsn_panic
    assert m_panic["annual_low_guard_triggered"] is True
    assert m_panic["pos_52w_pct"] < 15.0
    assert m_panic["pnl_vs_cost_pct"] < 0.0

    # 2. High-conviction + HIGH urgency breakdown SELL at Pos52w=11.2% -> ALLOWED
    ok_hi, rsn_hi, _ = evaluate_ai_annual_low_sell_guard(
        {"intent_id": "s2", "decision": "SELL", "urgency": "HIGH"},
        prior_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=59900.0,
        confidence=0.93,
        low_52w=55100.0,
        high_52w=98000.0,
        spot_price=59900.0,
    )
    assert ok_hi is True and rsn_hi == ""

    # 3. Confirmed break strictly BELOW 52-week low ($54,500 < $55,100) -> ALLOWED even at conf=0.86 / NORMAL
    ok_brk, rsn_brk, m_brk = evaluate_ai_annual_low_sell_guard(
        {"intent_id": "s3", "decision": "SELL", "urgency": "NORMAL"},
        prior_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=54500.0,
        confidence=0.86,
        low_52w=55100.0,
        high_52w=98000.0,
        spot_price=54500.0,
    )
    assert ok_brk is True and rsn_brk == ""
    assert m_brk["below_52w_low"] is True

    # 4. Profitable SELL near 52-week low ($59,900 vs cost $58,000) -> ALLOWED
    ok_prof, rsn_prof, _ = evaluate_ai_annual_low_sell_guard(
        {"intent_id": "s4", "decision": "SELL", "urgency": "NORMAL"},
        [],
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=59900.0,
        confidence=0.86,
        low_52w=55100.0,
        high_52w=98000.0,
        cost_basis_px=58000.0,
        spot_price=59900.0,
    )
    assert ok_prof is True and rsn_prof == ""

    # 5. Loss SELL well above 20% of 52-week range (Pos52w=35%) -> ALLOWED
    ok_mid, rsn_mid, _ = evaluate_ai_annual_low_sell_guard(
        {"intent_id": "s5", "decision": "SELL", "urgency": "NORMAL"},
        prior_buy,
        decision="SELL",
        symbol="BTCUSDC",
        venue="binance",
        price=70115.0,
        confidence=0.86,
        low_52w=55100.0,
        high_52w=98000.0,
        cost_basis_px=75000.0,
        spot_price=70115.0,
    )
    assert ok_mid is True and rsn_mid == ""

    # 6. Gateway integration: _resolve_symbol_52w_bounds_and_cost reads cachedb/macro/long_horizon_collect.json
    from pathlib import Path
    cdir = tmp_path / "cachedb"
    lh_path = Path(resolve_cachedb_filepath(os.path.join(str(cdir), CACHE_LONG_HORIZON_FILENAME)))
    lh_path.parent.mkdir(parents=True, exist_ok=True)
    lh_path.write_text(
        json.dumps({"items": {"BTCUSDC": {"low_52w": 55100.0, "high_52w": 98000.0}}}),
        encoding="utf-8",
    )
    gw = AutonomousIntentGateway(workspace_dir=str(tmp_path), cache_dir=str(cdir), notify_enabled=False)
    lo_52, hi_52, cost_px = gw._resolve_symbol_52w_bounds_and_cost("binance", "BTCUSDC")
    assert lo_52 == pytest.approx(55100.0)
    assert hi_52 == pytest.approx(98000.0)
    assert cost_px is None



def test_ai_guard_lane_and_symbol_risk_budget_pure():
    from order_guard import compute_symbol_risk_budget
    from providers.ai_survival_guard import evaluate_ai_guard_lane

    fills = [
        {"price": "53000", "executedQty": "0.05", "time": 1},
        {"price": "52000", "executedQty": "0.02", "time": 2},
    ]
    resting = [{"price": "51000", "origQty": "0.01", "time": 3}]
    budget = compute_symbol_risk_budget(fills, resting, 52500.0, 17239.0, 30.0)
    assert budget["budget_usd"] == pytest.approx(5171.7)
    assert budget["used_usd"] == pytest.approx(4200.0)  # 2650 + 1040 filled, 510 resting
    assert budget["left_usd"] == pytest.approx(971.7)
    assert budget["underwater"] is True
    assert compute_symbol_risk_budget(fills, [], 53500.0, 17239.0, 30.0)["underwater"] is False
    assert compute_symbol_risk_budget([], [], 52500.0, 17239.0, 30.0)["underwater"] is False
    assert compute_symbol_risk_budget(fills, [], 52500.0, None, 30.0) is None
    assert compute_symbol_risk_budget(fills, [], 52500.0, 17239.0, 0.0) is None
    # Resting bids the candidate order replaces are not used budget, and their notional can always be re-used:
    # a swap that adds no resting exposure is never blocked, even when fills alone exceed the budget
    swap = compute_symbol_risk_budget(fills, [], 52500.0, 17239.0, 30.0, replaced_buys=resting)
    assert swap["used_usd"] == pytest.approx(3690.0) and swap["replaced_usd"] == pytest.approx(510.0)
    assert swap["left_usd"] == pytest.approx(1481.7)
    over = compute_symbol_risk_budget(fills, [], 52500.0, 10000.0, 30.0, replaced_buys=resting)
    assert over["used_usd"] == pytest.approx(3690.0) and over["left_usd"] == pytest.approx(510.0)
    assert budget["replaced_usd"] == 0.0
    # An isolated owner (rtrade) uses none of the budget, neither with its fills nor with its resting bid
    rt_fill = {"price": "52000", "executedQty": "0.5", "time": 3, "owner": "rtrade"}
    rt_bid = {"price": "51000", "origQty": "0.2", "time": 4, "clientOrderId": "RT_rtrade-BTCUSDC_0_MXGJQ22M0V"}
    assert compute_symbol_risk_budget(fills + [rt_fill], resting + [rt_bid], 52500.0, 17239.0, 30.0) == budget

    base = dict(symbol="BTCUSDC", venue="binance", min_notional_usd=10.0, override_min_confidence=0.92)
    # Guarded lane: gates passed, any confidence
    ok, usd, rsn, m = evaluate_ai_guard_lane(decision="BUY", confidence=0.86, gate_reason=None, effective_usd=800.0, **base)
    assert ok and usd == 800.0 and rsn == "" and m == {"guard_lane": "guarded"}
    # A BUY refused by the profit gate is blocked below the override confidence
    ok, _, rsn, m = evaluate_ai_guard_lane(decision="BUY", confidence=0.91, gate_reason="profit_guard", effective_usd=800.0, **base)
    assert not ok and rsn.startswith("ai_guard_lane(BTCUSDC@binance:BUY refused by profit_guard, conf=0.91<override=0.92")
    assert m == {"gate_reason": "profit_guard"}
    # A SELL below the profit gate is a stop-loss: never blocked on confidence, only labelled
    ok, usd, rsn, m = evaluate_ai_guard_lane(decision="SELL", confidence=0.86, gate_reason="profit_guard", effective_usd=800.0, **base)
    assert ok and usd == 800.0 and rsn == "" and m == {"gate_reason": "profit_guard", "guard_lane": "override"}
    # A SELL over its reference but under the margin is a thin profit, not a stop-loss: refused at any
    # confidence, with the price at which it passes rounded up
    ok, _, rsn, m = evaluate_ai_guard_lane(
        decision="SELL", confidence=0.97, gate_reason="profit_below_margin", gate_pass_px=50575.123, effective_usd=800.0, **base
    )
    assert not ok
    assert rsn == "ai_guard_lane(BTCUSDC@binance:SELL refused by profit_below_margin, not overridable; passes at >=50575.2)"
    assert m == {"gate_pass_px": 50575.123, "gate_reason": "profit_below_margin"}
    # A short-trend refusal is final at any confidence; only the profit gate is overridable
    ok, _, rsn, m = evaluate_ai_guard_lane(decision="BUY", confidence=0.97, gate_reason="trend_deferred", effective_usd=800.0, **base)
    assert not ok and rsn == "ai_guard_lane(BTCUSDC@binance:BUY refused by trend_deferred, not overridable)"
    assert m == {"gate_reason": "trend_deferred"}
    # Override lane: very sure. A SELL stop-loss needs no budget; a BUY consumes it
    ok, usd, rsn, m = evaluate_ai_guard_lane(decision="SELL", confidence=0.92, gate_reason="profit_guard", effective_usd=800.0, **base)
    assert ok and usd == 800.0 and m["guard_lane"] == "override"
    ok, usd, rsn, m = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.93, gate_reason="profit_guard", effective_usd=3000.0,
        risk_budget=budget, risk_budget_required=True, **base
    )
    assert ok and usd == pytest.approx(971.7) and rsn.startswith("ai_risk_budget_clamped(BTCUSDC@binance:override")
    # Guarded BUY into an underwater position is capped by the same budget; above cost it is free
    ok, usd, rsn, _ = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.88, gate_reason=None, effective_usd=3000.0,
        risk_budget=budget, risk_budget_required=True, **base
    )
    assert ok and usd == pytest.approx(971.7) and "underwater" in rsn
    ok, usd, rsn, _ = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.88, gate_reason=None, effective_usd=3000.0,
        risk_budget={**budget, "underwater": False}, risk_budget_required=True, **base
    )
    assert ok and usd == 3000.0 and rsn == ""
    # Exhausted or unavailable budget fails closed on BUY only
    ok, _, rsn, _ = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.88, gate_reason=None, effective_usd=500.0,
        risk_budget={**budget, "left_usd": 4.0}, risk_budget_required=True, **base
    )
    assert not ok and rsn.startswith("ai_risk_budget_exhausted(BTCUSDC@binance:underwater")
    ok, _, rsn, _ = evaluate_ai_guard_lane(
        decision="BUY", confidence=0.88, gate_reason=None, effective_usd=500.0, risk_budget=None, risk_budget_required=True, **base
    )
    assert not ok and rsn == "ai_risk_budget_unavailable(BTCUSDC@binance)"
    assert evaluate_ai_guard_lane(
        decision="SELL", confidence=0.88, gate_reason=None, effective_usd=500.0, risk_budget=None, risk_budget_required=True, **base
    )[0]
    # Lanes disabled (legacy): a refused order is not blocked
    assert evaluate_ai_guard_lane(
        decision="BUY", symbol="BTCUSDC", venue="binance", confidence=0.5, gate_reason="profit_guard",
        effective_usd=500.0, min_notional_usd=10.0,
    ) == (True, 500.0, "", {})


def _lane_intent(side, *, conf, px, usd=1000.0, **extra):
    plan_defaults = (
        {"invalidation_px": round(px * 0.96, 2), "target_px": round(px * 1.08, 2)}
        if str(side).upper() == "BUY"
        else {}
    )
    return {
        "id": f"lane_{side.lower()}_{int(conf * 100)}_{int(px)}_{len(extra)}",
        "decision": side,
        "symbol": "BTCUSDC",
        "venue": "binance",
        "order_type": "LIMIT",
        "limit_price": px,
        "confidence": conf,
        "suggested_notional_usd": usd,
        "status": "PENDING",
        "thesis": "lane test",
        **plan_defaults,
        **extra,
    }


def test_hold_bias_asks_a_profit_sale_for_a_share_of_the_daily_range_and_leaves_loss_exits_alone(temp_workspace):
    from providers.ai_survival_guard import evaluate_ai_hold_bias_sell_guard

    base = dict(
        symbol="HYPEUSDC", venue="hyperliquid", cost_px=60.0, adr_pct=11.0, recent_high_px=66.0,
        profit_adr_mult=0.75, fall_adr_mult=1.0,
    )
    # Floor 0.75 x 11% = 8.25% over the cost of 60, so the sale passes from 64.95
    ok, rsn, metrics = evaluate_ai_hold_bias_sell_guard(price=62.0, **base)
    assert not ok
    assert rsn.startswith("ai_hold_bias_sell(HYPEUSDC@hyperliquid: +3.33% over the cost 60 is under 0.75 x ADR7 11.00% = 8.25%; ")
    assert "passes at >=64.95" in rsn
    assert metrics == {
        "hold_bias_cost_px": 60.0, "hold_bias_profit_pct": 3.333, "hold_bias_floor_pct": 8.25,
        "hold_bias_pass_px": pytest.approx(64.95),
    }
    assert evaluate_ai_hold_bias_sell_guard(price=65.0, **base)[0]  # Over the floor
    assert not evaluate_ai_hold_bias_sell_guard(price=60.0, **base)[0]  # At the cost: still a profit sale under it
    assert evaluate_ai_hold_bias_sell_guard(price=59.9, **base)[0]  # Under the cost: a loss exit, not this rule's
    # Explosive fall: more than one daily range under the high of today and yesterday lifts the floor
    ok, _, metrics = evaluate_ai_hold_bias_sell_guard(price=62.0, **{**base, "recent_high_px": 70.0})
    assert ok and metrics["hold_bias_explosive_fall"] is True
    # An unknown cost or range never traps the exit
    assert evaluate_ai_hold_bias_sell_guard(price=62.0, **{**base, "cost_px": None}) == (True, "", {})
    assert evaluate_ai_hold_bias_sell_guard(price=62.0, **{**base, "adr_pct": None}) == (True, "", {})

    # The gateway applies it to the symbols of order_guard.conf, before the lanes, with the cost the lanes judge by
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    assert gw.hold_bias_symbols == {"HYPEUSDC", "SPCXXUSD", "SPCXUSEQ"}
    assert (gw.hold_bias_profit_adr_mult, gw.hold_bias_fall_adr_mult) == (0.75, 1.0)
    gw.guard_override_min_confidence = 0.92
    gw.hold_bias_symbols = frozenset({"BTCUSDC"})
    inst = _make_mock_inst(price=50000.0, free_balance=5000.0, place_return={"orderId": "hold_ord", "status": "NEW"})
    inst.probe_entry_gates.return_value = None
    inst.profit_reference_px.return_value = 49000.0

    def _run(intent):
        inst.place.reset_mock()
        with patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(gw, "_load_long_horizon_record", return_value={"adr_7d_pct": 4.0, "high_2d": 50400.0}):
            return gw.process_intent(intent, instruments_map={"BTC": inst})

    # +2.24% over the cost against a floor of 3%: refused although the profit gate itself would pass it
    rec = _run(_lane_intent("SELL", conf=0.88, px=50100.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_hold_bias_sell(BTCUSDC@binance: +2.24% over the cost 49000 is under 0.75 x ADR7")
    inst.place.assert_not_called()
    assert inst.profit_reference_px.call_args.args == ("SELL", 50100.0)
    assert inst.profit_reference_px.call_args.kwargs["qty"] == pytest.approx(1000.0 / 50100.0)  # the order's own lots
    # An order that reaches a lot under the floor is cut to the lots that clear it, as the lot rule cuts: the
    # 0.012 BTC bought at 48,000 are +4.4% at 50,100, the 49,000 lot the order also reached is +2.24%.
    inst.open_lots.return_value = [[0.012, 48000.0, "tradeall", {}], [0.02, 49000.0, "manual", {}]]
    rec = _run(_lane_intent("SELL", conf=0.88, px=50100.0))
    assert rec["status"] == "EXECUTED"
    assert rec["hold_bias_clamped"].startswith("ai_hold_bias_sell(BTCUSDC@binance: +2.24% over the cost 49000")
    assert inst.place.call_args.kwargs["qty"] == pytest.approx(0.012)
    # With less than the minimum notional left, or a book that cannot be read, the order stays refused.
    inst.open_lots.return_value = [[0.00001, 48000.0, "tradeall", {}], [0.02, 49000.0, "manual", {}]]
    assert _run(_lane_intent("SELL", conf=0.88, px=50100.0))["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    inst.open_lots.side_effect = RuntimeError("history unavailable")
    assert _run(_lane_intent("SELL", conf=0.88, px=50100.0))["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    inst.open_lots.side_effect = None
    inst.open_lots.return_value = []
    # Over the floor it goes on to the lanes and is placed
    assert _run(_lane_intent("SELL", conf=0.88, px=50600.0))["status"] == "EXECUTED"
    # Another symbol is not held back
    gw.hold_bias_symbols = frozenset({"HYPEUSDC"})
    assert _run(_lane_intent("SELL", conf=0.88, px=50100.0))["status"] == "EXECUTED"


def test_gateway_ai_orders_pass_trend_gate_always_and_profit_gate_unless_very_sure(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    inst = _make_mock_inst(price=50000.0, free_balance=5000.0, place_return={"orderId": "lane_ord", "status": "NEW"})

    def _own_stopped_lot(_inst, _sym, _venue, _px, _spot, usd, gate_reason, *_rest):
        # What a SELL here would close is a lot the AI bought whose stop is confirmed (the lot scope has its own test).
        return True, usd, "", {}, gate_reason

    def _run(intent):
        with patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(gw, "_resolve_ai_sell_lot_scope", side_effect=_own_stopped_lot):
            return gw.process_intent(intent, instruments_map={"BTC": inst})

    # Guarded lane refused by the profit gate, confidence below the override -> rejected, nothing placed
    inst.probe_entry_gates.return_value = "profit_guard"
    rec = _run(_lane_intent("BUY", conf=0.88, px=49900.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_guard_lane(BTCUSDC@binance:BUY refused by profit_guard")
    assert rec["guard_gate_reason"] == "profit_guard" and "guard_lane" not in rec
    inst.place.assert_not_called()
    # The instrument receives the live spot and decides itself whether the bid rests deep enough to skip the trend
    # gate, and the order's own quantity, which the dynamic profit reference pairs with the sales it buys back
    assert inst.probe_entry_gates.call_args.args == ("BUY", 49900.0)
    assert inst.probe_entry_gates.call_args.kwargs == {
        "spot_price": pytest.approx(50000.0), "qty": pytest.approx(1000.0 / 49900.0),
    }

    # The refusal names the price the instrument says would pass, so the next cycle can re-issue the bid there
    inst.entry_gate_pass_price.return_value = 49426.0
    rec = _run(_lane_intent("BUY", conf=0.88, px=49900.0))
    assert rec["circuit_breaker_reason"].endswith("; passes at <=49426)")
    assert inst.entry_gate_pass_price.call_args.args == ("BUY", 49900.0, "profit_guard")
    assert inst.entry_gate_pass_price.call_args.kwargs == {
        "spot_price": pytest.approx(50000.0), "qty": pytest.approx(1000.0 / 49900.0),
    }
    inst.entry_gate_pass_price.return_value = None

    # A short-trend refusal is final: even a very sure BUY is rejected
    inst.probe_entry_gates.return_value = "trend_deferred"
    rec = _run(_lane_intent("BUY", conf=0.95, px=49950.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"] == "ai_guard_lane(BTCUSDC@binance:BUY refused by trend_deferred, not overridable)"
    inst.place.assert_not_called()

    # Very sure -> override lane, for the profit gate only
    inst.probe_entry_gates.return_value = "profit_guard"
    rec = _run(_lane_intent("BUY", conf=0.93, px=49900.0))
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "override" and rec["guard_gate_reason"] == "profit_guard"

    # Gates pass -> guarded lane at ordinary confidence
    inst.probe_entry_gates.return_value = None
    rec = _run(_lane_intent("BUY", conf=0.86, px=49800.0))
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "guarded" and "guard_gate_reason" not in rec
    assert "size_guard_scaled" not in rec and inst.place.call_args.kwargs["qty"] == pytest.approx(1000.0 / 49800.0)

    # The bots' on-chain inflow brake sizes an AI BUY on both lanes and never refuses it; a SELL is not touched
    import external_order_guard
    from intelligence.external.collectors.onchain_flow_collector import OnChainFlowCollector
    from state_io import atomic_write_json
    from tests.conftest import make_test_margins

    onchain = OnChainFlowCollector(cachedb_dir=os.path.join(ws, "onchain_cachedb"))
    atomic_write_json(
        onchain.eval_path,
        {"ts": time.time(), "decision_gate": {}, "exchange_flow_zscore": 1.5, "exchange_flow_state": "ELEVATED"},
    )
    brake = make_test_margins()["onchain_inflow_elevated_scale"]
    with patch.object(external_order_guard, "get_onchain_flow_collector", return_value=onchain):
        rec = _run(_lane_intent("BUY", conf=0.86, px=49750.0))
        assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "guarded"
        assert rec["size_guard_scaled"].startswith("elevated_btc_exchange_net_inflow")
        assert inst.place.call_args.kwargs["qty"] == pytest.approx(brake * 1000.0 / 49750.0)
        inst.probe_entry_gates.return_value = "profit_guard"
        rec = _run(_lane_intent("BUY", conf=0.93, px=49740.0))
        assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "override"
        assert inst.place.call_args.kwargs["qty"] == pytest.approx(brake * 1000.0 / 49740.0)
        inst._provider.free_balance.return_value = 0.5
        rec = _run(_lane_intent("SELL", conf=0.88, px=50150.0))
        assert rec["status"] == "EXECUTED" and "size_guard_scaled" not in rec
        inst._provider.free_balance.return_value = 5000.0
        # The same guard's second leg (total stablecoin supply shrinking over 7 days) sizes the AI BUY as well
        atomic_write_json(onchain.eval_path, {"ts": time.time(), "exchange_flow_zscore": 0.2, "stablecoin_d7d_pct": -0.4})
        inst.probe_entry_gates.return_value = None
        rec = _run(_lane_intent("BUY", conf=0.86, px=49735.0))
        assert rec["status"] == "EXECUTED" and rec["size_guard_scaled"] == "stablecoin_supply_shrinking (7d=-0.40%)"
        assert inst.place.call_args.kwargs["qty"] == pytest.approx(make_test_margins()["onchain_stable_shrink_scale"] * 1000.0 / 49735.0)
        # Lanes off (legacy bypass-all): the brake does not apply
        gw.guard_override_min_confidence = 0.0
        rec = _run(_lane_intent("BUY", conf=0.86, px=49730.0))
        assert rec["status"] == "EXECUTED" and "size_guard_scaled" not in rec
        gw.guard_override_min_confidence = 0.92

    # A SELL below the profit gate of a lot the AI may stop is a stop-loss: ordinary confidence, never trend-gated
    inst.probe_entry_gates.return_value = "profit_guard"
    inst._provider.free_balance.return_value = 0.5
    rec = _run(_lane_intent("SELL", conf=0.88, px=50100.0))
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "override" and rec["guard_gate_reason"] == "profit_guard"
    assert inst.probe_entry_gates.call_args.args[0] == "SELL"

    # A broken gate read fails closed into the override requirement
    inst.probe_entry_gates.side_effect = RuntimeError("order history unavailable")
    inst._provider.free_balance.return_value = 5000.0
    rec = _run(_lane_intent("BUY", conf=0.88, px=49700.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and "gate_unavailable" in rec["circuit_breaker_reason"]


def test_ai_sell_gate_unavailable_is_lot_scoped_fail_closed(temp_workspace):
    """Option A (#1): a gate probe read error (gate_unavailable) on a by=AI SELL is lot-scoped, not fail-open.

    With the profit gate unreadable in_profit_qty=0, so only the AI's own confirmed-stop lots may sell;
    operator/bot lots and Kraken xStocks are held (no unjudged loss sale). The own stop is not trapped.
    """
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92

    inst = _make_mock_inst("BTCUSDC", price=50000.0, free_balance=5000.0,
                           place_return={"orderId": "GU1", "status": "NEW"})
    inst.probe_entry_gates.side_effect = RuntimeError("order history unavailable")
    inst.open_orders.return_value = []
    inst.open_lots.return_value = [[0.01, 49000.0, "ai_executor", {"orderId": "AI_GU1", "timestamp": 1.797e12}]]

    def _sell(usd=300.0, px=50100.0):
        inst.place.reset_mock()
        with patch.object(gw, "_dispatch_notify", return_value=True):
            return gw.submit(
                {"decision": "SELL", "symbol": "BTCUSDC", "venue": "binance", "order_type": "LIMIT",
                 "limit_price": px, "confidence": 0.93, "suggested_notional_usd": usd},
                source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": inst},
            )

    # No own confirmed stop -> nothing sellable -> refused (operator/bot lots held), not executed unjudged.
    with patch("orchestratorTrade.autonomous_intent_gateway.evaluate_ai_stop_loss_scope", return_value=(0.0, {})):
        rec = _sell()
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_sell_lot_scope(BTCUSDC@binance: $0 sellable")
    inst.place.assert_not_called()

    # An own confirmed-stop lot still sells (stop-loss not trapped on a broken gate read), clamped to that qty.
    with patch("orchestratorTrade.autonomous_intent_gateway.evaluate_ai_stop_loss_scope", return_value=(0.004, {})):
        rec = _sell()
    assert rec["status"] == "EXECUTED"
    assert rec["guard_lane"] == "override" and rec["guard_gate_reason"] == "profit_guard"
    assert inst.place.call_args.kwargs["qty"] == pytest.approx(0.004)
    assert rec["lot_scope_clamped"].startswith("ai_sell_lot_scope_clamped(BTCUSDC@binance: $300 -> $200")

    # Kraken xStocks (strict profit-only, lanes off): a gate read error holds the operator lot, never loss-sells it.
    gw.hold_bias_firm_symbols = frozenset()  # The lot rule alone; the firm floor has its own test.
    xs = _make_mock_inst("SPCXxUSD", base="SPCXx", quote="USD", venue="kraken", price=133.0,
                         free_balance=3.0, place_return={"orderId": "OX1", "status": "NEW"})
    xs.probe_entry_gates.side_effect = RuntimeError("history down")
    xs.open_orders.return_value = []
    xs.open_lots.return_value = [[2.992, 134.844, "unspecified", {"orderId": "TSR1", "timestamp": 1.7955e12}]]
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec = gw.submit(
            {"decision": "SELL", "symbol": "SPCXxUSD", "venue": "kraken", "order_type": "LIMIT",
             "limit_price": 133.0, "confidence": 0.95, "suggested_notional_usd": 300.0, "urgency": "HIGH"},
            source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"SPCXxUSD": xs},
        )
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_sell_lot_scope(SPCXxUSD@kraken: $0 sellable")
    xs.place.assert_not_called()


def test_ai_sell_lot_scope_covers_a_venue_judged_lot_by_lot_outside_the_two_lanes(temp_workspace):
    """SPCXxUSD on Kraken can only be sold through the API, so every lot there is one the operator bought. With
    kraken_sell_reference = lots a by=AI SELL of it is a profit sale or nothing, and no stop is kept for it."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.hold_bias_firm_symbols = frozenset()  # The lot rule alone; the firm floor has its own test.
    assert not gw._is_sell_lot_scope("SPCXxUSD", "kraken")  # legacy bypass-all: the AI obeys no gate
    gw.guard_override_min_confidence = 0.92
    assert gw._is_sell_lot_scope("SPCXxUSD", "kraken") and not gw._is_guard_lane_scope("SPCXxUSD", "kraken")
    assert gw._is_sell_lot_scope("BTCUSDC", "binance") and gw._is_sell_lot_scope("SPCX_US_EQ", "t212")

    inst = _make_mock_inst(
        "SPCXxUSD", base="SPCXx", quote="USD", venue="kraken", price=133.0, free_balance=3.0,
        place_return={"orderId": "OX1", "status": "NEW"},
    )
    inst.open_orders.return_value = []
    inst.probe_entry_gates.return_value = "profit_guard"  # 133 is under the lot bought at 134.84
    inst.entry_gate_pass_price.return_value = 136.3947
    inst.open_lots.return_value = [[2.992, 134.844, "unspecified", {"orderId": "TSR6LOW-BZ47F-UY2BA", "timestamp": 1.7955e12}]]

    def _sell(px, **extra):
        inst.place.reset_mock()
        with patch.object(gw, "_dispatch_notify", return_value=True):
            return gw.submit(
                {"decision": "SELL", "symbol": "SPCXxUSD", "venue": "kraken", "order_type": "LIMIT", "limit_price": px,
                 "confidence": 0.95, "suggested_notional_usd": 300.0, **extra},
                source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"SPCXxUSD": inst},
            )

    # Under the operator's cost: refused at any confidence and urgency, and told where a profit sale passes
    rec = _sell(133.0, urgency="HIGH")
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_sell_lot_scope(SPCXxUSD@kraken: $0 sellable")
    assert rec["circuit_breaker_reason"].endswith("a profit sale passes at >=136.395)")
    inst.place.assert_not_called()
    assert inst.probe_entry_gates.call_args.args[0] == "SELL"
    # In profit the gate passes it; an order larger than the lots in profit is cut to them
    inst._provider.get_current_price.return_value = 139.0
    inst.probe_entry_gates.return_value = None
    rec = _sell(139.6)
    assert rec["status"] == "EXECUTED" and "guard_lane" not in rec and "lot_scope_clamped" not in rec
    inst.profit_qty_cap.return_value = 1.0
    rec = _sell(139.7)
    assert rec["status"] == "EXECUTED" and inst.place.call_args.kwargs["qty"] == pytest.approx(1.0)
    assert rec["lot_scope_clamped"] == "ai_sell_lot_scope_clamped(SPCXxUSD@kraken: $300 -> $140)"


def test_the_firm_floor_of_a_kraken_xstock_yields_to_nothing(temp_workspace):
    """The AI may sell the owner's Nvidia at the raised gain or not at all: an explosive fall, a loss exit and an
    unknown cost or range, which lift the floor of the other hold-bias symbols, do not lift a firm one."""
    from providers.ai_survival_guard import evaluate_ai_hold_bias_sell_guard

    # The position of 22 Dec 2026: 135.4 is 7.4% under the two-day high, more than one daily range of 5.672%.
    base = dict(
        symbol="NVDAxUSD", venue="kraken", price=135.4, cost_px=130.4617, adr_pct=5.672, recent_high_px=146.19,
        profit_adr_mult=0.75, fall_adr_mult=1.0,
    )
    for lifted in ({}, {"price": 129.0}, {"cost_px": None}, {"adr_pct": None}):
        assert evaluate_ai_hold_bias_sell_guard(**{**base, **lifted})[0]
        assert not evaluate_ai_hold_bias_sell_guard(**{**base, **lifted}, firm=True)[0]
    assert "passes at >=136.012)" in evaluate_ai_hold_bias_sell_guard(**base, firm=True)[1]
    assert evaluate_ai_hold_bias_sell_guard(**{**base, "price": 136.02}, firm=True)[0]

    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    assert gw.hold_bias_firm_symbols == {"SPCXXUSD"}
    gw.guard_override_min_confidence = 0.92
    gw._load_long_horizon_record = lambda symbol: {"adr_7d_pct": 5.672, "high_2d": 146.19}
    gw._resolve_tokenized_equity_cost_basis = lambda venue, symbol, now_ts=None: 130.4617

    def _sell(px):
        inst = _make_mock_inst(
            "SPCXxUSD", base="SPCXx", quote="USD", venue="kraken", price=px, free_balance=23.175,
            place_return={"orderId": "OX1", "status": "NEW"},
        )
        inst.open_orders.return_value = []
        inst.probe_entry_gates.return_value = None  # The gate itself would pass the order.
        inst.open_lots.return_value = [[23.175, 130.4617, "unspecified", {}]]
        with patch.object(gw, "_dispatch_notify", return_value=True):
            return gw.submit(
                {"decision": "SELL", "symbol": "SPCXxUSD", "venue": "kraken", "order_type": "LIMIT", "limit_price": px,
                 "confidence": 0.99, "urgency": "HIGH", "suggested_notional_usd": 300.0},
                source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"SPCXxUSD": inst},
            ), inst

    for px in (129.0, 132.0, 135.4):  # A loss, the 1.15% margin of the venue, the price of that morning.
        rec, inst = _sell(px)
        assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
        assert rec["circuit_breaker_reason"].startswith("ai_hold_bias_sell(SPCXxUSD@kraken: ")
        inst.place.assert_not_called()
    assert _sell(136.1)[0]["status"] == "EXECUTED"


def test_ai_never_sells_tokenized_shares_whose_cost_is_unknown(temp_workspace):
    """The profit gate passes what has no lot in the history. Of a tokenized share the operator paid in EUR or
    transferred in, a by=AI SELL closes only the part whose cost is known, however urgent it is."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92

    def _sell(symbol, base, quote, venue, lots):
        inst = _make_mock_inst(
            symbol, base=base, quote=quote, venue=venue, price=100.0, free_balance=5.0,
            place_return={"orderId": "OX1", "status": "NEW"},
        )
        inst.open_orders.return_value = []
        inst.probe_entry_gates.return_value = None  # The gate has nothing against the order.
        inst.open_lots.side_effect = [lots]
        with patch.object(gw, "_dispatch_notify", return_value=True):
            rec = gw.submit(
                {"decision": "SELL", "symbol": symbol, "venue": venue, "order_type": "LIMIT", "limit_price": 100.0,
                 "confidence": 0.95, "urgency": "HIGH", "suggested_notional_usd": 300.0},
                source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={symbol: inst},
            )
        return rec, inst

    def _lot(qty):
        return [qty, 90.0, "unspecified", {}]

    xstock = ("NVDAxUSD", "NVDAx", "USD", "kraken")
    for lots in ([], RuntimeError("history unreadable")):
        rec, inst = _sell(*xstock, lots)
        assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
        assert rec["circuit_breaker_reason"] == (
            "ai_sell_unknown_cost(NVDAxUSD@kraken: the cost is known for $0 of $300)"
        )
        inst.place.assert_not_called()

    rec, inst = _sell(*xstock, [_lot(0.5), _lot(1.5)])
    assert rec["status"] == "EXECUTED" and inst.place.call_args.kwargs["qty"] == pytest.approx(2.0)
    assert rec["lot_scope_clamped"] == "ai_sell_unknown_cost(NVDAxUSD@kraken: the cost is known for $200 of $300)"

    rec, inst = _sell(*xstock, [_lot(5.0)])
    assert rec["status"] == "EXECUTED" and inst.place.call_args.kwargs["qty"] == pytest.approx(3.0)
    assert "lot_scope_clamped" not in rec

    rec, _ = _sell("BTCUSDC", "BTC", "USDC", "binance", [])  # Other assets keep the rule they had.
    assert rec["status"] == "EXECUTED"


def test_ai_stop_loss_on_a_lot_scoped_share_waits_out_the_us_cash_open(temp_workspace):
    """Trading 212 is judged lot by lot outside the two lanes: a by=AI SELL that reaches into the AI's own loss
    lots is a stop-loss and is deferred right after the US cash open like one on the override lane."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    gw.stop_loss_us_open_grace_min = 15.0
    inst = _make_mock_inst(
        "NVDA_US_EQ", base="NVDA", quote="USD", venue="t212", price=120.0, free_balance=2.0,
        place_return={"orderId": "NV1", "status": "NEW"},
    )
    inst.open_orders.return_value = []
    inst.probe_entry_gates.return_value = "profit_guard"

    def _sell(open_age_min):
        with patch.object(gw, "_dispatch_notify", return_value=True), patch.object(
            gw, "_resolve_ai_sell_lot_scope", return_value=(True, 200.0, "", {}, "profit_guard")
        ), patch("orchestratorTrade.autonomous_intent_gateway.us_rth_open_age_min", return_value=open_age_min):
            return gw.submit(
                {"decision": "SELL", "symbol": "NVDA_US_EQ", "venue": "t212", "order_type": "LIMIT",
                 "limit_price": 120.0, "confidence": 0.95, "suggested_notional_usd": 200.0, "urgency": "HIGH"},
                source="auto_sharetrade_executor", max_mode="enforce", instruments_map={"NVDA_US_EQ": inst},
            )

    rec = _sell(4.0)
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_stop_loss_us_open_grace(NVDA_US_EQ@t212")
    inst.place.assert_not_called()
    assert _sell(20.0)["status"] == "EXECUTED"


def test_gateway_lowers_a_near_miss_resting_bid_onto_the_gate_line(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    inst = _make_mock_inst(price=50000.0, free_balance=5000.0, place_return={"orderId": "line_ord", "status": "NEW"})
    line = 49426.0
    probe_qtys = []

    def _probe(_side, px, spot_price=None, qty=None):
        probe_qtys.append(qty * px)  # The probe is asked about the order's own size.
        return None if px <= line else "profit_guard"

    inst.probe_entry_gates.side_effect = _probe
    inst.entry_gate_pass_price.return_value = 49426.37
    inst.floor_price_to_tick.return_value = line

    def _run(intent):
        with patch.object(gw, "_dispatch_notify", return_value=True):
            return gw.process_intent(intent, instruments_map={"BTC": inst})

    # 0.4% over the line at ordinary confidence: placed on the line in this cycle, every guard judging that price
    rec = _run(_lane_intent("BUY", conf=0.88, px=49620.0))
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "guarded" and "guard_gate_reason" not in rec
    assert rec["limit_price"] == line and rec["requested_price"] == line
    assert rec["gate_repriced"] == "profit_guard:49620->49426"
    assert probe_qtys and all(usd == pytest.approx(probe_qtys[0]) for usd in probe_qtys)
    assert inst.entry_gate_pass_price.call_args.kwargs["qty"] == pytest.approx(probe_qtys[0] / 49620.0)
    inst.floor_price_to_tick.assert_called_once_with(49426.37)
    assert inst.place.call_args.kwargs["price"] == pytest.approx(line)
    inst.place.reset_mock()

    # Very sure: the override lane is the AI's own call and keeps its price
    rec = _run(_lane_intent("BUY", conf=0.93, px=49630.0))
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "override" and "gate_repriced" not in rec
    assert inst.place.call_args.kwargs["price"] == pytest.approx(49630.0)
    inst.place.reset_mock()

    # A miss of a margin or more, or a plan invalidated above the line, stays refused and names the passing price
    for refused in (
        _lane_intent("BUY", conf=0.88, px=50100.0),
        _lane_intent("BUY", conf=0.88, px=49640.0, invalidation_px=49500.0),
    ):
        rec = _run(refused)
        assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and "gate_repriced" not in rec
        assert rec["circuit_breaker_reason"].endswith("; passes at <=49426.3)")
    # A venue grid with no price on the right side of the line: the AI's price stands and is refused
    inst.floor_price_to_tick.return_value = 49427.0
    rec = _run(_lane_intent("BUY", conf=0.88, px=49650.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and rec["limit_price"] == 49650.0
    inst.floor_price_to_tick.return_value = None
    rec = _run(_lane_intent("BUY", conf=0.88, px=49660.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and rec["limit_price"] == 49660.0
    inst.place.assert_not_called()


def test_ai_stop_loss_deferral_pure_sharp_fall():
    from providers.ai_survival_guard import KINEMATIC_WINDOW_MIN, evaluate_ai_stop_loss_deferral

    base = dict(symbol="TAOUSDC", venue="binance", margin_pct=1.15)
    # Nothing known: an exit is never deferred by a missing read
    assert evaluate_ai_stop_loss_deferral(**base) == (True, "", {})
    # Sharp fall: at least one profit margin per kinematic window (1.15% / 5 min = 0.23 %/min), whatever the acceleration
    assert KINEMATIC_WINDOW_MIN == 5.0
    ok, rsn, m = evaluate_ai_stop_loss_deferral(vel_5m=-2.03, **base)  # the TAO stop of 2026-12-05 01:09
    assert not ok and rsn.startswith("ai_stop_loss_sharp_fall(TAOUSDC@binance: vel_5m=") and "10.15% per 5m >= margin 1.15%" in rsn
    assert m["fall_per_window_pct"] == 10.15
    assert not evaluate_ai_stop_loss_deferral(vel_5m=-0.23, **base)[0]
    # A slower fall, a rise, or an unknown margin or speed: the stop-loss goes out
    assert evaluate_ai_stop_loss_deferral(vel_5m=-0.20, **base)[0]
    assert evaluate_ai_stop_loss_deferral(vel_5m=0.80, **base)[0]
    assert evaluate_ai_stop_loss_deferral(vel_5m=-0.60, **{**base, "margin_pct": None})[0]


def _lot_fill(order_id, client_order_id, ts):
    return {"orderId": order_id, "clientOrderId": client_order_id, "time": ts * 1000.0}


def test_ai_stop_loss_scope_is_the_ais_own_lots_with_a_confirmed_stop():
    """ARBUSDC, 9 Dec 2026: the AI sold at a loss, three minutes after the 24h low, lots tradeall and the operator
    had bought. A loss exit now closes only a lot the AI bought, once the stop of its plan is confirmed."""
    from providers.ai_survival_guard import evaluate_ai_sell_lot_scope, evaluate_ai_stop_loss_scope
    from providers.intent_state import index_intents_by_order_id

    now = 1_796_845_500.0
    ai_buy = {
        "intent_id": "intent_1_buy_arbusdc", "decision": "BUY", "symbol": "ARBUSDC", "venue": "binance",
        "invalidation_px": 0.0975, "target_px": 0.108, "execution_payload": {"orderId": 501},
    }
    lots = [
        [5000.0, 0.1005, "tradeall", _lot_fill("400", "TA_OR_abfb8031ae8c436d9259", now - 4200.0)],
        [4000.0, 0.1010, "ai_executor", _lot_fill("501", "AI_intent_1_buy_arbusdc", now - 3600.0)],
        [4400.0, 0.1025, "manual", _lot_fill("300", "and_0877f241ce014e25b389f7f878eb5e7b", now - 60000.0)],
    ]
    base = dict(
        margin_pct=1.15, lots=lots,
        intents_by_order_id=index_intents_by_order_id([ai_buy], venue="binance", symbol="ARBUSDC"), now_ts=now, symbol="ARBUSDC", venue="binance",
    )
    # No bar to judge by: the spot decides, as it does for a plan status. Only the AI's lot is ever in scope
    qty, m = evaluate_ai_stop_loss_scope(price=0.0970, spot_price=0.0970, **base)
    assert qty == 4000.0 and m == {"stop_loss_scope_qty": 4000.0, "stop_loss_confirmed_qty": 4000.0}
    qty, m = evaluate_ai_stop_loss_scope(price=0.0988, spot_price=0.0988, **base)
    assert qty == 0.0 and m["stop_loss_scope_qty"] == 4000.0
    # With bars a tick under the stop is no confirmation (51 seconds under 0.0975 that evening); a 15m close is
    wick = [[now - 900.0 + k * 60.0, px] for k, px in enumerate((0.0985, 0.0976, 0.0973, 0.0979, 0.0988))]
    qty, _ = evaluate_ai_stop_loss_scope(price=0.0973, spot_price=0.0973, price_bars=wick, invalidation_close_min=15.0, **base)
    assert qty == 0.0
    closed = [[now - 1800.0, 0.0985], [now - 960.0, 0.0972], [now - 120.0, 0.0974]]
    closed = [[t - (t % 900.0) + off, px] for (t, px), off in zip(closed, (60.0, 890.0, 60.0))]
    qty, _ = evaluate_ai_stop_loss_scope(price=0.0974, spot_price=0.0974, price_bars=closed, invalidation_close_min=15.0, **base)
    assert qty == 4000.0
    # A plan already frozen INVALIDATED stays a confirmed stop after the price is back over it
    frozen = index_intents_by_order_id([{**ai_buy, "resolved_plan_status": "INVALIDATED"}], venue="binance", symbol="ARBUSDC")
    qty, _ = evaluate_ai_stop_loss_scope(price=0.0995, spot_price=0.0995, **{**base, "intents_by_order_id": frozen})
    assert qty == 4000.0
    # A lot the gate already lets go in profit is not a loss lot; an AI lot whose order has no plan has no stop
    assert evaluate_ai_stop_loss_scope(price=0.1030, spot_price=0.0970, **base)[0] == 0.0
    assert evaluate_ai_stop_loss_scope(price=0.0970, spot_price=0.0970, **{**base, "intents_by_order_id": {}})[0] == 0.0
    # Nobody else's lot is ever in scope: with the AI's lot gone, the bot's and the operator's count for nothing
    others = [lot for lot in lots if lot[2] != "ai_executor"]
    assert evaluate_ai_stop_loss_scope(price=0.0970, spot_price=0.0970, **{**base, "lots": others}) == (
        0.0, {"stop_loss_scope_qty": 0.0, "stop_loss_confirmed_qty": 0.0}
    )

    # The order is cut to the lots in profit plus the stopped own lots; with neither it is refused and told the line
    ok, usd, rsn, m = evaluate_ai_sell_lot_scope(
        symbol="ARBUSDC", venue="binance", price=0.0988, effective_usd=750.0, min_notional_usd=25.0,
        in_profit_qty=0.0, stop_loss_qty=0.0, gate_pass_px=0.10166,
    )
    assert not ok and usd == 750.0 and m == {"in_profit_qty": 0.0, "stop_loss_qty": 0.0}
    assert rsn == (
        "ai_sell_lot_scope(ARBUSDC@binance: $0 sellable, no lot in profit at this price and no lot of yours with a "
        "confirmed stop; bot and operator lots sell only in profit; a profit sale passes at >=0.10166)"
    )
    ok, usd, rsn, _ = evaluate_ai_sell_lot_scope(
        symbol="ARBUSDC", venue="binance", price=0.0974, effective_usd=750.0, min_notional_usd=25.0,
        in_profit_qty=0.0, stop_loss_qty=4000.0,
    )
    assert ok and usd == pytest.approx(389.6) and rsn == "ai_sell_lot_scope_clamped(ARBUSDC@binance: $750 -> $390)"
    assert evaluate_ai_sell_lot_scope(
        symbol="ARBUSDC", venue="binance", price=0.0974, effective_usd=300.0, min_notional_usd=25.0,
        in_profit_qty=1000.0, stop_loss_qty=4000.0,
    )[:3] == (True, 300.0, "")


def test_ai_stop_loss_plan_identity_is_venue_scoped():
    """A namesake order id on another venue must not lend its stop to this lot (22 Dec 2026 audit, P1).

    Binance and Kraken both number their orders from 1: an unscoped {order id: intent} index lets the
    Kraken plan overwrite the Binance one, and a loss sale was authorized by a stranger's invalidation
    level, depending on the order of the intents in the file.
    """
    from providers.ai_survival_guard import evaluate_ai_stop_loss_scope
    from providers.intent_state import index_intents_by_order_id

    now = 1_796_845_500.0
    binance_buy = {
        "intent_id": "intent_1_buy_btcusdc", "decision": "BUY", "symbol": "BTCUSDC", "venue": "binance",
        "invalidation_px": 46000.0, "target_px": 54000.0, "execution_payload": {"orderId": "731"},
    }
    kraken_buy = {
        "intent_id": "intent_2_buy_btcusd", "decision": "BUY", "symbol": "BTCUSD", "venue": "kraken",
        "invalidation_px": 48000.0, "target_px": 54000.0, "execution_payload": {"orderId": "731"},
    }
    lot = [0.01, 50000.0, "ai_executor", _lot_fill("731", "", now - 3600.0)]
    base = dict(price=47500.0, spot_price=47500.0, margin_pct=1.15, lots=[lot], now_ts=now,
                symbol="BTCUSDC", venue="binance")
    # The lot's own stop (46,000) is not confirmed at 47,500: no loss sale, whatever the file order.
    for intents in ([binance_buy, kraken_buy], [kraken_buy, binance_buy]):
        scoped = index_intents_by_order_id(intents, venue="binance", symbol="BTCUSDC")
        assert scoped.get("731") is binance_buy
        qty, m = evaluate_ai_stop_loss_scope(intents_by_order_id=scoped, **base)
        assert qty == 0.0 and m["stop_loss_scope_qty"] == 0.01
    # The Binance plan's own confirmed stop still sells its lot: scoping hides nothing of the lot's own.
    confirmed = {**binance_buy, "resolved_plan_status": "INVALIDATED"}
    scoped = index_intents_by_order_id([confirmed, kraken_buy], venue="binance", symbol="BTCUSDC")
    assert evaluate_ai_stop_loss_scope(intents_by_order_id=scoped, **base)[0] == 0.01


def test_gateway_stop_loss_plan_is_the_lots_own_venue_plan(temp_workspace):
    """The gateway builds the plan index scoped to the lot's venue and symbol, not over the whole file."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    inst = _make_mock_inst(price=47500.0, free_balance=0.5, place_return={"orderId": "sl_ord", "status": "NEW"})
    inst.probe_entry_gates.return_value = "profit_guard"
    inst.entry_gate_pass_price.return_value = 50575.0
    binance_buy = {"intent_id": "ai_buy_bin", "decision": "BUY", "symbol": "BTCUSDC", "venue": "binance",
                   "status": "EXECUTED", "invalidation_px": 46000.0, "target_px": 54000.0,
                   "execution_payload": {"orderId": "731"}}
    kraken_buy = {"intent_id": "ai_buy_krk", "decision": "BUY", "symbol": "BTCUSD", "venue": "kraken",
                  "status": "EXECUTED", "invalidation_px": 48000.0, "target_px": 54000.0,
                  "execution_payload": {"orderId": "731"}}
    inst.open_lots.return_value = [[0.01, 50000.0, "ai_executor", _lot_fill("731", "", time.time() - 3600.0)]]
    for queue in ([binance_buy, kraken_buy], [kraken_buy, binance_buy]):
        gw.save_all_intents(queue)
        inst.place.reset_mock()
        with patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(gw, "_resolve_live_kinematics_5m", return_value=(None, None)):
            rec = gw.process_intent(_lane_intent("SELL", conf=0.93, px=47570.0), instruments_map={"BTC": inst})
        # The lot's own stop (46,000) is not confirmed at 47,500; the Kraken namesake's 48,000 stop is not its own.
        assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
        assert "ai_sell_lot_scope(" in rec["circuit_breaker_reason"]
        inst.place.assert_not_called()


def test_resumed_intent_adopts_venue_order_while_price_feed_is_down(temp_workspace):
    """Recovery must not depend on the live price (22 Dec 2026 audit, P1): a PENDING_EXECUTION intent whose
    order the venue confirms by client_order_id is adopted even when no price can be read. Before the fix the
    price preflight rejected it terminally (REJECTED_PRICE_UNAVAILABLE) and the filled venue order stayed
    unadopted, with zero client-id lookups."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    inst = _make_mock_inst(price=80000.0, free_balance=0.5, place_return={"orderId": "x", "status": "NEW"})
    inst.open_orders.return_value = []
    filled = {"orderId": "731", "clientOrderId": "AI_intent_1795400001_buy_btcusdc", "status": "FILLED",
              "executedQty": 0.01, "price": 80000.0}
    inst.order_by_client_id = MagicMock(return_value=filled)
    intent = {
        "intent_id": "intent_1795400001_buy_btcusdc", "decision": "BUY", "symbol": "BTCUSDC", "venue": "binance",
        "confidence": 0.93, "suggested_notional_usd": 800.0, "status": "PENDING_EXECUTION",
        "order_type": "LIMIT", "limit_price": 80000.0, "_resume_reconcile_cid": True,
    }
    with patch.object(gw, "_get_live_price", return_value=None), \
         patch.object(gw, "_dispatch_notify", return_value=True):
        rec = gw.process_intent(intent, instruments_map={"BTC": inst})
    assert rec["status"] == "EXECUTED"
    assert rec["history"][-1]["action"] == "RECONCILED_CLIENT_ORDER_ID"
    inst.order_by_client_id.assert_called_once()
    inst.place.assert_not_called()


def test_ai_sellable_lots_reads_the_long_horizon_record_once(temp_workspace):
    """12 lots of one hold-bias symbol are judged from one ADR/high snapshot, not one disk read per lot
    (22 Dec 2026 audit, P2: 13 reads of the same cache measured for a single evaluation)."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    inst = _make_mock_inst(symbol="HYPEUSDC", base="HYPE", quote="USDC", venue="hyperliquid", price=61.0)
    lots = [[1.0, 55.0 + i, "tradeall", {}] for i in range(12)]
    rec = {"adr_7d_pct": 6.2, "high_2d": 63.4}
    with patch.object(gw, "_is_guard_lane_scope", return_value=True), \
         patch("orchestratorTrade.autonomous_intent_gateway.load_long_horizon_record", return_value=rec) as gw_load, \
         patch("order_guard.load_long_horizon_record", return_value=rec) as og_load:
        gw._ai_sellable_lots(inst, "HYPEUSDC", "hyperliquid", lots, 61.0)
    assert gw_load.call_count == 1
    assert og_load.call_count == 0


def test_gateway_ai_sell_closes_lots_in_profit_and_its_own_stopped_lots_only(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    inst = _make_mock_inst(price=47500.0, free_balance=0.5, place_return={"orderId": "sl_ord", "status": "NEW"})
    inst.probe_entry_gates.return_value = "profit_guard"  # nothing is in profit at the SELL price
    inst.entry_gate_pass_price.return_value = 50575.0
    ai_buy = {"intent_id": "ai_buy_1", "decision": "BUY", "symbol": "BTCUSDC", "venue": "binance",
              "invalidation_px": 48000.0, "target_px": 54000.0, "execution_payload": {"orderId": "buy_ord"}}
    bot_lot = [0.02, 50000.0, "tradeall", _lot_fill("b1", "TA_OR_abfb8031ae8c436d9259", time.time() - 4000.0)]
    ai_lot = [0.01, 50000.0, "ai_executor", _lot_fill("buy_ord", "AI_ai_buy_1", time.time() - 3600.0)]

    def _run(intent, *, kin=(None, None)):
        inst.place.reset_mock()
        with patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(gw, "_resolve_live_kinematics_5m", return_value=kin), \
             patch("orchestratorTrade.autonomous_intent_gateway.index_intents_by_order_id",
                   return_value={"buy_ord": ai_buy}):
            return gw.process_intent(intent, instruments_map={"BTC": inst})

    # Only a bot's lot is open: the AI may not sell it under its cost, at any confidence or urgency
    inst.open_lots.return_value = [bot_lot]
    rec = _run(_lane_intent("SELL", conf=0.95, px=47600.0, urgency="HIGH"))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_sell_lot_scope(BTCUSDC@binance: $0 sellable")
    assert rec["circuit_breaker_reason"].endswith("a profit sale passes at >=50575)")
    inst.place.assert_not_called()

    # Its own lot, the stop of its plan confirmed (spot 47,500 under 48,000): the stop-loss goes out for that lot only
    inst.open_lots.return_value = [bot_lot, ai_lot]
    rec = _run(_lane_intent("SELL", conf=0.86, px=47590.0))
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "override"
    assert rec["lot_scope_clamped"] == "ai_sell_lot_scope_clamped(BTCUSDC@binance: $1000 -> $476)"
    assert inst.place.call_args.kwargs["qty"] == pytest.approx(0.01)
    assert inst.open_lots.call_args.args[0] == "SELL"

    # The same lot while its stop is not confirmed (spot back over 48,000): held
    inst._provider.get_current_price.return_value = 48600.0
    rec = _run(_lane_intent("SELL", conf=0.93, px=48580.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and "ai_sell_lot_scope(" in rec["circuit_breaker_reason"]
    inst.place.assert_not_called()
    inst._provider.get_current_price.return_value = 47500.0

    # A confirmed stop still waits out a sharp five-minute fall
    rec = _run(_lane_intent("SELL", conf=0.93, px=47580.0), kin=(-0.60, 0.20))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and "ai_stop_loss_sharp_fall(BTCUSDC@binance" in rec["circuit_breaker_reason"]
    inst.place.assert_not_called()

    # A take-profit: the gate passes it, but only against the lots in profit, and the order is cut to them
    inst.probe_entry_gates.return_value = None
    inst.profit_qty_cap.return_value = 0.004
    inst.open_lots.return_value = [bot_lot]
    rec = _run(_lane_intent("SELL", conf=0.88, px=50600.0), kin=(-0.60, 0.20))
    assert rec["status"] == "EXECUTED" and rec["guard_lane"] == "guarded"
    assert inst.place.call_args.kwargs["qty"] == pytest.approx(0.004)
    inst.profit_qty_cap.return_value = None
    rec = _run(_lane_intent("SELL", conf=0.88, px=50610.0))
    assert rec["status"] == "EXECUTED" and "lot_scope_clamped" not in rec
    # Lots that cannot be read are no lots: nobody sells at a loss on a failed read
    inst.probe_entry_gates.return_value = "profit_guard"
    inst.open_lots.side_effect = RuntimeError("history down")
    rec = _run(_lane_intent("SELL", conf=0.93, px=47570.0))
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and "ai_sell_lot_scope(" in rec["circuit_breaker_reason"]
    inst.open_lots.side_effect = None

    # The flip cooldown still reads the latest bot fill from the trade rows, which carry the ids the compact rows lack
    buy_ms = (time.time() - 780.0) * 1000.0
    inst._provider.get_trade_orders.return_value = [
        {"orderId": "m1", "clientOrderId": "and_00c3114d84d3", "price": "50400", "qty": "0.01", "side": "BUY", "time": buy_ms - 60000.0},
        {"orderId": "b1", "clientOrderId": "AGB879913a9a87e7", "price": "50500", "qty": "0.01", "side": "BUY", "time": buy_ms},
    ]
    found = gw._resolve_recent_bot_opposite_fill(inst, "SELL", time.time(), [], 3600.0)
    assert found["actor"] == "BOT" and found["price"] == pytest.approx(50500.0)
    assert inst._provider.get_trade_orders.call_args.args == ("BUY", "BTCUSDC", 3600.0)
    # The operator's fill, an isolated owner's (rtrade) and no rows at all are no bot fill
    inst._provider.get_trade_orders.return_value = inst._provider.get_trade_orders.return_value[:1]
    assert gw._resolve_recent_bot_opposite_fill(inst, "SELL", time.time(), [], 3600.0) is None
    inst._provider.get_trade_orders.return_value = [
        {"orderId": "r1", "clientOrderId": "RT_rtrade-BTCUSDC_0_MXGJQ22M0V", "price": "50500", "qty": "0.01", "side": "BUY", "time": buy_ms},
    ]
    assert gw._resolve_recent_bot_opposite_fill(inst, "SELL", time.time(), [], 3600.0) is None
    inst._provider.get_trade_orders.return_value = []
    assert gw._resolve_recent_bot_opposite_fill(inst, "SELL", time.time(), [], 3600.0) is None

    # The kinematics reader returns the producer's fresh 5m velocity and acceleration, and nothing when stale
    from cachetrend import CacheShortTrendManager
    from cachepaths import resolve_cachedb_filepath

    now_s = time.time()
    live_path = str(resolve_cachedb_filepath(os.path.join(gw.cache_dir, CacheShortTrendManager.live_window_relpath_for_symbol("BTCUSDC"))))
    os.makedirs(os.path.dirname(live_path), exist_ok=True)
    with open(live_path, "w", encoding="utf-8") as fh:
        json.dump({"222": {"vel_5m_pct_min": -0.61, "accel_5m_pct_min2": 0.21, "ts": now_s}}, fh)
    assert gw._resolve_live_kinematics_5m("BTCUSDC", now_s) == (pytest.approx(-0.61), pytest.approx(0.21))
    assert gw._resolve_live_kinematics_5m("BTCUSDC", now_s + CacheShortTrendManager.TREND_STALE_SEC + 5.0) == (None, None)
    # Missing accel_5m_pct_min2 must not discard a valid fresh vel_5m_pct_min
    with open(live_path, "w", encoding="utf-8") as fh:
        json.dump({"222": {"vel_5m_pct_min": -0.48, "ts": now_s}}, fh)
    assert gw._resolve_live_kinematics_5m("BTCUSDC", now_s) == (pytest.approx(-0.48), None)


def test_gateway_guard_lanes_skip_equities_and_legacy_default(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    assert gw.guard_override_min_confidence == 0.0 and gw.risk_budget_nav_pct == 0.0
    inst = _make_mock_inst(price=50000.0, free_balance=5000.0, place_return={"orderId": "legacy_ord", "status": "NEW"})
    inst.probe_entry_gates.return_value = "profit_guard"
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec = gw.process_intent(_lane_intent("BUY", conf=0.86, px=49900.0), instruments_map={"BTC": inst})
    assert rec["status"] == "EXECUTED" and "guard_lane" not in rec
    inst.probe_entry_gates.assert_not_called()

    gw.guard_override_min_confidence = 0.92
    gw.risk_budget_nav_pct = 30.0
    assert gw._is_guard_lane_scope("BTCUSDC", "binance") is True
    assert gw._is_guard_lane_scope("HYPEUSDC", "hyperliquid") is True
    assert gw._is_guard_lane_scope("NVDA_US_EQ", "t212") is False
    assert gw._is_guard_lane_scope("SPCXxUSD", "kraken") is False


def test_gateway_risk_budget_clamps_blocks_and_fails_closed(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.risk_budget_nav_pct = 30.0
    inst = _make_mock_inst(price=50000.0, free_balance=9000.0, place_return={"orderId": "bud_ord", "status": "NEW"})
    budget = {"budget_usd": 5171.7, "used_usd": 4671.7, "left_usd": 500.0, "avg_cost": 52000.0, "underwater": True}

    def _run(intent, bud):
        with patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(gw, "_resolve_symbol_risk_budget", return_value=bud):
            return gw.process_intent(intent, instruments_map={"BTC": inst})

    # Underwater add is clamped to what is left of the per-symbol budget
    rec = _run(_lane_intent("BUY", conf=0.88, px=49900.0, usd=1500.0), budget)
    assert rec["status"] == "EXECUTED"
    assert rec["risk_budget_clamped"].startswith("ai_risk_budget_clamped(BTCUSDC@binance:underwater")
    assert rec["clamped_notional_usd"] == pytest.approx(500.0)
    assert inst.place.call_args.kwargs["qty"] == pytest.approx(500.0 / 49900.0)

    # Above cost the budget does not bind
    inst.place.reset_mock()
    rec = _run(_lane_intent("BUY", conf=0.88, px=49800.0, usd=1500.0), {**budget, "underwater": False})
    assert rec["status"] == "EXECUTED" and "risk_budget_clamped" not in rec
    assert inst.place.call_args.kwargs["qty"] == pytest.approx(1500.0 / 49800.0)

    # Exhausted or unreadable budget blocks the BUY; a SELL is never budget-gated
    inst.place.reset_mock()
    rec = _run(_lane_intent("BUY", conf=0.88, px=49700.0), {**budget, "left_usd": 0.0})
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and rec["circuit_breaker_reason"].startswith("ai_risk_budget_exhausted(")
    rec = _run(_lane_intent("BUY", conf=0.88, px=49600.0), None)
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER" and rec["circuit_breaker_reason"] == "ai_risk_budget_unavailable(BTCUSDC@binance)"
    inst.place.assert_not_called()
    inst._provider.free_balance.return_value = 0.5
    rec = _run(_lane_intent("SELL", conf=0.88, px=50100.0), None)
    assert rec["status"] == "EXECUTED"


def test_gateway_resolves_risk_budget_from_all_buyers_fills_and_nav(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.risk_budget_nav_pct = 30.0
    inst = _make_mock_inst(price=50000.0)
    inst.orders.return_value = [
        {"orderId": "bot_fill", "clientOrderId": "TO_9", "side": "BUY", "price": "53000", "executedQty": "0.05", "time": 1},
        {"orderId": "ai_fill", "clientOrderId": "AI_x", "side": "BUY", "price": "52000", "executedQty": "0.02", "time": 2},
    ]
    inst.open_orders.return_value = [
        {"orderId": "rest_buy", "side": "BUY", "price": "51000", "origQty": "0.01"},
        {"orderId": "rest_sell", "side": "SELL", "price": "58000", "origQty": "0.5"},
    ]
    with patch(
        "orchestratorTrade.autonomous_intent_gateway.load_and_evaluate_nav_drawdown",
        return_value={"current_nav_usd": 17239.0},
    ):
        budget = gw._resolve_symbol_risk_budget(inst, 52500.0, time.time())
    inst.orders.assert_called_once_with("BUY", 86400.0)
    assert budget["used_usd"] == pytest.approx(4200.0) and budget["left_usd"] == pytest.approx(971.7)
    assert budget["underwater"] is True
    # A failed venue open-order scan hides resting bids, so the budget is unavailable (the lane fails closed on BUY)
    inst.open_orders.side_effect = RuntimeError("venue scan failed")
    assert gw._resolve_symbol_risk_budget(inst, 52500.0, time.time()) is None
    inst.open_orders.side_effect = None
    # Unreadable fills or NAV make the budget unavailable as well
    inst.orders.side_effect = RuntimeError("order cache not ready")
    assert gw._resolve_symbol_risk_budget(inst, 52500.0, time.time()) is None


def test_risk_budget_does_not_count_the_resting_bids_an_ai_buy_replaces(temp_workspace):
    """A by=AI BUY that swaps a bot's near-spot bid for a smaller, lower one must not be blocked by the very bid it removes."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    gw.risk_budget_nav_pct = 30.0
    inst = MagicMock(symbol="TAOUSDC", base="TAO", quote="USDC", provider_name="binance")
    inst._provider.name = "binance"
    inst._provider.get_current_price.return_value = 145.9
    inst._provider.free_balance.return_value = 5000.0
    inst.probe_entry_gates.return_value = None
    inst.place.return_value = {"orderId": "ai_deep_bid", "status": "NEW"}
    inst.orders.return_value = [{"orderId": "f1", "side": "BUY", "price": "168", "executedQty": "25.0", "time": 1}]
    bot_bid = {"orderId": "733775933", "clientOrderId": "AGBa5a9b6ace16d5e", "side": "BUY", "price": "144.3", "origQty": "18.5"}
    ai_bid = {"orderId": "ai_old", "clientOrderId": "AI_intent_9_buy_taousdc", "side": "BUY", "price": "150.0", "origQty": "2.0"}
    nav = patch(
        "orchestratorTrade.autonomous_intent_gateway.load_and_evaluate_nav_drawdown",
        return_value={"current_nav_usd": 17000.0},
    )

    def _budget(intent, conf, px=140.1):
        inst.open_orders.return_value = [dict(bot_bid), dict(ai_bid)]
        with nav:
            return gw._resolve_symbol_risk_budget(
                inst, px, time.time(), intent=intent, symbol="TAOUSDC", venue="binance", confidence=conf
            )

    # No replacement: fills (4200) plus both resting bids (2669.55 + 300) exhaust the 5100 budget
    plain = _budget({"decision": "BUY"}, 0.92)
    assert plain["used_usd"] == pytest.approx(7169.55) and plain["left_usd"] == 0.0
    # The AI's own bid is credited when the intent replaces its open orders or names it
    own = _budget({"decision": "BUY", "replace_open_orders": True}, 0.86)
    assert own["replaced_usd"] == pytest.approx(300.0) and own["used_usd"] == pytest.approx(6869.55)
    assert _budget({"decision": "BUY", "cancel_order_ids": ["ai_old"]}, 0.86)["replaced_usd"] == pytest.approx(300.0)
    # A venue that rewrites the client order ID (Hyperliquid, Kraken): the AI's own bid is known by its order ID
    venue_bid = {"orderId": "9001", "cloid": "0xa7d198fd0b704ae4af78c2a1b6e5d4f3", "side": "BUY", "price": "150.0", "origQty": "2.0"}
    swap_intent = {"decision": "BUY", "replace_open_orders": True}
    ai_history = [{"symbol": "TAOUSDC", "venue": "binance", "execution_payload": {"orderId": "9001"}}]
    for known_intents, credited in ((None, 0.0), (ai_history, 300.0)):
        inst.open_orders.return_value = [dict(venue_bid)]
        with nav:
            venue_budget = gw._resolve_symbol_risk_budget(
                inst, 140.1, time.time(), intent=swap_intent, symbol="TAOUSDC", venue="binance", confidence=0.86,
                all_intents=known_intents,
            )
        assert venue_budget["replaced_usd"] == pytest.approx(credited)
    # A bot bid is never the AI's to replace, at any confidence or price, so it always counts as used
    for intent, conf, px in (
        ({"decision": "BUY", "cancel_order_ids": ["733775933"]}, 0.95, 140.1),
        ({"decision": "BUY", "cancel_bot_open_orders": True}, 0.95, 140.1),
    ):
        assert _budget(intent, conf, px)["replaced_usd"] == 0.0
    # Outside the two-lane scope (legacy) the AI may still preempt bot orders, and the budget follows
    gw.guard_override_min_confidence = 0.0
    assert _budget({"decision": "BUY", "cancel_order_ids": ["733775933"]}, 0.86)["replaced_usd"] == pytest.approx(2669.55)
    gw.guard_override_min_confidence = 0.92

    # End to end: naming a bot bid does not remove it, and the exhausted budget stops the AI's own bid
    inst.open_orders.return_value = [dict(bot_bid)]
    with nav, patch.object(gw, "_dispatch_notify", return_value=True):
        rec = gw.submit(
            {"decision": "BUY", "symbol": "TAOUSDC", "venue": "binance", "order_type": "LIMIT", "limit_price": 140.1,
             "invalidation_px": 134.0, "target_px": 152.0,
             "suggested_notional_usd": 400.0, "confidence": 0.95, "cancel_order_ids": ["733775933"]},
            source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"TAOUSDC": inst},
        )
    assert rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].startswith("ai_risk_budget_exhausted(TAOUSDC@binance:underwater")
    inst.cancel_order.assert_not_called()


def test_bot_orders_are_cancelled_only_by_an_urgent_ai_stop_loss(temp_workspace):
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    inst = MagicMock(symbol="BTCUSDC", base="BTC", quote="USDC", provider_name="binance")
    inst._provider.name = "binance"
    inst._provider.get_current_price.return_value = 80000.0
    inst._provider.free_balance.return_value = 5000.0
    inst.probe_entry_gates.return_value = None
    inst.place.return_value = {"orderId": "ai_new", "status": "NEW"}
    bot_orders = [
        {"orderId": "bot_sell_lo", "clientOrderId": "TO_1", "side": "SELL", "price": "79000.0", "origQty": "0.01"},
        {"orderId": "bot_sell_hi", "clientOrderId": "TO_2", "side": "SELL", "price": "81000.0", "origQty": "0.01"},
        {"orderId": "bot_buy_hi", "clientOrderId": "TO_3", "side": "BUY", "price": "79500.0", "origQty": "0.01"},
        {"orderId": "bot_buy_lo", "clientOrderId": "TO_4", "side": "BUY", "price": "77000.0", "origQty": "0.01"},
    ]

    def _submit(decision):
        inst.cancel_order.reset_mock()
        inst.open_orders.return_value = [dict(o) for o in bot_orders]
        with patch.object(gw, "_dispatch_notify", return_value=True):
            return gw.submit(
                {"symbol": "BTCUSDC", "venue": "binance", **decision},
                source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": inst},
            )

    sell = {"decision": "SELL", "order_type": "LIMIT", "suggested_notional_usd": 300.0, "cancel_bot_open_orders": True}
    # A better take-profit does not replace a bot SELL, however sure the AI is; its own order still goes out
    rec = _submit({**sell, "limit_price": 80000.0, "confidence": 0.95})
    assert rec["status"] == "EXECUTED" and "canceled_prior_open_orders" not in rec
    assert rec["bot_cancel_denied"] == ["bot_sell_hi", "bot_sell_lo"]
    inst.cancel_order.assert_not_called()

    # A HIGH-urgency stop-loss frees the inventory locked in bot take-profits; below the override confidence it does not
    rec = _submit({**sell, "limit_price": 78000.0, "confidence": 0.93, "urgency": "HIGH"})
    assert rec["status"] == "EXECUTED" and sorted(rec["canceled_prior_open_orders"]) == ["bot_sell_hi", "bot_sell_lo"]
    assert [o["order_id"] for o in rec["replaced_orders"]] == ["bot_sell_hi", "bot_sell_lo"] or sorted(
        o["order_id"] for o in rec["replaced_orders"]
    ) == ["bot_sell_hi", "bot_sell_lo"]
    rec = _submit({**sell, "limit_price": 78000.0, "confidence": 0.90, "urgency": "HIGH"})
    assert "canceled_prior_open_orders" not in rec and rec["bot_cancel_denied"] == ["bot_sell_hi", "bot_sell_lo"]

    # A BUY never touches a bot bid, even a lower and very sure one
    buy = {
        "decision": "BUY",
        "order_type": "LIMIT",
        "invalidation_px": 75000.0,
        "target_px": 84000.0,
        "suggested_notional_usd": 300.0,
        "cancel_bot_open_orders": True,
    }
    rec = _submit({**buy, "limit_price": 78000.0, "confidence": 0.95})
    assert rec["status"] == "EXECUTED" and "canceled_prior_open_orders" not in rec
    assert rec["bot_cancel_denied"] == ["bot_buy_hi", "bot_buy_lo"]
    inst.cancel_order.assert_not_called()

    # A standalone CANCEL never removes a bot/operator order, but still cancels the AI's own
    rec = _submit({"decision": "CANCEL", "confidence": 0.95, "cancel_order_ids": ["bot_sell_lo", "bot_buy_lo"]})
    assert rec["status"] == "CANCEL_NOOP" and rec["canceled_order_ids"] == []
    assert sorted(rec["denied_order_ids"]) == ["bot_buy_lo", "bot_sell_lo"]
    assert rec["reason"] == "bot_order_cancel_requires_replacement"
    inst.cancel_order.assert_not_called()
    inst.cancel_order.reset_mock()
    inst.open_orders.return_value = [
        {"orderId": "ai_own", "clientOrderId": "AI_intent_1_buy_btcusdc", "side": "BUY", "price": "78000.0", "origQty": "0.01"}
    ]
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec = gw.submit(
            {"decision": "CANCEL", "symbol": "BTCUSDC", "venue": "binance", "confidence": 0.95, "cancel_order_ids": ["ai_own"]},
            source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"BTCUSDC": inst},
        )
    assert rec["status"] == "CANCELED" and rec["canceled_order_ids"] == ["ai_own"]

    # Outside the lane scope (legacy default) the old behavior is untouched
    gw.guard_override_min_confidence = 0.0
    rec = _submit({"decision": "CANCEL", "confidence": 0.95, "cancel_order_ids": ["bot_sell_lo"]})
    assert rec["status"] == "CANCELED" and rec["canceled_order_ids"] == ["bot_sell_lo"]


def test_wave_c_reconcile_overlays_authoritative_status_and_correlates_synthetic_iid(tmp_path):
    """Wave C: reconcile_open_intent_by_client_id overlays st_check fill/status, and audit reconciliation matches synthetic iids via cid/oid."""
    from providers.intent_execution import reconcile_open_intent_by_client_id
    from providers.intent_reconciliation import reconcile_intents_from_execution_audit
    from providers.order_ledger import OrderEventType, OrderLedgerWriter
    from providers.strategy_executor import OrderStatus

    # 1. Stale canceled `found` overridden by authoritative `order_status()` proving FILLED
    intent = {
        "intent_id": "intent_overlay_1",
        "symbol": "BTCUSDC",
        "venue": "binance",
        "decision": "BUY",
        "status": "PENDING_EXECUTION",
        "history": [],
    }
    inst = SimpleNamespace(
        symbol="BTCUSDC",
        provider_name="binance",
        _provider=SimpleNamespace(
            reconciliation_capabilities=lambda: SimpleNamespace(lookup_by_client_order_id=True),
        ),
        open_orders=lambda: [],
        order_by_client_id=lambda _cid: {"orderId": "bn-777", "clientOrderId": "AI_intent_overlay_1", "status": "CANCELED", "executedQty": "0"},
        order_status=lambda _oid: OrderStatus("closed", 0.25, 15000.0, 1.5, "FILLED", orig_qty=0.25),
    )
    adopted = reconcile_open_intent_by_client_id(inst, intent, 1_796_000_000.0)
    assert adopted is True
    assert intent["status"] == "EXECUTED"
    assert intent["execution_payload"]["status"] == "FILLED"
    assert intent["execution_payload"]["executedQty"] == pytest.approx(0.25)
    assert intent["execution_payload"]["cost"] == pytest.approx(15000.0)

    # 2. Audit reconciliation correlates synthetic ledger intent_id ('recovered-...') via order_id/client_order_id
    cdb = tmp_path / "cachedb"
    writer = OrderLedgerWriter(cachedb_dir=str(cdb))
    t0 = 1_796_000_000.0
    writer.record_event(
        OrderEventType.STATUS,
        venue="binance",
        symbol="ETHUSDC",
        ts=t0 + 5.0,
        owner="ai_executor",
        side="BUY",
        qty=1.0,
        fq=1.0,
        avg_px=3000.0,
        iid="recovered-synthetic-99",
        cid="AI_intent_synth_1",
        vid="bn-synth-99",
        vst="FILLED",
    )
    intents = [{
        "intent_id": "intent_synth_1",
        "timestamp": t0,
        "venue": "binance",
        "symbol": "ETHUSDC",
        "decision": "BUY",
        "order_type": "LIMIT",
        "status": "EXECUTED",
        "execution_payload": {"orderId": "bn-synth-99", "clientOrderId": "AI_intent_synth_1", "status": "NEW"},
    }]
    changed = reconcile_intents_from_execution_audit(intents, str(tmp_path / "audit"), cachedb_dir=str(cdb))
    assert changed is True
    assert intents[0]["execution_payload"]["status"] == "FILLED"
    assert float(intents[0]["execution_payload"]["executedQty"]) == pytest.approx(1.0)


def test_audit_submit_unknown_reason_placeholder_falls_back_to_failure_reason():
    """L2: submit_unknown audit record with placeholder reason ('null'/'   '/True) preserves failure_reason fallback."""
    from providers.intent_reconciliation import _apply_failed_intent_audit_record

    for bad_reason in ("null", "   ", "None", True):
        intent = {"intent_id": "i-unk-1", "symbol": "BTCUSDC", "decision": "BUY", "status": "FAILED", "history": []}
        rec = {
            "event": "submit_unknown",
            "symbol": "BTCUSDC",
            "side": "BUY",
            "qty": 0.01,
            "client_order_id": "AI_unk_1",
            "reason": bad_reason,
            "failure_reason": "http_timeout",
            "ts": 1_797_000_010.0,
        }
        assert _apply_failed_intent_audit_record(intent, rec) is True
        assert intent["status"] == "SUBMIT_UNKNOWN"
        assert intent["execution_payload"]["reason"] == "http_timeout"


def test_p1_audit_regressions_budget_partial_fill_invalid_plan_gate_read_and_retry_filter(
    temp_workspace, tmp_path, monkeypatch
):
    """End-to-end regressions for all 5 P1 execution & risk audit findings:
    1. replace_open_orders=True + cancel_order_ids credits only the explicitly targeted orders that get canceled.
    2. Risk budget uses remaining qty for partially filled resting/replaced BUY orders and fails closed on open_orders() errors.
    3. BUY intents with geometrically invalid target_px or invalidation_px are rejected (incl. override lane), not stripped.
    4. G_PROF history read failures propagate as gate_unavailable through real Instrument.probe_entry_gates (fail-closed BUY at conf=0.93; SELL is lot-scoped fail-closed too - a broken read never sells a loss lot unjudged).
    5. Targeted cancel with a missing ID keeps unrelated retry records and enforces target ID + actor + side per record.
    """
    import order_guard
    import order_retry
    from instrument import Instrument
    from providers.ohlc_utils import ProviderError

    ws, _ = temp_workspace

    # --- 1. Budget credit aligns with cancel_order_ids when replace_open_orders=True ---
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    gw.risk_budget_nav_pct = 45.0
    inst = _make_mock_inst(symbol="BTCUSDC", price=50000.0, free_balance=5000.0, place_return={"orderId": "new_1", "status": "NEW"})
    inst.probe_entry_gates.return_value = None
    inst.orders.return_value = [{"orderId": "f_high", "side": "BUY", "price": "52000", "executedQty": "0.001", "time": 1}]
    inst.open_orders.return_value = [
        {"orderId": "ai_300", "clientOrderId": "AI_ord_300", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"},
        {"orderId": "ai_700", "clientOrderId": "AI_ord_700", "side": "BUY", "price": "50000", "origQty": "0.014", "executedQty": "0"},
    ]
    nav_1000 = patch(
        "orchestratorTrade.autonomous_intent_gateway.load_and_evaluate_nav_drawdown",
        return_value={"current_nav_usd": 1000.0},
    )
    with nav_1000, patch.object(gw, "_dispatch_notify", return_value=True):
        rec1 = gw.submit(
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 49900.0,
                "invalidation_px": 48000.0,
                "target_px": 53000.0,
                "suggested_notional_usd": 800.0,
                "confidence": 0.88,
                "replace_open_orders": True,
                "cancel_order_ids": ["ai_300"],
                "thesis": "swap only ai_300",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": inst},
        )
    assert rec1["status"] == "EXECUTED"
    assert rec1["clamped_notional_usd"] == pytest.approx(300.0)
    assert rec1["canceled_prior_open_orders"] == ["ai_300"]
    inst.cancel_order.assert_called_once_with("ai_300")

    # --- 2. Partial fill remaining qty & fail-closed open_orders() read ---
    partial_fill = [{"orderId": "pf_1", "side": "BUY", "price": "50000", "executedQty": "0.002", "time": 1}]
    partial_open = [
        {"orderId": "pf_1", "clientOrderId": "AI_pf_1", "side": "BUY", "price": "50000", "origQty": "0.02", "executedQty": "0.002"}
    ]
    b_partial = order_guard.compute_symbol_risk_budget(partial_fill, partial_open, 49500.0, 1000.0, 45.0)
    assert b_partial["used_usd"] == pytest.approx(1000.0)  # $100 filled + $900 remaining, not $100 + $100
    assert b_partial["left_usd"] == 0.0
    mostly_filled = [{"orderId": "pf_2", "side": "BUY", "price": "50000", "origQty": "0.02", "executedQty": "0.018"}]
    b_rep = order_guard.compute_symbol_risk_budget(
        [{"orderId": "pf_2", "side": "BUY", "price": "50000", "executedQty": "0.018", "time": 1}],
        [],
        49500.0,
        1000.0,
        45.0,
        replaced_buys=mostly_filled,
    )
    assert b_rep["replaced_usd"] == pytest.approx(100.0) and b_rep["left_usd"] == pytest.approx(100.0)

    inst2 = _make_mock_inst(symbol="BTCUSDC", price=49500.0, free_balance=5000.0, place_return={"orderId": "bad", "status": "NEW"})
    inst2.probe_entry_gates.return_value = None
    inst2.orders.return_value = partial_fill
    inst2.open_orders.return_value = partial_open
    with nav_1000, patch.object(gw, "_dispatch_notify", return_value=True):
        rec2a = gw.submit(
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 49500.0,
                "invalidation_px": 47500.0,
                "target_px": 53000.0,
                "suggested_notional_usd": 250.0,
                "confidence": 0.88,
                "thesis": "partial fill exposure test",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": inst2},
        )
    assert rec2a["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec2a["circuit_breaker_reason"].startswith("ai_risk_budget_exhausted(")
    inst2.place.assert_not_called()

    inst2.open_orders.side_effect = RuntimeError("venue timeout")
    with nav_1000, patch.object(gw, "_dispatch_notify", return_value=True):
        rec2b = gw.submit(
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 49500.0,
                "invalidation_px": 47500.0,
                "target_px": 53000.0,
                "suggested_notional_usd": 250.0,
                "confidence": 0.88,
                "thesis": "failed open_orders scan test",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": inst2},
        )
    assert rec2b["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec2b["circuit_breaker_reason"] == "ai_risk_budget_unavailable(BTCUSDC@binance)"
    inst2.place.assert_not_called()

    # --- 3. BUY with invalid target_px or invalidation_px is rejected (incl. override lane) ---
    inst3 = _make_mock_inst(symbol="BTCUSDC", price=49900.0, free_balance=5000.0, place_return={"orderId": "o3", "status": "NEW"})
    inst3.probe_entry_gates.return_value = "profit_guard"
    inst3.orders.return_value = []
    inst3.open_orders.return_value = []
    nav_100k = patch(
        "orchestratorTrade.autonomous_intent_gateway.load_and_evaluate_nav_drawdown",
        return_value={"current_nav_usd": 100000.0},
    )
    for bad_plan in (
        {"limit_price": 49900.0, "target_px": 49800.0, "confidence": 0.95},
        {"limit_price": 49900.0, "invalidation_px": 49950.0, "target_px": 52000.0, "confidence": 0.88},
        {"order_type": "MARKET", "invalidation_px": 49950.0, "target_px": 52000.0, "confidence": 0.95},
    ):
        with nav_100k, patch.object(gw, "_dispatch_notify", return_value=True):
            rec3 = gw.submit(
                {
                    "decision": "BUY",
                    "symbol": "BTCUSDC",
                    "venue": "binance",
                    "order_type": bad_plan.get("order_type", "LIMIT"),
                    "suggested_notional_usd": 300.0,
                    "thesis": "invalid plan test",
                    **bad_plan,
                },
                source="auto_cryptotrade_executor",
                max_mode="enforce",
                instruments_map={"BTCUSDC": inst3},
            )
        assert rec3["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
        assert "ai_invalid_trade_plan" in rec3["circuit_breaker_reason"]
    inst3.place.assert_not_called()

    # --- 4. Real Instrument.probe_entry_gates preserves history failure as gate_unavailable ---
    class _BrokenHistoryProvider:
        name = "binance"

        def validate_symbol(self, symbol):
            return None

        def get_orders(self, symbol, side, since_s):
            raise ProviderError("history backend down")

        def get_current_price(self, symbol):
            return 50000.0

        def free_balance(self, asset):
            return 5000.0 if asset == "USDC" else 1.0

        def open_orders(self, symbol):
            return []

    broken_prov = _BrokenHistoryProvider()
    real_inst = Instrument(
        name="BINANCE_BTC",
        symbol="BTCUSDC",
        provider="binance",
        base="BTC",
        quote="USDC",
        api=SimpleNamespace(provider_by_name=lambda _name=None: broken_prov),
    )
    with patch.object(real_inst, "_short_trend_defers", return_value=False), \
         patch.object(order_guard, "get_profit_guard_mode_cfg", return_value="dynamic"):
        assert real_inst.probe_entry_gates("BUY", 49900.0, spot_price=50000.0) == "gate_unavailable"
        assert real_inst.probe_entry_gates("SELL", 50100.0, spot_price=50000.0) == "gate_unavailable"
        with patch.object(broken_prov, "get_orders", return_value=None):
            assert real_inst.probe_entry_gates("BUY", 49900.0, spot_price=50000.0) == "gate_unavailable"
        with nav_100k, patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(real_inst, "orders", return_value=[]), \
             patch.object(real_inst, "place", return_value={"orderId": "should_not_run", "status": "NEW"}) as mock_place:
            rec4_buy = gw.process_intent(
                _lane_intent("BUY", conf=0.93, px=49900.0, usd=300.0),
                instruments_map={"BTCUSDC": real_inst},
            )
            assert rec4_buy["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
            assert "gate_unavailable" in rec4_buy["circuit_breaker_reason"]
            mock_place.assert_not_called()

            # Option A (fail-closed): gate_unavailable now enters the lot scope with in_profit_qty=0; the
            # broken history yields no readable lot and no own confirmed stop, so the SELL is refused, not
            # executed unjudged. The AI's own stopped lots still sell (covered separately).
            rec4_sell = gw.process_intent(
                _lane_intent("SELL", conf=0.93, px=50100.0, usd=300.0),
                instruments_map={"BTCUSDC": real_inst},
            )
            assert rec4_sell["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
            assert rec4_sell["circuit_breaker_reason"].startswith("ai_sell_lot_scope(BTCUSDC@binance: $0 sellable")
            mock_place.assert_not_called()

    # --- 5. Targeted cancel with missing ID preserves unrelated retry records and enforces side/actor per record ---
    q_path = str(tmp_path / "order_retry_p1.jsonl")
    monkeypatch.setattr(order_retry, "QUEUE_FILE", q_path)
    monkeypatch.setattr(order_retry, "resolve_queue_filepath", lambda p=None: q_path)
    seed_records = [
        {"id": "rec_bot_buy", "symbol": "BTCUSDC", "provider_name": "binance", "side": "BUY", "lifecycle": "submit_pending", "order_id": "o_bot_buy", "prefix": "TO", "qty": 0.01, "price": 49000.0, "created_at": 1.0, "next_retry_at": 2.0, "expires_at": 9999999999.0},
        {"id": "rec_bot_sell", "symbol": "BTCUSDC", "provider_name": "binance", "side": "SELL", "lifecycle": "submit_pending", "order_id": "o_bot_sell", "prefix": "TO", "qty": 0.01, "price": 52000.0, "created_at": 1.0, "next_retry_at": 2.0, "expires_at": 9999999999.0},
        {"id": "rec_ai_buy", "symbol": "BTCUSDC", "provider_name": "binance", "side": "BUY", "lifecycle": "submit_pending", "order_id": "o_ai_buy", "prefix": "AI", "place_kwargs": {"client_order_id": "AI_buy_1"}, "qty": 0.01, "price": 48500.0, "created_at": 1.0, "next_retry_at": 2.0, "expires_at": 9999999999.0},
        {"id": "rec_bot_buy_hit", "symbol": "BTCUSDC", "provider_name": "binance", "side": "BUY", "lifecycle": "awaiting_cancel", "replaces_order_id": "missing_999", "replaces_original_qty": 0.01, "prefix": "MO", "qty": 0.01, "price": 48000.0, "created_at": 1.0, "next_retry_at": 2.0, "expires_at": 9999999999.0},
        {"id": "rec_bot_sell_hit", "symbol": "BTCUSDC", "provider_name": "binance", "side": "SELL", "lifecycle": "awaiting_cancel", "replaces_order_id": "missing_999", "replaces_original_qty": 0.01, "prefix": "MO", "qty": 0.01, "price": 51000.0, "created_at": 1.0, "next_retry_at": 2.0, "expires_at": 9999999999.0},
    ]
    with open(q_path, "w", encoding="utf-8") as fh:
        for r in seed_records:
            fh.write(json.dumps(r) + "\n")

    inst5 = SimpleNamespace(
        symbol="BTCUSDC",
        base="BTC",
        quote="USDC",
        provider_name="binance",
        _provider=SimpleNamespace(
            name="binance",
            get_current_price=lambda _s: 50000.0,
            free_balance=lambda _a: 1.0,
        ),
        open_orders=lambda: [],
        cancel_order=lambda _oid: True,
        order_status=lambda _oid: None,
        orders=lambda _side, _win: [],
        probe_entry_gates=lambda *_a, **_kw: None,
        profit_qty_cap=lambda *_a, **_kw: None,
        place=lambda **_kw: {"orderId": "sl_5", "status": "NEW"},
    )
    with patch.object(gw, "_dispatch_notify", return_value=True):
        rec5 = gw.submit(
            {
                "decision": "SELL",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 49900.0,
                "suggested_notional_usd": 300.0,
                "confidence": 0.95,
                "urgency": "HIGH",
                "cancel_order_ids": ["missing_999"],
                "thesis": "urgent stop-loss with missing target id",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": inst5},
        )
    assert rec5["status"] == "EXECUTED"
    remaining_ids = {r["id"] for r in order_retry.load_all()}
    assert remaining_ids == {"rec_bot_buy", "rec_bot_sell", "rec_ai_buy", "rec_bot_buy_hit"}


def test_p1_followup_post_cancel_budget_credit_mandatory_crypto_buy_plan_and_venue_scoped_cancel(
    temp_workspace, tmp_path, monkeypatch
):
    """End-to-end regressions for the 3 follow-up P1 findings:
    1. Post-cancel risk budget credits ONLY the confirmed canceled remaining notional (handles partial fill before cancel,
       cancel response reporting partial fill, and order disappearing between reads without cancel).
    2. Crypto AI BUYs reject null/omitted, 0, and non-numeric ('unknown') target_px / invalidation_px on both guarded
       and override lanes, and prompt JSON schema examples show numeric levels matching limit_price.
    3. Confirmed CANCEL resolves accepted/awaiting_cancel trackers scoped by venue (no Binance->Hyperliquid cross-venue
       wipe or bogus CANCELED audit event), and a failed open_orders scan aborts without discarding targeted retry records.
    """
    from providers.execution_audit import ExecutionAudit

    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    gw.risk_budget_nav_pct = 45.0

    nav_1000 = patch(
        "orchestratorTrade.autonomous_intent_gateway.load_and_evaluate_nav_drawdown",
        return_value={"current_nav_usd": 1000.0},
    )

    # --- 1A. Partial fill between pre-cancel budget read ($300) and cancel scan ($100) clamps new BUY to $100 ---
    # open_orders() call order: (1) dup check, (2) pre-cancel risk budget, (3) cancel scan, (4) post-cancel risk budget
    open_seq_1a = [
        [{"orderId": "ai_300", "clientOrderId": "AI_ord_300", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"}],
        [{"orderId": "ai_300", "clientOrderId": "AI_ord_300", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"}],
        [{"orderId": "ai_300", "clientOrderId": "AI_ord_300", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0.004"}],
        [],
    ]
    inst_1a = _make_mock_inst(symbol="BTCUSDC", price=50000.0, free_balance=5000.0, place_return={"orderId": "new_1a", "status": "NEW"})
    inst_1a.probe_entry_gates.return_value = None
    inst_1a.orders.return_value = [{"orderId": "f_over", "side": "BUY", "price": "52000", "executedQty": "0.01", "time": 1}]
    inst_1a.open_orders.side_effect = lambda: list(open_seq_1a.pop(0)) if open_seq_1a else []
    with nav_1000, patch.object(gw, "_dispatch_notify", return_value=True):
        rec_1a = gw.submit(
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 49900.0,
                "invalidation_px": 48000.0,
                "target_px": 53000.0,
                "suggested_notional_usd": 300.0,
                "confidence": 0.88,
                "replace_open_orders": True,
                "thesis": "partial fill between reads probe",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": inst_1a},
        )
    assert rec_1a["status"] == "EXECUTED"
    assert rec_1a["clamped_notional_usd"] == pytest.approx(100.0)
    assert inst_1a.place.call_args.kwargs["qty"] == pytest.approx(100.0 / 49900.0)

    # --- 1B. Old order disappears between pre-cancel read and cancel scan -> ZERO credit, BLOCKED, no place/cancel ---
    open_seq_1b = [
        [{"orderId": "ai_gone", "clientOrderId": "AI_ord_gone", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"}],
        [{"orderId": "ai_gone", "clientOrderId": "AI_ord_gone", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"}],
        [],
        [],
    ]
    inst_1b = _make_mock_inst(symbol="BTCUSDC", price=50000.0, free_balance=5000.0, place_return={"orderId": "bad_1b", "status": "NEW"})
    inst_1b.probe_entry_gates.return_value = None
    inst_1b.orders.return_value = [{"orderId": "f_over", "side": "BUY", "price": "52000", "executedQty": "0.01", "time": 1}]
    inst_1b.open_orders.side_effect = lambda: list(open_seq_1b.pop(0)) if open_seq_1b else []
    with nav_1000, patch.object(gw, "_dispatch_notify", return_value=True):
        rec_1b = gw.submit(
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 49800.0,
                "invalidation_px": 48000.0,
                "target_px": 53000.0,
                "suggested_notional_usd": 300.0,
                "confidence": 0.88,
                "replace_open_orders": True,
                "thesis": "disappeared order probe",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": inst_1b},
        )
    assert rec_1b["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec_1b["circuit_breaker_reason"].startswith("ai_risk_budget_exhausted(")
    inst_1b.cancel_order.assert_not_called()
    inst_1b.place.assert_not_called()

    # --- 1C. Cancel response dict reporting updated executedQty also tightens confirmed credit ($300 -> $100) ---
    open_seq_1c = [
        [{"orderId": "ai_resp", "clientOrderId": "AI_ord_resp", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"}],
        [{"orderId": "ai_resp", "clientOrderId": "AI_ord_resp", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"}],
        [{"orderId": "ai_resp", "clientOrderId": "AI_ord_resp", "side": "BUY", "price": "50000", "origQty": "0.006", "executedQty": "0"}],
        [],
    ]
    inst_1c = _make_mock_inst(symbol="BTCUSDC", price=50000.0, free_balance=5000.0, place_return={"orderId": "new_1c", "status": "NEW"})
    inst_1c.probe_entry_gates.return_value = None
    inst_1c.orders.return_value = [{"orderId": "f_over", "side": "BUY", "price": "52000", "executedQty": "0.01", "time": 1}]
    inst_1c.open_orders.side_effect = lambda: list(open_seq_1c.pop(0)) if open_seq_1c else []
    inst_1c.cancel_order.return_value = {
        "orderId": "ai_resp",
        "origQty": "0.006",
        "executedQty": "0.004",
        "status": "CANCELED",
    }
    with nav_1000, patch.object(gw, "_dispatch_notify", return_value=True):
        rec_1c = gw.submit(
            {
                "decision": "BUY",
                "symbol": "BTCUSDC",
                "venue": "binance",
                "order_type": "LIMIT",
                "limit_price": 49700.0,
                "invalidation_px": 48000.0,
                "target_px": 53000.0,
                "suggested_notional_usd": 300.0,
                "confidence": 0.88,
                "replace_open_orders": True,
                "thesis": "cancel response partial fill probe",
            },
            source="auto_cryptotrade_executor",
            max_mode="enforce",
            instruments_map={"BTCUSDC": inst_1c},
        )
    assert rec_1c["status"] == "EXECUTED"
    assert rec_1c["clamped_notional_usd"] == pytest.approx(100.0)

    # --- 2. Override-lane crypto BUYs with null/missing, target_px=0, or invalidation_px='unknown' are all rejected ---
    inst_2 = _make_mock_inst(symbol="BTCUSDC", price=50000.0, free_balance=5000.0, place_return={"orderId": "bad_2", "status": "NEW"})
    inst_2.probe_entry_gates.return_value = "profit_guard"
    inst_2.orders.return_value = []
    inst_2.open_orders.return_value = []
    nav_100k = patch(
        "orchestratorTrade.autonomous_intent_gateway.load_and_evaluate_nav_drawdown",
        return_value={"current_nav_usd": 100000.0},
    )
    for bad_levels, expected_prefix in (
        ({"invalidation_px": None, "target_px": None}, "ai_missing_trade_plan"),
        ({"invalidation_px": 48000.0, "target_px": 0}, "ai_invalid_trade_plan"),
        ({"invalidation_px": "unknown", "target_px": 54000.0}, "ai_invalid_trade_plan"),
        ({"invalidation_px": None, "target_px": 54000.0}, "ai_missing_trade_plan"),
    ):
        with nav_100k, patch.object(gw, "_dispatch_notify", return_value=True):
            rec_2 = gw.submit(
                {
                    "decision": "BUY",
                    "symbol": "BTCUSDC",
                    "venue": "binance",
                    "order_type": "LIMIT",
                    "limit_price": 49900.0,
                    "suggested_notional_usd": 300.0,
                    "confidence": 0.95,
                    "thesis": "override missing/malformed plan probe",
                    **bad_levels,
                },
                source="auto_cryptotrade_executor",
                max_mode="enforce",
                instruments_map={"BTCUSDC": inst_2},
            )
        assert rec_2["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
        assert rec_2["circuit_breaker_reason"].startswith(expected_prefix)
    inst_2.place.assert_not_called()

    # Prompt schema examples show numeric invalidation_px & target_px matching limit_price (not null)
    p_crypto = build_supervisor_prompt(
        SimpleNamespace(),
        LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0),
        topic_spec("auto_cryptotrade_executor"),
    )
    assert '"invalidation_px": 57800.0, "target_px": 62500.0' in p_crypto
    assert '"invalidation_px": null' not in p_crypto
    p_eq = build_supervisor_prompt(
        SimpleNamespace(),
        LogEventSummary(total_scanned_files=0, error_count=0, warning_count=0),
        topic_spec("auto_sharetrade_executor"),
    )
    assert '"invalidation_px": 144.0, "target_px": 162.0' in p_eq

    # --- 3A. Cross-venue cancel BTCUSDC/42 on Binance must NOT delete Hyperliquid records or audit HL CANCELED ---
    q_path = str(tmp_path / "order_retry_p1_followup.jsonl")
    monkeypatch.setattr(order_retry, "QUEUE_FILE", q_path)
    monkeypatch.setattr(order_retry, "resolve_queue_filepath", lambda p=None: q_path)
    audit_events: list[dict] = []

    class _SpyAudit:
        def record(self, event, **fields):
            audit_events.append({"event": event, **fields})

    monkeypatch.setattr(order_retry, "ExecutionAudit", _SpyAudit)
    cross_venue_records = [
        {"id": "bn_acc_42", "symbol": "BTCUSDC", "provider_name": "binance", "side": "BUY", "lifecycle": "accepted", "order_id": "42", "qty": 0.01, "price": 50000.0, "created_at": 1.0},
        {"id": "hl_acc_42", "symbol": "BTCUSDC", "provider_name": "hyperliquid", "side": "BUY", "lifecycle": "accepted", "order_id": "42", "qty": 0.01, "price": 50000.0, "created_at": 1.0},
        {"id": "hl_wait_42", "symbol": "BTCUSDC", "provider_name": "hyperliquid", "side": "BUY", "lifecycle": "awaiting_cancel", "replaces_order_id": "42", "replaces_original_qty": 0.01, "qty": 0.01, "price": 49500.0, "created_at": 1.0},
    ]
    with open(q_path, "w", encoding="utf-8") as fh:
        for r in cross_venue_records:
            fh.write(json.dumps(r) + "\n")

    inst_bn_42 = SimpleNamespace(
        symbol="BTCUSDC",
        base="BTC",
        quote="USDC",
        provider_name="binance",
        open_orders=lambda: [{"orderId": "42", "clientOrderId": "AI_bn_42", "side": "BUY", "price": "50000", "origQty": "0.01"}],
        cancel_order=lambda _oid: True,
        order_status=lambda _oid: None,
    )
    canceled_bn = cancel_existing_ai_open_orders(inst_bn_42, "BUY", target_order_ids=["42"])
    assert canceled_bn == ["42"]
    remaining_3a = {r["id"] for r in order_retry.load_all()}
    assert remaining_3a == {"hl_acc_42", "hl_wait_42"}
    assert len(audit_events) == 1
    assert audit_events[0]["venue"] == "binance" and audit_events[0]["venue_status"] == "CANCELED"

    # --- 3B. Failed open_orders scan aborts replacement WITHOUT discarding targeted retry record ---
    retry_rec_3b = {
        "id": "bn_retry_target",
        "symbol": "BTCUSDC",
        "provider_name": "binance",
        "side": "BUY",
        "lifecycle": "submit_pending",
        "order_id": "target_777",
        "prefix": "AI",
        "place_kwargs": {"client_order_id": "AI_target_777"},
        "qty": 0.01,
        "price": 49000.0,
        "created_at": 1.0,
        "next_retry_at": 2.0,
        "expires_at": 9999999999.0,
    }
    with open(q_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(retry_rec_3b) + "\n")

    inst_scan_fail = SimpleNamespace(
        symbol="BTCUSDC",
        base="BTC",
        quote="USDC",
        provider_name="binance",
        open_orders=lambda: (_ for _ in ()).throw(RuntimeError("open_orders timeout")),
        cancel_order=lambda _oid: True,
        order_status=lambda _oid: None,
    )
    scan_errs: list[str] = []
    canceled_fail = cancel_existing_ai_open_orders(
        inst_scan_fail,
        "BUY",
        target_order_ids=["target_777"],
        scan_errors=scan_errs,
    )
    assert canceled_fail == []
    assert scan_errs and "open_orders timeout" in scan_errs[0]
    assert [r["id"] for r in order_retry.load_all()] == ["bn_retry_target"]


def test_a_new_ai_sell_leaves_the_lots_its_own_resting_sells_close(temp_workspace):
    """TAOUSDC, 31 Dec 2026: with 7.0628 resting at 160.7 a second AI limit of 6.2034 at 161.2 passed the gate alone,
    over the same 11.4963 in profit. Placed again after each cut of ``resting_sells.py`` it would never settle."""
    ws, _ = temp_workspace
    gw = AutonomousIntentGateway(workspace_dir=ws, cache_dir="cachedb", mode="enforce")
    gw.guard_override_min_confidence = 0.92
    inst = _make_mock_inst("TAOUSDC", base="TAO", price=158.5, free_balance=30.0,
                           place_return={"orderId": "S2", "status": "NEW"})
    inst.probe_entry_gates.return_value = None
    inst.entry_gate_pass_price.return_value = None
    # The gate: 11.4963 in profit at the price asked, and no cap on an order that fits.
    inst.profit_qty_cap.side_effect = lambda side, price, qty: 11.4963 if qty > 11.4963 else None
    inst.open_lots.return_value = [[11.4963, 157.6, "tradeall", {}], [2.139, 161.5, "assetguardian", {}]]
    row = lambda oid, cid, px, qty, side="SELL": {
        "orderId": oid, "clientOrderId": cid, "side": side, "price": px, "origQty": qty, "executedQty": 0.0}
    resting = row("745994816", "AI_intent_1_sell_taousdc", 160.7, 7.0628)
    others = [
        row("1", "AI_intent_2_sell_taousdc", 169.8, 4.3), row("2", "TA_OR_0001", 160.0, 3.0),
        row("3", "AI_intent_3_buy_taousdc", 150.0, 9.0, "BUY"),
    ]

    def _sell(qty, open_orders, **extra):
        inst.place.reset_mock()
        inst.open_orders.side_effect = open_orders if isinstance(open_orders, Exception) else None
        inst.open_orders.return_value = open_orders
        with patch.object(gw, "_dispatch_notify", return_value=True), \
             patch.object(gw, "_cancel_prior_orders_or_abort", return_value=(True, [])):
            rec = gw.submit(
                {"decision": "SELL", "symbol": "TAOUSDC", "venue": "binance", "order_type": "LIMIT", "limit_price": 161.2,
                 "confidence": 0.9, "suggested_notional_usd": qty * 161.2, **extra},
                source="auto_cryptotrade_executor", max_mode="enforce", instruments_map={"TAOUSDC": inst},
            )
        return rec, (inst.place.call_args.kwargs["qty"] if inst.place.called else None)

    # Only the AI's own sell that fills first counts, not its dearer one, not a bot's, not a bid.
    rec, placed = _sell(6.2034, [resting, *others])
    assert placed == pytest.approx(4.4335) and rec["lot_scope_clamped"].startswith("ai_sell_lot_scope_clamped(TAOUSDC@binance")
    assert _sell(6.2034, others)[1] == pytest.approx(6.2034)
    # An order this intent replaces frees its lots.
    assert _sell(6.2034, [resting], replace_open_orders=True)[1] == pytest.approx(6.2034)
    assert _sell(6.2034, [resting], cancel_order_ids=["745994816"])[1] == pytest.approx(6.2034)
    # Nothing left, or nobody can tell: refused, and told why.
    rec, placed = _sell(6.2034, [{**resting, "origQty": 11.49}])
    assert placed is None and rec["status"] == "REJECTED_AI_CIRCUIT_BREAKER"
    assert rec["circuit_breaker_reason"].endswith("your resting SELLs at or under this price (11.49) already close the lots in profit)")
    rec, placed = _sell(6.2034, RuntimeError("Binance -2015"))
    assert placed is None and rec["circuit_breaker_reason"].startswith("ai_sell_lot_scope(TAOUSDC@binance: $0 sellable")
