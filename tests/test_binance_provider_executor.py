"""Verify the BinanceProvider StrategyExecutor contract with a fake API."""
from decimal import Decimal
import unittest
from unittest.mock import patch

import pytest

from binance_api import bapi_placeorder
from providers import market_api
from providers.hyperliquid_provider import HyperliquidProvider
from providers.kraken_provider import KrakenProvider
from providers.market_api import BinanceProvider
from providers.quantity import BinanceFilterError, BinanceOrderRules, binance_filter_refusal_reason, decimal_places
from providers.strategy_executor import (
    OrderReconciliationCapabilities,
    PairPrecision,
    ProviderError,
    StrategyExecutor,
    SubmissionRefused,
    candle_interval,
)
from providers.t212_provider import T212Provider



class FakeClient:
    def __init__(self):
        self.order_calls = []
        self.open = []

    def get_symbol_info(self, symbol):
        return {"baseAsset": "BTC", "quoteAsset": "USDC", "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01000000"},
            {"filterType": "LOT_SIZE", "stepSize": "0.00100000", "minQty": "0.00100000"}]}

    def get_klines(self, symbol, interval, limit):
        return [[0, "1", "1", "1", "10"], [0, "1", "1", "1", "11"], [0, "1", "1", "1", "12"]]

    def get_order(self, symbol, orderId=None, origClientOrderId=None):
        if origClientOrderId is not None:
            return {
                "orderId": 77, "clientOrderId": origClientOrderId,
                "side": "BUY", "price": "60", "origQty": "2",
                "executedQty": "0", "status": "NEW",
            }
        return {"status": "FILLED", "executedQty": "2.0", "cummulativeQuoteQty": "120.0"}

    def get_open_orders(self, symbol):
        return list(self.open)

    def get_my_trades(self, symbol, orderId):
        return [{
            "orderId": orderId, "price": "60", "commission": "0.12",
            "commissionAsset": "USDC",
        }]

    def order_market_buy(self, symbol, quantity, **kwargs):
        self.order_calls.append(("buy", symbol, quantity, kwargs))
        return {"orderId": 555}

    def order_market_sell(self, symbol, quantity, **kwargs):
        self.order_calls.append(("sell", symbol, quantity, kwargs))
        return {"orderId": 556}


class FakeBapi:
    def __init__(self):
        self.client = FakeClient()
        self.calls = []
        self.cancel_result = True

    def get_current_price(self, symbol):
        return 600.0

    def cancel_order(self, symbol, order_id):
        self.calls.append((symbol, order_id))
        return self.cancel_result

    def get_last_cancel_error(self):
        return None  # As binance_api.bapi: no exception was raised by the last cancel.


class BinanceExecutorContractTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeBapi()
        self._patch = patch.object(market_api, "_bapi", self.fake)
        self._patch.start()
        self.placeorder = bapi_placeorder
        self._trade_enabled_patch = patch.object(
            bapi_placeorder.cfg, "is_trade_enabled", return_value=True,
        )
        self._freshness_patch = patch.object(
            bapi_placeorder.account_cache_health, "require_fresh_account_cache",
            return_value=bapi_placeorder.account_cache_health.CacheHealthStatus(
                ready=True, reason="ok", order_age_sec=1.0,
                trade_age_sec=1.0,
                order_cache_version="order-v1",
                trade_cache_version="trade-v1",
            ),
        )
        self._trade_enabled_patch.start()
        self.freshness_gate = self._freshness_patch.start()
        self._reader_patch = patch(
            "cacheManager.ensure_account_cache_readers")
        self.reader_gate = self._reader_patch.start()
        self.p = BinanceProvider()

    def tearDown(self):
        self._freshness_patch.stop()
        self._reader_patch.stop()
        self._trade_enabled_patch.stop()
        self._patch.stop()

    def test_satisfies_protocol(self):
        self.assertIsInstance(self.p, StrategyExecutor)

    def test_pair_precision(self):
        pp = self.p.pair_precision("BTCUSDC")
        self.assertEqual(pp, PairPrecision(price_decimals=2, volume_decimals=3,
                                           order_min=0.001, base_asset="BTC"))

    def test_ohlc_closes_exclude_forming_bar(self):
        self.assertEqual(self.p.ohlc_closes("BTCUSDC", 240), [10.0, 11.0])

    def test_ohlc_series_preserves_last_completed_timestamp(self):
        self.fake.client.get_klines = lambda **_kwargs: [
            [0, "1", "1", "1", "10", "0", 1_000],
            [0, "1", "1", "1", "11", "0", 2_000],
            [0, "1", "1", "1", "12", "0", 3_000],
        ]
        series = self.p.ohlc_series("BTCUSDC", 240)
        self.assertEqual(series.closes, (10.0, 11.0))
        self.assertEqual(series.last_closed_at, 2.0)
        self.assertEqual(series.timestamps, (1.0, 2.0))

    def test_order_status_filled(self):
        st = self.p.order_status("BTCUSDC", "42")
        self.assertEqual(st.status, "closed")
        self.assertAlmostEqual(st.filled_qty, 2.0)
        self.assertAlmostEqual(st.cost, 120.0)
        self.assertAlmostEqual(st.fee, 0.12)

    def test_order_status_expired_in_match_is_terminal_with_remainder(self):
        self.fake.client.get_order = lambda **_kwargs: {
            "status": "EXPIRED_IN_MATCH",
            "executedQty": "0.75",
            "cummulativeQuoteQty": "45.0",
        }
        self.fake.client.get_my_trades = lambda **_kwargs: []

        status = self.p.order_status("BTCUSDC", "42")

        self.assertEqual(status.status, "expired")
        self.assertEqual(status.venue_status, "EXPIRED_IN_MATCH")
        self.assertTrue(status.terminal)
        self.assertAlmostEqual(2.0 - status.filled_qty, 1.25)

    def test_submit_order_market_returns_order_id(self):
        oid = self.p.submit_order("BTCUSDC", "buy", 0.01, price=None, market=True)
        self.assertEqual(oid, "555")

    def test_submit_order_market_propagates_client_order_id(self):
        client_id = "SD_0123456789abcdef0123456789abcdef"
        self.p.submit_order(
            "BTCUSDC", "buy", 0.01, market=True,
            client_order_id=client_id,
        )
        self.assertEqual(
            self.fake.client.order_calls[-1][-1]["newClientOrderId"], client_id,
        )

    def test_submit_order_without_an_orderId_raises(self):
        self.fake.client.order_market_buy = lambda symbol, quantity, **kwargs: {}
        with self.assertRaises(ProviderError):
            self.p.submit_order("BTCUSDC", "buy", 0.01, market=True)

    def test_stale_account_cache_refusal_reaches_caller_without_submission(self):
        self.freshness_gate.side_effect = (
            self.placeorder.account_cache_health.AccountCacheNotReady(
                "trade_cache_stale")
        )
        with self.assertRaisesRegex(
                SubmissionRefused, "account_cache_not_fresh") as raised:
            self.p.submit_order("BTCUSDC", "buy", 0.01, market=True)
        self.assertEqual(raised.exception.__cause__.reason, "trade_cache_stale")
        self.assertEqual(self.fake.client.order_calls, [])

    def test_cancel_delegates(self):
        self.p.cancel_order("BTCUSDC", "42")
        self.assertIn(("BTCUSDC", 42), self.fake.calls)

    def test_unconfirmed_cancel_raises(self):
        self.fake.cancel_result = False
        with self.assertRaises(ProviderError):
            self.p.cancel_order("BTCUSDC", "42")

    def test_reduce_order_amends_the_total_quantity_in_place(self):
        from binance_api import bapi

        sent = []

        class AmendClient:
            def _put(self, path, signed, data):
                sent.append((path, signed, data))
                if data["newQty"] == "9":
                    raise ValueError("newQty must be less than the order's quantity")

        self.fake.reduce_order = bapi.reduce_order
        with patch.object(bapi, "client", AmendClient()):
            self.p.reduce_order("TAOUSDC", "745991506", 4.4335, client_order_id="AI_intent_1_sell_taousdc")
            self.assertEqual(sent, [("order/amend/keepPriority", True, {
                "symbol": "TAOUSDC", "orderId": 745991506, "newClientOrderId": "AI_intent_1_sell_taousdc",
                "newQty": "4.4335",
            })])
            with self.assertRaisesRegex(ProviderError, "newQty must be less"):
                self.p.reduce_order("TAOUSDC", "745991506", 9.0, client_order_id="AI_intent_1_sell_taousdc")
            with patch.object(bapi_placeorder.cfg, "is_trade_enabled", return_value=False):
                with self.assertRaises(SubmissionRefused):
                    self.p.reduce_order("TAOUSDC", "745991506", 1.0, client_order_id="AI_intent_1_sell_taousdc")
        self.assertEqual(len(sent), 2)

    def test_open_orders_keeps_the_identity_for_recovery(self):
        self.fake.client.open = [{
            "orderId": 77, "clientOrderId": "RT_abc", "side": "buy",
            "price": "60", "origQty": "2", "executedQty": "0.5",
            "status": "PARTIALLY_FILLED",
        }]
        self.assertEqual(self.p.open_orders("BTCUSDC"), [{
            "orderId": "77", "clientOrderId": "RT_abc", "side": "BUY",
            "price": 60.0, "origQty": 2.0, "executedQty": 0.5,
            "status": "PARTIALLY_FILLED",
        }])

    def test_lookup_by_client_order_id(self):
        order = self.p.order_by_client_id("BTCUSDC", "RT_abc")
        self.assertEqual(order["orderId"], 77)
        self.assertEqual(order["clientOrderId"], "RT_abc")

    def test_position_cost_basis_returns_none_for_unknown_symbol(self):
        self.assertIsNone(self.p.position_cost_basis("UNLISTEDCOIN", 1.0, 86400.0))




CONTRACT_METHODS = (
    "get_current_price", "submit_order", "order_status", "cancel_order",
    "pair_precision", "free_balance", "ohlc_closes",
    "reconciliation_capabilities",
)

EXPECTED_RECONCILIATION = {
    "kraken": OrderReconciliationCapabilities(False, True, True, True, replace_by_order_id=True),
    "hyperliquid": OrderReconciliationCapabilities(True, True, True, True, 24 * 60 * 60, replace_by_order_id=True),
    "binance": OrderReconciliationCapabilities(True, True, True, True, 90 * 24 * 60 * 60, replace_by_order_id=True),
    "trading212": OrderReconciliationCapabilities(False, True, True, True),
}


def _providers():
    return [
        ("kraken", KrakenProvider()),
        ("hyperliquid", HyperliquidProvider(token="HYPE")),
        ("binance", BinanceProvider()),
        ("trading212", T212Provider()),
    ]


class ProviderContractConformanceTest(unittest.TestCase):
    def test_every_provider_satisfies_StrategyExecutor(self):
        for name, prov in _providers():
            with self.subTest(provider=name):
                self.assertIsInstance(prov, StrategyExecutor, f"{name} does NOT satisfy the StrategyExecutor contract")

    def test_every_contract_method_exists_and_is_callable(self):
        for name, prov in _providers():
            for meth in CONTRACT_METHODS:
                with self.subTest(provider=name, method=meth):
                    self.assertTrue(callable(getattr(prov, meth, None)), f"{name}.{meth} is missing or not callable")

    def test_reconciliation_capabilities_are_declared_explicitly(self):
        for name, provider in _providers():
            with self.subTest(provider=name):
                self.assertEqual(provider.reconciliation_capabilities(), EXPECTED_RECONCILIATION[name])


def test_pair_precision_rejects_invalid_venue_metadata():
    invalid_cases = [
        {"price_decimals": -1, "volume_decimals": 2, "order_min": 0.01},
        {"price_decimals": 2, "volume_decimals": -1, "order_min": 0.01},
        {"price_decimals": 1.5, "volume_decimals": 2, "order_min": 0.01},
        {"price_decimals": 2, "volume_decimals": 2, "order_min": -0.01},
        {"price_decimals": 2, "volume_decimals": 2, "order_min": float("nan")},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            PairPrecision(**kwargs)


def test_pair_precision_normalizes_valid_metadata_once():
    assert PairPrecision(2.0, 6, "0.01", " HYPE ") == PairPrecision(2, 6, 0.01, "HYPE")


def test_candle_interval_maps_only_supported_horizons():
    for minutes, expected in [(1, "1m"), (5, "5m"), (15, "15m"), (60, "1h"), (240, "4h"), (1440, "1d")]:
        assert candle_interval(minutes) == expected


def test_candle_interval_rejects_unknown_horizons():
    for minutes in [None, "bad", 0, 30, 60.5]:
        with pytest.raises(ProviderError):
            candle_interval(minutes)


def _binance_filter_info():
    return {"baseAsset": "TAO", "quoteAsset": "USDC", "filters": [
        {"filterType": "PRICE_FILTER", "tickSize": "0.05", "minPrice": "0.05", "maxPrice": "10000"},
        {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.010", "maxQty": "100"},
        {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.01", "minQty": "0.10", "maxQty": "50"},
        {"filterType": "NOTIONAL", "minNotional": "10", "maxNotional": "100000",
         "applyMinToMarket": True, "applyMaxToMarket": True},
    ]}


def test_limit_normalization_floors_to_exchange_steps():
    rules = BinanceOrderRules.from_symbol_info(_binance_filter_info())
    qty, price = rules.normalize(quantity="1.2349", price="101.079")
    assert qty == Decimal("1.234")
    assert price == Decimal("101.05")
    assert decimal_places(rules.tick_size) == 2
    assert decimal_places(rules.lot_step) == 3


def test_market_uses_market_lot_and_reference_notional():
    rules = BinanceOrderRules.from_symbol_info(_binance_filter_info())
    qty, price = rules.normalize(quantity="1.239", market=True, reference_price="100")
    assert qty == Decimal("1.23")
    assert price is None


def test_filter_refusal_reason_is_stable_for_retry_classification():
    assert binance_filter_refusal_reason(BinanceFilterError("notional 5 is below minimum 10")) == "below_min_notional"
    assert binance_filter_refusal_reason(BinanceFilterError("quantity 0 violates [1, unbounded]")) == (
        "binance_filter_refused:quantity 0 violates [1, unbounded]"
    )
    assert binance_filter_refusal_reason(BinanceFilterError("invalid reference_price: None")) == (
        "binance_filter_unavailable:invalid reference_price: None"
    )


def test_exchange_and_business_minima_are_distinct_and_fail_closed():
    rules = BinanceOrderRules.from_symbol_info(_binance_filter_info())
    with pytest.raises(BinanceFilterError, match="below minimum 100"):
        rules.normalize(quantity="0.5", price="100", business_min_notional="100")
    with pytest.raises(BinanceFilterError, match="PRICE_FILTER"):
        BinanceOrderRules.from_symbol_info({"baseAsset": "TAO", "quoteAsset": "USDC", "filters": []})


def test_binance_cancel_replace_order_outcomes(monkeypatch):
    """[NATIVE_REPLACE step 5] _submit_binance_order and BinanceProvider.replace_order map cancelReplace outcomes cleanly."""
    from binance.exceptions import BinanceAPIException
    from binance_api import bapi_placeorder as bpo
    from providers.strategy_executor import SubmissionRefused
    from types import SimpleNamespace

    monkeypatch.setattr(bpo.cfg, "is_trade_enabled", lambda: True)
    monkeypatch.setattr(bpo, "_consume_account_cache_submit_permit", lambda *_a, **_kw: None)

    cr_calls = []

    def _mock_cancel_replace(**kw):
        cr_calls.append(kw)
        return {
            "cancelResult": "SUCCESS",
            "newOrderResult": "SUCCESS",
            "newOrderResponse": {"orderId": 9001, "clientOrderId": kw["newClientOrderId"], "status": "NEW"},
        }

    fake_cli = SimpleNamespace(cancel_replace_order=_mock_cancel_replace)
    permit = object()

    # 1. Both cancel and new order succeed -> returns newOrderResponse and sends STOP_ON_FAILURE + ONLY_NEW + LIMIT_MAKER.
    res = bpo._submit_binance_order(
        "SELL",
        "TAOUSDC",
        1.5,
        price=350.0,
        client_order_id="MO_TA_OR_1",
        api_client=fake_cli,
        cache_permit=permit,
        post_only=True,
        replaces_order_id="12345",
    )
    assert res == {"orderId": 9001, "clientOrderId": "MO_TA_OR_1", "status": "NEW"}
    assert cr_calls[-1] == {
        "symbol": "TAOUSDC",
        "side": "SELL",
        "type": "LIMIT_MAKER",
        "quantity": "1.5",
        "price": "350",
        "cancelReplaceMode": "STOP_ON_FAILURE",
        "cancelRestrictions": "ONLY_NEW",
        "cancelOrderId": 12345,
        "newClientOrderId": "MO_TA_OR_1",
    }

    # post_only=False -> type="LIMIT", timeInForce="GTC".
    bpo._submit_binance_order(
        "BUY",
        "TAOUSDC",
        1.5,
        price=340.0,
        client_order_id="MO_TA_OR_2",
        api_client=fake_cli,
        cache_permit=permit,
        post_only=False,
        replaces_order_id=12346,
    )
    assert cr_calls[-1]["type"] == "LIMIT"
    assert cr_calls[-1]["timeInForce"] == "GTC"

    # 2. cancelResult=FAILURE (via BinanceAPIException JSON body) -> SubmissionRefused("replace_not_attempted").
    def _raise_cancel_fail(**_kw):
        body = '{"code": -2022, "msg": "Order cancel-replace failed.", "data": {"cancelResult": "FAILURE", "newOrderResult": "NOT_ATTEMPTED"}}'
        raise BinanceAPIException(SimpleNamespace(text=body), 409, body)

    with pytest.raises(SubmissionRefused) as exc_nf:
        bpo._submit_binance_order(
            "SELL",
            "TAOUSDC",
            1.5,
            price=350.0,
            client_order_id="MO_TA_OR_3",
            api_client=SimpleNamespace(cancel_replace_order=_raise_cancel_fail),
            cache_permit=permit,
            replaces_order_id=12345,
        )
    assert exc_nf.value.reason == "replace_not_attempted"

    # 3. cancelResult=SUCCESS + newOrderResult=FAILURE -> SubmissionRefused("replace_cancel_only").
    def _raise_new_fail(**_kw):
        body = '{"code": -2021, "msg": "Order cancel-replace partially failed.", "data": {"cancelResult": "SUCCESS", "newOrderResult": "FAILURE"}}'
        raise BinanceAPIException(SimpleNamespace(text=body), 409, body)

    with pytest.raises(SubmissionRefused) as exc_co:
        bpo._submit_binance_order(
            "SELL",
            "TAOUSDC",
            1.5,
            price=350.0,
            client_order_id="MO_TA_OR_4",
            api_client=SimpleNamespace(cancel_replace_order=_raise_new_fail),
            cache_permit=permit,
            replaces_order_id=12345,
        )
    assert exc_co.value.reason == "replace_cancel_only"

    # 4. BinanceProvider.replace_order delegates to place_order_mechanics with replaces_order_id.
    forwarded = []
    monkeypatch.setattr(bpo, "place_order_mechanics", lambda *a, **kw: (forwarded.append((a, kw)), {"orderId": 9002})[1])
    bp = BinanceProvider()
    out_bp = bp.replace_order("TAOUSDC", "12345", "SELL", 350.0, 1.5, client_order_id="MO_TA_OR_5", cache_permit=permit)
    assert out_bp == {"orderId": 9002}
    assert forwarded[-1][1]["replaces_order_id"] == "12345"


def test_hyperliquid_modify_spot_order_and_provider_replace_order(monkeypatch):
    """[NATIVE_REPLACE step 6] HLClient.modify_spot_order and HyperliquidProvider.replace_order contract."""
    from providers.hyperliquid_provider import _hl_client_module
    from providers.strategy_executor import SubmissionRefused
    from types import SimpleNamespace

    HLClient = _hl_client_module().HLClient

    hl_cli = HLClient.__new__(HLClient)
    mod_calls = []

    def _mock_modify(oid, name, is_buy, sz, limit_px, order_type, reduce_only=False, cloid=None):
        mod_calls.append((oid, name, is_buy, sz, limit_px, order_type, reduce_only, cloid))
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 88802}}]}}}

    hl_cli.exchange = SimpleNamespace(modify_order=_mock_modify)
    ok, new_oid, msg = hl_cli.modify_spot_order(
        88801,
        "@107",
        False,
        2.5678,
        25.123456,
        sz_decimals=2,
        cloid="0x0123456789abcdef0123456789abcdef",
        tif="Alo",
    )
    assert (ok, new_oid, msg) == (True, 88802, "resting")
    oid_arg, pair_arg, is_buy_arg, sz_arg, px_arg, ot_arg, ro_arg, cloid_arg = mod_calls[-1]
    assert (oid_arg, pair_arg, is_buy_arg, sz_arg, ot_arg, ro_arg) == (
        88801,
        "@107",
        False,
        2.56,
        {"limit": {"tif": "Alo"}},
        False,
    )
    assert cloid_arg is not None

    # Provider replace_order resolves oid via order_by_client_id when modify returns "success" without oid.
    hp = HyperliquidProvider(token="HYPE", live_enabled=True)
    monkeypatch.setattr(hp, "_pair", lambda: "@107")
    monkeypatch.setattr(hp, "round_quantity", lambda _s, q: q)
    monkeypatch.setattr(hp, "round_price", lambda _s, p: p)
    signer = SimpleNamespace(
        sz_decimals=lambda _t: 2,
        modify_spot_order=lambda *_a, **_kw: (True, None, "modified"),
    )
    monkeypatch.setattr(hp, "_signer", lambda: signer)
    monkeypatch.setattr(hp, "order_by_client_id", lambda _s, _cid: {"orderId": "88803", "status": "open"})

    res_hp = hp.replace_order("HYPEUSDC", "88801", "SELL", 25.5, 2.0, client_order_id="MO_TA_OR_HL_1")
    assert res_hp == {"orderId": 88803, "ok": True, "msg": "modified"}

    # Rejection or dry mode -> SubmissionRefused("replace_not_attempted").
    hp_dry = HyperliquidProvider(token="HYPE", live_enabled=False)
    with pytest.raises(SubmissionRefused) as exc_dry:
        hp_dry.replace_order("HYPEUSDC", "88801", "SELL", 25.5, 2.0)
    assert exc_dry.value.reason == "replace_not_attempted"

    signer_fail = SimpleNamespace(
        sz_decimals=lambda _t: 2,
        modify_spot_order=lambda *_a, **_kw: (False, None, "Order could not be modified"),
    )
    monkeypatch.setattr(hp, "_signer", lambda: signer_fail)
    with pytest.raises(SubmissionRefused) as exc_rej:
        hp.replace_order("HYPEUSDC", "88801", "SELL", 25.5, 2.0)
    assert exc_rej.value.reason == "replace_not_attempted"

    # Ambiguous transport timeout returns None so caller reconciles by client_order_id before fallback.
    signer_timeout = SimpleNamespace(
        sz_decimals=lambda _t: 2,
        modify_spot_order=lambda *_a, **_kw: (False, None, "HTTPSConnectionPool: Read timed out."),
    )
    monkeypatch.setattr(hp, "_signer", lambda: signer_timeout)
    assert hp.replace_order("HYPEUSDC", "88801", "SELL", 25.5, 2.0) is None


def test_wave_e_binance_definitive_api_refusal_live_gate_direct_limit_and_tick_quantization(monkeypatch):
    """Wave E: definitive BinanceAPIException raises SubmissionRefused, BinanceProvider enforces live_enabled, limit submit_order bypasses place_order_mechanics, tick quantization handles 0.05 ticks, and WS stream reconnects on silence."""
    import asyncio
    from decimal import Decimal, ROUND_DOWN, ROUND_UP
    from types import SimpleNamespace
    from binance.exceptions import BinanceAPIException
    import binance_api.bapi_placeorder as bpo
    import binance_api.bapi_ws as bws
    from providers.quantity import quantize_price_to_tick

    # 1. Exact non-power-of-10 tick quantization (0.05 tick)
    assert quantize_price_to_tick(10.03, "0.05", rounding=ROUND_DOWN) == Decimal("10.00")
    assert quantize_price_to_tick(10.03, "0.05", rounding=ROUND_UP) == Decimal("10.05")
    tick_client = SimpleNamespace(
        get_symbol_info=lambda _s: {
            "baseAsset": "FOO",
            "quoteAsset": "USDC",
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.05"},
                {"filterType": "LOT_SIZE", "stepSize": "0.1", "minQty": "0.1"},
            ],
        }
    )
    monkeypatch.setattr(bpo.ProviderSsotBridgeMixin, "read_passive_ssot_current_price", staticmethod(lambda _s: 10.05))
    stepped_buy = bpo._step_binance_post_only_price("BUY", 10.05, "FOOUSDC", tick_client)
    stepped_sell = bpo._step_binance_post_only_price("SELL", 10.05, "FOOUSDC", tick_client)
    assert (Decimal(str(stepped_buy)) % Decimal("0.05")) == Decimal("0")
    assert (Decimal(str(stepped_sell)) % Decimal("0.05")) == Decimal("0")
    assert stepped_buy < 10.05 and stepped_sell > 10.05

    # 2. Definitive BinanceAPIException (-2010) -> SubmissionRefused; ambiguous (-1001) -> None
    monkeypatch.setattr(bpo.cfg, "is_trade_enabled", lambda: True)
    monkeypatch.setattr(bpo, "require_account_cache_for_submit", lambda: None)

    def _raise_code(code, msg):
        body = f'{{"code": {code}, "msg": "{msg}"}}'
        raise BinanceAPIException(SimpleNamespace(text=body), 400, body)

    rej_cli = SimpleNamespace(order_limit_buy=lambda **_kw: _raise_code(-2010, "Account has insufficient balance"))
    with pytest.raises(SubmissionRefused, match="binance_api_rejected:-2010"):
        bpo._submit_binance_order("BUY", "BTCUSDC", 0.1, price=100.0, api_client=rej_cli)

    amb_cli = SimpleNamespace(order_limit_buy=lambda **_kw: _raise_code(-1001, "Internal error; unable to process"))
    assert bpo._submit_binance_order("BUY", "BTCUSDC", 0.1, price=100.0, api_client=amb_cli) is None

    # 3. Trading disabled raises SubmissionRefused even with cache_permit=None, and BinanceProvider respects live_enabled=False
    monkeypatch.setattr(bpo.cfg, "is_trade_enabled", lambda: False)
    with pytest.raises(SubmissionRefused, match="trading_disabled"):
        bpo._submit_binance_order("BUY", "BTCUSDC", 0.1, price=100.0, api_client=amb_cli)

    monkeypatch.setattr(bpo.cfg, "is_trade_enabled", lambda: True)
    bp_dry = BinanceProvider(live_enabled=False)
    assert bp_dry.place_order("BTCUSDC", "BUY", 100.0, 1.0) is None
    with pytest.raises(SubmissionRefused, match="trading_disabled"):
        bp_dry.submit_order("BTCUSDC", "BUY", 1.0, price=100.0)
    with pytest.raises(SubmissionRefused, match="replace_not_attempted"):
        bp_dry.replace_order("BTCUSDC", "123", "BUY", 100.0, 1.0)

    # 4. BinanceProvider.submit_order limit branch routes directly to _submit_binance_order with injected api_client (no place_order_mechanics detour)
    submitted_calls: list[dict] = []
    fake_bapi = FakeBapi()
    monkeypatch.setattr(market_api, "_bapi", fake_bapi)
    monkeypatch.setattr(
        bpo,
        "place_order_mechanics",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("limit submit_order must not call place_order_mechanics")),
    )
    monkeypatch.setattr(
        bpo,
        "_submit_binance_order",
        lambda *a, **kw: (submitted_calls.append({"args": a, "kw": kw}) or {"orderId": 777}),
    )
    bp_live = BinanceProvider(live_enabled=True)
    oid = bp_live.submit_order("BTCUSDC", "BUY", 0.1, price=100.0, market=False, client_order_id="CID_LIMIT_1", post_only=False)
    assert oid == "777"
    assert len(submitted_calls) == 1
    assert submitted_calls[0]["kw"]["api_client"] is fake_bapi.client
    assert submitted_calls[0]["kw"]["market"] is False
    assert submitted_calls[0]["kw"]["post_only"] is False

    # 5. BinanceAccountStream forces reconnect when silent past loss_timeout_sec and ignores non-200 ping
    class _SilentWs:
        def __init__(self):
            self.sent: list[str] = []
            self.recv_count = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def send(self, msg):
            self.sent.append(msg)

        async def recv(self):
            self.recv_count += 1
            if self.recv_count == 1:
                return '{"id": "login", "status": 200, "result": {}}'
            if self.recv_count == 2:
                return '{"id": "ping", "status": 500, "error": {"msg": "err"}}'
            raise asyncio.TimeoutError()

    stream = bws.BinanceAccountStream(on_event=lambda _e: None, loss_timeout_sec=1.0, keepalive_sec=3600.0)
    monkeypatch.setattr(stream, "_signed_logon_msg", lambda _m: '{"id":"login"}')
    fake_ws = _SilentWs()
    monkeypatch.setattr(bws.websockets, "connect", lambda *_a, **_kw: fake_ws)
    mono_vals = iter([100.0, 100.1, 100.2, 100.3, 105.0, 105.1])
    monkeypatch.setattr(bws.time, "monotonic", lambda: next(mono_vals, 110.0))
    with pytest.raises(RuntimeError, match="account stream silent"):
        asyncio.run(stream._connect_and_run())
    assert stream._healthy is False

