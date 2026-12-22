"""An xStock held on Kraken is registered from the balance and follows the policy of its template section."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import cacheaccount as ca
import instrument_registry as registry
import order_guard as og
import orchestratorTrade.orchestrator as orchestrator_mod
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
from providers.kraken_provider import KrakenProvider

# The Kraken account on 22 Dec 2026: Nvidia held, SpaceX sold, dust of Apple and of the disabled ANTx.
HELD = {
    "NVDAx": (23.175001, 0.0),
    "SPCXx": (0.0, 0.0),
    "AAPLx": (0.000002, 0.0),
    "ANTx": (0.001387, 0.0),
    "USD": (302.0, 0.0),
    "TAO": (3.0, 0.0),
}


def _adopt(balances):
    ca._VenueBalancesBridge()._adopt_held_instruments("kraken", balances)


def _section(name, symbol, base, extra="", enabled="yes"):
    roles = "\n".join(f"role.{role} = no" for role in sorted(registry.ROLES))
    return (
        f"[{name}]\nprovider = kraken\nsymbol = {symbol}\nbase = {base}\nquote = USD\nenabled = {enabled}\n"
        f"isolation = own_ledger\nmarket_hours = 24x7\n{roles}\nai.tradable = yes\n{extra}\n"
    )


def test_a_held_xstock_is_adopted_with_the_policy_of_the_template():
    assert "NVDAxUSD" not in registry.symbols_for("kraken")

    assert registry.adoptable_held_assets("kraken", HELD) == ["NVDAx"]
    _adopt(HELD)

    reg = registry.load_registry()
    spec, template = reg["KRAKEN_NVDAx"], reg["KRAKEN_SPCX"]
    assert (spec.symbol, spec.base, spec.quote, spec.enabled) == ("NVDAxUSD", "NVDAx", "USD", True)
    assert (spec.isolation, spec.market_hours) == (template.isolation, template.market_hours)
    own = {"adopt.held_min_qty", "adopt.template"}
    assert {k: v for k, v in spec.params.items() if k not in own} == {
        k: v for k, v in template.params.items() if k not in own
    }
    assert "NVDAxUSD" in registry.symbols_for("kraken")
    assert "NVDAxUSD" in registry.tracked_price_instruments()[0]
    assert "KRAKEN_NVDAx" in registry.discover_tradable_specs()
    assert registry.resolve_symbol_identity("nvdaxusd", venue="kraken").wire_symbol == "NVDAxUSD"
    assert registry.validate_instruments_conf_strict() == []


def test_adoption_is_add_only_and_writes_the_file_only_for_a_new_holding():
    _adopt(HELD)
    with patch.object(ca, "atomic_write_text") as write:
        _adopt(HELD)
        _adopt({"NVDAx": (0.0, 0.0)})
    write.assert_not_called()
    assert "NVDAxUSD" in registry.symbols_for("kraken")  # Sold: its history and re-entry price stay.

    # Quantity locked in an open sell order counts as held.
    _adopt({"TSLAx": (0.0, 2.0)})
    assert registry.load_adopted_assets(registry.adopted_instruments_path()) == {"kraken": ("NVDAx", "TSLAx")}


def test_a_section_of_its_own_wins_even_disabled_and_other_venues_adopt_nothing():
    assert registry.adoptable_held_assets("kraken", {"ANTx": (5.0, 0.0)}) == []  # [KRAKEN_ANT] is enabled = no
    assert registry.adoptable_held_assets("t212", HELD) == []
    assert "ANTxUSD" not in registry.symbols_for("kraken")


def test_a_section_written_after_the_adoption_retires_the_adopted_xstock(tmp_path):
    conf = tmp_path / "instruments.conf"
    template = _section("KRAKEN_SPCX", "SPCXxUSD", "SPCXx", "adopt.held_min_qty = 0.01")
    conf.write_text(template, encoding="utf-8")
    adopted_path = tmp_path / "statedb" / "portfolio" / "adopted_instruments.conf"
    adopted_path.parent.mkdir(parents=True)
    adopted_path.write_text("[kraken]\nheld = NVDAx\n", encoding="utf-8")
    assert registry.symbols_for("kraken", path=conf) == ["SPCXxUSD", "NVDAxUSD"]

    conf.write_text(template + _section("KRAKEN_NVDA", "NVDAxUSD", "NVDAx", enabled="no"), encoding="utf-8")
    assert registry.symbols_for("kraken", path=conf) == ["SPCXxUSD"]


def test_a_disabled_template_keeps_adopting_and_what_it_adopted(tmp_path, monkeypatch):
    conf = tmp_path / "instruments.conf"
    conf.write_text(
        _section("KRAKEN_SPCX", "SPCXxUSD", "SPCXx", "adopt.held_min_qty = 0.01", enabled="no"), encoding="utf-8"
    )
    monkeypatch.setattr(registry, "DEFAULT_PATH", conf)

    _adopt(HELD)

    assert registry.symbols_for("kraken") == ["NVDAxUSD"]  # The flag retires SPCX alone.
    assert registry.load_registry()["KRAKEN_NVDAx"].enabled is True
    assert "NVDAXUSD" in registry.with_adopted_symbols(["SPCXxUSD"])


@pytest.mark.parametrize(
    "paid_with, matched",
    [("ZUSD", 1), ("USDC", 1), ("USDG", 1), ("USDT", 1), ("ZEUR", 0)],  # A EUR price is no USD cost.
)
def test_the_cost_of_an_xstock_paid_in_dollars_or_a_dollar_stablecoin_is_read(paid_with, matched):
    leg = {"refid": "TSRPXSM", "time": 1_797_511_128.0, "fee": "0"}
    ledger = {
        "L1": {**leg, "type": "receive", "asset": "NVDAx", "amount": "2"},
        "L2": {**leg, "type": "spend", "asset": paid_with, "amount": "-270"},
    }
    client = MagicMock()
    client._private.return_value = {"ledger": ledger, "count": 2}

    fills = KrakenProvider.fetch_ledger_fills_by_symbol(client, pairs=["NVDAxUSD"])["NVDAxUSD"]

    assert [(f["symbol"], f["side"], f["price"], f["qty"]) for f in fills] == [("NVDAxUSD", "BUY", 135.0, 2.0)] * matched


@pytest.mark.parametrize(
    "content, message",
    [
        (_section("KRAKEN_SPCX", "SPCXxUSD", "SPCXx", "adopt.held_min_qty = 0"), "must be > 0"),
        (_section("KRAKEN_TAO", "TAOUSD", "TAO", "adopt.held_min_qty = 0.01"), "requires a tokenized xStock"),
        (
            _section("KRAKEN_SPCX", "SPCXxUSD", "SPCXx", "adopt.held_min_qty = 0.01")
            + _section("KRAKEN_NVDA", "NVDAxUSD", "NVDAx", "adopt.held_min_qty = 0.01"),
            "a second adopt.held_min_qty",
        ),
        (_section("KRAKEN_SPCX", "SPCXxUSD", "SPCXx", "adopt.template = SPCXxUSD"), "adopt.template"),
    ],
)
def test_an_invalid_template_is_refused(tmp_path, content, message):
    conf = tmp_path / "instruments.conf"
    conf.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        registry.load_registry(conf)


def test_the_hold_bias_of_the_template_covers_the_adopted_xstock(tmp_path):
    venue_margin = og.get_margin_cfg("kraken")
    rng = {"adr_7d_pct": 6.2, "high_2d": 141.0}
    with patch.object(og, "load_long_horizon_record", return_value=rng):
        assert og.sell_margin_cfg("kraken", "NVDAxUSD", 139.0) == venue_margin
        _adopt(HELD)
        assert og.sell_margin_cfg("kraken", "NVDAxUSD", 139.0) == og.sell_margin_cfg("kraken", "SPCXxUSD", 139.0)
        assert og.sell_margin_cfg("kraken", "NVDAxUSD", 139.0) > venue_margin
        # Its floor is firm: a fall of more than one daily range lifts it on HYPE, not on an xStock.
        assert og.sell_margin_cfg("kraken", "NVDAxUSD", 125.0) == pytest.approx(3.1)
        assert og.sell_margin_cfg("hyperliquid", "HYPEUSDC", 125.0) == og.get_margin_cfg("hyperliquid")

    gateway = AutonomousIntentGateway(workspace_dir=str(tmp_path), cache_dir="cachedb", mode="enforce")
    assert gateway.hold_bias_symbols == {"HYPEUSDC", "SPCXXUSD", "SPCXUSEQ", "NVDAXUSD"}
    assert gateway.hold_bias_firm_symbols == {"SPCXXUSD", "NVDAXUSD"}
    assert "NVDAXUSD" not in registry.with_adopted_symbols(["HYPEUSDC"])  # Only with its template on the list.


def test_the_balance_producer_adopts_what_the_venue_reports(tmp_path, monkeypatch):
    provider = type("_Provider", (), {"all_free_and_locked_balances": lambda self, assets: HELD})
    monkeypatch.setattr(ca.MarketDataProvider, "resolve_venue_provider_class", classmethod(lambda cls, v: provider))
    monkeypatch.setattr(ca, "cache_path", lambda name: str(tmp_path / name))

    assert ca._VenueBalancesBridge().sync_venue_once("kraken", now_s=1_800_000_000.0) is True

    assert "NVDAxUSD" in registry.symbols_for("kraken")
    assert "NVDAx" in ca._VenueBalancesBridge._venue_requested_assets("kraken")


def test_the_orchestrator_reloads_the_fleet_when_an_xstock_is_adopted(monkeypatch):
    manager = orchestrator_mod.BotManager(MagicMock())
    manager.running = True
    manager._git_head_signature = lambda: "head"
    manager._reload_runtime_modules_and_manifest = AsyncMock()
    ticks = []

    async def _tick(_delay):
        ticks.append(manager._reload_runtime_modules_and_manifest.await_count)
        if len(ticks) == 2:
            _adopt(HELD)
        manager.running = len(ticks) < 5

    monkeypatch.setattr(orchestrator_mod.asyncio, "sleep", _tick)
    asyncio.run(manager._hot_reload_loop())

    assert ticks[:3] == [0, 0, 1]  # Nothing before the adoption, one reload right after it.
    assert manager._reload_runtime_modules_and_manifest.await_count == 1
