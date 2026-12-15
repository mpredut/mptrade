"""Per-symbol exposure cap for bot BUYs (order_guard.symbol_cap_qty, Instrument._apply_symbol_cap)."""
from types import SimpleNamespace

import pytest

import instrument as instrument_mod
import order_guard

LOTS = [[1000.0, 2.0, "tradeall", {}], [500.0, 1.0, "assetguardian", {}]]  # 2,500 USD at cost


def test_symbol_cap_qty_leaves_what_fits_under_the_cap():
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 5000.0, 17000.0, 20.0) == pytest.approx(900.0)
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 400.0, 17000.0, 20.0) == pytest.approx(400.0)
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 400.0, 10000.0, 20.0) == 0.0
    assert order_guard.symbol_cap_qty([], 2.0, 5000.0, 17000.0, 20.0) == pytest.approx(1700.0)


def test_symbol_cap_qty_raises_without_nav():
    with pytest.raises(ValueError):
        order_guard.symbol_cap_qty(LOTS, 1.0, 400.0, None, 20.0)


def test_symbol_cap_cfg_reads_the_live_config(real_symbol_cap_cfg):
    assert real_symbol_cap_cfg("tradeall") == pytest.approx(20.0)
    assert real_symbol_cap_cfg("assetguardian") == pytest.approx(20.0)
    for module in ("ai_executor", "rtrade", "vexecutor"):
        assert real_symbol_cap_cfg(module) is None


@pytest.fixture
def capped_instrument(monkeypatch):
    monkeypatch.setattr(order_guard, "symbol_cap_cfg", lambda module: None if module == "ai_executor" else 20.0)
    monkeypatch.setattr(instrument_mod, "load_live_nav_point", lambda workspace_dir: {"nav_usd": 17000.0})
    monkeypatch.setattr(instrument_mod, "round_provider_qty", lambda provider, symbol, qty: float(int(qty)))
    monkeypatch.setattr(
        instrument_mod, "check_order_filter_refusal",
        lambda provider, symbol, side, price, qty, **kw: "below_min_notional" if qty * price < 10.0 else None,
    )
    inst = instrument_mod.Instrument.__new__(instrument_mod.Instrument)
    inst.symbol, inst._provider = "ARBUSDC", SimpleNamespace(name="binance")
    inst.open_lots = lambda side: LOTS
    return inst


def _ctx(qty, module="tradeall"):
    return SimpleNamespace(caller_module=module, quantity_price=1.0, qty=qty, is_market=False,
                           enforce_business_minimum=True, reason=None)


def test_bot_buy_is_cut_to_the_cap(capped_instrument):
    ctx = _ctx(5000.0)
    assert capped_instrument._apply_symbol_cap(ctx) is True
    assert ctx.qty == pytest.approx(900.0) and ctx.reason is None


def test_bot_buy_under_the_cap_is_untouched(capped_instrument):
    ctx = _ctx(400.0)
    assert capped_instrument._apply_symbol_cap(ctx) is True and ctx.qty == 400.0


def test_bot_buy_is_refused_when_the_cap_leaves_dust(capped_instrument, monkeypatch):
    monkeypatch.setattr(instrument_mod, "load_live_nav_point", lambda workspace_dir: {"nav_usd": 12525.0})
    ctx = _ctx(5000.0)
    assert capped_instrument._apply_symbol_cap(ctx) is False
    assert ctx.reason == "qty_zero_after_policy" and ctx.qty == 5000.0


def test_exempt_module_buys_outside_the_cap(capped_instrument):
    ctx = _ctx(5000.0, module="ai_executor")
    assert capped_instrument._apply_symbol_cap(ctx) is True and ctx.qty == 5000.0


def test_unknown_nav_fails_closed(capped_instrument, monkeypatch):
    monkeypatch.setattr(instrument_mod, "load_live_nav_point", lambda workspace_dir: None)
    with pytest.raises(ValueError):
        capped_instrument._apply_symbol_cap(_ctx(5000.0))
