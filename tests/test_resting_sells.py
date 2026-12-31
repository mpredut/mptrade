"""The resting SELLs of the AI against the lots left for them (``resting_sells.py``)."""
import math
from types import SimpleNamespace

import pytest

import order_guard
import resting_sells
from providers.ohlc_utils import ProviderError
from providers.strategy_executor import SubmissionRefused

# TAOUSDC, 31 Dec 2026: two AI limits rest over the two lots of tradeall and the two of the guardian.
LOTS = [
    [4.4087, 157.2778, "tradeall", {}], [7.0876, 157.6, "tradeall", {}],
    [2.139, 161.5, "assetguardian", {}], [7.0905, 166.6, "assetguardian", {}],
]


def _order(price, qty, executed=0.0, cid="AI_intent_1_sell_taousdc"):
    return {"price": price, "origQty": qty, "executedQty": executed, "clientOrderId": cid}


@pytest.fixture
def bench(monkeypatch):
    """The module with a clock, a lot book and a venue of its own; ``calls`` records what reaches the venue."""
    state = SimpleNamespace(now=1000.0, lots=[list(lot) for lot in LOTS], calls=[], reads=0, refusal=None, mode="lots")

    def lot_book(provider, symbol, side):
        state.reads += 1
        return state.lots

    def reduce_order(symbol, order_id, qty, *, client_order_id, reason, provider_name):
        if state.refusal is not None:
            raise state.refusal
        state.calls.append(("reduce", order_id, qty, client_order_id, reason, provider_name))

    monkeypatch.setattr(resting_sells, "_checks", {})
    monkeypatch.setattr(resting_sells.time, "time", lambda: state.now)
    monkeypatch.setattr(order_guard, "lot_book", lot_book)
    monkeypatch.setattr(order_guard, "get_profit_guard_mode_cfg", lambda venue, side: state.mode)
    monkeypatch.setattr(order_guard, "get_margin_cfg", lambda venue: 1.15)
    monkeypatch.setattr(resting_sells.mkt, "reduce_order", reduce_order)
    monkeypatch.setattr(
        resting_sells.mkt, "cancel_order",
        lambda symbol, order_id, *, provider_name: state.calls.append(("cancel", order_id, provider_name)),
    )
    monkeypatch.setattr(
        resting_sells.order_retry, "resolve_accepted_order",
        lambda symbol, order_id, provider_name=None: state.calls.append(("resolved", order_id, provider_name)),
    )
    provider = SimpleNamespace(name="binance", round_quantity=lambda symbol, qty: math.floor(qty * 1e4 + 1e-6) / 1e4)
    state.look = lambda orders, after=resting_sells.CHECK_INTERVAL_SEC: (
        setattr(state, "now", state.now + after), resting_sells.keep_within_lots("TAOUSDC", provider, orders))
    return state


def test_an_order_too_large_at_two_checks_is_reduced_in_place(bench):
    orders = {"745994816": _order(160.7, 7.0628), "745991506": _order(161.2, 6.2034)}
    bench.look(orders)
    assert bench.calls == []  # One check may see a sale the lot book knows nothing of yet.
    bench.look(orders, after=3.0)
    assert bench.calls == [] and bench.reads == 1  # The next pass of the worker is not the next check.
    bench.look(orders)
    # The lower price fills first and takes 7.0628 of the 11.4963 in profit; the other keeps the rest, not 6.2034.
    assert bench.calls == [("reduce", "745991506", 4.4335, "AI_intent_1_sell_taousdc", "lots_sold", "binance")]
    # A row that still shows the old quantity at the next check does not cut again, let alone cancel.
    bench.look(orders)
    assert len(bench.calls) == 1
    orders["745991506"] = _order(161.2, 4.4335)
    bench.look(orders)
    bench.look(orders)
    assert len(bench.calls) == 1


def test_a_partly_filled_order_keeps_what_it_has_sold_in_its_total(bench):
    # 23 Dec 2026: 5.5779 at 173.9; another bot had sold 1.43 of the lot of 170.8 it was sized by.
    bench.lots = [[4.1479, 170.8, "assetguardian", {}], [3.0, 175.1, "tradeall", {}]]
    orders = {"1": _order(173.9, 5.5779, executed=0.5)}
    bench.look(orders)
    bench.look(orders)
    assert [call[:3] for call in bench.calls] == [("reduce", "1", 4.6479)]


def test_a_lot_book_that_catches_up_by_the_next_check_changes_nothing(bench):
    orders = {"1": _order(160.7, 7.0628)}
    bench.lots = bench.lots[2:]  # The wallet shows a sale the history does not: the oldest lots are clipped.
    bench.look(orders)
    bench.lots = [list(lot) for lot in LOTS]
    bench.look(orders)
    bench.look(orders)
    assert bench.calls == []


@pytest.mark.parametrize("refusal", (SubmissionRefused("reduce_unsupported"), ProviderError("order amend rejected")))
def test_an_order_the_venue_does_not_reduce_is_canceled(bench, refusal):
    bench.refusal = refusal
    orders = {"1": _order(160.7, 13.0)}
    bench.look(orders)
    bench.look(orders)
    assert bench.calls == [("cancel", "1", "binance"), ("resolved", "1", "binance")]


def test_an_order_no_lot_is_left_for_is_canceled(bench):
    bench.lots = bench.lots[2:]
    orders = {"1": _order(160.7, 7.0628)}
    bench.look(orders)
    bench.look(orders)
    assert bench.calls == [("cancel", "1", "binance"), ("resolved", "1", "binance")]


def test_without_the_lot_rule_nothing_is_read_or_cut(bench):
    bench.mode = "dynamic"
    orders = {"1": _order(160.7, 13.0)}
    bench.look(orders)
    bench.look(orders)
    assert bench.calls == [] and bench.reads == 0
