"""Keep the resting SELL orders of the AI within the lots they may close.

The profit gate judges a SELL when it is placed, against the lots open then. An AI limit goes on resting for hours
(median 2 h on Binance, 5 h on Hyperliquid), and a bot that sells some of those lots meanwhile leaves the order too
large: on 23 Dec 2026 one sized by a lot of 170.8 sold 1.4 TAO of another buyer's lot of 175.1 at 173.9. Two AI
limits do the same to each other, because each was judged alone.

``monitororder.py`` hands over the AI's resting SELLs on every open-order pass. Those of the bots rest for seconds or
minutes, VExecutor watches its own exit, and manual orders are the operator's.
"""
from __future__ import annotations

import time

import order_guard
import order_retry
from botcore import extract_order_price, is_interval_due, required_float_env
from providers import order_id_context as rc
from providers.market_api import api as mkt
from providers.ohlc_utils import ProviderError
from providers.order_ohlc_utils import extract_executed_qty, extract_remaining_qty
from providers.ssot_bridge import invoke_resolve_accepted_order

CHECK_INTERVAL_SEC = required_float_env("RESTING_SELL_CHECK_SEC")
_checks: dict[str, tuple[float, set]] = {}  # symbol -> (time of the last check, the orders too large at it)


def keep_within_lots(symbol: str, provider, orders: dict) -> None:
    """Cut each of ``orders`` (order id -> open-order row) that the lots do not cover (``order_guard.resting_sell_cover``)
    at two checks in a row; read errors propagate, and nothing is cut."""
    now = time.time()
    last_ts, too_large_before = _checks.get(symbol, (0.0, set()))
    if not is_interval_due(now, last_ts, CHECK_INTERVAL_SEC):
        return
    if order_guard.get_profit_guard_mode_cfg(provider.name, "SELL") != "lots":
        return
    sells = [(oid, extract_order_price(order), extract_remaining_qty(order)) for oid, order in orders.items()]
    covered = order_guard.resting_sell_cover(
        order_guard.lot_book(provider, symbol, "SELL"), sells, order_guard.get_margin_cfg(provider.name), rc.AI_OWNER
    )
    too_large = {oid for oid, _px, qty in sells if qty - covered[oid] > qty * order_guard.LOT_DUST_RATIO}
    cut = too_large & too_large_before
    _checks[symbol] = (now, too_large - cut)  # A cut order is judged anew: its row may still show the old quantity.
    for oid in cut:
        _cut(symbol, provider, oid, orders[oid], covered[oid])


def _cut(symbol: str, provider, order_id: str, order: dict, covered_qty: float) -> None:
    """Reduce the order to ``covered_qty`` in place. Where the venue cannot, or no lot is left for it, cancel it: the AI
    places what it still wants in its next cycle, sized by the lots of that moment."""
    executed = extract_executed_qty(order)
    total = provider.round_quantity(symbol, executed + covered_qty)
    print(
        f"[{symbol}] resting AI SELL {order_id} at {extract_order_price(order)} is larger than the lots it may close: "
        f"qty {extract_remaining_qty(order)} -> {covered_qty:.8g}"
    )
    if total > executed:
        try:
            mkt.reduce_order(
                symbol, order_id, total, client_order_id=rc.extract_client_order_id(order), reason="lots_sold",
                provider_name=provider.name,
            )
            return
        except ProviderError as exc:
            print(f"[{symbol}] order {order_id} cannot be reduced ({exc}); canceling it")
    mkt.cancel_order(symbol, order_id, provider_name=provider.name)
    invoke_resolve_accepted_order(order_retry.resolve_accepted_order, symbol, order_id, provider_name=provider.name)
