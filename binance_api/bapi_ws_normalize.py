"""Pure normalization of Binance WebSocket executionReport events into Order/Trade rows."""
from __future__ import annotations

import builtins
import math
from typing import Any

from botcore import (
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    exact_nonneg_int,
    exact_pos_int,
    extract_order_price,
    extract_order_side,
    extract_timestamp_ms,
    resolve_now_ms,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from providers.order_id_context import extract_client_order_id


def _is_positive_finite(val: Any) -> bool:
    return safe_pos_float(val, default=None) is not None


def _strip_int_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    if s.endswith(".0") and s[:-2].lstrip("+-").isdigit():
        s = s[:-2]
    if s.startswith("+") and s[1:].isdigit():
        s = s[1:]
    return s


def _normalize_ws_order_id(raw_id: Any, *, strict_float: bool = False) -> int | str | None:
    if isinstance(raw_id, bool):
        if strict_float:
            raise ValueError("boolean Binance order ID")
        return None
    if isinstance(raw_id, (int, float)):
        iv = exact_pos_int(raw_id, default=None)
        if iv is None and strict_float and isinstance(raw_id, float):
            f = safe_float(raw_id, default=None)
            if f is None or not f.is_integer():
                raise ValueError("non-integer Binance order ID")
        return iv
    return clean_order_id(raw_id) if isinstance(raw_id, str) else None


def _derive_ws_quote_fill_price(event: dict[str, Any], last_quantity: float) -> float:
    if last_quantity <= 0:
        return 0.0
    last_quote = safe_pos_float(event.get("Y"), default=0.0)
    if last_quote > 0:
        return last_quote / last_quantity
    cum_quote = safe_pos_float(event.get("Z"), default=0.0)
    cum_qty = safe_pos_float(event.get("z"), default=last_quantity)
    if cum_quote > 0 and cum_qty > 0:
        return cum_quote / cum_qty
    return 0.0


def parse_order_execution_report(
    event: dict[str, Any],
    *,
    now_ms: int | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Normalize a Binance ``executionReport`` fill into ``(symbol, order_item)``.

    Returns ``None`` when the report is not a fill (e.g. ``NEW`` or ``CANCELED``
    without execution) or when required fields are malformed.
    """
    if not isinstance(event, dict) or (symbol := clean_upper_scalar(event.get("s"))) is None:
        return None

    # Cache only executed orders, matching get_filled_orders. NEW or terminal orders
    # without fills are not transactions and would pollute the profit guard with zero prices.
    if (
        event.get("x") != "TRADE"
        or event.get("X") not in ("FILLED", "PARTIALLY_FILLED")
    ):
        return None

    try:
        raw_t = event.get("t")
        raw_i = event.get("i")
        raw_s = event.get("S")
        if isinstance(raw_t, bool) or isinstance(raw_i, bool) or isinstance(raw_s, bool):
            raise ValueError("boolean Binance trade/order ID or side")
        raw_i = _normalize_ws_order_id(raw_i, strict_float=True)
        if raw_i is None:
            raise ValueError("missing or invalid Binance order ID")
        norm_t = _strip_int_str(raw_t) if isinstance(raw_t, str) else raw_t
        fill_id = exact_nonneg_int(norm_t, default=None)
        if fill_id is None:
            raise ValueError("missing or non-integer Binance trade ID")
        side = extract_order_side(event)
        last_quantity = safe_pos_float(event.get("l"), default=0.0)
        if last_quantity <= 0 and event.get("X") == "FILLED":
            last_quantity = (
                safe_pos_float(event.get("z"), default=None)
                or safe_pos_float(event.get("q"), default=0.0)
            )
        last_price = extract_order_price(event, default=0.0)
        if last_price <= 0 and last_quantity > 0:
            last_price = _derive_ws_quote_fill_price(event, last_quantity)
        fallback_ms = resolve_now_ms(now_ms)
        ts_ms = extract_timestamp_ms(event, default=None)
        if ts_ms is None or ts_ms <= 0:
            ts_ms = fallback_ms
        order_item: dict[str, Any] = {
            "orderId": raw_i,
            # Store one immutable fill. A cumulative Z/z aggregate cannot name all
            # constituent fill IDs after reconnect, so REST backfill could count the
            # older fills twice. L/l plus t is exactly deduplicable across both paths.
            "price": last_price,
            "quantity": last_quantity,
            "timestamp": math.trunc(ts_ms),
            "side": side,
            "status": event.get("X"),
            "symbol": symbol,
            "eventType": event.get("x"),
            "_fillId": str(fill_id),
        }
        cid = extract_client_order_id(event, default="") or clean_order_id(event.get("c"))
        if cid:
            order_item["clientOrderId"] = cid
        order_type = clean_upper_scalar(event.get("o"))
        if order_type:
            order_item["type"] = order_type
        raw_fee = safe_nonneg_float(event.get("n"), default=None)
        if raw_fee is not None:
            order_item["fee"] = raw_fee
        fee_asset = clean_upper_scalar(event.get("N"))
        if fee_asset:
            order_item["feeAsset"] = fee_asset
        return symbol, order_item
    except (TypeError, ValueError, OverflowError) as exc:
        builtins.print(
            f"[cacheManager][WS] rejected malformed order report: {exc}"
        )
        return None


_OPEN_ORDER_ACTIVE_STATUSES = frozenset({"NEW", "PARTIALLY_FILLED"})
_OPEN_ORDER_REMOVE_STATUSES = frozenset({
    "FILLED",
    "CANCELED",
    "CANCELLED",
    "EXPIRED",
    "EXPIRED_IN_MATCH",
    "REJECTED",
    "REPLACED",
})


def parse_open_order_execution_report(
    event: dict[str, Any],
    *,
    now_ms: int | None = None,
) -> tuple[str, str, dict[str, Any]] | None:
    """Normalize a Binance ``executionReport`` into ``(symbol, action, order_item)`` for ``CacheOrderOpenManager``.

    ``action`` is ``'upsert'`` for live resting orders (``NEW`` / ``PARTIALLY_FILLED``)
    and ``'remove'`` for terminal statuses (``FILLED``, ``CANCELED``, ``EXPIRED``, ``REJECTED``).
    """
    if not isinstance(event, dict) or (symbol := clean_upper_scalar(event.get("s"))) is None:
        return None
    status_u = clean_upper_scalar(event.get("X")) or ""
    if status_u not in _OPEN_ORDER_ACTIVE_STATUSES and status_u not in _OPEN_ORDER_REMOVE_STATUSES:
        return None
    try:
        raw_i = _normalize_ws_order_id(event.get("i"), strict_float=True)
        if raw_i is None:
            return None
        oid_str = str(raw_i)
        if status_u in _OPEN_ORDER_REMOVE_STATUSES:
            return symbol, "remove", {"orderId": oid_str, "status": status_u}
        side = extract_order_side(event)
        if side not in ("BUY", "SELL"):
            return None
        orig_qty = safe_pos_float(event.get("q"), default=None)
        if orig_qty is None:
            return None
        exec_qty = safe_nonneg_float(event.get("z"), default=0.0) or 0.0
        price = safe_nonneg_float(event.get("p"), default=None)
        if price is None:
            price = safe_nonneg_float(extract_order_price(event, default=0.0), default=0.0) or 0.0
        ts_ms = (
            extract_timestamp_ms({"time": event.get("O")}, default=None)
            or extract_timestamp_ms(event, default=None)
            or resolve_now_ms(now_ms)
        )
        open_item: dict[str, Any] = {
            "orderId": oid_str,
            "side": side,
            "type": clean_upper_scalar(event.get("o")) or "LIMIT",
            "price": price,
            "origQty": orig_qty,
            "executedQty": min(exec_qty, orig_qty),
            "status": status_u,
            "timestamp": math.trunc(ts_ms),
        }
        cid = extract_client_order_id(event, default="") or clean_order_id(event.get("c"))
        if cid:
            open_item["clientOrderId"] = cid
        return symbol, "upsert", open_item
    except (TypeError, ValueError, OverflowError):
        return None


def parse_ended_order_execution_report(event: dict[str, Any]) -> dict[str, Any] | None:
    """Return the Order Ledger fields of an order that ended on Binance without a full fill, else ``None``.

    Full fills are left out: the ledger settles them from the filled-order cache, which also knows the fee.
    On a cancel Binance puts the id of the cancel request in ``c`` and the id of the order itself in ``C``.
    """
    status = clean_upper_scalar(event.get("X"))
    if status == "FILLED" or status not in _OPEN_ORDER_REMOVE_STATUSES:
        return None
    symbol, order_id = clean_upper_scalar(event.get("s")), exact_pos_int(event.get("i"), default=None)
    if symbol is None or order_id is None:
        return None
    filled_qty = safe_pos_float(event.get("z"), default=None)
    filled_quote = safe_pos_float(event.get("Z"), default=None)
    return {
        "symbol": symbol,
        "vid": order_id,
        "cid": clean_order_id(event.get("C")) or clean_order_id(event.get("c")),
        "side": extract_order_side(event),
        "order_type": event.get("o"),
        "qty": event.get("q"),
        "px": event.get("p"),
        "fq": filled_qty,
        "avg_px": filled_quote / filled_qty if filled_quote and filled_qty else None,
        "vst": status,
    }


def parse_trade_execution_report(
    event: dict[str, Any],
    *,
    now_ms: int | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Normalize a Binance ``executionReport`` fill into ``(symbol, trade_item)``.

    Returns ``None`` when the report is not a trade fill or when required fields
    are invalid.
    """
    if (
        not isinstance(event, dict)
        or event.get("x") != "TRADE"
        or (symbol := clean_upper_scalar(event.get("s"))) is None
    ):
        return None

    side = extract_order_side(event)
    if side not in ("BUY", "SELL"):
        builtins.print("[cacheManager][WS] rejected Trade report with invalid side")
        return None
    raw_trade_id = event.get("t")
    raw_order_id = event.get("i")
    id_err: str | None = None
    if isinstance(raw_trade_id, bool) or isinstance(raw_order_id, bool):
        id_err = "boolean ID"
    elif isinstance(raw_trade_id, (int, float)):
        raw_trade_id = exact_nonneg_int(raw_trade_id, default=None)
        if raw_trade_id is None:
            id_err = "invalid numeric trade ID"
    elif isinstance(raw_trade_id, str):
        raw_trade_id = _strip_int_str(raw_trade_id)
        if raw_trade_id is not None:
            num_tid = safe_float(raw_trade_id, default=None)
            if (
                raw_trade_id.startswith("-")
                or clean_scalar_str(raw_trade_id) is None
                or (num_tid is not None and (num_tid < 0 or not num_tid.is_integer()))
            ):
                id_err = "invalid trade ID"
    elif raw_trade_id is not None:
        id_err = "non-scalar trade ID"
    if id_err is None:
        raw_order_id = _normalize_ws_order_id(raw_order_id, strict_float=False)
        if raw_trade_id is None and raw_order_id is None:
            id_err = "missing trade and order ID"
    if id_err is not None:
        builtins.print(f"[cacheManager][WS] rejected Trade report with {id_err}")
        return None
    ts_ms = extract_timestamp_ms(event)
    if ts_ms is None or ts_ms <= 0:
        ts_ms = resolve_now_ms(now_ms)
    trade_id = str(
        raw_trade_id if raw_trade_id is not None
        else f"{raw_order_id}-{math.trunc(ts_ms)}"
    )
    raw_price = event.get("L")
    if not _is_positive_finite(raw_price):
        raw_price = event.get("p")
    raw_qty = event.get("l")
    if not _is_positive_finite(raw_qty) and event.get("X") in (None, "FILLED"):
        raw_z = event.get("z")
        raw_qty = raw_z if _is_positive_finite(raw_z) else event.get("q")
    if not _is_positive_finite(raw_price):
        extracted_px = extract_order_price(event, default=0.0)
        if _is_positive_finite(extracted_px):
            raw_price = str(extracted_px)
        elif (qty_f := safe_pos_float(raw_qty, default=None)) is not None:
            derived_px = _derive_ws_quote_fill_price(event, qty_f)
            if derived_px > 0:
                raw_price = str(derived_px)
    trade_item: dict[str, Any] = {
        "symbol": symbol,
        "id": trade_id,
        "orderId": raw_order_id,
        "price": raw_price,
        "qty": raw_qty,
        "time": math.trunc(ts_ms),
        "isBuyer": side == "BUY",
    }
    raw_n = event.get("n")
    if safe_nonneg_float(raw_n, default=None) is not None:
        trade_item["commission"] = str(raw_n).strip()
    raw_N = event.get("N")
    if isinstance(raw_N, str) and raw_N.strip():
        trade_item["commissionAsset"] = raw_N.strip()
    cid = extract_client_order_id(event, default="") or clean_order_id(event.get("c"))
    if cid:
        trade_item["clientOrderId"] = cid
    return symbol, trade_item


def parse_outbound_account_position(
    event: dict[str, Any],
    *,
    now_ms: int | None = None,
) -> tuple[dict[str, dict[str, Any]], float] | None:
    """Normalize a Binance ``outboundAccountPosition`` event into ``(balances_by_asset, event_ts_sec)``."""
    if not isinstance(event, dict):
        return None
    raw_b = event.get("B")
    if not isinstance(raw_b, list) or not raw_b:
        return None
    ts_ms = (
        extract_timestamp_ms({"time": event.get("u")}, default=None)
        or extract_timestamp_ms(event, default=None)
        or resolve_now_ms(now_ms)
    )
    ev_ts_s = round(ts_ms / 1000.0, 3)
    updates: dict[str, dict[str, Any]] = {}
    for row in raw_b:
        if not isinstance(row, dict):
            continue
        asset = clean_upper_scalar(row.get("a"))
        if not asset:
            continue
        free_v = safe_nonneg_float(row.get("f"), default=None)
        if free_v is None:
            continue
        locked_v = safe_nonneg_float(row.get("l"), default=0.0)
        updates[asset] = {
            "free": round(free_v, 8),
            "locked": round(locked_v if locked_v is not None else 0.0, 8),
            "ts": ev_ts_s,
        }
    return (updates, ev_ts_s) if updates else None
