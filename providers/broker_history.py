"""Stateless equity broker order-history matching, fill aggregation, and normalization utilities."""

import math
from typing import Any, Mapping, Optional

from botcore import (
    _pos_abs_float,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_id,
    extract_order_side,
    extract_timestamp_ms,
    first_pos_float,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)
from .order_status_ssot import TERMINAL_BROKER_HISTORY_STATUSES


def extract_broker_order_ticker(raw: Any) -> str:
    """Extract ticker string from a flat or nested ``{'instrument': {'ticker': ...}}`` broker order."""
    if not isinstance(raw, Mapping):
        return ""
    inst = raw.get("instrument")
    inst_ticker = inst.get("ticker") if isinstance(inst, Mapping) else None
    return clean_scalar_str(raw.get("ticker")) or clean_scalar_str(inst_ticker) or ""


def extract_broker_signed_qty_and_side(order: Any) -> tuple[float, str]:
    """Extract signed order quantity and canonical side (``'BUY'``/``'SELL'``) from a broker order dict."""
    if not isinstance(order, Mapping):
        return 0.0, "BUY"
    raw_qty = 0.0
    for key in ("orderedQuantity", "quantity", "filledQuantity"):
        val = safe_float(order.get(key), default=None)
        if val is not None and val != 0.0:
            raw_qty = val
            break
    order_dict = order if isinstance(order, dict) else dict(order)
    side = extract_order_side(order_dict) or ("SELL" if raw_qty < 0.0 else "BUY")
    return raw_qty, side


def iter_broker_history_order_fills(items: Any):
    """Yield ``(order_id_str, order_dict, fill_obj)`` from broker order-history items."""
    if not isinstance(items, (list, tuple)):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        order = item.get("order") if isinstance(item.get("order"), dict) else item
        if isinstance(order, dict) and (oid := extract_order_id(order)):
            yield str(oid), order, item.get("fill")


def extract_broker_history_matches(items: Any, target_oid: str) -> list[tuple[dict, Optional[dict]]]:
    """Return ``[(order, fill), ...]`` entries matching ``target_oid`` from broker order-history items."""
    clean_target = clean_order_id(target_oid)
    if not clean_target:
        return []
    return [
        (order, fill)
        for oid, order, fill in iter_broker_history_order_fills(items)
        if oid == clean_target
    ]


def aggregate_broker_history_fills(matches: list[tuple[dict, Optional[dict]]]) -> dict:
    """Aggregate one or more ``(order, fill)`` matches into a single enriched broker order dictionary."""
    if (
        not isinstance(matches, (list, tuple))
        or not matches
        or not isinstance(matches[0], (list, tuple))
        or not matches[0]
        or not isinstance(matches[0][0], Mapping)
    ):
        return {}
    result = dict(matches[0][0])
    total_qty = total_cost = total_fee = priced_qty = 0.0
    fee_currencies = set()
    latest_fill_ts_ms: Optional[int] = None
    seen_fill_ids: set[str] = set()
    for entry in matches:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        order, fill = entry[0], entry[1]
        cand_ts = extract_timestamp_ms(fill, default=None) or extract_timestamp_ms(order, default=None)
        if cand_ts is not None and (latest_fill_ts_ms is None or cand_ts > latest_fill_ts_ms):
            latest_fill_ts_ms = cand_ts
        if not isinstance(fill, dict):
            continue
        fill_id = extract_order_id(fill)
        if fill_id is not None:
            if fill_id in seen_fill_ids:
                continue
            seen_fill_ids.add(fill_id)
        qf = safe_float(fill.get("quantity"), default=None)
        pf = safe_nonneg_float(fill.get("price"), default=None)
        if qf is None or pf is None:
            continue
        qty = abs(qf)
        price = pf
        total_qty += qty
        if price > 0.0 and qty > 0.0:
            total_cost += qty * price
            priced_qty += qty
        inst_obj = order.get("instrument") if isinstance(order, dict) and isinstance(order.get("instrument"), dict) else {}
        inst_currency = (
            clean_upper_scalar(inst_obj.get("currency"))
            or (clean_upper_scalar(order.get("currency")) if isinstance(order, dict) else None)
            or ""
        )
        wallet = fill.get("walletImpact")
        wallet_cur = clean_upper_scalar(wallet.get("currency")) if isinstance(wallet, dict) else None
        fx_rate = safe_pos_float(wallet.get("fxRate"), default=None) if isinstance(wallet, dict) else None
        if fx_rate is None and wallet_cur and wallet_cur != inst_currency and qty * price > 0.0:
            # No fxRate on the fill: the rate its own netValue implies (within the 0.15% conversion fee).
            net_value = abs(safe_float(wallet.get("netValue"), default=0.0))
            fx_rate = qty * price / net_value if net_value > 0.0 else None
        taxes = wallet.get("taxes") if isinstance(wallet, dict) else []
        for tax in taxes or []:
            if not isinstance(tax, dict):
                continue
            tqf = safe_float(tax.get("quantity"), default=None)
            if tqf is None:
                continue
            tax_amt = abs(tqf)
            if tax_amt <= 0.0:
                continue
            currency = clean_upper_scalar(tax.get("currency")) or ""
            if (
                inst_currency
                and currency
                and currency != inst_currency
                and fx_rate is not None
                and (not wallet_cur or currency == wallet_cur)
            ):
                # Convert wallet-currency FX fee (e.g. RON) into execution quote currency (e.g. USD)
                # using T212's walletImpact.fxRate (execution currency per 1 wallet unit).
                tax_amt = tax_amt * fx_rate
                currency = inst_currency
            total_fee += tax_amt
            if currency:
                fee_currencies.add(currency)
    if total_qty > 0:
        result["filledQuantity"] = total_qty
        result["filledValue"] = total_cost
        if priced_qty > 0:
            result["fillPrice"] = total_cost / priced_qty
    if total_fee > 0 or result.get("fee") is None:
        result["fee"] = total_fee
    if fee_currencies:
        result["_feeCurrencies"] = sorted(fee_currencies)
    if latest_fill_ts_ms is not None:
        result["_timestamp_ms"] = latest_fill_ts_ms
    return result


def normalize_broker_history_items(items: Any) -> dict[str, list[dict]]:
    """Group terminal broker order-history items with executed quantity by ticker and orderId."""
    grouped: dict[str, list[tuple[dict, Optional[dict]]]] = {}
    for oid, order, fill in iter_broker_history_order_fills(items):
        if (clean_upper_scalar(order.get("status")) or "") in TERMINAL_BROKER_HISTORY_STATUSES:
            grouped.setdefault(oid, []).append((order, fill if isinstance(fill, dict) else None))
    by_symbol: dict[str, list[dict]] = {}
    for oid, matches in grouped.items():
        enriched = aggregate_broker_history_fills(matches)
        status_u = clean_upper_scalar(enriched.get("status")) or "FILLED"
        ticker = extract_broker_order_ticker(enriched).upper()
        if not ticker:
            continue
        raw_qty = 0.0
        for q_key in ("orderedQuantity", "quantity"):
            q_cand = safe_float(enriched.get(q_key), default=None)
            if q_cand is not None and q_cand != 0.0:
                raw_qty = q_cand
                break
        sign_qty = raw_qty
        if sign_qty == 0.0:
            for orig_ord, orig_fill in matches:
                for cand_raw in (
                    orig_ord.get("filledQuantity") if isinstance(orig_ord, dict) else None,
                    orig_fill.get("quantity") if isinstance(orig_fill, dict) else None,
                ):
                    cand_q = safe_float(cand_raw, default=None)
                    if cand_q is not None and cand_q != 0.0:
                        sign_qty = cand_q
                        break
                if sign_qty != 0.0:
                    break
        side = extract_order_side(enriched) or ("SELL" if sign_qty < 0 else "BUY")
        exec_qty = first_pos_float(
            _pos_abs_float(enriched.get("filledQuantity")),
            _pos_abs_float(enriched.get("executedQty")),
        )
        qty = first_pos_float(exec_qty, abs(raw_qty)) if status_u == "FILLED" else exec_qty
        filled_val = _pos_abs_float(enriched.get("filledValue"))
        derived_px = (filled_val / qty) if (filled_val is not None and qty is not None and qty > 0.0) else None
        px = first_pos_float(
            _pos_abs_float(enriched.get("fillPrice")),
            _pos_abs_float(enriched.get("averagePrice")),
            derived_px,
            _pos_abs_float(enriched.get("limitPrice")),
        )
        ts_ms = enriched.get("_timestamp_ms")
        if qty is None or px is None or ts_ms is None:
            continue
        cost = safe_pos_float(filled_val, default=px * qty) or (px * qty)
        fee = safe_nonneg_float(enriched.get("fee"), default=0.0) or 0.0
        inst_obj = enriched.get("instrument") if isinstance(enriched.get("instrument"), dict) else {}
        raw_fc = enriched.get("_feeCurrencies") if isinstance(enriched.get("_feeCurrencies"), list) else []
        fee_asset = (
            clean_upper_scalar(raw_fc[0])
            if len(raw_fc) == 1
            else (clean_upper_scalar(inst_obj.get("currency")) or clean_upper_scalar(enriched.get("currency")))
        )
        row_out: dict[str, Any] = {
            "symbol": ticker,
            "orderId": str(oid),
            "side": side,
            "type": clean_upper_scalar(enriched.get("type")) or "MARKET",
            "price": round(px, 6),
            "qty": round(qty, 6),
            "executedQty": round(qty, 6),
            "cummulativeQuoteQty": round(cost, 4),
            "fee": round(fee, 6),
            "timestamp": math.trunc(ts_ms),
            "time": math.trunc(ts_ms),
            "status": status_u,
        }
        if fee_asset:
            row_out["feeAsset"] = fee_asset
        by_symbol.setdefault(ticker, []).append(row_out)
    for sym_list in by_symbol.values():
        sym_list.sort(key=lambda r: (r.get("timestamp") or 0, str(r.get("orderId") or "")))
    return by_symbol


__all__ = [
    "aggregate_broker_history_fills",
    "extract_broker_history_matches",
    "extract_broker_order_ticker",
    "extract_broker_signed_qty_and_side",
    "iter_broker_history_order_fills",
    "normalize_broker_history_items",
]
