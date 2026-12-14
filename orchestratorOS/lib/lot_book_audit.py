"""Daily read-only check of the lot ownership rule on the live books (owner, 14 Dec 2026).

A sale may close only lots it is in profit against, and only a lot's own buyer sells it lower
(docs/GUARDS_AND_BRAKES_ARCHITECTURE.md, "Who sells at a loss"). The profit gate enforces that before each
order. This looks back from the fills, on the lot book the gate reads (``Instrument.open_lots``): the sales
since a moment that closed another owner's lot without clearing the venue margin, and per instrument what the
wallet holds beyond the book (no lot, so the gate judges no sale of it). The daily technical run
(``auto_technical_repair``) puts the one-line result in its notification. Nothing is placed or written.

A closing whose seller and lot owner are both unattributed (a venue that hides the client id) is not judged.
"""
from __future__ import annotations

import time
from typing import Any, Iterable

import order_guard
from botcore import extract_order_price, extract_timestamp_s, profit_diff_pct
from providers import order_id_context
from providers.intent_state import collect_known_ai_order_ids

_SHOWN_BREACHES = 3  # the notification names the first few; the count says how many there are


def audit_lot_books(instruments: Iterable[Any], intents: Any, since_ts: float) -> dict:
    """``{"books": [...], "breaches": [...]}`` over the instruments whose SELL reference is lot by lot.

    A book is ``{"symbol", "venue", "book_qty", "held_qty"}`` (``error`` in place of the quantities when it
    cannot be read). A breach is a closing since ``since_ts`` of another owner's lot under the venue margin:
    ``{"ts", "symbol", "venue", "seller", "qty", "price", "lot_price", "lot_owner"}``.
    """
    books, breaches = [], []
    for inst in instruments:
        venue, symbol = inst.provider_name, inst.symbol
        if order_guard.get_profit_guard_mode_cfg(venue, "SELL") != "lots":
            continue
        closings: list = []
        try:
            lots = inst.open_lots("SELL", collect_known_ai_order_ids(intents, venue=venue, symbol=symbol), closings)
            held = inst.held_base_qty()
        except Exception as exc:  # noqa: BLE001 -- one unreadable book must not hide the others.
            books.append({"symbol": symbol, "venue": venue, "error": f"{type(exc).__name__}: {exc}"[:160]})
            continue
        books.append({
            "symbol": symbol, "venue": venue, "book_qty": sum(lot[0] for lot in lots),
            "held_qty": None if held is None else held[0] + held[1],
        })
        margin = order_guard.get_margin_cfg(venue)
        for sale, (lot_qty, lot_px, lot_owner, _lot_fill), qty in closings:
            seller, px = order_id_context.fill_owner(sale), extract_order_price(sale, default=0.0)
            ts = extract_timestamp_s(sale, default=0.0) or 0.0
            if ts < since_ts or seller == lot_owner or qty <= lot_qty * order_guard.LOT_DUST_RATIO:
                continue
            if order_id_context.is_unresolved_order_owner(seller) and order_id_context.is_unresolved_order_owner(lot_owner):
                continue
            if profit_diff_pct("SELL", px, lot_px) < margin:
                breaches.append({
                    "ts": ts, "symbol": symbol, "venue": venue, "seller": seller, "qty": qty, "price": px,
                    "lot_price": lot_px, "lot_owner": lot_owner,
                })
    return {"books": books, "breaches": breaches}


def format_lot_audit(audit: dict) -> str:
    """The audit in one line: the breaches, or OK, then the inventory without a lot and the unreadable books."""
    books, breaches = audit["books"], audit["breaches"]
    if breaches:
        shown = "; ".join(
            f"{b['seller']} sold {b['qty']:.6g} {b['symbol']} at {b['price']:.6g} from the {b['lot_owner']} lot at "
            f"{b['lot_price']:.6g} ({time.strftime('%d %b %H:%M', time.gmtime(b['ts']))} UTC)"
            for b in breaches[:_SHOWN_BREACHES]
        )
        more = f"; +{len(breaches) - _SHOWN_BREACHES} more" if len(breaches) > _SHOWN_BREACHES else ""
        line = f"{len(breaches)} sale(s) closed another owner's lot under the margin: {shown}{more}"
    else:
        line = f"OK, no sale closed another owner's lot under the margin (books read: {len(books)})"
    unbooked = [
        f"{b['symbol']} {b['held_qty'] - b['book_qty']:.6g}"
        for b in books
        if b.get("held_qty") and b["held_qty"] - b["book_qty"] > b["held_qty"] * order_guard.LOT_DUST_RATIO
    ]
    unreadable = [f"{b['symbol']}@{b['venue']}" for b in books if "error" in b]
    return (
        line
        + (f"; held without a lot: {', '.join(unbooked)}" if unbooked else "")
        + (f"; unreadable: {', '.join(unreadable)}" if unreadable else "")
    )
