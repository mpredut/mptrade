"""Stateless order-lot accounting (FIFO/LIFO), venue DCA cycle state parsing, and position cost-basis reconciliation evaluators."""
from __future__ import annotations

from abc import ABC
import math
import time as _time
from typing import Any, Callable, Dict, List, Optional, Sequence

from cachepaths import (
    cache_symbol_variants,
    compatible_quote_suffixes,
    ensure_equity_suffix,
    filter_asset_class_variants,
    is_equity_venue,
    is_equity_venue_or_suffix,
    normalize_venue_name,
    uses_cycle_state_files,
)
from botcore import (
    _parse_bool_flag,
    coerce_dict_maps,
    extract_order_id,
    extract_order_price,
    extract_order_side,
    extract_timestamp_ms,
    first_pos_float,
    fmt_signed,
    normalize_timestamp_ms,
    resolve_now_ts,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    safe_pos_int,
    _prices_diverged,
)
from intelligence.sentiment.evaluators.price_series_evaluator import (
    pct_delta,
    round_opt_px,
    TelemetryEvaluatorFactory,
    TelemetryEvaluatorInterface,
)
from intelligence.sentiment.evaluators.tca_risk_evaluator import (
    resolve_symbol_price,
    resolve_venue_fee_and_limits,
)
from instrument_registry import casefold_get, resolve_symbol_identity
from providers.ai_survival_guard import format_signed_usd
from providers.base import MarketDataProvider
from providers.order_id_context import (
    format_actor_tag,
    resolve_order_origin,
)
from providers.order_ohlc_utils import (
    _EXEC_QTY_KEYS,
    aggregate_fills_by_order_id,
    extract_executed_qty,
    extract_orig_qty,
)
from providers.order_status_ssot import (
    NON_FILL_ORDER_STATUSES,
    is_non_fill_order_status,
)
from providers.intent_state import (
    extract_intent_order_type,
    extract_intent_primary_order_id,
    extract_intent_side,
    extract_intent_timestamp_s,
    symbols_match_intent_scope_and_quote,
)


def _clear_pos_pair(d: Dict[str, Any], k1: str = "pos_peak", k2: str = "dd_from_peak_pct") -> None:
    for k in (k1, k2):
        d.pop(k, None)


def set_pos_anchor(
    pos: Dict[str, Any], px_key: str, pct_key: str, anchor_val: Any, cur_px: float, *, overwrite: bool = True,
) -> None:
    """Attach a cost/buy/sell/peak price anchor and its percentage delta to a position dict."""
    a_f = safe_pos_float(anchor_val, default=0.0) or 0.0
    if a_f <= 0 or (not overwrite and pos.get(px_key) is not None):
        return
    if px_key == "trailing_peak" and cur_px > a_f:
        a_f = cur_px
    pos[px_key] = round(a_f, 6)
    if cur_px > 0:
        pos[pct_key] = pct_delta(cur_px, a_f)


def reset_flat_cycle_state(
    cyc: Dict[str, Any],
    *,
    qty: float = 0.0,
    clear_peak: bool = True,
) -> None:
    """Transition a venue DCA cycle dict to canonical flat state."""
    cyc.update({
        "qty": round(max(0.0, qty), 6),
        "cost_usd": 0.0,
        "avg_cost_px": None,
        "dd_pct": None,
        "pnl_vs_avg_pct": None,
    })
    if clear_peak:
        _clear_pos_pair(cyc)


def _sync_cycle_wallet_qty_and_avg(
    cyc: Dict[str, Any],
    *,
    qty: float,
    avg_px: Optional[float],
    spot_px: float,
    avg_dec: int,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> None:
    """Update a venue cycle dict's `qty`, `cost_usd`, `avg_cost_px`, and `dd_pct`/`pnl_vs_avg_pct` in-place."""
    if qty <= 0.0:
        reset_flat_cycle_state(cyc, qty=0.0, clear_peak=False)
        return
    avg_r = round(avg_px, avg_dec) if avg_px and avg_px > 0 else None
    dir_sign = -1.0 if str(cyc.get("direction") or "").strip().upper() == "SHORT" else 1.0
    dd_v = (round(dir_sign * ((spot_px - avg_r) / avg_r) * 100.0, 2) + 0.0) if (spot_px > 0 and avg_r and avg_r > 0) else None
    cyc.update({
        "qty": round(qty, 6),
        "cost_usd": round(qty * avg_r, 2) if avg_r else 0.0,
        "avg_cost_px": avg_r,
        "dd_pct": dd_v,
        "pnl_vs_avg_pct": dd_v,
        **(extra_fields or {}),
    })


def apply_cycle_fallback_to_recent_fills(
    venue: Optional[str],
    cyc: Dict[str, Any],
    cyc_has_open_qty: bool,
    fills: Optional[Dict[str, Any]],
    *,
    can_create: bool = True,
    enrich_all_venues: bool = False,
    cyc_lb_ts: Optional[int] = None,
    cyc_ls_ts: Optional[int] = None,
    symbol: str = "",
) -> Optional[Dict[str, Any]]:
    """Synthesize or enrich a recent-fills dict from `.state_*.json` cycle anchors."""
    is_eq_v = is_equity_venue(venue)
    is_sell_only_tok = bool(
        symbol
        and venue
        and MarketDataProvider.supports_tokenized_assets(venue)
        and resolve_symbol_identity(symbol, venue=venue).is_tokenized_equity
    )
    is_manual_buy = bool(
        is_sell_only_tok
        or (_parse_bool_flag(cyc.get("_adopted"), False) and safe_nonneg_int(cyc.get("dca_buys"), default=0) == 0)
    )
    buy_actor = "MANUAL" if is_manual_buy else "BOT"
    cyc_avg = first_pos_float(cyc.get("avg_cost_px"), cyc.get("entry_price"), default=0.0) or 0.0
    cyc_lb = first_pos_float(cyc.get("last_buy_price"), cyc.get("entry_price"))
    cyc_ls = safe_pos_float(cyc.get("last_sell_price"), default=None)
    eff_ls_ts = cyc_ls_ts if cyc_ls_ts is not None else normalize_timestamp_ms(cyc.get("_last_sell_ts_ms"), default=None)
    eff_lb_ts = cyc_lb_ts if cyc_lb_ts is not None else normalize_timestamp_ms(cyc.get("_entry_ts_ms"), default=None)
    created_ro = False
    if (
        not isinstance(fills, dict)
        and can_create
        and (cyc_lb is not None or cyc_ls is not None or cyc_avg > 0)
    ):
        init_side = "BUY" if cyc_has_open_qty else ("SELL" if cyc_ls is not None else "BUY")
        init_actor = buy_actor if init_side == "BUY" else "BOT"
        fills = {
            "venue": venue,
            "last_action_side": init_side,
            "last_action_actor": init_actor,
            "last_action_actor_tag": init_actor,
            "last_buy": None,
            "last_sell": None,
            "active_avg_buy_px": None,
            "recent_buys": [],
        }
        created_ro = True
    if isinstance(fills, dict):
        if created_ro and venue:
            fills.setdefault("venue", venue)
        if cyc_avg > 0 and cyc_has_open_qty and (
            is_eq_v or created_ro or (enrich_all_venues and fills.get("active_avg_buy_px") is None)
        ):
            if (
                is_eq_v
                and not created_ro
                and fills.get("tactical_avg_buy_px") is None
                and (prev_act_avg := safe_pos_float(fills.get("active_avg_buy_px"), default=None)) is not None
                and abs(prev_act_avg - cyc_avg) / max(cyc_avg, 1e-9) >= 0.002
            ):
                fills["tactical_avg_buy_px"] = round(prev_act_avg, 6)
            fills["active_avg_buy_px"] = round(cyc_avg, 6)
        if (is_eq_v or created_ro or enrich_all_venues) and fills.get("last_buy") is None and cyc_lb is not None:
            lb_d: Dict[str, Any] = {"price": cyc_lb, "actor": buy_actor, "actor_tag": buy_actor}
            if eff_lb_ts is not None:
                lb_d["ts_ms"] = eff_lb_ts
            if enrich_all_venues or not fills.get("recent_buys"):
                lb_d["qty"] = cyc.get("qty") if not cyc.get("dca_buys") and cyc_has_open_qty else None
            fills["last_buy"] = lb_d
        elif isinstance(fills.get("last_buy"), dict) and fills["last_buy"].get("ts_ms") is None and eff_lb_ts is not None:
            fills["last_buy"]["ts_ms"] = eff_lb_ts
        if fills.get("last_sell") is None and cyc_ls is not None:
            fills["last_sell"] = {"price": cyc_ls, "ts_ms": eff_ls_ts, "actor": "BOT", "actor_tag": "BOT"}
    return fills


def _populate_cycle_fallback_recent_order(
    p_venue: str,
    p_sym: str,
    cyc: Dict[str, Any],
    cyc_has_open_qty: bool,
    ro: Optional[Dict[str, Any]],
    recent_orders: Dict[str, Any],
    v_ro_map: Dict[str, Any],
    cyc_sell_ts_map: Dict[tuple[str, str], int],
) -> Optional[Dict[str, Any]]:
    """Synthesize or enrich a fallback `recent_orders` entry from `.state_*.json` cycle anchors when trade cache is absent."""
    if not uses_cycle_state_files(p_venue):
        return ro
    is_eq_v = is_equity_venue(p_venue)
    existing_ro = recent_orders.get(p_sym) if isinstance(recent_orders, dict) else None
    existing_venue = normalize_venue_name(existing_ro.get("venue")) if isinstance(existing_ro, dict) else ""
    can_create_ro = (
        is_eq_v
        or p_sym not in recent_orders
        or (existing_venue and existing_venue != p_venue and f"{p_venue}:{p_sym}" not in recent_orders)
    )
    was_missing = not isinstance(ro, dict)
    ro = apply_cycle_fallback_to_recent_fills(
        p_venue,
        cyc,
        cyc_has_open_qty,
        ro,
        can_create=bool(can_create_ro),
        cyc_lb_ts=cyc_sell_ts_map.get((f"{p_venue}:entry", p_sym)),
        cyc_ls_ts=cyc_sell_ts_map.get((p_venue, p_sym)),
        symbol=p_sym,
    )
    if was_missing and isinstance(ro, dict):
        v_ro_map[p_sym] = ro
        if p_sym not in recent_orders or is_eq_v:
            recent_orders[p_sym] = ro
        else:
            recent_orders[f"{p_venue}:{p_sym}"] = ro
    return ro


_FLAT_RO_KEYS = (
    "active_avg_buy_px",
    "tactical_avg_buy_px",
    "swing_subcycle_avg_px",
    "swing_subcycle_qty",
    "active_cycle_rem_qty",
    "open_lots",
    "lifo_realized_pnl_usd",
)
_FLAT_POS_KEYS = (
    "active_avg_buy_px", "pnl_vs_avg_pct", "tactical_avg_buy_px", "pnl_vs_tactical_avg_pct",
    "swing_subcycle_avg_px", "pnl_vs_swing_avg_pct", "cycle_avg_cost_px", "pnl_vs_cycle_cost_pct",
    "open_lots", "lowest_buy_px", "pnl_vs_lowest_buy_pct", "trailing_peak", "dd_from_peak_pct",
    "lifo_realized_pnl_usd",
)


def reset_flat_position_and_recent_order_state(
    ro: Optional[Dict[str, Any]],
    pos: Dict[str, Any],
    *,
    full_pos_clear: bool = False,
) -> None:
    """Purge active sub-cycle cost, lot, peak, and LIFO PnL anchors on flat position/recent-order views."""
    if isinstance(ro, dict):
        for k_ro in _FLAT_RO_KEYS:
            ro.pop(k_ro, None)
    for k_p in (_FLAT_POS_KEYS if full_pos_clear else ("trailing_peak", "dd_from_peak_pct")):
        pos.pop(k_p, None)


def _clear_flat_ro_and_pos_anchors(ro: Optional[Dict[str, Any]], pos: Dict[str, Any], *, full_pos_clear: bool = False) -> None:
    reset_flat_position_and_recent_order_state(ro, pos, full_pos_clear=full_pos_clear)


def select_fresh_open_lots(
    open_lots: Any,
    *,
    held_qty: float = -1.0,
    fallback_newest_ts_ms: int = 0,
    now_ms: Optional[int] = None,
) -> tuple[List[Dict[str, Any]], int]:
    """Filter up to the 4 newest open lots within the active holding window, extending to match ``held_qty``."""
    lots_seq = open_lots if isinstance(open_lots, list) else []
    max_ts_ms = (now_ms + 60_000) if (now_ms is not None and now_ms > 0) else None

    def _valid_lot_ts_ms(raw_ts: Any) -> int:
        t_v = normalize_timestamp_ms(raw_ts, default=0) or 0
        if max_ts_ms is not None and t_v > max_ts_ms:
            return 0
        return t_v

    fb_ts = _valid_lot_ts_ms(fallback_newest_ts_ms)
    newest_lot_ts = (
        max(
            (_valid_lot_ts_ms(x.get("ts_ms")) for x in lots_seq if isinstance(x, dict)),
            default=0,
        )
        or fb_ts
    )
    tail_lots = lots_seq[-4:]
    fresh_lots = [
        ({**lot, "entry_px": lot_px} if safe_pos_float(lot.get("entry_px"), default=None) is None else lot)
        for lot in tail_lots
        if isinstance(lot, dict)
        and (lot_px := first_pos_float(lot.get("entry_px"), lot.get("price"), default=0.0) or 0.0) > 0
        and (
            newest_lot_ts <= 0
            or not (lot_ts := _valid_lot_ts_ms(lot.get("ts_ms")))
            or (newest_lot_ts - lot_ts) <= 14 * 86400 * 1000
        )
    ]
    if held_qty > 1e-8 and fresh_lots and len(fresh_lots) < len(lots_seq):
        fresh_q_chk = sum(safe_pos_float(lt.get("qty"), 0.0) or 0.0 for lt in fresh_lots)
        if fresh_q_chk < held_qty * 0.90:
            ext_rev: List[Dict[str, Any]] = []
            acc_q = 0.0
            for lot in reversed(lots_seq):
                if not isinstance(lot, dict):
                    continue
                lot_px = first_pos_float(lot.get("entry_px"), lot.get("price"), default=0.0) or 0.0
                lq = safe_pos_float(lot.get("qty"), 0.0) or 0.0
                lot_ts = _valid_lot_ts_ms(lot.get("ts_ms"))
                if lot_px <= 0.0 or lq <= 0.0:
                    continue
                if newest_lot_ts > 0 and lot_ts > 0 and (newest_lot_ts - lot_ts) > 45 * 86400 * 1000:
                    continue
                is_recent_14d = newest_lot_ts <= 0 or not lot_ts or (newest_lot_ts - lot_ts) <= 14 * 86400 * 1000
                if not is_recent_14d and acc_q >= held_qty * 0.999:
                    break
                if acc_q + lq <= held_qty * 1.05 or is_recent_14d:
                    ext_rev.append(
                        {**lot, "entry_px": lot_px}
                        if safe_pos_float(lot.get("entry_px"), default=None) is None
                        else lot
                    )
                    acc_q += lq
            if len(ext_rev) > len(fresh_lots):
                fresh_lots = list(reversed(ext_rev))
    return fresh_lots, newest_lot_ts


# Open lots may exceed the held quantity by at most this fraction (base-asset buy fees, rounding) before
# they are clipped; the prompt invariant ``lifo_lots_qty`` checks the same bound.
OPEN_LOTS_HELD_QTY_TOLERANCE: float = 0.005


def clip_open_lots_to_held_qty(
    lots: Sequence[Dict[str, Any]],
    held_qty: float,
    *,
    total_qty: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Clip LIFO ``lots`` from the newest lot backward when total lot quantity exceeds ``held_qty`` by ``OPEN_LOTS_HELD_QTY_TOLERANCE``."""
    lots_list = list(lots) if isinstance(lots, Sequence) and not isinstance(lots, (str, bytes)) else []
    held_f = safe_nonneg_float(held_qty, 0.0) or 0.0
    tot_f = safe_nonneg_float(total_qty, None) if total_qty is not None else None
    tot_q = (
        tot_f
        if tot_f is not None
        else sum(safe_pos_float(lt.get("qty"), 0.0) or 0.0 for lt in lots_list if isinstance(lt, dict))
    )
    if held_f <= 1e-8 or tot_q <= held_f * (1.0 + OPEN_LOTS_HELD_QTY_TOLERANCE):
        return lots_list
    clipped_rev: List[Dict[str, Any]] = []
    rem_q = held_f
    for lt in reversed(lots_list):
        if not isinstance(lt, dict) or rem_q <= 1e-8:
            continue
        lq = safe_pos_float(lt.get("qty"), 0.0) or 0.0
        if lq <= 0.0:
            continue
        take_q = round(min(lq, rem_q), 6)
        if take_q > 1e-8:
            clipped_rev.append({**lt, "qty": take_q})
            rem_q -= take_q
    return list(reversed(clipped_rev))


def compute_open_lots_vwap(
    lots: Any,
    *,
    held_qty: Optional[float] = None,
    clip_to_held: bool = False,
    min_lot_notional: float = 0.0,
    ref_avg_px: Optional[float] = None,
    min_rel_diff: float = 0.0,
    min_coverage_ratio: float = 0.0,
    decimals: int = 6,
) -> tuple[Optional[float], float, float]:
    """Compute remaining LIFO open-lots VWAP ``(vwap_px, total_qty, total_cost)`` with optional coverage & divergence gates."""
    lots_seq = (
        clip_open_lots_to_held_qty(lots, held_qty)
        if clip_to_held and held_qty is not None and (safe_nonneg_float(held_qty, 0.0) or 0.0) > 0.0
        else (list(lots) if isinstance(lots, Sequence) and not isinstance(lots, (str, bytes)) else [])
    )
    min_notional = safe_nonneg_float(min_lot_notional, 0.0) or 0.0
    tot_q = 0.0
    tot_cost = 0.0
    for lt in lots_seq:
        if not isinstance(lt, dict):
            continue
        lq = safe_pos_float(lt.get("qty"), None)
        lpx = round_opt_px(first_pos_float(lt.get("entry_px"), lt.get("price"), default=None), decimals)
        if lq is not None and lpx is not None and lpx > 0.0 and lq * lpx >= min_notional:
            tot_q += lq
            tot_cost += lq * lpx
    if tot_q <= 0.0 or tot_cost <= 0.0:
        return None, 0.0, 0.0
    if min_coverage_ratio > 0.0:
        held_f = safe_nonneg_float(held_qty, 0.0) or 0.0
        if held_f <= 0.0 or tot_q < held_f * min_coverage_ratio:
            return None, tot_q, tot_cost
    vwap_px = round_opt_px(tot_cost / tot_q, decimals)
    if vwap_px is None or vwap_px <= 0.0:
        return None, tot_q, tot_cost
    if ref_avg_px is not None:
        ref_f = safe_pos_float(ref_avg_px, None)
        if ref_f is None or (min_rel_diff > 0.0 and abs(vwap_px - ref_f) / ref_f < min_rel_diff):
            return None, tot_q, tot_cost
    return vwap_px, tot_q, tot_cost


def same_anchor_px(a: Any, b: Any) -> bool:
    """Return True when two anchor prices match within ``max(1e-6, max(|a|, |b|) * 1e-5)``."""
    if a is None or b is None:
        return False
    af, bf = safe_float(a, None), safe_float(b, None)
    return abs(af - bf) <= max(1e-6, max(abs(af), abs(bf)) * 1e-5) if (af is not None and bf is not None) else (a == b)


def is_last_buy_lot_harvested(
    last_buy_px: Any,
    open_lots: Any,
    *,
    last_buy_ts_ms: float = 0.0,
    last_sell_ts_ms: float = 0.0,
    is_flat_dust: bool = False,
) -> bool:
    """Return True when ``last_buy_px`` is no longer present among remaining LIFO ``open_lots``."""
    px_f = safe_pos_float(last_buy_px, None)
    if px_f is None:
        return False
    lb_ms = normalize_timestamp_ms(last_buy_ts_ms, default=0) or 0
    ls_ms = normalize_timestamp_ms(last_sell_ts_ms, default=0) or 0
    if lb_ms > 0 and ls_ms > 0 and lb_ms > ls_ms:
        return False
    if is_flat_dust:
        return True
    lots_seq = open_lots if isinstance(open_lots, list) else []
    return (
        len(lots_seq) > 0
        and not any(
            isinstance(lt, dict) and same_anchor_px(px_f, first_pos_float(lt.get("entry_px"), lt.get("price"), default=None))
            for lt in lots_seq
        )
    )


def format_recent_fill_subcycle_parts(
    fills: Any,
    *,
    last_buy_px: Any = None,
    open_lots: Any = None,
    held_qty: Optional[float] = None,
    round_anchors: bool = False,
    include_open_lots: bool = False,
    include_markout: bool = False,
    include_cost_anchors: bool = True,
    include_lifo_pnl: Optional[bool] = None,
) -> List[str]:
    """Format sub-cycle BUY anchors, LIFO realized PnL, optional markout/open-lots, and recent tranches."""
    if not isinstance(fills, dict):
        return []
    parts: List[str] = []
    lots_seq = open_lots if isinstance(open_lots, list) else (fills.get("open_lots") if isinstance(fills.get("open_lots"), list) else [])
    eff_held_q = first_pos_float(held_qty, fills.get("held_qty"), fills.get("active_cycle_rem_qty"))
    _anch = (lambda v: round_opt_px(v, 6)) if round_anchors else (lambda v: safe_pos_float(v, default=None))
    lb_px = _anch(last_buy_px)
    act_avg = _anch(fills.get("active_avg_buy_px"))
    if include_cost_anchors and act_avg is not None and act_avg > 0.0:
        parts.append(f"avg_cost={act_avg}")
        if lots_seq:
            lifo_avg, _, _ = compute_open_lots_vwap(
                lots_seq,
                held_qty=eff_held_q,
                clip_to_held=eff_held_q is not None,
                ref_avg_px=act_avg,
                min_rel_diff=0.0025,
                min_coverage_ratio=0.90 if eff_held_q is not None else 0.0,
            )
            if lifo_avg is not None:
                parts.append(f"lifo_avg={lifo_avg}")
    tac_avg = _anch(fills.get("tactical_avg_buy_px"))
    if (
        tac_avg is not None
        and (act_avg is None or tac_avg < act_avg)
        and not same_anchor_px(tac_avg, act_avg)
        and not same_anchor_px(tac_avg, lb_px)
    ):
        parts.append(f"Tactical Sub-Cycle Avg BUY={tac_avg}")
    sw_avg = _anch(fills.get("swing_subcycle_avg_px"))
    if (
        sw_avg is not None
        and (act_avg is None or sw_avg < act_avg)
        and not same_anchor_px(sw_avg, act_avg)
        and (act_avg is None or abs(sw_avg - act_avg) / max(act_avg, 1e-12) >= 0.002)
        and not same_anchor_px(sw_avg, tac_avg)
        and not same_anchor_px(sw_avg, lb_px)
    ):
        parts.append(f"Swing Sub-Cycle Avg BUY={sw_avg}")
    show_lifo_pnl = include_cost_anchors if include_lifo_pnl is None else bool(include_lifo_pnl)
    if show_lifo_pnl and (lifo_pnl := safe_float(fills.get("lifo_realized_pnl_usd"), None)) is not None and abs(lifo_pnl) >= 0.01:
        parts.append(f"Sub-Cycle LIFO Realized PnL={format_signed_usd(lifo_pnl, decimals=2)}")
    def _fmt_plain_anchor(val: Any, dec: int) -> str:
        rv = round_opt_px(val, dec)
        if rv is None:
            return "None"
        if (0.0 < abs(rv) < 1e-4) or abs(rv) >= 1e6:
            return f"{rv:.{dec}f}".rstrip("0").rstrip(".") or "0"
        return str(rv)

    if include_open_lots:
        o_lots = [
            f"{_fmt_plain_anchor(lt.get('qty'), 6)}@{_fmt_plain_anchor(lt.get('entry_px'), 6)}"
            for lt in lots_seq[-4:]
            if isinstance(lt, dict) and lt.get("qty") is not None and lt.get("entry_px") is not None
        ]
        if o_lots:
            parts.append(f"Open LIFO Lots=[{', '.join(o_lots)}]")
    if include_markout:
        m_parts: List[str] = []
        if (bm_v := safe_float(fills.get("buy_markout_bps"), None)) is not None:
            m_parts.append(f"buy={fmt_signed(bm_v, 0)}bps")
        if (sm_v := safe_float(fills.get("sell_markout_bps"), None)) is not None:
            m_parts.append(f"sell={fmt_signed(sm_v, 0)}bps")
        if m_parts:
            parts.append(f"Post-Trade Markout({', '.join(m_parts)})")
    for key_tr, lbl_tr in (("recent_buys", "Recent BUY Tranches"), ("recent_sells", "Recent SELL Tranches")):
        tr_list = [
            f"{_fmt_plain_anchor(item.get('qty'), 8)}@{_fmt_plain_anchor(item.get('price'), 6)}"
            for item in (fills.get(key_tr) or ())
            if isinstance(item, dict) and item.get("qty") is not None and item.get("price") is not None
        ]
        if len(tr_list) > 1:
            parts.append(f"{lbl_tr}=[{', '.join(tr_list)}]")
    return parts


def _reconcile_active_cycle_lifo_pnl(
    fills_or_ro: Dict[str, Any],
    oldest_active_ts_ms: int,
    *,
    last_sell_ts_ms: int = 0,
) -> None:
    """Recompute active-cycle ``lifo_realized_pnl_usd`` strictly from sells/lots at or after ``oldest_active_ts_ms``."""
    if oldest_active_ts_ms <= 0:
        return
    sell_matches = fills_or_ro.get("_lifo_sell_matches")
    if isinstance(sell_matches, list):
        active_lifo_pnl = sum(
            pnl
            for s_ts, l_ts, pnl in sell_matches
            if (s_ts <= 0 or s_ts >= oldest_active_ts_ms)
            and (l_ts <= 0 or l_ts >= oldest_active_ts_ms)
        )
        fills_or_ro["lifo_realized_pnl_usd"] = (
            round(active_lifo_pnl, 2) if abs(active_lifo_pnl) >= 0.01 else 0.0
        )
    elif last_sell_ts_ms > 0 and oldest_active_ts_ms > last_sell_ts_ms:
        fills_or_ro["lifo_realized_pnl_usd"] = 0.0


def prune_superseded_open_lots_to_held_qty(
    fills_or_ro: Dict[str, Any],
    held_qty: float,
) -> bool:
    """Prune stale pre-cycle open lots when a newer trailing suffix already matches ``held_qty`` across an intervening sell or >14d gap."""
    if not isinstance(fills_or_ro, dict) or held_qty <= 1e-8:
        return False
    raw_lots = fills_or_ro.get("open_lots") if isinstance(fills_or_ro.get("open_lots"), list) else []
    if len(raw_lots) < 2:
        return False
    sell_ts_vals: List[int] = []
    ls_obj = fills_or_ro.get("last_sell")
    ls_ts = (safe_pos_int(ls_obj.get("ts_ms"), default=0) or 0) if isinstance(ls_obj, dict) else 0
    if ls_ts > 0:
        sell_ts_vals.append(ls_ts)
    for rs in (fills_or_ro.get("recent_sells") or ()):
        if isinstance(rs, dict) and (t_rs := safe_pos_int(rs.get("ts_ms"), default=0) or 0) > 0:
            sell_ts_vals.append(t_rs)
    for m_item in (fills_or_ro.get("_lifo_sell_matches") or ()):
        if isinstance(m_item, (list, tuple)) and len(m_item) >= 1:
            if (t_m := safe_pos_int(m_item[0], default=0) or 0) > 0:
                sell_ts_vals.append(t_m)
    lot_qs = [safe_pos_float(lt.get("qty"), 0.0) or 0.0 if isinstance(lt, dict) else 0.0 for lt in raw_lots]
    lot_ts = [safe_pos_int(lt.get("ts_ms"), default=0) or 0 if isinstance(lt, dict) else 0 for lt in raw_lots]
    q_all = sum(lot_qs)
    err_all = abs(q_all - held_qty)
    tol = max(1e-4, held_qty * 0.02)
    suffix_q = 0.0
    for j in range(len(raw_lots) - 1, 0, -1):
        suffix_q += lot_qs[j]
        err_suf = abs(suffix_q - held_qty)
        if err_suf > tol or err_suf >= err_all:
            continue
        oldest_suf_ts = min((t for t in lot_ts[j:] if t > 0), default=0)
        prev_ts = lot_ts[j - 1]
        has_intervening_sell = oldest_suf_ts > 0 and any(prev_ts <= st < oldest_suf_ts for st in sell_ts_vals)
        is_ancient_gap = oldest_suf_ts > 0 and prev_ts > 0 and (oldest_suf_ts - prev_ts) > 14 * 86400 * 1000
        if not (has_intervening_sell or is_ancient_gap):
            continue
        suffix = raw_lots[j:]
        fills_or_ro["open_lots"] = suffix
        new_vwap, vwap_q, _ = compute_open_lots_vwap(
            suffix, held_qty=held_qty, clip_to_held=True, decimals=6
        )
        if new_vwap is not None:
            fills_or_ro["active_avg_buy_px"] = new_vwap
            fills_or_ro["active_cycle_rem_qty"] = round(vwap_q, 6)
            all_after_last_sell = ls_ts > 0 and oldest_suf_ts > ls_ts
            if all_after_last_sell or same_anchor_px(fills_or_ro.get("tactical_avg_buy_px"), new_vwap):
                fills_or_ro.pop("tactical_avg_buy_px", None)
            sw_cur = safe_pos_float(fills_or_ro.get("swing_subcycle_avg_px"), default=None)
            if all_after_last_sell or (
                sw_cur is not None and abs(sw_cur - new_vwap) / max(new_vwap, 1e-9) < 0.002
            ):
                fills_or_ro.pop("swing_subcycle_avg_px", None)
        _reconcile_active_cycle_lifo_pnl(fills_or_ro, oldest_suf_ts, last_sell_ts_ms=ls_ts)
        return True
    return False


def reconcile_fresh_lots_vwap(
    fills_or_ro: Dict[str, Any],
    open_lots: Any,
    fresh_lots: List[Dict[str, Any]],
    held_qty: float,
) -> tuple[Optional[float], float]:
    """Recompute active VWAP and active-cycle LIFO PnL when pruned ``fresh_lots`` match ``held_qty`` better than stale open lots."""
    fresh_q = sum(safe_pos_float(lt.get("qty"), 0.0) or 0.0 for lt in fresh_lots if isinstance(lt, dict))
    lots_seq = open_lots if isinstance(open_lots, list) else []
    if held_qty > 1e-8 and fresh_lots and len(fresh_lots) < len(lots_seq):
        unfiltered_q = safe_pos_float(fills_or_ro.get("active_cycle_rem_qty"), 0.0) or sum(
            safe_pos_float(lt.get("qty"), 0.0) or 0.0 for lt in lots_seq if isinstance(lt, dict)
        )
        if fresh_q >= held_qty * 0.98 and unfiltered_q > held_qty * 1.15:
            fresh_vwap, vwap_q, _ = compute_open_lots_vwap(
                fresh_lots, held_qty=held_qty, clip_to_held=True, decimals=6
            )
            if fresh_vwap is not None:
                fills_or_ro["active_avg_buy_px"] = fresh_vwap
                fills_or_ro["active_cycle_rem_qty"] = round(vwap_q, 6)
                if same_anchor_px(fills_or_ro.get("tactical_avg_buy_px"), fresh_vwap):
                    fills_or_ro.pop("tactical_avg_buy_px", None)
                oldest_fresh_ts = min(
                    (
                        t
                        for lt in fresh_lots
                        if isinstance(lt, dict) and (t := safe_pos_int(lt.get("ts_ms"), 0) or 0) > 0
                    ),
                    default=0,
                )
                _reconcile_active_cycle_lifo_pnl(fills_or_ro, oldest_fresh_ts)
                return fresh_vwap, fresh_q
    return None, fresh_q


def _extract_oldest_cycle_lot_ts_ms(ro: Any, fallback_ts_ms: int = 0) -> int:
    if isinstance(ro, dict):
        lot_ts = [
            t
            for x in (ro.get("open_lots") or ro.get("recent_buys") or ())
            if isinstance(x, dict) and (t := safe_pos_int(x.get("ts_ms"), default=0) or 0) > 0
        ]
        if not lot_ts and isinstance(lb := ro.get("last_buy"), dict):
            if (lb_t := safe_pos_int(lb.get("ts_ms"), default=0) or 0) > 0:
                lot_ts.append(lb_t)
        if lot_ts:
            return min(lot_ts)
    return safe_pos_int(fallback_ts_ms, default=0) or 0


def _resolve_cycle_high_since(
    symbol: str,
    quote_variants: tuple[str, ...] | list[str],
    oldest_ts_ms: int,
    prices_and_trends: Dict[str, Any],
    memo: Optional[Dict[tuple[str, int], float]] = None,
    *,
    now_ms: Optional[int] = None,
    archive_high_resolver: Optional[Callable[[Sequence[str], int, float], float]] = None,
    allow_24h_fallback: bool = True,
) -> float:
    """Resolve the highest price reached during an active position cycle since ``oldest_ts_ms`` (pure unless resolver injected)."""
    sym_u = str(symbol or "").strip().upper()
    memo_k = (sym_u, oldest_ts_ms if allow_24h_fallback else -oldest_ts_ms)
    if memo is not None and memo_k in memo:
        return memo[memo_k]
    cands = (sym_u, *[str(c).strip().upper() for c in (quote_variants or ()) if str(c).strip()])
    pt_entry = next(
        (
            val for cand in cands
            if isinstance((val := casefold_get(prices_and_trends, cand)), dict)
            and (
                safe_pos_float(val.get("high_24h"), default=0.0)
                or safe_pos_float(val.get("high_15m"), default=0.0)
            )
        ),
        casefold_get(prices_and_trends, sym_u),
    )
    eff_now_ms = now_ms if (now_ms is not None and now_ms > 0) else math.trunc(resolve_now_ts(None) * 1000)
    eff_oldest_ms = normalize_timestamp_ms(oldest_ts_ms, default=0) or 0
    if eff_oldest_ms > eff_now_ms + 60_000:
        if memo is not None:
            memo[memo_k] = 0.0
        return 0.0
    pos_age_ms = (eff_now_ms - eff_oldest_ms) if eff_oldest_ms > 0 else 0
    best_high = 0.0
    if isinstance(pt_entry, dict):
        if pos_age_ms >= 24 * 3600 * 1000:
            h24 = safe_pos_float(pt_entry.get("high_24h"), default=0.0) or 0.0
            if h24 > best_high:
                best_high = h24
        if pos_age_ms >= 15 * 60 * 1000:
            h15 = safe_pos_float(pt_entry.get("high_15m"), default=0.0) or 0.0
            if h15 > best_high:
                best_high = h15
    arch_high = 0.0
    if callable(archive_high_resolver) and eff_oldest_ms > 0:
        arch_high = safe_nonneg_float(
            archive_high_resolver(cands, eff_oldest_ms, 0.0),
            default=0.0,
        ) or 0.0
        if arch_high > best_high:
            best_high = arch_high
    if (
        isinstance(pt_entry, dict)
        and arch_high <= 0.0
        and allow_24h_fallback
        and 12 * 3600 * 1000 <= pos_age_ms < 24 * 3600 * 1000
    ):
        h24 = safe_pos_float(pt_entry.get("high_24h"), default=0.0) or 0.0
        if h24 > best_high:
            best_high = h24
    if memo is not None:
        memo[memo_k] = best_high
    return best_high


class PortfolioEvaluatorBase(TelemetryEvaluatorInterface, ABC):
    """Abstract base contract (Level 2) for stateless portfolio, order-lot, and venue cycle evaluators."""

    cls_name = "PortfolioEvaluatorBase"


class VenueCycleStateEvaluator(PortfolioEvaluatorBase):
    """Concrete evaluator (Level 3) normalizing venue `.state_*.json` DCA cycle records."""

    cls_name = "VenueCycleStateEvaluator"

    def evaluate(
        self,
        st_data: Dict[str, Any],
        symbol: str = "",
        prices_and_trends: Optional[Dict[str, Any]] = None,
        *,
        avg_decimals: int = 6,
        fallback_prices: Optional[Dict[str, float]] = None,
        include_meta: bool = False,
        direction: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        prices_and_trends = prices_and_trends or {}
        st_data = st_data if isinstance(st_data, dict) else {}
        raw_dir = direction if direction is not None else st_data.get("direction")
        dir_norm = str(raw_dir).strip().upper() if isinstance(raw_dir, str) else ""
        dir_sign = -1.0 if dir_norm == "SHORT" else 1.0
        qty = safe_nonneg_float(st_data.get("qty"), default=0.0) or 0.0
        raw_cost = st_data.get("cost_usd") if st_data.get("cost_usd") is not None else st_data.get("cost")
        cost = safe_nonneg_float(raw_cost, default=0.0) or 0.0
        last_buy_px = st_data.get("last_buy_price") if st_data.get("last_buy_price") is not None else st_data.get("last_open_price")
        last_sell_px = st_data.get("last_sell_price") if st_data.get("last_sell_price") is not None else st_data.get("last_close_price")
        explicit_avg = first_pos_float(
            st_data.get("avg_cost"),
            st_data.get("avg_cost_px"),
            st_data.get("avg_price"),
        )
        dca_buys_i = safe_nonneg_int(st_data.get("dca_buys"), default=0)
        single_lot_px = (
            first_pos_float(st_data.get("entry_price"), last_buy_px)
            if dca_buys_i == 0
            else None
        )
        if qty > 1e-12 and cost > 0:
            if explicit_avg is not None and abs(qty * explicit_avg - cost) <= 0.015:
                avg_cost = round(explicit_avg, avg_decimals)
            elif single_lot_px is not None and abs(qty * single_lot_px - cost) <= 0.015:
                avg_cost = round(single_lot_px, avg_decimals)
            else:
                avg_cost = round(cost / qty, avg_decimals)
        elif qty > 1e-12:
            avg_cost = round_opt_px(
                first_pos_float(explicit_avg, st_data.get("entry_price")),
                avg_decimals,
            )
        else:
            avg_cost = None
        px_f = resolve_symbol_price(symbol, prices_and_trends, fallback_prices)
        dd_pct = (
            (round(dir_sign * ((px_f - avg_cost) / avg_cost) * 100.0, 2) + 0.0)
            if avg_cost and px_f > 0
            else None
        )
        cyc_entry: Dict[str, Any] = {
            "qty": round(qty, 6),
            "cost_usd": round(cost, 2),
            "avg_cost_px": avg_cost,
            "entry_price": round_opt_px(st_data.get("entry_price"), avg_decimals),
            "last_buy_price": round_opt_px(last_buy_px, avg_decimals),
            "last_sell_price": round_opt_px(last_sell_px, avg_decimals),
            "last_exit_kind": st_data.get("last_exit_kind"),
            "dca_buys": st_data.get("dca_buys"),
            "dd_pct": dd_pct,
            "pnl_vs_avg_pct": dd_pct,
        }
        if dir_norm in ("LONG", "SHORT"):
            cyc_entry["direction"] = dir_norm
        pos_peak = round_opt_px(
            first_pos_float(st_data.get("pos_peak"), st_data.get("trail_peak")),
            avg_decimals,
        )
        if pos_peak is not None and qty > 1e-12:
            if px_f > 0 and pos_peak > 0 and dir_sign > 0:
                eff_peak = max(pos_peak, px_f)
                cyc_entry["pos_peak"] = round_opt_px(eff_peak, avg_decimals)
                cyc_entry["dd_from_peak_pct"] = pct_delta(px_f, eff_peak)
            else:
                cyc_entry["pos_peak"] = pos_peak
        raw_realized = next(
            (st_data[rk] for rk in ("realized_net", "realized_net_usd", "realized_pnl", "realized_pnl_usd", "realized_gross") if st_data.get(rk) is not None),
            None,
        )
        if abs(realized_pnl := safe_float(raw_realized, 0.0) or 0.0) > 1e-9:
            cyc_entry["realized_pnl_usd"] = round(realized_pnl, 2)
        entry_px_f = safe_pos_float(cyc_entry.get("entry_price"), default=0.0) or 0.0
        ref_entry_px = first_pos_float(avg_cost, entry_px_f, cyc_entry.get("last_buy_price"), default=0.0) or 0.0
        if realized_pnl < 0.0 and entry_px_f > 0.0 and dir_sign * (entry_px_f - ref_entry_px) > 0.0:
            ref_entry_px = entry_px_f
        last_sell_px_f = safe_pos_float(cyc_entry.get("last_sell_price"), default=0.0) or 0.0
        if (
            str(cyc_entry.get("last_exit_kind") or "").strip().upper() in ("", "TP")
            and ref_entry_px > 0.0
            and last_sell_px_f > 0.0
            and dir_sign * (ref_entry_px - last_sell_px_f) > ref_entry_px * 0.005
            and realized_pnl < 0.0
        ):
            cyc_entry["last_exit_kind"] = "REDUCE"
        tp_sold = st_data.get("tp_sold") if st_data.get("tp_sold") is not None else st_data.get("tp_sold_levels")
        if isinstance(tp_sold, list) and tp_sold:
            cyc_entry["tp_sold_levels"] = tp_sold
        if isinstance((raw_orders := st_data.get("orders")), list) and raw_orders:
            close_orders = [
                {
                    "side": o.get("side"),
                    "px": first_pos_float(o.get("px"), o.get("price"), o.get("limit")),
                    "sz": first_pos_float(o.get("sz"), o.get("qty")),
                    "role": o.get("role") or o.get("kind"),
                }
                for o in raw_orders if isinstance(o, dict)
            ]
            if close_orders:
                cyc_entry["resting_orders"] = close_orders
        if include_meta:
            for src_k, dst_k in (("entry_ts", "_entry_ts_ms"), ("last_sell_ts", "_last_sell_ts_ms")):
                if (ts_ms := normalize_timestamp_ms(st_data.get(src_k), default=None)) is not None:
                    cyc_entry[dst_k] = ts_ms
            if _parse_bool_flag(st_data.get("adopted"), False):
                cyc_entry["_adopted"] = True
        return cyc_entry


class SymbolRecentFillsEvaluator(PortfolioEvaluatorBase):
    """Concrete evaluator (Level 3) computing FIFO/LIFO lot accounting and recent fill summaries."""

    cls_name = "SymbolRecentFillsEvaluator"

    @staticmethod
    def _filter_valid_fill_orders(
        orders_list: Any,
        symbol: Optional[str],
    ) -> tuple[List[Dict[str, Any]], str]:
        if not isinstance(orders_list, list):
            orders_list = []
        explicit_exec_keys = (*_EXEC_QTY_KEYS, "filled", "origSz", "resting", "msg")
        valid = [
            o for o in orders_list
            if isinstance(o, dict) and (
                extract_executed_qty(o, default=0.0) > 0.0
                or (
                    not is_non_fill_order_status(o.get("status"), o.get("submission_state"))
                    and not any(k in o for k in explicit_exec_keys)
                )
            )
        ]
        fallback_sym = str(symbol or "").strip().upper()
        if not fallback_sym:
            for o_item in valid:
                if s_cand := str(o_item.get("symbol") or o_item.get("pair") or "").strip().upper():
                    fallback_sym = s_cand
                    break
        return valid, fallback_sym

    @staticmethod
    def _reconcile_ai_intents_and_order_origins(
        valid: List[Dict[str, Any]],
        fallback_sym: str,
        known_ai_order_ids: Optional[set[str]],
        audit_origin_map: Optional[Dict[str, tuple[Optional[str], Optional[str]]]],
        ai_intents: Optional[List[Dict[str, Any]]],
    ) -> tuple[
        List[Dict[str, Any]],
        set[str],
        Dict[str, tuple[str, Optional[str], Optional[str]]],
        Dict[tuple[str, Any], tuple[str, Optional[str], Optional[str]]],
    ]:
        ai_oids: set[str] = set(known_ai_order_ids or ())
        valid_oids: set[str] = {str(oid_x) for x in valid if (oid_x := extract_order_id(x, default=""))}
        max_valid_ts_s = max(((extract_timestamp_ms(x, default=0) or 0) / 1000.0 for x in valid), default=0.0)
        parsed_ai_intents: List[tuple[str, str, float, float, str]] = []

        for it in ai_intents or ():
            if not isinstance(it, dict) or str(it.get("status") or "").strip().upper() not in (
                "EXECUTED", "FILLED", "PARTIALLY_FILLED", "CLOSED"
            ):
                continue
            exec_pay = it.get("execution_payload") if isinstance(it.get("execution_payload"), dict) else {}
            it_oid = str(extract_intent_primary_order_id(it, default="", include_top_level=True) or "")
            if it_oid:
                ai_oids.add(it_oid)
                if it_oid in valid_oids:
                    continue
            i_side = extract_intent_side(it) or str(it.get("decision") or "").strip().upper()
            _, i_ts_s = extract_intent_timestamp_s(it)
            if i_side not in ("BUY", "SELL") or i_ts_s <= 0.0:
                continue
            i_sym = str(it.get("symbol") or exec_pay.get("symbol") or exec_pay.get("ticker") or "").strip().upper()
            hist = it.get("history") if isinstance(it.get("history"), list) else []
            last_h = hist[-1] if hist and isinstance(hist[-1], dict) else {}
            exec_q = extract_executed_qty(exec_pay, default=0.0) or extract_executed_qty(it, default=0.0) or 0.0
            exec_p = (
                extract_order_price(exec_pay, default=0.0)
                or extract_order_price(it, default=0.0)
                or safe_pos_float(it.get("executed_avg_price"), default=0.0)
                or 0.0
            )
            exec_st = str(exec_pay.get("status") or it.get("exchange_status") or "").strip().upper()
            has_explicit_exec_q = (
                any(k in exec_pay or k in it for k in (*_EXEC_QTY_KEYS, "filled"))
                or str(exec_pay.get("msg") or "").strip().lower().startswith("filled ")
            )
            is_confirmed_fill = exec_st in ("FILLED", "PARTIALLY_FILLED", "CLOSED") or (
                has_explicit_exec_q and exec_st not in NON_FILL_ORDER_STATUSES
            )
            if (
                symbols_match_intent_scope_and_quote(i_sym, fallback_sym)
                and is_confirmed_fill
                and exec_q > 0.0
                and exec_p > 0.0
                and (not valid or i_ts_s >= max_valid_ts_s - 60.0)
                and not any(
                    extract_order_side(vo) == i_side
                    and abs(((extract_timestamp_ms(vo, default=0) or 0) / 1000.0) - i_ts_s) <= 86400.0
                    and abs((extract_executed_qty(vo, default=0.0) or 0.0) - exec_q) <= max(1e-5, exec_q * 0.01)
                    for vo in valid
                )
            ):
                synth_oid = str(it_oid or it.get("intent_id") or "")
                valid.append({
                    "symbol": i_sym or fallback_sym,
                    "orderId": synth_oid or None,
                    "clientOrderId": exec_pay.get("clientOrderId") or exec_pay.get("client_order_id") or it.get("intent_id"),
                    "side": i_side,
                    "price": exec_p,
                    "qty": exec_q,
                    "executedQty": exec_q,
                    "timestamp": round(i_ts_s * 1000.0),
                    "status": "FILLED",
                })
                if synth_oid:
                    ai_oids.add(synth_oid)
                    valid_oids.add(synth_oid)
                continue
            i_qty = (
                exec_q
                or extract_orig_qty(exec_pay, default=0.0)
                or safe_pos_float(last_h.get("qty"), default=0.0)
                or 0.0
            )
            parsed_ai_intents.append((i_sym, i_side, i_ts_s, i_qty, extract_intent_order_type(it)))

        if not valid:
            return valid, ai_oids, {}, {}

        parsed_ai_by_side: Dict[str, List[tuple[str, str, float, float, str]]] = {}
        for p_item in parsed_ai_intents:
            parsed_ai_by_side.setdefault(p_item[1], []).append(p_item)

        def _matches_ai_intent(o_dict: Dict[str, Any]) -> bool:
            o_side = extract_order_side(o_dict)
            side_intents = parsed_ai_by_side.get(o_side)
            if not side_intents:
                return False
            o_ts_s = (extract_timestamp_ms(o_dict, default=0) or 0) / 1000.0
            if o_ts_s <= 0.0:
                return False
            o_qty = extract_executed_qty(o_dict, default=0.0) or 0.0
            o_sym = str(o_dict.get("symbol") or o_dict.get("pair") or fallback_sym).strip().upper()
            for i_sym, _i_side, i_ts_s, i_qty, i_otype in side_intents:
                if o_ts_s < i_ts_s - 5.0:
                    continue
                if i_sym and o_sym and not symbols_match_intent_scope_and_quote(i_sym, o_sym):
                    continue
                if (
                    i_qty > 0.0
                    and o_qty > 0.0
                    and abs(o_qty - i_qty) <= max(1e-5, i_qty * 0.01)
                    and o_ts_s <= i_ts_s + 86400.0
                ) or (i_otype == "MARKET" and o_ts_s <= i_ts_s + 120.0):
                    return True
            return False

        origin_by_oid: Dict[str, tuple[str, Optional[str], Optional[str]]] = {}
        origin_by_side_ts: Dict[tuple[str, Any], tuple[str, Optional[str], Optional[str]]] = {}

        def _mark_ai_origin(o_dict: Dict[str, Any]) -> None:
            if oid_m := extract_order_id(o_dict, default=""):
                oid_s = str(oid_m)
                ai_oids.add(oid_s)
                prev_m = origin_by_oid.get(oid_s)
                origin_by_oid[oid_s] = ("AI", prev_m[1] if prev_m else None, prev_m[2] if prev_m else None)
            else:
                side_ts_m = (extract_order_side(o_dict), extract_timestamp_ms(o_dict, default=None))
                prev_m = origin_by_side_ts.get(side_ts_m)
                origin_by_side_ts[side_ts_m] = ("AI", prev_m[1] if prev_m else None, prev_m[2] if prev_m else None)

        ai_oids_frozen = frozenset(ai_oids)
        ai_oids_len = len(ai_oids)
        for o in valid:
            if len(ai_oids) != ai_oids_len:
                ai_oids_frozen = frozenset(ai_oids)
                ai_oids_len = len(ai_oids)
            act_v, mod_v, rule_v = resolve_order_origin(o, ai_oids_frozen, audit_origin_map)
            if act_v == "BOT" and not (mod_v or rule_v or o.get("clientOrderId") or o.get("client_order_id")):
                if parsed_ai_intents and _matches_ai_intent(o):
                    act_v = "AI"
                elif (
                    extract_order_side(o) == "BUY"
                    and resolve_symbol_identity(o.get("symbol") or o.get("pair") or fallback_sym).is_tokenized_equity
                ):
                    act_v = "MANUAL"
            if oid_v := extract_order_id(o, default=""):
                oid_str = str(oid_v)
                if act_v == "AI":
                    ai_oids.add(oid_str)
                prev = origin_by_oid.get(oid_str)
                if prev is None or (not prev[1] and mod_v) or (not prev[2] and rule_v) or act_v in ("AI", "MANUAL"):
                    eff_act = (
                        "AI"
                        if (act_v == "AI" or (prev and prev[0] == "AI"))
                        else ("MANUAL" if (act_v == "MANUAL" or (prev and prev[0] == "MANUAL")) else "BOT")
                    )
                    origin_by_oid[oid_str] = (
                        eff_act,
                        mod_v or (prev[1] if prev else None),
                        rule_v or (prev[2] if prev else None),
                    )
            else:
                origin_by_side_ts[(extract_order_side(o), extract_timestamp_ms(o, default=None))] = (act_v, mod_v, rule_v)

        if any(o.get(k) is not None for o in valid for k in ("orderId", "order_id", "ordertxid", "oid")):
            valid = aggregate_fills_by_order_id(valid) or valid

        if parsed_ai_intents:
            unattr_by_side: Dict[str, List[tuple[Dict[str, Any], str, Any, float, str, float]]] = {}
            for o in valid:
                oid_k = str(extract_order_id(o, default="") or "")
                o_side = extract_order_side(o)
                o_ts_raw = extract_timestamp_ms(o, default=None)
                side_ts_k = (o_side, o_ts_raw)
                cur_act, cur_mod, cur_rule = origin_by_oid.get(oid_k) or origin_by_side_ts.get(side_ts_k) or ("BOT", None, None)
                if cur_act == "BOT" and not (cur_mod or cur_rule or o.get("clientOrderId") or o.get("client_order_id")):
                    if _matches_ai_intent(o):
                        _mark_ai_origin(o)
                    elif o_ts_raw is not None and o_ts_raw > 0:
                        if (o_q := extract_executed_qty(o, default=0.0) or 0.0) > 0.0:
                            o_sym = str(o.get("symbol") or o.get("pair") or fallback_sym).strip().upper()
                            unattr_by_side.setdefault(o_side, []).append(
                                (o, oid_k, o_ts_raw, o_ts_raw / 1000.0, o_sym, o_q)
                            )
            if unattr_by_side:
                for i_sym, i_side, i_ts_s, i_qty, _ in parsed_ai_intents:
                    if i_qty <= 0.0:
                        continue
                    side_pool = unattr_by_side.get(i_side)
                    if not side_pool:
                        continue
                    cands: List[tuple[Dict[str, Any], float]] = []
                    lo_ts_s = i_ts_s - 5.0
                    hi_ts_s = i_ts_s + 86400.0
                    for o, oid_k, o_ts_raw, o_ts_s, o_sym, o_q in side_pool:
                        if o_ts_s < lo_ts_s or o_ts_s > hi_ts_s:
                            continue
                        if i_sym and o_sym and not symbols_match_intent_scope_and_quote(i_sym, o_sym):
                            continue
                        cur_act, cur_mod, cur_rule = (
                            origin_by_oid.get(oid_k)
                            or origin_by_side_ts.get((i_side, o_ts_raw))
                            or ("BOT", None, None)
                        )
                        if cur_act == "BOT" and not (cur_mod or cur_rule):
                            cands.append((o, o_q))
                    if len(cands) > 1 and abs(sum(q for _, q in cands) - i_qty) <= max(1e-5, i_qty * 0.01):
                        for o_cand, _ in cands:
                            _mark_ai_origin(o_cand)
        return valid, ai_oids, origin_by_oid, origin_by_side_ts

    @staticmethod
    def _replay_chronological_lifo_lots(
        chron: List[Dict[str, Any]],
        latest_fill_ts_ms: int,
        fill_origin_fn: Any,
    ) -> Dict[str, Any]:
        cost_qty, active_avg = 0.0, 0.0
        tactical_qty, tactical_avg = 0.0, 0.0
        buys_fmt: list[Dict[str, Any]] = []
        cycle_buys_fmt: list[Dict[str, Any]] = []
        sells_fmt: list[Dict[str, Any]] = []
        cycle_sells_fmt: list[Dict[str, Any]] = []
        open_lots: list[Dict[str, Any]] = []
        lifo_realized_pnl_usd = 0.0
        lifo_sell_matches: list[tuple[int, int, float]] = []
        lot_seq = 0
        last_sell_ts_ms = 0
        last_exit_oversold = False
        for o in chron:
            side_o = extract_order_side(o)
            p_f = round_opt_px(extract_order_price(o, default=None), 6)
            q_f = extract_executed_qty(o, default=None)
            ts_raw = extract_timestamp_ms(o, default=None)
            act_o, mod_o, rule_o, tag_o = fill_origin_fn(o)
            item_d: Dict[str, Any] = {"price": p_f, "qty": q_f, "ts_ms": ts_raw, "actor": act_o}
            if oid_item := extract_order_id(o, default=""):
                item_d["order_id"] = str(oid_item)
            if mod_o:
                item_d["module"] = mod_o
            if rule_o:
                item_d["rule"] = rule_o
            if tag_o and tag_o != act_o:
                item_d["actor_tag"] = tag_o
            if side_o == "BUY":
                buys_fmt.append(item_d)
                if q_f is not None and p_f is not None and q_f > 0.0 and p_f > 0.0:
                    if cost_qty <= 1e-12:
                        open_lots.clear()
                        keep_oversold_swing_pnl = (
                            last_exit_oversold
                            and (
                                last_sell_ts_ms <= 0
                                or not ts_raw
                                or (safe_int(ts_raw, 0) - last_sell_ts_ms) <= 72 * 3600 * 1000
                            )
                        )
                        if not keep_oversold_swing_pnl:
                            lifo_realized_pnl_usd = 0.0
                            lifo_sell_matches.clear()
                            cycle_buys_fmt.clear()
                        elif latest_fill_ts_ms > 0:
                            cycle_buys_fmt = [
                                b
                                for b in cycle_buys_fmt
                                if (b_ts := safe_pos_int(b.get("ts_ms"), default=0) or 0) <= 0
                                or (latest_fill_ts_ms - b_ts) <= 7 * 86400 * 1000
                            ]
                        if latest_fill_ts_ms > 0:
                            ref_buy_ts = safe_pos_int(ts_raw, default=0) or latest_fill_ts_ms
                            cycle_sells_fmt = [
                                s
                                for s in cycle_sells_fmt
                                if (s_ts := safe_pos_int(s.get("ts_ms"), default=0) or 0) <= 0
                                or (
                                    (ref_buy_ts - s_ts) <= 72 * 3600 * 1000
                                    and (latest_fill_ts_ms - s_ts) <= 7 * 86400 * 1000
                                )
                            ]
                        else:
                            cycle_sells_fmt.clear()
                        last_exit_oversold = False
                    new_cost_qty = cost_qty + q_f
                    active_avg = ((cost_qty * active_avg) + (q_f * p_f)) / new_cost_qty if new_cost_qty > 0 else 0.0
                    cost_qty = new_cost_qty
                    new_tac_qty = tactical_qty + q_f
                    tactical_avg = ((tactical_qty * tactical_avg) + (q_f * p_f)) / new_tac_qty if new_tac_qty > 0 else 0.0
                    tactical_qty = new_tac_qty
                    lot_seq += 1
                    open_lots.append({
                        "lot_id": f"L{lot_seq}",
                        "qty": round(q_f, 6),
                        "entry_px": p_f,
                        "ts_ms": ts_raw,
                        "actor": act_o,
                    })
                cycle_buys_fmt.append(item_d)
            elif side_o == "SELL":
                sells_fmt.append(item_d)
                cycle_sells_fmt.append(item_d)
                tactical_qty, tactical_avg = 0.0, 0.0
                if q_f is not None and q_f > 0.0:
                    prev_cost_qty = cost_qty
                    prev_top_lot_ts = (
                        safe_pos_int(open_lots[-1].get("ts_ms"), default=0) or 0
                        if open_lots
                        else ((safe_pos_int(buys_fmt[-1].get("ts_ms"), default=0) or 0) if buys_fmt else 0)
                    )
                    ts_sell_i = safe_pos_int(ts_raw, default=0) or 0
                    is_full_exit = q_f >= cost_qty * 0.98 or cost_qty - q_f <= 1e-12
                    last_exit_oversold = bool(
                        is_full_exit
                        and (
                            (prev_cost_qty > 1e-12 and q_f > prev_cost_qty * 1.05)
                            or (prev_cost_qty <= 1e-12 and (last_exit_oversold or bool(buys_fmt)))
                        )
                        and (
                            ts_sell_i <= 0
                            or prev_top_lot_ts <= 0
                            or (ts_sell_i - prev_top_lot_ts) <= 7 * 86400 * 1000
                        )
                    )
                    if ts_sell_i > 0:
                        last_sell_ts_ms = max(last_sell_ts_ms, ts_sell_i)
                    cost_qty, active_avg = (0.0, 0.0) if is_full_exit else (cost_qty - q_f, active_avg)
                    in_active_swing_window = (
                        latest_fill_ts_ms <= 0
                        or ts_sell_i <= 0
                        or (latest_fill_ts_ms - ts_sell_i) <= 72 * 3600 * 1000
                    )
                    rem_to_close = q_f
                    while rem_to_close > 1e-12 and open_lots:
                        top_lot = open_lots[-1]
                        lot_q = safe_pos_float(top_lot.get("qty"), default=0.0) or 0.0
                        lot_px = safe_pos_float(top_lot.get("entry_px"), default=0.0) or 0.0
                        lot_ts_i = safe_pos_int(top_lot.get("ts_ms"), default=0) or 0
                        matched_q = min(rem_to_close, lot_q)
                        if in_active_swing_window and p_f is not None and p_f > 0.0 and lot_px > 0.0:
                            matched_pnl = matched_q * (p_f - lot_px)
                            lifo_realized_pnl_usd += matched_pnl
                            lifo_sell_matches.append((ts_sell_i, lot_ts_i, matched_pnl))
                        rem_to_close -= matched_q
                        if lot_q - matched_q <= 1e-9:
                            open_lots.pop()
                        else:
                            top_lot["qty"] = round(lot_q - matched_q, 6)
                    if is_full_exit:
                        open_lots.clear()
        return {
            "cost_qty": cost_qty,
            "active_avg": active_avg,
            "tactical_avg": tactical_avg,
            "buys_fmt": buys_fmt,
            "cycle_buys_fmt": cycle_buys_fmt,
            "sells_fmt": sells_fmt,
            "cycle_sells_fmt": cycle_sells_fmt,
            "open_lots": open_lots,
            "lifo_realized_pnl_usd": lifo_realized_pnl_usd,
            "lifo_sell_matches": lifo_sell_matches,
            "last_sell_ts_ms": last_sell_ts_ms,
        }

    @staticmethod
    def _compute_swing_subcycle_vwap(
        open_lots: List[Dict[str, Any]],
        buys_fmt: List[Dict[str, Any]],
        last_sell_ts_ms: int,
        latest_fill_ts_ms: int,
    ) -> tuple[Optional[float], float]:
        cand_swing_lots = open_lots[-4:] if open_lots else []
        if cand_swing_lots:
            newest_lot = cand_swing_lots[-1]
            newest_px = safe_pos_float(newest_lot.get("entry_px"), default=0.0) or 0.0
            newest_ts = safe_pos_int(newest_lot.get("ts_ms"), default=0) or 0
            sold_after_newest = last_sell_ts_ms > 0 and newest_ts > 0 and last_sell_ts_ms > newest_ts
            top_lot_stale_after_sell = (
                sold_after_newest
                and latest_fill_ts_ms > 0
                and (latest_fill_ts_ms - newest_ts) > 72 * 3600 * 1000
            )
            active_swing_lots: List[Dict[str, Any]] = []
            if not top_lot_stale_after_sell:
                for lt in reversed(cand_swing_lots):
                    lt_px = safe_pos_float(lt.get("entry_px"), default=0.0) or 0.0
                    lt_ts = safe_pos_int(lt.get("ts_ms"), default=0) or 0
                    time_ok = (newest_ts <= 0 or lt_ts <= 0) or ((newest_ts - lt_ts) <= 72 * 3600 * 1000)
                    px_ok = newest_px <= 0.0 or (abs(lt_px - newest_px) / newest_px <= 0.075)
                    if time_ok and px_ok:
                        active_swing_lots.append(lt)
                    else:
                        break
                if not active_swing_lots:
                    active_swing_lots = [newest_lot]
                if sold_after_newest and len(active_swing_lots) >= len(open_lots):
                    active_swing_lots = []
            sw_lots, sw_px_key = active_swing_lots, "entry_px"
        elif buys_fmt:
            sw_lots, sw_px_key = [
                b for b in buys_fmt[-4:]
                if (safe_pos_float(b.get("qty"), default=0.0) or 0.0) > 0.0
                and (safe_pos_float(b.get("price"), default=0.0) or 0.0) > 0.0
            ], "price"
        else:
            sw_lots, sw_px_key = [], "price"
        if sw_lots:
            sw_cost = sum(
                (safe_pos_float(x.get("qty"), default=0.0) or 0.0)
                * (safe_pos_float(x.get(sw_px_key), default=0.0) or 0.0)
                for x in sw_lots
            )
            sw_qty = sum(safe_pos_float(x.get("qty"), default=0.0) or 0.0 for x in sw_lots)
            if sw_qty > 1e-12 and sw_cost > 0.0:
                return round(sw_cost / sw_qty, 6), round(sw_qty, 6)
        return None, 0.0

    def evaluate(
        self,
        orders_list: list,
        *,
        known_ai_order_ids: Optional[set[str]] = None,
        audit_origin_map: Optional[Dict[str, tuple[Optional[str], Optional[str]]]] = None,
        ai_intents: Optional[List[Dict[str, Any]]] = None,
        symbol: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        if not orders_list and not ai_intents:
            return None
        valid, fallback_sym = self._filter_valid_fill_orders(orders_list, symbol)
        if not valid and not (fallback_sym and ai_intents):
            return None
        valid, ai_oids, origin_by_oid, origin_by_side_ts = self._reconcile_ai_intents_and_order_origins(
            valid, fallback_sym, known_ai_order_ids, audit_origin_map, ai_intents
        )
        if not valid:
            return None

        def _fill_origin(o: Optional[Dict[str, Any]]) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
            if not isinstance(o, dict):
                return None, None, None, None
            oid_k = str(extract_order_id(o, default="") or "")
            side_ts_k = (extract_order_side(o), extract_timestamp_ms(o, default=None))
            act, mod, rule = (
                origin_by_oid.get(oid_k)
                or origin_by_side_ts.get(side_ts_k)
                or resolve_order_origin(o, ai_oids, audit_origin_map)
            )
            if act == "AI":
                return ("AI", None, None, "AI")
            if act == "MANUAL":
                return ("MANUAL", None, None, "MANUAL")
            return ("BOT", mod, rule, format_actor_tag("BOT", mod, rule))

        chron = [
            o for _, o in sorted(enumerate(valid), key=lambda item: (extract_timestamp_ms(item[1], default=0) or 0, item[0]))
        ]
        last_any = chron[-1]
        latest_fill_ts_ms = max((extract_timestamp_ms(x, default=0) or 0) for x in chron) if chron else 0
        lot_state = self._replay_chronological_lifo_lots(chron, latest_fill_ts_ms, _fill_origin)
        cost_qty = lot_state["cost_qty"]
        open_lots = lot_state["open_lots"]
        buys_fmt = lot_state["buys_fmt"]
        cycle_buys_fmt = lot_state["cycle_buys_fmt"]
        sells_fmt = lot_state["sells_fmt"]
        cycle_sells_fmt = lot_state["cycle_sells_fmt"]
        lifo_realized_pnl_usd = lot_state["lifo_realized_pnl_usd"]
        swing_subcycle_avg_px, swing_subcycle_qty = self._compute_swing_subcycle_vwap(
            open_lots, buys_fmt, lot_state["last_sell_ts_ms"], latest_fill_ts_ms
        )

        last_act, last_mod, last_rule, last_tag = _fill_origin(last_any)
        active_avg_r = round(lot_state["active_avg"], 6) if lot_state["active_avg"] > 0 else None
        tactical_avg_r = round(lot_state["tactical_avg"], 6) if lot_state["tactical_avg"] > 0 else None
        out_fills: Dict[str, Any] = {
            "last_action_side": extract_order_side(last_any) or last_any.get("side"),
            "last_action_actor": last_act,
            "active_avg_buy_px": active_avg_r,
            "swing_subcycle_avg_px": swing_subcycle_avg_px,
            "swing_subcycle_qty": swing_subcycle_qty if swing_subcycle_qty > 0 else None,
            "open_lots": [open_lots[0], *open_lots[-31:]] if len(open_lots) > 32 else open_lots,
            "lifo_realized_pnl_usd": round(lifo_realized_pnl_usd, 2) if abs(lifo_realized_pnl_usd) >= 0.01 else 0.0,
            "last_buy": dict(buys_fmt[-1]) if buys_fmt else None,
            "last_sell": dict(sells_fmt[-1]) if sells_fmt else None,
            "recent_buys": (cycle_buys_fmt if (cost_qty > 1e-12 and cycle_buys_fmt) else buys_fmt)[-4:],
            "recent_sells": (
                (
                    [
                        s
                        for s in cycle_sells_fmt
                        if latest_fill_ts_ms <= 0
                        or (s_ts := safe_pos_int(s.get("ts_ms"), default=0) or 0) <= 0
                        or (latest_fill_ts_ms - s_ts) <= 7 * 86400 * 1000
                    ]
                    or cycle_sells_fmt
                )
                if (cost_qty > 1e-12 and cycle_sells_fmt)
                else sells_fmt
            )[-4:],
        }
        if lot_state.get("lifo_sell_matches"):
            out_fills["_lifo_sell_matches"] = lot_state["lifo_sell_matches"]
        if cost_qty > 1e-12:
            out_fills["active_cycle_rem_qty"] = round(cost_qty, 6)
        if tactical_avg_r is not None and active_avg_r is not None and abs(tactical_avg_r - active_avg_r) / max(active_avg_r, 1e-12) >= 0.001:
            out_fills["tactical_avg_buy_px"] = tactical_avg_r
        elif swing_subcycle_avg_px is not None and active_avg_r is not None and abs(swing_subcycle_avg_px - active_avg_r) / max(active_avg_r, 1e-12) >= 0.001:
            out_fills["tactical_avg_buy_px"] = swing_subcycle_avg_px
        if last_mod:
            out_fills["last_action_module"] = last_mod
        if last_rule:
            out_fills["last_action_rule"] = last_rule
        if last_tag and last_tag != last_act:
            out_fills["last_action_actor_tag"] = last_tag
        return out_fills


_STOP_EXIT_KINDS: tuple[str, ...] = ("STOP", "SL", "STOP_LOSS", "SMART_SL")


def compute_adopted_cycle_sell_realized_pnl(
    cyc: Dict[str, Any],
    ro: Optional[Dict[str, Any]],
    *,
    entry_ts_ms: int = 0,
) -> Optional[float]:
    """Compute realized PnL for partial sells on adopted/IPO cycles lacking spot BUY fills."""
    if not isinstance(cyc, dict) or not isinstance(ro, dict):
        return None
    if abs(safe_float(ro.get("lifo_realized_pnl_usd"), 0.0) or 0.0) >= 0.01:
        return None
    if ro.get("open_lots") or ro.get("recent_buys"):
        return None
    ref_cost = first_pos_float(cyc.get("avg_cost_px"), cyc.get("entry_price"))
    if ref_cost is None or ref_cost <= 0.0:
        return None
    sells = [
        s
        for s in (ro.get("recent_sells") or ())
        if isinstance(s, dict)
        and (safe_pos_float(s.get("qty"), default=0.0) or 0.0) > 0.0
        and (safe_pos_float(s.get("price"), default=0.0) or 0.0) > 0.0
        and (
            entry_ts_ms <= 0
            or (safe_pos_int(s.get("ts_ms"), default=0) or 0) <= 0
            or (safe_pos_int(s.get("ts_ms"), default=0) or 0) >= entry_ts_ms - 5000
        )
    ]
    if not sells:
        return None
    latest_ts = max((safe_pos_int(s.get("ts_ms"), default=0) or 0 for s in sells), default=0)
    if latest_ts > 0:
        sells = [
            s
            for s in sells
            if (s_ts := safe_pos_int(s.get("ts_ms"), default=0) or 0) <= 0 or (latest_ts - s_ts) <= 72 * 3600 * 1000
        ]
    dir_sign = -1.0 if str(cyc.get("direction") or "").strip().upper() == "SHORT" else 1.0
    pnl = round(
        sum(
            dir_sign
            * (safe_pos_float(s.get("qty"), default=0.0) or 0.0)
            * ((safe_pos_float(s.get("price"), default=0.0) or 0.0) - ref_cost)
            for s in sells
        ),
        2,
    )
    return pnl if abs(pnl) >= 0.01 else None


def compute_cycle_subcycle_realized_pnl_view(
    cyc: Dict[str, Any],
    raw_lifo_pnl: Any,
    *,
    include_cum: bool = True,
) -> Dict[str, Any]:
    """Return a non-mutating cycle dict view synchronizing active sub-cycle LIFO PnL and multi-cycle cumulative PnL."""
    lp_f = safe_float(raw_lifo_pnl, default=None)
    if lp_f is None:
        return dict(cyc)
    c_rpnl = safe_float(cyc.get("realized_pnl_usd"), default=None)
    if c_rpnl is None and abs(lp_f) < 0.01:
        return dict(cyc)
    out = {**cyc, "subcycle_realized_pnl_usd": round(lp_f, 2)}
    if include_cum and c_rpnl is not None:
        out.setdefault("cum_realized_pnl_usd", round(c_rpnl, 2))
    if abs(lp_f) >= 0.01:
        out["realized_pnl_usd"] = round(lp_f, 2)
    return out


def _sync_cycle_subcycle_realized_pnl(cyc: Dict[str, Any], raw_lifo_pnl: Any) -> None:
    lp_f = safe_float(raw_lifo_pnl, default=None)
    if lp_f is not None and (safe_float(cyc.get("realized_pnl_usd"), default=None) is not None or abs(lp_f) >= 0.01):
        cyc.update(compute_cycle_subcycle_realized_pnl_view(cyc, lp_f, include_cum=True))


def classify_reconciled_cycle_exit_kind(
    cur_exit_kind: Any,
    sell_px: float,
    ref_avg_px: Optional[float],
    *,
    sell_from_prior_cycle: bool = False,
    allow_stop_upgrade: bool = False,
    allow_scratch_stop_reclassify: Optional[bool] = None,
    allow_loss_reclassify: bool = True,
    lifo_pnl_usd: Optional[float] = None,
    pre_sell_buy_px: Optional[float] = None,
) -> Optional[str]:
    """Return updated `last_exit_kind` (`TP` or `REDUCE`) for an in-cycle fill, or None when unchanged/prior-cycle."""
    # BY DESIGN: Never reclassify a prior cycle's exit kind (e.g. Cycle 17 SL @ $68.90)
    # against a subsequent cycle's lower re-entry cost (e.g. Cycle 18 ENTRY @ $68.69).
    cur_kind = str(cur_exit_kind or "").strip().upper()
    if sell_px <= 0.0 or ref_avg_px is None or ref_avg_px <= 0.0 or (sell_from_prior_cycle and cur_kind):
        return None
    # BY DESIGN: When a sub-cycle dip tranche is profitably harvested via LIFO (lifo_pnl_usd >= $0.01
    # and sell_px beats the preceding buy tranche by >= 5 bps), removing the cheaper dip lot mechanically
    # raises the remaining core bag's avg_cost_px above sell_px -- preserve/restore TP rather than REDUCE.
    is_profitable_lifo_harvest = (
        lifo_pnl_usd is not None
        and lifo_pnl_usd >= 0.01
        and pre_sell_buy_px is not None
        and pre_sell_buy_px > 0.0
        and sell_px >= pre_sell_buy_px * 1.0005
    )
    if is_profitable_lifo_harvest:
        if not cur_kind or cur_kind == "REDUCE" or (allow_stop_upgrade and cur_kind in _STOP_EXIT_KINDS):
            return "TP"
        return None
    eff_scratch_reclassify = allow_stop_upgrade if allow_scratch_stop_reclassify is None else allow_scratch_stop_reclassify
    replaceable_loss_kinds = ("", "TP", *_STOP_EXIT_KINDS, "REDUCE") if allow_stop_upgrade else ("", "TP")
    is_loss_or_scratch = sell_px < ref_avg_px * 0.995 or (
        lifo_pnl_usd is not None
        and sell_px < ref_avg_px - 1e-6
        and (lifo_pnl_usd < 0.0 or (allow_stop_upgrade and lifo_pnl_usd <= 0.0))
    )
    if allow_loss_reclassify and is_loss_or_scratch and cur_kind in replaceable_loss_kinds:
        return "REDUCE"
    if sell_px >= ref_avg_px * 1.0005 and (
        not cur_kind or (allow_stop_upgrade and cur_kind in (*_STOP_EXIT_KINDS, "REDUCE"))
    ):
        return "TP"
    if eff_scratch_reclassify and not is_loss_or_scratch and sell_px >= ref_avg_px * 0.995 and cur_kind in _STOP_EXIT_KINDS:
        return "REDUCE"
    return None


class VenueCycleReconciliationEvaluator(PortfolioEvaluatorBase):
    """Concrete evaluator (Level 3) reconciling venue DCA cycles against recent fills and live wallet balances."""

    cls_name = "VenueCycleReconciliationEvaluator"

    @staticmethod
    def _reconcile_full_exit_or_external_buy(
        cyc: Dict[str, Any],
        ro_c: Dict[str, Any],
        *,
        c_sym: str,
        c_is_eq: bool,
        avg_dec: int,
        buys_after: List[Dict[str, Any]],
        buys_after_qty: float,
        live_held: Optional[float],
        rem_q_ro: float,
        ls_px: float,
        prices_and_trends: Dict[str, Any],
        reset_ro_fn: Any,
        sync_exit_fn: Any,
    ) -> None:
        px_c = resolve_symbol_price(ensure_equity_suffix(c_sym, is_equity=c_is_eq), prices_and_trends)
        eff_rem_wallet = (
            live_held
            if (live_held is not None and live_held > 1e-6)
            else (rem_q_ro if (live_held is None and rem_q_ro > 1e-6) else 0.0)
        )
        has_non_dust_wallet = eff_rem_wallet > 1e-6 and (px_c <= 0.0 or eff_rem_wallet * px_c >= 5.0)
        if buys_after:
            new_qty = buys_after_qty
            new_cost = sum(
                (safe_pos_float(b.get("qty"), default=0.0) or 0.0)
                * (safe_pos_float(b.get("price"), default=0.0) or 0.0)
                for b in buys_after
            )
            first_buy_px = safe_pos_float(buys_after[0].get("price"), default=0.0) or 0.0
            last_buy_px = safe_pos_float(buys_after[-1].get("price"), default=0.0) or 0.0
            _sync_cycle_wallet_qty_and_avg(
                cyc,
                qty=new_qty,
                avg_px=new_cost / new_qty,
                spot_px=px_c,
                avg_dec=avg_dec,
                extra_fields={
                    "cost_usd": round(new_cost, 2),
                    "entry_price": round(first_buy_px, avg_dec),
                    "last_buy_price": round(last_buy_px, avg_dec),
                    "dca_buys": max(0, len(buys_after) - 1),
                },
            )
            if eff_rem_wallet <= 1e-6 or abs(new_qty - eff_rem_wallet) <= max(1e-4, eff_rem_wallet * 0.02):
                reset_ro_fn()
        elif has_non_dust_wallet:
            eff_avg_w = (
                safe_pos_float(ro_c.get("active_avg_buy_px"), default=None)
                or safe_pos_float(cyc.get("avg_cost_px"), default=None)
                or safe_pos_float(cyc.get("entry_price"), default=None)
                or safe_pos_float(cyc.get("last_buy_price"), default=None)
            )
            _sync_cycle_wallet_qty_and_avg(cyc, qty=eff_rem_wallet, avg_px=eff_avg_w, spot_px=px_c, avg_dec=avg_dec)
            if (
                safe_pos_float(cyc.get("avg_cost_px"), default=None) is not None
                and safe_pos_float(cyc.get("entry_price"), default=None) is None
            ):
                cyc["entry_price"] = cyc["avg_cost_px"]
        else:
            reset_flat_cycle_state(cyc, qty=0.0, clear_peak=False)
        if ls_px > 0:
            cyc["last_sell_price"] = round(ls_px, avg_dec)
            sync_exit_fn(cyc, ls_px, safe_nonneg_float(cyc.get("qty"), default=0.0) or 0.0)
        if not has_non_dust_wallet and not buys_after:
            _clear_pos_pair(cyc)

    def _reconcile_single_venue_cycle(
        self,
        c_venue: str,
        c_sym: str,
        cyc: Dict[str, Any],
        avg_dec: int,
        v_ro_c: Dict[str, Any],
        live_held_by_venue_sym: Dict[tuple[str, str], float],
        prices_and_trends: Dict[str, Any],
        cyc_sell_ts_map: Dict[tuple[str, str], int],
    ) -> None:
        entry_ts_ms, sell_ts_ms = cyc.pop("_entry_ts_ms", None), cyc.pop("_last_sell_ts_ms", None)
        c_quotes = compatible_quote_suffixes(c_sym)
        c_is_eq = is_equity_venue_or_suffix(c_sym, c_venue)
        c_cands = filter_asset_class_variants(
            c_sym,
            (c_sym, *cache_symbol_variants(c_sym, include_base="USD" in c_quotes, quotes=c_quotes)),
            is_equity=c_is_eq,
        )
        if (entry_ts_i := safe_pos_int(entry_ts_ms, default=0) or 0) > 0:
            for cand in c_cands:
                cyc_sell_ts_map.setdefault((f"{c_venue}:entry", str(cand).upper()), entry_ts_i)
            cyc_sell_ts_map[(f"{c_venue}:entry", str(c_sym).upper())] = entry_ts_i
        if (sell_ts_i := safe_pos_int(sell_ts_ms, default=0) or 0) > 0:
            for cand in c_cands:
                cyc_sell_ts_map.setdefault((c_venue, str(cand).upper()), sell_ts_i)
            cyc_sell_ts_map[(c_venue, str(c_sym).upper())] = sell_ts_i
        ro_c = next((val for cand in c_cands if isinstance((val := casefold_get(v_ro_c, cand)), dict)), None)
        cyc_qty_cur = safe_nonneg_float(cyc.get("qty"), default=0.0) or 0.0
        if isinstance(ro_c, dict) and is_equity_venue(c_venue) and cyc_qty_cur > 1e-8:
            lb_ro, ls_ro = coerce_dict_maps(ro_c.get("last_buy"), ro_c.get("last_sell"))
            if ro_c.get("recent_buys") and (lb_px_ro := safe_pos_float(lb_ro.get("price"), default=None)) is not None:
                cyc["last_buy_price"] = round(lb_px_ro, avg_dec)
            if ro_c.get("recent_sells") and (ls_px_ro := safe_pos_float(ls_ro.get("price"), default=None)) is not None:
                cyc["last_sell_price"] = round(ls_px_ro, avg_dec)
        if not isinstance(ro_c, dict):
            return
        if (adopted_pnl := compute_adopted_cycle_sell_realized_pnl(cyc, ro_c, entry_ts_ms=entry_ts_i)) is not None:
            ro_c["lifo_realized_pnl_usd"] = adopted_pnl
        ls_c = ro_c.get("last_sell") if isinstance(ro_c.get("last_sell"), dict) else {}
        ls_ts_ms = safe_pos_float(ls_c.get("ts_ms"), default=0.0) or 0.0
        ls_qty = safe_pos_float(ls_c.get("qty"), default=0.0) or 0.0
        ls_px = safe_pos_float(ls_c.get("price"), default=0.0) or 0.0
        r_buys_c = ro_c.get("recent_buys") if isinstance(ro_c.get("recent_buys"), list) else []
        entry_ts_f = safe_pos_float(entry_ts_ms, default=None)
        sell_ts_f = safe_pos_float(sell_ts_ms, default=None)
        buys_after = [
            b for b in r_buys_c
            if isinstance(b, dict)
            and (safe_pos_float(b.get("ts_ms"), default=0.0) or 0.0) > ls_ts_ms
            and (safe_pos_float(b.get("qty"), default=0.0) or 0.0) > 0.0
            and (safe_pos_float(b.get("price"), default=0.0) or 0.0) > 0.0
        ]
        buys_after_qty = sum(safe_pos_float(b.get("qty"), default=0.0) or 0.0 for b in buys_after)
        post_sell_new_cycle = bool(
            entry_ts_f is not None
            and ls_ts_ms > 0.0
            and entry_ts_f > ls_ts_ms + 5000.0
            and buys_after
            and cyc_qty_cur <= buys_after_qty * 1.05
        )
        buys_before = (
            []
            if post_sell_new_cycle
            else [
                b for b in r_buys_c
                if isinstance(b, dict)
                and 0.0 < (safe_pos_float(b.get("ts_ms"), default=0.0) or 0.0) <= ls_ts_ms
                and (safe_pos_float(b.get("price"), default=0.0) or 0.0) > 0.0
            ]
        )
        reconciled_external_buy = bool(
            entry_ts_f is not None
            and not cyc.get("resting_orders")
            and buys_after
            and cyc_qty_cur > 1e-8
            and entry_ts_f > (safe_pos_float(buys_after[-1].get("ts_ms"), default=0.0) or 0.0) + 5000.0
            and abs(buys_after_qty - cyc_qty_cur) <= max(1e-4, cyc_qty_cur * 0.02)
        )
        rem_q_ro = safe_pos_float(ro_c.get("active_cycle_rem_qty"), default=0.0) or 0.0
        live_held = live_held_by_venue_sym.get((c_venue, str(c_sym).upper()))

        def _reset_post_sell_ro_cycle() -> None:
            ro_c["lifo_realized_pnl_usd"] = 0.0
            ro_c["recent_buys"] = buys_after[-4:]
            if isinstance(ro_c.get("open_lots"), list):
                ro_c["open_lots"] = [
                    lt for lt in ro_c["open_lots"]
                    if isinstance(lt, dict) and (safe_pos_float(lt.get("ts_ms"), default=0.0) or 0.0) > ls_ts_ms
                ]

        if post_sell_new_cycle and (
            live_held is None
            or live_held <= 1e-6
            or abs(buys_after_qty - live_held) <= max(1e-4, live_held * 0.02)
        ):
            _reset_post_sell_ro_cycle()
        has_pre_sell_rem = (
            buys_after_qty > 0.0
            and (cyc_qty_cur - buys_after_qty) > 1e-6
            and rem_q_ro > 1e-8
            and abs(rem_q_ro - cyc_qty_cur) <= max(1e-4, max(rem_q_ro, cyc_qty_cur) * 0.05)
        )
        already_deducted_partial = bool(
            not reconciled_external_buy
            and (not buys_after or ls_qty < cyc_qty_cur * 0.95 or has_pre_sell_rem)
            and cyc_qty_cur > 1e-8
            and (
                (sell_ts_f is not None and sell_ts_f >= ls_ts_ms - 5000.0 and (live_held is None or live_held > 1e-6))
                or (live_held is None and rem_q_ro > 1e-8 and abs(rem_q_ro - cyc_qty_cur) <= max(1e-4, max(rem_q_ro, cyc_qty_cur) * 0.05))
                or (live_held is not None and live_held > 1e-8 and abs(live_held - cyc_qty_cur) <= max(1e-4, max(live_held, cyc_qty_cur) * 0.05))
            )
        )

        def _sync_exit_kind(c_dict: Dict[str, Any], sell_p: float, rem_q: float) -> None:
            if sell_p <= 0.0 or (post_sell_new_cycle and str(c_dict.get("last_exit_kind") or "").strip()):
                return
            pre_sell_buy_px = safe_pos_float(buys_before[-1].get("price"), default=None) if buys_before else None
            pre_sell_ref = (pre_sell_buy_px or safe_pos_float(c_dict.get("entry_price"), default=None)) if buys_after else None
            ref_avg = (
                pre_sell_ref
                or safe_pos_float(ro_c.get("active_avg_buy_px"), default=None)
                or safe_pos_float(c_dict.get("avg_cost_px"), default=None)
                or safe_pos_float(c_dict.get("entry_price"), default=None)
                or safe_pos_float(c_dict.get("last_buy_price"), default=None)
            )
            is_newer_partial_sell = (
                not post_sell_new_cycle
                and rem_q > 1e-6
                and ls_ts_ms > 0.0
                and (
                    sell_ts_f is None
                    or sell_ts_f < ls_ts_ms - 5000.0
                    or (already_deducted_partial and sell_ts_f <= ls_ts_ms + 60000.0)
                )
            )
            new_kind = classify_reconciled_cycle_exit_kind(
                c_dict.get("last_exit_kind"),
                sell_p,
                ref_avg,
                sell_from_prior_cycle=post_sell_new_cycle,
                allow_stop_upgrade=is_newer_partial_sell,
                lifo_pnl_usd=safe_float(ro_c.get("lifo_realized_pnl_usd"), default=None),
                pre_sell_buy_px=pre_sell_buy_px,
            )
            if new_kind is not None:
                c_dict["last_exit_kind"] = new_kind

        if already_deducted_partial:
            if ls_px > 0:
                cyc["last_sell_price"] = round(ls_px, avg_dec)
                _sync_exit_kind(cyc, ls_px, cyc_qty_cur)
            if buys_after and buys_before:
                cyc["dca_buys"] = max(safe_nonneg_int(cyc.get("dca_buys"), default=0), len(buys_after))
            elif len(buys_after) >= 2 and not cyc.get("dca_buys"):
                cyc["dca_buys"] = len(buys_after) - 1
            return
        if entry_ts_f is None or cyc.get("resting_orders"):
            return
        if (
            not buys_after
            and ls_ts_ms > entry_ts_f
            and cyc_qty_cur > 1e-8
            and 0.0 < ls_qty < cyc_qty_cur - 1e-8
            and (sell_ts_f is None or sell_ts_f < ls_ts_ms - 5000.0)
            and (
                (live_held is not None and abs(live_held - (cyc_qty_cur - ls_qty)) <= max(1e-4, max(live_held, cyc_qty_cur - ls_qty) * 0.05))
                or (live_held is None and rem_q_ro > 1e-8 and abs(rem_q_ro - (cyc_qty_cur - ls_qty)) <= max(1e-4, max(rem_q_ro, cyc_qty_cur - ls_qty) * 0.05))
            )
        ):
            rem_after_sell = cyc_qty_cur - ls_qty
            avg_c = safe_pos_float(cyc.get("avg_cost_px"), default=None) or (
                (safe_pos_float(cyc.get("cost_usd"), default=0.0) or 0.0) / cyc_qty_cur
            )
            cyc["qty"] = round(rem_after_sell, 6)
            if avg_c and avg_c > 0:
                cyc["cost_usd"] = round(rem_after_sell * avg_c, 2)
            if ls_px > 0:
                cyc["last_sell_price"] = round(ls_px, avg_dec)
                _sync_exit_kind(cyc, ls_px, rem_after_sell)
        elif (ls_ts_ms > entry_ts_f and cyc_qty_cur > 1e-8 and ls_qty >= cyc_qty_cur * 0.95) or reconciled_external_buy:
            self._reconcile_full_exit_or_external_buy(
                cyc,
                ro_c,
                c_sym=c_sym,
                c_is_eq=c_is_eq,
                avg_dec=avg_dec,
                buys_after=buys_after,
                buys_after_qty=buys_after_qty,
                live_held=live_held,
                rem_q_ro=rem_q_ro,
                ls_px=ls_px,
                prices_and_trends=prices_and_trends,
                reset_ro_fn=_reset_post_sell_ro_cycle,
                sync_exit_fn=_sync_exit_kind,
            )
        elif (
            buys_after
            and cyc_qty_cur > 1e-8
            and ls_ts_ms > 0.0
            and (sell_ts_ms is None or safe_float(sell_ts_ms, 0.0) < ls_ts_ms - 5000.0)
        ):
            if ls_px > 0:
                cyc["last_sell_price"] = round(ls_px, avg_dec)
                _sync_exit_kind(cyc, ls_px, max(cyc_qty_cur, live_held or 0.0, rem_q_ro))
            if buys_before:
                cyc["dca_buys"] = max(safe_nonneg_int(cyc.get("dca_buys"), default=0), len(buys_after))
            elif len(buys_after) >= 2 and not cyc.get("dca_buys"):
                cyc["dca_buys"] = len(buys_after) - 1

    def evaluate(
        self,
        kraken_cycles: Dict[str, Dict[str, Any]],
        hyperliquid_cycles: Optional[Dict[str, Dict[str, Any]]] = None,
        t212_cycles: Optional[Dict[str, Dict[str, Any]]] = None,
        venue_recent_orders: Optional[Dict[str, Dict[str, Any]]] = None,
        live_held_by_venue_sym: Optional[Dict[tuple[str, str], float]] = None,
        prices_and_trends: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[tuple[str, str], int]:
        hyperliquid_cycles = hyperliquid_cycles or {}
        t212_cycles = t212_cycles or {}
        venue_recent_orders = venue_recent_orders or {}
        live_held_by_venue_sym = live_held_by_venue_sym or {}
        prices_and_trends = prices_and_trends or {}
        cyc_sell_ts_map: Dict[tuple[str, str], int] = {}
        for c_venue, cyc_map, avg_dec in (("kraken", kraken_cycles, 6), ("hyperliquid", hyperliquid_cycles, 6), ("t212", t212_cycles, 4)):
            if not isinstance(cyc_map, dict):
                continue
            v_ro_c = venue_recent_orders.get(c_venue, {})
            for c_sym, cyc in cyc_map.items():
                if isinstance(cyc, dict):
                    self._reconcile_single_venue_cycle(
                        c_venue, c_sym, cyc, avg_dec, v_ro_c, live_held_by_venue_sym, prices_and_trends, cyc_sell_ts_map
                    )
        return cyc_sell_ts_map


class PositionCostBasisEnrichmentEvaluator(PortfolioEvaluatorBase):
    """Concrete evaluator (Level 3) enriching tradable positions and venue cycles with cost basis, LIFO PnL, and trailing peaks."""

    cls_name = "PositionCostBasisEnrichmentEvaluator"

    @staticmethod
    def _refresh_position_spot_price(
        pos: Dict[str, Any],
        p_venue: str,
        p_sym: str,
        p_is_eq: bool,
        prices_and_trends: Dict[str, Any],
    ) -> float:
        pos_px_f = safe_float(pos.get("price"), 0.0)
        p_lookup_sym = ensure_equity_suffix(p_sym, is_equity=p_is_eq)
        cand_px = resolve_symbol_price(p_lookup_sym, prices_and_trends, explicit_quote=pos.get("quote"))
        if cand_px > 0 and (
            pos_px_f <= 0
            or (abs(pos_px_f - cand_px) > 1e-9 and not _prices_diverged(pos_px_f, cand_px, threshold=0.35 if p_is_eq else 0.10))
        ):
            pos_px_f = round(cand_px, MarketDataProvider.resolve_venue_position_price_decimals(p_venue))
            pos["price"] = pos_px_f
            if (fb_val := safe_float(pos.get("free_base") if pos.get("free_base") is not None else pos.get("free_base_qty"), -1.0)) >= 0:
                pos["value_usd"] = round(fb_val * cand_px, 2)
            if (lb_val := safe_pos_float(pos.get("locked_base_qty"), default=0.0) or 0.0) > 0:
                pos["locked_base_usd"] = round(lb_val * cand_px, 2)
            if (pk_val := safe_float(pos.get("trailing_peak"), 0.0)) > 0:
                if pk_val < cand_px:
                    pk_val = cand_px
                    pos["trailing_peak"] = round(pk_val, 6)
                pos["dd_from_peak_pct"] = pct_delta(cand_px, pk_val)
        return pos_px_f

    @staticmethod
    def _enrich_position_from_recent_orders(
        pos: Dict[str, Any],
        ro: Dict[str, Any],
        *,
        p_sym: str,
        p_quote_variants: tuple[str, ...] | list[str],
        pos_px_f: float,
        held_cur: float,
        is_flat_balance: bool,
        is_flat_after_exit: bool,
        prices_and_trends: Dict[str, Any],
        cycle_high_memo: Dict[tuple[str, int], float],
        now_ms: Optional[int] = None,
        archive_high_resolver: Optional[Callable[[Sequence[str], int, float], float]] = None,
    ) -> None:
        lb, ls = ro.get("last_buy"), ro.get("last_sell")
        if ro.get("last_action_side"):
            pos["last_action_side"] = str(ro.get("last_action_side")).upper()
        if is_flat_after_exit:
            reset_flat_position_and_recent_order_state(ro, pos, full_pos_clear=True)
        else:
            if prune_superseded_open_lots_to_held_qty(ro, held_cur):
                if abs(safe_float(ro.get("lifo_realized_pnl_usd"), 0.0) or 0.0) < 0.01:
                    pos.pop("lifo_realized_pnl_usd", None)
            set_pos_anchor(pos, "active_avg_buy_px", "pnl_vs_avg_pct", ro.get("active_avg_buy_px"), pos_px_f)
            set_pos_anchor(pos, "tactical_avg_buy_px", "pnl_vs_tactical_avg_pct", ro.get("tactical_avg_buy_px"), pos_px_f)
            sw_avg = safe_pos_float(ro.get("swing_subcycle_avg_px"), default=None)
            act_avg = safe_pos_float(ro.get("active_avg_buy_px"), default=None)
            if sw_avg is not None and (act_avg is None or abs(sw_avg - act_avg) / max(act_avg, 1e-9) >= 0.002):
                set_pos_anchor(pos, "swing_subcycle_avg_px", "pnl_vs_swing_avg_pct", sw_avg, pos_px_f)
            if isinstance(ro.get("open_lots"), list) and ro["open_lots"]:
                pos["open_lots"] = ro["open_lots"][-4:]
            if (lifo_pnl := safe_float(ro.get("lifo_realized_pnl_usd"), default=None)) is not None and abs(lifo_pnl) >= 0.01:
                pos["lifo_realized_pnl_usd"] = round(lifo_pnl, 2)
        lb_px = safe_pos_float(lb.get("price") if isinstance(lb, dict) else None, default=None)
        set_pos_anchor(pos, "last_buy_px", "pnl_vs_last_buy_pct", lb_px, pos_px_f)
        set_pos_anchor(pos, "last_sell_px", "chg_vs_last_sell_pct", ls.get("price") if isinstance(ls, dict) else None, pos_px_f)
        if isinstance(lb, dict) and (lb_ts := safe_pos_int(lb.get("ts_ms"), default=0) or 0) > 0:
            pos["last_buy_ts_ms"] = lb_ts
        if isinstance(ls, dict) and (ls_ts := safe_pos_int(ls.get("ts_ms"), default=0) or 0) > 0:
            pos["last_sell_ts_ms"] = ls_ts
        r_buys = ro.get("recent_buys") if isinstance(ro.get("recent_buys"), list) else []
        open_lots = ro.get("open_lots") if isinstance(ro.get("open_lots"), list) else []
        fresh_lots, newest_lot_ts = select_fresh_open_lots(
            open_lots,
            held_qty=held_cur,
            fallback_newest_ts_ms=(safe_pos_int(lb.get("ts_ms"), default=0) or 0) if isinstance(lb, dict) else 0,
            now_ms=now_ms,
        )
        if not is_flat_after_exit and held_cur > 1e-8:
            ro["held_qty"] = round(held_cur, 6)
        if not is_flat_after_exit and "open_lots" in pos:
            if fresh_lots:
                clipped_fresh = clip_open_lots_to_held_qty(fresh_lots, held_cur)
                pos["open_lots"] = clipped_fresh
                fresh_vwap, fresh_q = reconcile_fresh_lots_vwap(ro, open_lots, fresh_lots, held_cur)
                if held_cur > 1e-8 and fresh_q >= held_cur * 0.98:
                    ro["open_lots"] = clipped_fresh
                    open_lots = clipped_fresh
                if fresh_vwap is not None:
                    set_pos_anchor(pos, "active_avg_buy_px", "pnl_vs_avg_pct", fresh_vwap, pos_px_f, overwrite=True)
                    if (rec_lifo := safe_float(ro.get("lifo_realized_pnl_usd"), default=None)) is not None and abs(rec_lifo) >= 0.01:
                        pos["lifo_realized_pnl_usd"] = round(rec_lifo, 2)
                    else:
                        pos.pop("lifo_realized_pnl_usd", None)
                    if "tactical_avg_buy_px" not in ro:
                        _clear_pos_pair(pos, "tactical_avg_buy_px", "pnl_vs_tactical_avg_pct")
                    if (sw_cur := safe_pos_float(ro.get("swing_subcycle_avg_px"), default=None)) is not None and abs(
                        sw_cur - fresh_vwap
                    ) / max(fresh_vwap, 1e-9) < 0.002:
                        _clear_pos_pair(pos, "swing_subcycle_avg_px", "pnl_vs_swing_avg_pct")
            else:
                pos.pop("open_lots", None)
        low_buy_px = (
            min((safe_float(lot.get("entry_px"), 0.0) for lot in fresh_lots), default=0.0)
            if fresh_lots
            else min((safe_float(b.get("price"), 0.0) for b in r_buys if isinstance(b, dict) and safe_float(b.get("price"), 0.0) > 0), default=0.0)
        )
        if lb_px is not None and lb_px > 0:
            low_buy_px = min(low_buy_px, lb_px) if low_buy_px > 0 else lb_px
        if low_buy_px > 0 and not is_flat_after_exit:
            set_pos_anchor(pos, "lowest_buy_px", "pnl_vs_lowest_buy_pct", low_buy_px, pos_px_f)
        if held_cur > 1e-8 and not is_flat_balance and not is_flat_after_exit and pos_px_f > 0.0:
            open_lot_ts_vals = [
                t for x in open_lots
                if isinstance(x, dict) and (t := safe_pos_int(x.get("ts_ms"), default=0) or 0) > 0
            ]
            oldest_pos_ts = min(open_lot_ts_vals) if open_lot_ts_vals else newest_lot_ts
            eff_now_ms = now_ms if (now_ms is not None and now_ms > 0) else math.trunc(resolve_now_ts(None) * 1000)
            pos_age_ms = (eff_now_ms - oldest_pos_ts) if oldest_pos_ts > 0 else 0
            cur_pk = safe_pos_float(pos.get("trailing_peak"), default=None)
            act_avg_pk = safe_pos_float(pos.get("active_avg_buy_px"), default=None)
            max_lot_px = max(
                (
                    first_pos_float(lt.get("entry_px"), lt.get("price"), default=0.0) or 0.0
                    for lt in open_lots
                    if isinstance(lt, dict)
                ),
                default=0.0,
            )
            entry_floor_pk = max(act_avg_pk or 0.0, max_lot_px)
            pk_below_entry = bool(
                cur_pk is not None
                and entry_floor_pk > 0.0
                and cur_pk < entry_floor_pk * (1.0 - 1e-5)
            )
            pk_is_missing_or_unwarmed = (
                cur_pk is None
                or pk_below_entry
                or (
                    act_avg_pk is not None
                    and abs(cur_pk - act_avg_pk) <= max(1e-6, max(cur_pk, act_avg_pk) * 1e-5)
                )
                or abs(cur_pk - pos_px_f) <= max(1e-6, max(cur_pk, pos_px_f) * 1e-5)
            )
            ls_ts_ms = (safe_pos_int(ls.get("ts_ms"), default=0) or 0) if isinstance(ls, dict) else 0
            ls_px_pk = (
                (safe_pos_float(pos.get("last_sell_px"), default=0.0) or 0.0)
                if oldest_pos_ts > 0 and ls_ts_ms >= oldest_pos_ts
                else 0.0
            )
            healed_from_archive = False
            if 0 < pos_age_ms <= 90 * 86400 * 1000:
                hi_since = _resolve_cycle_high_since(
                    p_sym,
                    p_quote_variants,
                    oldest_pos_ts,
                    prices_and_trends,
                    memo=cycle_high_memo,
                    now_ms=eff_now_ms,
                    archive_high_resolver=archive_high_resolver,
                    allow_24h_fallback=pk_is_missing_or_unwarmed,
                )
                ref_pk_anchor = max(pos_px_f, entry_floor_pk, ls_px_pk)
                if hi_since > 0.0 and not _prices_diverged(ref_pk_anchor, hi_since, threshold=0.35):
                    seed_pk = max(hi_since, ls_px_pk, pos_px_f, cur_pk or 0.0, entry_floor_pk)
                    if cur_pk is None or pk_below_entry or seed_pk > cur_pk + 1e-9:
                        set_pos_anchor(pos, "trailing_peak", "dd_from_peak_pct", seed_pk, pos_px_f, overwrite=True)
                        healed_from_archive = True
            if pk_below_entry and not healed_from_archive:
                floor_seed_pk = max(entry_floor_pk, ls_px_pk, pos_px_f, cur_pk or 0.0)
                set_pos_anchor(pos, "trailing_peak", "dd_from_peak_pct", floor_seed_pk, pos_px_f, overwrite=True)

    @staticmethod
    def _reconcile_position_with_venue_cycle(
        pos: Dict[str, Any],
        cyc: Dict[str, Any],
        *,
        p_venue: str,
        p_sym: str,
        p_quote_variants: tuple[str, ...] | list[str],
        pos_px_f: float,
        fb_cur: float,
        lb_cur: float,
        held_cur: float,
        min_notional_f: float,
        is_flat_balance: bool,
        is_flat_after_exit: bool,
        last_side_ro: str,
        ro: Optional[Dict[str, Any]],
        recent_orders: Dict[str, Any],
        v_ro_map: Dict[str, Any],
        cyc_sell_ts_map: Dict[tuple[str, str], int],
        prices_and_trends: Dict[str, Any],
        cycle_high_memo: Dict[tuple[str, int], float],
        now_ms: Optional[int] = None,
        archive_high_resolver: Optional[Callable[[Sequence[str], int, float], float]] = None,
    ) -> tuple[float, float, bool, bool, Optional[Dict[str, Any]]]:
        cyc_qty = safe_nonneg_float(cyc.get("qty"), default=None)
        c_pk_orig = safe_pos_float(cyc.get("pos_peak"), default=0.0) or 0.0
        p_pk_orig = safe_pos_float(pos.get("trailing_peak"), default=0.0) or 0.0
        raw_pk_orig = max(c_pk_orig, p_pk_orig) if max(c_pk_orig, p_pk_orig) > 0.0 else None
        if (
            held_cur > 1e-8
            and not is_flat_balance
            and ((cyc_qty is not None and cyc_qty > 1e-8) or pos.get("active_avg_buy_px") is not None)
        ):
            if cyc_qty is None or abs(cyc_qty - held_cur) > 1e-6:
                cyc_qty = round(held_cur, 6)
                cyc["qty"] = cyc_qty
            eff_avg_cost = (
                (
                    safe_pos_float(cyc.get("avg_cost_px"), default=None)
                    or safe_pos_float(pos.get("active_avg_buy_px"), default=None)
                )
                if is_equity_venue(p_venue)
                else (
                    safe_pos_float(pos.get("active_avg_buy_px"), default=None)
                    or safe_pos_float(cyc.get("avg_cost_px"), default=None)
                    or safe_pos_float(cyc.get("entry_price"), default=None)
                )
            )
            if eff_avg_cost is not None and eff_avg_cost > 0.0:
                cyc["avg_cost_px"] = round(eff_avg_cost, 6)
                cyc["cost_usd"] = round(cyc_qty * eff_avg_cost, 2)
                if pos_px_f > 0.0:
                    cyc["pnl_vs_avg_pct"] = pct_delta(pos_px_f, eff_avg_cost)
                    cyc["dd_pct"] = cyc["pnl_vs_avg_pct"]
            c_pk_val = safe_pos_float(cyc.get("pos_peak"), default=0.0) or 0.0
            p_pk_val = safe_pos_float(pos.get("trailing_peak"), default=0.0) or 0.0
            if pos_px_f > 0.0 and max(c_pk_val, p_pk_val) > 0.0:
                eff_peak = max(c_pk_val, p_pk_val, pos_px_f)
                cyc["pos_peak"] = round(eff_peak, 6)
                cyc["dd_from_peak_pct"] = pct_delta(pos_px_f, eff_peak)
        if pos.get("free_base") is None and cyc_qty is not None:
            pos["free_base"] = round(cyc_qty, 6)
            fb_cur = cyc_qty
            held_cur = fb_cur + lb_cur
            is_flat_balance = held_cur <= 1e-8 or (pos_px_f > 0.0 and held_cur * pos_px_f < min_notional_f)
            is_flat_after_exit = is_flat_balance and last_side_ro == "SELL"
            if is_flat_balance:
                reset_flat_position_and_recent_order_state(None, pos, full_pos_clear=False)
            if pos_px_f > 0:
                pos["value_usd"] = round(cyc_qty * pos_px_f, 2)
        cyc_has_open_qty = (cyc_qty > 1e-8) if cyc_qty is not None else (not is_flat_balance)
        cyc_flat = is_flat_balance and not cyc_has_open_qty
        if (is_flat_after_exit or cyc_flat) and not cyc.get("resting_orders"):
            reset_flat_cycle_state(cyc, qty=fb_cur, clear_peak=True)
            reset_flat_position_and_recent_order_state(ro, pos, full_pos_clear=True)
            if is_flat_after_exit and pos.get("last_sell_px") is not None:
                cyc["last_sell_price"] = pos["last_sell_px"]
        elif cyc_flat:
            reset_flat_position_and_recent_order_state(None, pos, full_pos_clear=False)
            _clear_pos_pair(cyc)
        elif not is_flat_after_exit and cyc_has_open_qty:
            cyc_avg = first_pos_float(cyc.get("avg_cost_px"), cyc.get("entry_price"), cyc.get("last_buy_price"))
            set_pos_anchor(
                pos, "active_avg_buy_px", "pnl_vs_avg_pct", cyc_avg, pos_px_f,
                overwrite=(is_equity_venue(p_venue) and cyc.get("avg_cost_px") is not None),
            )
            ro = _populate_cycle_fallback_recent_order(
                p_venue, p_sym, cyc, cyc_has_open_qty, ro, recent_orders, v_ro_map, cyc_sell_ts_map
            )
            entry_ts_adopt = next(
                (
                    ts_e
                    for cand_e in (p_sym, *p_quote_variants)
                    if (ts_e := cyc_sell_ts_map.get((f"{p_venue}:entry", str(cand_e).upper())))
                ),
                0,
            )
            if isinstance(ro, dict) and (
                adopted_pnl_pos := compute_adopted_cycle_sell_realized_pnl(cyc, ro, entry_ts_ms=entry_ts_adopt)
            ) is not None:
                ro["lifo_realized_pnl_usd"] = adopted_pnl_pos
                pos["lifo_realized_pnl_usd"] = adopted_pnl_pos
            _sync_cycle_subcycle_realized_pnl(
                cyc,
                pos.get("lifo_realized_pnl_usd")
                if pos.get("lifo_realized_pnl_usd") is not None
                else (ro.get("lifo_realized_pnl_usd") if isinstance(ro, dict) else None),
            )
            if isinstance(ro, dict) and (tac_avg_c := safe_pos_float(ro.get("tactical_avg_buy_px"), default=None)) is not None:
                set_pos_anchor(pos, "tactical_avg_buy_px", "pnl_vs_tactical_avg_pct", tac_avg_c, pos_px_f, overwrite=False)
            if isinstance(ro, dict) and (sw_avg_c := safe_pos_float(ro.get("swing_subcycle_avg_px"), default=None)) is not None:
                eff_act_avg = safe_pos_float(pos.get("active_avg_buy_px"), default=None)
                if eff_act_avg is None or abs(sw_avg_c - eff_act_avg) / max(eff_act_avg, 1e-9) >= 0.002:
                    set_pos_anchor(pos, "swing_subcycle_avg_px", "pnl_vs_swing_avg_pct", sw_avg_c, pos_px_f)
            set_pos_anchor(pos, "cycle_avg_cost_px", "pnl_vs_cycle_cost_pct", cyc.get("avg_cost_px"), pos_px_f, overwrite=False)
            c_pk_sync = safe_pos_float(cyc.get("pos_peak"), default=0.0) or 0.0
            p_pk_sync = safe_pos_float(pos.get("trailing_peak"), default=0.0) or 0.0
            if c_pk_sync > 0.0:
                set_pos_anchor(
                    pos, "trailing_peak", "dd_from_peak_pct", max(c_pk_sync, p_pk_sync), pos_px_f, overwrite=(c_pk_sync > p_pk_sync)
                )
            is_short_cyc = str(cyc.get("direction") or "").strip().upper() == "SHORT"
            if pos_px_f > 0.0 and not is_short_cyc:
                cur_pk_c = safe_pos_float(pos.get("trailing_peak"), default=None)
                act_avg_c = first_pos_float(pos.get("active_avg_buy_px"), cyc.get("avg_cost_px"), cyc.get("entry_price"))
                c_entry_c = safe_pos_float(cyc.get("entry_price"), default=None)
                ro_lots_c = ro.get("open_lots") if isinstance(ro, dict) and isinstance(ro.get("open_lots"), list) else []
                max_lot_px_c = max(
                    (
                        first_pos_float(lt.get("entry_px"), lt.get("price"), default=0.0) or 0.0
                        for lt in ro_lots_c
                        if isinstance(lt, dict)
                    ),
                    default=0.0,
                )
                entry_floor_c = max(act_avg_c or 0.0, c_entry_c or 0.0, max_lot_px_c)
                pk_below_entry_c = bool(
                    raw_pk_orig is not None
                    and entry_floor_c > 0.0
                    and raw_pk_orig < entry_floor_c * (1.0 - 1e-5)
                )
                pk_unwarmed_c = bool(
                    raw_pk_orig is None
                    or pk_below_entry_c
                    or (act_avg_c is not None and abs(raw_pk_orig - act_avg_c) <= max(1e-6, max(raw_pk_orig, act_avg_c) * 1e-5))
                    or (c_entry_c is not None and abs(raw_pk_orig - c_entry_c) <= max(1e-6, max(raw_pk_orig, c_entry_c) * 1e-5))
                    or abs(raw_pk_orig - pos_px_f) <= max(1e-6, max(raw_pk_orig, pos_px_f) * 1e-5)
                )
                oldest_c_ts_p = _extract_oldest_cycle_lot_ts_ms(
                    ro, fallback_ts_ms=cyc_sell_ts_map.get((f"{p_venue}:entry", p_sym)) or 0
                )
                eff_now_ms_p = now_ms if (now_ms is not None and now_ms > 0) else math.trunc(resolve_now_ts(None) * 1000)
                c_age_ms_p = (eff_now_ms_p - oldest_c_ts_p) if oldest_c_ts_p > 0 else 0
                healed_c_archive = False
                if 0 < c_age_ms_p <= 90 * 86400 * 1000:
                    hi_since_p = _resolve_cycle_high_since(
                        p_sym,
                        p_quote_variants,
                        oldest_c_ts_p,
                        prices_and_trends,
                        memo=cycle_high_memo,
                        now_ms=eff_now_ms_p,
                        archive_high_resolver=archive_high_resolver,
                        allow_24h_fallback=pk_unwarmed_c,
                    )
                    ref_pk_anchor_p = max(pos_px_f, entry_floor_c, c_pk_sync)
                    if hi_since_p > 0.0 and not _prices_diverged(ref_pk_anchor_p, hi_since_p, threshold=0.35):
                        seed_pk_p = max(hi_since_p, pos_px_f, cur_pk_c or 0.0, entry_floor_c, c_pk_sync)
                        if cur_pk_c is None or pk_below_entry_c or seed_pk_p > max(cur_pk_c, c_pk_sync) + 1e-9:
                            set_pos_anchor(pos, "trailing_peak", "dd_from_peak_pct", seed_pk_p, pos_px_f, overwrite=True)
                            cyc["pos_peak"] = round(seed_pk_p, 6)
                            cyc["dd_from_peak_pct"] = pct_delta(pos_px_f, seed_pk_p)
                            healed_c_archive = True
                if pk_below_entry_c and not healed_c_archive:
                    floor_pk_p = max(entry_floor_c, pos_px_f, cur_pk_c or 0.0, c_pk_sync)
                    set_pos_anchor(pos, "trailing_peak", "dd_from_peak_pct", floor_pk_p, pos_px_f, overwrite=True)
                    cyc["pos_peak"] = round(floor_pk_p, 6)
                    cyc["dd_from_peak_pct"] = pct_delta(pos_px_f, floor_pk_p)
        set_pos_anchor(pos, "last_buy_px", "pnl_vs_last_buy_pct", cyc.get("last_buy_price"), pos_px_f, overwrite=False)
        set_pos_anchor(pos, "last_sell_px", "chg_vs_last_sell_pct", cyc.get("last_sell_price"), pos_px_f, overwrite=False)
        has_ro_buys = isinstance(ro, dict) and bool(ro.get("recent_buys"))
        has_ro_sells = isinstance(ro, dict) and bool(ro.get("recent_sells"))
        is_crypto_cyc_venue = uses_cycle_state_files(p_venue) and not is_equity_venue(p_venue)
        if pos.get("last_buy_px") is not None and (cyc.get("last_buy_price") is None or is_crypto_cyc_venue or has_ro_buys):
            cyc["last_buy_price"] = pos["last_buy_px"]
        if pos.get("last_sell_px") is not None and (cyc.get("last_sell_price") is None or is_crypto_cyc_venue or has_ro_sells):
            prev_cyc_sell = safe_pos_float(cyc.get("last_sell_price"), default=None)
            new_cyc_sell = safe_pos_float(pos.get("last_sell_px"), default=None)
            cyc["last_sell_price"] = pos["last_sell_px"]
            entry_ts_cyc = next(
                (
                    ts_e
                    for cand_e in (p_sym, *p_quote_variants)
                    if (ts_e := cyc_sell_ts_map.get((f"{p_venue}:entry", str(cand_e).upper())))
                ),
                0,
            )
            ro_ls_ts = safe_pos_int((ro.get("last_sell") if isinstance(ro, dict) and isinstance(ro.get("last_sell"), dict) else {}).get("ts_ms"), default=0) or 0
            ro_lb_ts = safe_pos_int((ro.get("last_buy") if isinstance(ro, dict) and isinstance(ro.get("last_buy"), dict) else {}).get("ts_ms"), default=0) or 0
            sell_from_prior_cycle = (
                (entry_ts_cyc > 0 and 0 < ro_ls_ts < entry_ts_cyc - 5000)
                or (
                    entry_ts_cyc <= 0
                    and 0 < ro_ls_ts < ro_lb_ts - 5000
                    and safe_nonneg_int(cyc.get("dca_buys"), default=0) == 0
                )
            )
            if new_cyc_sell is not None and not sell_from_prior_cycle:
                ref_sell_avg = first_pos_float(
                    pos.get("active_avg_buy_px"),
                    cyc.get("avg_cost_px"),
                    cyc.get("entry_price"),
                )
                sell_changed = prev_cyc_sell is None or abs(new_cyc_sell - prev_cyc_sell) > max(1e-5, prev_cyc_sell * 0.0002)
                in_cycle_sell_verified = (
                    (entry_ts_cyc > 0 and ro_ls_ts >= entry_ts_cyc - 5000)
                    or (entry_ts_cyc <= 0 and 0 < ro_lb_ts <= ro_ls_ts)
                )
                pre_sell_buy_px_p: Optional[float] = None
                if isinstance(ro, dict):
                    r_buys_p = [
                        b for b in (ro.get("recent_buys") or ())
                        if isinstance(b, dict)
                        and (safe_pos_float(b.get("price"), default=0.0) or 0.0) > 0.0
                        and (ro_ls_ts <= 0 or (safe_pos_int(b.get("ts_ms"), default=0) or 0) <= ro_ls_ts)
                    ]
                    if r_buys_p:
                        pre_sell_buy_px_p = safe_pos_float(r_buys_p[-1].get("price"), default=None)
                    elif 0 < ro_lb_ts <= ro_ls_ts and isinstance(ro.get("last_buy"), dict):
                        pre_sell_buy_px_p = safe_pos_float(ro["last_buy"].get("price"), default=None)
                lifo_pnl_p = safe_float(
                    pos.get("lifo_realized_pnl_usd")
                    if pos.get("lifo_realized_pnl_usd") is not None
                    else (ro.get("lifo_realized_pnl_usd") if isinstance(ro, dict) else None),
                    default=None,
                )
                cyc_rpnl_p = safe_float(cyc.get("realized_pnl_usd"), default=0.0) or 0.0
                flat_loss_tp_mismatch = bool(
                    is_flat_balance
                    and in_cycle_sell_verified
                    and ref_sell_avg is None
                    and pre_sell_buy_px_p is not None
                    and pre_sell_buy_px_p > 0.0
                    and str(cyc.get("last_exit_kind") or "").strip().upper() == "TP"
                    and new_cyc_sell < pre_sell_buy_px_p * 0.995
                    and (lifo_pnl_p < 0.0 if lifo_pnl_p is not None else cyc_rpnl_p < 0.0)
                )
                eff_ref_sell_avg = pre_sell_buy_px_p if flat_loss_tp_mismatch else ref_sell_avg
                new_exit_k = classify_reconciled_cycle_exit_kind(
                    cyc.get("last_exit_kind"),
                    new_cyc_sell,
                    eff_ref_sell_avg,
                    sell_from_prior_cycle=sell_from_prior_cycle,
                    allow_stop_upgrade=sell_changed or in_cycle_sell_verified,
                    allow_scratch_stop_reclassify=sell_changed,
                    allow_loss_reclassify=sell_changed or flat_loss_tp_mismatch,
                    lifo_pnl_usd=lifo_pnl_p,
                    pre_sell_buy_px=pre_sell_buy_px_p,
                )
                if new_exit_k is not None:
                    cyc["last_exit_kind"] = new_exit_k
        return fb_cur, held_cur, is_flat_balance, is_flat_after_exit, ro

    @staticmethod
    def _enrich_unmatched_venue_cycles(
        venue_recent_orders: Dict[str, Dict[str, Any]],
        recent_orders: Dict[str, Any],
        kraken_cycles: Dict[str, Dict[str, Any]],
        hyperliquid_cycles: Dict[str, Dict[str, Any]],
        t212_cycles: Dict[str, Dict[str, Any]],
        seen_venue_syms: set[tuple[str, str]],
        cyc_sell_ts_map: Dict[tuple[str, str], int],
        prices_and_trends: Dict[str, Any],
        cycle_high_memo: Dict[tuple[str, int], float],
        now_ms: Optional[int] = None,
        archive_high_resolver: Optional[Callable[[Sequence[str], int, float], float]] = None,
    ) -> None:
        eff_now_ms_u = now_ms if (now_ms is not None and now_ms > 0) else math.trunc(resolve_now_ts(None) * 1000)
        for c_venue, cyc_map in (("t212", t212_cycles), ("kraken", kraken_cycles), ("hyperliquid", hyperliquid_cycles)):
            if not isinstance(cyc_map, dict):
                continue
            v_ro_map = venue_recent_orders.setdefault(c_venue, {}) if isinstance(venue_recent_orders, dict) else {}
            for c_sym, cyc in cyc_map.items():
                if not isinstance(cyc, dict):
                    continue
                c_sym_u = str(c_sym or "").strip().upper()
                if not c_sym_u or (c_venue, c_sym_u) in seen_venue_syms:
                    continue
                cyc_qty = safe_nonneg_float(cyc.get("qty"), default=0.0) or 0.0
                if cyc_qty <= 1e-8:
                    continue
                c_quotes = compatible_quote_suffixes(c_sym_u)
                c_quote_variants = filter_asset_class_variants(
                    c_sym_u,
                    cache_symbol_variants(c_sym_u, include_base="USD" in c_quotes, quotes=c_quotes),
                    is_equity=is_equity_venue_or_suffix(c_sym_u, c_venue),
                )
                ro = next((val for cand in (c_sym_u, *c_quote_variants) if isinstance((val := casefold_get(v_ro_map, cand)), dict)), None)
                if ro is None and isinstance(recent_orders, dict):
                    ro = next(
                        (
                            val
                            for cand in (c_sym_u, *c_quote_variants)
                            if isinstance((val := casefold_get(recent_orders, cand)), dict)
                            and normalize_venue_name(val.get("venue") or c_venue) == c_venue
                        ),
                        None,
                    )
                ro = _populate_cycle_fallback_recent_order(
                    c_venue, c_sym_u, cyc, True, ro, recent_orders, v_ro_map, cyc_sell_ts_map
                )
                if isinstance(ro, dict) and (
                    adopted_pnl_u := compute_adopted_cycle_sell_realized_pnl(
                        cyc, ro, entry_ts_ms=cyc_sell_ts_map.get((f"{c_venue}:entry", c_sym_u)) or 0
                    )
                ) is not None:
                    ro["lifo_realized_pnl_usd"] = adopted_pnl_u
                _sync_cycle_subcycle_realized_pnl(cyc, ro.get("lifo_realized_pnl_usd") if isinstance(ro, dict) else None)
                c_is_eq = is_equity_venue_or_suffix(c_sym_u, c_venue)
                c_px = resolve_symbol_price(
                    ensure_equity_suffix(c_sym_u, is_equity=c_is_eq),
                    prices_and_trends,
                )
                if c_px > 0.0:
                    c_avg = first_pos_float(cyc.get("avg_cost_px"), cyc.get("entry_price"))
                    c_entry = safe_pos_float(cyc.get("entry_price"), default=None)
                    c_pk = safe_pos_float(cyc.get("pos_peak"), default=None)
                    oldest_c_ts = _extract_oldest_cycle_lot_ts_ms(
                        ro, fallback_ts_ms=cyc_sell_ts_map.get((f"{c_venue}:entry", c_sym_u)) or 0
                    )
                    c_age_ms = (eff_now_ms_u - oldest_c_ts) if oldest_c_ts > 0 else 0
                    c_pk_unwarmed = c_pk is None or abs(c_pk - c_px) <= max(1e-6, max(c_pk, c_px) * 1e-5)
                    if 0 < c_age_ms <= 90 * 86400 * 1000:
                        hi_24h_c = _resolve_cycle_high_since(
                            c_sym_u,
                            c_quote_variants,
                            oldest_c_ts,
                            prices_and_trends,
                            memo=cycle_high_memo,
                            now_ms=eff_now_ms_u,
                            archive_high_resolver=archive_high_resolver,
                            allow_24h_fallback=c_pk_unwarmed,
                        )
                        ls_c_d = ro.get("last_sell") if isinstance(ro, dict) and isinstance(ro.get("last_sell"), dict) else {}
                        ls_c_ts = safe_pos_int(ls_c_d.get("ts_ms"), default=0) or 0
                        ls_c_px = (first_pos_float(cyc.get("last_sell_price"), ls_c_d.get("price"), default=0.0) or 0.0) if ls_c_ts >= oldest_c_ts else 0.0
                        ref_pk_anchor_c = max(c_px, c_avg or 0.0, c_entry or 0.0, ls_c_px, c_pk or 0.0)
                        if hi_24h_c > 0.0 and not _prices_diverged(ref_pk_anchor_c, hi_24h_c, threshold=0.35):
                            c_pk = max(
                                hi_24h_c,
                                ls_c_px,
                                c_px,
                                c_pk or 0.0,
                                c_avg or 0.0,
                                c_entry or 0.0,
                            )
                    if c_pk is not None and c_pk > 0.0:
                        eff_c_pk = max(c_pk, c_px)
                        cyc["pos_peak"] = round(eff_c_pk, 6)
                        cyc["dd_from_peak_pct"] = pct_delta(c_px, eff_c_pk)

    def evaluate(
        self,
        tradable_positions: List[Dict[str, Any]],
        prices_and_trends: Optional[Dict[str, Any]] = None,
        inst_by_sym: Optional[Dict[str, Any]] = None,
        venue_recent_orders: Optional[Dict[str, Dict[str, Any]]] = None,
        recent_orders: Optional[Dict[str, Any]] = None,
        kraken_cycles: Optional[Dict[str, Dict[str, Any]]] = None,
        hyperliquid_cycles: Optional[Dict[str, Dict[str, Any]]] = None,
        t212_cycles: Optional[Dict[str, Dict[str, Any]]] = None,
        cyc_sell_ts_map: Optional[Dict[tuple[str, str], int]] = None,
        *,
        gateway_max_usd: float = 2000.0,
        gateway_min_usd: float = 0.0,
        now_ts: Optional[float] = None,
        archive_high_resolver: Optional[Callable[[Sequence[str], int, float], float]] = None,
        fee_spec_resolver: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        prices_and_trends = prices_and_trends or {}
        inst_by_sym = inst_by_sym or {}
        eff_now_ms = math.trunc(resolve_now_ts(now_ts) * 1000)
        venue_recent_orders, recent_orders, kraken_cycles, hyperliquid_cycles, t212_cycles, cyc_sell_ts_map = coerce_dict_maps(
            venue_recent_orders, recent_orders, kraken_cycles, hyperliquid_cycles, t212_cycles, cyc_sell_ts_map
        )
        seen_venue_syms: set[tuple[str, str]] = set()
        cycle_high_memo: Dict[tuple[str, int], float] = {}
        for pos in tradable_positions:
            if not isinstance(pos, dict):
                continue
            p_sym = str(pos.get("symbol") or "").upper()
            p_venue = normalize_venue_name(pos.get("venue"))
            p_is_eq = is_equity_venue_or_suffix(p_sym, p_venue)
            p_quotes = compatible_quote_suffixes(p_sym, pos.get("quote"))
            p_quote_variants = filter_asset_class_variants(
                p_sym,
                cache_symbol_variants(p_sym, include_base="USD" in p_quotes, quotes=p_quotes),
                is_equity=p_is_eq,
            )
            if p_venue and p_sym:
                for cand_vs in (p_sym, *p_quote_variants):
                    seen_venue_syms.add((p_venue, str(cand_vs).upper()))
            p_variants = (*p_quote_variants, *filter_asset_class_variants(p_sym, cache_symbol_variants(p_sym), is_equity=p_is_eq))
            pos_px_f = self._refresh_position_spot_price(pos, p_venue, p_sym, p_is_eq, prices_and_trends)
            v_ro_map = venue_recent_orders.get(p_venue, {})
            ro = next((val for cand in p_quote_variants if isinstance((val := casefold_get(v_ro_map, cand)), dict)), None)
            fb_cur = safe_float(
                pos.get("free_base") if pos.get("free_base") is not None else pos.get("free_base_qty"),
                -1.0,
            )
            lb_cur = safe_pos_float(pos.get("locked_base_qty"), default=0.0) or 0.0
            held_cur = (fb_cur + lb_cur) if fb_cur >= 0.0 else (lb_cur if lb_cur > 0.0 else -1.0)
            min_notional_f = max(1.0, first_pos_float(pos.get("exchange_min_notional_usd"), pos.get("min_notional_usd"), default=1.0) or 1.0)
            is_flat_balance = held_cur >= 0.0 and (held_cur <= 1e-8 or (pos_px_f > 0.0 and held_cur * pos_px_f < min_notional_f))
            if is_flat_balance:
                reset_flat_position_and_recent_order_state(None, pos, full_pos_clear=False)
            last_side_ro = str(ro.get("last_action_side") or "").upper() if isinstance(ro, dict) else ""
            is_flat_after_exit = is_flat_balance and last_side_ro == "SELL"
            if isinstance(ro, dict):
                self._enrich_position_from_recent_orders(
                    pos,
                    ro,
                    p_sym=p_sym,
                    p_quote_variants=p_quote_variants,
                    pos_px_f=pos_px_f,
                    held_cur=held_cur,
                    is_flat_balance=is_flat_balance,
                    is_flat_after_exit=is_flat_after_exit,
                    prices_and_trends=prices_and_trends,
                    cycle_high_memo=cycle_high_memo,
                    now_ms=eff_now_ms,
                    archive_high_resolver=archive_high_resolver,
                )
            for cyc_map in {"hyperliquid": (hyperliquid_cycles,), "t212": (t212_cycles,), "kraken": (kraken_cycles,)}.get(p_venue, ()):
                cyc = next((val for cand in (p_sym, *p_quote_variants) if isinstance((val := casefold_get(cyc_map, cand)), dict)), None)
                if isinstance(cyc, dict):
                    fb_cur, held_cur, is_flat_balance, is_flat_after_exit, ro = self._reconcile_position_with_venue_cycle(
                        pos,
                        cyc,
                        p_venue=p_venue,
                        p_sym=p_sym,
                        p_quote_variants=p_quote_variants,
                        pos_px_f=pos_px_f,
                        fb_cur=fb_cur,
                        lb_cur=lb_cur,
                        held_cur=held_cur,
                        min_notional_f=min_notional_f,
                        is_flat_balance=is_flat_balance,
                        is_flat_after_exit=is_flat_after_exit,
                        last_side_ro=last_side_ro,
                        ro=ro,
                        recent_orders=recent_orders,
                        v_ro_map=v_ro_map,
                        cyc_sell_ts_map=cyc_sell_ts_map,
                        prices_and_trends=prices_and_trends,
                        cycle_high_memo=cycle_high_memo,
                        now_ms=eff_now_ms,
                        archive_high_resolver=archive_high_resolver,
                    )
            exact_sym_sp = (prices_and_trends.get(p_sym) or {}).get("spread_bps") if isinstance(prices_and_trends.get(p_sym), dict) else None
            sym_spread = (
                exact_sym_sp
                if exact_sym_sp is not None
                else (
                    pos.get("spread_bps")
                    if pos.get("spread_bps") is not None
                    else next(
                        (val.get("spread_bps") for c in p_variants if isinstance((val := casefold_get(prices_and_trends, c)), dict) and val.get("spread_bps") is not None),
                        None,
                    )
                )
            )
            inst_obj = inst_by_sym.get(f"{p_venue}:{p_sym}") or inst_by_sym.get(p_sym)
            static_prec_e = MarketDataProvider.prefers_static_precision(p_venue)
            prev_limit_keys_e = (
                (
                    "fee_tier",
                    "maker_fee_bps",
                    "taker_fee_bps",
                    "maker_rebate_edge_bps",
                    "exchange_min_notional_usd",
                )
                if static_prec_e
                else (
                    "fee_tier",
                    "maker_fee_bps",
                    "taker_fee_bps",
                    "maker_rebate_edge_bps",
                    "exchange_min_notional_usd",
                    "min_qty",
                    "step_size",
                    "tick_size",
                )
            )
            prev_inst_limits = (
                {k: pos[k] for k in prev_limit_keys_e if pos.get(k) is not None}
                if inst_obj is None
                else {}
            )
            pos.update(
                resolve_venue_fee_and_limits(
                    p_venue, p_sym, inst_obj, price=pos_px_f,
                    free_quote=safe_nonneg_float(pos.get("free_quote"), default=None),
                    free_base=safe_nonneg_float(pos.get("free_base"), default=None),
                    locked_quote_usd=safe_pos_float(pos.get("locked_quote_usd"), default=None),
                    locked_base_qty=safe_pos_float(pos.get("locked_base_qty"), default=None),
                    spread_bps=safe_nonneg_float(sym_spread, default=None),
                    gateway_max_usd=gateway_max_usd,
                    gateway_min_usd=gateway_min_usd,
                    fee_spec_resolver=fee_spec_resolver,
                    fallback_limits=prev_inst_limits,
                )
            )
            if prev_inst_limits:
                pos.update(prev_inst_limits)
        self._enrich_unmatched_venue_cycles(
            venue_recent_orders,
            recent_orders,
            kraken_cycles,
            hyperliquid_cycles,
            t212_cycles,
            seen_venue_syms,
            cyc_sell_ts_map,
            prices_and_trends,
            cycle_high_memo,
            now_ms=eff_now_ms,
            archive_high_resolver=archive_high_resolver,
        )
        return tradable_positions


for _port_eval_id, _port_eval_cls in (
    ("portfolio_venue_cycle_state", VenueCycleStateEvaluator),
    ("portfolio_symbol_recent_fills", SymbolRecentFillsEvaluator),
    ("portfolio_venue_cycle_reconciliation", VenueCycleReconciliationEvaluator),
    ("portfolio_position_cost_basis", PositionCostBasisEnrichmentEvaluator),
):
    TelemetryEvaluatorFactory.register(_port_eval_id, _port_eval_cls)

_VENUE_CYCLE_STATE_EVALUATOR = TelemetryEvaluatorFactory.create("portfolio_venue_cycle_state")
_SYMBOL_RECENT_FILLS_EVALUATOR = TelemetryEvaluatorFactory.create("portfolio_symbol_recent_fills")
_VENUE_CYCLE_RECONCILIATION_EVALUATOR = TelemetryEvaluatorFactory.create("portfolio_venue_cycle_reconciliation")
_POSITION_COST_BASIS_ENRICHMENT_EVALUATOR = TelemetryEvaluatorFactory.create("portfolio_position_cost_basis")


def parse_venue_cycle_state(
    st_data: Dict[str, Any],
    symbol: str,
    prices_and_trends: Dict[str, Any],
    *,
    avg_decimals: int = 6,
    fallback_prices: Optional[Dict[str, float]] = None,
    include_meta: bool = False,
    direction: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize a venue cycle ``.state_*.json`` dict (Kraken, Hyperliquid, Trading212) into a uniform schema."""
    return _VENUE_CYCLE_STATE_EVALUATOR.evaluate(
        st_data,
        symbol,
        prices_and_trends,
        avg_decimals=avg_decimals,
        fallback_prices=fallback_prices,
        include_meta=include_meta,
        direction=direction,
    )


def extract_symbol_recent_fills(
    orders_list: list,
    *,
    known_ai_order_ids: Optional[set[str]] = None,
    audit_origin_map: Optional[Dict[str, tuple[Optional[str], Optional[str]]]] = None,
    ai_intents: Optional[List[Dict[str, Any]]] = None,
    symbol: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Extract last action side/actor, active cycle avg BUY price, last BUY/SELL fills, and recent tranches."""
    return _SYMBOL_RECENT_FILLS_EVALUATOR.evaluate(
        orders_list,
        known_ai_order_ids=known_ai_order_ids,
        audit_origin_map=audit_origin_map,
        ai_intents=ai_intents,
        symbol=symbol,
    )


def reconcile_venue_cycles_with_recent_orders(
    kraken_cycles: Dict[str, Dict[str, Any]],
    hyperliquid_cycles: Dict[str, Dict[str, Any]],
    t212_cycles: Dict[str, Dict[str, Any]],
    venue_recent_orders: Dict[str, Dict[str, Any]],
    live_held_by_venue_sym: Dict[tuple[str, str], float],
    prices_and_trends: Dict[str, Any],
) -> Dict[tuple[str, str], int]:
    """Reconcile `.state_*.json` DCA cycles against recent fills and live wallet balances; return `(venue, sym) -> sell_ts_ms`."""
    return _VENUE_CYCLE_RECONCILIATION_EVALUATOR.evaluate(
        kraken_cycles,
        hyperliquid_cycles,
        t212_cycles,
        venue_recent_orders,
        live_held_by_venue_sym,
        prices_and_trends,
    )


def enrich_positions_with_orders_and_cycles(
    tradable_positions: List[Dict[str, Any]],
    prices_and_trends: Dict[str, Any],
    inst_by_sym: Dict[str, Any],
    venue_recent_orders: Dict[str, Dict[str, Any]],
    recent_orders: Dict[str, Any],
    kraken_cycles: Dict[str, Dict[str, Any]],
    hyperliquid_cycles: Dict[str, Dict[str, Any]],
    t212_cycles: Dict[str, Dict[str, Any]],
    cyc_sell_ts_map: Dict[tuple[str, str], int],
    *,
    gateway_max_usd: float = 2000.0,
    gateway_min_usd: float = 0.0,
    now_ts: Optional[float] = None,
    archive_high_resolver: Optional[Callable[[Sequence[str], int, float], float]] = None,
    fee_spec_resolver: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
) -> None:
    """Enrich `tradable_positions` and venue cycles in-place with cost-basis anchors, LIFO PnL, trailing peaks, and venue fee/limits."""
    _POSITION_COST_BASIS_ENRICHMENT_EVALUATOR.evaluate(
        tradable_positions,
        prices_and_trends,
        inst_by_sym,
        venue_recent_orders,
        recent_orders,
        kraken_cycles,
        hyperliquid_cycles,
        t212_cycles,
        cyc_sell_ts_map,
        gateway_max_usd=gateway_max_usd,
        gateway_min_usd=gateway_min_usd,
        now_ts=now_ts,
        archive_high_resolver=archive_high_resolver,
        fee_spec_resolver=fee_spec_resolver,
    )


__all__ = [
    "PortfolioEvaluatorBase",
    "PositionCostBasisEnrichmentEvaluator",
    "SymbolRecentFillsEvaluator",
    "VenueCycleReconciliationEvaluator",
    "VenueCycleStateEvaluator",
    "_populate_cycle_fallback_recent_order",
    "_sync_cycle_wallet_qty_and_avg",
    "apply_cycle_fallback_to_recent_fills",
    "classify_reconciled_cycle_exit_kind",
    "compute_cycle_subcycle_realized_pnl_view",
    "enrich_positions_with_orders_and_cycles",
    "extract_symbol_recent_fills",
    "parse_venue_cycle_state",
    "reconcile_venue_cycles_with_recent_orders",
    "reset_flat_cycle_state",
    "reset_flat_position_and_recent_order_state",
    "set_pos_anchor",
]
