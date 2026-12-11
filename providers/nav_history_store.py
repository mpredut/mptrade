"""providers/nav_history_store.py -- Layer 3 persistence & workspace loader facade for Unified NAV history.

Delegates ``nav_history_state.json`` I/O to Layer 2.5 ``NavHistoryStateStore`` and balance/price loading
to ``providers/portfolio_state_store.py`` + ``state_io``. Pure drawdown/Sharpe math lives exclusively in
``providers/nav_drawdown.py`` (zero disk I/O).
"""
from __future__ import annotations

import math
import os
from typing import Any, Mapping, Optional

from botcore import first_epoch_sec, resolve_now_ts, safe_nonneg_float, safe_pos_float
from cachepaths import (
    CACHE_CURRENT_PRICE_FILENAME,
    canonical_base_asset,
    ensure_quote_suffix,
    resolve_cachedb_filepath,
)
from state_io import read_json_dict
from state_stores.nav_history_state import NavHistoryStateStore

from .nav_drawdown import (
    DEFAULT_CASHFLOW_JUMP_PCT,
    DEFAULT_NAV_RETENTION_DAYS,
    DEFAULT_NAV_SAMPLE_INTERVAL_SEC,
    _normalize_nav_point,
    _normalize_nav_scope,
    _normalize_venues_map,
    append_nav_history_point,
    build_nav_history_point,
    evaluate_nav_drawdown_metrics,
)
from .portfolio_state_store import load_venue_balance_caches, load_venue_balances_state_dict
from .portfolio_valuation import compute_venue_nav_breakdown
from .venue_fee_maintenance import read_persisted_venue_fee_schedule


def _nav_history_filepath(workspace_dir: str) -> str:
    return NavHistoryStateStore.resolve_workspace_path(workspace_dir)


def load_nav_history_state(workspace_dir: str) -> list[dict[str, Any]]:
    """Load persisted NAV history points via ``NavHistoryStateStore``."""
    doc = NavHistoryStateStore.read_raw_doc(workspace_dir)
    raw_pts = doc.get("points") if isinstance(doc, dict) else None
    if not isinstance(raw_pts, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_pts:
        if (norm := _normalize_nav_point(item)) is not None:
            out.append(norm)
    out.sort(key=lambda r: r["ts"])
    return out


def _load_workspace_balances_and_prices(
    workspace_dir: str,
    *,
    now_ts: Optional[float] = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    eff_now = resolve_now_ts(now_ts)
    cache_dir = os.path.join(workspace_dir, "cachedb")
    bal_caches = load_venue_balance_caches(cache_dir)
    vb = load_venue_balances_state_dict(cache_dir)
    cp_path = str(resolve_cachedb_filepath(os.path.join(cache_dir, CACHE_CURRENT_PRICE_FILENAME)))
    cp = read_json_dict(cp_path, default={}, recover_previous=True)
    cp_out = dict(cp) if isinstance(cp, dict) else {}
    # Seed Binance fee-reserve BNB price from cache_fee_schedule.json (with legacy fallback) when BNB
    # is not tracked in cache_current_price.json so automatic BNB fee top-ups never look like NAV drawdown.
    try:
        items_view = cp_out.get("items") if isinstance(cp_out.get("items"), dict) else cp_out
        if not any(isinstance(k, str) and canonical_base_asset(k) == "BNB" for k in items_view):
            fee_state = read_persisted_venue_fee_schedule(cache_dir)
            bn_fee = (fee_state.get("venues") or {}).get("binance") if isinstance(fee_state, dict) else None
            bnb_px = safe_pos_float(bn_fee.get("bnb_price_usdc") if isinstance(bn_fee, dict) else None, default=None)
            if bnb_px is not None:
                max_fee_ts = eff_now + 60.0
                bn_ts_cand = first_epoch_sec(bn_fee.get("ts") if isinstance(bn_fee, dict) else None, default=None)
                fs_ts_cand = first_epoch_sec(fee_state.get("ts") if isinstance(fee_state, dict) else None, default=None)
                bnb_ts_s = (
                    bn_ts_cand
                    if (bn_ts_cand is not None and bn_ts_cand <= max_fee_ts)
                    else (
                        fs_ts_cand
                        if (fs_ts_cand is not None and fs_ts_cand <= max_fee_ts)
                        else eff_now
                    )
                )
                bnb_ts_ms = math.trunc(bnb_ts_s * 1000.0)
                bnb_sym = ensure_quote_suffix("BNB", "USDC")
                if isinstance(cp_out.get("items"), dict):
                    items_copy = dict(cp_out["items"])
                    items_copy[bnb_sym] = [[bnb_ts_ms, bnb_px]]
                    cp_out["items"] = items_copy
                else:
                    cp_out[bnb_sym] = [[bnb_ts_ms, bnb_px]]
    except Exception:
        pass
    return bal_caches, vb, cp_out


def load_live_nav_point(
    workspace_dir: str, *, now_ts: Optional[float] = None, scope: str = "all",
) -> Optional[dict[str, Any]]:
    """The current mark-to-market NAV point of the workspace, from the balances and the timestamped prices
    the recorder samples (read-only)."""
    eff_now = resolve_now_ts(now_ts)
    bc_map, vb_map, cp_map = _load_workspace_balances_and_prices(workspace_dir, now_ts=eff_now)
    return build_nav_history_point(
        vb_map, venue_balance_caches=bc_map, live_prices=cp_map, now_ts=eff_now, scope=_normalize_nav_scope(scope),
    )


def load_whole_account_nav_point(
    workspace_dir: str,
    *,
    positions: Any = None,
    quote_cash: Any = None,
    now_ts: Optional[float] = None,
    scope: str = "all",
) -> Optional[dict[str, Any]]:
    """Whole-account NAV merging the runtime tradable view (``positions``/``quote_cash``) with the balance-cache
    SSOT, so manual holdings on unregistered instruments are counted while cash stays on the runtime leg the
    prompt renders. NAV == invested + free + locked by construction (single ``compute_venue_nav_breakdown`` call),
    unlike ``load_live_nav_point`` whose disk-only cash can diverge from the runtime view in pre-balance windows."""
    eff_now = resolve_now_ts(now_ts)
    bc_map, vb_map, cp_map = _load_workspace_balances_and_prices(workspace_dir, now_ts=eff_now)
    nav = compute_venue_nav_breakdown(
        positions=positions,
        quote_cash=quote_cash,
        venue_balance_caches=bc_map,
        venue_balances_state=vb_map,
        live_prices=cp_map,
        scope=_normalize_nav_scope(scope),
        now_ts=eff_now,
    )
    total = safe_pos_float(nav.get("portfolio_total_usd"), default=None)
    if total is None:
        return None
    return {
        "ts": round(eff_now, 3),
        "nav_usd": round(total, 2),
        "invested_usd": round(safe_nonneg_float(nav.get("invested_usd"), default=0.0), 2),
        "free_cash_usd": round(safe_nonneg_float(nav.get("free_cash_usd"), default=0.0), 2),
        "locked_quote_usd": round(safe_nonneg_float(nav.get("locked_quote_usd"), default=0.0), 2),
        "venues_usd": _normalize_venues_map(nav.get("venues_usd")),
        "venue_pos_usd": _normalize_venues_map(nav.get("venue_pos_usd")),
        "unregistered_positions": nav.get("unregistered_positions") if isinstance(nav.get("unregistered_positions"), list) else [],
    }


def record_nav_history_snapshot(
    workspace_dir: str,
    *,
    venue_balances_state: Optional[Mapping[str, Any]] = None,
    venue_balance_caches: Optional[Mapping[str, Any]] = None,
    live_prices: Optional[Mapping[str, Any]] = None,
    now_ts: Optional[float] = None,
    min_interval_sec: float = DEFAULT_NAV_SAMPLE_INTERVAL_SEC,
    retention_days: float = DEFAULT_NAV_RETENTION_DAYS,
    cashflow_jump_pct: float = DEFAULT_CASHFLOW_JUMP_PCT,
) -> dict[str, Any]:
    """Transactionally sample and persist one Unified NAV point and return evaluated drawdown metrics."""
    eff_now = resolve_now_ts(now_ts)
    vb_map = venue_balances_state
    bc_map = venue_balance_caches
    cp_map = live_prices
    if (vb_map is None and bc_map is None) or cp_map is None:
        disk_bc, disk_vb, disk_cp = _load_workspace_balances_and_prices(workspace_dir, now_ts=eff_now)
        if bc_map is None and vb_map is None:
            bc_map = disk_bc
            vb_map = disk_vb
        if cp_map is None:
            cp_map = disk_cp

    point = build_nav_history_point(
        vb_map,
        venue_balance_caches=bc_map,
        live_prices=cp_map,
        now_ts=eff_now,
        scope="all",
    )
    nav_path = _nav_history_filepath(workspace_dir)
    if point is None:
        return evaluate_nav_drawdown_metrics(load_nav_history_state(workspace_dir), now_ts=eff_now)

    with NavHistoryStateStore.generation_lock(nav_path):
        existing = load_nav_history_state(workspace_dir)
        updated, appended = append_nav_history_point(
            existing,
            point,
            min_interval_sec=min_interval_sec,
            retention_days=retention_days,
            cashflow_jump_pct=cashflow_jump_pct,
        )
        if appended:
            NavHistoryStateStore.save_points_doc(nav_path, updated, updated_ts=eff_now, indent=2)
    return evaluate_nav_drawdown_metrics(
        updated,
        now_ts=eff_now,
        current_point=None if appended else point,
        cashflow_jump_pct=cashflow_jump_pct,
    )


def load_and_evaluate_nav_drawdown(
    workspace_dir: str,
    *,
    now_ts: Optional[float] = None,
    include_live_point: bool = True,
    scope: str = "all",
    current_point: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Read persisted NAV history (plus optional current mark-to-market snapshot) without mutating disk."""
    eff_now = resolve_now_ts(now_ts)
    scope_norm = _normalize_nav_scope(scope)
    history = load_nav_history_state(workspace_dir)
    cur_pt: Optional[Mapping[str, Any]] = current_point
    if cur_pt is None and include_live_point:
        cur_pt = load_live_nav_point(workspace_dir, now_ts=eff_now, scope=scope_norm)
    return evaluate_nav_drawdown_metrics(history, now_ts=eff_now, current_point=cur_pt, scope=scope_norm)


__all__ = [
    "load_and_evaluate_nav_drawdown",
    "load_live_nav_point",
    "load_nav_history_state",
    "record_nav_history_snapshot",
]
