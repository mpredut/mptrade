"""Pure in-memory Unified NAV history math, cashflow-adjusted drawdown analytics, and daily NAV guard.

Strictly zero disk I/O (no ``os``, ``pathlib``, ``state_io``, or ``state_stores`` imports).
Workspace persistence and loading live in ``providers/nav_history_store.py`` and ``state_stores/nav_history_state.py``.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Mapping, Optional

from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    fmt_signed,
    normalize_epoch_sec,
    normalize_side,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
)
from cachepaths import is_equity_venue
from .portfolio_valuation import compute_venue_nav_breakdown

DEFAULT_DAILY_NAV_DD_MODE: str = "shadow"
DEFAULT_DAILY_NAV_DD_LIMIT_PCT: float = 5.0
DEFAULT_NAV_SAMPLE_INTERVAL_SEC: float = 600.0
DEFAULT_NAV_RETENTION_DAYS: float = 90.0
DEFAULT_CASHFLOW_JUMP_PCT: float = 4.0
DEFAULT_NAV_COHERENCE_WINDOW_SEC: float = 86400.0
DEFAULT_NAV_STEP_ALERT_SEC: float = 6.0 * DEFAULT_NAV_SAMPLE_INTERVAL_SEC  # four runs of the 15-minute check
_UNPRICED_SHARE_OF_LIMIT: float = 0.2  # NAV may miss a fifth of the daily drawdown limit, not more
_QTY_UNCHANGED_REL_TOL: float = 0.002  # interest credited on a balance is not a trade
# Only the next point is compared with these: they stay on the newest point, not on 90 days of history.
_NEWEST_POINT_MAPS: tuple[str, ...] = ("unpriced_qty", "unpriced_cost_usd", "priced_qty", "priced_usd")
_CASHFLOW_CASH_SHARE_MIN: float = 0.70
_VALID_NAV_DD_MODES: frozenset[str] = frozenset({"off", "shadow", "enforce"})


def normalize_nav_dd_mode(raw: Any, default: str = DEFAULT_DAILY_NAV_DD_MODE) -> str:
    txt = (clean_scalar_str(raw) or "").lower()
    if txt in _VALID_NAV_DD_MODES:
        return txt
    return default if default in _VALID_NAV_DD_MODES else DEFAULT_DAILY_NAV_DD_MODE


def _utc_day_str(ts_s: float) -> str:
    return datetime.fromtimestamp(max(0.0, ts_s), timezone.utc).strftime("%Y-%m-%d")


def _extract_point_cash_usd(point: Mapping[str, Any]) -> float:
    return (
        safe_nonneg_float(point.get("free_cash_usd"), default=0.0)
        + safe_nonneg_float(point.get("locked_quote_usd"), default=0.0)
    )


def _normalize_venues_map(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for k, v in sorted(raw.items()):
        vk = clean_scalar_str(k)
        vv = safe_pos_float(v, default=None)
        if vk and vv is not None:
            out[vk.lower()] = round(vv, 2)
    return out


def _normalize_holdings_map(raw: Any) -> Optional[dict[str, float]]:
    """``{"<venue>:<symbol>": amount}`` of a point's holdings; None when the point never recorded it."""
    if not isinstance(raw, Mapping):
        return None
    return {str(k): q for k, v in sorted(raw.items()) if (q := safe_pos_float(v, default=None)) is not None}


def _settle_unpriced_holdings(prev: Mapping[str, Any], cur: dict[str, Any]) -> None:
    """Record on ``cur`` the NAV that went into (-) or came back from (+) holdings without a price since ``prev``
    (``unpriced_flow_usd``), and what the ones still held have taken so far (``unpriced_cost_usd``).

    The cash paid for such a holding leaves NAV and its whole value arrives with the first price: neither is a loss
    or a profit. Per venue, the flow is the part of the NAV change that the holdings priced at both points do not
    explain, so a market move in the same interval still counts. NAV can only fall for a holding that grew and only
    rise for one that shrank: any other change is not theirs and stays in the step.
    """
    if not all(name in point for point in (prev, cur) for name in ("unpriced_qty", "priced_qty", "priced_usd")):
        return  # recorded before the holdings were, or built from the runtime view
    qty0, qty1 = prev["unpriced_qty"], cur["unpriced_qty"]
    nav0, nav1 = prev.get("venues_usd") or {}, cur.get("venues_usd") or {}
    growth = {
        k: (qty1.get(k, 0.0) - qty0.get(k, 0.0)) / max(qty0.get(k, 0.0), qty1.get(k, 0.0))
        for k in sorted(qty0.keys() | qty1.keys())
    }
    cost = {
        k: usd * min(1.0, qty1[k] / qty0[k])
        for k, usd in (prev.get("unpriced_cost_usd") or {}).items()
        if k in qty0 and k in qty1
    }
    flow: dict[str, float] = {}
    for venue in sorted(nav0.keys() & nav1.keys()):
        traded = [k for k, g in growth.items() if k.startswith(f"{venue}:") and abs(g) > _QTY_UNCHANGED_REL_TOL]
        if not traded:
            continue
        market = sum(
            usd * prev["priced_qty"][k] / cur["priced_qty"][k] - prev["priced_usd"][k]
            for k, usd in cur["priced_usd"].items()
            if k.startswith(f"{venue}:") and k in prev["priced_usd"]
        )
        moved = round(nav1[venue] - nav0[venue] - market, 2)
        key = min(traded, key=lambda k: growth[k] * moved)
        if growth[key] * moved < 0.0:
            flow[key] = moved
            if moved < 0.0:
                cost[key] = cost.get(key, 0.0) - moved
    if flow:
        cur["unpriced_flow_usd"] = flow
    if cost:
        cur["unpriced_cost_usd"] = {k: round(usd, 2) for k, usd in cost.items()}


_MAX_VALID_NAV_EPOCH_SEC: float = 4_102_444_800.0  # 2100-01-01T00:00:00Z
_MAX_FUTURE_NAV_DRIFT_SEC: float = 3600.0


def _normalize_nav_point(raw: Any) -> Optional[dict[str, Any]]:
    if not isinstance(raw, Mapping):
        return None
    ts_s = normalize_epoch_sec(raw.get("ts"), default=None)
    nav_usd = safe_pos_float(raw.get("nav_usd"), default=None)
    if ts_s is None or ts_s > _MAX_VALID_NAV_EPOCH_SEC or nav_usd is None:
        return None
    pt: dict[str, Any] = {
        "ts": round(ts_s, 3),
        "nav_usd": round(nav_usd, 2),
        "invested_usd": round(safe_nonneg_float(raw.get("invested_usd"), default=0.0), 2),
        "free_cash_usd": round(safe_nonneg_float(raw.get("free_cash_usd"), default=0.0), 2),
        "locked_quote_usd": round(safe_nonneg_float(raw.get("locked_quote_usd"), default=0.0), 2),
    }
    if venues := _normalize_venues_map(raw.get("venues_usd")):
        pt["venues_usd"] = venues
    if _parse_bool_flag(raw.get("external_cashflow"), False):
        pt["external_cashflow"] = True
        if (cf_d := safe_float(raw.get("cashflow_delta_usd"), default=None)) is not None:
            pt["cashflow_delta_usd"] = round(cf_d, 2)
    if (conf_cf := safe_float(raw.get("confirmed_cashflow_usd"), default=None)) is not None and abs(conf_cf) > 0.0:
        pt["confirmed_cashflow_usd"] = round(conf_cf, 2)
    if _parse_bool_flag(raw.get("venue_set_changed"), False):
        pt["venue_set_changed"] = True
    for name in _NEWEST_POINT_MAPS:
        if (holdings := _normalize_holdings_map(raw.get(name))) is not None:
            pt[name] = holdings
    if isinstance(raw.get("unpriced_flow_usd"), Mapping):
        pt["unpriced_flow_usd"] = {
            str(k): usd for k, v in raw["unpriced_flow_usd"].items() if (usd := safe_float(v, default=None))
        }
    # Points recorded before ``unpriced_flow_usd`` name only the venue: the amount is unknown, the step is left out.
    if isinstance(raw.get("repriced_venues"), list) and raw["repriced_venues"]:
        pt["repriced_venues"] = [str(v) for v in raw["repriced_venues"]]
    return pt


def _detect_non_market_step(
    prev: Mapping[str, Any],
    cur: Mapping[str, Any],
    *,
    cashflow_jump_pct: float = DEFAULT_CASHFLOW_JUMP_PCT,
) -> tuple[bool, bool, float]:
    """Return ``(is_external_cashflow, is_venue_set_change, cashflow_or_delta_usd)`` for a single NAV interval.

    Only explicit ``confirmed_cashflow_usd`` proves an external deposit/withdrawal; an unconfirmed
    cash delta close to the NAV delta is mathematically indistinguishable from buying an asset and
    suffering an equal mark-to-market loss, so it is NEVER classified as an external cashflow.
    """
    _ = cashflow_jump_pct  # retained in signature for backward compatibility
    prev_nav = safe_pos_float(prev.get("nav_usd"), default=0.0) or 0.0
    cur_nav = safe_pos_float(cur.get("nav_usd"), default=0.0) or 0.0
    if prev_nav <= 0.0 or cur_nav <= 0.0:
        return False, False, 0.0
    delta_nav = cur_nav - prev_nav
    prev_v = set((prev.get("venues_usd") or {}).keys()) if isinstance(prev.get("venues_usd"), Mapping) else set()
    cur_v = set((cur.get("venues_usd") or {}).keys()) if isinstance(cur.get("venues_usd"), Mapping) else set()
    if prev_v and cur_v and prev_v != cur_v:
        return False, True, delta_nav

    if (conf_cf := safe_float(cur.get("confirmed_cashflow_usd"), default=None)) is not None and abs(conf_cf) > 0.0:
        return True, False, conf_cf

    return False, False, delta_nav


def build_nav_history_point(
    venue_balances_state: Any,
    *,
    venue_balance_caches: Any = None,
    live_prices: Any = None,
    now_ts: Optional[float] = None,
    scope: str = "all",
) -> Optional[dict[str, Any]]:
    """Build a canonical multi-venue NAV point from Layer 3 balance caches (and/or legacy state) via ``compute_venue_nav_breakdown``."""
    has_caches = isinstance(venue_balance_caches, Mapping) and bool(venue_balance_caches)
    has_state = isinstance(venue_balances_state, Mapping) and bool(venue_balances_state)
    if not has_caches and not has_state:
        return None
    eff_now = resolve_now_ts(now_ts)
    nav = compute_venue_nav_breakdown(
        venue_balance_caches=dict(venue_balance_caches) if has_caches else None,
        venue_balances_state=dict(venue_balances_state) if has_state else None,
        live_prices=live_prices,
        scope=scope,
        now_ts=eff_now,
    )
    total_usd = safe_pos_float(nav.get("portfolio_total_usd"), default=None)
    if total_usd is None:
        return None
    pt: dict[str, Any] = {
        "ts": round(eff_now, 3),
        "nav_usd": round(total_usd, 2),
        "invested_usd": round(safe_nonneg_float(nav.get("invested_usd"), default=0.0), 2),
        "free_cash_usd": round(safe_nonneg_float(nav.get("free_cash_usd"), default=0.0), 2),
        "locked_quote_usd": round(safe_nonneg_float(nav.get("locked_quote_usd"), default=0.0), 2),
    }
    if venues := _normalize_venues_map(nav.get("venues_usd")):
        pt["venues_usd"] = venues
    rows = {f"{row['venue']}:{row['symbol']}": row for row in nav["unregistered_positions"] if row["qty"] > 0.0}
    pt["unpriced_qty"] = {k: row["qty"] for k, row in rows.items() if not row["priced"]}
    pt["priced_qty"] = {k: row["qty"] for k, row in rows.items() if row["priced"]}
    pt["priced_usd"] = {k: row["value_usd"] for k, row in rows.items() if row["priced"]}
    return pt


def append_nav_history_point(
    history: list[dict[str, Any]],
    point: Mapping[str, Any],
    *,
    min_interval_sec: float = DEFAULT_NAV_SAMPLE_INTERVAL_SEC,
    retention_days: float = DEFAULT_NAV_RETENTION_DAYS,
    cashflow_jump_pct: float = DEFAULT_CASHFLOW_JUMP_PCT,
) -> tuple[list[dict[str, Any]], bool]:
    """Append ``point`` to bounded NAV history respecting spacing, retention, and cashflow tagging."""
    norm_new = _normalize_nav_point(point)
    cleaned: list[dict[str, Any]] = []
    for item in (history if isinstance(history, list) else []):
        if (norm_it := _normalize_nav_point(item)) is not None:
            cleaned.append(norm_it)
    cleaned.sort(key=lambda r: r["ts"])
    if norm_new is None:
        return cleaned, False

    min_gap = safe_nonneg_float(min_interval_sec, default=DEFAULT_NAV_SAMPLE_INTERVAL_SEC)
    ret_days = safe_pos_float(retention_days, default=DEFAULT_NAV_RETENTION_DAYS) or DEFAULT_NAV_RETENTION_DAYS
    cutoff = norm_new["ts"] - (ret_days * 86400.0)
    max_allowed_ts = norm_new["ts"] + _MAX_FUTURE_NAV_DRIFT_SEC
    cleaned = [p for p in cleaned if cutoff <= p["ts"] <= max_allowed_ts]

    if cleaned:
        last = cleaned[-1]
        if norm_new["ts"] < last["ts"]:
            return cleaned, False
        if min_gap > 0.0 and (norm_new["ts"] - last["ts"]) < min_gap:
            return cleaned, False
        is_cf, is_vs, delta_nav = _detect_non_market_step(
            last, norm_new, cashflow_jump_pct=cashflow_jump_pct
        )
        if is_cf:
            norm_new["external_cashflow"] = True
            norm_new["cashflow_delta_usd"] = round(delta_nav, 2)
        elif is_vs:
            norm_new["venue_set_changed"] = True
        _settle_unpriced_holdings(last, norm_new)
        for name in _NEWEST_POINT_MAPS:
            last.pop(name, None)

    cleaned.append(norm_new)
    return cleaned, True


def _normalize_nav_scope(scope: Any) -> str:
    txt = (clean_scalar_str(scope) or "all").lower()
    if txt in ("equities", "equity"):
        return "equities"
    return "crypto" if txt == "crypto" else "all"


def _project_nav_point_to_scope(
    point: Mapping[str, Any],
    scope_norm: str,
) -> Optional[tuple[dict[str, Any], bool]]:
    """Project a normalized NAV point onto ``scope_norm`` ('all', 'crypto', or 'equities').

    Returns ``(projected_point, projected_from_superset)`` or ``None`` when the point has no venues
    belonging to the requested sub-scope.
    """
    if scope_norm == "all":
        return dict(point), False
    venues = point.get("venues_usd")
    if not isinstance(venues, Mapping) or not venues:
        return None
    want_eq = scope_norm == "equities"
    scoped_venues = {
        vk: round(vv, 2)
        for vk, vv in venues.items()
        if is_equity_venue(vk) == want_eq and (safe_pos_float(vv, default=0.0) or 0.0) > 0.0
    }
    if not scoped_venues:
        return None
    scoped_nav = round(sum(scoped_venues.values()), 2)
    if scoped_nav <= 0.0:
        return None
    projected = dict(point)
    projected["nav_usd"] = scoped_nav
    projected["venues_usd"] = scoped_venues
    projected["repriced_venues"] = [v for v in point.get("repriced_venues") or () if is_equity_venue(v) == want_eq]
    projected["unpriced_flow_usd"] = {
        k: usd
        for k, usd in (point.get("unpriced_flow_usd") or {}).items()
        if is_equity_venue(k.split(":", 1)[0]) == want_eq
    }
    was_superset = len(scoped_venues) < len(venues)
    if was_superset:
        projected.pop("venue_set_changed", None)
    return projected, was_superset


def evaluate_nav_drawdown_metrics(
    history: list[dict[str, Any]],
    *,
    now_ts: Optional[float] = None,
    current_point: Optional[Mapping[str, Any]] = None,
    cashflow_jump_pct: float = DEFAULT_CASHFLOW_JUMP_PCT,
    scope: str = "all",
) -> dict[str, Any]:
    """Compute cashflow-adjusted daily/24h/7d/30d NAV drawdown and 30d daily Sharpe from NAV history."""
    scope_norm = _normalize_nav_scope(scope)
    explicit_now = resolve_now_ts(now_ts) if now_ts is not None else None
    max_allowed_hist_ts = (explicit_now + _MAX_FUTURE_NAV_DRIFT_SEC) if explicit_now is not None else None
    norm_points: list[dict[str, Any]] = []
    for item in (history if isinstance(history, list) else []):
        if (norm_it := _normalize_nav_point(item)) is not None:
            if max_allowed_hist_ts is not None and norm_it["ts"] > max_allowed_hist_ts:
                continue
            norm_points.append(norm_it)
    norm_points.sort(key=lambda p: p["ts"])
    scoped_points = [proj for p in norm_points if (proj := _project_nav_point_to_scope(p, scope_norm)) is not None]

    cur_norm = _normalize_nav_point(current_point)
    if cur_norm is not None and max_allowed_hist_ts is not None and cur_norm["ts"] > max_allowed_hist_ts:
        cur_norm = None
    if cur_norm is not None and norm_points:
        _settle_unpriced_holdings(norm_points[-1], cur_norm)
    cur_proj = _project_nav_point_to_scope(cur_norm, scope_norm) if cur_norm is not None else None
    if cur_proj is not None:
        if not scoped_points or cur_proj[0]["ts"] > scoped_points[-1][0]["ts"]:
            scoped_points.append(cur_proj)
        elif cur_proj[0]["ts"] == scoped_points[-1][0]["ts"]:
            scoped_points[-1] = cur_proj

    eff_now = (
        explicit_now
        if explicit_now is not None
        else (scoped_points[-1][0]["ts"] if scoped_points else resolve_now_ts(None))
    )
    empty: dict[str, Any] = {
        "current_nav_usd": 0.0,
        "utc_day": _utc_day_str(eff_now),
        "sample_count": 0,
        "days_covered": 0.0,
        "daily_nav_return_pct": 0.0,
        "daily_nav_drawdown_pct": 0.0,
        "rolling_24h_drawdown_pct": 0.0,
        "max_drawdown_7d_pct": 0.0,
        "max_drawdown_30d_pct": 0.0,
        "daily_sharpe_30d": None,
        "external_cashflow_events": 0,
        "venues_usd": {},
    }
    if not scoped_points:
        return empty

    # Build time-weighted cashflow-adjusted index (1.0 at start) so external deposits/withdrawals never distort DD
    adj_series: list[tuple[float, str, float, dict[str, Any]]] = []
    cur_idx = 1.0
    cf_events = 0
    for i, (pt, was_superset) in enumerate(scoped_points):
        if i > 0:
            prev, prev_superset = scoped_points[i - 1]
            prev_v = set((prev.get("venues_usd") or {}).keys())
            cur_v = set((pt.get("venues_usd") or {}).keys())
            is_vs_change = bool(prev_v and cur_v and prev_v != cur_v) or (
                scope_norm == "all" and bool(pt.get("venue_set_changed"))
            ) or bool(pt.get("repriced_venues"))
            unpriced_flow = sum((pt.get("unpriced_flow_usd") or {}).values())
            conf_cf = safe_float(pt.get("confirmed_cashflow_usd"), default=None)
            has_conf_cf = (
                conf_cf is not None
                and abs(conf_cf) > 0.0
                and (scope_norm == "all" or not was_superset)
            )
            if is_vs_change or (has_conf_cf and unpriced_flow):  # a deposit spent at once is part of both amounts
                cf_events += 1
            elif has_conf_cf and prev["nav_usd"] > 0.0:
                cf_events += 1
                if conf_cf > 0.0:
                    # Deposit (start-of-period convention): new capital joins the base
                    # so market return is NAV_cur / (NAV_prev + deposit), never collapsing to 0.
                    denom = prev["nav_usd"] + conf_cf
                    cur_idx *= pt["nav_usd"] / denom if denom > 0.0 else 1.0
                else:
                    # Withdrawal (end-of-period convention): add withdrawn cash back to NAV_cur
                    # so market return is (NAV_cur - withdrawal) / NAV_prev.
                    mkt_nav_cur = max(0.0, pt["nav_usd"] - conf_cf)
                    cur_idx *= mkt_nav_cur / prev["nav_usd"]
            elif prev["nav_usd"] > 0.0:
                cf_events += 1 if unpriced_flow else 0
                cur_idx *= (pt["nav_usd"] - unpriced_flow) / prev["nav_usd"]
        adj_series.append((pt["ts"], _utc_day_str(pt["ts"]), cur_idx, pt))

    latest_ts, latest_day, latest_idx, latest_pt = adj_series[-1]
    ref_now = max(eff_now, latest_ts)
    active_utc_day = _utc_day_str(ref_now)

    # UTC day baseline: if all points precede active_utc_day (e.g. post-midnight before first new sample),
    # today's UTC return & drawdown reset cleanly to 0.0% while rolling 24h/7d/30d windows remain intact.
    if latest_day < active_utc_day:
        daily_ret_pct = 0.0
        daily_dd_pct = 0.0
    else:
        day_open_idx = latest_idx
        day_peak_idx = latest_idx
        found_today = False
        for _, p_day, p_idx, _ in adj_series:
            if p_day < active_utc_day:
                day_open_idx = p_idx
            elif p_day == active_utc_day:
                if not found_today:
                    if day_open_idx == latest_idx and adj_series[0][1] == active_utc_day:
                        day_open_idx = p_idx
                    day_peak_idx = max(day_open_idx, p_idx)
                    found_today = True
                elif p_idx > day_peak_idx:
                    day_peak_idx = p_idx
        daily_ret_pct = ((latest_idx - day_open_idx) / day_open_idx) * 100.0 if day_open_idx > 0.0 else 0.0
        daily_dd_pct = ((latest_idx - day_peak_idx) / day_peak_idx) * 100.0 if day_peak_idx > 0.0 else 0.0

    cutoff_24h = ref_now - 86400.0
    peak_24h = max((p_idx for p_ts, _, p_idx, _ in adj_series if p_ts >= cutoff_24h), default=latest_idx)
    rolling_24h_dd_pct = ((latest_idx - peak_24h) / peak_24h) * 100.0 if peak_24h > 0.0 else 0.0

    def _window_max_dd(days: float) -> float:
        cut = ref_now - (days * 86400.0)
        run_peak = 0.0
        worst_dd = 0.0
        for p_ts, _, p_idx, _ in adj_series:
            if p_ts < cut:
                continue
            if p_idx > run_peak:
                run_peak = p_idx
            if run_peak > 0.0:
                dd = ((p_idx - run_peak) / run_peak) * 100.0
                if dd < worst_dd:
                    worst_dd = dd
        return round(worst_dd, 2)

    # Annualized daily Sharpe over UTC daily closes within last 30 days
    cut_30d = ref_now - (30.0 * 86400.0)
    day_closes: dict[str, float] = {}
    for p_ts, p_day, p_idx, _ in adj_series:
        if p_ts >= cut_30d:
            day_closes[p_day] = p_idx
    ordered_closes = [day_closes[d] for d in sorted(day_closes.keys())]
    daily_rets = [
        (ordered_closes[k] - ordered_closes[k - 1]) / ordered_closes[k - 1]
        for k in range(1, len(ordered_closes))
        if ordered_closes[k - 1] > 0.0
    ]
    sharpe_30d: Optional[float] = None
    if len(daily_rets) >= 3:
        mean_r = sum(daily_rets) / len(daily_rets)
        var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
        std_r = math.sqrt(max(0.0, var_r))
        if std_r > 1e-12:
            sharpe_30d = round((mean_r / std_r) * math.sqrt(365.0), 2)

    span_days = max(0.0, (latest_ts - adj_series[0][0]) / 86400.0)
    return {
        "current_nav_usd": round(latest_pt["nav_usd"], 2),
        "utc_day": active_utc_day,
        "sample_count": len(adj_series),
        "days_covered": round(span_days, 2),
        "daily_nav_return_pct": round(daily_ret_pct, 2),
        "daily_nav_drawdown_pct": round(min(0.0, daily_dd_pct), 2),
        "rolling_24h_drawdown_pct": round(min(0.0, rolling_24h_dd_pct), 2),
        "max_drawdown_7d_pct": _window_max_dd(7.0),
        "max_drawdown_30d_pct": _window_max_dd(30.0),
        "daily_sharpe_30d": sharpe_30d,
        "external_cashflow_events": cf_events,
        "venues_usd": dict(latest_pt.get("venues_usd") or {}),
    }


def evaluate_daily_nav_drawdown_guard(
    metrics: Any,
    *,
    decision: str,
    mode: str = DEFAULT_DAILY_NAV_DD_MODE,
    limit_pct: float = DEFAULT_DAILY_NAV_DD_LIMIT_PCT,
) -> tuple[bool, str, dict[str, Any]]:
    """Asymmetric daily Unified NAV drawdown guard strictly for ``by=AI`` BUY intents.

    Returns ``(allowed, reason, guard_metrics)``.
    - ``SELL`` exits are NEVER blocked.
    - ``mode == 'off'`` or ``limit_pct <= 0`` or fewer than 2 NAV samples always passes.
    - When triggered, caller enforces downgrade to shadow when ``mode == 'enforce'``, or logs a
      non-blocking observational warning when ``mode == 'shadow'``.
    """
    eff_mode = normalize_nav_dd_mode(mode, default=DEFAULT_DAILY_NAV_DD_MODE)
    eff_limit = safe_nonneg_float(limit_pct, default=DEFAULT_DAILY_NAV_DD_LIMIT_PCT)
    side = normalize_side(decision)
    if eff_mode == "off" or eff_limit <= 0.0 or side != "BUY":
        return True, "", {}
    if not isinstance(metrics, Mapping):
        return True, "", {}
    samples = safe_nonneg_int(metrics.get("sample_count"), default=0)
    if samples < 2:
        return True, "", {}
    daily_dd = safe_float(metrics.get("daily_nav_drawdown_pct"), default=0.0) or 0.0
    g_metrics: dict[str, Any] = {
        "daily_nav_drawdown_pct": round(daily_dd, 2),
        "daily_nav_return_pct": round(safe_float(metrics.get("daily_nav_return_pct"), default=0.0) or 0.0, 2),
        "limit_pct": round(eff_limit, 2),
        "guard_mode": eff_mode,
        "current_nav_usd": round(safe_nonneg_float(metrics.get("current_nav_usd"), default=0.0), 2),
    }
    if daily_dd <= -eff_limit:
        return (
            False,
            f"ai_daily_nav_drawdown_guard(dd={daily_dd:.2f}%<=-{eff_limit:.2f}%, mode={eff_mode})",
            g_metrics,
        )
    return True, "", g_metrics


def format_nav_drawdown_summary_line(metrics: Any) -> str:
    """Format a compact single-line ASCII summary of Unified NAV & drawdown metrics."""
    if not isinstance(metrics, Mapping):
        return ""
    nav_u = safe_pos_float(metrics.get("current_nav_usd"), default=0.0) or 0.0
    if nav_u <= 0.0:
        return ""
    sh = safe_float(metrics.get("daily_sharpe_30d"), default=None)
    sh_s = f"{sh:.2f}" if sh is not None else "n/a"
    cf_n = safe_nonneg_int(metrics.get("external_cashflow_events"), default=0)
    return (
        f"Unified NAV=${nav_u:,.2f} (samples={safe_nonneg_int(metrics.get('sample_count'), 0)}, "
        f"span={safe_nonneg_float(metrics.get('days_covered'), 0.0):.1f}d): "
        f"day_ret={fmt_signed(safe_float(metrics.get('daily_nav_return_pct'), 0.0) or 0.0, 2)}%, "
        f"day_dd={fmt_signed(safe_float(metrics.get('daily_nav_drawdown_pct'), 0.0) or 0.0, 2)}%, "
        f"24h_dd={fmt_signed(safe_float(metrics.get('rolling_24h_drawdown_pct'), 0.0) or 0.0, 2)}%, "
        f"7d_maxdd={fmt_signed(safe_float(metrics.get('max_drawdown_7d_pct'), 0.0) or 0.0, 2)}%, "
        f"30d_maxdd={fmt_signed(safe_float(metrics.get('max_drawdown_30d_pct'), 0.0) or 0.0, 2)}%, "
        f"sharpe_30d={sh_s}, cashflow_adj={cf_n}"
    )


def evaluate_nav_coherence_problems(
    points: list[dict[str, Any]],
    *,
    now_ts: Optional[float] = None,
    limit_pct: float = DEFAULT_DAILY_NAV_DD_LIMIT_PCT,
) -> list[str]:
    """Deterministic audit of the Unified NAV points (the live one last) against the daily drawdown limit.

    What NAV misses is a state: the cost of the holdings without a price (``unpriced_cost_usd`` of the newest point)
    is a problem from a fifth of the limit up, however small each buy was, until their first price or their sale.

    What moved NAV is an event: a step worth the whole daily limit within one interval, less its confirmed cashflow
    and its flow into holdings without a price, is reported for ``DEFAULT_NAV_STEP_ALERT_SEC``. A changed venue set
    explains it, and so does another venue gaining what one venue lost within ``DEFAULT_NAV_COHERENCE_WINDOW_SEC``
    (a transfer); one venue losing and regaining it is a wrong balance and stays reported. ``cash`` and ``invested``
    tell the rest apart: cash alone is a deposit, a withdrawal or a wrong balance, invested alone is a market move or
    a wrong price. Pure over ``(points, config)``; a limit of 0 switches it off, as it does the drawdown guard.
    """
    eff_now = resolve_now_ts(now_ts)
    norm = [p for item in points if (p := _normalize_nav_point(item)) is not None]
    if not norm or limit_pct <= 0.0:
        return []
    problems: list[str] = []
    costs = norm[-1].get("unpriced_cost_usd") or {}
    if sum(costs.values()) / norm[-1]["nav_usd"] * 100.0 >= limit_pct * _UNPRICED_SHARE_OF_LIMIT:
        # No percentage here: it changes with every price, and the audit groups repeated lines by their text.
        paid = ",".join(f"{k}={usd:.0f}USD" for k, usd in sorted(costs.items(), key=lambda kv: (-kv[1], kv[0])))
        problems.append(f"nav_unpriced_holdings {paid} missing_from_nav register_observe_only")

    steps: list[tuple[str, float, dict[str, Any], dict[str, Any]]] = []
    for prev, pt in zip(norm, norm[1:]):
        if pt["ts"] < eff_now - DEFAULT_NAV_COHERENCE_WINDOW_SEC:
            continue
        _, venues_differ, _ = _detect_non_market_step(prev, pt)
        if venues_differ or pt.get("venue_set_changed") or pt.get("repriced_venues"):
            continue
        cashflow = pt.get("confirmed_cashflow_usd") or pt.get("cashflow_delta_usd") or 0.0
        move = pt["nav_usd"] - prev["nav_usd"] - cashflow - sum((pt.get("unpriced_flow_usd") or {}).values())
        limit_usd = prev["nav_usd"] * limit_pct / 100.0
        if abs(move) < limit_usd:
            continue
        nav0, nav1 = prev.get("venues_usd") or {}, pt.get("venues_usd") or {}
        venue = max(sorted(nav0.keys() & nav1.keys()), key=lambda v: abs(nav1[v] - nav0[v]), default="all")
        sent = next((s for s in steps if s[0] != venue and abs(s[1] + move) < limit_usd), None)
        if sent is not None:  # a transfer that arrived
            steps.remove(sent)
        else:
            steps.append((venue, move, prev, pt))
    for venue, move, prev, pt in steps:
        if pt["ts"] >= eff_now - DEFAULT_NAV_STEP_ALERT_SEC:
            at = datetime.fromtimestamp(pt["ts"], timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
            problems.append(
                f"nav_step_unexplained {venue} {at}"
                f" delta={fmt_signed(move, 2)}USD({abs(move) / prev['nav_usd'] * 100.0:.2f}%)"
                f" cash={fmt_signed(_extract_point_cash_usd(pt) - _extract_point_cash_usd(prev), 2)}"
                f" invested={fmt_signed(pt['invested_usd'] - prev['invested_usd'], 2)}"
            )
    return problems


__all__ = [
    "DEFAULT_CASHFLOW_JUMP_PCT",
    "DEFAULT_DAILY_NAV_DD_LIMIT_PCT",
    "DEFAULT_DAILY_NAV_DD_MODE",
    "DEFAULT_NAV_COHERENCE_WINDOW_SEC",
    "DEFAULT_NAV_RETENTION_DAYS",
    "DEFAULT_NAV_SAMPLE_INTERVAL_SEC",
    "DEFAULT_NAV_STEP_ALERT_SEC",
    "append_nav_history_point",
    "build_nav_history_point",
    "evaluate_daily_nav_drawdown_guard",
    "evaluate_nav_coherence_problems",
    "evaluate_nav_drawdown_metrics",
    "format_nav_drawdown_summary_line",
    "normalize_nav_dd_mode",
]
