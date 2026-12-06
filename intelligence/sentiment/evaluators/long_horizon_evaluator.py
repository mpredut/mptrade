"""Pure deterministic evaluator for configurable multi-month/annual structure, operator strategic notes, and ASCII chart zoom.

Zero disk or network I/O. All percentages and ranges can be recalculated live against spot prices
at prompt-render time so Section 2 long-horizon context always agrees mathematically with Section 3.
"""
from __future__ import annotations

import calendar
from datetime import datetime, timezone
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from botcore import (
    fmt_signed,
    optional_env,
    resolve_now_ts,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import canonical_base_asset, clean_symbol_key, is_equity_venue, is_kraken_tokenized_asset
from instrument_registry import is_equity_or_tokenized_symbol, is_equity_symbol
from intelligence.sentiment.evaluators.price_series_evaluator import TelemetryEvaluatorFactory
from intelligence.sentiment.evaluators.prompt_view_evaluator import PromptViewEvaluatorBase

_DAYS_PER_MONTH = 30.4375
_MS_PER_DAY = 86_400_000.0
_MAX_VALID_TS_MS = 32_503_680_000_000.0  # year 3000 UTC in ms
_NOTE_TTL_RE = re.compile(r"^\s*TTL\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*([dhDH])?\s*$")
_NOTE_EXPIRES_RE = re.compile(r"^\s*EXPIRES\s*:\s*(\d{4}-\d{2}-\d{2})(?:[T\s](\d{2}:\d{2}))?\s*$", re.IGNORECASE)
_NOTE_SCOPE_HEADER_RE = re.compile(r"^\s*\[\s*(ALL|GLOBAL|CRYPTO|EQUITIES|EQUITY)\s*\]\s*$", re.IGNORECASE)
_NOTE_LINE_PREFIX_RE = re.compile(r"^\s*([A-Za-z0-9_/-]{2,32})\s*:")
_KNOWN_CRYPTO_NOTE_BASES: frozenset[str] = frozenset({
    "BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT",
    "ARB", "OP", "TAO", "HYPE", "SUI", "SEI", "APT", "NEAR", "UNI", "AAVE",
    "LTC", "BCH", "ATOM", "MATIC", "POL", "PEPE", "WIF", "TON", "TRX",
})
_YM_RE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$")
_PRICE_WATCHER_KEY_RE = re.compile(r"^(.+)_(up|down)$", re.IGNORECASE)
_DEFAULT_PRICE_WATCHER_WINDOW_H = 24.0
ANNUAL_CHART_POS52W_THRESHOLD: float = 25.0
ANNUAL_CHART_MIN_POSITION_USD: float = 50.0
ANNUAL_CHART_NEAR_INVALIDATION_PCT: float = 3.0
ANNUAL_CHART_NEAR_SWING_LOW_PCT: float = 10.0
ANNUAL_CHART_SWING_LOW_UNDERCUT_PCT: float = 2.0
ANNUAL_CHART_MAX_SYMBOLS: int = 4
_NON_TRADABLE_MACRO_BENCHMARKS: frozenset[str] = frozenset({
    "SPY", "QQQ", "DIA", "IWM", "ES=F", "NQ=F", "YM=F", "VIX", "^VIX", "DXY", "DX-Y.NYB", "US10Y", "^TNX", "IBIT",
})


def resolve_long_horizon_months(months: Optional[int] = None) -> int:
    """Resolve configurable long-horizon lookback window in months from explicit arg or AI_LONG_HORIZON_MONTHS."""
    if months is not None:
        val = safe_int(months, default=0)
    else:
        raw = optional_env("AI_LONG_HORIZON_MONTHS", "")
        val = safe_int(raw, default=36) if str(raw or "").strip() else 36
    return max(1, min(60, val if val > 0 else 36))


def resolve_operator_note_ttl_days(ttl_days: Optional[float] = None) -> float:
    """Resolve default operator strategic note TTL in days from explicit arg or AI_OPERATOR_NOTE_TTL_DAYS."""
    if ttl_days is not None:
        val = safe_pos_float(ttl_days, default=None)
    else:
        raw = optional_env("AI_OPERATOR_NOTE_TTL_DAYS", "")
        val = safe_pos_float(raw, default=5.0) if str(raw or "").strip() else 5.0
    return max(0.25, min(90.0, val if val is not None else 5.0))


def format_horizon_label(months: int) -> str:
    """Format a compact human-readable horizon label (e.g. 36 -> '3y', 24 -> '2y', 18 -> '18m')."""
    m = max(1, safe_int(months, default=36))
    if m % 12 == 0:
        return f"{m // 12}y"
    return f"{m}m"


def _fmt_compact_px(px: Any) -> str:
    v = safe_pos_float(px, default=None)
    if v is None:
        return "-"
    if v >= 10_000.0:
        return f"{v / 1000.0:.1f}K"
    if v >= 1_000.0:
        return f"{v:,.0f}"
    if v >= 100.0:
        return f"{v:.1f}"
    if v >= 1.0:
        return f"{v:.2f}"
    return f"{v:.4f}"


def _fmt_range_px(px: Any) -> str:
    v = safe_pos_float(px, default=None)
    if v is None:
        return "-"
    if v >= 10_000.0:
        return f"${v / 1000.0:.1f}K"
    if v >= 1_000.0:
        return f"${v:,.0f}"
    if v >= 10.0:
        return f"${v:.2f}"
    if v >= 1.0:
        return f"${v:.3f}"
    return f"${v:.4f}"


def _normalize_daily_bars(
    raw_bars: Sequence[Sequence[Any]],
    *,
    max_ts_ms: Optional[float] = None,
) -> List[List[float]]:
    """Normalize and deduplicate daily bars into sorted ``[ts_ms, open, high, low, close, vol]`` rows."""
    by_day: Dict[str, List[float]] = {}
    upper_ts_ms = (
        min(max_ts_ms, _MAX_VALID_TS_MS)
        if (max_ts_ms is not None and max_ts_ms > 0.0)
        else _MAX_VALID_TS_MS
    )
    for row in raw_bars or ():
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        ts_raw = safe_pos_float(row[0], default=None)
        if ts_raw is None:
            continue
        ts_ms = ts_raw if ts_raw > 1e11 else ts_raw * 1000.0
        if ts_ms <= 0.0 or ts_ms >= _MAX_VALID_TS_MS or ts_ms > upper_ts_ms:
            continue
        if len(row) >= 5:
            o_v = safe_pos_float(row[1], default=None)
            h_v = safe_pos_float(row[2], default=None)
            l_v = safe_pos_float(row[3], default=None)
            c_v = safe_pos_float(row[4], default=None)
            v_v = safe_nonneg_float(row[5], default=0.0) if len(row) >= 6 else 0.0
            if c_v is None:
                continue
            o_f = o_v if o_v is not None else c_v
            h_f = max(h_v if h_v is not None else c_v, o_f, c_v)
            l_f = min(l_v if l_v is not None else c_v, o_f, c_v)
        else:
            c_v = safe_pos_float(row[1], default=None)
            if c_v is None:
                continue
            o_f = h_f = l_f = c_v
            v_v = safe_nonneg_float(row[2], default=0.0) if len(row) >= 3 else 0.0
        day_key = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        prev = by_day.get(day_key)
        if prev is None:
            by_day[day_key] = [round(ts_ms, 0), o_f, h_f, l_f, c_v, v_v]
        else:
            prev[0] = max(prev[0], round(ts_ms, 0))
            prev[2] = max(prev[2], h_f)
            prev[3] = min(prev[3], l_f)
            prev[4] = c_v
            prev[5] = prev[5] + v_v
    bars = [by_day[k] for k in sorted(by_day.keys())]
    if len(bars) >= 3:
        # Clamp isolated exchange listing-minute print spikes on bar 0 (and bar 1 UTC rollover when >=4 bars,
        # e.g. TAOUSDC $999.90, ARBUSDC $2.8898) against the subsequent 5 trading days.
        clamp_count = 2 if len(bars) >= 4 else 1
        for idx in range(clamp_count - 1, -1, -1):
            b_cur = bars[idx]
            body_hi, body_lo = max(b_cur[1], b_cur[4]), min(b_cur[1], b_cur[4])
            follow = bars[idx + 1 : idx + 6]
            if not follow:
                continue
            follow_hi = max(b[2] for b in follow)
            follow_lo = min(b[3] for b in follow)
            if b_cur[2] > body_hi * 1.40 and b_cur[2] > follow_hi * 1.25:
                b_cur[2] = body_hi
            if b_cur[3] < body_lo * 0.60 and b_cur[3] < follow_lo * 0.75:
                b_cur[3] = body_lo
    return bars


def compute_zigzag_swings(
    daily_bars: Sequence[Sequence[float]],
    *,
    threshold_pct: float = 15.0,
    max_pivots: int = 8,
    preserve_intraday: bool = False,
) -> List[Dict[str, Any]]:
    """Extract major alternating high/low ZigZag pivots from OHLC bars without temporal aliasing."""
    if preserve_intraday:
        bars = [
            [
                t_ms,
                safe_pos_float(b[1], 0.0) or 0.0,
                safe_pos_float(b[2], 0.0) or 0.0,
                safe_pos_float(b[3], 0.0) or 0.0,
                safe_pos_float(b[4], 0.0) or 0.0,
                safe_nonneg_float(b[5], 0.0) if len(b) > 5 else 0.0,
            ]
            for b in (daily_bars or ())
            if isinstance(b, (list, tuple))
            and len(b) >= 5
            and (t_v := safe_pos_float(b[0], default=None)) is not None
            and 0.0 < (t_ms := (t_v if t_v > 1e11 else t_v * 1000.0)) < _MAX_VALID_TS_MS
        ]
        bars.sort(key=lambda r: r[0])
    else:
        bars = _normalize_daily_bars(daily_bars)
    if len(bars) < 2:
        return []

    lbl_fmt = "%m-%d" if preserve_intraday else "%y-%m"

    def _run_zigzag(thr_pct: float) -> List[Dict[str, Any]]:
        thr = max(1.0, thr_pct) / 100.0
        pivots: List[Dict[str, Any]] = []
        trend = 0  # 1 = searching peak, -1 = searching trough
        ext_hi = bars[0][2]
        ext_hi_ts = bars[0][0]
        ext_lo = bars[0][3]
        ext_lo_ts = bars[0][0]

        def _ym(ts_ms: float) -> str:
            return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime(lbl_fmt)

        for bar in bars[1:]:
            ts_ms, _, h_v, l_v, _, _ = bar
            if trend == 0:
                if h_v > ext_hi:
                    ext_hi, ext_hi_ts = h_v, ts_ms
                if l_v < ext_lo:
                    ext_lo, ext_lo_ts = l_v, ts_ms
                if ext_lo > 0.0 and (h_v - ext_lo) / ext_lo >= thr:
                    pivots.append({"ym": _ym(ext_lo_ts), "px": round(ext_lo, 6), "kind": "L", "ts_ms": ext_lo_ts})
                    trend = 1
                    ext_hi, ext_hi_ts = h_v, ts_ms
                elif ext_hi > 0.0 and (ext_hi - l_v) / ext_hi >= thr:
                    pivots.append({"ym": _ym(ext_hi_ts), "px": round(ext_hi, 6), "kind": "H", "ts_ms": ext_hi_ts})
                    trend = -1
                    ext_lo, ext_lo_ts = l_v, ts_ms
            elif trend == 1:
                if h_v >= ext_hi:
                    ext_hi, ext_hi_ts = h_v, ts_ms
                elif ext_hi > 0.0 and (ext_hi - l_v) / ext_hi >= thr:
                    pivots.append({"ym": _ym(ext_hi_ts), "px": round(ext_hi, 6), "kind": "H", "ts_ms": ext_hi_ts})
                    trend = -1
                    ext_lo, ext_lo_ts = l_v, ts_ms
            else:
                if l_v <= ext_lo:
                    ext_lo, ext_lo_ts = l_v, ts_ms
                elif ext_lo > 0.0 and (h_v - ext_lo) / ext_lo >= thr:
                    pivots.append({"ym": _ym(ext_lo_ts), "px": round(ext_lo, 6), "kind": "L", "ts_ms": ext_lo_ts})
                    trend = 1
                    ext_hi, ext_hi_ts = h_v, ts_ms

        if trend == 1:
            pivots.append({"ym": _ym(ext_hi_ts), "px": round(ext_hi, 6), "kind": "H", "ts_ms": ext_hi_ts})
        elif trend == -1:
            pivots.append({"ym": _ym(ext_lo_ts), "px": round(ext_lo, 6), "kind": "L", "ts_ms": ext_lo_ts})
        else:
            pivots.append({"ym": _ym(bars[0][0]), "px": round(bars[0][4], 6), "kind": "S", "ts_ms": bars[0][0]})
        return pivots

    pivots = _run_zigzag(threshold_pct)
    if len(pivots) < 3 and threshold_pct > 8.0:
        pivots = _run_zigzag(8.0)
    if len(pivots) > max_pivots:
        for step_thr in (20.0, 25.0, 32.0, 42.0, 55.0, 75.0):
            if step_thr <= threshold_pct:
                continue
            cand = _run_zigzag(step_thr)
            if len(cand) >= 2:
                pivots = cand
            if len(pivots) <= max_pivots:
                break
    if len(pivots) > max_pivots:
        pivots = pivots[-max_pivots:]
    return [{"ym": p["ym"], "px": p["px"], "kind": p["kind"]} for p in pivots]


def aggregate_weekly_bars(daily_bars: Sequence[Sequence[float]]) -> List[List[float]]:
    """Aggregate normalized daily OHLCV bars into ISO-week ``[ts_ms, open, high, low, close, vol]`` bars."""
    bars = _normalize_daily_bars(daily_bars)
    weeks: Dict[Tuple[int, int], List[float]] = {}
    for ts_ms, o_v, h_v, l_v, c_v, v_v in bars:
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        iso = dt.isocalendar()
        wk_key = (iso[0], iso[1])
        cur = weeks.get(wk_key)
        if cur is None:
            weeks[wk_key] = [round(ts_ms, 0), round(o_v, 6), round(h_v, 6), round(l_v, 6), round(c_v, 6), round(v_v, 2)]
        else:
            cur[0] = round(ts_ms, 0)
            cur[2] = round(max(cur[2], h_v), 6)
            cur[3] = round(min(cur[3], l_v), 6)
            cur[4] = round(c_v, 6)
            cur[5] = round(cur[5] + v_v, 2)
    return [weeks[k] for k in sorted(weeks.keys())]


def _pct_chg(cur_px: float, ref_px: Optional[float]) -> Optional[float]:
    if ref_px is None or ref_px <= 0.0 or cur_px <= 0.0:
        return None
    return round((cur_px - ref_px) / ref_px * 100.0, 2)


def _range_pos(cur_px: float, lo_px: Optional[float], hi_px: Optional[float]) -> Optional[float]:
    if lo_px is None or hi_px is None or hi_px <= lo_px:
        return None
    return round(max(0.0, min(100.0, (cur_px - lo_px) / (hi_px - lo_px) * 100.0)), 1)


def _find_close_at_or_before(bars: Sequence[Sequence[float]], target_ts_ms: float) -> Optional[float]:
    cand: Optional[float] = None
    for b in bars:
        if b[0] <= target_ts_ms:
            cand = b[4]
        else:
            break
    return cand


def evaluate_symbol_long_horizon(
    symbol: str,
    daily_bars: Sequence[Sequence[Any]],
    *,
    months: Optional[int] = None,
    now_ts: Optional[float] = None,
    live_price: Optional[float] = None,
    source: str = "",
    include_bars: bool = True,
) -> Optional[Dict[str, Any]]:
    """Compute multi-month/annual structural anchors, ZigZag swings, and optional embedded zoom bars for one symbol."""
    eff_months = resolve_long_horizon_months(months)
    eff_now = resolve_now_ts(now_ts)
    all_bars = _normalize_daily_bars(daily_bars, max_ts_ms=eff_now * 1000.0 + _MS_PER_DAY)
    if len(all_bars) < 2:
        return None
    last_ts_ms = all_bars[-1][0]
    ref_end_ms = max(last_ts_ms, eff_now * 1000.0)
    horizon_days = round(eff_months * _DAYS_PER_MONTH)
    horizon_cut_ms = ref_end_ms - horizon_days * _MS_PER_DAY
    window_bars = [b for b in all_bars if b[0] >= horizon_cut_ms]
    if len(window_bars) < 2:
        window_bars = list(all_bars)

    last_close = all_bars[-1][4]
    cur_px = safe_pos_float(live_price, default=None) or last_close
    ref_year = datetime.fromtimestamp(ref_end_ms / 1000.0, tz=timezone.utc).year
    jan1_ms = datetime(ref_year, 1, 1, tzinfo=timezone.utc).timestamp() * 1000.0

    # YTD reference: last close before Jan 1 of current year if available, else first bar open within early January (<= 10d grace for New Year holidays)
    ytd_ref = _find_close_at_or_before(all_bars, jan1_ms - 1.0)
    if ytd_ref is None:
        jan_grace_ms = jan1_ms + 10.0 * _MS_PER_DAY
        for b in all_bars:
            if jan1_ms <= b[0] <= jan_grace_ms:
                ytd_ref = b[1]
                break

    ref_30d = _find_close_at_or_before(all_bars, ref_end_ms - 30.0 * _MS_PER_DAY)
    ref_90d = _find_close_at_or_before(all_bars, ref_end_ms - 90.0 * _MS_PER_DAY)
    ref_1y = _find_close_at_or_before(all_bars, ref_end_ms - 365.0 * _MS_PER_DAY)
    ref_horizon = window_bars[0][1]

    bars_52w = [b for b in all_bars if b[0] >= ref_end_ms - 365.0 * _MS_PER_DAY] or list(window_bars)
    low_52w = min(b[3] for b in bars_52w)
    high_52w = max(b[2] for b in bars_52w)
    low_hor = min(b[3] for b in window_bars)
    high_hor = max(b[2] for b in window_bars)

    closes = [b[4] for b in all_bars]
    ma50 = round(sum(closes[-50:]) / 50.0, 6) if len(closes) >= 50 else None
    ma200 = round(sum(closes[-200:]) / 200.0, 6) if len(closes) >= 200 else None

    first_dt = datetime.fromtimestamp(window_bars[0][0] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(all_bars[-1][0] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    span_days = max(1, round((all_bars[-1][0] - window_bars[0][0]) / _MS_PER_DAY))

    swings = compute_zigzag_swings(window_bars, threshold_pct=15.0 if eff_months >= 12 else 10.0, max_pivots=8)
    swings_12m = compute_zigzag_swings(bars_52w, threshold_pct=15.0, max_pivots=8)
    result: Dict[str, Any] = {
        "symbol": str(symbol).strip(),
        "source": str(source or ""),
        "months": eff_months,
        "horizon_label": format_horizon_label(eff_months),
        "history_days": span_days,
        "bar_count": len(window_bars),
        "first_date": first_dt,
        "last_date": last_dt,
        "last_close": round(last_close, 6),
        "ytd_ref": round(ytd_ref, 6) if ytd_ref is not None else None,
        "ytd_pct": _pct_chg(cur_px, ytd_ref),
        "ref_30d": round(ref_30d, 6) if ref_30d is not None else None,
        "chg_30d_pct": _pct_chg(cur_px, ref_30d),
        "ref_90d": round(ref_90d, 6) if ref_90d is not None else None,
        "chg_90d_pct": _pct_chg(cur_px, ref_90d),
        "ref_1y": round(ref_1y, 6) if ref_1y is not None else None,
        "chg_1y_pct": _pct_chg(cur_px, ref_1y),
        "ref_horizon": round(ref_horizon, 6) if ref_horizon is not None else None,
        "chg_horizon_pct": _pct_chg(cur_px, ref_horizon),
        "low_52w": round(low_52w, 6),
        "high_52w": round(high_52w, 6),
        "pos_52w_pct": _range_pos(cur_px, low_52w, high_52w),
        "dd_52w_high_pct": _pct_chg(cur_px, high_52w),
        "low_horizon": round(low_hor, 6),
        "high_horizon": round(high_hor, 6),
        "pos_horizon_pct": _range_pos(cur_px, low_hor, high_hor),
        "dd_horizon_high_pct": _pct_chg(cur_px, high_hor),
        "ma50": ma50,
        "vs_ma50_pct": _pct_chg(cur_px, ma50),
        "ma200": ma200,
        "vs_ma200_pct": _pct_chg(cur_px, ma200),
        "swings": swings,
        "swings_12m": swings_12m,
    }
    if include_bars:
        result["weekly_bars"] = aggregate_weekly_bars(window_bars)
        result["recent_daily_bars"] = [
            [round(b[0], 0), round(b[1], 6), round(b[2], 6), round(b[3], 6), round(b[4], 6), round(b[5], 2)]
            for b in window_bars[-90:]
        ]
    return result


def recalculate_long_horizon_with_live_price(
    item: Mapping[str, Any],
    live_price: Optional[float],
    *,
    live_low: Optional[float] = None,
    live_high: Optional[float] = None,
) -> Dict[str, Any]:
    """Recalculate long-horizon percentages and range positions against live spot and intraday extremes without disk I/O."""
    out = dict(item)
    px = safe_pos_float(live_price, default=None)
    if px is None:
        return out
    out["live_price"] = round(px, 6)
    lo_f = safe_pos_float(live_low, default=None)
    hi_f = safe_pos_float(live_high, default=None)
    lo_bound = min(px, lo_f) if lo_f is not None else px
    hi_bound = max(px, hi_f) if hi_f is not None else px
    first_dt_s = str(item.get("first_date") or "").strip()
    last_dt_s = str(item.get("last_date") or "").strip()
    midyear_listing = (
        len(first_dt_s) >= 10
        and len(last_dt_s) >= 4
        and first_dt_s[:4] == last_dt_s[:4]
        and first_dt_s[:10] > f"{last_dt_s[:4]}-01-11"
    )
    if midyear_listing:
        out["ytd_ref"] = None
        out["ytd_pct"] = None
    elif (ytd_r := safe_pos_float(item.get("ytd_ref"), default=None)) is not None:
        out["ytd_pct"] = _pct_chg(px, ytd_r)
    if (r30 := safe_pos_float(item.get("ref_30d"), default=None)) is not None:
        out["chg_30d_pct"] = _pct_chg(px, r30)
    if (r90 := safe_pos_float(item.get("ref_90d"), default=None)) is not None:
        out["chg_90d_pct"] = _pct_chg(px, r90)
    if (r1y := safe_pos_float(item.get("ref_1y"), default=None)) is not None:
        out["chg_1y_pct"] = _pct_chg(px, r1y)
    if (rhor := safe_pos_float(item.get("ref_horizon"), default=None)) is not None:
        out["chg_horizon_pct"] = _pct_chg(px, rhor)
    if (l52 := safe_pos_float(item.get("low_52w"), default=None)) is not None and (
        h52 := safe_pos_float(item.get("high_52w"), default=None)
    ) is not None:
        eff_l52 = min(l52, lo_bound)
        eff_h52 = max(h52, hi_bound)
        out["low_52w"] = round(eff_l52, 6)
        out["high_52w"] = round(eff_h52, 6)
        out["pos_52w_pct"] = _range_pos(px, eff_l52, eff_h52)
        out["dd_52w_high_pct"] = _pct_chg(px, eff_h52)
    if (lhor := safe_pos_float(item.get("low_horizon"), default=None)) is not None and (
        hhor := safe_pos_float(item.get("high_horizon"), default=None)
    ) is not None:
        eff_lh = min(lhor, lo_bound)
        eff_hh = max(hhor, hi_bound)
        out["low_horizon"] = round(eff_lh, 6)
        out["high_horizon"] = round(eff_hh, 6)
        out["pos_horizon_pct"] = _range_pos(px, eff_lh, eff_hh)
        out["dd_horizon_high_pct"] = _pct_chg(px, eff_hh)
    if (ma50 := safe_pos_float(item.get("ma50"), default=None)) is not None:
        out["vs_ma50_pct"] = _pct_chg(px, ma50)
    if (ma200 := safe_pos_float(item.get("ma200"), default=None)) is not None:
        out["vs_ma200_pct"] = _pct_chg(px, ma200)
    return out


def _filter_swings_within_52w(
    swings: Sequence[Mapping[str, Any]],
    rec: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Keep only swings whose price sits inside the item's 52-week range (within 1.5% tolerance)."""
    lo52 = safe_pos_float(rec.get("low_52w"), default=None)
    hi52 = safe_pos_float(rec.get("high_52w"), default=None)
    out: List[Dict[str, Any]] = []
    for sw in swings or ():
        if not isinstance(sw, Mapping) or not sw.get("ym"):
            continue
        px_v = safe_pos_float(sw.get("px"), default=None)
        if px_v is None:
            continue
        if lo52 is not None and px_v < lo52 * 0.985:
            continue
        if hi52 is not None and px_v > hi52 * 1.015:
            continue
        out.append({"ym": str(sw["ym"]), "px": px_v, "kind": str(sw.get("kind") or "")})
    return out


def _resolve_12m_swings(
    rec: Mapping[str, Any],
    *,
    max_pivots: int = 8,
) -> List[Dict[str, Any]]:
    """Resolve 12-month ZigZag swings for a long-horizon record without disk/network I/O."""
    raw_12m = rec.get("swings_12m")
    if isinstance(raw_12m, list) and raw_12m:
        filtered = _filter_swings_within_52w(raw_12m, rec)
        if filtered:
            return filtered[:max_pivots]

    for bar_key in ("weekly_bars", "recent_daily_bars"):
        raw_bars = rec.get(bar_key)
        if not isinstance(raw_bars, list) or len(raw_bars) < 2:
            continue
        last_ts = safe_pos_float(raw_bars[-1][0], default=None) if isinstance(raw_bars[-1], (list, tuple)) and raw_bars[-1] else None
        if last_ts is None:
            continue
        last_ms = last_ts if last_ts > 1e11 else last_ts * 1000.0
        cut_ms = last_ms - 365.0 * _MS_PER_DAY
        bars_12m = [
            b for b in raw_bars
            if isinstance(b, (list, tuple))
            and b
            and (bt := safe_pos_float(b[0], default=None)) is not None
            and (bt if bt > 1e11 else bt * 1000.0) >= cut_ms
        ]
        if len(bars_12m) >= 2:
            computed = compute_zigzag_swings(bars_12m, threshold_pct=15.0, max_pivots=max_pivots)
            filtered = _filter_swings_within_52w(computed, rec)
            if filtered:
                return filtered

    raw_sw = rec.get("swings")
    if isinstance(raw_sw, list) and raw_sw:
        cutoff_ym: Optional[str] = None
        last_dt_s = str(rec.get("last_date") or "").strip()
        if (m_dt := _YM_RE.match(last_dt_s)) is not None:
            yr = safe_int(m_dt.group(1), default=0)
            mo = safe_int(m_dt.group(2), default=0)
            if yr >= 2000 and 1 <= mo <= 12:
                cutoff_ym = f"{(yr - 1) % 100:02d}-{mo:02d}"
        cands = [
            sw for sw in raw_sw
            if isinstance(sw, Mapping)
            and sw.get("ym")
            and (cutoff_ym is None or str(sw["ym"]) >= cutoff_ym)
        ]
        return _filter_swings_within_52w(cands, rec)[:max_pivots]
    return []


def _find_near_12m_swing_low(
    rec: Mapping[str, Any],
    live_px: Optional[float],
    *,
    max_above_pct: float = ANNUAL_CHART_NEAR_SWING_LOW_PCT,
    max_undercut_pct: float = ANNUAL_CHART_SWING_LOW_UNDERCUT_PCT,
) -> Tuple[Optional[float], Optional[float]]:
    """Return ``(swing_low_px, abs_dist_pct)`` if ``live_px`` is near a prior confirmed 12m ZigZag swing low."""
    px = safe_pos_float(live_px, default=None)
    if px is None:
        return None, None
    swings = _resolve_12m_swings(rec)
    # Exclude the trailing in-progress pivot so a falling symbol does not trivially match its own live low.
    if len(swings) < 2:
        return None, None
    best_px: Optional[float] = None
    best_abs_dist: Optional[float] = None
    for sw in swings[:-1]:
        if str(sw.get("kind") or "").upper() != "L":
            continue
        sw_px = safe_pos_float(sw.get("px"), default=None)
        if sw_px is None:
            continue
        dist_pct = ((px - sw_px) / sw_px) * 100.0
        if -max_undercut_pct <= dist_pct <= max_above_pct:
            abs_d = abs(dist_pct)
            if best_abs_dist is None or abs_d < best_abs_dist:
                best_px = sw_px
                best_abs_dist = abs_d
    return best_px, best_abs_dist


def _resolve_scope_deployable_cash_usd(
    portfolio_summary: Mapping[str, Any],
    scope_s: str,
) -> float:
    """Resolve deployable free quote cash (USD) for the active scope from ``portfolio_summary`` (zero I/O)."""
    is_eq_scope = scope_s in ("equities", "equity")
    vqc = portfolio_summary.get("venue_quote_cash")
    if isinstance(vqc, Mapping) and vqc:
        scoped_sum = 0.0
        matched_any = False
        for k_raw, v_raw in vqc.items():
            if not isinstance(v_raw, Mapping):
                continue
            k_s = str(k_raw or "").strip().lower()
            ven_s = str(v_raw.get("venue") or (k_s.split(":", 1)[0] if ":" in k_s else "")).strip().lower()
            ven_is_eq = is_equity_venue(ven_s)
            if is_eq_scope and not ven_is_eq:
                continue
            if scope_s == "crypto" and ven_is_eq:
                continue
            matched_any = True
            free_u = safe_nonneg_float(v_raw.get("free_usd"), default=None)
            if free_u is None:
                quote_u = str(v_raw.get("asset") or (k_s.split(":", 1)[1] if ":" in k_s else "")).strip().upper()
                if quote_u in ("USD", "USDC", "USDT", "ZUSD"):
                    free_u = safe_nonneg_float(v_raw.get("free"), default=None)
            if free_u is not None:
                scoped_sum += free_u
        if matched_any:
            return scoped_sum

    for container_key, field_keys in (
        ("portfolio_risk_engine", ("global_free_cash_usd", "free_cash_usd")),
        ("unified_nav", ("free_cash_usd",)),
    ):
        sub = portfolio_summary.get(container_key)
        if isinstance(sub, Mapping):
            for fk in field_keys:
                if (val := safe_nonneg_float(sub.get(fk), default=None)) is not None:
                    return val

    if (direct_fc := safe_nonneg_float(portfolio_summary.get("free_cash_usd"), default=None)) is not None:
        return direct_fc

    best_buy = 0.0
    raw_trad = portfolio_summary.get("tradable_positions")
    if isinstance(raw_trad, (list, tuple)):
        for pos in raw_trad:
            if not isinstance(pos, Mapping):
                continue
            raw_sym = str(pos.get("disp_symbol") or pos.get("symbol") or "").strip()
            if not raw_sym:
                continue
            is_eq = is_equity_symbol(raw_sym)
            if is_eq_scope and not is_eq:
                continue
            if scope_s == "crypto" and is_eq:
                continue
            if (mb := safe_nonneg_float(pos.get("effective_max_buy_usd"), default=None)) is not None:
                best_buy = max(best_buy, mb)
    return best_buy


def format_long_horizon_section_lines(
    snapshot: Optional[Mapping[str, Any]],
    *,
    prices_and_trends: Optional[Mapping[str, Any]] = None,
    extra_live_prices: Optional[Mapping[str, Any]] = None,
    asset_scope: str = "all",
    tag: str = "",
    include_chart_view_hint: bool = True,
) -> List[str]:
    """Render compact Multi-Month / Annual structure table and ZigZag swings for Section 2."""
    if not isinstance(snapshot, Mapping):
        return []
    raw_items = snapshot.get("items")
    if not isinstance(raw_items, Mapping) or not raw_items:
        return []
    scope_s = str(asset_scope or "all").strip().lower()
    is_eq_scope = scope_s in ("equities", "equity")
    pt_map = prices_and_trends if isinstance(prices_and_trends, Mapping) else {}
    ex_map = extra_live_prices if isinstance(extra_live_prices, Mapping) else {}
    eff_months = resolve_long_horizon_months(safe_int(snapshot.get("months"), default=None) if snapshot.get("months") else None)
    hor_lbl = str(snapshot.get("horizon_label") or format_horizon_label(eff_months))

    selected: List[Tuple[str, Dict[str, Any]]] = []
    for sym, item in raw_items.items():
        if not isinstance(item, Mapping):
            continue
        sym_s = str(sym).strip()
        if not sym_s:
            continue
        is_eq = is_equity_symbol(sym_s)
        is_tok = is_kraken_tokenized_asset(sym_s)
        is_bench = sym_s.upper() in ("SPY", "QQQ")
        if is_eq_scope:
            if not (is_eq or is_bench or canonical_base_asset(sym_s) == "BTC"):
                continue
        elif scope_s == "crypto":
            if is_eq or is_bench:
                continue
            if pt_map and not (sym_s in pt_map or canonical_base_asset(sym_s) == "BTC" or is_tok):
                continue
        live_px = None
        live_lo = None
        live_hi = None
        pt_entry = pt_map.get(sym_s)
        if isinstance(pt_entry, Mapping):
            live_px = safe_pos_float(pt_entry.get("price"), default=None)
            lo_cands = [
                v for k in ("low_15m", "low_24h", "low_7d")
                if (v := safe_pos_float(pt_entry.get(k), default=None)) is not None
            ]
            hi_cands = [
                v for k in ("high_15m", "high_24h", "high_7d")
                if (v := safe_pos_float(pt_entry.get(k), default=None)) is not None
            ]
            live_lo = min(lo_cands) if lo_cands else None
            live_hi = max(hi_cands) if hi_cands else None
        if live_px is None and ex_map:
            live_px = safe_pos_float(ex_map.get(sym_s), default=None) or safe_pos_float(
                ex_map.get(sym_s.upper()), default=None
            )
            if live_px is None and not is_eq and not is_tok:
                live_px = safe_pos_float(ex_map.get(canonical_base_asset(sym_s)), default=None)
        rec = recalculate_long_horizon_with_live_price(item, live_px, live_low=live_lo, live_high=live_hi)
        selected.append((sym_s, rec))

    if not selected:
        return []

    def _sort_key(pair: Tuple[str, Dict[str, Any]]) -> Tuple[int, str]:
        s = pair[0]
        if canonical_base_asset(s) == "BTC" and not is_equity_or_tokenized_symbol(s):
            return (0, s)
        if s.upper() in ("SPY", "QQQ"):
            return (1, s)
        return (2, s)

    selected.sort(key=_sort_key)
    is_compact_crypto = scope_s == "crypto"
    show_hor_col = (eff_months != 12) and not is_compact_crypto
    show_swings_col = True
    swings_lbl = "12m" if is_compact_crypto else hor_lbl
    hor_hdr = f" {hor_lbl} Range (Pos) |" if show_hor_col else ""
    hor_sep = "---|" if show_hor_col else ""
    sw_hdr = f" Swings ({swings_lbl}, YY-MM:px) |" if show_swings_col else ""
    sw_sep = "---|" if show_swings_col else ""
    hor_desc = f"{hor_lbl} / {eff_months}m" if hor_lbl != f"{eff_months}m" else f"{eff_months}m"
    zoom_sfx = "; zoom via verify_tools/chart_view.py" if include_chart_view_hint else ""
    out: List[str] = [
        f"  * Multi-Month & Annual Structure ({hor_desc} lookback; YTD, 52w, MA50/MA200{zoom_sfx}){tag}:",
        f"    | Symbol | YTD | 30d | 90d | 52w Range (Pos52w) |{hor_hdr} vs MA50 | vs MA200 |{sw_hdr}",
        f"    |---|---|---|---|---|{hor_sep}---|---|{sw_sep}",
    ]
    for sym_s, rec in selected:
        ytd_s = f"{fmt_signed(rec.get('ytd_pct'), 1)}%" if rec.get("ytd_pct") is not None else "-"
        c30_s = f"{fmt_signed(rec.get('chg_30d_pct'), 1)}%" if rec.get("chg_30d_pct") is not None else "-"
        c90_s = f"{fmt_signed(rec.get('chg_90d_pct'), 1)}%" if rec.get("chg_90d_pct") is not None else "-"
        if rec.get("low_52w") is not None and rec.get("high_52w") is not None:
            p52 = f" ({rec['pos_52w_pct']}%)" if rec.get("pos_52w_pct") is not None else ""
            r52_s = f"[{_fmt_range_px(rec['low_52w'])}..{_fmt_range_px(rec['high_52w'])}]{p52}"
        else:
            r52_s = "-"
        hor_cell = ""
        if show_hor_col:
            if rec.get("low_horizon") is not None and rec.get("high_horizon") is not None:
                ph = f" ({rec['pos_horizon_pct']}%)" if rec.get("pos_horizon_pct") is not None else ""
                hor_cell = f" [{_fmt_range_px(rec['low_horizon'])}..{_fmt_range_px(rec['high_horizon'])}]{ph} |"
            else:
                hor_cell = " - |"
        m50_s = f"{fmt_signed(rec.get('vs_ma50_pct'), 1)}%" if rec.get("vs_ma50_pct") is not None else "-"
        m200_s = f"{fmt_signed(rec.get('vs_ma200_pct'), 1)}%" if rec.get("vs_ma200_pct") is not None else "-"
        sw_cell = ""
        if show_swings_col:
            swings_raw = (
                _resolve_12m_swings(rec)
                if is_compact_crypto
                else (rec.get("swings") if isinstance(rec.get("swings"), list) else [])
            )
            sw_parts = [f"{sw['ym']}:{_fmt_compact_px(sw.get('px'))}" for sw in swings_raw if isinstance(sw, Mapping) and sw.get("ym")]
            cur_p = rec.get("live_price") or rec.get("last_close")
            if cur_p is not None and sw_parts:
                sw_parts.append(f"now:{_fmt_compact_px(cur_p)}")
            sw_s = "->".join(sw_parts) if sw_parts else "-"
            sw_cell = f" {sw_s} |"
        out.append(
            f"    | {sym_s} | {ytd_s} | {c30_s} | {c90_s} | {r52_s} |{hor_cell} {m50_s} | {m200_s} |{sw_cell}"
        )
    return out


def _normalize_operator_note_scope(asset_scope: Any) -> str:
    raw = str(asset_scope or "all").strip().lower()
    if raw in ("equities", "equity"):
        return "equities"
    if raw == "crypto":
        return "crypto"
    return "all"


def _infer_operator_note_line_scope(line: str) -> str:
    """Infer scope ('crypto', 'equities', or 'all') for an unsectioned symbol-prefixed note line."""
    m = _NOTE_LINE_PREFIX_RE.match(line)
    if m is None:
        return "all"
    tokens = [tok.strip() for tok in m.group(1).split("/") if tok.strip()]
    if not tokens:
        return "all"
    inferred: set[str] = set()
    for tok in tokens:
        tok_u = tok.upper()
        if is_equity_symbol(tok):
            inferred.add("equities")
        elif is_kraken_tokenized_asset(tok) or tok_u in _KNOWN_CRYPTO_NOTE_BASES:
            inferred.add("crypto")
        else:
            base = canonical_base_asset(tok)
            if base and base in _KNOWN_CRYPTO_NOTE_BASES and tok_u != base:
                inferred.add("crypto")
            else:
                return "all"
    if len(inferred) == 1:
        return next(iter(inferred))
    return "all"


def _join_and_cap_note_lines(lines: Sequence[str], max_chars: int) -> str:
    clean = " ".join(ln for ln in lines if ln).strip()
    if not clean:
        return ""
    if len(clean) > max_chars:
        clean = clean[: max(32, max_chars - 3)].rstrip() + "..."
    return clean


def resolve_operator_regime_note_for_scope(
    note: Optional[Mapping[str, Any]],
    asset_scope: Any = "all",
) -> Optional[Dict[str, Any]]:
    """Return a scope-filtered copy of an active operator note (or ``None`` if empty for that scope)."""
    if not isinstance(note, Mapping):
        return None
    scope_s = _normalize_operator_note_scope(asset_scope)
    scoped_texts = note.get("scoped_texts")
    if isinstance(scoped_texts, Mapping):
        text_s = str(scoped_texts.get(scope_s) or "").strip()
        if not text_s:
            return None
        out = dict(note)
        out["text"] = text_s
        return out
    raw_txt = str(note.get("text") or "").strip()
    if not raw_txt:
        return None
    return dict(note)


def parse_operator_regime_note_text(
    raw_text: str,
    *,
    mtime_ts: float,
    now_ts: Optional[float] = None,
    default_ttl_days: Optional[float] = None,
    max_chars: int = 480,
    asset_scope: str = "all",
) -> Optional[Dict[str, Any]]:
    """Parse optional statedb/operator_regime_note.txt with auto-expiry and optional [GLOBAL]/[CRYPTO]/[EQUITIES] sections."""
    if not raw_text or not str(raw_text).strip():
        return None
    eff_now = resolve_now_ts(now_ts)
    eff_mtime = safe_pos_float(mtime_ts, default=eff_now) or eff_now
    if eff_mtime > eff_now + 60.0:
        eff_mtime = eff_now
    ttl_days = resolve_operator_note_ttl_days(default_ttl_days)
    expires_ts = eff_mtime + ttl_days * 86400.0

    current_section: Optional[str] = None
    tagged_lines: List[Tuple[str, str]] = []
    for raw_ln in str(raw_text).splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if not tagged_lines and current_section is None:
            if (m_ttl := _NOTE_TTL_RE.match(ln)) is not None:
                val = safe_pos_float(m_ttl.group(1), default=None)
                unit = (m_ttl.group(2) or "d").lower()
                if val is not None:
                    sec = val * 3600.0 if unit == "h" else val * 86400.0
                    expires_ts = eff_mtime + sec
                continue
            if (m_exp := _NOTE_EXPIRES_RE.match(ln)) is not None:
                d_str = m_exp.group(1)
                hm_str = m_exp.group(2) or "23:59"
                try:
                    dt_exp = datetime.strptime(f"{d_str} {hm_str}", "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                    expires_ts = dt_exp.timestamp()
                    continue
                except ValueError:
                    pass
        if (m_sec := _NOTE_SCOPE_HEADER_RE.match(ln)) is not None:
            hdr = m_sec.group(1).strip().lower()
            current_section = "all" if hdr in ("all", "global") else ("equities" if hdr in ("equities", "equity") else "crypto")
            continue
        line_scope = current_section if current_section is not None else _infer_operator_note_line_scope(ln)
        tagged_lines.append((line_scope, ln))

    if not tagged_lines:
        return None
    if eff_now > expires_ts:
        return None

    all_lines = [ln for _, ln in tagged_lines]
    crypto_lines = [ln for sc, ln in tagged_lines if sc in ("all", "crypto")]
    equities_lines = [ln for sc, ln in tagged_lines if sc in ("all", "equities")]
    scoped_texts = {
        "all": _join_and_cap_note_lines(all_lines, max_chars),
        "crypto": _join_and_cap_note_lines(crypto_lines, max_chars),
        "equities": _join_and_cap_note_lines(equities_lines, max_chars),
    }
    scope_s = _normalize_operator_note_scope(asset_scope)
    clean_text = scoped_texts.get(scope_s, "")
    if not clean_text:
        return None

    age_days = max(0.0, (eff_now - eff_mtime) / 86400.0)
    rem_days = max(0.0, (expires_ts - eff_now) / 86400.0)
    upd_iso = datetime.fromtimestamp(eff_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
    return {
        "text": clean_text,
        "scoped_texts": scoped_texts,
        "updated_date": upd_iso,
        "mtime_ts": round(eff_mtime, 3),
        "expires_ts": round(expires_ts, 3),
        "age_days": round(age_days, 2),
        "expires_in_days": round(rem_days, 2),
    }


def evaluate_price_watcher_alerts(
    raw_state: Mapping[str, Any],
    *,
    now_ts: Optional[float] = None,
    max_age_hours: float = _DEFAULT_PRICE_WATCHER_WINDOW_H,
) -> Optional[Dict[str, Any]]:
    """Parse ``price_watcher_state.json`` into fresh, deduplicated 24h ``ntfy-price-1978`` threshold alerts.

    Pure deterministic evaluator (zero I/O). Keeps only non-future alerts within ``max_age_hours``,
    normalizes symbol keys via ``canonical_base_asset``, and deduplicates per ``(symbol, direction)``
    retaining the most recent event. Returns ``None`` when no fresh alerts exist.
    """
    if not isinstance(raw_state, Mapping) or not raw_state:
        return None
    eff_now = resolve_now_ts(now_ts)
    win_h = safe_pos_float(max_age_hours, default=_DEFAULT_PRICE_WATCHER_WINDOW_H) or _DEFAULT_PRICE_WATCHER_WINDOW_H
    cutoff_ts = eff_now - win_h * 3600.0
    dedup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for raw_key, raw_val in raw_state.items():
        if not isinstance(raw_key, str):
            continue
        m = _PRICE_WATCHER_KEY_RE.match(raw_key.strip())
        if not m:
            continue
        raw_sym = m.group(1).strip()
        base = canonical_base_asset(raw_sym) or raw_sym.upper()
        if not base:
            continue
        direction = "RISE" if m.group(2).lower() == "up" else "DROP"
        if isinstance(raw_val, Mapping):
            ts_val = safe_pos_float(raw_val.get("ts"), default=None)
            tier = max(1, safe_int(raw_val.get("tier"), default=1))
            mag = safe_pos_float(raw_val.get("last_pct"), default=None)
        else:
            ts_val = safe_pos_float(raw_val, default=None)
            tier = 1
            mag = None
        if ts_val is None or ts_val > eff_now + 60.0 or ts_val < cutoff_ts:
            continue
        signed_pct = (round(mag, 2) if direction == "RISE" else round(-mag, 2)) if mag is not None else None
        key = (base, direction)
        prev = dedup.get(key)
        if prev is not None and prev["ts"] >= ts_val:
            continue
        dedup[key] = {
            "symbol": base,
            "direction": direction,
            "pct": signed_pct,
            "tier": tier,
            "ts": round(ts_val, 3),
            "age_h": round(max(0.0, (eff_now - ts_val) / 3600.0), 2),
        }
    if not dedup:
        return None
    alerts = sorted(dedup.values(), key=lambda r: (-r["ts"], r["symbol"], r["direction"]))
    return {
        "ts": alerts[0]["ts"],
        "window_hours": round(win_h, 2),
        "alerts": alerts,
    }


def _parse_ym_bound_ms(raw: Optional[str], *, is_end: bool = False) -> Optional[float]:
    if not raw:
        return None
    m = _YM_RE.match(str(raw).strip())
    if not m:
        return None
    yr = safe_int(m.group(1), default=0)
    mo = safe_int(m.group(2), default=0)
    dy = safe_int(m.group(3), default=0) if m.group(3) else 0
    if yr < 2000 or mo < 1 or mo > 12:
        return None
    if dy > 0:
        max_dy = calendar.monthrange(yr, mo)[1]
        dt = datetime(
            yr,
            mo,
            min(dy, max_dy),
            23 if is_end else 0,
            59 if is_end else 0,
            59 if is_end else 0,
            tzinfo=timezone.utc,
        )
        return dt.timestamp() * 1000.0
    if is_end:
        if mo == 12:
            dt = datetime(yr + 1, 1, 1, tzinfo=timezone.utc)
        else:
            dt = datetime(yr, mo + 1, 1, tzinfo=timezone.utc)
        return dt.timestamp() * 1000.0 - 1.0
    return datetime(yr, mo, 1, tzinfo=timezone.utc).timestamp() * 1000.0


def render_ascii_chart_view(
    item: Mapping[str, Any],
    *,
    daily_bars: Optional[Sequence[Sequence[Any]]] = None,
    bars_override: Optional[Sequence[Sequence[Any]]] = None,
    start_ym: Optional[str] = None,
    end_ym: Optional[str] = None,
    months: Optional[int] = None,
    timeframe: str = "1w",
    width: int = 60,
    height: int = 12,
    live_price: Optional[float] = None,
) -> str:
    """Render an exact ASCII price chart and OHLC summary for any chosen slice (auto, 1w, 1d, 4h, or 1h)."""
    tf = str(timeframe or "auto").strip().lower()
    if tf == "auto":
        has_daily_src = bool(daily_bars) or bool(item.get("recent_daily_bars"))
        req_end_ms = _parse_ym_bound_ms(end_ym, is_end=True)
        req_start_ms = _parse_ym_bound_ms(start_ym, is_end=False)
        short_range = (
            (months is not None and safe_int(months, default=12) <= 4)
            or (
                req_start_ms is not None
                and req_end_ms is not None
                and 0 <= (req_end_ms - req_start_ms) <= 125 * _MS_PER_DAY
            )
        )
        tf = "1d" if (has_daily_src and short_range) else "1w"
    is_intraday = tf in ("1h", "4h")
    if bars_override:
        bars = [
            [
                t_ms,
                safe_pos_float(b[1], 0.0) or 0.0,
                safe_pos_float(b[2], 0.0) or 0.0,
                safe_pos_float(b[3], 0.0) or 0.0,
                safe_pos_float(b[4], 0.0) or 0.0,
                safe_nonneg_float(b[5], 0.0) if len(b) > 5 else 0.0,
            ]
            for b in bars_override
            if isinstance(b, (list, tuple))
            and len(b) >= 5
            and (t_v := safe_pos_float(b[0], default=None)) is not None
            and 0.0 < (t_ms := (t_v if t_v > 1e11 else t_v * 1000.0)) < _MAX_VALID_TS_MS
        ]
        bars.sort(key=lambda r: r[0])
    elif daily_bars:
        norm_daily = _normalize_daily_bars(daily_bars)
        bars = norm_daily if tf == "1d" else aggregate_weekly_bars(norm_daily)
    else:
        raw_bars = item.get("recent_daily_bars") if tf == "1d" else item.get("weekly_bars")
        if not isinstance(raw_bars, list) or not raw_bars:
            raw_bars = item.get("weekly_bars") or item.get("recent_daily_bars") or []
        bars = _normalize_daily_bars(raw_bars) if tf == "1d" else sorted(
            [
                [
                    t_ms,
                    safe_pos_float(b[1], 0.0) or 0.0,
                    safe_pos_float(b[2], 0.0) or 0.0,
                    safe_pos_float(b[3], 0.0) or 0.0,
                    safe_pos_float(b[4], 0.0) or 0.0,
                    safe_nonneg_float(b[5], 0.0) if len(b) > 5 else 0.0,
                ]
                for b in raw_bars
                if isinstance(b, (list, tuple))
                and len(b) >= 5
                and (t_v := safe_pos_float(b[0], default=None)) is not None
                and 0.0 < (t_ms := (t_v if t_v > 1e11 else t_v * 1000.0)) < _MAX_VALID_TS_MS
            ],
            key=lambda r: r[0],
        )
    if not bars:
        return f"No long-horizon bars available for {item.get('symbol', '?')}."

    end_ms = _parse_ym_bound_ms(end_ym, is_end=True) or bars[-1][0]
    start_ms = _parse_ym_bound_ms(start_ym, is_end=False)
    if start_ms is None and months is not None:
        m_val = max(1, safe_int(months, default=12))
        start_ms = end_ms - round(m_val * _DAYS_PER_MONTH) * _MS_PER_DAY
    sliced = [list(b) for b in bars if (start_ms is None or b[0] >= start_ms) and b[0] <= end_ms]
    if not sliced:
        return f"No bars in requested window for {item.get('symbol', '?')}."
    lp_f = safe_pos_float(live_price, default=None)
    if lp_f is not None and sliced:
        last_b = sliced[-1]
        last_b[4] = lp_f
        if lp_f > last_b[2]:
            last_b[2] = lp_f
        if lp_f < last_b[3]:
            last_b[3] = lp_f

    date_fmt = "%Y-%m-%d %H:%M" if is_intraday else "%Y-%m-%d"
    d0 = datetime.fromtimestamp(sliced[0][0] / 1000.0, tz=timezone.utc).strftime(date_fmt)
    d1 = datetime.fromtimestamp(sliced[-1][0] / 1000.0, tz=timezone.utc).strftime(date_fmt)
    open_p, close_p = sliced[0][1], sliced[-1][4]
    lo_p = min(b[3] for b in sliced)
    hi_p = max(b[2] for b in sliced)
    chg = _pct_chg(close_p, open_p)
    pos = _range_pos(close_p, lo_p, hi_p)
    sw_thr = 5.0 if tf == "1h" else (8.0 if tf == "4h" else (12.0 if len(sliced) > 20 else 6.0))
    swings = compute_zigzag_swings(sliced, threshold_pct=sw_thr, max_pivots=10, preserve_intraday=is_intraday)
    sw_str = " -> ".join(f"{s['ym']}:{_fmt_compact_px(s['px'])}" for s in swings) if swings else "-"

    w = max(16, min(80, safe_int(width, default=60)))
    h = max(6, min(20, safe_int(height, default=12)))
    n = len(sliced)
    col_buckets: List[Tuple[float, float, float]] = []
    for col in range(w):
        if n > w:
            b0 = safe_int((col * n) / w, default=0)
            b1 = max(b0 + 1, min(n, safe_int(((col + 1) * n) / w, default=b0 + 1)))
            bucket = sliced[b0:b1]
        else:
            idx = min(n - 1, safe_int((col * (n - 1)) / max(1, w - 1), default=0)) if n > 1 else 0
            bucket = [sliced[idx]]
        col_buckets.append((max(b[2] for b in bucket), min(b[3] for b in bucket), bucket[-1][4]))

    span = max(hi_p - lo_p, 1e-12)
    grid = [[" " for _ in range(w)] for _ in range(h)]
    prev_close_row: Optional[int] = None
    for col, (b_hi, b_lo, b_close) in enumerate(col_buckets):
        r_hi = h - 1 - min(h - 1, max(0, safe_int(((b_hi - lo_p) / span) * (h - 1) + 0.5, default=0)))
        r_lo = h - 1 - min(h - 1, max(0, safe_int(((b_lo - lo_p) / span) * (h - 1) + 0.5, default=0)))
        for rr in range(min(r_hi, r_lo), max(r_hi, r_lo) + 1):
            if grid[rr][col] == " ":
                grid[rr][col] = ":"
        row = h - 1 - min(h - 1, max(0, safe_int(((b_close - lo_p) / span) * (h - 1) + 0.5, default=0)))
        grid[row][col] = "*"
        if prev_close_row is not None:
            c_lo, c_hi = min(row, prev_close_row), max(row, prev_close_row)
            for rr in range(c_lo + 1, c_hi):
                if grid[rr][col] in (" ", ":"):
                    grid[rr][col] = "|"
        prev_close_row = row

    chg_s = f"{fmt_signed(chg, 1)}%" if chg is not None else "-"
    ytd_s = f"{fmt_signed(item.get('ytd_pct'), 1)}%" if item.get("ytd_pct") is not None else "-"
    pos_s = f"{pos}%" if pos is not None else "-"
    lines = [
        f"=== {item.get('symbol', '?')} ({tf}, {d0} .. {d1}, n={n} bars) ===",
        f"Open={_fmt_range_px(open_p)} Close={_fmt_range_px(close_p)} ({chg_s}) | "
        f"Range=[{_fmt_range_px(lo_p)}..{_fmt_range_px(hi_p)}] Pos={pos_s} | "
        f"YTD={ytd_s} | "
        f"MA50={_fmt_range_px(item.get('ma50'))} MA200={_fmt_range_px(item.get('ma200'))}",
        f"Swings: {sw_str}",
        "",
    ]
    for r_idx in range(h):
        lvl = hi_p - (span * r_idx / max(1, h - 1))
        lines.append(f"{_fmt_range_px(lvl):>10s} |{''.join(grid[r_idx])}|")
    lines.append(f"{'':>10s} +{'-' * w}+")
    axis_fmt = "%m-%d %H:%M" if is_intraday else "%Y-%m-%d"
    a0 = datetime.fromtimestamp(sliced[0][0] / 1000.0, tz=timezone.utc).strftime(axis_fmt)
    mid_d = datetime.fromtimestamp(sliced[n // 2][0] / 1000.0, tz=timezone.utc).strftime(axis_fmt)
    a1 = datetime.fromtimestamp(sliced[-1][0] / 1000.0, tz=timezone.utc).strftime(axis_fmt)
    pad = max(1, (w - len(a0) - len(mid_d) - len(a1)) // 2)
    lines.append(f"{'':>11s}{a0}{' ' * pad}{mid_d}{' ' * pad}{a1}")
    return "\n".join(lines)


def _collect_conditional_12m_chart_candidates(
    snapshot: Any,
    *,
    portfolio_summary: Optional[Mapping[str, Any]] = None,
    prices_and_trends: Optional[Mapping[str, Any]] = None,
    extra_live_prices: Optional[Mapping[str, Any]] = None,
    asset_scope: str = "all",
    pos52w_threshold: float = ANNUAL_CHART_POS52W_THRESHOLD,
    min_position_usd: float = ANNUAL_CHART_MIN_POSITION_USD,
    near_invalidation_pct: float = ANNUAL_CHART_NEAR_INVALIDATION_PCT,
    near_swing_low_pct: float = ANNUAL_CHART_NEAR_SWING_LOW_PCT,
    max_symbols: int = ANNUAL_CHART_MAX_SYMBOLS,
) -> List[Dict[str, Any]]:
    """Evaluate held positions at exit risk and flat cash-buy support candidates for conditional 12m charts (zero I/O)."""
    if not isinstance(snapshot, Mapping) or not isinstance(portfolio_summary, Mapping):
        return []
    raw_items = snapshot.get("items")
    if not isinstance(raw_items, Mapping) or not raw_items:
        return []
    raw_tradable = portfolio_summary.get("tradable_positions")
    tradable: Sequence[Any] = raw_tradable if isinstance(raw_tradable, (list, tuple)) else ()

    scope_s = str(asset_scope or "all").strip().lower()
    is_eq_scope = scope_s in ("equities", "equity")
    pt_map = prices_and_trends if isinstance(prices_and_trends, Mapping) else {}
    ex_map = extra_live_prices if isinstance(extra_live_prices, Mapping) else {}
    deployable_cash_usd = _resolve_scope_deployable_cash_usd(portfolio_summary, scope_s)
    if not tradable and deployable_cash_usd < min_position_usd:
        return []

    lh_by_key: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
    for k_raw, v_raw in raw_items.items():
        if not isinstance(v_raw, Mapping):
            continue
        ks = str(k_raw).strip()
        if not ks:
            continue
        lh_by_key[ks.upper()] = (ks, v_raw)
        ck = clean_symbol_key(ks)
        if ck and ck not in lh_by_key:
            lh_by_key[ck] = (ks, v_raw)

    cycle_pnl_by_sym: Dict[str, float] = {}
    cycle_cost_by_sym: Dict[str, float] = {}
    for cyc_map_key in ("binance_cycles", "kraken_cycles", "hyperliquid_cycles", "t212_cycles"):
        cmap = portfolio_summary.get(cyc_map_key)
        if not isinstance(cmap, Mapping):
            continue
        for c_sym, c_info in cmap.items():
            if not isinstance(c_info, Mapping):
                continue
            cu = str(c_sym).strip().upper()
            ck = clean_symbol_key(c_sym) or cu
            pnl_v = safe_float(c_info.get("pnl_vs_avg_pct"), default=None)
            if pnl_v is None:
                pnl_v = safe_float(c_info.get("dd_pct"), default=None)
            cost_v = safe_pos_float(c_info.get("avg_cost_px"), default=None)
            for key_s in (cu, ck):
                if key_s:
                    if pnl_v is not None:
                        cycle_pnl_by_sym[key_s] = pnl_v
                    if cost_v is not None:
                        cycle_cost_by_sym[key_s] = cost_v

    buy_inv_by_sym: Dict[str, float] = {}
    raw_plans = portfolio_summary.get("active_ai_trade_plans")
    if not raw_plans:
        raw_plans = portfolio_summary.get("active_trade_plans")
    plan_items: Sequence[Any] = (
        raw_plans.values() if isinstance(raw_plans, Mapping) else (raw_plans if isinstance(raw_plans, (list, tuple)) else ())
    )
    for pl in plan_items:
        if not isinstance(pl, Mapping):
            continue
        p_side = str(pl.get("side") or pl.get("decision") or "").strip().upper()
        if p_side != "BUY":
            continue
        inv_v = safe_pos_float(pl.get("invalidation_px"), default=None)
        p_sym = str(pl.get("symbol") or "").strip().upper()
        if inv_v is not None and p_sym:
            for key_s in (p_sym, clean_symbol_key(p_sym) or p_sym):
                prev_inv = buy_inv_by_sym.get(key_s)
                if prev_inv is None or inv_v > prev_inv:
                    buy_inv_by_sym[key_s] = inv_v

    def _has_chart_bars(lh_item: Mapping[str, Any]) -> bool:
        return bool(
            (isinstance(lh_item.get("weekly_bars"), list) and lh_item.get("weekly_bars"))
            or (isinstance(lh_item.get("recent_daily_bars"), list) and lh_item.get("recent_daily_bars"))
        )

    def _live_extremes(pt_entry: Any) -> Tuple[Optional[float], Optional[float]]:
        if not isinstance(pt_entry, Mapping):
            return None, None
        lo_cands = [v for k in ("low_15m", "low_24h", "low_7d") if (v := safe_pos_float(pt_entry.get(k), default=None)) is not None]
        hi_cands = [v for k in ("high_15m", "high_24h", "high_7d") if (v := safe_pos_float(pt_entry.get(k), default=None)) is not None]
        return (min(lo_cands) if lo_cands else None), (max(hi_cands) if hi_cands else None)

    candidates: List[Dict[str, Any]] = []
    seen_syms: set[str] = set()
    held_syms: set[str] = set()
    explicit_max_buy_by_sym: Dict[str, float] = {}
    flat_pos_entries: List[Tuple[str, Optional[float]]] = []

    for pos in tradable:
        if not isinstance(pos, Mapping):
            continue
        raw_sym = str(pos.get("disp_symbol") or pos.get("symbol") or "").strip()
        if not raw_sym:
            continue
        sym_u = raw_sym.upper()
        sym_ck = clean_symbol_key(raw_sym) or sym_u
        is_eq = is_equity_symbol(raw_sym)
        if is_eq_scope and not is_eq:
            continue
        if scope_s == "crypto" and is_eq:
            continue

        pos_max_buy = safe_nonneg_float(pos.get("effective_max_buy_usd"), default=None)
        if pos_max_buy is not None:
            for key_s in (sym_u, sym_ck):
                prev_mb = explicit_max_buy_by_sym.get(key_s)
                if prev_mb is None or pos_max_buy > prev_mb:
                    explicit_max_buy_by_sym[key_s] = pos_max_buy

        matched_lh = lh_by_key.get(sym_u) or lh_by_key.get(sym_ck)
        if matched_lh is None:
            continue
        lh_sym, lh_item = matched_lh
        if not _has_chart_bars(lh_item):
            continue

        pt_entry = pt_map.get(lh_sym) or pt_map.get(raw_sym) or pt_map.get(sym_u)
        live_px = safe_pos_float(pt_entry.get("price"), default=None) if isinstance(pt_entry, Mapping) else None
        if live_px is None:
            live_px = safe_pos_float(pos.get("price"), default=None)
        if live_px is None and ex_map:
            live_px = safe_pos_float(ex_map.get(lh_sym) or ex_map.get(sym_u), default=None)

        val_usd = safe_nonneg_float(pos.get("value_usd"), default=None)
        if val_usd is None and live_px is not None:
            qty_b = (safe_nonneg_float(pos.get("free_base"), default=0.0) or 0.0) + (
                safe_nonneg_float(pos.get("locked_base"), default=0.0) or 0.0
            )
            val_usd = qty_b * live_px
        if val_usd is None or val_usd < min_position_usd:
            flat_pos_entries.append((raw_sym, live_px))
            continue

        held_syms.update((sym_u, sym_ck, lh_sym.upper()))
        if sym_u in seen_syms or lh_sym.upper() in seen_syms:
            continue

        live_lo, live_hi = _live_extremes(pt_entry)
        rec = recalculate_long_horizon_with_live_price(lh_item, live_px, live_low=live_lo, live_high=live_hi)
        pos52_v = safe_float(rec.get("pos_52w_pct"), default=None)

        pnl_v = safe_float(pos.get("pnl_vs_avg_pct"), default=None)
        if pnl_v is None:
            pnl_v = safe_float(pos.get("pnl_vs_cost_pct"), default=None)
        if pnl_v is None:
            pnl_v = cycle_pnl_by_sym.get(sym_u)
            if pnl_v is None:
                pnl_v = cycle_pnl_by_sym.get(sym_ck)
        if pnl_v is None and live_px is not None:
            avg_c = (
                safe_pos_float(pos.get("avg_cost_px"), default=None)
                or cycle_cost_by_sym.get(sym_u)
                or cycle_cost_by_sym.get(sym_ck)
            )
            if avg_c is not None and avg_c > 0.0:
                pnl_v = ((live_px - avg_c) / avg_c) * 100.0

        inv_px = buy_inv_by_sym.get(sym_u) or buy_inv_by_sym.get(sym_ck)

        reasons: List[str] = []
        reason_kinds: List[str] = []
        if pos52_v is not None and pos52_v <= pos52w_threshold:
            reasons.append(f"Pos52w={pos52_v:.1f}%")
            reason_kinds.append("pos52w")
        if pnl_v is not None and pnl_v < 0.0:
            reasons.append(f"pnl={fmt_signed(pnl_v, 1)}%")
            reason_kinds.append("underwater")
        if (
            inv_px is not None
            and live_px is not None
            and live_px > 0.0
            and ((live_px - inv_px) / live_px) * 100.0 <= near_invalidation_pct
        ):
            reasons.append(f"near_inv={_fmt_range_px(inv_px)}")
            reason_kinds.append("near_inv")
        if not reasons:
            continue

        seen_syms.update((sym_u, sym_ck, lh_sym.upper()))
        candidates.append({
            "sort_key": (
                0,
                pos52_v if pos52_v is not None else 999.0,
                pnl_v if pnl_v is not None else 999.0,
                lh_sym,
            ),
            "lh_sym": lh_sym,
            "rec": rec,
            "live_px": live_px,
            "reason_s": ", ".join(reasons),
            "reason_kinds": tuple(reason_kinds),
        })

    # Pass 2: flat/cash tradable symbols near annual lows or prior 12m ZigZag swing lows when cash is available.
    if deployable_cash_usd >= min_position_usd:
        flat_queue: List[Tuple[str, Optional[float]]] = list(flat_pos_entries)
        for pt_sym, pt_val in pt_map.items():
            pt_px = safe_pos_float(pt_val.get("price"), default=None) if isinstance(pt_val, Mapping) else None
            flat_queue.append((str(pt_sym).strip(), pt_px))

        for raw_sym, hint_px in flat_queue:
            if not raw_sym:
                continue
            sym_u = raw_sym.upper()
            sym_ck = clean_symbol_key(raw_sym) or sym_u
            if (
                sym_u in seen_syms
                or sym_ck in seen_syms
                or sym_u in held_syms
                or sym_ck in held_syms
                or sym_u in _NON_TRADABLE_MACRO_BENCHMARKS
            ):
                continue
            if is_kraken_tokenized_asset(raw_sym):
                continue
            is_eq = is_equity_symbol(raw_sym)
            if is_eq_scope and not is_eq:
                continue
            if scope_s == "crypto" and is_eq:
                continue
            sym_mb = explicit_max_buy_by_sym.get(sym_u)
            if sym_mb is None:
                sym_mb = explicit_max_buy_by_sym.get(sym_ck)
            if sym_mb is not None and sym_mb < min_position_usd:
                continue

            matched_lh = lh_by_key.get(sym_u) or lh_by_key.get(sym_ck)
            if matched_lh is None:
                continue
            lh_sym, lh_item = matched_lh
            if lh_sym.upper() in seen_syms or lh_sym.upper() in held_syms or not _has_chart_bars(lh_item):
                continue

            pt_entry = pt_map.get(lh_sym) or pt_map.get(raw_sym) or pt_map.get(sym_u)
            live_px = safe_pos_float(pt_entry.get("price"), default=None) if isinstance(pt_entry, Mapping) else None
            if live_px is None:
                live_px = hint_px
            if live_px is None and ex_map:
                live_px = safe_pos_float(ex_map.get(lh_sym) or ex_map.get(sym_u), default=None)
            if live_px is None:
                live_px = safe_pos_float(lh_item.get("last_close"), default=None)
            if live_px is None:
                continue

            live_lo, live_hi = _live_extremes(pt_entry)
            rec = recalculate_long_horizon_with_live_price(lh_item, live_px, live_low=live_lo, live_high=live_hi)
            pos52_v = safe_float(rec.get("pos_52w_pct"), default=None)
            near_sw_px, near_sw_dist = _find_near_12m_swing_low(
                rec,
                live_px,
                max_above_pct=near_swing_low_pct,
            )

            flat_reasons: List[str] = []
            flat_kinds: List[str] = []
            if pos52_v is not None and pos52_v <= pos52w_threshold:
                flat_reasons.append(f"Pos52w={pos52_v:.1f}%")
                flat_kinds.append("cash_pos52w")
            if near_sw_px is not None:
                flat_reasons.append(f"near_12m_low={_fmt_range_px(near_sw_px)}")
                flat_kinds.append("cash_near_12m_low")
            if not flat_reasons:
                continue

            seen_syms.update((sym_u, sym_ck, lh_sym.upper()))
            candidates.append({
                "sort_key": (
                    1,
                    pos52_v if pos52_v is not None else 999.0,
                    near_sw_dist if near_sw_dist is not None else 999.0,
                    lh_sym,
                ),
                "lh_sym": lh_sym,
                "rec": rec,
                "live_px": live_px,
                "reason_s": "cash_buy, " + ", ".join(flat_reasons),
                "reason_kinds": tuple(flat_kinds),
            })

    if not candidates:
        return []
    candidates.sort(key=lambda item: item["sort_key"])
    return candidates[: max(1, safe_int(max_symbols, default=ANNUAL_CHART_MAX_SYMBOLS))]


def extract_conditional_12m_chart_fingerprint(
    snapshot: Any,
    *,
    portfolio_summary: Optional[Mapping[str, Any]] = None,
    prices_and_trends: Optional[Mapping[str, Any]] = None,
    extra_live_prices: Optional[Mapping[str, Any]] = None,
    asset_scope: str = "all",
    pos52w_threshold: float = ANNUAL_CHART_POS52W_THRESHOLD,
    min_position_usd: float = ANNUAL_CHART_MIN_POSITION_USD,
    near_invalidation_pct: float = ANNUAL_CHART_NEAR_INVALIDATION_PCT,
    near_swing_low_pct: float = ANNUAL_CHART_NEAR_SWING_LOW_PCT,
    max_symbols: int = ANNUAL_CHART_MAX_SYMBOLS,
) -> List[Tuple[str, Tuple[str, ...], Optional[int]]]:
    """Return a deterministic fingerprint for active conditional 12m support charts (2% log-price bucketed)."""
    cands = _collect_conditional_12m_chart_candidates(
        snapshot,
        portfolio_summary=portfolio_summary,
        prices_and_trends=prices_and_trends,
        extra_live_prices=extra_live_prices,
        asset_scope=asset_scope,
        pos52w_threshold=pos52w_threshold,
        min_position_usd=min_position_usd,
        near_invalidation_pct=near_invalidation_pct,
        near_swing_low_pct=near_swing_low_pct,
        max_symbols=max_symbols,
    )
    out: List[Tuple[str, Tuple[str, ...], Optional[int]]] = []
    for c in cands:
        px = safe_pos_float(c.get("live_px"), default=None)
        px_bucket = math.floor(math.log(px) / math.log(1.02)) if px is not None and px > 0.0 else None
        out.append((str(c["lh_sym"]), tuple(c["reason_kinds"]), px_bucket))
    return out


def format_conditional_12m_ascii_charts(
    snapshot: Any,
    *,
    portfolio_summary: Optional[Mapping[str, Any]] = None,
    prices_and_trends: Optional[Mapping[str, Any]] = None,
    extra_live_prices: Optional[Mapping[str, Any]] = None,
    asset_scope: str = "all",
    pos52w_threshold: float = ANNUAL_CHART_POS52W_THRESHOLD,
    min_position_usd: float = ANNUAL_CHART_MIN_POSITION_USD,
    near_invalidation_pct: float = ANNUAL_CHART_NEAR_INVALIDATION_PCT,
    near_swing_low_pct: float = ANNUAL_CHART_NEAR_SWING_LOW_PCT,
    max_symbols: int = ANNUAL_CHART_MAX_SYMBOLS,
    width: int = 48,
    height: int = 7,
    tag: str = "",
) -> List[str]:
    """Auto-attach compact 12-month ASCII charts for held risk positions and flat cash-buy support zones.

    Zero disk/network I/O: renders directly from in-memory ``weekly_bars`` (or ``recent_daily_bars``)
    in ``long_horizon`` for:
      1) Held tradable positions (``value_usd >= min_position_usd``) that are underwater
         (``pnl_vs_cost < 0%``), near the 52-week low (``Pos52w <= pos52w_threshold``), or within
         ``near_invalidation_pct`` of an active BUY plan's ``invalidation_px``; and
      2) Flat/cash tradable symbols (excluding SELL-only tokenized equities) near the 52-week low
         or within ``near_swing_low_pct`` above a prior confirmed 12m ZigZag swing low when
         deployable scope cash is ``>= min_position_usd``.
    """
    cands = _collect_conditional_12m_chart_candidates(
        snapshot,
        portfolio_summary=portfolio_summary,
        prices_and_trends=prices_and_trends,
        extra_live_prices=extra_live_prices,
        asset_scope=asset_scope,
        pos52w_threshold=pos52w_threshold,
        min_position_usd=min_position_usd,
        near_invalidation_pct=near_invalidation_pct,
        near_swing_low_pct=near_swing_low_pct,
        max_symbols=max_symbols,
    )
    rendered: List[Tuple[str, str, str]] = []
    for c in cands:
        chart_txt = render_ascii_chart_view(
            c["rec"],
            months=12,
            timeframe="1w",
            width=width,
            height=height,
            live_price=c["live_px"],
        )
        if not chart_txt or chart_txt.startswith("No "):
            continue
        rendered.append((str(c["lh_sym"]), str(c["reason_s"]), chart_txt))
    if not rendered:
        return []
    out: List[str] = [
        f"  * 12-Month Annual Support Charts{tag} (auto-attached for held risk positions and flat tradable symbols near Pos52w<={pos52w_threshold:g}% or prior 12m swing lows when cash is available -- inspect annual support before BUY or defensive SELL):"
    ]
    for sym_lbl, reason_s, chart_txt in rendered:
        out.append(f"    [{sym_lbl} | {reason_s}]")
        for cln in chart_txt.splitlines():
            if cln.strip():
                out.append(f"    {cln}")
    return out


class LongHorizonStructureEvaluator(PromptViewEvaluatorBase):
    """Concrete evaluator (Level 3) computing configurable multi-month/annual structure."""

    cls_name = "LongHorizonStructureEvaluator"

    def evaluate(
        self,
        symbol: str,
        daily_bars: Sequence[Sequence[Any]],
        *,
        months: Optional[int] = None,
        now_ts: Optional[float] = None,
        live_price: Optional[float] = None,
        source: str = "",
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        _ = kwargs
        return evaluate_symbol_long_horizon(
            symbol,
            daily_bars,
            months=months,
            now_ts=now_ts,
            live_price=live_price,
            source=source,
        )


TelemetryEvaluatorFactory.register("long_horizon_structure", LongHorizonStructureEvaluator)
