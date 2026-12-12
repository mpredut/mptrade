"""
Price-window primitives and trend analysis.

Extracted from ``tradeall`` for reuse without trading decisions.

Contains ``PriceTrendAnalyzer`` regression/EMA/gradient calculations, a lean sliding
``PriceWindow`` with volatility-informed noise epsilon, and composed trading metrics.

Short-trend SSOT (``growth_coefficient`` / ``final_trend``) is computed by the
Step-WOLS estimator directly on raw price increments (no median filter lag),
with per-instrument power ``trend.step_wols_power`` from ``instruments.conf``
(Cubic ``p=3.0`` for BTC, Quadratic ``p=2.0`` for altcoins/equities).
"""
import builtins
import hashlib
import math
import os
import threading
from collections import deque
from collections.abc import Iterable, Sized
from bisect import bisect_left

from typing import Optional, Sequence, Tuple
try:
    import numpy as np
except Exception:
    np = None  # type: ignore[assignment]

from botcore import (
    are_close,
    diff_percent,
    float_env,
    is_env_defined,
    lru_dict_put,
    normalize_epoch_sec,
    optional_env,
    pos_float_env,
    require_finite_float,
    require_nonneg_float,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
    safe_pos_int,
)
from cachepaths import canonical_base_asset, canonical_symbol_key
from instrument_registry import load_registry


_EVAL_TRACE_ENABLED = False


def set_eval_trace(enabled: bool) -> None:
    """Toggle per-tick evaluation trace prints (slope_full, price_diff/minmax).

    Off by default; the trading entry point enables it from TREND_EVAL_DEBUG.
    """
    global _EVAL_TRACE_ENABLED
    _EVAL_TRACE_ENABLED = bool(enabled)


def _filter_isolated_price_points_once(
    pts: list,
    *,
    neighbor_agree_ratio: float,
    spike_ratio: float,
    edge_ratio: float,
) -> list:
    n = len(pts)
    if n < 3:
        return pts
    kept: Optional[list] = None
    if n >= 256 and np is not None:
        try:
            px = np.fromiter((p[1] for p in pts), dtype=np.float64, count=n)
        except (TypeError, ValueError):
            px = None
        if px is not None:
            keep = np.ones(n, dtype=bool)
            p_prev = px[:-2]
            p_cur = px[1:-1]
            p_next = px[2:]
            lo_nb = np.minimum(p_prev, p_next)
            hi_nb = np.maximum(p_prev, p_next)
            safe_lo = np.where(lo_nb > 0.0, lo_nb, 1.0)
            agree = (lo_nb > 0.0) & ((hi_nb / safe_lo) <= neighbor_agree_ratio)
            bad_mid = agree & ((p_cur > hi_nb * spike_ratio) | (p_cur < lo_nb / spike_ratio))
            if np.any(bad_mid):
                keep[1:-1] &= ~bad_mid
            if n >= 4:
                p_l = px[:-3]
                p_r = px[3:]
                lo2 = np.minimum(p_l, p_r)
                hi2 = np.maximum(p_l, p_r)
                safe_lo2 = np.where(lo2 > 0.0, lo2, 1.0)
                agree2 = (lo2 > 0.0) & ((hi2 / safe_lo2) <= neighbor_agree_ratio)
                b1 = (px[1:-2] > hi2 * edge_ratio) | (px[1:-2] < lo2 / edge_ratio)
                b2 = (px[2:-1] > hi2 * edge_ratio) | (px[2:-1] < lo2 / edge_ratio)
                burst2 = agree2 & b1 & b2 & keep[1:-2] & keep[2:-1]
                if np.any(burst2):
                    for idx_b in np.flatnonzero(burst2).tolist():
                        i_b = idx_b + 1
                        if keep[i_b] and keep[i_b + 1]:
                            keep[i_b] = False
                            keep[i_b + 1] = False
            kept = list(pts) if np.all(keep) else [pt for pt, k in zip(pts, keep.tolist()) if k]
    if kept is None:
        drop: set[int] = set()
        for i in range(1, n - 1):
            p_prev = pts[i - 1][1]
            p_cur = pts[i][1]
            p_next = pts[i + 1][1]
            lo_nb = p_prev if p_prev <= p_next else p_next
            hi_nb = p_next if p_prev <= p_next else p_prev
            if lo_nb > 0.0 and (hi_nb / lo_nb) <= neighbor_agree_ratio:
                if p_cur > hi_nb * spike_ratio or p_cur < lo_nb / spike_ratio:
                    drop.add(i)
        # Also drop rare 2-tick consecutive extreme cross-symbol bursts (> edge_ratio) bracketed by agreeing neighbors.
        for i in range(1, n - 2):
            if i in drop or (i + 1) in drop:
                continue
            p_left = pts[i - 1][1]
            p_right = pts[i + 2][1]
            lo_nb = p_left if p_left <= p_right else p_right
            hi_nb = p_right if p_left <= p_right else p_left
            if lo_nb > 0.0 and (hi_nb / lo_nb) <= neighbor_agree_ratio:
                p1, p2 = pts[i][1], pts[i + 1][1]
                if (p1 > hi_nb * edge_ratio or p1 < lo_nb / edge_ratio) and (
                    p2 > hi_nb * edge_ratio or p2 < lo_nb / edge_ratio
                ):
                    drop.add(i)
                    drop.add(i + 1)
        kept = [pt for i, pt in enumerate(pts) if i not in drop] if drop else list(pts)
    if len(kept) >= 5:
        head_nbs = (kept[1][1], kept[2][1], kept[3][1])
        h_lo, h_hi = min(head_nbs), max(head_nbs)
        if h_lo > 0.0 and (h_hi / h_lo) <= neighbor_agree_ratio:
            p0 = kept[0][1]
            if p0 > h_hi * edge_ratio or p0 < h_lo / edge_ratio:
                kept = kept[1:]
    if len(kept) >= 5:
        tail_nbs = (kept[-4][1], kept[-3][1], kept[-2][1])
        t_lo, t_hi = min(tail_nbs), max(tail_nbs)
        if t_lo > 0.0 and (t_hi / t_lo) <= neighbor_agree_ratio:
            p_last = kept[-1][1]
            if p_last > t_hi * edge_ratio or p_last < t_lo / edge_ratio:
                kept = kept[:-1]
    return kept


def filter_isolated_price_points(
    pts: list,
    *,
    neighbor_agree_ratio: float = 1.20,
    spike_ratio: float = 1.5,
    edge_ratio: float = 2.5,
) -> list:
    """Idempotently drop isolated 1-tick spikes (and 2-tick extreme bursts) from ascending ``(ts, px)`` or ``[ts, px]`` sequences.

    Iterates to fixed point when outliers are removed (1 single pass on clean series) so repeated filtering
    never changes OHLC or range metrics.
    """
    if len(pts) < 3:
        return pts
    cur = pts
    while True:
        kept = _filter_isolated_price_points_once(
            cur,
            neighbor_agree_ratio=neighbor_agree_ratio,
            spike_ratio=spike_ratio,
            edge_ratio=edge_ratio,
        )
        if len(kept) == len(cur) or len(kept) < 3:
            return kept
        cur = kept


def filter_isolated_price_arrays(
    ts,
    px,
    *,
    neighbor_agree_ratio: float = 1.20,
    spike_ratio: float = 1.5,
    edge_ratio: float = 2.5,
):
    """Idempotent vectorized NumPy counterpart of ``filter_isolated_price_points`` for large dense 365d archives."""
    if len(px) < 3 or np is None:
        return ts, px
    while True:
        n = len(px)
        if n < 3:
            return ts, px
        keep = np.ones(n, dtype=bool)
        p_prev = px[:-2]
        p_cur = px[1:-1]
        p_next = px[2:]
        lo_nb = np.minimum(p_prev, p_next)
        hi_nb = np.maximum(p_prev, p_next)
        agree = (lo_nb > 0.0) & ((hi_nb / np.where(lo_nb > 0.0, lo_nb, 1.0)) <= neighbor_agree_ratio)
        bad_mid = agree & ((p_cur > hi_nb * spike_ratio) | (p_cur < lo_nb / spike_ratio))
        keep[1:-1] &= ~bad_mid
        if n >= 4:
            p_l = px[:-3]
            p_r = px[3:]
            lo2 = np.minimum(p_l, p_r)
            hi2 = np.maximum(p_l, p_r)
            agree2 = (lo2 > 0.0) & ((hi2 / np.where(lo2 > 0.0, lo2, 1.0)) <= neighbor_agree_ratio)
            b1 = (px[1:-2] > hi2 * edge_ratio) | (px[1:-2] < lo2 / edge_ratio)
            b2 = (px[2:-1] > hi2 * edge_ratio) | (px[2:-1] < lo2 / edge_ratio)
            burst2 = agree2 & b1 & b2 & keep[1:-2] & keep[2:-1]
            if np.any(burst2):
                for idx_b in np.flatnonzero(burst2).tolist():
                    i_b = idx_b + 1
                    if keep[i_b] and keep[i_b + 1]:
                        keep[i_b] = False
                        keep[i_b + 1] = False
        if not np.all(keep):
            ts = ts[keep]
            px = px[keep]
        if len(px) >= 5:
            h_lo, h_hi = np.min(px[1:4]).item(), np.max(px[1:4]).item()
            if h_lo > 0.0 and (h_hi / h_lo) <= neighbor_agree_ratio:
                if px[0] > h_hi * edge_ratio or px[0] < h_lo / edge_ratio:
                    ts, px = ts[1:], px[1:]
        if len(px) >= 5:
            t_lo, t_hi = np.min(px[-4:-1]).item(), np.max(px[-4:-1]).item()
            if t_lo > 0.0 and (t_hi / t_lo) <= neighbor_agree_ratio:
                if px[-1] > t_hi * edge_ratio or px[-1] < t_lo / edge_ratio:
                    ts, px = ts[:-1], px[:-1]
        if len(px) == n:
            return ts, px

# -- Window constants ----------------------------------------------------------
DEFAULT_SAMPLE_RATE_SEC = 0.8     # Nominal fallback sampling rate.
RECENT_GRADIENT_SECONDS = 60.0    # Recent-momentum window in seconds (for primary 222s window).
WINDOW_SECONDS_SMALL = round(3.7 * 60, 6)          # 3.7 minutes (222.0s)
WINDOW_SECONDS_BIG   = round(2.5 * 60 * 60, 6)     # 2.5 hours (9000.0s)
DEFAULT_TREND_WINDOW_SECONDS = (WINDOW_SECONDS_SMALL, WINDOW_SECONDS_BIG)
UPWARD_EPSILON_K = 0.25           # Minimum growth_coefficient / epsilon ratio to confirm upward trend above noise.


def short_trend_noise_floor(
    data: object, *, epsilon_k: float = UPWARD_EPSILON_K
) -> float:
    """Return the sample-size-scaled short-trend noise floor ``epsilon * epsilon_k * sqrt(10 / (n - 1))``."""
    if not isinstance(data, dict):
        return 0.0
    eps = safe_pos_float(data.get("epsilon"), default=0.0)
    if eps <= 0.0:
        return 0.0
    scale = 1.0
    n_f = safe_float(data.get("n_samples"), default=None)
    if n_f is not None and (n_f - 1.0) > 10.0:
        scale = math.sqrt(10.0 / (n_f - 1.0))
    eps_k = safe_nonneg_float(epsilon_k, default=UPWARD_EPSILON_K)
    return eps * (eps_k if eps_k is not None else UPWARD_EPSILON_K) * scale


def eval_short_trend_upward(
    data: object, *, upward_epsilon_k: float = UPWARD_EPSILON_K
) -> bool:
    """Single canonical upward-trend formula (SSOT) aligned with should_wait (GT_S):
    growth_coefficient > upward_epsilon_k * epsilon (when epsilon > 0).
    """
    if not isinstance(data, dict):
        return False
    for key in (
        "growth_coefficient",
        "gradient_recent",
        "slope_small",
        "final_trend",
        "epsilon",
    ):
        val = data.get(key)
        if val is not None and safe_float(val, default=None) is None:
            return False

    eps = safe_pos_float(data.get("epsilon"), default=0.0)
    noise_floor = short_trend_noise_floor(data, epsilon_k=upward_epsilon_k)

    raw_gc = data.get("growth_coefficient")
    if raw_gc is not None:
        gc = safe_float(raw_gc, default=0.0) or 0.0
        if gc != 0.0:
            return gc > noise_floor
        ft = safe_float(data.get("final_trend"), default=0.0) or 0.0
        return eps == 0.0 and ft > 0

    raw_slope = data.get("gradient_recent")
    if raw_slope is None:
        raw_slope = data.get("slope_small", 0.0)
    slope = safe_float(raw_slope, default=0.0) or 0.0
    gradient = safe_float(data.get("final_trend"), default=0.0) or 0.0
    if slope != 0.0:
        return slope > noise_floor
    return eps == 0.0 and gradient > 0


# -- Short-trend Estimator Registry (SSOT for growth_coefficient / final_trend) --
# Direct Step-WOLS estimator on raw price increments:
#   growth_coefficient = sum(k^p * dy_k) / sum(k^p)
# Differentiated per instrument via trend.step_wols_power in instruments.conf:
#   - BTC (BTCUSDC): Cubic Step-WOLS (p=3.0)
#   - Altcoins / Equities (TAO, HYPE, ARB, ...): Quadratic Step-WOLS (p=2.0)
# Configurable globally via MPTRADE_STEP_WOLS_POWER (default 2.0; accepts any p >= 0).
# Causal median pre-filtering (med3/med5) was permanently removed after 11.58M-tick
# 1s OOS and 329-day portfolio backtests proved it destroys directional edge across all coins.
SHORT_TREND_ESTIMATOR_STEP_WOLS = "step_wols"
SHORT_TREND_ESTIMATOR_STEP_WOLS_QUADRATIC = "step_wols_quadratic"
SHORT_TREND_ESTIMATOR_STEP_WOLS_CUBIC = "step_wols_cubic"
SHORT_TREND_ESTIMATOR_STEP_WOLS_LINEAR = "step_wols_linear"
_SHORT_TREND_ESTIMATORS = (
    SHORT_TREND_ESTIMATOR_STEP_WOLS,
    SHORT_TREND_ESTIMATOR_STEP_WOLS_QUADRATIC,
    SHORT_TREND_ESTIMATOR_STEP_WOLS_CUBIC,
    SHORT_TREND_ESTIMATOR_STEP_WOLS_LINEAR,
)

DEFAULT_STEP_WOLS_POWER = 2.0         # Default exponent p when symbol is not in instruments.conf


def _normalize_short_trend_estimator(raw: object) -> str | None:
    est = str(raw or "").strip().lower()
    if not est:
        return None
    if est not in _SHORT_TREND_ESTIMATORS:
        raise ValueError(
            f"Unsupported short trend estimator {est!r}; expected one of {_SHORT_TREND_ESTIMATORS}"
        )
    return est


def _resolve_short_trend_estimator() -> str:
    return (
        _normalize_short_trend_estimator(optional_env("MPTRADE_SHORT_TREND_ESTIMATOR", ""))
        or SHORT_TREND_ESTIMATOR_STEP_WOLS
    )


SHORT_TREND_ESTIMATOR = _resolve_short_trend_estimator()


def dynamic_window_key(window_seconds: float) -> str:
    """Format a positive dynamic trend window duration (in seconds) into its canonical cache key."""
    w = safe_pos_float(window_seconds, default=None)
    if w is None:
        raise ValueError(f"window_seconds must be a positive finite number, got {window_seconds!r}")
    return f"{w:g}"


def _env_or_estimator_power(estimator_name: str | None = None) -> float | None:
    if is_env_defined("MPTRADE_STEP_WOLS_POWER"):
        return max(0.0, float_env("MPTRADE_STEP_WOLS_POWER", default=DEFAULT_STEP_WOLS_POWER))
    est = _normalize_short_trend_estimator(
        estimator_name if estimator_name is not None else optional_env("MPTRADE_SHORT_TREND_ESTIMATOR", "")
    )
    if est is None:
        return None
    if est == SHORT_TREND_ESTIMATOR_STEP_WOLS_CUBIC:
        return 3.0
    if est == SHORT_TREND_ESTIMATOR_STEP_WOLS_LINEAR:
        return 1.0
    return None


def _resolve_step_wols_power(estimator_name: str = None) -> float:
    override = _env_or_estimator_power(estimator_name or SHORT_TREND_ESTIMATOR)
    return override if override is not None else DEFAULT_STEP_WOLS_POWER


STEP_WOLS_POWER = _resolve_step_wols_power(SHORT_TREND_ESTIMATOR)
DEFAULT_TREND_NOISE_GATE_K = 0.0      # Multiplier k for adaptive noise gate (0.0 = bypassed, e.g. 0.05-0.10)
TREND_NOISE_GATE_K = max(0.0, float_env("MPTRADE_TREND_NOISE_GATE_K", default=DEFAULT_TREND_NOISE_GATE_K))
_STEP_WOLS_DIRECT_MAX_STEPS = 1024          # Exact direct dot product up to this many steps.
_SYMBOL_POWER_CACHE = {"mtime_ns": None, "map": {}}
_SYMBOL_FAST_WINDOW_CACHE = {"mtime_ns": None, "map": {}}


def _register_symbol_param(target_map: dict[str, float], sym: str, base: str, c_base: str, val: float) -> None:
    if sym:
        target_map[sym] = val
    for b in (base, c_base):
        if b:
            target_map.setdefault(b, val)
            for q in ("USDC", "USDT", "USD", "EUR"):
                target_map.setdefault(f"{b}{q}", val)


def _ensure_symbol_trend_caches() -> tuple[dict[str, float], dict[str, float]]:
    conf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "instruments.conf")
    try:
        mtime_ns = os.stat(conf_path).st_mtime_ns
    except OSError:
        return {}, {}
    if _SYMBOL_POWER_CACHE["mtime_ns"] == mtime_ns and _SYMBOL_POWER_CACHE["map"]:
        return _SYMBOL_POWER_CACHE["map"], _SYMBOL_FAST_WINDOW_CACHE["map"]
    try:
        registry = load_registry(conf_path)
    except Exception:
        return {}, {}
    mapping: dict[str, float] = {}
    fast_win_map: dict[str, float] = {}
    for spec in registry.values():
        sym = str(spec.symbol or "").strip().upper()
        base = str(spec.base or "").strip().upper()
        c_base = canonical_base_asset(base or sym)
        pval = safe_nonneg_float(spec.params.get("trend.step_wols_power"), default=None)
        if pval is not None:
            _register_symbol_param(mapping, sym, base, c_base, pval)
        fw_val = safe_pos_float(spec.params.get("trend.fast_window_sec"), default=None)
        if fw_val is not None and abs(fw_val - WINDOW_SECONDS_SMALL) > 1e-6:
            _register_symbol_param(fast_win_map, sym, base, c_base, fw_val)
    _SYMBOL_POWER_CACHE["mtime_ns"] = mtime_ns
    _SYMBOL_POWER_CACHE["map"] = mapping
    _SYMBOL_FAST_WINDOW_CACHE["mtime_ns"] = mtime_ns
    _SYMBOL_FAST_WINDOW_CACHE["map"] = fast_win_map
    return mapping, fast_win_map


def _lookup_symbol_param(symbol: str | None, param_map: dict[str, float]) -> float | None:
    if not (isinstance(symbol, str) and symbol.strip() and param_map):
        return None
    s_up = symbol.strip().upper().replace("/", "").replace("-", "")
    if s_up in param_map:
        return param_map[s_up]
    s_clean = s_up.replace("_", "")
    if s_clean in param_map:
        return param_map[s_clean]
    try:
        ck = canonical_symbol_key(symbol)
        if ck and ck in param_map:
            return param_map[ck]
        c_base = canonical_base_asset(symbol)
        if c_base and c_base in param_map:
            return param_map[c_base]
    except Exception:
        pass
    return None


def fast_trend_window_for_symbol(symbol: str | None = None) -> float | None:
    """Resolve per-symbol non-primary fast short-trend window (in seconds) from ``instruments.conf``.

    Returns ``None`` when the symbol uses the primary 222s window (explicitly ``222.0`` in
    ``instruments.conf``), or a positive float (e.g. ``90.0`` for ``TAOUSDC``) when a custom
    ``trend.fast_window_sec`` override is configured.
    """
    if is_env_defined("MPTRADE_FAST_TREND_WINDOW_SEC"):
        return safe_pos_float(float_env("MPTRADE_FAST_TREND_WINDOW_SEC"), default=None)
    return _lookup_symbol_param(symbol, _ensure_symbol_trend_caches()[1])


def resolve_dynamic_trend_snapshot(snap, symbol: str | None = None):
    """Return the symbol's dynamic-window sub-snapshot from ``snap`` when configured."""
    if not isinstance(snap, dict):
        return snap
    fw = safe_pos_float(fast_trend_window_for_symbol(symbol), default=None)
    dyn = snap.get("dynamic")
    if fw is not None and isinstance(dyn, dict):
        w_snap = dyn.get(dynamic_window_key(fw))
        if isinstance(w_snap, dict):
            return w_snap
    return snap


def extract_short_trend_slope(snap: dict, symbol: str | None = None) -> float:
    """Extract the short-trend slope from a trend snapshot, preferring the symbol's dynamic window."""
    if not isinstance(snap, dict):
        return 0.0
    target = resolve_dynamic_trend_snapshot(snap, symbol)
    raw_val = target.get("growth_coefficient")
    if raw_val is None or isinstance(raw_val, bool):
        raw_val = target.get("gradient_recent", target.get("slope_small", 0.0))
    return safe_float(raw_val, default=0.0)


def should_wait_short_trend(short_tm, side: str, symbol: str, *, short_trend_cls=None) -> bool:
    """Evaluate short-trend (GT_S) deferral using the per-symbol fast window and noise deadband."""
    is_real_tm = short_trend_cls is not None and isinstance(short_tm, short_trend_cls)
    deadband_kw = {"min_sigma_k": UPWARD_EPSILON_K} if is_real_tm else {}
    fast_w = fast_trend_window_for_symbol(symbol)
    if (
        fast_w is not None
        and (short_trend_cls is None or isinstance(short_tm, short_trend_cls))
        and callable(getattr(short_tm, "get_short_trend_for_window", None))
        and isinstance(fast_snap := short_tm.get_short_trend_for_window(symbol, fast_w), dict)
    ):
        return bool(
            short_tm.should_wait(
                side,
                symbol,
                window_seconds=fast_w,
                use_noise_gate=False,
                preloaded_snap=fast_snap,
                **deadband_kw,
            )
        )
    return bool(short_tm.should_wait(side, symbol, use_noise_gate=False, **deadband_kw))


def step_wols_power_for_symbol(symbol: str | None = None) -> float:
    """Resolve Step-WOLS exponent p for ``symbol``.

    Explicit env/module overrides (``MPTRADE_STEP_WOLS_POWER``,
    ``MPTRADE_SHORT_TREND_ESTIMATOR=step_wols_cubic|step_wols_linear``, or
    patched ``STEP_WOLS_POWER``) take precedence; otherwise looks up
    ``trend.step_wols_power`` in ``instruments.conf`` (BTC -> 3.0, altcoins -> 2.0),
    falling back to ``DEFAULT_STEP_WOLS_POWER`` (2.0).
    """
    override = _env_or_estimator_power()
    if override is not None:
        return override
    default_pwr = safe_nonneg_float(STEP_WOLS_POWER, default=DEFAULT_STEP_WOLS_POWER)
    eff_default = default_pwr if default_pwr is not None else DEFAULT_STEP_WOLS_POWER
    if STEP_WOLS_POWER != DEFAULT_STEP_WOLS_POWER:
        return eff_default
    found = _lookup_symbol_param(symbol, _ensure_symbol_trend_caches()[0])
    return found if found is not None else eff_default


def step_wols_slope(prices, sample_rate_sec=None, power=None, symbol: str | None = None) -> float:
    """Generalized Step-WOLS slope: sum(k^p * dy_k) / sum(k^p) directly on raw prices.

    Args:
        prices: Iterable of float prices.
        sample_rate_sec: Effective sampling interval in seconds (retained for signature compatibility).
        power: Exponent p (w_k = k^p). Defaults to step_wols_power_for_symbol(symbol).
        symbol: Optional symbol name for per-coin power lookup from instruments.conf.
    """
    if prices is None or isinstance(prices, (bool, str, bytes)):
        return 0.0
    if (pwr := safe_nonneg_float(power, default=None)) is None:
        pwr = safe_nonneg_float(step_wols_power_for_symbol(symbol), default=DEFAULT_STEP_WOLS_POWER) or 0.0
    try:
        arr = np.asarray(prices, dtype=np.float64)
    except (TypeError, ValueError):
        return 0.0
    if arr.ndim != 1 or len(arr) < 2 or not np.all(np.isfinite(arr)):
        return 0.0
    m = len(arr) - 1
    k = np.arange(1, m + 1, dtype=np.float64)
    w = k ** pwr if pwr != 1.0 else k
    val = safe_float(np.dot(w, np.diff(arr)) / np.sum(w), default=None)
    last_f = safe_float(arr[-1], default=0.0) or 0.0
    tol = 1e-10 * max(1.0, abs(last_f))
    return 0.0 if (val is None or abs(val) <= tol) else val


def effective_recent_gradient_seconds(window_seconds=None) -> float:
    """Return the recent-gradient sub-window duration in seconds.

    For the primary window (<= 222s) or unspecified windows, returns
    ``RECENT_GRADIENT_SECONDS`` (60s). For larger windows (e.g. 900s, 9000s),
    scales proportionally by ``RECENT_GRADIENT_SECONDS / WINDOW_SECONDS_SMALL``
    (60 / 222 ~= 27.03% of the window) so multi-minute/hour windows do not
    collapse to a 60-second tail.
    """
    win_f = safe_float(window_seconds, default=None)
    if win_f is not None and win_f > WINDOW_SECONDS_SMALL:
        return win_f * (RECENT_GRADIENT_SECONDS / WINDOW_SECONDS_SMALL)
    return RECENT_GRADIENT_SECONDS


def _telescoped_mean_gradient(p, a: int, b: int, r: int) -> tuple[float, float]:
    """Return ``(sum_g_all, grad_recent)`` over ``p[a..b]`` with recent tail ``r``."""
    n = b - a + 1
    sum_g_all = (p[b] - p[a]) + 0.5 * ((p[b] - p[b - 1]) + (p[a + 1] - p[a]))
    if n > r:
        raw_recent = ((p[b] - p[b - 1]) + (p[b] - p[b - r + 1]) + (p[b] - p[b - r])) / (2.0 * r)
        grad_recent = safe_float(raw_recent, default=0.0) or 0.0
    else:
        grad_recent = safe_float(sum_g_all / (n * 1.0), default=0.0) or 0.0
    return sum_g_all, grad_recent


def std_of_gradient(prices) -> float:
    """Return std(np.gradient(prices)) in a single centered pass using the exact telescoping mean."""
    n = len(prices)
    if n < 3:
        return 0.0
    mean_g = (1.5 * (prices[n - 1] - prices[0]) - 0.5 * (prices[n - 2] - prices[1])) / n
    d0 = (prices[1] - prices[0]) - mean_g
    dn = (prices[n - 1] - prices[n - 2]) - mean_g
    ssq = d0 * d0 + dn * dn
    for i in range(1, n - 1):
        di = 0.5 * (prices[i + 1] - prices[i - 1]) - mean_g
        ssq += di * di
    return math.sqrt(ssq / n)


class PriceTrendAnalyzer:
    def __init__(self, prices):
        clean = []
        if prices is not None and not isinstance(prices, (bool, str, bytes)) and isinstance(prices, Iterable):
            for p in prices:
                pf = safe_float(p, default=None)
                if pf is not None:
                    clean.append(pf)
        self.prices = clean

    def linear_regression_trend(self):
        n = len(self.prices)
        if n < 2:
            print("Linear regression: not enough data to compute the trend.")
            return None, None, None

        x = np.arange(n)
        y = np.asarray(self.prices, dtype=float)

        mean_y = safe_float(np.mean(y), default=0.0) or 0.0
        dev_y = y - mean_y
        ss_y = safe_float(np.dot(dev_y, dev_y), default=0.0) or 0.0
        if ss_y == 0.0:
            print("Linear regression:", "prices are constant, the trend cannot be determined.")
            return None, None, None

        mean_x = (n - 1) / 2.0
        var_x = n * (n * n - 1) / 12.0
        dev_x = x - mean_x
        cov_xy = safe_float(np.dot(dev_x, y), default=0.0) or 0.0
        slope = cov_xy / var_x
        intercept = mean_y - slope * mean_x
        r_value = cov_xy / np.sqrt(var_x * ss_y) if (var_x * ss_y) > 0 else 0.0
        trend_line = slope * x + intercept
        return trend_line, slope, r_value

    def calculate_gradient(self):
        if len(self.prices) < 2:
            print("Gradient: not enough data to compute the gradient.")
            return [], 0
        y = np.array(self.prices)
        gradient = np.gradient(y)
        avg_gradient = np.mean(gradient)
        return gradient, avg_gradient


def _effective_recent_n(window_seconds, sample_rate_sec) -> int:
    sr = safe_pos_float(sample_rate_sec, default=None)
    rs = safe_float(effective_recent_gradient_seconds(window_seconds), default=None)
    if sr is None or rs is None:
        return 2
    return max(2, safe_int(rs / sr, default=2))


def instant_trend_from_prices(
    prices,
    sample_rate_sec,
    window_seconds=None,
    symbol: str | None = None,
    power: float | None = None,
):
    """Apply the exact ``PriceWindow.get_short_trend`` formula directly to a
    price list and sampling rate without constructing a complete window. This avoids
    incremental deque bookkeeping for a one-shot raw slice and is the single source of
    the formula extracted from ``PriceWindow.get_short_trend``.
    All ad-hoc dynamic-cache and replay windows delegate here.

    Return ``(final_trend, growth_coefficient, slope_full, gradient_recent)``."""
    analyzer = PriceTrendAnalyzer(prices)
    if len(analyzer.prices) < 2:
        return 0, 0.0, 0.0, 0.0
    _, slope_full, _ = analyzer.linear_regression_trend()
    if slope_full is None:
        slope_full = 0.0
    gradient_lst, _ = analyzer.calculate_gradient()
    recent_n = _effective_recent_n(window_seconds, sample_rate_sec)
    if len(gradient_lst) >= recent_n:
        gradient_recent = safe_float(np.mean(gradient_lst[-recent_n:]), default=0.0) or 0.0
    else:
        gradient_recent = (safe_float(np.mean(gradient_lst), default=0.0) or 0.0) if len(gradient_lst) else 0.0
    if abs(gradient_recent) <= 1e-12:
        gradient_recent = 0.0
    growth_coefficient = step_wols_slope(
        analyzer.prices, sample_rate_sec, power=power, symbol=symbol
    )
    noise_gate_k = max(0.0, float_env("MPTRADE_TREND_NOISE_GATE_K", TREND_NOISE_GATE_K))
    noise_thr = 0.0
    if noise_gate_k > 0.0 and len(analyzer.prices) >= 3:
        grad_arr = np.array(gradient_lst) if len(gradient_lst) else np.gradient(np.array(analyzer.prices))
        noise_thr = noise_gate_k * (safe_nonneg_float(np.std(grad_arr), default=0.0) or 0.0)
    final_trend = 1 if growth_coefficient > noise_thr else (-1 if growth_coefficient < -noise_thr else 0)
    return final_trend, growth_coefficient, slope_full, gradient_recent


class IncrementalTrendBuffer:
    """Maintain O(1) cumulative prefix statistics over [ts_ms, price] series.

    Supports O(1) per-tick append, O(1) amortized front-trimming, and O(1) exact
    evaluation of linear regression slope, recent telescoped gradient, growth
    coefficient, and gradient noise epsilon on any sub-slice [a, b].
    """

    def __init__(self):
        self.timestamps = []
        self.prices = []
        self.p0 = []
        self.p1 = []
        self.p2 = []
        self.pk2 = []
        self.pg2 = []
        self.plr2 = []
        self.nonpos = []
        self.offset = 0
        self.base_p0 = 0.0
        self.base_p1 = 0.0
        self.base_p2 = 0.0
        self.base_pk2 = 0.0
        self.y_ref = None

    def clear(self):
        for seq in (
            self.timestamps, self.prices, self.p0, self.p1, self.p2,
            self.pk2, self.pg2, self.plr2, self.nonpos,
        ):
            seq.clear()
        self.offset = 0
        self.base_p0 = self.base_p1 = self.base_p2 = self.base_pk2 = 0.0
        self.y_ref = None

    def append(self, price: float, ts_ms: int = 0) -> None:
        y = safe_float(price, default=None)
        ts_int = safe_int(ts_ms, default=None)
        if y is None or ts_int is None:
            return
        if self.y_ref is None:
            self.y_ref = y
        i = len(self.prices)
        k = self.offset + i
        kf = k * 1.0
        dy = y - self.y_ref
        self.timestamps.append(ts_int)
        self.prices.append(y)
        prev0 = self.p0[-1] if i > 0 else self.base_p0
        prev1 = self.p1[-1] if i > 0 else self.base_p1
        prev2 = self.p2[-1] if i > 0 else self.base_p2
        prevk2 = self.pk2[-1] if i > 0 else self.base_pk2
        self.p0.append(prev0 + dy)
        self.p1.append(prev1 + kf * dy)
        self.p2.append(prev2 + dy * dy)
        self.pk2.append(prevk2 + kf * kf * dy)
        if i >= 2:
            g_prev = 0.5 * (self.prices[i] - self.prices[i - 2])
            prev_pg2 = self.pg2[i - 2] + g_prev * g_prev
            self.pg2[i - 1] = prev_pg2
            self.pg2.append(prev_pg2)
        else:
            self.pg2.append(self.pg2[-1] if i > 0 else 0.0)
        if i >= 1 and self.prices[i - 1] > 0.0 and y > 0.0:
            lr = math.log(y / self.prices[i - 1])
            self.plr2.append(self.plr2[-1] + lr * lr)
        else:
            self.plr2.append(self.plr2[-1] if i > 0 else 0.0)
        prev_np = self.nonpos[-1] if i > 0 else 0
        self.nonpos.append(prev_np + (1 if y <= 0.0 else 0))

    def step_wols_slope(
        self, a: int, b: int, sample_rate_sec=None, power=None, symbol: str | None = None
    ) -> float:
        """Step-WOLS slope on [a, b] directly over raw prices with configurable power.

        Equals ``step_wols_slope(prices[a:b+1], sample_rate_sec, power, symbol)``.
        Slices up to ``_STEP_WOLS_DIRECT_MAX_STEPS`` steps (1024) use exact direct
        vectorized dot product; longer slices use O(1) Abel summation on prefix sums
        for p=1 (Linear), p=2 (Quadratic), or p=3 (Cubic).
        """
        m = b - a
        if m < 1:
            return 0.0
        p = self.prices
        if (pwr := safe_nonneg_float(power, default=None)) is None:
            pwr = safe_nonneg_float(step_wols_power_for_symbol(symbol), default=DEFAULT_STEP_WOLS_POWER) or 0.0
        ref_last = p[b] * 1.0
        m_f = m * 1.0

        if m <= _STEP_WOLS_DIRECT_MAX_STEPS or pwr not in (1.0, 2.0, 3.0):
            f = np.asarray(p[a: b + 1], dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                w = np.arange(1, m + 1, dtype=np.float64) ** pwr if pwr != 1.0 else np.arange(1, m + 1, dtype=np.float64)
                val = safe_float(np.dot(w, np.diff(f)) / np.sum(w), default=None)
        else:
            y_ref = self.y_ref if self.y_ref is not None else 0.0
            dy_last = ref_last - y_ref
            b0, b1, bk2 = (self.p0[a - 1], self.p1[a - 1], self.pk2[a - 1]) if a > 0 else (self.base_p0, self.base_p1, self.base_pk2)
            a0, a1, a2 = self.p0[b - 1] - b0, self.p1[b - 1] - b1, self.pk2[b - 1] - bk2
            if pwr == 1.0:
                # O(1) Linear Abel summation:
                # sum_{k=1..m} k (y_{a+k} - y_{a+k-1}) = m * dy_b - sum_{r=0..m-1} dy_{a+r}
                total = m_f * dy_last - a0
                denom = 0.5 * m_f * (m_f + 1.0)
            elif pwr == 2.0:
                # O(1) Quadratic Abel summation:
                # sum_{k=1..m} k^2 (y_{a+k} - y_{a+k-1}) = m^2 dy_b - sum_{r=0..m-1} (2r + 1) dy_{a+r}
                c = (self.offset + a) * 1.0
                total = (m_f ** 2) * dy_last - (2.0 * a1 - (2.0 * c - 1.0) * a0)
                denom = (m_f * (m_f + 1.0) * (2.0 * m_f + 1.0)) / 6.0
            else:
                # O(1) Cubic Abel summation (p=3):
                c = (self.offset + a) * 1.0
                sum_r2 = a2 - 2.0 * c * a1 + c * c * a0
                sum_r1 = a1 - c * a0
                total = (m_f ** 3) * dy_last - (3.0 * sum_r2 + 3.0 * sum_r1 + a0)
                denom = (0.5 * m_f * (m_f + 1.0)) ** 2
            val = safe_float(total / denom, default=None)

        tol = 1e-10 * max(1.0, abs(ref_last))
        return 0.0 if (val is None or abs(val) <= tol) else val

    def trim_front(self, count: int) -> None:
        count_int = safe_pos_int(count, default=None)
        if count_int is None:
            return
        idx = min(count_int, len(self.prices))
        if idx <= 0:
            return
        self.base_p0 = self.p0[idx - 1]
        self.base_p1 = self.p1[idx - 1]
        self.base_p2 = self.p2[idx - 1]
        self.base_pk2 = self.pk2[idx - 1]
        for seq in (
            self.timestamps, self.prices, self.p0, self.p1, self.p2,
            self.pk2, self.pg2, self.plr2, self.nonpos,
        ):
            del seq[:idx]
        self.offset += idx
        if not self.prices:
            self.clear()
        elif self.offset >= max(65536, 16 * len(self.prices)):
            saved_px = list(self.prices)
            saved_ts = list(self.timestamps)
            self.clear()
            for px, ts in zip(saved_px, saved_ts):
                self.append(px, ts)

    def sync_entries(self, entries) -> None:
        """Synchronize incrementally with an ordered list of [ts_ms, price] entries."""
        if not entries:
            self.clear()
            return

        def _rebuild() -> None:
            self.clear()
            for e in entries:
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    self.append(e[1], e[0])

        if not self.timestamps or not (
            isinstance(entries, (list, tuple, deque))
            or hasattr(entries, "bisect_left_ts")
        ):
            _rebuild()
            return
        e0 = entries[0]
        if not isinstance(e0, (list, tuple)) or len(e0) < 2:
            _rebuild()
            return
        first_ts = safe_int(e0[0], default=None)
        first_p = safe_float(e0[1], default=None)
        if first_ts is None or first_p is None:
            _rebuild()
            return
        if self.timestamps[0] < first_ts:
            trim_idx = bisect_left(self.timestamps, first_ts)
            if trim_idx > 0:
                self.trim_front(trim_idx)
        if (
            not self.timestamps
            or self.timestamps[0] != first_ts
            or self.prices[0] != first_p
            or len(entries) < len(self.timestamps)
        ):
            _rebuild()
            return
        cur_len = len(self.timestamps)
        ec = entries[cur_len - 1]
        if not isinstance(ec, (list, tuple)) or len(ec) < 2:
            _rebuild()
            return
        last_ts = safe_int(ec[0], default=None)
        last_p = safe_float(ec[1], default=None)
        if last_ts is None or last_p is None:
            _rebuild()
            return
        if self.timestamps[-1] != last_ts or self.prices[-1] != last_p:
            _rebuild()
            return
        for idx in range(cur_len, len(entries)):
            e = entries[idx]
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                self.append(e[1], e[0])

    def eval_slice(
        self,
        a: int,
        b: int,
        sample_rate_sec: float = DEFAULT_SAMPLE_RATE_SEC,
        eps_k: float = 1.0,
        window_seconds: float | None = None,
        power: float | None = None,
        symbol: str | None = None,
    ):
        """Evaluate (final_trend, growth_coefficient, slope_full, gradient_recent, epsilon)
        on inclusive index range [a, b] in O(1) using cumulative prefix sums."""
        a_i = safe_nonneg_int(a, default=None)
        b_i = safe_nonneg_int(b, default=None)
        if a_i is None or b_i is None:
            return 0, 0.0, 0.0, 0.0, 0.0
        a, b = a_i, b_i
        n = b - a + 1
        if a < 0 or b >= len(self.prices) or n < 2:
            return 0, 0.0, 0.0, 0.0, 0.0
        k_val = safe_pos_float(eps_k, default=1.0) or 1.0
        p = self.prices
        s0 = self.p0[b] - (self.p0[a - 1] if a > 0 else self.base_p0)
        s1_raw = self.p1[b] - (self.p1[a - 1] if a > 0 else self.base_p1)
        s2 = self.p2[b] - (self.p2[a - 1] if a > 0 else self.base_p2)
        ss_y = s2 - (s0 * s0) / n
        if ss_y <= 1e-18 or (ss_y <= 1e-12 and p[a] == p[b] and p[(a + b) // 2] == p[a]):
            slope_full = 0.0
        else:
            cov_xy = s1_raw - (self.offset + a + 0.5 * (n - 1)) * s0
            slope_full = safe_float((12.0 * cov_xy) / (n * (n * n - 1)), default=0.0) or 0.0

        recent_n = _effective_recent_n(window_seconds, sample_rate_sec)
        sum_g_all, gradient_recent = _telescoped_mean_gradient(p, a, b, recent_n)
        if abs(gradient_recent) <= 1e-12:
            gradient_recent = 0.0

        growth_coefficient = self.step_wols_slope(
            a, b, sample_rate_sec, power=power, symbol=symbol
        )

        if n < 3:
            epsilon = 0.0
        else:
            g0 = p[a + 1] - p[a]
            gn = p[b] - p[b - 1]
            sum_g2 = g0 * g0 + (self.pg2[b - 1] - self.pg2[a]) + gn * gn
            mean_g = sum_g_all / n
            var_g = max(0.0, sum_g2 / n - mean_g * mean_g)
            epsilon = (k_val * math.sqrt(var_g)) * 1.0

        noise_gate_k = max(0.0, float_env("MPTRADE_TREND_NOISE_GATE_K", TREND_NOISE_GATE_K))
        noise_thr = noise_gate_k * epsilon if noise_gate_k > 0.0 else 0.0
        final_trend = 1 if growth_coefficient > noise_thr else (-1 if growth_coefficient < -noise_thr else 0)

        return final_trend, growth_coefficient, slope_full, gradient_recent, epsilon

    def log_return_std(self, a: int, b: int) -> float | None:
        """Return O(1) population std of log returns on slice [a, b] if all prices > 0."""
        a = safe_nonneg_int(a, default=None)
        b = safe_nonneg_int(b, default=None)
        if a is None or b is None:
            return None
        n = b - a + 1
        if b >= len(self.prices) or n < 20:
            return None
        np_before = self.nonpos[a - 1] if a > 0 else (self.nonpos[0] - (1 if self.prices[0] <= 0.0 else 0))
        if (self.nonpos[b] - np_before) > 0:
            return None
        m = n - 1
        mean_lr = math.log(self.prices[b] / self.prices[a]) / m
        sum_lr2 = self.plr2[b] - self.plr2[a]
        var_lr = max(0.0, sum_lr2 / m - mean_lr * mean_lr)
        return math.sqrt(var_lr)


class _PriceDeque(deque):
    __slots__ = ("_trend_buf", "_maxlen")

    def __init__(self, iterable=(), maxlen=None):
        super().__init__(iterable)
        self._maxlen = maxlen
        if maxlen is not None and len(self) > maxlen:
            for _ in range(len(self) - maxlen):
                self.popleft()

    @property
    def maxlen(self):
        return self._maxlen


class PriceWindow:
    def __init__(self, symbol, window_size, sample_rate_sec=None, initial_prices=None,
                 window_seconds=None):
        self.symbol = symbol
        ws_i = safe_int(window_size, default=None)
        self.window_size = max(1, ws_i) if ws_i is not None else 10
        self.sample_rate_sec = safe_pos_float(sample_rate_sec, default=DEFAULT_SAMPLE_RATE_SEC) or DEFAULT_SAMPLE_RATE_SEC
        self.window_seconds = safe_pos_float(window_seconds, default=None)
        self._subscribed_to_cache24 = False
        # WS/Cache24 updates on a different thread from evaluation. Protect mutation
        # and iteration of both price collections.
        self._lock = threading.RLock()
        self._trend_buf = IncrementalTrendBuffer()
        self.prices = _PriceDeque(maxlen=self.window_size)
        self.prices._trend_buf = self._trend_buf
        self._sorted_prices_cache = []
        self._sorted_prices_dirty = False
        self._cached_eval_key = None
        self._cached_eval_val = None

        if initial_prices:
            for price in initial_prices[-self.window_size:]:
                self.process_price(price)

    @property
    def sorted_prices(self):
        """Lazily materialize sorted prices only when min/max queries require them."""
        with self._lock:
            if (
                self._sorted_prices_dirty
                or self._sorted_prices_cache is None
                or len(self._sorted_prices_cache) != len(self.prices)
            ):
                self._sorted_prices_cache = sorted(self.prices)
                self._sorted_prices_dirty = False
            return self._sorted_prices_cache

    @sorted_prices.setter
    def sorted_prices(self, value):
        with self._lock:
            self._sorted_prices_cache = list(value) if value is not None else []
            self._sorted_prices_dirty = False

    @property
    def recent_n(self) -> int:
        """Return the sample count corresponding to the effective recent-gradient window."""
        return _effective_recent_n(self.window_seconds, self.sample_rate_sec)

    def set_sample_rate(self, rate):
        """Update observed sampling rate and resize a duration-based window."""
        rate_val = safe_pos_float(rate, default=None)
        if rate_val is None:
            return
        self.sample_rate_sec = rate_val
        wsec = safe_pos_float(self.window_seconds, default=None)
        if wsec is None:
            return
        new_size = max(10, math.trunc(wsec / rate_val))
        if new_size == self.window_size:
            return
        with self._lock:
            if new_size != self.window_size:
                self.window_size = new_size
                self.prices._maxlen = new_size
                if len(self.prices) > new_size:
                    drop = len(self.prices) - new_size
                    for _ in range(drop):
                        self.prices.popleft()
                    self._sorted_prices_dirty = True
                    if len(self._trend_buf.prices) - new_size >= max(512, new_size):
                        self._trend_buf.trim_front(len(self._trend_buf.prices) - new_size)

    def on_price_update(self, symbol: str, ts_ms: int, price: float) -> None:
        """Update the window from a ``Cache24PriceManager`` callback."""
        if symbol != self.symbol and str(symbol or "").upper() != str(self.symbol or "").upper():
            return
        self.process_price(price, ts_ms=ts_ms)

    @staticmethod
    def _sample_rate_from_entries(entries) -> float:
        """Return the median sampling gap in seconds for [ts_ms, price] entries."""
        if not entries or isinstance(entries, (bool, str, bytes)) or not isinstance(entries, Iterable):
            return DEFAULT_SAMPLE_RATE_SEC
        ts_arr = getattr(entries, "_ts", None)
        if (
            ts_arr is not None
            and hasattr(entries, "bisect_left_ts")
            and getattr(ts_arr, "typecode", None) == "q"
            and np is not None
            and len(ts_arr) >= 2
        ):
            raw_ts = np.frombuffer(ts_arr, dtype=np.int64)
            diffs = np.diff(raw_ts)
            pos = diffs[diffs > 0]
            if pos.size == 0:
                return DEFAULT_SAMPLE_RATE_SEC
            med = safe_pos_float(np.median(pos), default=None)
            if med is None:
                return DEFAULT_SAMPLE_RATE_SEC
            scale = 1.0 if 1e9 <= raw_ts[-1] <= 1e11 else 0.001
            return safe_pos_float(med * scale, default=DEFAULT_SAMPLE_RATE_SEC)
        timestamps_sec = []
        for e in entries:
            if not isinstance(e, (list, tuple)) or len(e) < 1:
                continue
            raw_t = e[0]
            if type(raw_t) is int:
                ts_f = raw_t * 1.0
            elif type(raw_t) is float and math.isfinite(raw_t):
                ts_f = raw_t
            else:
                ts_f = safe_float(raw_t, default=None)
            if ts_f is not None:
                timestamps_sec.append(ts_f if 1e9 <= ts_f <= 1e11 else ts_f / 1000.0)
        if len(timestamps_sec) < 2:
            return DEFAULT_SAMPLE_RATE_SEC
        gaps = [timestamps_sec[i+1] - timestamps_sec[i]
                for i in range(len(timestamps_sec) - 1)
                if timestamps_sec[i+1] > timestamps_sec[i]]
        if not gaps:
            return DEFAULT_SAMPLE_RATE_SEC
        return safe_pos_float(np.median(gaps), default=DEFAULT_SAMPLE_RATE_SEC)

    @classmethod
    def from_cache24(cls, symbol: str, window_seconds: float, cache24) -> "PriceWindow":
        """Build a window from recent Cache24 data and subscribe to future updates."""
        win_sec = safe_pos_float(window_seconds, default=WINDOW_SECONDS_SMALL) or WINDOW_SECONDS_SMALL
        entries = cache24.get_recent_entries(symbol, last_seconds=win_sec)

        sample_rate = cls._sample_rate_from_entries(entries)
        window_size = max(10, math.trunc(win_sec / sample_rate))

        pw = cls(symbol, window_size, sample_rate_sec=sample_rate, window_seconds=win_sec)
        for e in entries:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                e_ts = safe_pos_int(e[0], default=0) or 0
                pw.process_price(e[1], ts_ms=e_ts)

        pw.subscribe_to_cache24(cache24)
        return pw

    def subscribe_to_cache24(self, cache24) -> None:
        cache24.subscribe_price(self)
        self._subscribed_to_cache24 = True

    def process_price(self, price, ts_ms: int = 0):
        price_f = safe_float(price, default=None)
        if price_f is None:
            return
        if not isinstance(price, (int, float)):
            price = price_f
        ts_int = safe_nonneg_int(ts_ms, default=0) or 0
        if 0 < ts_int < 10_000_000_000:
            ts_int *= 1000
        with self._lock:
            while len(self.prices) >= self.window_size:
                self.prices.popleft()

            self.prices.append(price)
            self._sorted_prices_dirty = True
            if ts_int > 0 and self._trend_buf.timestamps and ts_int < self._trend_buf.timestamps[-1]:
                ts_int = self._trend_buf.timestamps[-1]
            self._trend_buf.append(price, ts_ms=ts_int)
            if len(self._trend_buf.prices) - len(self.prices) >= max(512, self.window_size):
                self._trend_buf.trim_front(len(self._trend_buf.prices) - len(self.prices))

    @staticmethod
    def _average_extreme_cluster(extreme: float, neighbors) -> float:
        total = extreme
        count = 1
        for price in neighbors:
            if extreme > 0.0 and price > 0.0:
                close = price == extreme or abs(price - extreme) <= (price + extreme) * 0.00005
            elif extreme <= 0.0:
                close = are_close(price, extreme, 0.01)
            else:
                close = False
            if close:
                total += price
                count += 1
            else:
                break
        return extreme if count == 1 else total / count

    def get_min(self):
        with self._lock:
            return self._average_extreme_cluster(sp[0], sp[1:]) if (sp := self.sorted_prices) else None

    def get_max(self):
        with self._lock:
            return self._average_extreme_cluster(sp[-1], reversed(sp[:-1])) if (sp := self.sorted_prices) else None

    def _centroid_index_for(self, target_price):
        if target_price is not None and target_price > 0:
            lo = target_price * (200.0 - 0.01) / (200.0 + 0.01) - 1e-12
            hi = target_price * (200.0 + 0.01) / (200.0 - 0.01) + 1e-12
            indices = [
                i for i, price in enumerate(self.prices)
                if lo <= price <= hi and are_close(price, target_price, 0.01)
            ]
        else:
            indices = [i for i, price in enumerate(self.prices) if are_close(price, target_price, 0.01)]
        return sum(indices) / len(indices) if indices else None

    def get_min_and_index(self):
        with self._lock:
            if not self.sorted_prices:
                return None, None
            min_price = self.get_min()
            return min_price, self._centroid_index_for(min_price)

    def get_max_and_index(self):
        with self._lock:
            if not self.sorted_prices:
                return None, None
            max_price = self.get_max()
            return max_price, self._centroid_index_for(max_price)

    def _is_trend_buf_synced(self) -> bool:
        n, blen = len(self.prices), len(self._trend_buf.prices)
        return (
            blen >= n
            and (n == 0 or (self._trend_buf.prices[blen - n] == self.prices[0] and self._trend_buf.prices[-1] == self.prices[-1]))
        )

    def _eval_synced_trend_buf(self, eff_power: float | None = None):
        n, blen = len(self.prices), len(self._trend_buf.prices)
        if eff_power is None:
            eff_power = step_wols_power_for_symbol(self.symbol)
        noise_gate_k = max(0.0, float_env("MPTRADE_TREND_NOISE_GATE_K", default=TREND_NOISE_GATE_K))
        est = str(SHORT_TREND_ESTIMATOR or "").strip().lower()
        if est not in _SHORT_TREND_ESTIMATORS:
            raise ValueError(
                f"Unsupported short trend estimator {est!r}; expected one of {_SHORT_TREND_ESTIMATORS}"
            )
        key = (blen, self._trend_buf.offset, n, self.sample_rate_sec, self.window_seconds,
               est, eff_power, noise_gate_k)
        if self._cached_eval_key != key or self._cached_eval_val is None:
            self._cached_eval_val = self._trend_buf.eval_slice(
                blen - n,
                blen - 1,
                sample_rate_sec=self.sample_rate_sec,
                eps_k=1.0,
                window_seconds=self.window_seconds,
                power=eff_power,
                symbol=self.symbol,
            )
            self._cached_eval_key = key
        return self._cached_eval_val

    def get_recent_gradient(self) -> float:
        """Return recent momentum as mean gradient over the latest samples in O(1).

        This inexpensive silent path supplies the fast per-tick buy/sell gate.
        """
        r = max(2, safe_pos_int(self.recent_n, default=2) or 2)
        with self._lock:
            if (n := len(self.prices)) < 2:
                return 0.0
            if self._is_trend_buf_synced():
                blen = len(self._trend_buf.prices)
                _, val = _telescoped_mean_gradient(self._trend_buf.prices, blen - n, blen - 1, r)
            else:
                _, val = _telescoped_mean_gradient(self.prices, 0, n - 1, r)
        return safe_float(val, default=0.0) or 0.0

    def get_noise_epsilon(self, k: float = 1.0) -> float:
        """Noise threshold INFORMED by the volatility of the window:
        epsilon = k * stddev(np.gradient(prices)).
        It adapts by symbol and over time to distinguish real movement from noise."""
        k_val = safe_pos_float(k, default=1.0) or 1.0
        with self._lock:
            if len(self.prices) < 3:
                return 0.0
            if self._is_trend_buf_synced():
                res = self._eval_synced_trend_buf()
                return (k_val * res[4]) * 1.0
            prices = list(self.prices)
        return (k_val * std_of_gradient(prices)) * 1.0

    def get_short_trend(self):
        """Return ``(final_trend, growth_coefficient, slope_full, gradient_recent)``.

        Evaluate in O(1) via ``self._trend_buf`` when synchronized, falling back to
        ``instant_trend_from_prices`` if ``self.prices`` was mutated directly.
        """
        with self._lock:
            eff_power = step_wols_power_for_symbol(self.symbol)
            if self._is_trend_buf_synced():
                final_trend, growth_coefficient, slope_full, gradient_recent, _ = self._eval_synced_trend_buf(eff_power)
            else:
                prices_snapshot = list(self.prices)
                final_trend, growth_coefficient, slope_full, gradient_recent = instant_trend_from_prices(
                    prices_snapshot,
                    self.sample_rate_sec,
                    window_seconds=self.window_seconds,
                    symbol=self.symbol,
                    power=eff_power,
                )

        if _EVAL_TRACE_ENABLED and getattr(builtins.print, "__name__", "") != "_dummy_print":
            rate_val = safe_pos_float(self.sample_rate_sec, default=1.0) or 1.0
            print(
                f"[{self.symbol}] slope_full={slope_full:.4f} "
                f"gradient_recent={gradient_recent:.4f} (recent_n={self.recent_n}, rate={rate_val:.2f}s)"
            )

        return final_trend, growth_coefficient, slope_full, gradient_recent

    def calculate_acceleration(self, window_sec: float = 90.0) -> tuple[float, float]:
        """Calculate recent price velocity (%/min) and acceleration (%/min^2).

        Fits a quadratic polynomial y(t) = a*t^2 + b*t + c over the latest samples,
        where t is in minutes and y is percentage move relative to window start.
        Returns (velocity, acceleration):
          velocity: dy/dt at the end of the window (in % / min)
          acceleration: d^2y/dt^2 = 2*a (in % / min^2)
        """
        rate = max(safe_pos_float(self.sample_rate_sec, default=1.0) or 1.0, 0.1)
        wf = safe_pos_float(window_sec, default=None)
        n_samples = max(round(wf / rate), 3) if wf is not None else None
        with self._lock:
            n_win = len(self.prices)
            if n_win > 0 and self._is_trend_buf_synced():
                blen = len(self._trend_buf.prices)
                ts_buf = self._trend_buf.timestamps
                win_start = blen - n_win
                if wf is not None and len(ts_buf) == blen and ts_buf[blen - 1] > 0 and ts_buf[win_start] > 0:
                    ts_window = slice_timestamped_window(
                        ts_buf,
                        self._trend_buf.prices,
                        wf,
                        start_idx=win_start,
                        end_idx=blen,
                    )
                    if ts_window is None:
                        return 0.0, 0.0
                    prices, rate = ts_window
                else:
                    take = min(n_samples, n_win) if n_samples is not None else n_win
                    prices = self._trend_buf.prices[blen - take : blen]
            else:
                prices = list(self.prices)
                if n_samples is not None:
                    prices = prices[-n_samples:]
        n = len(prices)
        if n < 3 or any(isinstance(p, bool) for p in prices):
            return 0.0, 0.0

        p0 = safe_pos_float(prices[0], default=None)
        if p0 is None:
            return 0.0, 0.0

        try:
            arr = np.asarray(prices, dtype=np.float64)
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
                return 0.0, 0.0
            dp = arr - p0
            n_f = n * 1.0
            mu = 0.5 * (n_f - 1.0)
            u = np.arange(n, dtype=np.float64) - mu
            v1 = (n_f * n_f - 1.0) / 12.0
            d1 = n_f * v1
            d2 = (n_f * (n_f * n_f - 1.0) * (n_f * n_f - 4.0)) / 180.0
            scale_pct = 100.0 / p0
            c1 = scale_pct * (safe_float(np.dot(u, dp), default=0.0) or 0.0) / d1
            c2 = scale_pct * (safe_float(np.dot(u * u - v1, dp), default=0.0) or 0.0) / d2
            dt_min = rate / 60.0
            velocity = safe_float((c1 + c2 * (n_f - 1.0)) / dt_min, default=None)
            acceleration = safe_float((2.0 * c2) / (dt_min * dt_min), default=None)
            if velocity is None or acceleration is None:
                return 0.0, 0.0
            # Guard against right-endpoint quadratic boundary ringing after sharp step drops/spikes:
            # when velocity flips sign opposite to full-window linear trend while BOTH the recent half
            # and recent tail continue in the original direction (or flat), clamp velocity to recent-half
            # linear OLS and bound acceleration by physical two-half finite difference.
            v_full = c1 / dt_min
            if (velocity * v_full) < 0.0:
                mid = max(1, n // 2)
                y_pct = scale_pct * dp
                rec_y = y_pct[mid:]
                n_rec = len(rec_y)
                if n_rec >= 2:
                    u_rec = np.arange(n_rec, dtype=np.float64) - 0.5 * (n_rec - 1.0)
                    d_rec = n_rec * (n_rec * n_rec - 1.0) / 12.0
                    v_rec = safe_float(np.dot(u_rec, rec_y) / d_rec, 0.0) / dt_min
                else:
                    v_rec = safe_float(y_pct[-1] - y_pct[mid - 1], 0.0) / max((n - mid) * dt_min, 1e-9)
                tail_idx = max(mid, n - max(2, n // 3))
                dy_tail = safe_float(y_pct[-1] - y_pct[tail_idx], 0.0)
                if (velocity * v_rec) <= 0.0 and (velocity * dy_tail) <= 0.0:
                    early_y = y_pct[: mid + 1]
                    n_e = len(early_y)
                    if n_e >= 2:
                        u_e = np.arange(n_e, dtype=np.float64) - 0.5 * (n_e - 1.0)
                        d_e = n_e * (n_e * n_e - 1.0) / 12.0
                        v_early = safe_float(np.dot(u_e, early_y) / d_e, 0.0) / dt_min
                        span_min = max((n - 1) * dt_min, 1e-9)
                        acc_fd = (v_rec - v_early) / (0.5 * span_min)
                        if (acceleration * acc_fd) <= 0.0 or abs(acceleration) > abs(acc_fd):
                            acceleration = acc_fd
                    velocity = v_rec
                else:
                    def _ols_vel(seg: np.ndarray) -> float:
                        m = len(seg)
                        if m < 2:
                            return 0.0
                        u_s = np.arange(m, dtype=np.float64) - 0.5 * (m - 1.0)
                        d_s = m * (m * m - 1.0) / 12.0
                        return (safe_float(np.dot(u_s, seg) / d_s, 0.0) or 0.0) / dt_min

                    v_tail = _ols_vel(y_pct[tail_idx:])
                    end_idx = max(tail_idx, n - max(3, n // 6))
                    v_end_raw = _ols_vel(y_pct[end_idx:])
                    if (
                        (velocity * v_end_raw) < 0.0
                        and ((velocity * v_tail) <= 0.0 or abs(v_end_raw) >= abs(v_rec))
                    ):
                        roll_vel = v_tail if (velocity * v_tail) < 0.0 else v_full
                        span_min = max((n - 1) * dt_min, 1e-9)
                        return roll_vel, (roll_vel - v_rec) / (0.5 * span_min)
                    v_end = v_end_raw if (velocity * v_end_raw) > 0.0 else 0.0
                    max_rev_vel = max(abs(v_rec), abs(v_tail), abs(v_end))
                    if max_rev_vel > 0.0 and abs(velocity) > max_rev_vel:
                        scale = max_rev_vel / abs(velocity)
                        velocity = math.copysign(max_rev_vel, velocity)
                        acceleration *= scale
            return velocity, acceleration
        except Exception:
            return 0.0, 0.0


def slice_timestamped_window(
    timestamps_ms: Sequence[int],
    values: Sequence[float],
    window_sec: float,
    *,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    min_points: int = 3,
    min_span_frac: float = 0.4,
) -> Optional[Tuple[list, float]]:
    """Slice ``values`` strictly by ``timestamps_ms`` over ``[t_end - window_sec, t_end]``.

    Returns ``(sliced_values, effective_sample_rate_sec)`` when at least ``min_points``
    samples span ``>= max(1.0, window_sec * min_span_frac)`` seconds, else ``None``.
    """
    end = len(timestamps_ms) if end_idx is None else end_idx
    if end <= start_idx or len(timestamps_ms) < end or len(values) < end:
        return None
    if timestamps_ms[end - 1] <= 0 or timestamps_ms[start_idx] <= 0:
        return None
    t_end = timestamps_ms[end - 1]
    cut_idx = bisect_left(timestamps_ms, math.trunc(t_end - window_sec * 1000.0), lo=start_idx, hi=end)
    sliced_vals = list(values[cut_idx:end])
    if len(sliced_vals) < min_points:
        return None
    span_sec = (timestamps_ms[end - 1] - timestamps_ms[cut_idx]) / 1000.0
    if span_sec < max(1.0, window_sec * min_span_frac):
        return None
    eff_rate = max(span_sec / (len(sliced_vals) - 1), 0.1)
    return sliced_vals, eff_rate


class WindowAnalyzer:
    """Trading metrics composed from a ``PriceWindow``."""
    def __init__(self, window: "PriceWindow"):
        self.window = window

    def calculate_acceleration(self, window_sec: float = 90.0) -> tuple[float, float]:
        return self.window.calculate_acceleration(window_sec)

    def check_price_change(self, threshold):
        threshold_f = safe_float(threshold, default=None)
        if threshold_f is None:
            return 0, 0
        threshold = threshold_f
        w = self.window
        if len(w.prices) < 2:
            return 0, 1
        min_price = w.get_min()
        max_price = w.get_max()
        newest_price = w.prices[-1]

        price_diff_min = diff_percent(min_price, newest_price)
        price_diff_max = diff_percent(max_price, newest_price)
        price_diff_newest = max(price_diff_min, price_diff_max)

        if (
            abs(price_diff_newest) >= threshold
            or ((threshold <= 0 or price_diff_newest >= threshold * 0.98) and are_close(price_diff_newest, threshold))
        ):
            if _EVAL_TRACE_ENABLED and getattr(builtins.print, "__name__", "") != "_dummy_print":
                _, min_index = w.get_min_and_index()
                _, max_index = w.get_max_and_index()
                print(f'price_diff_minmax_versus_newest(slope)={price_diff_newest}(threshold={threshold}) '
                      f'are_close={are_close(price_diff_newest, threshold)}')
                print(f'min price ={min_price}, max_price = {max_price}, newest_price={newest_price}, '
                      f'min_index={min_index}, max_index={max_index}')
            return -price_diff_newest if price_diff_max > price_diff_min else price_diff_newest, 0
        return 0, 0

    # ==============================================================================
    # [HISTORICAL EXPERIMENTS & DRAFT METRICS - PRESERVE FOR REFERENCE - DO NOT DELETE]
    # Preserved for analysis and potential reuse/recalibration in strategies.
    # Note: evaluate_buy_sell_opportunity was removed per requirement (empty stub).
    # ==============================================================================
    # def calculate_slope_max_min(self):
    #     """Calculate direct slope between window extremes (min and max)."""
    #     w = self.window
    #     if len(w.sorted_prices) < 2:
    #         return 0
    #     min_price, min_index = w.get_min_and_index()
    #     max_price, max_index = w.get_max_and_index()
    #     if min_price is None or max_price is None or max_index == min_index:
    #         return 0
    #     return (max_price - min_price) / (max_index - min_index)
    #
    # def calculate_proximities(self, current_price):
    #     """Current price proximity to min (0..1) and max (0..1) within window."""
    #     if current_price is None or isinstance(current_price, bool):
    #         return 0, 0
    #     try:
    #         cp = float(current_price)
    #     except (TypeError, ValueError, OverflowError):
    #         return 0, 0
    #     if not math.isfinite(cp):
    #         return 0, 0
    #     w = self.window
    #     min_price, _ = w.get_min_and_index()
    #     max_price, _ = w.get_max_and_index()
    #     if min_price is None or max_price is None or max_price == min_price:
    #         return 0, 0
    #     min_proximity = (cp - min_price) / (max_price - min_price)
    #     max_proximity = (max_price - cp) / (max_price - min_price)
    #     if not (math.isfinite(min_proximity) and math.isfinite(max_proximity)):
    #         return 0, 0
    #     return max(min_proximity, 0), max(max_proximity, 0)
    #
    # def calculate_positions(self):
    #     """Normalized temporal position (index / window_size) of min and max."""
    #     w = self.window
    #     min_price, min_index = w.get_min_and_index()
    #     max_price, max_index = w.get_max_and_index()
    #     win_size = getattr(w, "window_size", 0)
    #     if isinstance(win_size, bool) or not isinstance(win_size, (int, float)) or not math.isfinite(win_size) or win_size <= 0:
    #         return None, None
    #     min_position = min_index / win_size if min_index is not None else None
    #     max_position = max_index / win_size if max_index is not None else None
    #     return min_position, max_position
    #
    # def _analyze_price_movement(self, min_price, min_index, max_price, max_index,
    #                             newest_price, newest_index, price_diff):
    #     """Asymmetric slope analysis between latest price and both extremes (min/max)."""
    #     price_diff_min = u.calculate_difference_percent(min_price, newest_price)
    #     price_diff_max = u.calculate_difference_percent(max_price, newest_price)
    #     grow = price_diff_max < price_diff_min
    #     slope_min = u.slope(min_price, min_index, newest_price, newest_index)
    #     slope_max = u.slope(max_price, max_index, newest_price, newest_index)
    #     slope_max_min = slope_max if abs(slope_max) > abs(slope_min) else slope_min
    #     return slope_max_min, price_diff


# -- Realized 1h Volatility & Adaptive Threshold Primitives -------------------
K_REENTRY_DEFAULT = pos_float_env("SHADOW_K_REENTRY", 2.0)
K_DCA_DEFAULT = pos_float_env("SHADOW_K_DCA", 1.0)

_vol_memo_cache: dict = {}
_vol_memo_lock = threading.Lock()
_VOL_MEMO_MAX_ENTRIES = 128


def extract_sorted_2d_price_column(arr):
    """Extract the 1D price column from a 2D ``[ts, price, ...]`` numpy array, sorting by timestamp when unordered."""
    arr2 = arr[:, :2].astype(float, copy=False)
    ts_col = np.where(arr2[:, 0] > 1e11, arr2[:, 0] / 1000.0, arr2[:, 0])
    if np.all(np.isfinite(ts_col) & (ts_col > 0)) and len(ts_col) > 1 and np.any(np.diff(ts_col) < 0):
        return arr2[np.argsort(ts_col, kind="mergesort"), 1]
    return arr2[:, 1]


def calculate_volatility_1h(prices: Sequence[float], sample_rate_sec: float = 60.0) -> Optional[float]:
    """Estimate one-sigma hourly volatility percentage from scaled log returns."""
    if prices is None or isinstance(prices, (bool, str, bytes)):
        return None
    if np is not None and isinstance(prices, np.ndarray):
        if prices.dtype == bool:
            return None
        if prices.ndim == 2 and prices.shape[1] >= 2:
            try:
                prices = extract_sorted_2d_price_column(prices)
            except (TypeError, ValueError):
                return None
    elif not isinstance(prices, (Iterable, Sized)) or not ( isinstance(prices, Iterable) and isinstance(prices, Sized) ):
        return None
    else:
        first_item = next((x for x in prices if x is not None), None) if len(prices) > 0 else None
        if isinstance(first_item, (list, tuple)):
            pts_with_ts = []
            pts_only = []
            all_have_ts = True
            for item in prices:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    tf = safe_pos_float(item[0], default=None)
                    pf = safe_pos_float(item[1], default=None)
                    if pf is not None:
                        pts_only.append(pf)
                        if tf is not None:
                            pts_with_ts.append((tf / 1000.0 if tf > 1e11 else tf, pf))
                        else:
                            all_have_ts = False
                elif isinstance(item, (list, tuple)) and len(item) == 1:
                    all_have_ts = False
                    pf = safe_pos_float(item[0], default=None)
                    if pf is not None:
                        pts_only.append(pf)
                else:
                    all_have_ts = False
                    pf = safe_pos_float(item, default=None)
                    if pf is not None:
                        pts_only.append(pf)
            if len(pts_with_ts) > 1 and (all_have_ts or len(pts_with_ts) >= 20):
                if any(pts_with_ts[i][0] > pts_with_ts[i + 1][0] for i in range(len(pts_with_ts) - 1)):
                    pts_with_ts.sort(key=lambda x: x[0])
                if all_have_ts or len(pts_with_ts) == len(pts_only):
                    prices = [p for _, p in pts_with_ts]
                else:
                    prices = pts_only
            else:
                prices = pts_only
    sr_f = safe_pos_float(sample_rate_sec, default=None)
    if sr_f is None or not isinstance(prices, Sized):
        return None
    n = len(prices)
    if n < 20:
        return None
    sample_rate_sec = sr_f

    p0 = None
    pn = None
    _bool_types = (bool, np.bool_) if np is not None else (bool,)
    if not isinstance(prices[0], _bool_types) and not isinstance(prices[-1], _bool_types):
        cand0 = safe_pos_float(prices[0], default=None)
        candn = safe_pos_float(prices[-1], default=None)
        if cand0 is not None and candn is not None:
            p0 = cand0
            pn = candn

    tbuf = getattr(prices, "_trend_buf", None)
    if tbuf is not None and p0 is not None and pn is not None:
        blen = len(tbuf.prices)
        if (
            blen >= n
            and tbuf.prices[blen - n] == p0
            and tbuf.prices[-1] == pn
        ):
            std = tbuf.log_return_std(blen - n, blen - 1)
            if std is not None:
                return 0.0 if std == 0.0 else round(std * math.sqrt(3600.0 / sample_rate_sec) * 100.0, 4)

    seq_sig = None
    if p0 is not None and pn is not None:
        try:
            if np is not None and isinstance(prices, np.ndarray):
                if prices.ndim == 1 and prices.dtype.kind in ("f", "i", "u"):
                    raw_b = prices.astype(float, copy=False).tobytes()
                    seq_sig = raw_b if n <= 64 else hashlib.blake2b(raw_b, digest_size=16).digest()
            elif n <= 512:
                cand_tup = tuple(prices)
                hash(cand_tup)
                seq_sig = cand_tup
        except Exception:
            seq_sig = None

    sr_key_val = safe_pos_float(sample_rate_sec, default=None)
    cache_key = (
        (n, p0, pn, round(sr_key_val, 3), seq_sig)
        if (p0 is not None and pn is not None and sr_key_val is not None and seq_sig is not None)
        else None
    )
    if cache_key is not None:
        with _vol_memo_lock:
            cached = _vol_memo_cache.get(cache_key)
        if cached is not None:
            return cached

    if np is not None:
        if isinstance(prices, np.ndarray):
            if prices.dtype == bool or prices.ndim != 1:
                return None
            try:
                p = prices.astype(float, copy=False)
            except (TypeError, ValueError):
                return None
        else:
            try:
                if any(isinstance(x, _bool_types) for x in prices):
                    raise TypeError("bool in prices")
                p = np.asarray(prices, dtype=float)
            except (TypeError, ValueError):
                clean_p = [
                    xf for x in prices
                    if not isinstance(x, _bool_types)
                    and (xf := safe_pos_float(x, default=None)) is not None
                ]
                p = np.asarray(clean_p, dtype=float)
                cache_key = None
        p = p[np.isfinite(p) & (p > 0)]
        if len(p) < 20:
            return None
        if len(p) != n:
            cache_key = None

        # Single-ratio logarithm: ln(p[i+1] / p[i]) instead of 2 * log calls
        rets = np.log(p[1:] / p[:-1])
        std = safe_nonneg_float(np.std(rets), default=0.0) or 0.0
    else:
        clean_p = [
            xf for x in prices
            if not isinstance(x, _bool_types)
            and (xf := safe_pos_float(x, default=None)) is not None
        ]
        if len(clean_p) < 20:
            return None
        if len(clean_p) != n:
            cache_key = None
        rets_py = [math.log(clean_p[i] / clean_p[i - 1]) for i in range(1, len(clean_p))]
        mean_r = sum(rets_py) / len(rets_py)
        std = math.sqrt(sum((r - mean_r) ** 2 for r in rets_py) / len(rets_py))

    res = 0.0 if std == 0.0 else round(std * math.sqrt(3600.0 / sample_rate_sec) * 100.0, 4)

    if cache_key is not None:
        with _vol_memo_lock:
            lru_dict_put(_vol_memo_cache, cache_key, res, _VOL_MEMO_MAX_ENTRIES)
    return res


def adaptive_thresholds(
    vol1h: Optional[float],
    k_reentry: float = K_REENTRY_DEFAULT,
    k_dca: float = K_DCA_DEFAULT,
) -> Tuple[Optional[float], Optional[float]]:
    """Return adaptive reentry and DCA percentages as multipliers of hourly volatility."""
    vol_f = safe_nonneg_float(vol1h, default=None)
    kr_f = safe_nonneg_float(k_reentry, default=None)
    kd_f = safe_nonneg_float(k_dca, default=None)
    if vol_f is None or kr_f is None or kd_f is None:
        return None, None
    return round(kr_f * vol_f, 3), round(kd_f * vol_f, 3)


def vol_pct_to_ratio(vol_pct: float) -> float:
    """Convert an hourly volatility percentage to decimal ratio (e.g. 2.5% -> 0.025, 0.05% -> 0.0005)."""
    vf = safe_pos_float(vol_pct, default=None)
    return (vf / 100.0) if vf is not None else 0.0


def vol_ratio_to_pct(vol_ratio: float) -> float:
    """Convert an hourly volatility decimal ratio to percentage (e.g. 0.025 -> 2.5%, 0.0005 -> 0.05%)."""
    vf = safe_pos_float(vol_ratio, default=None)
    return (vf * 100.0) if vf is not None else 0.0


# -- 1D Constant-Velocity Kalman Trend Filter ---------------------------------
KALMAN_QR = pos_float_env("SHADOW_KALMAN_QR", 0.0005)
CONF_ENTER = 1.64
CONF_EXIT = pos_float_env("SHADOW_KALMAN_EXIT", 0.8)
MIN_VEL_PCT_MIN = 0.005
DT_MIN = 0.05
# Cadence anchor: live trackers feed one observation per KALMAN_SAMPLE_SEC, and a
# feed gap longer than GAP_RESET_SAMPLES samples restarts the filter.
KALMAN_SAMPLE_SEC = pos_float_env("SHADOW_KALMAN_SAMPLE_SEC", 60.0)
GAP_RESET_SAMPLES = 5.0
GAP_RESET_SEC = GAP_RESET_SAMPLES * KALMAN_SAMPLE_SEC
# A (re)initialized filter starts at zero velocity with a velocity std of this
# fraction of price per second, which _out() reports as KALMAN_RESET_VEL_STD_PCT_MIN.
KALMAN_RESET_VEL_STD_FRAC = 1e-3
KALMAN_RESET_VEL_STD_PCT_MIN = round(KALMAN_RESET_VEL_STD_FRAC * 100.0 * 60.0, 5)
# Measurement noise: std(np.gradient) of the fed prices once KALMAN_EPS_MIN_FED are
# available; before that, the step-scaled tick epsilon floored at this price fraction.
KALMAN_EPS_MIN_FED = 5
KALMAN_EPS_FLOOR_FRAC = 0.0008


def kalman_measurement_epsilon(fed, tick_epsilon: float, sample_rate_sec: float, *, warmup: bool = False) -> float:
    """Return the Kalman measurement noise for the last price in ``fed`` at KALMAN_SAMPLE_SEC scale.

    History warm-up keeps the base value; the live stream may raise it to the observed noise.
    """
    noise = std_of_gradient(fed)
    if len(fed) >= KALMAN_EPS_MIN_FED:
        return noise
    step_scale = math.sqrt(KALMAN_SAMPLE_SEC / max(sample_rate_sec, 0.1))
    base = max(tick_epsilon * step_scale, fed[-1] * KALMAN_EPS_FLOOR_FRAC)
    return base if warmup else max(base, noise)


def is_unseeded_kalman_fields(mapping) -> bool:
    """Return True when ``kalman_*`` fields carry no calibrated estimate.

    That covers absent or never-fed fields and the prior KalmanTrend emits on a cold
    start or gap reset (zero velocity at KALMAN_RESET_VEL_STD_PCT_MIN).
    """
    vel = safe_float(mapping.get("kalman_vel"), default=0.0)
    std = safe_nonneg_float(mapping.get("kalman_vel_std"), default=0.0)
    return abs(vel) < 1e-12 and (std <= 0.0 or std >= KALMAN_RESET_VEL_STD_PCT_MIN)


class KalmanTrend:
    """One-dimensional constant-velocity Kalman filter for level and velocity tracking."""

    def __init__(self, qr: float = KALMAN_QR, gap_reset_sec: float = GAP_RESET_SEC):
        self.qr = safe_pos_float(qr, default=KALMAN_QR) or KALMAN_QR
        self.gap_reset_sec = safe_pos_float(gap_reset_sec, default=GAP_RESET_SEC) or GAP_RESET_SEC
        self.x = None          # [level, velocity]
        self.P = None          # State covariance
        self._x0 = self._x1 = self._p00 = self._p01 = self._p10 = self._p11 = 0.0
        self.last_ts = None
        self.trend = 0         # Last confirmed direction: -1, 0, or +1

    def _reset_state(self, price: float, R: float, ts: float) -> None:
        px_f = require_finite_float(price, "price")
        r_f = require_nonneg_float(R, "R")
        ts_f = require_finite_float(ts, "ts")
        self._x0 = px_f
        self._x1 = 0.0
        self._p00 = r_f * 10.0
        self._p01 = self._p10 = 0.0
        self._p11 = (px_f * KALMAN_RESET_VEL_STD_FRAC) ** 2
        self.x = [self._x0, self._x1]
        self.last_ts = ts_f

    def update(self, ts: float, price: float, epsilon: Optional[float]) -> dict:
        """Run one predict/update step and return velocity and trend fields."""
        if (ts := normalize_epoch_sec(ts, allow_zero=True)) is None or (
            price := safe_pos_float(price, default=None)
        ) is None:
            return {
                "vel": 0.0,
                "vel_std": 0.0,
                "trend": self.trend,
                "old_trend": self.trend,
            }
        eps_f = safe_pos_float(epsilon, default=None)
        eps = eps_f if eps_f is not None else max(price * 1e-4, 1e-9)
        R = eps * eps

        last_ts_f = normalize_epoch_sec(self.last_ts, allow_zero=True)
        if self.x is None or last_ts_f is None:
            self._reset_state(price, R, ts)
            return self._out(price, old_trend=self.trend)

        raw_dt = ts - last_ts_f
        if raw_dt > self.gap_reset_sec or raw_dt < -1.0:
            self._reset_state(price, R, ts)
            old_trend = self.trend
            self.trend = 0
            out = self._out(price, old_trend=0)
            out["old_trend"] = old_trend
            return out

        dt = max(raw_dt, DT_MIN)
        self.last_ts = ts

        # Normalize R across sampling intervals so multi-second steps (e.g. 60s)
        # do not cube dt against an already step-scaled measurement variance R.
        q = self.qr * (R / (max(dt, 1.0) ** 1.25))
        dt2 = dt * dt
        q00 = q * (dt ** 3 / 3.0)
        q01 = q * (dt2 / 2.0)
        q11 = q * dt

        # Predict: x = F @ x, P = F @ P @ F.T + Q
        x0 = self._x0 + dt * self._x1
        x1 = self._x1
        p00 = self._p00 + dt * (self._p10 + self._p01) + dt2 * self._p11 + q00
        p01 = self._p01 + dt * self._p11 + q01
        p10 = self._p10 + dt * self._p11 + q01
        p11 = self._p11 + q11

        # Update (H = [1, 0])
        y = price - x0
        S = p00 + R
        k0 = p00 / S
        k1 = p10 / S
        self._x0 = x0 + k0 * y
        self._x1 = x1 + k1 * y
        self.x = [self._x0, self._x1]
        self._p00 = p00 - k0 * p00
        self._p01 = p01 - k0 * p01
        self._p10 = p10 - k1 * p00
        self._p11 = p11 - k1 * p01

        old_trend = self.trend
        out = self._out(price, old_trend=old_trend, dt=dt)
        self.trend = out["trend"]
        return out

    def _out(self, price: float, old_trend: int, dt: float = 1.0) -> dict:
        vel = self._x1
        vel_std = math.sqrt(max(self._p11, 0.0))
        denom = price if price and price > 0 else 1e-9
        vel_pct_min = vel / denom * 100.0 * 60.0
        std_pct_min = vel_std / denom * 100.0 * 60.0
        min_vel = max(MIN_VEL_PCT_MIN, 0.045) if dt >= 30.0 else MIN_VEL_PCT_MIN
        trend = old_trend
        if old_trend == 0:
            if abs(vel_pct_min) > max(CONF_ENTER * std_pct_min, min_vel):
                trend = 1 if vel_pct_min > 0 else -1
        else:
            if vel_pct_min * old_trend < 0 and abs(vel_pct_min) > max(CONF_ENTER * std_pct_min, min_vel):
                trend = -old_trend
            elif abs(vel_pct_min) < CONF_EXIT * std_pct_min:
                trend = 0
        return {
            "vel": round(vel_pct_min, 5),
            "vel_std": round(std_pct_min, 5),
            "trend": trend,
            "old_trend": old_trend,
        }

