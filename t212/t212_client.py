#!/usr/bin/env python3
"""Minimal Trading 212 API client for instruments and order lifecycle.

The documented limit-order schema is:
    POST /equity/orders/limit
    {"ticker": "...", "quantity": <+BUY/-SELL>, "limitPrice": ..., "timeValidity": "DAY"|"GOOD_TILL_CANCEL"}
There is no ``side`` field, and the ticker key is not ``instrumentTicker``.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import math
import os
import re
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from botcore import (
    FileLock,
    _parse_bool_flag,
    bind_attr_call,
    clean_order_id,
    http_get,
    http_post_json,
    http_request,
    is_shared_disk_cache_enabled,
    load_layered_env_config,
    log,
    normalize_side,
    required_env,
    required_float_env,
    safe_float,
    safe_nonneg_float,
    safe_nonneg_int,
    safe_pos_float,
)
from cachepaths import (
    CACHE_T212_TRADE_FILENAME,
    STALE_STAGING_MAX_AGE_SEC,
    cache_path,
    same_canonical_base_asset,
)
from core.http import is_waf_block_403
from providers.broker_history import (
    aggregate_broker_history_fills,
    extract_broker_history_matches,
    normalize_broker_history_items,
)
from providers.ssot_bridge import ProviderSsotBridgeMixin
from state_io import (
    atomic_write_json,
    cleanup_stale_staging_siblings,
    encode_json_payload,
    parse_json_payload,
    read_json_dict,
)

LIVE_BASE = "https://live.trading212.com/api/v0"
DEMO_BASE = "https://demo.trading212.com/api/v0"

_BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) Gecko/20100101 Firefox/124.0"

# Cross-process minimum spacing between live HTTP GETs per T212 account endpoint
# (portfolio & orders are limited to ~1 req / 5s, cash ~1 req / 2s, history ~6 req / min).
_SHARED_ENDPOINT_MIN_GAP_SEC = {
    "_pf_cache": 5.2,
    "_ord_cache": 5.2,
    "_cash_cache": 2.2,
    "_hist_cache": 6.0,
}

# T212 rejects a quantity whose decimal precision differs from the instrument's requirement with
# /api-errors/quantity-precision-mismatch and detail "invalid quantity precision N" (N = required decimals).
# The metadata publishes no precision, so it is learned from that rejection and cached per ticker.
_QTY_PRECISION_RE = re.compile(r"precision\s+(\d+)")


def _round_qty_to_precision(qty: float, decimals: int) -> float:
    # Buys round to nearest; sells round toward zero so adapting to the venue precision never sells more
    # than the lot rule permitted.
    if qty < 0.0:
        factor = 10 ** decimals
        return math.ceil(qty * factor) / factor
    return round(qty, decimals)


class T212Client:
    def __init__(self, api_key: str, api_secret: str | None = None, env: str | None = None,
                 *, min_gap_sec: float | None = None,
                 portfolio_ttl_sec: float | None = None,
                 order_min_gap_sec: float | None = None,
                 shared_cache_path: str | None = None,
                 enable_shared_disk_cache: bool | None = None,
                 trade_cache_path: str | None = None):
        if not api_key or isinstance(api_key, bool) or not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Invalid T212 api_key")
        if api_secret is not None and isinstance(api_secret, bool):
            raise ValueError("Invalid T212 api_secret")
        self.api_key = api_key.strip()
        self.api_secret = api_secret.strip() if isinstance(api_secret, str) and api_secret.strip() else None
        if isinstance(env, bool):
            raise ValueError(f"Invalid T212 environment: {env!r}; expected live or demo")
        cfg_env = (
            load_layered_env_config(os.path.join(_HERE, "t212.conf"), override_all_env=True)
            if any(x is None for x in (env, min_gap_sec, order_min_gap_sec, portfolio_ttl_sec))
            else None
        )
        self.env = (str(env).strip() if env is not None else required_env("T212_ENV", cfg_env)).lower()
        if self.env not in {"live", "demo"}:
            raise ValueError(f"Invalid T212 environment: {env!r}; expected live or demo")
        self.base = DEMO_BASE if self.env == "demo" else LIVE_BASE
        # A shared client may serve one thread per asset. Serialize and space calls
        # to avoid T212 rate limits; T212_MIN_GAP_SEC sets the minimum gap.
        self._lock = threading.Lock()
        self._pace_lock = threading.Lock()
        self._order_lock = threading.Lock()
        self._last = 0.0
        self._last_order = 0.0
        self._backoff_until = 0.0
        self._fetch_fail: dict[str, float] = {}
        self._last_attr_fetch: dict[str, float] = {}
        self._min_gap = safe_nonneg_float(
            required_float_env("T212_MIN_GAP_SEC", cfg_env) if min_gap_sec is None else min_gap_sec, default=0.0
        )
        self._order_min_gap = safe_nonneg_float(
            required_float_env("T212_ORDER_MIN_GAP_SEC", cfg_env) if order_min_gap_sec is None else order_min_gap_sec,
            default=0.0,
        )
        # Brief shared account-level caches coalesce redundant per-asset thread
        # reads. A six-second TTL stays above the approximate five-second limits
        # on portfolio and order endpoints.
        self._pf_cache: tuple[float, list] | None = None
        self._ord_cache: tuple[float, list] | None = None
        self._cash_cache: tuple[float, dict] | None = None
        self._hist_cache: tuple[float, list] | None = None
        self._hist_cache_shared_published: bool = False
        self._hist_cache_trades_synced: bool = False
        self._instr_cache: tuple[float, list] | None = None
        self._qty_precision: dict[str, int] = {}  # ticker -> venue-required quantity decimals, learned from a rejection
        self._pf_ttl = safe_nonneg_float(
            required_float_env("T212_PORTFOLIO_TTL_SEC", cfg_env) if portfolio_ttl_sec is None else portfolio_ttl_sec,
            default=6.0,
        )
        # On TTL expiry, one thread fetches while others wait and reuse its result.
        self._fetch_lock = threading.Lock()
        self._lock_tls = threading.local()
        key_hash = hashlib.sha256(self.api_key.encode("utf-8", errors="ignore")).hexdigest()[:10]
        self._shared_cache_path = (
            str(shared_cache_path)
            if shared_cache_path is not None
            else cache_path(f"cache_t212_client_{self.env}_{key_hash}.json")
        )
        self._trade_cache_path: str | None = str(trade_cache_path) if trade_cache_path is not None else None
        self._enable_shared_disk_cache: bool | None = (
            _parse_bool_flag(enable_shared_disk_cache, False) if enable_shared_disk_cache is not None else None
        )

    def _shared_cache_enabled(self) -> bool:
        if self._enable_shared_disk_cache is not None:
            return bool(self._enable_shared_disk_cache)
        return is_shared_disk_cache_enabled() and bool(getattr(self, "_shared_cache_path", ""))

    @contextlib.contextmanager
    def _shared_cache_file_lock(self):
        if not self._shared_cache_enabled():
            yield
            return
        tls = getattr(self, "_lock_tls", None)
        if tls is None:
            tls = self._lock_tls = threading.local()
        depth = getattr(tls, "depth", 0)
        if depth > 0:
            tls.depth = depth + 1
            try:
                yield
            finally:
                tls.depth = depth
            return
        lock_path = f"{self._shared_cache_path}.lock"
        tls.depth = 1
        lock_cm = FileLock(lock_path)
        entered = False
        try:
            lock_cm.__enter__()
            entered = True
        except Exception:
            entered = False
        try:
            yield
        finally:
            if entered:
                with contextlib.suppress(Exception):
                    lock_cm.__exit__(None, None, None)
            tls.depth = 0

    def _instr_shared_cache_path(self) -> str:
        base_path = str(getattr(self, "_shared_cache_path", "") or "").strip()
        if not base_path:
            return ""
        if base_path.endswith(".json"):
            return f"{base_path[:-5]}_instruments.json"
        return f"{base_path}.instruments"

    def _read_shared_cache(
        self, attr: str, max_age_sec: float, *, allow_invalidated: bool = False
    ) -> tuple[bool, list | dict | None, float]:
        if not self._shared_cache_enabled() or max_age_sec <= 0.0:
            return False, None, 0.0
        allow_inv = _parse_bool_flag(allow_invalidated, default=False)
        paths = (
            (self._instr_shared_cache_path(), self._shared_cache_path)
            if attr == "_instr_cache"
            else (self._shared_cache_path,)
        )
        now_ts = time.time()
        for cpath in paths:
            if not cpath:
                continue
            try:
                payload = read_json_dict(cpath, default=None)
                if not isinstance(payload, dict):
                    continue
                entry = payload.get(attr)
                if not isinstance(entry, dict):
                    continue
                is_invalidated = _parse_bool_flag(entry.get("invalidated"), default=False)
                ts = safe_pos_float(entry.get("ts"), default=None)
                data = entry.get("data")
                if ts is None or not isinstance(data, (list, dict)):
                    continue
                age = now_ts - ts
                if (not is_invalidated or allow_inv) and 0.0 <= age < max_age_sec:
                    return True, data, age
                fail_ts = safe_pos_float(entry.get("fail_ts"), default=None)
                if fail_ts is not None and (not is_invalidated or allow_inv):
                    fail_age = now_ts - fail_ts
                    stale_cap = max(600.0, max_age_sec * 100.0)
                    if 0.0 <= fail_age < max_age_sec and 0.0 <= age < stale_cap:
                        return True, data, min(age, max_age_sec * 0.5)
            except Exception:
                pass
        return False, None, 0.0

    def _pace_shared_endpoint_locked(self, attr: str) -> None:
        """Enforce cross-process per-endpoint HTTP spacing using preserved ``http_ts``."""
        if not self._shared_cache_enabled() or attr == "_instr_cache":
            return
        base_gap = max(self._order_min_gap, self._min_gap)
        if base_gap <= 0.0:
            return
        ep_target = _SHARED_ENDPOINT_MIN_GAP_SEC.get(attr, base_gap)
        eff_gap = max(base_gap, min(ep_target, self._pf_ttl) if self._pf_ttl > 0.0 else base_gap)
        try:
            payload = read_json_dict(self._shared_cache_path, default=None)
            if not isinstance(payload, dict):
                return
            entry = payload.get(attr)
            if not isinstance(entry, dict):
                return
            last_http_ts = safe_pos_float(entry.get("http_ts"), default=None) or safe_pos_float(
                entry.get("ts"), default=None
            )
            if last_http_ts is None:
                return
            wait = eff_gap - (time.time() - last_http_ts)
            if 0.0 < wait <= eff_gap:
                time.sleep(wait)
        except Exception:
            pass

    def _record_shared_cache_fail(self, attr: str) -> None:
        if not self._shared_cache_enabled() or attr == "_instr_cache":
            return
        now_ts = time.time()
        try:
            with self._shared_cache_file_lock():
                payload = read_json_dict(self._shared_cache_path, default={})
                if not isinstance(payload, dict):
                    payload = {}
                entry = payload.get(attr)
                if not isinstance(entry, dict):
                    entry = {}
                    payload[attr] = entry
                entry["http_ts"] = now_ts
                if isinstance(entry.get("data"), (list, dict)):
                    entry["fail_ts"] = now_ts
                atomic_write_json(self._shared_cache_path, payload, fsync=False)
        except Exception:
            pass

    def _write_shared_cache(
        self, attr: str, data: list | dict, *, sync_trade_cache: bool = True
    ) -> None:
        if not self._shared_cache_enabled():
            return
        now_ts = time.time()
        try:
            if attr == "_instr_cache":
                instr_path = self._instr_shared_cache_path() or self._shared_cache_path
                if instr_path:
                    abs_p = os.path.abspath(instr_path)
                    cleanup_stale_staging_siblings(os.path.dirname(abs_p), f".{os.path.basename(abs_p)}.", suffix=".tmp")
                atomic_write_json(instr_path, {"_instr_cache": {"ts": now_ts, "data": data}}, fsync=False)
                return
            with self._shared_cache_file_lock():
                if self._shared_cache_path:
                    abs_p = os.path.abspath(self._shared_cache_path)
                    cleanup_stale_staging_siblings(os.path.dirname(abs_p), f".{os.path.basename(abs_p)}.", suffix=".tmp")
                payload = read_json_dict(self._shared_cache_path, default={})
                if not isinstance(payload, dict):
                    payload = {}
                legacy_instr = payload.pop("_instr_cache", None)
                if isinstance(legacy_instr, dict):
                    instr_path = self._instr_shared_cache_path()
                    if instr_path and not os.path.exists(instr_path):
                        try:
                            atomic_write_json(instr_path, {"_instr_cache": legacy_instr}, fsync=False)
                        except Exception:
                            pass
                payload[attr] = {"ts": now_ts, "http_ts": now_ts, "data": data}
                atomic_write_json(self._shared_cache_path, payload, fsync=False)
            if attr == "_hist_cache" and isinstance(data, list) and _parse_bool_flag(sync_trade_cache, default=True):
                self._sync_trade_cache(data)
        except Exception:
            pass

    def notify_rate_limit(self, backoff_sec: float = 5.0) -> None:
        """Pause all subsequent requests across all threads after HTTP 429."""
        wait_sec = safe_nonneg_float(backoff_sec, default=5.0)
        with self._lock:
            self._backoff_until = max(self._backoff_until, time.monotonic() + wait_sec)

    def _invalidate_order_caches_memory_locked(self) -> None:
        for attr in ("_ord_cache", "_pf_cache", "_cash_cache", "_hist_cache"):
            setattr(self, attr, None)
            self._fetch_fail.pop(attr, None)
        self._hist_cache_shared_published = False
        self._hist_cache_trades_synced = False

    def _invalidate_order_caches_disk(self) -> None:
        """Soft-invalidate shared disk entries so callers refresh fresh post-order state
        while preserving ``data`` (for HTTP 429 fallback) and ``http_ts`` (for cross-process pacing)."""
        if not self._shared_cache_enabled():
            return
        try:
            with self._shared_cache_file_lock():
                payload = read_json_dict(self._shared_cache_path, default=None)
                if not isinstance(payload, dict):
                    return
                legacy_instr = payload.pop("_instr_cache", None)
                if isinstance(legacy_instr, dict):
                    instr_path = self._instr_shared_cache_path()
                    if instr_path and not os.path.exists(instr_path):
                        atomic_write_json(instr_path, {"_instr_cache": legacy_instr}, fsync=False)
                changed = legacy_instr is not None
                for attr in ("_ord_cache", "_pf_cache", "_cash_cache", "_hist_cache"):
                    entry = payload.get(attr)
                    if isinstance(entry, dict):
                        entry["invalidated"] = True
                        entry.pop("fail_ts", None)
                        if "http_ts" not in entry and entry.get("ts") is not None:
                            entry["http_ts"] = entry["ts"]
                        changed = True
                if changed:
                    atomic_write_json(self._shared_cache_path, payload, fsync=False)
        except Exception:
            pass

    def _invalidate_order_caches_locked(self) -> None:
        self._invalidate_order_caches_memory_locked()
        self._invalidate_order_caches_disk()

    def _invalidate_order_caches(self) -> None:
        with self._lock:
            self._invalidate_order_caches_memory_locked()
        self._invalidate_order_caches_disk()

    def _pace(self, endpoint_key: str | None = None) -> None:
        """Enforce at least ``_min_gap`` seconds between calls across all threads,
        per-endpoint ``_order_min_gap`` when ``endpoint_key`` is given, and respect
        rate limit backoff without holding ``self._lock`` across ``time.sleep``."""
        pace_lock = getattr(self, "_pace_lock", None) or self._lock
        with pace_lock:
            now = time.monotonic()
            with self._lock:
                backoff_until = self._backoff_until
            gap_wait = self._min_gap - (now - self._last)
            backoff_wait = backoff_until - now
            ep_wait = 0.0
            last_attr_map = getattr(self, "_last_attr_fetch", None)
            min_ep_gap = safe_nonneg_float(getattr(self, "_order_min_gap", 0.0), default=0.0)
            if endpoint_key and isinstance(last_attr_map, dict) and min_ep_gap > 0.0:
                last_ep = last_attr_map.get(endpoint_key)
                if last_ep is not None:
                    ep_wait = min_ep_gap - (now - last_ep)
            wait = max(gap_wait, backoff_wait, ep_wait)
            if wait > 0:
                time.sleep(wait)
            now_after = time.monotonic()
            self._last = now_after
            if endpoint_key and isinstance(last_attr_map, dict):
                last_attr_map[endpoint_key] = now_after

    def _pace_order(self) -> None:
        """Enforce at least ``_order_min_gap`` seconds between mutating order calls
        across all threads, and respect rate limit backoff if any recent call returned HTTP 429."""
        with self._order_lock:
            now = time.monotonic()
            gap_wait = self._order_min_gap - (now - self._last_order)
            with self._lock:
                backoff_wait = self._backoff_until - now
            wait = max(gap_wait, backoff_wait)
            if wait > 0:
                time.sleep(wait)
            self._last_order = time.monotonic()

    # -- auth / headers --------------------------------------------------------
    def _headers(self, endpoint_key: str | None = None) -> dict:
        # Every request builds headers here, providing one throttle point across threads.
        self._pace(endpoint_key)
        auth = (
            f"Basic {base64.b64encode(f'{self.api_key}:{self.api_secret}'.encode()).decode()}"
            if self.api_secret
            else self.api_key
        )
        return {
            "Authorization": auth,
            "User-Agent": _BROWSER_UA,  # Avoid Cloudflare 403 responses.
            "Accept": "application/json",
        }

    # -- Instruments. ----------------------------------------------------------
    def _read_cached_dict_list(self, attr: str, path: str, what: str, *, ttl_mult: float = 1.0) -> list[dict] | None:
        res = self._read_cached(attr, path, what, expect_type=list, ttl_mult=ttl_mult)
        return [item for item in res if isinstance(item, dict)] if isinstance(res, list) else None

    def list_instruments(self) -> list[dict] | None:
        # Instrument metadata changes rarely; cache it across threads and restarts
        # through the shared anti-stampede cache to avoid 1 req / 50s rate limits.
        return self._read_cached_dict_list(
            "_instr_cache", "/equity/metadata/instruments", "instruments metadata", ttl_mult=50.0,
        )

    # -- Orders. ---------------------------------------------------------------
    def _place_order(self, endpoint: str, payload: dict, *, _precision_retry: bool = False) -> tuple[int, dict]:
        """Send an order without retrying ambiguous placement failures (a timeout may have placed it).

        The one exception is a definitive quantity-precision rejection, which placed nothing: the venue
        precision is learned, the quantity re-rounded, and the order retried once.
        """
        self._pace_order()
        log(f"  [ORDER] payload: {encode_json_payload(payload)}")
        status, body = http_post_json(
            f"{self.base}/equity/orders/{endpoint}",
            payload=payload,
            headers=self._headers(),
        )
        if status == 429:
            self.notify_rate_limit(max(5.0, self._pf_ttl))
        try:
            parsed = parse_json_payload(body) if body else {}
            data = parsed if isinstance(parsed, dict) else {"raw": parsed}
        except ValueError:
            data = {"raw": body.decode(errors="replace")[:500]}
        # Invalidate unconditionally on non-429 (including ambiguous failure),
        # so reconciliation reads fresh state and does not drop a newly placed order
        # from tracking. On 429, keep the cache intact to avoid an immediate cascading
        # rate limit on subsequent active orders reads.
        if status != 429:
            self._invalidate_order_caches()
        if not _precision_retry and status == 400 and "quantity-precision-mismatch" in str(data.get("type", "")):
            match = _QTY_PRECISION_RE.search(str(data.get("detail", "")))
            qty_f = safe_float(payload.get("quantity"), default=None)
            if match is not None and qty_f is not None:
                decimals = safe_nonneg_int(match.group(1), default=None)
                if decimals is not None and decimals <= 6:
                    self._qty_precision[str(payload.get("ticker", ""))] = decimals
                    corrected = _round_qty_to_precision(qty_f, decimals)
                    if corrected != 0.0 and corrected != qty_f:
                        return self._place_order(endpoint, {**payload, "quantity": corrected}, _precision_retry=True)
        return status, data

    def place_limit_order(
        self,
        ticker: str,
        quantity: float,
        limit_price: float,
        validity: str = "DAY",
    ) -> tuple[int, dict]:
        """Place a limit order and return HTTP status with response payload."""
        if not (clean_ticker := "" if isinstance(ticker, bool) else str(ticker or "").strip()):
            raise ValueError(f"invalid T212 ticker: {ticker!r}")
        if isinstance(quantity, bool) or isinstance(limit_price, bool):
            raise ValueError("place_limit_order quantity and limit_price cannot be bool")
        val_u = str(validity or "").strip().upper() if not isinstance(validity, bool) else ""
        if val_u not in {"DAY", "GOOD_TILL_CANCEL"}:
            raise ValueError(f"invalid T212 timeValidity: {validity!r}")
        qty_f = safe_float(quantity, default=None)
        price_f = safe_pos_float(limit_price, default=None)
        if qty_f is None or price_f is None:
            raise ValueError("place_limit_order requires finite quantity and positive limit_price")
        qty_r = _round_qty_to_precision(qty_f, self._qty_precision.get(clean_ticker, 2))
        price_r = round(price_f, 2)
        if qty_r == 0.0 or price_r <= 0.0:
            raise ValueError("place_limit_order rounded quantity must be non-zero and limit_price positive")
        return self._place_order("limit", {
            "ticker": clean_ticker,
            "quantity": qty_r,   # Positive buys and negative sells.
            "limitPrice": price_r,
            "timeValidity": val_u,
        })

    def place_market_order(
        self,
        ticker: str,
        quantity: float,
        extended_hours: bool = False,
    ) -> tuple[int, dict]:
        """Place a market order, using quantity sign for direction as with limits."""
        if not ticker or isinstance(ticker, bool) or not str(ticker).strip():
            raise ValueError(f"invalid T212 ticker: {ticker!r}")
        clean_ticker = str(ticker).strip()
        if isinstance(quantity, bool):
            raise ValueError("place_market_order quantity cannot be bool")
        qty_f = safe_float(quantity, default=None)
        if qty_f is None:
            raise ValueError("place_market_order requires finite quantity")
        qty_r = _round_qty_to_precision(qty_f, self._qty_precision.get(clean_ticker, 2))
        if qty_r == 0.0:
            raise ValueError("place_market_order rounded quantity must be non-zero")
        ext_flag = _parse_bool_flag(extended_hours, default=False)
        return self._place_order("market", {
            "ticker": clean_ticker,
            "quantity": qty_r,
            "extendedHours": ext_flag,
        })

    def _sync_trade_cache(self, items: list) -> None:
        explicit_path = getattr(self, "_trade_cache_path", None)
        if not explicit_path and not is_shared_disk_cache_enabled(getattr(self, "_enable_shared_disk_cache", None)):
            return
        by_symbol = normalize_broker_history_items(items)
        if not by_symbol:
            return
        target_path = str(explicit_path) if explicit_path else str(cache_path(CACHE_T212_TRADE_FILENAME))
        ProviderSsotBridgeMixin.merge_ssot_fills_cache(target_path, by_symbol)

    def _hist_matches_from_cache(self, target_oid: str, ttl: float) -> list[tuple[dict, dict | None]]:
        items = self._fresh_hist_cache(ttl)
        return extract_broker_history_matches(items, target_oid) if items is not None else []

    def _store_shared_hist_cache(
        self,
        s_age: float,
        s_val: list,
        *,
        shared_published: bool = False,
        trades_synced: bool = False,
    ) -> None:
        with self._lock:
            self._hist_cache = (time.monotonic() - s_age, s_val)
            self._hist_cache_shared_published = _parse_bool_flag(shared_published, default=False)
            self._hist_cache_trades_synced = _parse_bool_flag(trades_synced, default=False)
            self._fetch_fail.pop("_hist_cache", None)

    def get_historical_order(self, order_id) -> dict | bool | None:
        """Find a terminal order in the first history page.

        The id endpoint focuses on pending orders, which may disappear after fill or
        cancellation. Newly closed orders fit in the first 50-item page. Return None
        when history is unavailable or not yet updated so strict reconciliation retries
        without assuming a fill.
        """
        if (target_oid := clean_order_id(order_id)) is None:
            return None
        matches = self._hist_matches_from_cache(target_oid, self._pf_ttl)
        if not matches:
            with self._fetch_lock:
                with self._shared_cache_file_lock():
                    matches = self._hist_matches_from_cache(target_oid, self._pf_ttl)
                    if not matches:
                        s_hit, s_val, s_age = self._read_shared_cache("_hist_cache", self._pf_ttl)
                        if s_hit and isinstance(s_val, list):
                            s_matches = extract_broker_history_matches(s_val, target_oid)
                            if s_matches:
                                self._store_shared_hist_cache(s_age, s_val, shared_published=True)
                                matches = s_matches
                    if not matches:
                        items = self._fetch_order_history_locked(publish_cache=False)
                        if items is None:
                            s_fb_hit, s_fb_val, s_fb_age = self._read_shared_cache(
                                "_hist_cache", 600.0, allow_invalidated=True
                            )
                            if s_fb_hit and isinstance(s_fb_val, list):
                                self._record_shared_cache_fail("_hist_cache")
                                matches = extract_broker_history_matches(s_fb_val, target_oid)
                            if not matches:
                                matches = self._hist_matches_from_cache(target_oid, 600.0)
                            if not matches:
                                return None
                        else:
                            matches = extract_broker_history_matches(items, target_oid)
        if not matches:
            return None

        # History uses {order, fill}, and one order may have several fills. Return
        # the client's order shape enriched with actual aggregate execution data.
        result = aggregate_broker_history_fills(matches)
        result.pop("_timestamp_ms", None)
        return result

    def _record_read_fail(self, what: str, status: int, attr: str) -> None:
        self._log_read_fail(what, status)
        with self._lock:
            self._fetch_fail[attr] = time.monotonic()

    def _fresh_hist_cache(self, ttl: float, *, require_list: bool = False) -> list | None:
        with self._lock:
            hc = getattr(self, "_hist_cache", None)
            if not hc or (time.monotonic() - hc[0]) >= ttl:
                return None
            if require_list and not isinstance(hc[1], list):
                return None
            return hc[1]

    def _fetch_order_history_locked(
        self, *, publish_cache: bool = False, sync_trade_cache: bool = True
    ) -> list | None:
        """Fetch latest 50 order history entries under ``_fetch_lock`` and persist caches only when ``publish_cache=True``."""
        self._pace_shared_endpoint_locked("_hist_cache")
        status, body = http_get(
            f"{self.base}/equity/history/orders?limit=50",
            headers=self._headers("_hist_cache"),
        )
        if status == 429:
            self.notify_rate_limit(max(5.0, self._pf_ttl))
            self._record_shared_cache_fail("_hist_cache")
        if status != 200 or not body:
            return self._record_read_fail("order history", status, "_hist_cache")
        try:
            payload = parse_json_payload(body)
        except ValueError:
            return self._record_read_fail("order history (invalid JSON)", status, "_hist_cache")
        items = payload.get("items", []) if isinstance(payload, dict) else payload
        if isinstance(items, list):
            pub = _parse_bool_flag(publish_cache, default=False)
            sync_trades = _parse_bool_flag(sync_trade_cache, default=True)
            self._store_shared_hist_cache(
                0.0,
                items,
                shared_published=pub,
                trades_synced=(pub and sync_trades),
            )
            if pub:
                self._write_shared_cache("_hist_cache", items, sync_trade_cache=sync_trades)
                if sync_trades and not self._shared_cache_enabled():
                    self._sync_trade_cache(items)
            return items
        return []

    def refresh_order_history(
        self,
        *,
        max_age_sec: float | None = None,
        publish_cache: bool = False,
        sync_trade_cache: bool = True,
    ) -> list | None:
        """Return recent order history items, persisting disk caches only when ``publish_cache=True``."""
        pub = _parse_bool_flag(publish_cache, default=False)
        sync_trades = _parse_bool_flag(sync_trade_cache, default=True)
        ttl = max(1.0, safe_nonneg_float(max_age_sec, default=self._pf_ttl))
        already_persisted = not pub or (
            getattr(self, "_hist_cache_shared_published", False)
            and (not sync_trades or getattr(self, "_hist_cache_trades_synced", False))
        )
        if already_persisted and (
            cached := self._fresh_hist_cache(ttl, require_list=True)
        ) is not None:
            return cached
        with self._fetch_lock:
            with self._shared_cache_file_lock():
                if (cached := self._fresh_hist_cache(ttl, require_list=True)) is not None:
                    if pub:
                        need_shared = not getattr(self, "_hist_cache_shared_published", False)
                        need_trades = sync_trades and not getattr(self, "_hist_cache_trades_synced", False)
                        if need_shared:
                            self._write_shared_cache("_hist_cache", cached, sync_trade_cache=need_trades)
                            if need_trades and not self._shared_cache_enabled():
                                self._sync_trade_cache(cached)
                        elif need_trades:
                            self._sync_trade_cache(cached)
                        with self._lock:
                            self._hist_cache_shared_published = True
                            if sync_trades:
                                self._hist_cache_trades_synced = True
                    return cached
                s_hit, s_val, s_age = self._read_shared_cache("_hist_cache", ttl)
                if s_hit and isinstance(s_val, list):
                    self._store_shared_hist_cache(
                        s_age,
                        s_val,
                        shared_published=True,
                        trades_synced=(pub and sync_trades),
                    )
                    if pub and sync_trades:
                        self._sync_trade_cache(s_val)
                    return s_val
                with self._lock:
                    fail_ts = self._fetch_fail.get("_hist_cache")
                    hc = getattr(self, "_hist_cache", None)
                    now_m = time.monotonic()
                    if fail_ts is not None and 0.0 <= (now_m - fail_ts) < self._pf_ttl:
                        if hc and isinstance(hc[1], list) and 0.0 <= (now_m - hc[0]) < 600.0:
                            return hc[1]
                        return None
                return self._fetch_order_history_locked(
                    publish_cache=pub, sync_trade_cache=sync_trades
                )

    def latest_filled_order_for_ticker(
        self,
        ticker: str,
        side: str | None = None,
        *,
        refresh: bool = False,
        max_age_sec: float | None = None,
        publish_cache: bool = False,
    ) -> dict | None:
        """Return the most recent normalized terminal order with positive execution for ``ticker`` (and optional ``side``)."""
        tkr = str(ticker or "").strip().upper()
        if not tkr:
            return None
        items = (
            self.refresh_order_history(max_age_sec=max_age_sec, publish_cache=publish_cache)
            if refresh
            else None
        )
        if not isinstance(items, list):
            with self._lock:
                hc = getattr(self, "_hist_cache", None)
                items = hc[1] if (hc and isinstance(hc[1], list)) else None
        if not isinstance(items, list):
            s_hit, s_val, s_age = self._read_shared_cache("_hist_cache", 86400.0)
            if s_hit and isinstance(s_val, list):
                self._store_shared_hist_cache(s_age, s_val, shared_published=True)
                items = s_val
            else:
                items = []
        by_sym = normalize_broker_history_items(items)
        sym_orders = by_sym.get(tkr) or next(
            (v for k, v in by_sym.items() if same_canonical_base_asset(tkr, k)),
            None,
        )
        if not sym_orders:
            return None
        target_side = normalize_side(side) if (isinstance(side, str) and side.strip()) else None
        candidates = [
            o for o in sym_orders
            if isinstance(o, dict) and (target_side is None or o.get("side") == target_side)
        ]
        return candidates[-1] if candidates else None

    def get_order_status(self, order_id) -> dict | bool | None:
        if (target_oid := clean_order_id(order_id)) is None:
            return None
        status, body = http_get(
            f"{self.base}/equity/orders/{target_oid}",
            headers=self._headers("_order_status"),
        )
        if status == 404:
            return self.get_historical_order(target_oid)
        if status == 429:
            self.notify_rate_limit(max(5.0, self._pf_ttl))
        if status != 200:
            return self._log_read_fail("order status", status)
        try:
            parsed = parse_json_payload(body)
        except (TypeError, ValueError):
            return self._log_read_fail("order status (invalid JSON)", status)
        if not isinstance(parsed, dict):
            return self._log_read_fail("order status (non-dict JSON)", status)
        return parsed

    def last_cancel_http_status(self) -> int | None:
        """Return the HTTP status of the last ``cancel_order`` call on this thread (0 = transport error)."""
        tls = getattr(self, "_last_cancel_tls", None)
        return getattr(tls, "status", None) if tls is not None else None

    def cancel_order(self, order_id) -> bool:
        """Cancel an order by id and return whether the request was accepted."""
        tls = getattr(self, "_last_cancel_tls", None)
        if tls is None:
            tls = threading.local()
            self._last_cancel_tls = tls
        tls.status = None
        if (target_oid := clean_order_id(order_id)) is None:
            return False
        self._pace_order()
        status, _ = http_request("DELETE", f"{self.base}/equity/orders/{target_oid}",
                                 headers=self._headers())
        tls.status = status
        if status == 429:
            self.notify_rate_limit(max(5.0, self._pf_ttl))
        ok = status in (200, 201, 204)
        if not ok:
            log(f"  ! [T212] cancel order {target_oid} -> HTTP {status}")
        if status != 429:
            self._invalidate_order_caches()
        return ok

    def _log_read_fail(self, what: str, status: int) -> None:
        """Log a read-failure reason once per endpoint/status every 60 seconds.

        Debouncing prevents repeated 429 noise while preserving an observable reason
        such as rate limit, authentication, or timeout.
        """
        now = time.monotonic()
        with self._lock:
            cache = getattr(self, "_read_fail_log", None)
            if cache is None:
                cache = self._read_fail_log = {}
            last = cache.get(what)
            if last and last[0] == status and (now - last[1]) < 60:
                return                                  # Same recent reason; do not log again.
            cache[what] = (status, now)
        if status == 429:
            log(f"  ! T212 {what}: rate limit (429) - temporarily unavailable")
        elif status in (401, 403):
            log(f"  ! T212 {what}: auth failed ({status}) - check the key")
        elif status == 0:
            log(f"  ! T212 {what}: timeout/network error (status 0)")
        else:
            log(f"  ! T212 {what}: HTTP {status}")

    def _peek_cached(self, attr: str, ttl: float) -> tuple[bool, list | dict | None]:
        with self._lock:
            c = getattr(self, attr, None)
            now = time.monotonic()
            eff_ttl = safe_nonneg_float(self._pf_ttl if ttl is None else ttl, default=self._pf_ttl)
            if c and 0.0 <= (now - c[0]) < eff_ttl:
                return True, c[1]
            fail_ts = self._fetch_fail.get(attr)
            if fail_ts is not None and 0.0 <= (now - fail_ts) < self._pf_ttl:
                stale_limit = max(600.0, eff_ttl * 100.0)
                return True, (c[1] if (c and 0.0 <= (now - c[0]) < stale_limit) else None)
            return False, None

    def _read_cached(
        self,
        attr: str,
        path: str,
        what: str,
        *,
        expect_type: type = list,
        ttl_mult: float = 1.0,
    ) -> list | dict | None:
        """GET through a TTL cache with double-checked anti-stampede locking.

        Without it, every asset thread crosses an expired TTL simultaneously and
        triggers near-simultaneous requests against roughly five-second limits.
        """
        eff_ttl = max(self._pf_ttl, self._pf_ttl * safe_pos_float(ttl_mult, default=1.0))
        stale_limit = max(600.0, eff_ttl * 100.0)
        hit, val = self._peek_cached(attr, eff_ttl)
        if hit:
            return val
        with self._fetch_lock:
            with self._shared_cache_file_lock():
                hit, val = self._peek_cached(attr, eff_ttl)
                if hit:
                    return val
                s_hit, s_val, s_age = self._read_shared_cache(attr, eff_ttl)
                if s_hit and isinstance(s_val, expect_type):
                    with self._lock:
                        setattr(self, attr, (time.monotonic() - s_age, s_val))
                        self._fetch_fail.pop(attr, None)
                    return s_val
                self._pace_shared_endpoint_locked(attr)
                status, body = http_get(f"{self.base}{path}", headers=self._headers(attr))
                if status != 200 or not body:
                    if status == 429:
                        self._record_shared_cache_fail(attr)
                        self.notify_rate_limit(max(5.0, self._pf_ttl))
                    self._record_read_fail(what, status, attr)
                    if status in (401, 403):
                        return None
                    s_fb_hit, s_fb_val, s_fb_age = self._read_shared_cache(
                        attr, stale_limit, allow_invalidated=False
                    )
                    if s_fb_hit and isinstance(s_fb_val, expect_type):
                        if status != 429:
                            self._record_shared_cache_fail(attr)
                        with self._lock:
                            setattr(self, attr, (time.monotonic() - min(s_fb_age, eff_ttl * 0.5), s_fb_val))
                        return s_fb_val
                    if self._read_shared_cache(attr, stale_limit, allow_invalidated=True)[0]:
                        with self._lock:
                            setattr(self, attr, None)  # invalidated on disk by another process: the memory copy is pre-order too
                    with self._lock:
                        c = getattr(self, attr, None)
                        if c and (time.monotonic() - c[0]) < stale_limit:
                            return c[1]
                    return None
                try:
                    data = parse_json_payload(body)
                except ValueError:
                    self._record_read_fail(f"{what} (invalid JSON)", status, attr)
                    return None
                if not isinstance(data, expect_type):
                    self._record_read_fail(f"{what} (unexpected JSON type)", status, attr)
                    return None
                if expect_type is list:
                    data = [item for item in data if isinstance(item, dict)]
                with self._lock:
                    setattr(self, attr, (time.monotonic(), data))
                    self._fetch_fail.pop(attr, None)
                self._write_shared_cache(attr, data)
                return data

    get_portfolio = bind_attr_call("_read_cached_dict_list", "_pf_cache", "/equity/portfolio", "portfolio")
    list_active_orders = bind_attr_call("_read_cached_dict_list", "_ord_cache", "/equity/orders", "active orders")

    def get_cash(self) -> dict | None:
        """Return account cash breakdown (free, invested, blocked, total) in account base currency."""
        res = self._read_cached("_cash_cache", "/equity/account/cash", "account cash", expect_type=dict)
        return res if isinstance(res, dict) else None

    def check_auth_status(self) -> tuple[int, dict | None]:
        """Run one lightweight authenticated read (GET /equity/account/info) returning ``(http_status, data)``."""
        status, body = http_get(f"{self.base}/equity/account/info", headers=self._headers("_auth_info"))
        if is_waf_block_403(status, body):
            return status, {"waf_blocked": True}
        if status != 200 or not body:
            return status, None
        try:
            data = parse_json_payload(body)
        except ValueError:
            return status, None
        return status, (data if isinstance(data, dict) else None)
